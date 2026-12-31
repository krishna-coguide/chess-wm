//! One optimizer step split over the GPUs: Muon on each rank's own matrices,
//! AdamW for the tail on rank 0, then one sum that gives every rank the whole.

use super::model::{V2Checkpoint, V2Layout};
use super::train::Rank;
use crate::expansion::UNITS;
use crate::pilot::dispatch::{Dispatch, arg, grid, threads, zero};
use crate::policy;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use std::f64::consts::PI;
use std::io;
use std::ops::Range;

// Rank `rank`'s matrices of a group: contiguous, and empty on some ranks
// when there are fewer matrices than ranks.
fn share(count: usize, rank: usize, ranks: usize) -> Range<usize> {
    let edge = |r: usize| count.strict_mul(r) / ranks;
    return edge(rank)..edge(rank.strict_add(1));
}

// [start, length] of every hidden matrix, then of the tail.
fn spans(layout: &V2Layout) -> io::Result<Vec<u32>> {
    let tail = layout.tail_range();
    let matrices = layout.hidden_groups().iter().flat_map(|group| {
        let n = group.i.strict_mul(group.o);
        (0..group.count).flat_map(move |m| [group.start.strict_add(m.strict_mul(n)), n])
    });
    return matrices
        .chain([tail.start, tail.len()])
        .map(|x| u32::try_from(x).map_err(io::Error::other))
        .collect();
}

// The ranges of the slab that other ranks update. Rank 0 owns the tail.
fn others(layout: &V2Layout, rank: usize, ranks: usize) -> Vec<Range<usize>> {
    let hidden = layout.hidden_groups().iter().map(|group| {
        let n = group.i.strict_mul(group.o);
        let own = share(group.count, rank, ranks);
        let at = |m: usize| group.start.strict_add(m.strict_mul(n));
        at(own.start)..at(own.end)
    });
    let tail = (rank == 0).then(|| layout.tail_range());
    let mut others = Vec::new();
    let mut at = 0;
    for own in hidden.chain(tail).filter(|own| !own.is_empty()) {
        others.push(at..own.start);
        at = own.end;
    }
    others.push(at..layout.values);
    others.retain(|range| !range.is_empty());
    return others;
}

// Rates of the hidden matrices, the policy matrix and all other values. The
// sphere holds every matrix at its first norm, so `muon` is the relative step:
// a square matrix of unit gain, |W| = sqrt(D), moves by 0.032 `muon` of its
// norm per update at any width. v1's weights had grown, and moved by 0.007 to
// 0.002. The policy rate falls with the width as from v1's Pilot to its XL.
pub(crate) fn rates(width: usize, muon: f64, scale: f64) -> [f32; 3] {
    let width = width as f64;
    return [0.16 / width.sqrt() * muon, 0.256 / width, 0.001].map(|peak| (peak * scale) as f32);
}

// The learning-rate multiplier by boards seen: linear to 1 at `warmup`, flat
// to `cooldown`, then half a cosine down to `floor` at `total`.
#[derive(Clone, Copy)]
pub(crate) struct Schedule {
    pub(crate) warmup: u64,
    pub(crate) cooldown: u64,
    pub(crate) total: u64,
    pub(crate) floor: f64,
}

impl Schedule {
    pub(crate) fn valid(&self) -> bool {
        return self.warmup <= self.cooldown
            && self.cooldown < self.total
            && (0.0..=1.0).contains(&self.floor);
    }

    pub(crate) fn multiplier(&self, boards: u64) -> f64 {
        if boards < self.warmup {
            return boards as f64 / self.warmup as f64;
        }
        let done = boards.min(self.total).saturating_sub(self.cooldown) as f64;
        let tail = self.total.strict_sub(self.cooldown) as f64;
        return self.floor + (1.0 - self.floor) * 0.5 * (1.0 + (PI * done / tail).cos());
    }
}

// One rank's copy on its GPU. The master is whole on every rank; a moment is
// current only on the rank that owns it, until `gather`.
pub(crate) struct State {
    spans: TensorHandle,
    pub(crate) master: TensorHandle,
    first: TensorHandle,
    second: TensorHandle,
    pub(crate) step: u32,
    pub(crate) boards: u64,
}

impl State {
    pub(crate) fn new(
        d: &mut Dispatch,
        layout: &V2Layout,
        saved: V2Checkpoint,
    ) -> io::Result<Self> {
        return Ok(Self {
            spans: d.upload(spans(layout)?)?,
            master: d.upload(saved.master)?,
            first: d.upload(saved.first)?,
            second: d.upload(saved.second)?,
            step: saved.step,
            boards: saved.boards,
        });
    }

    // The ordered squared norm of the whole gradient.
    pub(crate) fn norm(
        &self,
        d: &mut Dispatch,
        gradient: &TensorHandle,
    ) -> io::Result<TensorHandle> {
        return Ok(d.gradient_norm(&self.spans, gradient)?.1);
    }

    // Applies step `step`, the same on every rank, and returns the drift of
    // each hidden matrix. A failure leaves the state unusable.
    pub(crate) fn update(
        &self,
        d: &mut Dispatch,
        layout: &V2Layout,
        rank: &Rank,
        gradient: &TensorHandle,
        total: &TensorHandle,
        step: u32,
        [hidden, policy, other]: [f32; 3],
    ) -> io::Result<TensorHandle> {
        let matrices = layout.hidden_groups().iter().map(|group| group.count);
        let matrices = matrices.sum::<usize>();
        let spans = d.view::<u32>(&self.spans, 0, matrices.strict_mul(2))?;
        let radius = d.squares(&self.master, &spans)?;
        for group in layout.hidden_groups() {
            let own = share(group.count, rank.index, rank.ranks);
            if own.is_empty() {
                continue;
            }
            let n = group.i.strict_mul(group.o);
            let start = group.start.strict_add(own.start.strict_mul(n));
            let len = own.len().strict_mul(n);
            let g = d.view::<f32>(gradient, start, len)?;
            let m = d.view::<f32>(&self.first, start, len)?;
            let w = d.view::<f32>(&self.master, start, len)?;
            let shape = (group.i, group.o, own.len());
            // On the sphere decay is a first-order no-op (HyperP, arXiv 2603.28743).
            d.muon([&g, &m, &w], total, shape, hidden, 0.0)?;
            // Frees this shape's products before the next shape needs its own.
            d.sync_writes()?;
        }
        if rank.index == 0 {
            let tail = layout.tail_range();
            let g = d.view::<f32>(gradient, tail.start, tail.len())?;
            let m = d.view::<f32>(&self.first, tail.start, tail.len())?;
            let w = d.view::<f32>(&self.master, tail.start, tail.len())?;
            let width = layout.config.width.strict_mul(policy::WIDTH);
            let rates = [policy, other, other];
            let values = [&g, &m, &self.second, &w];
            d.adam(values, total, step, width, [0, 0], rates)?;
        }
        // Checked before the sum carries a failure to every copy.
        d.read_totals()?;
        merge(
            d,
            rank,
            &self.master,
            &others(layout, rank.index, rank.ranks),
        )?;
        // Only the merged master has every matrix's new norm.
        let drift = d.zeros(matrices)?;
        d.sphere(&self.master, &spans, &radius, &drift)?;
        return Ok(drift);
    }

    // Makes the moments whole on every rank, as a save needs them.
    pub(crate) fn gather(
        &self,
        d: &mut Dispatch,
        layout: &V2Layout,
        rank: &Rank,
    ) -> io::Result<()> {
        merge(
            d,
            rank,
            &self.first,
            &others(layout, rank.index, rank.ranks),
        )?;
        let tail = (rank.index != 0).then_some(0..layout.tail_range().len());
        return merge(d, rank, &self.second, tail.as_slice());
    }

    // The gathered state, on the host.
    pub(crate) fn read(&self, d: &Dispatch, layout: &V2Layout) -> io::Result<V2Checkpoint> {
        return Ok(V2Checkpoint {
            config: layout.config,
            step: self.step,
            boards: self.boards,
            master: d.read_values(&self.master)?,
            first: d.read_values(&self.first)?,
            second: d.read_values(&self.second)?,
        });
    }
}

// Every range has one owner, so a sum of zeros and its values is exact in any
// order. Zeros are written, not multiplied in: a stale NaN must not survive.
fn merge(
    d: &mut Dispatch,
    rank: &Rank,
    values: &TensorHandle,
    others: &[Range<usize>],
) -> io::Result<()> {
    for range in others {
        let view = d.view::<f32>(values, range.start, range.len())?;
        d.write(&view);
        zero::launch(
            &d.client,
            grid(range.len().div_ceil(UNITS))?,
            CubeDim::new_1d(threads(UNITS)),
            arg(&view),
        );
    }
    return rank.all_reduce(d, values);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::V2Config;

    #[test]
    fn every_value_has_one_owner() {
        let config = V2Config {
            width: 128,
            blocks: 2,
            mlp: 256,
            heads: 2,
            ..V2Config::main_1024()
        };
        let layout = V2Layout::new(&config).unwrap();
        for ranks in [1, 2, 4, 6, 8] {
            let mut owners = vec![0usize; layout.values];
            for rank in 0..ranks {
                let mut own = vec![1; layout.values];
                for range in others(&layout, rank, ranks) {
                    own[range].fill(0);
                }
                owners.iter_mut().zip(own).for_each(|(sum, x)| *sum += x);
            }
            assert!(owners.iter().all(|&n| n == 1), "{ranks} ranks");
        }
    }

    #[test]
    fn shares_are_even() {
        for ranks in [1usize, 2, 4, 6, 8] {
            for count in [1usize, 5, 8, 15, 32, 60] {
                let mut next = 0;
                for rank in 0..ranks {
                    let own = share(count, rank, ranks);
                    assert_eq!(own.start, next, "{count} matrices, {rank} of {ranks}");
                    assert!(own.len() <= count.div_ceil(ranks));
                    next = own.end;
                }
                assert_eq!(next, count);
            }
        }
    }

    #[test]
    fn schedule() {
        let schedule = Schedule {
            warmup: 100,
            cooldown: 600,
            total: 1000,
            floor: 0.1,
        };
        for (boards, expected) in [
            (0, 0.0),
            (50, 0.5),
            (100, 1.0),
            (600, 1.0),
            (800, 0.55),
            (1000, 0.1),
            (2000, 0.1),
        ] {
            let actual = schedule.multiplier(boards);
            assert!((actual - expected).abs() < 1e-12, "{boards}: {actual}");
        }
        for (warmup, cooldown, total, floor, valid) in [
            (0, 0, 1, 0.0, true),
            (100, 700, 1000, 1.0, true),
            (701, 700, 1000, 0.1, false),
            (100, 1000, 1000, 0.1, false),
            (100, 700, 1000, 1.1, false),
            (100, 700, 1000, f64::NAN, false),
        ] {
            let schedule = Schedule {
                warmup,
                cooldown,
                total,
                floor,
            };
            assert_eq!(
                schedule.valid(),
                valid,
                "{warmup} {cooldown} {total} {floor}"
            );
        }
    }

    // v1's peaks: Pilot's 0.01 and 0.001 at width 256, XL's 0.005 and 0.00025.
    #[test]
    fn peak_rates() {
        for (width, expected) in [
            (256, [0.01f32, 0.001, 0.001]),
            (1024, [0.005, 0.000_25, 0.001]),
        ] {
            assert_eq!(rates(width, 1.0, 1.0), expected, "{width}");
        }
        assert_eq!(rates(1024, 2.0, 0.5), [0.005f32, 0.000_125, 0.0005]);
    }
}
