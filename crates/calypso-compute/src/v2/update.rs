//! One optimizer step split over the GPUs. Each rank gets the summed gradient
//! of its own share only, updates that, and then all exchange their shares.

use super::model::{V2Checkpoint, V2Layout};
use super::train::{Rank, Report};
use crate::expansion::UNITS;
use crate::pilot::dispatch::{Dispatch, arg, grid, threads};
use crate::policy;
use cubecl::client::Exchange;
use cubecl::prelude::*;
use cubecl::server::{ReduceOperation, Reduction};
use cubecl::std::tensor::TensorHandle;
use std::f64::consts::PI;
use std::io::{self, ErrorKind};
use std::ops::Range;

// The tail is owned, and its squares are summed, in blocks of this many values.
const BLOCK: usize = 1 << 16;

// Rank `rank`'s matrices of a group: contiguous, and empty on some ranks
// when there are fewer matrices than ranks.
fn share(count: usize, rank: usize, ranks: usize) -> Range<usize> {
    let edge = |r: usize| count.strict_mul(r) / ranks;
    return edge(rank)..edge(rank.strict_add(1));
}

// Who updates what. A collective takes equal chunks, so the largest share sets
// the traffic of all.
struct Shares {
    // Every hidden matrix, then the tail in blocks. They don't depend on the
    // number of ranks, so neither do their FP32 squares.
    pieces: Vec<Range<usize>>,
    owners: Vec<usize>,
    // Of each rank in slab order, neighbours joined, as they lie in its chunk.
    ranges: Vec<Vec<Range<usize>>>,
    // Each rank's part of the tail, empty on some.
    tails: Vec<Range<usize>>,
}

impl Shares {
    fn new(layout: &V2Layout, ranks: usize) -> Self {
        let mut pieces = Vec::new();
        let mut owners = Vec::new();
        let mut loads = vec![0usize; ranks];
        for group in layout.hidden_groups() {
            let n = group.i.strict_mul(group.o);
            for (rank, load) in loads.iter_mut().enumerate() {
                for m in share(group.count, rank, ranks) {
                    let start = group.start.strict_add(m.strict_mul(n));
                    pieces.push(start..start.strict_add(n));
                    owners.push(rank);
                    *load = load.strict_add(n);
                }
            }
        }
        // Whole matrices leave the ranks uneven, and the tail levels them: a
        // rank takes blocks while it is below the mean.
        let mean = layout.values.div_ceil(ranks);
        let tail = layout.tail_range();
        let mut tails = vec![tail.start..tail.start; ranks];
        let mut rank = 0;
        for start in tail.clone().step_by(BLOCK) {
            while loads[rank] >= mean {
                rank = rank.strict_add(1);
            }
            let end = start.strict_add(BLOCK).min(tail.end);
            if tails[rank].is_empty() {
                tails[rank].start = start;
            }
            tails[rank].end = end;
            loads[rank] = loads[rank].strict_add(end.strict_sub(start));
            pieces.push(start..end);
            owners.push(rank);
        }
        let ranges = (0..ranks).map(|rank| {
            let own = pieces.iter().zip(&owners).filter(|(_, o)| **o == rank);
            let mut ranges = Vec::<Range<usize>>::new();
            for (piece, _) in own {
                match ranges.last_mut() {
                    Some(last) if last.end == piece.start => last.end = piece.end,
                    _ => ranges.push(piece.clone()),
                }
            }
            ranges
        });
        return Self {
            ranges: ranges.collect(),
            pieces,
            owners,
            tails,
        };
    }

    // Where element `at` of the slab lies in the chunk of the rank that owns it.
    fn position(&self, rank: usize, at: usize) -> io::Result<usize> {
        let mut start = 0usize;
        for range in &self.ranges[rank] {
            if range.contains(&at) {
                return Ok(start.strict_add(at.strict_sub(range.start)));
            }
            start = start.strict_add(range.len());
        }
        return Err(ErrorKind::InvalidInput.into());
    }

    // The indices of a rank's pieces.
    fn owned(&self, rank: usize) -> Vec<usize> {
        let owners = (0..).zip(&self.owners);
        return owners
            .filter_map(|(i, &owner)| (owner == rank).then_some(i))
            .collect();
    }
}

fn chunk(ranges: &[Vec<Range<usize>>]) -> usize {
    let sizes = ranges.iter().map(|own| own.iter().map(Range::len).sum());
    return sizes.max().unwrap_or(0);
}

// [start, length] pairs as the kernels read them.
fn words(spans: impl Iterator<Item = [usize; 2]>) -> io::Result<Vec<u32>> {
    return spans
        .flatten()
        .map(|x| u32::try_from(x).map_err(io::Error::other))
        .collect();
}

// How many values of a rank's part of the tail belong to the policy matrix,
// which opens the whole tail and ends at `end`.
fn policy_part(end: usize, tail: &Range<usize>) -> usize {
    return end.saturating_sub(tail.start).min(tail.len());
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
    shares: Shares,
    // This rank's pieces in its gradient chunk, and its matrices in the slab.
    spans: TensorHandle,
    matrices: Option<TensorHandle>,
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
        rank: &Rank,
        saved: V2Checkpoint,
    ) -> io::Result<Self> {
        let shares = Shares::new(layout, rank.ranks);
        let own = shares.owned(rank.index).into_iter();
        let own = own.map(|i| shares.pieces[i].clone()).collect::<Vec<_>>();
        let spans = own.iter().map(|piece| {
            let start = shares.position(rank.index, piece.start)?;
            Ok([start, piece.len()])
        });
        let spans = spans.collect::<io::Result<Vec<_>>>()?;
        let tail = layout.tail_range().start;
        let matrices = own.iter().filter(|piece| piece.start < tail);
        let matrices = words(matrices.map(|piece| [piece.start, piece.len()]))?;
        return Ok(Self {
            spans: d.upload(words(spans.into_iter())?)?,
            matrices: (!matrices.is_empty())
                .then(|| d.upload(matrices))
                .transpose()?,
            shares,
            master: d.upload(saved.master)?,
            first: d.upload(saved.first)?,
            second: d.upload(saved.second)?,
            step: saved.step,
            boards: saved.boards,
        });
    }

    // This rank's chunk of the gradient summed over the ranks.
    pub(crate) fn scatter(
        &self,
        d: &mut Dispatch,
        rank: &Rank,
        gradient: TensorHandle,
    ) -> io::Result<TensorHandle> {
        // One rank owns every range in slab order: its chunk is the slab.
        if rank.ranks == 1 {
            return Ok(gradient);
        }
        let n = chunk(&self.shares.ranges);
        let packed = d.empty::<f32>(n.strict_mul(rank.ranks))?;
        for (at, ranges) in (0..).step_by(n).zip(&self.shares.ranges) {
            pack(d, &gradient, ranges, &packed, at)?;
        }
        let own = d.empty::<f32>(n)?;
        let sum = Exchange::ReduceScatter(Reduction {
            dtype: f32::cube_type(),
            op: ReduceOperation::Sum,
        });
        rank.exchange(d, sum, &packed, &own, Report::default())?;
        return Ok(own);
    }

    // The squared norm of each piece, 0 for those of other ranks, or None if
    // one of this rank's is nonfinite.
    pub(crate) fn squares(
        &self,
        d: &mut Dispatch,
        rank: &Rank,
        gradient: &TensorHandle,
    ) -> io::Result<Option<Vec<f64>>> {
        let own = d.squares(gradient, &self.spans)?;
        let own = d.read_phase(&[own])?;
        return Ok(own.map(|own| {
            let mut squares = vec![0.0; self.shares.pieces.len()];
            for (i, square) in self.shares.owned(rank.index).into_iter().zip(own) {
                squares[i] = f64::from(square);
            }
            squares
        }));
    }

    // Applies step `step` to this rank's share, from its chunk of the gradient
    // and the squared norm `total` of the whole, then makes the master whole
    // again. Returns the largest drift of a matrix on any rank. A failure
    // leaves the state unusable.
    pub(crate) fn update(
        &self,
        d: &mut Dispatch,
        layout: &V2Layout,
        rank: &Rank,
        gradient: &TensorHandle,
        total: f32,
        step: u32,
        [hidden, policy, other]: [f32; 3],
    ) -> io::Result<f32> {
        let total = d.upload(vec![total])?;
        let radius = self
            .matrices
            .as_ref()
            .map(|spans| d.squares(&self.master, spans))
            .transpose()?;
        for group in layout.hidden_groups() {
            let own = share(group.count, rank.index, rank.ranks);
            if own.is_empty() {
                continue;
            }
            let n = group.i.strict_mul(group.o);
            let start = group.start.strict_add(own.start.strict_mul(n));
            let len = own.len().strict_mul(n);
            let at = self.shares.position(rank.index, start)?;
            let g = d.view::<f32>(gradient, at, len)?;
            let m = d.view::<f32>(&self.first, start, len)?;
            let w = d.view::<f32>(&self.master, start, len)?;
            let shape = (group.i, group.o, own.len());
            // On the sphere decay is a first-order no-op (HyperP, arXiv 2603.28743).
            d.muon([&g, &m, &w], &total, shape, hidden, 0.0)?;
            // Frees this shape's products before the next shape needs its own.
            d.sync_writes()?;
        }
        let tail = &self.shares.tails[rank.index];
        if !tail.is_empty() {
            let first = layout.tail_range().start;
            let at = self.shares.position(rank.index, tail.start)?;
            let g = d.view::<f32>(gradient, at, tail.len())?;
            let m = d.view::<f32>(&self.first, tail.start, tail.len())?;
            let v = d.view::<f32>(&self.second, tail.start.strict_sub(first), tail.len())?;
            let w = d.view::<f32>(&self.master, tail.start, tail.len())?;
            let end = first.strict_add(layout.config.width.strict_mul(policy::WIDTH));
            let n = policy_part(end, tail);
            let rates = [policy, other, other];
            d.adam([&g, &m, &v, &w], &total, step, n, [0, 0], rates)?;
            d.sync_writes()?;
        }
        let mut drifts = Vec::new();
        if let Some((spans, radius)) = self.matrices.as_ref().zip(radius) {
            let drift = d.zeros(radius.shape()[0])?;
            d.sphere(&self.master, spans, &radius, &drift)?;
            drifts.push(drift);
        }
        // Checked before the exchange carries a failure to every copy.
        let drifts = d.read_phase(&drifts)?.ok_or(ErrorKind::InvalidData)?;
        let report = Report {
            drift: drifts.into_iter().fold(0.0, f32::max),
            ..Report::default()
        };
        let report = unite(d, rank, &self.master, &self.shares.ranges, report)?;
        return Ok(report.drift);
    }

    // Makes the moments whole on every rank, as a save needs them.
    pub(crate) fn gather(
        &self,
        d: &mut Dispatch,
        layout: &V2Layout,
        rank: &Rank,
    ) -> io::Result<()> {
        unite(d, rank, &self.first, &self.shares.ranges, Report::default())?;
        let first = layout.tail_range().start;
        let tails = self.shares.tails.iter().map(|tail| {
            let [start, end] = [tail.start, tail.end].map(|x| x.strict_sub(first));
            let own = (start < end).then_some(start..end);
            own.into_iter().collect()
        });
        let tails = tails.collect::<Vec<_>>();
        unite(d, rank, &self.second, &tails, Report::default())?;
        return Ok(());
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

#[cube(launch, no_contraction)]
fn copy(input: &[f32], out: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < out.len() {
        out[i] = input[i];
    }
}

fn copy_range(
    d: &mut Dispatch,
    from: (&TensorHandle, usize),
    to: (&TensorHandle, usize),
    n: usize,
) -> io::Result<()> {
    let input = d.view::<f32>(from.0, from.1, n)?;
    let out = d.view::<f32>(to.0, to.1, n)?;
    d.write(&out);
    copy::launch(
        &d.client,
        grid(n.div_ceil(UNITS))?,
        CubeDim::new_1d(threads(UNITS)),
        arg(&input),
        arg(&out),
    );
    return Ok(());
}

// Lays `ranges` of `values` one after another from element `at` of `packed`.
fn pack(
    d: &mut Dispatch,
    values: &TensorHandle,
    ranges: &[Range<usize>],
    packed: &TensorHandle,
    mut at: usize,
) -> io::Result<()> {
    for range in ranges {
        copy_range(d, (values, range.start), (packed, at), range.len())?;
        at = at.strict_add(range.len());
    }
    return Ok(());
}

// Gives every rank the ranges of `values` that the others own, and joins their
// reports. What a rank doesn't own is overwritten and never read. Only copies:
// any number of ranks ends with the same bits. The padding behind a short
// share stays in the chunks.
fn unite(
    d: &mut Dispatch,
    rank: &Rank,
    values: &TensorHandle,
    ranges: &[Vec<Range<usize>>],
    report: Report,
) -> io::Result<Report> {
    if rank.ranks == 1 {
        return Ok(report);
    }
    let n = chunk(ranges);
    let own = d.empty::<f32>(n)?;
    pack(d, values, &ranges[rank.index], &own, 0)?;
    let all = d.empty::<f32>(n.strict_mul(rank.ranks))?;
    let report = rank.exchange(d, Exchange::AllGather, &own, &all, report)?;
    for (index, (start, ranges)) in (0..).step_by(n).zip(ranges).enumerate() {
        let mut at = start;
        for range in ranges.iter().filter(|_| index != rank.index) {
            copy_range(d, (&all, at), (values, range.start), range.len())?;
            at = at.strict_add(range.len());
        }
    }
    d.sync_writes()?;
    return Ok(report);
}

#[cfg(test)]
mod test_support {
    use super::*;

    impl State {
        // NaN in every moment that another rank owns.
        pub(crate) fn poison(
            &mut self,
            d: &mut Dispatch,
            layout: &V2Layout,
            rank: &Rank,
        ) -> io::Result<()> {
            let mut first = vec![f32::NAN; layout.values];
            let saved = d.read_values(&self.first)?;
            for range in &self.shares.ranges[rank.index] {
                first[range.clone()].copy_from_slice(&saved[range.clone()]);
            }
            let start = layout.tail_range().start;
            let own = &self.shares.tails[rank.index];
            let own = own.start - start..own.end - start;
            let mut second = vec![f32::NAN; layout.tail_range().len()];
            let saved = d.read_values(&self.second)?;
            second[own.clone()].copy_from_slice(&saved[own]);
            self.first = d.upload(first)?;
            self.second = d.upload(second)?;
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::v2::V2Config;

    #[test]
    fn every_value_has_one_owner() {
        let main = V2Config::main_1024();
        let gab = V2Config {
            use_gab: true,
            ..main
        };
        // Two matrices of the rarer shapes.
        let small = V2Config {
            width: 128,
            blocks: 2,
            mlp: 256,
            heads: 2,
            ..main
        };
        for config in [main, gab, small] {
            let layout = V2Layout::new(&config).unwrap();
            let tail = layout.tail_range();
            let one = Shares::new(&layout, 1);
            assert_eq!(one.ranges[0], std::slice::from_ref(&(0..layout.values)));
            for ranks in [1usize, 2, 4, 6, 8] {
                let case = format!("{config:?}, {ranks} ranks");
                let shares = Shares::new(&layout, ranks);
                assert_eq!(shares.pieces, one.pieces, "{case}");
                let mut own = shares.ranges.concat();
                own.sort_unstable_by_key(|range| range.start);
                let mut end = 0;
                for range in own {
                    assert_eq!(range.start, end, "{case}");
                    assert!(range.start.is_multiple_of(128), "{case}");
                    end = range.end;
                }
                assert_eq!(end, layout.values, "{case}");
                let mut end = tail.start;
                for part in shares.tails.iter().filter(|part| !part.is_empty()) {
                    assert_eq!(part.start, end, "{case}");
                    end = part.end;
                }
                assert_eq!(end, tail.end, "{case}");
                // The padding that whole matrices leave at full size: 7.9% on 6 GPUs
                // without the dynamic bias, whose tail levels every case.
                if config.width == 1024 {
                    let padded = chunk(&shares.ranges).strict_mul(ranks);
                    assert!(padded * 100 <= layout.values * 108, "{case}: {padded}");
                }
            }
        }
    }

    #[test]
    fn positions_follow_the_chunk() {
        let layout = V2Layout::new(&V2Config::main_1024()).unwrap();
        let shares = Shares::new(&layout, 8);
        for (rank, ranges) in shares.ranges.iter().enumerate() {
            let mut at = 0;
            for range in ranges {
                assert_eq!(shares.position(rank, range.start).unwrap(), at);
                let last = shares.position(rank, range.end - 1).unwrap();
                at += range.len();
                assert_eq!(last, at - 1);
            }
        }
        assert!(shares.position(1, 0).is_err());
    }

    #[test]
    fn policy_parts() {
        for (end, tail, expected) in [
            (100, 40..200, 60),
            (100, 40..80, 40),
            (100, 80..160, 20),
            (100, 100..160, 0),
            (100, 120..160, 0),
        ] {
            assert_eq!(policy_part(end, &tail), expected, "{end} {tail:?}");
        }
    }

    #[test]
    fn lowers_copy_to_sm80() {
        use crate::test_support::{BUFFER, compile, setup};
        let (settings, device, target) = setup(threads(UNITS));
        let kernel = copy::Copy::new(settings, device, target, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[BufferIOAttr::ReadOnly, BufferIOAttr::WriteOnly],
        );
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
