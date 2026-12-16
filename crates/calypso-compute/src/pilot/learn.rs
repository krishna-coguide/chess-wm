use super::checkpoint::{self, Header, Progress};
use super::dispatch::{Dispatch, Projection, arg, grid, input, threads};
use super::model::Model;
use super::run::write_file;
use super::{Batch, Diagnostics, Soft, Training, push_slots, qk_clips, read_training};
use crate::expansion::UNITS;
use crate::rows::cube_sum;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use game::{Game, MOVE_COUNT};
use std::collections::VecDeque;
use std::fs::{self, File};
use std::io::{self, ErrorKind};
use std::path::Path;

// One finished game and its kept roots, in slot order (docs: stage2-design.md).
pub(super) struct Sample {
    pub(super) game: Game,
    pub(super) roots: Vec<Root>,
}

// One kept root: a target on every legal cell summing to one, the anchor's
// renormalized top-16 legal cells, the played cell and its outcome advantage.
pub(super) struct Root {
    pub(super) slot: u32,
    pub(super) target: Vec<(u32, f32)>,
    pub(super) reference: Vec<(u32, f32)>,
    pub(super) played: u32,
    pub(super) advantage: f32,
    pub(super) reversal: bool,
}

// Learner knobs (stage2-design.md, knobs): at most `pass` rows per pass,
// the Muon and Adam rate multiplier, the outcome weight w, the anchor weight
// beta, and the applied updates before the later visit vectors learn.
pub(super) struct Learn {
    pub(super) pass: usize,
    pub(super) multiplier: f64,
    pub(super) pg_weight: f32,
    pub(super) kl_beta: f32,
    pub(super) lg_after: u32,
}

// The later visit vectors' state: frozen until `lg_after` updates, then
// open, and refrozen for good by the guard (flag 4).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Lg {
    Frozen,
    Open,
    Refrozen,
}

impl Lg {
    pub(super) const fn as_str(self) -> &'static str {
        return match self {
            Self::Frozen => "frozen",
            Self::Open => "open",
            Self::Refrozen => "refrozen",
        };
    }
}

// One update: its rows; at the deepest exit the mean target cross-entropy
// Σ π'(lse − z) and forward KL Σ π_ref (log π_ref − log p) in nats; each
// exit's mean entropy in visit order; the pre-clip gradient norm; the
// percent of packed weight codes changed; the RMS of the later visit
// vectors after it and the LG state. A vetoed (nonfinite) pass measures
// nothing: its loss statistics and norm are NaN.
pub(super) struct LearnReport {
    pub(super) rows: usize,
    pub(super) target_ce: f64,
    pub(super) kl_anchor: f64,
    pub(super) entropy: [f64; 4],
    pub(super) norm: f32,
    pub(super) skipped: bool,
    pub(super) flip_pct: f64,
    pub(super) visit_rms: f64,
    pub(super) lg_state: Lg,
}

// The loaded header is written back with the current step.
pub(super) struct Learner {
    pub(super) training: Training,
    header: Header,
    start: u32,
    attempts: u32,
    norms: VecDeque<f32>,
    skips: VecDeque<bool>,
    lg: Lg,
    visit_start: f64,
    packs: Vec<TensorHandle>,
    drift: TensorHandle,
}

// Every update trains all four exits; each row carries its exit shares.
const EXITS: [u32; 4] = [1, 1, 1, 1];
// MuonH's QK-Clip threshold on the largest |Q·K|/8.
const QK_CLIP: f32 = 700.0;
// SKIPNORM: after SKIP_WARMUP applied updates, skip an update whose norm
// exceeds SKIP_FACTOR times the median of the last NORMS applied norms.
const SKIP_FACTOR: f32 = 5.0;
const NORMS: usize = 50;
const SKIP_WARMUP: usize = 20;
// An open LG trains the later visit vectors at LG_RATE of the other Adam
// rate. It refreezes when their RMS leaves LG_DRIFT of its value at load or
// more than 1% of the last SKIP_WINDOW updates skipped.
const LG_RATE: f32 = 0.1;
const LG_DRIFT: f64 = 0.25;
const SKIP_WINDOW: usize = 100;
// Each row's π' and π_ref probabilities, in packed order.
type Reported = Vec<(Vec<f32>, Vec<f32>)>;

// Partial flip counts per launch, each below 2^24 codes so FP32 adds exactly.
const FLIP_CUBES: usize = 1024;

// Each exit's share of a row's loss in visit order: 30/25/25/20, or
// 15/20/30/35 for a reversal root.
fn exit_shares(reversal: bool) -> [f32; 4] {
    let weights = if reversal {
        [15u8, 20, 30, 35]
    } else {
        [30, 25, 25, 20]
    };
    return weights.map(|w| f32::from(w) / 100.0);
}

// SKIPNORM's cap once warm: SKIP_FACTOR times the median applied norm.
fn skip_cap(norms: &VecDeque<f32>) -> Option<f32> {
    if norms.len() < SKIP_WARMUP {
        return None;
    }
    let mut sorted = norms.iter().copied().collect::<Vec<_>>();
    sorted.sort_unstable_by(f32::total_cmp);
    let half = sorted.len() / 2;
    let median = if sorted.len().is_multiple_of(2) {
        sorted[half.strict_sub(1)].midpoint(sorted[half])
    } else {
        sorted[half]
    };
    return Some(SKIP_FACTOR * median);
}

// RMS of the visit vector rows after the first, which LG trains.
fn visit_rms(visits: &[f32], width: usize) -> f64 {
    let later = &visits[width..];
    let squares = later.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
    let n = u32::try_from(later.len()).expect("visit vectors fit in u32");
    return (squares / f64::from(n)).sqrt();
}

// Both orientations' packed codes of every natively packed projection.
fn packs(model: &Model<Projection>) -> Vec<TensorHandle> {
    let blocks = model
        .prepare
        .iter()
        .chain(&model.middle)
        .chain(&model.finish);
    return blocks
        .flat_map(|b| [&b.read.q, &b.read.k, &b.read.v, &b.read.o, &b.up, &b.down])
        .flat_map(Projection::codes)
        .collect();
}

// Changed 4-bit codes between two packs, eight per word: cube c adds its
// count to slot c of `counts`, accumulating across launches.
#[cube(launch)]
fn flips(old: &[u32], new: &[u32], counts: &mut [f32]) {
    let mut changed = 0u32;
    let mut i = ABSOLUTE_POS;
    while i < old.len() {
        let x = old[i] ^ new[i];
        #[unroll]
        for k in 0..8u32 {
            changed += select((x >> (4 * k)) & 15 != 0, 1u32, 0u32);
        }
        i += CUBE_COUNT * UNITS;
    }
    let total = cube_sum(f32::cast_from(changed), UNITS);
    if UNIT_POS == 0 {
        counts[CUBE_POS] += total;
    }
}

// The cross-entropy to π', and KL from the anchor to the scores, summed over
// the rows of the deepest exit, from each row's loss lse − z(played) and its
// raw scores at [played, target cells, reference cells].
fn targets_and_anchor(diag: &Diagnostics, rows: &[(Vec<f32>, Vec<f32>)]) -> (f64, f64) {
    let (Some((_, _, losses)), Some((raw, _))) = (diag.exits.last(), diag.soft.last()) else {
        return (0.0, 0.0);
    };
    let mut at = 0usize;
    let (mut ce, mut kl) = (0.0, 0.0);
    for ((target, reference), &loss) in rows.iter().zip(losses) {
        let z = |i: usize| f64::from(raw[at.strict_add(i)]);
        let lse = f64::from(loss) + z(0);
        let terms = (1..).zip(target);
        ce += terms
            .map(|(i, &p)| f64::from(p) * (lse - z(i)))
            .sum::<f64>();
        let terms = (target.len().strict_add(1)..).zip(reference);
        let terms = terms.filter(|&(_, &r)| r > 0.0);
        kl += terms
            .map(|(i, &r)| f64::from(r) * (f64::from(r).ln() - z(i) + lse))
            .sum::<f64>();
        at = at
            .strict_add(target.len())
            .strict_add(reference.len())
            .strict_add(1);
    }
    return (ce, kl);
}

// One pass of whole games: every slot of each game is history, only its
// kept roots ask. q = π' + β·π_ref + w·A·onehot(played), c = 1 + β + w·A
// (stage2-design.md). Returns the batch and each row's π' and π_ref values.
fn pass(games: Vec<Sample>, knobs: &Learn) -> io::Result<(Batch, Reported)> {
    let index = |i: usize| u32::try_from(i).expect("batch slots and game indices fit in u32");
    let rows = games
        .iter()
        .map(|s| s.roots.len())
        .fold(0, usize::strict_add);
    let mut batch = Batch {
        games: games.len(),
        features: Vec::new(),
        absolute: Vec::new(),
        bounds: Vec::new(),
        events: Vec::new(),
        targets: Vec::new(),
        asks: Vec::new(),
        soft: None,
    };
    let mut soft = Soft {
        q: Vec::new(),
        scales: vec![Vec::new(); EXITS.len()],
        roots: Vec::new(),
        cells: Vec::new(),
    };
    soft.q.try_reserve(rows.strict_mul(MOVE_COUNT))?;
    soft.q.resize(rows.strict_mul(MOVE_COUNT), 0.0);
    let mut values = Vec::new();
    for sample in games {
        let start = batch.bounds.len() / 2;
        let (_, earlier) = sample
            .game
            .events
            .split_last()
            .ok_or(ErrorKind::InvalidInput)?;
        push_slots(&mut batch, earlier);
        for root in sample.roots {
            let row = batch.targets.len();
            let slot = usize::try_from(root.slot).expect("u32 fits in usize");
            let squares = game::slot_rows(&sample.game, slot).ok_or(ErrorKind::InvalidInput)?;
            batch.asks.push(index(start.strict_add(slot)));
            for square in squares {
                batch.absolute.push(index(square.absolute));
                batch.features.extend(square.features);
            }
            batch.targets.push(root.played);
            let q = &mut soft.q[row.strict_mul(MOVE_COUNT)..][..MOVE_COUNT];
            let pull = knobs.pg_weight * root.advantage;
            for &(cell, p) in &root.target {
                q[usize::try_from(cell).expect("u32 fits in usize")] += p;
            }
            for &(cell, p) in &root.reference {
                q[usize::try_from(cell).expect("u32 fits in usize")] += knobs.kl_beta * p;
            }
            q[usize::try_from(root.played).expect("u32 fits in usize")] += pull;
            let c = 1.0 + knobs.kl_beta + pull;
            for (scales, share) in soft.scales.iter_mut().zip(exit_shares(root.reversal)) {
                scales.extend([c, share]);
            }
            let cells = std::iter::once(root.played)
                .chain(root.target.iter().map(|&(cell, _)| cell))
                .chain(root.reference.iter().map(|&(cell, _)| cell))
                .collect::<Vec<_>>();
            soft.roots
                .extend(std::iter::repeat_n(index(row), cells.len()));
            soft.cells.extend(cells);
            let probabilities = |cells: &[(u32, f32)]| cells.iter().map(|&(_, p)| p).collect();
            values.push((probabilities(&root.target), probabilities(&root.reference)));
        }
    }
    batch.soft = Some(soft);
    return Ok((batch, values));
}

impl Dispatch {
    // Percent of packed 4-bit weight codes that differ between two models'
    // packs, in the same order.
    fn read_flips(&mut self, old: &[TensorHandle], new: &[TensorHandle]) -> io::Result<f64> {
        let counts = self.zeros(FLIP_CUBES)?;
        for (a, b) in old.iter().zip(new) {
            flips::launch(
                &self.client,
                grid(FLIP_CUBES)?,
                CubeDim::new_1d(threads(UNITS)),
                arg(a),
                input::<u32>(b, a.shape()[0])?,
                arg(&counts),
            );
        }
        let changed = self.read_values(&counts)?.into_iter().map(f64::from);
        let words = old.iter().map(|a| a.shape()[0]).fold(0, usize::strict_add);
        let codes = u32::try_from(words.strict_mul(8)).map_err(io::Error::other)?;
        return Ok(100.0 * changed.sum::<f64>() / f64::from(codes));
    }

    fn read_visit_rms(&self, model: &Model<Projection>) -> io::Result<f64> {
        let (d, ..) = self.size.shape();
        return Ok(visit_rms(&self.read_values(&model.visits)?, d));
    }

    // One RL update over finished games (stage2-design.md, 2-1 Learner): each
    // game is packed once with its kept roots asking, in passes of at most
    // `knobs.pass` rows, normalized by the update's rows. Then MuonH (Muon,
    // sphere, QK-Clip) at `knobs.multiplier`, unless SKIPNORM or a veto skips
    // it; a skipped update returns the model unchanged.
    pub(super) fn read_rl_update(
        &mut self,
        learner: &mut Learner,
        model: Model<Projection>,
        samples: Vec<Sample>,
        knobs: &Learn,
    ) -> io::Result<(Model<Projection>, LearnReport)> {
        let mut groups: Vec<(Vec<Sample>, usize)> = Vec::new();
        for sample in samples.into_iter().filter(|s| !s.roots.is_empty()) {
            let n = sample.roots.len();
            match groups.last_mut() {
                Some((games, rows)) if rows.strict_add(n) <= knobs.pass => {
                    games.push(sample);
                    *rows = rows.strict_add(n);
                }
                _ => groups.push((vec![sample], n)),
            }
        }
        let mut passes = Vec::new();
        let mut values = Vec::new();
        for (games, _) in groups {
            let (batch, rows) = pass(games, knobs)?;
            passes.push(batch);
            values.extend(rows);
        }
        learner.attempts = learner.attempts.strict_add(1);
        let applied = learner.training.step.strict_sub(learner.start);
        if learner.lg == Lg::Frozen && applied >= knobs.lg_after {
            learner.lg = Lg::Open;
        }
        let outcome =
            self.read_accumulation(&learner.training, &model, passes, learner.attempts, &EXITS)?;
        let mut report = LearnReport {
            rows: values.len(),
            target_ce: f64::NAN,
            kl_anchor: f64::NAN,
            entropy: [f64::NAN; 4],
            norm: f32::NAN,
            skipped: true,
            flip_pct: 0.0,
            visit_rms: 0.0,
            lg_state: learner.lg,
        };
        let mut model = model;
        if let Some((gradient, _, norm, _, diag)) = outcome {
            let n = f64::from(u32::try_from(values.len()).map_err(io::Error::other)?);
            let (ce, kl) = targets_and_anchor(&diag, &values);
            report.target_ce = ce / n;
            report.kl_anchor = kl / n;
            for (mean, (_, entropy)) in report.entropy.iter_mut().zip(&diag.soft) {
                *mean = entropy.iter().map(|&h| f64::from(h)).sum::<f64>() / n;
            }
            report.norm = norm;
            report.skipped = skip_cap(&learner.norms).is_some_and(|cap| norm > cap);
            if !report.skipped {
                drop(model);
                let clips = qk_clips(&diag.peaks, self.size, QK_CLIP);
                let rate = if learner.lg == Lg::Open { LG_RATE } else { 0.0 };
                let drift = Some(&learner.drift);
                let multiplier = knobs.multiplier;
                let training = &mut learner.training;
                model =
                    self.read_update(training, gradient, 1.0, multiplier, &clips, drift, rate)?;
                let packs = packs(&model);
                report.flip_pct = self.read_flips(&learner.packs, &packs)?;
                learner.packs = packs;
                if learner.norms.len() == NORMS {
                    learner.norms.pop_front();
                }
                learner.norms.push_back(norm);
            }
        }
        if learner.skips.len() == SKIP_WINDOW {
            learner.skips.pop_front();
        }
        learner.skips.push_back(report.skipped);
        report.visit_rms = self.read_visit_rms(&model)?;
        let skips = learner.skips.iter().filter(|&&s| s).count();
        let drifted =
            (report.visit_rms - learner.visit_start).abs() > LG_DRIFT * learner.visit_start;
        if learner.lg == Lg::Open && (drifted || skips.strict_mul(100) > learner.skips.len()) {
            learner.lg = Lg::Refrozen;
        }
        report.lg_state = learner.lg;
        return Ok((model, report));
    }

    // A v5 state in the new directory `dir`, as `train xl` saves it: the
    // loaded header with this step and the three FP32 slabs.
    pub(super) fn write_rl_save(&mut self, learner: &Learner, dir: &Path) -> io::Result<()> {
        fs::create_dir(dir)?;
        let t = &learner.training;
        let h = &learner.header;
        write_file(&dir.join("state"), |out| {
            let p = Progress::default();
            p.write_header(out, h.roots, h.moves, h.multiplier, t.step, &h.depths)?;
            for slab in [&t.master, &t.first, &t.second] {
                checkpoint::write_values(out, &self.read_values(slab)?)?;
            }
            Ok(())
        })?;
        return File::open(dir)?.sync_all();
    }
}

fn learner(
    d: &mut Dispatch,
    training: Training,
    model: &Model<Projection>,
    header: Header,
) -> io::Result<Learner> {
    let matrices = training.layout.hidden.iter().map(|h| h.2).sum::<usize>();
    return Ok(Learner {
        start: training.step,
        attempts: training.step,
        training,
        header,
        norms: VecDeque::new(),
        skips: VecDeque::new(),
        lg: Lg::Frozen,
        visit_start: d.read_visit_rms(model)?,
        packs: packs(model),
        drift: d.zeros(matrices)?,
    });
}

// An XL state (v2 to v5) as learner masters. With `reset_momentum` the Muon
// momentum and Adam moments start at zero, else as saved.
pub(super) fn read_learner(
    d: &mut Dispatch,
    state: &Path,
    reset_momentum: bool,
) -> io::Result<(Learner, Model<Projection>)> {
    let (header, mut values) = checkpoint::read_state(state)?;
    if reset_momentum {
        values[super::model::layout(d.size).values..].fill(0.0);
    }
    let (training, model) = read_training(d, header.step, Some(values))?;
    let learner = learner(d, training, &model, header)?;
    return Ok((learner, model));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_weights() {
        for (reversal, expected) in [
            (false, [0.3f32, 0.25, 0.25, 0.2]),
            (true, [0.15, 0.2, 0.3, 0.35]),
        ] {
            let shares = exit_shares(reversal);
            assert_eq!(shares, expected, "{reversal}");
            let sum = shares.iter().sum::<f32>();
            assert!((sum - 1.0).abs() <= f32::EPSILON, "{reversal}: {sum}");
        }
    }

    #[test]
    fn lowers_flips_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadOnly, ReadWrite};

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = flips::Flips::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, ReadWrite],
        );
    }
}
