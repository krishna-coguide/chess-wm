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
#[derive(Clone)]
pub(super) struct Sample {
    pub(super) game: Game,
    pub(super) roots: Vec<Root>,
}

// One kept root: a target on every legal cell summing to one, the anchor's
// renormalized top-16 legal cells, the played cell and its outcome advantage.
#[derive(Clone)]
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
    let (_, _, losses) = diag.exits.last().expect("the deepest exit is weighted");
    let (raw, _) = diag.soft.last().expect("soft passes report raw scores");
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
    let mut values = Vec::new();
    for sample in games {
        // Reader ranges need each game's asks in slot order.
        if !sample.roots.is_sorted_by_key(|root| root.slot) {
            return Err(ErrorKind::InvalidInput.into());
        }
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
            let pull = knobs.pg_weight * root.advantage;
            let at = |cell: u32| {
                let cell = usize::try_from(cell).expect("u32 fits in usize");
                row.strict_mul(MOVE_COUNT).strict_add(cell)
            };
            let target = root.target.iter().map(|&(cell, p)| (at(cell), p));
            let reference = root.reference.iter();
            let reference = reference.map(|&(cell, p)| (at(cell), knobs.kl_beta * p));
            soft.q.extend(target.chain(reference));
            soft.q.push((at(root.played), pull));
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
        mut model: Model<Projection>,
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
        if learner.lg == Lg::Open && (drifted || skips.strict_mul(100) > SKIP_WINDOW) {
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
        // The learner's optimizer step: counted from zero after a momentum reset.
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
// momentum and Adam moments start at zero at step zero, else as saved.
pub(super) fn read_learner(
    d: &mut Dispatch,
    state: &Path,
    reset_momentum: bool,
) -> io::Result<(Learner, Model<Projection>)> {
    let (header, mut values) = checkpoint::read_state(state)?;
    // Zero moments restart Adam's bias correction at step one.
    let mut step = header.step;
    if reset_momentum {
        values[super::model::layout(d.size).values..].fill(0.0);
        step = 0;
    }
    let (training, model) = read_training(d, step, Some(values))?;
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

#[cfg(test)]
mod live_tests {
    use super::super::live_tests::check;
    use super::super::model::Size;
    use super::super::{BATCH_ROOTS, deepest, read_batch};
    use super::*;
    use std::fmt::Write;

    // Plies of a game that never repeats a position five times: the knights
    // return together only every 40 plies (live_tests.rs::time_xl_updates).
    fn line(plies: usize) -> String {
        let mut game = String::from("f2f3 d7d5 g2g4 e7e5");
        let white = "b1a3 a3c4 c4e3 e3g2 g2f4 f4d3 d3f2 f2e4 e4c3 c3b1";
        let black = "b8a6 a6c5 c5d7 d7b8";
        let pairs = white.split(' ').cycle().zip(black.split(' ').cycle());
        for (w, b) in pairs.take(plies.strict_sub(4) / 2) {
            write!(game, " {w} {b}").unwrap();
        }
        game.push('\n');
        return game;
    }

    fn values(
        d: &mut Dispatch,
        training: &Training,
        model: &Model<Projection>,
        passes: Vec<Batch>,
        exits: &[u32],
    ) -> Vec<f32> {
        let (gradient, ..) = d
            .read_accumulation(training, model, passes, 3, exits)
            .unwrap()
            .expect("finite passes");
        return d.read_values(&gradient.values).unwrap();
    }

    fn same(a: &[f32], b: &[f32]) {
        assert_eq!(a.len(), b.len());
        assert!(a.iter().any(|&x| x != 0.0));
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "{i}");
        }
    }

    // Every slot asking, in slot order, is the contiguous training pass:
    // the reader ranges equal [k, game end), so all four exits' gradients
    // match bit for bit.
    #[test]
    #[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
    fn identity_asks() {
        check(|d| {
            if d.size == Size::Pilot {
                return;
            }
            let (training, model) = read_training(d, 0, None).unwrap();
            let games = "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6\nd2d4 d7d5 c2c4\ng1f3 g8f6 c2c4 e7e6 b1c3\n";
            let batch = |asks: bool| {
                let mut batch = read_batch(&mut games.as_bytes(), &mut None, 3, BATCH_ROOTS)
                    .unwrap()
                    .unwrap();
                if asks {
                    batch.asks = (0..u32::try_from(batch.targets.len()).unwrap()).collect();
                }
                batch
            };
            let plain = values(d, &training, &model, vec![batch(false)], &EXITS);
            let asked = values(d, &training, &model, vec![batch(true)], &EXITS);
            same(&plain, &asked);
        });
    }

    // Eight passes of 1,024 moves: q one-hot at the played cell with c = s = 1
    // gives the cross-entropy gradient bit for bit, both normalized by the
    // update's 8,192 moves.
    #[test]
    #[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
    fn soft_targets_match_cross_entropy() {
        check(|d| {
            if d.size == Size::Pilot {
                return;
            }
            let (training, model) = read_training(d, 0, None).unwrap();
            // 8 passes of 128 rows fit the 32 GB card; the divisor is the same at any size.
            let games = line(16).repeat(8);
            let passes = |soft: bool| {
                (0..8)
                    .map(|_| {
                        let mut batch =
                            read_batch(&mut games.as_bytes(), &mut None, 8, BATCH_ROOTS)
                                .unwrap()
                                .unwrap();
                        let n = batch.targets.len();
                        assert_eq!(n, 128);
                        if soft {
                            let q = (0..).zip(&batch.targets).map(|(row, &cell)| {
                                (row * MOVE_COUNT + usize::try_from(cell).unwrap(), 1.0)
                            });
                            let q = q.collect();
                            batch.soft = Some(Soft {
                                q,
                                scales: vec![vec![1.0; n.strict_mul(2)]; EXITS.len()],
                                roots: (0..u32::try_from(n).unwrap()).collect(),
                                cells: batch.targets.clone(),
                            });
                        }
                        batch
                    })
                    .collect::<Vec<_>>()
            };
            let exits = deepest(EXITS.len());
            let plain = values(d, &training, &model, passes(false), &exits);
            let soft = values(d, &training, &model, passes(true), &exits);
            same(&plain, &soft);
        });
    }

    // Uniform targets on every legal cell, the first 16 as the anchor.
    fn samples(games: usize, plies: usize) -> Vec<Sample> {
        return (0..games)
            .map(|_| {
                let mut game = game::initial();
                let mut roots = Vec::new();
                for (slot, text) in (0u32..).zip(line(plies).trim_end().split(' ')) {
                    let legal = game::legal_cells(&game);
                    let cell = |&(_, c): &(game::Move, usize)| u32::try_from(c).unwrap();
                    let share = |n: usize| 1.0 / f32::from(u16::try_from(n).unwrap());
                    let target = legal.iter().map(|m| (cell(m), share(legal.len())));
                    let anchor = legal.len().min(16);
                    let reference = legal[..anchor].iter().map(|m| (cell(m), share(anchor)));
                    let mv = game::parse_uci(&game, text).unwrap();
                    let played = game::play(&mut game, mv).unwrap();
                    if slot % 2 == 0 {
                        roots.push(Root {
                            slot,
                            target: target.collect(),
                            reference: reference.collect(),
                            played: u32::try_from(played).unwrap(),
                            advantage: if slot % 4 == 0 { 0.5 } else { -0.5 },
                            reversal: slot % 3 == 0,
                        });
                    }
                }
                Sample { game, roots }
            })
            .collect();
    }

    // The seed model saved, loaded with fresh moments and updated once over
    // two passes of at most 64 rows; then the save reads back as masters.
    #[test]
    #[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
    fn rl_update_round_trip() {
        check(|d| {
            if d.size == Size::Pilot {
                return;
            }
            let root = std::env::temp_dir().join(format!("rl_update-{}", std::process::id()));
            if root.try_exists().unwrap() {
                fs::remove_dir_all(&root).unwrap();
            }
            fs::create_dir(&root).unwrap();
            let (training, model) = read_training(d, 0, None).unwrap();
            let header = Header {
                roots: 64,
                moves: 80,
                step: 0,
                multiplier: 1.0,
                depths: vec![30, 25, 25, 20],
            };
            let seed = learner(d, training, &model, header).unwrap();
            d.write_rl_save(&seed, &root.join("seed")).unwrap();
            drop((seed, model));
            let (mut learner, model) = read_learner(d, &root.join("seed/state"), true).unwrap();
            let knobs = Learn {
                pass: 64,
                multiplier: 0.1,
                pg_weight: 0.15,
                kl_beta: 0.01,
                lg_after: 0,
            };
            let (model, report) = d
                .read_rl_update(&mut learner, model, samples(4, 40), &knobs)
                .unwrap();
            println!(
                "rows={} target_ce={} kl_anchor={} entropy={:?} norm={} flip_pct={} visit_rms={} lg={}",
                report.rows,
                report.target_ce,
                report.kl_anchor,
                report.entropy,
                report.norm,
                report.flip_pct,
                report.visit_rms,
                report.lg_state.as_str()
            );
            assert_eq!(report.rows, 80);
            assert!(!report.skipped);
            assert!(report.target_ce.is_finite() && report.target_ce > 0.0);
            assert!(report.kl_anchor.is_finite());
            assert!(report.entropy.iter().all(|h| h.is_finite() && *h > 0.0));
            assert!(report.norm.is_finite() && report.norm > 0.0);
            assert!(report.flip_pct > 0.0 && report.flip_pct <= 100.0);
            assert!(report.lg_state != Lg::Frozen);
            drop(model);
            let dir = root.join("one");
            d.write_rl_save(&learner, &dir).unwrap();
            let again = d.write_rl_save(&learner, &dir).unwrap_err();
            assert_eq!(again.kind(), ErrorKind::AlreadyExists);
            let (masters, visits, roots, step, _) =
                checkpoint::read_masters(&dir.join("state")).unwrap();
            assert_eq!((visits, roots, step), (4, 64, 1));
            same(&masters, &d.read_values(&learner.training.master).unwrap());
            fs::remove_dir_all(&root).unwrap();
        });
    }
}
