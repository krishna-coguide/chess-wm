//! RL Phase A driver (stage 2 design, 2-2): XL plays itself and Stockfish
//! from book openings in lock step. Undecided own-move roots get micro-tree
//! targets over a candidate set, or a verified Stockfish oracle move;
//! rows wait for their game's result, and one learner update runs per
//! `rows` kept rows.

use super::ladder::{leaf_values, read_book, uci_moves};
use super::learn::{Learn, LearnReport, Root, Sample, read_learner};
use super::probe::{self, Position};
use super::remote::{accept_workers, read_spread};
use super::selfplay::{DEPTHS, PLY_CAP, argmax, outcome, sample, splitmix};
use super::stockfish::{MAX_MULTIPV, score_cp};
use super::tree::{FOUR_PLY, TWO_PLY, choose, exact, top, values};
use super::*;
use game::{Game, Move, Outcome};
use std::collections::{HashMap, VecDeque};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::mpsc;

// A tree root whose top legal d1 probability is above this is nearly
// forced.
const FORCED: f64 = 0.97;
// A tree root value this far from ½ is decided; such roots keep at
// `keep_decided`. The T=4 leaf scale tops out at 0.3883 short of a mate.
const DECIDED: f64 = 0.38;
// An oracle root scored beyond this many centipawns either way short of a
// mate is decided.
const DECIDED_CP: u32 = 600;
// Anchor cells in a row's reference.
const REFERENCE: usize = 16;
// Decay of the outcome baselines, which start at ½.
const DECAY: f64 = 0.99;
// Book positions of the anchor KL probe, read every PROBE_EVERY updates.
const PROBE: usize = 1024;
const PROBE_EVERY: u32 = 25;
// The least Q gain of a* over the d1 argmax that the real-gap logs count:
// about 25-35 cp near equal on the T=4 scale.
const REAL_GAP: f64 = 0.015;
// Label batches out at once (async_label) before a step waits for the
// oldest. At run10 sizes an update is about six steps of about five
// seconds of labels each against a 28 s learner update, so eight keep
// Stockfish busy through it.
const LEAD: usize = 8;
// Jobs of a label batch per labeler call, so a call waits for one chunk at
// most.
const CHUNK: usize = 256;
const HEADER: &str = "update,wall_s,kept_rows,keep_frac,targets_per_h,target_ce,kl_16724,entropy_d1,entropy_d2,entropy_d3,entropy_d4,flip_pct,skipped,d4_vs_d1,d4_d1_disagree,visit_rms,lg_state,probe_kl,agree_d1,agree_d4,real_frac,real_agree_d4,decided_frac,grad_norm,t_reply_s,t_label_s,t_score_s,t_anchor_s,t_learn_s";

/// The value of a tree leaf for its side to move.
#[derive(Clone, Copy)]
pub enum Leaf {
    /// Stockfish `go depth 1`.
    NnueDepth1,
    /// Stockfish `go depth 2`.
    NnueDepth2,
    /// Own material quiescence.
    Material4,
}

impl Leaf {
    pub const ALL: [Self; 3] = [Self::NnueDepth1, Self::NnueDepth2, Self::Material4];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NnueDepth1 => "nnue-depth1",
            Self::NnueDepth2 => "nnue-depth2",
            Self::Material4 => "material4",
        }
    }

    pub fn from_str_value(value: &str) -> Option<Self> {
        return Self::ALL.into_iter().find(|leaf| leaf.as_str() == value);
    }
}

/// Knobs of `read_write_rl` (stage 2 design, 2-2 knobs).
pub struct RlKnobs {
    /// Start the learner with zero Muon momentum and Adam moments.
    pub reset_momentum: bool,
    /// Updates before the run stops; 0 is open.
    pub max_updates: u32,
    /// Live games.
    pub games: usize,
    /// Kept rows per update.
    pub rows: usize,
    /// Rows per learner pass.
    pub pass: usize,
    pub leaf: Leaf,
    /// Plies of the tree below each candidate move plus one: 2 or 4.
    pub tree_ply: usize,
    /// Share of roots of a 2-ply run that take the 4-ply tree.
    pub hard_ply4_frac: f64,
    /// Candidates by the d1 policy.
    pub k: usize,
    /// Inverse temperature η of the target over Q.
    pub eta: f64,
    /// Exponent w of π_t in the target over C: π_t^w·e^{ηQ}; 0 drops the
    /// prior.
    pub prior_weight: f64,
    /// Temperature of Calypso's moves; 0 plays the argmax.
    pub play_tau: f64,
    /// Searched roots play from π' at `play_tau` instead of the raw policy.
    pub play_target: bool,
    /// π' is one-hot on a*, the `tree::decide` pick over C with `margin`.
    pub hard_target: bool,
    /// Without `hard_target`, π' over C is e^{ηQ} with no prior and
    /// `off_eps` of the mass off C.
    pub q_listwise: bool,
    pub off_eps: f64,
    /// Q gain over the d1 argmax that the tree's a* needs to leave it,
    /// unless it mates.
    pub margin: f64,
    /// Above 0, Stockfish's move at these nodes replaces the tree as a*
    /// (`oracle`), and π' is one-hot on it as with `hard_target`.
    pub oracle_nodes: u64,
    /// Above 0, which needs `oracle_nodes`, Stockfish's best `multipv` lines at
    /// `oracle_nodes` replace the oracle move: π' over them is
    /// max(π_t, `multipv_eps`)^`multipv_alpha`·e^{(s − s_1)/`multipv_tau`}
    /// for scores s in centipawns and π_t of the playing exit, one-hot on
    /// its argmax with `multipv_hard`.
    pub multipv: u32,
    pub multipv_alpha: f64,
    pub multipv_eps: f64,
    pub multipv_tau: f64,
    pub multipv_hard: bool,
    /// With `oracle_nodes` and without `play_target`, Stockfish labels the
    /// roots on its own thread while generation and the learner go on; a
    /// game's sample waits for its labels. The rl.csv root counts land in
    /// the update a label arrives in, and t_label_s is the wait for labels.
    pub async_label: bool,
    /// Rows whose target is closer than this KL (nats) to π_t are dropped.
    pub min_kl: f64,
    /// Keep rate of decided roots.
    pub keep_decided: f64,
    /// Reversal roots weigh the exits 15/20/30/35 instead of 30/25/25/20.
    pub reversal_reweight: bool,
    pub pg_weight: f32,
    pub kl_beta: f32,
    pub mult: f64,
    pub lg_after: u32,
    /// Share of games against Stockfish.
    pub sf_share: f64,
    /// Stockfish's node counts, one drawn per game.
    pub sf_nodes: Vec<u64>,
    /// Stockfish processes, each with `sf_hash` MB of hash; a remote leaf
    /// worker must run its processes at the same hash.
    pub sf_hash: u32,
    pub pool: usize,
    /// The address to accept a remote leaf worker on (`remote.rs`) and the
    /// token it must send.
    pub worker: Option<(String, String)>,
    /// Updates between saves; 0 saves only at `max_updates`.
    pub save_every: u32,
    /// Batches each generation round trains on: the fresh one, then the
    /// `replay - 1` before it, one update each.
    pub replay: usize,
    /// Book openings held out of play at the front of the book.
    pub book_skip: usize,
    pub seed: u64,
}

// One request to the model side, beside its games and their legal cells.
enum Call {
    // The current model's raw legal scores at these exit weights.
    Score(Vec<u32>),
    // The anchor's d1 raw legal scores.
    Anchor,
    // One learner update, then a save into this new directory.
    Learn(Vec<Sample>, Option<PathBuf>),
}

// The answer to one `Call`: [weighted exit][game][cell] scores or the report.
enum Done {
    Scores(Vec<Vec<Vec<f32>>>),
    Learned(LearnReport),
}

// One live game: Calypso's visit depth per side (White first), 0 for the
// side Stockfish plays at `nodes` (None in self-play), and its kept roots
// with their depths.
struct Live {
    game: Game,
    depths: [usize; 2],
    nodes: Option<u64>,
    rows: Vec<(Root, usize)>,
}

// Stockfish's distinct legal moves at a root, best first, with their
// centipawn scores, and whether the root is decided.
type Label = (Vec<(Move, f64)>, bool);

// Outcome baselines by opponent (self-play, Stockfish), Calypso's side
// and depth.
type Baseline = [[[f64; 4]; 2]; 2];

// Live games, baselines and the finished samples with their row count;
// since the last update, the roots treated, kept and decided, the d4 roots
// treated and the summed Q gap (tree only) of those whose d4 and d1
// argmaxes differ with its count, and of the kept roots those whose d1
// argmax is a*, the depth-4 ones and those whose d4 argmax is a*; `real`
// counts the same over the kept real-gap roots (with the oracle, a* off the
// d1 argmax), so its first entry counts them all; the microseconds in
// Stockfish replies, labels, generation scores and anchor forwards; and
// the async labels. With them a root counts when its label applies.
struct Gen {
    live: Vec<Live>,
    baseline: Baseline,
    rng: u64,
    ready: Vec<Sample>,
    rows: usize,
    roots: u32,
    kept: u32,
    decided: u32,
    gauged: u32,
    gap: (f64, u32),
    agree: [u32; 3],
    real: [u32; 3],
    times: [u64; 4],
    labels: Option<Labels>,
}

// One request to the labeler thread: jobs to answer at once on their
// channel, or a label batch (async_label).
enum Work {
    Now(Vec<Job>, mpsc::Sender<io::Result<Vec<Answer>>>),
    Label(Vec<Job>),
}

// Async labels (async_label): the labeler's work channel and its label
// batch answers; the batches out, oldest first, and the batches sent; the
// finished games in the order they ended, each with the batches sent by
// then, its id and its sample; and each live game's id. A new game at
// live index i takes the id there plus the live game count, so ids stay
// distinct.
struct Labels {
    work: mpsc::Sender<Work>,
    results: mpsc::Receiver<io::Result<Vec<Answer>>>,
    out: VecDeque<Vec<Wait>>,
    sent: u64,
    waiting: VecDeque<(u64, u64, Sample)>,
    ids: Vec<u64>,
}

// One root out for its label (async_label): as `step` found it, its game
// at the root, its keep_decided draw and its game's id.
struct Wait {
    found: Found,
    game: Game,
    keep: f64,
    id: u64,
}

// One undecided own-move root of live game `i`: the mover's depth, π_t
// over its legal moves at d1 and at the playing exit, the candidate legal
// indices (d1 argmax first), the played index, its move's place in the
// step's plays and at depth 4 the d4 argmax.
struct Found {
    i: usize,
    depth: usize,
    pi: Vec<f64>,
    play: Vec<f64>,
    moves: Vec<(Move, usize)>,
    cells: Vec<u32>,
    c: Vec<usize>,
    played: usize,
    at: usize,
    deep: Option<usize>,
}

// A uniform draw in [0, 1) from 53 random bits.
fn uniform(rng: &mut u64) -> f64 {
    return (splitmix(rng) >> 11) as f64 / (1u64 << 53) as f64;
}

// An index below `n`. The modulo bias is below 2^-47 for these counts.
fn below(n: usize, rng: &mut u64) -> usize {
    let n = u64::try_from(n).expect("counts fit in u64");
    return usize::try_from(splitmix(rng) % n).expect("below the count");
}

// A seeded opening with depths drawn per side; a share of games gives one
// side, drawn, to Stockfish at a drawn node count.
fn fresh(openings: &[Game], knobs: &RlKnobs, rng: &mut u64) -> Live {
    let game = openings[below(openings.len(), rng)].clone();
    let word = u32::try_from(splitmix(rng) >> 32).expect("the high half fits in u32");
    let mut depths = [0, 1].map(|side| draw(word, side, &DEPTHS));
    let mut nodes = None;
    if uniform(rng) < knobs.sf_share {
        depths[below(2, rng)] = 0;
        nodes = Some(knobs.sf_nodes[below(knobs.sf_nodes.len(), rng)]);
    }
    return Live {
        game,
        depths,
        nodes,
        rows: Vec::new(),
    };
}

// The mover's depth; 0 is Stockfish. White moves after even plies.
fn mover(live: &Live) -> usize {
    return live.depths[live.game.events.len() % 2];
}

pub(super) fn legal_u32(legal: &[(Move, usize)]) -> Vec<u32> {
    let index = |cell: usize| u32::try_from(cell).expect("cells fit in u32");
    return legal.iter().map(|&(_, cell)| index(cell)).collect();
}

// Softmax over legal raw scores in FP64, relative to the top score.
pub(super) fn policy(scores: &[f32]) -> Vec<f64> {
    let top = f64::from(scores.iter().copied().fold(f32::MIN, f32::max));
    let weights = scores
        .iter()
        .map(|&s| (f64::from(s) - top).exp())
        .collect::<Vec<_>>();
    let total = weights.iter().sum::<f64>();
    return weights.into_iter().map(|w| w / total).collect();
}

// A legal index from the softmax of raw legal scores at `tau`; 0 is the
// argmax.
fn play(scores: &[f32], cells: &[u32], tau: f64, rng: &mut u64) -> usize {
    if tau == 0.0 {
        return argmax(scores, cells);
    }
    return sample(scores, tau, rng);
}

// The index of the largest probability, ties to the lowest cell.
fn best(p: &[f64], cells: &[u32]) -> usize {
    return (0..p.len())
        .max_by(|&a, &b| p[a].total_cmp(&p[b]).then_with(|| cells[b].cmp(&cells[a])))
        .expect("a live game has a legal move");
}

// The candidate set C: the top `k` legal indices by d1 score, then the
// played index and, at depth 4, the d4 argmax, each once (the d1 argmax
// leads the top k).
fn candidates(
    d1: &[f32],
    cells: &[u32],
    k: usize,
    played: usize,
    deep: Option<usize>,
) -> Vec<usize> {
    let mut c = top(d1, cells, k);
    for i in [Some(played), deep].into_iter().flatten() {
        if !c.contains(&i) {
            c.push(i);
        }
    }
    return c;
}

// π' on every legal index from π_t = `pi`, the candidate indices `c` and
// their values `q` (stage 2 design, target construction) with π_t^w over C,
// and KL(π'‖π_t) in nats. Q̄ = max Q cancels; it keeps every exponent at
// most 0. Off C, π' = π_t, so only C adds to the KL. w = 1 multiplies π_t
// itself, bit for bit as before w (powf does not promise x^1 = x); 0^0 is
// 1, so w = 0 weighs every candidate.
fn target(pi: &[f64], c: &[usize], q: &[f64], eta: f64, w: f64) -> (Vec<f64>, f64) {
    let top = q.iter().copied().fold(f64::MIN, f64::max);
    let prior = |p: f64| match w {
        1.0 => p,
        _ => p.powf(w),
    };
    let weights = c
        .iter()
        .zip(q)
        .map(|(&a, &v)| prior(pi[a]) * (eta * (v - top)).exp())
        .collect::<Vec<_>>();
    let mass = c.iter().map(|&a| pi[a]).sum::<f64>();
    let total = weights.iter().sum::<f64>();
    let mut out = pi.to_vec();
    for (&a, w) in c.iter().zip(weights) {
        out[a] = mass * w / total;
    }
    let divergence = kl(&out, pi);
    return (out, divergence);
}

// π' with no prior (q_listwise): over C e^{η(Q − Q̄)} scaled to 1 − ε when
// a legal move is off C, else to 1; off C, ε in proportion to π_t, or even
// if π_t has no mass there. KL(π'‖π_t) in nats.
fn listwise(pi: &[f64], c: &[usize], q: &[f64], eta: f64, eps: f64) -> (Vec<f64>, f64) {
    let off = (0..pi.len()).filter(|a| !c.contains(a)).collect::<Vec<_>>();
    let rest = off.iter().map(|&a| pi[a]).sum::<f64>();
    let mut out = vec![0.0; pi.len()];
    for &a in &off {
        out[a] = match rest > 0.0 {
            true => eps * pi[a] / rest,
            false => eps / off.len() as f64,
        };
    }
    let mass = if off.is_empty() { 1.0 } else { 1.0 - eps };
    let top = q.iter().copied().fold(f64::MIN, f64::max);
    let weights = q
        .iter()
        .map(|&v| (eta * (v - top)).exp())
        .collect::<Vec<_>>();
    let total = weights.iter().sum::<f64>();
    for (&a, w) in c.iter().zip(weights) {
        out[a] = mass * w / total;
    }
    let divergence = kl(&out, pi);
    return (out, divergence);
}

// Whether a*, at `at` in C, leaves C[0], the d1 argmax, and mates now or
// gains at least max(margin, REAL_GAP) in Q over it.
fn real_gap(scored: &[(f64, bool)], at: usize, margin: f64) -> bool {
    let (value, mates) = scored[at];
    return at > 0 && (mates || value - scored[0].0 >= margin.max(REAL_GAP));
}

// Stockfish's jobs at `nodes` at each root (DAgger): its move, or with
// `multipv` above 0 its best `multipv` lines, searched after the game's
// moves from the start so it sees repetitions.
fn oracle_jobs(roots: &[&Game], nodes: u64, multipv: u32) -> Vec<Job> {
    let jobs = roots.iter().map(|game| {
        let moves = uci_moves(game);
        return match multipv {
            0 => Job::Oracle { moves, nodes },
            multipv => Job::MultiPv {
                moves,
                nodes,
                multipv,
            },
        };
    });
    return jobs.collect();
}

// The labels of the roots from Stockfish's `answers` to their
// `oracle_jobs`. Each root gets its distinct legal moves best first (the
// first of a repeated move kept) with their `score_cp` scores, and whether
// it is decided: line 1 scores a mate against the mover, or beyond
// DECIDED_CP either way short of a mate. A line 1 move that ends the game
// or allows a draw claim is exactly a win (2000) or a draw (0), never
// decided.
fn oracle(roots: &[&Game], answers: Vec<Answer>) -> io::Result<Vec<Label>> {
    let mut picks = Vec::new();
    for (&root, answer) in roots.iter().zip(answers) {
        let lines = match answer {
            Answer::Oracle { mv, cp, mate } => vec![(mv, cp, mate)],
            Answer::MultiPv { lines } => lines,
            _ => unreachable!("oracle jobs answer oracles or lines"),
        };
        let mut scored = Vec::<(Move, f64)>::new();
        for (text, cp, mate) in &lines {
            let mv = game::parse_uci(root, text).ok_or(ErrorKind::InvalidData)?;
            if scored.iter().all(|&(m, _)| m != mv) {
                scored.push((mv, score_cp(*cp, *mate)));
            }
        }
        let (_, cp, mate) = &lines[0];
        let mut after = root.clone();
        game::play(&mut after, scored[0].0).ok_or(ErrorKind::InvalidData)?;
        let value = exact(root, &after);
        if let Some(value) = value {
            scored[0].1 = 4000.0 * value - 2000.0;
        }
        let decided = value.is_none()
            && match mate {
                Some(moves) => *moves < 0,
                None => cp.unsigned_abs() > DECIDED_CP,
            };
        picks.push((scored, decided));
    }
    return Ok(picks);
}

// π' over Stockfish's `lines` (legal index and centipawn score, best
// first): max(π_t, ε)^α·e^{(s − s_1)/τ} normalized, 0 off the lines, and
// KL(π'‖π_t) in nats.
fn target_multipv(
    pi: &[f64],
    lines: &[(usize, f64)],
    alpha: f64,
    eps: f64,
    tau: f64,
) -> (Vec<f64>, f64) {
    let first = lines[0].1;
    let weights = lines
        .iter()
        .map(|&(a, s)| pi[a].max(eps).powf(alpha) * ((s - first) / tau).exp())
        .collect::<Vec<_>>();
    let total = weights.iter().sum::<f64>();
    let mut out = vec![0.0; pi.len()];
    for (&(a, _), w) in lines.iter().zip(weights) {
        out[a] = w / total;
    }
    let divergence = kl(&out, pi);
    return (out, divergence);
}

// One-hot on `star` and KL(onehot‖π_t) = −ln π_t(star).
fn one_hot(pi: &[f64], star: usize) -> (Vec<f64>, f64) {
    let mut pt = vec![0.0; pi.len()];
    pt[star] = 1.0;
    return (pt, -pi[star].ln());
}

// KL(p‖q) in nats over the same legal cells.
fn kl(p: &[f64], q: &[f64]) -> f64 {
    return p
        .iter()
        .zip(q)
        .filter(|(a, _)| **a > 0.0)
        .map(|(a, b)| a * (a / b).ln())
        .sum();
}

// Counts one kept root into `agree`: whether its d1 argmax is a*, and at
// depth 4 whether its d4 argmax is.
fn agree(agree: &mut [u32; 3], d1: bool, d4: Option<bool>) {
    agree[0] = agree[0].strict_add(u32::from(d1));
    if let Some(d4) = d4 {
        agree[1] = agree[1].strict_add(u32::from(d4));
        agree[2] = agree[2].strict_add(1);
    }
}

// The sample of a finished game: each kept root's advantage is its
// mover's score z (1, ½ or 0; the cap draws) less the baseline of its
// opponent kind, side and depth before this game. Then each Calypso side's
// baseline moves toward its z.
fn finish(live: Live, end: Option<Outcome>, baseline: &mut Baseline) -> Sample {
    let white = game::initial().board.side();
    let z = |side: usize| {
        let winner = end.and_then(|o| o.winner());
        return winner.map_or(0.5, |w| f64::from(u8::from((w == white) == (side == 0))));
    };
    let kind = usize::from(live.nodes.is_some());
    let roots = live
        .rows
        .into_iter()
        .map(|(mut root, depth)| {
            let side = usize::try_from(root.slot % 2).expect("a side fits");
            let gap = z(side) - baseline[kind][side][depth.strict_sub(1)];
            root.advantage = gap as f32;
            return root;
        })
        .collect();
    for (side, &depth) in live.depths.iter().enumerate() {
        if depth > 0 {
            let b = &mut baseline[kind][side][depth.strict_sub(1)];
            *b = DECAY * *b + (1.0 - DECAY) * z(side);
        }
    }
    return Sample {
        game: live.game,
        roots,
    };
}

// Play `mv` in live game `i`. A finished game hands its rows over as a
// sample, with async labels once they are back (`release`), and a fresh
// game takes its place. None for an illegal move.
fn advance(
    generator: &mut Gen,
    i: usize,
    mv: Move,
    openings: &[Game],
    knobs: &RlKnobs,
) -> Option<()> {
    let game = &mut generator.live[i].game;
    game::play(game, mv)?;
    let end = outcome(game);
    if end.is_none() && game.events.len() < PLY_CAP {
        return Some(());
    }
    let next = fresh(openings, knobs, &mut generator.rng);
    let done = std::mem::replace(&mut generator.live[i], next);
    let sample = finish(done, end, &mut generator.baseline);
    if let Some(labels) = &mut generator.labels {
        labels
            .waiting
            .push_back((labels.sent, labels.ids[i], sample));
        let games = u64::try_from(generator.live.len()).expect("games fit in u64");
        labels.ids[i] = labels.ids[i].strict_add(games);
        return Some(());
    }
    if !sample.roots.is_empty() {
        generator.rows = generator.rows.strict_add(sample.roots.len());
        generator.ready.push(sample);
    }
    return Some(());
}

// `run`'s result, with its microseconds on `clock` added to `total`; a
// clock that steps back adds 0.
fn timed<T>(clock: &impl Fn() -> u64, total: &mut u64, run: impl FnOnce() -> T) -> T {
    let start = clock();
    let out = run();
    *total = total.strict_add(clock().saturating_sub(start));
    return out;
}

fn scores(
    gpu: &mut impl FnMut(Call, &[&Game], &[Vec<u32>]) -> io::Result<Done>,
    call: Call,
    games: &[&Game],
    cells: &[Vec<u32>],
) -> io::Result<Vec<Vec<Vec<f32>>>> {
    let Done::Scores(scores) = gpu(call, games, cells)? else {
        unreachable!("score calls answer scores");
    };
    return Ok(scores);
}

// One ply of every live game: Stockfish's replies, then Calypso's moves by
// mover depth, each group one forward with the d1 exit and its deepest.
// Calypso plays at `play_tau` from the deepest exit. Its roots that are
// not nearly forced (max π_t ≤ FORCED) get Q over C from one tree call per
// tree depth, a* and π' (one-hot on a* with `hard_target`), or with
// `oracle_nodes` its roots with two or more legal moves get a* from
// `oracle` and a one-hot π', or with `multipv` π' from `target_multipv`
// over its lines; with `play_target` they play
// from π' at `play_tau` instead, and the row records that move. Then
// decided roots keep at `keep_decided` and targets within `min_kl` drop.
// Kept rows take the anchor's top REFERENCE cells from one forward. With
// `async_label` the label batches back apply first (`drain`), and the
// oracle jobs go to the labeler (`submit`). The replies, labels, scores
// and anchor forward add their time on `clock`.
fn step(
    generator: &mut Gen,
    openings: &[Game],
    knobs: &RlKnobs,
    gpu: &mut impl FnMut(Call, &[&Game], &[Vec<u32>]) -> io::Result<Done>,
    stockfish: &mut impl FnMut(&[Job]) -> io::Result<Vec<Answer>>,
    clock: &impl Fn() -> u64,
) -> io::Result<()> {
    drain(generator, knobs, gpu, clock)?;
    let theirs = (0..generator.live.len())
        .filter(|&i| mover(&generator.live[i]) == 0)
        .collect::<Vec<_>>();
    let jobs = theirs
        .iter()
        .map(|&i| Job::Reply {
            moves: uci_moves(&generator.live[i].game),
            nodes: generator.live[i]
                .nodes
                .expect("Stockfish plays at its nodes"),
            fresh: false,
        })
        .collect::<Vec<_>>();
    let replies = timed(clock, &mut generator.times[0], || stockfish(&jobs))?;
    for (&i, answer) in theirs.iter().zip(replies) {
        let Answer::Reply(text) = answer else {
            unreachable!("reply jobs answer replies");
        };
        let mv = game::parse_uci(&generator.live[i].game, &text).ok_or(ErrorKind::InvalidData)?;
        advance(generator, i, mv, openings, knobs).ok_or(ErrorKind::InvalidData)?;
    }

    let (mut found, mut plays) = (Vec::new(), Vec::new());
    for depth in 1..=DEPTHS.len() {
        let group = (0..generator.live.len())
            .filter(|&i| mover(&generator.live[i]) == depth)
            .collect::<Vec<_>>();
        if group.is_empty() {
            continue;
        }
        let legal = group
            .iter()
            .map(|&i| game::legal_cells(&generator.live[i].game))
            .collect::<Vec<_>>();
        let cells = legal.iter().map(|l| legal_u32(l)).collect::<Vec<_>>();
        let mut exits = deepest(depth);
        exits[0] = 1;
        let games = group
            .iter()
            .map(|&i| &generator.live[i].game)
            .collect::<Vec<_>>();
        let scores = timed(clock, &mut generator.times[2], || {
            scores(gpu, Call::Score(exits), &games, &cells)
        })?;
        let (first, last) = (&scores[0], scores.last().expect("the deepest exit"));
        for (j, ((&i, moves), cells)) in group.iter().zip(legal).zip(cells).enumerate() {
            let played = play(&last[j], &cells, knobs.play_tau, &mut generator.rng);
            let at = plays.len();
            plays.push((i, moves[played].0));
            let pi = policy(&first[j]);
            let forced = match knobs.oracle_nodes {
                0 => pi.iter().copied().fold(0.0, f64::max) > FORCED,
                _ => moves.len() <= 1,
            };
            if forced {
                continue;
            }
            let deep = (depth == 4).then(|| argmax(&last[j], &cells));
            let c = candidates(&first[j], &cells, knobs.k, played, deep);
            found.push(Found {
                i,
                depth,
                pi,
                play: policy(&last[j]),
                moves,
                cells,
                c,
                played,
                at,
                deep,
            });
        }
    }

    // Every root draws its keep_decided uniform here, decided or not, so
    // async labels draw the same stream as labels in line.
    let keep = found
        .iter()
        .map(|_| uniform(&mut generator.rng))
        .collect::<Vec<_>>();
    match generator.labels.is_some() {
        true => submit(generator, knobs, found, keep)?,
        false => label_now(
            generator, knobs, found, keep, &mut plays, gpu, stockfish, clock,
        )?,
    }
    for (i, mv) in plays {
        advance(generator, i, mv, openings, knobs).expect("sampled moves are legal");
    }
    return Ok(());
}

// The roots' labels in line: Q over C from one tree call per tree depth,
// or the oracle's lines, then π' and the kept rows by `judge` with each
// root's `keep` draw; with `play_target` roots play from π' at `play_tau`
// instead, and the row records that move.
fn label_now(
    generator: &mut Gen,
    knobs: &RlKnobs,
    mut found: Vec<Found>,
    keep: Vec<f64>,
    plays: &mut [(usize, Move)],
    gpu: &mut impl FnMut(Call, &[&Game], &[Vec<u32>]) -> io::Result<Done>,
    stockfish: &mut impl FnMut(&[Job]) -> io::Result<Vec<Answer>>,
    clock: &impl Fn() -> u64,
) -> io::Result<()> {
    let mut scored = vec![Vec::new(); found.len()];
    let verified = match knobs.oracle_nodes {
        0 => None,
        nodes => {
            let roots = found
                .iter()
                .map(|f| &generator.live[f.i].game)
                .collect::<Vec<_>>();
            let jobs = oracle_jobs(&roots, nodes, knobs.multipv);
            let label = || oracle(&roots, stockfish(&jobs)?);
            Some(timed(clock, &mut generator.times[1], label)?)
        }
    };
    if verified.is_none() {
        let four = found
            .iter()
            .map(|_| knobs.tree_ply == 4 || uniform(&mut generator.rng) < knobs.hard_ply4_frac)
            .collect::<Vec<_>>();
        let [_, label, score, _] = &mut generator.times;
        let mut d1 = |games: &[&Game], cells: &[Vec<u32>]| {
            let mut d1 = timed(clock, score, || {
                scores(gpu, Call::Score(vec![1]), games, cells)
            })?;
            return Ok(d1.pop().expect("one exit"));
        };
        let mut leaf = |games: &[&Game]| {
            timed(clock, label, || match knobs.leaf {
                Leaf::NnueDepth1 => leaf_values(games, Limit::Depth(1), stockfish),
                Leaf::NnueDepth2 => leaf_values(games, Limit::Depth(2), stockfish),
                Leaf::Material4 => Ok(games
                    .iter()
                    .map(|game| game::material_expected(game::material_qsearch(game)))
                    .collect()),
            })
        };
        for (widths, ply4) in [(&TWO_PLY[1..], false), (&FOUR_PLY[1..], true)] {
            let at = (0..found.len())
                .filter(|&r| four[r] == ply4)
                .collect::<Vec<_>>();
            if at.is_empty() {
                continue;
            }
            let roots = at
                .iter()
                .map(|&r| &generator.live[found[r].i].game)
                .collect::<Vec<_>>();
            let moves = at
                .iter()
                .map(|&r| found[r].c.iter().map(|&a| found[r].moves[a].0).collect())
                .collect::<Vec<Vec<Move>>>();
            for (&r, v) in at
                .iter()
                .zip(values(&roots, &moves, widths, &mut d1, &mut leaf)?)
            {
                scored[r] = v;
            }
        }
    }

    let mut kept = Vec::new();
    for (r, (f, scored)) in found.iter_mut().zip(&scored).enumerate() {
        let label = verified.as_ref().map(|verified| &verified[r]);
        let (pt, keeps) = judge(generator, knobs, f, scored, label, keep[r]);
        if knobs.play_target {
            let logs = pt.iter().map(|&p| p.ln() as f32).collect::<Vec<_>>();
            f.played = play(&logs, &f.cells, knobs.play_tau, &mut generator.rng);
            plays[f.at].1 = f.moves[f.played].0;
        }
        if keeps {
            kept.push((r, pt));
        }
    }
    let at = kept.iter().map(|&(r, _)| r).collect::<Vec<_>>();
    let kept = kept
        .into_iter()
        .map(|(r, pt)| (&found[r], &generator.live[found[r].i].game, pt))
        .collect::<Vec<_>>();
    // Hard and MultiPV targets are sparse.
    let hard = knobs.hard_target || verified.is_some();
    let rows = rows(&kept, hard, knobs, gpu, clock, &mut generator.times[3])?;
    for (r, root) in at.into_iter().zip(rows) {
        generator.live[found[r].i].rows.push((root, found[r].depth));
    }
    return Ok(());
}

// π' at root `f` from its tree values `scored`, or from Stockfish's
// `label` with the oracle (one-hot on a*, or with `multipv` from
// `target_multipv`), and whether its row keeps: a decided root keeps when
// its `keep` draw is below `keep_decided`, and a target within `min_kl`
// of π_t drops. Counts the root into the generator's logs.
fn judge(
    generator: &mut Gen,
    knobs: &RlKnobs,
    f: &Found,
    scored: &[(f64, bool)],
    label: Option<&Label>,
    keep: f64,
) -> (Vec<f64>, bool) {
    let hard = knobs.hard_target || label.is_some();
    let multipv = knobs.multipv > 0 && label.is_some();
    let q = scored.iter().map(|&(v, _)| v).collect::<Vec<_>>();
    // With the oracle, Stockfish's lines as legal indices and scores, best
    // first.
    let (star, real, decided, lines) = match label {
        Some((picked, decided)) => {
            let index = |mv: Move| f.moves.iter().position(|&(m, _)| m == mv);
            let lines = picked
                .iter()
                .map(|&(mv, s)| (index(mv).expect("Stockfish's moves are legal"), s))
                .collect::<Vec<_>>();
            let star = lines[0].0;
            (star, star != f.c[0], *decided, lines)
        }
        None => {
            let pick = choose(scored, knobs.margin);
            let value = q.iter().copied().fold(f64::MIN, f64::max);
            let decided = (value - 0.5).abs() > DECIDED;
            let real = real_gap(scored, pick, knobs.margin);
            (f.c[pick], real, decided, Vec::new())
        }
    };
    // C starts with the d1 argmax and holds the d4 one; the oracle leaves Q
    // empty.
    if let Some(deep) = f.deep {
        generator.gauged = generator.gauged.strict_add(1);
        if deep != f.c[0] {
            let at = f.c.iter().position(|&a| a == deep);
            let gain = q
                .get(at.expect("C holds the d4 argmax"))
                .map_or(0.0, |v| v - q[0]);
            generator.gap = (generator.gap.0 + gain, generator.gap.1.strict_add(1));
        }
    }
    let (pt, divergence) = match (hard, knobs.q_listwise) {
        _ if multipv => {
            let (alpha, eps, tau) = (knobs.multipv_alpha, knobs.multipv_eps, knobs.multipv_tau);
            let (soft, divergence) = target_multipv(&f.play, &lines, alpha, eps, tau);
            match knobs.multipv_hard {
                true => one_hot(&f.play, best(&soft, &f.cells)),
                false => (soft, divergence),
            }
        }
        (true, _) => one_hot(&f.pi, star),
        (false, true) => listwise(&f.pi, &f.c, &q, knobs.eta, knobs.off_eps),
        (false, false) => target(&f.pi, &f.c, &q, knobs.eta, knobs.prior_weight),
    };
    generator.roots = generator.roots.strict_add(1);
    generator.decided = generator.decided.strict_add(u32::from(decided));
    // KL is at least 0; rounding can dip below, which min_kl 0 keeps.
    let keeps = (!decided || keep < knobs.keep_decided) && divergence.max(0.0) >= knobs.min_kl;
    if keeps {
        generator.kept = generator.kept.strict_add(1);
        agree(
            &mut generator.agree,
            star == f.c[0],
            f.deep.map(|d| d == star),
        );
        if real {
            agree(&mut generator.real, true, f.deep.map(|d| d == star));
        }
    }
    return (pt, keeps);
}

// The rows of kept roots, each its root, its game at the root and π': π'
// on the legal cells (only the positive ones when `hard`) and the anchor's
// top REFERENCE cells renormalized, from one anchor forward whose time
// adds to `time`.
fn rows(
    kept: &[(&Found, &Game, Vec<f64>)],
    hard: bool,
    knobs: &RlKnobs,
    gpu: &mut impl FnMut(Call, &[&Game], &[Vec<u32>]) -> io::Result<Done>,
    clock: &impl Fn() -> u64,
    time: &mut u64,
) -> io::Result<Vec<Root>> {
    if kept.is_empty() {
        return Ok(Vec::new());
    }
    let games = kept.iter().map(|&(_, game, _)| game).collect::<Vec<_>>();
    let cells = kept
        .iter()
        .map(|(f, ..)| f.cells.clone())
        .collect::<Vec<_>>();
    let anchor = timed(clock, time, || scores(gpu, Call::Anchor, &games, &cells))?
        .pop()
        .expect("one exit");
    let rows = kept.iter().zip(anchor).map(|((f, game, pt), anchor)| {
        let reference = top(&anchor, &f.cells, REFERENCE);
        let p = policy(&reference.iter().map(|&a| anchor[a]).collect::<Vec<_>>());
        let target = f.cells.iter().zip(pt).map(|(&c, &p)| (c, p as f32));
        return Root {
            slot: u32::try_from(game.events.len()).expect("plies fit in u32"),
            target: match hard {
                true => target.filter(|&(_, p)| p > 0.0).collect(),
                false => target.collect(),
            },
            reference: reference
                .iter()
                .zip(p)
                .map(|(&a, p)| (f.cells[a], p as f32))
                .collect(),
            played: f.cells[f.played],
            advantage: 0.0,
            reversal: knobs.reversal_reweight && best(pt, &f.cells) != best(&f.pi, &f.cells),
        };
    });
    return Ok(rows.collect());
}

// Sends the roots' oracle jobs to the labeler as one batch (async_label)
// and holds a row for each in its game, with an empty target and
// reference until `apply` fills it.
fn submit(
    generator: &mut Gen,
    knobs: &RlKnobs,
    found: Vec<Found>,
    keep: Vec<f64>,
) -> io::Result<()> {
    if found.is_empty() {
        return Ok(());
    }
    let labels = generator.labels.as_mut().expect("async labels");
    let waits = found
        .into_iter()
        .zip(keep)
        .map(|(found, keep)| {
            let live = &mut generator.live[found.i];
            let row = Root {
                slot: u32::try_from(live.game.events.len()).expect("plies fit in u32"),
                target: Vec::new(),
                reference: Vec::new(),
                played: found.cells[found.played],
                advantage: 0.0,
                reversal: false,
            };
            live.rows.push((row, found.depth));
            return Wait {
                game: live.game.clone(),
                id: labels.ids[found.i],
                found,
                keep,
            };
        })
        .collect::<Vec<_>>();
    let games = waits.iter().map(|w| &w.game).collect::<Vec<_>>();
    let jobs = oracle_jobs(&games, knobs.oracle_nodes, knobs.multipv);
    labels.work.send(Work::Label(jobs)).map_err(stopped)?;
    labels.out.push_back(waits);
    labels.sent = labels.sent.strict_add(1);
    return Ok(());
}

// Applies the label batches back (async_label), oldest first, and waits
// for the oldest while LEAD are out, its time on `clock` added to the
// label time; then hands over the finished games whose batches are all
// back.
fn drain(
    generator: &mut Gen,
    knobs: &RlKnobs,
    gpu: &mut impl FnMut(Call, &[&Game], &[Vec<u32>]) -> io::Result<Done>,
    clock: &impl Fn() -> u64,
) -> io::Result<()> {
    if generator.labels.is_none() {
        return Ok(());
    }
    loop {
        let labels = generator.labels.as_ref().expect("async labels");
        let back = match labels.out.len() >= LEAD {
            true => timed(clock, &mut generator.times[1], || {
                labels.results.recv().map_err(stopped)
            }),
            false => match labels.results.try_recv() {
                Err(mpsc::TryRecvError::Empty) => break,
                back => back.map_err(stopped),
            },
        };
        apply(generator, knobs, gpu, clock, back??)?;
    }
    release(generator);
    return Ok(());
}

// The oldest batch out with Stockfish's `answers`: π' and the kept rows by
// `judge`, each filling its row in its game, live or finished.
fn apply(
    generator: &mut Gen,
    knobs: &RlKnobs,
    gpu: &mut impl FnMut(Call, &[&Game], &[Vec<u32>]) -> io::Result<Done>,
    clock: &impl Fn() -> u64,
    answers: Vec<Answer>,
) -> io::Result<()> {
    let labels = generator.labels.as_mut().expect("async labels");
    let waits = labels.out.pop_front().expect("a batch is out");
    let games = waits.iter().map(|w| &w.game).collect::<Vec<_>>();
    let picks = oracle(&games, answers)?;
    let (mut kept, mut ids) = (Vec::new(), Vec::new());
    for (w, label) in waits.iter().zip(&picks) {
        let (pt, keeps) = judge(generator, knobs, &w.found, &[], Some(label), w.keep);
        if keeps {
            kept.push((&w.found, &w.game, pt));
            ids.push(w.id);
        }
    }
    let rows = rows(&kept, true, knobs, gpu, clock, &mut generator.times[3])?;
    let labels = generator.labels.as_mut().expect("async labels");
    for (((f, ..), id), root) in kept.iter().zip(ids).zip(rows) {
        let slot = root.slot;
        let row = match labels.ids[f.i] == id {
            true => generator.live[f.i]
                .rows
                .iter_mut()
                .map(|(row, _)| row)
                .find(|row| row.slot == slot),
            false => labels
                .waiting
                .iter_mut()
                .find(|(_, waiting, _)| *waiting == id)
                .and_then(|(.., sample)| sample.roots.iter_mut().find(|row| row.slot == slot)),
        };
        let row = row.expect("a kept root has its row");
        *row = Root {
            advantage: row.advantage,
            ..root
        };
    }
    return Ok(());
}

// Hands the finished games whose label batches are all back to the
// learner in the order they ended, without their dropped rows: only those
// keep an empty target, as π' has mass on some cell.
fn release(generator: &mut Gen) {
    let labels = generator.labels.as_mut().expect("async labels");
    let out = u64::try_from(labels.out.len()).expect("batches fit in u64");
    let back = labels.sent.strict_sub(out);
    while let Some(&(sent, ..)) = labels.waiting.front()
        && sent <= back
    {
        let (.., mut sample) = labels.waiting.pop_front().expect("a finished game");
        sample.roots.retain(|root| !root.target.is_empty());
        if !sample.roots.is_empty() {
            generator.rows = generator.rows.strict_add(sample.roots.len());
            generator.ready.push(sample);
        }
    }
}

// A labeler channel closed: the labeler stops only when the generator
// drops its work channel, or in a panic, which the scope's join raises
// again.
fn stopped<E>(_: E) -> io::Error {
    return io::Error::other("the labeler stopped");
}

// The labeler thread: answers `queue` until it closes, every call waiting
// there before the next CHUNK jobs of the oldest label batch, and sends
// each batch's answers to `done`. After an error, which goes to its call
// or to `done`, every later call and batch fails with its kind without
// Stockfish, as a process may still be searching.
fn labeler(
    queue: &mpsc::Receiver<Work>,
    done: &mpsc::Sender<io::Result<Vec<Answer>>>,
    stockfish: &mut impl FnMut(&[Job]) -> io::Result<Vec<Answer>>,
) {
    let mut failed = None;
    let mut run = |jobs: &[Job]| {
        let answers = match failed {
            Some(kind) => Err(io::Error::from(kind)),
            None => stockfish(jobs),
        };
        failed = answers.as_ref().err().map(io::Error::kind);
        return answers;
    };
    let mut batches = VecDeque::<(Vec<Job>, Vec<Answer>)>::new();
    loop {
        // Wait only with no label work open.
        let mut works = Vec::new();
        if batches.is_empty() {
            let Ok(work) = queue.recv() else {
                return;
            };
            works.push(work);
        }
        loop {
            match queue.try_recv() {
                Ok(work) => works.push(work),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => return,
            }
        }
        for work in works {
            match work {
                Work::Now(jobs, reply) => {
                    reply.send(run(&jobs)).ok();
                }
                Work::Label(jobs) => batches.push_back((jobs, Vec::new())),
            }
        }
        let Some((jobs, answers)) = batches.front_mut() else {
            continue;
        };
        let end = answers.len().strict_add(CHUNK).min(jobs.len());
        match run(&jobs[answers.len()..end]) {
            Ok(more) => answers.extend(more),
            Err(error) => {
                batches.clear();
                done.send(Err(error)).ok();
                continue;
            }
        }
        if answers.len() == jobs.len() {
            let (_, answers) = batches.pop_front().expect("the oldest batch");
            done.send(Ok(answers)).ok();
        }
    }
}

// `train` with every `stockfish` call on one labeler thread, scoped and
// joined before return: dropping the work channel at the end, on an error
// or in an unwind stops it after its current call.
fn train_labeled(
    knobs: &RlKnobs,
    openings: &[Game],
    held: &[Position],
    rundir: &Path,
    csv: &mut impl Write,
    gpu: &mut impl FnMut(Call, &[&Game], &[Vec<u32>]) -> io::Result<Done>,
    mut stockfish: impl FnMut(&[Job]) -> io::Result<Vec<Answer>> + Send,
    clock: &impl Fn() -> u64,
    report: &impl Fn(String),
) -> io::Result<String> {
    return std::thread::scope(|scope| {
        let (work, queue) = mpsc::channel();
        let (done, results) = mpsc::channel();
        scope.spawn(move || labeler(&queue, &done, &mut stockfish));
        let mut call = |jobs: &[Job]| -> io::Result<Vec<Answer>> {
            let (reply, answer) = mpsc::channel();
            work.send(Work::Now(jobs.to_vec(), reply))
                .map_err(stopped)?;
            return answer.recv().map_err(stopped)?;
        };
        let labels = knobs.async_label.then(|| Labels {
            work: work.clone(),
            results,
            out: VecDeque::new(),
            sent: 0,
            waiting: VecDeque::new(),
            ids: (0..knobs.games)
                .map(|i| u64::try_from(i).expect("games fit in u64"))
                .collect(),
        });
        return train(
            knobs, openings, held, rundir, csv, gpu, &mut call, labels, clock, report,
        );
    });
}

// Updates until `max_updates` (0 is open): generate until at least `rows`
// kept rows are in finished games, then one learner update over them and
// one over each of the last `replay - 1` batches before, newest first; a
// save every `save_every` updates and at the last into `rundir/<update>`,
// and one `csv` line per update. Games start from the openings after the
// first `book_skip`. Every PROBE_EVERY updates the mean KL(anchor‖current)
// of d1 over the first PROBE openings, and with `held` positions their
// probe (probe.rs), blank otherwise. With async `labels` the oracle labels
// go to the labeler, and kept rows count once their games' labels are
// back. Returns the last line.
fn train(
    knobs: &RlKnobs,
    openings: &[Game],
    held: &[Position],
    rundir: &Path,
    csv: &mut impl Write,
    gpu: &mut impl FnMut(Call, &[&Game], &[Vec<u32>]) -> io::Result<Done>,
    stockfish: &mut impl FnMut(&[Job]) -> io::Result<Vec<Answer>>,
    labels: Option<Labels>,
    clock: &impl Fn() -> u64,
    report: &impl Fn(String),
) -> io::Result<String> {
    writeln!(csv, "{HEADER},{}", probe::COLUMNS)?;
    let probe = openings.iter().take(PROBE).collect::<Vec<_>>();
    let probe_cells = probe
        .iter()
        .map(|game| legal_u32(&game::legal_cells(game)))
        .collect::<Vec<_>>();
    let anchor = scores(gpu, Call::Anchor, &probe, &probe_cells)?
        .pop()
        .expect("one exit");
    let anchor = anchor.iter().map(|s| policy(s)).collect::<Vec<_>>();
    let openings = &openings[knobs.book_skip..];
    let mut searched = HashMap::new();
    let mut rng = knobs.seed;
    let live = (0..knobs.games)
        .map(|_| fresh(openings, knobs, &mut rng))
        .collect();
    let mut generator = Gen {
        live,
        baseline: [[[0.5; 4]; 2]; 2],
        rng,
        ready: Vec::new(),
        rows: 0,
        roots: 0,
        kept: 0,
        decided: 0,
        gauged: 0,
        gap: (0.0, 0),
        agree: [0; 3],
        real: [0; 3],
        times: [0; 4],
        labels,
    };
    let ratio = |n: f64, d: f64| if d > 0.0 { n / d } else { 0.0 };
    let start = clock();
    // A wall clock can step back; each update's time starts where the last
    // one ended, so wall_s never falls.
    let mut begun = start;
    let mut batches = VecDeque::new();
    let mut update = 0u32;
    loop {
        begun = clock().max(begun);
        while generator.rows < knobs.rows {
            step(&mut generator, openings, knobs, gpu, stockfish, clock)?;
        }
        batches.push_front(std::mem::take(&mut generator.ready));
        batches.truncate(knobs.replay);
        // The round's generation logs repeat on its replay updates;
        // targets_per_h is blank there, as their time is the learner's only.
        let [d1, d4, deep] = generator.agree.map(f64::from);
        let [real, real_d4, real_deep] = generator.real.map(f64::from);
        let kept = f64::from(generator.kept);
        for (n, samples) in batches.iter().enumerate() {
            update = update.strict_add(1);
            let last = update == knobs.max_updates;
            let save = (update.is_multiple_of(knobs.save_every) || last)
                .then(|| rundir.join(update.to_string()));
            let mut learned = 0;
            let call = Call::Learn(samples.clone(), save);
            let Done::Learned(r) = timed(clock, &mut learned, || gpu(call, &[], &[]))? else {
                unreachable!("learn calls answer reports");
            };
            let mut probe_kl = String::new();
            let mut held_probe = ",".repeat(probe::COLUMNS.matches(',').count());
            if update.is_multiple_of(PROBE_EVERY) {
                if !held.is_empty() {
                    let mut score = |games: &[&Game], cells: &[Vec<u32>]| {
                        return scores(gpu, Call::Score(probe::EXITS.to_vec()), games, cells);
                    };
                    let exits = probe::evaluate(held, &mut searched, &mut score, stockfish)?;
                    held_probe = probe::columns(&exits);
                }
                let current = scores(gpu, Call::Score(vec![1]), &probe, &probe_cells)?
                    .pop()
                    .expect("one exit");
                let total = anchor
                    .iter()
                    .zip(&current)
                    .map(|(p, s)| kl(p, &policy(s)))
                    .sum::<f64>();
                probe_kl = format!("{:.6}", total / probe.len() as f64);
            }
            let now = clock().max(begun);
            let hours = now.strict_sub(begun) as f64 / 3.6e9;
            let seconds = |us: u64| format!("{:.3}", us as f64 / 1e6);
            let (per_h, times) = match n {
                0 => (
                    format!("{:.0}", ratio(r.rows as f64, hours)),
                    generator.times.map(seconds).join(","),
                ),
                _ => (String::new(), String::from(",,,")),
            };
            let [e1, e2, e3, e4] = r.entropy;
            // Without Q the oracle has no d4 gain.
            let d4_vs_d1 = match knobs.oracle_nodes {
                0 => format!("{:.6}", ratio(generator.gap.0, f64::from(generator.gap.1))),
                _ => String::new(),
            };
            let line = format!(
                "{update},{:.1},{},{:.4},{per_h},{:.6},{:.6},{e1:.4},{e2:.4},{e3:.4},{e4:.4},{:.4},{},{d4_vs_d1},{:.4},{:.6},{},{probe_kl},{:.4},{:.4},{:.4},{:.4},{:.4},{:.6},{times},{},{held_probe}",
                now.strict_sub(start) as f64 / 1e6,
                r.rows,
                ratio(kept, f64::from(generator.roots)),
                r.target_ce,
                r.kl_anchor,
                r.flip_pct,
                u8::from(r.skipped),
                ratio(f64::from(generator.gap.1), f64::from(generator.gauged)),
                r.visit_rms,
                r.lg_state.as_str(),
                ratio(d1, kept),
                ratio(d4, deep),
                ratio(real, kept),
                ratio(real_d4, real_deep),
                ratio(f64::from(generator.decided), f64::from(generator.roots)),
                r.norm,
                seconds(learned),
            );
            writeln!(csv, "{line}")?;
            csv.flush()?;
            report(line.clone());
            begun = now;
            if last {
                return Ok(line);
            }
        }
        (
            generator.rows,
            generator.roots,
            generator.kept,
            generator.decided,
            generator.gauged,
            generator.gap,
            generator.agree,
            generator.real,
            generator.times,
        ) = (0, 0, 0, 0, 0, (0.0, 0), [0; 3], [0; 3], [0; 4]);
    }
}

/// Phase A RL of XL (stage 2 design, 2-2) from the version 5 `state` with
/// the frozen version 5 `anchor` as the reference, both only read. Plays
/// `knobs.games` games in lock step from seeded openings of the PGN `book`
/// past its first `knobs.book_skip`, against itself and Stockfish at
/// `stockfish`, which runs as `knobs.pool` processes for its moves, the
/// tree's leaves and the oracle's labels, in parallel with a remote leaf
/// worker that connects to `knobs.worker`, all on one labeler thread.
/// Creates `rundir`, which must not exist, with `rl.csv`
/// (one line per update) and saves in `<update>/state`. With a `probe`
/// file, scores its positions every PROBE_EVERY updates (probe.rs).
/// Returns the last line. The caller owns and drains the client and
/// supplies a microsecond clock.
pub fn read_write_rl(
    client: &Client,
    state: &Path,
    anchor: &Path,
    rundir: &Path,
    book: &Path,
    probe: Option<&Path>,
    stockfish: &Path,
    knobs: &RlKnobs,
    clock: impl Fn() -> u64,
    memory: impl Fn(bool) -> io::Result<()>,
    report: impl Fn(String) + Sync,
) -> io::Result<String> {
    let share = 0.0..=1.0;
    let finite = 0.0..f64::INFINITY;
    let valid = knobs.games > 0
        && knobs.rows > 0
        && knobs.pass > 0
        && knobs.k > 0
        && knobs.pool > 0
        && matches!(knobs.tree_ply, 2 | 4)
        && share.contains(&knobs.hard_ply4_frac)
        && share.contains(&knobs.sf_share)
        && knobs.eta.is_finite()
        && finite.contains(&knobs.prior_weight)
        && finite.contains(&knobs.play_tau)
        && finite.contains(&knobs.margin)
        && finite.contains(&knobs.min_kl)
        && share.contains(&knobs.keep_decided)
        && (0.0..1.0).contains(&knobs.off_eps)
        && knobs.multipv <= MAX_MULTIPV
        && (knobs.multipv == 0 || knobs.oracle_nodes > 0)
        && knobs.sf_hash > 0
        && finite.contains(&knobs.multipv_alpha)
        && share.contains(&knobs.multipv_eps)
        && knobs.multipv_tau > 0.0
        && knobs.multipv_tau.is_finite()
        && knobs.replay > 0
        && (!knobs.async_label || (knobs.oracle_nodes > 0 && !knobs.play_target))
        && !knobs.sf_nodes.is_empty()
        && !knobs.sf_nodes.contains(&0)
        && knobs
            .worker
            .as_ref()
            .is_none_or(|(_, token)| !token.is_empty())
        && (knobs.max_updates > 0 || knobs.save_every > 0);
    if !valid {
        return Err(ErrorKind::InvalidInput.into());
    }
    let listen = |(address, _): &(String, String)| {
        let listener = TcpListener::bind(address)?;
        listener.set_nonblocking(true)?;
        Ok::<_, io::Error>(listener)
    };
    let listener = knobs.worker.as_ref().map(listen).transpose()?;
    let openings = read_book(&std::fs::read_to_string(book)?).ok_or(ErrorKind::InvalidData)?;
    if openings.len() <= knobs.book_skip {
        return Err(ErrorKind::InvalidInput.into());
    }
    let held = probe
        .map(|path| probe::read_probe_file(path, &report))
        .transpose()?
        .unwrap_or_default();
    let mut d = Dispatch::new(client, Size::Xl)?;
    let (mut learner, model) = read_learner(&mut d, state, knobs.reset_momentum)?;
    let (values, ..) = checkpoint::read_masters(anchor)?;
    let master = d.upload(values)?;
    let frozen = d.read_model(&layout(d.size), &master)?;
    d.read_totals()?;
    memory(true)?;
    let learn = Learn {
        pass: knobs.pass,
        multiplier: knobs.mult,
        pg_weight: knobs.pg_weight,
        kl_beta: knobs.kl_beta,
        lg_after: knobs.lg_after,
    };
    let mut model = Some(model);
    let mut gpu = |call: Call, games: &[&Game], cells: &[Vec<u32>]| match call {
        Call::Score(exits) => {
            let current = model.as_ref().expect("the model is back after each update");
            Ok(Done::Scores(
                d.read_legal_scores(current, games, cells, &exits, 0.0)?,
            ))
        }
        Call::Anchor => Ok(Done::Scores(d.read_legal_scores(
            &frozen,
            games,
            cells,
            &[1],
            0.0,
        )?)),
        Call::Learn(samples, save) => {
            let current = model.take().expect("the model is back after each update");
            let (next, report) = d.read_rl_update(&mut learner, current, samples, &learn)?;
            model = Some(next);
            if let Some(dir) = save {
                d.write_rl_save(&learner, &dir)?;
            }
            Ok(Done::Learned(report))
        }
    };
    let mut processes = (0..knobs.pool)
        .map(|_| open_stockfish(stockfish, knobs.sf_hash))
        .collect::<io::Result<Vec<_>>>()?;
    std::fs::create_dir(rundir)?;
    let mut csv = File::create_new(rundir.join("rl.csv"))?;
    return std::thread::scope(|scope| {
        let (connected, remotes) = mpsc::channel();
        // Dropped on return or unwind, which stops the accept loop before
        // the scope joins it.
        let (_stop, stopped) = mpsc::channel();
        if let (Some(listener), Some((_, token))) = (listener, &knobs.worker) {
            scope.spawn(move || accept_workers(&listener, token, &stopped, &connected));
        }
        let (mut remote, processes, report) = (None, &mut processes, &report);
        let jobs = move |jobs: &[Job]| {
            read_spread(
                &mut remote,
                &remotes,
                jobs,
                TEMPERATURE,
                knobs.pool,
                |jobs, t| read_jobs(processes, jobs, t),
                report,
            )
        };
        train_labeled(
            knobs, &openings, &held, rundir, &mut csv, &mut gpu, jobs, &clock, report,
        )
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pilot::learn::Lg;
    use std::cell::Cell;

    fn knobs() -> RlKnobs {
        return RlKnobs {
            reset_momentum: true,
            max_updates: 2,
            games: 8,
            rows: 24,
            pass: 768,
            leaf: Leaf::NnueDepth1,
            tree_ply: 2,
            hard_ply4_frac: 0.5,
            k: 4,
            eta: 10.0,
            prior_weight: 1.0,
            play_tau: 1.0,
            play_target: false,
            hard_target: false,
            q_listwise: false,
            off_eps: 0.05,
            margin: 0.0,
            oracle_nodes: 0,
            multipv: 0,
            multipv_alpha: 0.5,
            multipv_eps: 0.05,
            multipv_tau: 25.0,
            multipv_hard: false,
            async_label: false,
            min_kl: 0.01,
            keep_decided: 0.2,
            reversal_reweight: true,
            pg_weight: 0.15,
            kl_beta: 0.01,
            mult: 0.1,
            lg_after: 200,
            sf_share: 0.5,
            sf_nodes: vec![60, 120, 250],
            sf_hash: 1,
            pool: 1,
            worker: None,
            save_every: 0,
            replay: 1,
            book_skip: 0,
            seed: 5,
        };
    }

    fn replay(line: &str) -> Game {
        let mut game = game::initial();
        for text in line.split(' ') {
            let mv = game::parse_uci(&game, text).unwrap();
            game::play(&mut game, mv).unwrap();
        }
        return game;
    }

    #[test]
    fn targets_by_hand() {
        let pi = [0.5, 0.3, 0.15, 0.05];
        let c = [0, 1, 3];
        // q = (0.5, 0.6, 0.4), η = 10: weights π·e^{10(Q - 0.6)} over C,
        // rescaled to M_C = 0.85; index 2 is off C and keeps 0.15.
        let (e1, e2) = ((-1.0f64).exp(), (-2.0f64).exp());
        let sum = 0.5 * e1 + 0.3 + 0.05 * e2;
        let moved = [
            0.85 * 0.5 * e1 / sum,
            0.85 * 0.3 / sum,
            0.15,
            0.85 * 0.05 * e2 / sum,
        ];
        let moved_kl = (0..4)
            .map(|a| moved[a] * (moved[a] / pi[a]).ln())
            .sum::<f64>();
        // Small gains: 0.52 moves the target by KL 0.0040, 0.55 by 0.026.
        for (q, expected, divergence, keeps, reversal) in [
            ([0.5, 0.6, 0.4], Some(moved), moved_kl, true, true),
            ([0.5, 0.5, 0.5], Some(pi), 0.0, false, false),
            (
                [0.5, 0.52, 0.5],
                None,
                0.004_019_208_405_718_28,
                false,
                false,
            ),
            (
                [0.5, 0.55, 0.5],
                None,
                0.025_990_294_029_726_236,
                true,
                false,
            ),
        ] {
            let (target, kl) = target(&pi, &c, &q, 10.0, 1.0);
            // A few exps, products and one division per cell, near 1.
            if let Some(expected) = expected {
                for (t, e) in target.iter().zip(expected) {
                    assert!((t - e).abs() <= 1e-15, "{q:?}: {target:?}");
                }
            }
            assert!((target.iter().sum::<f64>() - 1.0).abs() <= 1e-15, "{q:?}");
            assert!((kl - divergence).abs() <= 1e-15, "{q:?}: {kl}");
            assert_eq!(kl >= knobs().min_kl, keeps, "{q:?}");
            let cells = [3, 1, 2, 0];
            assert_eq!(
                best(&target, &cells) != best(&pi, &cells),
                reversal,
                "{q:?}"
            );
        }
    }

    #[test]
    fn candidates_add_the_deep_argmax() {
        let cells = [10, 11, 12, 13, 14, 15];
        let d1 = [1.0, 4.0, 3.0, 2.0, 5.0, 0.0];
        for (k, played, deep, expected) in [
            (4, 2, None, &[4, 1, 2, 3][..]),
            (4, 5, None, &[4, 1, 2, 3, 5]),
            (4, 5, Some(0), &[4, 1, 2, 3, 5, 0]),
            (2, 4, Some(3), &[4, 1, 3]),
            (2, 0, Some(0), &[4, 1, 0]),
        ] {
            let c = candidates(&d1, &cells, k, played, deep);
            assert_eq!(c, expected, "k {k}, played {played}, deep {deep:?}");
        }
    }

    // A root at `slot` with a placeholder target.
    fn root(slot: u32) -> Root {
        return Root {
            slot,
            target: vec![(0, 1.0)],
            reference: vec![(0, 1.0)],
            played: 0,
            advantage: 9.0,
            reversal: false,
        };
    }

    #[test]
    fn rows_wait_for_the_result() {
        let knobs = knobs();
        let openings = [game::initial()];
        let mut baseline = [[[0.5; 4]; 2]; 2];
        baseline[0][1][2] = 0.3;
        // White at depth 2 against Stockfish; Black mates next with Qh4.
        let against = Live {
            game: replay("f2f3 e7e5 g2g4"),
            depths: [2, 0],
            nodes: Some(60),
            rows: vec![(root(2), 2)],
        };
        // Self-play, White at depth 1 and Black at depth 3.
        let selfplay = Live {
            game: replay("e2e4 e7e5 g1f3"),
            depths: [1, 3],
            nodes: None,
            rows: vec![(root(1), 3), (root(2), 1)],
        };
        let mut generator = Gen {
            live: vec![against, selfplay],
            baseline,
            rng: 1,
            ready: Vec::new(),
            rows: 0,
            roots: 0,
            kept: 0,
            decided: 0,
            gauged: 0,
            gap: (0.0, 0),
            agree: [0; 3],
            real: [0; 3],
            times: [0; 4],
            labels: None,
        };
        let mv = |generator: &Gen, i: usize, text| {
            game::parse_uci(&generator.live[i].game, text).unwrap()
        };
        for (i, text) in [(0, "a7a6"), (1, "b8c6")] {
            let mv = mv(&generator, i, text);
            advance(&mut generator, i, mv, &openings, &knobs).unwrap();
        }
        assert!(generator.ready.is_empty() && generator.rows == 0);
        assert_eq!(generator.live[1].rows.len(), 2);
        assert_eq!(generator.baseline, baseline);

        let mut generator = Gen {
            live: vec![Live {
                game: replay("f2f3 e7e5 g2g4"),
                depths: [2, 0],
                nodes: Some(60),
                rows: vec![(root(2), 2)],
            }],
            ..generator
        };
        let mate = mv(&generator, 0, "d8h4");
        advance(&mut generator, 0, mate, &openings, &knobs).unwrap();
        assert_eq!(generator.rows, 1);
        assert!(generator.live[0].rows.is_empty() && generator.live[0].game.events.is_empty());
        let [sample] = generator.ready.as_slice() else {
            panic!("one sample");
        };
        assert_eq!(sample.game.events.len(), 4);
        assert_eq!(sample.roots[0].advantage, -0.5);
        let mut expected = baseline;
        expected[1][0][1] = 0.99 * 0.5;
        assert_eq!(generator.baseline, expected);

        // A capped self-play game draws: Black's depth-3 baseline 0.3 gives
        // its row +0.2 and moves to 0.302; White's depth 1 stays at ½.
        let capped = Live {
            game: replay("e2e4 e7e5 g1f3 b8c6"),
            depths: [1, 3],
            nodes: None,
            rows: vec![(root(1), 3), (root(2), 1)],
        };
        let sample = finish(capped, None, &mut generator.baseline);
        let advantages = sample.roots.iter().map(|r| r.advantage).collect::<Vec<_>>();
        assert_eq!(advantages, [(0.5f64 - 0.3) as f32, 0.0]);
        expected[0][1][2] = 0.99 * 0.3 + 0.01 * 0.5;
        assert_eq!(generator.baseline, expected);
    }

    // A value in [0, 1) from a hash of the text and a salt.
    fn hash(text: &str, salt: u64) -> f64 {
        let mut key = text
            .bytes()
            .fold(salt, |h, b| h.rotate_left(8) ^ u64::from(b));
        return uniform(&mut key);
    }

    // Raw scores from a hash of the position, exit and cell.
    fn fake_scores(games: &[&Game], cells: &[Vec<u32>], exits: usize) -> Vec<Vec<Vec<f32>>> {
        return (0u64..u64::try_from(exits).unwrap())
            .map(|exit| {
                let rows = games.iter().zip(cells).map(|(game, cells)| {
                    assert_eq!(legal_u32(&game::legal_cells(game)), *cells);
                    let fen = game.board.to_string();
                    let row = cells.iter().map(|&c| {
                        return (4.0 * hash(&fen, (exit << 32) ^ u64::from(c))) as f32;
                    });
                    return row.collect();
                });
                return rows.collect();
            })
            .collect();
    }

    #[test]
    fn trains_at_the_threshold() {
        let knobs = knobs();
        let openings = ["e2e4 e7e5", "d2d4 d7d5 c2c4", "g1f3"].map(replay);
        let updates = Cell::new(Vec::new());
        let mut gpu = |call: Call, games: &[&Game], cells: &[Vec<u32>]| match call {
            Call::Score(exits) => {
                let weighted = exits.iter().filter(|&&w| w > 0).count();
                assert!(exits[0] == 1 && exits.last() == Some(&1), "{exits:?}");
                Ok(Done::Scores(fake_scores(games, cells, weighted)))
            }
            Call::Anchor => Ok(Done::Scores(fake_scores(games, cells, 1))),
            Call::Learn(samples, save) => {
                let rows = samples.iter().map(|s| s.roots.len()).sum::<usize>();
                assert!(rows >= knobs.rows);
                for sample in &samples {
                    let ended =
                        outcome(&sample.game).is_some() || sample.game.events.len() >= PLY_CAP;
                    assert!(ended);
                    let moves = uci_moves(&sample.game);
                    for root in &sample.roots {
                        let slot = usize::try_from(root.slot).unwrap();
                        let game = replay(&moves[..slot].join(" "));
                        let legal = legal_u32(&game::legal_cells(&game));
                        let cells = root.target.iter().map(|&(c, _)| c).collect::<Vec<_>>();
                        assert_eq!(cells, legal);
                        assert!(legal.contains(&root.played));
                        let mass = root.target.iter().map(|&(_, p)| f64::from(p)).sum::<f64>();
                        // f32 rounding of each probability.
                        assert!((mass - 1.0).abs() < 1e-5, "{mass}");
                        assert!(root.reference.len() <= REFERENCE);
                        assert!(root.reference.iter().all(|(c, _)| legal.contains(c)));
                        assert!((-1.0..=1.0).contains(&root.advantage));
                    }
                }
                let mut seen = updates.take();
                seen.push((rows, save));
                updates.set(seen);
                Ok(Done::Learned(LearnReport {
                    rows,
                    target_ce: 1.0,
                    kl_anchor: 0.0,
                    entropy: [1.0; 4],
                    norm: 1.0,
                    skipped: false,
                    flip_pct: 0.0,
                    visit_rms: 1.0,
                    lg_state: Lg::Frozen,
                }))
            }
        };
        let mut stockfish = |jobs: &[Job]| {
            let answers = jobs.iter().map(|job| match job {
                Job::Leaf {
                    fen,
                    limit: Limit::Depth(1),
                } => Answer::Leaf {
                    expected: hash(fen, 7),
                    depth: 1,
                    nodes: 20,
                },
                Job::Reply {
                    moves,
                    nodes,
                    fresh: false,
                } => {
                    assert!(knobs.sf_nodes.contains(nodes));
                    let game = replay(&moves.join(" "));
                    let legal = game::legal_moves(&game);
                    Answer::Reply(legal[legal.len() / 2].to_string())
                }
                _ => panic!("depth 1 leaves and replies only"),
            });
            return Ok(answers.collect());
        };
        let ticks = Cell::new(0u64);
        let clock = || {
            ticks.set(ticks.get().strict_add(1000));
            return ticks.get();
        };
        let mut csv = Vec::new();
        let rundir = Path::new("run");
        train(
            &knobs,
            &openings,
            &[],
            rundir,
            &mut csv,
            &mut gpu,
            &mut stockfish,
            None,
            &clock,
            &|_| {},
        )
        .unwrap();
        let seen = updates.take();
        let saves = seen
            .iter()
            .map(|(_, save)| save.clone())
            .collect::<Vec<_>>();
        assert_eq!(saves, [None, Some(rundir.join("2"))]);
        let csv = String::from_utf8(csv).unwrap();
        let lines = csv.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 3, "{csv}");
        // Every clock read ticks 1 ms, so the learner's call reads 1 ms.
        let first = lines[1].split(',').collect::<Vec<_>>();
        assert_eq!(first[2], seen[0].0.to_string(), "{csv}");
        let learn = HEADER.split(',').count().strict_sub(1);
        assert_eq!(first[learn], "0.001", "{csv}");
    }

    #[test]
    fn prior_weight_lets_q_overrule_the_prior() {
        // A blunder (index 0, prior 0.70) and a winner 0.3 ahead (index 2)
        // at η = 10; index 1 is off C and keeps its prior. A zero prior
        // weighs 0 at w > 0 and 1 at w = 0.
        let e3 = (-3.0f64).exp();
        let (low, zero) = ([0.7, 0.27, 0.03], [0.7, 0.3, 0.0]);
        for (pi, w, blunder, winner, best_at) in [
            (low, 1.0, 0.7 * e3, 0.03, 0),
            (low, 0.15, 0.7f64.powf(0.15) * e3, 0.03f64.powf(0.15), 2),
            (low, 0.0, e3, 1.0, 2),
            (zero, 0.15, 0.7f64.powf(0.15) * e3, 0.0, 0),
            (zero, 0.0, e3, 1.0, 2),
        ] {
            let (target, _) = target(&pi, &[0, 2], &[0.4, 0.7], 10.0, w);
            let (mass, total) = (pi[0] + pi[2], blunder + winner);
            let expected = [mass * blunder / total, pi[1], mass * winner / total];
            // One exp, power, product and division per cell, below 1.
            for (t, e) in target.iter().zip(expected) {
                assert!((t - e).abs() <= 1e-15, "{pi:?}, w {w}: {target:?}");
            }
            assert_eq!(best(&target, &[0, 1, 2]), best_at, "{pi:?}, w {w}");
        }
    }

    #[test]
    fn target_play_advances_the_tree_move() {
        // From the start the raw policy prefers a2a3 (π_t 0.49) and ranks
        // e2e4 second (0.07); leaves after e2e4 are worth 0.7, others 0.4,
        // so π' prefers e2e4.
        let start = game::initial();
        let legal = game::legal_cells(&start);
        let cell = |text| {
            let mv = game::parse_uci(&start, text).unwrap();
            let (_, cell) = legal.iter().find(|&&(m, _)| m == mv).unwrap();
            return u32::try_from(*cell).unwrap();
        };
        let (blunder, winner) = (cell("a2a3"), cell("e2e4"));
        let mut gpu = |call: Call, games: &[&Game], cells: &[Vec<u32>]| {
            let (Call::Score(_) | Call::Anchor) = call else {
                unreachable!("one step does not learn");
            };
            let rows = games.iter().zip(cells).map(|(game, cells)| {
                let score = |c| match game.events.is_empty() {
                    true if c == blunder => 3.0,
                    true if c == winner => 1.0,
                    _ => 0.0,
                };
                return cells.iter().map(|&c| score(c)).collect();
            });
            return Ok(Done::Scores(vec![rows.collect()]));
        };
        let mut stockfish = |jobs: &[Job]| {
            let answers = jobs.iter().map(|job| {
                let Job::Leaf { fen, .. } = job else {
                    panic!("leaves only");
                };
                let e4 = fen.split('/').nth(4) == Some("4P3");
                return Answer::Leaf {
                    expected: if e4 { 0.7 } else { 0.4 },
                    depth: 1,
                    nodes: 20,
                };
            });
            return Ok(answers.collect());
        };
        for (play_target, expected) in [(false, "a2a3"), (true, "e2e4")] {
            let knobs = RlKnobs {
                hard_ply4_frac: 0.0,
                play_tau: 0.0,
                play_target,
                ..knobs()
            };
            let mut generator = Gen {
                live: vec![Live {
                    game: start.clone(),
                    depths: [1, 1],
                    nodes: None,
                    rows: Vec::new(),
                }],
                baseline: [[[0.5; 4]; 2]; 2],
                rng: 1,
                ready: Vec::new(),
                rows: 0,
                roots: 0,
                kept: 0,
                decided: 0,
                gauged: 0,
                gap: (0.0, 0),
                agree: [0; 3],
                real: [0; 3],
                times: [0; 4],
                labels: None,
            };
            let openings = [start.clone()];
            step(
                &mut generator,
                &openings,
                &knobs,
                &mut gpu,
                &mut stockfish,
                &|| 0,
            )
            .unwrap();
            let live = &generator.live[0];
            assert_eq!(uci_moves(&live.game), [expected], "{play_target}");
            let [(root, 1)] = live.rows.as_slice() else {
                panic!("one kept root");
            };
            assert_eq!(root.played, cell(expected), "{play_target}");
        }
    }

    #[test]
    fn keeps_and_targets_by_knobs() {
        // From the start π_t prefers a2a3 (0.49) over e2e4 (0.07); leaves
        // after e2e4 are worth `e4`, others 0.4.
        let start = game::initial();
        let legal = game::legal_cells(&start);
        let cell = |text| {
            let mv = game::parse_uci(&start, text).unwrap();
            let (_, cell) = legal.iter().find(|&&(m, _)| m == mv).unwrap();
            return u32::try_from(*cell).unwrap();
        };
        let (plain, winner) = (cell("a2a3"), cell("e2e4"));
        let base = || RlKnobs {
            hard_ply4_frac: 0.0,
            play_tau: 0.0,
            ..knobs()
        };
        let cases = [
            // Equal values: π' = π_t, KL 0 drops unless min_kl is 0.
            (0.4, base(), None, [0, 0, 0]),
            (
                0.4,
                RlKnobs {
                    min_kl: 0.0,
                    ..base()
                },
                Some((20, false)),
                [1, 0, 0],
            ),
            (
                0.95,
                RlKnobs {
                    keep_decided: 0.0,
                    ..base()
                },
                None,
                [0, 0, 0],
            ),
            (
                0.95,
                RlKnobs {
                    keep_decided: 1.0,
                    ..base()
                },
                Some((20, true)),
                [0, 0, 0],
            ),
            (
                0.95,
                RlKnobs {
                    keep_decided: 1.0,
                    reversal_reweight: false,
                    ..base()
                },
                Some((20, false)),
                [0, 0, 0],
            ),
            // Hard targets: one-hot on a*, which the margin can veto.
            (
                0.7,
                RlKnobs {
                    hard_target: true,
                    ..base()
                },
                Some((1, true)),
                [0, 0, 0],
            ),
            (
                0.7,
                RlKnobs {
                    hard_target: true,
                    margin: 0.5,
                    ..base()
                },
                Some((1, false)),
                [1, 0, 0],
            ),
            // The oracle plays e2e4, which is a* with no veto, and π' is
            // one-hot without `hard_target`.
            (
                0.7,
                RlKnobs {
                    oracle_nodes: 1000,
                    ..base()
                },
                Some((1, true)),
                [0, 0, 0],
            ),
        ];
        for (e4, knobs, expected, agree) in cases {
            let mut gpu = |call: Call, games: &[&Game], cells: &[Vec<u32>]| {
                let rows = games.iter().zip(cells).map(|(game, cells)| {
                    let score = |c| match game.events.is_empty() {
                        true if c == plain => 3.0,
                        true if c == winner => 1.0,
                        _ => 0.0,
                    };
                    return cells.iter().map(|&c| score(c)).collect();
                });
                let (Call::Score(_) | Call::Anchor) = call else {
                    unreachable!("one step does not learn");
                };
                return Ok(Done::Scores(vec![rows.collect()]));
            };
            let mut stockfish = |jobs: &[Job]| {
                let answers = jobs.iter().map(|job| {
                    let fen = match job {
                        Job::Oracle { .. } => {
                            return Answer::Oracle {
                                mv: String::from("e2e4"),
                                cp: 0,
                                mate: None,
                            };
                        }
                        Job::Leaf { fen, .. } => fen,
                        _ => panic!("leaves and oracles only"),
                    };
                    let expected = if fen.split('/').nth(4) == Some("4P3") {
                        e4
                    } else {
                        0.4
                    };
                    return Answer::Leaf {
                        expected,
                        depth: 1,
                        nodes: 20,
                    };
                });
                return Ok(answers.collect());
            };
            let mut generator = Gen {
                live: vec![Live {
                    game: start.clone(),
                    depths: [1, 1],
                    nodes: None,
                    rows: Vec::new(),
                }],
                baseline: [[[0.5; 4]; 2]; 2],
                rng: 1,
                ready: Vec::new(),
                rows: 0,
                roots: 0,
                kept: 0,
                decided: 0,
                gauged: 0,
                gap: (0.0, 0),
                agree: [0; 3],
                real: [0; 3],
                times: [0; 4],
                labels: None,
            };
            let openings = [start.clone()];
            step(
                &mut generator,
                &openings,
                &knobs,
                &mut gpu,
                &mut stockfish,
                &|| 0,
            )
            .unwrap();
            let rows = &generator.live[0].rows;
            let found = rows
                .first()
                .map(|(root, _)| (root.target.len(), root.reversal));
            assert_eq!(found, expected, "{e4}");
            if let [(root, _)] = rows.as_slice()
                && knobs.hard_target
            {
                let star = if expected == Some((1, true)) {
                    winner
                } else {
                    plain
                };
                assert_eq!(root.target, [(star, 1.0)]);
            }
            assert_eq!(generator.agree, agree, "{e4}");
        }
    }

    // Stockfish's move is a* whatever C[0] is. π_t prefers C[0] = a2a3 at
    // raw score `top` over e2e4 at 1; Stockfish answers `mv` at `cp` or
    // `mate`. Per case the kept target, the decided roots and the oracle
    // jobs; decided roots keep at `keep_decided`.
    #[test]
    fn oracle_targets_and_decides() {
        let start = game::initial();
        // Black's king is in check with Kh7 its one legal move.
        let forced = game::from_fen("R6k/8/5K2/8/8/8/8/8 b - - 0 1").unwrap();
        let cases = [
            // C[0] hangs the queen at −854 cp: decided, kept at 1.
            (&start, 3.0, "e2e4", -854, None, 1.0, Some("e2e4"), 1, 1),
            (&start, 3.0, "a2a3", 700, None, 0.0, None, 1, 1),
            (&start, 3.0, "a2a3", 400, None, 0.0, Some("a2a3"), 0, 1),
            (&start, 3.0, "e2e4", 0, Some(2), 0.0, Some("e2e4"), 0, 1),
            (&start, 3.0, "e2e4", 0, Some(-2), 0.0, None, 1, 1),
            // π_t(C[0]) = 0.998 is past FORCED, yet the oracle corrects it.
            (&start, 9.0, "e2e4", 0, None, 0.0, Some("e2e4"), 0, 1),
            (&forced, 9.0, "h8h7", 0, None, 0.0, None, 0, 0),
        ];
        for (root, top, mv, cp, mate, keep_decided, target, decided, sent) in cases {
            let legal = game::legal_cells(root);
            let cell = |text| {
                let mv = game::parse_uci(root, text).unwrap();
                let (_, cell) = legal.iter().find(|&&(m, _)| m == mv).unwrap();
                return u32::try_from(*cell).unwrap();
            };
            let mut gpu = |call: Call, games: &[&Game], cells: &[Vec<u32>]| {
                let (Call::Score(_) | Call::Anchor) = call else {
                    unreachable!("one step does not learn");
                };
                let rows = games.iter().zip(cells).map(|(game, cells)| {
                    let at_start = game.board.to_string() == start.board.to_string();
                    let score = |c| match at_start {
                        true if c == cell("a2a3") => top,
                        true if c == cell("e2e4") => 1.0,
                        _ => 0.0,
                    };
                    return cells.iter().map(|&c| score(c)).collect();
                });
                return Ok(Done::Scores(vec![rows.collect()]));
            };
            let mut jobs = 0u32;
            let mut stockfish = |batch: &[Job]| {
                let answers = batch.iter().map(|job| {
                    let Job::Oracle { nodes: 1000, .. } = job else {
                        panic!("oracles at 1000 nodes only");
                    };
                    jobs = jobs.strict_add(1);
                    return Answer::Oracle {
                        mv: String::from(mv),
                        cp,
                        mate,
                    };
                });
                return Ok(answers.collect());
            };
            let knobs = RlKnobs {
                hard_ply4_frac: 0.0,
                play_tau: 0.0,
                oracle_nodes: 1000,
                keep_decided,
                ..knobs()
            };
            let mut generator = Gen {
                live: vec![Live {
                    game: root.clone(),
                    depths: [1, 1],
                    nodes: None,
                    rows: Vec::new(),
                }],
                baseline: [[[0.5; 4]; 2]; 2],
                rng: 1,
                ready: Vec::new(),
                rows: 0,
                roots: 0,
                kept: 0,
                decided: 0,
                gauged: 0,
                gap: (0.0, 0),
                agree: [0; 3],
                real: [0; 3],
                times: [0; 4],
                labels: None,
            };
            let openings = [start.clone()];
            step(
                &mut generator,
                &openings,
                &knobs,
                &mut gpu,
                &mut stockfish,
                &|| 0,
            )
            .unwrap();
            let kept = generator.live[0]
                .rows
                .first()
                .map(|(r, _)| r.target.clone());
            let case = format!("{mv} {cp} {mate:?}");
            assert_eq!(kept, target.map(|t| vec![(cell(t), 1.0)]), "{case}");
            assert_eq!((generator.decided, jobs), (decided, sent), "{case}");
        }
    }

    #[test]
    fn multipv_worked_cases() {
        // RUN10 spec §1 at α 0.5, ε 0.05, τ 25: π_t over the six lines,
        // their scores and π' to three places; the entropy and argmax follow.
        let mate_in_two = score_cp(0, Some(2));
        for (pi, scores, expected) in [
            // (a) quiet ties: the student's pick, 2 cp worse, leads.
            (
                [0.15, 0.40, 0.20, 0.15, 0.07, 0.03],
                [20.0, 18.0, 15.0, 5.0, -20.0, -100.0],
                [0.241, 0.364, 0.228, 0.132, 0.033, 0.001],
            ),
            // (b) a hidden tactic the student gives 0.01.
            (
                [0.01, 0.80, 0.06, 0.05, 0.04, 0.04],
                [100.0, 40.0, 35.0, 25.0, 10.0, -10.0],
                [0.652, 0.237, 0.053, 0.032, 0.018, 0.008],
            ),
            // (c) mate in 2 against +300.
            (
                [0.05, 0.60, 0.10, 0.10, 0.10, 0.05],
                [mate_in_two, 300.0, 280.0, 260.0, 230.0, 180.0],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ),
            // (d) the student's favourite hangs the queen.
            (
                [0.10, 0.15, 0.70, 0.02, 0.02, 0.01],
                [50.0, 40.0, -750.0, -800.0, -850.0, -900.0],
                [0.549, 0.451, 0.0, 0.0, 0.0, 0.0],
            ),
        ] {
            let lines = (0..6).zip(scores).collect::<Vec<_>>();
            let (target, divergence) = target_multipv(&pi, &lines, 0.5, 0.05, 25.0);
            // Rounded to three places.
            for (t, e) in target.iter().zip(expected) {
                assert!((t - e).abs() <= 5e-4, "{pi:?}: {target:?}");
            }
            assert!((divergence - kl(&target, &pi)).abs() <= 1e-15);
        }
        // Lines off some legal moves leave them 0.
        let (target, _) = target_multipv(&[0.25; 4], &[(2, 10.0), (0, 10.0)], 0.5, 0.05, 25.0);
        assert_eq!(target, [0.5, 0.0, 0.5, 0.0]);
    }

    // From the start π_t prefers a2a3 (0.49) over e2e4 (0.07). Stockfish
    // answers e2e4 30 cp, a2a3 25, e2e4 again and d2d4 −200 (or line 1 at
    // `first`): π' covers the three distinct moves, its argmax a2a3 with
    // `multipv_hard`; line 1 at −854 cp decides the root.
    #[test]
    fn multipv_targets() {
        let start = game::initial();
        let legal = game::legal_cells(&start);
        let index = |text| {
            let mv = game::parse_uci(&start, text).unwrap();
            return legal.iter().position(|&(m, _)| m == mv).unwrap();
        };
        let cells = legal_u32(&legal);
        let (a3, e4, d4) = (index("a2a3"), index("e2e4"), index("d2d4"));
        let raw = (0..legal.len())
            .map(|a| match a {
                _ if a == a3 => 3.0,
                _ if a == e4 => 1.0,
                _ => 0.0,
            })
            .collect::<Vec<f32>>();
        let pi = policy(&raw);
        let lines = [(e4, 30.0), (a3, 25.0), (d4, -200.0)];
        let (soft, _) = target_multipv(&pi, &lines, 0.5, 0.05, 25.0);
        let sparse = |at: &[usize]| {
            let at = at.iter().map(|&a| (cells[a], soft[a] as f32));
            return at.collect::<Vec<_>>();
        };
        let mut expected = sparse(&[e4, a3, d4]);
        expected.sort_unstable_by_key(|&(c, _)| c);
        for (first, hard, keep_decided, target, decided) in [
            (30, false, 0.0, Some(expected), 0),
            (30, true, 0.0, Some(vec![(cells[a3], 1.0)]), 0),
            (-854, false, 0.0, None, 1),
        ] {
            let mut gpu = |call: Call, games: &[&Game], _: &[Vec<u32>]| {
                let (Call::Score(_) | Call::Anchor) = call else {
                    unreachable!("one step does not learn");
                };
                return Ok(Done::Scores(vec![vec![raw.clone(); games.len()]]));
            };
            let mut stockfish = |batch: &[Job]| {
                let answers = batch.iter().map(|job| {
                    let Job::MultiPv {
                        nodes: 1000,
                        multipv: 6,
                        ..
                    } = job
                    else {
                        panic!("lines at 1000 nodes only");
                    };
                    let text = ["e2e4", "a2a3", "e2e4", "d2d4"].map(String::from);
                    let lines = text.into_iter().zip([first, 25, 10, -200]);
                    return Answer::MultiPv {
                        lines: lines.map(|(mv, cp)| (mv, cp, None)).collect(),
                    };
                });
                return Ok(answers.collect());
            };
            let knobs = RlKnobs {
                hard_ply4_frac: 0.0,
                play_tau: 0.0,
                oracle_nodes: 1000,
                multipv: 6,
                multipv_hard: hard,
                keep_decided,
                ..knobs()
            };
            let mut generator = Gen {
                live: vec![Live {
                    game: start.clone(),
                    depths: [1, 1],
                    nodes: None,
                    rows: Vec::new(),
                }],
                baseline: [[[0.5; 4]; 2]; 2],
                rng: 1,
                ready: Vec::new(),
                rows: 0,
                roots: 0,
                kept: 0,
                decided: 0,
                gauged: 0,
                gap: (0.0, 0),
                agree: [0; 3],
                real: [0; 3],
                times: [0; 4],
                labels: None,
            };
            let openings = [start.clone()];
            step(
                &mut generator,
                &openings,
                &knobs,
                &mut gpu,
                &mut stockfish,
                &|| 0,
            )
            .unwrap();
            let kept = generator.live[0].rows.first().map(|(r, _)| {
                let mut target = r.target.clone();
                target.sort_unstable_by_key(|&(c, _)| c);
                return target;
            });
            assert_eq!(kept, target, "{first} {hard}");
            // a* is line 1, e2e4, off the d1 argmax: a real gap.
            let real = u32::from(target.is_some());
            assert_eq!(
                (generator.decided, generator.agree, generator.real),
                (decided, [0; 3], [real, 0, 0]),
                "{first} {hard}"
            );
        }
    }

    #[test]
    fn counts_agreement() {
        let mut counts = [0; 3];
        for (d1, d4) in [(true, None), (false, Some(true)), (true, Some(false))] {
            agree(&mut counts, d1, d4);
        }
        assert_eq!(counts, [2, 1, 2]);
    }

    #[test]
    fn listwise_masses() {
        let pi = [0.4, 0.3, 0.2, 0.1];
        let e6 = (-6.0f64).exp();
        for (pi, c, q, expected) in [
            // Equal Q: equal mass in C, ε off C by π_t.
            (
                &pi[..],
                &[0, 1][..],
                &[0.5, 0.5][..],
                &[0.475, 0.475, 0.05 * 0.2 / 0.3, 0.05 * 0.1 / 0.3][..],
            ),
            // A 0.1 gain at η 60 weighs e^6; no prior in C.
            (
                &pi,
                &[2, 0],
                &[0.5, 0.6],
                &[
                    0.95 / (1.0 + e6),
                    0.05 * 0.3 / 0.4,
                    0.95 * e6 / (1.0 + e6),
                    0.05 * 0.1 / 0.4,
                ],
            ),
            // π_t has no mass off C: ε splits evenly.
            (
                &[0.5, 0.5, 0.0, 0.0],
                &[1, 0],
                &[0.5, 0.5],
                &[0.475, 0.475, 0.025, 0.025],
            ),
            // Every legal move is in C: all mass on C.
            (&[0.7, 0.3], &[1, 0], &[0.5, 0.5], &[0.5, 0.5]),
        ] {
            let (target, _) = listwise(pi, c, q, 60.0, 0.05);
            // One exp, product and division per cell, near 1.
            for (t, e) in target.iter().zip(expected) {
                assert!((t - e).abs() <= 1e-15, "{pi:?} {c:?}: {target:?}");
            }
            assert!(
                (target.iter().sum::<f64>() - 1.0).abs() <= 1e-15,
                "{target:?}"
            );
        }
    }

    #[test]
    fn counts_real_gaps() {
        for (scored, at, margin, real) in [
            (&[(0.5, true)][..], 0, 0.0, false),
            (&[(0.5, false), (0.51, false)], 1, 0.0, false),
            (&[(0.5, false), (0.52, false)], 1, 0.0, true),
            (&[(0.5, false), (0.52, false)], 1, 0.03, false),
            (&[(0.5, false), (0.4, true)], 1, 0.03, true),
        ] {
            assert_eq!(real_gap(scored, at, margin), real, "{scored:?} {margin}");
        }
        // The kept real-gap roots count through `agree`: two real roots,
        // one at depth 4 whose d4 argmax is a*.
        let mut real = [0; 3];
        for d4 in [None, Some(true)] {
            agree(&mut real, true, d4);
        }
        assert_eq!(real, [2, 1, 1]);
    }

    // A trained sample: its moves, and per root its slot, target,
    // reference, played cell, advantage and reversal.
    type Seen = (
        String,
        Vec<(u32, Vec<(u32, f32)>, Vec<(u32, f32)>, u32, f32, bool)>,
    );

    // Answers from a hash of each job: depth 1 leaves, the middle legal
    // reply, and from a hashed legal move on up to `multipv` lines (one for
    // the oracle) 0, 15, 40 and 90 cp below a hashed line 1 within
    // ±1000 cp, so some roots are decided.
    fn fake_stockfish(jobs: &[Job]) -> Vec<Answer> {
        let answers = jobs.iter().map(|job| match job {
            Job::Leaf { fen, .. } => Answer::Leaf {
                expected: hash(fen, 7),
                depth: 1,
                nodes: 20,
            },
            Job::Reply { moves, .. } => {
                let legal = game::legal_moves(&replay(&moves.join(" ")));
                Answer::Reply(legal[legal.len() / 2].to_string())
            }
            Job::Oracle { moves, .. } | Job::MultiPv { moves, .. } => {
                let text = moves.join(" ");
                let legal = game::legal_moves(&replay(&text));
                let first = (hash(&text, 3) * legal.len() as f64) as usize;
                let top = (2000.0 * hash(&text, 5) - 1000.0) as i32;
                let count = match job {
                    Job::MultiPv { multipv, .. } => usize::try_from(*multipv).unwrap(),
                    _ => 1,
                };
                let lines = legal.iter().cycle().skip(first).zip([0, 15, 40, 90]);
                let mut lines = lines
                    .take(count.min(legal.len()))
                    .map(|(mv, below)| (mv.to_string(), top.strict_sub(below), None))
                    .collect::<Vec<_>>();
                match job {
                    Job::Oracle { .. } => {
                        let (mv, cp, mate) = lines.remove(0);
                        Answer::Oracle { mv, cp, mate }
                    }
                    _ => Answer::MultiPv { lines },
                }
            }
            Job::Search { .. } => panic!("no probe"),
        });
        return answers.collect();
    }

    // Per learner update of `train_labeled` with `stockfish`: its samples.
    fn trained(
        knobs: RlKnobs,
        stockfish: impl FnMut(&[Job]) -> io::Result<Vec<Answer>> + Send,
    ) -> io::Result<(Vec<Vec<Seen>>, String)> {
        let openings = ["e2e4 e7e5", "d2d4 d7d5 c2c4", "g1f3"].map(replay);
        let seen = Cell::new(Vec::new());
        let mut gpu = |call: Call, games: &[&Game], cells: &[Vec<u32>]| match call {
            Call::Score(exits) => {
                let weighted = exits.iter().filter(|&&w| w > 0).count();
                Ok(Done::Scores(fake_scores(games, cells, weighted)))
            }
            Call::Anchor => Ok(Done::Scores(fake_scores(games, cells, 1))),
            Call::Learn(samples, _) => {
                let rows = samples.iter().map(|s| s.roots.len()).sum::<usize>();
                assert!(rows >= knobs.rows);
                let mut updates = seen.take();
                let update = samples.iter().map(|s| {
                    let roots = s.roots.iter().map(|r| {
                        let (target, reference) = (r.target.clone(), r.reference.clone());
                        return (r.slot, target, reference, r.played, r.advantage, r.reversal);
                    });
                    return (uci_moves(&s.game).join(" "), roots.collect());
                });
                updates.push(update.collect());
                seen.set(updates);
                Ok(Done::Learned(LearnReport {
                    rows,
                    target_ce: 1.0,
                    kl_anchor: 0.0,
                    entropy: [1.0; 4],
                    norm: 1.0,
                    skipped: false,
                    flip_pct: 0.0,
                    visit_rms: 1.0,
                    lg_state: Lg::Frozen,
                }))
            }
        };
        let mut csv = Vec::new();
        let clock = || 0;
        let (rundir, report) = (Path::new("run"), &|_| {});
        train_labeled(
            &knobs,
            &openings,
            &[],
            rundir,
            &mut csv,
            &mut gpu,
            stockfish,
            &clock,
            report,
        )?;
        return Ok((seen.take(), String::from_utf8(csv).unwrap()));
    }

    #[test]
    fn replay_trains_the_fresh_batch_first() {
        let (once, _) = trained(
            RlKnobs {
                max_updates: 2,
                ..knobs()
            },
            |jobs: &[Job]| Ok(fake_stockfish(jobs)),
        )
        .unwrap();
        let (twice, csv) = trained(
            RlKnobs {
                replay: 2,
                max_updates: 3,
                ..knobs()
            },
            |jobs: &[Job]| Ok(fake_stockfish(jobs)),
        )
        .unwrap();
        // Round 2 trains its fresh batch, then round 1's again, and stops
        // at max_updates.
        assert_eq!(twice, [once[0].clone(), once[1].clone(), once[0].clone()]);
        let lines = csv.lines().collect::<Vec<_>>();
        assert_eq!(lines.len(), 4, "{csv}");
        let width = HEADER.split(',').count() + probe::COLUMNS.split(',').count();
        assert!(lines.iter().all(|l| l.split(',').count() == width), "{csv}");
        let rows = once[0].iter().map(|(_, roots)| roots.len()).sum::<usize>();
        assert!(lines[3].starts_with(&format!("3,0.0,{rows},")), "{csv}");
        // The replay update leaves targets_per_h blank.
        assert_eq!(lines[3].split(',').nth(4), Some(""), "{csv}");
    }

    #[test]
    fn book_skip_holds_out_the_first_openings() {
        // Of the three openings only g1f3 is past the first two.
        let knobs = RlKnobs {
            book_skip: 2,
            ..knobs()
        };
        let (updates, _) = trained(knobs, |jobs: &[Job]| Ok(fake_stockfish(jobs))).unwrap();
        let games = updates.iter().flatten().map(|(moves, _)| moves);
        assert!(games.clone().all(|moves| moves.starts_with("g1f3 ")));
        assert!(games.count() > 1);
    }

    // Async labels train the samples of labels in line: the same games,
    // rows, targets and advantages in the same order, here with decided
    // and low-KL roots dropped. The learner can take them at other update
    // boundaries, so the runs agree up to the shorter one's samples.
    #[test]
    fn async_labels_train_the_same_samples() {
        let multipv = || RlKnobs {
            oracle_nodes: 1000,
            multipv: 4,
            max_updates: 6,
            ..knobs()
        };
        let (in_line, _) = trained(multipv(), |jobs: &[Job]| Ok(fake_stockfish(jobs))).unwrap();
        // Slow labels keep batches out while games end.
        let slow = |jobs: &[Job]| {
            if let Some(Job::MultiPv { .. }) = jobs.first() {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
            return Ok(fake_stockfish(jobs));
        };
        let lagged = RlKnobs {
            async_label: true,
            ..multipv()
        };
        let (lagged, _) = trained(lagged, slow).unwrap();
        let (in_line, lagged) = (in_line.concat(), lagged.concat());
        let n = in_line.len().min(lagged.len());
        assert!(n >= 3, "{n}");
        assert_eq!(in_line[..n], lagged[..n]);
    }

    #[test]
    fn a_label_error_fails_the_run() {
        let stockfish = |jobs: &[Job]| match jobs.first() {
            Some(Job::MultiPv { .. }) => Err(ErrorKind::BrokenPipe.into()),
            _ => Ok(fake_stockfish(jobs)),
        };
        let knobs = RlKnobs {
            oracle_nodes: 1000,
            multipv: 4,
            async_label: true,
            ..knobs()
        };
        let error = trained(knobs, stockfish).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::BrokenPipe);
    }

    // A call sent while the labeler runs the first chunk of a label backlog
    // runs right after that chunk, before the rest; the backlog's answers
    // come back whole and in order.
    #[test]
    fn calls_wait_for_one_label_chunk() {
        let leaf = |n: usize| Job::Leaf {
            fen: n.to_string(),
            limit: Limit::Depth(1),
        };
        let (work, queue) = mpsc::channel();
        let (done, results) = mpsc::channel();
        let backlog = (0..4 * CHUNK).map(leaf).collect::<Vec<_>>();
        work.send(Work::Label(backlog)).unwrap();
        let (reply, answer) = mpsc::channel();
        let mut call = Some((work.clone(), Work::Now(vec![leaf(9999)], reply)));
        let mut ran = Vec::new();
        let mut stockfish = |jobs: &[Job]| {
            if let Some((work, now)) = call.take() {
                work.send(now).unwrap();
            }
            ran.push(jobs.len());
            let answers = jobs.iter().map(|job| {
                let Job::Leaf { fen, .. } = job else {
                    panic!("leaves only");
                };
                return Answer::Reply(fen.clone());
            });
            return Ok(answers.collect());
        };
        std::thread::scope(|scope| {
            scope.spawn(move || labeler(&queue, &done, &mut stockfish));
            let called = answer.recv().unwrap().unwrap();
            let [Answer::Reply(text)] = called.as_slice() else {
                panic!("one reply");
            };
            assert_eq!(text, "9999");
            let answers = results.recv().unwrap().unwrap();
            let texts = answers.iter().map(|a| match a {
                Answer::Reply(text) => text.clone(),
                _ => panic!("replies only"),
            });
            let expected = (0..4 * CHUNK).map(|n| n.to_string());
            assert!(texts.eq(expected));
            drop(work);
        });
        assert_eq!(ran, [CHUNK, 1, CHUNK, CHUNK, CHUNK]);
    }
}
