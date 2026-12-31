mod block;
mod checkpoint;
pub(crate) mod dispatch;
mod ladder;
mod learn;
pub(crate) mod model;
mod norms;
pub(crate) mod probe;
mod remote;
mod rl;
mod run;
mod selfplay;
mod stockfish;
mod tree;
mod uci;
mod update;

use crate::attention::CHANNELS;
use crate::attention::transport::{attn_transport, attn_transport_backward};
use crate::expansion::{UNITS, invalid, philox, widen};
use crate::rows::GAIN_LANES;
use crate::{KEYS, maps, policy, rows};
use block::{Board, Feed, History, MapFeedback, SavedRead, Scores};
use checkpoint::Checkpoint;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use dispatch::{Dispatch, Prior, Projection, Then, arg, grid, input, threads};
use game::MOVE_COUNT;
use game_records::{Record, read_game};
pub use ladder::{Variant, read_write_ladder};
use model::{Block, Layout, Model, Size, layout};
pub use norms::read_norms;
pub use probe::read_probe;
pub use remote::serve_leaves;
pub use rl::{Leaf, RlKnobs, read_write_rl};
pub(crate) use run::write_file;
pub use run::{RunLimit, read_heldout, read_write_run};
pub use selfplay::read_write_selfplay;
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, ErrorKind, Write};
use std::path::Path;
pub(crate) use stockfish::score_cp;
pub use stockfish::{
    Answer, Job, Limit, Stockfish, TEMPERATURE, open_stockfish, pentanomial_elo, read_jobs,
};
pub use uci::{read_legal, read_write_uci};

const SEED: u32 = 0;
// Pilot visits once on a third of updates, else three times.
const PILOT_DEPTHS: [u32; 3] = [1, 0, 2];

const SAMPLE_GAMES: usize = 4096;
const BATCH_GAMES: usize = 64;
const BATCH_ROOTS: usize = 8192;
// Middle attention keeps score peaks on every eighth attempt only.
const PEAK_ATTEMPTS: u32 = 8;

// One slot per real target. Each slot owns 64 mover-frame rows, in play order
// within its game. Only the loss reads targets. A batch for the current
// board's scores keeps every slot's history but only the asking roots' rows
// and targets: the history read alone joins boards (forward). `asks` holds
// each root's slot in root order; empty, the roots are the last slots.
// `soft` replaces the one-hot targets in the update (learn.rs).
struct Batch {
    games: usize,
    features: Vec<f32>,
    absolute: Vec<u32>,
    bounds: Vec<u32>,
    events: Vec<u32>,
    targets: Vec<u32>,
    asks: Vec<u32>,
    soft: Option<Soft>,
}

// A pass's soft targets: q's terms as (root · MOVE_COUNT + cell, value),
// summed into a dense table only when the pass runs, then per exit in visit
// order (c, s) per root (policy.rs::coefficient). `cells` lists the cells
// whose raw scores the update reports, at root `roots[j]` for entry j.
struct Soft {
    q: Vec<(usize, f32)>,
    scales: Vec<Vec<f32>>,
    roots: Vec<u32>,
    cells: Vec<u32>,
}

// Stop at the sample boundary before sorting. Every single read_game record
// fits, so only the first game of the next batch can be pending.
fn read_batch(
    input: &mut impl BufRead,
    pending: &mut Option<Record>,
    game_limit: usize,
    root_limit: usize,
) -> io::Result<Option<Batch>> {
    let mut games = Vec::new();
    let mut roots = 0usize;
    while games.len() < game_limit && roots < root_limit {
        if pending.is_none() {
            *pending = read_game(input)?;
        }
        let Some(game) = pending.take() else {
            break;
        };
        let next = roots.strict_add(game.decisions.len());
        if next > root_limit {
            *pending = Some(game);
            break;
        }
        games.push(game);
        roots = next;
    }
    games.sort_unstable_by_key(|game| game.decisions.len());
    return pack(games, roots);
}

// Pack whole games in the given order with their total root count.
fn pack(games: Vec<Record>, roots: usize) -> io::Result<Option<Batch>> {
    let Some(first) = games.first() else {
        return Ok(None);
    };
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
    let rows = &first.decisions[0].rows;
    let squares = roots.strict_mul(rows.len());
    batch
        .features
        .try_reserve(squares.strict_mul(rows[0].features.len()))?;
    batch.absolute.try_reserve(squares)?;
    batch.bounds.try_reserve(roots.strict_mul(2))?;
    batch.events.try_reserve(roots.strict_mul(4))?;
    batch.targets.try_reserve(roots)?;

    let index = |i: usize| u32::try_from(i).expect("batch slots and game indices fit in u32");
    for game in games {
        // A record's final move has no slot of its own.
        let slots = game.decisions.len();
        push_slots(&mut batch, &game.events[..slots.strict_sub(1)]);
        for decision in game.decisions {
            batch.targets.push(index(decision.target));
            for row in decision.rows {
                batch.absolute.push(index(row.absolute));
                batch.features.extend(row.features);
            }
        }
    }
    return Ok(Some(batch));
}

// One slot per board of a game that has played `events`, each with its
// game's bounds. Slot start uses only the learned start vector; each later
// slot sees the preceding absolute move.
fn push_slots(batch: &mut Batch, events: &[game::Event]) {
    let index = |i: usize| u32::try_from(i).expect("batch slots and game indices fit in u32");
    let start = batch.bounds.len() / 2;
    let end = start.strict_add(events.len()).strict_add(1);
    let moves = events.iter().map(|event| {
        [
            usize::from(event.black),
            event.origin,
            event.destination,
            event.suffix,
        ]
    });
    for event in std::iter::once([0; 4]).chain(moves) {
        batch.bounds.extend([index(start), index(end)]);
        batch.events.extend(event.map(index));
    }
}

// Ordinary blocks have no map.
enum Map {
    Prepare,
    Route(TensorHandle, usize),
    Apply(TensorHandle, usize),
}

struct Transport {
    bank: usize,
    r: TensorHandle,
    f: TensorHandle,
    partner: TensorHandle,
    u: TensorHandle,
}

// The map and, after a route, its fresh tanh T and transport.
struct MapUpdate {
    e: TensorHandle,
    route: Option<(TensorHandle, Transport)>,
}

struct Norm {
    x: TensorHandle,
    inv: TensorHandle,
}

struct Pair {
    route: Board,
    t: TensorHandle,
    transport: Transport,
    use_block: Board,
}

// The finish blocks, final gain and policy readout on one visit's exit.
struct Head {
    finish: Vec<Board>,
    final_norm: Norm,
    norm: TensorHandle,
    uw: TensorHandle,
    logits: TensorHandle,
}

// `head` is an earlier exit's (ALLDEPTHS); the deepest is Forward's.
struct Visit {
    entry: Norm,
    pairs: Vec<Pair>,
    exit: Norm,
    head: Option<Head>,
}

// Without keep, the saves are None or empty and heads hold no finish blocks.
// `scores` holds every exit's raw scores in visit order, the deepest last.
struct Forward {
    events: TensorHandle,
    bounds: TensorHandle,
    slots: Vec<u32>,
    asks: Vec<u32>,
    absolute: TensorHandle,
    padded: TensorHandle,
    spatial: Option<Board>,
    history: Option<History>,
    prepare: Vec<Board>,
    ones: TensorHandle,
    root: Option<Norm>,
    recalled: TensorHandle,
    visits: Vec<Visit>,
    head: Head,
    scores: Vec<TensorHandle>,
    targets: TensorHandle,
}

// Visit k reads its row of the visit vectors; past the last row the last.
fn visit_row(visit: usize, rows: usize) -> u32 {
    return u32::try_from(visit.min(rows).strict_sub(1)).expect("visit rows fit in u32");
}

#[cube(launch, no_contraction)]
fn recall(
    x: &[u16],
    root: &[u16],
    gain: &[f32],
    visits: &[f32],
    out: &mut [u16],
    bad: &mut [u32],
    row: u32,
) {
    let i = ABSOLUTE_POS;
    let c = i % gain.len();
    let vector = visits[usize::cast_from(row) * gain.len() + c];
    rows::store(
        widen(x[i]) + gain[c] * widen(root[i]) + vector,
        false,
        out,
        bad,
    );
}

#[cube(launch, no_contraction)]
fn extrapolate(x: &[u16], x1: &[u16], out: &mut [u16], bad: &mut [u32], omega: f32) {
    let i = ABSOLUTE_POS;
    let deep = widen(x[i]);
    rows::store(deep + omega * (deep - widen(x1[i])), false, out, bad);
}

impl Dispatch {
    fn transport(
        &mut self,
        a: &TensorHandle,
        e: &TensorHandle,
        bank: usize,
    ) -> io::Result<(TensorHandle, Transport)> {
        let (width, ..) = self.size.shape();
        let n = a.shape()[0];
        let r = self.empty::<f32>(n)?;
        let f = self.empty::<u16>(n)?;
        let partner = self.empty::<u16>(n)?;
        let (grid, units, bad) = self.owners(n / KEYS)?;
        maps::transport::launch(
            &self.client,
            grid,
            units,
            arg(a),
            arg(e),
            arg(&r),
            arg(&f),
            arg(&partner),
            arg(&bad),
            width,
            bank,
        );
        let u = self.empty::<u16>(n)?;
        let m = self.empty::<f32>(n)?;
        let cubes = n / (KEYS * CHANNELS);
        let bad = self.bad(cubes)?;
        attn_transport::launch(
            &self.client,
            dispatch::grid(cubes)?,
            CubeDim::new_1d(128),
            arg(&r),
            arg(&f),
            arg(&partner),
            arg(&u),
            arg(&m),
            arg(&bad),
        );
        return Ok((
            m,
            Transport {
                bank,
                r,
                f,
                partner,
                u,
            },
        ));
    }

    // From the route's compact bank A and fresh centered scores SC. The
    // route read the old map before this write.
    fn route_map(
        &mut self,
        a: &TensorHandle,
        sc: &TensorHandle,
        e: TensorHandle,
        bank: usize,
    ) -> io::Result<MapUpdate> {
        // The forward pass releases earlier blocks' scratch here.
        self.sync_writes()?;
        let (width, ..) = self.size.shape();
        let n = sc.shape()[0];
        let (m, transport) = self.transport(a, &e, bank)?;
        let t = self.empty::<f32>(n)?;
        self.write(&e);
        let (grid, units, bad) = self.owners(n)?;
        maps::write::launch(
            &self.client,
            grid,
            units,
            arg(sc),
            arg(&m),
            arg(&e),
            arg(&t),
            arg(&bad),
            width,
            bank,
        );
        return Ok(MapUpdate {
            e,
            route: Some((t, transport)),
        });
    }

    // One tied visit per weight. A visit with a nonzero weight is an exit:
    // its head reads the visit's normed output. The last weight is nonzero.
    // Without `keep` each block checks its writes and releases its saves
    // once run, so the peak is one block's work over the live rows; the
    // kernels and so the scores stay the same. A nonzero `omega` (scoring
    // only) gives the deepest head x + omega (x - x1), x1 the first visit's
    // normed output (LoopCD-Hidden); earlier heads read their own outputs.
    fn forward(
        &mut self,
        model: &Model<Projection>,
        batch: Batch,
        exits: &[u32],
        keep: bool,
        omega: f32,
    ) -> io::Result<Forward> {
        let roots = batch.targets.len();
        let rows = roots.strict_mul(KEYS);
        let (width, ..) = self.size.shape();
        let events = self.upload(batch.events)?;
        let bounds = self.upload(batch.bounds.clone())?;
        let absolute = self.upload(batch.absolute)?;
        let (board, time, padded) =
            self.read_inputs(model, batch.features, &events, &bounds, roots)?;
        let block =
            |d: &mut Self, weights: &Block<Projection>, x: &TensorHandle, map| -> io::Result<_> {
                let (norm, inv, prior) =
                    d.norm_for(x, &weights.read.gain, rows, &weights.read.q, false)?;
                let (q, k, v) = d.project_read(&norm, &weights.read, rows, prior)?;
                let (joined, [plain, turned], scores, next) = match map {
                    None => {
                        let (y, scans) = d.board_read(&model.shift, &q, &k, &v)?;
                        (y, scans, Scores::Ordinary, None)
                    }
                    Some(Map::Apply(e, bank)) => {
                        let (y, saved, scans) = d.board_map(&model.shift, &q, &k, &v, &e, bank)?;
                        (y, scans, Scores::Map(saved, bank), None)
                    }
                    Some(Map::Route(e, bank)) => {
                        let ([y, saved, sc, a], scans) =
                            d.board_route(&model.shift, &q, &k, &v, &e, bank)?;
                        let next = d.route_map(&a, &sc, e, bank)?;
                        (y, scans, Scores::Map(saved, bank), Some(next))
                    }
                    Some(Map::Prepare) => {
                        let (y, e, scans) = d.board_prepare(&model.shift, &q, &k, &v)?;
                        let next = Some(MapUpdate { e, route: None });
                        (y, scans, Scores::Prepare, next)
                    }
                };
                let middle = d.empty::<u16>(x.shape()[0])?;
                let o = [(&weights.read.o, Then::Skip(x, &middle))];
                d.project_shared(&joined, &o, rows, Some(Prior::Scanned(plain)))?;
                let (out, ff_inv, z) =
                    d.feed_forward(&middle, &weights.gain, &weights.up, &weights.down, rows)?;
                let read = SavedRead {
                    x: x.clone(),
                    inv,
                    q,
                    k,
                    v,
                    joined,
                    scan: Some(turned),
                };
                let ff = Feed {
                    middle,
                    inv: ff_inv,
                    z,
                };
                if !keep {
                    d.sync_writes()?;
                }
                Ok((out, next, Board { read, ff, scores }))
            };
        let head = |d: &mut Self, x: &TensorHandle| -> io::Result<Head> {
            let mut x = x.clone();
            let mut finish = Vec::new();
            for w in &model.finish {
                let (out, _, board) = block(d, w, &x, None)?;
                x = out;
                finish.extend(keep.then_some(board));
            }
            let (norm, inv) = d.norm(&x, &model.gain, rows)?;
            let projected = d.project(&norm, &model.policy, rows)?;
            let uw = d.cast(&projected)?;
            let logits = d.empty::<f32>(roots.strict_mul(MOVE_COUNT))?;
            let bad = d.bad(roots)?;
            policy::scores::launch(
                &d.client,
                dispatch::grid(roots)?,
                CubeDim::new_1d(128),
                arg(&uw),
                arg(&logits),
                arg(&bad),
            );
            Ok(Head {
                finish,
                final_norm: Norm { x, inv },
                norm,
                uw,
                logits,
            })
        };
        let (spatial, _, first) = block(self, &model.spatial, &board, None)?;
        let first = keep.then_some(first);
        let (combined, history) = self.read_history(
            model,
            &spatial,
            &time,
            &absolute,
            &batch.bounds,
            &batch.asks,
        )?;
        let history = keep.then_some(history);
        drop((board, spatial, time));
        let [before @ .., last] = model.prepare.as_slice() else {
            return Err(ErrorKind::InvalidInput.into());
        };
        let mut x = combined;
        let mut prepare = Vec::new();
        for w in before {
            let (out, _, board) = block(self, w, &x, None)?;
            x = out;
            prepare.extend(keep.then_some(board));
        }
        let (prepared, map, board) = block(self, last, &x, Some(Map::Prepare))?;
        prepare.extend(keep.then_some(board));
        let mut e = map.expect("preparation creates a map").e;
        let ones = self.upload(vec![1.0f32; width])?;
        let mut saved = Vec::new();
        let (root, root_inv) = self.norm(&prepared, &ones, rows)?;
        let prepared = keep.then_some(Norm {
            x: prepared,
            inv: root_inv,
        });
        let mut x = root.clone();
        let mut scores = Vec::new();
        let mut x1 = None;
        for (visit, &weight) in (1..).zip(exits) {
            let sum = self.recall(&x, &root, &model.recall, &model.visits, visit)?;
            let (mut used, inv) = self.norm(&sum, &ones, rows)?;
            let mut pairs = Vec::new();
            let (middle, _) = model.middle.as_chunks::<2>();
            for (bank, [route, apply]) in (0..).zip(middle) {
                let (routed, next, route) = block(self, route, &used, Some(Map::Route(e, bank)))?;
                let update = next.expect("route updates the map");
                e = update.e;
                let (t, transport) = update.route.expect("route reads its partner");
                let route = keep.then_some((route, t, transport));
                let (out, _, use_block) =
                    block(self, apply, &routed, Some(Map::Apply(e.clone(), bank)))?;
                used = out;
                if let Some((route, t, transport)) = route {
                    pairs.push(Pair {
                        route,
                        t,
                        transport,
                        use_block,
                    });
                }
            }
            let (next_x, exit_inv) = self.norm(&used, &ones, rows)?;
            let early = weight > 0 && visit < exits.len();
            let head = early.then(|| head(self, &next_x)).transpose()?;
            scores.extend(head.as_ref().map(|head| head.logits.clone()));
            if keep {
                saved.push(Visit {
                    entry: Norm { x: sum, inv },
                    pairs,
                    exit: Norm {
                        x: used,
                        inv: exit_inv,
                    },
                    head,
                });
            }
            if visit == 1 && omega != 0.0 {
                x1 = Some(next_x.clone());
            }
            x = next_x;
        }
        if let Some(x1) = x1 {
            x = self.extrapolate(&x, &x1, omega)?;
        }
        let head = head(self, &x)?;
        scores.push(head.logits.clone());
        return Ok(Forward {
            events,
            bounds,
            slots: batch.bounds,
            asks: batch.asks,
            absolute,
            padded,
            spatial: first,
            history,
            prepare,
            ones,
            root: prepared,
            recalled: root,
            visits: saved,
            head,
            scores,
            targets: self.upload(batch.targets)?,
        });
    }

    // LoopCD-Hidden's deepest head input in FP32, rounded once to BF16.
    fn extrapolate(
        &mut self,
        x: &TensorHandle,
        x1: &TensorHandle,
        omega: f32,
    ) -> io::Result<TensorHandle> {
        let n = x.shape()[0];
        let out = self.empty::<u16>(n)?;
        let bad = self.bad(n / UNITS)?;
        extrapolate::launch(
            &self.client,
            grid(n / UNITS)?,
            CubeDim::new_1d(threads(UNITS)),
            arg(x),
            input::<u16>(x1, n)?,
            arg(&out),
            arg(&bad),
            omega,
        );
        return Ok(out);
    }

    fn loss(&mut self, logits: &TensorHandle, targets: &TensorHandle) -> io::Result<TensorHandle> {
        let roots = targets.shape()[0];
        self.sync_writes()?;
        self.write(logits);
        let losses = self.empty::<f32>(roots)?;
        let bad = self.bad(roots)?;
        policy::loss::launch(
            &self.client,
            dispatch::grid(roots)?,
            CubeDim::new_1d(128),
            arg(targets),
            input::<f32>(logits, roots.strict_mul(MOVE_COUNT))?,
            arg(&losses),
            arg(&bad),
        );
        return Ok(losses);
    }

    // Each root's entropy from the probabilities `loss` left in place.
    fn entropy(&mut self, p: &TensorHandle) -> io::Result<TensorHandle> {
        let roots = p.shape()[0] / MOVE_COUNT;
        let out = self.empty::<f32>(roots)?;
        let bad = self.bad(roots)?;
        policy::entropy::launch(
            &self.client,
            dispatch::grid(roots)?,
            CubeDim::new_1d(128),
            arg(p),
            arg(&out),
            arg(&bad),
        );
        return Ok(out);
    }

    pub(crate) fn read_values(&self, tensor: &TensorHandle) -> io::Result<Vec<f32>> {
        let bytes = self
            .client
            .read_one(tensor.handle.clone())
            .map_err(io::Error::other)?;
        if bytes.len() != tensor.shape()[0].strict_mul(size_of::<f32>())
            || tensor.dtype != f32::cube_type()
        {
            return Err(ErrorKind::InvalidData.into());
        }
        return Ok(f32::from_bytes(&bytes).to_vec());
    }
}

// Keep the direct x path in full; the root gets gain x dX. As in
// rows.rs::norm_gain, lane l of GAIN_LANES sums rows l, l + GAIN_LANES, ...
// in order and adds root x dX to its gain partials and dX to its partials of
// visit row `row`.
#[cube(launch, no_contraction)]
fn recall_backward(
    dx: &[f32],
    root: &[u16],
    gain: &[f32],
    droot: &mut [f32],
    gains: &mut [f32],
    vectors: &mut [f32],
    bad: &mut [u32],
    row: u32,
    #[comptime] steps: usize,
) {
    let width = gain.len();
    let rows = dx.len() / width;
    let unit = ABSOLUTE_POS % UNITS;
    let mut g = Array::<f32>::new(steps);
    let mut v = Array::<f32>::new(steps);
    #[unroll]
    for step in 0..steps {
        g[step] = 0.0;
        v[step] = 0.0;
    }
    let mut failed = false;
    let mut first = CUBE_POS;
    while first < rows {
        #[unroll]
        for step in 0..steps {
            let c = step * UNITS + unit;
            let i = first * width + c;
            let value = droot[i] + dx[i] * gain[c];
            droot[i] = value;
            failed = failed || invalid(value);
            g[step] += widen(root[i]) * dx[i];
            v[step] += dx[i];
        }
        first += CUBE_COUNT;
    }
    let slot = CUBE_POS * (vectors.len() / CUBE_COUNT) + usize::cast_from(row) * width;
    #[unroll]
    for step in 0..steps {
        let c = step * UNITS + unit;
        gains[CUBE_POS * width + c] += g[step];
        vectors[slot + c] += v[step];
    }
    rows::report(failed, bad, UNITS);
}

// Sums the last visit first: ((fourth + third) + second) + first for four
// visits; fewer visits leave out the leading inputs.
#[cube(launch, no_contraction)]
fn merge_visits(
    fourth: &[f32],
    third: &[f32],
    second: &[f32],
    first: &[f32],
    out: &mut [f32],
    bad: &mut [u32],
    #[comptime] visits: u32,
) {
    let i = ABSOLUTE_POS;
    let start = if comptime!(visits == 4) {
        fourth[i] + third[i]
    } else {
        third[i]
    };
    let lead = if comptime!(visits == 2) {
        second[i]
    } else {
        start + second[i]
    };
    let sum = lead + first[i];
    out[i] = sum;
    rows::report(invalid(sum), bad, UNITS);
}

impl Dispatch {
    // `divisor` is the update's roots, over the exit's share of the weights
    // unless `soft` gives this exit's dense q and (c, s) per root.
    fn policy_backward(
        &mut self,
        targets: &TensorHandle,
        soft: Option<(&TensorHandle, &TensorHandle)>,
        p: &TensorHandle,
        uw: &TensorHandle,
        divisor: f32,
    ) -> io::Result<TensorHandle> {
        let boards = targets.shape()[0];
        input::<f32>(p, boards.strict_mul(MOVE_COUNT))?;
        let duw = self.empty::<f32>(uw.shape()[0])?;
        let bad = self.bad(boards)?;
        let (q, scales) = match soft {
            Some((q, scales)) => (
                input::<f32>(q, boards.strict_mul(MOVE_COUNT))?,
                input::<f32>(scales, boards.strict_mul(2))?,
            ),
            None => (arg(p), arg(p)),
        };
        policy::policy_backward::launch(
            &self.client,
            dispatch::grid(boards)?,
            CubeDim::new_1d(128),
            arg(targets),
            q,
            scales,
            arg(p),
            arg(uw),
            arg(&duw),
            arg(&bad),
            divisor,
            soft.is_some(),
        );
        self.sync_writes()?;
        return Ok(duw);
    }

    // Route feedback from the use block's compact bank dS: transport X
    // before the route's softmax reverse, direct score GC after it, and DF
    // for the map gradient.
    fn route_feedback(
        &mut self,
        b_use: &TensorHandle,
        t: &TensorHandle,
        h: &TensorHandle,
        transport: &Transport,
    ) -> io::Result<[TensorHandle; 3]> {
        let n = t.shape()[0];
        let (width, ..) = self.size.shape();
        let bank = transport.bank;
        self.sync_writes()?;
        self.write(h);
        let l = self.empty::<f32>(n)?;
        let gc = self.empty::<f32>(n)?;
        let df = self.empty::<f32>(n)?;
        let drp = self.empty::<f32>(n)?;
        let (grid, units, bad) = self.owners(n / KEYS)?;
        maps::write_backward::launch(
            &self.client,
            grid,
            units,
            arg(b_use),
            arg(t),
            arg(h),
            arg(&l),
            arg(&gc),
            arg(&df),
            arg(&drp),
            arg(&bad),
            width,
            bank,
        );
        let dr = self.empty::<f32>(n)?;
        let cubes = n / (KEYS * CHANNELS);
        self.sync_writes()?;
        self.write(&df);
        self.write(&drp);
        let bad = self.bad(cubes)?;
        attn_transport_backward::launch(
            &self.client,
            dispatch::grid(cubes)?,
            CubeDim::new_1d(128),
            arg(&transport.r),
            arg(&transport.f),
            arg(&transport.partner),
            arg(&transport.u),
            arg(&l),
            arg(&dr),
            arg(&df),
            arg(&drp),
            arg(&bad),
        );
        let x = self.empty::<f32>(n)?;
        let (grid, units, bad) = self.owners(n / KEYS)?;
        maps::transport_backward::launch(
            &self.client,
            grid,
            units,
            arg(&dr),
            arg(&drp),
            arg(&x),
            arg(&bad),
        );
        return Ok([x, gc, df]);
    }

    // E sees the route's dS before GC.
    fn map_backward(
        &mut self,
        df: &TensorHandle,
        h: &TensorHandle,
        ds: &TensorHandle,
        bank: usize,
    ) -> io::Result<()> {
        let n = df.shape()[0];
        let (width, ..) = self.size.shape();
        self.sync_writes()?;
        self.write(h);
        let (grid, units, bad) = self.owners(n)?;
        maps::map_backward::launch(
            &self.client,
            grid,
            units,
            arg(df),
            arg(h),
            arg(ds),
            arg(&bad),
            width,
            bank,
        );
        return Ok(());
    }

    // Each exit's head is reversed before its visit; its dX joins the deeper
    // visits' dX at the visit's normed output. With `shared` exits every
    // head writes its visit's zeroed scratch, which merge_tied sums.
    fn reverse(
        &mut self,
        layout: &Layout,
        model: &Model<Projection>,
        grad: &Model<TensorHandle>,
        mut saved: Forward,
        step: u32,
        roots: u32,
        exits: &[u32],
        shared: bool,
        soft: Option<(&TensorHandle, &[TensorHandle])>,
    ) -> io::Result<Vec<TensorHandle>> {
        let (Some(first), Some(history), Some(prepared)) = (
            saved.spatial.take(),
            saved.history.take(),
            saved.root.take(),
        ) else {
            return Err(ErrorKind::InvalidInput.into());
        };
        let n = prepared.x.shape()[0];
        let h = self.zeros(n)?;
        let root = self.zeros(n)?;
        let width = model.recall.shape()[0];
        let gains = self.zeros(GAIN_LANES.strict_mul(width))?;
        let vectors = self.zeros(GAIN_LANES.strict_mul(model.visits.shape()[0]))?;
        let fixed = |d: &mut Self, norm: &Norm, g: &TensorHandle| {
            d.norm_backward(&norm.x, &saved.ones, &norm.inv, g, None)
        };
        let block = |d: &mut Self,
                     w: &Block<Projection>,
                     g: &Block<TensorHandle>,
                     board: Board,
                     incoming: &TensorHandle,
                     visit: usize,
                     map: Option<MapFeedback<'_>>|
         -> io::Result<_> {
            let f = d.board_feedback(w, g, &board, incoming, step, visit)?;
            let shifts = (&model.shift, &grad.shift);
            d.board_backward(w, g, &board, &f, shifts, map, step, visit)
        };
        // Exit k of K has weight W_k / sum W of the update's mean loss and
        // draw code K - k: the deepest exit draws as an unweighted update.
        // Soft targets carry each root's exit share in s instead.
        let total = exits.iter().map(|&w| f64::from(w)).sum::<f64>();
        let reversed = |d: &mut Self,
                        grads: &Model<TensorHandle>,
                        head: Head,
                        visit: usize,
                        code: usize|
         -> io::Result<TensorHandle> {
            let weight = f64::from(exits[visit.strict_sub(1)]);
            let (soft, divisor) = match soft {
                Some((q, scales)) => (Some((q, &scales[visit.strict_sub(1)])), f64::from(roots)),
                None => (None, f64::from(roots) * (total / weight)),
            };
            let (targets, logits, uw) = (&saved.targets, &head.logits, &head.uw);
            let duw = d.policy_backward(targets, soft, logits, uw, divisor as f32)?;
            drop((head.logits, head.uw));
            let g = d.cast(&duw)?;
            let dn =
                d.project_backward(&head.norm, &model.policy, &g, &grads.policy, step, code)?;
            let last = head.final_norm;
            let dy = d.norm_backward(&last.x, &model.gain, &last.inv, &dn, Some(&grads.gain))?;
            d.sync_writes()?;
            drop((duw, g, dn, last, head.norm));
            let mut dx = dy;
            for ((w, g), board) in model
                .finish
                .iter()
                .zip(&grads.finish)
                .zip(head.finish)
                .rev()
            {
                dx = block(d, w, g, board, &dx, code, None)?.0;
            }
            Ok(dx)
        };

        // Each call has distinct scratch only at main depth. Displacement
        // always accumulates directly into the one shared final table.
        let depth = saved.visits.len();
        let repeated = depth > 1;
        let mut deepest = Some(saved.head);
        let mut carried = None;
        let mut contributions = Vec::new();
        while let Some(v) = saved.visits.pop() {
            let visit = saved.visits.len().strict_add(1);
            let scratch = if repeated {
                let slab = if shared {
                    self.zeros(layout.values)?
                } else {
                    self.empty::<f32>(layout.values)?
                };
                self.sync_writes()?;
                let views = self.gradients(layout, &slab)?;
                contributions.push(slab);
                Some(views)
            } else {
                None
            };
            let grads = scratch.as_ref().unwrap_or(grad);
            let head = v.head.or_else(|| deepest.take());
            let into = if shared { grads } else { grad };
            let code = depth.strict_sub(visit);
            let dh = head
                .map(|head| reversed(self, into, head, visit, code))
                .transpose()?;
            let mut dx = match (carried.take(), dh) {
                (Some(dx), Some(dh)) => self.sum(&dx, &dh)?,
                (dx, dh) => dx.or(dh).ok_or(ErrorKind::InvalidInput)?,
            };
            dx = fixed(self, &v.exit, &dx)?;
            let (weights, _) = model.middle.as_chunks::<2>();
            let (grads, _) = grads.middle.as_chunks::<2>();
            for (([w, apply], [g, dg]), pair) in weights.iter().zip(grads).zip(v.pairs).rev() {
                let (routed, b) = block(self, apply, dg, pair.use_block, &dx, visit, None)?;
                let b = b.ok_or(ErrorKind::InvalidInput)?;
                let f = self.board_feedback(w, g, &pair.route, &routed, step, visit)?;
                let [x, gc, df] = self.route_feedback(&b, &pair.t, &h, &pair.transport)?;
                let (next, ds) = self.board_backward(
                    w,
                    g,
                    &pair.route,
                    &f,
                    (&model.shift, &grad.shift),
                    Some(MapFeedback::Route([&x, &gc])),
                    step,
                    visit,
                )?;
                self.map_backward(
                    &df,
                    &h,
                    &ds.ok_or(ErrorKind::InvalidInput)?,
                    pair.transport.bank,
                )?;
                dx = next;
            }
            dx = fixed(self, &v.entry, &dx)?;
            let partials = [&root, &gains, &vectors];
            self.recall_backward(&dx, &saved.recalled, &model.recall, partials, visit)?;
            carried = Some(dx);
        }
        self.recall_totals(&gains, &vectors, &grad.recall, &grad.visits)?;
        let dx = carried.ok_or(ErrorKind::InvalidInput)?;
        let both = self.sum(&dx, &root)?;
        let mut combined = fixed(self, &prepared, &both)?;
        // Only the last prepare block wrote the map.
        let mut initial = Some(MapFeedback::Prepare(&h));
        for ((w, g), board) in model
            .prepare
            .iter()
            .zip(&grad.prepare)
            .zip(saved.prepare)
            .rev()
        {
            combined = block(self, w, g, board, &combined, 0, initial.take())?.0;
        }
        let (spatial, dt) = self.history_backward(
            model,
            grad,
            &history,
            &saved.absolute,
            &saved.slots,
            &saved.asks,
            &combined,
            step,
        )?;
        let (dx, _) = block(
            self,
            &model.spatial,
            &grad.spatial,
            first,
            &spatial,
            0,
            None,
        )?;
        self.inputs_backward(
            model,
            grad,
            &saved.padded,
            &saved.events,
            &saved.bounds,
            &dx,
            &dt,
        )?;
        return Ok(contributions);
    }

    // Visit `visit`'s input x + gain * root + its row of the visit vectors.
    fn recall(
        &mut self,
        x: &TensorHandle,
        root: &TensorHandle,
        gain: &TensorHandle,
        visits: &TensorHandle,
        visit: usize,
    ) -> io::Result<TensorHandle> {
        let (n, width) = (x.shape()[0], gain.shape()[0]);
        let sum = self.empty::<u16>(n)?;
        let bad = self.bad(n / UNITS)?;
        recall::launch(
            &self.client,
            grid(n / UNITS)?,
            CubeDim::new_1d(threads(UNITS)),
            arg(x),
            input::<u16>(root, n)?,
            arg(gain),
            arg(visits),
            arg(&sum),
            arg(&bad),
            visit_row(visit, visits.shape()[0] / width),
        );
        return Ok(sum);
    }

    // Visit `visit`'s recall reverse from its input gradient dX: adds
    // gain x dX to the root gradient and its lane sums to the gain and
    // visit-vector partials.
    fn recall_backward(
        &mut self,
        dx: &TensorHandle,
        recalled: &TensorHandle,
        gain: &TensorHandle,
        [root, gains, vectors]: [&TensorHandle; 3],
        visit: usize,
    ) -> io::Result<()> {
        let (n, width) = (dx.shape()[0], gain.shape()[0]);
        let rows = vectors.shape()[0] / GAIN_LANES / width;
        for tensor in [root, gains, vectors] {
            self.write(tensor);
        }
        let bad = self.bad(GAIN_LANES)?;
        recall_backward::launch(
            &self.client,
            grid(GAIN_LANES)?,
            CubeDim::new_1d(threads(UNITS)),
            input::<f32>(dx, n)?,
            input::<u16>(recalled, n)?,
            arg(gain),
            input::<f32>(root, n)?,
            input::<f32>(gains, GAIN_LANES.strict_mul(width))?,
            arg(vectors),
            arg(&bad),
            visit_row(visit, rows),
            width / UNITS,
        );
        return Ok(());
    }

    // Fold the lane partials into the recall gain and visit-vector gradients.
    fn recall_totals(
        &mut self,
        gains: &TensorHandle,
        vectors: &TensorHandle,
        dgain: &TensorHandle,
        dvisits: &TensorHandle,
    ) -> io::Result<()> {
        for (partials, total) in [(gains, dgain), (vectors, dvisits)] {
            let channels = total.shape()[0];
            self.write(total);
            let bad = self.bad(channels)?;
            rows::ff_gain_total::launch(
                &self.client,
                grid(channels)?,
                CubeDim::new_1d(threads(UNITS)),
                input::<f32>(partials, GAIN_LANES.strict_mul(channels))?,
                arg(total),
                arg(&bad),
            );
        }
        return Ok(());
    }

    fn merge_tied(
        &mut self,
        slab: &TensorHandle,
        grad: &Model<TensorHandle>,
        calls: &[TensorHandle],
        heads: bool,
    ) -> io::Result<()> {
        if calls.is_empty() {
            return Ok(());
        }
        let [extra @ .., second, first] = calls else {
            return Err(ErrorKind::InvalidInput.into());
        };
        if extra.len() > 2 {
            return Err(ErrorKind::InvalidInput.into());
        }
        let third = extra.last().unwrap_or(second);
        let visits = u32::try_from(calls.len()).expect("at most four visits");
        // Only adjacent written views can share a launch. In physical order
        // the views form four spans: square matrices, up, down and gains.
        // Shared exits add the finish blocks, final gain and policy.
        let (finish, readout) = if heads {
            (&grad.finish[..], vec![&grad.gain, &grad.policy])
        } else {
            (&[][..], Vec::new())
        };
        let mut ranges = grad
            .middle
            .iter()
            .chain(finish)
            .flat_map(|w| {
                let r = &w.read;
                [&r.gain, &w.gain, &r.q, &r.k, &r.v, &r.o, &w.up, &w.down]
            })
            .chain(readout)
            .map(|v| {
                let offset = v.handle.offset_start.unwrap_or(0);
                let start =
                    usize::try_from(offset).expect("model offsets fit in usize") / size_of::<f32>();
                (start, start.strict_add(v.shape()[0]))
            })
            .collect::<Vec<_>>();
        ranges.sort_unstable();
        let mut ranges = ranges.into_iter().peekable();
        while let Some((start, mut end)) = ranges.next() {
            while let Some((_, next)) = ranges.next_if(|&(i, _)| i == end) {
                end = next;
            }
            let n = end.strict_sub(start);
            let view = |slab| self.view::<f32>(slab, start, n);
            let out = view(slab)?;
            let fourth = view(extra.first().unwrap_or(third))?;
            let a = view(third)?;
            let b = view(second)?;
            let c = view(first)?;
            self.write(&out);
            let bad = self.bad(n / UNITS)?;
            merge_visits::launch(
                &self.client,
                grid(n / UNITS)?,
                CubeDim::new_1d(threads(UNITS)),
                arg(&fourth),
                arg(&a),
                arg(&b),
                arg(&c),
                arg(&out),
                arg(&bad),
                visits,
            );
        }
        return Ok(());
    }
}

// One exit after `visits` visits: a scoring forward or a drawn-depth update.
fn deepest(visits: usize) -> Vec<u32> {
    return (1..=visits).map(|k| u32::from(k == visits)).collect();
}

// XL depth weights: at most four, the deepest nonzero (dispatch.rs::draws
// encodes four tied visits), summing to at most 2^32 so `draw` covers them.
fn drawable(weights: &[u32]) -> bool {
    let sum = weights
        .iter()
        .map(|&w| u64::from(w))
        .fold(0, u64::strict_add);
    return weights.len() <= Size::Xl.shape().4
        && weights.last().is_some_and(|&w| w > 0)
        && sum <= 1 << 32;
}

// Index d from 1 with probability weights[d - 1] / sum, addressed by the
// update and a lane: 0 for its depth, 1 + n for its game n. Rejecting the
// top 2^32 mod sum values gives every residue the same number of preimages.
fn draw(step: u32, lane: u32, weights: &[u32]) -> usize {
    let n = weights
        .iter()
        .map(|&w| u64::from(w))
        .fold(0, u64::strict_add);
    let span = 1u64 << 32;
    let end = span.strict_sub(span % n);
    let mut retry = 0u32;
    loop {
        let mut words = [u64::from(step), u64::from(retry), u64::from(lane), 0];
        philox(&mut words, u64::from(SEED), 1);
        if words[0] < end {
            let residue = words[0] % n;
            let mut start = 0u64;
            return (1..)
                .zip(weights)
                .find_map(|(depth, &w)| {
                    start = start.strict_add(u64::from(w));
                    (residue < start).then_some(depth)
                })
                .expect("the residue is below the sum");
        }
        retry = retry.strict_add(1);
    }
}

struct Gradient {
    values: TensorHandle,
    total: TensorHandle,
}

// Logging only: pre-clip norms of the tied middle and of all other groups,
// the largest |Q·K|/8 per visit and middle block (visit by visit; empty
// unless the attempt is a multiple of PEAK_ATTEMPTS), and the mean
// log-sum-exp of the deepest exit's move scores, and each exit's visit, mean
// loss per move and losses in packed order. With soft targets, per exit the
// raw scores at the reported cells and each root's entropy, else empty.
struct Diagnostics {
    middle: f32,
    rest: [f32; 3],
    peaks: Vec<f32>,
    log_z: f64,
    exits: Vec<(usize, f64, Vec<f32>)>,
    soft: Vec<(Vec<f32>, Vec<f32>)>,
}

// The summed gradient, mean loss per move and gradient norm, each move's
// loss in packed order, and the update's diagnostics.
type Accumulation = (Gradient, f64, f32, Vec<f32>, Diagnostics);

// Entry j's raw score at cell j of root j, read before `loss` overwrites
// the scores with probabilities.
#[cube(launch, no_contraction)]
fn legal_scores(roots: &[u32], cells: &[u32], logits: &[f32], out: &mut [f32], bad: &mut [u32]) {
    let j = ABSOLUTE_POS;
    let mut failed = false;
    if j < out.len() {
        let root = usize::cast_from(roots[j]);
        let value = logits[root * MOVE_COUNT + usize::cast_from(cells[j])];
        out[j] = value;
        failed = invalid(value);
    }
    rows::report(failed, bad, UNITS);
}

// The first tied middle group: after 13 globals and the spatial, time and
// preparation blocks of eight groups each (model.rs::groups).
fn middle_group(stages: usize) -> usize {
    return stages.strict_add(2).strict_mul(8).strict_add(13);
}

// QK-Clip (Kimi K2's MuonClip) per tied middle block, on a sampled attempt
// after its update: a block whose largest |Q·K|/8 over the visits exceeds
// tau gets master W_q and W_k, groups 2 and 3 of its eight, each scaled by
// sqrt(tau / peak). The score is bilinear in them (no bias, norm or rotation
// on Q or K), so the peak becomes tau. An unsampled attempt has no peaks and
// never clips. Returns (group, scale) pairs.
fn qk_clips(peaks: &[f32], size: Size, tau: f32) -> Vec<(usize, f32)> {
    let (_, _, stages, pairs, _) = size.shape();
    let blocks = pairs.strict_mul(2);
    let start = middle_group(stages);
    return (0..blocks)
        .filter_map(|b| {
            let peak = peaks
                .iter()
                .skip(b)
                .step_by(blocks)
                .fold(0.0f32, |m, &x| m.max(x));
            (peak > tau).then(|| (start.strict_add(b.strict_mul(8)), (tau / peak).sqrt()))
        })
        .flat_map(|(group, s)| [(group.strict_add(2), s), (group.strict_add(3), s)])
        .collect();
}

// Pre-clip norms from the FP32 group partials, each summed in logical order
// as norm_total sums them all: the tied middle, then the rest split into the
// input side (globals, spatial, time, prepare), the finish blocks, and the
// readout (final gain and policy, globals 11 and 12). The middle is the 2K
// blocks of eight groups before the `stages` finish blocks; XL's recall
// groups after them count as input (model.rs::groups).
fn split_norm(partials: &[f32], size: Size) -> (f32, [f32; 3]) {
    let (_, _, stages, pairs, _) = size.shape();
    let start = middle_group(stages);
    let end = start.strict_add(pairs.strict_mul(16));
    let last = end.strict_add(stages.strict_mul(8));
    let middle = partials[start..end].iter().sum::<f32>();
    let input = partials[..11]
        .iter()
        .chain(&partials[13..start])
        .chain(&partials[last..])
        .sum::<f32>();
    let finish = partials[end..last].iter().sum::<f32>();
    let readout = partials[11..13].iter().sum::<f32>();
    return (middle.sqrt(), [input, finish, readout].map(f32::sqrt));
}

struct Training {
    layout: Layout,
    offsets: TensorHandle,
    master: TensorHandle,
    first: TensorHandle,
    second: TensorHandle,
    step: u32,
}

impl Dispatch {
    fn read_window(
        &mut self,
        model: &Model<Projection>,
        path: &Path,
        games: usize,
        roots: usize,
        depth: usize,
    ) -> io::Result<(usize, u32, f64, f64)> {
        let mut input = BufReader::new(File::open(path)?);
        let mut remaining = games;
        let mut pending = None;
        let mut count = 0u32;
        let mut total = 0.0f64;
        while remaining > 0 {
            let Some(batch) = read_batch(&mut input, &mut pending, remaining, roots)? else {
                if self.size == Size::Pilot || count == 0 {
                    return Err(ErrorKind::UnexpectedEof.into());
                }
                break;
            };
            remaining = remaining.strict_sub(batch.games);
            let Forward {
                head: Head { logits, .. },
                targets,
                ..
            } = self.forward(model, batch, &deepest(depth), true, 0.0)?;
            let loss = self.loss(&logits, &targets)?;
            let values = self.read_phase(&[loss])?.ok_or(ErrorKind::InvalidData)?;
            count = count.strict_add(u32::try_from(values.len()).expect("a batch fits in u32"));
            total += values.into_iter().map(f64::from).sum::<f64>();
        }
        let scored = games.strict_sub(remaining);
        return Ok((scored, count, total, total / f64::from(count)));
    }

    // One pass forward and back per batch, each with every exit. Each pass
    // uses the full update divisor before BF16 rounding and addresses draws
    // by its offset in the packed update.
    fn read_accumulation(
        &mut self,
        state: &Training,
        model: &Model<Projection>,
        passes: Vec<Batch>,
        attempt: u32,
        exits: &[u32],
    ) -> io::Result<Option<Accumulation>> {
        let count = passes
            .iter()
            .map(|batch| batch.targets.len())
            .fold(0, usize::strict_add);
        let roots = u32::try_from(count).map_err(io::Error::other)?;
        let layout = &state.layout;
        // ff_add needs whole cubes. Every pass zeros the displacement table
        // and the unused tail, which is never exposed to the norm or optimizer.
        let padded = layout.values.div_ceil(UNITS).strict_mul(UNITS);
        // Exits in visit order with their weights; the last is the deepest.
        let weighted = (1..)
            .zip(exits)
            .filter(|&(_, &w)| w > 0)
            .collect::<Vec<_>>();
        let shared = weighted.len() > 1;
        let mut losses = weighted.iter().map(|_| Vec::new()).collect::<Vec<_>>();
        // Soft passes: per exit the raw scores at the reported cells and
        // each root's entropy, in packed order.
        let mut reported = weighted
            .iter()
            .map(|_| (Vec::new(), Vec::new()))
            .collect::<Vec<_>>();
        let mut cells = 0usize;
        let mut scores = Vec::new();
        let mut peaks = Vec::new();
        let sampled = attempt.is_multiple_of(PEAK_ATTEMPTS);
        let mut accumulated = None;
        self.first_root = 0;
        for mut batch in passes {
            let n = u32::try_from(batch.targets.len()).expect("a pass fits in u32");
            let soft = batch.soft.take();
            self.peaks = sampled.then_some(Vec::new());
            let saved = self.forward(model, batch, exits, true, 0.0);
            if let Some(found) = self.peaks.take() {
                peaks.extend(found);
            }
            let saved = saved?;
            let order = self.upload((0..n).collect())?;
            scores.push(self.legal_scores(&saved.head.logits, &order, &saved.targets)?);
            let soft = soft
                .map(|soft| -> io::Result<_> {
                    cells = cells.strict_add(soft.cells.len());
                    let scales = soft.scales.into_iter().map(|s| self.upload(s));
                    let scales = scales.collect::<io::Result<Vec<_>>>()?;
                    let cells = usize::try_from(n).expect("u32 fits in usize");
                    let cells = cells.strict_mul(MOVE_COUNT);
                    let mut dense = Vec::new();
                    dense.try_reserve(cells)?;
                    dense.resize(cells, 0.0f32);
                    soft.q.iter().for_each(|&(i, value)| dense[i] += value);
                    let q = self.upload(dense)?;
                    Ok((
                        q,
                        scales,
                        self.upload(soft.roots)?,
                        self.upload(soft.cells)?,
                    ))
                })
                .transpose()?;
            for ((exit, logits), (raw, entropy)) in
                losses.iter_mut().zip(&saved.scores).zip(&mut reported)
            {
                if let Some((_, _, roots, cells)) = &soft {
                    raw.push(self.legal_scores(logits, roots, cells)?);
                }
                exit.push(self.loss(logits, &saved.targets)?);
                if soft.is_some() {
                    entropy.push(self.entropy(logits)?);
                }
            }
            let slab = self.zeros(padded)?;
            self.sync_writes()?;
            let grad = self.gradients(layout, &slab)?;
            let targets = soft.as_ref().map(|(q, scales, ..)| (q, scales.as_slice()));
            let calls = self.reverse(
                layout, model, &grad, saved, attempt, roots, exits, shared, targets,
            )?;
            self.merge_tied(&slab, &grad, &calls, shared)?;
            drop(calls);
            accumulated = Some(if let Some(prior) = accumulated {
                self.sum(&prior, &slab)?
            } else {
                slab
            });
            self.first_root = self.first_root.strict_add(n);
        }
        let slab = accumulated.ok_or(ErrorKind::InvalidInput)?;
        let values = self.view::<f32>(&slab, 0, layout.values)?;
        let (partials, total) = self.gradient_norm(&state.offsets, &values)?;
        // A diagnostic is nonfinite only if a checked status already vetoes.
        let lengths = peaks.iter().map(|p| p.shape()[0]).collect::<Vec<_>>();
        let mut losses = losses.concat();
        losses.extend(scores);
        let soft = !reported[0].1.is_empty();
        for (raw, entropy) in reported {
            losses.extend(raw);
            losses.extend(entropy);
        }
        losses.extend(peaks);
        losses.extend([partials, total.clone()]);
        let Some(mut results) = self.read_phase(&losses)? else {
            return Ok(None);
        };
        // Reporting only: clip still uses the device's FP32 sum of squares.
        let norm = results.pop().expect("one norm total").sqrt();
        let sum = |values: &[f32]| values.iter().map(|&x| f64::from(x)).sum::<f64>();
        let scored = count.strict_mul(weighted.len());
        let per_exit = results[..scored].chunks(count).collect::<Vec<_>>();
        // Each move's loss is the weighted mean over the exits, so the update's
        // mean is sum W_k L_k / sum W. One exit's weight share is exactly 1.
        let all = weighted.iter().map(|&(_, &w)| f64::from(w)).sum::<f64>();
        let moves = (0..count)
            .map(|i| {
                let exits = weighted.iter().zip(&per_exit);
                exits
                    .map(|(&(_, &w), l)| f64::from(l[i]) * (f64::from(w) / all))
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        let mean = moves.iter().sum::<f64>() / f64::from(roots);
        let logits = scored.strict_add(count);
        let width = if soft { cells.strict_add(count) } else { 0 };
        let stats = logits.strict_add(width.strict_mul(weighted.len()));
        let soft = results[logits..stats]
            .chunks(width.max(1))
            .map(|exit| {
                let (raw, entropy) = exit.split_at(cells);
                (raw.to_vec(), entropy.to_vec())
            })
            .collect();
        // A sampled pass gives one peak tensor per visit and middle block, in order.
        let calls = exits.len().strict_mul(model.middle.len());
        let mut peaks = vec![0.0f32; if sampled { calls } else { 0 }];
        let mut start = stats;
        for (call, n) in (0..).zip(lengths) {
            let end = start.strict_add(n);
            let peak = &mut peaks[call % calls];
            *peak = results[start..end].iter().fold(*peak, |m, &x| m.max(x));
            start = end;
        }
        let groups = results.len().strict_sub(layout.offsets.len() / 2);
        let (middle, rest) = split_norm(&results[groups..], self.size);
        let exits = weighted
            .iter()
            .zip(&per_exit)
            .map(|(&(visit, _), l)| (visit, sum(l) / f64::from(roots), l.to_vec()))
            .collect::<Vec<_>>();
        let (_, deepest, _) = exits.last().expect("the last weight is nonzero");
        let diagnostics = Diagnostics {
            middle,
            rest,
            peaks,
            log_z: deepest + sum(&results[scored..logits]) / f64::from(roots),
            exits,
            soft,
        };
        let gradient = Gradient { values, total };
        let losses = moves.into_iter().map(|x| x as f32).collect();
        return Ok(Some((gradient, mean, norm, losses, diagnostics)));
    }

    // Raw scores at `cells`, entry j at cell j of root roots[j].
    fn legal_scores(
        &mut self,
        logits: &TensorHandle,
        roots: &TensorHandle,
        cells: &TensorHandle,
    ) -> io::Result<TensorHandle> {
        let n = cells.shape()[0];
        let out = self.empty::<f32>(n)?;
        let cubes = n.div_ceil(UNITS);
        let bad = self.bad(cubes)?;
        legal_scores::launch(
            &self.client,
            grid(cubes)?,
            CubeDim::new_1d(threads(UNITS)),
            input::<u32>(roots, n)?,
            arg(cells),
            arg(logits),
            arg(&out),
            arg(&bad),
        );
        return Ok(out);
    }

    // RMS of each middle block's attention and feed-forward norm gains, in
    // block order, from the refreshed weights in one read. Logging only.
    fn read_gains(&self, model: &Model<Projection>) -> io::Result<Vec<f64>> {
        let gains = model.middle.iter().flat_map(|b| [&b.read.gain, &b.gain]);
        let handles = gains.clone().map(|gain| gain.handle.clone()).collect();
        let results = self.client.read(handles).map_err(io::Error::other)?;
        return results
            .iter()
            .zip(gains)
            .map(|(bytes, gain)| {
                let n = gain.shape()[0];
                if bytes.len() != n.strict_mul(size_of::<f32>()) {
                    return Err(ErrorKind::InvalidData.into());
                }
                let values = f32::from_bytes(bytes).iter();
                let squares = values.map(|&x| f64::from(x).powi(2)).sum::<f64>();
                let n = u32::try_from(n).map_err(io::Error::other)?;
                Ok((squares / f64::from(n)).sqrt())
            })
            .collect();
    }

    fn read_update(
        &mut self,
        state: &mut Training,
        gradient: Gradient,
        factor: f64,
        multiplier: f64,
        clips: &[(usize, f32)],
        sphere: Option<&TensorHandle>,
        lg: f32,
    ) -> io::Result<Model<Projection>> {
        let step = state.step.strict_add(1);
        self.update(state, gradient, step, factor * multiplier, sphere, lg)?;
        self.scale_groups(state, clips)?;
        // The entire candidate is disposable until every stage, including
        // regeneration of both packed weight orientations, has passed.
        let model = self.read_model(&state.layout, &state.master)?;
        self.read_totals()?;
        state.step = step;
        return Ok(model);
    }

    fn train_step(
        &mut self,
        state: &mut Training,
        model: Model<Projection>,
        batch: Batch,
    ) -> io::Result<(Model<Projection>, usize, f64)> {
        let attempt = state.step.strict_add(1);
        let depth = draw(attempt, 0, &PILOT_DEPTHS);
        let (gradient, mean, ..) = self
            .read_accumulation(state, &model, vec![batch], attempt, &deepest(depth))?
            .ok_or(ErrorKind::InvalidData)?;
        drop(model);
        let next = self.read_update(state, gradient, 1.0, 1.0, &[], None, 1.0)?;
        return Ok((next, depth, mean));
    }
}

/// Score the first 64 whole games with the initial main-depth Pilot. Returns
/// real decisions, total loss in nats and nats per decision (docs/calypso/player.md).
/// The caller owns the exclusive CUDA client and must drain and stop it on every exit.
pub fn read_score(
    client: &Client,
    sample: &Path,
    memory: impl Fn(bool) -> io::Result<()>,
) -> io::Result<(u32, f64, f64)> {
    let mut d = Dispatch::new(client, Size::Pilot)?;
    let layout = layout(d.size);
    let offsets = d.upload(layout.offsets.clone())?;
    let master = d.read_initial(&layout, &offsets, SEED)?;
    let model = d.read_model(&layout, &master)?;
    let main = d.size.shape().4;
    let (_, count, sum, mean) = d.read_window(&model, sample, BATCH_GAMES, BATCH_ROOTS, main)?;
    drop((model, master, offsets));
    memory(true)?;
    return Ok((count, sum, mean));
}

fn read_training(
    d: &mut Dispatch,
    step: u32,
    prior: Option<Vec<f32>>,
) -> io::Result<(Training, Model<Projection>)> {
    let layout = layout(d.size);
    let offsets = d.upload(layout.offsets.clone())?;
    let n = layout.values;
    let (master, first, second) = if let Some(values) = prior {
        let end = n.strict_mul(2);
        (
            d.upload(values[..n].to_vec())?,
            d.upload(values[n..end].to_vec())?,
            d.upload(values[end..].to_vec())?,
        )
    } else {
        (
            d.read_initial(&layout, &offsets, SEED)?,
            d.zeros(n)?,
            d.zeros(n.strict_sub(layout.adam))?,
        )
    };
    let state = Training {
        layout,
        offsets,
        master,
        first,
        second,
        step,
    };
    let model = d.read_model(&state.layout, &state.master)?;
    return Ok((state, model));
}

/// Train for two passes over 4,096 whole games, or continue from pass two.
/// Report mean loss in nats per played move for the first 64 training games
/// and 64 separate validation games (docs/calypso/performance.md). The caller
/// verifies inputs, owns and drains the client, and publishes the fresh working
/// directory only after successful shutdown. Discard staging on any error.
pub fn read_write_training(
    client: &Client,
    sample: &Path,
    reserved: &Path,
    prior: Option<&Path>,
    memory: impl Fn(bool) -> io::Result<()>,
) -> io::Result<String> {
    let mut d = Dispatch::new(client, Size::Pilot)?;
    let (step, expected, values) = if let Some(directory) = prior {
        let file = File::open(directory.join(checkpoint::FILE))?;
        let saved = checkpoint::read_checkpoint(&mut BufReader::new(file))?;
        if saved.pass != 2 {
            return Err(ErrorKind::InvalidData.into());
        }
        (
            saved.step,
            Some((saved.roots, saved.mean)),
            Some(saved.values),
        )
    } else {
        (0, None, None)
    };
    let (mut state, mut model) = read_training(&mut d, step, values)?;
    let mut output = BufWriter::new(File::create_new("loss.csv")?);
    writeln!(output, "pass,step,visits,roots,loss,reserved_loss")?;
    let compare = |d: &mut Dispatch,
                   model: &Model<Projection>,
                   output: &mut BufWriter<File>,
                   pass,
                   step|
     -> io::Result<_> {
        let main = d.size.shape().4;
        let (_, roots, _, mean) = d.read_window(model, sample, BATCH_GAMES, BATCH_ROOTS, main)?;
        memory(true)?;
        let (_, validation, _, value) =
            d.read_window(model, reserved, BATCH_GAMES, BATCH_ROOTS, main)?;
        memory(true)?;
        writeln!(output, "{pass},{step},{main},{roots},{mean},{value}")?;
        let report = format!(
            "pass={pass} step={step} decisions={roots} mean_nats={mean} reserved_decisions={validation} reserved_mean_nats={value}"
        );
        Ok((roots, mean, report))
    };
    let start = if expected.is_some() { 2u32 } else { 0 };
    let (count, initial, before) = compare(&mut d, &model, &mut output, start, step)?;
    // Allow a few FP32 ulps near ln(20480) after serializing the mean.
    if let Some((roots, mean)) = expected
        && (count != roots || (initial - f64::from(mean)).abs() > 1e-5)
    {
        return Err(ErrorKind::InvalidData.into());
    }
    let end = start.strict_add(2);
    for pass in start.strict_add(1)..=end {
        let mut input = BufReader::new(File::open(sample)?);
        let mut pending = None;
        let mut remaining = SAMPLE_GAMES;
        while remaining > 0 {
            let batch = read_batch(
                &mut input,
                &mut pending,
                remaining.min(BATCH_GAMES),
                BATCH_ROOTS,
            )?
            .ok_or(ErrorKind::UnexpectedEof)?;
            remaining = remaining.strict_sub(batch.games);
            let roots = batch.targets.len();
            let (next, depth, mean) = d.train_step(&mut state, model, batch)?;
            model = next;
            memory(state.step == step.strict_add(1))?;
            let step = state.step;
            writeln!(output, "{pass},{step},{depth},{roots},{mean},")?;
        }
        if read_game(&mut input)?.is_some() {
            return Err(ErrorKind::InvalidData.into());
        }
    }
    let (roots, mean, after) = compare(&mut d, &model, &mut output, end, state.step)?;
    if count != roots {
        return Err(ErrorKind::InvalidData.into());
    }
    output.flush()?;
    output.get_ref().sync_all()?;
    drop(model);
    let mut values = d.read_values(&state.master)?;
    values.extend(d.read_values(&state.first)?);
    values.extend(d.read_values(&state.second)?);
    let saved = Checkpoint {
        pass: end,
        step: state.step,
        roots,
        mean: mean as f32,
        values,
    };
    drop(state);
    memory(true)?;
    checkpoint::write_save(&saved)?;
    return Ok(format!("{before}\n{after}"));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;
    use std::io::ErrorKind;

    #[test]
    fn lowers_visits_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = recall::Recall::new(
            settings,
            device,
            target,
            BUFFER,
            BUFFER,
            BUFFER,
            BUFFER,
            BUFFER,
            BUFFER,
            (),
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = recall_backward::RecallBackward::new(
            settings,
            device,
            target,
            BUFFER,
            BUFFER,
            BUFFER,
            BUFFER,
            BUFFER,
            BUFFER,
            BUFFER,
            (),
            Size::Xl.shape().0 / UNITS,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[
                ReadOnly, ReadOnly, ReadOnly, ReadWrite, ReadWrite, ReadWrite, WriteOnly,
            ],
        );

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = legal_scores::LegalScores::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = extrapolate::Extrapolate::new(
            settings,
            device,
            target,
            BUFFER,
            BUFFER,
            BUFFER,
            BUFFER,
            (),
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );

        use BufferIOAttr::Dead;
        for (visits, fourth, third) in [
            (2, Dead, Dead),
            (3, Dead, ReadOnly),
            (4, ReadOnly, ReadOnly),
        ] {
            let (settings, device, target) = setup(threads(UNITS));
            let kernel = merge_visits::MergeVisits::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, visits,
            );
            compile(
                define_kernel(&kernel).unwrap(),
                &[fourth, third, ReadOnly, ReadOnly, WriteOnly, WriteOnly],
            );
        }
    }

    #[test]
    fn samples_visits_per_update() {
        // Philox4x32-10 with counter [step,0,0,0] and key [0,1] gives first
        // words 3438479210, 2671459428, 4234583397 and 3964271087 for steps
        // 1 to 4: residues 0 0 1 1 mod 2, 2 0 0 2 mod 3, 2 0 1 3 mod 4 and
        // 10 28 97 87 mod 100. Pilot and the version 2 XL mix keep 1/3 fast.
        // Lane 0 is the depth. Lanes 1, 2 and 10 (counter [step,0,lane,0])
        // give residues 1 0 3 1 and 2 3 0 0 mod 4, and 9 2 3 5 mod 10.
        for (lane, weights, depths) in [
            (0, &PILOT_DEPTHS[..], [3, 1, 1, 3]),
            (0, &[1, 0, 0, 2], [4, 1, 1, 4]),
            (0, &[1], [1, 1, 1, 1]),
            (0, &[1, 1], [1, 1, 2, 2]),
            (0, &[0, 1], [2, 2, 2, 2]),
            (0, &[1, 1, 1, 1], [3, 1, 2, 4]),
            (0, &[50, 20, 15, 15], [1, 1, 4, 4]),
            (1, &[1, 1, 1, 1], [2, 1, 4, 2]),
            (2, &[1, 1, 1, 1], [3, 4, 1, 1]),
            (10, &[9, 1], [2, 1, 1, 1]),
            (1, &[0, 1, 0], [2, 2, 2, 2]),
        ] {
            let drawn = [1, 2, 3, 4].map(|step| draw(step, lane, weights));
            assert_eq!(drawn, depths, "{lane} {weights:?}");
        }
    }

    #[test]
    fn splits_gradient_norm() {
        // Group i holds i. The tied middle is groups 37..53 of Pilot's 61 and
        // 53..117 of XL's 143; every partial sum is an exact FP32 integer.
        // The rest splits into input (with XL's recall groups 141 and 142),
        // finish and readout (11 + 12).
        for (size, middle, rest) in [
            (Size::Pilot, 712.0f32, [643.0f32, 452.0, 23.0]),
            (Size::Xl, 5408.0, [1638.0, 3084.0, 23.0]),
        ] {
            let groups = layout(size).offsets.len() / 2;
            let partials = (0..groups)
                .map(|i| f32::from(u16::try_from(i).unwrap()))
                .collect::<Vec<_>>();
            let (a, b) = split_norm(&partials, size);
            assert_eq!(
                (a.to_bits(), b.map(f32::to_bits)),
                (middle.sqrt().to_bits(), rest.map(|x| x.sqrt().to_bits())),
                "{groups}"
            );
        }
    }

    #[test]
    fn clips_queries_and_keys() {
        // Peaks are visit by visit. Pilot's middle blocks start at groups 37
        // and 45 of 61, XL's at 53 + 8b of 143; Q and K are 2 and 3 after.
        let half = 0.5f32.sqrt();
        let mut deep = vec![0.0f32; 32];
        deep[24] = 16.0;
        for (size, peaks, tau, clips) in [
            (
                Size::Pilot,
                &[1.0f32, 8.0, 4.0, 2.0][..],
                2.0,
                &[(39, half), (40, half), (47, 0.5), (48, 0.5)][..],
            ),
            (Size::Pilot, &[1.0, 8.0, 4.0, 2.0], 8.0, &[]),
            (Size::Pilot, &[], 1.0, &[]),
            (
                Size::Xl,
                &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 16.0],
                4.0,
                &[(111, 0.5), (112, 0.5)],
            ),
            (Size::Xl, &deep, 1.0, &[(55, 0.25), (56, 0.25)]),
        ] {
            let layout = layout(size);
            let found = qk_clips(peaks, size, tau);
            let bits = |pairs: &[(usize, f32)]| {
                pairs
                    .iter()
                    .map(|&(g, s)| (g, s.to_bits()))
                    .collect::<Vec<_>>()
            };
            assert_eq!(bits(&found), bits(clips), "{peaks:?} {tau}");
            let d = size.shape().0;
            for (group, _) in found {
                let n = usize::try_from(layout.offsets[group.strict_mul(2).strict_add(1)]).unwrap();
                assert_eq!(n, d.strict_mul(d), "{group}");
            }
        }
    }

    #[test]
    fn rows_by_visit() {
        // XL's fifth to eighth scoring visits reuse row 3.
        for (visit, rows, expected) in [(1, 4, 0), (4, 4, 3), (5, 4, 3), (8, 4, 3), (3, 3, 2)] {
            assert_eq!(visit_row(visit, rows), expected, "{visit} {rows}");
        }
    }

    #[test]
    fn drawable_depths() {
        for (weights, ok) in [
            (&[][..], false),
            (&[1], true),
            (&[1, 0], false),
            (&[0, 0, 0, 2], true),
            (&[1, 1, 1, 1, 1], false),
            (&[u32::MAX, 1], true),
            (&[u32::MAX, 2], false),
        ] {
            assert_eq!(drawable(weights), ok, "{weights:?}");
        }
    }

    #[test]
    fn packed_decisions() {
        let [a, b] = ["e2e4 e7e5 g1f3 b8c6\n", "e2e4 e7e5 f1c4 g8f6\n"].map(|line| {
            read_batch(&mut line.as_bytes(), &mut None, 1, BATCH_ROOTS)
                .unwrap()
                .unwrap()
        });
        assert_eq!(a.targets, [3980, 3980, 2025, 410]);
        assert_eq!(b.targets[2], 1730);
        assert_eq!(a.events[..12], [0, 0, 0, 0, 0, 12, 28, 0, 1, 52, 36, 0]);
        assert_eq!(a.events[..12], b.events[..12]);
        assert_ne!(a.events[12..], b.events[12..]);
        let prefix = 3usize.strict_mul(64).strict_mul(55);
        assert_eq!(a.features[..prefix], b.features[..prefix]);
        assert_ne!(a.features[prefix..], b.features[prefix..]);

        let mut input = "a2a4 h7h5 a4a5 h5h4 a5a6 h4h3 a6b7 h3g2 b7a8n g2h1n\n\
                         e2e4 f7f5 d1h5 g7g6\n"
            .as_bytes();
        let batch = read_batch(&mut input, &mut None, 2, BATCH_ROOTS)
            .unwrap()
            .unwrap();
        let (bounds, _) = batch.bounds.as_chunks::<2>();
        let (events, _) = batch.events.as_chunks::<4>();
        for (slot, range, event, target) in [
            (3, [0, 4], [0, 3, 39, 0], 4590),
            (4, [4, 14], [0; 4], 2680),
            (13, [4, 14], [0, 49, 56, 4], 17599),
        ] {
            assert_eq!(bounds[slot], range, "{slot}");
            assert_eq!(events[slot], event, "{slot}");
            assert_eq!(batch.targets[slot], target, "{slot}");
        }
        let cells = u32::try_from(game::MOVE_COUNT).unwrap();
        assert!(batch.targets.iter().all(|&target| target < cells));
        // Before the forced g7-g6 the pawn is still on g7, Black's g2.
        let square = 3usize.strict_mul(64).strict_add(14);
        assert_eq!(batch.absolute[square], 54);
        let (rows, _) = batch.features.as_chunks::<55>();
        assert_eq!(rows[square][0].to_bits(), 1.0f32.to_bits());
    }

    #[test]
    fn whole_game_batches() {
        // The knights return together only every 40 plies. 63 games of 130
        // leave room for two plies, so the three-ply game must carry over.
        let mut long = String::from("f2f3 d7d5 g2g4 e7e5");
        let white = "b1a3 a3c4 c4e3 e3g2 g2f4 f4d3 d3f2 f2e4 e4c3 c3b1";
        let black = "b8a6 a6c5 c5d7 d7b8";
        let pairs = white.split(' ').cycle().zip(black.split(' ').cycle());
        for (w, b) in pairs.take(63) {
            write!(long, " {w} {b}").unwrap();
        }
        long.push('\n');
        let lines = format!(
            "{}e2e4 e7e5 g1f3\n{}",
            long.repeat(63),
            "d2d4 d7d5\n".repeat(65)
        );
        let mut input = lines.as_bytes();
        let mut pending = None;
        for (remaining, games, roots) in [(64, 63, 8190), (1, 1, 3), (65, 64, 128), (1, 1, 2)] {
            let batch = read_batch(
                &mut input,
                &mut pending,
                remaining.min(BATCH_GAMES),
                BATCH_ROOTS,
            )
            .unwrap()
            .unwrap();
            assert_eq!(
                (batch.games, batch.targets.len()),
                (games, roots),
                "{roots}"
            );
        }
        assert!(
            read_batch(&mut input, &mut pending, 1, BATCH_ROOTS)
                .unwrap()
                .is_none()
        );

        for (lines, kind) in [
            ("e2e4 e7e5\ne2e4 a8a5\n", ErrorKind::InvalidData),
            ("e2e4 e7e5\ne2e4 e7e5", ErrorKind::UnexpectedEof),
        ] {
            let error = read_batch(&mut lines.as_bytes(), &mut None, 2, BATCH_ROOTS)
                .err()
                .unwrap();
            assert_eq!(error.kind(), kind, "{kind:?}");
        }
    }
}

#[cfg(test)]
mod live_tests;
