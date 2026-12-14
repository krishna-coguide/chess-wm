mod block;
mod checkpoint;
mod dispatch;
mod model;
mod update;

use crate::attention::{CHANNELS, attn_board};
use crate::expansion::{UNITS, invalid, philox, widen};
use crate::{KEYS, maps, policy, rows};
use block::{Board, Feed, History, SavedRead};
use checkpoint::Checkpoint;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use dispatch::{D, Dispatch, Projection, arg, grid, input, threads};
use game::MOVE_COUNT;
use game_records::{Record, read_game};
use model::{Block, Layout, Model, layout};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, ErrorKind, Write};
use std::path::Path;

const SEED: u32 = 0;
const MAIN: usize = 3;

const SAMPLE_GAMES: usize = 4096;
const BATCH_GAMES: usize = 64;
const BATCH_ROOTS: usize = 8192;

// One slot per real target. Each slot owns 64 mover-frame rows, in play order
// within its game. Only the loss reads targets.
struct Batch {
    games: usize,
    features: Vec<f32>,
    absolute: Vec<u32>,
    bounds: Vec<u32>,
    events: Vec<u32>,
    targets: Vec<u32>,
}

// Stop at the sample boundary before sorting. Every single read_game record
// fits, so only the first game of the next batch can be pending.
fn read_batch(
    input: &mut impl BufRead,
    pending: &mut Option<Record>,
    remaining: usize,
) -> io::Result<Option<Batch>> {
    let mut games = Vec::new();
    let mut roots = 0usize;
    while games.len() < remaining.min(BATCH_GAMES) && roots < BATCH_ROOTS {
        if pending.is_none() {
            *pending = read_game(input)?;
        }
        let Some(game) = pending.take() else {
            break;
        };
        let next = roots.strict_add(game.decisions.len());
        if next > BATCH_ROOTS {
            *pending = Some(game);
            break;
        }
        games.push(game);
        roots = next;
    }
    games.sort_unstable_by_key(|game| game.decisions.len());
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
        let start = batch.targets.len();
        let end = start.strict_add(game.decisions.len());
        // Slot start uses only the learned start vector. Zip ends before
        // the final move: each later slot sees the preceding absolute move.
        let moves = game.events.into_iter().map(|event: game::Event| {
            [
                usize::from(event.black),
                event.origin,
                event.destination,
                event.suffix,
            ]
        });
        let history = std::iter::once([0; 4]).chain(moves);
        for (decision, event) in game.decisions.into_iter().zip(history) {
            batch.bounds.extend([index(start), index(end)]);
            batch.events.extend(event.map(index));
            batch.targets.push(index(decision.target));
            for row in decision.rows {
                batch.absolute.push(index(row.absolute));
                batch.features.extend(row.features);
            }
        }
    }
    return Ok(Some(batch));
}

enum Map {
    Ordinary,
    Prepare,
    Route(TensorHandle),
    Apply(TensorHandle),
}

struct Transport {
    r: TensorHandle,
    f: TensorHandle,
    partner: TensorHandle,
    u: TensorHandle,
}

struct MapUpdate {
    e: TensorHandle,
    t: TensorHandle,
    transport: Option<Transport>,
}

struct Norm {
    x: TensorHandle,
    inv: TensorHandle,
}

struct Visit {
    entry: Norm,
    route: Board,
    t: TensorHandle,
    transport: Transport,
    use_block: Board,
    exit: Norm,
}

struct Forward {
    events: TensorHandle,
    bounds: TensorHandle,
    slots: Vec<u32>,
    absolute: TensorHandle,
    padded: TensorHandle,
    heads: TensorHandle,
    spatial: Board,
    history: History,
    prepare: Board,
    initial: TensorHandle,
    ones: TensorHandle,
    root: Norm,
    visits: Vec<Visit>,
    finish: Board,
    final_norm: Norm,
    norm: TensorHandle,
    uw: TensorHandle,
    logits: TensorHandle,
    targets: TensorHandle,
}

#[cube(launch, no_contraction)]
fn recall(x: &[u16], root: &[u16], out: &mut [u16], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    rows::store(widen(x[i]) + 0.25 * widen(root[i]), false, out, bad);
}

impl Dispatch {
    fn transport(
        &mut self,
        heads: &TensorHandle,
        a: &TensorHandle,
        e: &TensorHandle,
    ) -> io::Result<(TensorHandle, Transport)> {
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
        );
        let u = self.empty::<f32>(n)?;
        self.read(heads, &r, &f, &u, false)?;
        let u = self.cast(&u)?;
        let m = self.dot(heads, &u, &partner, KEYS)?;
        return Ok((m, Transport { r, f, partner, u }));
    }

    // The score buffer becomes probabilities in place. The write sees
    // fresh centered scores and the old map until every head has read it.
    fn normalize(
        &mut self,
        heads: &TensorHandle,
        shift: &TensorHandle,
        a: &TensorHandle,
        map: Map,
    ) -> io::Result<Option<MapUpdate>> {
        self.sync_writes()?;
        self.write(a);
        let n = a.shape()[0];
        let (grid, units, bad) = self.owners(n / KEYS)?;
        let shift = arg(shift);
        let raw = arg(a);
        let bad = arg(&bad);
        let next = match map {
            Map::Ordinary => {
                attn_board::launch(&self.client, grid, units, shift, raw, bad);
                None
            }
            Map::Prepare => {
                let t = self.empty::<f32>(n)?;
                let e = self.empty::<u16>(n)?;
                maps::prepare::launch(&self.client, grid, units, shift, raw, arg(&t), arg(&e), bad);
                Some(MapUpdate {
                    e,
                    t,
                    transport: None,
                })
            }
            Map::Route(e) => {
                let sc = self.empty::<f32>(n)?;
                maps::route::launch(
                    &self.client,
                    grid,
                    units,
                    shift,
                    raw,
                    arg(&e),
                    arg(&sc),
                    bad,
                );
                let (m, transport) = self.transport(heads, a, &e)?;
                let t = self.empty::<f32>(n)?;
                let next = self.empty::<u16>(n)?;
                let (grid, units, bad) = self.owners(n)?;
                maps::write::launch(
                    &self.client,
                    grid,
                    units,
                    arg(&sc),
                    arg(&m),
                    arg(&e),
                    arg(&t),
                    arg(&next),
                    arg(&bad),
                );
                Some(MapUpdate {
                    e: next,
                    t,
                    transport: Some(transport),
                })
            }
            Map::Apply(e) => {
                maps::apply::launch(&self.client, grid, units, shift, raw, arg(&e), bad);
                None
            }
        };
        return Ok(next);
    }

    fn forward(
        &mut self,
        model: &Model<Projection>,
        batch: Batch,
        visits: usize,
    ) -> io::Result<Forward> {
        let roots = batch.targets.len();
        let rows = roots.strict_mul(KEYS);
        let n = rows.strict_mul(D);
        let events = self.upload(batch.events)?;
        let bounds = self.upload(batch.bounds.clone())?;
        let absolute = self.upload(batch.absolute)?;
        let (board, time, padded) =
            self.read_inputs(model, batch.features, &events, &bounds, roots)?;
        let heads = u32::try_from(D / CHANNELS).expect("Pilot head count fits in u32");
        let heads = self.upload(vec![heads])?;
        let block =
            |d: &mut Self, weights: &Block<Projection>, x: &TensorHandle, map| -> io::Result<_> {
                let (norm, inv) = d.norm(x, &weights.read.gain, rows)?;
                let mut project = |w| {
                    let out = d.project(&norm, w, rows)?;
                    d.cast(&out)
                };
                let q = project(&weights.read.q)?;
                let k = project(&weights.read.k)?;
                let v = project(&weights.read.v)?;
                let a = d.dot(&heads, &q, &k, KEYS)?;
                let next = d.normalize(&heads, &model.shift, &a, map)?;
                let joined = d.empty::<f32>(n)?;
                d.read(&heads, &a, &v, &joined, false)?;
                let joined = d.cast(&joined)?;
                let update = d.project(&joined, &weights.read.o, rows)?;
                let middle = d.skip(x, &update)?;
                d.sync_writes()?;
                let (out, ff_inv, z) =
                    d.feed_forward(&middle, &weights.gain, &weights.up, &weights.down, rows)?;
                let read = SavedRead {
                    x: x.clone(),
                    inv,
                    q,
                    k,
                    v,
                    joined,
                };
                let ff = Feed {
                    middle,
                    inv: ff_inv,
                    z,
                };
                Ok((out, next, Board { read, ff, a }))
            };
        let (spatial, _, first) = block(self, &model.spatial, &board, Map::Ordinary)?;
        let (combined, history) =
            self.read_history(model, &spatial, &time, &absolute, &batch.bounds)?;
        let (prepared, map, prepare) = block(self, &model.prepare, &combined, Map::Prepare)?;
        let initial = map.expect("preparation creates a map");
        let ones = self.upload(vec![1.0f32; D])?;
        let mut e = initial.e;
        let mut saved = Vec::new();
        let (root, root_inv) = self.norm(&prepared, &ones, rows)?;
        let mut x = root.clone();
        for _ in 0..visits {
            let sum = self.empty::<u16>(n)?;
            let bad = self.bad(n / UNITS)?;
            recall::launch(
                &self.client,
                grid(n / UNITS)?,
                CubeDim::new_1d(threads(UNITS)),
                arg(&x),
                arg(&root),
                arg(&sum),
                arg(&bad),
            );
            let (entry, inv) = self.norm(&sum, &ones, rows)?;
            let (routed, next, route) = block(self, &model.route, &entry, Map::Route(e))?;
            let update = next.expect("route updates the map");
            e = update.e;
            let (used, _, use_block) =
                block(self, &model.use_block, &routed, Map::Apply(e.clone()))?;
            let (next_x, exit_inv) = self.norm(&used, &ones, rows)?;
            saved.push(Visit {
                entry: Norm { x: sum, inv },
                route,
                t: update.t,
                transport: update.transport.expect("route reads its partner"),
                use_block,
                exit: Norm {
                    x: used,
                    inv: exit_inv,
                },
            });
            x = next_x;
        }
        let (finish, _, last) = block(self, &model.finish, &x, Map::Ordinary)?;
        let (norm, inv) = self.norm(&finish, &model.gain, rows)?;
        let projected = self.project(&norm, &model.policy, rows)?;
        let uw = self.cast(&projected)?;
        let cells = roots.strict_mul(MOVE_COUNT);
        let logits = self.empty::<f32>(cells)?;
        let (grid, units, bad) = self.owners(cells)?;
        policy::scores::launch(&self.client, grid, units, arg(&uw), arg(&logits), arg(&bad));
        return Ok(Forward {
            events,
            bounds,
            slots: batch.bounds,
            absolute,
            padded,
            heads,
            spatial: first,
            history,
            prepare,
            initial: initial.t,
            ones,
            root: Norm {
                x: prepared,
                inv: root_inv,
            },
            visits: saved,
            finish: last,
            final_norm: Norm { x: finish, inv },
            norm,
            uw,
            logits,
            targets: self.upload(batch.targets)?,
        });
    }

    fn loss(&mut self, logits: &TensorHandle, targets: &TensorHandle) -> io::Result<TensorHandle> {
        let roots = targets.shape()[0];
        self.sync_writes()?;
        self.write(logits);
        let losses = self.empty::<f32>(roots)?;
        let (grid, units, bad) = self.owners(roots)?;
        policy::loss::launch(
            &self.client,
            grid,
            units,
            arg(targets),
            input::<f32>(logits, roots.strict_mul(MOVE_COUNT))?,
            arg(&losses),
            arg(&bad),
        );
        return Ok(losses);
    }

    fn read_values(&self, tensor: &TensorHandle) -> io::Result<Vec<f32>> {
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

// Keep the direct x path in full. Only the fixed root receives a quarter.
#[cube(launch, no_contraction)]
fn recall_backward(dx: &[f32], root: &mut [f32], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    let value = root[i] + dx[i] * 0.25;
    root[i] = value;
    rows::report(invalid(value), bad, UNITS);
}

#[cube(launch, no_contraction)]
fn merge_visits(third: &[f32], second: &[f32], first: &[f32], out: &mut [f32], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    let sum = (third[i] + second[i]) + first[i];
    out[i] = sum;
    rows::report(invalid(sum), bad, UNITS);
}

impl Dispatch {
    fn policy_backward(
        &mut self,
        targets: &TensorHandle,
        p: &TensorHandle,
        uw: &TensorHandle,
    ) -> io::Result<TensorHandle> {
        let cells = p.shape()[0];
        let g = self.empty::<u16>(cells)?;
        let (grid, units, bad) = self.owners(cells)?;
        policy::error::launch(
            &self.client,
            grid,
            units,
            arg(targets),
            arg(p),
            arg(&g),
            arg(&bad),
        );
        let n = uw.shape()[0];
        let duw = self.empty::<f32>(n)?;
        let (grid, units, bad) = self.owners(n)?;
        policy::policy_backward::launch(
            &self.client,
            grid,
            units,
            arg(uw),
            arg(&g),
            arg(&duw),
            arg(&bad),
        );
        self.sync_writes()?;
        return Ok(duw);
    }

    fn map_backward(
        &mut self,
        heads: &TensorHandle,
        a: &TensorHandle,
        z: &TensorHandle,
        b_use: &TensorHandle,
        t: &TensorHandle,
        h: &TensorHandle,
        transport: &Transport,
    ) -> io::Result<()> {
        let n = a.shape()[0];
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
        );
        let du = self.empty::<f32>(n)?;
        self.read(heads, &l, &transport.partner, &du, false)?;
        let du = self.cast(&du)?;
        let dr = self.dot(heads, &du, &transport.f, KEYS)?;
        self.sync_writes()?;
        self.keys(heads, &transport.r, &du, &df, false)?;
        self.keys(heads, &l, &transport.u, &drp, false)?;
        self.write(z);
        let (grid, units, bad) = self.owners(n / KEYS)?;
        maps::transport_backward::launch(
            &self.client,
            grid,
            units,
            arg(&dr),
            arg(&drp),
            arg(z),
            arg(&bad),
        );
        // Both routes through R contribute before softmax. Only the direct
        // score path receives GC after that correction; E sees the original B.
        self.backward(heads, a, z, n / KEYS)?;
        self.sync_writes()?;
        self.write(h);
        self.write(z);
        let (grid, units, bad) = self.owners(n)?;
        maps::map_backward::launch(
            &self.client,
            grid,
            units,
            arg(&df),
            arg(&gc),
            arg(h),
            arg(z),
            arg(&bad),
        );
        return Ok(());
    }

    fn prepare_backward(
        &mut self,
        t: &TensorHandle,
        h: &TensorHandle,
        b: &TensorHandle,
    ) -> io::Result<()> {
        self.sync_writes()?;
        self.write(h);
        self.write(b);
        let (grid, units, bad) = self.owners(t.shape()[0] / KEYS)?;
        maps::prepare_backward::launch(
            &self.client,
            grid,
            units,
            arg(t),
            arg(h),
            arg(b),
            arg(&bad),
        );
        return Ok(());
    }

    fn reverse(
        &mut self,
        layout: &Layout,
        model: &Model<Projection>,
        grad: &Model<TensorHandle>,
        mut saved: Forward,
        step: u32,
    ) -> io::Result<Vec<TensorHandle>> {
        let heads = &saved.heads;
        let n = saved.root.x.shape()[0];
        let h = self.zeros(n)?;
        let root = self.zeros(n)?;
        let fixed = |d: &mut Self, norm: &Norm, g: &TensorHandle| {
            d.norm_backward(&norm.x, &saved.ones, &norm.inv, g, None)
        };
        let block = |d: &mut Self,
                     w: &Block<Projection>,
                     g: &Block<TensorHandle>,
                     board: Board,
                     incoming: &TensorHandle,
                     visit: usize,
                     prep: Option<&TensorHandle>|
         -> io::Result<_> {
            let f = d.board_feedback(heads, w, g, &board, incoming, step, visit)?;
            d.backward(heads, &board.a, &f.z, n / KEYS)?;
            if let Some(t) = prep {
                d.prepare_backward(t, &h, &f.z)?;
            }
            let dx = d.board_backward(heads, w, g, &board, &f, &grad.shift, step, visit)?;
            Ok((dx, f.z))
        };

        let duw = self.policy_backward(&saved.targets, &saved.logits, &saved.uw)?;
        drop((saved.targets, saved.logits, saved.uw));
        let g = self.cast(&duw)?;
        let dn = self.project_backward(&saved.norm, &model.policy, &g, &grad.policy, step, 0)?;
        let last = saved.final_norm;
        let dy = self.norm_backward(&last.x, &model.gain, &last.inv, &dn, Some(&grad.gain))?;
        self.sync_writes()?;
        drop((duw, g, dn, last, saved.norm));
        let (mut dx, _) = block(
            self,
            &model.finish,
            &grad.finish,
            saved.finish,
            &dy,
            0,
            None,
        )?;
        drop(dy);

        // Each call has distinct scratch only at main depth. Displacement
        // always accumulates directly into the one shared final table.
        let repeated = saved.visits.len() > 1;
        let mut contributions = Vec::new();
        while let Some(v) = saved.visits.pop() {
            let visit = saved.visits.len().strict_add(1);
            let scratch = if repeated {
                let slab = self.empty::<f32>(layout.values)?;
                self.sync_writes()?;
                let views = self.gradients(layout, &slab)?;
                contributions.push(slab);
                Some(views)
            } else {
                None
            };
            let grads = scratch.as_ref().unwrap_or(grad);
            let used = fixed(self, &v.exit, &dx)?;
            let (routed, b) = block(
                self,
                &model.use_block,
                &grads.use_block,
                v.use_block,
                &used,
                visit,
                None,
            )?;
            let w = &model.route;
            let g = &grads.route;
            let f = self.board_feedback(heads, w, g, &v.route, &routed, step, visit)?;
            self.map_backward(heads, &v.route.a, &f.z, &b, &v.t, &h, &v.transport)?;
            let entry = self.board_backward(heads, w, g, &v.route, &f, &grad.shift, step, visit)?;
            dx = fixed(self, &v.entry, &entry)?;
            self.sync_writes()?;
            self.write(&root);
            let bad = self.bad(n / UNITS)?;
            recall_backward::launch(
                &self.client,
                grid(n / UNITS)?,
                CubeDim::new_1d(threads(UNITS)),
                arg(&dx),
                arg(&root),
                arg(&bad),
            );
        }
        let both = self.sum(&dx, &root)?;
        let prepared = fixed(self, &saved.root, &both)?;
        let (combined, _) = block(
            self,
            &model.prepare,
            &grad.prepare,
            saved.prepare,
            &prepared,
            0,
            Some(&saved.initial),
        )?;
        let (spatial, dt) = self.history_backward(
            model,
            grad,
            &saved.history,
            &saved.absolute,
            &saved.slots,
            &combined,
            step,
        )?;
        let (dx, _) = block(
            self,
            &model.spatial,
            &grad.spatial,
            saved.spatial,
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

    fn merge_tied(
        &mut self,
        slab: &TensorHandle,
        grad: &Model<TensorHandle>,
        calls: &[TensorHandle],
    ) -> io::Result<()> {
        if calls.is_empty() {
            return Ok(());
        }
        let [third, second, first] = calls else {
            return Err(ErrorKind::InvalidInput.into());
        };
        // Only adjacent written views can share a launch. In physical order
        // the 16 views form four spans: square matrices, up, down and gains.
        let mut ranges = [&grad.route, &grad.use_block]
            .into_iter()
            .flat_map(|w| {
                let r = &w.read;
                [&r.gain, &w.gain, &r.q, &r.k, &r.v, &r.o, &w.up, &w.down]
            })
            .map(|v| {
                let offset = v.handle.offset_start.unwrap_or(0);
                let start =
                    usize::try_from(offset).expect("Pilot offsets fit in usize") / size_of::<f32>();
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
            let a = view(third)?;
            let b = view(second)?;
            let c = view(first)?;
            self.write(&out);
            let bad = self.bad(n / UNITS)?;
            merge_visits::launch(
                &self.client,
                grid(n / UNITS)?,
                CubeDim::new_1d(threads(UNITS)),
                arg(&a),
                arg(&b),
                arg(&c),
                arg(&out),
                arg(&bad),
            );
        }
        return Ok(());
    }
}

// The draw is addressed by update alone. Reject the extra u32 value so
// each of the three residues has the same number of preimages.
fn visits(step: u32) -> usize {
    let mut retry = 0u32;
    loop {
        let mut words = [u64::from(step), u64::from(retry), 0, 0];
        philox(&mut words, u64::from(SEED), 1);
        if words[0] != u64::from(u32::MAX) {
            return if words[0].is_multiple_of(3) { 1 } else { MAIN };
        }
        retry = retry.strict_add(1);
    }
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
    fn read_losses(&self, losses: &[TensorHandle]) -> io::Result<(u32, f64, f64)> {
        // Reporting only. Count every real target, not one mean per game or batch.
        let mut count = 0u32;
        let mut total = 0.0f64;
        for batch in losses {
            let values = self.read_values(batch)?;
            count = count.strict_add(u32::try_from(values.len()).expect("a batch fits in u32"));
            total += values.into_iter().map(f64::from).sum::<f64>();
        }
        return Ok((count, total, total / f64::from(count)));
    }

    fn read_window(
        &mut self,
        model: &Model<Projection>,
        path: &Path,
    ) -> io::Result<(u32, f64, f64)> {
        let mut input = BufReader::new(File::open(path)?);
        let mut remaining = BATCH_GAMES;
        let mut pending = None;
        let mut losses = Vec::new();
        while remaining > 0 {
            let batch =
                read_batch(&mut input, &mut pending, remaining)?.ok_or(ErrorKind::UnexpectedEof)?;
            remaining = remaining.strict_sub(batch.games);
            let Forward {
                logits, targets, ..
            } = self.forward(model, batch, MAIN)?;
            losses.push(self.loss(&logits, &targets)?);
            self.sync_writes()?;
        }
        self.read_totals()?;
        return self.read_losses(&losses);
    }

    fn read_update(
        &mut self,
        state: &mut Training,
        gradient: &TensorHandle,
    ) -> io::Result<Model<Projection>> {
        let step = state.step.strict_add(1);
        self.update(
            &state.layout,
            &state.offsets,
            &mut state.master,
            gradient,
            &mut state.first,
            &mut state.second,
            step,
        )?;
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
        let step = state.step.strict_add(1);
        let depth = visits(step);
        let saved = self.forward(&model, batch, depth)?;
        let losses = self.loss(&saved.logits, &saved.targets)?;
        let slab = self.zeros(state.layout.values)?;
        self.sync_writes()?;
        let grad = self.gradients(&state.layout, &slab)?;
        let calls = self.reverse(&state.layout, &model, &grad, saved, step)?;
        self.merge_tied(&slab, &grad, &calls)?;
        drop((model, calls));
        let next = self.read_update(state, &slab)?;
        let (_, _, mean) = self.read_losses(&[losses])?;
        return Ok((next, depth, mean));
    }
}

/// Score the first 64 whole games with the initial main-depth Pilot. Returns
/// real decisions, total loss in nats and nats per decision (docs/calypso/player.md).
/// The caller owns the exclusive CUDA client and must drain and stop it on every exit.
pub fn read_score(client: &Client, sample: &Path) -> io::Result<(u32, f64, f64)> {
    let mut d = Dispatch::new(client)?;
    let layout = layout();
    let offsets = d.upload(layout.offsets.clone())?;
    let master = d.read_initial(&layout, &offsets, SEED)?;
    let model = d.read_model(&layout, &master)?;
    return d.read_window(&model, sample);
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
) -> io::Result<String> {
    let mut d = Dispatch::new(client)?;
    let layout = layout();
    let offsets = d.upload(layout.offsets.clone())?;
    let n = layout.values;
    let (master, first, second, step, expected) = if let Some(directory) = prior {
        let file = File::open(directory.join(checkpoint::FILE))?;
        let saved = checkpoint::read_checkpoint(&mut BufReader::new(file))?;
        if saved.pass != 2 {
            return Err(ErrorKind::InvalidData.into());
        }
        let end = n.strict_mul(2);
        (
            d.upload(saved.values[..n].to_vec())?,
            d.upload(saved.values[n..end].to_vec())?,
            d.upload(saved.values[end..].to_vec())?,
            saved.step,
            Some((saved.roots, saved.mean)),
        )
    } else {
        (
            d.read_initial(&layout, &offsets, SEED)?,
            d.zeros(n)?,
            d.zeros(n.strict_sub(layout.adam))?,
            0,
            None,
        )
    };
    let mut state = Training {
        layout,
        offsets,
        master,
        first,
        second,
        step,
    };
    let mut model = d.read_model(&state.layout, &state.master)?;
    let mut output = BufWriter::new(File::create_new("loss.csv")?);
    writeln!(output, "pass,step,visits,roots,loss,reserved_loss")?;
    let compare = |d: &mut Dispatch,
                   model: &Model<Projection>,
                   output: &mut BufWriter<File>,
                   pass,
                   step|
     -> io::Result<_> {
        let (roots, _, mean) = d.read_window(model, sample)?;
        let (validation, _, value) = d.read_window(model, reserved)?;
        writeln!(output, "{pass},{step},{MAIN},{roots},{mean},{value}")?;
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
            let batch =
                read_batch(&mut input, &mut pending, remaining)?.ok_or(ErrorKind::UnexpectedEof)?;
            remaining = remaining.strict_sub(batch.games);
            let roots = batch.targets.len();
            let (next, depth, mean) = d.train_step(&mut state, model, batch)?;
            model = next;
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
        let kernel = recall::Recall::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(threads(UNITS));
        let kernel =
            recall_backward::RecallBackward::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadWrite, WriteOnly],
        );

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = merge_visits::MergeVisits::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );
    }

    #[test]
    fn samples_visits_per_update() {
        // Philox4x32-10 with counter [step,0,0,0] and key [0,1] gives
        // first words 3438479210, 2671459428 and 3625778440 respectively.
        for (step, expected) in [(1, 3), (2, 1), (5, 3)] {
            assert_eq!(visits(step), expected, "{step}");
        }
    }

    #[test]
    fn packed_decisions() {
        let [a, b] = ["e2e4 e7e5 g1f3 b8c6\n", "e2e4 e7e5 f1c4 g8f6\n"].map(|line| {
            read_batch(&mut line.as_bytes(), &mut None, 1)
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
        let batch = read_batch(&mut input, &mut None, 2).unwrap().unwrap();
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
            let batch = read_batch(&mut input, &mut pending, remaining)
                .unwrap()
                .unwrap();
            assert_eq!(
                (batch.games, batch.targets.len()),
                (games, roots),
                "{roots}"
            );
        }
        assert!(read_batch(&mut input, &mut pending, 1).unwrap().is_none());

        for (lines, kind) in [
            ("e2e4 e7e5\ne2e4 a8a5\n", ErrorKind::InvalidData),
            ("e2e4 e7e5\ne2e4 e7e5", ErrorKind::UnexpectedEof),
        ] {
            let error = read_batch(&mut lines.as_bytes(), &mut None, 2)
                .err()
                .unwrap();
            assert_eq!(error.kind(), kind, "{kind:?}");
        }
    }
}

#[cfg(test)]
mod live_tests;
