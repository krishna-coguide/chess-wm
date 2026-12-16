use super::dispatch::{Dispatch, Prior, Projection, Scan, Then, arg, grid, input, threads};
use super::model::{Block, Model, Read};
use crate::KEYS;
use crate::attention::square::{
    attn_square, attn_square_backward, attn_square_map, attn_square_map_backward,
    attn_square_prepare, attn_square_prepare_backward, attn_square_route,
    attn_square_route_backward,
};
use crate::attention::{
    CHANNELS, attn_backward, attn_dot, attn_history, attn_keys, attn_read, attn_shift,
};
use crate::expansion::{REDUCE, ff_settle_parts};
use crate::grouped::{ff_cross, ff_cross_dx, ff_time, ff_time_dx};
use crate::maps::WIDTH;
use crate::position::{attn_rotate, attn_tag, attn_tags};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use std::io;

// maps.rs stages one score row per unit: a cube has exactly KEYS units.
const UNITS: usize = KEYS;

// Scores [b,R,heads,P] for b queries, R questions and the longest game P
// stay within SCRATCH FP32 values; read_batch sorts intact games by length.
// Then trim P to the visible prefixes of the slab's asking slots.
fn longest(slots: &[[u32; 2]]) -> usize {
    let length = slots
        .iter()
        .map(|&[start, end]| end.strict_sub(start))
        .max();
    return usize::try_from(length.expect("nonempty Pilot batch"))
        .expect("Pilot indices fit in usize");
}

const SCRATCH: usize = 1 << 25;

fn slab(
    slots: &[[u32; 2]],
    asked: &[u32],
    longest: usize,
    heads: usize,
    questions: usize,
) -> (usize, usize) {
    let size = |x: u32| usize::try_from(x).expect("Pilot indices fit in usize");
    let mut width = SCRATCH / questions.strict_mul(heads).strict_mul(longest);
    if questions == 1 {
        // Time has at least 64 available slots per slab. Two BF16 rows
        // together keep the next query start aligned to 512 bytes.
        width = width.strict_sub(width % 2);
    }
    let count = width.min(asked.len());
    let pitch = asked[..count]
        .iter()
        .map(|&p| size(p.strict_add(1).strict_sub(slots[size(p)][0])))
        .max()
        .expect("at least one query fits");
    return (count, pitch);
}

// The one writer of time and cross layouts (attention.rs::query_slot). Asks
// are sorted within each game, so the queries reading slot k, those asking
// from [k, its game's end), are one range of query indices.
fn timeline(
    h: usize,
    bounds: &[u32],
    asks: &[u32],
    questions: usize,
    first: usize,
    count: usize,
) -> Vec<u32> {
    let at = if asks.is_empty() {
        0
    } else {
        bounds.len().strict_add(5)
    };
    let mut layout = [h / CHANNELS, questions, first, count, at]
        .map(|x| u32::try_from(x).expect("Pilot indices fit in u32"))
        .to_vec();
    layout.extend_from_slice(bounds);
    layout.extend_from_slice(asks);
    if !asks.is_empty() {
        let (slots, _) = bounds.as_chunks::<2>();
        let first = |p: u32| asks.partition_point(|&a| a < p);
        let readers = (0u32..)
            .zip(slots)
            .flat_map(|(k, &[_, end])| [first(k), first(end)]);
        layout.extend(readers.map(|q| u32::try_from(q).expect("Pilot indices fit in u32")));
    }
    return layout;
}

pub(crate) struct SavedRead {
    pub(crate) x: TensorHandle,
    pub(crate) inv: TensorHandle,
    pub(crate) q: TensorHandle,
    pub(crate) k: TensorHandle,
    pub(crate) v: TensorHandle,
    pub(crate) joined: TensorHandle,
    // The rotated pack scan of joined, from its flash producer.
    pub(crate) scan: Option<Scan>,
}

pub(crate) struct Feed {
    pub(crate) middle: TensorHandle,
    pub(crate) inv: TensorHandle,
    pub(crate) z: TensorHandle,
}

// How backward replays A from Q, K and the shift.
pub(crate) enum Scores {
    Ordinary,
    // Use and route: with the saved compact copy of the map's bank.
    Map(TensorHandle, usize),
    // Also replays the map it wrote.
    Prepare,
}

// Map feedback that joins a board's dS.
pub(crate) enum MapFeedback<'a> {
    // Transport's X before and the direct score feedback GC after the
    // route's softmax reverse.
    Route([&'a TensorHandle; 2]),
    // The map gradient H, through the prepare block's map.
    Prepare(&'a TensorHandle),
}

pub(crate) struct Board {
    pub(crate) read: SavedRead,
    pub(crate) ff: Feed,
    pub(crate) scores: Scores,
}

pub(crate) struct Feedback {
    direct: TensorHandle,
    dy: TensorHandle,
}

// The flash backward kernel and its extra operands: for a map bank its saved
// map, the bank, its dS out and a route's X and GC.
enum Replay<'a> {
    Ordinary,
    Map(
        &'a TensorHandle,
        usize,
        &'a TensorHandle,
        Option<[&'a TensorHandle; 2]>,
    ),
    Prepare(&'a TensorHandle),
}

// Flash board cubes walk about sixteen boards of one head each.
fn squares(boards: usize, width: usize) -> (usize, usize) {
    let stripes = boards.div_ceil(16);
    return (stripes, (width / CHANNELS).strict_mul(stripes));
}

pub(crate) struct History {
    time: SavedRead,
    ff: Feed,
    past: TensorHandle,
    inv: TensorHandle,
    cross: SavedRead,
}

impl Dispatch {
    pub(crate) fn owners(&mut self, n: usize) -> io::Result<(CubeCount, CubeDim, TensorHandle)> {
        return Ok((
            grid(n.div_ceil(UNITS))?,
            CubeDim::new_1d(threads(UNITS)),
            self.bad(n)?,
        ));
    }

    fn rotate(&mut self, layout: &TensorHandle, x: &TensorHandle, inverse: bool) -> io::Result<()> {
        let (grid, units, bad) = self.owners(x.shape()[0] / 2)?;
        self.write(x);
        attn_rotate::launch(
            &self.client,
            grid,
            units,
            arg(layout),
            arg(x),
            arg(&bad),
            inverse,
        );
        return Ok(());
    }

    // Q, K and V of one normalized X share its packed rows. Returns them in BF16.
    pub(crate) fn project_read(
        &mut self,
        x: &TensorHandle,
        w: &Read<Projection>,
        rows: usize,
        prior: Option<Prior>,
    ) -> io::Result<(TensorHandle, TensorHandle, TensorHandle)> {
        let q = self.empty::<u16>(rows.strict_mul(w.q.o))?;
        let k = self.empty::<u16>(rows.strict_mul(w.k.o))?;
        let v = self.empty::<u16>(rows.strict_mul(w.v.o))?;
        let products = [
            (&w.q, Then::Cast(&q)),
            (&w.k, Then::Cast(&k)),
            (&w.v, Then::Cast(&v)),
        ];
        self.project_shared(x, &products, rows, prior)?;
        return Ok((q, k, v));
    }

    pub(crate) fn dot(
        &mut self,
        layout: &TensorHandle,
        q: &TensorHandle,
        k: &TensorHandle,
        pitch: usize,
    ) -> io::Result<TensorHandle> {
        let rows = q.shape()[0] / CHANNELS;
        let scores = self.empty::<f32>(rows.strict_mul(pitch))?;
        let (grid, units, bad) = self.owners(rows)?;
        attn_dot::launch(
            &self.client,
            grid,
            units,
            arg(layout),
            arg(q),
            arg(k),
            arg(&scores),
            arg(&bad),
        );
        return Ok(scores);
    }

    pub(crate) fn read(
        &mut self,
        layout: &TensorHandle,
        a: &TensorHandle,
        v: &TensorHandle,
        out: &TensorHandle,
        scaled: bool,
    ) -> io::Result<()> {
        let (grid, units, bad) = self.owners(out.shape()[0])?;
        attn_read::launch(
            &self.client,
            grid,
            units,
            arg(layout),
            arg(a),
            arg(v),
            arg(out),
            arg(&bad),
            scaled,
        );
        return Ok(());
    }

    // Caller has checked any previous write to the accumulation buffer.
    pub(crate) fn keys(
        &mut self,
        layout: &TensorHandle,
        a: &TensorHandle,
        left: &TensorHandle,
        total: &TensorHandle,
        scaled: bool,
    ) -> io::Result<()> {
        let (grid, units, bad) = self.owners(total.shape()[0])?;
        self.write(total);
        attn_keys::launch(
            &self.client,
            grid,
            units,
            arg(layout),
            arg(a),
            arg(left),
            arg(total),
            arg(&bad),
            scaled,
        );
        return Ok(());
    }

    pub(crate) fn backward(
        &mut self,
        layout: &TensorHandle,
        a: &TensorHandle,
        z: &TensorHandle,
        rows: usize,
    ) -> io::Result<()> {
        self.sync_writes()?;
        let (grid, units, bad) = self.owners(rows)?;
        self.write(z);
        attn_backward::launch(
            &self.client,
            grid,
            units,
            arg(layout),
            arg(a),
            input::<f32>(z, a.shape()[0])?,
            arg(&bad),
        );
        return Ok(());
    }

    fn read_slabs(
        &mut self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        bounds: &[u32],
        asks: &[u32],
        questions: usize,
        feedback: Option<(&TensorHandle, &TensorHandle, &TensorHandle)>,
    ) -> io::Result<TensorHandle> {
        let (_, h, ..) = self.size.shape();
        let (slots, _) = bounds.as_chunks::<2>();
        let stride = questions.strict_mul(h);
        // Q asks from `asks`, else from the last slots; keys always cover
        // every slot.
        let queries = q.shape()[0] / stride;
        let base = slots.len().strict_sub(queries);
        let asked = if asks.is_empty() {
            let index = |p: usize| u32::try_from(p).expect("Pilot indices fit in u32");
            (base..slots.len()).map(index).collect()
        } else {
            asks.to_vec()
        };
        let result = self.empty::<f32>(q.shape()[0])?;
        let longest = longest(slots);
        let mut first = 0;
        while first < queries {
            let (count, pitch) = slab(slots, &asked[first..], longest, h / CHANNELS, questions);
            let word = if asks.is_empty() {
                base.strict_add(first)
            } else {
                first
            };
            let layout = self.upload(timeline(h, bounds, asks, questions, word, count))?;
            let start = first.strict_mul(stride);
            let n = count.strict_mul(stride);
            let left = self.view::<u16>(q, start, n)?;
            let out = self.view::<f32>(&result, start, n)?;
            let a = self.dot(&layout, &left, k, pitch)?;
            self.sync_writes()?;
            let (grid, units, bad) = self.owners(n / CHANNELS)?;
            self.write(&a);
            attn_history::launch(&self.client, grid, units, arg(&layout), arg(&a), arg(&bad));
            if let Some((dy, dk, dv)) = feedback {
                let dy = self.view::<u16>(dy, start, n)?;
                let ds = self.dot(&layout, &dy, v, pitch)?;
                self.backward(&layout, &a, &ds, n / CHANNELS)?;
                self.write(&out);
                self.read(&layout, &ds, k, &out, true)?;
                self.keys(&layout, &ds, &left, dk, true)?;
                self.keys(&layout, &a, &dy, dv, false)?;
            } else {
                self.write(&out);
                self.read(&layout, &a, v, &out, false)?;
            }
            first = first.strict_add(count);
        }
        return Ok(result);
    }

    fn group_grid(
        &mut self,
        rows: usize,
        groups: usize,
    ) -> io::Result<(CubeCount, CubeDim, TensorHandle)> {
        let (_, h, ..) = self.size.shape();
        let cubes = rows.div_ceil(16).strict_mul(h / 32).strict_mul(groups);
        return Ok((grid(cubes)?, CubeDim::new_1d(32), self.bad(cubes)?));
    }

    // Time Q,K,V or cross K,V share one normalized X. Bind W for X Wᵀ
    // or the same BF16 G as the input gradient for Gᵀ X.
    fn grouped(
        &mut self,
        x: &TensorHandle,
        m: usize,
        products: &[(&TensorHandle, &TensorHandle)],
        dw: bool,
    ) -> io::Result<()> {
        let (_, h, ..) = self.size.shape();
        let rows = if dw { h } else { m };
        let (grid, units, bad) = self.group_grid(rows, products.len())?;
        let x = input::<u16>(x, m.strict_mul(h))?;
        for &(right, out) in products {
            if dw {
                input::<f32>(out, h.strict_mul(h))?;
                self.write(out);
            } else {
                input::<u16>(right, h.strict_mul(h))?;
            }
        }
        match products {
            [(q, yq), (k, yk), (v, yv)] => ff_time::launch(
                &self.client,
                grid,
                units,
                x,
                arg(q),
                arg(k),
                arg(v),
                arg(yq),
                arg(yk),
                arg(yv),
                arg(&bad),
                h,
                dw,
            ),
            [(k, yk), (v, yv)] => ff_cross::launch(
                &self.client,
                grid,
                units,
                x,
                arg(k),
                arg(v),
                arg(yk),
                arg(yv),
                arg(&bad),
                h,
                dw,
            ),
            _ => return Err(io::ErrorKind::InvalidInput.into()),
        }
        return Ok(());
    }

    pub(crate) fn read_history(
        &mut self,
        model: &Model<Projection>,
        board: &TensorHandle,
        time: &TensorHandle,
        absolute: &TensorHandle,
        bounds: &[u32],
        asks: &[u32],
    ) -> io::Result<(TensorHandle, History)> {
        let (_, h, ..) = self.size.shape();
        let m = bounds.len() / 2;
        let bank = self.upload(timeline(h, bounds, &[], 1, 0, m))?;
        let read = |d: &mut Self,
                    weights: &Read<Projection>,
                    x: &TensorHandle,
                    past: Option<&TensorHandle>|
         -> io::Result<_> {
            let questions = if past.is_some() { KEYS } else { 1 };
            // Cross may read the boards of the asking or last slots only.
            let rows = x.shape()[0] / weights.gain.shape()[0];
            let asking = rows / questions;
            let (norm, inv) = d.norm(x, &weights.gain, rows)?;
            let n = m.strict_mul(h);
            let kv = past.unwrap_or(&norm);
            weights.k.check(kv, m)?;
            weights.v.check(kv, m)?;
            let k = d.empty::<f32>(n)?;
            let v = d.empty::<f32>(n)?;
            let wk = (&weights.k.weight, &k);
            let wv = (&weights.v.weight, &v);
            let (q, layout) = if let Some(source) = past {
                d.grouped(source, m, &[wk, wv], false)?;
                let q = d.project(&norm, &weights.q, rows)?;
                d.sync_writes()?;
                let (grid, units, bad) = d.owners(rows.strict_mul(h))?;
                d.write(&q);
                attn_tag::launch(
                    &d.client,
                    grid,
                    units,
                    input::<u32>(absolute, rows)?,
                    input::<f32>(&model.tags, h.strict_mul(KEYS))?,
                    arg(&q),
                    arg(&bad),
                );
                let first = if asks.is_empty() {
                    m.strict_sub(asking)
                } else {
                    0
                };
                let layout = timeline(h, bounds, asks, questions, first, asking);
                (q, d.upload(layout)?)
            } else {
                weights.q.check(&norm, m)?;
                let q = d.empty::<f32>(n)?;
                d.grouped(&norm, m, &[(&weights.q.weight, &q), wk, wv], false)?;
                (q, bank.clone())
            };
            d.sync_writes()?;
            d.rotate(&layout, &q, false)?;
            d.rotate(&bank, &k, false)?;
            let q = d.cast(&q)?;
            let k = d.cast(&k)?;
            let v = d.cast(&v)?;
            let asks = if past.is_some() { asks } else { &[] };
            let joined = d.read_slabs(&q, &k, &v, bounds, asks, questions, None)?;
            let joined = d.cast(&joined)?;
            let middle = d.empty::<u16>(x.shape()[0])?;
            d.project_shared(&joined, &[(&weights.o, Then::Skip(x, &middle))], rows, None)?;
            Ok((
                middle,
                SavedRead {
                    x: x.clone(),
                    inv,
                    q,
                    k,
                    v,
                    joined,
                    scan: None,
                },
            ))
        };
        let (middle, time) = read(self, &model.time.read, time, None)?;
        let (past, ff_inv, z) = self.feed_forward(
            &middle,
            &model.time.gain,
            &model.time.up,
            &model.time.down,
            m,
        )?;
        let (source, inv) = self.norm(&past, &model.history_gain, m)?;
        let (combined, cross) = read(self, &model.cross, board, Some(&source))?;
        let ff = Feed {
            middle,
            inv: ff_inv,
            z,
        };
        return Ok((
            combined,
            History {
                time,
                ff,
                past,
                inv,
                cross,
            },
        ));
    }

    // Returns the joined FP32 gradient and its BF16 copy for the output product.
    fn feed_backward(
        &mut self,
        w: &Block<Projection>,
        grad: &Block<TensorHandle>,
        ff: &Feed,
        incoming: &TensorHandle,
        step: u32,
        visit: usize,
    ) -> io::Result<(TensorHandle, TensorHandle)> {
        let (dz, scans) = self.down_backward(&ff.z, &w.down, incoming, &grad.down, step, visit)?;
        let rows = ff.inv.shape()[0];
        let (norm, _, prior) = self.norm_for(&ff.middle, &w.gain, rows, &w.up, true)?;
        // dN, the reverse's only input gradient, is stored in BF16.
        let dn = self.empty::<u16>(incoming.shape()[0])?;
        let up = (&w.up, &dz, &grad.up, scans.as_ref(), Then::Cast(&dn));
        self.shared_backward(&norm, prior, &[up], step, visit)?;
        let g = self.empty::<u16>(incoming.shape()[0])?;
        let direct = self.join_backward(
            &ff.middle,
            &w.gain,
            &ff.inv,
            &[&dn],
            Some(incoming),
            Some(&grad.gain),
            Some(&g),
        )?;
        return Ok((direct, g));
    }

    fn output_backward(
        &mut self,
        w: &Read<Projection>,
        grad: &Read<TensorHandle>,
        read: &SavedRead,
        g: &TensorHandle,
        step: u32,
        visit: usize,
    ) -> io::Result<TensorHandle> {
        let dy = self.empty::<u16>(read.joined.shape()[0])?;
        let o = [(&w.o, g, &grad.o, None, Then::Cast(&dy))];
        let prior = read.scan.clone().map(Prior::Scanned);
        self.shared_backward(&read.joined, prior, &o, step, visit)?;
        return Ok(dy);
    }

    fn grouped_backward(
        &mut self,
        x: &TensorHandle,
        m: usize,
        products: &[(&TensorHandle, &Projection, &TensorHandle)],
    ) -> io::Result<Vec<TensorHandle>> {
        let (_, h, ..) = self.size.shape();
        let n = m.strict_mul(h);
        let prepare = |d: &mut Self, dy: &TensorHandle, w: &Projection| -> io::Result<_> {
            w.check(x, m)?;
            let g = d.cast(dy)?;
            input::<u16>(&g, n)?;
            Ok((
                g,
                input::<u16>(&w.weight, h.strict_mul(h))?,
                d.empty::<f32>(n)?,
            ))
        };
        let [q @ .., (k, wk, dwk), (v, wv, dwv)] = products else {
            return Err(io::ErrorKind::InvalidInput.into());
        };
        let (gk, wk, dk) = prepare(self, k, wk)?;
        let (gv, wv, dv) = prepare(self, v, wv)?;
        let (grid, units, bad) = self.group_grid(m, products.len())?;
        let parts = match q {
            [(q, wq, dwq)] => {
                let (gq, wq, dq) = prepare(self, q, wq)?;
                ff_time_dx::launch(
                    &self.client,
                    grid,
                    units,
                    arg(&gq),
                    wq,
                    arg(&gk),
                    wk,
                    arg(&gv),
                    wv,
                    arg(&dq),
                    arg(&dk),
                    arg(&dv),
                    arg(&bad),
                    h,
                );
                self.grouped(x, m, &[(&gq, dwq), (&gk, dwk), (&gv, dwv)], true)?;
                vec![dq, dk, dv]
            }
            [] => {
                ff_cross_dx::launch(
                    &self.client,
                    grid,
                    units,
                    arg(&gk),
                    wk,
                    arg(&gv),
                    wv,
                    arg(&dk),
                    arg(&dv),
                    arg(&bad),
                    h,
                );
                self.grouped(x, m, &[(&gk, dwk), (&gv, dwv)], true)?;
                vec![dk, dv]
            }
            _ => return Err(io::ErrorKind::InvalidInput.into()),
        };
        return Ok(parts);
    }

    // The projections share normalized rows. Join their input gradients
    // in FP32 while reversing the one normalization and gain, then add
    // the direct path if there is one.
    fn source_backward(
        &mut self,
        x: &TensorHandle,
        inv: &TensorHandle,
        gain: &TensorHandle,
        dgain: &TensorHandle,
        products: &[(&TensorHandle, &Projection, &TensorHandle)],
        scans: Option<&[[Scan; 2]; 3]>,
        direct: Option<&TensorHandle>,
        step: u32,
        visit: usize,
    ) -> io::Result<TensorHandle> {
        let rows = inv.shape()[0];
        // Only time QKV and cross KV take H-wide FP32 gradients. Board QKV and
        // cross Q take D-wide BF16 gradients and keep their original dispatch.
        let (_, h, ..) = self.size.shape();
        let dn = if gain.shape()[0] == h {
            let (norm, _) = self.norm(x, gain, rows)?;
            self.grouped_backward(&norm, rows, products)?
        } else {
            let [(_, w, _), ..] = products else {
                return Err(io::ErrorKind::InvalidInput.into());
            };
            let (norm, _, prior) = self.norm_for(x, gain, rows, w, true)?;
            // The D-wide input gradients are stored in BF16 before the join.
            let mut parts = Vec::new();
            for _ in products {
                parts.push(self.empty::<u16>(x.shape()[0])?);
            }
            let shared = (0..)
                .zip(products)
                .zip(&parts)
                .map(|((i, &(g, w, dw)), part)| (w, g, dw, scans.map(|s| &s[i]), Then::Cast(part)))
                .collect::<Vec<_>>();
            self.shared_backward(&norm, prior, &shared, step, visit)?;
            parts
        };
        let parts = dn.iter().collect::<Vec<_>>();
        let dx = self.join_backward(x, gain, inv, &parts, direct, Some(dgain), None)?;
        return Ok(dx);
    }

    fn self_backward(
        &mut self,
        w: &Read<Projection>,
        grad: &Read<TensorHandle>,
        read: &SavedRead,
        direct: &TensorHandle,
        dq: &TensorHandle,
        dk: &TensorHandle,
        dv: &TensorHandle,
        scans: Option<&[[Scan; 2]; 3]>,
        step: u32,
        visit: usize,
    ) -> io::Result<TensorHandle> {
        return self.source_backward(
            &read.x,
            &read.inv,
            &w.gain,
            &grad.gain,
            &[
                (dq, &w.q, &grad.q),
                (dk, &w.k, &grad.k),
                (dv, &w.v, &grad.v),
            ],
            scans,
            Some(direct),
            step,
            visit,
        );
    }

    pub(crate) fn board_feedback(
        &mut self,
        w: &Block<Projection>,
        grad: &Block<TensorHandle>,
        board: &Board,
        incoming: &TensorHandle,
        step: u32,
        visit: usize,
    ) -> io::Result<Feedback> {
        let (direct, g) = self.feed_backward(w, grad, &board.ff, incoming, step, visit)?;
        let dy = self.output_backward(&w.read, &grad.read, &board.read, &g, step, visit)?;
        return Ok(Feedback { direct, dy });
    }

    // Parts of the pack scans that flash kernels write: one slab per scan of
    // [board, head] parts, each slab at an aligned offset.
    fn scan_parts(&mut self, scans: usize, n: usize) -> io::Result<[TensorHandle; 2]> {
        let stride = self.scan_stride(n);
        let peaks = self.empty::<f32>(scans.strict_mul(stride))?;
        let failures = self.empty::<u32>(scans.strict_mul(stride))?;
        return Ok([peaks, failures]);
    }

    fn scan_stride(&self, n: usize) -> usize {
        let align = self.client.properties().memory.alignment as usize / size_of::<f32>();
        return (n / (KEYS * CHANNELS)).next_multiple_of(align);
    }

    // Each scan's per-board outer scale and failures, as `ff_scan` writes them.
    fn settle_scans<const S: usize>(
        &mut self,
        [peaks, failures]: &[TensorHandle; 2],
        n: usize,
    ) -> io::Result<[Scan; S]> {
        let (d, ..) = self.size.shape();
        let boards = n / KEYS.strict_mul(d);
        let parts = n / (KEYS * CHANNELS);
        let stride = self.scan_stride(n);
        let mut scans = Vec::new();
        for scan in 0..S {
            let peaks = self.view::<f32>(peaks, scan * stride, parts)?;
            let failures = self.view::<u32>(failures, scan * stride, parts)?;
            let (g, bad) = self.board_scan(boards)?;
            ff_settle_parts::launch(
                &self.client,
                grid(boards)?,
                CubeDim::new_1d(threads(REDUCE)),
                arg(&peaks),
                arg(&failures),
                arg(&g),
                arg(&bad),
            );
            scans.push((g, bad));
        }
        return scans
            .try_into()
            .map_err(|_| io::ErrorKind::InvalidData.into());
    }

    // Y = softmax(Q Kᵀ / 8 + shift) V in BF16, without saved scores.
    pub(crate) fn board_read(
        &mut self,
        shift: &TensorHandle,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
    ) -> io::Result<(TensorHandle, [Scan; 2])> {
        let n = q.shape()[0];
        let (d, ..) = self.size.shape();
        let (_, cubes) = squares(n / KEYS.strict_mul(d), d);
        let y = self.empty::<u16>(n)?;
        let found = self.scan_parts(2, n)?;
        let bad = self.bad(cubes)?;
        attn_square::launch(
            &self.client,
            grid(cubes)?,
            CubeDim::new_1d(threads(128)),
            input::<u16>(q, n)?,
            input::<u16>(k, n)?,
            input::<u16>(v, n)?,
            arg(shift),
            arg(&y),
            arg(&found[0]),
            arg(&found[1]),
            arg(&bad),
        );
        return Ok((y, self.settle_scans(&found, n)?));
    }

    // As board_read for the prepare block, which also writes the BF16 map
    // tanh(center(S)) for every head.
    pub(crate) fn board_prepare(
        &mut self,
        shift: &TensorHandle,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
    ) -> io::Result<(TensorHandle, TensorHandle, [Scan; 2])> {
        let n = q.shape()[0];
        let (d, ..) = self.size.shape();
        let (_, cubes) = squares(n / KEYS.strict_mul(d), d);
        let y = self.empty::<u16>(n)?;
        let map = self.empty::<u16>(n)?;
        let found = self.scan_parts(2, n)?;
        let bad = self.bad(cubes)?;
        attn_square_prepare::launch(
            &self.client,
            grid(cubes)?,
            CubeDim::new_1d(threads(128)),
            input::<u16>(q, n)?,
            input::<u16>(k, n)?,
            input::<u16>(v, n)?,
            arg(shift),
            arg(&map),
            arg(&y),
            arg(&found[0]),
            arg(&found[1]),
            arg(&bad),
        );
        let scans = self.settle_scans(&found, n)?;
        return Ok((y, map, scans));
    }

    // As board_read with the map bias on one bank. Also returns that bank of
    // the map, compact [board, query, bank head, key], for backward.
    pub(crate) fn board_map(
        &mut self,
        shift: &TensorHandle,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        map: &TensorHandle,
        bank: usize,
    ) -> io::Result<(TensorHandle, TensorHandle, [Scan; 2])> {
        let n = q.shape()[0];
        let (d, ..) = self.size.shape();
        let (_, cubes) = squares(n / KEYS.strict_mul(d), d);
        let y = self.empty::<u16>(n)?;
        let saved = self.empty::<u16>(n / d * WIDTH)?;
        let found = self.scan_parts(2, n)?;
        let bad = self.bad(cubes)?;
        let qk = self.empty::<f32>(cubes)?;
        attn_square_map::launch(
            &self.client,
            grid(cubes)?,
            CubeDim::new_1d(threads(128)),
            input::<u16>(q, n)?,
            input::<u16>(k, n)?,
            input::<u16>(v, n)?,
            arg(shift),
            input::<u16>(map, n)?,
            arg(&saved),
            arg(&y),
            arg(&found[0]),
            arg(&found[1]),
            arg(&bad),
            arg(&qk),
            bank,
            self.peaks.is_some(),
        );
        if let Some(peaks) = &mut self.peaks {
            peaks.push(qk);
        }
        let scans = self.settle_scans(&found, n)?;
        return Ok((y, saved, scans));
    }

    // As board_map for a route. Also returns the bank's fresh centered scores
    // and probabilities, compact.
    pub(crate) fn board_route(
        &mut self,
        shift: &TensorHandle,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        map: &TensorHandle,
        bank: usize,
    ) -> io::Result<([TensorHandle; 4], [Scan; 2])> {
        let n = q.shape()[0];
        let (d, ..) = self.size.shape();
        let (_, cubes) = squares(n / KEYS.strict_mul(d), d);
        let y = self.empty::<u16>(n)?;
        let saved = self.empty::<u16>(n / d * WIDTH)?;
        let sc = self.empty::<f32>(n / d * WIDTH)?;
        let a = self.empty::<f32>(n / d * WIDTH)?;
        let found = self.scan_parts(2, n)?;
        let bad = self.bad(cubes)?;
        let qk = self.empty::<f32>(cubes)?;
        attn_square_route::launch(
            &self.client,
            grid(cubes)?,
            CubeDim::new_1d(threads(128)),
            input::<u16>(q, n)?,
            input::<u16>(k, n)?,
            input::<u16>(v, n)?,
            arg(shift),
            input::<u16>(map, n)?,
            arg(&saved),
            arg(&sc),
            arg(&a),
            arg(&y),
            arg(&found[0]),
            arg(&found[1]),
            arg(&bad),
            arg(&qk),
            bank,
            self.peaks.is_some(),
        );
        if let Some(peaks) = &mut self.peaks {
            peaks.push(qk);
        }
        let scans = self.settle_scans(&found, n)?;
        return Ok(([y, saved, sc, a], scans));
    }

    // dS here includes any map feedback. Each flash cube sums its boards'
    // FP32 dS for the shared displacement before any BF16 cast or 1/8.
    pub(crate) fn board_backward(
        &mut self,
        w: &Block<Projection>,
        grad: &Block<TensorHandle>,
        board: &Board,
        feedback: &Feedback,
        shifts: (&TensorHandle, &TensorHandle),
        map: Option<MapFeedback<'_>>,
        step: u32,
        visit: usize,
    ) -> io::Result<(TensorHandle, Option<TensorHandle>)> {
        let read = &board.read;
        let ds = match &board.scores {
            Scores::Map(saved, _) => Some(self.empty::<f32>(saved.shape()[0])?),
            Scores::Ordinary | Scores::Prepare => None,
        };
        let replay = match (&board.scores, map, &ds) {
            (Scores::Ordinary, None, _) => Replay::Ordinary,
            (Scores::Map(saved, bank), None, Some(out)) => Replay::Map(saved, *bank, out, None),
            (Scores::Map(saved, bank), Some(MapFeedback::Route(route)), Some(out)) => {
                Replay::Map(saved, *bank, out, Some(route))
            }
            (Scores::Prepare, Some(MapFeedback::Prepare(h)), _) => Replay::Prepare(h),
            _ => return Err(io::ErrorKind::InvalidInput.into()),
        };
        let ([dq, dk, dv], scans) = self.square_backward(read, &feedback.dy, shifts, replay)?;
        let dx = self.self_backward(
            &w.read,
            &grad.read,
            read,
            &feedback.direct,
            &dq,
            &dk,
            &dv,
            Some(&scans),
            step,
            visit,
        )?;
        return Ok((dx, ds));
    }

    // BF16 dQ, dK and dV with their plain and rotated pack scans. Each cube
    // leaves its board sum of dS in stripe parts; attn_shift adds stripes,
    // then squares.
    fn square_backward(
        &mut self,
        read: &SavedRead,
        dy: &TensorHandle,
        (shift, dshift): (&TensorHandle, &TensorHandle),
        replay: Replay<'_>,
    ) -> io::Result<([TensorHandle; 3], [[Scan; 2]; 3])> {
        let n = read.q.shape()[0];
        let (d, ..) = self.size.shape();
        let span = KEYS.strict_mul(d);
        let (stripes, cubes) = squares(n / span, d);
        let [dq, dk, dv] = [(); 3].map(|()| self.empty::<u16>(n));
        let (dq, dk, dv) = (dq?, dk?, dv?);
        self.sync_writes()?;
        let parts = self.empty::<f32>(stripes.strict_mul(span))?;
        let found = self.scan_parts(6, n)?;
        let bad = self.bad(cubes)?;
        let (q, k, v) = (&read.q, &read.k, &read.v);
        let [q, k, v, dy] = [q, k, v, dy].map(|x| input::<u16>(x, n));
        let units = CubeDim::new_1d(threads(128));
        match replay {
            Replay::Ordinary => attn_square_backward::launch(
                &self.client,
                grid(cubes)?,
                units,
                q?,
                k?,
                v?,
                arg(shift),
                dy?,
                arg(&dq),
                arg(&dk),
                arg(&dv),
                arg(&parts),
                arg(&found[0]),
                arg(&found[1]),
                arg(&bad),
            ),
            Replay::Map(saved, bank, ds, None) => attn_square_map_backward::launch(
                &self.client,
                grid(cubes)?,
                units,
                q?,
                k?,
                v?,
                arg(shift),
                arg(saved),
                dy?,
                arg(&dq),
                arg(&dk),
                arg(&dv),
                arg(&parts),
                arg(ds),
                arg(&found[0]),
                arg(&found[1]),
                arg(&bad),
                bank,
            ),
            Replay::Map(saved, bank, ds, Some([x, gc])) => attn_square_route_backward::launch(
                &self.client,
                grid(cubes)?,
                units,
                q?,
                k?,
                v?,
                arg(shift),
                arg(saved),
                arg(x),
                arg(gc),
                dy?,
                arg(&dq),
                arg(&dk),
                arg(&dv),
                arg(&parts),
                arg(ds),
                arg(&found[0]),
                arg(&found[1]),
                arg(&bad),
                bank,
            ),
            Replay::Prepare(h) => attn_square_prepare_backward::launch(
                &self.client,
                grid(cubes)?,
                units,
                q?,
                k?,
                v?,
                arg(shift),
                arg(h),
                dy?,
                arg(&dq),
                arg(&dk),
                arg(&dv),
                arg(&parts),
                arg(&found[0]),
                arg(&found[1]),
                arg(&bad),
            ),
        }
        let cells = dshift.shape()[0];
        let bad = self.bad(cells)?;
        self.write(dshift);
        attn_shift::launch(
            &self.client,
            grid(cells)?,
            CubeDim::new_1d(threads(KEYS)),
            arg(&parts),
            arg(dshift),
            arg(&bad),
        );
        let [plain_q, turned_q, plain_k, turned_k, plain_v, turned_v] =
            self.settle_scans(&found, n)?;
        let scans = [
            [plain_q, turned_q],
            [plain_k, turned_k],
            [plain_v, turned_v],
        ];
        return Ok(([dq, dk, dv], scans));
    }

    fn slab_feedback(
        &mut self,
        read: &SavedRead,
        dy: &TensorHandle,
        bounds: &[u32],
        asks: &[u32],
        questions: usize,
    ) -> io::Result<(TensorHandle, TensorHandle, TensorHandle)> {
        // These totals belong to the full bank, not to a slab. A later
        // reader still contributes to a key before its own slab start.
        let (_, h, ..) = self.size.shape();
        let m = bounds.len() / 2;
        let queries = if asks.is_empty() { m } else { asks.len() };
        let dk = self.zeros(m.strict_mul(h))?;
        let dv = self.zeros(m.strict_mul(h))?;
        let dq = self.read_slabs(
            &read.q,
            &read.k,
            &read.v,
            bounds,
            asks,
            questions,
            Some((dy, &dk, &dv)),
        )?;
        self.sync_writes()?;
        let bank = self.upload(timeline(h, bounds, &[], 1, 0, m))?;
        let layout = if questions == 1 {
            bank.clone()
        } else {
            self.upload(timeline(h, bounds, asks, questions, 0, queries))?
        };
        self.rotate(&layout, &dq, true)?;
        self.rotate(&bank, &dk, true)?;
        return Ok((dq, dk, dv));
    }

    pub(crate) fn history_backward(
        &mut self,
        model: &Model<Projection>,
        grad: &Model<TensorHandle>,
        history: &History,
        absolute: &TensorHandle,
        bounds: &[u32],
        asks: &[u32],
        incoming: &TensorHandle,
        step: u32,
    ) -> io::Result<(TensorHandle, TensorHandle)> {
        let (_, h, ..) = self.size.shape();
        let w = &model.cross;
        let g = &grad.cross;
        let cross = &history.cross;
        let gi = self.cast(incoming)?;
        let dy = self.output_backward(w, g, cross, &gi, step, 0)?;
        let (dq, dk, dv) = self.slab_feedback(cross, &dy, bounds, asks, KEYS)?;
        let (grid, units, bad) = self.owners(h.strict_mul(KEYS))?;
        self.write(&grad.tags);
        attn_tags::launch(
            &self.client,
            grid,
            units,
            arg(absolute),
            arg(&dq),
            arg(&grad.tags),
            arg(&bad),
        );
        let gq = self.cast(&dq)?;
        let board = self.source_backward(
            &cross.x,
            &cross.inv,
            &w.gain,
            &g.gain,
            &[(&gq, &w.q, &g.q)],
            None,
            Some(incoming),
            step,
            0,
        )?;
        let past = self.source_backward(
            &history.past,
            &history.inv,
            &model.history_gain,
            &grad.history_gain,
            &[(&dk, &w.k, &g.k), (&dv, &w.v, &g.v)],
            None,
            None,
            step,
            0,
        )?;

        let w = &model.time;
        let g = &grad.time;
        let time = &history.time;
        let (direct, gd) = self.feed_backward(w, g, &history.ff, &past, step, 0)?;
        let dy = self.output_backward(&w.read, &g.read, time, &gd, step, 0)?;
        let (dq, dk, dv) = self.slab_feedback(time, &dy, bounds, &[], 1)?;
        let dt = self.self_backward(
            &w.read, &g.read, time, &direct, &dq, &dk, &dv, None, step, 0,
        )?;
        return Ok((board, dt));
    }
}

#[cfg(test)]
pub(crate) mod live_tests {
    use super::*;

    pub(crate) fn check_history(d: &mut Dispatch) {
        // One cross game of 1,024 slots spans several slabs. Q and K are zero,
        // so slot p reads its p + 1 keys at 1 / (p + 1). Only slots 0, 1, 511
        // and 1023 have dY = 1: key j gains 64 per such reader, scaled by
        // 1, 1/2, 1/512 and 1/1024, and every partial is exactly dyadic.
        let (_, h, ..) = d.size.shape();
        const SLOTS: usize = 1024;
        let bounds = [0u32, 1024].repeat(SLOTS);
        let (slots, _) = bounds.as_chunks::<2>();
        let asked = (0..u32::try_from(SLOTS).unwrap()).collect::<Vec<_>>();
        assert!(slab(slots, &asked, longest(slots), h / CHANNELS, KEYS).0 < SLOTS);
        let q = d.upload(vec![0u16; h.strict_mul(SLOTS * KEYS)]).unwrap();
        let k = d.upload(vec![0u16; h.strict_mul(SLOTS)]).unwrap();
        let v = d.upload(vec![0u16; h.strict_mul(SLOTS)]).unwrap();
        let mut values = vec![0u16; h.strict_mul(SLOTS * KEYS)];
        for slot in [0usize, 1, 511, 1023] {
            let start = h.strict_mul(slot * KEYS);
            values[start..start.strict_add(h.strict_mul(KEYS))].fill(0x3f80);
        }
        let dy = d.upload(values).unwrap();
        let dk = d.zeros(h.strict_mul(SLOTS)).unwrap();
        let dv = d.zeros(h.strict_mul(SLOTS)).unwrap();
        let dq = d
            .read_slabs(&q, &k, &v, &bounds, &[], KEYS, Some((&dy, &dk, &dv)))
            .unwrap();
        d.read_totals().unwrap();
        for gradient in [dq, dk] {
            assert!(
                d.read_values(&gradient)
                    .unwrap()
                    .iter()
                    .all(|x| x.abs().to_bits() == 0)
            );
        }
        let values = d.read_values(&dv).unwrap();
        for (key, row) in values.chunks(h).enumerate() {
            let mut expected = 0.0625f32;
            if key <= 511 {
                expected += 0.125;
            }
            if key <= 1 {
                expected += 32.0;
            }
            if key == 0 {
                expected += 64.0;
            }
            for value in row {
                assert_eq!(value.to_bits(), expected.to_bits(), "{key}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reading_queries() {
        // Games [0,3) and [3,7). Slot k is read by the asks in [k, game end);
        // asking from every slot reads as the contiguous layout does.
        let bounds = [[0u32, 3]; 3]
            .into_iter()
            .chain([[3, 7]; 4])
            .flatten()
            .collect::<Vec<_>>();
        for (asks, expected) in [
            (
                &[1u32, 2, 4, 6][..],
                [0, 2, 0, 2, 1, 2, 2, 4, 2, 4, 3, 4, 3, 4],
            ),
            (
                &[0, 1, 2, 3, 4, 5, 6],
                [0, 3, 1, 3, 2, 3, 3, 7, 4, 7, 5, 7, 6, 7],
            ),
        ] {
            let layout = timeline(64, &bounds, asks, 64, 0, asks.len());
            let readers = &layout[layout.len().strict_sub(bounds.len())..];
            assert_eq!(readers, expected, "{asks:?}");
        }
    }

    #[test]
    fn limits_history_slabs() {
        let mut small = vec![[0, 3]; 3];
        small.extend([[3, 7]; 4]);
        small.extend([[7, 12]; 5]);
        let mut long = vec![[0, 2]; 2];
        for start in [2, 1026, 2050] {
            long.extend(vec![[start, start + 1024]; 1024]);
        }
        // XL has 4 heads: 128 cross slots of 1024-slot games. Sixteen heads
        // also bound time at 2048 slots.
        for (slots, heads, questions, first, expected) in [
            (&small[..], 1, 64, 2, (10, 5)),
            (&small[..3], 1, 64, 2, (1, 3)),
            (&long, 4, 64, 0, (128, 126)),
            (&long, 16, 64, 0, (32, 30)),
            (&long, 16, 64, 1026, (32, 32)),
            (&long, 16, 64, 3060, (14, 1024)),
            (&long, 16, 1, 0, (2048, 1024)),
            (&long, 16, 1, 2048, (1026, 1024)),
        ] {
            let asked = (first..u32::try_from(slots.len()).unwrap()).collect::<Vec<_>>();
            assert_eq!(
                slab(slots, &asked, longest(slots), heads, questions),
                expected,
                "{questions} {first}"
            );
        }
        // Asking slots in any order: the longest game anywhere bounds the
        // count, the slab's own asks the pitch.
        for (asked, expected) in [
            (&[2u32, 6, 11][..], (3, 5)),
            (&[11, 2], (2, 5)),
            (&[2], (1, 3)),
        ] {
            assert_eq!(
                slab(&small, asked, longest(&small), 1, 64),
                expected,
                "{asked:?}"
            );
        }
    }
}
