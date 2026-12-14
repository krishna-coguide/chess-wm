mod block;
mod dispatch;
mod model;
mod update;

use crate::attention::{CHANNELS, attn_board};
use crate::expansion::{UNITS, widen};
use crate::{KEYS, maps, policy, rows};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use dispatch::{D, Dispatch, arg, grid, input, threads};
use game::MOVE_COUNT;
use game_records::{Record, read_game};
use model::{Block, Model, layout};
use std::fs::File;
use std::io::{self, BufRead, BufReader, ErrorKind};
use std::path::Path;

const SEED: u32 = 0;
const MAIN: usize = 3;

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
    ) -> io::Result<TensorHandle> {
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
        return self.dot(heads, &u, &partner, KEYS);
    }

    // The score buffer becomes probabilities in place. The write sees
    // fresh centered scores and the old map until every head has read it.
    fn normalize(
        &mut self,
        heads: &TensorHandle,
        shift: &TensorHandle,
        a: &TensorHandle,
        map: Map,
    ) -> io::Result<Option<TensorHandle>> {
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
                Some(e)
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
                let m = self.transport(heads, a, &e)?;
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
                Some(next)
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
        model: &Model<dispatch::Projection>,
        batch: Batch,
        visits: usize,
    ) -> io::Result<(TensorHandle, TensorHandle)> {
        let roots = batch.targets.len();
        let rows = roots.strict_mul(KEYS);
        let n = rows.strict_mul(D);
        let events = self.upload(batch.events)?;
        let bounds = self.upload(batch.bounds.clone())?;
        let absolute = self.upload(batch.absolute)?;
        let (board, time, _) = self.read_inputs(model, batch.features, &events, &bounds, roots)?;
        let heads = u32::try_from(D / CHANNELS).expect("Pilot head count fits in u32");
        let heads = self.upload(vec![heads])?;
        let block = |d: &mut Self,
                     weights: &Block<dispatch::Projection>,
                     x: &TensorHandle,
                     map|
         -> io::Result<_> {
            let (norm, _) = d.norm(x, &weights.read.gain, rows)?;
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
            let (out, _, _) =
                d.feed_forward(&middle, &weights.gain, &weights.up, &weights.down, rows)?;
            Ok((out, next))
        };
        let (spatial, _) = block(self, &model.spatial, &board, Map::Ordinary)?;
        let (combined, _) = self.read_history(model, &spatial, &time, &absolute, &batch.bounds)?;
        let (prepared, map) = block(self, &model.prepare, &combined, Map::Prepare)?;
        let mut e = map.expect("preparation creates a map");
        let ones = self.upload(vec![1.0f32; D])?;
        let (root, _) = self.norm(&prepared, &ones, rows)?;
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
            let (entry, _) = self.norm(&sum, &ones, rows)?;
            let (routed, next) = block(self, &model.route, &entry, Map::Route(e))?;
            e = next.expect("route updates the map");
            let (used, _) = block(self, &model.use_block, &routed, Map::Apply(e.clone()))?;
            x = self.norm(&used, &ones, rows)?.0;
        }
        let (finish, _) = block(self, &model.finish, &x, Map::Ordinary)?;
        let (norm, _) = self.norm(&finish, &model.gain, rows)?;
        let projected = self.project(&norm, &model.policy, rows)?;
        let uw = self.cast(&projected)?;
        let cells = roots.strict_mul(MOVE_COUNT);
        let logits = self.empty::<f32>(cells)?;
        let (grid, units, bad) = self.owners(cells)?;
        policy::scores::launch(&self.client, grid, units, arg(&uw), arg(&logits), arg(&bad));
        return Ok((logits, self.upload(batch.targets)?));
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

/// Score the first 64 whole games with the initial main-depth Pilot. Returns
/// real decisions, total loss in nats and nats per decision (docs/calypso/player.md).
/// The caller owns the exclusive CUDA client and must drain and stop it on every exit.
pub fn read_score(client: &Client, sample: &Path) -> io::Result<(u32, f64, f64)> {
    let mut input = BufReader::new(File::open(sample)?);
    let mut d = Dispatch::new(client)?;
    let layout = layout();
    let offsets = d.upload(layout.offsets.clone())?;
    let master = d.read_initial(&layout, &offsets, SEED)?;
    let model = d.read_model(&layout, &master)?;
    let mut remaining = BATCH_GAMES;
    let mut pending = None;
    let mut losses = Vec::new();
    while remaining > 0 {
        let batch =
            read_batch(&mut input, &mut pending, remaining)?.ok_or(ErrorKind::UnexpectedEof)?;
        remaining = remaining.strict_sub(batch.games);
        let (logits, targets) = d.forward(&model, batch, MAIN)?;
        let values = d.loss(&logits, &targets)?;
        d.sync_writes()?;
        losses.push(values);
    }
    d.read_totals()?;
    // Host reporting only. Count every real target, not one mean per game or batch.
    let mut count = 0u32;
    let mut total = 0.0f64;
    for batch in losses {
        let values = d.read_values(&batch)?;
        count = count.strict_add(u32::try_from(values.len()).expect("a batch fits in u32"));
        total += values.into_iter().map(f64::from).sum::<f64>();
    }
    return Ok((count, total, total / f64::from(count)));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fmt::Write;
    use std::io::ErrorKind;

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
mod live_tests {
    use super::*;
    use crate::test_support;
    use cubecl::future::block_on;
    use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

    #[test]
    #[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
    fn forward() {
        test_support::on_cuda(|client| {
            let result = catch_unwind(AssertUnwindSafe(|| {
                let mut d = Dispatch::new(&client).unwrap();
                let layout = layout();
                let offsets = d.upload(layout.offsets.clone()).unwrap();
                let master = d.read_initial(&layout, &offsets, SEED).unwrap();
                let model = d.read_model(&layout, &master).unwrap();
                for visits in [1, MAIN] {
                    // Two companion slots precede the four-ply game. Its
                    // first three inputs agree, including the changed target.
                    let [a, b, c] = [
                        "e2e4 e7e5 g1f3 b8c6\nd2d4 d7d5\n",
                        "e2e4 e7e5 f1c4 g8f6\nd2d4 d7d5\n",
                        "e2e4 e7e5 g1f3 b8c6\ng1f3 g8f6\n",
                    ]
                    .map(|line| {
                        let batch = read_batch(&mut line.as_bytes(), &mut None, 2)
                            .unwrap()
                            .unwrap();
                        let (logits, _) = d.forward(&model, batch, visits).unwrap();
                        d.read_totals().unwrap();
                        let scores = d.read_values(&logits).unwrap();
                        assert!(scores.iter().all(|x| x.is_finite()));
                        scores
                    });
                    let reveal = MOVE_COUNT.strict_mul(5);
                    for i in MOVE_COUNT.strict_mul(2)..reveal {
                        assert_eq!(a[i].to_bits(), b[i].to_bits(), "{visits} {i}");
                        assert_eq!(a[i].to_bits(), c[i].to_bits(), "{visits} {i}");
                    }
                    assert!(
                        (reveal..a.len()).any(|i| a[i].to_bits() != b[i].to_bits()),
                        "{visits}"
                    );
                }

                // Disjoint row and column contrasts select one old cell
                // through the odd transpose and its neighbor's right factor.
                let cell = |h: usize, i: usize, j| {
                    i.strict_mul(D).strict_add(h.strict_mul(KEYS)).strict_add(j)
                };
                let mut a = vec![1.0f32 / 64.0; KEYS * D];
                for (h, i, j) in [(0, 0usize, 2usize), (1, 4, 6)] {
                    let x = i.strict_add(1);
                    let y = j.strict_add(1);
                    a[cell(h, i, j)] += 1.0 / 128.0;
                    a[cell(h, x, y)] += 1.0 / 128.0;
                    a[cell(h, i, y)] -= 1.0 / 128.0;
                    a[cell(h, x, j)] -= 1.0 / 128.0;
                }
                let mut e = vec![0u16; KEYS * D];
                e[cell(1, 2, 6)] = 0x3f80;
                let heads = d.upload(vec![4u32]).unwrap();
                let a = d.upload(a).unwrap();
                let e = d.upload(e).unwrap();
                let m = d.transport(&heads, &a, &e).unwrap();
                d.read_totals().unwrap();
                let values = d.read_values(&m).unwrap();
                let mut expected = vec![0.0f32; KEYS * D];
                for (i, j, sign) in [(4, 0, 1.0f32), (4, 1, -1.0), (5, 0, -1.0), (5, 1, 1.0)] {
                    expected[cell(1, i, j)] = sign / 16_384.0;
                }
                for (x, y) in values.into_iter().zip(expected) {
                    assert_eq!((x - y).abs().to_bits(), 0, "{x} {y}");
                }

                let last = u32::try_from(MOVE_COUNT.strict_sub(1)).unwrap();
                let targets = d.upload(vec![last; 2]).unwrap();
                let mut scores = vec![16_777_216.0f32; MOVE_COUNT];
                scores.extend(vec![0.0; MOVE_COUNT]);
                scores[MOVE_COUNT] = 10_000.0;
                scores[MOVE_COUNT.strict_mul(2).strict_sub(1)] = -10_000.0;
                let logits = d.upload(scores).unwrap();
                let losses = d.loss(&logits, &targets).unwrap();
                d.read_totals().unwrap();
                let losses = d.read_values(&losses).unwrap();
                // The uniform sum is exact. Allow two FP32 ulps for ln(20480).
                let expected = 9.927_204f32;
                assert!((losses[0] - expected).abs() <= 2.0 * (expected.next_up() - expected));
                assert_eq!(losses[1].to_bits(), 20_000.0f32.to_bits());
                let poison = d.upload(vec![f32::NAN; MOVE_COUNT * 2]).unwrap();
                d.loss(&poison, &targets).unwrap();
                assert_eq!(d.read_totals().unwrap_err().kind(), ErrorKind::InvalidData);
            }));
            block_on(client.sync()).expect("drain CUDA stream");
            if let Err(payload) = result {
                resume_unwind(payload);
            }
        });
    }
}
