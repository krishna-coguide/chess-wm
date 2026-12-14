use super::*;
use crate::test_support;
use cubecl::bytes::Bytes;
use cubecl::e2m1;
use cubecl::features::ScaledMmaConfig;
use cubecl::future::block_on;
use cubecl::server::{Handle, Overlap, ServerError};
use cubecl::std::tensor::TensorHandle;

#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn pilot_on_sm120() {
    qualify(256);
}

#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn xl_on_sm120() {
    qualify(1024);
}

struct Trial {
    client: Client,
    handles: Vec<Handle>,
    folds: Vec<(TensorHandle, TensorHandle, usize, u32)>,
}

struct Pack {
    codes: TensorHandle,
    scales: TensorHandle,
}

fn arg(tensor: &TensorHandle) -> BufferArg {
    return tensor.clone().binding().into_buffer_arg();
}

fn grid(cubes: usize) -> CubeCount {
    return CubeCount::Static(u32::try_from(cubes).unwrap(), 1, 1);
}

impl Trial {
    fn upload<T: CubeElement>(&mut self, values: Vec<T>) -> TensorHandle {
        let n = values.len();
        let bytes = T::as_bytes(&values).len();
        let handle = self.client.create(Bytes::from_elems(values));
        assert_eq!(handle.size_in_used(), u64::try_from(bytes).unwrap());
        assert_eq!(handle.service, self.client.service_id());
        assert_eq!(handle.offset_start.unwrap_or(0), 0);
        for other in &self.handles {
            assert_eq!(handle.overlap(other), Overlap::Disjoint);
        }
        self.handles.push(handle.clone());
        return TensorHandle::new_contiguous([n], handle, T::cube_type());
    }

    fn pack(&mut self, n: usize) -> Pack {
        return Pack {
            codes: self.upload(vec![0x8888_8888u32; n / 8]),
            scales: self.upload(vec![0x80u8; n / GROUP]),
        };
    }

    fn status(&mut self, n: usize, fields: usize, mut limit: u32) -> TensorHandle {
        let raw = self.upload(vec![limit.strict_add(1); n.strict_mul(fields)]);
        let mut input = raw.clone();
        loop {
            let length = input.shape()[0] / fields;
            let chunks = length.div_ceil(4096);
            let next = limit.strict_mul(u32::try_from(length.min(4096)).unwrap());
            let out = self.upload(vec![next.strict_add(1); chunks.strict_mul(fields)]);
            self.folds.push((input, out.clone(), fields, limit));
            if chunks == 1 {
                return raw;
            }
            limit = next;
            input = out;
        }
    }

    // A buffer claim can fail before the fence. Keep all handles until the drain.
    fn drain<T>(&self, result: Result<T, ServerError>) -> T {
        let result = result.inspect_err(|e| println!("expansion: {e}"));
        block_on(self.client.sync()).expect("drain CUDA stream");
        return result.expect("expansion");
    }

    fn wait(&self) {
        self.drain(block_on(self.client.sync_buffers(&self.handles)));
    }

    fn read<T: CubeElement>(&self, tensor: &TensorHandle) -> Vec<T> {
        let bytes = self.drain(self.client.read_one(tensor.handle.clone()));
        assert_eq!(
            u64::try_from(bytes.len()).unwrap(),
            tensor.handle.size_in_used()
        );
        assert_eq!(T::cube_type(), tensor.dtype);
        return T::from_bytes(&bytes).to_vec();
    }

    fn decode(&self, pack: &Pack, seeded: bool, expected: impl Fn(usize) -> (u8, u8)) -> Vec<f64> {
        let codes = self.read::<u32>(&pack.codes);
        let scales = self.read::<u8>(&pack.scales);
        assert!(!codes.contains(&0x8888_8888));
        return (0..codes.len().strict_mul(8))
            .map(|slot| {
                let code =
                    u8::try_from((codes[slot / 8] >> (slot % 8).strict_mul(4)) & 15).unwrap();
                let byte = scales[slot / GROUP];
                if !seeded {
                    assert_eq!((code, byte), expected(slot), "slot {slot}");
                }
                // Seeded nonempty groups have scale >=1: q*s lies on a 1/16
                // grid. Even 2048 products sum exactly in f64 (<2^34 on a 1/256 grid).
                let scale = e4m3::from_bits(byte).to_f32();
                let min = if seeded { 1.0 } else { 0.0 };
                assert!((min..=448.0).contains(&scale) && byte < 127, "scale {byte}");
                f64::from(e2m1::from_bits(code).to_f32()) * f64::from(scale)
            })
            .collect();
    }

    fn check_status(&mut self, seeded: bool) {
        for (input, out, fields, _) in &self.folds {
            ff_totals::launch(
                &self.client,
                grid(out.shape()[0]),
                CubeDim::new_1d(256),
                arg(input),
                arg(out),
                *fields,
            );
        }
        self.wait();
        for (input, out, fields, limit) in &self.folds {
            let values = self.read::<u32>(input);
            let actual = self.read::<u32>(out);
            // The only allowed nonzeros are clipping and underflow on seeded packs.
            let allowed = if seeded { *limit } else { 0 };
            assert!(
                values.iter().all(|&count| count <= allowed),
                "status exceeds {allowed}"
            );
            let width = values.len() / *fields;
            let expected: Vec<_> = values
                .chunks(width)
                .flat_map(|field| {
                    field
                        .chunks(4096)
                        .map(|chunk| chunk.iter().copied().fold(0u32, u32::strict_add))
                })
                .collect();
            assert_eq!(actual, expected);
        }
        self.folds.clear();
    }
}

fn qualify(i: usize) {
    let o = i.strict_mul(2);
    let w = i.strict_mul(o);
    let x = i.strict_mul(128);
    let g = o.strict_mul(128);
    test_support::on_cuda(|client| {
        assert_eq!(client.properties().identity.fingerprint, "ptx_sm120");
        let config = ScaledMmaConfig {
            a_type: e2m1x2::cube_type(),
            b_type: e2m1x2::cube_type(),
            cd_type: f32::cube_type(),
            scales_type: e4m3::cube_type(),
            m: 16,
            n: 8,
            k: 64,
            scales_factor: 4,
        };
        assert!(client.features().matmul.scaled_mma.contains(&config));
        for seeded in [false, true] {
            let mut trial = Trial {
                client: client.clone(),
                handles: Vec::new(),
                folds: Vec::new(),
            };
            let (inputs, gradients, weights) = if seeded {
                (random(x, 0), random(g, 1), random(w, 2))
            } else {
                let mut weights = vec![0.0; w];
                weights[19usize.strict_mul(i).strict_add(47)] = 1.0;
                weights[20usize.strict_mul(i).strict_add(46)] = 0.5;
                weights[w.strict_sub(1)] = -0.5;
                (
                    boards(i, 47, [[1.0, -0.5], [4.0, 1.0]]),
                    boards(o, 19, [[2.0, 1.0], [-0.5, 0.125]]),
                    weights,
                )
            };
            let [a, b, weight] = [inputs, gradients, weights].map(|values| {
                trial.upload(
                    values
                        .into_iter()
                        .map(|v| u16::try_from(v.to_bits() >> 16).unwrap())
                        .collect(),
                )
            });
            let draw = trial.upload(vec![0u32, 0, 0, 0, 0, 0, 0, 1, 0]);
            let scans = [
                (&a, false, 2),
                (&a, true, 2),
                (&b, false, 2),
                (&b, true, 2),
                (&weight, false, 1),
            ];
            let scales =
                scans.map(|(_, _, n)| (trial.upload(vec![f32::NAN; n]), trial.status(n, 1, 0)));
            trial.wait();
            for ((source, rotated, n), (outer, bad)) in scans.into_iter().zip(&scales) {
                ff_scan::launch(
                    &client,
                    grid(n),
                    CubeDim::new_1d(256),
                    arg(source),
                    arg(outer),
                    arg(bad),
                    rotated,
                );
            }
            trial.check_status(seeded);
            let [sx, sxr, sg, sgr, sw] =
                scales.each_ref().map(|(scale, _)| trial.read::<f32>(scale));
            if seeded {
                for values in [&sx, &sxr, &sg, &sgr, &sw] {
                    assert!(values.iter().all(|value| (42.0..=2688.0).contains(value)));
                }
            } else {
                for values in [&sx, &sxr] {
                    check_exact("X scale", values, &[2688.0, 672.0]);
                }
                for values in [&sg, &sgr] {
                    check_exact("G scale", values, &[1344.0, 5376.0]);
                }
                check_exact("W scale", &sw, &[2688.0]);
            }
            let [(xa, xb), (xr, xrb), (ga, gb), (gr, grb), (wa, wb)] = &scales;
            let [px, rx, pg, rg, pw, wt] = [x, x, g, g, w, w].map(|n| trial.pack(n));
            let [cx, crx, cg, crg] = [x, x, g, g].map(|n| trial.status(n / 512, 2, 512));
            let cw = trial.status(w / 256, 2, 256);
            let pairs = [(); 3].map(|()| trial.upload(vec![f32::NAN; 4]));
            trial.wait();
            for (outer, bad, pack, count, rotated) in
                [(xa, xb, &px, &cx, false), (xr, xrb, &rx, &crx, true)]
            {
                ff_inputs::launch(
                    &client,
                    grid(x / 2048),
                    CubeDim::new_1d(128),
                    arg(&a),
                    arg(outer),
                    arg(bad),
                    arg(&pack.codes),
                    arg(&pack.scales),
                    arg(count),
                    rotated,
                );
            }
            for (outer, bad, pack, count, rotated) in
                [(ga, gb, &pg, &cg, false), (gr, grb, &rg, &crg, true)]
            {
                ff_gradients::launch(
                    &client,
                    grid(g / 2048),
                    CubeDim::new_1d(128),
                    arg(&b),
                    arg(outer),
                    arg(bad),
                    arg(&draw),
                    arg(&pack.codes),
                    arg(&pack.scales),
                    arg(count),
                    rotated,
                );
            }
            ff_weights::launch(
                &client,
                grid(w / 256),
                CubeDim::new_1d(32),
                arg(&weight),
                arg(wa),
                arg(wb),
                arg(&pw.codes),
                arg(&pw.scales),
                arg(&wt.codes),
                arg(&wt.scales),
                arg(&cw),
                i,
                o,
            );
            for ((left, right), pair) in [(xa, wa), (ga, wa), (gr, xr)].into_iter().zip(&pairs) {
                ff_factors::launch(
                    &client,
                    grid(1),
                    CubeDim::new_1d(128),
                    arg(left),
                    arg(right),
                    arg(pair),
                );
            }
            trial.check_status(seeded);
            for (pair, divisors) in pairs.iter().zip([
                [2688.0, 2688.0, 1344.0, 1344.0],
                [1344.0, 2688.0, 2688.0, 5376.0],
                [1344.0, 2688.0, 1344.0, 2688.0],
            ]) {
                let values = trial.read::<f32>(pair);
                if seeded {
                    assert!(values.iter().all(|&value| value.is_finite() && value > 0.0));
                } else {
                    check_exact("factors", &values, &divisors.map(|v| 1.0 / v));
                }
            }
            // 6 and -6 have codes 7 and 15. Scale bytes 126/118/110 mean 448/224/112.
            let exact_x = [[(7, 126), (15, 118)], [(7, 126), (7, 110)]];
            let exact_g = [[(7, 126), (7, 118)], [(15, 126), (7, 110)]];
            let decode = |pack: &Pack, width, channel, expected, rotated| {
                trial.decode(pack, seeded, |slot| {
                    board_code(slot, width, channel, expected, rotated)
                })
            };
            let left_x = decode(&px, i, 47, exact_x, false);
            let left_g = decode(&pg, o, 19, exact_g, false);
            let right_x = decode(&rx, i, 47, exact_x, true);
            let rotated_g = decode(&rg, o, 19, exact_g, true);
            let forward_w = trial.decode(&pw, seeded, |slot| weight_code(slot / i, slot % i, i, o));
            let backward_w =
                trial.decode(&wt, seeded, |slot| weight_code(slot % o, slot / o, i, o));

            let shapes = [
                (&px, &pw, i, o, g),
                (&pg, &wt, o, i, x),
                (&rg, &rx, TILE, i, w.strict_mul(2)),
            ];
            let products = shapes.map(|(_, _, _, _, n)| {
                (
                    trial.upload(vec![f32::NAN; n]),
                    trial.status(n / 1024, 1, 0),
                )
            });
            let dw = trial.upload(vec![f32::NAN; w]);
            let invalid = trial.status(w / PLANE, 1, 0);
            trial.wait();
            for (((left, right, depth, cols, n), pair), (out, bad)) in
                shapes.into_iter().zip(&pairs).zip(&products)
            {
                ff_product::launch(
                    &client,
                    grid(n / 4096),
                    CubeDim::new_1d(128),
                    arg(&left.codes),
                    arg(&left.scales),
                    arg(&right.codes),
                    arg(&right.scales),
                    arg(pair),
                    arg(out),
                    arg(bad),
                    depth,
                    cols,
                    if depth == TILE { o } else { 0 },
                );
            }
            ff_merge::launch(
                &client,
                grid(w / UNITS),
                CubeDim::new_1d(128),
                arg(&products[2].0),
                arg(&dw),
                arg(&invalid),
            );
            trial.check_status(seeded);
            let [y, dx, parts] = products.map(|(out, _)| trial.read::<f32>(&out));
            let merged = trial.read::<f32>(&dw);
            if seeded {
                check_dots("Y", &left_x, &forward_w, i, o, &sx, &sw, &y, None);
                check_dots("dX", &left_g, &backward_w, o, i, &sg, &sw, &dx, None);
                check_dots(
                    "dW",
                    &rotated_g,
                    &right_x,
                    TILE,
                    i,
                    &sgr,
                    &sxr,
                    &parts,
                    Some(&merged),
                );
            } else {
                check_exact("Y", &y, &boards(o, 19, [[1.0, 0.25], [4.0, -0.5]]));
                check_exact("dX", &dx, &boards(i, 47, [[2.0, -0.5], [-0.5, -0.0625]]));
                // One board per split: each contributes 64 copies of GᵀX.
                for (name, actual, values) in [
                    ("A", &parts[..w], [128.0, -64.0, 64.0, -32.0]),
                    ("B", &parts[w..], [-128.0, -32.0, 32.0, 8.0]),
                    ("dW", &merged, [0.0, -96.0, 96.0, -24.0]),
                ] {
                    let mut expected = vec![0.0; w];
                    let mut rows = expected.chunks_mut(i);
                    let first = rows.nth(19).unwrap();
                    first[47] = values[0];
                    first[i.strict_sub(1)] = values[1];
                    let last = rows.next_back().unwrap();
                    last[47] = values[2];
                    last[i.strict_sub(1)] = values[3];
                    check_exact(name, actual, &expected);
                }
            }
            println!("I={i}, seeded={seeded}: checked Y, dX, dW splits and merge");
        }
    });
}

fn boards(width: usize, channel: usize, values: [[f32; 2]; 2]) -> Vec<f32> {
    let mut result = vec![0.0; width.strict_mul(128)];
    for (r, row) in (0usize..).zip(result.chunks_mut(width)) {
        row[channel] = values[r / TILE][0];
        row[width.strict_sub(1)] = values[r / TILE][1];
    }
    return result;
}

fn random(n: usize, stream: u64) -> Vec<f32> {
    // Integers in [-16,16] are exact BF16. The rotated FP32 magnitude is at most 64.
    return (0..n)
        .map(|index| {
            let mut words = [u64::try_from(index).unwrap(), stream, 0, 0];
            philox(&mut words, 11, 22);
            f32::from(u16::try_from(words[0] % 33).unwrap()) - 16.0
        })
        .collect();
}

fn board_code(
    slot: usize,
    width: usize,
    channel: usize,
    table: [[(u8, u8); 2]; 2],
    rotated: bool,
) -> (u8, u8) {
    let board = slot / width / TILE;
    let c = if rotated {
        slot / TILE % width
    } else {
        slot % width
    };
    for (index, (code, scale)) in [channel, width.strict_sub(1)].into_iter().zip(table[board]) {
        if c == index {
            // Rotating a constant column reproduces its magnitude with these signs.
            let negative = rotated && [3, 7, 11, 12, 13, 14].contains(&(slot % GROUP));
            return (if negative { code ^ 8 } else { code }, scale);
        }
        if !rotated && c / GROUP == index / GROUP {
            return (0, scale);
        }
    }
    return (0, 0);
}

fn weight_code(row: usize, col: usize, i: usize, o: usize) -> (u8, u8) {
    // A whole 16² tile shares a scale, even on its empty rows and columns.
    if row / GROUP == 1 && col / GROUP == 2 {
        let code = match (row, col) {
            (19, 47) => 7,
            (20, 46) => 5,
            _ => 0,
        };
        return (code, 126);
    }
    if row >= o.strict_sub(GROUP) && col >= i.strict_sub(GROUP) {
        let corner = row == o.strict_sub(1) && col == i.strict_sub(1);
        return (if corner { 15 } else { 0 }, 118);
    }
    return (0, 0);
}

fn check_exact(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (cell, &value) in (0usize..).zip(actual) {
        let target = expected[cell];
        if target.abs().to_bits() == 0 {
            assert_eq!(value.abs().to_bits(), 0, "{name}[{cell}]");
        } else {
            assert_eq!(value.to_bits(), target.to_bits(), "{name}[{cell}]");
        }
    }
}

#[cube]
fn dot(left: &[f64], right: &[f64], out: &mut [f64]) {
    let (sum, mass) = left
        .iter()
        .zip(right)
        .fold((0.0f64, 0.0f64), |(sum, mass), (a, b)| {
            let term = *a * *b;
            (sum + term, mass + term.abs())
        });
    out[0] = sum;
    out[1] = mass;
}

fn check_dots(
    name: &str,
    left: &[f64],
    right: &[f64],
    depth: usize,
    cols: usize,
    a: &[f32],
    b: &[f32],
    actual: &[f32],
    merge: Option<&[f32]>,
) {
    // Rejection screen, not an ISA guarantee. 1+gamma(n,u) = 1/(1-nu).
    // One ulp per dot term plus scaling, then four FP32 roundings for the
    // two reciprocals and multiplies. dW adds one board per split and merges two.
    let u = f64::from(f32::EPSILON) / 2.0;
    let factor = |n: f64, unit| 1.0 / (1.0 - n * unit);
    let product = factor(f64::from(u32::try_from(depth).unwrap()) + 2.0, 2.0 * u) * factor(4.0, u);
    let partial = if merge.is_some() {
        product * factor(2.0, u)
    } else {
        product
    };
    let tiny = f64::from(f32::from_bits(1)) / 2.0;
    let cells = actual.len() / 2;
    let mut nonzero = [false; 2];
    for cell in 0..cells {
        let mut total = 0.0;
        let mut mass = 0.0;
        for (board, active) in (0usize..).zip(&mut nonzero) {
            let index = board.strict_mul(cells).strict_add(cell);
            let row = (index / cols).strict_mul(depth);
            let base = if merge.is_some() {
                board.strict_mul(cols)
            } else {
                0
            };
            let col = base.strict_add(cell % cols).strict_mul(depth);
            let mut reference = [0.0; 2];
            dot(
                &left[row..row.strict_add(depth)],
                &right[col..col.strict_add(depth)],
                &mut reference,
            );
            let scale = f64::from(a[board]) * f64::from(b[board % b.len()]);
            let value = reference[0] / scale;
            let magnitude = reference[1] / scale;
            let bound =
                (partial - 1.0) * magnitude + if merge.is_some() { 4.0 * tiny } else { tiny };
            let result = actual[index];
            assert!(
                (f64::from(result) - value).abs() <= bound,
                "{name}[{index}]: {result} vs {value} ± {bound}"
            );
            *active |= value.abs() > bound;
            total += value;
            mass += magnitude;
        }
        if let Some(merged) = merge {
            let bound = (product * factor(3.0, u) - 1.0) * mass + 7.0 * tiny;
            let result = merged[cell];
            assert!(
                (f64::from(result) - total).abs() <= bound,
                "merge[{cell}]: {result} vs {total} ± {bound}"
            );
        }
    }
    assert_eq!(nonzero, [true; 2], "{name}");
}
