//! Board-conditioned attention bias. Layer weights and the single shared
//! projection are BF16 [output, input]. As for the body, matmuls accumulate
//! in FP32; the reverse pass treats BF16 rounding as the identity.

use super::V2Config;
use crate::KEYS;
use crate::expansion::{UNITS, invalid, rounded};
use crate::pilot::dispatch::{Dispatch, Projection, Wide, arg, grid, input, threads};
use crate::rows::{TAIL, cube_sum, curve, gelu, gelu_backward, report, slope};
use crate::wide;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use std::io;

const COMPRESSED: usize = 32;
const FLAT: usize = KEYS.strict_mul(COMPRESSED);
const HIDDEN: usize = 256;
const CELLS: usize = KEYS.strict_mul(KEYS);

// Rows of X and G per partial compression gradient.
const SLICE: usize = 1024;

// X Wᵀ, whose 32 columns are one plane wide, below the staged product's tile.
#[cube(launch, no_contraction)]
fn compress(x: &[u16], w: &[u16], out: &mut [f32], bad: &mut [u32], #[comptime] width: usize) {
    wide::tile(x, w, out, bad, CUBE_POS, width, COMPRESSED, false, false);
}

// Gᵀ X has only 2 x width / 32 planes. Each slice of rows gets its own cubes
// and partial product, which ff_wide_sum adds in row order.
#[cube(launch, no_contraction)]
fn compress_dw(g: &[u16], x: &[u16], parts: &mut [f32], bad: &mut [u32], #[comptime] width: usize) {
    let planes = comptime!(width / 16);
    let cells = comptime!(COMPRESSED * width);
    let slice = CUBE_POS / planes;
    let first = slice * SLICE;
    let end = (first + SLICE).min(g.len() / COMPRESSED);
    wide::tile(
        &g[first * COMPRESSED..end * COMPRESSED],
        &x[first * width..end * width],
        &mut parts[slice * cells..(slice + 1) * cells],
        bad,
        CUBE_POS % planes,
        width,
        COMPRESSED,
        false,
        true,
    );
}

// The BF16 sum of Q's dX and G W.
#[cube(launch, no_contraction)]
fn compress_dx(
    g: &[u16],
    w: &[u16],
    dq: &[u16],
    out: &mut [u16],
    bad: &mut [u32],
    flags: &mut [u32],
    #[comptime] width: usize,
) {
    wide::staged(
        g,
        w,
        bad,
        CUBE_POS,
        ComptimeOption::new_None(),
        ComptimeOption::new_Some((out, flags)),
        ComptimeOption::new_Some(dq),
        ComptimeOption::new_None(),
        comptime!((width, COMPRESSED, true, false, 128, 2, 1, false)),
    );
}

// One cube per board. Recompute the non-affine LayerNorm from its FP32
// input on the reverse pass; the centering and scale terms both matter.
#[cube(launch, no_contraction)]
fn normalize(
    z: &[f32],
    gradient: &[f32],
    out: &mut [u16],
    bad: &mut [u32],
    #[comptime] reverse: bool,
) {
    let x = z[ABSOLUTE_POS];
    let centered = x - cube_sum(x, HIDDEN) / 256.0;
    let variance = cube_sum(centered * centered, HIDDEN) / 256.0;
    let inverse = 1.0 / (variance + 1e-6).sqrt();
    let y = centered * inverse;
    let t = y.clamp(-TAIL, TAIL);
    let e = curve(t);
    let value = if comptime!(reverse) {
        let g = gelu_backward(y, gradient[ABSOLUTE_POS], e, slope(t));
        let mean = cube_sum(g, HIDDEN) / 256.0;
        let scale = cube_sum(g * y, HIDDEN) / 256.0;
        (g - mean - scale * y) * inverse
    } else {
        gelu(y, e)
    };
    let (bits, failed) = rounded(value, invalid(variance));
    out[ABSOLUTE_POS] = bits;
    report(failed, bad, HIDDEN);
}

fn activation(
    d: &mut Dispatch,
    z: &TensorHandle,
    gradient: Option<&TensorHandle>,
) -> io::Result<TensorHandle> {
    let n = z.shape()[0];
    let boards = n / HIDDEN;
    let out = d.empty::<u16>(n)?;
    let bad = d.bad(boards)?;
    normalize::launch(
        &d.client,
        grid(boards)?,
        CubeDim::new_1d(threads(HIDDEN)),
        arg(z),
        arg(gradient.unwrap_or(z)),
        arg(&out),
        arg(&bad),
        gradient.is_some(),
    );
    return Ok(out);
}

// Gᵀ X of all rows.
fn compression_gradient(
    d: &mut Dispatch,
    g: &TensorHandle,
    x: &TensorHandle,
    dw: &TensorHandle,
    width: usize,
) -> io::Result<()> {
    let rows = g.shape()[0] / COMPRESSED;
    let cells = width.strict_mul(COMPRESSED);
    let slices = rows.div_ceil(SLICE);
    let parts = d.empty::<f32>(slices.strict_mul(cells))?;
    let planes = slices.strict_mul(width / 16);
    let bad = d.bad(planes)?;
    compress_dw::launch(
        &d.client,
        grid(planes)?,
        CubeDim::new_1d(32),
        arg(g),
        arg(x),
        arg(&parts),
        arg(&bad),
        width,
    );
    d.write(dw);
    let bad = d.bad(cells / UNITS)?;
    wide::ff_wide_sum::launch(
        &d.client,
        grid(cells / UNITS)?,
        CubeDim::new_1d(threads(UNITS)),
        arg(&parts),
        input::<f32>(dw, cells)?,
        arg(&bad),
    );
    return Ok(());
}

pub(crate) struct Gab {
    pub(crate) bias: TensorHandle,
    width: usize,
    // The normalized rows it read.
    pub(super) x: TensorHandle,
    compression: TensorHandle,
    reduce: Projection,
    expand: Projection,
    shared: Projection,
    flat: TensorHandle,
    z: TensorHandle,
    hidden: TensorHandle,
    heads: TensorHandle,
}

// One [64, 64] matrix per board and head. The model initializes the
// shared projection to zero so the first pass has only relative bias.
pub(crate) fn gab_forward(
    d: &mut Dispatch,
    cfg: V2Config,
    x: &TensorHandle,
    weights: &[TensorHandle; 3],
    shared: &TensorHandle,
) -> io::Result<Gab> {
    let [compression, reduce, expand] = weights;
    let width = cfg.width;
    let boards = x.shape()[0] / width / KEYS;
    input::<u16>(x, boards.strict_mul(KEYS).strict_mul(width))?;
    input::<u16>(compression, width.strict_mul(COMPRESSED))?;
    let reduce = d.projection(reduce.clone(), FLAT, HIDDEN, None)?;
    let expand = d.projection(expand.clone(), HIDDEN, cfg.heads.strict_mul(HIDDEN), None)?;
    let shared = d.projection(shared.clone(), HIDDEN, CELLS, None)?;
    let compressed = d.empty::<f32>(boards.strict_mul(FLAT))?;
    let planes = boards.strict_mul(KEYS / 16);
    let bad = d.bad(planes)?;
    compress::launch(
        &d.client,
        grid(planes)?,
        CubeDim::new_1d(32),
        arg(x),
        arg(compression),
        arg(&compressed),
        arg(&bad),
        width,
    );
    let flat = d.cast(&compressed)?;
    let z = d.project(&flat, &reduce, boards)?;
    let hidden = activation(d, &z, None)?;
    let rows = boards.strict_mul(cfg.heads);
    let heads = d.empty::<u16>(rows.strict_mul(HIDDEN))?;
    d.wide(
        &expand,
        &hidden,
        &expand.weight,
        Wide::Cast(&heads),
        false,
        false,
    )?;
    let bias = d.empty::<u16>(rows.strict_mul(CELLS))?;
    d.wide(
        &shared,
        &heads,
        &shared.weight,
        Wide::Cast(&bias),
        false,
        false,
    )?;
    return Ok(Gab {
        bias,
        width,
        x: x.clone(),
        compression: compression.clone(),
        reduce,
        expand,
        shared,
        flat,
        z,
        hidden,
        heads,
    });
}

// Return dX plus Q's gradient `dq` on the same rows. Each block writes its
// own FP32 gradients exactly once; sum the shared projection in reverse block
// order into a fresh destination.
pub(crate) fn gab_backward(
    d: &mut Dispatch,
    saved: Gab,
    d_bias: &TensorHandle,
    gradients: &[TensorHandle; 3],
    d_shared: &TensorHandle,
    previous: Option<&TensorHandle>,
    dq: &TensorHandle,
) -> io::Result<TensorHandle> {
    let [compression, reduce, expand] = gradients;
    let width = saved.width;
    let local = if previous.is_some() {
        d.empty::<f32>(CELLS.strict_mul(HIDDEN))?
    } else {
        d_shared.clone()
    };
    let dh = d.empty::<u16>(saved.heads.shape()[0])?;
    d.wide_backward(&saved.heads, &saved.shared, d_bias, &local, &dh)?;
    if let Some(previous) = previous {
        d.write(d_shared);
        d.add(previous, &local, d_shared)?;
    }
    let da = d.project_backward(&saved.hidden, &saved.expand, &dh, expand, 0, 0)?;
    let dz = activation(d, &saved.z, Some(&da))?;
    let df = d.empty::<u16>(saved.flat.shape()[0])?;
    d.wide_backward(&saved.flat, &saved.reduce, &dz, reduce, &df)?;
    compression_gradient(d, &df, &saved.x, compression, width)?;
    let rows = df.shape()[0] / COMPRESSED;
    let n = rows.strict_mul(width);
    let dx = d.empty::<u16>(n)?;
    let planes = rows.div_ceil(16).strict_mul(width / 32);
    let bad = d.bad(planes)?;
    let flags = d.bad(planes)?;
    compress_dx::launch(
        &d.client,
        grid(rows.div_ceil(128).strict_mul(width / 128))?,
        CubeDim::new_1d(threads(UNITS)),
        arg(&df),
        arg(&saved.compression),
        input::<u16>(dq, n)?,
        arg(&dx),
        arg(&bad),
        arg(&flags),
        width,
    );
    return Ok(dx);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{self, BUFFER};

    #[test]
    fn lowers_bias_kernels() {
        use BufferIOAttr::{Dead, ReadOnly, WriteOnly};
        let (settings, device, target) = test_support::setup(32);
        let kernel = compress::Compress::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, 512,
        );
        let forward = define_kernel(&kernel).unwrap();
        let (settings, device, target) = test_support::setup(32);
        let kernel = compress_dw::CompressDw::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, 512,
        );
        let dw = define_kernel(&kernel).unwrap();
        for kernel in [forward, dw] {
            test_support::compile(kernel, &[ReadOnly, ReadOnly, WriteOnly, WriteOnly]);
        }
        let (settings, device, target) = test_support::setup(128);
        let kernel = compress_dx::CompressDx::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, 512,
        );
        test_support::compile(
            define_kernel(&kernel).unwrap(),
            &[
                ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly,
            ],
        );
        for reverse in [false, true] {
            let (settings, device, target) = test_support::setup(256);
            let kernel = normalize::Normalize::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, reverse,
            );
            let gradient = if reverse { ReadOnly } else { Dead };
            test_support::compile(
                define_kernel(&kernel).unwrap(),
                &[ReadOnly, gradient, WriteOnly, WriteOnly],
            );
        }
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;
    use crate::pilot::model::Size;
    use crate::test_support::{self, Trial};

    #[test]
    #[ignore = "requires an A100 GPU"]
    fn shared_bias_and_gradients() {
        test_support::on_cuda(|client| {
            // All these inputs are exactly representable in BF16.
            let narrow = |x: f32| u16::try_from(x.to_bits() >> 16).unwrap();
            let widen = |bits: u16| f32::from_bits(u32::from(bits) << 16);
            let cfg = V2Config {
                width: 128,
                heads: 2,
                ..V2Config::pilot_512()
            };
            let mut d = Dispatch::new(&client, Size::Xl).unwrap();
            let trial = Trial::new(client);
            // Two squares produce the first hidden input and the remaining
            // balanced +/-1 inputs. Both heads use hidden[0], scaled by 1 and 2.
            let mut compress = vec![0u16; COMPRESSED * 128];
            compress[0] = narrow(1.0);
            compress[129] = narrow(1.0);
            let mut reduce = vec![0u16; HIDDEN * FLAT];
            reduce[0] = narrow(1.0);
            for row in 1..HIDDEN {
                reduce[row * FLAT + 63 * COMPRESSED + 1] =
                    narrow(if row < 128 { 1.0 } else { -1.0 });
            }
            let mut expand = vec![0u16; 2 * HIDDEN * HIDDEN];
            expand[0] = narrow(1.0);
            expand[HIDDEN * HIDDEN] = narrow(2.0);
            let layer = [compress, reduce, expand].map(|w| d.upload(w).unwrap());
            let mut g = vec![0u16; 2 * CELLS];
            g[0] = narrow(1.0);
            g[CELLS] = narrow(1.0);
            let g = d.upload(g).unwrap();
            let forward = |d: &mut Dispatch, x0, w0| {
                let mut x = vec![0u16; KEYS * 128];
                x[0] = narrow(x0);
                x[63 * 128 + 1] = narrow(1.0);
                let x = d.upload(x).unwrap();
                let mut shared = vec![0u16; CELLS * HIDDEN];
                shared[0] = narrow(w0);
                let shared = d.upload(shared).unwrap();
                return gab_forward(d, cfg, &x, &layer, &shared).unwrap();
            };
            let mut previous = None;
            for w in [0.0, 1.0] {
                let saved = forward(&mut d, 1.0, w);
                let values = trial.read::<u16>(&saved.bias);
                // GELU(1/sqrt(1+1e-6)) rounds to 215/256 in BF16.
                let a = 215.0 / 256.0;
                assert_eq!(widen(values[0]), w * a);
                assert_eq!(widen(values[CELLS]), w * 2.0 * a);
                let grads = layer
                    .each_ref()
                    .map(|t| d.empty::<f32>(t.shape()[0]).unwrap());
                let shared = d.empty::<f32>(CELLS * HIDDEN).unwrap();
                let mut dq = vec![0u16; KEYS * 128];
                dq[1] = narrow(3.0);
                let dq = d.upload(dq).unwrap();
                let dx = gab_backward(&mut d, saved, &g, &grads, &shared, previous.as_ref(), &dq)
                    .unwrap();
                d.read_totals().unwrap();
                let first = |t| trial.read::<f32>(t)[0];
                assert_eq!(first(&shared), (1.0 + w) * 3.0 * a);
                assert_eq!(first(&grads[2]), w * a);
                let sum = trial.read::<u16>(&dx);
                let gradient = widen(sum[0]);
                assert_eq!(widen(sum[1]), 3.0);
                assert_eq!(first(&grads[0]), gradient);
                let reduction = trial.read::<f32>(&grads[1]);
                assert_eq!(reduction[0], gradient);
                // The second hidden unit has no direct gradient. Its two
                // LN corrections sum to -2 * 3 * GELU'(1) / 256 up to the
                // variance epsilon, rounding to -13/512 in BF16.
                assert_eq!(reduction[FLAT], -w * 13.0 / 512.0);
                if previous.is_none() {
                    assert_eq!(gradient, 0.0);
                } else {
                    let [minus, plus] = [0.875, 1.125].map(|x| {
                        let saved = forward(&mut d, x, w);
                        d.read_totals().unwrap();
                        let values = trial.read::<u16>(&saved.bias);
                        return widen(values[0]) + widen(values[CELLS]);
                    });
                    // Two BF16 reads in [0.5,1), scaled by 3 and divided by
                    // 1/4: <= 0.047. Allow 0.008 for BF16 dZ and 0.01 for
                    // central-difference curvature over 1 +/- 1/8.
                    let numerical = (plus - minus) / 0.25;
                    assert!(
                        (gradient - numerical).abs() <= 0.065,
                        "{gradient} vs {numerical}"
                    );
                }
                previous = Some(shared);
            }
        });
    }

    // 17 boards make one full and one short slice. Every sum of these small
    // integers is exact.
    #[test]
    #[ignore = "requires an A100 GPU"]
    fn sums_sliced_gradients() {
        test_support::on_cuda(|client| {
            const ROWS: usize = 17 * KEYS;
            const WIDTH: usize = 128;
            let value = |i: usize| f32::from(u8::try_from(i * i % 7).unwrap()) - 3.0;
            let narrow = |x: f32| u16::try_from(x.to_bits() >> 16).unwrap();
            let g = (0..ROWS * COMPRESSED).map(value).collect::<Vec<_>>();
            let x = (0..ROWS * WIDTH)
                .map(|i| value(i / WIDTH + i % WIDTH))
                .collect::<Vec<_>>();
            let mut d = Dispatch::new(&client, Size::Xl).unwrap();
            let trial = Trial::new(client);
            let [left, right] = [&g, &x].map(|v| v.iter().map(|&v| narrow(v)).collect());
            let left = d.upload(left).unwrap();
            let right = d.upload(right).unwrap();
            let dw = d.empty::<f32>(COMPRESSED * WIDTH).unwrap();
            compression_gradient(&mut d, &left, &right, &dw, WIDTH).unwrap();
            d.read_totals().unwrap();
            let expected = (0..COMPRESSED * WIDTH)
                .map(|cell| {
                    (0..ROWS)
                        .map(|r| g[r * COMPRESSED + cell / WIDTH] * x[r * WIDTH + cell % WIDTH])
                        .sum::<f32>()
                })
                .collect::<Vec<_>>();
            assert_eq!(trial.read::<f32>(&dw), expected);
        });
    }
}
