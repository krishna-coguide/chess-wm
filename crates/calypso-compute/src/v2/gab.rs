//! Board-conditioned attention bias. Layer weights and the single shared
//! projection are BF16 [output, input]. As for the body, matmuls accumulate
//! in FP32; the reverse pass treats BF16 rounding as the identity.

use super::V2Config;
use crate::KEYS;
use crate::expansion::{invalid, rounded};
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

// A 32-column result is one plane wide, below the staged product's tile.
#[cube(launch, no_contraction)]
fn compress(
    left: &[u16],
    right: &[u16],
    out: &mut [f32],
    bad: &mut [u32],
    #[comptime] width: usize,
    #[comptime] dx: bool,
    #[comptime] dw: bool,
) {
    wide::tile(left, right, out, bad, CUBE_POS, width, COMPRESSED, dx, dw);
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

fn compressed_product(
    d: &mut Dispatch,
    left: &TensorHandle,
    right: &TensorHandle,
    out: &TensorHandle,
    width: usize,
    dx: bool,
    dw: bool,
) -> io::Result<()> {
    let planes = out.shape()[0] / (16 * 32);
    let bad = d.bad(planes)?;
    compress::launch(
        &d.client,
        grid(planes)?,
        CubeDim::new_1d(32),
        arg(left),
        arg(right),
        arg(out),
        arg(&bad),
        width,
        dx,
        dw,
    );
    return Ok(());
}

pub(crate) struct Gab {
    pub(crate) bias: TensorHandle,
    width: usize,
    x: TensorHandle,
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
    compressed_product(d, x, compression, &compressed, width, false, false)?;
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

// Return FP32 dX. Each block writes its own FP32 gradients exactly once;
// sum the shared projection in reverse block order into a fresh destination.
pub(crate) fn gab_backward(
    d: &mut Dispatch,
    saved: Gab,
    d_bias: &TensorHandle,
    gradients: &[TensorHandle; 3],
    d_shared: &TensorHandle,
    previous: Option<&TensorHandle>,
) -> io::Result<TensorHandle> {
    let [compression, reduce, expand] = gradients;
    let width = saved.width;
    let g = d.cast(d_bias)?;
    let local = if previous.is_some() {
        d.empty::<f32>(CELLS.strict_mul(HIDDEN))?
    } else {
        d_shared.clone()
    };
    let dh = d.project_backward(&saved.heads, &saved.shared, &g, &local, 0, 0)?;
    if let Some(previous) = previous {
        d.write(d_shared);
        d.add(previous, &local, d_shared)?;
    }
    let dh = d.cast(&dh)?;
    let da = d.project_backward(&saved.hidden, &saved.expand, &dh, expand, 0, 0)?;
    let dz = activation(d, &saved.z, Some(&da))?;
    let df = d.project_backward(&saved.flat, &saved.reduce, &dz, reduce, 0, 0)?;
    let df = d.cast(&df)?;
    input::<f32>(compression, width.strict_mul(COMPRESSED))?;
    d.write(compression);
    compressed_product(d, &df, &saved.x, compression, width, false, true)?;
    let dx = d.empty::<f32>(saved.x.shape()[0])?;
    compressed_product(d, &df, &saved.compression, &dx, width, true, false)?;
    return Ok(dx);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{self, BUFFER};

    #[test]
    fn lowers_bias_kernels() {
        use BufferIOAttr::{Dead, ReadOnly, WriteOnly};
        for (dx, dw) in [(false, false), (true, false), (false, true)] {
            let (settings, device, target) = test_support::setup(32);
            let kernel = compress::Compress::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, 512, dx, dw,
            );
            test_support::compile(
                define_kernel(&kernel).unwrap(),
                &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
            );
        }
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
            let mut g = vec![0.0f32; 2 * CELLS];
            g[0] = 1.0;
            g[CELLS] = 1.0;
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
                let dx =
                    gab_backward(&mut d, saved, &g, &grads, &shared, previous.as_ref()).unwrap();
                d.read_totals().unwrap();
                let first = |t| trial.read::<f32>(t)[0];
                assert_eq!(first(&shared), (1.0 + w) * 3.0 * a);
                assert_eq!(first(&grads[2]), w * a);
                let gradient = first(&dx);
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
}
