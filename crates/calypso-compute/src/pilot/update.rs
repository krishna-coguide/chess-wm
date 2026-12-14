use super::dispatch::{Dispatch, arg, grid, input, threads};
use super::model::{Layout, Size};
use super::{Gradient, Training};
use crate::expansion::{REDUCE, UNITS, invalid};
use crate::rows::{cube_sum, report};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use std::f64::consts::FRAC_1_SQRT_2;
use std::io::{self, ErrorKind};

const MUON_STEPS: usize = 5;

#[derive(Debug)]
enum Group {
    Hidden(usize, usize),
    Policy,
    Other,
}

// Transfer each hidden rate by sqrt((out/in)/(Pilot out/in) * Pilot long/long).
// Cross Q halves its aspect ratio; cross O doubles it.
fn rate(size: Size, group: &Group, scale: f64) -> f32 {
    let (d, h, ..) = size.shape();
    let peak = match (size, group) {
        (Size::Pilot, Group::Hidden(..)) => 0.01,
        (Size::Xl, Group::Hidden(i, o)) if (*i, *o) == (d, h) => 0.005 * FRAC_1_SQRT_2,
        (Size::Xl, Group::Hidden(i, o)) if *i.min(o) == d => 0.005,
        (Size::Xl, Group::Hidden(..)) => 0.01 * FRAC_1_SQRT_2,
        (Size::Xl, Group::Policy) => 0.000_25,
        (Size::Pilot, Group::Policy) | (_, Group::Other) => 0.001,
    };
    return (peak * scale) as f32;
}

// Logical group order, even though physical storage batches equal shapes.
#[cube(launch, no_contraction)]
fn norm_sum(gradient: &[f32], offsets: &[u32], partials: &mut [f32], bad: &mut [u32]) {
    let start = usize::cast_from(offsets[2 * CUBE_POS]);
    let n = usize::cast_from(offsets[2 * CUBE_POS + 1]);
    let mut sum = 0.0f32;
    let mut i = ABSOLUTE_POS % REDUCE;
    while i < n {
        let x = gradient[start + i];
        sum += x * x;
        i += REDUCE;
    }
    let total = cube_sum(sum, REDUCE);
    if UNIT_POS == 0 {
        partials[CUBE_POS] = total;
        bad[CUBE_POS] = select(invalid(total), 1u32, 0u32);
    }
}

#[cube(launch, no_contraction)]
fn norm_total(partials: &[f32], total: &mut [f32], bad: &mut [u32]) {
    let sum = partials.iter().sum::<f32>();
    total[0] = sum;
    bad[0] = select(invalid(sum), 1u32, 0u32);
}

#[cube]
fn clip(g: f32, total: f32) -> f32 {
    return g / total.sqrt().max(1.0);
}

#[cube]
fn adam(
    i: usize,
    g: f32,
    weight: &mut [f32],
    first: &mut [f32],
    second: &mut [f32],
    step: i32,
    rate: f32,
) -> bool {
    let beta1 = 0.9f32.runtime();
    let beta2 = 0.95f32.runtime();
    let m = beta1 * first[i] + 0.1 * g;
    let v = beta2 * second[i] + 0.05 * (g * g);
    first[i] = m;
    second[i] = v;
    let mean = m / (1.0 - beta1.powi(step));
    let variance = v / (1.0 - beta2.powi(step));
    let next = weight[i] - rate * mean / (variance.sqrt() + 1.0e-8);
    weight[i] = next;
    // An infinite corrected second moment can hide behind a finite weight.
    return invalid(variance) || invalid(next);
}

#[cube(launch, no_contraction)]
fn adamw(
    gradient: &[f32],
    total: &[f32],
    weight: &mut [f32],
    first: &mut [f32],
    second: &mut [f32],
    bad: &mut [u32],
    step: i32,
    policy: u32,
    policy_rate: f32,
    other_rate: f32,
) {
    let i = ABSOLUTE_POS;
    let mut failed = false;
    if i < gradient.len() {
        let g = clip(gradient[i], total[0]);
        let rate = select(i < usize::cast_from(policy), policy_rate, other_rate);
        failed = adam(i, g, weight, first, second, step, rate);
    }
    report(failed, bad, UNITS);
}

// X has the long axis last. Persistent weights and momentum stay in W order.
#[cube]
fn weight_index(j: usize, length: usize, width: usize, #[comptime] tall: bool) -> usize {
    let index = if comptime!(tall) {
        j % width * (length / width) + j / width
    } else {
        j
    };
    return index;
}

#[cube]
fn lookahead(g: f32, m: f32) -> f32 {
    return 0.05 * g + 0.95 * m;
}

#[cube]
fn advance(i: usize, g: f32, momentum: &mut [f32]) -> f32 {
    let m = 0.95 * momentum[i] + 0.05 * g;
    momentum[i] = m;
    return lookahead(g, m);
}

// One cube per matrix. Sum in oriented order. After the reduction the same
// owners recover X from the original gradient and updated momentum.
#[cube(launch, no_contraction)]
fn muon_start(
    gradient: &[f32],
    total: &[f32],
    momentum: &mut [f32],
    x: &mut [f32],
    bad: &mut [u32],
    #[comptime] width: usize,
    #[comptime] tall: bool,
) {
    let n = x.len() / bad.len();
    let base = CUBE_POS * n;
    let unit = ABSOLUTE_POS % REDUCE;
    let mut sum = 0.0f32;
    let mut j = unit;
    while j < n {
        let i = base + weight_index(j, n, width, tall);
        let value = advance(i, clip(gradient[i], total[0]), momentum);
        sum += value * value;
        j += REDUCE;
    }
    let norm = cube_sum(sum, REDUCE);
    let mut failed = invalid(norm);
    let divisor = norm.sqrt().max(1.0e-7);
    let mut j = unit;
    while j < n {
        let i = base + weight_index(j, n, width, tall);
        let value = lookahead(clip(gradient[i], total[0]), momentum[i]) / divisor;
        failed = failed || invalid(value);
        x[base + j] = value;
        j += REDUCE;
    }
    report(failed, bad, REDUCE);
}

// A = XXᵀ is symmetric, so the second pass can also dot rows for A².
#[cube]
fn square_cell(x: &[f32], i: usize, width: usize, #[comptime] polynomial: bool) -> f32 {
    let rows = x.len() / width;
    let mut sum = 0.0f32;
    for k in 0..width {
        sum += x[i / rows * width + k] * x[i % rows * width + k];
    }
    let value = if comptime!(polynomial) {
        -4.775f32 * x[i] + 2.0315 * sum
    } else {
        sum
    };
    return value;
}

#[cube(launch, no_contraction)]
fn muon_square(
    x: &[f32],
    out: &mut [f32],
    bad: &mut [u32],
    #[comptime] rows: usize,
    #[comptime] width: usize,
    #[comptime] polynomial: bool,
) {
    let matrix = usize::cast_from(CUBE_POS_Z);
    let i = usize::cast_from(ABSOLUTE_POS_X);
    let mut failed = false;
    if i < rows * rows {
        let n = rows * width;
        let start = matrix * n;
        let value = square_cell(&x[start..start + n], i, width, polynomial);
        out[matrix * (rows * rows) + i] = value;
        failed = invalid(value);
    }
    report(failed, bad, UNITS);
}

#[cube]
fn next_cell(x: &[f32], polynomial: &[f32], i: usize, width: usize) -> f32 {
    let rows = x.len() / width;
    let mut sum = 0.0f32;
    for k in 0..rows {
        sum += polynomial[i / width * rows + k] * x[k * width + i % width];
    }
    return 3.4445 * x[i] + sum;
}

#[cube(launch, no_contraction)]
fn muon_next(
    x: &[f32],
    polynomial: &[f32],
    out: &mut [f32],
    bad: &mut [u32],
    eta: f32,
    decay: f32,
    #[comptime] rows: usize,
    #[comptime] width: usize,
    #[comptime] finish: bool,
    #[comptime] tall: bool,
) {
    let matrix = usize::cast_from(CUBE_POS_Z);
    let i = usize::cast_from(ABSOLUTE_POS_X);
    let n = rows * width;
    let mut failed = false;
    if i < n {
        let start = matrix * n;
        let square = rows * rows;
        let p = matrix * square;
        let value = next_cell(&x[start..start + n], &polynomial[p..p + square], i, width);
        let j = start + weight_index(i, n, width, tall);
        let next = if comptime!(finish) {
            let rate = eta * 0.2 * f32::cast_from(width).sqrt();
            (1.0 - eta * decay) * out[j] - rate * value
        } else {
            value
        };
        out[j] = next;
        failed = invalid(value) || invalid(next);
    }
    report(failed, bad, UNITS);
}

impl Dispatch {
    pub(super) fn gradient_norm(
        &mut self,
        layout: &Layout,
        offsets: &TensorHandle,
        gradient: &TensorHandle,
    ) -> io::Result<TensorHandle> {
        let groups = layout.offsets.len() / 2;
        let partials = self.empty::<f32>(groups)?;
        let bad = self.bad(groups)?;
        norm_sum::launch(
            &self.client,
            grid(groups)?,
            CubeDim::new_1d(threads(REDUCE)),
            input::<f32>(gradient, layout.values)?,
            input::<u32>(offsets, layout.offsets.len())?,
            arg(&partials),
            arg(&bad),
        );
        let total = self.empty::<f32>(1)?;
        let bad = self.bad(1)?;
        norm_total::launch(
            &self.client,
            grid(1)?,
            CubeDim::new_1d(1),
            arg(&partials),
            arg(&total),
            arg(&bad),
        );
        return Ok(total);
    }

    // Mutations are disposable until the caller checks read_totals after refresh.
    pub(super) fn update(
        &mut self,
        state: &mut Training,
        accumulated: Gradient,
        step: u32,
        scale: f64,
    ) -> io::Result<()> {
        let layout = &state.layout;
        let weights = &state.master;
        let first = &state.first;
        let second = &state.second;
        let gradient = &accumulated.values;
        let total = accumulated.total;
        if step == 0 || weights.shape()[0] != layout.values || first.shape()[0] != layout.values {
            return Err(ErrorKind::InvalidInput.into());
        }
        let step = i32::try_from(step).map_err(io::Error::other)?;
        let reduce = CubeDim::new_1d(threads(REDUCE));
        let units = CubeDim::new_1d(threads(UNITS));
        let decay = match self.size {
            Size::Pilot => 0.0,
            Size::Xl => 0.01,
        };
        for &(i, o, matrices, start) in &layout.hidden {
            let eta = rate(self.size, &Group::Hidden(i, o), scale);
            let (a, b) = (i.min(o), i.max(o));
            let n = a.strict_mul(b);
            let len = matrices.strict_mul(n);
            let square = a.strict_mul(a);
            let cells = matrices.strict_mul(square);
            let cubes = n.div_ceil(UNITS);
            let tiles = square.div_ceil(UNITS);
            let z = u32::try_from(matrices).map_err(io::Error::other)?;
            if z == 0 || z > self.client.properties().hardware.max_cube_count.2 {
                return Err(ErrorKind::Unsupported.into());
            }
            // The grid fits the slab's scalar bound: every hidden width
            // divides into full cubes.
            let batch =
                |x| CubeCount::Static(u32::try_from(x).expect("Pilot grid fits in u32"), 1, z);
            let g = self.view::<f32>(gradient, start, len)?;
            let m = self.view::<f32>(first, start, len)?;
            let w = self.view::<f32>(weights, start, len)?;
            self.write(&m);
            let mut x = self.empty::<f32>(len)?;
            let bad = self.bad(matrices)?;
            muon_start::launch(
                &self.client,
                batch(1),
                reduce,
                arg(&g),
                arg(&total),
                arg(&m),
                arg(&x),
                arg(&bad),
                b,
                o > i,
            );
            // Every product needs complete rows of its predecessor. Even two
            // 128x128 FP32 arrays exceed 100 KiB shared memory.
            for iteration in 1..=MUON_STEPS {
                let mut product = arg(&x);
                for (width, polynomial) in [(b, false), (a, true)] {
                    let out = self.empty::<f32>(cells)?;
                    let bad = self.bad(matrices.strict_mul(tiles))?;
                    muon_square::launch(
                        &self.client,
                        batch(tiles),
                        units,
                        product,
                        arg(&out),
                        arg(&bad),
                        a,
                        width,
                        polynomial,
                    );
                    product = arg(&out);
                }
                let source = arg(&x);
                let finish = iteration == MUON_STEPS;
                let out = if finish {
                    self.write(&w);
                    arg(&w)
                } else {
                    x = self.empty::<f32>(len)?;
                    arg(&x)
                };
                let bad = self.bad(matrices.strict_mul(cubes))?;
                muon_next::launch(
                    &self.client,
                    batch(cubes),
                    units,
                    source,
                    product,
                    out,
                    arg(&bad),
                    eta,
                    decay,
                    a,
                    b,
                    finish,
                    finish && o > i,
                );
            }
            self.sync_writes()?;
        }

        let n = layout.values.strict_sub(layout.adam);
        let cubes = n.div_ceil(UNITS);
        let w = self.view::<f32>(weights, layout.adam, n)?;
        let g = self.view::<f32>(gradient, layout.adam, n)?;
        let m = self.view::<f32>(first, layout.adam, n)?;
        self.write(&w);
        self.write(&m);
        self.write(second);
        let bad = self.bad(cubes)?;
        // The policy matrix comes first in the Adam tail, next to the hidden matrices.
        let policy = self.size.shape().0.strict_mul(crate::policy::WIDTH);
        adamw::launch(
            &self.client,
            grid(cubes)?,
            units,
            arg(&g),
            arg(&total),
            arg(&w),
            arg(&m),
            input::<f32>(second, n)?,
            arg(&bad),
            step,
            u32::try_from(policy).expect("policy size fits in u32"),
            rate(self.size, &Group::Policy, scale),
            rate(self.size, &Group::Other, scale),
        );
        return self.sync_writes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_updates_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};

        let (settings, device, target) = setup(threads(REDUCE));
        let kernel =
            norm_sum::NormSum::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(1);
        let kernel = norm_total::NormTotal::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = adamw::Adamw::new(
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
            (),
            (),
            (),
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[
                ReadOnly, ReadOnly, ReadWrite, ReadWrite, ReadWrite, WriteOnly,
            ],
        );

        for (width, tall) in [
            (128, false),
            (256, false),
            (256, true),
            (512, false),
            (512, true),
            (1024, false),
            (1024, true),
            (2048, false),
            (2048, true),
        ] {
            println!("muon_start width={width} tall={tall}");
            let (settings, device, target) = setup(threads(REDUCE));
            let kernel = muon_start::MuonStart::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, width, tall,
            );
            compile(
                define_kernel(&kernel).unwrap(),
                &[ReadOnly, ReadOnly, ReadWrite, WriteOnly, WriteOnly],
            );
        }
        for rows in [128usize, 256, 1024] {
            let ff = rows.strict_mul(2);
            let mut squares = vec![(rows, false), (ff, false), (rows, true)];
            let mut steps = vec![
                (rows, false, false),
                (rows, true, false),
                (ff, false, false),
                (ff, true, false),
                (ff, true, true),
            ];
            // XL cross projections are four times as wide as their short axis.
            if rows == 256 {
                squares.push((1024, false));
                steps.extend([
                    (1024, false, false),
                    (1024, true, false),
                    (1024, true, true),
                ]);
            }
            for (width, polynomial) in squares {
                println!("muon_square rows={rows} width={width} polynomial={polynomial}");
                let (settings, device, target) = setup(threads(UNITS));
                let kernel = muon_square::MuonSquare::new(
                    settings, device, target, BUFFER, BUFFER, BUFFER, rows, width, polynomial,
                );
                compile(
                    define_kernel(&kernel).unwrap(),
                    &[ReadOnly, WriteOnly, WriteOnly],
                );
            }
            for (width, finish, tall) in steps {
                println!("muon_next rows={rows} width={width} finish={finish} tall={tall}");
                let out = if finish { ReadWrite } else { WriteOnly };
                let (settings, device, target) = setup(threads(UNITS));
                let kernel = muon_next::MuonNext::new(
                    settings,
                    device,
                    target,
                    BUFFER,
                    BUFFER,
                    BUFFER,
                    BUFFER,
                    (),
                    (),
                    rows,
                    width,
                    finish,
                    tall,
                );
                compile(
                    define_kernel(&kernel).unwrap(),
                    &[ReadOnly, ReadOnly, out, WriteOnly],
                );
            }
        }
    }

    #[test]
    fn rates() {
        use Group::{Hidden, Other, Policy};
        use Size::{Pilot, Xl};
        // XL multipliers from the aspect and long-axis ratios: sqrt(1/4),
        // sqrt(1/2) and sqrt(1/8). Also exercise a non-unit schedule scale.
        for (size, group, scale, expected) in [
            (Pilot, Hidden(256, 512), 1.0, 0.01f32),
            (Pilot, Hidden(256, 128), 1.0, 0.01),
            (Pilot, Policy, 1.0, 0.001),
            (Pilot, Other, 1.0, 0.001),
            (Xl, Hidden(1024, 1024), 1.0, 0.005),
            (Xl, Hidden(1024, 2048), 1.0, 0.005),
            (Xl, Hidden(2048, 1024), 1.0, 0.005),
            (Xl, Hidden(256, 256), 1.0, 0.007_071_067_6),
            (Xl, Hidden(256, 512), 1.0, 0.007_071_067_6),
            (Xl, Hidden(512, 256), 1.0, 0.007_071_067_6),
            (Xl, Hidden(256, 1024), 1.0, 0.007_071_067_6),
            (Xl, Hidden(1024, 256), 1.0, 0.003_535_533_8),
            (Xl, Policy, 0.5, 0.000_125),
            (Xl, Other, 0.5, 0.0005),
        ] {
            let width = size.shape().0;
            let actual = rate(size, &group, scale);
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "{width} {group:?} {scale}: {actual} vs {expected}"
            );
        }
    }

    #[test]
    fn clips_before_both_updates() {
        assert_eq!(clip(0.5, 0.25).to_bits(), 0.5f32.to_bits());
        let mut momentum = [0.0];
        let mut weight = [0.0];
        let mut first = [0.0];
        let mut second = [0.0];
        // One gradient (3,4), then zero. Step two subtracts
        // 0.001 * (0.072/0.19) / (sqrt(0.0304/0.0975) + 1e-8).
        for (step, total, g, m, v, w) in [
            (1, 25.0, 4.0, 0.08, 0.032, -0.001),
            (2, 0.0, 0.0, 0.072, 0.0304, -0.001_678_647_7),
        ] {
            let clipped = clip(g, total);
            let failed = adam(
                0,
                clipped,
                &mut weight,
                &mut first,
                &mut second,
                step,
                0.001,
            );
            assert!(!failed, "step {step}");
            // Four relative epsilons for clipping and two moment updates;
            // extra cancellation in bias correction, sqrt and subtraction.
            let tol = 4.0 * f32::EPSILON;
            assert!((first[0] - m).abs() <= tol * m, "step {step}");
            assert!((second[0] - v).abs() <= tol * v, "step {step}");
            assert!((weight[0] - w).abs() <= 4.0 * tol * w.abs(), "step {step}");
        }
        let x = advance(0, clip(3.0, 25.0), &mut momentum);
        assert!((momentum[0] - 0.03).abs() <= 4.0 * f32::EPSILON * 0.03);
        assert!((x - 0.0585).abs() <= 4.0 * f32::EPSILON * 0.0585);
        assert!(adam(
            0,
            0.0,
            &mut weight,
            &mut first,
            &mut [f32::MAX],
            1,
            0.001
        ));
    }

    #[test]
    fn iterates_on_the_short_axis() {
        // Transpose a 3x2 impulse and a unit column split between two rows.
        // Both have one singular value 1. Five scalar polynomial steps give
        // 0.69643641; local rounding <5e-6, slope magnitude <1.32 at the steps.
        for (a, b) in [(0.0, 1.0), (0.6, 0.8), (0.0, 0.0)] {
            let w = [0.0, 0.0, 0.0, 0.0, a, b];
            let mut x = [0, 1, 2, 3, 4, 5].map(|j| w[weight_index(j, 6, 3, true)]);
            for _ in 0..MUON_STEPS {
                let gram = [0, 1, 2, 3].map(|i| square_cell(&x, i, 3, false));
                let p = [0, 1, 2, 3].map(|i| square_cell(&gram, i, 2, true));
                x = [0, 1, 2, 3, 4, 5].map(|i| next_cell(&x, &p, i, 3));
            }
            for (actual, expected) in x.into_iter().zip([0.0, 0.0, a, 0.0, 0.0, b]) {
                assert!((actual - 0.696_436_4 * expected).abs() < 6.0e-5, "{a} {b}");
            }
        }
    }
}
