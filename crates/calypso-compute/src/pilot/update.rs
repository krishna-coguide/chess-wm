use super::dispatch::{Dispatch, arg, grid, input, threads};
use super::model::Size;
use super::{Gradient, Training};
use crate::expansion::{REDUCE, UNITS, invalid, narrow, widen};
use crate::rows::{cube_sum, report, store};
use crate::wide::staged;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use std::f64::consts::FRAC_1_SQRT_2;
use std::io::{self, ErrorKind};

const MUON_STEPS: usize = 5;

#[derive(Debug)]
pub(super) enum Group {
    Hidden(usize, usize),
    Policy,
    Other,
}

// Transfer each hidden rate by sqrt((out/in)/(Pilot out/in) * Pilot long/long).
// Cross Q halves its aspect ratio; cross O doubles it.
pub(super) fn rate(size: Size, group: &Group, scale: f64) -> f32 {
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
    visits: u32,
    visits_end: u32,
    visits_rate: f32,
) {
    let i = ABSOLUTE_POS;
    let mut failed = false;
    if i < gradient.len() {
        let g = clip(gradient[i], total[0]);
        let rate = select(i < usize::cast_from(policy), policy_rate, other_rate);
        let later = i >= usize::cast_from(visits) && i < usize::cast_from(visits_end);
        let rate = select(later, visits_rate, rate);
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
// owners recover X from the original gradient and updated momentum. X is
// BF16 for the tensor-core products, as in Muon's reference iteration.
#[cube(launch, no_contraction)]
fn muon_start(
    gradient: &[f32],
    total: &[f32],
    momentum: &mut [f32],
    x: &mut [u16],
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
        x[base + j] = narrow(value);
        j += REDUCE;
    }
    report(failed, bad, REDUCE);
}

// One 128x128 tile per cube, matrices in order. Forward: X Xᵀ (rows x rows).
// Turned: P X with P symmetric (rows x width). Every hidden shape tiles exactly.
#[cube(launch, no_contraction)]
fn muon_product(
    left: &[u16],
    right: &[u16],
    out: &mut [f32],
    bad: &mut [u32],
    #[comptime] rows: usize,
    #[comptime] width: usize,
    #[comptime] turn: bool,
) {
    let square = comptime!(rows * rows);
    let wide = comptime!(rows * width);
    let n = if comptime!(turn) { wide } else { square };
    let tiles = n / 16_384;
    let planes = n / 512;
    let matrix = CUBE_POS / tiles;
    let l = if comptime!(turn) { square } else { wide };
    staged(
        &left[matrix * l..matrix * l + l],
        &right[matrix * wide..matrix * wide + wide],
        &mut bad[matrix * planes..matrix * planes + planes],
        CUBE_POS % tiles,
        ComptimeOption::new_Some(&mut out[matrix * n..matrix * n + n]),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        comptime!((width, rows, turn, false, 128, 2, 1, false)),
    );
}

// Five steps of X <- 3.4445 X + (-4.775 A + 2.0315 A²) X with A = X Xᵀ.
#[cube(launch, no_contraction)]
fn muon_polynomial(a: &[f32], square: &[f32], out: &mut [u16], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    store(-4.775f32 * a[i] + 2.0315 * square[i], false, out, bad);
}

#[cube(launch, no_contraction)]
fn muon_step(x: &[u16], product: &[f32], out: &mut [u16], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    store(3.4445f32 * widen(x[i]) + product[i], false, out, bad);
}

#[cube(launch, no_contraction)]
fn muon_finish(
    x: &[u16],
    product: &[f32],
    weight: &mut [f32],
    bad: &mut [u32],
    eta: f32,
    decay: f32,
    #[comptime] rows: usize,
    #[comptime] width: usize,
    #[comptime] tall: bool,
) {
    let i = ABSOLUTE_POS;
    let n = rows * width;
    let value = 3.4445f32 * widen(x[i]) + product[i];
    let j = i / n * n + weight_index(i % n, n, width, tall);
    let rate = eta * 0.2 * f32::cast_from(width).sqrt();
    let next = (1.0 - eta * decay) * weight[j] - rate * value;
    weight[j] = next;
    report(invalid(value) || invalid(next), bad, UNITS);
}

// MuonH (Hyperball, arXiv 2606.16899) at the norm before the step: each
// matrix of `offsets` goes back to the squared norm `radius` that norm_sum
// read before it, summed in the same order, so an unchanged matrix keeps
// scale 1 exactly. Unit zero adds |scale - 1| to the matrix's drift slot.
#[cube(launch, no_contraction)]
fn muon_sphere(
    weight: &mut [f32],
    offsets: &[u32],
    radius: &[f32],
    drift: &mut [f32],
    bad: &mut [u32],
) {
    let start = usize::cast_from(offsets[2 * CUBE_POS]);
    let n = usize::cast_from(offsets[2 * CUBE_POS + 1]);
    let mut sum = 0.0f32;
    let mut i = ABSOLUTE_POS % REDUCE;
    while i < n {
        let x = weight[start + i];
        sum += x * x;
        i += REDUCE;
    }
    let s = (radius[CUBE_POS] / cube_sum(sum, REDUCE)).sqrt();
    let mut failed = invalid(s);
    let mut i = ABSOLUTE_POS % REDUCE;
    while i < n {
        let x = weight[start + i] * s;
        weight[start + i] = x;
        failed = failed || invalid(x);
        i += REDUCE;
    }
    if UNIT_POS == 0 {
        drift[CUBE_POS] += (s - 1.0).abs();
    }
    report(failed, bad, REDUCE);
}

// One exact FP32 product per weight.
#[cube(launch, no_contraction)]
fn rescale(weight: &mut [f32], s: f32) {
    weight[ABSOLUTE_POS] *= s;
}

impl Dispatch {
    // Scales whole master groups after an update, before the refresh. The
    // optimizer moments stay as they are.
    pub(super) fn scale_groups(
        &mut self,
        state: &Training,
        scales: &[(usize, f32)],
    ) -> io::Result<()> {
        for &(group, s) in scales {
            let [start, n] = [0, 1].map(|i| {
                let word = state.layout.offsets[group.strict_mul(2).strict_add(i)];
                usize::try_from(word).expect("model offsets fit in usize")
            });
            let w = self.view::<f32>(&state.master, start, n)?;
            self.write(&w);
            rescale::launch(
                &self.client,
                grid(n / UNITS)?,
                CubeDim::new_1d(threads(UNITS)),
                arg(&w),
                s,
            );
        }
        return Ok(());
    }

    // Batched BF16 products of equal-shape matrices with FP32 sums.
    fn muon_product(
        &mut self,
        left: &TensorHandle,
        right: &TensorHandle,
        n: usize,
        rows: usize,
        width: usize,
        turn: bool,
    ) -> io::Result<TensorHandle> {
        let out = self.empty::<f32>(n)?;
        let bad = self.bad(n / 512)?;
        muon_product::launch(
            &self.client,
            grid(n / (128 * 128))?,
            CubeDim::new_1d(threads(UNITS)),
            arg(left),
            arg(right),
            arg(&out),
            arg(&bad),
            rows,
            width,
            turn,
        );
        return Ok(out);
    }

    // The squared norm of each [start, length] pair of `spans`.
    pub(crate) fn squares(
        &mut self,
        values: &TensorHandle,
        spans: &TensorHandle,
    ) -> io::Result<TensorHandle> {
        let count = spans.shape()[0] / 2;
        let squares = self.empty::<f32>(count)?;
        let bad = self.bad(count)?;
        norm_sum::launch(
            &self.client,
            grid(count)?,
            CubeDim::new_1d(threads(REDUCE)),
            arg(values),
            arg(spans),
            arg(&squares),
            arg(&bad),
        );
        return Ok(squares);
    }

    // The group partials (logical order) and their ordered total.
    pub(crate) fn gradient_norm(
        &mut self,
        offsets: &TensorHandle,
        gradient: &TensorHandle,
    ) -> io::Result<(TensorHandle, TensorHandle)> {
        let partials = self.squares(gradient, offsets)?;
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
        return Ok((partials, total));
    }

    // One Muon step of `matrices` equal i x o matrices, stored one after
    // another in each of the three views.
    pub(crate) fn muon(
        &mut self,
        [g, m, w]: [&TensorHandle; 3],
        total: &TensorHandle,
        (i, o, matrices): (usize, usize, usize),
        eta: f32,
        decay: f32,
    ) -> io::Result<()> {
        // The staged products take whole tiles.
        if !i.is_multiple_of(128) || !o.is_multiple_of(128) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let units = CubeDim::new_1d(threads(UNITS));
        let (a, b) = (i.min(o), i.max(o));
        let len = matrices.strict_mul(a).strict_mul(b);
        let cells = matrices.strict_mul(a).strict_mul(a);
        self.write(m);
        let mut x = self.empty::<u16>(len)?;
        let bad = self.bad(matrices)?;
        muon_start::launch(
            &self.client,
            grid(matrices)?,
            CubeDim::new_1d(threads(REDUCE)),
            input::<f32>(g, len)?,
            arg(total),
            input::<f32>(m, len)?,
            arg(&x),
            arg(&bad),
            b,
            o > i,
        );
        for iteration in 1..=MUON_STEPS {
            let square = self.muon_product(&x, &x, cells, a, b, false)?;
            let bits = self.cast(&square)?;
            let squared = self.muon_product(&bits, &bits, cells, a, a, false)?;
            let polynomial = self.empty::<u16>(cells)?;
            let bad = self.bad(cells / UNITS)?;
            muon_polynomial::launch(
                &self.client,
                grid(cells / UNITS)?,
                units,
                arg(&square),
                arg(&squared),
                arg(&polynomial),
                arg(&bad),
            );
            let product = self.muon_product(&polynomial, &x, len, a, b, true)?;
            let bad = self.bad(len / UNITS)?;
            if iteration < MUON_STEPS {
                let next = self.empty::<u16>(len)?;
                muon_step::launch(
                    &self.client,
                    grid(len / UNITS)?,
                    units,
                    arg(&x),
                    arg(&product),
                    arg(&next),
                    arg(&bad),
                );
                x = next;
            } else {
                self.write(w);
                muon_finish::launch(
                    &self.client,
                    grid(len / UNITS)?,
                    units,
                    arg(&x),
                    arg(&product),
                    input::<f32>(w, len)?,
                    arg(&bad),
                    eta,
                    decay,
                    a,
                    b,
                    o > i,
                );
            }
        }
        return Ok(());
    }

    // Puts each matrix of `spans` back to its squared norm in `radius` and
    // adds |scale - 1| to its drift slot.
    pub(crate) fn sphere(
        &mut self,
        weights: &TensorHandle,
        spans: &TensorHandle,
        radius: &TensorHandle,
        drift: &TensorHandle,
    ) -> io::Result<()> {
        let count = radius.shape()[0];
        let bad = self.bad(count)?;
        self.write(weights);
        self.write(drift);
        muon_sphere::launch(
            &self.client,
            grid(count)?,
            CubeDim::new_1d(threads(REDUCE)),
            arg(weights),
            input::<u32>(spans, count.strict_mul(2))?,
            arg(radius),
            input::<f32>(drift, count)?,
            arg(&bad),
        );
        return Ok(());
    }

    // One AdamW step without decay. The first `policy` values take the first
    // rate, those from visits[0] to visits[1] the third, all others the second.
    pub(crate) fn adam(
        &mut self,
        [g, m, v, w]: [&TensorHandle; 4],
        total: &TensorHandle,
        step: u32,
        policy: usize,
        visits: [usize; 2],
        [first, other, later]: [f32; 3],
    ) -> io::Result<()> {
        let n = w.shape()[0];
        let cubes = n.div_ceil(UNITS);
        self.write(w);
        self.write(m);
        self.write(v);
        let bad = self.bad(cubes)?;
        let word = |x: usize| u32::try_from(x).map_err(io::Error::other);
        adamw::launch(
            &self.client,
            grid(cubes)?,
            CubeDim::new_1d(threads(UNITS)),
            input::<f32>(g, n)?,
            arg(total),
            arg(w),
            input::<f32>(m, n)?,
            input::<f32>(v, n)?,
            arg(&bad),
            i32::try_from(step).map_err(io::Error::other)?,
            word(policy)?,
            first,
            other,
            word(visits[0])?,
            word(visits[1])?,
            later,
        );
        return Ok(());
    }

    // Mutations are disposable until the caller checks read_totals after refresh.
    // With `sphere`, a drift slot per hidden matrix, MuonH keeps every hidden
    // matrix at its norm before the step. XL's visit vector rows after the
    // first take `lg` times the other Adam rate; Adam is scale-invariant, so
    // only the rate can hold them.
    pub(super) fn update(
        &mut self,
        state: &mut Training,
        accumulated: Gradient,
        step: u32,
        scale: f64,
        sphere: Option<&TensorHandle>,
        lg: f32,
    ) -> io::Result<()> {
        let layout = &state.layout;
        let weights = &state.master;
        let first = &state.first;
        let second = &state.second;
        let gradient = &accumulated.values;
        let total = &accumulated.total;
        if step == 0 || weights.shape()[0] != layout.values || first.shape()[0] != layout.values {
            return Err(ErrorKind::InvalidInput.into());
        }
        let sphere = match sphere {
            Some(drift) => {
                let spans = layout.hidden.iter().flat_map(|&(i, o, matrices, start)| {
                    let n = i.strict_mul(o);
                    (0..matrices).flat_map(move |m| [start.strict_add(m.strict_mul(n)), n])
                });
                let spans = spans.map(|x| u32::try_from(x).expect("model offsets fit in u32"));
                let spans = self.upload(spans.collect::<Vec<_>>())?;
                let radius = self.squares(weights, &spans)?;
                Some((drift, spans, radius))
            }
            None => None,
        };
        // On the sphere decay is a first-order no-op (HyperP, arXiv 2603.28743).
        let decay = match (self.size, &sphere) {
            (Size::Xl, None) => 0.01,
            _ => 0.0,
        };
        for &(i, o, matrices, start) in &layout.hidden {
            let eta = rate(self.size, &Group::Hidden(i, o), scale);
            let len = matrices.strict_mul(i).strict_mul(o);
            let g = self.view::<f32>(gradient, start, len)?;
            let m = self.view::<f32>(first, start, len)?;
            let w = self.view::<f32>(weights, start, len)?;
            self.muon([&g, &m, &w], total, (i, o, matrices), eta, decay)?;
        }
        if let Some((drift, spans, radius)) = sphere {
            self.sphere(weights, &spans, &radius, drift)?;
        }

        let n = layout.values.strict_sub(layout.adam);
        let g = self.view::<f32>(gradient, layout.adam, n)?;
        let m = self.view::<f32>(first, layout.adam, n)?;
        let w = self.view::<f32>(weights, layout.adam, n)?;
        // The policy matrix comes first in the Adam tail, next to the hidden matrices.
        let (d, ..) = self.size.shape();
        let policy = d.strict_mul(crate::policy::WIDTH);
        // The visit vectors are XL's last group (model.rs::groups).
        let visits = match (self.size, layout.offsets.as_slice()) {
            (Size::Xl, [.., start, n]) => {
                let [start, n] =
                    [*start, *n].map(|x| usize::try_from(x).expect("model offsets fit in usize"));
                let start = start.strict_sub(layout.adam);
                [start.strict_add(d), start.strict_add(n)]
            }
            _ => [0, 0],
        };
        let other = rate(self.size, &Group::Other, scale);
        let rates = [rate(self.size, &Group::Policy, scale), other, other * lg];
        self.adam([&g, &m, second, &w], total, step, policy, visits, rates)?;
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

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = muon_polynomial::MuonPolynomial::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );
        let (settings, device, target) = setup(threads(UNITS));
        let kernel =
            muon_step::MuonStep::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );
        let (settings, device, target) = setup(threads(REDUCE));
        let kernel = muon_sphere::MuonSphere::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadWrite, ReadOnly, ReadOnly, ReadWrite, WriteOnly],
        );
        let (settings, device, target) = setup(threads(UNITS));
        let kernel = rescale::Rescale::new(settings, device, target, BUFFER, ());
        compile(define_kernel(&kernel).unwrap(), &[ReadWrite]);

        // Short and long axes of every Pilot and XL hidden shape.
        for (rows, width) in [
            (128, 128),
            (128, 256),
            (256, 256),
            (256, 512),
            (256, 1024),
            (1024, 1024),
            (1024, 2048),
        ] {
            for tall in [false, rows < width] {
                println!("muon_start and muon_finish rows={rows} width={width} tall={tall}");
                let (settings, device, target) = setup(threads(REDUCE));
                let kernel = muon_start::MuonStart::new(
                    settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, width, tall,
                );
                compile(
                    define_kernel(&kernel).unwrap(),
                    &[ReadOnly, ReadOnly, ReadWrite, WriteOnly, WriteOnly],
                );
                let (settings, device, target) = setup(threads(UNITS));
                let kernel = muon_finish::MuonFinish::new(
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
                    tall,
                );
                compile(
                    define_kernel(&kernel).unwrap(),
                    &[ReadOnly, ReadOnly, ReadWrite, WriteOnly],
                );
            }
            for (depth, turn) in [(width, false), (rows, false), (width, true)] {
                println!("muon_product rows={rows} width={depth} turn={turn}");
                let (settings, device, target) = setup(threads(UNITS));
                let kernel = muon_product::MuonProduct::new(
                    settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, rows, depth, turn,
                );
                compile(
                    define_kernel(&kernel).unwrap(),
                    &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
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
}
