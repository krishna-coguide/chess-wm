use crate::expansion::{
    GROUP, REDUCE, TILE, UNITS, count, invalid, narrow, pack_group, rounded, screen, settle, widen,
};
use cubecl::prelude::*;
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};

// Bound only the transcendental arguments to avoid overflowing the squares.
// At 16 even 16 times the normal density is below half an FP32 subnormal.
pub(crate) const TAIL: f32 = 16.0;
const DENSITY: f32 = 0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2;

// `e` of the activation and `b` of its derivative for the bounded input `t`.
#[cube]
pub(crate) fn curve(t: f32) -> f32 {
    return Erf::erf(t * FRAC_1_SQRT_2);
}

#[cube]
pub(crate) fn slope(t: f32) -> f32 {
    return ((-0.5f32 * t) * t).exp();
}

#[cube]
fn probability(e: f32) -> f32 {
    let twice_p = 1.0 + e;
    return twice_p * 0.5;
}

#[cube]
pub(crate) fn gelu(z: f32, e: f32) -> f32 {
    return z * probability(e);
}

#[cube]
pub(crate) fn gelu_backward(z: f32, g: f32, e: f32, b: f32) -> f32 {
    return g * (probability(e) + z * (b * DENSITY));
}

// Every lane participates, even a masked tail. One total per cube.
#[cube]
pub(crate) fn report(failed: bool, bad: &mut [u32], #[comptime] units: usize) {
    let total = count(select(failed, 1u32, 0u32), units, units);
    if UNIT_POS == 0 {
        bad[CUBE_POS] = total;
    }
}

#[cube]
fn write_bf16(value: f32, rejected: bool, out: &mut [u16], i: usize) -> bool {
    let bits = narrow(value);
    let failed = rejected || invalid(value) || invalid(widen(bits));
    out[i] = select(failed, 0u16, bits);
    return failed;
}

#[cube]
pub(crate) fn store(value: f32, rejected: bool, out: &mut [u16], bad: &mut [u32]) {
    let failed = write_bf16(value, rejected, out, ABSOLUTE_POS);
    report(failed, bad, UNITS);
}

// ff_gelu and ff_gelu_backward are the references for the fused epilogues.
#[cfg(test)]
#[cube(launch, no_contraction)]
pub(crate) fn ff_gelu(z: &[f32], out: &mut [u16], bad: &mut [u32]) {
    let x = z[ABSOLUTE_POS];
    let t = x.clamp(-TAIL, TAIL);
    store(gelu(x, curve(t)), invalid(x), out, bad);
}

// Rebuild the forward BF16 activation from the same Z while reversing it.
#[cfg(test)]
#[cube(launch, no_contraction)]
pub(crate) fn ff_gelu_backward(
    z: &[f32],
    g: &[f32],
    activation: &mut [u16],
    out: &mut [u16],
    bad: &mut [u32],
) {
    let i = ABSOLUTE_POS;
    let x = z[i];
    let dy = g[i];
    let t = x.clamp(-TAIL, TAIL);
    let e = curve(t);
    let b = slope(t);
    let forward = write_bf16(gelu(x, e), invalid(x), activation, i);
    let reverse = write_bf16(
        gelu_backward(x, dy, e, b),
        invalid(x) || invalid(dy),
        out,
        i,
    );
    report(forward || reverse, bad, UNITS);
}

#[cube]
fn sum(values: &[f32]) -> f32 {
    return values.iter().sum::<f32>();
}

// Only unit zero reads the original slots. Broadcast after its ordered fold.
#[cube]
pub(crate) fn cube_sum(partial: f32, #[comptime] units: usize) -> f32 {
    let mut slots = Shared::<[f32]>::new_slice(units);
    slots[ABSOLUTE_POS % units] = partial;
    sync_cube();
    if UNIT_POS == 0 {
        let total = sum(slots.as_slice());
        slots[0] = total;
    }
    sync_cube();
    return slots[0];
}

#[cube]
fn inverse_rms(squares: f32, width: f32) -> f32 {
    return 1.0 / (squares / width + 1e-6).sqrt();
}

#[cube]
fn scaled(x: f32, a: f32, scale: f32) -> f32 {
    return (a * x) * scale;
}

#[cube]
fn feedback(x: f32, a: f32, g: f32, mean: f32) -> f32 {
    return a * (g - scaled(x, a, mean));
}

// One cube per real row. Products and sums propagate nonfinites, but
// the reciprocal of an overflowed sum of squares would look like zero.
#[cube(launch, no_contraction)]
pub(crate) fn ff_norm(x: &[u16], gain: &[f32], y: &mut [u16], inv: &mut [f32], bad: &mut [u32]) {
    let width = gain.len();
    let start = CUBE_POS * width;
    let unit = ABSOLUTE_POS % UNITS;
    let mut squares = 0.0f32;
    for step in 0..width / UNITS {
        let value = widen(x[start + step * UNITS + unit]);
        squares += value * value;
    }
    let total = cube_sum(squares, UNITS);
    let rejected = invalid(total);
    let a = inverse_rms(total, f32::cast_from(width));
    if UNIT_POS == 0 {
        inv[CUBE_POS] = a;
    }
    let mut failed = rejected || invalid(a);
    for step in 0..width / UNITS {
        let c = step * UNITS + unit;
        let i = start + c;
        let value = scaled(widen(x[i]), a, gain[c]);
        let overflow = write_bf16(value, rejected, y, i);
        failed = failed || overflow;
    }
    report(failed, bad, UNITS);
}

// The input gradients of one join, in FP32 or BF16.
type Wide<'a> = ComptimeOption<(&'a [f32], &'a [f32], &'a [f32])>;
type Narrow<'a> = ComptimeOption<(&'a [u16], &'a [u16], &'a [u16])>;

#[cube]
fn part(wide: Wide, narrow: Narrow, i: usize, #[comptime] k: usize) -> f32 {
    let mut value = 0.0f32;
    #[comptime]
    match wide {
        ComptimeOption::Some((first, second, third)) => {
            value = if comptime!(k == 0) {
                first[i]
            } else if comptime!(k == 1) {
                second[i]
            } else {
                third[i]
            };
        }
        ComptimeOption::None => {}
    }
    #[comptime]
    match narrow {
        ComptimeOption::Some((first, second, third)) => {
            let bits = if comptime!(k == 0) {
                first[i]
            } else if comptime!(k == 1) {
                second[i]
            } else {
                third[i]
            };
            value = widen(bits);
        }
        ComptimeOption::None => {}
    }
    return value;
}

// Up to three input gradients join as ((first + second) + third).
#[cube]
fn joined(wide: Wide, narrow: Narrow, i: usize, #[comptime] terms: usize) -> f32 {
    let pair = if comptime!(terms > 1) {
        add(part(wide, narrow, i, 0usize), part(wide, narrow, i, 1usize))
    } else {
        part(wide, narrow, i, 0usize)
    };
    let sum = if comptime!(terms > 2) {
        add(pair, part(wide, narrow, i, 2usize))
    } else {
        pair
    };
    return sum;
}

// A residual adds the direct path after the reverse; a cast also stores
// the BF16 copy of the result for the next product.
#[cube(launch, no_contraction)]
pub(crate) fn ff_norm_backward(
    x: &[u16],
    gain: &[f32],
    inv: &[f32],
    first: &[f32],
    second: &[f32],
    third: &[f32],
    direct: &[f32],
    dx: &mut [f32],
    g: &mut [u16],
    bad: &mut [u32],
    #[comptime] terms: usize,
    #[comptime] residual: bool,
    #[comptime] cast: bool,
) {
    let wide = ComptimeOption::new_Some((first, second, third));
    let shape = comptime!((terms, residual, cast));
    norm_backward(
        x,
        gain,
        inv,
        wide,
        ComptimeOption::new_None(),
        direct,
        dx,
        g,
        bad,
        shape,
    );
}

// As ff_norm_backward with BF16 input gradients.
#[cube(launch, no_contraction)]
pub(crate) fn ff_norm_backward_narrow(
    x: &[u16],
    gain: &[f32],
    inv: &[f32],
    first: &[u16],
    second: &[u16],
    third: &[u16],
    direct: &[f32],
    dx: &mut [f32],
    g: &mut [u16],
    bad: &mut [u32],
    #[comptime] terms: usize,
    #[comptime] residual: bool,
    #[comptime] cast: bool,
) {
    let narrow = ComptimeOption::new_Some((first, second, third));
    let shape = comptime!((terms, residual, cast));
    norm_backward(
        x,
        gain,
        inv,
        ComptimeOption::new_None(),
        narrow,
        direct,
        dx,
        g,
        bad,
        shape,
    );
}

#[cube]
fn norm_backward(
    x: &[u16],
    gain: &[f32],
    inv: &[f32],
    wide: Wide,
    narrow: Narrow,
    direct: &[f32],
    dx: &mut [f32],
    g: &mut [u16],
    bad: &mut [u32],
    #[comptime] shape: (usize, bool, bool),
) {
    let (terms, residual, cast) = comptime!(shape);
    let width = gain.len();
    let start = CUBE_POS * width;
    let a = inv[CUBE_POS];
    let unit = ABSOLUTE_POS % UNITS;
    let mut dot = 0.0f32;
    for step in 0..width / UNITS {
        let c = step * UNITS + unit;
        let i = start + c;
        let dy = joined(wide, narrow, i, terms);
        dot += scaled(widen(x[i]), a, dy * gain[c]);
    }
    let mean = cube_sum(dot, UNITS) / f32::cast_from(width);
    let mut failed = invalid(mean);
    for step in 0..width / UNITS {
        let c = step * UNITS + unit;
        let i = start + c;
        let dy = joined(wide, narrow, i, terms);
        let branch = feedback(widen(x[i]), a, dy * gain[c], mean);
        let value = if comptime!(residual) {
            add(direct[i], branch)
        } else {
            branch
        };
        dx[i] = value;
        failed = failed || invalid(value);
        if comptime!(cast) {
            let overflow = write_bf16(value, false, g, i);
            failed = failed || overflow;
        }
    }
    report(failed, bad, UNITS);
}

// ff_norm_backward and the gain partials in one pass: of GAIN_LANES cubes,
// cube l reverses rows l, l + GAIN_LANES, ... with unchanged row math, so dx
// and g are bit-identical, and sums each of its `steps` channels per unit over
// those rows in order.
#[cube(launch, no_contraction)]
pub(crate) fn ff_norm_gain(
    x: &[u16],
    gain: &[f32],
    inv: &[f32],
    first: &[f32],
    second: &[f32],
    third: &[f32],
    direct: &[f32],
    dx: &mut [f32],
    g: &mut [u16],
    partials: &mut [f32],
    bad: &mut [u32],
    #[comptime] shape: (usize, bool, bool),
    #[comptime] steps: usize,
) {
    let wide = ComptimeOption::new_Some((first, second, third));
    let narrow = ComptimeOption::new_None();
    norm_gain(
        x, gain, inv, wide, narrow, direct, dx, g, partials, bad, shape, steps,
    );
}

// As ff_norm_gain with BF16 input gradients.
#[cube(launch, no_contraction)]
pub(crate) fn ff_norm_gain_narrow(
    x: &[u16],
    gain: &[f32],
    inv: &[f32],
    first: &[u16],
    second: &[u16],
    third: &[u16],
    direct: &[f32],
    dx: &mut [f32],
    g: &mut [u16],
    partials: &mut [f32],
    bad: &mut [u32],
    #[comptime] shape: (usize, bool, bool),
    #[comptime] steps: usize,
) {
    let wide = ComptimeOption::new_None();
    let narrow = ComptimeOption::new_Some((first, second, third));
    norm_gain(
        x, gain, inv, wide, narrow, direct, dx, g, partials, bad, shape, steps,
    );
}

#[cube]
fn norm_gain(
    x: &[u16],
    gain: &[f32],
    inv: &[f32],
    wide: Wide,
    narrow: Narrow,
    direct: &[f32],
    dx: &mut [f32],
    g: &mut [u16],
    partials: &mut [f32],
    bad: &mut [u32],
    #[comptime] shape: (usize, bool, bool),
    #[comptime] steps: usize,
) {
    let (terms, residual, cast) = comptime!(shape);
    let width = gain.len();
    let rows = inv.len();
    let unit = ABSOLUTE_POS % UNITS;
    let mut sums = Array::<f32>::new(steps);
    #[unroll]
    for step in 0..steps {
        sums[step] = 0.0;
    }
    let mut failed = false;
    // DEPTH rows at a time keep more loads in flight: their dots meet in one
    // exchange, and unit zero folds each row's slots as cube_sum does, so the
    // means are bit-identical. Barriers order every slot and total reuse.
    let mut slots = Shared::<[f32]>::new_slice(DEPTH * UNITS);
    let mut totals = Shared::<[f32]>::new_slice(DEPTH);
    let lanes = CUBE_COUNT;
    let mut first = CUBE_POS;
    while first < rows {
        let mut dy = Array::<f32>::new(DEPTH * steps);
        #[unroll]
        for k in 0..DEPTH {
            let row = first + k * lanes;
            let mut dot = 0.0f32;
            if row < rows {
                let start = row * width;
                let a = inv[row];
                #[unroll]
                for step in 0..steps {
                    let c = step * UNITS + unit;
                    let i = start + c;
                    let value = joined(wide, narrow, i, terms);
                    dy[k * steps + step] = value;
                    let xv = widen(x[i]);
                    dot += scaled(xv, a, value * gain[c]);
                    sums[step] += scaled(xv, a, value);
                }
            }
            slots[k * UNITS + unit] = dot;
        }
        sync_cube();
        if UNIT_POS == 0 {
            #[unroll]
            for k in 0..DEPTH {
                totals[k] = sum(&slots.as_slice()[k * UNITS..(k + 1) * UNITS]);
            }
        }
        sync_cube();
        #[unroll]
        for k in 0..DEPTH {
            let row = first + k * lanes;
            if row < rows {
                let start = row * width;
                let a = inv[row];
                let mean = totals[k] / f32::cast_from(width);
                failed = failed || invalid(mean);
                #[unroll]
                for step in 0..steps {
                    let c = step * UNITS + unit;
                    let i = start + c;
                    let branch = feedback(widen(x[i]), a, dy[k * steps + step] * gain[c], mean);
                    let value = if comptime!(residual) {
                        add(direct[i], branch)
                    } else {
                        branch
                    };
                    dx[i] = value;
                    failed = failed || invalid(value);
                    if comptime!(cast) {
                        let overflow = write_bf16(value, false, g, i);
                        failed = failed || overflow;
                    }
                }
            }
        }
        first += DEPTH * lanes;
    }
    #[unroll]
    for step in 0..steps {
        partials[CUBE_POS * width + step * UNITS + unit] = sums[step];
    }
    report(failed, bad, UNITS);
}

const DEPTH: usize = 4;

// A fixed count, so every run sums dgain in the same order.
#[cfg(feature = "cuda")]
pub(crate) const GAIN_LANES: usize = 512;

// One cube per channel folds its GAIN_LANES lane sums: unit u adds lanes u,
// u + UNITS, ... in order, then the units sum as a cube.
#[cube(launch, no_contraction)]
pub(crate) fn ff_gain_total(partials: &[f32], dgain: &mut [f32], bad: &mut [u32]) {
    let width = dgain.len();
    let mut lane = ABSOLUTE_POS % UNITS;
    let mut dot = partials[lane * width + CUBE_POS];
    lane += UNITS;
    while lane < partials.len() / width {
        dot += partials[lane * width + CUBE_POS];
        lane += UNITS;
    }
    let total = cube_sum(dot, UNITS);
    if UNIT_POS == 0 {
        dgain[CUBE_POS] = total;
    }
    report(
        invalid(dot) || (UNIT_POS == 0 && invalid(total)),
        bad,
        UNITS,
    );
}

#[cube]
pub(crate) fn add(left: f32, right: f32) -> f32 {
    return left + right;
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_skip(x: &[u16], update: &[f32], out: &mut [u16], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    store(add(widen(x[i]), update[i]), false, out, bad);
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_add(left: &[f32], right: &[f32], out: &mut [f32], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    let value = add(left[i], right[i]);
    out[i] = value;
    report(invalid(value), bad, UNITS);
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_cast(input: &[f32], out: &mut [u16], bad: &mut [u32]) {
    store(input[ABSOLUTE_POS], false, out, bad);
}

// Keep what was stored, so the scans see exactly the packed BF16 values.
#[cube]
fn keep(
    value: f32,
    rejected: bool,
    out: &mut [u16],
    i: usize,
    values: &mut [f32],
    j: usize,
) -> bool {
    let failed = write_bf16(value, rejected, out, i);
    values[j] = select(failed, 0.0, widen(narrow(value)));
    return failed;
}

// Plain first: only the rotated screen rotates the group in place.
#[cube]
fn tally(values: &mut [f32], maxima: &mut [f32], failures: &mut [u32], #[comptime] rotated: bool) {
    let (top, failed) = screen(values, false);
    maxima[0] = maxima[0].max(top);
    failures[0] += failed;
    if comptime!(rotated) {
        let (top, failed) = screen(values, true);
        maxima[1] = maxima[1].max(top);
        failures[1] += failed;
    }
}

// One cube per board stores its 16-row column groups and scans the stored
// values as `ff_scan` would, for the plain and rotated packs of a gradient.
#[cube(launch, no_contraction)]
pub(crate) fn ff_cast_scanned(
    input: &[f32],
    out: &mut [u16],
    bad: &mut [u32],
    g: &mut [f32],
    g_bad: &mut [u32],
    rotated: &mut [f32],
    rotated_bad: &mut [u32],
) {
    let width = out.len() / g.len() / TILE;
    let unit = ABSOLUTE_POS % REDUCE;
    let mut maxima = Array::<f32>::new(2usize);
    let mut failures = Array::<u32>::new(2usize);
    maxima[0] = 0.0;
    maxima[1] = 0.0;
    failures[0] = 0u32;
    failures[1] = 0u32;
    let mut failed = false;
    for step in 0..4 * width / REDUCE {
        let h = step * REDUCE + unit;
        let start = (CUBE_POS * TILE + h / width * GROUP) * width + h % width;
        let mut values = Array::<f32>::new(GROUP);
        for j in 0..GROUP {
            let i = start + j * width;
            failed = keep(input[i], false, out, i, values.as_mut_slice(), j) || failed;
        }
        tally(
            values.as_mut_slice(),
            maxima.as_mut_slice(),
            failures.as_mut_slice(),
            true,
        );
    }
    report(failed, bad, REDUCE);
    settle(maxima[0], failures[0], g, g_bad, CUBE_POS, REDUCE);
    settle(
        maxima[1],
        failures[1],
        rotated,
        rotated_bad,
        CUBE_POS,
        REDUCE,
    );
}

// The forward activation of one board with the plain scan of its pack.
#[cube(launch, no_contraction)]
pub(crate) fn ff_gelu_scanned(
    z: &[f32],
    out: &mut [u16],
    bad: &mut [u32],
    g: &mut [f32],
    g_bad: &mut [u32],
) {
    let width = out.len() / g.len() / TILE;
    let unit = ABSOLUTE_POS % REDUCE;
    let mut maxima = Array::<f32>::new(1usize);
    let mut failures = Array::<u32>::new(1usize);
    maxima[0] = 0.0;
    failures[0] = 0u32;
    let mut failed = false;
    for step in 0..4 * width / REDUCE {
        let h = step * REDUCE + unit;
        let start = (CUBE_POS * TILE + h / width * GROUP) * width + h % width;
        let mut values = Array::<f32>::new(GROUP);
        for j in 0..GROUP {
            let i = start + j * width;
            let x = z[i];
            let e = curve(x.clamp(-TAIL, TAIL));
            failed = keep(gelu(x, e), invalid(x), out, i, values.as_mut_slice(), j) || failed;
        }
        tally(
            values.as_mut_slice(),
            maxima.as_mut_slice(),
            failures.as_mut_slice(),
            false,
        );
    }
    report(failed, bad, REDUCE);
    settle(maxima[0], failures[0], g, g_bad, CUBE_POS, REDUCE);
}

// One board of `ff_gelu_backward` with the rotated scan of the rebuilt
// activation and both scans of the gradient.
#[cube(launch, no_contraction)]
pub(crate) fn ff_gelu_backward_scanned(
    z: &[f32],
    g: &[f32],
    activation: &mut [u16],
    out: &mut [u16],
    bad: &mut [u32],
    a_rotated: &mut [f32],
    a_bad: &mut [u32],
    plain: &mut [f32],
    plain_bad: &mut [u32],
    rotated: &mut [f32],
    rotated_bad: &mut [u32],
) {
    let width = out.len() / plain.len() / TILE;
    let unit = ABSOLUTE_POS % REDUCE;
    let mut forward = 0.0f32;
    let mut forward_failures = 0u32;
    let mut maxima = Array::<f32>::new(2usize);
    let mut failures = Array::<u32>::new(2usize);
    maxima[0] = 0.0;
    maxima[1] = 0.0;
    failures[0] = 0u32;
    failures[1] = 0u32;
    let mut failed = false;
    for step in 0..4 * width / REDUCE {
        let h = step * REDUCE + unit;
        let start = (CUBE_POS * TILE + h / width * GROUP) * width + h % width;
        let mut a = Array::<f32>::new(GROUP);
        let mut d = Array::<f32>::new(GROUP);
        for j in 0..GROUP {
            let i = start + j * width;
            let x = z[i];
            let dy = g[i];
            let t = x.clamp(-TAIL, TAIL);
            let e = curve(t);
            let b = slope(t);
            let up = keep(gelu(x, e), invalid(x), activation, i, a.as_mut_slice(), j);
            let down = keep(
                gelu_backward(x, dy, e, b),
                invalid(x) || invalid(dy),
                out,
                i,
                d.as_mut_slice(),
                j,
            );
            failed = up || down || failed;
        }
        let (top, rejected) = screen(a.as_mut_slice(), true);
        forward = forward.max(top);
        forward_failures += rejected;
        tally(
            d.as_mut_slice(),
            maxima.as_mut_slice(),
            failures.as_mut_slice(),
            true,
        );
    }
    report(failed, bad, REDUCE);
    settle(
        forward,
        forward_failures,
        a_rotated,
        a_bad,
        CUBE_POS,
        REDUCE,
    );
    settle(maxima[0], failures[0], plain, plain_bad, CUBE_POS, REDUCE);
    settle(
        maxima[1],
        failures[1],
        rotated,
        rotated_bad,
        CUBE_POS,
        REDUCE,
    );
}

// `ff_norm` of one board in 16-row chunks, each row summed in `ff_norm`'s
// order, scanned as `ff_scan` scans its stored rows. The rows are never
// stored: a second pass rebuilds the same BF16 values and packs them as
// `ff_inputs` would.
#[cube(launch, no_contraction)]
pub(crate) fn ff_norm_packed(
    x: &[u16],
    gain: &[f32],
    inv: &mut [f32],
    bad: &mut [u32],
    g: &mut [f32],
    g_bad: &mut [u32],
    codes: &mut [u32],
    scales: &mut [u8],
    counts: &mut [u32],
    #[comptime] rotated: bool,
) {
    let width = gain.len();
    let unit = ABSOLUTE_POS % REDUCE;
    let lane = unit % UNITS;
    let mut slots = Shared::<[f32]>::new_slice(GROUP * UNITS);
    let mut factors = Shared::<[f32]>::new_slice(TILE);
    let mut rejected = Shared::<[u32]>::new_slice(TILE);
    let mut failed = false;
    for chunk in 0..TILE / GROUP {
        let mut r = unit / UNITS;
        while r < GROUP {
            let start = (CUBE_POS * TILE + chunk * GROUP + r) * width;
            let mut squares = 0.0f32;
            for step in 0..width / UNITS {
                let value = widen(x[start + step * UNITS + lane]);
                squares += value * value;
            }
            slots[r * UNITS + lane] = squares;
            r += REDUCE / UNITS;
        }
        sync_cube();
        if unit < GROUP {
            let mut total = 0.0f32;
            for k in 0..UNITS {
                total += slots[unit * UNITS + k];
            }
            let row = chunk * GROUP + unit;
            let a = inverse_rms(total, f32::cast_from(width));
            inv[CUBE_POS * TILE + row] = a;
            factors[row] = a;
            rejected[row] = select(invalid(total), 1u32, 0u32);
            failed = failed || invalid(total) || invalid(a);
        }
        sync_cube();
    }
    let mut maximum = 0.0f32;
    let mut failures = 0u32;
    for step in 0..4 * width / REDUCE {
        let h = step * REDUCE + unit;
        let mut values = Array::<f32>::new(GROUP);
        for j in 0..GROUP {
            let row = h / width * GROUP + j;
            let (value, lost) = normalized(
                x,
                gain,
                (row, h % width),
                factors.as_slice(),
                rejected.as_slice(),
            );
            values[j] = value;
            failed = failed || lost;
        }
        let (top, lost) = screen(values.as_mut_slice(), rotated);
        maximum = maximum.max(top);
        failures += lost;
    }
    report(failed, bad, REDUCE);
    settle(maximum, failures, g, g_bad, CUBE_POS, REDUCE);
    // Unit zero wrote the board's scale and failures; it alone broadcasts them.
    let mut board = Shared::<[f32]>::new_slice(1usize);
    let mut lost = Shared::<[u32]>::new_slice(1usize);
    if UNIT_POS == 0 {
        board[0] = g[CUBE_POS];
        lost[0] = g_bad[CUBE_POS];
    }
    sync_cube();
    let valid = lost[0] == 0;
    let scale = board[0];
    for step in 0..4 * width / REDUCE {
        let h = step * REDUCE + unit;
        let mut values = Array::<f32>::new(GROUP);
        if valid {
            for j in 0..GROUP {
                let at = if comptime!(rotated) {
                    (h / width * GROUP + j, h % width)
                } else {
                    (h * GROUP / width, h * GROUP % width + j)
                };
                values[j] = normalized(x, gain, at, factors.as_slice(), rejected.as_slice()).0;
            }
        }
        pack_group(
            &mut values,
            (valid, scale),
            (CUBE_POS * 4 * width + h, width),
            // X packs take no draws: this slice stays unread.
            rejected.as_slice(),
            codes,
            scales,
            counts,
            rotated,
            false,
        );
    }
}

// Row `row` of this cube's board at channel `c` as `ff_norm` stores it,
// read back from BF16, and whether storing it fails.
#[cube]
fn normalized(
    x: &[u16],
    gain: &[f32],
    at: (usize, usize),
    factors: &[f32],
    rejected: &[u32],
) -> (f32, bool) {
    let (row, c) = at;
    let width = gain.len();
    let value = scaled(
        widen(x[(CUBE_POS * TILE + row) * width + c]),
        factors[row],
        gain[c],
    );
    let (bits, failed) = rounded(value, rejected[row] != 0);
    (select(failed, 0.0, widen(bits)), failed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{self, BUFFER};
    use cubecl::ir::dialect::math::{ErfOp, ExpOp};
    use cubecl::ir::prelude::Op;
    use cubecl::ir::rewrite::visit_all_ops_of_type;

    #[test]
    fn activates_and_returns_feedback() {
        assert_eq!(gelu(0.0, 0.0).to_bits(), 0);
        assert_eq!(
            gelu_backward(0.0, 2.0, 0.0, 1.0).to_bits(),
            1.0f32.to_bits()
        );

        // Binary64 references rounded to f32. At ±1, in units of 2^-24:
        // probability ≤0.75 (half-ulp input and sum, then halve), density
        // ≤1.25 (five roundings at 0.242), sum ≤1. Double exactly, then
        // allow 2 for rounding the reference. Compare before narrowing.
        let e = f32::from_bits(0x3f2e_c4bd);
        let b = f32::from_bits(0x3f1b_4598);
        for (z, erf, y, dz) in [
            (-1.0, -e, 0xbe22_7686, 0xbe2a_a14d),
            (1.0, e, 0x3f57_625f, 0x400a_aa15),
        ] {
            let tolerance = 4.0 * f32::EPSILON;
            assert!((gelu(z, erf) - f32::from_bits(y)).abs() <= tolerance, "{z}");
            let gradient = gelu_backward(z, 2.0, erf, b);
            assert!((gradient - f32::from_bits(dz)).abs() <= tolerance, "{z}");
        }
        assert!(invalid(gelu_backward(1.0, f32::MAX, e, b)));
    }

    #[test]
    fn normalizes_and_returns_feedback() {
        // Zero row: four ulps around 1000 cover sqrt and reciprocal rounding.
        let zero = inverse_rms(0.0, 128.0);
        assert!((zero - 1000.0).abs() <= 0.000_25);
        assert_eq!(
            feedback(0.0, zero, 2.0, 0.0).to_bits(),
            (zero * 2.0).to_bits()
        );
        let largest = f32::from_bits(0x7f7f_0000);
        let squares = sum(&[largest * largest]);
        assert!(invalid(squares));
        assert_eq!(inverse_rms(squares, 128.0).to_bits(), 0);

        // Pilot time: up[0,0..2] = [1, 1/512], down[2,0] = 2, only dX2[2].
        // Two constant rows. Supply known BF16 boundaries, not
        // host casts. At ±257/256 use binary64 erf and exp rounded to FP32.
        let e = f32::from_bits(0x3f2f_4063);
        let b = f32::from_bits(0x3f1a_aa52);
        let mut down = 0.0f32;
        let mut up = 0.0f32;
        let mut gain = 0.0f32;
        for (x, direct, g, act, dz, skip, y_bits, dz_bits, dx_bits) in [
            (
                1.0,
                1.0 + 1.0 / 1024.0,
                1.0,
                0.84375,
                2.171_875,
                2.6875,
                0x3f58_77d2,
                0x400a_c8df,
                0x3f7b_e3a8,
            ),
            (
                -1.0,
                3.0,
                3.0,
                -81.0 / 512.0,
                -129.0 / 256.0,
                -337.0 / 256.0,
                0xbe22_20ba,
                0xbf01_6a78,
                0x4040_40c0,
            ),
        ] {
            let a = inverse_rms(sum(&[x * x; UNITS]), 128.0);
            // a rounds to 0x3f7ffff8. Gain 2 at channel 1, 1 elsewhere.
            let expected = f32::from_bits(0x3f7f_fff8) * x;
            assert_eq!(
                scaled(x, a, 2.0).to_bits(),
                (expected * 2.0).to_bits(),
                "{x}"
            );
            let z = x + 2.0 * x / 512.0;
            // As at ±1, scaled up for |z| < 1.004 and feedback up to 6.
            assert!(
                (gelu(z, x * e) - f32::from_bits(y_bits)).abs() <= 1e-6,
                "{x}"
            );
            let gradient = gelu_backward(z, 2.0 * g, x * e, b);
            assert!((gradient - f32::from_bits(dz_bits)).abs() <= 3e-6, "{x}");
            assert_eq!(add(x, 2.0 * act).to_bits(), f32::to_bits(skip), "{x}");
            down += g * act;
            up += dz * x;
            gain += scaled(x, a, dz);

            let mean = sum(&[scaled(x, a, dz), scaled(x, a, 2.0 * dz / 512.0)]) / 128.0;
            let dx = add(direct, feedback(x, a, 0.0, mean));
            // direct − a³·dz·257/32768 and gain[0] = a·dUp[0,0]:
            // fewer than 20 roundings on sparse terms of magnitude below 2.68.
            assert!((dx - f32::from_bits(dx_bits)).abs() <= 5e-6, "{x}");
            assert_eq!(add(x, 0.0).to_bits(), x.to_bits(), "{x}");
            assert_eq!(add(direct, 0.0).to_bits(), direct.to_bits(), "{x}");
        }
        assert_eq!(down.to_bits(), f32::to_bits(189.0 / 512.0));
        assert_eq!(up.to_bits(), f32::to_bits(685.0 / 256.0));
        assert!((gain - f32::from_bits(0x402b_3ffa)).abs() <= 5e-6);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_rows_to_sm120() {
        use crate::test_support::{compile, setup};
        use BufferIOAttr::{Dead, ReadOnly, ReadWrite, WriteOnly};
        let units = u32::try_from(UNITS).unwrap();
        let (settings, device, target) = setup(units);
        let kernel = ff_norm::FfNorm::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        println!("ff_norm units={units}");
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly],
        );
        for rotated in [false, true] {
            let (settings, device, target) = setup(u32::try_from(REDUCE).unwrap());
            let kernel = ff_norm_packed::FfNormPacked::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
                BUFFER, BUFFER, rotated,
            );
            println!("ff_norm_packed rotated={rotated}");
            // Unit zero reads back the scale and failures it settled.
            compile(
                define_kernel(&kernel).unwrap(),
                &[
                    ReadOnly, ReadOnly, WriteOnly, WriteOnly, ReadWrite, ReadWrite, WriteOnly,
                    WriteOnly, WriteOnly,
                ],
            );
        }
        for (terms, residual, cast, narrow) in [
            (1, false, false, false),
            (2, true, false, false),
            (3, true, false, false),
            (1, true, true, true),
            (1, true, false, true),
            (3, true, false, true),
        ] {
            let (settings, device, target) = setup(units);
            let definition = if narrow {
                let kernel = ff_norm_backward_narrow::FfNormBackwardNarrow::new(
                    settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
                    BUFFER, BUFFER, BUFFER, BUFFER, terms, residual, cast,
                );
                define_kernel(&kernel).unwrap()
            } else {
                let kernel = ff_norm_backward::FfNormBackward::new(
                    settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
                    BUFFER, BUFFER, BUFFER, BUFFER, terms, residual, cast,
                );
                define_kernel(&kernel).unwrap()
            };
            println!(
                "ff_norm_backward units={units} terms={terms} residual={residual} cast={cast} narrow={narrow}"
            );
            let used = |on: bool, attr| if on { attr } else { Dead };
            compile(
                definition,
                &[
                    ReadOnly,
                    ReadOnly,
                    ReadOnly,
                    ReadOnly,
                    used(terms > 1, ReadOnly),
                    used(terms > 2, ReadOnly),
                    used(residual, ReadOnly),
                    WriteOnly,
                    used(cast, WriteOnly),
                    WriteOnly,
                ],
            );
        }
        for (terms, residual, cast, narrow) in [
            (1, false, false, false),
            (1, true, true, false),
            (3, true, false, false),
            (1, true, true, true),
            (3, true, false, true),
        ] {
            let (settings, device, target) = setup(units);
            let shape = (terms, residual, cast);
            let definition = if narrow {
                let kernel = ff_norm_gain_narrow::FfNormGainNarrow::new(
                    settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
                    BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, shape, 8,
                );
                define_kernel(&kernel).unwrap()
            } else {
                let kernel = ff_norm_gain::FfNormGain::new(
                    settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
                    BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, shape, 8,
                );
                define_kernel(&kernel).unwrap()
            };
            println!(
                "ff_norm_gain units={units} terms={terms} residual={residual} cast={cast} narrow={narrow} steps=8"
            );
            let used = |on: bool, attr| if on { attr } else { Dead };
            compile(
                definition,
                &[
                    ReadOnly,
                    ReadOnly,
                    ReadOnly,
                    ReadOnly,
                    used(terms > 1, ReadOnly),
                    used(terms > 2, ReadOnly),
                    used(residual, ReadOnly),
                    WriteOnly,
                    used(cast, WriteOnly),
                    WriteOnly,
                    WriteOnly,
                ],
            );
        }
        let (settings, device, target) = setup(units);
        let kernel =
            ff_gain_total::FfGainTotal::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        println!("ff_gain_total units={units}");
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, WriteOnly, WriteOnly],
        );
        let (settings, device, target) = setup(units);
        let kernel = ff_skip::FfSkip::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        println!("ff_skip units={units}");
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );
        let (settings, device, target) = setup(units);
        let kernel = ff_add::FfAdd::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        println!("ff_add units={units}");
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );
        let (settings, device, target) = setup(units);
        let kernel = ff_cast::FfCast::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        println!("ff_cast units={units}");
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, WriteOnly, WriteOnly],
        );
    }

    fn gelu_kernel(backward: bool) -> KernelDefinition {
        let (settings, device, target) = test_support::setup(u32::try_from(UNITS).unwrap());
        if backward {
            let kernel = ff_gelu_backward::FfGeluBackward::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            );
            return define_kernel(&kernel).unwrap();
        }
        let kernel = ff_gelu::FfGelu::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        return define_kernel(&kernel).unwrap();
    }

    #[test]
    fn expands_gelu() {
        for backward in [false, true] {
            let scope = gelu_kernel(backward).body;
            let errors = scope.pop_errors();
            assert!(errors.is_empty(), "{backward}: {errors:?}");
            let module = scope.state().module.get_operation();
            let mut erf = false;
            let mut exp = false;
            visit_all_ops_of_type::<ErfOp, _>(scope.ctx(), &mut erf, module, |_, f, _| *f = true);
            visit_all_ops_of_type::<ExpOp, _>(scope.ctx(), &mut exp, module, |_, f, _| *f = true);
            assert!(erf, "{backward}");
            assert_eq!(exp, backward);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_gelu_to_sm120() {
        use BufferIOAttr::{ReadOnly, WriteOnly};
        println!("ff_gelu units={UNITS}");
        test_support::compile(gelu_kernel(false), &[ReadOnly, WriteOnly, WriteOnly]);
        println!("ff_gelu_backward units={UNITS}");
        test_support::compile(
            gelu_kernel(true),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly],
        );
    }
}
