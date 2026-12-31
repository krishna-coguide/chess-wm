use super::{CHANNELS, OFFSETS};
use crate::KEYS;
use crate::expansion::{invalid, narrow, share, widen};
use crate::maps::WIDTH;
use crate::rows::report;
use crate::wide::landed;
use cubecl::prelude::barrier::copy_async;
use cubecl::prelude::*;

// Flash board attention: one cube of four planes walks the boards of one
// head; P and dS stay in registers as MMA A operands.
const PANEL: usize = KEYS * CHANNELS;
pub(crate) const UNITS: usize = 128;

#[cube]
fn sum(mut value: f32) -> f32 {
    value += plane_shuffle_xor(value, 1u32);
    return value + plane_shuffle_xor(value, 2u32);
}

// A turned panel is stored [k][row].
#[cube]
fn physical(row: usize, k: usize, #[comptime] turn: bool) -> usize {
    return if comptime!(turn) {
        k * PITCH + row
    } else {
        row * PITCH + k
    };
}

// Panels are padded to 72 BF16 per row: eight ldmatrix rows then start
// 16 bytes apart in the bank period, and every operand, slot and store
// address is one base plus a constant.
pub(crate) const PITCH: usize = CHANNELS + 8;
pub(crate) const PADDED: usize = KEYS * PITCH;

#[cube]
pub(crate) fn fill(input: &[u16], first: usize, width: usize, panel: &mut [u16]) {
    #[unroll]
    for line in 0..PANEL / (8 * UNITS) {
        let at = (ABSOLUTE_POS % UNITS + line * UNITS) * 8;
        let src = first + at / CHANNELS * width + at % CHANNELS;
        let dst = at / CHANNELS * PITCH + at % CHANNELS;
        copy_async(&input[src..src + 8], &mut panel[dst..dst + 8], 8u32);
    }
}

// Four A words for sixteen rows from `row` and keys from 16 step.
#[cube]
fn operand_a(
    panel: &[u16],
    words: &mut Array<u32>,
    #[comptime] step: usize,
    #[comptime] turn: bool,
) {
    let define!(Bf) = comptime!(ElemType::Float(cubecl::ir::FloatKind::BF16));
    let def = cmma::MmaDefinition::<Bf, Bf, f32>::new(16usize, 8usize, 16usize);
    let lane = ABSOLUTE_POS % 32;
    let y = ABSOLUTE_POS % UNITS / 32 * 16 + lane / 8 % 2 * 8;
    let k = step * 16 + lane / 16 * 8;
    let a = physical(y, k, turn) + lane % 8 * PITCH;
    let lhs =
        def.load_matrix::<u16, Const<2>>(&panel[a..a + 8], cmma::MatrixIdent::A, 4usize, turn);
    #[unroll]
    for p in 0..4usize {
        words[p] = u32::reinterpret(lhs[p]);
    }
}

// B words for 32 output columns from 32 part, keys from 16 step.
#[cube]
fn operand_b(
    panel: &[u16],
    words: &mut Array<u32>,
    #[comptime] part: usize,
    #[comptime] step: usize,
    #[comptime] turn: bool,
) {
    let define!(Bf) = comptime!(ElemType::Float(cubecl::ir::FloatKind::BF16));
    let def = cmma::MmaDefinition::<Bf, Bf, f32>::new(16usize, 8usize, 16usize);
    let lane = ABSOLUTE_POS % 32;
    #[unroll]
    for j in 0..2usize {
        let x = part * 32 + j * 16 + lane / 16 * 8;
        let k = step * 16 + lane / 8 % 2 * 8;
        let b = physical(x, k, turn) + lane % 8 * PITCH;
        let rhs =
            def.load_matrix::<u16, Const<2>>(&panel[b..b + 8], cmma::MatrixIdent::B, 4usize, turn);
        #[unroll]
        for p in 0..4usize {
            words[4 + j * 4 + p] = u32::reinterpret(rhs[p]);
        }
    }
}

// One A fragment times four B column tiles. No operand checks: every
// invalid input reaches a checked score or output.
#[cube]
fn lean(words: &Array<u32>, sums: &mut Array<Vector<f32, Const<2>>>) {
    let define!(Bf) = comptime!(ElemType::Float(cubecl::ir::FloatKind::BF16));
    let def = cmma::MmaDefinition::<Bf, Bf, f32>::new(16usize, 8usize, 16usize);
    let mut a = Array::<Vector<Bf, Const<2>>>::new(4usize);
    #[unroll]
    for p in 0..4usize {
        a[p] = Vector::<Bf, Const<2>>::reinterpret(words[p]);
    }
    #[unroll]
    for j in 0..4usize {
        let mut b = Array::<Vector<Bf, Const<2>>>::new(2usize);
        #[unroll]
        for p in 0..2usize {
            b[p] = Vector::<Bf, Const<2>>::reinterpret(words[4 + 2 * j + p]);
        }
        let mut c = Array::<Vector<f32, Const<2>>>::new(2usize);
        c[0] = sums[2 * j];
        c[1] = sums[2 * j + 1];
        let d = def.execute(&a, &b, &c);
        sums[2 * j] = d[0];
        sums[2 * j + 1] = d[1];
    }
}

#[cube]
fn drain(sums: &Array<Vector<f32, Const<2>>>, out: &mut Array<f32>, #[comptime] part: usize) {
    #[unroll]
    for i in 0..16usize {
        out[i / 8 * 16 + part * 8 + i % 8] = sums[i % 8 / 2 * 2 + i / 8].extract(i % 2);
    }
}

// out[y][x] = sum_k L[y][k] R[x][k] for this plane's sixteen rows, in cell order.
// A turned L or R panel is stored [k][y] or [k][x].
#[cube]
pub(crate) fn tile(
    left: &[u16],
    right: &[u16],
    out: &mut Array<f32>,
    #[comptime] turn_a: bool,
    #[comptime] turn_b: bool,
) {
    #[unroll]
    for part in 0..2usize {
        let mut sums = Array::<Vector<f32, Const<2>>>::new(8usize);
        #[unroll]
        for step in 0..4usize {
            let mut words = Array::<u32>::new(12usize);
            operand_a(left, &mut words, step, turn_a);
            operand_b(right, &mut words, part, step, turn_b);
            lean(&words, &mut sums);
        }
        drain(&sums, out, part);
    }
}

// The same with A rows from registers (cell order), against a turned R.
#[cube]
pub(crate) fn tile_held(values: &Array<f32>, right: &[u16], out: &mut Array<f32>) {
    #[unroll]
    for part in 0..2usize {
        let mut sums = Array::<Vector<f32, Const<2>>>::new(8usize);
        #[unroll]
        for step in 0..4usize {
            let mut words = Array::<u32>::new(12usize);
            // (g, 2t), (g+8, 2t), (g, 2t+8), (g+8, 2t+8) of sixteen keys.
            #[unroll]
            for p in 0..4usize {
                words[p] = word(values, p % 2 * 16 + step * 4 + p / 2 * 2);
            }
            operand_b(right, &mut words, part, step, true);
            lean(&words, &mut sums);
        }
        drain(&sums, out, part);
    }
}

// Lane 4g+t of plane w holds row 16w+g (cells 0..16) and 16w+g+8
// (cells 16..32), columns 8n+2t+e for cell 16h+2n+e.
#[cube]
pub(crate) fn row_base(first: usize, width: usize) -> usize {
    let unit = ABSOLUTE_POS % UNITS;
    return first + (unit / 32 * 16 + unit % 32 / 4) * width + unit % 4 * 2;
}

#[cube]
pub(crate) fn rest(width: usize, #[comptime] i: usize) -> usize {
    return i / 16 * 8 * width + i % 16 / 2 * 8 + i % 2;
}

// Cells i and i + 1, for even i, are one aligned pair: the index of that pair.
#[cube]
fn pair(base: usize, width: usize, #[comptime] i: usize) -> usize {
    return base / 2 + i / 16 * 4 * width + i % 16 / 2 * 4;
}

// Cells i and i + 1 as BF16 halves. Finite values round exactly as `narrow`
// rounds them; the bits of nonfinite ones may differ.
#[cube]
fn word(values: &Array<f32>, #[comptime] i: usize) -> u32 {
    let define!(Bf) = comptime!(ElemType::Float(cubecl::ir::FloatKind::BF16));
    let mut wide = Vector::<f32, Const<2>>::empty();
    wide.insert(0usize, values[i]);
    wide.insert(1usize, values[i + 1]);
    return u32::reinterpret(Vector::<Bf, Const<2>>::cast_from(wide));
}

#[cube]
fn table(shift: &[f32], head: usize, slots: &mut [f32]) {
    let mut i = ABSOLUTE_POS % UNITS;
    while i < OFFSETS {
        slots[i] = shift[head * OFFSETS + i];
        i += UNITS;
    }
}

// Status probes: x * 0 is zero for finite x and NaN for NaN or infinity.
// Strict FP32 order keeps each probe a running sum, not a tree of flags.
// Query rank 2w+h, file g; key rank n, file 2t+e. Offset
// (7 + n - 2w - h) * 15 + 7 + 2t + e - g, never below zero.
#[cube]
fn shift_rows(a: &mut Array<f32>, slots: &[f32]) -> f32 {
    let unit = ABSOLUTE_POS % UNITS;
    let base = (7 - unit / 32 * 2) * 15 + 7 + unit % 4 * 2 - unit % 32 / 4;
    let mut probe = 0.0f32;
    #[unroll]
    for i in 0..32usize {
        let score = a[i] / 8.0 + slots[base + i % 16 / 2 * 15 + i % 2 - i / 16 * 15];
        probe += score * 0.0;
        a[i] = score;
    }
    return probe;
}

#[cube]
fn dense_rows(a: &mut Array<f32>, bias: &[u16], target: usize) {
    let pairs = bias.as_vectorized().with_vector_size::<Const<2>>();
    #[unroll]
    for q in 0..16usize {
        let values = pairs[pair(target, KEYS, 2 * q)];
        #[unroll]
        for e in 0..2usize {
            a[2 * q + e] += widen(values.extract(e));
        }
    }
}

// Map heads add half their map entry, as maps::biased.
#[cube]
fn bias_rows(a: &mut Array<f32>, map: &[u16], base: usize, width: usize) {
    #[unroll]
    for i in 0..32usize {
        a[i] += widen(map[base + rest(width, i)]) * 0.5;
    }
}

// The compact bank copy [board, query, bank head, key] that backward reads.
#[cube]
fn copy_map(map: &[u16], base: usize, width: usize, saved: &mut [u16], target: usize) {
    #[unroll]
    for i in 0..32usize {
        saved[target + rest(WIDTH, i)] = map[base + rest(width, i)];
    }
}

// The row correction uses FP32 A and Z; only products see BF16.
#[cube]
fn correct(a: &Array<f32>, z: &mut Array<f32>) {
    #[unroll]
    for row in 0..2usize {
        let mut mean = 0.0f32;
        #[unroll]
        for j in 0..16usize {
            let i = row * 16 + j;
            mean += a[i] * z[i];
        }
        mean = sum(mean);
        #[unroll]
        for j in 0..16usize {
            let i = row * 16 + j;
            let difference = z[i] - mean;
            z[i] = a[i] * difference;
        }
    }
}

// Panels: Q, K (then dS), dY, V (then P). dQ, dV and dK of one board.
#[cube]
fn products(
    a: &Array<f32>,
    z: &Array<f32>,
    stage: &mut [u16],
    dq: &mut [u16],
    dk: &mut [u16],
    dv: &mut [u16],
    base: usize,
    width: usize,
    scans: &mut ComptimeOption<(&mut [f32], &mut [u32])>,
    part: usize,
) -> f32 {
    // All planes finished reading V. P replaces it.
    sync_cube();
    publish_rows(a, &mut stage[3 * PADDED..4 * PADDED]);
    let mut result = Array::<f32>::new(32usize);
    tile_held(z, &stage[PADDED..2 * PADDED], &mut result);
    #[unroll]
    for i in 0..32usize {
        result[i] /= 8.0;
    }
    let mut probe = store_bf16(&result, dq, base, width);
    scan(&result, scans, part, 0usize, 6usize);
    // All planes finished reading K. dS replaces it.
    sync_cube();
    publish_rows(z, &mut stage[PADDED..2 * PADDED]);
    sync_cube();
    tile(
        &stage[3 * PADDED..4 * PADDED],
        &stage[2 * PADDED..3 * PADDED],
        &mut result,
        true,
        true,
    );
    probe += store_bf16(&result, dv, base, width);
    scan(&result, scans, part, 4usize, 6usize);
    tile(
        &stage[PADDED..2 * PADDED],
        &stage[0..PADDED],
        &mut result,
        true,
        true,
    );
    #[unroll]
    for i in 0..32usize {
        result[i] /= 8.0;
    }
    probe += store_bf16(&result, dk, base, width);
    scan(&result, scans, part, 2usize, 6usize);
    // Every plane has read all panels before the next board lands.
    sync_cube();
    return probe;
}

#[cube]
fn load_reverse(
    q: &[u16],
    k: &[u16],
    dy: &[u16],
    v: &[u16],
    first: usize,
    width: usize,
    stage: &mut [u16],
) {
    fill(q, first, width, &mut stage[0..PADDED]);
    fill(k, first, width, &mut stage[PADDED..2 * PADDED]);
    fill(dy, first, width, &mut stage[2 * PADDED..3 * PADDED]);
    fill(v, first, width, &mut stage[3 * PADDED..4 * PADDED]);
    landed();
}

// Fresh centered scores before any map bias, as maps::fresh.
#[cube]
fn store_centered(a: &Array<f32>, out: &mut [f32], target: usize) -> f32 {
    let mut probe = 0.0f32;
    #[unroll]
    for row in 0..2usize {
        let mut total = 0.0f32;
        #[unroll]
        for j in 0..16usize {
            total += a[row * 16 + j];
        }
        let mean = sum(total) / 64.0;
        #[unroll]
        for j in 0..16usize {
            let i = row * 16 + j;
            let centered = a[i] - mean;
            out[target + rest(WIDTH, i)] = centered;
            probe += centered * 0.0;
        }
    }
    return probe;
}

#[cube]
fn store_f32(values: &Array<f32>, out: &mut [f32], target: usize, #[comptime] width: usize) {
    #[unroll]
    for i in 0..32usize {
        out[target + rest(width, i)] = values[i];
    }
}

#[cube]
fn add_f32(values: &mut Array<f32>, extra: &[f32], target: usize) {
    #[unroll]
    for i in 0..32usize {
        values[i] += extra[target + rest(WIDTH, i)];
    }
}

// The prepare map: tanh of the centered shifted scores. A row sum past FP32
// range would saturate the map, so the centered scores are probed.
#[cube]
fn centered_tanh(a: &Array<f32>, t: &mut Array<f32>) -> f32 {
    let mut probe = 0.0f32;
    #[unroll]
    for row in 0..2usize {
        let mut total = 0.0f32;
        #[unroll]
        for j in 0..16usize {
            total += a[row * 16 + j];
        }
        let mean = sum(total) / 64.0;
        #[unroll]
        for j in 0..16usize {
            let i = row * 16 + j;
            let centered = a[i] - mean;
            probe += centered * 0.0;
            t[i] = centered.tanh();
        }
    }
    return probe;
}

// The map gradient H through tanh, centered per row.
#[cube]
fn through_map(t: &mut Array<f32>, h: &[f32], base: usize, width: usize) {
    #[unroll]
    for row in 0..2usize {
        let mut total = 0.0f32;
        #[unroll]
        for j in 0..16usize {
            let i = row * 16 + j;
            t[i] = h[base + rest(width, i)] * (1.0 - t[i] * t[i]);
            total += t[i];
        }
        let mean = sum(total) / 64.0;
        #[unroll]
        for j in 0..16usize {
            t[row * 16 + j] -= mean;
        }
    }
}

#[cube]
fn scan(
    result: &Array<f32>,
    scans: &mut ComptimeOption<(&mut [f32], &mut [u32])>,
    part: usize,
    #[comptime] start: usize,
    #[comptime] fields: usize,
) {
    #[comptime]
    match scans {
        ComptimeOption::Some((peaks, failures)) => {
            let len = peaks.len();
            let stride = len / fields;
            scan_held(
                result,
                &mut peaks[0..len],
                &mut failures[0..len],
                part,
                start,
                stride,
            );
        }
        ComptimeOption::None => {}
    }
}

// The pack scans of the BF16 tile this thread just stored, as `ff_scan`
// reads them: plain, then rotated over 16-row column groups. A group is
// one column of one plane's rows: lane 4g+t holds rows g and g+8, so the
// first three butterfly stages exchange lanes and the last stays in the
// thread. Unit 0 writes this head's part of the board to scans `scan` and
// `scan + 1`.
#[cube]
fn scan_held(
    result: &Array<f32>,
    peaks: &mut [f32],
    failures: &mut [u32],
    part: usize,
    scan: usize,
    stride: usize,
) {
    let lane = ABSOLUTE_POS % 32;
    let g = lane / 4;
    let mut plain = 0.0f32;
    let mut plain_failures = 0u32;
    // Bit c: column c of this thread's groups holds an invalid value.
    let mut rejected = 0u32;
    #[unroll]
    for i in 0..32usize {
        let value = widen(narrow(result[i]));
        let failed = invalid(value);
        plain_failures += select(failed, 1u32, 0u32);
        plain = select(failed, plain, plain.max(value.abs()));
        rejected |= select(failed, 1u32 << (i % 16) as u32, 0u32);
    }
    // A group with any invalid value is rejected whole.
    rejected |= plane_shuffle_xor(rejected, 4u32);
    rejected |= plane_shuffle_xor(rejected, 8u32);
    rejected |= plane_shuffle_xor(rejected, 16u32);
    let mut turned = 0.0f32;
    let mut turned_failures = 0u32;
    #[unroll]
    for column in 0..16usize {
        let mut x = Array::<f32>::new(2usize);
        #[unroll]
        for h in 0..2usize {
            // Signs belong to source rows, as in `rotate`.
            let negative = (0x7888usize >> (g + 8 * h)) & 1 == 1;
            // The finite running peak chains the columns, which spills less.
            let value = widen(narrow(result[h * 16 + column])) + turned * 0.0;
            x[h] = value * select(negative, -0.25f32, 0.25f32);
        }
        #[unroll]
        for stage in 0..3usize {
            let mask = 4u32 << stage as u32;
            let upper = (lane >> (2 + stage)) & 1 == 1;
            #[unroll]
            for h in 0..2usize {
                let other = plane_shuffle_xor(x[h], mask);
                x[h] = select(upper, other - x[h], x[h] + other);
            }
        }
        let whole = (rejected >> column as u32) & 1 == 0;
        #[unroll]
        for h in 0..2usize {
            let value = select(h == 0, x[0] + x[1], x[0] - x[1]);
            let source = invalid(widen(narrow(result[h * 16 + column])));
            let failed = select(whole, invalid(value), source);
            turned_failures += select(failed, 1u32, 0u32);
            turned = select(whole && !failed, turned.max(value.abs()), turned);
        }
    }
    let (plain, plain_failures) = share(plain, plain_failures, UNITS);
    let (turned, turned_failures) = share(turned, turned_failures, UNITS);
    if UNIT_POS == 0 {
        peaks[scan * stride + part] = plain;
        failures[scan * stride + part] = plain_failures;
        peaks[(scan + 1) * stride + part] = turned;
        failures[(scan + 1) * stride + part] = turned_failures;
    }
}

// Each cube's in-order board sum of FP32 dS, in the dS layout
// [stripe, query, head, key] for attn_shift.
#[cube]
fn store_parts(total: &Array<f32>, parts: &mut [f32], base: usize, width: usize) -> f32 {
    let mut probe = 0.0f32;
    #[unroll]
    for i in 0..32usize {
        parts[base + rest(width, i)] = total[i];
        probe += total[i] * 0.0;
    }
    return probe;
}

#[cube]
fn softmax_rows(a: &mut Array<f32>) -> f32 {
    let mut probe = 0.0f32;
    #[unroll]
    for row in 0..2usize {
        let mut maximum = a[row * 16];
        #[unroll]
        for j in 1..16usize {
            maximum = maximum.max(a[row * 16 + j]);
        }
        maximum = maximum.max(plane_shuffle_xor(maximum, 1u32));
        maximum = maximum.max(plane_shuffle_xor(maximum, 2u32));
        let mut total = 0.0f32;
        #[unroll]
        for j in 0..16usize {
            let i = row * 16 + j;
            let difference = a[i] - maximum;
            probe += difference * 0.0;
            a[i] = difference.exp();
            total += a[i];
        }
        // At least exp(0) = 1 for finite scores.
        total = sum(total);
        probe += total * 0.0;
        #[unroll]
        for j in 0..16usize {
            a[row * 16 + j] /= total;
        }
    }
    return probe;
}

#[cube]
pub(crate) fn store_bf16(result: &Array<f32>, out: &mut [u16], base: usize, width: usize) -> f32 {
    let mut probe = 0.0f32;
    let pairs = out.as_vectorized_mut().with_vector_size_mut::<Const<2>>();
    #[unroll]
    for q in 0..16usize {
        let bits = word(result, 2 * q);
        pairs[pair(base, width, 2 * q)] = Vector::<u16, Const<2>>::reinterpret(bits);
        probe += f32::from_bits(bits << 16) * 0.0;
        probe += f32::from_bits(bits & 0xffff_0000) * 0.0;
    }
    return probe;
}

// A row-major [query][key] BF16 copy for a turned product.
#[cube]
pub(crate) fn publish_rows(values: &Array<f32>, panel: &mut [u16]) {
    let base = row_base(0usize, PITCH);
    let pairs = panel.as_vectorized_mut().with_vector_size_mut::<Const<2>>();
    #[unroll]
    for q in 0..16usize {
        pairs[pair(base, PITCH, 2 * q)] = Vector::<u16, Const<2>>::reinterpret(word(values, 2 * q));
    }
}

// Grid: heads x stripes. Cube (stripe, head) reads boards stripe, stripe +
// stripes, ... of one head. Status per cube. Peaks and failures hold equal
// slabs of [board, head] scan parts: Y plain and rotated here; dQ, dK and dV
// each plain and rotated in the backward kernels.
#[cube(launch, no_contraction)]
pub(crate) fn attn_square(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    y: &mut [u16],
    peaks: &mut [f32],
    failures: &mut [u32],
    bad: &mut [u32],
) {
    square(
        q,
        k,
        v,
        shift,
        q,
        y,
        ComptimeOption::new_Some((peaks, failures)),
        bad,
        false,
    );
}

// No packing scans. Bias and its unscaled score gradient use [board, head, query, key].
#[cube(launch, no_contraction)]
pub(crate) fn attn_square_v2(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    bias: &[u16],
    y: &mut [u16],
    bad: &mut [u32],
    #[comptime] biased: bool,
) {
    square(
        q,
        k,
        v,
        shift,
        bias,
        y,
        ComptimeOption::new_None(),
        bad,
        biased,
    );
}

#[cube]
fn square(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    bias: &[u16],
    y: &mut [u16],
    mut scans: ComptimeOption<(&mut [f32], &mut [u32])>,
    bad: &mut [u32],
    #[comptime] biased: bool,
) {
    let heads = shift.len() / OFFSETS;
    let width = heads * CHANNELS;
    let head = CUBE_POS % heads;
    let stripes = CUBE_COUNT / heads;
    let boards = y.len() / (KEYS * width);
    let mut stage = Shared::<[u16]>::new_aligned_slice(3 * PADDED, 16usize);
    let mut slots = Shared::<[f32]>::new_slice(OFFSETS);
    table(shift, head, slots.as_mut_slice());
    let mut probe = 0.0f32;
    let mut board = CUBE_POS / heads;
    while board < boards {
        let first = board * KEYS * width + head * CHANNELS;
        let mut a = Array::<f32>::new(32usize);
        scores(q, k, v, first, width, stage.as_mut_slice(), &mut a);
        probe += shift_rows(&mut a, slots.as_slice());
        let part = board * heads + head;
        let target = row_base(part * KEYS * KEYS, KEYS);
        if comptime!(biased) {
            dense_rows(&mut a, bias, target);
        }
        probe += softmax_rows(&mut a);
        probe += read(
            &a,
            stage.as_slice(),
            y,
            row_base(first, width),
            width,
            &mut scans,
            part,
        );
        board += stripes;
    }
    report(invalid(probe), bad, UNITS);
}

// Map bank heads add half their map entry and keep a compact copy of it
// for backward. Later routes overwrite the map in place. With `peak`, qk
// gets each cube's largest |Q·K|/8 (logging only).
#[cube(launch, no_contraction)]
pub(crate) fn attn_square_map(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    map: &[u16],
    saved: &mut [u16],
    y: &mut [u16],
    peaks: &mut [f32],
    failures: &mut [u32],
    bad: &mut [u32],
    qk: &mut [f32],
    #[comptime] bank: usize,
    #[comptime] peak: bool,
) {
    let heads = shift.len() / OFFSETS;
    let width = heads * CHANNELS;
    let head = CUBE_POS % heads;
    let biased = head * CHANNELS / WIDTH == bank;
    let stripes = CUBE_COUNT / heads;
    let boards = y.len() / (KEYS * width);
    let mut stage = Shared::<[u16]>::new_aligned_slice(3 * PADDED, 16usize);
    let mut slots = Shared::<[f32]>::new_slice(OFFSETS);
    table(shift, head, slots.as_mut_slice());
    let mut probe = 0.0f32;
    let mut top = 0.0f32;
    let mut board = CUBE_POS / heads;
    let mut scans = ComptimeOption::new_Some((peaks, failures));
    while board < boards {
        let first = board * KEYS * width + head * CHANNELS;
        let base = row_base(first, width);
        let mut a = Array::<f32>::new(32usize);
        scores(q, k, v, first, width, stage.as_mut_slice(), &mut a);
        if comptime!(peak) {
            top = qk_top(&a, top);
        }
        probe += shift_rows(&mut a, slots.as_slice());
        if biased {
            bias_rows(&mut a, map, base, width);
            let target = row_base(board * KEYS * WIDTH + head * CHANNELS % WIDTH, WIDTH);
            copy_map(map, base, width, saved, target);
        }
        probe += softmax_rows(&mut a);
        let part = board * heads + head;
        probe += read(&a, stage.as_slice(), y, base, width, &mut scans, part);
        board += stripes;
    }
    if comptime!(peak) {
        store_top(top, qk);
    }
    report(invalid(probe), bad, UNITS);
}

// As attn_square_map for a route block. Bank heads also write their fresh
// centered scores SC and their probabilities A, compact, for the map write
// and transport.
#[cube(launch, no_contraction)]
pub(crate) fn attn_square_route(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    map: &[u16],
    saved: &mut [u16],
    sc: &mut [f32],
    a_bank: &mut [f32],
    y: &mut [u16],
    peaks: &mut [f32],
    failures: &mut [u32],
    bad: &mut [u32],
    qk: &mut [f32],
    #[comptime] bank: usize,
    #[comptime] peak: bool,
) {
    let heads = shift.len() / OFFSETS;
    let width = heads * CHANNELS;
    let head = CUBE_POS % heads;
    let biased = head * CHANNELS / WIDTH == bank;
    let stripes = CUBE_COUNT / heads;
    let boards = y.len() / (KEYS * width);
    let mut stage = Shared::<[u16]>::new_aligned_slice(3 * PADDED, 16usize);
    let mut slots = Shared::<[f32]>::new_slice(OFFSETS);
    table(shift, head, slots.as_mut_slice());
    let mut probe = 0.0f32;
    let mut top = 0.0f32;
    let mut board = CUBE_POS / heads;
    let mut scans = ComptimeOption::new_Some((peaks, failures));
    while board < boards {
        let first = board * KEYS * width + head * CHANNELS;
        let base = row_base(first, width);
        let target = row_base(board * KEYS * WIDTH + head * CHANNELS % WIDTH, WIDTH);
        let mut a = Array::<f32>::new(32usize);
        scores(q, k, v, first, width, stage.as_mut_slice(), &mut a);
        if comptime!(peak) {
            top = qk_top(&a, top);
        }
        probe += shift_rows(&mut a, slots.as_slice());
        if biased {
            probe += store_centered(&a, sc, target);
            bias_rows(&mut a, map, base, width);
            copy_map(map, base, width, saved, target);
        }
        probe += softmax_rows(&mut a);
        if biased {
            store_f32(&a, a_bank, target, WIDTH);
        }
        let part = board * heads + head;
        probe += read(&a, stage.as_slice(), y, base, width, &mut scans, part);
        board += stripes;
    }
    if comptime!(peak) {
        store_top(top, qk);
    }
    report(invalid(probe), bad, UNITS);
}

// The prepare block: every head also writes its BF16 map. Backward replays
// the map from the scores instead of a saved FP32 copy.
#[cube(launch, no_contraction)]
pub(crate) fn attn_square_prepare(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    map: &mut [u16],
    y: &mut [u16],
    peaks: &mut [f32],
    failures: &mut [u32],
    bad: &mut [u32],
) {
    let heads = shift.len() / OFFSETS;
    let width = heads * CHANNELS;
    let head = CUBE_POS % heads;
    let stripes = CUBE_COUNT / heads;
    let boards = y.len() / (KEYS * width);
    let mut stage = Shared::<[u16]>::new_aligned_slice(3 * PADDED, 16usize);
    let mut slots = Shared::<[f32]>::new_slice(OFFSETS);
    table(shift, head, slots.as_mut_slice());
    let mut probe = 0.0f32;
    let mut board = CUBE_POS / heads;
    let mut scans = ComptimeOption::new_Some((peaks, failures));
    while board < boards {
        let first = board * KEYS * width + head * CHANNELS;
        let base = row_base(first, width);
        let mut a = Array::<f32>::new(32usize);
        scores(q, k, v, first, width, stage.as_mut_slice(), &mut a);
        probe += shift_rows(&mut a, slots.as_slice());
        let mut t = Array::<f32>::new(32usize);
        probe += centered_tanh(&a, &mut t);
        probe += store_bf16(&t, map, base, width);
        probe += softmax_rows(&mut a);
        let part = board * heads + head;
        probe += read(&a, stage.as_slice(), y, base, width, &mut scans, part);
        board += stripes;
    }
    report(invalid(probe), bad, UNITS);
}

// Panels Q, K, V. Unshifted scores Q·K of one board; V keeps landing meanwhile.
#[cube]
fn scores(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    first: usize,
    width: usize,
    stage: &mut [u16],
    a: &mut Array<f32>,
) {
    fill(q, first, width, &mut stage[0..PADDED]);
    fill(k, first, width, &mut stage[PADDED..2 * PADDED]);
    landed();
    fill(v, first, width, &mut stage[2 * PADDED..3 * PADDED]);
    tile(
        &stage[0..PADDED],
        &stage[PADDED..2 * PADDED],
        a,
        false,
        false,
    );
}

// Logging only: the running largest |Q·K|/8 before displacement and map
// bias, from the scores shift_rows reads next.
#[cube]
fn qk_top(a: &Array<f32>, mut top: f32) -> f32 {
    #[unroll]
    for i in 0..32usize {
        top = top.max((a[i] / 8.0).abs());
    }
    return top;
}

// Unit zero writes the cube's largest |Q·K|/8.
#[cube]
fn store_top(top: f32, qk: &mut [f32]) {
    let (top, _) = share(top, 0u32, UNITS);
    if UNIT_POS == 0 {
        qk[CUBE_POS] = top;
    }
}

#[cube]
fn read(
    a: &Array<f32>,
    stage: &[u16],
    y: &mut [u16],
    base: usize,
    width: usize,
    scans: &mut ComptimeOption<(&mut [f32], &mut [u32])>,
    part: usize,
) -> f32 {
    landed();
    let mut result = Array::<f32>::new(32usize);
    tile_held(a, &stage[2 * PADDED..3 * PADDED], &mut result);
    let probe = store_bf16(&result, y, base, width);
    scan(&result, scans, part, 0usize, 2usize);
    // Every plane has read Q, K and V before the next board lands.
    sync_cube();
    return probe;
}

// Gradients are BF16. Parts get the stripe sums of dS for attn_shift.
#[cube(launch, no_contraction)]
pub(crate) fn attn_square_backward(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    dy: &[u16],
    dq: &mut [u16],
    dk: &mut [u16],
    dv: &mut [u16],
    parts: &mut [f32],
    peaks: &mut [f32],
    failures: &mut [u32],
    bad: &mut [u32],
) {
    square_backward(
        q,
        k,
        v,
        shift,
        q,
        dy,
        dq,
        dk,
        dv,
        parts,
        ComptimeOption::new_Some((peaks, failures)),
        bad,
        ComptimeOption::new_None(),
        false,
    );
}

// No packing scans. Bias and its unscaled score gradient use [board, head, query, key].
#[cube(launch, no_contraction)]
pub(crate) fn attn_square_v2_backward(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    bias: &[u16],
    dy: &[u16],
    dq: &mut [u16],
    dk: &mut [u16],
    dv: &mut [u16],
    parts: &mut [f32],
    d_bias: &mut [u16],
    bad: &mut [u32],
    #[comptime] biased: bool,
) {
    square_backward(
        q,
        k,
        v,
        shift,
        bias,
        dy,
        dq,
        dk,
        dv,
        parts,
        ComptimeOption::new_None(),
        bad,
        ComptimeOption::new_Some(d_bias),
        biased,
    );
}

#[cube]
fn square_backward(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    bias: &[u16],
    dy: &[u16],
    dq: &mut [u16],
    dk: &mut [u16],
    dv: &mut [u16],
    parts: &mut [f32],
    mut scans: ComptimeOption<(&mut [f32], &mut [u32])>,
    bad: &mut [u32],
    mut d_bias: ComptimeOption<&mut [u16]>,
    #[comptime] biased: bool,
) {
    let heads = shift.len() / OFFSETS;
    let width = heads * CHANNELS;
    let head = CUBE_POS % heads;
    let stripe = CUBE_POS / heads;
    let stripes = CUBE_COUNT / heads;
    let boards = dq.len() / (KEYS * width);
    let mut stage = Shared::<[u16]>::new_aligned_slice(4 * PADDED, 16usize);
    let mut slots = Shared::<[f32]>::new_slice(OFFSETS);
    table(shift, head, slots.as_mut_slice());
    let mut probe = 0.0f32;
    let mut total = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        total[i] = 0.0;
    }
    let mut board = stripe;
    while board < boards {
        let first = board * KEYS * width + head * CHANNELS;
        load_reverse(q, k, dy, v, first, width, stage.as_mut_slice());
        let mut a = Array::<f32>::new(32usize);
        tile(
            &stage[0..PADDED],
            &stage[PADDED..2 * PADDED],
            &mut a,
            false,
            false,
        );
        probe += shift_rows(&mut a, slots.as_slice());
        let part = board * heads + head;
        let target = row_base(part * KEYS * KEYS, KEYS);
        if comptime!(biased) {
            dense_rows(&mut a, bias, target);
        }
        probe += softmax_rows(&mut a);
        let mut z = Array::<f32>::new(32usize);
        tile(
            &stage[2 * PADDED..3 * PADDED],
            &stage[3 * PADDED..4 * PADDED],
            &mut z,
            false,
            false,
        );
        correct(&a, &mut z);
        if comptime!(biased) {
            #[comptime]
            match &mut d_bias {
                ComptimeOption::Some(out) => {
                    let len = out.len();
                    probe += store_bf16(&z, &mut out[0..len], target, KEYS);
                }
                ComptimeOption::None => {}
            }
        }
        #[unroll]
        for i in 0..32usize {
            total[i] += z[i];
        }
        probe += products(
            &a,
            &z,
            stage.as_mut_slice(),
            dq,
            dk,
            dv,
            row_base(first, width),
            width,
            &mut scans,
            part,
        );
        board += stripes;
    }
    let base = row_base(stripe * KEYS * width + head * CHANNELS, width);
    probe += store_parts(&total, parts, base, width);
    report(invalid(probe), bad, UNITS);
}

// As attn_square_backward for the prepare block. Every head adds the map
// gradient H through its replayed map after the softmax reverse.
#[cube(launch, no_contraction)]
pub(crate) fn attn_square_prepare_backward(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    h: &[f32],
    dy: &[u16],
    dq: &mut [u16],
    dk: &mut [u16],
    dv: &mut [u16],
    parts: &mut [f32],
    peaks: &mut [f32],
    failures: &mut [u32],
    bad: &mut [u32],
) {
    let heads = shift.len() / OFFSETS;
    let width = heads * CHANNELS;
    let head = CUBE_POS % heads;
    let stripe = CUBE_POS / heads;
    let stripes = CUBE_COUNT / heads;
    let boards = dq.len() / (KEYS * width);
    let mut stage = Shared::<[u16]>::new_aligned_slice(4 * PADDED, 16usize);
    let mut slots = Shared::<[f32]>::new_slice(OFFSETS);
    table(shift, head, slots.as_mut_slice());
    let mut probe = 0.0f32;
    let mut total = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        total[i] = 0.0;
    }
    let mut board = stripe;
    let mut scans = ComptimeOption::new_Some((peaks, failures));
    while board < boards {
        let first = board * KEYS * width + head * CHANNELS;
        load_reverse(q, k, dy, v, first, width, stage.as_mut_slice());
        let mut z = Array::<f32>::new(32usize);
        tile(
            &stage[2 * PADDED..3 * PADDED],
            &stage[3 * PADDED..4 * PADDED],
            &mut z,
            false,
            false,
        );
        let mut a = Array::<f32>::new(32usize);
        tile(
            &stage[0..PADDED],
            &stage[PADDED..2 * PADDED],
            &mut a,
            false,
            false,
        );
        probe += shift_rows(&mut a, slots.as_slice());
        let base = row_base(first, width);
        let mut g = Array::<f32>::new(32usize);
        // Forward already probed the centered scores.
        centered_tanh(&a, &mut g);
        through_map(&mut g, h, base, width);
        probe += softmax_rows(&mut a);
        correct(&a, &mut z);
        #[unroll]
        for i in 0..32usize {
            z[i] += g[i];
            total[i] += z[i];
        }
        let part = board * heads + head;
        probe += products(
            &a,
            &z,
            stage.as_mut_slice(),
            dq,
            dk,
            dv,
            base,
            width,
            &mut scans,
            part,
        );
        board += stripes;
    }
    let base = row_base(stripe * KEYS * width + head * CHANNELS, width);
    probe += store_parts(&total, parts, base, width);
    report(invalid(probe), bad, UNITS);
}

// As attn_square_backward with the saved bank map. Bank heads also write
// their FP32 dS in the compact bank layout.
#[cube(launch, no_contraction)]
pub(crate) fn attn_square_map_backward(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    saved: &[u16],
    dy: &[u16],
    dq: &mut [u16],
    dk: &mut [u16],
    dv: &mut [u16],
    parts: &mut [f32],
    ds: &mut [f32],
    peaks: &mut [f32],
    failures: &mut [u32],
    bad: &mut [u32],
    #[comptime] bank: usize,
) {
    let heads = shift.len() / OFFSETS;
    let width = heads * CHANNELS;
    let head = CUBE_POS % heads;
    let biased = head * CHANNELS / WIDTH == bank;
    let stripe = CUBE_POS / heads;
    let stripes = CUBE_COUNT / heads;
    let boards = dq.len() / (KEYS * width);
    let mut stage = Shared::<[u16]>::new_aligned_slice(4 * PADDED, 16usize);
    let mut slots = Shared::<[f32]>::new_slice(OFFSETS);
    table(shift, head, slots.as_mut_slice());
    let mut probe = 0.0f32;
    let mut total = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        total[i] = 0.0;
    }
    let mut board = stripe;
    let mut scans = ComptimeOption::new_Some((peaks, failures));
    while board < boards {
        let first = board * KEYS * width + head * CHANNELS;
        let target = row_base(board * KEYS * WIDTH + head * CHANNELS % WIDTH, WIDTH);
        load_reverse(q, k, dy, v, first, width, stage.as_mut_slice());
        let mut a = Array::<f32>::new(32usize);
        tile(
            &stage[0..PADDED],
            &stage[PADDED..2 * PADDED],
            &mut a,
            false,
            false,
        );
        probe += shift_rows(&mut a, slots.as_slice());
        if biased {
            bias_rows(&mut a, saved, target, WIDTH);
        }
        probe += softmax_rows(&mut a);
        let mut z = Array::<f32>::new(32usize);
        tile(
            &stage[2 * PADDED..3 * PADDED],
            &stage[3 * PADDED..4 * PADDED],
            &mut z,
            false,
            false,
        );
        correct(&a, &mut z);
        if biased {
            store_f32(&z, ds, target, WIDTH);
        }
        #[unroll]
        for i in 0..32usize {
            total[i] += z[i];
        }
        probe += products(
            &a,
            &z,
            stage.as_mut_slice(),
            dq,
            dk,
            dv,
            row_base(first, width),
            width,
            &mut scans,
            board * heads + head,
        );
        board += stripes;
    }
    let base = row_base(stripe * KEYS * width + head * CHANNELS, width);
    probe += store_parts(&total, parts, base, width);
    report(invalid(probe), bad, UNITS);
}

// As attn_square_map_backward for a route block. Bank heads add the
// transport feedback X to Z before the softmax reverse and write dS before
// adding the direct score feedback GC.
#[cube(launch, no_contraction)]
pub(crate) fn attn_square_route_backward(
    q: &[u16],
    k: &[u16],
    v: &[u16],
    shift: &[f32],
    saved: &[u16],
    x: &[f32],
    gc: &[f32],
    dy: &[u16],
    dq: &mut [u16],
    dk: &mut [u16],
    dv: &mut [u16],
    parts: &mut [f32],
    ds: &mut [f32],
    peaks: &mut [f32],
    failures: &mut [u32],
    bad: &mut [u32],
    #[comptime] bank: usize,
) {
    let heads = shift.len() / OFFSETS;
    let width = heads * CHANNELS;
    let head = CUBE_POS % heads;
    let biased = head * CHANNELS / WIDTH == bank;
    let stripe = CUBE_POS / heads;
    let stripes = CUBE_COUNT / heads;
    let boards = dq.len() / (KEYS * width);
    let mut stage = Shared::<[u16]>::new_aligned_slice(4 * PADDED, 16usize);
    let mut slots = Shared::<[f32]>::new_slice(OFFSETS);
    table(shift, head, slots.as_mut_slice());
    let mut probe = 0.0f32;
    let mut total = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        total[i] = 0.0;
    }
    let mut board = stripe;
    let mut scans = ComptimeOption::new_Some((peaks, failures));
    while board < boards {
        let first = board * KEYS * width + head * CHANNELS;
        let target = row_base(board * KEYS * WIDTH + head * CHANNELS % WIDTH, WIDTH);
        load_reverse(q, k, dy, v, first, width, stage.as_mut_slice());
        let mut a = Array::<f32>::new(32usize);
        tile(
            &stage[0..PADDED],
            &stage[PADDED..2 * PADDED],
            &mut a,
            false,
            false,
        );
        probe += shift_rows(&mut a, slots.as_slice());
        if biased {
            bias_rows(&mut a, saved, target, WIDTH);
        }
        probe += softmax_rows(&mut a);
        let mut z = Array::<f32>::new(32usize);
        tile(
            &stage[2 * PADDED..3 * PADDED],
            &stage[3 * PADDED..4 * PADDED],
            &mut z,
            false,
            false,
        );
        if biased {
            add_f32(&mut z, x, target);
        }
        correct(&a, &mut z);
        if biased {
            store_f32(&z, ds, target, WIDTH);
            add_f32(&mut z, gc, target);
        }
        #[unroll]
        for i in 0..32usize {
            total[i] += z[i];
        }
        probe += products(
            &a,
            &z,
            stage.as_mut_slice(),
            dq,
            dk,
            dv,
            row_base(first, width),
            width,
            &mut scans,
            board * heads + head,
        );
        board += stripes;
    }
    let base = row_base(stripe * KEYS * width + head * CHANNELS, width);
    probe += store_parts(&total, parts, base, width);
    report(invalid(probe), bad, UNITS);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{self, BUFFER};

    // Every kernel as launched: 128 units, four planes, bank 1, map and
    // route with and without score peaks.
    fn kernels() -> [KernelDefinition; 10] {
        let setup = || test_support::setup(128);
        let (settings, device, target) = setup();
        let forward = attn_square::AttnSquare::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER,
        );
        let (settings, device, target) = setup();
        let backward = attn_square_backward::AttnSquareBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        let (settings, device, target) = setup();
        let map = attn_square_map::AttnSquareMap::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER, BUFFER, BUFFER, BUFFER, 1, true,
        );
        let (settings, device, target) = setup();
        let map_plain = attn_square_map::AttnSquareMap::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER, BUFFER, BUFFER, BUFFER, 1, false,
        );
        let (settings, device, target) = setup();
        let map_backward = attn_square_map_backward::AttnSquareMapBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, 1,
        );
        let (settings, device, target) = setup();
        let route = attn_square_route::AttnSquareRoute::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, 1, true,
        );
        let (settings, device, target) = setup();
        let route_plain = attn_square_route::AttnSquareRoute::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, 1, false,
        );
        let (settings, device, target) = setup();
        let route_backward = attn_square_route_backward::AttnSquareRouteBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, 1,
        );
        let (settings, device, target) = setup();
        let prepare = attn_square_prepare::AttnSquarePrepare::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER, BUFFER,
        );
        let (settings, device, target) = setup();
        let prepare_backward = attn_square_prepare_backward::AttnSquarePrepareBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        return [
            define_kernel(&forward).unwrap(),
            define_kernel(&backward).unwrap(),
            define_kernel(&map).unwrap(),
            define_kernel(&map_plain).unwrap(),
            define_kernel(&map_backward).unwrap(),
            define_kernel(&route).unwrap(),
            define_kernel(&route_plain).unwrap(),
            define_kernel(&route_backward).unwrap(),
            define_kernel(&prepare).unwrap(),
            define_kernel(&prepare_backward).unwrap(),
        ];
    }

    #[test]
    fn lowers_v2_attention() {
        use BufferIOAttr::{Dead, ReadOnly, WriteOnly};
        for biased in [false, true] {
            let (settings, device, target) = test_support::setup(128);
            let forward = attn_square_v2::AttnSquareV2::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
                biased,
            );
            let (settings, device, target) = test_support::setup(128);
            let backward = attn_square_v2_backward::AttnSquareV2Backward::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
                BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, biased,
            );
            let bias = if biased { ReadOnly } else { Dead };
            let ds = if biased { WriteOnly } else { Dead };
            test_support::compile(
                define_kernel(&forward).unwrap(),
                &[
                    ReadOnly, ReadOnly, ReadOnly, ReadOnly, bias, WriteOnly, WriteOnly,
                ],
            );
            test_support::compile(
                define_kernel(&backward).unwrap(),
                &[
                    ReadOnly, ReadOnly, ReadOnly, ReadOnly, bias, ReadOnly, WriteOnly, WriteOnly,
                    WriteOnly, WriteOnly, ds, WriteOnly,
                ],
            );
        }
    }

    #[test]
    fn expands_board_products() {
        use cubecl::ir::dialect::matrix::MmaManualOp;
        use cubecl::ir::prelude::Op;
        use cubecl::ir::rewrite::visit_all_ops_of_type;

        for definition in kernels() {
            let scope = definition.body;
            let errors = scope.pop_errors();
            assert!(errors.is_empty(), "{errors:?}");
            let module = scope.state().module.get_operation();
            let mut found = false;
            visit_all_ops_of_type::<MmaManualOp, _>(
                scope.ctx(),
                &mut found,
                module,
                |ctx, f, op| {
                    let shape = op.shape(ctx);
                    assert_eq!((shape.m, shape.n, shape.k), (16, 8, 16));
                    *f = true;
                },
            );
            assert!(found);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_board_products_to_sm120() {
        use BufferIOAttr::{Dead, ReadOnly, WriteOnly};

        let [
            forward,
            backward,
            map,
            map_plain,
            map_backward,
            route,
            route_plain,
            route_backward,
            prepare,
            prepare_backward,
        ] = kernels();
        let read = [ReadOnly; 4];
        let scanned = [WriteOnly; 3];
        for (name, kernel, access) in [
            (
                "attn_square",
                forward,
                [read.as_slice(), &[WriteOnly], &[WriteOnly; 3]].concat(),
            ),
            (
                "attn_square_backward",
                backward,
                [read.as_slice(), &[ReadOnly], &scanned, &[WriteOnly; 4]].concat(),
            ),
            (
                "attn_square_map bank=1 peak",
                map,
                [
                    read.as_slice(),
                    &[ReadOnly, WriteOnly, WriteOnly],
                    &[WriteOnly; 4],
                ]
                .concat(),
            ),
            (
                "attn_square_map bank=1",
                map_plain,
                [
                    read.as_slice(),
                    &[ReadOnly, WriteOnly, WriteOnly],
                    &[WriteOnly; 3],
                    &[Dead],
                ]
                .concat(),
            ),
            (
                "attn_square_map_backward bank=1",
                map_backward,
                [read.as_slice(), &[ReadOnly; 2], &scanned, &[WriteOnly; 5]].concat(),
            ),
            (
                "attn_square_route bank=1 peak",
                route,
                [
                    read.as_slice(),
                    &[ReadOnly],
                    &[WriteOnly; 3],
                    &[WriteOnly],
                    &[WriteOnly; 4],
                ]
                .concat(),
            ),
            (
                "attn_square_route bank=1",
                route_plain,
                [
                    read.as_slice(),
                    &[ReadOnly],
                    &[WriteOnly; 3],
                    &[WriteOnly],
                    &[WriteOnly; 3],
                    &[Dead],
                ]
                .concat(),
            ),
            (
                "attn_square_route_backward bank=1",
                route_backward,
                [read.as_slice(), &[ReadOnly; 4], &scanned, &[WriteOnly; 5]].concat(),
            ),
            (
                "attn_square_prepare",
                prepare,
                [read.as_slice(), &[WriteOnly, WriteOnly], &[WriteOnly; 3]].concat(),
            ),
            (
                "attn_square_prepare_backward",
                prepare_backward,
                [read.as_slice(), &[ReadOnly; 2], &scanned, &[WriteOnly; 4]].concat(),
            ),
        ] {
            println!("{name}");
            test_support::compile(kernel, &access);
        }
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;
    use crate::test_support::{self, Trial, arg, grid};

    #[test]
    #[ignore = "requires an A100 GPU"]
    fn all_heads_and_boards_receive_unit_bias_and_gradient() {
        const HEADS: usize = 8;
        const D: usize = HEADS * CHANNELS;
        const N: usize = 2 * KEYS * D;
        test_support::on_cuda(|client| {
            let mut trial = Trial::new(client.clone());
            let [mut q, mut k, mut v, mut dy, mut bias] = [(); 5].map(|()| vec![0u16; N]);
            for part in 0..2 * HEADS {
                // A different active query on each board and head. At h8,
                // Q.K / 8 = 1; -1 cancels it exactly, so P = 1/64.
                let first = part / HEADS * KEYS * D + part % HEADS * CHANNELS;
                q[first + part * D] = 0x4100;
                dy[first + part * D] = 0x3f80;
                k[first + 63 * D] = 0x3f80;
                v[first + 63 * D] = 0x3f80;
                bias[(part * KEYS + part) * KEYS + 63] = 0xbf80;
            }
            let [q, k, v, dy, bias] = [q, k, v, dy, bias].map(|x| trial.upload(x));
            let shift = trial.upload(vec![0.0f32; HEADS * OFFSETS]);
            let [y, dq, dk, dv] = [(); 4].map(|()| trial.upload(vec![0x7fc0u16; N]));
            let ds = trial.upload(vec![0x7fc0u16; N]);
            let parts = trial.upload(vec![f32::NAN; KEYS * D]);
            let [by, bd] = [(); 2].map(|()| trial.status(HEADS, 1, 1));
            trial.wait();
            let units = CubeDim::new_1d(128);
            attn_square_v2::launch(
                &client,
                grid(HEADS),
                units,
                arg(&q),
                arg(&k),
                arg(&v),
                arg(&shift),
                arg(&bias),
                arg(&y),
                arg(&by),
                true,
            );
            attn_square_v2_backward::launch(
                &client,
                grid(HEADS),
                units,
                arg(&q),
                arg(&k),
                arg(&v),
                arg(&shift),
                arg(&bias),
                arg(&dy),
                arg(&dq),
                arg(&dk),
                arg(&dv),
                arg(&parts),
                arg(&ds),
                arg(&bd),
                true,
            );
            trial.check_status(false);
            for (i, &bits) in trial.read::<u16>(&y).iter().enumerate() {
                assert_eq!(
                    bits,
                    if i.is_multiple_of(CHANNELS) {
                        0x3c80
                    } else {
                        0
                    },
                    "Y[{i}]"
                );
            }
            // dY.V gives 1 at h8 only. All corrections and stripe sums are
            // exact dyadics. The displacement gradient still interleaves heads.
            let mut sums = vec![0.0; KEYS * D];
            for (i, &bits) in trial.read::<u16>(&ds).iter().enumerate() {
                let value = f32::from_bits(u32::from(bits) << 16);
                let part = i / (KEYS * KEYS);
                let row = i / KEYS % KEYS;
                let key = i % KEYS;
                let expected = if part != row {
                    0.0
                } else if key == 63 {
                    63.0 / 4096.0
                } else {
                    -1.0 / 4096.0
                };
                assert_eq!(value, expected, "dBias[{i}]");
                sums[row * D + part % HEADS * CHANNELS + key] += expected;
            }
            assert_eq!(trial.read::<f32>(&parts), sums);
        });
    }
}
