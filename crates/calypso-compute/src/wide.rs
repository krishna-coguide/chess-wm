use crate::expansion::{count, invalid, widen};
use crate::rows::{add, report};
use cubecl::prelude::barrier::{Barrier, copy_async, copy_async_checked};
use cubecl::prelude::*;

// Only the real slot count M can tail: rows in X Wᵀ and G W, depth in Gᵀ X.
// Widths are multiples of 64. Even rounding M up to 16 fits 2^30 elements.
#[cube]
fn physical(row: usize, k: usize, width: usize, #[comptime] turn: bool) -> usize {
    return if comptime!(turn) {
        k * width + row
    } else {
        row * width + k
    };
}

#[cube]
fn operand(input: &[u16], row: usize, k: usize, width: usize, #[comptime] turn: bool) -> u16 {
    let index = physical(row, k, width, turn);
    if index < input.len() {
        return input[index];
    }
    return 0u16;
}

// The BF16 values at k and k + 1 of one row as a word, k even. Without a
// turn they are one aligned word, and a tail drops both.
#[cube]
fn pair(input: &[u16], row: usize, k: usize, width: usize, #[comptime] turn: bool) -> u32 {
    if comptime!(turn) {
        let low = operand(input, row, k, width, turn);
        let high = operand(input, row, k + 1, width, turn);
        return u32::cast_from(low) | (u32::cast_from(high) << 16);
    }
    let index = physical(row, k, width, turn);
    if index < input.len() {
        let words = input.as_vectorized().with_vector_size::<Const<2>>();
        return u32::reinterpret(words[index / 2]);
    }
    return 0u32;
}

// One plane per 16x32 tile. Lane 4h+t owns columns 2t and 2t+1 of each
// eight-column piece on rows h and h+8. All lanes issue even for M=1.
// The tile is local to a projection; its status always belongs to the cube.
#[cube]
pub(crate) fn tile(
    left: &[u16],
    right: &[u16],
    out: &mut [f32],
    bad: &mut [u32],
    slot: usize,
    #[comptime] i: usize,
    #[comptime] o: usize,
    #[comptime] dx: bool,
    #[comptime] dw: bool,
) {
    let define!(Bf) = comptime!(ElemType::Float(cubecl::ir::FloatKind::BF16));
    let def = cmma::MmaDefinition::<Bf, Bf, f32>::new(16usize, 8usize, 16usize);
    let reverse = comptime!(dx || dw);
    let (width, n) = comptime!(if reverse { (o, i) } else { (i, o) });
    let m = left.len() / width;
    let rows = if comptime!(dw) { o.runtime() } else { m };
    let depth = if comptime!(dw) { m } else { width.runtime() };
    let lane = ABSOLUTE_POS % 32;
    let h = lane / 4;
    let t = lane % 4;
    let row = slot / (n / 32) * 16 + h;
    let col = slot % (n / 32) * 32;
    let mut sums = Array::<Vector<f32, Const<2>>>::new(8usize);
    for step in 0..depth.div_ceil(16usize) {
        let k = step * 16 + 2 * t;
        let mut a = Array::<Vector<Bf, Const<2>>>::new(4usize);
        #[unroll]
        for p in 0..4usize {
            let word = pair(left, row + 8 * (p % 2), k + 8 * (p / 2), width, dw);
            a[p] = Vector::<Bf, Const<2>>::reinterpret(word);
        }
        #[unroll]
        for j in 0..4usize {
            let mut b = Array::<Vector<Bf, Const<2>>>::new(2usize);
            #[unroll]
            for p in 0..2usize {
                let word = pair(right, col + 8 * j + h, k + 8 * p, i, reverse);
                b[p] = Vector::<Bf, Const<2>>::reinterpret(word);
            }
            let mut c = Array::<Vector<f32, Const<2>>>::new(2usize);
            c[0] = sums[2 * j];
            c[1] = sums[2 * j + 1];
            let d = def.execute(&a, &b, &c);
            sums[2 * j] = d[0];
            sums[2 * j + 1] = d[1];
        }
    }
    #[unroll]
    for p in 0..8usize {
        let y = row + 8 * (p % 2);
        let x = col + 8 * (p / 2) + 2 * t;
        if y < rows {
            #[unroll]
            for e in 0..2usize {
                out[y * n + x + e] = sums[p].extract(e);
            }
        }
    }
    // Count failing lanes: at most 32 per plane.
    let total = count(select(final_check(&sums), 1u32, 0u32), 32usize, 32usize);
    if lane == 0 {
        bad[CUBE_POS] = total;
    }
}

// Any non-finite BF16 operand half makes every sum of its row (A) or
// column (B) in this 16x32 plane non-finite, and a non-finite FP32 sum
// stays so through later MMA steps. One check of each final sum therefore
// flags every plane a per-step operand and sum check would flag; only the
// count of flagged lanes may differ.
#[cube]
fn final_check(sums: &Array<Vector<f32, Const<2>>>) -> bool {
    let mut failed = false;
    #[unroll]
    for k in 0..8usize {
        #[unroll]
        for e in 0..2usize {
            failed = failed || invalid(sums[k].extract(e));
        }
    }
    return failed;
}

// How many of the plane's lanes failed.
#[cube]
fn lanes(failed: bool) -> u32 {
    return plane_ballot(failed).extract(0usize).count_ones();
}

// Two adjacent FP32 results as one word of BF16 halves, rounded to nearest
// even. A pair with a non-finite half is refused and stored as zeros: a
// non-finite FP32 value stays so in BF16, and rounding can overflow.
#[cube]
fn halves(values: Vector<f32, Const<2>>) -> (Vector<u16, Const<2>>, bool) {
    let define!(Bf) = comptime!(ElemType::Float(cubecl::ir::FloatKind::BF16));
    let bits = u32::reinterpret(Vector::<Bf, Const<2>>::cast_from(values));
    let failed = bits & 0x7f80 == 0x7f80 || bits & 0x7f80_0000 == 0x7f80_0000;
    let stored = Vector::<u16, Const<2>>::reinterpret(select(failed, 0u32, bits));
    (stored, failed)
}

// The normal distribution P(t) and the GELU's slope P(t) + t P'(t) for t in
// [-BOUND, BOUND], as 0.5 + t p(s) with s = 2 t² / BOUND² - 1. Minimax fits,
// highest power first, pinned to 0 and 1 at the ends so the tails are exact.
// In FP32 z P(z) is within 2.3e-6 and the slope within 1.3e-5, both far below
// BF16 rounding near one. ff_gelu and ff_gelu_backward keep the erf and
// exponential as the reference.
const BOUND: f32 = 5.0;
const NORMAL: [f32; 12] = [
    -0.001_045_637_2,
    0.003_173_421_6,
    -0.004_005_816,
    0.005_156_513_3,
    -0.010_065_329,
    0.016_879_52,
    -0.023_661_219,
    0.031_365_44,
    -0.040_386_755,
    0.051_524_535,
    -0.070_298_426,
    0.141_363_75,
];
const SLOPE: [f32; 12] = [
    -0.020_557_75,
    0.046_532_16,
    -0.028_129_583,
    0.021_189_488,
    -0.068_079_114,
    0.095_149_174,
    -0.085_499_45,
    0.077_080_58,
    -0.071_519_434,
    0.066_827_1,
    -0.075_123_74,
    0.142_130_57,
];

#[cube]
fn fitted(z: f32, #[comptime] backward: bool) -> f32 {
    let t = z.clamp(-BOUND, BOUND);
    let s = fma(t * t, 2.0 / (BOUND * BOUND), -1.0);
    let mut p = comptime!(if backward { SLOPE[0] } else { NORMAL[0] }).runtime();
    #[unroll]
    for k in 1..12usize {
        let c = comptime!(if backward { SLOPE[k] } else { NORMAL[k] });
        p = fma(p, s, c);
    }
    return t * p + 0.5;
}

// Lane 4h+t owns columns 2t and 2t+1 on rows h and h+8. The slot
// always names a logical 16x32 plane, independent of cube size.
#[cube]
fn cell(slot: usize, #[comptime] n: usize, #[comptime] k: usize) -> usize {
    let lane = ABSOLUTE_POS % 32;
    let y = slot / (n / 32) * 16 + lane / 4 + k / 2 % 2 * 8;
    let x = slot % (n / 32) * 32 + lane % 4 * 2 + k / 4 * 8 + k % 2;
    return y * n + x;
}

// One logical 16x32 plane: four A registers of row group y, eight B
// registers of column group x, one K16 step of each eight-column piece.
#[cube]
fn accumulate(
    lhs: &Array<u32>,
    rhs: &Array<u32>,
    sums: &mut Array<Vector<f32, Const<2>>>,
    #[comptime] y: usize,
    #[comptime] x: usize,
    #[comptime] p: usize,
) {
    let define!(Bf) = comptime!(ElemType::Float(cubecl::ir::FloatKind::BF16));
    let def = cmma::MmaDefinition::<Bf, Bf, f32>::new(16usize, 8usize, 16usize);
    let mut a = Array::<Vector<Bf, Const<2>>>::new(4usize);
    #[unroll]
    for q in 0..4usize {
        a[q] = Vector::<Bf, Const<2>>::reinterpret(lhs[4 * y + q]);
    }
    #[unroll]
    for j in 0..4usize {
        let mut b = Array::<Vector<Bf, Const<2>>>::new(2usize);
        let mut c = Array::<Vector<f32, Const<2>>>::new(2usize);
        #[unroll]
        for q in 0..2usize {
            b[q] = Vector::<Bf, Const<2>>::reinterpret(rhs[8 * x + 2 * j + q]);
            c[q] = sums[8 * p + 2 * j + q];
        }
        let d = def.execute(&a, &b, &c);
        #[unroll]
        for q in 0..2usize {
            sums[8 * p + 2 * j + q] = d[q];
        }
    }
}

// Four warps own a square cube tile in 2x2 warp tiles: 32x32 for 64 and
// 64x64 for 128, as rows of 16x32 logical planes.
fn blocking(size: usize) -> (usize, usize) {
    return (size / 32, size / 64);
}

#[cube]
fn subplane(first: usize, p: usize, #[comptime] across: usize, #[comptime] n: usize) -> usize {
    return first + p / across * (n / 32) + p % across;
}

// Eight rows of an ldmatrix must land in different 16-byte bank groups.
// A 32-element row spans only half a bank period, so adjacent rows share a key.
#[cube]
fn swizzle(at: usize, #[comptime] stride: usize) -> usize {
    let key = if comptime!(stride == 32) {
        at / 64 % 4
    } else {
        at / stride % 8
    };
    return at ^ (key * 8);
}

// M truncates only whole physical rows. Reject them before slicing and
// zero-fill from the aligned base, including unused K16 fragments.
#[cube]
fn panel(
    input: &[u16],
    dst: &mut [u16],
    base: usize,
    k: usize,
    #[comptime] width: usize,
    #[comptime] extent: usize,
    #[comptime] deep: usize,
    #[comptime] turn: bool,
) {
    let (y, x) = if comptime!(turn) {
        (k, base)
    } else {
        (base, k)
    };
    let stride = comptime!(if turn { extent } else { deep });
    let lines = comptime!(extent * deep / 8);
    #[unroll]
    for q in 0..comptime!(lines / UNITS) {
        let at = (ABSOLUTE_POS % UNITS + q * UNITS) * 8;
        let d = swizzle(at, stride);
        let row = y + at / stride;
        if row < input.len() / width {
            let s = row * width + x + at % stride;
            copy_async(&input[s..s + 8], &mut dst[d..d + 8], 8u32);
        } else {
            copy_async_checked(&input[0..0], &mut dst[d..d + 8], 8u32);
        }
    }
}

// Every copy this cube issued has landed and every plane has seen it.
// sm_80 has no scoped mbarrier waits; cp.async.wait_all serves every arch.
#[cube]
pub(crate) fn landed() {
    Barrier::local().commit_copy_async();
    sync_cube();
}

const UNITS: usize = 128;

// Square 64 or 128 cube tiles over K64 panels with two slots. Rows of
// the forward and dX products may tail; dW needs whole tiles. The FP32
// sums are the direct kernel's ascending K16 recurrence, bit for bit.
// A split dW gives each of `splits` equal depth slices its own cubes and
// partial product at out[slice]; ff_wide_sum adds them in slice order.
#[cube(launch, no_contraction)]
pub(crate) fn ff_wide_staged(
    left: &[u16],
    right: &[u16],
    out: &mut [f32],
    bad: &mut [u32],
    #[comptime] i: usize,
    #[comptime] o: usize,
    #[comptime] dx: bool,
    #[comptime] dw: bool,
    #[comptime] size: usize,
    #[comptime] stages: usize,
    #[comptime] splits: usize,
) {
    staged(
        left,
        right,
        bad,
        CUBE_POS,
        ComptimeOption::new_Some(out),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        comptime!((i, o, dx, dw, size, stages, splits, false)),
    );
}

// What becomes of the forward or dX values runs in the epilogue: the cast and
// skip with the arithmetic of ff_cast and ff_skip, the GELU and its reverse
// with the fits above. Failures go to `flags`, laid out as `bad`.
#[cube(launch, no_contraction)]
pub(crate) fn ff_wide_cast(
    left: &[u16],
    right: &[u16],
    out: &mut [u16],
    bad: &mut [u32],
    flags: &mut [u32],
    #[comptime] i: usize,
    #[comptime] o: usize,
    #[comptime] dx: bool,
) {
    staged(
        left,
        right,
        bad,
        CUBE_POS,
        ComptimeOption::new_None(),
        ComptimeOption::new_Some((out, flags)),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        comptime!((i, o, dx, false, 128, 2, 1, false)),
    );
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_wide_skip(
    left: &[u16],
    right: &[u16],
    x: &[u16],
    out: &mut [u16],
    bad: &mut [u32],
    flags: &mut [u32],
    #[comptime] i: usize,
    #[comptime] o: usize,
) {
    staged(
        left,
        right,
        bad,
        CUBE_POS,
        ComptimeOption::new_None(),
        ComptimeOption::new_Some((out, flags)),
        ComptimeOption::new_Some(x),
        ComptimeOption::new_None(),
        comptime!((i, o, false, false, 128, 2, 1, false)),
    );
}

// Z stays in FP32 next to its BF16 activation.
#[cube(launch, no_contraction)]
pub(crate) fn ff_wide_gelu(
    left: &[u16],
    right: &[u16],
    z: &mut [f32],
    activation: &mut [u16],
    bad: &mut [u32],
    flags: &mut [u32],
    #[comptime] i: usize,
    #[comptime] o: usize,
) {
    staged(
        left,
        right,
        bad,
        CUBE_POS,
        ComptimeOption::new_Some(z),
        ComptimeOption::new_Some((activation, flags)),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        comptime!((i, o, false, false, 128, 2, 1, true)),
    );
}

// The product is dA: rebuild the activation from the saved Z and store dZ.
#[cube(launch, no_contraction)]
pub(crate) fn ff_wide_reverse(
    left: &[u16],
    right: &[u16],
    z: &[f32],
    activation: &mut [u16],
    dz: &mut [u16],
    bad: &mut [u32],
    flags: &mut [u32],
    #[comptime] i: usize,
    #[comptime] o: usize,
) {
    staged(
        left,
        right,
        bad,
        CUBE_POS,
        ComptimeOption::new_None(),
        ComptimeOption::new_Some((dz, flags)),
        ComptimeOption::new_None(),
        ComptimeOption::new_Some((z, activation)),
        comptime!((i, o, true, false, 128, 2, 1, false)),
    );
}

#[cube]
pub(crate) fn staged(
    left: &[u16],
    right: &[u16],
    bad: &mut [u32],
    cube: usize,
    mut fp32: ComptimeOption<&mut [f32]>,
    mut bf16: ComptimeOption<(&mut [u16], &mut [u32])>,
    skip: ComptimeOption<&[u16]>,
    mut saved: ComptimeOption<(&[f32], &mut [u16])>,
    #[comptime] shape: (usize, usize, bool, bool, usize, usize, usize, bool),
) {
    let (i, o, dx, dw, size, stages, splits, activate) = comptime!(shape);
    comptime!(assert_eq!(
        stages, 2,
        "landed() barrier requires 2-slot double buffering"
    ));
    let define!(Bf) = comptime!(ElemType::Float(cubecl::ir::FloatKind::BF16));
    let def = cmma::MmaDefinition::<Bf, Bf, f32>::new(16usize, 8usize, 16usize);
    let reverse = comptime!(dx || dw);
    let (width, n) = comptime!(if reverse { (o, i) } else { (i, o) });
    let m = left.len() / width;
    let rows = if comptime!(dw) { o.runtime() } else { m };
    let depth = if comptime!(dw) {
        m / splits
    } else {
        width.runtime()
    };
    let tiles = rows.div_ceil(size) * (n / size);
    let slice = cube / tiles;
    let base = slice * depth;
    let top = cube % tiles / (n / size) * size;
    let left_col = cube % (n / size) * size;
    let (down, across) = comptime!(blocking(size));
    let plane = ABSOLUTE_POS % UNITS / 32;
    let row = plane / 2 * (16 * down);
    let col = plane % 2 * (32 * across);
    let lane = ABSOLUTE_POS % 32;
    // A panel K64 deep halves the barriers and fills whole cache lines; a width
    // of 32 takes one K32 panel.
    let deep = comptime!(if width.is_multiple_of(64) { 64 } else { 32 });
    let a_stride = comptime!(if dw { size } else { deep });
    let b_stride = comptime!(if reverse { size } else { deep });
    let span = comptime!(2 * size * deep);
    let mut stage = Shared::<[u16]>::new_aligned_slice(stages * span, 16usize);
    let mut sums = Array::<Vector<f32, Const<2>>>::new(8 * down * across);
    let steps = depth.div_ceil(deep);
    for next in 0..steps + (stages - 1) {
        if next < steps {
            let dst = next % stages * span;
            let mid = dst + size * deep;
            let k = base + next * deep;
            let a = &mut stage[dst..mid];
            panel(left, a, top, k, width, size, deep, dw);
            let b = &mut stage[mid..dst + span];
            panel(right, b, left_col, k, i, size, deep, reverse);
        }
        if next >= stages - 1 {
            let src = (next + 1) % stages * span;
            for part in 0..deep / 16 {
                // A dW tail may not need every K16 of the last panel.
                if (next + 1 - stages) * deep + 16 * part < depth {
                    let mut lhs = Array::<u32>::new(4 * down);
                    let mut rhs = Array::<u32>::new(8 * across);
                    #[unroll]
                    for y in 0..down {
                        let origin = physical(
                            row + y * 16 + lane / 8 % 2 * 8,
                            part * 16 + lane / 16 * 8,
                            a_stride,
                            dw,
                        );
                        let a = src + swizzle(origin + lane % 8 * a_stride, a_stride);
                        let words = def.load_matrix::<u16, Const<2>>(
                            &stage[a..a + 8],
                            cmma::MatrixIdent::A,
                            4usize,
                            dw,
                        );
                        #[unroll]
                        for p in 0..4usize {
                            lhs[4 * y + p] = u32::reinterpret(words[p]);
                        }
                    }
                    // x4 pairs two successive B columns of 8x8 matrices. Each
                    // column group's B registers feed its planes at once.
                    #[unroll]
                    for x in 0..across {
                        #[unroll]
                        for l in 0..2usize {
                            let j = comptime!(2 * x + l);
                            let column = col + 16 * j + lane / 16 * 8;
                            let origin =
                                physical(column, part * 16 + lane / 8 % 2 * 8, b_stride, reverse);
                            let b =
                                src + size * deep + swizzle(origin + lane % 8 * b_stride, b_stride);
                            let words = def.load_matrix::<u16, Const<2>>(
                                &stage[b..b + 8],
                                cmma::MatrixIdent::B,
                                4usize,
                                reverse,
                            );
                            #[unroll]
                            for p in 0..4usize {
                                rhs[4 * j + p] = u32::reinterpret(words[p]);
                            }
                        }
                        #[unroll]
                        for y in 0..down {
                            accumulate(&lhs, &rhs, &mut sums, y, x, comptime!(y * across + x));
                        }
                    }
                }
            }
        }
        if next < steps + (stages - 2) {
            landed();
        }
    }
    let first = (top + row) / 16 * (n / 32) + (left_col + col) / 32;
    let planes = rows.div_ceil(16usize) * (n / 32);
    let offset = slice * rows * n;
    let limit = offset + rows * n;
    // A loop keeps the epilogue's code small: unrolled over the planes it
    // outgrows the instruction cache. Each turn stores the first plane's sums
    // and moves the rest down, so the sums stay in registers.
    for p in 0..down * across {
        let slot = subplane(first, p, across, n);
        // Reading every pair before the first store lets the loads overlap.
        let mut inputs = Array::<Vector<u16, Const<2>>>::new(8usize);
        let mut inner = Array::<Vector<f32, Const<2>>>::new(8usize);
        #[unroll]
        for q in 0..8usize {
            // A tail's lanes read the last pair and drop it.
            let at = (offset + cell(slot, n, 2 * q)).min(limit - 2) / 2;
            #[comptime]
            match skip {
                ComptimeOption::Some(x) => {
                    inputs[q] = x.as_vectorized().with_vector_size::<Const<2>>()[at];
                }
                ComptimeOption::None => {}
            }
            #[comptime]
            match &saved {
                ComptimeOption::Some((z, _)) => {
                    inner[q] = z.as_vectorized().with_vector_size::<Const<2>>()[at];
                }
                ComptimeOption::None => {}
            }
        }
        let mut rejected = false;
        #[unroll]
        for q in 0..8usize {
            // Each pair is one aligned word: adjacent columns from an
            // even column. dW tiles are whole; only F and dX rows tail.
            let at = offset + cell(slot, n, 2 * q);
            if at < limit {
                let values = sums[q];
                #[comptime]
                match &mut fp32 {
                    ComptimeOption::Some(out) => {
                        let pairs = out.as_vectorized_mut().with_vector_size_mut::<Const<2>>();
                        pairs[at / 2] = values;
                    }
                    ComptimeOption::None => {}
                }
                #[comptime]
                match &mut bf16 {
                    ComptimeOption::Some((out, _)) => {
                        let mut results = values;
                        #[comptime]
                        match skip {
                            ComptimeOption::Some(_) => {
                                let x = inputs[q];
                                #[unroll]
                                for e in 0..2usize {
                                    results.insert(e, add(widen(x.extract(e)), values.extract(e)));
                                }
                            }
                            ComptimeOption::None => {}
                        }
                        if comptime!(activate) {
                            #[unroll]
                            for e in 0..2usize {
                                let v = values.extract(e);
                                results.insert(e, v * fitted(v, false));
                            }
                        }
                        #[comptime]
                        match &mut saved {
                            ComptimeOption::Some((_, activation)) => {
                                let mut forward = Vector::<f32, Const<2>>::empty();
                                #[unroll]
                                for e in 0..2usize {
                                    let x = inner[q].extract(e);
                                    forward.insert(e, x * fitted(x, false));
                                    results.insert(e, values.extract(e) * fitted(x, true));
                                }
                                let (bits, failed) = halves(forward);
                                let pairs = activation
                                    .as_vectorized_mut()
                                    .with_vector_size_mut::<Const<2>>();
                                pairs[at / 2] = bits;
                                rejected = rejected || failed;
                            }
                            ComptimeOption::None => {}
                        }
                        let (bits, failed) = halves(results);
                        let pairs = out.as_vectorized_mut().with_vector_size_mut::<Const<2>>();
                        pairs[at / 2] = bits;
                        rejected = rejected || failed;
                    }
                    ComptimeOption::None => {}
                }
            }
        }
        let total = lanes(final_check(&sums));
        let failures = lanes(rejected);
        if lane == 0 && slot < planes {
            bad[slice * planes + slot] = total;
            #[comptime]
            match &mut bf16 {
                ComptimeOption::Some((_, flags)) => {
                    flags[slot] = failures;
                }
                ComptimeOption::None => {}
            }
        }
        #[unroll]
        for q in 0..comptime!(8 * (down * across - 1)) {
            sums[q] = sums[q + 8];
        }
    }
}

// The split dW partials of one cell, added in slice order.
#[cube(launch, no_contraction)]
pub(crate) fn ff_wide_sum(parts: &[f32], out: &mut [f32], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    let n = out.len();
    let mut sum = parts[i];
    for s in 1..parts.len() / n {
        sum += parts[s * n + i];
    }
    out[i] = sum;
    report(invalid(sum), bad, UNITS);
}

// The direct product, one plane per 16x32 tile, is the bit-exact
// reference for the staged kernel.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    #[cube(launch, no_contraction)]
    pub(crate) fn ff_wide(
        left: &[u16],
        right: &[u16],
        out: &mut [f32],
        bad: &mut [u32],
        #[comptime] i: usize,
        #[comptime] o: usize,
        #[comptime] dx: bool,
        #[comptime] dw: bool,
    ) {
        tile(left, right, out, bad, CUBE_POS, i, o, dx, dw);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{self, BUFFER};
    use cubecl::ir::dialect::matrix::MmaManualOp;
    use cubecl::ir::prelude::Op;
    use cubecl::ir::rewrite::visit_all_ops_of_type;

    fn terms(
        input: &[u16],
        width: usize,
        turn: bool,
        rows: [usize; 2],
        depth: [usize; 2],
    ) -> [[f32; 2]; 2] {
        return rows.map(|row| {
            depth.map(|k| {
                let bits = operand(input, row, k, width, turn);
                f32::from_bits(u32::from(bits) << 16)
            })
        });
    }

    #[test]
    fn gathers_wide() {
        // The only nonzero terms straddle depth, row and column tile boundaries.
        let mut x = [0; 17 * 128];
        let mut w = [0; 256 * 128];
        let mut g = [0; 17 * 256];
        x[15] = 0x4000; // 2
        x[16 * 128 + 15] = 0xbf80; // -1
        x[16 * 128 + 16] = 0x4040; // 3
        w[31 * 128 + 15] = 0x4080; // 4
        w[31 * 128 + 16] = 0xc000; // -2
        w[32 * 128 + 15] = 0x3f80; // 1
        w[32 * 128 + 16] = 0x40a0; // 5
        g[31] = 0x4040; // 3
        g[32] = 0xc000; // -2
        g[16 * 256 + 31] = 0xbf80; // -1
        g[16 * 256 + 32] = 0x4080; // 4

        let m = [0, 16];
        let i = [15, 16];
        let o = [31, 32];
        let x_rows = terms(&x, 128, false, m, i);
        let w_rows = terms(&w, 128, false, o, i);
        let g_rows = terms(&g, 256, false, m, o);
        let w_cols = terms(&w, 128, true, i, o);
        let g_cols = terms(&g, 256, true, o, m);
        let x_cols = terms(&x, 128, true, i, m);
        let g_one = terms(&g[..256], 256, true, o, [0, 1]);
        let x_one = terms(&x[..128], 128, true, i, [0, 1]);
        // Small integer products and sums are exact. Check gathers, not MMA execution.
        for (case, [[a, b], [c, d]], [[e, f], [h, j]], expected) in [
            ("Y", x_rows, w_rows, [8.0, 2.0, -10.0, 14.0]),
            ("dX", g_rows, w_cols, [10.0, -16.0, 0.0, 22.0]),
            ("dW", g_cols, x_cols, [7.0, -3.0, -8.0, 12.0]),
            ("dW M=1", g_one, x_one, [6.0, 0.0, -4.0, 0.0]),
        ] {
            let dots = [a * e + b * f, a * h + b * j, c * e + d * f, c * h + d * j];
            assert_eq!(dots.map(f32::to_bits), expected.map(f32::to_bits), "{case}");
        }
        assert_eq!(operand(&x, 17, 15, 128, false), 0);
        assert_eq!(operand(&g, 31, 17, 256, true), 0);
    }

    #[test]
    fn fits_gelu() {
        // As `fitted` on the device: Horner with fused steps in FP32.
        let fit = |z: f32, c: [f32; 12]| {
            let t = z.clamp(-BOUND, BOUND);
            let s = (t * t).mul_add(2.0 / (BOUND * BOUND), -1.0);
            return t * c.into_iter().reduce(|p, c| p.mul_add(s, c)).unwrap() + 0.5;
        };
        // P(z) and P(z) + z P'(z) of the standard normal, in FP32.
        for (z, p, slope) in [
            (0.5, 0.691_462_5, 0.867_495_1),
            (1.0, 0.841_344_8, 1.083_315_5),
            (2.0, 0.977_249_9, 1.085_231_8),
            (3.0, 0.998_650_1, 1.011_945_6),
            (4.0, 0.999_968_35, 1.000_503_7),
        ] {
            assert!(((fit(z, NORMAL) - p) * z).abs() < 3e-6, "{z}");
            assert!(((fit(-z, NORMAL) - (1.0 - p)) * z).abs() < 3e-6, "-{z}");
            assert!((fit(z, SLOPE) - slope).abs() < 1.5e-5, "{z}");
            assert!((fit(-z, SLOPE) - (1.0 - slope)).abs() < 1.5e-5, "-{z}");
        }
        for c in [NORMAL, SLOPE] {
            let ends = [-1e30, -5.0, 0.0, 5.0, 1e30].map(|z| fit(z, c));
            assert_eq!(ends, [0.0, 0.0, 0.5, 1.0, 1.0]);
        }
    }

    #[test]
    fn swizzled_panels() {
        // At M=17 the last warp along N=128 owns two full planes and two
        // one-row tails of its 64x64 tile. Its second warp row is absent.
        let (_, across) = blocking(128);
        assert_eq!(
            [0, 1, 2, 3].map(|p| subplane(2, p, across, 128)),
            [2, 3, 6, 7]
        );
        // For a fixed column, eight rows visit all eight bank groups once.
        for stride in [32usize, 64, 128] {
            let mut banks = [false; 8];
            for row in 0usize..8 {
                let end = row.strict_add(1).strict_mul(stride);
                let start = end.strict_sub(8);
                let at = swizzle(start, stride);
                assert_eq!(at / stride, row, "{stride} {row}");
                assert_eq!(swizzle(at, stride), start, "{stride} {row}");
                banks[at / 8 % 8] = true;
            }
            assert_eq!(banks, [true; 8], "{stride}");
        }
    }

    // The trainer's staged forms: 128 squares, 64 for a dW they don't divide,
    // split into depth slices when the dW grid is small.
    const STAGED: [(usize, usize, bool, bool, usize, usize, usize); 9] = [
        (256, 256, false, false, 128, 2, 1),
        (256, 256, true, false, 128, 2, 1),
        (256, 256, false, true, 128, 2, 1),
        (1024, 2048, false, false, 128, 2, 1),
        (2048, 1024, true, false, 128, 2, 1),
        (1024, 2048, false, true, 128, 2, 8),
        (1024, 1024, false, true, 128, 2, 16),
        (64, 256, false, true, 64, 2, 16),
        (512, 32, true, false, 128, 2, 1),
    ];

    fn staged(case: (usize, usize, bool, bool, usize, usize, usize)) -> KernelDefinition {
        let (i, o, dx, dw, size, stages, splits) = case;
        let (settings, device, target) = test_support::setup(128);
        let kernel = ff_wide_staged::FfWideStaged::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, i, o, dx, dw, size, stages,
            splits,
        );
        return define_kernel(&kernel).unwrap();
    }

    #[test]
    fn expands_wide() {
        for case in STAGED {
            let id = format!("{case:?}");
            let scope = staged(case).body;
            let errors = scope.pop_errors();
            assert!(errors.is_empty(), "{id}: {errors:?}");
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
            assert!(found, "{id}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_wide_to_sm120() {
        use BufferIOAttr::{ReadOnly, WriteOnly};
        for case in STAGED {
            println!("ff_wide_staged {case:?}");
            test_support::compile(staged(case), &[ReadOnly, ReadOnly, WriteOnly, WriteOnly]);
        }
        let (i, o) = (1024usize, 1536usize);
        let (settings, device, target) = test_support::setup(128);
        let kernel = ff_wide_cast::FfWideCast::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, i, o, false,
        );
        test_support::compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly],
        );
        let (settings, device, target) = test_support::setup(128);
        let kernel = ff_wide_skip::FfWideSkip::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, i, o,
        );
        test_support::compile(
            define_kernel(&kernel).unwrap(),
            &[
                ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly,
            ],
        );
        let (settings, device, target) = test_support::setup(128);
        let kernel = ff_wide_gelu::FfWideGelu::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, i, o,
        );
        test_support::compile(
            define_kernel(&kernel).unwrap(),
            &[
                ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly, WriteOnly,
            ],
        );
        let (settings, device, target) = test_support::setup(128);
        let kernel = ff_wide_reverse::FfWideReverse::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, i, o,
        );
        test_support::compile(
            define_kernel(&kernel).unwrap(),
            &[
                ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly, WriteOnly,
            ],
        );
    }
}
