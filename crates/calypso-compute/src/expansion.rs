use cubecl::prelude::*;
use cubecl::{e2m1x2, e4m3};

const TILE: usize = 64;
const PLANE: usize = 32;
const GROUP: usize = 16;
const REDUCE: usize = 256;
const UNITS: usize = 128;

// One 64x64 tile per cube, four planes in row-major order. Each plane owns
// two groups of 16 rows by four groups of 8 columns; lane 4h+t serves two
// adjacent columns on each of rows h and h+8 in each group pair.
#[cube(launch, no_contraction)]
fn ff_product(
    left: &[u32],
    ls: &[Vector<u8, Const<4>>],
    right: &[u32],
    rs: &[Vector<u8, Const<4>>],
    pair: &[f32],
    out: &mut [f32],
    bad: &mut [u32],
    #[comptime] depth: usize,
    #[comptime] n: usize,
) {
    let plane = ABSOLUTE_POS / PLANE;
    let lane = ABSOLUTE_POS % PLANE;
    let h = lane / 4;
    let t = lane % 4;
    let board = CUBE_POS / (n / TILE);
    let row = board * TILE + (plane % 4 / 2) * 32 + h;
    let col = CUBE_POS % (n / TILE) * TILE + (plane % 2) * 32;
    let def = cmma::MmaDefinition::<e2m1x2, e2m1x2, f32>::new_scaled::<e4m3>(
        16usize, 8usize, 64usize, 4usize,
    );
    let mut sums = Array::<Vector<f32, Const<2>>>::new(16usize);
    for step in 0..depth / 64 {
        // Eight code words and one four-byte scale vector per K64 row.
        // The low pair of lanes in each quartet supplies A scales, the first B.
        let mut rows = Array::<Vector<e2m1x2, Const<4>>>::new(8usize);
        let mut cols = Array::<Vector<e2m1x2, Const<4>>>::new(8usize);
        let mut sa = Array::<Vector<e4m3, Const<4>>>::new(2usize);
        let mut sb = Array::<Vector<e4m3, Const<4>>>::new(4usize);
        #[unroll]
        for m in 0..2usize {
            let base = row + 16 * m;
            let z = (base + 8 * (t % 2)) * (depth / 64) + step;
            sa[m] = Vector::<e4m3, Const<4>>::reinterpret(ls[z]);
            #[unroll]
            for a in 0..4usize {
                let z = (base + 8 * (a % 2)) * (depth / 64) + step;
                let word = left[8 * z + t + 4 * (a / 2)];
                rows[4 * m + a] = Vector::<e2m1x2, Const<4>>::reinterpret(word);
            }
        }
        #[unroll]
        for j in 0..4usize {
            let z = (col + 8 * j + h) * (depth / 64) + step;
            sb[j] = Vector::<e4m3, Const<4>>::reinterpret(rs[z]);
            #[unroll]
            for b in 0..2usize {
                let word = right[8 * z + t + 4 * b];
                cols[2 * j + b] = Vector::<e2m1x2, Const<4>>::reinterpret(word);
            }
        }
        #[unroll]
        for m in 0..2usize {
            let mut a = Array::<Vector<e2m1x2, Const<4>>>::new(4usize);
            a[0] = rows[4 * m];
            a[1] = rows[4 * m + 1];
            a[2] = rows[4 * m + 2];
            a[3] = rows[4 * m + 3];
            #[unroll]
            for j in 0..4usize {
                let offset = 8 * m + 2 * j;
                let mut b = Array::<Vector<e2m1x2, Const<4>>>::new(2usize);
                let mut c = Array::<Vector<f32, Const<2>>>::new(2usize);
                b[0] = cols[2 * j];
                b[1] = cols[2 * j + 1];
                c[0] = sums[offset];
                c[1] = sums[offset + 1];
                let d = def.execute_scaled(&a, &b, &c, sa[m], sb[j]);
                sums[offset] = d[0];
                sums[offset + 1] = d[1];
            }
        }
    }
    let r1 = pair[2 * board];
    let r2 = pair[2 * board + 1];
    let mut failures = 0u32;
    #[unroll]
    for i in 0..16usize {
        let y = row + (i / 8) * 16 + (i % 2) * 8;
        let x = col + (i % 8 / 2) * 8 + 2 * t;
        #[unroll]
        for j in 0..2usize {
            let value = restore(sums[i].extract(j), r1, r2);
            let failed = invalid(value);
            failures += select(failed, 1u32, 0u32);
            out[y * n + x + j] = select(failed, 0.0, value);
        }
    }
    let total = count(failures, UNITS, PLANE);
    if lane == 0 {
        bad[plane] = total;
    }
}

#[cube(launch, no_contraction)]
fn ff_factors(left_g: &[f32], right_g: &[f32], pair: &mut [f32]) {
    let r = ABSOLUTE_POS;
    if r < left_g.len() {
        balance(
            left_g[r],
            right_g[r % right_g.len()],
            &mut pair[2 * r..2 * r + 2],
        );
    }
}

// Both g are positive normals. Redistribute only powers of two so neither
// multiply loses range that the other factor could have restored.
#[cube]
fn balance(a: f32, b: f32, pair: &mut [f32]) {
    let total = (a.to_bits() >> 23) + (b.to_bits() >> 23);
    let half = total >> 1;
    pair[0] = inverse(a, half);
    pair[1] = inverse(b, total - half);
}

#[cube]
fn inverse(g: f32, exponent: u32) -> f32 {
    return 1.0 / f32::from_bits((g.to_bits() & 0x007f_ffff) | (exponent << 23));
}

#[cube]
fn restore(sum: f32, r1: f32, r2: f32) -> f32 {
    return (sum * r1) * r2;
}

#[cube]
fn invalid(value: f32) -> bool {
    return (value.to_bits() & 0x7fff_ffff) >= 0x7f80_0000;
}

#[cube]
fn outer(maximum: f32) -> f32 {
    // Floor the actual divisor: a speculative divide by the predecessor overflows.
    let threshold = 2688.0f32 / f32::MAX;
    let quotient = 2688.0 / maximum.max(threshold);
    let scaled = select(maximum < threshold, f32::MAX, quotient);
    return select(maximum.to_bits() == 0, 1.0f32, scaled);
}

#[cube]
fn local_scale(maximum: f32, g: f32) -> f32 {
    return (maximum * g / 6.0).min(448.0);
}

#[cube]
fn encode(x: f32, g: f32, s: f32, counts: &mut [u32]) -> u32 {
    let mut code = 0u32;
    if s > 0.0 {
        let v = x.abs() * g / s;
        counts[1] += select(v > 6.0, 1u32, 0u32);
        let z = v.min(6.0);
        let mut k = select(z < 0.5, 0u32, 1u32);
        let mut p = 2.0 * z - select(z < 0.5, 0.0, 1.0);
        if z >= 1.0 {
            // Exponent and high fraction bit give the lower code 2..7.
            // Remaining bits give the exact distance to the next level in grid units.
            let bits = z.to_bits();
            k = (bits >> 22) - 252;
            p = f32::from_bits(0x3f80_0000 | ((bits & 0x003f_ffff) << 1)) - 1.0;
        }
        let high = p > 0.5 || (p.to_bits() == 0x3f00_0000 && k & 1 != 0);
        code = ((x.to_bits() >> 28) & 8) | (k + select(high, 1u32, 0u32));
    }
    if x.abs() > 0.0 && code & 7 == 0 {
        counts[0] += 1;
    }
    return code;
}

#[cube]
fn widen(bits: u16) -> f32 {
    return f32::from_bits(u32::cast_from(bits) << 16);
}

// Every unit publishes before any leader reads, even on invalid rows and tails.
// The same barrier publishes the maxima in ff_scan.
#[cube]
fn count(value: u32, #[comptime] units: usize, #[comptime] span: usize) -> u32 {
    let unit = ABSOLUTE_POS % units;
    let mut slots = Shared::<[u32]>::new_slice(units);
    slots[unit] = value;
    sync_cube();
    let start = unit / span * span;
    let mut total = 0u32;
    if unit == start {
        for i in 0..span {
            total += slots[start + i];
        }
    }
    return total;
}

#[cube]
fn peak(slots: &[f32]) -> f32 {
    let mut maximum = 0.0f32;
    let mut i = 0usize;
    while i < slots.len() {
        maximum = maximum.max(slots[i]);
        i += 1;
    }
    return maximum;
}

// A scan covers one whole weight matrix or one real board, never a batch maximum.
#[cube(launch, no_contraction)]
fn ff_scan(input: &[u16], g: &mut [f32], bad: &mut [u32]) {
    let unit = ABSOLUTE_POS % REDUCE;
    let groups = input.len() / g.len() / GROUP;
    let mut maximum = 0.0f32;
    let mut failures = 0u32;
    for step in 0..groups / REDUCE {
        let group = CUBE_POS * groups + step * REDUCE + unit;
        for j in 0..GROUP {
            let value = widen(input[group * GROUP + j]);
            if invalid(value) {
                failures += 1;
            } else {
                maximum = maximum.max(value.abs());
            }
        }
    }
    let mut maxima = Shared::<[f32]>::new_slice(REDUCE);
    maxima[unit] = maximum;
    let total = count(failures, REDUCE, REDUCE);
    if unit == 0 {
        let result = peak(maxima.as_slice());
        bad[CUBE_POS] = total;
        g[CUBE_POS] = outer(select(total == 0, result, 0.0));
    }
}

// Fold one or two independent count fields, each bounded by 2^30 elements.
#[cube(launch, no_contraction)]
fn ff_totals(input: &[u32], out: &mut [u32], #[comptime] fields: usize) {
    let chunks = out.len() / fields;
    let length = input.len() / fields;
    let field = CUBE_POS / chunks;
    let chunk = CUBE_POS % chunks;
    let unit = ABSOLUTE_POS % REDUCE;
    let mut value = 0u32;
    for i in 0..16usize {
        let index = (chunk * 16 + i) * REDUCE + unit;
        if index < length {
            value += input[field * length + index];
        }
    }
    let total = count(value, REDUCE, REDUCE);
    if unit == 0 {
        out[CUBE_POS] = total;
    }
}

#[cube]
fn load(input: &[u16], group: usize, values: &mut [f32]) -> f32 {
    let mut maximum = 0.0f32;
    for i in 0..GROUP {
        let x = widen(input[group * GROUP + i]);
        values[i] = x;
        maximum = maximum.max(x.abs());
    }
    return maximum;
}

#[cube]
fn pack(
    values: &[f32],
    maximum: f32,
    g: f32,
    valid: bool,
    group: usize,
    codes: &mut [u32],
    scales: &mut [u8],
    counts: &mut [u32],
) {
    let mut byte = 0u8;
    let mut s = 0.0f32;
    if valid {
        let scale = e4m3::cast_from(local_scale(maximum, g));
        byte = scale.to_bits();
        s = f32::cast_from(scale);
    }
    scales[group] = byte;
    for word in 0..2usize {
        let mut bits = 0u32;
        if valid {
            for i in 0..8usize {
                let code = encode(values[word * 8 + i], g, s, counts);
                bits |= code << (4 * u32::cast_from(i));
            }
        }
        codes[group * 2 + word] = bits;
    }
}

#[cube]
fn publish(local: &[u32], counts: &mut [u32], #[comptime] units: usize) {
    let unit = ABSOLUTE_POS % units;
    let mut low = Shared::<[u32]>::new_slice(units);
    let mut high = Shared::<[u32]>::new_slice(units);
    low[unit] = local[0];
    high[unit] = local[1];
    sync_cube();
    let lane = unit % PLANE;
    if lane == 0 {
        let mut underflow = 0u32;
        let mut clipped = 0u32;
        for i in 0..PLANE {
            underflow += low[unit + i];
            clipped += high[unit + i];
        }
        let plane = ABSOLUTE_POS / PLANE;
        counts[plane] = underflow;
        counts[counts.len() / 2 + plane] = clipped;
    }
}

#[cube(launch, no_contraction)]
fn ff_inputs(
    input: &[u16],
    g: &[f32],
    bad: &[u32],
    codes: &mut [u32],
    scales: &mut [u8],
    counts: &mut [u32],
) {
    let group = ABSOLUTE_POS;
    let board = group / (input.len() / g.len() / GROUP);
    let valid = bad[board] == 0;
    let mut values = Array::<f32>::new(GROUP);
    let mut local = Array::<u32>::new(2usize);
    let mut maximum = 0.0f32;
    if valid {
        maximum = load(input, group, values.as_mut_slice());
    }
    pack(
        values.as_slice(),
        maximum,
        g[board],
        valid,
        group,
        codes,
        scales,
        local.as_mut_slice(),
    );
    publish(local.as_slice(), counts, UNITS);
}

#[cube(launch, no_contraction)]
fn ff_weights(
    input: &[u16],
    g: &[f32],
    bad: &[u32],
    codes: &mut [u32],
    scales: &mut [u8],
    counts: &mut [u32],
    #[comptime] i: usize,
) {
    // A plane shares one scale across all 16 rows of this 16x16 square.
    let lane = ABSOLUTE_POS % PLANE;
    let tiles = i / GROUP;
    let group = (CUBE_POS / tiles * GROUP + lane) * tiles + CUBE_POS % tiles;
    let valid = bad[0] == 0;
    let mut values = Array::<f32>::new(GROUP);
    let mut local = Array::<u32>::new(2usize);
    let mut maximum = 0.0f32;
    if valid && lane < GROUP {
        maximum = load(input, group, values.as_mut_slice());
    }
    let mut maxima = Shared::<[f32]>::new_slice(PLANE);
    maxima[lane] = maximum;
    sync_cube();
    if lane == 0 {
        // The only reader of the original slots finishes before replacing slot zero.
        let result = peak(maxima.as_slice());
        maxima[0] = result;
    }
    sync_cube();
    if lane < GROUP {
        pack(
            values.as_slice(),
            maxima[0],
            g[0],
            valid,
            group,
            codes,
            scales,
            local.as_mut_slice(),
        );
    }
    publish(local.as_slice(), counts, PLANE);
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "cuda")]
    use crate::test_support::compile;
    use crate::test_support::{BUFFER, setup};
    #[cfg(feature = "cuda")]
    use BufferIOAttr::{ReadOnly, WriteOnly};
    use cubecl::ir::dialect::matrix::MmaManualScaledOp;
    use cubecl::ir::prelude::Op;
    use cubecl::ir::rewrite::visit_all_ops_of_type;

    #[test]
    fn scales_and_codes() {
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(invalid(x), "{x}");
        }
        for bits in [0, 0x8000_0000, 0x0001_0000, 0x7f7f_0000, 0xff7f_0000] {
            assert!(!invalid(f32::from_bits(bits)), "{bits:x}");
        }
        let threshold = f32::from_bits(0x0528_0001);
        assert_eq!(outer(0.0).to_bits(), 1.0f32.to_bits());
        assert_eq!(outer(threshold.next_down()).to_bits(), f32::MAX.to_bits());
        assert_eq!(outer(threshold).to_bits(), 0x7f7f_fffe);
        let g = outer(448.0);
        for (a, byte) in [
            (1.0 / 1024.0, 0),
            (3.0 / 1024.0, 2),
            (15.0 / 1024.0, 8),
            (17.0, 88),
            (19.0, 90),
            (432.0, 126),
        ] {
            let scale = e4m3::from_f32(local_scale(a, g));
            assert_eq!(scale.to_bits(), byte, "{a}");
        }
        for (tie, lower, even) in [
            (0.25f32, 0u32, 0),
            (0.75, 1, 2),
            (1.25, 2, 2),
            (1.75, 3, 4),
            (2.5, 4, 4),
            (3.5, 5, 6),
            (5.0, 6, 6),
        ] {
            for (x, code) in [
                (tie.next_down(), lower),
                (tie, even),
                (tie.next_up(), lower.strict_add(1)),
            ] {
                assert_eq!(encode(x, 1.0, 1.0, &mut [0; 2]), code, "{x}");
                assert_eq!(encode(-x, 1.0, 1.0, &mut [0; 2]), code | 8, "-{x}");
            }
        }
        for (x, scale, code, counts) in [
            (0.0, 0.0, 0, [0, 0]),
            (-0.0, 16.0, 8, [0, 0]),
            (-1.0, 0.0, 0, [1, 0]),
            (-0.5, 16.0, 8, [1, 0]),
            (16.0, 16.0, 7, [0, 0]),
            (17.0, 16.0, 7, [0, 1]), // 17*6/16 = 6.375 before clipping.
        ] {
            let mut actual = [0; 2];
            assert_eq!(encode(x, g, scale, &mut actual), code, "{x} {scale}");
            assert_eq!(actual, counts, "{x} {scale}");
        }
        // Multiplying by the rounded reciprocal of 28 would round up to the tie at 1.75.
        let g = outer(1.078_125);
        let s = e4m3::from_f32(local_scale(69.0 / 1024.0, g)).to_f32();
        assert_eq!(s.to_bits(), 28.0f32.to_bits());
        assert_eq!(encode(161.0 / 8192.0, g, s, &mut [0; 2]), 3);
    }

    #[test]
    fn restores_separately() {
        let sum = 64.0 * 2688.0 * 2688.0;
        let tiny = f32::from_bits(0x1e80_0000); // 2^-66
        let large = f32::from_bits(0x7f00_0000); // 2^127
        let small = f32::from_bits(0x0580_0000); // 2^-116
        for (a, b, subtotal, bits) in [
            (tiny, tiny, sum, f32::MIN_POSITIVE.to_bits()),
            (large, small, sum, 131_072.0f32.to_bits()),
            (large, small, 1.0 / 65_536.0, 0x3194_9b93),
            (large, large, sum, f32::INFINITY.to_bits()),
        ] {
            for (x, y) in [(a, b), (b, a)] {
                let mut pair = [0.0; 2];
                balance(outer(x), outer(y), &mut pair);
                let value = restore(subtotal, pair[0], pair[1]);
                assert_eq!(value.to_bits(), bits, "{x} {y} {subtotal}");
                assert_eq!(
                    invalid(value),
                    bits == f32::INFINITY.to_bits(),
                    "{x} {y} {subtotal}"
                );
            }
        }
    }

    const PRODUCTS: [(usize, usize); 2] = [(256, 512), (1024, 2048)];

    fn product(depth: usize, n: usize) -> KernelDefinition {
        let (settings, device, target) = setup(128);
        let kernel = ff_product::FfProduct::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            depth, n,
        );
        return define_kernel(&kernel).unwrap();
    }

    #[test]
    fn expands_products() {
        for (depth, n) in PRODUCTS {
            let scope = product(depth, n).body;
            let errors = scope.pop_errors();
            assert!(errors.is_empty(), "{depth} {n}: {errors:?}");
            let module = scope.state().module.get_operation();
            let mut found = false;
            visit_all_ops_of_type::<MmaManualScaledOp, _>(
                scope.ctx(),
                &mut found,
                module,
                |ctx, f, op| {
                    let shape = op.shape(ctx);
                    assert_eq!(
                        (shape.m, shape.n, shape.k, op.scales_factor(ctx).0),
                        (16, 8, 64, 4)
                    );
                    *f = true;
                },
            );
            assert!(found, "{depth} {n}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_products_to_sm120() {
        for (depth, n) in PRODUCTS {
            println!("ff_product depth={depth} n={n}");
            compile(
                product(depth, n),
                &[
                    ReadOnly, ReadOnly, ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly,
                ],
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_packs_to_sm120() {
        let (settings, device, target) = setup(256);
        let scan = ff_scan::FfScan::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&scan).unwrap(),
            &[ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(128);
        let inputs = ff_inputs::FfInputs::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        let packing = [
            ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly,
        ];
        compile(define_kernel(&inputs).unwrap(), &packing);
        for i in [256, 1024] {
            let (settings, device, target) = setup(32);
            let weights = ff_weights::FfWeights::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, i,
            );
            println!("ff_weights i={i}");
            compile(define_kernel(&weights).unwrap(), &packing);
        }
        let (settings, device, target) = setup(128);
        let factors = ff_factors::FfFactors::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&factors).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly],
        );
        for fields in [1, 2] {
            let (settings, device, target) = setup(256);
            let totals = ff_totals::FfTotals::new(settings, device, target, BUFFER, BUFFER, fields);
            println!("ff_totals fields={fields}");
            compile(define_kernel(&totals).unwrap(), &[ReadOnly, WriteOnly]);
        }
    }
}
