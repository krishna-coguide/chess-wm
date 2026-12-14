use crate::expansion::{count, invalid};
use cubecl::prelude::*;

// Only the real slot count M can tail: rows in X Wᵀ and G W, depth in Gᵀ X.
// Widths are multiples of 64. Even rounding M up to 16 fits 2^30 elements.
#[cube]
fn operand(input: &[u16], row: usize, k: usize, width: usize, #[comptime] turn: bool) -> u16 {
    let index = if comptime!(turn) {
        k * width + row
    } else {
        row * width + k
    };
    if index < input.len() {
        return input[index];
    }
    return 0u16;
}

#[cube]
fn pair(input: &[u16], row: usize, k: usize, width: usize, #[comptime] turn: bool) -> u32 {
    let low = operand(input, row, k, width, turn);
    let high = operand(input, row, k + 1, width, turn);
    return u32::cast_from(low) | (u32::cast_from(high) << 16);
}

#[cube]
fn invalid_pair(word: u32) -> bool {
    return word & 0x7f80 == 0x7f80 || word & 0x7f80_0000 == 0x7f80_0000;
}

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
    let mut failed = false;
    for step in 0..depth.div_ceil(16usize) {
        let k = step * 16 + 2 * t;
        let mut a = Array::<Vector<Bf, Const<2>>>::new(4usize);
        #[unroll]
        for p in 0..4usize {
            let word = pair(left, row + 8 * (p % 2), k + 8 * (p / 2), width, dw);
            failed = failed || invalid_pair(word);
            a[p] = Vector::<Bf, Const<2>>::reinterpret(word);
        }
        #[unroll]
        for j in 0..4usize {
            let mut b = Array::<Vector<Bf, Const<2>>>::new(2usize);
            #[unroll]
            for p in 0..2usize {
                let word = pair(right, col + 8 * j + h, k + 8 * p, i, reverse);
                failed = failed || invalid_pair(word);
                b[p] = Vector::<Bf, Const<2>>::reinterpret(word);
            }
            let mut c = Array::<Vector<f32, Const<2>>>::new(2usize);
            c[0] = sums[2 * j];
            c[1] = sums[2 * j + 1];
            let d = def.execute(&a, &b, &c);
            #[unroll]
            for q in 0..2usize {
                sums[2 * j + q] = d[q];
                #[unroll]
                for e in 0..2usize {
                    failed = failed || invalid(d[q].extract(e));
                }
            }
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
    // Count lanes, not repeated loads: at most 2^26 failures across all tiles.
    let total = count(select(failed, 1u32, 0u32), 32usize, 32usize);
    if lane == 0 {
        bad[CUBE_POS] = total;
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
        for (word, failed) in [
            (0x7f7f_ff7f, false),
            (0x7f80_0000, true),
            (0x0000_ffc0, true),
        ] {
            assert_eq!(invalid_pair(word), failed, "{word:x}");
        }
    }

    // Fixed features need only a forward product and a weight gradient.
    const PRODUCTS: [(usize, usize, bool, bool); 43] = [
        (64, 256, false, false),
        (64, 256, false, true),
        (128, 128, false, false),
        (128, 128, true, false),
        (128, 128, false, true),
        (128, 256, false, false),
        (128, 256, true, false),
        (128, 256, false, true),
        (256, 128, false, false),
        (256, 128, true, false),
        (256, 128, false, true),
        (256, 256, false, false),
        (256, 256, true, false),
        (256, 256, false, true),
        (256, 384, false, false),
        (256, 384, true, false),
        (256, 384, false, true),
        (256, 512, false, false),
        (256, 512, true, false),
        (256, 512, false, true),
        (512, 256, false, false),
        (512, 256, true, false),
        (512, 256, false, true),
        (1024, 256, false, false),
        (1024, 256, true, false),
        (1024, 256, false, true),
        (64, 1024, false, false),
        (64, 1024, false, true),
        (256, 1024, false, false),
        (256, 1024, true, false),
        (256, 1024, false, true),
        (1024, 384, false, false),
        (1024, 384, true, false),
        (1024, 384, false, true),
        (1024, 1024, false, false),
        (1024, 1024, true, false),
        (1024, 1024, false, true),
        (1024, 2048, false, false),
        (1024, 2048, true, false),
        (1024, 2048, false, true),
        (2048, 1024, false, false),
        (2048, 1024, true, false),
        (2048, 1024, false, true),
    ];

    fn product(i: usize, o: usize, dx: bool, dw: bool) -> KernelDefinition {
        let (settings, device, target) = test_support::setup(32);
        let kernel = ff_wide::FfWide::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, i, o, dx, dw,
        );
        return define_kernel(&kernel).unwrap();
    }

    #[test]
    fn expands_wide() {
        for (i, o, dx, dw) in PRODUCTS {
            let scope = product(i, o, dx, dw).body;
            let errors = scope.pop_errors();
            assert!(errors.is_empty(), "{i} {o} {dx} {dw}: {errors:?}");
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
            assert!(found, "{i} {o} {dx} {dw}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_wide_to_sm120() {
        use BufferIOAttr::{ReadOnly, WriteOnly};
        for (i, o, dx, dw) in PRODUCTS {
            println!("ff_wide i={i} o={o} dx={dx} dw={dw}");
            test_support::compile(
                product(i, o, dx, dw),
                &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
            );
        }
    }
}
