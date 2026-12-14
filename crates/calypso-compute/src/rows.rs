use crate::expansion::{UNITS, count, invalid, narrow, widen};
use cubecl::prelude::*;
use std::f32::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};

// Bound only the transcendental arguments to avoid overflowing the squares.
// At 16 even 16 times the normal density is below half an FP32 subnormal.
const TAIL: f32 = 16.0;
const DENSITY: f32 = 0.5 * FRAC_2_SQRT_PI * FRAC_1_SQRT_2;

#[cube]
fn probability(e: f32) -> f32 {
    let twice_p = 1.0 + e;
    return twice_p * 0.5;
}

#[cube]
fn gelu(z: f32, e: f32) -> f32 {
    return z * probability(e);
}

#[cube]
fn gelu_backward(z: f32, g: f32, e: f32, b: f32) -> f32 {
    return g * (probability(e) + z * (b * DENSITY));
}

// All board and time widths divide into whole cubes, at most 2^30 elements.
#[cube]
fn store(value: f32, rejected: bool, out: &mut [u16], bad: &mut [u32]) {
    let bits = narrow(value);
    let failed = rejected || invalid(value) || invalid(widen(bits));
    out[ABSOLUTE_POS] = select(failed, 0u16, bits);
    let total = count(select(failed, 1u32, 0u32), UNITS, UNITS);
    if UNIT_POS == 0 {
        bad[CUBE_POS] = total;
    }
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_gelu(z: &[f32], out: &mut [u16], bad: &mut [u32]) {
    let x = z[ABSOLUTE_POS];
    let t = x.clamp(-TAIL, TAIL);
    let e = Erf::erf(t * FRAC_1_SQRT_2);
    store(gelu(x, e), invalid(x), out, bad);
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_gelu_backward(z: &[f32], g: &[f32], out: &mut [u16], bad: &mut [u32]) {
    let x = z[ABSOLUTE_POS];
    let dy = g[ABSOLUTE_POS];
    let t = x.clamp(-TAIL, TAIL);
    let e = Erf::erf(t * FRAC_1_SQRT_2);
    let b = ((-0.5f32 * t) * t).exp();
    store(
        gelu_backward(x, dy, e, b),
        invalid(x) || invalid(dy),
        out,
        bad,
    );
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

    fn gelu_kernel(backward: bool) -> KernelDefinition {
        let (settings, device, target) = test_support::setup(u32::try_from(UNITS).unwrap());
        if backward {
            let kernel = ff_gelu_backward::FfGeluBackward::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER,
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
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );
    }
}
