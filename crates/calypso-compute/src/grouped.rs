use crate::wide::tile;
use cubecl::prelude::*;

// Status is group-major, one word per 16x32 plane, including the last
// partial row. All projections in the launch have the same shape.
#[cube]
fn first(words: usize, #[comptime] groups: usize, #[comptime] index: usize) -> usize {
    return words / groups * index;
}

#[cube]
fn project(
    left: &[u16],
    right: &[u16],
    out: &mut [f32],
    bad: &mut [u32],
    #[comptime] groups: usize,
    #[comptime] index: usize,
    #[comptime] h: usize,
    #[comptime] dx: bool,
    #[comptime] dw: bool,
) {
    let start = first(bad.len(), groups, index);
    let end = first(bad.len(), groups, index + 1);
    // The entire cube takes the same branch, including the status barrier.
    if CUBE_POS >= start && CUBE_POS < end {
        let slot = CUBE_POS - start;
        if comptime!(dw) {
            tile(right, left, out, bad, slot, h, h, false, true);
        } else {
            tile(left, right, out, bad, slot, h, h, dx, false);
        }
    }
}

// Bind shared X once. The other inputs are W for X Wᵀ or G for Gᵀ X.
#[cube(launch, no_contraction)]
pub(crate) fn ff_time(
    x: &[u16],
    q: &[u16],
    k: &[u16],
    v: &[u16],
    yq: &mut [f32],
    yk: &mut [f32],
    yv: &mut [f32],
    bad: &mut [u32],
    #[comptime] h: usize,
    #[comptime] dw: bool,
) {
    project(x, q, yq, bad, 3usize, 0usize, h, false, dw);
    project(x, k, yk, bad, 3usize, 1usize, h, false, dw);
    project(x, v, yv, bad, 3usize, 2usize, h, false, dw);
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_cross(
    x: &[u16],
    k: &[u16],
    v: &[u16],
    yk: &mut [f32],
    yv: &mut [f32],
    bad: &mut [u32],
    #[comptime] h: usize,
    #[comptime] dw: bool,
) {
    project(x, k, yk, bad, 2usize, 0usize, h, false, dw);
    project(x, v, yv, bad, 2usize, 1usize, h, false, dw);
}

// Separate FP32 results: join (Q + K) + V or K + V before reversing the norm.
#[cube(launch, no_contraction)]
pub(crate) fn ff_time_dx(
    gq: &[u16],
    wq: &[u16],
    gk: &[u16],
    wk: &[u16],
    gv: &[u16],
    wv: &[u16],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    bad: &mut [u32],
    #[comptime] h: usize,
) {
    project(gq, wq, dq, bad, 3usize, 0usize, h, true, false);
    project(gk, wk, dk, bad, 3usize, 1usize, h, true, false);
    project(gv, wv, dv, bad, 3usize, 2usize, h, true, false);
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_cross_dx(
    gk: &[u16],
    wk: &[u16],
    gv: &[u16],
    wv: &[u16],
    dk: &mut [f32],
    dv: &mut [f32],
    bad: &mut [u32],
    #[comptime] h: usize,
) {
    project(gk, wk, dk, bad, 2usize, 0usize, h, true, false);
    project(gv, wv, dv, bad, 2usize, 1usize, h, true, false);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{self, BUFFER};
    use cubecl::ir::dialect::matrix::MmaManualOp;
    use cubecl::ir::prelude::Op;
    use cubecl::ir::rewrite::visit_all_ops_of_type;

    #[test]
    fn partitions_planes() {
        // One XL row, 17 Pilot rows, and square XL weight gradients.
        for (words, groups, index, expected) in [
            (16, 2, 1, 8),
            (24, 3, 0, 0),
            (24, 3, 1, 8),
            (24, 3, 2, 16),
            (24, 3, 3, 24),
            (384, 3, 2, 256),
        ] {
            assert_eq!(
                first(words, groups, index),
                expected,
                "{words} {groups} {index}"
            );
        }
    }

    fn products(h: usize) -> [KernelDefinition; 6] {
        let time = |dw| {
            let (s, d, t) = test_support::setup(32);
            let kernel = ff_time::FfTime::new(
                s, d, t, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, h, dw,
            );
            define_kernel(&kernel).unwrap()
        };
        let cross = |dw| {
            let (s, d, t) = test_support::setup(32);
            let kernel = ff_cross::FfCross::new(
                s, d, t, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, h, dw,
            );
            define_kernel(&kernel).unwrap()
        };
        let (s, d, t) = test_support::setup(32);
        let time_dx = ff_time_dx::FfTimeDx::new(
            s, d, t, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER, h,
        );
        let (s, d, t) = test_support::setup(32);
        let cross_dx = ff_cross_dx::FfCrossDx::new(
            s, d, t, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, h,
        );
        return [
            time(false),
            time(true),
            define_kernel(&time_dx).unwrap(),
            cross(false),
            cross(true),
            define_kernel(&cross_dx).unwrap(),
        ];
    }

    #[test]
    fn expands_groups() {
        for (product, groups) in products(128).into_iter().zip([3, 3, 3, 2, 2, 2]) {
            let scope = product.body;
            let errors = scope.pop_errors();
            assert!(errors.is_empty(), "{errors:?}");
            let module = scope.state().module.get_operation();
            let mut pieces = 0usize;
            visit_all_ops_of_type::<MmaManualOp, _>(scope.ctx(), &mut pieces, module, |_, n, _| {
                *n = n.strict_add(1);
            });
            // Four eight-column pieces per projection's depth step.
            assert_eq!(pieces, 4 * groups);
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_groups_to_sm120() {
        use BufferIOAttr::{ReadOnly, WriteOnly};
        for h in [128, 256] {
            println!("grouped h={h} time then cross F,dW,dX");
            let [qkv, dw, dx, kv, cross_dw, cross_dx] = products(h);
            for product in [qkv, dw] {
                test_support::compile(
                    product,
                    &[
                        ReadOnly, ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly,
                        WriteOnly,
                    ],
                );
            }
            test_support::compile(
                dx,
                &[
                    ReadOnly, ReadOnly, ReadOnly, ReadOnly, ReadOnly, ReadOnly, WriteOnly,
                    WriteOnly, WriteOnly, WriteOnly,
                ],
            );
            for product in [kv, cross_dw] {
                test_support::compile(
                    product,
                    &[
                        ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly,
                    ],
                );
            }
            test_support::compile(
                cross_dx,
                &[
                    ReadOnly, ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly,
                ],
            );
        }
    }
}
