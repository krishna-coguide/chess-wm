use super::CHANNELS;
use super::square::{
    PADDED, UNITS, fill, publish_rows, rest, row_base, store_bf16, tile, tile_held,
};
use crate::KEYS;
use crate::expansion::invalid;
use crate::maps::WIDTH;
use crate::rows::report;
use cubecl::prelude::barrier::Barrier;
use cubecl::prelude::*;

// Map transport products of one [board, bank head] in the compact bank
// layout [board, row, WIDTH]: query or key rows, key or channel columns of
// the head. BF16 operands, FP32 sums in MMA order. One cube per pair.

// FP32 rows in the tile cell order of row_base and rest.
#[cube]
fn held(input: &[f32], base: usize, values: &mut Array<f32>) -> f32 {
    let mut probe = 0.0f32;
    #[unroll]
    for i in 0..32usize {
        values[i] = input[base + rest(WIDTH, i)];
        probe += values[i] * 0.0;
    }
    return probe;
}

#[cube]
fn store(result: &Array<f32>, out: &mut [f32], base: usize) -> f32 {
    let mut probe = 0.0f32;
    #[unroll]
    for i in 0..32usize {
        out[base + rest(WIDTH, i)] = result[i];
        probe += result[i] * 0.0;
    }
    return probe;
}

// A total gains the whole new subtotal at once, as attn_keys.
#[cube]
fn add(result: &Array<f32>, total: &mut [f32], base: usize) -> f32 {
    let mut probe = 0.0f32;
    #[unroll]
    for i in 0..32usize {
        let at = base + rest(WIDTH, i);
        let sum = total[at] + result[i];
        total[at] = sum;
        probe += sum * 0.0;
    }
    return probe;
}

#[cube]
fn origin() -> usize {
    let heads = WIDTH / CHANNELS;
    return CUBE_POS / heads * KEYS * WIDTH + CUBE_POS % heads * CHANNELS;
}

// U = R F and M = U Partnerᵀ, with U rounded to BF16 between them.
#[cube(launch, no_contraction)]
pub(crate) fn attn_transport(
    r: &[f32],
    f: &[u16],
    partner: &[u16],
    u: &mut [u16],
    m: &mut [f32],
    bad: &mut [u32],
) {
    let first = origin();
    let base = row_base(first, WIDTH);
    let mut stage = Shared::<[u16]>::new_aligned_slice(3 * PADDED, 16usize);
    let landed = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    fill(f, first, WIDTH, &mut stage[0..PADDED]);
    fill(partner, first, WIDTH, &mut stage[PADDED..2 * PADDED]);
    landed.commit_copy_async();
    let mut routes = Array::<f32>::new(32usize);
    let mut probe = held(r, base, &mut routes);
    landed.arrive_and_wait();
    let mut result = Array::<f32>::new(32usize);
    tile_held(&routes, &stage[0..PADDED], &mut result);
    probe += store_bf16(&result, u, base, WIDTH);
    publish_rows(&result, &mut stage[2 * PADDED..3 * PADDED]);
    sync_cube();
    tile(
        &stage[2 * PADDED..3 * PADDED],
        &stage[PADDED..2 * PADDED],
        &mut result,
        false,
        false,
    );
    probe += store(&result, m, base);
    report(invalid(probe), bad, UNITS);
}

// dU = L Partner, dR = dU Fᵀ, dF += Rᵀ dU and dRp += Lᵀ U. Panels: Partner
// then L, F then R, U, dU.
#[cube(launch, no_contraction)]
pub(crate) fn attn_transport_backward(
    r: &[f32],
    f: &[u16],
    partner: &[u16],
    u: &[u16],
    l: &[f32],
    dr: &mut [f32],
    df: &mut [f32],
    drp: &mut [f32],
    bad: &mut [u32],
) {
    let first = origin();
    let base = row_base(first, WIDTH);
    let mut stage = Shared::<[u16]>::new_aligned_slice(4 * PADDED, 16usize);
    let landed = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    fill(partner, first, WIDTH, &mut stage[0..PADDED]);
    fill(f, first, WIDTH, &mut stage[PADDED..2 * PADDED]);
    fill(u, first, WIDTH, &mut stage[2 * PADDED..3 * PADDED]);
    landed.commit_copy_async();
    let mut feedback = Array::<f32>::new(32usize);
    let mut routes = Array::<f32>::new(32usize);
    let mut probe = held(l, base, &mut feedback);
    probe += held(r, base, &mut routes);
    landed.arrive_and_wait();
    let mut result = Array::<f32>::new(32usize);
    tile_held(&feedback, &stage[0..PADDED], &mut result);
    #[unroll]
    for i in 0..32usize {
        probe += result[i] * 0.0;
    }
    publish_rows(&result, &mut stage[3 * PADDED..4 * PADDED]);
    // All planes finished reading Partner. L replaces it.
    sync_cube();
    publish_rows(&feedback, &mut stage[0..PADDED]);
    tile(
        &stage[3 * PADDED..4 * PADDED],
        &stage[PADDED..2 * PADDED],
        &mut result,
        false,
        false,
    );
    probe += store(&result, dr, base);
    // All planes finished reading F. R replaces it.
    sync_cube();
    publish_rows(&routes, &mut stage[PADDED..2 * PADDED]);
    sync_cube();
    tile(
        &stage[PADDED..2 * PADDED],
        &stage[3 * PADDED..4 * PADDED],
        &mut result,
        true,
        true,
    );
    probe += add(&result, df, base);
    tile(
        &stage[0..PADDED],
        &stage[2 * PADDED..3 * PADDED],
        &mut result,
        true,
        true,
    );
    probe += add(&result, drp, base);
    report(invalid(probe), bad, UNITS);
}

#[cfg(test)]
#[cfg(feature = "cuda")]
mod live_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{self, BUFFER};

    fn kernels() -> [KernelDefinition; 2] {
        let (settings, device, target) = test_support::setup(128);
        let forward = attn_transport::AttnTransport::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        let (settings, device, target) = test_support::setup(128);
        let backward = attn_transport_backward::AttnTransportBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER, BUFFER,
        );
        return [
            define_kernel(&forward).unwrap(),
            define_kernel(&backward).unwrap(),
        ];
    }

    #[test]
    fn expands_transport() {
        for definition in kernels() {
            let errors = definition.body.pop_errors();
            assert!(errors.is_empty(), "{errors:?}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_transport_to_sm120() {
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};

        let [forward, backward] = kernels();
        println!("attn_transport");
        test_support::compile(
            forward,
            &[
                ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly,
            ],
        );
        println!("attn_transport_backward");
        test_support::compile(
            backward,
            &[
                ReadOnly, ReadOnly, ReadOnly, ReadOnly, ReadOnly, WriteOnly, ReadWrite, ReadWrite,
                WriteOnly,
            ],
        );
    }
}
