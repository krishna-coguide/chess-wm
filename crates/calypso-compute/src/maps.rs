use crate::KEYS;
use crate::expansion::{count, invalid, narrow, widen};
use crate::rows::cube_sum;
use cubecl::prelude::*;

pub(crate) const WIDTH: usize = 4 * KEYS;

// Bank scratch is contiguous; maps and ordinary attention interleave all
// heads at each query. Transpose and swap partners in compact coordinates.
#[cube]
fn full(i: usize, width: usize, bank: usize) -> usize {
    return i / WIDTH * width + bank * WIDTH + i % WIDTH;
}

#[cube]
fn oriented(i: usize) -> usize {
    let q = i / WIDTH % KEYS;
    let k = i % KEYS;
    let transpose = i - q * WIDTH - k + k * WIDTH + q;
    return select(i / KEYS % 2 == 1, transpose, i);
}

// One unit per [board,head,key] column of the compact bank A. The second
// product consumes the
// centered routes with adjacent heads exchanged. Keep E immutable throughout.
#[cube(launch, no_contraction)]
pub(crate) fn transport(
    a: &[f32],
    e: &[u16],
    r: &mut [f32],
    f: &mut [u16],
    partner: &mut [u16],
    bad: &mut [u32],
    #[comptime] width: usize,
    #[comptime] bank: usize,
) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        let first = u / WIDTH * KEYS * WIDTH + u % WIDTH;
        let mut total = 0.0f32;
        for q in 0..KEYS {
            total += a[first + q * WIDTH];
        }
        let mean = total / 64.0;
        let mut failed = false;
        for q in 0..KEYS {
            let i = first + q * WIDTH;
            let value = a[i] - mean;
            let bits = narrow(value);
            let map = e[full(oriented(i), width, bank)];
            failed = failed || invalid(widen(bits)) || invalid(widen(map));
            r[i] = value;
            partner[i ^ KEYS] = bits;
            f[i] = map;
        }
        bad[u] = select(failed, 1u32, 0u32);
    }
}

#[cube(launch, no_contraction)]
pub(crate) fn write(
    sc: &[f32],
    m: &[f32],
    e: &mut [u16],
    t: &mut [f32],
    bad: &mut [u32],
    #[comptime] width: usize,
    #[comptime] bank: usize,
) {
    let i = ABSOLUTE_POS;
    if i < bad.len() {
        let x = sc[i] + m[i] * 0.5;
        let value = x.tanh();
        // Both terms are bounded by tanh. Round only after scaling the sum.
        let j = full(i, width, bank);
        let twice_carry = widen(e[j]) + value;
        let carry = narrow(twice_carry * 0.5);
        t[i] = value;
        e[j] = carry;
        bad[i] = select(invalid(x) || invalid(widen(carry)), 1u32, 0u32);
    }
}

#[cube]
fn through_tanh(dy: f32, t: f32) -> f32 {
    return dy * (1.0 - t * t);
}

// Save the direct score term separately. The route bias only receives
// feedback through softmax, not through the fresh score write.
#[cube]
fn write_value(h: f32, b: f32) -> f32 {
    return h + b * 0.5;
}

#[cube]
fn write_gradient(value: f32, t: f32) -> f32 {
    return through_tanh(value, t) * 0.5;
}

// One unit per key walks the cube's KEYS rows, so every access is coalesced.
// The row mean of G folds its keys in order, as center does. B is the use
// block's compact bank dS.
#[cube(launch, no_contraction)]
pub(crate) fn write_backward(
    b: &[f32],
    t: &[f32],
    h: &mut [f32],
    l: &mut [f32],
    gc: &mut [f32],
    df: &mut [f32],
    drp: &mut [f32],
    bad: &mut [u32],
    #[comptime] width: usize,
    #[comptime] bank: usize,
) {
    let key = ABSOLUTE_POS % KEYS;
    for row in 0..KEYS {
        let u = CUBE_POS * KEYS + row;
        if u < bad.len() {
            let i = u * KEYS + key;
            let j = full(i, width, bank);
            let value = write_value(h[j], b[i]);
            let g = write_gradient(value, t[i]);
            h[j] = value;
            l[i] = g * 0.5;
            let centered = g - cube_sum(g, KEYS) / 64.0;
            gc[i] = centered;
            // attn_transport_backward adds Rᵀ dU and Lᵀ U onto these zeros.
            df[i] = 0.0;
            drp[i] = 0.0;
            let failed = invalid(value) || invalid(g * 0.5) || invalid(centered);
            let total = count(select(failed, 1u32, 0u32), KEYS, KEYS);
            if key == 0 {
                bad[u] = select(total == 0, 0u32, 1u32);
            }
        }
    }
}

// dU Fᵀ belongs to this head; Lᵀ U from its neighbor also used this R.
// Combine them before column centering. X joins Z before the route
// softmax correction.
#[cube]
fn add_column(dr: &[f32], drp: &[f32], x: &mut [f32], first: usize) -> u32 {
    let mut total = 0.0f32;
    for q in 0..KEYS {
        let i = first + q * WIDTH;
        total += dr[i] + drp[i ^ KEYS];
    }
    let mean = total / 64.0;
    let mut failed = false;
    for q in 0..KEYS {
        let i = first + q * WIDTH;
        let value = (dr[i] + drp[i ^ KEYS]) - mean;
        x[i] = value;
        failed = failed || invalid(value);
    }
    return select(failed, 1u32, 0u32);
}

#[cube(launch, no_contraction)]
pub(crate) fn transport_backward(dr: &[f32], drp: &[f32], x: &mut [f32], bad: &mut [u32]) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        let first = u / WIDTH * KEYS * WIDTH + u % WIDTH;
        bad[u] = add_column(dr, drp, x, first);
    }
}

// B is the route's compact bank dS before its direct score feedback.
#[cube(launch, no_contraction)]
pub(crate) fn map_backward(
    df: &[f32],
    h: &mut [f32],
    b: &[f32],
    bad: &mut [u32],
    #[comptime] width: usize,
    #[comptime] bank: usize,
) {
    let i = ABSOLUTE_POS;
    if i < bad.len() {
        let j = full(i, width, bank);
        let both = h[j] + b[i];
        let de = df[oriented(i)] + both * 0.5;
        h[j] = de;
        bad[i] = select(invalid(de), 1u32, 0u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::center;

    #[test]
    fn lowers_maps_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};

        for (width, bank) in [(256, 0), (1024, 0), (1024, 1), (1024, 2), (1024, 3)] {
            println!("maps width={width} bank={bank}");
            let (settings, device, target) = setup(64);
            let kernel = transport::Transport::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, width,
                bank,
            );
            compile(
                define_kernel(&kernel).unwrap(),
                &[
                    ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly, WriteOnly,
                ],
            );

            let (settings, device, target) = setup(64);
            let kernel = write::Write::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, width, bank,
            );
            compile(
                define_kernel(&kernel).unwrap(),
                &[ReadOnly, ReadOnly, ReadWrite, WriteOnly, WriteOnly],
            );

            let (settings, device, target) = setup(64);
            let kernel = write_backward::WriteBackward::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
                BUFFER, width, bank,
            );
            compile(
                define_kernel(&kernel).unwrap(),
                &[
                    ReadOnly, ReadOnly, ReadWrite, WriteOnly, WriteOnly, WriteOnly, WriteOnly,
                    WriteOnly,
                ],
            );

            let (settings, device, target) = setup(64);
            let kernel = map_backward::MapBackward::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, width, bank,
            );
            compile(
                define_kernel(&kernel).unwrap(),
                &[ReadOnly, ReadWrite, ReadOnly, WriteOnly],
            );
        }
        let (settings, device, target) = setup(64);
        let kernel = transport_backward::TransportBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );
    }

    #[test]
    fn feedback_through_write() {
        // At h = 2, G equals the tanh derivative. Allow a few unit-scale
        // FP32 roundings including tanh(.5), not a BF16 carry rounding.
        for (value, g) in [(0.0, 1.0f32), (0.462_117_16, 0.786_447_7), (-1.0, 0.0)] {
            let h = write_value(1.0, 2.0);
            assert_eq!(h.to_bits(), 2.0f32.to_bits(), "{value}");
            let mut gc = [0.0; KEYS];
            gc[63] = write_gradient(h, value);
            assert!((gc[63] * 0.5 - g * 0.5).abs() <= 2e-6, "{value}");
            center(&mut gc);
            assert!((gc[63] - g * 63.0 / 64.0).abs() <= 2e-6, "{value}");
            assert!((gc[0] + g / 64.0).abs() <= 2e-6, "{value}");
        }
        assert!(invalid(write_value(f32::MAX, f32::MAX)));
    }

    #[test]
    fn paired_feedback() {
        // Query 2, key 6. Odd heads transpose within their own board.
        for (i, source) in [(518, 518), (582, 1602), (17_094, 18_114)] {
            assert_eq!(oriented(i), source, "{i}");
        }
        let mut dr = vec![0.0; KEYS * WIDTH];
        let mut drp = vec![0.0; KEYS * WIDTH];
        let mut x = vec![0.0; KEYS * WIDTH];
        dr[258] = 2.0 / 128.0;
        drp[66] = 1.0 / 128.0;
        assert_eq!(add_column(&dr, &drp, &mut x, 2), 0);
        // One own and one partner entry; column mean 3/8192, all dyadic.
        for (i, expected) in [(2, 61.0f32), (258, 125.0), (514, -3.0), (66, 0.0)] {
            assert_eq!(x[i].to_bits(), (expected / 8192.0).to_bits(), "{i}");
        }
    }
}
