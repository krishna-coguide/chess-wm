use crate::attention::{board_scores, softmax};
use crate::expansion::{invalid, narrow, widen};
use crate::{KEYS, center};
use cubecl::prelude::*;

const WIDTH: usize = 4 * KEYS;

// Keep S for attention. Only the copy for the write is centered, before any bias.
#[cube]
fn fresh(shift: &[f32], raw: &mut [f32], sc: &mut [f32], u: usize) {
    let start = u * KEYS;
    board_scores(&mut raw[start..start + KEYS], shift, u);
    let row = &mut sc[start..start + KEYS];
    // Slice copy leaves an unlowered pointer operation on the LLVM path.
    let mut key = 0usize;
    while key < KEYS {
        row[key] = raw[start + key];
        key += 1;
    }
    center(row);
}

#[cube(launch, no_contraction)]
pub(crate) fn prepare(
    shift: &[f32],
    raw: &mut [f32],
    t: &mut [f32],
    e: &mut [u16],
    bad: &mut [u32],
) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        fresh(shift, raw, t, u);
        let start = u * KEYS;
        let (status, _, _) = softmax(&mut raw[start..start + KEYS]);
        let mut failed = status != 0;
        for key in 0..KEYS {
            let i = start + key;
            let x = t[i];
            let value = x.tanh();
            // Infinity would saturate to an apparently valid map.
            failed = failed || invalid(x) || invalid(value);
            t[i] = value;
            e[i] = narrow(value);
        }
        bad[u] = select(failed, 1u32, 0u32);
    }
}

#[cube]
fn biased(raw: &mut [f32], e: &[u16], start: usize) -> u32 {
    for key in 0..KEYS {
        let i = start + key;
        raw[i] += widen(e[i]) * 0.5;
    }
    let (status, _, _) = softmax(&mut raw[start..start + KEYS]);
    return status;
}

#[cube(launch, no_contraction)]
pub(crate) fn route(shift: &[f32], raw: &mut [f32], e: &[u16], sc: &mut [f32], bad: &mut [u32]) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        fresh(shift, raw, sc, u);
        let start = u * KEYS;
        let mut failed = biased(raw, e, start) != 0;
        for key in 0..KEYS {
            failed = failed || invalid(sc[start + key]);
        }
        bad[u] = select(failed, 1u32, 0u32);
    }
}

#[cube]
fn oriented(i: usize) -> usize {
    let q = i / WIDTH % KEYS;
    let k = i % KEYS;
    let transpose = i - q * WIDTH - k + k * WIDTH + q;
    return select(i / KEYS % 2 == 1, transpose, i);
}

// One unit per [board,head,key] column. The second product consumes the
// centered routes with adjacent heads exchanged. Keep E immutable throughout.
#[cube(launch, no_contraction)]
pub(crate) fn transport(
    a: &[f32],
    e: &[u16],
    r: &mut [f32],
    f: &mut [u16],
    partner: &mut [u16],
    bad: &mut [u32],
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
            let map = e[oriented(i)];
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
    e: &[u16],
    t: &mut [f32],
    next: &mut [u16],
    bad: &mut [u32],
) {
    let i = ABSOLUTE_POS;
    if i < bad.len() {
        let x = sc[i] + m[i] * 0.5;
        let value = x.tanh();
        // Both terms are bounded by tanh. Round only after scaling the sum.
        let twice_carry = widen(e[i]) + value;
        let carry = narrow(twice_carry * 0.5);
        t[i] = value;
        next[i] = carry;
        bad[i] = select(invalid(x) || invalid(widen(carry)), 1u32, 0u32);
    }
}

#[cube(launch, no_contraction)]
pub(crate) fn apply(shift: &[f32], raw: &mut [f32], e: &[u16], bad: &mut [u32]) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        let start = u * KEYS;
        board_scores(&mut raw[start..start + KEYS], shift, u);
        bad[u] = biased(raw, e, start);
    }
}

#[cube]
fn through_tanh(dy: f32, t: f32) -> f32 {
    return dy * (1.0 - t * t);
}

// Save the direct score term separately. The route bias only receives
// feedback through softmax, not through the fresh score write.
#[cube]
fn write_row(b: &[f32], t: &[f32], h: &mut [f32], l: &mut [f32], gc: &mut [f32]) -> u32 {
    for k in 0..KEYS {
        let value = h[k] + b[k] * 0.5;
        let g = through_tanh(value, t[k]) * 0.5;
        h[k] = value;
        l[k] = g * 0.5;
        gc[k] = g;
    }
    center(gc);
    let mut failed = false;
    for k in 0..KEYS {
        failed = failed || invalid(h[k]) || invalid(l[k]) || invalid(gc[k]);
    }
    return select(failed, 1u32, 0u32);
}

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
) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        let start = u * KEYS;
        let end = start + KEYS;
        bad[u] = write_row(
            &b[start..end],
            &t[start..end],
            &mut h[start..end],
            &mut l[start..end],
            &mut gc[start..end],
        );
        // attn_keys accumulates both Rᵀ dU and Lᵀ U onto prior values.
        for i in start..end {
            df[i] = 0.0;
            drp[i] = 0.0;
        }
    }
}

// dU Fᵀ belongs to this head; Lᵀ U from its neighbor also used this R.
// Combine them before column centering and the route softmax correction.
#[cube]
fn add_column(dr: &[f32], drp: &[f32], z: &mut [f32], first: usize) -> u32 {
    let mut total = 0.0f32;
    for q in 0..KEYS {
        let i = first + q * WIDTH;
        total += dr[i] + drp[i ^ KEYS];
    }
    let mean = total / 64.0;
    let mut failed = false;
    for q in 0..KEYS {
        let i = first + q * WIDTH;
        z[i] += (dr[i] + drp[i ^ KEYS]) - mean;
        failed = failed || invalid(z[i]);
    }
    return select(failed, 1u32, 0u32);
}

#[cube(launch, no_contraction)]
pub(crate) fn transport_backward(dr: &[f32], drp: &[f32], z: &mut [f32], bad: &mut [u32]) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        let first = u / WIDTH * KEYS * WIDTH + u % WIDTH;
        bad[u] = add_column(dr, drp, z, first);
    }
}

#[cube(launch, no_contraction)]
pub(crate) fn map_backward(df: &[f32], gc: &[f32], h: &mut [f32], b: &mut [f32], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    if i < bad.len() {
        let both = h[i] + b[i];
        let de = df[oriented(i)] + both * 0.5;
        let ds = b[i] + gc[i];
        h[i] = de;
        b[i] = ds;
        bad[i] = select(invalid(de) || invalid(ds), 1u32, 0u32);
    }
}

#[cube(launch, no_contraction)]
pub(crate) fn prepare_backward(t: &[f32], h: &mut [f32], b: &mut [f32], bad: &mut [u32]) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        let start = u * KEYS;
        let end = start + KEYS;
        for i in start..end {
            h[i] = through_tanh(h[i], t[i]);
        }
        center(&mut h[start..end]);
        let mut failed = false;
        for i in start..end {
            b[i] += h[i];
            failed = failed || invalid(b[i]);
        }
        bad[u] = select(failed, 1u32, 0u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_maps_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};

        let (settings, device, target) = setup(64);
        let kernel = prepare::Prepare::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadWrite, ReadWrite, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(64);
        let kernel = route::Route::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadWrite, ReadOnly, ReadWrite, WriteOnly],
        );

        let (settings, device, target) = setup(64);
        let kernel = transport::Transport::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[
                ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly, WriteOnly,
            ],
        );

        let (settings, device, target) = setup(64);
        let kernel = write::Write::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[
                ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly,
            ],
        );

        let (settings, device, target) = setup(64);
        let kernel = apply::Apply::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadWrite, ReadOnly, WriteOnly],
        );

        let (settings, device, target) = setup(64);
        let kernel = write_backward::WriteBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[
                ReadOnly, ReadOnly, ReadWrite, ReadWrite, ReadWrite, WriteOnly, WriteOnly,
                WriteOnly,
            ],
        );

        let (settings, device, target) = setup(64);
        let kernel = transport_backward::TransportBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, ReadWrite, WriteOnly],
        );

        let (settings, device, target) = setup(64);
        let kernel = map_backward::MapBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, ReadWrite, ReadWrite, WriteOnly],
        );

        let (settings, device, target) = setup(64);
        let kernel = prepare_backward::PrepareBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadWrite, ReadWrite, WriteOnly],
        );
    }

    #[test]
    fn centers_only_the_write_copy() {
        let mut raw = [8.0; 2 * KEYS];
        raw[127] = 24.0;
        let mut sc = [0.0; 2 * KEYS];
        fresh(&[1.0; 225], &mut raw, &mut sc, 1);
        // The second row has 63 twos and one four. Its mean is exactly 65/32.
        for (i, score, centered) in [
            (63, 8.0f32, 0.0f32),
            (64, 2.0, -1.0 / 32.0),
            (127, 4.0, 63.0 / 32.0),
        ] {
            assert_eq!(raw[i].to_bits(), score.to_bits(), "{i}");
            assert_eq!(sc[i].to_bits(), centered.to_bits(), "{i}");
        }
    }

    #[test]
    fn feedback_through_write() {
        let mut b = [0.0; KEYS];
        let mut t = [0.0; KEYS];
        let mut h = [0.0; KEYS];
        let mut l = [0.0; KEYS];
        let mut gc = [0.0; KEYS];
        // At h = 2, G equals the tanh derivative. Allow a few unit-scale
        // FP32 roundings including tanh(.5), not a BF16 carry rounding.
        for (value, g) in [(0.0, 1.0f32), (0.462_117_16, 0.786_447_7), (-1.0, 0.0)] {
            b[63] = 2.0;
            h[63] = 1.0;
            t[63] = value;
            assert_eq!(write_row(&b, &t, &mut h, &mut l, &mut gc), 0, "{value}");
            assert_eq!(h[63].to_bits(), 2.0f32.to_bits(), "{value}");
            assert!((l[63] - g * 0.5).abs() <= 2e-6, "{value}");
            assert!((gc[63] - g * 63.0 / 64.0).abs() <= 2e-6, "{value}");
            assert!((gc[0] + g / 64.0).abs() <= 2e-6, "{value}");
        }
        b[63] = f32::MAX;
        h[63] = f32::MAX;
        assert_eq!(write_row(&b, &t, &mut h, &mut l, &mut gc), 1);
    }

    #[test]
    fn paired_feedback() {
        // Query 2, key 6. Odd heads transpose within their own board.
        for (i, source) in [(518, 518), (582, 1602), (17_094, 18_114)] {
            assert_eq!(oriented(i), source, "{i}");
        }
        let mut dr = vec![0.0; KEYS * WIDTH];
        let mut drp = vec![0.0; KEYS * WIDTH];
        let mut z = vec![0.0; KEYS * WIDTH];
        dr[258] = 2.0 / 128.0;
        drp[66] = 1.0 / 128.0;
        z[2] = 0.5;
        assert_eq!(add_column(&dr, &drp, &mut z, 2), 0);
        // One own and one partner entry; column mean 3/8192, all dyadic.
        for (i, expected) in [(2, 4157.0f32), (258, 125.0), (514, -3.0), (66, 0.0)] {
            assert_eq!(z[i].to_bits(), (expected / 8192.0).to_bits(), "{i}");
        }
    }
}
