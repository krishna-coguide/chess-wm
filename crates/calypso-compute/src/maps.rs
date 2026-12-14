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
    row.copy_from_slice(&raw[start..start + KEYS]);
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
        let key = u % KEYS;
        let odd = u / KEYS % 2 == 1;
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
            let map = e[select(odd, first - key + key * WIDTH + q, i)];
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
