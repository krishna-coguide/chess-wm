use crate::KEYS;
use crate::attention::{CHANNELS, dot, softmax};
use crate::expansion::{invalid, narrow, widen};
use cubecl::prelude::*;
use game::MOVE_COUNT;

const SUFFIXES: usize = MOVE_COUNT / (KEYS * KEYS);
pub(crate) const WIDTH: usize = (1 + SUFFIXES) * CHANNELS;
const DESTINATIONS: usize = KEYS * SUFFIXES;

#[cube]
fn destination(k: usize) -> usize {
    return k / SUFFIXES * WIDTH + (1 + k % SUFFIXES) * CHANNELS;
}

// Each square stores its origin query followed by the five destination keys.
#[cube(launch, no_contraction)]
pub(crate) fn scores(uw: &[u16], logits: &mut [f32], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    if i < bad.len() {
        let u = i / DESTINATIONS * WIDTH;
        let w = destination(i / MOVE_COUNT * DESTINATIONS + i % DESTINATIONS);
        let sum = dot(uw, u, uw, w);
        logits[i] = sum / 8.0;
        bad[i] = select(invalid(sum), 1u32, 0u32);
    }
}

// One normalization across every origin, destination and suffix, legal or not.
#[cube(launch, no_contraction)]
pub(crate) fn loss(targets: &[u32], logits: &mut [f32], losses: &mut [f32], bad: &mut [u32]) {
    let b = ABSOLUTE_POS;
    if b < bad.len() {
        let start = b * MOVE_COUNT;
        let target = logits[start + usize::cast_from(targets[b])];
        let (status, maximum, sum) = softmax(&mut logits[start..start + MOVE_COUNT]);
        // Subtract before adding log(sum): equal large logits must cancel exactly.
        let mut value = 0.0f32;
        if status == 0 {
            value = (maximum - target) + sum.ln();
        }
        losses[b] = value;
        bad[b] = select(status != 0 || invalid(value), 1u32, 0u32);
    }
}

#[cube]
fn coefficient(p: f32, target: bool, roots: f32) -> f32 {
    return (p - select(target, 1.0f32, 0.0f32)) / (8.0 * roots);
}

// The same rounded operand feeds every channel of both products.
#[cube(launch, no_contraction)]
pub(crate) fn error(targets: &[u32], p: &[f32], g: &mut [u16], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    if i < bad.len() {
        let target = usize::cast_from(targets[i / MOVE_COUNT]);
        let value = coefficient(
            p[i],
            i % MOVE_COUNT == target,
            f32::cast_from(targets.len()),
        );
        let bits = narrow(value);
        g[i] = bits;
        bad[i] = select(invalid(widen(bits)), 1u32, 0u32);
    }
}

// One owner sums all five suffixes for an origin channel, or all origins
// for a destination channel. Return dU and dW in the original projection order.
#[cube(launch, no_contraction)]
pub(crate) fn policy_backward(uw: &[u16], g: &[u16], duw: &mut [f32], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    if i < bad.len() {
        let row = i / WIDTH;
        let slot = i % WIDTH / CHANNELS;
        let channel = i % CHANNELS;
        let board = row / KEYS;
        let mut sum = 0.0f32;
        if slot == 0 {
            for k in 0..DESTINATIONS {
                let w = destination(board * DESTINATIONS + k);
                sum += widen(g[row * DESTINATIONS + k]) * widen(uw[w + channel]);
            }
        } else {
            let k = row % KEYS * SUFFIXES + slot - 1;
            for q in 0..KEYS {
                let origin = board * KEYS + q;
                sum += widen(g[origin * DESTINATIONS + k]) * widen(uw[origin * WIDTH + channel]);
            }
        }
        duw[i] = sum;
        bad[i] = select(invalid(sum), 1u32, 0u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_policy_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};

        let (settings, device, target) = setup(64);
        let kernel = scores::Scores::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(64);
        let kernel = loss::Loss::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadWrite, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(64);
        let kernel = error::Error::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(64);
        let kernel = policy_backward::PolicyBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );
    }

    #[test]
    fn raw_move_feedback() {
        // Two real decisions, uniform logits: p/16 and p/16 - 1/16.
        // Reference values are the rounded FP32 fractions before BF16.
        for (played, expected) in [(false, 0x364c_cccd), (true, 0xbd7f_fccd)] {
            let g = coefficient(1.0 / 20_480.0, played, 2.0);
            assert_eq!(g.to_bits(), expected, "{played}");
        }
        for (key, offset) in [(0, 64), (5, 448), (319, 24_512), (320, 24_640)] {
            assert_eq!(destination(key), offset, "{key}");
        }
    }
}
