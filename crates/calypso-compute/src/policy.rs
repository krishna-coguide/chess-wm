use crate::KEYS;
use crate::attention::{CHANNELS, dot, softmax};
use crate::expansion::invalid;
use cubecl::prelude::*;
use game::MOVE_COUNT;

const SUFFIXES: usize = MOVE_COUNT / (KEYS * KEYS);
pub(crate) const WIDTH: usize = (1 + SUFFIXES) * CHANNELS;

// Each square stores its origin query followed by the five destination keys.
#[cube(launch, no_contraction)]
pub(crate) fn scores(uw: &[u16], logits: &mut [f32], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    if i < bad.len() {
        let u = i / (KEYS * SUFFIXES) * WIDTH;
        let destination = i / MOVE_COUNT * KEYS + i / SUFFIXES % KEYS;
        let w = destination * WIDTH + (1 + i % SUFFIXES) * CHANNELS;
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
