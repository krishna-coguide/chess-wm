use crate::KEYS;
use crate::attention::{key_base, query_slot, relative};
use crate::expansion::invalid;
use cubecl::prelude::*;

const PAIRS: u32 = 32;

#[cube]
fn add_channel(value: f32, source: &[f32], row: usize, width: usize, cell: usize) -> f32 {
    return value + source[row * width + cell % width];
}

#[cube(launch, no_contraction)]
pub(crate) fn attn_tag(absolute: &[u32], tags: &[f32], q: &mut [f32], bad: &mut [u32]) {
    let cell = ABSOLUTE_POS;
    if cell < bad.len() {
        let width = tags.len() / KEYS;
        let square = usize::cast_from(absolute[cell / width]);
        let value = add_channel(q[cell], tags, square, width, cell);
        q[cell] = value;
        bad[cell] = select(invalid(value), 1u32, 0u32);
    }
}

#[cube(launch, no_contraction)]
pub(crate) fn attn_tags(absolute: &[u32], dq: &[f32], dtags: &mut [f32], bad: &mut [u32]) {
    let cell = ABSOLUTE_POS;
    if cell < bad.len() {
        let width = dtags.len() / KEYS;
        let square = cell / width;
        let mut sum = 0.0f32;
        for board in 0..absolute.len() / KEYS {
            // The mover's rank reflection is its own inverse.
            let base = board * KEYS;
            let row = base + usize::cast_from(absolute[base + square]);
            sum = add_channel(sum, dq, row, width, cell);
        }
        dtags[cell] = sum;
        bad[cell] = select(invalid(sum), 1u32, 0u32);
    }
}

#[cube]
fn rotate(pair: &mut [f32], index: u32, t: u32, #[comptime] inverse: bool) -> u32 {
    // Each head restarts at pair zero. Game-relative t < 2^21 is exact in FP32.
    let i = (index % PAIRS) as f32;
    let mut angle = t as f32 * f32::powf(10_000.0f32, -i / PAIRS as f32);
    if comptime!(inverse) {
        angle = -angle;
    }
    let sin = angle.sin();
    let cos = angle.cos();
    let x = pair[0];
    let y = pair[1];
    let a = x * cos - y * sin;
    let b = x * sin + y * cos;
    pair[0] = a;
    pair[1] = b;
    return select(invalid(a) || invalid(b), 1u32, 0u32);
}

#[cube(launch, no_contraction)]
pub(crate) fn attn_rotate(
    layout: &[u32],
    x: &mut [f32],
    bad: &mut [u32],
    #[comptime] inverse: bool,
) {
    let unit = ABSOLUTE_POS;
    if unit < bad.len() {
        let index = u32::cast_from(unit);
        let row = usize::cast_from(index / PAIRS / layout[0]);
        let p = query_slot(layout, row);
        let t = u32::cast_from(relative(p, key_base(layout, p)));
        bad[unit] = rotate(&mut x[2 * unit..2 * unit + 2], index, t, inverse);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotates_questions_and_keys() {
        // Black e1 and White e8 both use the absolute e8 tag (channel 32).
        let mut tags = [0.0; KEYS * 128];
        tags[60 * 128 + 32] = 0.25;
        let mut dq = [0.0; 2 * KEYS * 128];
        dq[4 * 128 + 32] = 2.0;
        dq[(KEYS + 60) * 128 + 32] = 3.5;
        let black = add_channel(1.75, &tags, 60, 128, 4 * 128 + 32);
        let white = add_channel(0.75, &tags, 60, 128, (KEYS + 60) * 128 + 32);
        assert_eq!(black.to_bits(), 2.0f32.to_bits());
        assert_eq!(white.to_bits(), 1.0f32.to_bits());
        let sum = add_channel(0.0, &dq, 4, 128, 60 * 128 + 32);
        let sum = add_channel(sum, &dq, KEYS + 60, 128, 60 * 128 + 32);
        assert_eq!(sum.to_bits(), 5.5f32.to_bits());

        let mut start = [2.0, -3.0];
        assert_eq!(rotate(&mut start, 31, 0, false), 0);
        assert_eq!(start.map(f32::to_bits), [2.0, -3.0].map(f32::to_bits));

        // One radian. Allow 1e-6 absolute at unit scale for the FP32
        // power, multiplication and trigonometric rounding.
        let cos = 0.540_302_3;
        let sin = 0.841_471;
        for (index, t, inverse, mut pair, a, b) in [
            (16, 100, false, [white, 0.0], cos, sin),
            (16, 100, true, [0.0, 1.0], sin, cos),
            (32, 1, false, [1.0, 0.0], cos, sin),
        ] {
            assert_eq!(rotate(&mut pair, index, t, inverse), 0, "{index} {inverse}");
            assert!((pair[0] - a).abs() <= 1e-6, "{index} {inverse}");
            assert!((pair[1] - b).abs() <= 1e-6, "{index} {inverse}");
        }
        for y in [f32::MAX, -f32::MAX] {
            assert_eq!(rotate(&mut [f32::MAX, y], 0, 1, false), 1, "{y}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_position_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};

        let (settings, device, target) = setup(64);
        let tag = attn_tag::AttnTag::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        println!("attn_tag units=64");
        compile(
            define_kernel(&tag).unwrap(),
            &[ReadOnly, ReadOnly, ReadWrite, WriteOnly],
        );

        let (settings, device, target) = setup(64);
        let tags =
            attn_tags::AttnTags::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        println!("attn_tags units=64");
        compile(
            define_kernel(&tags).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );

        for inverse in [false, true] {
            let (settings, device, target) = setup(64);
            let rotate = attn_rotate::AttnRotate::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, inverse,
            );
            println!("attn_rotate units=64 inverse={inverse}");
            compile(
                define_kernel(&rotate).unwrap(),
                &[ReadOnly, ReadWrite, WriteOnly],
            );
        }
    }
}
