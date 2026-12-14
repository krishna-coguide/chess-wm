use crate::KEYS;
use crate::expansion::{invalid, narrow, widen};
use cubecl::prelude::*;

pub(crate) const CHANNELS: usize = 64;
const OFFSETS: usize = 225;

#[cube]
fn slot(row: usize, first: usize, questions: usize) -> usize {
    return first + row / questions;
}

// Layout is [heads] for boards or [heads, questions, first, count,
// (start, end) per packed slot]. Each game includes its start slot.
#[cube]
pub(crate) fn query_slot(layout: &[u32], row: usize) -> usize {
    let mut p = row;
    if layout.len() > 1 {
        p = slot(
            row,
            usize::cast_from(layout[2]),
            usize::cast_from(layout[1]),
        );
    }
    return p;
}

#[cube]
pub(crate) fn key_base(layout: &[u32], p: usize) -> usize {
    let mut start = p / KEYS * KEYS;
    if layout.len() > 1 {
        start = usize::cast_from(layout[4 + 2 * p]);
    }
    return start;
}

#[cube]
pub(crate) fn relative(p: usize, start: usize) -> usize {
    return p - start;
}

#[cube]
fn visible(board: bool, p: usize, start: usize) -> usize {
    return select(board, KEYS, relative(p, start) + 1);
}

#[cube]
pub(crate) fn dot(left: &[u16], q: usize, right: &[u16], k: usize) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..CHANNELS {
        sum += widen(left[q + i]) * widen(right[k + i]);
    }
    return sum;
}

// One unit owns one query-head row. Both QK and dY V use the raw FP32 dot.
#[cube(launch, no_contraction)]
pub(crate) fn attn_dot(
    layout: &[u32],
    left: &[u16],
    right: &[u16],
    raw: &mut [f32],
    bad: &mut [u32],
) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        let heads = usize::cast_from(layout[0]);
        let p = query_slot(layout, u / heads);
        let start = key_base(layout, p);
        let length = visible(layout.len() == 1, p, start);
        let pitch = raw.len() / bad.len();
        let mut failed = length > pitch;
        if !failed {
            for key in 0..length {
                let k = ((start + key) * heads + u % heads) * CHANNELS;
                let sum = dot(left, u * CHANNELS, right, k);
                failed = failed || invalid(sum);
                raw[u * pitch + key] = sum;
            }
            for key in length..pitch {
                raw[u * pitch + key] = 0.0;
            }
        }
        bad[u] = select(failed, 1u32, 0u32);
    }
}

#[cube]
pub(crate) fn softmax(row: &mut [f32]) -> (u32, f32, f32) {
    let mut failed = false;
    let mut maximum = 0.0f32;
    let mut i = 0usize;
    while i < row.len() {
        let score = row[i];
        if invalid(score) {
            failed = true;
        } else if i == 0 {
            maximum = score;
        } else {
            maximum = maximum.max(score);
        }
        i += 1;
    }
    let mut sum = 0.0f32;
    i = 0usize;
    while i < row.len() && !failed {
        let difference = row[i] - maximum;
        // Even finite scores can subtract to -infinity, whose exp looks valid.
        if invalid(difference) {
            failed = true;
        } else {
            let weight = difference.exp();
            row[i] = weight;
            sum += weight;
        }
        i += 1;
    }
    // An empty prefix has sum zero. Otherwise at least one weight is exp(0).
    failed = failed || invalid(sum) || sum <= 0.0;
    if !failed {
        row.iter_mut().for_each(|x| *x /= sum);
    }
    (select(failed, 1u32, 0u32), maximum, sum)
}

#[cube]
pub(crate) fn board_scores(row: &mut [f32], shift: &[f32], u: usize) {
    let heads = shift.len() / OFFSETS;
    let query = u / heads % KEYS;
    let head = u % heads;
    let mut key = 0usize;
    while key < KEYS {
        let rank = 7 + key / 8 - query / 8;
        let file = 7 + key % 8 - query % 8;
        row[key] = row[key] / 8.0 + shift[head * OFFSETS + rank * 15 + file];
        key += 1;
    }
}

#[cube(launch, no_contraction)]
pub(crate) fn attn_board(shift: &[f32], raw: &mut [f32], bad: &mut [u32]) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        let start = u * KEYS;
        board_scores(&mut raw[start..start + KEYS], shift, u);
        let (status, _, _) = softmax(&mut raw[start..start + KEYS]);
        bad[u] = status;
    }
}

#[cube]
fn history(row: &mut [f32], length: usize) -> u32 {
    let mut failed = 1u32;
    if length <= row.len() {
        let mut i = 0usize;
        while i < length {
            row[i] /= 8.0;
            i += 1;
        }
        let (status, _, _) = softmax(&mut row[0..length]);
        failed = status;
    }
    return failed;
}

#[cube(launch, no_contraction)]
pub(crate) fn attn_history(layout: &[u32], raw: &mut [f32], bad: &mut [u32]) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        let p = query_slot(layout, u / usize::cast_from(layout[0]));
        let length = visible(false, p, key_base(layout, p));
        let pitch = raw.len() / bad.len();
        let start = u * pitch;
        bad[u] = history(&mut raw[start..start + pitch], length);
    }
}

// Traverse a row (Y, dQ) or a column (dV, dK) of normalized A or dS.
// Only the new dQ or dK subtotal gets the score scale, never a carried sum.
#[cube]
fn weighted(
    coefficients: &[f32],
    edge: usize,
    stride: usize,
    values: &[u16],
    first: usize,
    width: usize,
    length: usize,
    prior: f32,
    bad: &mut [u32],
    #[comptime] scaled: bool,
) -> f32 {
    let mut failed = false;
    let mut sum = 0.0f32;
    for i in 0..length {
        let coefficient = coefficients[edge + i * stride];
        let weight = widen(narrow(coefficient));
        let value = widen(values[first + i * width]);
        failed = failed || invalid(coefficient) || invalid(weight) || invalid(value);
        sum += weight * value;
    }
    if comptime!(scaled) {
        sum /= 8.0;
    }
    let result = prior + sum;
    bad[ABSOLUTE_POS] = select(failed || invalid(result), 1u32, 0u32);
    return result;
}

#[cube(launch, no_contraction)]
pub(crate) fn attn_read(
    layout: &[u32],
    coefficients: &[f32],
    right: &[u16],
    result: &mut [f32],
    bad: &mut [u32],
    #[comptime] scaled: bool,
) {
    let cell = ABSOLUTE_POS;
    if cell < bad.len() {
        let width = usize::cast_from(layout[0]) * CHANNELS;
        let p = query_slot(layout, cell / width);
        let start = key_base(layout, p);
        let length = visible(layout.len() == 1, p, start);
        let pitch = coefficients.len() / (result.len() / CHANNELS);
        if length <= pitch {
            result[cell] = weighted(
                coefficients,
                cell / CHANNELS * pitch,
                1usize,
                right,
                start * width + cell % width,
                width,
                length,
                0.0f32,
                bad,
                scaled,
            );
        } else {
            bad[cell] = 1u32;
        }
    }
}

// A and Z both stay in FP32 for the correction, even when A rounds to
// different probabilities in the value product. No reads from padding.
#[cube]
fn feedback(a: &[f32], z: &mut [f32], length: usize) -> u32 {
    let mut failed = length == 0 || length > z.len();
    if !failed {
        let mut mean = 0.0f32;
        for i in 0..length {
            mean += a[i] * z[i];
        }
        failed = invalid(mean);
        for i in 0..length {
            let difference = z[i] - mean;
            let ds = a[i] * difference;
            failed = failed || invalid(difference) || invalid(ds);
            z[i] = ds;
        }
        let mut i = length;
        while i < z.len() {
            z[i] = 0.0;
            i += 1;
        }
    }
    return select(failed, 1u32, 0u32);
}

#[cube(launch, no_contraction)]
pub(crate) fn attn_backward(layout: &[u32], a: &[f32], z: &mut [f32], bad: &mut [u32]) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        let p = query_slot(layout, u / usize::cast_from(layout[0]));
        let length = visible(layout.len() == 1, p, key_base(layout, p));
        let pitch = z.len() / bad.len();
        let start = u * pitch;
        bad[u] = feedback(
            &a[start..start + pitch],
            &mut z[start..start + pitch],
            length,
        );
    }
}

// Partial stripes have the dS layout [stripe, query, head, key]. Adjacent
// units read adjacent keys; successive reads skip a full set of stripes.
#[cube]
fn stripe_sum(values: &[f32], first: usize, stride: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut i = first;
    while i < values.len() {
        sum += values[i];
        i += stride;
    }
    return sum;
}

#[cube(launch, no_contraction)]
pub(crate) fn attn_shift_parts(ds: &[f32], parts: &mut [f32]) {
    let cell = ABSOLUTE_POS;
    parts[cell] = stripe_sum(ds, cell, parts.len());
}

#[cube]
fn shift_square(parts: &[f32], heads: usize, cell: usize, square: usize) -> f32 {
    let offset = cell % OFFSETS;
    let rank = square / 8 + offset / 15;
    let file = square % 8 + offset % 15;
    let mut sum = 0.0f32;
    if rank >= 7 && file >= 7 && rank < 15 && file < 15 {
        let key = (rank - 7) * 8 + (file - 7);
        let first = (square * heads + cell / OFFSETS) * KEYS + key;
        sum = stripe_sum(parts, first, KEYS * heads * KEYS);
    }
    return sum;
}

#[cube(launch, no_contraction)]
pub(crate) fn attn_shift(parts: &[f32], grad: &mut [f32], bad: &mut [u32]) {
    let cell = CUBE_POS;
    let square = ABSOLUTE_POS % KEYS;
    let mut slots = Shared::<[f32]>::new_slice(KEYS);
    slots[square] = shift_square(parts, grad.len() / OFFSETS, cell, square);
    sync_cube();
    if square == 0 {
        // Only adds separate each partial from this check: NaN and infinity
        // cannot disappear. Add earlier calls once, after all 64 squares.
        let sum = grad[cell] + stripe_sum(slots.as_slice(), 0usize, 1usize);
        grad[cell] = sum;
        bad[cell] = select(invalid(sum), 1u32, 0u32);
    }
}

// Clip both ends of [key, game end) before converting to local question rows.
#[cube]
fn reader_boundary(p: usize, first: usize, count: usize, questions: usize) -> usize {
    let lower = select(p < first, first, p);
    let end = first + count;
    return (select(lower > end, end, lower) - first) * questions;
}

#[cube(launch, no_contraction)]
pub(crate) fn attn_keys(
    layout: &[u32],
    coefficients: &[f32],
    left: &[u16],
    total: &mut [f32],
    bad: &mut [u32],
    #[comptime] scaled: bool,
) {
    let cell = ABSOLUTE_POS;
    if cell < bad.len() {
        let heads = usize::cast_from(layout[0]);
        let width = heads * CHANNELS;
        let key = cell / width;
        let start = key_base(layout, key);
        let mut first = start;
        let mut end = start + KEYS;
        if layout.len() > 1 {
            let questions = usize::cast_from(layout[1]);
            let base = usize::cast_from(layout[2]);
            let count = usize::cast_from(layout[3]);
            let limit = usize::cast_from(layout[5 + 2 * key]);
            first = reader_boundary(key, base, count, questions);
            end = reader_boundary(limit, base, count, questions);
        }
        if first < end {
            let pitch = coefficients.len() / (left.len() / CHANNELS);
            let head = cell / CHANNELS % heads;
            let edge = (first * heads + head) * pitch + relative(key, start);
            total[cell] = weighted(
                coefficients,
                edge,
                heads * pitch,
                left,
                first * width + cell % width,
                width,
                end - first,
                total[cell],
                bad,
                scaled,
            );
        } else {
            bad[cell] = select(invalid(total[cell]), 1u32, 0u32);
        }
    }
}

#[cfg(test)]
#[cfg(feature = "cuda")]
mod live_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visible_scores() {
        // Games [0,3), [3,4). Changing slabs does not restart the game.
        for (first, questions, row, start, length) in [
            (0, 1, 0, 0, 1),
            (0, 64, 127, 0, 2),
            (2, 64, 0, 0, 3),
            (2, 64, 63, 0, 3),
            (3, 1, 0, 3, 1),
        ] {
            let p = slot(row, first, questions);
            assert_eq!(
                visible(false, p, start),
                length,
                "{first} {questions} {row}"
            );
        }
        let start = key_base(&[4], 65);
        assert_eq!(start, 64);
        assert_eq!(visible(true, 65, start), 64);

        let mut row = [8192.0; KEYS];
        let mut shift = [0.0; 4 * OFFSETS];
        board_scores(&mut row, &shift, 0);
        let (status, maximum, sum) = softmax(&mut row);
        assert_eq!(status, 0);
        assert_eq!(maximum.to_bits(), 1024.0f32.to_bits());
        assert_eq!(sum.to_bits(), 64.0f32.to_bits());
        assert_eq!(row.map(f32::to_bits), [(1.0f32 / 64.0).to_bits(); KEYS]);

        // exp(-1), at most 64 positive adds and one division. The longer
        // sum scales a probability below 0.05, so 2e-6 absolute covers both.
        let tolerance = 2e-6;
        // a1 -> h8 (+7,+7) and f3 -> e5 (+2,-1).
        for (query, target, offset) in [(0, 63, 449), (21, 36, 366)] {
            let mut row = [0.0; KEYS];
            shift[offset] = 1.0;
            board_scores(&mut row, &shift, query * 4 + 1);
            assert_eq!(softmax(&mut row).0, 0, "{query}");
            for (key, &value) in (0..).zip(&row) {
                // e/(63+e) at the shifted key, 1/(63+e) elsewhere.
                let expected = if key == target {
                    0.041_362_643
                } else {
                    0.015_216_466
                };
                assert!((value - expected).abs() <= tolerance, "{query} {key}");
            }
            shift[offset] = 0.0;
        }

        for poison in [f32::NAN, f32::MAX] {
            let mut row = [8192.0, poison];
            assert_eq!(history(&mut row, 1), 0, "{poison}");
            assert_eq!(row[0].to_bits(), 1.0f32.to_bits(), "{poison}");
            let mut row = [8192.0, 8184.0, poison];
            assert_eq!(history(&mut row, 2), 0, "{poison}");
            assert!((row[0] - 0.731_058_6).abs() <= tolerance, "{poison}");
            assert!((row[1] - 0.268_941_43).abs() <= tolerance, "{poison}");
        }
        for length in [0, 2] {
            assert_eq!(history(&mut [0.0], length), 1, "{length}");
        }
        for mut scores in [[0.0, f32::NAN], [f32::MAX, -f32::MAX]] {
            assert_eq!(softmax(&mut scores).0, 1, "{scores:?}");
        }
    }

    #[test]
    fn score_feedback() {
        // All numerators fit in 24 bits; rounding A to BF16 instead gives ±1/512.
        let a = [1023.0 / 2048.0, 1025.0 / 2048.0, f32::NAN];
        let mut z = [1.0, 129.0 / 128.0, f32::NAN];
        let delta = 1_048_575.0f32 / 536_870_912.0;
        assert_eq!(feedback(&a, &mut z, 2), 0);
        assert_eq!(z.map(f32::to_bits), [-delta, delta, 0.0].map(f32::to_bits));
        for mut z in [[f32::NAN, 0.0], [f32::MAX, -f32::MAX]] {
            assert_eq!(feedback(&[1.0, 0.0], &mut z, 2), 1, "{z:?}");
        }

        // Only a1's dY and h8's V overlap, in head zero. All other Z are zero.
        let mut ds = [0.0; KEYS * 4 * KEYS];
        ds[63] = 1.0;
        let uniform = [1.0 / 64.0; KEYS];
        assert_eq!(feedback(&uniform, &mut ds[0..KEYS], KEYS), 0);
        // One board is one stripe: attn_shift's fold over squares.
        let shift = |ds: &[f32], cell| {
            let sums: Vec<_> = (0..KEYS)
                .map(|square| shift_square(ds, 4, cell, square))
                .collect();
            stripe_sum(&sums, 0, 1)
        };
        for (offset, expected) in [(224, 63.0f32), (112, -1.0), (0, 0.0)] {
            let sum = shift(&ds, offset);
            assert_eq!(sum.to_bits(), (expected / 4096.0).to_bits(), "{offset}");
        }
        // f3 -> e5 in head one, with a previous contribution to the same cell.
        ds[(21 * 4 + 1) * KEYS + 36] = z[1];
        let sum = delta + shift(&ds, 366);
        assert_eq!(sum.to_bits(), (2.0 * delta).to_bits());
    }

    #[test]
    fn parallel_shifts() {
        // The two stripes span 33 and 32 boards. In head one, f3 -> e5 and
        // a2 -> a4 have different files; g3 -> f5 shares the first offset.
        const BOARD: usize = KEYS * 4 * KEYS;
        let mut ds = vec![0.0; 65 * BOARD];
        let first = (21 * 4 + 1) * KEYS + 36;
        ds[first] = 16_777_216.0;
        ds[BOARD + first] = 1.0;
        ds[64 * BOARD + first] = -16_777_216.0;
        ds[(22 * 4 + 1) * KEYS + 37] = 2.0;
        ds[(8 * 4 + 1) * KEYS + 24] = -4.0;
        ds[63] = f32::INFINITY;
        let parts: Vec<_> = (0..2 * BOARD)
            .map(|i| stripe_sum(&ds, i, 2 * BOARD))
            .collect();
        // Opposite powers cancel in stripe zero before adding stripe one's 1.
        for (cell, expected) in [(366, 3.0f32), (367, -4.0), (141, 0.0), (224, f32::INFINITY)] {
            let sums: Vec<_> = (0..KEYS)
                .map(|square| shift_square(&parts, 4, cell, square))
                .collect();
            let total = stripe_sum(&sums, 0, 1);
            assert_eq!(total.to_bits(), expected.to_bits(), "{cell}");
        }
        for definition in shifts() {
            let errors = definition.body.pop_errors();
            assert!(errors.is_empty(), "{errors:?}");
        }
    }

    fn shifts() -> [KernelDefinition; 2] {
        use crate::test_support::{BUFFER, setup};

        let (settings, device, target) = setup(256);
        let parts = attn_shift_parts::AttnShiftParts::new(settings, device, target, BUFFER, BUFFER);
        let (settings, device, target) = setup(64);
        let shift = attn_shift::AttnShift::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        return [
            define_kernel(&parts).unwrap(),
            define_kernel(&shift).unwrap(),
        ];
    }

    #[test]
    fn later_readers() {
        // Games [0,3), [3,4). Expected half-open ranges of local questions.
        for (base, count, questions, key, limit, expected) in [
            (0, 2, 64, 0, 3, (0, 128)),
            (0, 2, 64, 1, 3, (64, 128)),
            (0, 2, 64, 2, 3, (128, 128)),
            (2, 1, 64, 0, 3, (0, 64)),
            (2, 1, 1, 2, 3, (0, 1)),
            (2, 1, 64, 3, 4, (64, 64)),
            (3, 1, 64, 0, 3, (0, 0)),
            (3, 1, 64, 3, 4, (0, 64)),
        ] {
            let first = reader_boundary(key, base, count, questions);
            let end = reader_boundary(limit, base, count, questions);
            assert_eq!((first, end), expected, "{base} {questions} {key}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_reads_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};

        for scaled in [false, true] {
            let (settings, device, target) = setup(64);
            let read = attn_read::AttnRead::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, scaled,
            );
            println!("attn_read scaled={scaled}");
            compile(
                define_kernel(&read).unwrap(),
                &[ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly],
            );

            let (settings, device, target) = setup(64);
            let keys = attn_keys::AttnKeys::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, scaled,
            );
            println!("attn_keys scaled={scaled}");
            compile(
                define_kernel(&keys).unwrap(),
                &[ReadOnly, ReadOnly, ReadOnly, ReadWrite, WriteOnly],
            );
        }
        let (settings, device, target) = setup(64);
        let backward = attn_backward::AttnBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        println!("attn_backward units=64");
        compile(
            define_kernel(&backward).unwrap(),
            &[ReadOnly, ReadOnly, ReadWrite, WriteOnly],
        );

        let [parts, shift] = shifts();
        println!("attn_shift_parts units=256");
        compile(parts, &[ReadOnly, WriteOnly]);
        println!("attn_shift units=64");
        compile(shift, &[ReadOnly, ReadWrite, WriteOnly]);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_scores_and_probabilities_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};

        let (settings, device, target) = setup(64);
        let dot = attn_dot::AttnDot::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        println!("attn_dot units=64");
        compile(
            define_kernel(&dot).unwrap(),
            &[ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );

        let normalize = [ReadOnly, ReadWrite, WriteOnly];
        let (settings, device, target) = setup(64);
        let board = attn_board::AttnBoard::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        println!("attn_board units=64");
        compile(define_kernel(&board).unwrap(), &normalize);

        let (settings, device, target) = setup(64);
        let history =
            attn_history::AttnHistory::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        println!("attn_history units=64");
        compile(define_kernel(&history).unwrap(), &normalize);
    }
}
