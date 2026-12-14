use crate::KEYS;
use crate::expansion::{invalid, widen};
use cubecl::prelude::*;

const CHANNELS: usize = 64;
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
                let mut sum = 0.0f32;
                for i in 0..CHANNELS {
                    sum += widen(left[u * CHANNELS + i]) * widen(right[k + i]);
                }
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
fn softmax(row: &mut [f32]) -> u32 {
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
    return select(failed, 1u32, 0u32);
}

#[cube]
fn board(row: &mut [f32], shift: &[f32], query: usize, head: usize) -> u32 {
    let mut key = 0usize;
    while key < KEYS {
        let rank = 7 + key / 8 - query / 8;
        let file = 7 + key % 8 - query % 8;
        row[key] = row[key] / 8.0 + shift[head * OFFSETS + rank * 15 + file];
        key += 1;
    }
    return softmax(row);
}

#[cube(launch, no_contraction)]
pub(crate) fn attn_board(shift: &[f32], raw: &mut [f32], bad: &mut [u32]) {
    let u = ABSOLUTE_POS;
    if u < bad.len() {
        let heads = shift.len() / OFFSETS;
        let start = u * KEYS;
        bad[u] = board(
            &mut raw[start..start + KEYS],
            shift,
            u / heads % KEYS,
            u % heads,
        );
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
        failed = softmax(&mut row[0..length]);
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

        let mut row = [0.0; KEYS];
        let mut shift = [0.0; 4 * OFFSETS];
        assert_eq!(board(&mut row, &shift, 0, 0), 0);
        assert_eq!(row.map(f32::to_bits), [(1.0f32 / 64.0).to_bits(); KEYS]);

        // exp(-1), at most 64 positive adds and one division. The longer
        // sum scales a probability below 0.05, so 2e-6 absolute covers both.
        let tolerance = 2e-6;
        // a1 -> h8 (+7,+7) and f3 -> e5 (+2,-1).
        for (query, target, offset) in [(0, 63, 449), (21, 36, 366)] {
            let mut row = [0.0; KEYS];
            shift[offset] = 1.0;
            assert_eq!(board(&mut row, &shift, query, 1), 0, "{query}");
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
            assert_eq!(softmax(&mut scores), 1, "{scores:?}");
        }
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
