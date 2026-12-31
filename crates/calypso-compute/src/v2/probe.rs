//! Frozen Stockfish probe. Only the offline grading of an unlisted move
//! uses search; the model sees the board once and chooses before grading.

use crate::pilot::probe::{BLUNDER, read_positions};
use crate::pilot::score_cp;
use crate::{Answer, Job};
use game::MOVE_COUNT;
use game::v2::encode_game;
use std::io::{self, ErrorKind};

/// Means over the probe. Agreement and blunder rates are fractions.
pub struct Probe {
    /// Fraction matching the first stored move.
    pub top1: f64,
    /// Legal-policy cross-entropy against the first move, in nats.
    pub ce: f64,
    /// Nonnegative centipawn loss.
    pub cpl: f64,
    /// Centipawn loss after capping each position at 300 cp.
    pub cpl_cap300: f64,
    /// Fraction losing at least 100 cp.
    pub blunder_100: f64,
}

/// Evaluate v1 probe TSV. Score BF16 boards in file order, returning
/// `MOVE_COUNT` finite logits per board. Only unlisted picks need the
/// restricted Stockfish searches; return one answer per job in order.
pub fn evaluate(
    text: &str,
    mut score: impl FnMut(&[u16], usize) -> io::Result<Vec<f32>>,
    mut search: impl FnMut(&[Job]) -> io::Result<Vec<Answer>>,
) -> io::Result<Probe> {
    let positions = read_positions(text).map_err(|line| {
        io::Error::new(ErrorKind::InvalidData, format!("invalid probe line {line}"))
    })?;
    if positions.is_empty() {
        return Err(ErrorKind::InvalidInput.into());
    }
    let boards = positions.len();
    let planes = positions
        .iter()
        .flat_map(|p| encode_game(&p.game))
        .collect::<Vec<_>>();
    let logits = score(&planes, boards)?;
    let (rows, tail) = logits.as_chunks::<MOVE_COUNT>();
    if rows.len() != boards || !tail.is_empty() {
        return Err(ErrorKind::InvalidData.into());
    }
    let mut top1 = 0.0;
    let mut ce = 0.0;
    let mut jobs = Vec::new();
    let mut picks = Vec::with_capacity(boards);
    for (position, row) in positions.iter().zip(rows) {
        let mv = game::choose(&position.game, row).ok_or(ErrorKind::InvalidData)?;
        let legal = &position.legal;
        let pick = legal
            .iter()
            .position(|&(m, _)| m == mv)
            .ok_or(ErrorKind::InvalidData)?;
        let (best, _) = position.stored[0];
        top1 += f64::from(u8::from(pick == best));
        // Shift before exponentiating and keep log p in FP64, even if p underflows.
        let peak = f64::from(row[legal[pick].1]);
        let total = legal
            .iter()
            .map(|&(_, c)| (f64::from(row[c]) - peak).exp())
            .sum::<f64>();
        ce += total.ln() + (peak - f64::from(row[legal[best].1]));
        let stored = position
            .stored
            .iter()
            .find_map(|&(i, cp)| (i == pick).then_some(cp));
        if stored.is_none() {
            jobs.push(position.search(pick));
        }
        picks.push(stored);
    }
    let mut answers = if jobs.is_empty() {
        Vec::new()
    } else {
        search(&jobs)?
    }
    .into_iter();
    let mut cpl = 0.0;
    let mut capped = 0.0;
    let mut blunders = 0.0;
    for (position, pick) in positions.iter().zip(picks) {
        let cp = if let Some(stored) = pick {
            stored
        } else {
            let Some(Answer::Search { cp, mate }) = answers.next() else {
                return Err(ErrorKind::InvalidData.into());
            };
            score_cp(cp, mate)
        };
        let loss = (position.stored[0].1 - cp).max(0.0);
        cpl += loss;
        capped += loss.min(300.0);
        blunders += f64::from(u8::from(loss >= BLUNDER));
    }
    if answers.next().is_some() || !cpl.is_finite() {
        return Err(ErrorKind::InvalidData.into());
    }
    let n = boards as f64;
    return Ok(Probe {
        top1: top1 / n,
        ce: ce / n,
        cpl: cpl / n,
        cpl_cap300: capped / n,
        blunder_100: blunders / n,
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use game::MOVE_COUNT;
    use game::v2::BOARD_BF16_LEN;

    #[test]
    fn grades_legal_picks_against_stored_and_searched_scores() {
        let text = "# best first\n\n\tg1f3 10 d2d4 0\n\
                    e2e4\te7e5 -20\n\
                    e2e4 e7e5\tg1f3 40 f1c4 -60\n\
                    \td2d4 30";
        let score = |planes: &[u16], n| {
            assert_eq!(n, 4);
            assert_eq!(planes.len(), 4 * BOARD_BF16_LEN);
            let mut logits = vec![999.0; 4 * MOVE_COUNT];
            let rows = logits.as_chunks_mut::<MOVE_COUNT>().0;
            // g1f3 beats d2d4 on cell number, even at signed zero. The
            // second row picks a7a6 in Black's frame, then f1c4 and b1c3.
            rows[0].fill(-1.0);
            rows[0][(6 * 64 + 21) * 5] = -0.0;
            rows[0][(11 * 64 + 27) * 5] = 0.0;
            rows[1][(8 * 64 + 16) * 5] = 1000.0;
            rows[2][(5 * 64 + 26) * 5] = 1000.0;
            rows[3][(64 + 18) * 5] = 1000.0;
            for row in rows {
                row[0] = 2000.0; // Illegal: never picked or included in CE.
            }
            return Ok(logits);
        };
        let search = |jobs: &[Job]| {
            let sent = jobs.iter().map(|job| {
                let Job::Search { moves, nodes, mv } = job else {
                    panic!("expected a restricted search");
                };
                return (moves.join(" "), *nodes, mv.as_str());
            });
            assert_eq!(
                sent.collect::<Vec<_>>(),
                [
                    (String::from("e2e4"), 20_000, "a7a6"),
                    (String::new(), 20_000, "b1c3")
                ]
            );
            return Ok(vec![
                Answer::Search { cp: 0, mate: None },
                Answer::Search {
                    cp: 0,
                    mate: Some(-2),
                },
            ]);
        };
        let probe = evaluate(text, score, search).unwrap();
        // Losses: 0, max(-20 - 0, 0), exactly 100, and 30 - (-1980).
        assert_eq!(probe.top1, 0.25);
        assert_eq!(probe.cpl, 527.5);
        assert_eq!(probe.cpl_cap300, 100.0);
        assert_eq!(probe.blunder_100, 0.5);
        // 20, 20, 29 and 20 legal moves; a few dozen FP64 sums and logs.
        let e = std::f64::consts::E;
        let ce = ((2.0 + 18.0 / e).ln() + 2.0 * (19.0 + e).ln() + (28.0 + e).ln()) / 4.0;
        assert!((probe.ce - ce).abs() < 1e-12, "{} vs {ce}", probe.ce);
    }

    #[test]
    fn rejects_incomplete_or_invalid_probes() {
        for text in [
            "# empty",
            "e2e5\td7d5 0",
            "\te7e5 1",
            "\te2e4 0 d2d4",
            "\te2e4 NaN",
        ] {
            assert!(
                evaluate(text, |_, _| unreachable!(), |_| unreachable!()).is_err(),
                "{text:?}"
            );
        }
        for n in [0, MOVE_COUNT - 1, MOVE_COUNT * 2] {
            assert!(
                evaluate("\te2e4 1", |_, _| Ok(vec![0.0; n]), |_| unreachable!()).is_err(),
                "{n}"
            );
        }
    }
}
