//! Frozen Stockfish probe. Only the offline grading of an unlisted move
//! uses search; the model sees the board once and chooses before grading.

use super::model::{V2Model, read_net};
use crate::pilot::dispatch::{Dispatch, Projection};
use crate::pilot::probe::{BLUNDER, Position, read_positions};
use crate::pilot::score_cp;
use crate::{Answer, Job, TEMPERATURE, open_stockfish, read_jobs};
use cubecl::prelude::*;
use game::MOVE_COUNT;
use game::v2::{BOARD_BF16_LEN, encode_game};
use std::fs;
use std::io::{self, ErrorKind};
use std::path::{Path, PathBuf};

// Boards per forward pass, and MB of hash per Stockfish process as in v1.
const BATCH: usize = 512;
const HASH: u32 = 1;

// Means over the probe. Agreement and blunder rates are fractions.
pub(crate) struct Probe {
    // Fraction matching the first stored move.
    top1: f64,
    // Legal-policy cross-entropy against the first move, in nats.
    ce: f64,
    // Nonnegative centipawn loss.
    cpl: f64,
    // Centipawn loss after capping each position at 300 cp.
    cpl_cap300: f64,
    // Fraction losing at least 100 cp.
    blunder_100: f64,
}

impl Probe {
    pub(crate) const COLUMNS: &str = "top1,ce,cpl,cpl_cap300,blunder_100";

    // The values of COLUMNS.
    pub(crate) fn values(&self) -> String {
        return format!(
            "{:.4},{:.4},{:.2},{:.2},{:.4}",
            self.top1, self.ce, self.cpl, self.cpl_cap300, self.blunder_100
        );
    }

    pub(crate) fn pairs(&self) -> String {
        let values = self.values();
        let pairs = Self::COLUMNS.split(',').zip(values.split(','));
        let pairs = pairs.map(|(name, value)| format!("{name}={value}"));
        return pairs.collect::<Vec<_>>().join(" ");
    }
}

/// The frozen probe file and the Stockfish that grades picks it doesn't list.
#[derive(Debug, Clone)]
pub struct V2Grader {
    pub probe: PathBuf,
    /// A bare name searches PATH.
    pub stockfish: PathBuf,
    /// Stockfish processes.
    pub pool: usize,
}

impl V2Grader {
    // Fails now rather than at the first save.
    pub(crate) fn check(&self) -> io::Result<()> {
        read(&fs::read_to_string(&self.probe)?)?;
        if self.pool == 0 {
            return Err(ErrorKind::InvalidInput.into());
        }
        open_stockfish(&self.stockfish, HASH)?;
        return Ok(());
    }

    // The probe of a net, in batches that fit beside a training state.
    pub(crate) fn read(&self, d: &mut Dispatch, model: &V2Model<Projection>) -> io::Result<Probe> {
        let score = |planes: &[u16], _| {
            let batches = planes.chunks(BATCH.strict_mul(BOARD_BF16_LEN));
            let logits = batches.map(|batch| {
                d.forward_policy_logits(model, batch.to_vec(), batch.len() / BOARD_BF16_LEN)
            });
            Ok(logits.collect::<io::Result<Vec<_>>>()?.concat())
        };
        let search = |jobs: &[Job]| {
            let mut processes = (0..self.pool)
                .map(|_| open_stockfish(&self.stockfish, HASH))
                .collect::<io::Result<Vec<_>>>()?;
            read_jobs(&mut processes, jobs, TEMPERATURE)
        };
        return evaluate(&fs::read_to_string(&self.probe)?, score, search);
    }
}

/// Grades the net of a save and returns one line of `name=value` pairs. The
/// caller owns and drains the client.
pub fn read_v2_probe(client: &Client, state: &Path, grader: &V2Grader) -> io::Result<String> {
    grader.check()?;
    let (mut d, model) = read_net(client, state)?;
    return Ok(grader.read(&mut d, &model)?.pairs());
}

fn read(text: &str) -> io::Result<Vec<Position>> {
    let positions = read_positions(text).map_err(|line| {
        io::Error::new(ErrorKind::InvalidData, format!("invalid probe line {line}"))
    })?;
    if positions.is_empty() {
        return Err(ErrorKind::InvalidInput.into());
    }
    return Ok(positions);
}

// Evaluate v1 probe TSV. Score BF16 boards in file order, returning
// `MOVE_COUNT` finite logits per board. Only unlisted picks need the
// restricted Stockfish searches; return one answer per job in order.
fn evaluate(
    text: &str,
    mut score: impl FnMut(&[u16], usize) -> io::Result<Vec<f32>>,
    mut search: impl FnMut(&[Job]) -> io::Result<Vec<Answer>>,
) -> io::Result<Probe> {
    let positions = read(text)?;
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
