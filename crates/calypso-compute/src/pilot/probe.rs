//! Fixed held-out probe (RUN10 spec, section 2): positions from held-out
//! book openings with Stockfish's best lines, scored at the d1 and d4
//! exits for top-1 agreement, cross-entropy, centipawn loss, blunders and
//! entropy.

use super::ladder::uci_moves;
use super::rl::{legal_u32, policy};
use super::selfplay::argmax;
use super::stockfish::score_cp;
use super::*;
use game::{Game, Move};
use std::collections::HashMap;

/// The exits of one probe forward: d1 and d4.
pub(super) const EXITS: [u32; 4] = [1, 0, 0, 1];
/// The rl.csv columns of `columns`.
pub(super) const COLUMNS: &str = "probe_top1_d1,probe_top1_d4,probe_ce_d1,probe_ce_d4,probe_cpl_d1,probe_cpl_d4,probe_blunder_d1,probe_blunder_d4,probe_H_d1,probe_H_d4";
// Nodes of the exact search of an argmax off a position's stored moves.
const SEARCH_NODES: u64 = 20_000;
// A loss of at least this many centipawns is a blunder.
pub(crate) const BLUNDER: f64 = 100.0;

// One probe position: the game from the start, its legal moves and cells,
// and the stored (legal index, score_cp) pairs, best first, in centipawns
// for the side to move.
pub(crate) struct Position {
    pub(crate) game: Game,
    pub(crate) legal: Vec<(Move, usize)>,
    cells: Vec<u32>,
    pub(crate) stored: Vec<(usize, f64)>,
}

impl Position {
    pub(crate) fn search(&self, pick: usize) -> Job {
        return Job::Search {
            moves: uci_moves(&self.game),
            nodes: SEARCH_NODES,
            mv: self.legal[pick].0.to_string(),
        };
    }
}

// One exit's means over the probe.
pub(super) struct Probe {
    top1: f64,
    ce: f64,
    cpl: f64,
    blunder: f64,
    entropy: f64,
}

// The probe positions of a probe file: per line the UCI moves from the
// start, a tab and best-first pairs of a legal move and its score_cp
// (stockfish.rs::score_cp, centipawns for the side to move); `#` lines and
// blank lines are skipped. Err is the first bad line, from 1.
pub(crate) fn read_positions(text: &str) -> Result<Vec<Position>, usize> {
    let read = |line: &str| {
        let (moves, pairs) = line.split_once('\t')?;
        let mut game = game::initial();
        for text in moves.split_whitespace() {
            let mv = game::parse_uci(&game, text)?;
            game::play(&mut game, mv)?;
        }
        let legal = game::legal_cells(&game);
        let words = pairs.split_whitespace().collect::<Vec<_>>();
        let ([_, ..], []) = words.as_chunks::<2>() else {
            return None;
        };
        let stored = words
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[mv, score]| {
                let mv = game::parse_uci(&game, mv)?;
                let at = legal.iter().position(|&(m, _)| m == mv)?;
                let score = score.parse::<f64>().ok().filter(|s| s.is_finite())?;
                return Some((at, score));
            })
            .collect::<Option<Vec<_>>>()?;
        return Some(Position {
            cells: legal_u32(&legal),
            game,
            legal,
            stored,
        });
    };
    return (1..)
        .zip(text.lines())
        .filter(|(_, line)| !line.trim().is_empty() && !line.starts_with('#'))
        .map(|(n, line)| read(line).ok_or(n))
        .collect();
}

// The positions of the probe file at `path`; reports a bad line's number.
pub(super) fn read_probe_file(path: &Path, report: &impl Fn(String)) -> io::Result<Vec<Position>> {
    let positions = read_positions(&std::fs::read_to_string(path)?).map_err(|line| {
        report(format!("probe line {line} is invalid"));
        return io::Error::from(ErrorKind::InvalidData);
    })?;
    if positions.is_empty() {
        return Err(ErrorKind::InvalidInput.into());
    }
    return Ok(positions);
}

// The probe at the d1 and d4 exits from one `score` call at EXITS. An
// argmax off the stored moves takes Stockfish's score of a SEARCH_NODES
// search restricted to it, kept in `searched` by (position, legal index)
// so each is searched once. Its loss is s1 − s, at least 0: a search
// shallower than the stored lines can score a move above line 1.
pub(super) fn evaluate(
    positions: &[Position],
    searched: &mut HashMap<(usize, usize), f64>,
    score: &mut impl FnMut(&[&Game], &[Vec<u32>]) -> io::Result<Vec<Vec<Vec<f32>>>>,
    stockfish: &mut impl FnMut(&[Job]) -> io::Result<Vec<Answer>>,
) -> io::Result<[Probe; 2]> {
    let games = positions.iter().map(|p| &p.game).collect::<Vec<_>>();
    let cells = positions
        .iter()
        .map(|p| p.cells.clone())
        .collect::<Vec<_>>();
    let exits = score(&games, &cells)?;
    let picks = exits
        .iter()
        .map(|exit| {
            let picks = exit.iter().zip(&cells).map(|(s, c)| argmax(s, c));
            return picks.collect::<Vec<_>>();
        })
        .collect::<Vec<_>>();
    let stored = |i: usize, a: usize| {
        let found = positions[i].stored.iter().find(|&&(b, _)| b == a);
        return found.map(|&(_, s)| s);
    };
    let mut missing = picks
        .iter()
        .flat_map(|picks| picks.iter().copied().enumerate())
        .filter(|&(i, a)| stored(i, a).is_none() && !searched.contains_key(&(i, a)))
        .collect::<Vec<_>>();
    missing.sort_unstable();
    missing.dedup();
    let jobs = missing
        .iter()
        .map(|&(i, a)| positions[i].search(a))
        .collect::<Vec<_>>();
    for (&key, answer) in missing.iter().zip(stockfish(&jobs)?) {
        let Answer::Search { cp, mate } = answer else {
            unreachable!("search jobs answer searches");
        };
        searched.insert(key, score_cp(cp, mate));
    }
    let n = positions.len() as f64;
    let probe = |e: usize| {
        let mut sums = [0.0; 5];
        for (i, (scores, &a)) in exits[e].iter().zip(&picks[e]).enumerate() {
            let (best, s1) = positions[i].stored[0];
            let pi = policy(scores);
            let loss = (s1 - stored(i, a).unwrap_or_else(|| searched[&(i, a)])).max(0.0);
            let entropy = pi.iter().filter(|&&p| p > 0.0).map(|p| -p * p.ln());
            let terms = [
                f64::from(u8::from(a == best)),
                -pi[best].ln(),
                loss,
                f64::from(u8::from(loss >= BLUNDER)),
                entropy.sum(),
            ];
            for (sum, term) in sums.iter_mut().zip(terms) {
                *sum += term;
            }
        }
        let [top1, ce, cpl, blunder, entropy] = sums.map(|s| s / n);
        return Probe {
            top1,
            ce,
            cpl,
            blunder,
            entropy,
        };
    };
    return Ok([probe(0), probe(1)]);
}

// The values of COLUMNS.
pub(super) fn columns([d1, d4]: &[Probe; 2]) -> String {
    return format!(
        "{:.4},{:.4},{:.4},{:.4},{:.2},{:.2},{:.4},{:.4},{:.4},{:.4}",
        d1.top1,
        d4.top1,
        d1.ce,
        d4.ce,
        d1.cpl,
        d4.cpl,
        d1.blunder,
        d4.blunder,
        d1.entropy,
        d4.entropy
    );
}

/// The held-out probe (RUN10 spec, section 2) of XL with the masters of a
/// version 2 to 5 `state` over the probe file at `probe`, with Stockfish
/// at `stockfish` as `pool` processes of `hash` MB hash for argmaxes off
/// the stored moves.
/// Returns one line: the position count and the rl.csv probe columns as
/// `name=value`. Reports a bad probe line. The caller owns and drains the client.
pub fn read_probe(
    client: &Client,
    state: &Path,
    probe: &Path,
    stockfish: &Path,
    hash: u32,
    pool: usize,
    memory: impl Fn(bool) -> io::Result<()>,
    report: impl Fn(String),
) -> io::Result<String> {
    if pool == 0 || hash == 0 {
        return Err(ErrorKind::InvalidInput.into());
    }
    let positions = read_probe_file(probe, &report)?;
    let (mut d, model, ..) = uci::read_xl(client, Some(state))?;
    memory(true)?;
    let mut score = |games: &[&Game], cells: &[Vec<u32>]| {
        return d.read_legal_scores(&model, games, cells, &EXITS, 0.0);
    };
    let mut processes = (0..pool)
        .map(|_| open_stockfish(stockfish, hash))
        .collect::<io::Result<Vec<_>>>()?;
    let mut jobs = |jobs: &[Job]| read_jobs(&mut processes, jobs, TEMPERATURE);
    let probe = evaluate(&positions, &mut HashMap::new(), &mut score, &mut jobs)?;
    let values = columns(&probe);
    let pairs = COLUMNS.split(',').zip(values.split(','));
    let pairs = pairs.map(|(name, value)| format!("{name}={value}"));
    return Ok(format!(
        "positions={} {}",
        positions.len(),
        pairs.collect::<Vec<_>>().join(" ")
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_probe_lines() {
        let good = "e2e4 e7e5\tg1f3 40 f1c4 30.5";
        for (text, expected) in [
            (good, Ok(1)),
            // The start position has no moves before the tab.
            ("# v1\n\n\te2e4 30\n   \n# done\n", Ok(1)),
            // e2e4 is White's move, not Black's.
            ("\te2e4 30\ne2e4\te2e4 10\n", Err(2)),
            ("# v1\ne2e5\td2d4 10", Err(2)),
            ("e2e4 e7e5 g1f3 40", Err(1)),
            ("\te2e4", Err(1)),
            ("\te2e4 30 d2d4", Err(1)),
            ("\te2e4 inf", Err(1)),
        ] {
            let read = read_positions(text).map(|positions| positions.len());
            assert_eq!(read, expected, "{text:?}");
        }
        let [position] = read_positions(good).unwrap().try_into().ok().unwrap();
        let mv = |text| {
            let mv = game::parse_uci(&position.game, text).unwrap();
            return position.legal.iter().position(|&(m, _)| m == mv).unwrap();
        };
        assert_eq!(position.stored, [(mv("g1f3"), 40.0), (mv("f1c4"), 30.5)]);
        assert_eq!(
            position.cells,
            legal_u32(&game::legal_cells(&position.game))
        );
    }

    // Three positions; each exit scores one bumped move 1 and the rest 0.
    // d1 picks e2e4 (a1), f1c4 (stored, 10 cp worse) and a7a6 (searched at
    // −150 cp, 130 worse); d4 picks d2d4 (stored, 5 worse), g1f3 (a1) and
    // a7a6 again, which Stockfish searches once.
    #[test]
    fn evaluates_the_probe() {
        let text = "\te2e4 30 d2d4 25 g1f3 20\n\
                    e2e4 e7e5\tg1f3 40 f1c4 30\n\
                    e2e4\te7e5 -20 c7c5 -25";
        let positions = read_positions(text).unwrap();
        let picks = [["e2e4", "f1c4", "a7a6"], ["d2d4", "g1f3", "a7a6"]];
        let mut score = |games: &[&Game], cells: &[Vec<u32>]| {
            let exits = picks.map(|picks| {
                let rows = games
                    .iter()
                    .zip(cells)
                    .zip(picks)
                    .map(|((game, cells), pick)| {
                        let mv = game::parse_uci(game, pick).unwrap();
                        let legal = game::legal_cells(game);
                        let (_, bump) = legal.iter().find(|&&(m, _)| m == mv).unwrap();
                        let bump = u32::try_from(*bump).unwrap();
                        return cells
                            .iter()
                            .map(|&c| f32::from(u8::from(c == bump)))
                            .collect();
                    });
                return rows.collect();
            });
            return Ok(exits.to_vec());
        };
        let mut sent = Vec::new();
        let mut stockfish = |jobs: &[Job]| {
            let answers = jobs.iter().map(|job| {
                let Job::Search { moves, nodes, mv } = job else {
                    panic!("searches only");
                };
                sent.push((moves.join(" "), *nodes, mv.clone()));
                return Answer::Search {
                    cp: -150,
                    mate: None,
                };
            });
            return Ok(answers.collect());
        };
        let mut searched = HashMap::new();
        for _ in 0..2 {
            let [d1, d4] = evaluate(&positions, &mut searched, &mut score, &mut stockfish).unwrap();
            // One move at e/(e + n − 1), the others at 1/(e + n − 1), for
            // 20, 29 and 20 legal moves.
            let e = std::f64::consts::E;
            let entropy = |n: f64| {
                let total = e + n - 1.0;
                return -(e / total) * (e / total).ln() + (n - 1.0) / total * total.ln();
            };
            let bumped = |n: f64| -(e / (e + n - 1.0)).ln();
            let flat = |n: f64| (e + n - 1.0).ln();
            let h = (2.0 * entropy(20.0) + entropy(29.0)) / 3.0;
            for (exit, probe, ce, cpl) in [
                ("d1", d1, bumped(20.0) + flat(29.0) + flat(20.0), 140.0),
                ("d4", d4, flat(20.0) + bumped(29.0) + flat(20.0), 135.0),
            ] {
                // A few logs and exps per position, summed over three.
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-12;
                assert!(close(probe.top1, 1.0 / 3.0), "{exit}");
                assert!(close(probe.cpl, cpl / 3.0), "{exit}");
                assert!(close(probe.ce, ce / 3.0), "{exit}");
                assert!(close(probe.entropy, h), "{exit}");
                assert_eq!(probe.blunder, 1.0 / 3.0);
            }
        }
        assert_eq!(
            sent,
            [(String::from("e2e4"), SEARCH_NODES, String::from("a7a6"))]
        );
    }
}
