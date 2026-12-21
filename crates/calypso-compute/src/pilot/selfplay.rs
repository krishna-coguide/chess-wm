use super::*;
use game::{DrawReason, Game, Outcome};

// A game stops uncounted as a result at this many plies.
pub(super) const PLY_CAP: usize = 512;
// Lock-step plies between progress lines.
const REPORT_STEPS: usize = 64;
// Default depth weights for visits 1 to 4.
pub(super) const DEPTHS: [u32; 4] = [40, 20, 20, 20];
// The four-visit group also exits after visit 1: its argmax against the
// last exit's is the d1-vs-d4 disagreement gauge without another forward.
const GAUGE: [u32; 4] = [1, 0, 0, 1];

// One live game from the start position and the visit depths of White and
// Black: White moves after an even ply count.
struct Live {
    game: Game,
    depths: [usize; 2],
}

// Totals since the start, per mover depth from 1. Each finished game's
// outcome (claims as Repeat3 or Moves50, None at the cap) and plies.
#[derive(Default)]
struct Stats {
    plies: [u32; 4],
    micros: [u64; 4],
    gauged: u32,
    disagree: u32,
    ends: Vec<(Option<Outcome>, u32)>,
}

// splitmix64 (Steele, Lea and Flood 2014): the seeded source of depth draws
// and move samples. Wrapping arithmetic is the method.
pub(super) fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    return z ^ (z >> 31);
}

// A fresh game whose sides draw their depths with `draw`, addressed by one
// random word and the side as lane.
fn fresh(depths: &[u32], state: &mut u64) -> Live {
    let word = u32::try_from(splitmix(state) >> 32).expect("the high half fits in u32");
    return Live {
        game: game::initial(),
        depths: [0, 1].map(|side| draw(word, side, depths)),
    };
}

// Index of the highest legal score; equal scores, including signed zeros,
// favor the lowest cell, as in game::choose.
pub(super) fn argmax(scores: &[f32], cells: &[u32]) -> usize {
    return (0..scores.len())
        .max_by(|&a, &b| {
            scores[a]
                .partial_cmp(&scores[b])
                .expect("finite scores are comparable")
                .then_with(|| cells[b].cmp(&cells[a]))
        })
        .expect("a live game has a legal move");
}

// A legal index drawn from the softmax over legal scores at temperature
// `tau`. FP64 weights are relative to the top score, so the total is at
// least 1. A 53-bit uniform below 1 times the total rounds below the total,
// and the running sum ends at exactly the total, so some prefix exceeds it.
pub(super) fn sample(scores: &[f32], tau: f64, state: &mut u64) -> usize {
    let top = f64::from(scores.iter().copied().fold(f32::MIN, f32::max));
    let weights = scores
        .iter()
        .map(|&s| ((f64::from(s) - top) / tau).exp())
        .collect::<Vec<_>>();
    let total = weights.iter().sum::<f64>();
    let u = (splitmix(state) >> 11) as f64 / (1u64 << 53) as f64 * total;
    let mut sum = 0.0;
    return weights
        .iter()
        .position(|w| {
            sum += w;
            u < sum
        })
        .expect("the uniform is below the total");
}

// A forced ending, else a draw the side to move can claim.
pub(super) fn outcome(game: &Game) -> Option<Outcome> {
    let Some(claims) = game::claims(game, None) else {
        return game::ending(game);
    };
    if claims.threefold {
        return Some(Outcome::Draw(DrawReason::Repeat3));
    }
    return claims
        .fifty_moves
        .then_some(Outcome::Draw(DrawReason::Moves50));
}

// One ply of every live game. Games are grouped by the mover's depth before
// any plays, so a refilled game waits for the next step. Each group is one
// `score` call over its games and legal cells, returning per nonzero exit,
// per game and per cell; the last exit's scores pick by sampling at `tau`.
// Finished games are recorded and replaced.
fn step(
    live: &mut [Live],
    depths: &[u32],
    tau: f64,
    state: &mut u64,
    stats: &mut Stats,
    score: &mut impl FnMut(&[&Game], &[Vec<u32>], &[u32]) -> io::Result<Vec<Vec<Vec<f32>>>>,
    clock: &impl Fn() -> u64,
) -> io::Result<()> {
    let movers = live
        .iter()
        .map(|l| l.depths[l.game.events.len() % 2])
        .collect::<Vec<_>>();
    for depth in 1..=GAUGE.len() {
        let group = (0..live.len())
            .filter(|&i| movers[i] == depth)
            .collect::<Vec<_>>();
        if group.is_empty() {
            continue;
        }
        let start = clock();
        let legal = group
            .iter()
            .map(|&i| game::legal_cells(&live[i].game))
            .collect::<Vec<_>>();
        let index = |cell: usize| u32::try_from(cell).expect("cells fit in u32");
        let cells = legal
            .iter()
            .map(|moves| moves.iter().map(|&(_, cell)| index(cell)).collect())
            .collect::<Vec<Vec<u32>>>();
        let exits = if depth == GAUGE.len() {
            GAUGE.to_vec()
        } else {
            deepest(depth)
        };
        let games = group.iter().map(|&i| &live[i].game).collect::<Vec<_>>();
        let scores = score(&games, &cells, &exits)?;
        let last = scores.last().expect("the last exit is nonzero");
        for (k, &i) in group.iter().enumerate() {
            let pick = sample(&last[k], tau, state);
            if depth == GAUGE.len() {
                let first = argmax(&scores[0][k], &cells[k]);
                let differs = first != argmax(&last[k], &cells[k]);
                stats.gauged = stats.gauged.strict_add(1);
                stats.disagree = stats.disagree.strict_add(u32::from(differs));
            }
            let current = &mut live[i];
            game::play(&mut current.game, legal[k][pick].0).expect("legal moves play");
            let end = outcome(&current.game);
            let plies = current.game.events.len();
            if end.is_some() || plies >= PLY_CAP {
                let plies = u32::try_from(plies).expect("the cap fits in u32");
                stats.ends.push((end, plies));
                *current = fresh(depths, state);
            }
        }
        let n = u32::try_from(group.len()).expect("live games fit in u32");
        // A wall clock can step back.
        let elapsed = clock().saturating_sub(start);
        let slot = depth.strict_sub(1);
        stats.plies[slot] = stats.plies[slot].strict_add(n);
        stats.micros[slot] = stats.micros[slot].strict_add(elapsed);
    }
    return Ok(());
}

// Plies, finished games by result, the mean and upper median length, the
// d1-vs-d4 argmax disagreement rate and plies per second of wall time per
// depth group. An empty count reads as 0.
fn line(stats: &Stats) -> String {
    let ratio = |n: f64, d: f64| if d > 0.0 { n / d } else { 0.0 };
    let plies = stats.plies.iter().copied().fold(0, u32::strict_add);
    let mut lengths = stats.ends.iter().map(|&(_, n)| n).collect::<Vec<_>>();
    lengths.sort_unstable();
    let done = u32::try_from(lengths.len()).expect("games fit in u32");
    let total = lengths.iter().copied().fold(0, u32::strict_add);
    let median = lengths.get(lengths.len() / 2).copied().unwrap_or_default();
    let ends = stats.ends.iter().map(|&(end, _)| end);
    let white = game::initial().board.side();
    let wins = |side| {
        let won = ends
            .clone()
            .filter(|end| end.is_some_and(|o| o.winner() == Some(side)));
        return won.count();
    };
    let draws = ends
        .clone()
        .filter(|end| end.is_some_and(|o| o.winner().is_none()));
    let capped = ends.clone().filter(Option::is_none);
    let rates = (1..)
        .zip(stats.plies.iter().zip(stats.micros))
        .map(|(d, (&n, us))| format!("d{d}={:.0}", ratio(f64::from(n) * 1e6, us as f64)));
    return format!(
        "plies={plies} games={done} white={} black={} draws={} capped={} length_mean={:.1} length_median={median} d1_d4_disagree={:.4} wall_plies_per_s {}",
        wins(white),
        wins(white.inv()),
        draws.count(),
        capped.count(),
        ratio(f64::from(total), f64::from(done)),
        ratio(f64::from(stats.disagree), f64::from(stats.gauged)),
        rates.collect::<Vec<_>>().join(" "),
    );
}

// The last progress line and each result's count, in first-finished order.
fn summary(stats: &Stats) -> String {
    let mut counts: Vec<(Option<Outcome>, u32)> = Vec::new();
    for &(end, _) in &stats.ends {
        match counts.iter_mut().find(|(seen, _)| *seen == end) {
            Some((_, n)) => *n = n.strict_add(1),
            None => counts.push((end, 1)),
        }
    }
    let ends = counts.iter().map(|(end, n)| match end {
        Some(outcome) => format!("{outcome}: {n}"),
        None => format!("{PLY_CAP}-ply cap: {n}"),
    });
    return format!(
        "{}\nends: {}",
        line(stats),
        ends.collect::<Vec<_>>().join(", ")
    );
}

/// Self-play of XL with the masters of a version 2 to 5 state: `games`
/// games in lock step from the start position, each refilled when it ends,
/// until at least `plies` plies. Each side's visit depth d is drawn per game
/// with weight `depths[d - 1]` (at most four, the last nonzero; None is
/// 40,20,20,20). Each ply samples a legal move from the softmax of the
/// mover's raw scores at temperature `tau` (above 0) with LoopCD extrapolation
/// `omega` (0 is off). A game ends on `game::ending`, a draw the mover can
/// claim, or at 512 plies. Reports a line every 64 steps and returns the
/// summary: plies per second per depth, results, lengths and the share of
/// four-visit plies whose one-visit argmax differs. The caller owns and
/// drains the client and supplies a microsecond clock.
pub fn read_write_selfplay(
    client: &Client,
    state: &Path,
    games: usize,
    plies: u32,
    depths: Option<Vec<u32>>,
    omega: f32,
    tau: f64,
    seed: u64,
    clock: impl Fn() -> u64,
    memory: impl Fn(bool) -> io::Result<()>,
    report: impl Fn(String),
) -> io::Result<String> {
    let depths = depths.unwrap_or_else(|| DEPTHS.to_vec());
    if games == 0 || !drawable(&depths) || !(tau.is_finite() && tau > 0.0) || !omega.is_finite() {
        return Err(ErrorKind::InvalidInput.into());
    }
    let (mut d, model, ..) = uci::read_xl(client, Some(state))?;
    memory(true)?;
    let mut score = |games: &[&Game], cells: &[Vec<u32>], exits: &[u32]| {
        d.read_legal_scores(&model, games, cells, exits, omega)
    };
    let mut rng = seed;
    let mut live = (0..games)
        .map(|_| fresh(&depths, &mut rng))
        .collect::<Vec<_>>();
    let mut stats = Stats::default();
    let mut steps = 0usize;
    while stats.plies.iter().copied().fold(0, u32::strict_add) < plies {
        step(
            &mut live, &depths, tau, &mut rng, &mut stats, &mut score, &clock,
        )?;
        steps = steps.strict_add(1);
        if steps.is_multiple_of(REPORT_STEPS) {
            report(format!("step={steps} {}", line(&stats)));
        }
    }
    return Ok(summary(&stats));
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    // Positions along a seeded random line from the start.
    fn line_positions(seed: u64) -> Vec<Game> {
        let mut rng = seed;
        let mut game = game::initial();
        let mut seen = vec![game.clone()];
        while seen.len() < 60 && outcome(&game).is_none() {
            let moves = game::legal_cells(&game);
            let n = u64::try_from(moves.len()).expect("move counts fit in u64");
            let pick = usize::try_from(splitmix(&mut rng) % n).expect("an index fits");
            game::play(&mut game, moves[pick].0).expect("legal moves play");
            seen.push(game.clone());
        }
        return seen;
    }

    #[test]
    fn argmax_picks_like_choose() {
        let values = [-1.0, -0.0, 0.0, 1.0];
        let mut rng = 3;
        for game in line_positions(1) {
            // Four values over every cell: most decisions tie at the top.
            let full = (0..MOVE_COUNT)
                .map(|_| values[usize::try_from(splitmix(&mut rng) >> 62).expect("two bits")])
                .collect::<Vec<f32>>();
            let legal = game::legal_cells(&game);
            let cells = legal
                .iter()
                .map(|&(_, c)| u32::try_from(c).expect("cells fit"))
                .collect::<Vec<_>>();
            let row = legal.iter().map(|&(_, c)| full[c]).collect::<Vec<_>>();
            let pick = legal[argmax(&row, &cells)].0;
            assert_eq!(Some(pick), game::choose(&game, &full), "{}", game.board);
        }
    }

    // Scores from a hash of exit, ply count and cell. Only live games with
    // their legal cells and a depth's exits may be scored.
    fn fake(games: &[&Game], cells: &[Vec<u32>], exits: &[u32]) -> Vec<Vec<Vec<f32>>> {
        assert!(exits == GAUGE || exits == deepest(exits.len()), "{exits:?}");
        let exits = (0u64..).zip(exits).filter(|(_, w)| **w > 0);
        return exits
            .map(|(exit, _)| {
                let rows = games.iter().zip(cells).map(|(game, cells)| {
                    assert!(outcome(game).is_none() && game.events.len() < PLY_CAP);
                    let legal = game::legal_cells(game);
                    assert!(
                        legal
                            .iter()
                            .map(|&(_, c)| c)
                            .eq(cells.iter().map(|&c| usize::try_from(c).unwrap()))
                    );
                    let plies = u64::try_from(game.events.len()).unwrap();
                    let hash = |cell: u32| {
                        let mut key = (exit << 40) ^ (plies << 20) ^ u64::from(cell);
                        f32::from(u16::try_from(splitmix(&mut key) >> 56).unwrap()) / 64.0
                    };
                    return cells.iter().copied().map(hash).collect();
                });
                return rows.collect();
            })
            .collect();
    }

    #[test]
    fn steps_refill_and_count() {
        let (games, steps) = (6u32, 600);
        let mut rng = 11;
        let depths = [1, 1, 1, 1];
        let mut live = (0..games)
            .map(|_| fresh(&depths, &mut rng))
            .collect::<Vec<_>>();
        let mut stats = Stats::default();
        let ticks = Cell::new(0u64);
        let clock = || {
            ticks.set(ticks.get().strict_add(1));
            return ticks.get();
        };
        let mut score = |g: &[&Game], c: &[Vec<u32>], e: &[u32]| Ok(fake(g, c, e));
        for _ in 0..steps {
            step(
                &mut live, &depths, 1.0, &mut rng, &mut stats, &mut score, &clock,
            )
            .unwrap();
            for current in &live {
                assert!(outcome(&current.game).is_none() && current.game.events.len() < PLY_CAP);
            }
        }
        let plies = stats.plies.iter().copied().fold(0, u32::strict_add);
        assert_eq!(plies, games.strict_mul(steps));
        let ended = stats.ends.iter().map(|&(_, n)| n).fold(0, u32::strict_add);
        let open = live.iter().map(|l| l.game.events.len()).sum::<usize>();
        assert_eq!(u32::try_from(open).unwrap().strict_add(ended), plies);
        assert!(stats.ends.len() > 2, "{}", summary(&stats));
        for (end, n) in &stats.ends {
            assert!(
                end.is_some() || usize::try_from(*n).unwrap() == PLY_CAP,
                "{end:?} {n}"
            );
        }
        assert!(stats.plies.iter().all(|&n| n > 0), "{:?}", stats.plies);
        assert_eq!(stats.gauged, stats.plies[3]);
        assert!(stats.disagree > 0 && stats.disagree < stats.gauged);
        assert!(stats.micros.iter().all(|&us| us > 0));
    }
}
