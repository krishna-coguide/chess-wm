//! Gate 0b ladder (stage 1 design (e)): Calypso against Stockfish at fixed
//! nodes on book pairs, every game of a rung in lock step.

use super::selfplay::{PLY_CAP, outcome, splitmix};
use super::tree::{FOUR_PLY, TWO_PLY, decide};
use super::*;
use game::{Game, Move};

// Lock-step steps between progress lines.
const REPORT_STEPS: usize = 32;
const RESULTS: [&str; 4] = ["1-0", "0-1", "1/2-1/2", "*"];

/// How Calypso picks its move in the ladder.
#[derive(Clone, Copy)]
pub enum Variant {
    /// The top raw score.
    Plain,
    /// The 2-ply tree with Stockfish `go depth 1` leaves.
    NnueDepth1,
    /// The 4-ply tree with material quiescence leaves.
    Material4,
}

impl Variant {
    pub const ALL: [Self; 3] = [Self::Plain, Self::NnueDepth1, Self::Material4];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Plain => "plain",
            Self::NnueDepth1 => "nnue-depth1",
            Self::Material4 => "material4",
        }
    }

    pub fn from_str_value(value: &str) -> Option<Self> {
        return Self::ALL
            .into_iter()
            .find(|variant| variant.as_str() == value);
    }
}

// One ladder game from its opening; Calypso plays White if `white`.
struct Live {
    game: Game,
    white: bool,
}

// One rung's totals. Per game Calypso's half points (0 loss, 1 draw, 2
// win) and whether the cap drew it; per pair the sum of both games.
#[derive(Default)]
struct Tally {
    results: [u32; 3],
    capped: u32,
    pentanomial: [u32; 5],
    plies: usize,
    decisions: u32,
    differs: u32,
    leaves: usize,
}

// The openings of a PGN book in file order, replayed from the start: tag
// lines, comments, move numbers and results are dropped, and
// a result ends a game. None for a move that is not legal SAN.
pub(super) fn read_book(text: &str) -> Option<Vec<Game>> {
    // A brace comment runs to `}`, a `;` comment to the end of its line.
    let mut close = None;
    let movetext = text
        .lines()
        .filter(|line| !line.starts_with('['))
        .flat_map(|line| line.chars().chain(['\n']))
        .map(|c| {
            let closes = close == Some(c);
            if close.is_none() {
                close = match c {
                    '{' => Some('}'),
                    ';' => Some('\n'),
                    _ => None,
                };
            }
            let hidden = close.is_some();
            if closes {
                close = None;
            }
            return if hidden { ' ' } else { c };
        })
        .collect::<String>();
    let mut openings = Vec::new();
    let mut game = game::initial();
    for token in movetext.split_whitespace() {
        if RESULTS.contains(&token) {
            openings.push(std::mem::replace(&mut game, game::initial()));
            continue;
        }
        let san = token.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.');
        if !san.is_empty() {
            let mv = Move::from_san(san, &game.board).ok()?;
            game::play(&mut game, mv)?;
        }
    }
    return Some(openings);
}

// The first `pairs` openings, or a seeded draw of `pairs` distinct ones.
// None for too few openings.
fn select(mut openings: Vec<Game>, pairs: usize, seed: Option<u64>) -> Option<Vec<Game>> {
    if pairs > openings.len() {
        return None;
    }
    if let Some(mut state) = seed {
        // Partial Fisher-Yates. The modulo bias is below 2^-47 for any book.
        for i in 0..pairs {
            let left = u64::try_from(openings.len().strict_sub(i)).expect("counts fit in u64");
            let offset = usize::try_from(splitmix(&mut state) % left).expect("below the count");
            openings.swap(i, i.strict_add(offset));
        }
    }
    openings.truncate(pairs);
    return Some(openings);
}

// The UCI moves of a game from the start position.
pub(super) fn uci_moves(game: &Game) -> Vec<String> {
    let square = |s: usize| {
        let file = char::from(b"abcdefgh"[s % 8]);
        return format!("{file}{}", (s / 8).strict_add(1));
    };
    return game
        .events
        .iter()
        .map(|event| {
            let promotion = ["", "q", "r", "b", "n"][event.suffix];
            format!(
                "{}{}{promotion}",
                square(event.origin),
                square(event.destination)
            )
        })
        .collect();
}

// Games start from the start position, so White moves after even plies.
fn calypso_moves(live: &Live) -> bool {
    return live.game.events.len().is_multiple_of(2) == live.white;
}

// Calypso's half points and whether the cap drew it, once the game ends by
// `game::ending`, a draw the mover can claim or PLY_CAP plies.
fn result(live: &Live) -> Option<(usize, bool)> {
    if let Some(end) = outcome(&live.game) {
        let white = game::initial().board.side();
        let calypso = if live.white { white } else { white.inv() };
        let points = end
            .winner()
            .map_or(1, |side| if side == calypso { 2 } else { 0 });
        return Some((points, false));
    }
    return (live.game.events.len() >= PLY_CAP).then_some((1, true));
}

// Stockfish's expected score at `limit` for the side to move of each
// unfinished game.
pub(super) fn leaf_values(
    games: &[&Game],
    limit: Limit,
    stockfish: &mut impl FnMut(&[Job]) -> io::Result<Vec<Answer>>,
) -> io::Result<Vec<f64>> {
    let jobs = games
        .iter()
        .map(|game| Job::Leaf {
            fen: game.board.to_string(),
            limit,
        })
        .collect::<Vec<_>>();
    let answers = stockfish(&jobs)?.into_iter().map(|answer| match answer {
        Answer::Leaf { expected, .. } => expected,
        Answer::Reply(_) | Answer::Oracle { .. } => unreachable!("leaf jobs answer leaves"),
    });
    return Ok(answers.collect());
}

// One rung: every opening twice, Calypso White then Black, in lock step.
// Each step plays Stockfish's move at `nodes` in every running game it is
// to move in, then Calypso's in every running game it is to move in, in one
// decision for the variant. `stockfish` answers jobs in order; `score` is
// as in tree::decide.
fn play_rung(
    openings: &[Game],
    variant: Variant,
    nodes: u64,
    score: &mut impl FnMut(&[&Game], &[Vec<u32>]) -> io::Result<Vec<Vec<f32>>>,
    stockfish: &mut impl FnMut(&[Job]) -> io::Result<Vec<Answer>>,
    report: &impl Fn(String),
) -> io::Result<Tally> {
    let mut live = openings
        .iter()
        .flat_map(|opening| {
            [true, false].map(|white| Live {
                game: opening.clone(),
                white,
            })
        })
        .collect::<Vec<_>>();
    let mut ends = vec![None; live.len()];
    let mut tally = Tally::default();
    let mut steps = 0usize;
    while ends.contains(&None) {
        let theirs = (0..live.len())
            .filter(|&i| ends[i].is_none() && !calypso_moves(&live[i]))
            .collect::<Vec<_>>();
        let jobs = theirs
            .iter()
            // ucinewgame per reply, as every rung since Gate 0b was measured.
            .map(|&i| Job::Reply {
                moves: uci_moves(&live[i].game),
                nodes,
                fresh: true,
            })
            .collect::<Vec<_>>();
        for (&i, answer) in theirs.iter().zip(stockfish(&jobs)?) {
            let Answer::Reply(text) = answer else {
                unreachable!("reply jobs answer replies");
            };
            let game = &mut live[i].game;
            let mv = game::parse_uci(game, &text).ok_or(ErrorKind::InvalidData)?;
            game::play(game, mv).ok_or(ErrorKind::InvalidData)?;
            ends[i] = result(&live[i]);
        }
        let ours = (0..live.len())
            .filter(|&i| ends[i].is_none() && calypso_moves(&live[i]))
            .collect::<Vec<_>>();
        let roots = ours.iter().map(|&i| &live[i].game).collect::<Vec<_>>();
        let leaves = &mut tally.leaves;
        let picks = match variant {
            // One ply one wide: the policy's top move, its leaf never compared.
            Variant::Plain => decide(&roots, &[1], score, &mut |games: &[&Game]| {
                return Ok(vec![0.5; games.len()]);
            })?,
            Variant::NnueDepth1 => decide(&roots, &TWO_PLY, score, &mut |games: &[&Game]| {
                *leaves = leaves.strict_add(games.len());
                return leaf_values(games, Limit::Depth(1), stockfish);
            })?,
            Variant::Material4 => decide(&roots, &FOUR_PLY, score, &mut |games: &[&Game]| {
                *leaves = leaves.strict_add(games.len());
                let values = games
                    .iter()
                    .map(|game| game::material_expected(game::material_qsearch(game)));
                return Ok(values.collect());
            })?,
        };
        for (&i, (pick, plain)) in ours.iter().zip(picks) {
            game::play(&mut live[i].game, pick).expect("decisions are legal");
            tally.decisions = tally.decisions.strict_add(1);
            tally.differs = tally.differs.strict_add(u32::from(pick != plain));
            ends[i] = result(&live[i]);
        }
        steps = steps.strict_add(1);
        if steps.is_multiple_of(REPORT_STEPS) {
            let running = ends.iter().filter(|end| end.is_none()).count();
            report(format!(
                "variant={} nodes={nodes} step={steps} running={running}",
                variant.as_str()
            ));
        }
    }
    let ends = ends.into_iter().flatten().collect::<Vec<_>>();
    for [(a, capped_a), (b, capped_b)] in ends.as_chunks::<2>().0 {
        tally.pentanomial[a.strict_add(*b)] = tally.pentanomial[a.strict_add(*b)].strict_add(1);
        for (points, capped) in [(a, capped_a), (b, capped_b)] {
            tally.results[*points] = tally.results[*points].strict_add(1);
            tally.capped = tally.capped.strict_add(u32::from(*capped));
        }
    }
    tally.plies = live.iter().map(|l| l.game.events.len()).sum();
    return Ok(tally);
}

// The rung's summary line. An empty count reads as 0.
fn line(variant: Variant, nodes: u64, tally: &Tally, seconds: f64) -> String {
    let ratio = |n: f64, d: f64| if d > 0.0 { n / d } else { 0.0 };
    let games = tally.results.iter().copied().fold(0, u32::strict_add);
    let [losses, draws, wins] = tally.results;
    let elo = pentanomial_elo(tally.pentanomial).map_or_else(
        || String::from("score=none elo=none"),
        |(score, elo, margin)| format!("score={score:.4} elo={elo:.1}+-{margin:.1}"),
    );
    let pentanomial = tally.pentanomial.map(|n| n.to_string()).join(",");
    return format!(
        "variant={} nodes={nodes} games={games} wins={wins} draws={draws} losses={losses} capped={} pentanomial={pentanomial} {elo} plies_mean={:.1} wall_s={seconds:.1} tree_differs={:.4} leaves_per_decision={:.2}",
        variant.as_str(),
        tally.capped,
        ratio(tally.plies as f64, f64::from(games)),
        ratio(f64::from(tally.differs), f64::from(tally.decisions)),
        ratio(tally.leaves as f64, f64::from(tally.decisions)),
    );
}

/// Gate 0b ladder of XL with the masters of a version 2 to 5 state
/// against Stockfish (stage 1 design (e)): one rung per node count in
/// `nodes`, each playing `pairs` openings of the PGN `book` (the first
/// ones, or a draw by `seed`) with colors swapped. Calypso decides by
/// `variant` at `depth` visits (1 to 8, else the state's deepest) with
/// LoopCD `omega` (0 is off). Stockfish at `stockfish` runs as `pool`
/// processes for both its moves and the tree's leaves. A game ends on
/// `game::ending`, a draw the mover can claim or a 512-ply cap, a draw
/// counted apart. Reports progress and each rung's line, and returns the
/// rung lines: Calypso's results, pentanomial counts, score and Elo with
/// its 95% margin, mean plies, wall seconds, the share of Calypso's moves
/// where the pick differs from the top raw score and leaves per decision.
/// The caller owns and drains the client and supplies a microsecond clock.
pub fn read_write_ladder(
    client: &Client,
    state: &Path,
    book: &Path,
    pairs: usize,
    variant: Variant,
    nodes: &[u64],
    depth: Option<usize>,
    omega: f32,
    stockfish: &Path,
    pool: usize,
    seed: Option<u64>,
    clock: impl Fn() -> u64,
    memory: impl Fn(bool) -> io::Result<()>,
    report: impl Fn(String),
) -> io::Result<String> {
    if pairs == 0 || pool == 0 || nodes.is_empty() || !omega.is_finite() {
        return Err(ErrorKind::InvalidInput.into());
    }
    let text = std::fs::read_to_string(book)?;
    let openings = read_book(&text).ok_or(ErrorKind::InvalidData)?;
    let openings = select(openings, pairs, seed).ok_or(ErrorKind::InvalidInput)?;
    let (mut d, model, saved, _) = uci::read_xl(client, Some(state))?;
    memory(true)?;
    let depth = depth.unwrap_or(saved);
    if !(1..=uci::VISITS).contains(&depth) {
        return Err(ErrorKind::InvalidInput.into());
    }
    let exits = deepest(depth);
    let mut score = |games: &[&Game], cells: &[Vec<u32>]| {
        let mut scores = d.read_legal_scores(&model, games, cells, &exits, omega)?;
        return Ok(scores.pop().expect("the deepest exit is weighted"));
    };
    let mut processes = (0..pool)
        .map(|_| open_stockfish(stockfish))
        .collect::<io::Result<Vec<_>>>()?;
    let mut jobs = |jobs: &[Job]| read_jobs(&mut processes, jobs, TEMPERATURE);
    let mut lines = Vec::new();
    for &n in nodes {
        let start = clock();
        let tally = play_rung(&openings, variant, n, &mut score, &mut jobs, &report)?;
        // A wall clock can step back.
        let seconds = clock().saturating_sub(start) as f64 / 1e6;
        let rung = line(variant, n, &tally, seconds);
        report(rung.clone());
        lines.push(rung);
    }
    return Ok(lines.join("\n"));
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOOK: &str = "[Event \"?\"]\r\n[Result \"1/2-1/2\"]\r\n\r\n\
        1. Nf3 d5 2. g3 c6 3. Bg2 Nf6 4. d3 Bg4 5. h3 Bh5 6. b3 e6 7. Bb2 Qa5+ 8.\r\n\
        Qd2 Qxd2+ 1/2-1/2\r\n\r\n[Event \"?\"]\r\n[Eco \"E15\"]\r\n\r\n\
        1. d4 Nf6 2. c4 e6 3. Nf3 b6 4. g3 Ba6 {fianchetto; or Bb7} 5. Qa4 Bb7 6. Bg2 c5\r\n\
        7. dxc5 Bxc5 8. O-O Be7 ; the end\r\n1/2-1/2\r\n";

    #[test]
    fn reads_books() {
        let openings = read_book(BOOK).unwrap();
        let lines = openings.iter().map(uci_moves).collect::<Vec<_>>();
        assert_eq!(
            lines,
            [
                "g1f3 d7d5 g2g3 c7c6 f1g2 g8f6 d2d3 c8g4 h2h3 g4h5 b2b3 e7e6 c1b2 d8a5 d1d2 a5d2",
                "d2d4 g8f6 c2c4 e7e6 g1f3 b7b6 g2g3 c8a6 d1a4 a6b7 f1g2 c7c5 d4c5 f8c5 e1g1 c5e7",
            ]
            .map(|line| line.split(' ').collect::<Vec<_>>())
        );
        assert!(read_book("1. e4 e5 2. Ke3 *").is_none());
    }

    // Stockfish mates in one when it can, else plays its first legal move.
    fn reply(moves: &[String]) -> String {
        let mut game = game::initial();
        for text in moves {
            let mv = game::parse_uci(&game, text).unwrap();
            game::play(&mut game, mv).unwrap();
        }
        let legal = game::legal_moves(&game);
        let mates = legal.iter().find(|&&mv| {
            let mut next = game.clone();
            game::play(&mut next, mv).unwrap();
            return game::ending(&next).is_some_and(|end| end.winner().is_some());
        });
        return mates.unwrap_or(&legal[0]).to_string();
    }

    // Each pair starts from a position where Black mates with Qh4. In the
    // second, Calypso prefers Nc6 to it, a threefold repetition, so it
    // loses as White and draws as Black.
    #[test]
    fn tallies_pairs() {
        let openings = [
            "f2f3 c7c6 a2a3 e7e5 g2g4",
            "f2f3 e7e5 g2g4 b8c6 b1c3 c6b8 c3b1 b8c6 b1c3 c6a5 c3b1",
        ]
        .map(|line| {
            let mut game = game::initial();
            for text in line.split(' ') {
                let mv = game::parse_uci(&game, text).unwrap();
                game::play(&mut game, mv).unwrap();
            }
            return game;
        });
        let mut score = |games: &[&Game], _: &[Vec<u32>]| {
            let rows = games.iter().map(|game| {
                let legal = game::legal_moves(game);
                let row = legal.iter().map(|mv| match mv.to_string().as_str() {
                    "a5c6" => 2.0,
                    "d8h4" => 1.0,
                    _ => 0.0,
                });
                return row.collect();
            });
            return Ok(rows.collect());
        };
        let mut stockfish = |jobs: &[Job]| {
            let answers = jobs.iter().map(|job| match job {
                Job::Reply {
                    moves,
                    nodes: 7,
                    fresh: true,
                } => Answer::Reply(reply(moves)),
                _ => panic!("only replies at 7 nodes"),
            });
            return Ok(answers.collect());
        };
        let tally = play_rung(
            &openings,
            Variant::Plain,
            7,
            &mut score,
            &mut stockfish,
            &|_| {},
        )
        .unwrap();
        assert_eq!(tally.results, [2, 1, 1]);
        assert_eq!(tally.pentanomial, [0, 1, 1, 0, 0]);
        assert_eq!((tally.capped, tally.plies), (0, 6 + 6 + 12 + 12));
        assert_eq!((tally.decisions, tally.differs, tally.leaves), (2, 0, 0));
    }
}
