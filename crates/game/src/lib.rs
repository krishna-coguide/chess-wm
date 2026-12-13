//! Checked standard chess replay. See docs/calypso/player.md, One decision,
//! and docs/calypso/learning.md, Rules and exceptions.

use owlchess::{Board, Color, Coord, MoveKind, RawBoard, movegen, types::OutcomeFilter};
pub use owlchess::{DrawReason, Move, MoveList, Outcome};

const SQUARES: usize = 64;
const SUFFIXES: usize = 5;
const FIVEFOLD: usize = 5;
const THREEFOLD: usize = 3;
const FIFTY_MOVE_PLIES: u16 = 100;

/// Raw score cells per decision, including illegal choices (docs/calypso/player.md).
pub const MOVE_COUNT: usize = SQUARES.strict_mul(SQUARES).strict_mul(SUFFIXES);

/// A legal prefix in plies (docs/calypso/learning.md). Treat fields as read-only:
/// only records built by `initial` and advanced by `play` are valid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Game {
    /// Current position with the real halfmove clock and en passant marker.
    pub board: Board,
    /// One repetition key per prior position in order, not playable boards.
    pub past: Vec<RawBoard>,
    /// One absolute event per completed ply in order, excluding the start.
    pub events: Vec<Event>,
}

/// One completed ply (docs/calypso/player.md). Squares run a1=0 to h1=7 through h8=63.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Event {
    /// Actual mover: true for Black.
    pub black: bool,
    /// Absolute source square (king for castling).
    pub origin: usize,
    /// Absolute landing square (king for castling, moving pawn for en passant).
    pub destination: usize,
    /// Promotion index: none, queen, rook, bishop, knight = 0 through 4.
    pub suffix: usize,
}

/// Standard start at zero plies (docs/calypso/player.md).
pub fn initial() -> Game {
    return Game {
        board: Board::initial(),
        past: Vec::new(),
        events: Vec::new(),
    };
}

/// Parse one absolute UCI move into a candidate, not a promise of legality.
/// Returns None for malformed or null moves.
pub fn parse_uci(game: &Game, text: &str) -> Option<Move> {
    // The upstream parser slices at byte offsets 2 and 4.
    if !text.is_ascii() {
        return None;
    }
    let mv = Move::from_uci(text, &game.board).ok()?;
    return (mv != Move::NULL).then_some(mv);
}

/// Advance one ply and return its target cell (docs/calypso/player.md):
/// `(origin * 64 + destination) * 5 + suffix` as in `Event` but reflecting
/// both ranks for Black. Illegal moves and ended games return None unchanged.
pub fn play(game: &mut Game, mv: Move) -> Option<usize> {
    if ending(game).is_some() {
        return None;
    }
    let next = game.board.make_move(mv).ok()?;
    let (event, target) = notation(game.board.side(), mv);
    game.past.push(repetition_key(&game.board));
    game.events.push(event);
    game.board = next;
    return Some(target);
}

// The same rank reflection maps absolute squares to mover squares and back.
fn frame(side: Color, square: usize) -> usize {
    if side == Color::Black {
        return Coord::from_index(square).flipped_rank().index();
    }
    return square;
}

fn notation(side: Color, mv: Move) -> (Event, usize) {
    // owlchess numbers from a8 rather than a1.
    let event = Event {
        black: side == Color::Black,
        origin: mv.src().flipped_rank().index(),
        destination: mv.dst().flipped_rank().index(),
        suffix: match mv.kind() {
            MoveKind::PromoteQueen => 1,
            MoveKind::PromoteRook => 2,
            MoveKind::PromoteBishop => 3,
            MoveKind::PromoteKnight => 4,
            _ => 0,
        },
    };
    let target = frame(side, event.origin)
        .strict_mul(SQUARES)
        .strict_add(frame(side, event.destination))
        .strict_mul(SUFFIXES)
        .strict_add(event.suffix);
    return (event, target);
}

// FIDE Arts. 3 and 9: a double push matters only if a legal capture exists.
fn repetition_key(board: &Board) -> RawBoard {
    let mut key = *board.raw();
    key.move_counter = 0;
    key.move_number = 0;
    if key.ep_source.is_some()
        && !movegen::legal::gen_all(board)
            .iter()
            .any(|mv| mv.kind() == MoveKind::Enpassant)
    {
        key.ep_source = None;
    }
    return key;
}

fn occurrences(past: &[RawBoard], board: &Board, reversible: u16) -> usize {
    // No position before a capture or pawn move can return.
    if reversible == 0 {
        return 1;
    }
    let current = repetition_key(board);
    return past
        .iter()
        .rev()
        .take(usize::from(reversible))
        .filter(|prior| **prior == current)
        .count()
        .strict_add(1);
}

fn live_occurrences(game: &Game) -> Result<usize, Outcome> {
    if let Some(outcome) = game.board.calc_outcome()
        && outcome.passes(OutcomeFilter::Strict)
    {
        return Err(outcome);
    }
    let count = occurrences(&game.past, &game.board, game.board.raw().move_counter);
    if count >= FIVEFOLD {
        return Err(Outcome::Draw(DrawReason::Repeat5));
    }
    return Ok(count);
}

/// Forced outcome after the last ply, not a claim or recording cutoff
/// (docs/calypso/learning.md; FIDE Arts. 5 and 9). Dead positions covered:
/// bare kings, one minor against a bare king, or only bishops on one square
/// color besides kings. Mate takes precedence at 150 reversible plies.
pub fn ending(game: &Game) -> Option<Outcome> {
    return live_occurrences(game).err();
}

/// Independent draw claims for the side to move (docs/calypso/learning.md).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Claims {
    /// At least three occurrences of the same position.
    pub threefold: bool,
    /// At least 100 plies without a pawn move or capture.
    pub fifty_moves: bool,
}

/// Claims now or by one intended absolute move (docs/calypso/learning.md).
/// None for an ended game or illegal move. A declaration precedes play,
/// even when playing the move would end the game (FIDE 9.2.1 and 9.3.1).
pub fn claims(game: &Game, intended: Option<Move>) -> Option<Claims> {
    let mut count = live_occurrences(game).ok()?;
    let mut clock = game.board.raw().move_counter;
    if let Some(mv) = intended {
        let next = game.board.make_move(mv).ok()?;
        clock = next.raw().move_counter;
        // The current board is absent from past and has the opposite turn.
        count = occurrences(&game.past, &next, clock.saturating_sub(1));
    }
    return Some(Claims {
        threefold: count >= THREEFOLD,
        fifty_moves: clock >= FIFTY_MOVE_PLIES,
    });
}

/// Legal absolute moves for this ply, empty after an ending (docs/calypso/player.md).
pub fn legal_moves(game: &Game) -> MoveList {
    if ending(game).is_some() {
        return MoveList::new();
    }
    return movegen::legal::gen_all(&game.board);
}

/// Resolve a mover-frame target cell to its legal absolute move, if any
/// (docs/calypso/player.md). Apply it with `play` against the current board.
pub fn resolve(game: &Game, cell: usize) -> Option<Move> {
    return legal_moves(game)
        .iter()
        .copied()
        .find(|mv| notation(game.board.side(), *mv).1 == cell);
}

/// Highest scoring legal absolute move for `play` (docs/calypso/player.md).
/// Equal scores, including signed zeros, favor the lowest mover-frame cell.
/// On None, check `ending`: live games require exactly `MOVE_COUNT` finite
/// raw scores in `play` target order, even for illegal cells.
pub fn choose(game: &Game, scores: &[f32]) -> Option<Move> {
    let moves = legal_moves(game);
    if moves.is_empty() || scores.len() != MOVE_COUNT || scores.iter().any(|s| !s.is_finite()) {
        return None;
    }
    return moves
        .iter()
        .map(|&mv| (mv, notation(game.board.side(), mv).1))
        .max_by(|(_, a), (_, b)| {
            scores[*a]
                .partial_cmp(&scores[*b])
                .expect("finite scores are comparable")
                .then_with(|| b.cmp(a))
        })
        .map(|(mv, _)| mv);
}

#[cfg(test)]
mod test_support;

#[cfg(test)]
mod tests {
    use super::test_support::replay;
    use super::*;
    use owlchess::WinReason;

    #[test]
    fn replay_checked_prefix() {
        let mut game = initial();
        for text in ["aé4", "0000", "e2e4q", "e2e5"] {
            assert_eq!(parse_uci(&game, text), None, "{text}");
        }
        let blocked = parse_uci(&game, "a1a4").unwrap();
        assert_eq!(play(&mut game, blocked), None);
        assert_eq!(game, initial());

        let stale = parse_uci(&game, "d2d4").unwrap();
        for (text, black, origin, destination) in [("e2e4", false, 12, 28), ("e7e5", true, 52, 36)]
        {
            let mv = parse_uci(&game, text).unwrap();
            assert_eq!(play(&mut game, mv), Some(3980), "{text}");
            let event = Event {
                black,
                origin,
                destination,
                suffix: 0,
            };
            assert_eq!(game.events.last(), Some(&event), "{text}");
            if !black {
                let before = game.clone();
                assert_eq!(play(&mut game, stale), None);
                assert_eq!(game, before);
            }
        }
        assert_eq!(game.events.len(), 2);
        assert_eq!(game.past.len(), 2);
        assert_eq!(game, replay("e2e4 e7e5"));
        assert_eq!(ending(&game), None);
    }

    #[test]
    fn replay_endings() {
        let cycle = "g1f3 g8f6 f3g1 f6g8 ";
        let mut game = replay(&cycle.repeat(4));
        assert_eq!(ending(&game), Some(Outcome::Draw(DrawReason::Repeat5)));
        let mv = parse_uci(&game, "g1f3").unwrap();
        let before = game.clone();
        assert_eq!(play(&mut game, mv), None);
        assert_eq!(claims(&game, Some(mv)), None);
        assert!(legal_moves(&game).is_empty());
        assert_eq!(resolve(&game, 2025), None);
        assert_eq!(choose(&game, &[0.0; MOVE_COUNT]), None);
        assert_eq!(game, before);

        // With Ke2, b5xc6 would expose the king to Ba6; with Nc3 it is legal.
        for (fourth, count) in [("e1e2", 3), ("b1c3", 2)] {
            let line = format!("b2b4 b7b6 b4b5 e7e6 e2e3 c8a6 {fourth} c7c5 {cycle}{cycle}");
            let game = replay(&line);
            assert_eq!(live_occurrences(&game), Ok(count), "{fourth}");
            let claim = claims(&game, None).unwrap();
            assert_eq!(claim.threefold, count == 3, "{fourth}");
        }

        let material = Some(Outcome::Draw(DrawReason::InsufficientMaterial));
        let stalemate = Some(Outcome::Draw(DrawReason::Stalemate));
        for (fen, expected) in [
            ("k7/8/1QK5/8/8/8/8/8 b - - 0 1", stalemate),
            ("7k/8/8/8/8/8/8/K7 w - - 0 1", material),
            ("7k/8/8/8/8/8/8/KN6 w - - 0 1", material),
            ("7k/8/8/8/8/8/8/K1B5 w - - 0 1", material),
            ("5b1k/8/8/8/8/8/8/K1B5 w - - 0 1", material),
            ("2b4k/8/8/8/8/8/8/K1B5 w - - 0 1", None),
            ("7k/8/8/8/8/8/8/KNN5 w - - 0 1", None),
        ] {
            let mut diagram = initial();
            diagram.board = Board::from_fen(fen).unwrap();
            assert_eq!(ending(&diagram), expected, "{fen}");
        }
    }

    #[test]
    fn play_claims() {
        let mut game = replay("g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1");
        let before = game.clone();
        let mv = parse_uci(&game, "f6g8").unwrap();
        let blocked = parse_uci(&game, "a8a5").unwrap();
        assert_eq!(claims(&game, Some(blocked)), None);
        assert!(!claims(&game, None).unwrap().threefold);
        let intended = claims(&game, Some(mv)).unwrap();
        assert!(intended.threefold && !intended.fifty_moves);
        assert_eq!(game, before);
        assert!(play(&mut game, mv).is_some());
        assert_eq!(claims(&game, None), Some(intended));
    }

    #[test]
    fn replay_clock() {
        let mut game = replay("f2f3 d7d5 g2g4 e7e5");
        // The knight pair repeats after 20 full moves, not five times in 150 plies.
        let white = "b1a3 a3c4 c4e3 e3g2 g2f4 f4d3 d3f2 f2e4 e4c3 c3b1";
        let black = "b8a6 a6c5 c5d7 d7b8";
        let moves = white
            .split_whitespace()
            .cycle()
            .zip(black.split_whitespace().cycle())
            .flat_map(|(w, b)| [w, b]);
        for (ply, text) in (1..=149).zip(moves) {
            let mv = parse_uci(&game, text).unwrap();
            assert!(play(&mut game, mv).is_some(), "{ply} {text}");
            assert_eq!(game.board.raw().move_counter, ply, "{ply} {text}");
            if ply == 99 {
                assert!(!claims(&game, None).unwrap().fifty_moves);
                for (intent, both) in [("a6c5", true), ("c8g4", false), ("d5d4", false)] {
                    let mv = parse_uci(&game, intent).unwrap();
                    let claim = claims(&game, Some(mv)).unwrap();
                    assert_eq!(claim.threefold, both, "{intent}");
                    assert_eq!(claim.fifty_moves, both, "{intent}");
                }
            }
            if ply == 100 {
                let claim = claims(&game, None).unwrap();
                assert!(claim.threefold && claim.fifty_moves);
            }
        }
        let mate = Outcome::Win {
            side: Color::Black,
            reason: WinReason::Checkmate,
        };
        for (text, expected) in [("c5d7", Outcome::Draw(DrawReason::Moves75)), ("d8h4", mate)] {
            let mut line = game.clone();
            let mv = parse_uci(&line, text).unwrap();
            let claim = claims(&line, Some(mv)).unwrap();
            assert!(claim.fifty_moves, "{text}");
            assert_eq!(claim.threefold, expected != mate, "{text}");
            assert!(play(&mut line, mv).is_some(), "{text}");
            assert_eq!(ending(&line), Some(expected), "{text}");
            let reply = parse_uci(&line, "f4d3").unwrap();
            assert_eq!(play(&mut line, reply), None, "{text}");
            assert_eq!(claims(&line, None), None, "{text}");
            assert!(legal_moves(&line).is_empty(), "{text}");
            assert_eq!(choose(&line, &[0.0; MOVE_COUNT]), None, "{text}");
        }
    }

    #[test]
    fn play_round_trip() {
        let white_ep = "b2b4 b7b6 b4b5 e7e6 e2e3 c8a6 b1c3 c7c5";
        let black_ep = "a2a3 e7e5 a3a4 e5e4 d2d4";
        let castle = "e2e4 e7e5 g1f3 g8f6 f1e2 f8e7";
        let promote = "a2a4 h7h5 a4a5 h5h4 a5a6 h4h3 a6b7 h3g2";
        let castled = format!("{castle} e1g1");
        let promoted = format!("{promote} b7a8q");
        let plain = &[(0, "")][..];
        let promos = &[(1, "q"), (2, "r"), (3, "b"), (4, "n")][..];
        for (line, text, base, alias, black, endpoints, choices) in [
            (white_ep, "b5c6", 10770usize, 10730, false, (33, 42), plain),
            (black_ep, "e4d3", 11735, 11695, true, (28, 19), plain),
            (castle, "e1g1", 1310, 1315, false, (4, 6), plain),
            (&castled, "e8g8", 1310, 1315, true, (60, 62), plain),
            (promote, "b7a8", 15960, 15960, false, (49, 56), promos),
            (&promoted, "g2h1", 17595, 17595, true, (14, 7), promos),
        ] {
            let game = replay(line);
            assert_eq!(resolve(&game, alias), None, "{text}");
            for &mv in &legal_moves(&game) {
                let cell = play(&mut game.clone(), mv).unwrap();
                assert_eq!(resolve(&game, cell), Some(mv), "{text} {cell}");
            }
            for &(suffix, letter) in choices {
                let uci = format!("{text}{letter}");
                let mv = parse_uci(&game, &uci).unwrap();
                let cell = base.strict_add(suffix);
                let mut scores = [0.0; MOVE_COUNT];
                scores[cell] = 1.0;
                assert_eq!(choose(&game, &scores), Some(mv), "{uci}");
                let mut next = game.clone();
                assert_eq!(play(&mut next, mv), Some(cell), "{uci}");
                let event = next.events.last().unwrap();
                assert_eq!((event.black, event.suffix), (black, suffix), "{uci}");
                assert_eq!((event.origin, event.destination), endpoints, "{uci}");
            }
        }

        let mut game = replay("e2e4 f7f5 d1h5");
        let reply = parse_uci(&game, "g7g6").unwrap();
        assert_eq!(legal_moves(&game).as_slice(), &[reply]);
        assert_eq!(play(&mut game, reply), Some(4590));
        let event = &game.events[3];
        assert!(event.black);
        assert_eq!((event.origin, event.destination, event.suffix), (54, 46, 0));
    }

    #[test]
    fn play_scores() {
        let game = initial();
        assert_eq!(resolve(&game, MOVE_COUNT), None);
        assert_eq!(resolve(&game, 0), None);
        let mut scores = [0.0; MOVE_COUNT];
        let first = parse_uci(&game, "b1a3").unwrap();
        assert_eq!(choose(&game, &scores), Some(first));
        scores[400] = -0.0;
        assert_eq!(choose(&game, &scores), Some(first));
        scores.fill(-2.0);
        scores[3980] = -1.0;
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            scores[0] = invalid;
            assert_eq!(choose(&game, &scores), None, "{invalid}");
            assert_eq!(scores[0].to_bits(), invalid.to_bits(), "{invalid}");
        }
        scores[0] = 1.0;
        assert_eq!(choose(&game, &scores[1..]), None);
        assert_eq!(choose(&game, &[0.0; MOVE_COUNT.strict_add(1)]), None);
        let before = scores;
        assert_eq!(choose(&game, &scores), parse_uci(&game, "e2e4"));
        let mut pairs = scores.iter().zip(before);
        assert!(pairs.all(|(a, b)| a.to_bits() == b.to_bits()));
        assert_eq!(game, initial());
    }
}
