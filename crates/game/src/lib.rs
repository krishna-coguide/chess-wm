//! Checked standard chess replay. See docs/calypso/player.md, One decision,
//! and docs/calypso/learning.md, Rules and exceptions.

use owlchess::{Board, Color, Coord, MoveKind, RawBoard, movegen, types::OutcomeFilter};
pub use owlchess::{DrawReason, Move, Outcome};

const SQUARES: usize = 64;
const SUFFIXES: usize = 5;
const FIVEFOLD: usize = 5;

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

fn occurrences(game: &Game) -> usize {
    // No position before a capture or pawn move can return.
    let reversible = usize::from(game.board.raw().move_counter);
    if reversible == 0 {
        return 1;
    }
    let current = repetition_key(&game.board);
    return game
        .past
        .iter()
        .rev()
        .take(reversible)
        .filter(|prior| **prior == current)
        .count()
        .strict_add(1);
}

/// Forced outcome after the last ply, not a claim or recording cutoff
/// (docs/calypso/learning.md; FIDE Arts. 5 and 9). Dead positions covered:
/// bare kings, one minor against a bare king, or only bishops on one square
/// color besides kings. Mate takes precedence at 150 reversible plies.
pub fn ending(game: &Game) -> Option<Outcome> {
    if let Some(outcome) = game.board.calc_outcome()
        && outcome.passes(OutcomeFilter::Strict)
    {
        return Some(outcome);
    }
    return (occurrences(game) >= FIVEFOLD).then_some(Outcome::Draw(DrawReason::Repeat5));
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
        assert_eq!(game, before);

        // With Ke2, b5xc6 would expose the king to Ba6; with Nc3 it is legal.
        for (fourth, count) in [("e1e2", 3), ("b1c3", 2)] {
            let line = format!("b2b4 b7b6 b4b5 e7e6 e2e3 c8a6 {fourth} c7c5 {cycle}{cycle}");
            assert_eq!(occurrences(&replay(&line)), count, "{fourth}");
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
        }
        let mate = Outcome::Win {
            side: Color::Black,
            reason: WinReason::Checkmate,
        };
        for (text, expected) in [("c5d7", Outcome::Draw(DrawReason::Moves75)), ("d8h4", mate)] {
            let mut line = game.clone();
            let mv = parse_uci(&line, text).unwrap();
            assert!(play(&mut line, mv).is_some(), "{text}");
            assert_eq!(ending(&line), Some(expected), "{text}");
            let reply = parse_uci(&line, "f4d3").unwrap();
            assert_eq!(play(&mut line, reply), None, "{text}");
        }
    }
}
