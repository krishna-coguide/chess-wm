//! Calypso v2 Markovian 64-square board encoding and flat batch contract.
//!
//! Single owner of the 22-channel mover-frame representation (padded to 64
//! channels with zeros in `22..64` so BF16 `wide.rs` consumes it directly)
//! shared by the training shard reader, frozen probe evaluator, and UCI player.

use crate::{Game, THREEFOLD, frame, legal_moves, notation, occurrences};
pub use owlchess::{Board, RawBoard};
use owlchess::{CastlingSide, Color, Coord, Move, MoveKind, Piece, movegen};

/// Board squares per position.
pub const SQUARES: usize = 64;
/// Active feature channels per square (12 pieces, 4 castling, EP, 50-move
/// clock, constant 1, board-seen flag, and 2 repetition-move from/to planes).
pub const CHANNELS: usize = 22;
/// Padded channels per square for direct BF16 GEMM input (`22..64` are zero).
pub const PADDED_CHANNELS: usize = 64;
/// Total BF16 elements per encoded board (`64 * 64`).
pub const BOARD_BF16_LEN: usize = SQUARES.strict_mul(PADDED_CHANNELS);

/// Policy supervision target selector for Pilot arms and training.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyMode {
    /// Raw search visit distribution over legal moves (default).
    Visits,
    /// Subtract one forced visit per legal move before normalizing (Arm H).
    VisitsMinusOne,
    /// One-hot played move (Arm B ablation).
    PlayedOneHot,
}

/// Flat microbatch of Markovian boards with CSR sparse legal-move targets.
#[derive(Debug, Clone, Default)]
pub struct V2Batch {
    /// Number of boards in this batch.
    pub boards: usize,
    /// Row-major `[boards, 64, 64]` IEEE BF16 bits (`channels 22..64` zeroed).
    pub planes_bf16: Vec<u16>,
    /// CSR offsets into `legal_cells` / `legal_targets`, length `boards + 1`.
    pub row_offsets: Vec<u32>,
    /// Legal move indices in `0..MOVE_COUNT` (from `game::legal_cells`).
    pub legal_cells: Vec<u32>,
    /// Normalized target probabilities aligned with `legal_cells`.
    pub legal_targets: Vec<f32>,
    /// Root W/D/L targets `[boards * 3]` (clamped >= 0, normalized to sum 1).
    pub wdl_targets: Vec<f32>,
}

/// Repeat-move severity for a legal move from the current position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepeatMark {
    /// Target board was seen once before in this game (`0.5` plane value).
    SeenOnce,
    /// Playing this move triggers a threefold draw immediately (`1.0` value).
    DrawsNow,
}

const ONE: u16 = 0x3f80;
const HALF: u16 = 0x3f00;

fn square(side: Color, coord: Coord) -> usize {
    return frame(side, coord.flipped_rank().index());
}

fn pieces(board: &Board) -> [u64; 12] {
    const ORDER: [Piece; 6] = [
        Piece::Pawn,
        Piece::Knight,
        Piece::Bishop,
        Piece::Rook,
        Piece::Queen,
        Piece::King,
    ];
    let side = board.side();
    return std::array::from_fn(|i| {
        let color = if i < 6 { side } else { side.inv() };
        let bits = board.piece2(color, ORDER[i % 6]);
        // Owlchess starts at a8, already the Black mover's a1.
        if side == Color::White {
            bits.flipped_rank().as_raw()
        } else {
            bits.as_raw()
        }
    });
}

/// Current piece planes in Lc0 classical training-file order (a1 is bit 7).
pub fn lc0_planes(board: &Board) -> [u64; 12] {
    return pieces(board).map(|plane| plane.reverse_bits().swap_bytes());
}

/// Castling flags in mover Q, K, opponent Q, K order.
pub fn castling_flags(board: &Board) -> [u8; 4] {
    let rights = board.raw().castling;
    let side = board.side();
    return [
        rights.has(side, CastlingSide::Queen),
        rights.has(side, CastlingSide::King),
        rights.has(side.inv(), CastlingSide::Queen),
        rights.has(side.inv(), CastlingSide::King),
    ]
    .map(u8::from);
}

/// Encode one position in the mover's frame, 64 padded BF16 channels per square.
#[must_use]
pub fn encode_position(
    board: &Board,
    board_seen_before: bool,
    repeat_moves: &[(Move, RepeatMark)],
) -> [u16; BOARD_BF16_LEN] {
    let side = board.side();
    let flags = castling_flags(board).map(|v| if v == 1 { ONE } else { 0 });
    let clock = f32::from(board.raw().move_counter.min(100)) / 100.0;
    // Round to nearest BF16, ties to even. The only non-binary feature is in [0, 1].
    let bits = clock.to_bits();
    let [_, _, lo, hi] = bits
        .strict_add(0x7fff)
        .strict_add((bits >> 16) & 1)
        .to_le_bytes();
    let mut output = [0; BOARD_BF16_LEN];
    let (rows, _) = output.as_chunks_mut::<PADDED_CHANNELS>();
    for row in rows.iter_mut() {
        row[12..16].copy_from_slice(&flags);
        row[17] = u16::from_le_bytes([lo, hi]);
        row[18] = ONE;
        row[19] = if board_seen_before { ONE } else { 0 };
    }
    for (channel, plane) in pieces(board).into_iter().enumerate() {
        for coord in owlchess::Bitboard::from_raw(plane) {
            rows[coord.index()][channel] = ONE;
        }
    }
    if let Some(ep) = board.raw().ep_dest() {
        rows[square(side, ep)][16] = ONE;
    }
    for &(mv, mark) in repeat_moves {
        let value = match mark {
            RepeatMark::SeenOnce => HALF,
            RepeatMark::DrawsNow => ONE,
        };
        for (coord, channel) in [(mv.src(), 20), (mv.dst(), 21)] {
            let slot = &mut rows[square(side, coord)][channel];
            *slot = (*slot).max(value);
        }
    }
    return output;
}

/// Current board seen earlier, and legal moves returning to earlier positions.
pub fn repetition_marks(game: &Game) -> (bool, Vec<(Move, RepeatMark)>) {
    let clock = game.board.raw().move_counter;
    // A position can first recur after each player has moved out and back.
    if clock < 3 || game.past.len() < 3 {
        return (false, Vec::new());
    }
    let seen = occurrences(&game.past, &game.board, clock) > 1;
    let marks = legal_moves(game)
        .iter()
        .filter_map(|&mv| {
            let next = game.board.make_move(mv).ok()?;
            let prior = next.raw().move_counter.saturating_sub(1);
            let count = occurrences(&game.past, &next, prior);
            let mark = if count >= THREEFOLD {
                RepeatMark::DrawsNow
            } else {
                RepeatMark::SeenOnce
            };
            (count > 1).then_some((mv, mark))
        })
        .collect();
    return (seen, marks);
}

/// Encode the current game prefix as 64 padded BF16 square rows.
#[must_use]
pub fn encode_game(game: &Game) -> [u16; BOARD_BF16_LEN] {
    let (seen, marks) = repetition_marks(game);
    return encode_position(&game.board, seen, &marks);
}

// Lc0 enumerates queen rays and knight jumps by source then destination,
// followed by the 22 promotion pairs, each with queen, rook and bishop.
const INDICES: [[u16; SQUARES]; SQUARES] = {
    let mut indices = [[0; SQUARES]; SQUARES];
    let mut index = 0u16;
    let mut from = 0usize;
    while from < SQUARES {
        let mut to = 0usize;
        while to < SQUARES {
            let dx = (from % 8).abs_diff(to % 8);
            let dy = (from / 8).abs_diff(to / 8);
            if from != to && (dx == 0 || dy == 0 || dx == dy || dx.strict_mul(dy) == 2) {
                indices[from][to] = index;
                index = index.strict_add(1);
            }
            to = to.strict_add(1);
        }
        from = from.strict_add(1);
    }
    indices
};

/// Lc0 classical policy slot (0..1858) for a legal absolute move.
pub fn lc0_policy_index(board: &Board, mv: Move) -> usize {
    let from = square(board.side(), mv.src());
    let to = square(board.side(), mv.dst());
    let suffix: usize = match mv.kind() {
        MoveKind::PromoteQueen => 0,
        MoveKind::PromoteRook => 1,
        MoveKind::PromoteBishop => 2,
        MoveKind::CastlingQueenside => return usize::from(INDICES[from][0]),
        MoveKind::CastlingKingside => return usize::from(INDICES[from][7]),
        // A knight promotion uses the ordinary source/destination slot.
        _ => return usize::from(INDICES[from][to]),
    };
    // File a has no left capture; each intervening file adds three pairs.
    let file = from % 8;
    let dest = to % 8;
    let pair = file.strict_mul(2).strict_add(dest);
    return 1792usize.strict_add(pair.strict_mul(3)).strict_add(suffix);
}

/// Mover-frame policy cell for a legal Lc0 index, None for illegal slots.
pub fn lc0_policy_index_to_cell(board: &Board, lc0_idx: u16) -> Option<u32> {
    let mv = *movegen::legal::gen_all(board)
        .iter()
        .find(|&&mv| lc0_policy_index(board, mv) == usize::from(lc0_idx))?;
    return u32::try_from(notation(board.side(), mv).1).ok();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::replay;

    #[test]
    fn mover_frame() {
        let game = replay("e2e4");
        let planes = encode_game(&game);
        let (rows, _) = planes.as_chunks::<PADDED_CHANNELS>();
        assert_eq!(rows[4][5], ONE);
        assert_eq!(rows[60][11], ONE);
        assert_eq!(rows[36][6], ONE);
        assert_eq!(rows[44][16], ONE);
        for row in rows {
            assert_eq!(row[12..16], [ONE; 4]);
            assert_eq!(row[17..20], [0, ONE, 0]);
            assert_eq!(row[20..], [0; 44]);
        }
    }

    #[test]
    fn marks_out_and_back() {
        for (line, seen, mark) in [
            ("g1f3 g8f6 f3g1", 0, HALF),
            ("g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1", ONE, ONE),
        ] {
            let game = replay(line);
            let planes = encode_game(&game);
            let (rows, _) = planes.as_chunks::<PADDED_CHANNELS>();
            assert_eq!(rows[0][19], seen, "{line}");
            assert_eq!(rows[21][20], mark, "{line}");
            assert_eq!(rows[6][21], mark, "{line}");
        }
    }

    #[test]
    fn black_clock_and_castling() {
        let game = crate::from_fen("r3k3/8/8/8/8/8/8/4K2R b Kq - 128 99").unwrap();
        let planes = encode_game(&game);
        assert_eq!(planes[12..18], [ONE, 0, 0, ONE, 0, ONE]);
    }

    #[test]
    fn policy_castling_and_promotions() {
        let castle = "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1";
        let promote = "4k3/8/8/8/8/8/7p/4K1R1 b - - 0 1";
        for (fen, uci, index) in [
            (castle, "e1c1", 97),
            (castle, "e1g1", 103),
            ("1k6/8/8/8/8/8/8/K3R3 w - - 0 1", "e1h1", 103),
            (promote, "h2g1n", 1596),
            (promote, "h2g1q", 1852),
            (promote, "h2g1r", 1853),
            (promote, "h2g1b", 1854),
            (promote, "h2h1b", 1857),
        ] {
            let mut game = crate::from_fen(fen).unwrap();
            let mv = crate::parse_uci(&game, uci).unwrap();
            assert_eq!(
                lc0_policy_index(&game.board, mv),
                usize::from(index),
                "{uci}"
            );
            let cell = lc0_policy_index_to_cell(&game.board, index).unwrap();
            assert_eq!(
                usize::try_from(cell).ok(),
                crate::play(&mut game, mv),
                "{uci}"
            );
        }
        let game = crate::from_fen(castle).unwrap();
        for index in [99, 102, 1858] {
            assert_eq!(
                lc0_policy_index_to_cell(&game.board, index),
                None,
                "{index}"
            );
        }
    }
}
