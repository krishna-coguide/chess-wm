//! Calypso v2 Markovian 64-square board encoding and flat batch contract.
//!
//! Single owner of the 22-channel mover-frame representation (padded to 64
//! channels with zeros in `22..64` so BF16 `wide.rs` consumes it directly)
//! shared by the training shard reader, frozen probe evaluator, and UCI player.

use owlchess::{Board, Move};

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
    /// Legal move indices in `0..MOVE_COUNT` (from `game::move_cell`).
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

/// Encode one position in mover's frame (ranks flipped for Black) into 64x64
/// BF16 bits (`channels 22..64` zeroed). Implemented by `v2-reader`.
#[must_use]
pub fn encode_position(
    _board: &Board,
    _board_seen_before: bool,
    _repeat_moves: &[(Move, RepeatMark)],
) -> [u16; BOARD_BF16_LEN] {
    [0u16; BOARD_BF16_LEN]
}
