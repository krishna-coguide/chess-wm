use game::Game;

// One finished game and its kept roots, in slot order (docs: stage2-design.md).
pub(super) struct Sample {
    pub(super) game: Game,
    pub(super) roots: Vec<Root>,
}

// One kept root: a target on every legal cell summing to one, the anchor's
// renormalized top-16 legal cells, the played cell and its outcome advantage.
pub(super) struct Root {
    pub(super) slot: u32,
    pub(super) target: Vec<(u32, f32)>,
    pub(super) reference: Vec<(u32, f32)>,
    pub(super) played: u32,
    pub(super) advantage: f32,
    pub(super) reversal: bool,
}
