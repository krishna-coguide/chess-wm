//! Calypso v2 untied Markovian 64-square BF16 transformer modules.

pub(crate) mod body;
pub(crate) mod loss;
pub(crate) mod model;
pub(crate) mod train;
pub(crate) mod update;

#[cfg(test)]
mod live_tests;
#[cfg(test)]
mod reference;

use game::v2::PolicyMode;

pub(crate) mod gab;
pub(crate) mod probe;
pub(crate) mod uci;

/// Architectural and loss configuration for a Calypso v2 model.
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(dead_code)]
pub(crate) struct V2Config {
    pub(crate) width: usize,
    pub(crate) blocks: usize,
    pub(crate) mlp: usize,
    pub(crate) heads: usize,
    pub(crate) use_gab: bool,
    pub(crate) value_weight: f32,
    pub(crate) policy_mode: PolicyMode,
}

#[allow(dead_code)]
impl V2Config {
    /// Primary v2 shape: 1024 wide x 15 untied blocks, MLP 1536 (~110M weights).
    pub(crate) const fn main_1024() -> Self {
        Self {
            width: 1024,
            blocks: 15,
            mlp: 1536,
            heads: 16,
            use_gab: false,
            value_weight: 0.5,
            policy_mode: PolicyMode::Visits,
        }
    }

    /// Fallback v2 shape: 768 wide x 15 untied blocks, MLP 1152 (~62M weights).
    pub(crate) const fn fallback_768() -> Self {
        Self {
            width: 768,
            blocks: 15,
            mlp: 1152,
            heads: 12,
            use_gab: false,
            value_weight: 0.5,
            policy_mode: PolicyMode::Visits,
        }
    }

    /// Pilot ablation shape: 512 wide x 8 untied blocks, MLP 768 (~15M weights).
    pub(crate) const fn pilot_512() -> Self {
        Self {
            width: 512,
            blocks: 8,
            mlp: 768,
            heads: 8,
            use_gab: false,
            value_weight: 0.5,
            policy_mode: PolicyMode::Visits,
        }
    }
}
