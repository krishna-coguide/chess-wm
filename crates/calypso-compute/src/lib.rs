use cubecl::prelude::*;

mod expansion;
mod rows;
mod wide;

#[cfg(test)]
mod test_support;

const KEYS: usize = 64;

/// Subtract the mean over all 64 keys for one board query and head, in FP32
/// score or score-gradient units (docs/calypso/player.md, Revising relationships
/// and Where feedback goes). Use fresh scores before map bias for SC. Since C
/// is symmetric, the same operation gives the direct gradient contribution GC.
/// Returns None for nonfinite input or overflow.
pub fn center_score_row(mut row: [f32; KEYS]) -> Option<[f32; KEYS]> {
    center(&mut row);
    // A nonfinite input or sum also makes the centered row nonfinite.
    return row.iter().all(|x| x.is_finite()).then_some(row);
}

#[cube]
fn center(row: &mut [f32]) {
    let mean = row.iter().sum::<f32>() / 64.0;
    row.iter_mut().for_each(|x| *x -= mean);
}

// Each unit owns one complete query row in [root, head, query, key] scratch.
#[cube(launch, no_contraction)]
fn center_scores(scores: &mut [f32]) {
    if ABSOLUTE_POS < scores.len() / KEYS {
        let start = ABSOLUTE_POS * KEYS;
        center(&mut scores[start..start + KEYS]);
    }
}

#[cfg(test)]
mod tests {
    use super::{KEYS, center_score_row, center_scores};
    use crate::test_support::{self, BUFFER};
    use cubecl::ir::dialect::math::FSubOp;
    use cubecl::ir::prelude::Op;
    use cubecl::ir::rewrite::visit_all_ops_of_type;
    use cubecl::prelude::*;

    #[test]
    fn centers_scores_and_feedback() {
        let mut scores = [5.0; KEYS];
        scores[63] = 69.0;
        let mut centered = [-1.0; KEYS];
        centered[63] = 63.0;

        let mut feedback = [0.0; KEYS];
        feedback[0] = -32.0;
        let mut gradient = [0.5; KEYS];
        gradient[0] = -31.5;

        let mut mixed = [0.0; KEYS];
        mixed[31] = 24.0;
        mixed[32] = -8.0;
        let mut contrast = [-0.25; KEYS];
        contrast[31] = 23.75;
        contrast[32] = -8.25;

        // Small integer sums, division by 64 and these differences are exact in FP32.
        for (case, row, expected) in [
            ("constant", [3.0; KEYS], [0.0; KEYS]),
            ("scores", scores, centered),
            ("feedback", feedback, gradient),
            ("mixed", mixed, contrast),
        ] {
            for _ in 0..2 {
                let actual = center_score_row(row).expect(case).map(f32::to_bits);
                assert_eq!(actual, expected.map(f32::to_bits), "{case}");
            }
        }
    }

    #[test]
    fn rejects_nonfinite_rows() {
        for invalid in [f32::NAN, f32::INFINITY] {
            let mut row = [0.0; KEYS];
            row[0] = invalid;
            assert!(center_score_row(row).is_none(), "{invalid}");
        }
        assert!(center_score_row([f32::MAX; KEYS]).is_none());
        // The sum is -MAX but the first subtraction overflows.
        let mut row = [0.0; KEYS];
        row[0] = f32::MAX;
        row[1] = -f32::MAX;
        row[2] = -f32::MAX;
        assert!(center_score_row(row).is_none());
    }

    fn score_kernel() -> KernelDefinition {
        let (settings, device, target) = test_support::setup(64);
        let kernel = center_scores::CenterScores::new(settings, device, target, BUFFER);
        return define_kernel(&kernel).unwrap();
    }

    #[test]
    fn expands_score_row() {
        let scope = score_kernel().body;
        let errors = scope.pop_errors();
        assert!(errors.is_empty(), "{errors:?}");
        let mut found = false;
        let module = scope.state().module.get_operation();
        visit_all_ops_of_type::<FSubOp, _>(scope.ctx(), &mut found, module, |_, f, _| *f = true);
        assert!(found);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_scores_to_sm120() {
        println!("center_scores units=64");
        test_support::compile(score_kernel(), &[BufferIOAttr::ReadWrite]);
    }
}
