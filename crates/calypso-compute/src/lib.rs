use cubecl::prelude::*;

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
    use cubecl::ir::dialect::math::FSubOp;
    use cubecl::ir::prelude::Op;
    use cubecl::ir::rewrite::visit_all_ops_of_type;
    use cubecl::ir::{DeviceIdentity, HardwareProperties, MemoryDeviceProperties};
    use cubecl::prelude::*;
    use cubecl::profile::TimingMethod;
    use std::sync::Arc;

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
        // Offline expansion inputs, not measured limits. No optional capabilities needed.
        let hardware = HardwareProperties {
            load_width: 128,
            vector_register_count: None,
            plane_size_min: 32,
            plane_size_max: 32,
            max_bindings: 32,
            max_shared_memory_size: 65_536,
            max_cube_count: (u32::MAX, u32::from(u16::MAX), u32::from(u16::MAX)),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 1024),
            num_streaming_multiprocessors: None,
            num_tensor_cores: None,
            min_tensor_cores_dim: None,
            num_cpu_cores: None,
            num_cpu_physical_cores: None,
            last_level_cache_size: None,
            max_vector_size: VectorSize::MAX,
            cube_mma_reserved_shared_memory: 0,
        };
        let properties = DeviceProperties::new(
            Default::default(),
            MemoryDeviceProperties::new(u64::MAX, 256),
            hardware,
            TimingMethod::Device,
            DeviceIdentity::default(),
        );
        let settings = KernelSettings::new(
            *CubeDim::new_1d(64),
            ExecutionMode::Checked,
            AddressType::U32,
        );
        let kernel = center_scores::CenterScores::new(
            settings,
            Arc::new(properties),
            Arc::new(TargetProperties::default()),
            BufferCompilationArg { inplace: None },
        );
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
        use cubecl::Compiler;
        use cubecl::cuda::{CudaCompilationOptions, CudaCompiler, CudaRepresentation};
        use cubecl::ir::nvidia::SmArch;

        let definition = score_kernel();
        let mut options = CudaCompilationOptions {
            arch: Some(SmArch::new(120, true)),
            ..Default::default()
        };
        // SM120 passes the buffer length by value, including on the LLVM path.
        options.cpp.supports_features.grid_constants = true;
        let compiled = CudaCompiler::default()
            .compile(definition, &options)
            .unwrap();
        let CudaRepresentation::Llvm(module) = compiled else {
            panic!("expected LLVM to compile the score kernel");
        };
        assert_eq!(module.io, [BufferIOAttr::ReadWrite]);
        assert!(module.ptx.len() > 1, "empty PTX before the terminating NUL");
    }
}
