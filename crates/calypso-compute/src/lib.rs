use cubecl::prelude::*;

mod attention;
mod expansion;
mod position;
mod rows;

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

#[cfg(test)]
#[cfg(feature = "cuda")]
mod scores_live_tests {
    use super::{KEYS, center_scores};
    use cubecl::Device;
    use cubecl::bytes::Bytes;
    use cubecl::future::block_on;
    use cubecl::prelude::*;
    use cubecl::std::tensor::TensorHandle;

    #[test]
    #[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
    fn centers_on_sm120() {
        let magnitude = |rows: usize, r| f32::from(u16::try_from(rows.strict_add(r)).unwrap());
        let cases = [
            ("Pilot S", 4u16, 1.0),
            ("XL S", 16, 1.0),
            ("Pilot G", 4, -1.0),
            ("XL G", 16, -1.0),
        ]
        .map(|(case, heads, sign)| {
            let rows = usize::from(heads).strict_mul(KEYS);
            let signed_zero = heads == 16 && sign < 0.0;
            let mut input = Vec::new();
            for r in 0..rows {
                let mut row = [1.0; KEYS];
                row[r % KEYS] += 64.0 * sign * magnitude(rows, r);
                if signed_zero && r == 1 {
                    row = [-0.0; KEYS];
                }
                input.extend(row);
            }
            (case, u32::from(heads), rows, sign, signed_zero, input)
        });

        let device = Device::cuda(0).expect("CUDA device 0");
        let raw_id = cubecl::RuntimeId::strip(device.to_id());
        // Initialization can start a runner. Drop every client before the device-wide stop.
        let outcome = std::panic::catch_unwind(|| {
            let client = device.client();
            assert_eq!(client.service_id().device, raw_id);
            let identity = &client.properties().identity;
            println!("{identity:?}");
            let card = identity.physical.as_ref().expect("physical CUDA device");
            assert!(card.pci_address.is_some(), "missing PCI address");

            for (case, heads, rows, sign, signed_zero, input) in cases {
                let n = rows.strict_mul(KEYS);
                let bytes = n.strict_mul(4);
                let handle = client.create(Bytes::from_elems(input));
                let result = block_on(client.sync_buffers([&handle]))
                    .inspect_err(|e| println!("{case} upload: {e}"))
                    .and_then(|()| {
                        let size = u64::try_from(bytes).unwrap();
                        assert_eq!(handle.size_in_used(), size, "{case}");
                        let tensor =
                            TensorHandle::new_contiguous([n], handle.clone(), f32::cube_type());
                        center_scores::launch(
                            &client,
                            CubeCount::Static(heads, 1, 1),
                            CubeDim::new_1d(64),
                            tensor.binding().into_buffer_arg(),
                        );
                        block_on(client.sync_buffers([&handle]))
                            .inspect_err(|e| println!("{case} kernel: {e}"))
                    })
                    .and_then(|()| {
                        client
                            .read_one(handle.clone())
                            .inspect_err(|e| println!("{case} read: {e}"))
                    });
                // A failed buffer claim can precede the fence. Drain even on error.
                block_on(client.sync()).expect("drain CUDA stream");
                let output = result.expect(case);
                assert_eq!(output.len(), bytes, "{case}");
                for (i, &value) in (0usize..).zip(f32::from_bytes(&output)) {
                    let (r, k) = (i / KEYS, i % KEYS);
                    assert!(value.is_finite(), "{case} [{r},{k}]");
                    if signed_zero && r == 1 {
                        // The sum can start at either sign of zero.
                        assert_eq!(value.abs().to_bits(), 0, "{case} [{r},{k}]");
                    } else {
                        // Mean 1+m; sums and differences are integers below 2^24 in magnitude.
                        let m = sign * magnitude(rows, r);
                        let expected = if k == r % KEYS { 63.0 * m } else { -m };
                        assert_eq!(value.to_bits(), expected.to_bits(), "{case} [{r},{k}]");
                    }
                }
                println!("{case}: 1x{heads}x{KEYS}x{KEYS}, checked {n}");
            }
        });
        cubecl::device_handle::DeviceHandle::<Device>::shutdown(raw_id);
        if let Err(payload) = outcome {
            std::panic::resume_unwind(payload);
        }
        println!("CUDA stream drained; shutdown returned");
    }
}
