use super::V2Config;
use super::body::Pass;
use super::model::{V2Checkpoint, V2Layout, V2Model};
use super::reference::{Boards, Net};
use crate::pilot::dispatch::Dispatch;
use crate::pilot::model::Size;
use crate::test_support;
use cubecl::MemoryScope;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use game::MOVE_COUNT;
use game::v2::{BOARD_BF16_LEN, CHANNELS, PADDED_CHANNELS, PolicyMode, V2Batch};
use std::ops::Range;
use std::time::SystemTime;

const SMALL: V2Config = V2Config {
    width: 128,
    blocks: 2,
    mlp: 256,
    heads: 2,
    use_gab: false,
    value_weight: 0.5,
    policy_mode: PolicyMode::Visits,
};

const BIASED: V2Config = V2Config {
    use_gab: true,
    ..SMALL
};

fn real(n: usize) -> f32 {
    return f32::from(u16::try_from(n).unwrap());
}

// Xorshift32 below n.
fn next(state: &mut u32, n: u32) -> usize {
    *state ^= *state << 13;
    *state ^= *state >> 17;
    *state ^= *state << 5;
    return usize::try_from(*state % n).unwrap();
}

// Random boards of 0 and 1 planes with 20 to 39 legal moves each and soft
// targets, some of them zero.
pub(super) fn boards(count: usize, seed: u32) -> V2Batch {
    let mut state = seed;
    let mut batch = V2Batch {
        boards: count,
        row_offsets: vec![0],
        ..V2Batch::default()
    };
    for _ in 0..count {
        batch.planes_bf16.extend((0..BOARD_BF16_LEN).map(|i| {
            let set = i % PADDED_CHANNELS < CHANNELS && next(&mut state, 6) == 0;
            if set { 0x3f80 } else { 0u16 }
        }));
        let n = 20usize.strict_add(next(&mut state, 20));
        let mut cells = Vec::new();
        while cells.len() < n {
            let cell = u32::try_from(next(&mut state, 20_480)).unwrap();
            if !cells.contains(&cell) {
                cells.push(cell);
            }
        }
        let mut shares = |n: usize| {
            let raw = (0..n).map(|i| if i == 0 { 1 } else { next(&mut state, 9) });
            let raw = raw.collect::<Vec<_>>();
            let total = raw.iter().sum::<usize>();
            raw.into_iter()
                .map(move |x| real(x) / real(total))
                .collect::<Vec<_>>()
        };
        batch.legal_targets.extend(shares(n));
        batch.wdl_targets.extend(shares(3));
        batch.legal_cells.extend(cells);
        let end = u32::try_from(batch.legal_cells.len()).unwrap();
        batch.row_offsets.push(end);
    }
    return batch;
}

// Boards `range` of a batch.
fn part(batch: &V2Batch, range: Range<usize>) -> V2Batch {
    let offsets = &batch.row_offsets[range.start..=range.end];
    let [first, end] = [offsets[0], offsets[range.len()]].map(|x| usize::try_from(x).unwrap());
    let [planes, outcomes] = [BOARD_BF16_LEN, 3].map(|n| range.start * n..range.end * n);
    return V2Batch {
        boards: range.len(),
        planes_bf16: batch.planes_bf16[planes].to_vec(),
        row_offsets: offsets.iter().map(|x| x.strict_sub(offsets[0])).collect(),
        legal_cells: batch.legal_cells[first..end].to_vec(),
        legal_targets: batch.legal_targets[first..end].to_vec(),
        wdl_targets: batch.wdl_targets[outcomes].to_vec(),
    };
}

fn read(d: &Dispatch, tensor: &TensorHandle) -> Vec<f32> {
    let bytes = d.client.read_one(tensor.handle.clone()).unwrap();
    return f32::from_bytes(&bytes).to_vec();
}

fn losses(d: &mut Dispatch, pass: &Pass) -> (Vec<f32>, Vec<f32>) {
    let values = [Some(pass.policy.clone()), pass.value.clone()];
    let values = values.into_iter().flatten().collect::<Vec<_>>();
    let mut policy = d.read_phase(&values).unwrap().expect("a veto");
    let value = policy.split_off(pass.policy.shape()[0]);
    return (policy, value);
}

// Every group in the order of `reference::Net`, the bias's last.
fn groups(d: &Dispatch, model: &V2Model<TensorHandle>) -> Vec<Vec<f32>> {
    let readout = read(d, &model.readout);
    let mut groups = [&model.input, &model.squares, &model.gain, &model.policy]
        .into_iter()
        .chain([&model.value])
        .map(|x| read(d, x))
        .collect::<Vec<_>>();
    groups.extend([384..512, 0..384, 512..515].map(|range| readout[range].to_vec()));
    for b in &model.blocks {
        let block = [
            &b.read_gain,
            &b.q,
            &b.k,
            &b.v,
            &b.o,
            &b.feed_gain,
            &b.up,
            &b.down,
            &b.shift,
        ];
        groups.extend(block.map(|x| read(d, x)));
    }
    let bias = model.blocks.iter().flat_map(|b| &b.gab).flatten();
    groups.extend(bias.chain(&model.gab).map(|x| read(d, x)));
    return groups;
}

// A small net away from its initial zeros and ones.
fn weights(config: &V2Config, seed: u32) -> Vec<f32> {
    let mut state = seed;
    let mut master = V2Checkpoint::initial(config, 0).unwrap().master;
    for x in &mut master {
        *x += real(next(&mut state, 257)) / 2560.0 - 0.05;
    }
    return master;
}

#[test]
#[ignore = "requires an SM80 GPU"]
fn gradient_matches_reference() {
    compare_gradient(SMALL);
}

#[test]
#[ignore = "requires an SM80 GPU"]
fn bias_gradient_matches_reference() {
    compare_gradient(BIASED);
}

fn compare_gradient(config: V2Config) {
    test_support::on_cuda(|client| {
        let mut d = Dispatch::new(&client, Size::Xl).unwrap();
        let layout = V2Layout::new(&config).unwrap();
        let batch = boards(2, 7);
        let master = d.upload(weights(&config, 11)).unwrap();
        let model = d.read_v2(&layout, &master).unwrap();
        let pass = d.v2_pass(&layout, &model, batch.clone(), 2.0).unwrap();
        let (policy, value) = losses(&mut d, &pass);
        let views = d.v2_gradients(&layout, &master).unwrap();
        let wide = |v: &[f32]| v.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
        let start = groups(&d, &views);
        let views = d.v2_gradients(&layout, &pass.gradient).unwrap();
        let gradient = groups(&d, &views);
        let size = |v: &[u32]| v.iter().map(|&x| usize::try_from(x).unwrap()).collect();
        let boards = Boards {
            planes: batch
                .planes_bf16
                .iter()
                .map(|&x| if x == 0 { 0.0 } else { 1.0 })
                .collect(),
            offsets: size(&batch.row_offsets),
            cells: size(&batch.legal_cells),
            targets: wide(&batch.legal_targets),
            wdl: wide(&batch.wdl_targets),
        };
        let mut net = Net {
            width: config.width,
            blocks: config.blocks,
            mlp: config.mlp,
            value_weight: f64::from(config.value_weight),
            groups: start.iter().map(|v| wide(v)).collect(),
        };
        let expected = net.loss(&boards);
        for (got, expected) in [(policy, expected.0), (value, expected.1)] {
            let got = wide(&got).iter().sum::<f64>();
            println!("loss {got} reference {expected}");
            assert!(
                (got - expected).abs() <= 0.02 * expected,
                "{got} {expected}"
            );
        }
        let dead = gradient[0].iter().enumerate();
        for (i, x) in dead.filter(|(i, _)| i % PADDED_CHANNELS >= CHANNELS) {
            assert_eq!(x.abs().to_bits(), 0, "input {i}");
        }
        let mut state = 5;
        let mut errors = Vec::new();
        for (group, gradient) in gradient.iter().enumerate() {
            let n = u32::try_from(gradient.len()).unwrap();
            // The last cell is always in; unused input channels never are.
            let picks = (0..64)
                .map(|k| {
                    if k == 0 && group > 0 {
                        gradient.len() - 1
                    } else {
                        next(&mut state, n)
                    }
                })
                .filter(|i| group > 0 || i % PADDED_CHANNELS < CHANNELS)
                .collect::<Vec<_>>();
            let (mut error, mut total) = (0.0, 0.0);
            for i in picks {
                // Both boards share the update, so the divisor is 2.
                let slope = net.slope(&boards, group, i) / 2.0;
                error += (f64::from(gradient[i]) - slope).powi(2);
                total += slope * slope;
            }
            let relative = (error / total).sqrt();
            println!("group {group}: relative error {relative:.5}");
            errors.push(relative);
        }
        // Rounding to BF16 where the device does moves whole groups by 0.3 to
        // 3.0 % in FP64. Losing one square of 64 moves a group by about 12 %.
        assert!(errors.iter().all(|&x| x <= 0.05), "{errors:?}");
    });
}

// One pass of eight boards against uneven parts, and with no value head.
#[test]
#[ignore = "requires an SM80 GPU"]
fn passes_accumulate() {
    accumulate(SMALL);
}

#[test]
#[ignore = "requires an SM80 GPU"]
fn bias_passes_accumulate() {
    accumulate(BIASED);
}

fn accumulate(mut config: V2Config) {
    test_support::on_cuda(move |client| {
        let mut d = Dispatch::new(&client, Size::Xl).unwrap();
        let layout = V2Layout::new(&config).unwrap();
        let batch = boards(8, 3);
        let master = d.upload(weights(&config, 11)).unwrap();
        let model = d.read_v2(&layout, &master).unwrap();
        let whole = d.v2_pass(&layout, &model, batch.clone(), 8.0).unwrap();
        let expected = losses(&mut d, &whole);
        let whole = read(&d, &whole.gradient);
        let mut total = d.zeros(layout.values).unwrap();
        let mut seen = (Vec::new(), Vec::new());
        for range in [0..1, 1..3, 3..8] {
            let one = part(&batch, range);
            let pass = d.v2_pass(&layout, &model, one, 8.0).unwrap();
            let (policy, value) = losses(&mut d, &pass);
            seen.0.extend(policy);
            seen.1.extend(value);
            total = d.sum(&total, &pass.gradient).unwrap();
            d.read_totals().unwrap();
        }
        // No kernel mixes boards before the weight gradients.
        assert_eq!(seen, expected);
        let total = read(&d, &total);
        let (error, size) = total
            .iter()
            .zip(&whole)
            .fold((0.0, 0.0), |(e, s), (&a, &b)| {
                let (a, b) = (f64::from(a), f64::from(b));
                (e + (a - b).powi(2), s + b * b)
            });
        let relative = (error / size).sqrt();
        println!("accumulated: relative error {relative:e}");
        // FP32 sums of the same terms in another order.
        assert!(relative <= 1e-5, "{relative}");

        config.value_weight = 0.0;
        let layout = V2Layout::new(&config).unwrap();
        let pass = d.v2_pass(&layout, &model, batch, 8.0).unwrap();
        let (policy, value) = losses(&mut d, &pass);
        assert_eq!((policy, value), (expected.0, Vec::new()));
        let views = d.v2_gradients(&layout, &pass.gradient).unwrap();
        for view in [&views.value, &views.readout] {
            assert!(read(&d, view).iter().all(|x| x.to_bits() == 0));
        }
    });
}

// Plain Adam on the host takes one batch to its targets' entropy.
#[test]
#[ignore = "requires an SM80 GPU"]
fn overfits_one_batch() {
    const STEPS: u16 = 300;

    test_support::on_cuda(|client| {
        let mut d = Dispatch::new(&client, Size::Xl).unwrap();
        let layout = V2Layout::new(&SMALL).unwrap();
        let batch = boards(8, 3);
        let entropy = |targets: &[f32]| {
            let terms = targets.iter().filter(|&&t| t > 0.0);
            terms
                .map(|&t| -f64::from(t) * f64::from(t).ln())
                .sum::<f64>()
                / 8.0
        };
        let floor = [&batch.legal_targets, &batch.wdl_targets].map(|t| entropy(t));
        let mut weights = V2Checkpoint::initial(&SMALL, 0).unwrap().master;
        let mut first = vec![0.0f32; layout.values];
        let mut second = vec![0.0f32; layout.values];
        let mut excess = [f64::MAX; 2];
        for step in 0..STEPS {
            let master = d.upload(weights.clone()).unwrap();
            let model = d.read_v2(&layout, &master).unwrap();
            let pass = d.v2_pass(&layout, &model, batch.clone(), 8.0).unwrap();
            let (policy, value) = losses(&mut d, &pass);
            let mean = |v: Vec<f32>| v.into_iter().map(f64::from).sum::<f64>() / 8.0;
            excess = [mean(policy) - floor[0], mean(value) - floor[1]];
            if step.is_multiple_of(50) || step + 1 == STEPS {
                println!(
                    "step {step}: policy excess {:.4} value excess {:.4}",
                    excess[0], excess[1]
                );
            }
            let rate = 0.002 * (1.0 - f32::from(step) / f32::from(STEPS));
            let power = i32::from(step) + 1;
            let gradient = read(&d, &pass.gradient);
            for (((w, m), v), g) in weights
                .iter_mut()
                .zip(&mut first)
                .zip(&mut second)
                .zip(gradient)
            {
                *m = 0.9 * *m + 0.1 * g;
                *v = 0.95 * *v + 0.05 * g * g;
                let mean = *m / (1.0 - 0.9f32.powi(power));
                let scale = (*v / (1.0 - 0.95f32.powi(power))).sqrt() + 1e-8;
                *w -= rate * mean / scale;
            }
        }
        // Cross-entropy can't go below the entropy of its targets. With BF16
        // rounding emulated in FP64 both end within 0.0003 nats of it.
        for excess in excess {
            assert!((-1e-3..=0.005).contains(&excess), "{excess}");
        }
    });
}

// Whole passes on 1,024 boards, each ending in a checked read.
fn time_passes(config: &V2Config) {
    const BOARDS: usize = 1024;
    const WARMUP: u32 = 2;
    const TIMED: u32 = 8;

    test_support::on_cuda(|client| {
        let mut d = Dispatch::new(&client, Size::Xl).unwrap();
        let layout = V2Layout::new(config).unwrap();
        let master = V2Checkpoint::initial(config, 0).unwrap().master;
        let master = d.upload(master).unwrap();
        let model = d.read_v2(&layout, &master).unwrap();
        let batch = boards(BOARDS, 3);
        let mut run = |forward: bool| {
            let mut total = 0.0;
            for attempt in 0..WARMUP + TIMED {
                let batch = batch.clone();
                let start = SystemTime::now();
                if forward {
                    let planes = batch.planes_bf16;
                    let scores = d.forward_policy_logits(&model, planes, BOARDS).unwrap();
                    assert_eq!(scores.len(), BOARDS * MOVE_COUNT);
                } else {
                    let pass = d.v2_pass(&layout, &model, batch, real(BOARDS)).unwrap();
                    losses(&mut d, &pass);
                }
                let seconds = SystemTime::now()
                    .duration_since(start)
                    .unwrap()
                    .as_secs_f64();
                total += if attempt < WARMUP { 0.0 } else { seconds };
            }
            total / f64::from(TIMED)
        };
        let seconds = run(false);
        let play = run(true);
        // Three products per weight matrix and row, two operations per term;
        // attention multiplies two 64 x 64 x D products per block and board.
        let weights = layout.tail_range().start;
        let attention = 2 * 64 * 64 * config.width * config.blocks;
        let terms = u32::try_from((weights * 64 + attention) / 1000).unwrap();
        let operations = 6000.0 * f64::from(terms) * f64::from(real(BOARDS));
        let usage = client.memory_report(MemoryScope::CurrentStream).usage();
        println!(
            "v2 {}x{} mlp {} bias {}: {BOARDS} boards, pass {:.1} ms = {:.1} TFLOP/s, {:.0} boards/s; forward with score read {:.1} ms; in use {} reserved {} bytes",
            config.width,
            config.blocks,
            config.mlp,
            config.use_gab,
            1000.0 * seconds,
            operations / seconds / 1e12,
            f64::from(real(BOARDS)) / seconds,
            1000.0 * play,
            usage.in_use_bytes,
            usage.reserved_bytes
        );
    });
}

#[test]
#[ignore = "requires an SM80 GPU"]
fn pass_timing_1024() {
    time_passes(&V2Config::main_1024());
}

#[test]
#[ignore = "requires an SM80 GPU"]
fn pass_timing_768() {
    time_passes(&V2Config::fallback_768());
}

// The dynamic bias's cost in time and memory; the rate leaves its products out.
#[test]
#[ignore = "requires an SM80 GPU"]
fn pass_timing_1024_bias() {
    time_passes(&V2Config {
        use_gab: true,
        ..V2Config::main_1024()
    });
}
