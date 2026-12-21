use crate::KEYS;
use crate::attention::CHANNELS;
use crate::attention::square::{PADDED, PITCH, UNITS, fill, tile};
use crate::expansion::{invalid, narrow, widen};
use crate::rows::{cube_sum, report};
use cubecl::prelude::barrier::Barrier;
use cubecl::prelude::*;
use game::MOVE_COUNT;

const SUFFIXES: usize = MOVE_COUNT / (KEYS * KEYS);
pub(crate) const WIDTH: usize = (1 + SUFFIXES) * CHANNELS;
const DESTINATIONS: usize = KEYS * SUFFIXES;

// One cube per root, four planes of sixteen origins. Lane 4g+t of plane w
// holds origin 16w+g (cells 0..16) and 16w+g+8 (cells 16..32) of a 64x64
// tile, at destination square 8n+2t+e for cell 16h+2n+e.
#[cube]
fn origin(i: usize) -> usize {
    let unit = ABSOLUTE_POS % UNITS;
    return unit / 32 * 16 + unit % 32 / 4 + i / 16 * 8;
}

#[cube]
fn square(i: usize) -> usize {
    return i % 16 / 2 * 8 + ABSOLUTE_POS % 4 * 2 + i % 2;
}

#[cube]
fn load(uw: &[u16], first: usize, panel: &mut [u16], landed: &Barrier) {
    fill(uw, first, WIDTH, panel);
    landed.commit_copy_async();
    landed.arrive_and_wait();
}

// Each square stores its origin query followed by the five destination keys.
// Status per root: every score is probed.
#[cube(launch, no_contraction)]
pub(crate) fn scores(uw: &[u16], logits: &mut [f32], bad: &mut [u32]) {
    let first = CUBE_POS * KEYS * WIDTH;
    let row = CUBE_POS * MOVE_COUNT;
    let mut stage = Shared::<[u16]>::new_aligned_slice(2 * PADDED, 16usize);
    let landed = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    load(uw, first, &mut stage[0..PADDED], &landed);
    let mut probe = 0.0f32;
    #[unroll]
    for s in 0..SUFFIXES {
        // Every plane finished reading the previous suffix.
        sync_cube();
        load(
            uw,
            first + (1 + s) * CHANNELS,
            &mut stage[PADDED..2 * PADDED],
            &landed,
        );
        let mut a = Array::<f32>::new(32usize);
        tile(
            &stage[0..PADDED],
            &stage[PADDED..2 * PADDED],
            &mut a,
            false,
            false,
        );
        #[unroll]
        for i in 0..32usize {
            let score = a[i] / 8.0;
            probe += score * 0.0;
            logits[row + origin(i) * DESTINATIONS + square(i) * SUFFIXES + s] = score;
        }
    }
    report(invalid(probe), bad, UNITS);
}

// The cube's maximum score and failure count, folded by unit zero.
#[cube]
fn peak(maximum: f32, failed: bool) -> (f32, bool) {
    let mut slots = Shared::<[f32]>::new_slice(2 * UNITS);
    let unit = ABSOLUTE_POS % UNITS;
    slots[unit] = maximum;
    slots[UNITS + unit] = select(failed, 1.0f32, 0.0f32);
    sync_cube();
    if UNIT_POS == 0 {
        let mut top = slots[0];
        let mut count = slots[UNITS];
        for k in 1..UNITS {
            top = top.max(slots[k]);
            count += slots[UNITS + k];
        }
        slots[0] = top;
        slots[UNITS] = count;
    }
    sync_cube();
    (slots[0], slots[UNITS] > 0.0)
}

// One normalization across every origin, destination and suffix, legal or
// not, by one cube per root. Unit u owns logits u, u + 128, ...; the sum
// folds in unit order. Writes the probabilities in place.
#[cube(launch, no_contraction)]
pub(crate) fn loss(targets: &[u32], logits: &mut [f32], losses: &mut [f32], bad: &mut [u32]) {
    let b = CUBE_POS;
    let unit = ABSOLUTE_POS % UNITS;
    let start = b * MOVE_COUNT + unit;
    let target = logits[b * MOVE_COUNT + usize::cast_from(targets[b])];
    let mut failed = false;
    let mut maximum = logits[start];
    for j in 0..MOVE_COUNT / UNITS {
        let score = logits[start + j * UNITS];
        failed = failed || invalid(score);
        maximum = maximum.max(score);
    }
    let (maximum, invalid_score) = peak(maximum, failed);
    failed = invalid_score;
    let mut sum = 0.0f32;
    if !failed {
        // Even finite scores can subtract to -infinity, whose exp looks valid.
        let mut partial = 0.0f32;
        let mut rejected = false;
        for j in 0..MOVE_COUNT / UNITS {
            let difference = logits[start + j * UNITS] - maximum;
            rejected = rejected || invalid(difference);
            let weight = difference.exp();
            logits[start + j * UNITS] = weight;
            partial += weight;
        }
        let (_, rejected) = peak(0.0f32, rejected);
        sum = cube_sum(partial, UNITS);
        // An empty prefix has sum zero. Otherwise at least one weight is exp(0).
        failed = rejected || invalid(sum) || sum <= 0.0;
        if !failed {
            for j in 0..MOVE_COUNT / UNITS {
                logits[start + j * UNITS] /= sum;
            }
        }
    }
    if UNIT_POS == 0 {
        // Subtract before adding log(sum): equal large logits must cancel exactly.
        let mut value = 0.0f32;
        if !failed {
            value = (maximum - target) + sum.ln();
        }
        losses[b] = value;
        bad[b] = select(failed || invalid(value), 1u32, 0u32);
    }
}

// Entropy −Σ p ln p of each root's probabilities from `loss`, one cube per
// root as there. A zero probability adds nothing.
#[cube(launch, no_contraction)]
pub(crate) fn entropy(p: &[f32], out: &mut [f32], bad: &mut [u32]) {
    let start = CUBE_POS * MOVE_COUNT + ABSOLUTE_POS % UNITS;
    let mut partial = 0.0f32;
    for j in 0..MOVE_COUNT / UNITS {
        let x = p[start + j * UNITS];
        if x > 0.0 {
            partial -= x * x.ln();
        }
    }
    let sum = cube_sum(partial, UNITS);
    if UNIT_POS == 0 {
        out[CUBE_POS] = sum;
        bad[CUBE_POS] = select(invalid(sum), 1u32, 0u32);
    }
}

// The feedback on U·W for the loss c·lse − Σ q·z with z = U·W / 8, hence
// the 8, weighted s / divisor. `divisor` is the update's rows, over this
// exit's share of the loss when s is 1. With c = s = 1 and q one-hot this is
// cross-entropy's (p − onehot) / (8·divisor) bit for bit: both products by
// one are exact.
#[cube]
fn coefficient(p: f32, q: f32, c: f32, s: f32, divisor: f32) -> f32 {
    return s * (c * p - q) / (8.0 * divisor);
}

// One cube per root. Per suffix, G[origin][square] rounds to BF16 once and
// feeds both products: dU = sum over suffixes of G W, in suffix order, and
// that suffix's dW = Gᵀ U. Returns dU and dW in the original projection order.
// A soft pass reads q from the dense [root, cell] table and (c, s) per root
// from `scales`; otherwise q is one-hot at the target and c = s = 1.
#[cube(launch, no_contraction)]
pub(crate) fn policy_backward(
    targets: &[u32],
    q: &[f32],
    scales: &[f32],
    p: &[f32],
    uw: &[u16],
    duw: &mut [f32],
    bad: &mut [u32],
    divisor: f32,
    #[comptime] soft: bool,
) {
    let first = CUBE_POS * KEYS * WIDTH;
    let row = CUBE_POS * MOVE_COUNT;
    let target = usize::cast_from(targets[CUBE_POS]);
    let c = if comptime!(soft) {
        scales[2 * CUBE_POS]
    } else {
        1.0f32.runtime()
    };
    let share = if comptime!(soft) {
        scales[2 * CUBE_POS + 1]
    } else {
        1.0f32.runtime()
    };
    let mut stage = Shared::<[u16]>::new_aligned_slice(3 * PADDED, 16usize);
    let landed = Barrier::shared(CUBE_DIM, UNIT_POS == 0);
    load(uw, first, &mut stage[0..PADDED], &landed);
    let mut du = Array::<f32>::new(32usize);
    #[unroll]
    for i in 0..32usize {
        du[i] = 0.0;
    }
    let mut probe = 0.0f32;
    #[unroll]
    for s in 0..SUFFIXES {
        // Every plane finished reading the previous suffix's W and G.
        sync_cube();
        let mut cell = ABSOLUTE_POS % UNITS;
        while cell < KEYS * KEYS {
            let k = cell % KEYS * SUFFIXES + s;
            let at = cell / KEYS * DESTINATIONS + k;
            let weight = if comptime!(soft) {
                q[row + at]
            } else {
                select(at == target, 1.0f32, 0.0f32)
            };
            let value = coefficient(p[row + at], weight, c, share, divisor);
            let bits = narrow(value);
            probe += widen(bits) * 0.0;
            stage[2 * PADDED + cell / KEYS * PITCH + cell % KEYS] = bits;
            cell += UNITS;
        }
        load(
            uw,
            first + (1 + s) * CHANNELS,
            &mut stage[PADDED..2 * PADDED],
            &landed,
        );
        sync_cube();
        let mut part = Array::<f32>::new(32usize);
        tile(
            &stage[2 * PADDED..3 * PADDED],
            &stage[PADDED..2 * PADDED],
            &mut part,
            false,
            true,
        );
        #[unroll]
        for i in 0..32usize {
            du[i] += part[i];
        }
        tile(
            &stage[2 * PADDED..3 * PADDED],
            &stage[0..PADDED],
            &mut part,
            true,
            true,
        );
        #[unroll]
        for i in 0..32usize {
            probe += part[i] * 0.0;
            duw[first + origin(i) * WIDTH + (1 + s) * CHANNELS + square(i)] = part[i];
        }
    }
    #[unroll]
    for i in 0..32usize {
        probe += du[i] * 0.0;
        duw[first + origin(i) * WIDTH + square(i)] = du[i];
    }
    report(invalid(probe), bad, UNITS);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_policy_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{Dead, ReadOnly, ReadWrite, WriteOnly};

        let (settings, device, target) = setup(128);
        let kernel = scores::Scores::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(128);
        let kernel = loss::Loss::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadWrite, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(128);
        let kernel = entropy::Entropy::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, WriteOnly, WriteOnly],
        );

        for soft in [false, true] {
            println!("policy_backward soft={soft}");
            let (settings, device, target) = setup(128);
            let kernel = policy_backward::PolicyBackward::new(
                settings,
                device,
                target,
                BUFFER,
                BUFFER,
                BUFFER,
                BUFFER,
                BUFFER,
                BUFFER,
                BUFFER,
                (),
                soft,
            );
            // Cross-entropy reads only the targets, soft targets only q and scales.
            let (one_hot, dense) = if soft {
                (Dead, ReadOnly)
            } else {
                (ReadOnly, Dead)
            };
            compile(
                define_kernel(&kernel).unwrap(),
                &[
                    one_hot, dense, dense, ReadOnly, ReadOnly, WriteOnly, WriteOnly,
                ],
            );
        }
    }

    #[test]
    fn raw_move_feedback() {
        // Two real decisions, uniform logits: p/16 and p/16 - 1/16.
        // Reference values are the rounded FP32 fractions before BF16.
        for (played, expected) in [(false, 0x364c_cccd), (true, 0xbd7f_fccd)] {
            let q = if played { 1.0 } else { 0.0 };
            let g = coefficient(1.0 / 20_480.0, q, 1.0, 1.0, 2.0);
            assert_eq!(g.to_bits(), expected, "{played}");
        }
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;
    use crate::test_support::{self, Trial, arg, grid};

    fn bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        let rounded = bits.strict_add(0x7fff).strict_add((bits >> 16) & 1) >> 16;
        return u16::try_from(rounded).unwrap();
    }

    fn widened(bits: u16) -> f32 {
        return f32::from_bits(u32::from(bits) << 16);
    }

    // Random U and W on a 1/64 grid in [-2, 2]: every score is exact in FP32
    // in any order. The loss and probabilities match f64, and dU and dW match
    // f64 products of G rounded from the device probabilities.
    #[test]
    #[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
    fn policy_on_sm120() {
        test_support::on_cuda(|client| {
            let roots = 3usize;
            let n = roots * KEYS * WIDTH;
            let mut state = 0x9e37_79b9u32;
            let uw: Vec<u16> = (0..n)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 17;
                    state ^= state << 5;
                    let step = f32::from(u16::try_from(state % 257).unwrap()) - 128.0;
                    bf16(step / 64.0)
                })
                .collect();
            let targets = vec![0u32, 12_345, 20_479];
            let mut trial = Trial::new(client.clone());
            let uw_handle = trial.upload(uw.clone());
            let target_handle = trial.upload(targets.clone());
            let logits = trial.upload(vec![f32::NAN; roots * MOVE_COUNT]);
            let losses = trial.upload(vec![f32::NAN; roots]);
            let duw = trial.upload(vec![f32::NAN; n]);
            let bad: [_; 3] = std::array::from_fn(|_| trial.upload(vec![u32::MAX; roots]));
            let unused = trial.upload(vec![0.0f32]);
            trial.wait();
            let units = CubeDim::new_1d(128);
            scores::launch(
                &client,
                grid(roots),
                units,
                arg(&uw_handle),
                arg(&logits),
                arg(&bad[0]),
            );
            let scores_out = trial.read::<f32>(&logits);
            loss::launch(
                &client,
                grid(roots),
                units,
                arg(&target_handle),
                arg(&logits),
                arg(&losses),
                arg(&bad[1]),
            );
            policy_backward::launch(
                &client,
                grid(roots),
                units,
                arg(&target_handle),
                arg(&unused),
                arg(&unused),
                arg(&logits),
                arg(&uw_handle),
                arg(&duw),
                arg(&bad[2]),
                f32::from(u16::try_from(roots).unwrap()),
                false,
            );
            for status in &bad {
                assert_eq!(trial.read::<u32>(status), vec![0; roots]);
            }
            let p = trial.read::<f32>(&logits);
            let loss_out = trial.read::<f32>(&losses);
            let duw_out = trial.read::<f32>(&duw);
            let value = |i: usize| f64::from(widened(uw[i]));
            let at = |r: usize, square: usize, slot: usize, c: usize| {
                (r * KEYS + square) * WIDTH + slot * CHANNELS + c
            };
            for r in 0..roots {
                let mut exact = vec![0.0f32; MOVE_COUNT];
                for o in 0..KEYS {
                    for k in 0..DESTINATIONS {
                        let (square, s) = (k / SUFFIXES, k % SUFFIXES);
                        let sum: f64 = (0..CHANNELS)
                            .map(|c| value(at(r, o, 0, c)) * value(at(r, square, 1 + s, c)))
                            .sum();
                        let score = (sum / 8.0) as f32;
                        exact[o * DESTINATIONS + k] = score;
                        let got = scores_out[r * MOVE_COUNT + o * DESTINATIONS + k];
                        assert_eq!(got.to_bits(), score.to_bits(), "score {r} {o} {k}");
                    }
                }
                let top = exact.iter().fold(f64::MIN, |m, &x| m.max(f64::from(x)));
                let total: f64 = exact.iter().map(|&x| (f64::from(x) - top).exp()).sum();
                let target = usize::try_from(targets[r]).unwrap();
                let expected = top - f64::from(exact[target]) + total.ln();
                let error = (f64::from(loss_out[r]) - expected).abs();
                assert!(error <= 2e-5 * expected.abs().max(1.0), "loss {r}");
                for (i, &x) in exact.iter().enumerate() {
                    let reference = (f64::from(x) - top).exp() / total;
                    let got = f64::from(p[r * MOVE_COUNT + i]);
                    assert!(
                        (got - reference).abs() <= 1e-5 * reference + 1e-30,
                        "p {r} {i}"
                    );
                }
                // G from the device probabilities, as coefficient then BF16.
                let g: Vec<f64> = (0..MOVE_COUNT)
                    .map(|i| {
                        let indicator = if i == target { 1.0f32 } else { 0.0 };
                        let roots = f32::from(u16::try_from(roots).unwrap());
                        let v = (p[r * MOVE_COUNT + i] - indicator) / (8.0 * roots);
                        f64::from(widened(bf16(v)))
                    })
                    .collect();
                let check = |got: f32, terms: Vec<f64>, what: &str| {
                    let sum: f64 = terms.iter().sum();
                    let size: f64 = terms.iter().map(|t| t.abs()).sum();
                    let error = (f64::from(got) - sum).abs();
                    assert!(error <= 1e-6 * size + 1e-30, "{what}: {got} vs {sum}");
                };
                for row in 0..KEYS {
                    for c in 0..CHANNELS {
                        let du = (0..DESTINATIONS)
                            .map(|k| {
                                let w = at(r, k / SUFFIXES, 1 + k % SUFFIXES, c);
                                g[row * DESTINATIONS + k] * value(w)
                            })
                            .collect();
                        check(duw_out[at(r, row, 0, c)], du, "dU");
                        for s in 0..SUFFIXES {
                            let dw = (0..KEYS)
                                .map(|o| {
                                    g[o * DESTINATIONS + row * SUFFIXES + s] * value(at(r, o, 0, c))
                                })
                                .collect();
                            check(duw_out[at(r, row, 1 + s, c)], dw, "dW");
                        }
                    }
                }
            }
        });
    }

    // Equal large logits cancel exactly; NaN and an overflowing difference veto.
    #[test]
    #[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
    fn loss_edges_on_sm120() {
        test_support::on_cuda(|client| {
            let mut logits = vec![8192.0f32; 3 * MOVE_COUNT];
            logits[MOVE_COUNT + 777] = f32::NAN;
            logits[2 * MOVE_COUNT] = f32::MAX;
            logits[2 * MOVE_COUNT + 1] = -f32::MAX;
            let mut trial = Trial::new(client.clone());
            let logits = trial.upload(logits);
            let targets = trial.upload(vec![5u32, 0, 0]);
            let losses = trial.upload(vec![f32::NAN; 3]);
            let bad = trial.upload(vec![u32::MAX; 3]);
            trial.wait();
            loss::launch(
                &client,
                grid(3),
                CubeDim::new_1d(128),
                arg(&targets),
                arg(&logits),
                arg(&losses),
                arg(&bad),
            );
            assert_eq!(trial.read::<u32>(&bad), vec![0, 1, 1]);
            let losses = trial.read::<f32>(&losses);
            assert_eq!(losses[0].to_bits(), 20_480.0f32.ln().to_bits());
            assert_eq!(losses[1].to_bits(), 0);
            let p = trial.read::<f32>(&logits);
            assert!(
                p[..MOVE_COUNT]
                    .iter()
                    .all(|&x| x.to_bits() == (1.0f32 / 20_480.0).to_bits())
            );
        });
    }
}
