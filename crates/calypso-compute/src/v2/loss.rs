use crate::expansion::{UNITS, invalid, rounded, widen};
use crate::pilot::dispatch::{Dispatch, Projection, Wide, arg, grid, input, threads};
use crate::rows::{TAIL, cube_sum, curve, gelu, gelu_backward, report, slope, store};
use crate::v2::model::V2Model;
use crate::{KEYS, policy};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use game::MOVE_COUNT;
use std::io;

// The value head: mean over squares, HIDDEN channels, three outcomes.
pub(crate) const HIDDEN: usize = UNITS;
const OUTCOMES: usize = 3;
// The readout holds W [outcome][channel], the hidden bias, the outcome bias.
const BIAS: usize = OUTCOMES * HIDDEN;
const LAST: usize = BIAS + HIDDEN;
pub(crate) const READOUT: usize = LAST + OUTCOMES;

// Cross-entropy in nats of targets t that sum to one, in slice order. Leaves
// (p - t) / divisor in x. No entries, a nonfinite score or a difference past
// FP32 range fail; a probability that underflows does not.
#[cube]
fn cross_entropy(x: &mut [f32], t: &[f32], divisor: f32) -> (f32, bool) {
    let mut failed = false;
    let mut top = (-f32::MAX).runtime();
    let mut i = 0usize;
    while i < x.len() {
        let score = x[i];
        failed = failed || invalid(score);
        top = top.max(score);
        i += 1;
    }
    let mut total = 0.0f32;
    let mut i = 0usize;
    while i < x.len() {
        // Even finite scores can subtract to infinity, whose exp looks valid.
        let behind = top - x[i];
        failed = failed || invalid(behind);
        x[i] = behind;
        total += (-behind).exp();
        i += 1;
    }
    // Without entries the sum is zero. Otherwise at least one term is exp(0).
    failed = failed || total <= 0.0;
    // Subtract before adding the log: equal large scores must cancel exactly.
    let log = total.ln();
    let mut loss = 0.0f32;
    let mut i = 0usize;
    while i < x.len() {
        let behind = x[i];
        loss += t[i] * (behind + log);
        x[i] = ((-behind).exp() / total - t[i]) / divisor;
        i += 1;
    }
    (loss, failed || invalid(loss))
}

// One cube per board. Only its legal cells enter the softmax; every other
// cell of the board's gradient is zero. `legal` keeps the gradient per entry.
#[cube(launch, no_contraction)]
fn legal_soft_loss(
    scores: &[f32],
    offsets: &[u32],
    cells: &[u32],
    targets: &[f32],
    legal: &mut [f32],
    dscores: &mut [f32],
    losses: &mut [f32],
    bad: &mut [u32],
    divisor: f32,
) {
    let unit = ABSOLUTE_POS % UNITS;
    let row = CUBE_POS * MOVE_COUNT;
    let start = usize::cast_from(offsets[CUBE_POS]);
    let end = usize::cast_from(offsets[CUBE_POS + 1]);
    for step in 0..MOVE_COUNT / UNITS {
        dscores[row + step * UNITS + unit] = 0.0;
    }
    let mut i = start + unit;
    while i < end {
        legal[i] = scores[row + usize::cast_from(cells[i])];
        i += UNITS;
    }
    sync_cube();
    if UNIT_POS == 0 {
        let (loss, failed) = cross_entropy(&mut legal[start..end], &targets[start..end], divisor);
        losses[CUBE_POS] = loss;
        bad[CUBE_POS] = select(failed, 1u32, 0u32);
    }
    sync_cube();
    let mut i = start + unit;
    while i < end {
        dscores[row + usize::cast_from(cells[i])] = legal[i];
        i += UNITS;
    }
}

// One cube per board: the mean of its 64 rows.
#[cube(launch, no_contraction)]
fn pool(x: &[u16], out: &mut [u16], bad: &mut [u32]) {
    let width = out.len() / bad.len();
    let mut failed = false;
    for step in 0..width / UNITS {
        let c = step * UNITS + ABSOLUTE_POS % UNITS;
        let mut sum = 0.0f32;
        for square in 0..KEYS {
            sum += widen(x[(CUBE_POS * KEYS + square) * width + c]);
        }
        let (bits, lost) = rounded(sum / 64.0, false);
        out[CUBE_POS * width + c] = bits;
        failed = failed || lost;
    }
    report(failed, bad, UNITS);
}

// The mean's gradient on each of the 64 rows.
#[cube(launch, no_contraction)]
fn spread(dx: &[u16], out: &mut [u16], bad: &mut [u32], #[comptime] width: usize) {
    let i = ABSOLUTE_POS;
    let value = widen(dx[i / (KEYS * width) * width + i % width]);
    store(value / 64.0, false, out, bad);
}

// One cube per board and one unit per hidden channel: bias, GELU, three
// logits, their cross-entropy and the way back to dZ.
#[cube(launch, no_contraction)]
fn value_loss(
    z: &[f32],
    readout: &[f32],
    targets: &[f32],
    activation: &mut [f32],
    dlogits: &mut [f32],
    dz: &mut [u16],
    losses: &mut [f32],
    bad: &mut [u32],
    divisor: f32,
) {
    let unit = ABSOLUTE_POS % UNITS;
    let i = CUBE_POS * HIDDEN + unit;
    let first = CUBE_POS * OUTCOMES;
    let x = z[i] + readout[BIAS + unit];
    let t = x.clamp(-TAIL, TAIL);
    let e = curve(t);
    let a = gelu(x, e);
    activation[i] = a;
    let mut logits = Shared::<[f32]>::new_slice(OUTCOMES);
    #[unroll]
    for k in 0..OUTCOMES {
        let sum = cube_sum(readout[k * HIDDEN + unit] * a, UNITS);
        if UNIT_POS == 0 {
            logits[k] = sum + readout[LAST + k];
        }
    }
    let mut failed = invalid(x);
    if UNIT_POS == 0 {
        let (loss, lost) = cross_entropy(
            logits.as_mut_slice(),
            &targets[first..first + OUTCOMES],
            divisor,
        );
        losses[CUBE_POS] = loss;
        failed = failed || lost;
        #[unroll]
        for k in 0..OUTCOMES {
            dlogits[first + k] = logits[k];
        }
    }
    sync_cube();
    let mut da = 0.0f32;
    #[unroll]
    for k in 0..OUTCOMES {
        da += logits[k] * readout[k * HIDDEN + unit];
    }
    let (bits, lost) = rounded(gelu_backward(x, da, e, slope(t)), failed);
    dz[i] = bits;
    report(lost, bad, UNITS);
}

// One cube per readout cell sums its boards.
#[cube(launch, no_contraction)]
fn readout_backward(
    activation: &[f32],
    dlogits: &[f32],
    dz: &[u16],
    grad: &mut [f32],
    bad: &mut [u32],
) {
    let cell = CUBE_POS;
    let mut sum = 0.0f32;
    let mut b = ABSOLUTE_POS % UNITS;
    while b < dlogits.len() / OUTCOMES {
        if cell < BIAS {
            sum += dlogits[b * OUTCOMES + cell / HIDDEN] * activation[b * HIDDEN + cell % HIDDEN];
        } else if cell < LAST {
            sum += widen(dz[b * HIDDEN + cell % HIDDEN]);
        } else {
            // LAST is a multiple of HIDDEN.
            sum += dlogits[b * OUTCOMES + cell % HIDDEN];
        }
        b += UNITS;
    }
    let total = cube_sum(sum, UNITS);
    if UNIT_POS == 0 {
        grad[cell] = total;
        bad[cell] = select(invalid(total), 1u32, 0u32);
    }
}

impl Dispatch {
    // Each board's cross-entropy over its legal moves and the gradient of
    // sum / divisor on the policy head's projections.
    pub(super) fn legal_loss(
        &mut self,
        scores: &TensorHandle,
        uw: &TensorHandle,
        offsets: Vec<u32>,
        cells: Vec<u32>,
        targets: Vec<f32>,
        divisor: f32,
    ) -> io::Result<(TensorHandle, TensorHandle)> {
        let boards = scores.shape()[0] / MOVE_COUNT;
        let entries = cells.len();
        let offsets = self.upload(offsets)?;
        let cells = self.upload(cells)?;
        let targets = self.upload(targets)?;
        let legal = self.empty::<f32>(entries)?;
        let dscores = self.empty::<f32>(scores.shape()[0])?;
        let losses = self.empty::<f32>(boards)?;
        let bad = self.bad(boards)?;
        let units = CubeDim::new_1d(threads(UNITS));
        legal_soft_loss::launch(
            &self.client,
            grid(boards)?,
            units,
            arg(scores),
            input::<u32>(&offsets, boards.strict_add(1))?,
            arg(&cells),
            input::<f32>(&targets, entries)?,
            arg(&legal),
            arg(&dscores),
            arg(&losses),
            arg(&bad),
            divisor,
        );
        // With a target past every cell and divisor one, policy_backward's
        // (p - onehot) / (8 divisor) is the score gradient over 8.
        let none = self.upload(vec![u32::MAX; boards])?;
        let duw = self.empty::<f32>(uw.shape()[0])?;
        let bad = self.bad(boards)?;
        policy::policy_backward::launch(
            &self.client,
            grid(boards)?,
            units,
            arg(&none),
            arg(&dscores),
            arg(&dscores),
            arg(&dscores),
            arg(uw),
            arg(&duw),
            arg(&bad),
            1.0,
            false,
        );
        return Ok((losses, duw));
    }

    // Each board's win/draw/loss cross-entropy and, for sum / divisor, the
    // value gradients and the BF16 gradient on the final normalized rows.
    pub(super) fn value_loss(
        &mut self,
        model: &V2Model<Projection>,
        grad: &V2Model<TensorHandle>,
        norm: &TensorHandle,
        targets: Vec<f32>,
        divisor: f32,
    ) -> io::Result<(TensorHandle, TensorHandle)> {
        let width = model.gain.shape()[0];
        let n = norm.shape()[0];
        let boards = n / KEYS.strict_mul(width);
        let units = CubeDim::new_1d(threads(UNITS));
        let pooled = self.empty::<u16>(boards.strict_mul(width))?;
        let bad = self.bad(boards)?;
        pool::launch(
            &self.client,
            grid(boards)?,
            units,
            arg(norm),
            arg(&pooled),
            arg(&bad),
        );
        let w = &model.value;
        let hidden = boards.strict_mul(HIDDEN);
        let z = self.empty::<f32>(hidden)?;
        self.wide(w, &pooled, &w.weight, Wide::Keep(&z), false, false)?;
        let targets = self.upload(targets)?;
        let activation = self.empty::<f32>(hidden)?;
        let dlogits = self.empty::<f32>(boards.strict_mul(OUTCOMES))?;
        let dz = self.empty::<u16>(hidden)?;
        let losses = self.empty::<f32>(boards)?;
        let bad = self.bad(boards)?;
        value_loss::launch(
            &self.client,
            grid(boards)?,
            units,
            arg(&z),
            arg(&model.readout),
            input::<f32>(&targets, boards.strict_mul(OUTCOMES))?,
            arg(&activation),
            arg(&dlogits),
            arg(&dz),
            arg(&losses),
            arg(&bad),
            divisor,
        );
        self.write(&grad.readout);
        let bad = self.bad(READOUT)?;
        readout_backward::launch(
            &self.client,
            grid(READOUT)?,
            units,
            arg(&activation),
            arg(&dlogits),
            arg(&dz),
            input::<f32>(&grad.readout, READOUT)?,
            arg(&bad),
        );
        let dpooled = self.empty::<u16>(pooled.shape()[0])?;
        self.wide_backward(&pooled, w, &dz, &grad.value, &dpooled)?;
        let dnorm = self.empty::<u16>(n)?;
        let bad = self.bad(n / UNITS)?;
        spread::launch(
            &self.client,
            grid(n / UNITS)?,
            units,
            arg(&dpooled),
            arg(&dnorm),
            arg(&bad),
            width,
        );
        return Ok((losses, dnorm));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{BUFFER, compile, setup};
    use crate::v2::reference;

    #[test]
    fn matches_reference() {
        let spread = |n: u16| (0..n).map(|i| f32::from(i * 37 % 64) / 4.0 - 8.0);
        let uniform = |n: u16| vec![1.0 / f32::from(n); usize::from(n)];
        for (case, scores, targets) in [
            ("one move", vec![3.0], vec![1.0]),
            ("most legal moves", spread(218).collect(), uniform(218)),
            ("equal large scores", vec![1e4; 4], uniform(4)),
            ("underflow", vec![1e4, -1e4], vec![0.75, 0.25]),
            ("zero targets", vec![0.5, -1.0, 2.0], vec![0.0, 1.0, 0.0]),
        ] {
            let mut x = scores.clone();
            let (loss, failed) = cross_entropy(&mut x, &targets, 4.0);
            let wide = |v: &[f32]| v.iter().map(|&x| f64::from(x)).collect::<Vec<_>>();
            let (expected, gradient) = reference::cross_entropy(&wide(&scores), &wide(&targets));
            assert!(!failed, "{case}");
            // Under 2n roundings of terms no larger than the loss.
            let tolerance = 2e-5 * expected.max(1.0);
            assert!((f64::from(loss) - expected).abs() <= tolerance, "{case}");
            for (x, d) in x.into_iter().zip(gradient) {
                assert!((f64::from(x) - d / 4.0).abs() <= 1e-6, "{case} {x} {d}");
            }
        }
    }

    #[test]
    fn refuses_invalid_scores() {
        for (case, scores) in [
            ("no moves", vec![]),
            ("nan", vec![0.0, f32::NAN]),
            ("infinite", vec![f32::INFINITY, 0.0]),
            ("difference", vec![f32::MAX, -f32::MAX]),
        ] {
            let mut x = scores.clone();
            assert!(
                cross_entropy(&mut x, &vec![0.5; scores.len()], 1.0).1,
                "{case}"
            );
        }
    }

    #[test]
    fn lowers_losses_to_sm80() {
        use BufferIOAttr::{ReadOnly, ReadWrite, WriteOnly};

        let units = threads(UNITS);
        let (settings, device, target) = setup(units);
        let kernel = legal_soft_loss::LegalSoftLoss::new(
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
            BUFFER,
            (),
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[
                ReadOnly, ReadOnly, ReadOnly, ReadOnly, ReadWrite, WriteOnly, WriteOnly, WriteOnly,
            ],
        );
        let (settings, device, target) = setup(units);
        let kernel = pool::Pool::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, WriteOnly, WriteOnly],
        );
        let (settings, device, target) = setup(units);
        let kernel = spread::Spread::new(settings, device, target, BUFFER, BUFFER, BUFFER, 1024);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, WriteOnly, WriteOnly],
        );
        let (settings, device, target) = setup(units);
        let kernel = value_loss::ValueLoss::new(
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
            BUFFER,
            (),
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[
                ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly, WriteOnly, WriteOnly,
            ],
        );
        let (settings, device, target) = setup(units);
        let kernel = readout_backward::ReadoutBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );
    }
}

#[cfg(test)]
mod live_tests {
    use super::*;
    use crate::test_support::{self, Trial};
    use crate::v2::reference;

    // Rows in mixed order, so a wrong offset shows. Every illegal cell holds
    // the row's largest score.
    #[test]
    #[ignore = "requires an SM80 GPU"]
    fn legal_loss_on_sm80() {
        test_support::on_cuda(|client| {
            let last = MOVE_COUNT.strict_sub(1);
            let rows = [218usize, 1, 0, 129, 2, 128, 28].map(|n| {
                (0..n)
                    .map(|i| if i == 0 { last } else { i.strict_mul(93) })
                    .collect::<Vec<_>>()
            });
            let boards = rows.len();
            let mut scores = vec![1e6f32; boards.strict_mul(MOVE_COUNT)];
            let mut offsets = vec![0u32];
            let (mut cells, mut targets) = (Vec::new(), Vec::new());
            for (b, row) in rows.iter().enumerate() {
                let total = (1..=row.len()).sum::<usize>();
                let real = |n: usize| f32::from(u16::try_from(n).unwrap());
                for (i, &cell) in row.iter().enumerate() {
                    scores[b * MOVE_COUNT + cell] = real(i * 37 % 64) / 4.0 - 8.0;
                    cells.push(u32::try_from(cell).unwrap());
                    targets.push(real(i + 1) / real(total));
                }
                offsets.push(u32::try_from(cells.len()).unwrap());
            }
            scores[4 * MOVE_COUNT + last] = f32::NAN;
            let mut trial = Trial::new(client.clone());
            let inputs = [
                trial.upload(scores.clone()),
                trial.upload(offsets),
                trial.upload(cells),
                trial.upload(targets.clone()),
            ];
            let legal = trial.upload(vec![f32::NAN; targets.len()]);
            let dscores = trial.upload(vec![f32::NAN; scores.len()]);
            let losses = trial.upload(vec![f32::NAN; boards]);
            let bad = trial.upload(vec![u32::MAX; boards]);
            trial.wait();
            legal_soft_loss::launch(
                &client,
                test_support::grid(boards),
                CubeDim::new_1d(threads(UNITS)),
                arg(&inputs[0]),
                arg(&inputs[1]),
                arg(&inputs[2]),
                arg(&inputs[3]),
                arg(&legal),
                arg(&dscores),
                arg(&losses),
                arg(&bad),
                8.0,
            );
            // Board 2 has no move, board 4 a NaN.
            assert_eq!(trial.read::<u32>(&bad), [0, 0, 1, 0, 1, 0, 0]);
            let losses = trial.read::<f32>(&losses);
            let dscores = trial.read::<f32>(&dscores);
            let mut targets = targets.into_iter().map(f64::from);
            for (b, row) in rows.iter().enumerate() {
                let targets = targets.by_ref().take(row.len()).collect::<Vec<_>>();
                let start = b * MOVE_COUNT;
                let gradient = &dscores[start..start + MOVE_COUNT];
                let nonzero = gradient.iter().filter(|x| x.abs().to_bits() != 0).count();
                assert!(nonzero <= row.len(), "{b}: {nonzero} cells");
                if [2, 4].contains(&b) {
                    continue;
                }
                let legal = row.iter().map(|&c| f64::from(scores[start + c]));
                let (loss, expected) =
                    reference::cross_entropy(&legal.collect::<Vec<_>>(), &targets);
                let error = (f64::from(losses[b]) - loss).abs();
                assert!(error <= 2e-5 * loss.max(1.0), "{b}: {} {loss}", losses[b]);
                for (&cell, d) in row.iter().zip(expected) {
                    let got = f64::from(gradient[cell]);
                    assert!((got - d / 8.0).abs() <= 1e-6, "{b} {cell}: {got} {d}");
                }
            }
        });
    }
}
