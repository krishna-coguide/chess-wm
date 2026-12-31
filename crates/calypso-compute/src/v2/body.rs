use super::gab::{Gab, gab_backward, gab_forward};
use super::model::{V2Block, V2Layout, V2Model};
use crate::attention::square::{attn_square_v2, attn_square_v2_backward};
use crate::attention::{CHANNELS, attn_shift};
use crate::expansion::{UNITS, invalid};
use crate::pilot::dispatch::{Dispatch, Projection, Wide, arg, grid, threads};
use crate::pilot::model::position;
use crate::rows::{ff_skip, report};
use crate::{KEYS, policy};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use game::MOVE_COUNT;
use game::v2::{BOARD_BF16_LEN, V2Batch};
use std::io::{self, ErrorKind};

// What one block keeps for its reverse. The normalized rows and the BF16
// activation are rebuilt; Z stays in FP32.
struct Saved {
    x: TensorHandle,
    inv: TensorHandle,
    q: TensorHandle,
    k: TensorHandle,
    v: TensorHandle,
    gab: Option<Gab>,
    joined: TensorHandle,
    middle: TensorHandle,
    feed_inv: TensorHandle,
    z: TensorHandle,
}

struct Forward {
    planes: TensorHandle,
    blocks: Vec<Saved>,
    x: TensorHandle,
    inv: TensorHandle,
    norm: TensorHandle,
    uw: TensorHandle,
    scores: TensorHandle,
}

/// One pass over a microbatch. `gradient` is a fresh slab in layout order,
/// of the loss already divided by the global boards; sum the slabs of an
/// update. `policy` and `value` are each board's cross-entropy in nats,
/// undivided and before the value weight.
pub(crate) struct Pass {
    pub(crate) gradient: TensorHandle,
    pub(crate) policy: TensorHandle,
    pub(crate) value: Option<TensorHandle>,
}

#[cube(launch, no_contraction)]
fn squares_backward(dx: &[f32], grad: &mut [f32], bad: &mut [u32]) {
    let mut sum = 0.0f32;
    let mut i = ABSOLUTE_POS;
    while i < dx.len() {
        sum += dx[i];
        i += grad.len();
    }
    grad[ABSOLUTE_POS] = sum;
    report(invalid(sum), bad, UNITS);
}

// Each attention cube walks about sixteen boards of one head.
fn stripes(boards: usize) -> usize {
    return boards.div_ceil(16);
}

impl Dispatch {
    // Y = softmax(Q Kᵀ / 8 + shift + bias) V.
    fn v2_attention(
        &mut self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        shift: &TensorHandle,
        bias: Option<&TensorHandle>,
        width: usize,
    ) -> io::Result<TensorHandle> {
        let n = q.shape()[0];
        let heads = width / CHANNELS;
        let boards = n / KEYS.strict_mul(width);
        let cubes = heads.strict_mul(stripes(boards));
        let y = self.empty::<u16>(n)?;
        let bad = self.bad(cubes)?;
        // Without a bias the binding repeats Q and stays unread.
        attn_square_v2::launch(
            &self.client,
            grid(cubes)?,
            CubeDim::new_1d(threads(UNITS)),
            arg(q),
            arg(k),
            arg(v),
            arg(shift),
            arg(bias.unwrap_or(q)),
            arg(&y),
            arg(&bad),
            bias.is_some(),
        );
        return Ok(y);
    }

    // dQ, dK and dV, and the FP32 gradient on a bias. The displacement
    // gradient sums whole boards by stripe, then squares.
    fn v2_attention_backward(
        &mut self,
        saved: &Saved,
        dy: &TensorHandle,
        shift: &TensorHandle,
        dshift: &TensorHandle,
        width: usize,
    ) -> io::Result<([TensorHandle; 3], Option<TensorHandle>)> {
        let n = dy.shape()[0];
        let heads = width / CHANNELS;
        let span = KEYS.strict_mul(width);
        let boards = n / span;
        let cubes = heads.strict_mul(stripes(boards));
        let dq = self.empty::<u16>(n)?;
        let dk = self.empty::<u16>(n)?;
        let dv = self.empty::<u16>(n)?;
        let sums = self.empty::<f32>(stripes(boards).strict_mul(span))?;
        let bias = saved.gab.as_ref().map(|gab| &gab.bias);
        let dbias = bias
            .map(|bias| self.empty::<f32>(bias.shape()[0]))
            .transpose()?;
        let bad = self.bad(cubes)?;
        // Without a bias both bindings repeat an input and stay unused.
        attn_square_v2_backward::launch(
            &self.client,
            grid(cubes)?,
            CubeDim::new_1d(threads(UNITS)),
            arg(&saved.q),
            arg(&saved.k),
            arg(&saved.v),
            arg(shift),
            arg(bias.unwrap_or(&saved.q)),
            arg(dy),
            arg(&dq),
            arg(&dk),
            arg(&dv),
            arg(&sums),
            arg(dbias.as_ref().unwrap_or(shift)),
            arg(&bad),
            bias.is_some(),
        );
        let cells = dshift.shape()[0];
        let bad = self.bad(cells)?;
        self.write(dshift);
        attn_shift::launch(
            &self.client,
            grid(cells)?,
            CubeDim::new_1d(threads(KEYS)),
            arg(&sums),
            arg(dshift),
            arg(&bad),
        );
        return Ok(([dq, dk, dv], dbias));
    }

    // Both gradients of one product from the BF16 gradient G of its output:
    // FP32 dW and BF16 dX.
    pub(super) fn wide_backward(
        &mut self,
        x: &TensorHandle,
        w: &Projection,
        g: &TensorHandle,
        dw: &TensorHandle,
        dx: &TensorHandle,
    ) -> io::Result<()> {
        self.wide(w, g, &w.weight, Wide::Cast(dx), true, false)?;
        self.write(dw);
        return self.wide(w, g, x, Wide::Keep(dw), false, true);
    }

    // Without `keep` every block releases what its reverse would read.
    fn v2_forward(
        &mut self,
        model: &V2Model<Projection>,
        planes: Vec<u16>,
        boards: usize,
        keep: bool,
    ) -> io::Result<Forward> {
        let width = model.config.width;
        let rows = boards.strict_mul(KEYS);
        let n = rows.strict_mul(width);
        let units = CubeDim::new_1d(threads(UNITS));
        if planes.len() != boards.strict_mul(BOARD_BF16_LEN) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let planes = self.upload(planes)?;
        let projected = self.project(&planes, &model.input, rows)?;
        let mut x = self.empty::<u16>(n)?;
        let bad = self.bad(n / UNITS)?;
        position::launch(
            &self.client,
            grid(n / UNITS)?,
            units,
            arg(&projected),
            arg(&model.squares),
            arg(&x),
            arg(&bad),
        );
        drop(projected);
        let mut blocks = Vec::new();
        for w in &model.blocks {
            let (norm, inv) = self.norm(&x, &w.read_gain, rows)?;
            let q = self.empty::<u16>(n)?;
            let k = self.empty::<u16>(n)?;
            let v = self.empty::<u16>(n)?;
            for (w, out) in [(&w.q, &q), (&w.k, &k), (&w.v, &v)] {
                self.wide(w, &norm, &w.weight, Wide::Cast(out), false, false)?;
            }
            let gab = w.gab.as_ref().zip(model.gab.as_ref());
            let gab = gab
                .map(|(layer, shared)| gab_forward(self, model.config, &norm, layer, shared))
                .transpose()?;
            let bias = gab.as_ref().map(|gab| &gab.bias);
            let joined = self.v2_attention(&q, &k, &v, &w.shift, bias, width)?;
            let middle = self.empty::<u16>(n)?;
            let skip = Wide::Skip(&x, &middle);
            self.wide(&w.o, &joined, &w.o.weight, skip, false, false)?;
            let (next, feed_inv, z) =
                self.feed_forward(&middle, &w.feed_gain, &w.up, &w.down, rows)?;
            let saved = Saved {
                x,
                inv,
                q,
                k,
                v,
                gab,
                joined,
                middle,
                feed_inv,
                z,
            };
            blocks.extend(keep.then_some(saved));
            x = next;
            // Releases this block's scratch, 0.7 GB at D = 1024 and 1,024
            // boards. The wait costs one launch latency per block.
            self.sync_writes()?;
        }
        let (norm, inv) = self.norm(&x, &model.gain, rows)?;
        let uw = self.empty::<u16>(rows.strict_mul(policy::WIDTH))?;
        let w = &model.policy;
        self.wide(w, &norm, &w.weight, Wide::Cast(&uw), false, false)?;
        let scores = self.empty::<f32>(boards.strict_mul(MOVE_COUNT))?;
        let bad = self.bad(boards)?;
        policy::scores::launch(
            &self.client,
            grid(boards)?,
            units,
            arg(&uw),
            arg(&scores),
            arg(&bad),
        );
        return Ok(Forward {
            planes,
            blocks,
            x,
            inv,
            norm,
            uw,
            scores,
        });
    }

    /// Raw scores [board, move cell] of one forward pass, illegal cells
    /// included. The value head doesn't run.
    pub(crate) fn forward_policy_logits(
        &mut self,
        model: &V2Model<Projection>,
        planes: Vec<u16>,
        boards: usize,
    ) -> io::Result<Vec<f32>> {
        let scores = self.v2_forward(model, planes, boards, false)?.scores;
        let scores = self.read_phase(&[scores])?.ok_or(ErrorKind::InvalidData)?;
        return Ok(scores);
    }

    /// One pass forward and back over `batch`, whose boards are part of an
    /// update of `global_boards`. A failed status or loss shows at the
    /// caller's next `read_phase`.
    pub(crate) fn v2_pass(
        &mut self,
        layout: &V2Layout,
        model: &V2Model<Projection>,
        batch: V2Batch,
        global_boards: f32,
    ) -> io::Result<Pass> {
        let boards = batch.boards;
        let value_weight = layout.config.value_weight;
        let forward = self.v2_forward(model, batch.planes_bf16, boards, true)?;
        let slab = self.zeros(layout.values)?;
        self.sync_writes()?;
        let grad = self.v2_gradients(layout, &slab)?;
        let Forward {
            planes,
            blocks,
            x,
            inv,
            norm,
            uw,
            scores,
        } = forward;
        let (policy, duw) = self.legal_loss(
            &scores,
            &uw,
            batch.row_offsets,
            batch.legal_cells,
            batch.legal_targets,
            global_boards,
        )?;
        let g = self.cast(&duw)?;
        let dnorm = self.empty::<u16>(x.shape()[0])?;
        self.wide_backward(&norm, &model.policy, &g, &grad.policy, &dnorm)?;
        let value = (value_weight > 0.0)
            .then(|| {
                let divisor = global_boards / value_weight;
                self.value_loss(model, &grad, &norm, batch.wdl_targets, divisor)
            })
            .transpose()?;
        let (value, spread) = value.unzip();
        let parts = [Some(&dnorm), spread.as_ref()];
        let parts = parts.into_iter().flatten().collect::<Vec<_>>();
        let mut g = self.empty::<u16>(x.shape()[0])?;
        let mut dx = self.join_backward(
            &x,
            &model.gain,
            &inv,
            &parts,
            None,
            Some(&grad.gain),
            Some(&g),
        )?;
        drop((uw, scores, duw, norm, x, dnorm, spread));
        self.sync_writes()?;
        // The bias projection every block shares sums from the last block to
        // the first, which writes the slab's view.
        let mut shared = None;
        let blocks = model.blocks.iter().zip(&grad.blocks).zip(blocks);
        for (l, ((w, dw), saved)) in blocks.enumerate().rev() {
            let sum = match &grad.gab {
                Some(last) if l > 0 => Some(self.empty::<f32>(last.shape()[0])?),
                last => last.clone(),
            };
            let sums = sum.as_ref().map(|sum| (sum, shared.as_ref()));
            (dx, g) = self.v2_block_backward(w, dw, saved, &dx, &g, sums)?;
            shared = sum;
            self.sync_writes()?;
        }
        let w = &model.input;
        self.write(&grad.input);
        self.wide(w, &g, &planes, Wide::Keep(&grad.input), false, true)?;
        let cells = grad.squares.shape()[0];
        self.write(&grad.squares);
        let bad = self.bad(cells / UNITS)?;
        squares_backward::launch(
            &self.client,
            grid(cells / UNITS)?,
            CubeDim::new_1d(threads(UNITS)),
            arg(&dx),
            arg(&grad.squares),
            arg(&bad),
        );
        self.sync_writes()?;
        return Ok(Pass {
            gradient: slab,
            policy,
            value,
        });
    }

    // From the gradient on a block's output to that on its input, each in
    // FP32 for the residual path and in BF16 for the next product. `shared` is
    // where the shared bias projection's gradient goes and the later blocks'
    // sum it adds.
    fn v2_block_backward(
        &mut self,
        w: &V2Block<Projection>,
        grad: &V2Block<TensorHandle>,
        saved: Saved,
        dx: &TensorHandle,
        g: &TensorHandle,
        shared: Option<(&TensorHandle, Option<&TensorHandle>)>,
    ) -> io::Result<(TensorHandle, TensorHandle)> {
        let n = dx.shape()[0];
        let rows = saved.inv.shape()[0];
        let activation = self.empty::<u16>(saved.z.shape()[0])?;
        let dz = self.empty::<u16>(saved.z.shape()[0])?;
        let reverse = Wide::Reverse(&saved.z, &activation, &dz);
        self.wide(&w.down, g, &w.down.weight, reverse, true, false)?;
        self.write(&grad.down);
        self.wide(&w.down, g, &activation, Wide::Keep(&grad.down), false, true)?;
        let (norm, _) = self.norm(&saved.middle, &w.feed_gain, rows)?;
        let dnorm = self.empty::<u16>(n)?;
        self.wide_backward(&norm, &w.up, &dz, &grad.up, &dnorm)?;
        let g = self.empty::<u16>(n)?;
        let dmiddle = self.join_backward(
            &saved.middle,
            &w.feed_gain,
            &saved.feed_inv,
            &[&dnorm],
            Some(dx),
            Some(&grad.feed_gain),
            Some(&g),
        )?;

        let dy = self.empty::<u16>(n)?;
        self.wide_backward(&saved.joined, &w.o, &g, &grad.o, &dy)?;
        let width = w.read_gain.shape()[0];
        let ([dq, dk, dv], dbias) =
            self.v2_attention_backward(&saved, &dy, &w.shift, &grad.shift, width)?;
        let (norm, _) = self.norm(&saved.x, &w.read_gain, rows)?;
        let mut parts = Vec::new();
        for (w, g, dw) in [
            (&w.q, &dq, &grad.q),
            (&w.k, &dk, &grad.k),
            (&w.v, &dv, &grad.v),
        ] {
            let part = self.empty::<u16>(n)?;
            self.wide_backward(&norm, w, g, dw, &part)?;
            parts.push(part);
        }
        // The bias reads the same rows, so its dX joins Q's before the norm.
        if let (Some(gab), Some(dbias), Some(dw), Some((sum, later))) =
            (saved.gab, dbias, &grad.gab, shared)
        {
            let extra = gab_backward(self, gab, &dbias, dw, sum, later)?;
            let both = self.empty::<u16>(n)?;
            let bad = self.bad(n / UNITS)?;
            ff_skip::launch(
                &self.client,
                grid(n / UNITS)?,
                CubeDim::new_1d(threads(UNITS)),
                arg(&parts[0]),
                arg(&extra),
                arg(&both),
                arg(&bad),
            );
            parts[0] = both;
        }
        let g = self.empty::<u16>(n)?;
        let dx = self.join_backward(
            &saved.x,
            &w.read_gain,
            &saved.inv,
            &parts.iter().collect::<Vec<_>>(),
            Some(&dmiddle),
            Some(&grad.read_gain),
            Some(&g),
        )?;
        return Ok((dx, g));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_squares_to_sm80() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadOnly, WriteOnly};

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = squares_backward::SquaresBackward::new(
            settings, device, target, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, WriteOnly, WriteOnly],
        );
    }
}
