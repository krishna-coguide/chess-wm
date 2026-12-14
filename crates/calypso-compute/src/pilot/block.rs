use super::dispatch::{Dispatch, H, arg, grid, input, threads};
use super::model::{Model, Read};
use crate::KEYS;
use crate::attention::{CHANNELS, attn_dot, attn_history, attn_read};
use crate::position::{attn_rotate, attn_tag};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use std::io;

const UNITS: usize = 64;

// read_batch sorts intact games by length. Budget b·R·P ≤ 64M against
// the longest game, then trim P to the visible prefixes of this slab.
fn slab(slots: &[[u32; 2]], questions: usize, first: usize) -> (usize, usize) {
    let &[start, end] = slots.last().expect("nonempty Pilot batch");
    let longest = usize::try_from(end.strict_sub(start)).expect("Pilot indices fit in usize");
    let mut width = slots.len().strict_mul(KEYS) / questions.strict_mul(longest);
    if questions == 1 {
        // Time has at least 64 available slots per slab. Two BF16 rows
        // together keep the next query start aligned to 512 bytes.
        width = width.strict_sub(width % 2);
    }
    let count = width.min(slots.len().strict_sub(first));
    let pitch = (first..)
        .zip(&slots[first..first.strict_add(count)])
        .map(|(p, &[start, _])| {
            p.strict_add(1)
                .strict_sub(usize::try_from(start).expect("Pilot indices fit in usize"))
        })
        .max()
        .expect("at least one query fits");
    return (count, pitch);
}

fn timeline(bounds: &[u32], questions: usize, first: usize, count: usize) -> Vec<u32> {
    let mut layout = [H / CHANNELS, questions, first, count]
        .map(|x| u32::try_from(x).expect("Pilot indices fit in u32"))
        .to_vec();
    layout.extend_from_slice(bounds);
    return layout;
}

impl Dispatch {
    pub(crate) fn owners(&mut self, n: usize) -> io::Result<(CubeCount, CubeDim, TensorHandle)> {
        return Ok((
            grid(n.div_ceil(UNITS))?,
            CubeDim::new_1d(threads(UNITS)),
            self.bad(n)?,
        ));
    }

    fn rotate(&mut self, layout: &TensorHandle, x: &TensorHandle) -> io::Result<()> {
        let (grid, units, bad) = self.owners(x.shape()[0] / 2)?;
        self.write(x);
        attn_rotate::launch(
            &self.client,
            grid,
            units,
            arg(layout),
            arg(x),
            arg(&bad),
            false,
        );
        return Ok(());
    }

    pub(crate) fn dot(
        &mut self,
        layout: &TensorHandle,
        q: &TensorHandle,
        k: &TensorHandle,
        pitch: usize,
    ) -> io::Result<TensorHandle> {
        let rows = q.shape()[0] / CHANNELS;
        let scores = self.empty::<f32>(rows.strict_mul(pitch))?;
        let (grid, units, bad) = self.owners(rows)?;
        attn_dot::launch(
            &self.client,
            grid,
            units,
            arg(layout),
            arg(q),
            arg(k),
            arg(&scores),
            arg(&bad),
        );
        return Ok(scores);
    }

    pub(crate) fn read(
        &mut self,
        layout: &TensorHandle,
        a: &TensorHandle,
        v: &TensorHandle,
        out: &TensorHandle,
    ) -> io::Result<()> {
        let (grid, units, bad) = self.owners(out.shape()[0])?;
        attn_read::launch(
            &self.client,
            grid,
            units,
            arg(layout),
            arg(a),
            arg(v),
            arg(out),
            arg(&bad),
            false,
        );
        return Ok(());
    }

    fn read_slabs(
        &mut self,
        q: &TensorHandle,
        k: &TensorHandle,
        v: &TensorHandle,
        bounds: &[u32],
        questions: usize,
    ) -> io::Result<TensorHandle> {
        let (slots, _) = bounds.as_chunks::<2>();
        let stride = questions.strict_mul(H);
        let joined = self.empty::<f32>(slots.len().strict_mul(stride))?;
        let mut first = 0usize;
        while first < slots.len() {
            let (count, pitch) = slab(slots, questions, first);
            let layout = self.upload(timeline(bounds, questions, first, count))?;
            let start = first.strict_mul(stride);
            let n = count.strict_mul(stride);
            let left = self.view::<u16>(q, start, n)?;
            let out = self.view::<f32>(&joined, start, n)?;
            let a = self.dot(&layout, &left, k, pitch)?;
            self.sync_writes()?;
            let (grid, units, bad) = self.owners(n / CHANNELS)?;
            self.write(&a);
            attn_history::launch(&self.client, grid, units, arg(&layout), arg(&a), arg(&bad));
            self.write(&out);
            self.read(&layout, &a, v, &out)?;
            first = first.strict_add(count);
        }
        return self.cast(&joined);
    }

    pub(crate) fn read_history(
        &mut self,
        model: &Model,
        board: &TensorHandle,
        time: &TensorHandle,
        absolute: &TensorHandle,
        bounds: &[u32],
    ) -> io::Result<TensorHandle> {
        let m = bounds.len() / 2;
        let bank = self.upload(timeline(bounds, 1, 0, m))?;
        let read = |d: &mut Self, weights: &Read, x: &TensorHandle, past: Option<&TensorHandle>| {
            let questions = if past.is_some() { KEYS } else { 1 };
            let rows = m.strict_mul(questions);
            let (norm, _) = d.norm(x, &weights.gain, rows)?;
            let q = d.project(&norm, &weights.q, rows)?;
            let (kv, layout) = if let Some(t) = past {
                d.sync_writes()?;
                let (grid, units, bad) = d.owners(rows.strict_mul(H))?;
                d.write(&q);
                attn_tag::launch(
                    &d.client,
                    grid,
                    units,
                    input::<u32>(absolute, rows)?,
                    input::<f32>(&model.tags, KEYS * H)?,
                    arg(&q),
                    arg(&bad),
                );
                let (source, _) = d.norm(t, &model.history_gain, m)?;
                (source, d.upload(timeline(bounds, questions, 0, m))?)
            } else {
                (norm, bank.clone())
            };
            let k = d.project(&kv, &weights.k, m)?;
            let v = d.project(&kv, &weights.v, m)?;
            d.sync_writes()?;
            d.rotate(&layout, &q)?;
            d.rotate(&bank, &k)?;
            let q = d.cast(&q)?;
            let k = d.cast(&k)?;
            let v = d.cast(&v)?;
            let joined = d.read_slabs(&q, &k, &v, bounds, questions)?;
            let update = d.project(&joined, &weights.o, rows)?;
            d.skip(x, &update)
        };
        let middle = read(self, &model.time.read, time, None)?;
        let (past, _, _) = self.feed_forward(
            &middle,
            &model.time.gain,
            &model.time.up,
            &model.time.down,
            m,
        )?;
        let combined = read(self, &model.cross, board, Some(&past))?;
        self.sync_writes()?;
        return Ok(combined);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_history_slabs() {
        let mut small = vec![[0, 3]; 3];
        small.extend([[3, 7]; 4]);
        small.extend([[7, 12]; 5]);
        let mut long = [[2, 101]; 101];
        long[0] = [0, 2];
        long[1] = [0, 2];
        for (slots, questions, first, expected) in [
            (&small[..], 64, 2, (2, 3)),
            (&small[..3], 64, 2, (1, 3)),
            (&small, 64, 10, (2, 5)),
            (&long, 1, 0, (64, 62)),
            (&long, 1, 64, (37, 99)),
        ] {
            assert_eq!(
                slab(slots, questions, first),
                expected,
                "{questions} {first}"
            );
        }
    }
}
