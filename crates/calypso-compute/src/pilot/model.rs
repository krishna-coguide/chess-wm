use super::dispatch::{Dispatch, Projection, Then, Wide, arg, grid, input, threads};
use crate::expansion::{UNITS, invalid, philox};
use crate::policy::WIDTH;
use crate::rows::store;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use std::io::{self, ErrorKind};

const FEATURES: usize = 55;
const COLOR: usize = 1;
const ORIGIN: usize = COLOR + 2;
const DESTINATION: usize = ORIGIN + 64;
const SUFFIX: usize = DESTINATION + 64;
const EVENTS: usize = SUFFIX + 5;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Size {
    Pilot,
    Xl,
}

impl Size {
    // Board and history widths, blocks on either side of the middle,
    // four-head pairs in the middle, and visits at main depth.
    pub(crate) fn shape(self) -> (usize, usize, usize, usize, usize) {
        let (d, h, stages, main) = match self {
            Self::Pilot => (256, 128, 1, 3),
            Self::Xl => (1024, 256, 3, 4),
        };
        return (d, h, stages, d / crate::maps::WIDTH, main);
    }
}

// XL learns the recall's per-channel root gain from Pilot's fixed 0.25 and
// one vector per main visit from -0.0, which x + -0.0 returns bit for bit.
pub(crate) const RECALL: [f32; 2] = [0.25, -0.0];

enum Group {
    Gain(usize),
    Shift,
    Vectors(usize),
    Matrix(usize, usize),
    Filled(usize, f32),
}

// Logical group order. Cross has two input gains and no FF. Each of
// the full blocks has two gains, Q K V O, up and down, exactly once.
// XL's recall gain and visit vectors come last.
fn groups(size: Size) -> Vec<Group> {
    use Group::{Filled, Gain, Matrix, Shift, Vectors};
    let (d, h, stages, pairs, main) = size.shape();
    let mut groups = vec![
        Matrix(FEATURES, d),
        Vectors(d.strict_mul(64)),
        Shift,
        Vectors(h.strict_mul(EVENTS)),
        Vectors(h.strict_mul(64)),
        Gain(d),
        Gain(h),
        Matrix(d, h),
        Matrix(h, h),
        Matrix(h, h),
        Matrix(h, d),
        Gain(d),
        Matrix(d, WIDTH),
    ];
    let blocks = stages.strict_add(pairs).strict_mul(2);
    for c in [d, h].into_iter().chain((0..blocks).map(|_| d)) {
        let expanded = c.strict_mul(2);
        groups.extend([
            Gain(c),
            Gain(c),
            Matrix(c, c),
            Matrix(c, c),
            Matrix(c, c),
            Matrix(c, c),
            Matrix(c, expanded),
            Matrix(expanded, c),
        ]);
    }
    if size == Size::Xl {
        groups.extend([Filled(d, RECALL[0]), Filled(main.strict_mul(d), RECALL[1])]);
    }
    return groups;
}

pub(crate) struct Layout {
    // [start, length] in FP32 elements, in logical group order.
    pub(crate) offsets: Vec<u32>,
    // (input, output, count, start) in physical batch order.
    pub(crate) hidden: Vec<(usize, usize, usize, usize)>,
    pub(crate) adam: usize,
    pub(crate) values: usize,
}

// Keep policy next to the hidden matrices for one BF16 cast. Only the final
// displacement table has a length that isn't a multiple of 128 floats.
pub(crate) fn layout(size: Size) -> Layout {
    use Group::{Filled, Gain, Matrix, Shift, Vectors};
    let (d, h, ..) = size.shape();
    let groups = groups(size);
    let ff = d.strict_mul(2);
    let time_ff = h.strict_mul(2);
    let mut shapes = vec![(d, d), (d, ff), (ff, d), (h, h), (h, d), (d, h)];
    // Pilot batches its time FF matrices with the two cross projections.
    if time_ff != d {
        shapes.extend([(h, time_ff), (time_ff, h)]);
    }
    let mut layout = Layout {
        offsets: Vec::new(),
        hidden: Vec::new(),
        adam: 0,
        values: 0,
    };
    for &(i, o) in &shapes {
        let count = groups
            .iter()
            .filter(|g| matches!(g, Matrix(a, b) if (*a, *b) == (i, o)))
            .count();
        layout.hidden.push((i, o, count, layout.adam));
        layout.adam = layout.adam.strict_add(count.strict_mul(i).strict_mul(o));
    }
    let mut next = layout
        .hidden
        .iter()
        .map(|&(_, _, _, start)| start)
        .collect::<Vec<_>>();
    let size = |group: &Group| match *group {
        Matrix(i, o) => i.strict_mul(o),
        Vectors(n) | Gain(n) | Filled(n, _) => n,
        Shift => (d / 64).strict_mul(225),
    };
    layout.values = groups.iter().map(size).fold(0, usize::strict_add);
    let mut tail = layout.adam.strict_add(d.strict_mul(WIDTH));
    for group in groups {
        let n = size(&group);
        let start = match group {
            Matrix(i, WIDTH) if i == d => layout.adam,
            Matrix(i, o) if let Some(k) = shapes.iter().position(|&shape| shape == (i, o)) => {
                let start = next[k];
                next[k] = start.strict_add(n);
                start
            }
            Shift => layout.values.strict_sub(n),
            _ => {
                let start = tail;
                tail = tail.strict_add(n);
                start
            }
        };
        layout
            .offsets
            .extend([start, n].map(|x| u32::try_from(x).expect("model offsets fit in u32")));
    }
    return layout;
}

pub(crate) struct Read<P> {
    pub(crate) gain: TensorHandle,
    pub(crate) q: P,
    pub(crate) k: P,
    pub(crate) v: P,
    pub(crate) o: P,
}

pub(crate) struct Block<P> {
    pub(crate) read: Read<P>,
    pub(crate) gain: TensorHandle,
    pub(crate) up: P,
    pub(crate) down: P,
}

pub(crate) struct Model<P> {
    pub(crate) feature: P,
    pub(crate) squares: TensorHandle,
    pub(crate) shift: TensorHandle,
    pub(crate) events: TensorHandle,
    pub(crate) tags: TensorHandle,
    pub(crate) cross: Read<P>,
    pub(crate) history_gain: TensorHandle,
    pub(crate) gain: TensorHandle,
    pub(crate) policy: P,
    pub(crate) spatial: Block<P>,
    pub(crate) time: Block<P>,
    pub(crate) prepare: Vec<Block<P>>,
    pub(crate) middle: Vec<Block<P>>,
    pub(crate) finish: Vec<Block<P>>,
    // Visit k's input is x + recall * root + row k of `visits` (pilot.rs::recall).
    pub(crate) recall: TensorHandle,
    pub(crate) visits: TensorHandle,
}

// Midpoints of 2^23 equal intervals on [-1,1]. A lookup vector has no fan-in.
#[cube]
pub(crate) fn uniform(word: u32, fan: f32) -> f32 {
    let u = f32::from_bits(0x3f80_0000 | (word >> 9));
    let radius = if fan > 0.0 {
        (3.0f32 / fan).sqrt()
    } else {
        0.02f32
    };
    return (2.0 * u - 3.0 + f32::EPSILON) * radius;
}

#[cube(launch, no_contraction)]
fn initialize(offsets: &[u32], initial: &[u32], out: &mut [f32], seed: u32) {
    let group = CUBE_POS;
    let start = usize::cast_from(offsets[2 * group]);
    let n = usize::cast_from(offsets[2 * group + 1]);
    let draw = initial[2 * group] != 0;
    // A draw's fan-in, else the bits of the value every element starts at.
    let word = initial[2 * group + 1];
    let value = f32::cast_from(word);
    let mut i = ABSOLUTE_POS % UNITS;
    while i < n {
        if draw {
            // Key high word zero reserves initialization apart from exits
            // and gradients. Group and element stay in logical order.
            let mut words = Array::<u64>::new(4usize);
            words[0] = u64::cast_from(i);
            words[1] = u64::cast_from(group);
            words[2] = 0;
            words[3] = 0;
            philox(words.as_mut_slice(), u64::cast_from(seed), 0);
            out[start + i] = uniform(u32::cast_from(words[0]), value);
        } else {
            out[start + i] = f32::from_bits(word);
        }
        i += UNITS;
    }
}

#[cube(launch, no_contraction)]
fn pad(x: &[f32], out: &mut [u16], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    let c = i % 64;
    let value = if c < FEATURES {
        x[i / 64 * FEATURES + c]
    } else {
        0.0f32
    };
    store(value, false, out, bad);
}

#[cube(launch, no_contraction)]
pub(crate) fn position(projected: &[f32], squares: &[f32], out: &mut [u16], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    store(projected[i] + squares[i % squares.len()], false, out, bad);
}

#[cube]
fn event(
    vectors: &[f32],
    start: bool,
    c: usize,
    color: usize,
    from: usize,
    to: usize,
    suffix: usize,
) -> f32 {
    if start {
        return vectors[c];
    }
    let h = vectors.len() / EVENTS;
    return vectors[(COLOR + color) * h + c]
        + vectors[(ORIGIN + from) * h + c]
        + vectors[(DESTINATION + to) * h + c]
        + vectors[(SUFFIX + suffix) * h + c];
}

#[cube(launch, no_contraction)]
fn history(vectors: &[f32], events: &[u32], bounds: &[u32], out: &mut [u16], bad: &mut [u32]) {
    let h = vectors.len() / EVENTS;
    let slot = ABSOLUTE_POS / h;
    let i = 4 * slot;
    let value = event(
        vectors,
        u32::cast_from(slot) == bounds[2 * slot],
        ABSOLUTE_POS % h,
        usize::cast_from(events[i]),
        usize::cast_from(events[i + 1]),
        usize::cast_from(events[i + 2]),
        usize::cast_from(events[i + 3]),
    );
    store(value, false, out, bad);
}

#[cube]
fn uses_event(
    row: usize,
    start: bool,
    color: usize,
    from: usize,
    to: usize,
    suffix: usize,
) -> bool {
    if start {
        return row == 0;
    }
    return row == COLOR + color
        || row == ORIGIN + from
        || row == DESTINATION + to
        || row == SUFFIX + suffix;
}

#[cube(launch, no_contraction)]
fn event_feedback(events: &[u32], bounds: &[u32], dt: &[f32], grad: &mut [f32], bad: &mut [u32]) {
    let i = ABSOLUTE_POS;
    let h = grad.len() / EVENTS;
    let mut sum = 0.0f32;
    for slot in 0..bounds.len() / 2 {
        let offset = 4 * slot;
        if uses_event(
            i / h,
            u32::cast_from(slot) == bounds[2 * slot],
            usize::cast_from(events[offset]),
            usize::cast_from(events[offset + 1]),
            usize::cast_from(events[offset + 2]),
            usize::cast_from(events[offset + 3]),
        ) {
            sum += dt[slot * h + i % h];
        }
    }
    grad[i] = sum;
    bad[i] = select(invalid(sum), 1u32, 0u32);
}

// Positions are mover-relative; only the cross tags use absolute squares.
#[cube(launch, no_contraction)]
fn board_feedback(
    dx: &[f32],
    padded: &[f32],
    squares: &mut [f32],
    features: &mut [f32],
    bad: &mut [u32],
) {
    let i = ABSOLUTE_POS;
    let mut sum = 0.0f32;
    for board in 0..dx.len() / squares.len() {
        sum += dx[board * squares.len() + i];
    }
    squares[i] = sum;
    if i < features.len() {
        features[i] = padded[i / FEATURES * 64 + i % FEATURES];
    }
    bad[i] = select(invalid(sum), 1u32, 0u32);
}

impl Dispatch {
    pub(crate) fn read_initial(
        &mut self,
        layout: &Layout,
        offsets: &TensorHandle,
        seed: u32,
    ) -> io::Result<TensorHandle> {
        // Each pair selects either a random radius by fan-in or a constant.
        let initial = groups(self.size).into_iter().flat_map(|group| {
            let (draw, word) = match group {
                Group::Gain(_) => (false, 1.0f32.to_bits()),
                Group::Shift => (false, 0.0f32.to_bits()),
                Group::Filled(_, value) => (false, value.to_bits()),
                Group::Vectors(_) => (true, 0),
                Group::Matrix(i, _) => (true, u32::try_from(i).expect("model fan-in fits in u32")),
            };
            [u32::from(draw), word]
        });
        let initial = self.upload(initial.collect())?;
        let master = self.empty::<f32>(layout.values)?;
        let words = layout.offsets.len();
        initialize::launch(
            &self.client,
            grid(words / 2)?,
            CubeDim::new_1d(threads(UNITS)),
            input::<u32>(offsets, words)?,
            input::<u32>(&initial, words)?,
            arg(&master),
            seed,
        );
        self.sync_writes()?;
        return Ok(master);
    }

    pub(crate) fn cast(&mut self, values: &TensorHandle) -> io::Result<TensorHandle> {
        let out = self.empty::<u16>(values.shape()[0])?;
        self.then(values, Then::Cast(&out))?;
        return Ok(out);
    }

    fn pad(&mut self, values: &TensorHandle, rows: usize) -> io::Result<TensorHandle> {
        let n = rows.strict_mul(64);
        let out = self.empty::<u16>(n)?;
        let bad = self.bad(n / UNITS)?;
        pad::launch(
            &self.client,
            grid(n / UNITS)?,
            CubeDim::new_1d(threads(UNITS)),
            input::<f32>(values, rows.strict_mul(FEATURES))?,
            arg(&out),
            arg(&bad),
        );
        return Ok(out);
    }

    pub(crate) fn read_model(
        &mut self,
        layout: &Layout,
        master: &TensorHandle,
    ) -> io::Result<Model<Projection>> {
        let (d, ..) = self.size.shape();
        let prefix = layout.adam.strict_add(d.strict_mul(WIDTH));
        let matrices = self.view::<f32>(master, 0, prefix)?;
        let bits = self.cast(&matrices)?;
        let model = self.bind_model(layout, master, Some(&bits), Self::projection)?;
        self.sync_writes()?;
        return Ok(model);
    }

    pub(crate) fn gradients(
        &mut self,
        layout: &Layout,
        slab: &TensorHandle,
    ) -> io::Result<Model<TensorHandle>> {
        return self.bind_model(layout, slab, None, |_, view, _, _, _| Ok(view));
    }

    fn bind_model<P>(
        &mut self,
        layout: &Layout,
        master: &TensorHandle,
        bits: Option<&TensorHandle>,
        projection: impl Fn(&mut Self, TensorHandle, usize, usize, Option<u32>) -> io::Result<P>,
    ) -> io::Result<Model<P>> {
        let (groups, _) = layout.offsets.as_chunks::<2>();
        let views = groups
            .iter()
            .map(|&pair| {
                let [start, n] =
                    pair.map(|x| usize::try_from(x).expect("model indices fit in usize"));
                if let Some(bits) = bits
                    && start < bits.shape()[0]
                {
                    self.view::<u16>(bits, start, n)
                } else {
                    self.view::<f32>(master, start, n)
                }
            })
            .collect::<io::Result<Vec<_>>>()?;
        let [
            features,
            squares,
            shift,
            events,
            tags,
            query,
            history_gain,
            q,
            k,
            v,
            o,
            gain,
            policy,
            blocks @ ..,
        ] = views.as_slice()
        else {
            return Err(ErrorKind::InvalidInput.into());
        };
        let ([spatial, time, blocks @ ..], recall) = blocks.as_chunks::<8>() else {
            return Err(ErrorKind::InvalidInput.into());
        };
        let block = |d: &mut Self,
                     weights: &[TensorHandle; 8],
                     ordinal: Option<u32>|
         -> io::Result<Block<P>> {
            let id = |index| ordinal.map(|b| b.strict_mul(6).strict_add(index));
            let [gain, ff, q, k, v, o, up, down] = weights;
            let c = gain.shape()[0];
            let expanded = c.strict_mul(2);
            Ok(Block {
                read: Read {
                    gain: gain.clone(),
                    q: projection(d, q.clone(), c, c, id(0))?,
                    k: projection(d, k.clone(), c, c, id(1))?,
                    v: projection(d, v.clone(), c, c, id(2))?,
                    o: projection(d, o.clone(), c, c, id(3))?,
                },
                gain: ff.clone(),
                up: projection(d, up.clone(), c, expanded, id(4))?,
                down: projection(d, down.clone(), expanded, c, id(5))?,
            })
        };
        let (d, h, stages, pairs, main) = self.size.shape();
        // Pilot recalls with the constants XL starts from; a gradient
        // written to them is dropped.
        let (recall, visits) = match recall {
            [gain, visits] => (gain.clone(), visits.clone()),
            [] => (
                self.upload(vec![RECALL[0]; d])?,
                self.upload(vec![RECALL[1]; main.strict_mul(d)])?,
            ),
            _ => return Err(ErrorKind::InvalidInput.into()),
        };
        let middle = pairs.strict_mul(2);
        if blocks.len() != stages.strict_mul(2).strict_add(middle) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let mut weights = (0u32..).zip(blocks);
        let last = u32::try_from(blocks.len().strict_sub(1)).expect("block index fits in u32");
        let mut stage = |dispatch: &mut Self, count| {
            weights
                .by_ref()
                .take(count)
                .map(|(ordinal, w)| block(dispatch, w, (ordinal != last).then_some(ordinal)))
                .collect::<io::Result<Vec<_>>>()
        };
        let feature = if bits.is_some() {
            self.pad(features, d)?
        } else {
            features.clone()
        };
        let model = Model {
            feature: projection(self, feature, 64, d, None)?,
            squares: squares.clone(),
            shift: shift.clone(),
            events: events.clone(),
            tags: tags.clone(),
            cross: Read {
                gain: query.clone(),
                q: projection(self, q.clone(), d, h, None)?,
                k: projection(self, k.clone(), h, h, None)?,
                v: projection(self, v.clone(), h, h, None)?,
                o: projection(self, o.clone(), h, d, None)?,
            },
            history_gain: history_gain.clone(),
            gain: gain.clone(),
            policy: projection(self, policy.clone(), d, WIDTH, None)?,
            spatial: block(self, spatial, None)?,
            time: block(self, time, None)?,
            prepare: stage(self, stages)?,
            middle: stage(self, middle)?,
            finish: stage(self, stages)?,
            recall,
            visits,
        };
        return Ok(model);
    }

    pub(crate) fn read_inputs(
        &mut self,
        model: &Model<Projection>,
        features: Vec<f32>,
        events: &TensorHandle,
        bounds: &TensorHandle,
        roots: usize,
    ) -> io::Result<(TensorHandle, TensorHandle, TensorHandle)> {
        let (d, h, ..) = self.size.shape();
        let rows = roots.strict_mul(64);
        let values = self.upload(features)?;
        let padded = self.pad(&values, rows)?;
        let projected = self.project(&padded, &model.feature, rows)?;
        let n = rows.strict_mul(d);
        let board = self.empty::<u16>(n)?;
        let bad = self.bad(n / UNITS)?;
        position::launch(
            &self.client,
            grid(n / UNITS)?,
            CubeDim::new_1d(threads(UNITS)),
            arg(&projected),
            input::<f32>(&model.squares, d.strict_mul(64))?,
            arg(&board),
            arg(&bad),
        );
        // History covers every slot, boards may cover only the last roots.
        let slots = bounds.shape()[0] / 2;
        let n = slots.strict_mul(h);
        let time = self.empty::<u16>(n)?;
        let bad = self.bad(n / UNITS)?;
        history::launch(
            &self.client,
            grid(n / UNITS)?,
            CubeDim::new_1d(threads(UNITS)),
            input::<f32>(&model.events, h.strict_mul(EVENTS))?,
            input::<u32>(events, slots.strict_mul(4))?,
            input::<u32>(bounds, slots.strict_mul(2))?,
            arg(&time),
            arg(&bad),
        );
        self.sync_writes()?;
        return Ok((board, time, padded));
    }

    pub(crate) fn inputs_backward(
        &mut self,
        model: &Model<Projection>,
        grad: &Model<TensorHandle>,
        padded: &TensorHandle,
        events: &TensorHandle,
        bounds: &TensorHandle,
        dx: &TensorHandle,
        dt: &TensorHandle,
    ) -> io::Result<()> {
        let (d, h, ..) = self.size.shape();
        let (grid, units, bad) = self.owners(h.strict_mul(EVENTS))?;
        self.write(&grad.events);
        event_feedback::launch(
            &self.client,
            grid,
            units,
            arg(events),
            arg(bounds),
            input::<f32>(dt, (bounds.shape()[0] / 2).strict_mul(h))?,
            arg(&grad.events),
            arg(&bad),
        );
        // Fixed features have no dX. Only the BF16 G and the saved padded
        // rows enter this wide product; its checked result includes padding.
        let g = self.cast(dx)?;
        let dw = self.empty::<f32>(d.strict_mul(64))?;
        self.wide(&model.feature, &g, padded, Wide::Keep(&dw), false, true)?;
        let (grid, units, bad) = self.owners(d.strict_mul(64))?;
        self.write(&grad.squares);
        self.write(&grad.feature);
        board_feedback::launch(
            &self.client,
            grid,
            units,
            arg(dx),
            arg(&dw),
            arg(&grad.squares),
            arg(&grad.feature),
            arg(&bad),
        );
        return self.sync_writes();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lowers_inputs_to_sm120() {
        use crate::test_support::{BUFFER, compile, setup};
        use BufferIOAttr::{ReadOnly, WriteOnly};

        let (settings, device, target) = setup(threads(UNITS));
        let kernel =
            initialize::Initialize::new(settings, device, target, BUFFER, BUFFER, BUFFER, ());
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly],
        );

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = pad::Pad::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(threads(UNITS));
        let kernel =
            position::Position::new(settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(threads(UNITS));
        let kernel = history::History::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(64);
        let kernel = event_feedback::EventFeedback::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly],
        );

        let (settings, device, target) = setup(64);
        let kernel = board_feedback::BoardFeedback::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
        );
        compile(
            define_kernel(&kernel).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly],
        );
    }

    #[test]
    fn packs_aligned_groups() {
        let model = layout(Size::Pilot);
        let (groups, _) = model.offsets.as_chunks::<2>();
        // Spatial Q, time down, cross Q, policy, feature and displacement.
        for (group, expected) in [
            (15, [0, 65_536]),
            (28, [2_818_048, 32_768]),
            (7, [2_785_280, 32_768]),
            (12, [2_850_816, 98_304]),
            (0, [2_949_120, 14_080]),
            (2, [3_008_640, 900]),
        ] {
            assert_eq!(groups[group], expected, "group {group}");
        }
        for (size, values, hidden, matrices) in [
            (Size::Pilot, 3_009_540, 2_850_816, &[20, 5, 5, 6, 2, 2][..]),
            (
                Size::Xl,
                127_617_296,
                127_008_768,
                &[60, 15, 15, 6, 1, 1, 1, 1],
            ),
        ] {
            let (d, h, ..) = size.shape();
            let model = layout(size);
            assert_eq!((model.values, model.adam), (values, hidden), "width {d}");
            let counts = model
                .hidden
                .iter()
                .map(|&(_, _, count, _)| count)
                .collect::<Vec<_>>();
            assert_eq!(counts, matrices, "width {d}");
            let (groups, _) = model.offsets.as_chunks::<2>();
            for (group, input, output) in [
                (7usize, d, h),
                (10, h, d),
                (27, h, h.strict_mul(2)),
                (28, h.strict_mul(2), h),
            ] {
                let [offset, len] = groups[group].map(|x| usize::try_from(x).unwrap());
                assert_eq!(len, input.strict_mul(output), "width {d}, group {group}");
                assert!(
                    model.hidden.iter().any(|&(i, o, count, start)| {
                        (i, o) == (input, output)
                            && (start..start.strict_add(len.strict_mul(count))).contains(&offset)
                    }),
                    "width {d}, group {group}"
                );
            }
            let mut ranges = groups.to_vec();
            ranges.sort_unstable();
            let mut end = 0u32;
            for [start, len] in ranges {
                assert_eq!(start, end, "width {d}");
                let align = if usize::try_from(start).unwrap()
                    < model.adam.strict_add(d.strict_mul(WIDTH))
                {
                    256
                } else {
                    128
                };
                assert!(start.is_multiple_of(align), "{start}");
                end = start.strict_add(len);
            }
            assert_eq!(usize::try_from(end).unwrap(), model.values, "width {d}");
        }
    }

    #[test]
    fn draws_symmetric_weights() {
        // Exact outer midpoints, then first Philox word with zero counter
        // and key. Round the division, square root and product to FP32.
        for (word, fan, bits) in [
            (0, 3.0, 0xbf7f_fffe),
            (u32::MAX, 3.0, 0x3f7f_fffe),
            (0x6627_e8d5, 55.0, 0xbd41_25f1),
            (0x6627_e8d5, 0.0, 0xbb84_5261),
        ] {
            assert_eq!(uniform(word, fan).to_bits(), bits, "{word} {fan}");
        }
    }

    #[test]
    fn embeds_previous_move() {
        for size in [Size::Pilot, Size::Xl] {
            let (_, h, ..) = size.shape();
            let col = h.strict_sub(1);
            let mut vectors = vec![0.0; h.strict_mul(EVENTS)];
            for (row, value) in [
                (0usize, -1.0),
                (1, 1.0),
                (2, 2.0),
                (52, 4.0),
                (123, 8.0),
                (135, 16.0),
            ] {
                vectors[row.strict_mul(h).strict_add(col)] = value;
            }
            for (start, fields, expected, expected_rows) in [
                (true, [0; 4], -1.0f32, &[0][..]),
                (false, [1, 52, 36, 0], 2.0, &[2, 55, 103, 131]),
                (false, [0, 49, 56, 4], 29.0, &[1, 52, 123, 135]),
            ] {
                let [color, from, to, suffix] = fields;
                let used: Vec<_> = (0..EVENTS)
                    .filter(|&row| uses_event(row, start, color, from, to, suffix))
                    .collect();
                assert_eq!(used, expected_rows, "width {h} {start} {fields:?}");
                let x = event(&vectors, start, col, color, from, to, suffix);
                assert_eq!(
                    x.to_bits(),
                    expected.to_bits(),
                    "width {h} {start} {fields:?}"
                );
            }
        }
    }
}
