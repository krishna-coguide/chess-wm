use super::dispatch::{D, Dispatch, H, Projection, arg, grid, input, threads};
use crate::expansion::{UNITS, invalid, philox};
use crate::policy::WIDTH;
use crate::rows::{ff_cast, store};
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use std::io::{self, ErrorKind};

const FEATURES: usize = 55;
const COLOR: usize = 1;
const ORIGIN: usize = COLOR + 2;
const DESTINATION: usize = ORIGIN + 64;
const SUFFIX: usize = DESTINATION + 64;
const EVENTS: usize = SUFFIX + 5;

enum Group {
    Gain(usize),
    Shift,
    Vectors(usize),
    Matrix(usize, usize),
}

// Logical group order. Cross has two input gains and no FF. Each of
// the six full blocks has two gains, Q K V O, up and down, exactly once.
fn groups() -> Vec<Group> {
    use Group::{Gain, Matrix, Shift, Vectors};
    let mut groups = vec![
        Matrix(FEATURES, D),
        Vectors(64 * D),
        Shift,
        Vectors(EVENTS * H),
        Vectors(64 * H),
        Gain(D),
        Gain(H),
        Matrix(D, H),
        Matrix(H, H),
        Matrix(H, H),
        Matrix(H, D),
        Gain(D),
        Matrix(D, WIDTH),
    ];
    for c in [D, H, D, D, D, D] {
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
    return groups;
}

const POLICY: usize = D * WIDTH;
const HIDDEN: [(usize, usize); 6] = [(D, D), (D, 2 * D), (2 * D, D), (H, H), (H, D), (D, H)];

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
pub(crate) fn layout() -> Layout {
    use Group::{Gain, Matrix, Shift, Vectors};
    let groups = groups();
    let mut layout = Layout {
        offsets: Vec::new(),
        hidden: Vec::new(),
        adam: 0,
        values: 0,
    };
    for (i, o) in HIDDEN {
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
        Vectors(n) | Gain(n) => n,
        Shift => 225 * (D / 64),
    };
    layout.values = groups.iter().map(size).fold(0, usize::strict_add);
    let mut tail = layout.adam.strict_add(POLICY);
    for group in groups {
        let n = size(&group);
        let start = match group {
            Matrix(D, WIDTH) => layout.adam,
            Matrix(i, o) if let Some(k) = HIDDEN.iter().position(|&shape| shape == (i, o)) => {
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
            .extend([start, n].map(|x| u32::try_from(x).expect("Pilot offsets fit in u32")));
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
    pub(crate) prepare: Block<P>,
    pub(crate) route: Block<P>,
    pub(crate) use_block: Block<P>,
    pub(crate) finish: Block<P>,
}

// Midpoints of 2^23 equal intervals on [-1,1]. A lookup vector has no fan-in.
#[cube]
fn uniform(word: u32, fan: f32) -> f32 {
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
    let value = f32::cast_from(initial[2 * group + 1]);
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
            out[start + i] = value;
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
fn position(projected: &[f32], squares: &[f32], out: &mut [u16], bad: &mut [u32]) {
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
    return vectors[(COLOR + color) * H + c]
        + vectors[(ORIGIN + from) * H + c]
        + vectors[(DESTINATION + to) * H + c]
        + vectors[(SUFFIX + suffix) * H + c];
}

#[cube(launch, no_contraction)]
fn history(vectors: &[f32], events: &[u32], bounds: &[u32], out: &mut [u16], bad: &mut [u32]) {
    let slot = ABSOLUTE_POS / H;
    let i = 4 * slot;
    let value = event(
        vectors,
        u32::cast_from(slot) == bounds[2 * slot],
        ABSOLUTE_POS % H,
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
    let mut sum = 0.0f32;
    for slot in 0..bounds.len() / 2 {
        let offset = 4 * slot;
        if uses_event(
            i / H,
            u32::cast_from(slot) == bounds[2 * slot],
            usize::cast_from(events[offset]),
            usize::cast_from(events[offset + 1]),
            usize::cast_from(events[offset + 2]),
            usize::cast_from(events[offset + 3]),
        ) {
            sum += dt[slot * H + i % H];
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
        let initial = groups().into_iter().flat_map(|group| {
            let (draw, value) = match group {
                Group::Gain(_) => (false, 1),
                Group::Shift => (false, 0),
                Group::Vectors(_) => (true, 0),
                Group::Matrix(i, _) => (true, i),
            };
            [
                u32::from(draw),
                u32::try_from(value).expect("Pilot fan-in fits in u32"),
            ]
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
        let n = values.shape()[0];
        if !n.is_multiple_of(UNITS) {
            return Err(ErrorKind::InvalidInput.into());
        }
        let out = self.empty::<u16>(n)?;
        let bad = self.bad(n / UNITS)?;
        ff_cast::launch(
            &self.client,
            grid(n / UNITS)?,
            CubeDim::new_1d(threads(UNITS)),
            input::<f32>(values, n)?,
            arg(&out),
            arg(&bad),
        );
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
        let prefix = layout.adam.strict_add(POLICY);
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
                    pair.map(|x| usize::try_from(x).expect("Pilot indices fit in usize"));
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
        let ([spatial, time, prepare, route, use_block, finish], []) = blocks.as_chunks::<8>()
        else {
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
        let feature = if bits.is_some() {
            self.pad(features, D)?
        } else {
            features.clone()
        };
        let model = Model {
            feature: projection(self, feature, 64, D, None)?,
            squares: squares.clone(),
            shift: shift.clone(),
            events: events.clone(),
            tags: tags.clone(),
            cross: Read {
                gain: query.clone(),
                q: projection(self, q.clone(), D, H, None)?,
                k: projection(self, k.clone(), H, H, None)?,
                v: projection(self, v.clone(), H, H, None)?,
                o: projection(self, o.clone(), H, D, None)?,
            },
            history_gain: history_gain.clone(),
            gain: gain.clone(),
            policy: projection(self, policy.clone(), D, WIDTH, None)?,
            spatial: block(self, spatial, None)?,
            time: block(self, time, None)?,
            prepare: block(self, prepare, Some(0))?,
            route: block(self, route, Some(1))?,
            use_block: block(self, use_block, Some(2))?,
            finish: block(self, finish, None)?,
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
        let rows = roots.strict_mul(64);
        let values = self.upload(features)?;
        let padded = self.pad(&values, rows)?;
        let projected = self.project(&padded, &model.feature, rows)?;
        let n = rows.strict_mul(D);
        let board = self.empty::<u16>(n)?;
        let bad = self.bad(n / UNITS)?;
        position::launch(
            &self.client,
            grid(n / UNITS)?,
            CubeDim::new_1d(threads(UNITS)),
            arg(&projected),
            input::<f32>(&model.squares, 64 * D)?,
            arg(&board),
            arg(&bad),
        );
        let n = roots.strict_mul(H);
        let time = self.empty::<u16>(n)?;
        let bad = self.bad(n / UNITS)?;
        history::launch(
            &self.client,
            grid(n / UNITS)?,
            CubeDim::new_1d(threads(UNITS)),
            input::<f32>(&model.events, EVENTS * H)?,
            input::<u32>(events, roots.strict_mul(4))?,
            input::<u32>(bounds, roots.strict_mul(2))?,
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
        let (grid, units, bad) = self.owners(EVENTS * H)?;
        self.write(&grad.events);
        event_feedback::launch(
            &self.client,
            grid,
            units,
            arg(events),
            arg(bounds),
            input::<f32>(dt, (bounds.shape()[0] / 2).strict_mul(H))?,
            arg(&grad.events),
            arg(&bad),
        );
        // Fixed features have no dX. Only the BF16 G and the saved padded
        // rows enter this wide product; its checked result includes padding.
        let g = self.cast(dx)?;
        let dw = self.empty::<f32>(64 * D)?;
        self.wide(&model.feature, &g, padded, &dw, false, true)?;
        let (grid, units, bad) = self.owners(64 * D)?;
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
        let model = layout();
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
        let mut ranges = groups.to_vec();
        ranges.sort_unstable();
        let mut end = 0u32;
        for [start, len] in ranges {
            assert_eq!(start, end);
            let align = if usize::try_from(start).unwrap() < model.adam.strict_add(POLICY) {
                256
            } else {
                128
            };
            assert!(start.is_multiple_of(align), "{start}");
            end = start.strict_add(len);
        }
        assert_eq!(usize::try_from(end).unwrap(), model.values);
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
        let mut vectors = vec![0.0; EVENTS * H];
        for (row, value) in [
            (0usize, -1.0),
            (1, 1.0),
            (2, 2.0),
            (52, 4.0),
            (123, 8.0),
            (135, 16.0),
        ] {
            vectors[row.strict_mul(H).strict_add(127)] = value;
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
            assert_eq!(used, expected_rows, "{start} {fields:?}");
            let x = event(&vectors, start, 127, color, from, to, suffix);
            assert_eq!(x.to_bits(), expected.to_bits(), "{start} {fields:?}");
        }
    }
}
