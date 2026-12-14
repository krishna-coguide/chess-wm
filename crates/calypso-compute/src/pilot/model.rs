use super::dispatch::{D, Dispatch, H, Projection, arg, grid, input, threads};
use crate::expansion::{UNITS, philox};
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

pub(crate) struct Read {
    pub(crate) gain: TensorHandle,
    pub(crate) q: Projection,
    pub(crate) k: Projection,
    pub(crate) v: Projection,
    pub(crate) o: Projection,
}

pub(crate) struct Block {
    pub(crate) read: Read,
    pub(crate) gain: TensorHandle,
    pub(crate) up: Projection,
    pub(crate) down: Projection,
}

pub(crate) struct Model {
    pub(crate) feature: Projection,
    pub(crate) squares: TensorHandle,
    pub(crate) shift: TensorHandle,
    pub(crate) events: TensorHandle,
    pub(crate) tags: TensorHandle,
    pub(crate) cross: Read,
    pub(crate) history_gain: TensorHandle,
    pub(crate) gain: TensorHandle,
    pub(crate) policy: Projection,
    pub(crate) spatial: Block,
    pub(crate) time: Block,
    pub(crate) prepare: Block,
    pub(crate) route: Block,
    pub(crate) use_block: Block,
    pub(crate) finish: Block,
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
    ) -> io::Result<Model> {
        let prefix = layout.adam.strict_add(POLICY);
        let matrices = self.view::<f32>(master, 0, prefix)?;
        let bits = self.cast(&matrices)?;
        let (groups, _) = layout.offsets.as_chunks::<2>();
        let views = groups
            .iter()
            .map(|&pair| {
                let [start, n] =
                    pair.map(|x| usize::try_from(x).expect("Pilot indices fit in usize"));
                if start < prefix {
                    self.view::<u16>(&bits, start, n)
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
        let block = |d: &mut Self, weights: &[TensorHandle; 8], native| -> io::Result<Block> {
            let [gain, ff, q, k, v, o, up, down] = weights;
            let c = gain.shape()[0];
            let expanded = c.strict_mul(2);
            Ok(Block {
                read: Read {
                    gain: gain.clone(),
                    q: d.projection(q.clone(), c, c, native)?,
                    k: d.projection(k.clone(), c, c, native)?,
                    v: d.projection(v.clone(), c, c, native)?,
                    o: d.projection(o.clone(), c, c, native)?,
                },
                gain: ff.clone(),
                up: d.projection(up.clone(), c, expanded, native)?,
                down: d.projection(down.clone(), expanded, c, native)?,
            })
        };
        let padded = self.pad(features, D)?;
        let model = Model {
            feature: self.projection(padded, 64, D, false)?,
            squares: squares.clone(),
            shift: shift.clone(),
            events: events.clone(),
            tags: tags.clone(),
            cross: Read {
                gain: query.clone(),
                q: self.projection(q.clone(), D, H, false)?,
                k: self.projection(k.clone(), H, H, false)?,
                v: self.projection(v.clone(), H, H, false)?,
                o: self.projection(o.clone(), H, D, false)?,
            },
            history_gain: history_gain.clone(),
            gain: gain.clone(),
            policy: self.projection(policy.clone(), D, WIDTH, false)?,
            spatial: block(self, spatial, false)?,
            time: block(self, time, false)?,
            prepare: block(self, prepare, true)?,
            route: block(self, route, true)?,
            use_block: block(self, use_block, true)?,
            finish: block(self, finish, false)?,
        };
        self.sync_writes()?;
        return Ok(model);
    }

    pub(crate) fn read_inputs(
        &mut self,
        model: &Model,
        features: Vec<f32>,
        events: &TensorHandle,
        bounds: &TensorHandle,
        roots: usize,
    ) -> io::Result<(TensorHandle, TensorHandle)> {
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
        return Ok((board, time));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
        for (start, fields, expected) in [
            (true, [0; 4], -1.0f32),
            (false, [1, 52, 36, 0], 2.0),
            (false, [0, 49, 56, 4], 29.0),
        ] {
            let [color, from, to, suffix] = fields;
            let x = event(&vectors, start, 127, color, from, to, suffix);
            assert_eq!(x.to_bits(), expected.to_bits(), "{start} {fields:?}");
        }
    }
}
