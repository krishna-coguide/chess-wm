use super::V2Config;
use super::loss::{HIDDEN, READOUT};
use crate::attention::CHANNELS;
use crate::expansion::{UNITS, philox};
use crate::pilot::dispatch::{Dispatch, Projection};
use crate::pilot::model::{Size, uniform};
use crate::policy;
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use game::v2::PolicyMode;
use std::fs::File;
use std::io::{self, BufRead, BufReader, ErrorKind, Write};
use std::ops::Range;
use std::path::Path;

// Displacements between two squares, per head (attention.rs).
const OFFSETS: usize = 225;
// Dynamic bias (v2/gab.rs): D -> 32 per square, a board's 2048 -> 256, then
// 256 per head, and one 256 -> 64 x 64 for every block.
const COMPRESSED: usize = 32;
const LATENT: usize = 256;

#[derive(Clone, Copy)]
enum Init {
    Zero,
    One,
    // A lookup vector has no fan-in.
    Table,
    // Uniform by fan-in over the first inputs; the others are never set.
    Matrix(usize),
}

// Where a group lies in the slab: Muon's matrices, then AdamW's. Matrices
// come first so that one BF16 cast covers every product's weight.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Place {
    Hidden,
    Matrix,
    Vector,
}

// A matrix from i to o is stored [o][i]. A vector has o = 1.
struct Group {
    place: Place,
    i: usize,
    o: usize,
    init: Init,
}

// Logical group order; `v2_views` reads it back. The policy matrix is the first
// AdamW group, which takes its own rate.
fn groups(config: &V2Config) -> Vec<Group> {
    let d = config.width;
    let group = |place, i, o, init| Group { place, i, o, init };
    let hidden = |i, o| group(Place::Hidden, i, o, Init::Matrix(i));
    let matrix = |i, o, fan| group(Place::Matrix, i, o, Init::Matrix(fan));
    let vector = |n, init| group(Place::Vector, n, 1, init);
    let mut groups = vec![
        matrix(d, policy::WIDTH, d),
        matrix(game::v2::PADDED_CHANNELS, d, game::v2::CHANNELS),
        matrix(d, HIDDEN, d),
        vector(game::v2::SQUARES.strict_mul(d), Init::Table),
        vector(d, Init::One),
        vector(READOUT, Init::Zero),
    ];
    for _ in 0..config.blocks {
        groups.extend([
            hidden(d, d),
            hidden(d, d),
            hidden(d, d),
            hidden(d, d),
            hidden(d, config.mlp),
            hidden(config.mlp, d),
            vector(d, Init::One),
            vector(d, Init::One),
            vector(config.heads.strict_mul(OFFSETS), Init::Zero),
        ]);
        if config.use_gab {
            let board = game::v2::SQUARES.strict_mul(COMPRESSED);
            groups.extend([
                matrix(d, COMPRESSED, d),
                matrix(board, LATENT, board),
                matrix(LATENT, config.heads.strict_mul(LATENT), LATENT),
            ]);
        }
    }
    if config.use_gab {
        // Zero, so a fresh net equals the one without the dynamic bias.
        let scores = game::v2::SQUARES.strict_mul(game::v2::SQUARES);
        groups.push(group(Place::Matrix, LATENT, scores, Init::Zero));
    }
    return groups;
}

/// `count` matrices from i to o, back to back from element `start`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ShapeGroup {
    pub(crate) i: usize,
    pub(crate) o: usize,
    pub(crate) count: usize,
    pub(crate) start: usize,
}

/// Where each weight lies in a flat FP32 slab; master, gradient and first
/// moment share it. Every group starts at a multiple of 128 elements, CUDA's 512
/// bytes in FP32. Matrices are whole multiples of 4,096 elements, so their
/// BF16 views align too. The padding is part of `values` and stays zero.
pub(crate) struct V2Layout {
    pub(super) config: V2Config,
    hidden: Vec<ShapeGroup>,
    // Logical order.
    starts: Vec<usize>,
    // Ends of Muon's matrices and of all matrices.
    adam: usize,
    matrices: usize,
    pub(crate) values: usize,
}

impl V2Layout {
    pub(crate) fn new(config: &V2Config) -> io::Result<Self> {
        if config.blocks == 0
            || config.heads == 0
            || config.width != config.heads.strict_mul(CHANNELS)
            || !config.width.is_multiple_of(UNITS)
            || config.mlp == 0
            || !config.mlp.is_multiple_of(UNITS)
        {
            return Err(ErrorKind::InvalidInput.into());
        }
        let groups = groups(config);
        let shape = |k: usize| (groups[k].place, groups[k].i, groups[k].o);
        // Equal hidden shapes lie together; the rest keeps its logical order.
        let mut order = (0..groups.len()).collect::<Vec<_>>();
        order.sort_by_key(|&k| {
            let (place, i, o) = shape(k);
            (place, (place == Place::Hidden).then_some((i, o)))
        });
        let mut layout = Self {
            config: *config,
            hidden: Vec::new(),
            starts: vec![0; groups.len()],
            adam: 0,
            matrices: 0,
            values: 0,
        };
        for same in order.chunk_by(|&a, &b| shape(a) == shape(b)) {
            let (place, i, o) = shape(same[0]);
            if place == Place::Hidden {
                layout.hidden.push(ShapeGroup {
                    i,
                    o,
                    count: same.len(),
                    start: layout.values,
                });
            }
            for &k in same {
                layout.starts[k] = layout.values;
                let end = layout.values.strict_add(i.strict_mul(o));
                layout.values = end.next_multiple_of(UNITS);
            }
            match place {
                Place::Hidden => layout.adam = layout.values,
                Place::Matrix => layout.matrices = layout.values,
                Place::Vector => {}
            }
        }
        return Ok(layout);
    }

    /// Muon's matrices by exact shape, contiguous from element 0.
    pub(crate) fn hidden_groups(&self) -> &[ShapeGroup] {
        return &self.hidden;
    }

    /// AdamW's elements: the rest of the slab, the policy matrix first.
    pub(crate) fn tail_range(&self) -> Range<usize> {
        return self.adam..self.values;
    }

    // The same words on every host: element e of group g is word e % 4 of
    // Philox block e / 4 of stream g.
    fn initial(&self, seed: u32) -> Vec<f32> {
        let mut values = vec![0.0; self.values];
        for ((stream, group), &start) in (0u64..).zip(groups(&self.config)).zip(&self.starts) {
            let end = start.strict_add(group.i.strict_mul(group.o));
            let slots = &mut values[start..end];
            let fan = match group.init {
                Init::Zero => continue,
                Init::One => {
                    slots.fill(1.0);
                    continue;
                }
                Init::Table => 0,
                Init::Matrix(fan) => fan,
            };
            let radix = u16::try_from(fan).expect("a fan-in fits in u16");
            for (block, slots) in (0u64..).zip(slots.chunks_mut(4)) {
                let mut words = [block, stream, 0, 0];
                philox(&mut words, u64::from(seed), 0);
                for (slot, word) in slots.iter_mut().zip(words) {
                    let word = u32::try_from(word).expect("Philox words fit in u32");
                    *slot = uniform(word, f32::from(radix));
                }
            }
            if fan > 0 && fan < group.i {
                for row in values[start..end].chunks_mut(group.i) {
                    row[fan..].fill(0.0);
                }
            }
        }
        return values;
    }
}

/// One block's weights or gradients. `gab` is compress, reduce, expand.
pub(crate) struct V2Block<P> {
    pub(crate) q: P,
    pub(crate) k: P,
    pub(crate) v: P,
    pub(crate) o: P,
    pub(crate) up: P,
    pub(crate) down: P,
    pub(crate) read_gain: TensorHandle,
    pub(crate) feed_gain: TensorHandle,
    pub(crate) shift: TensorHandle,
    pub(crate) gab: Option<[TensorHandle; 3]>,
}

/// Views of one slab. The working model's matrices are BF16, a gradient's
/// FP32; vectors are always FP32.
pub(crate) struct V2Model<P> {
    pub(crate) config: V2Config,
    pub(crate) policy: P,
    pub(crate) input: P,
    pub(crate) value: P,
    pub(crate) squares: TensorHandle,
    pub(crate) gain: TensorHandle,
    pub(crate) readout: TensorHandle,
    pub(crate) blocks: Vec<V2Block<P>>,
    pub(crate) gab: Option<TensorHandle>,
}

impl Dispatch {
    /// The BF16 working copy of a master slab.
    pub(crate) fn read_v2(
        &mut self,
        layout: &V2Layout,
        master: &TensorHandle,
    ) -> io::Result<V2Model<Projection>> {
        let matrices = self.view::<f32>(master, 0, layout.matrices)?;
        let bits = self.cast(&matrices)?;
        let model = self.v2_views(layout, master, Some(&bits), |d, weight, i, o| {
            d.projection(weight, i, o, None)
        })?;
        self.sync_writes()?;
        return Ok(model);
    }

    pub(super) fn v2_gradients(
        &mut self,
        layout: &V2Layout,
        slab: &TensorHandle,
    ) -> io::Result<V2Model<TensorHandle>> {
        return self.v2_views(layout, slab, None, |_, view, _, _| Ok(view));
    }

    fn v2_views<P>(
        &mut self,
        layout: &V2Layout,
        slab: &TensorHandle,
        bits: Option<&TensorHandle>,
        projection: impl Fn(&mut Self, TensorHandle, usize, usize) -> io::Result<P>,
    ) -> io::Result<V2Model<P>> {
        let config = &layout.config;
        let views = groups(config)
            .into_iter()
            .zip(&layout.starts)
            .map(|(group, &start)| {
                let n = group.i.strict_mul(group.o);
                let view = match bits.filter(|_| group.place != Place::Vector) {
                    Some(bits) => self.view::<u16>(bits, start, n)?,
                    None => self.view::<f32>(slab, start, n)?,
                };
                Ok((view, group.i, group.o))
            })
            .collect::<io::Result<Vec<_>>>()?;
        let [policy, input, value, squares, gain, readout, rest @ ..] = views.as_slice() else {
            return Err(ErrorKind::InvalidData.into());
        };
        let mut matrix =
            |(view, i, o): &(TensorHandle, usize, usize)| projection(self, view.clone(), *i, *o);
        let vector = |(view, ..): &(TensorHandle, usize, usize)| view.clone();
        let (blocks, shared) = rest.split_at(rest.len().strict_sub(usize::from(config.use_gab)));
        let blocks = blocks
            .chunks(blocks.len() / config.blocks)
            .map(|block| {
                let [q, k, v, o, up, down, read, feed, shift, gab @ ..] = block else {
                    return Err(ErrorKind::InvalidData.into());
                };
                let gab = match gab {
                    [compress, reduce, expand] => Some([compress, reduce, expand].map(vector)),
                    _ => None,
                };
                Ok(V2Block {
                    q: matrix(q)?,
                    k: matrix(k)?,
                    v: matrix(v)?,
                    o: matrix(o)?,
                    up: matrix(up)?,
                    down: matrix(down)?,
                    read_gain: vector(read),
                    feed_gain: vector(feed),
                    shift: vector(shift),
                    gab,
                })
            })
            .collect::<io::Result<Vec<_>>>()?;
        return Ok(V2Model {
            config: *config,
            policy: matrix(policy)?,
            input: matrix(input)?,
            value: matrix(value)?,
            squares: vector(squares),
            gain: vector(gain),
            readout: vector(readout),
            blocks,
            gab: shared.first().map(vector),
        });
    }
}

const MAGIC: &[u8] = b"CALYPSOV2";
const VERSION: u32 = 6;
const MODES: [PolicyMode; 3] = [
    PolicyMode::Visits,
    PolicyMode::VisitsMinusOne,
    PolicyMode::PlayedOneHot,
];

fn code(mode: PolicyMode) -> u32 {
    return match mode {
        PolicyMode::Visits => 0,
        PolicyMode::VisitsMinusOne => 1,
        PolicyMode::PlayedOneHot => 2,
    };
}

/// Everything a run resumes from, whatever its number of GPUs. `first` is
/// Muon's momentum and AdamW's first moment over the whole slab, `second`
/// AdamW's second moment over `tail_range`.
#[derive(Clone)]
pub(crate) struct V2Checkpoint {
    pub(crate) config: V2Config,
    pub(crate) step: u32,
    pub(crate) boards: u64,
    pub(crate) master: Vec<f32>,
    pub(crate) first: Vec<f32>,
    pub(crate) second: Vec<f32>,
}

// FNV-1a 64, as game-records hashes its sets.
fn fnv(hash: u64, bytes: &[u8]) -> u64 {
    return bytes.iter().fold(hash, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
    });
}

const BASIS: u64 = 0xcbf2_9ce4_8422_2325;

impl V2Checkpoint {
    /// A fresh model before its first update.
    pub(crate) fn initial(config: &V2Config, seed: u32) -> io::Result<Self> {
        let layout = V2Layout::new(config)?;
        return Ok(Self {
            config: *config,
            step: 0,
            boards: 0,
            master: layout.initial(seed),
            first: vec![0.0; layout.values],
            second: vec![0.0; layout.tail_range().len()],
        });
    }

    /// Magic, version, config, step and boards, the three FP32 slabs, then
    /// FNV-1a 64 of all of it; little-endian.
    pub(crate) fn write(&self, output: &mut impl Write) -> io::Result<()> {
        let layout = V2Layout::new(&self.config)?;
        let slabs = [&self.master, &self.first, &self.second];
        if slabs.map(Vec::len) != [layout.values, layout.values, layout.tail_range().len()]
            || slabs.into_iter().flatten().any(|x| !x.is_finite())
        {
            return Err(ErrorKind::InvalidData.into());
        }
        let config = &self.config;
        let mut hash = BASIS;
        let mut put = |bytes: &[u8]| {
            hash = fnv(hash, bytes);
            output.write_all(bytes)
        };
        put(MAGIC)?;
        put(&VERSION.to_le_bytes())?;
        for n in [config.width, config.blocks, config.mlp, config.heads] {
            put(&u32::try_from(n).map_err(io::Error::other)?.to_le_bytes())?;
        }
        put(&code(config.policy_mode).to_le_bytes())?;
        put(&u32::from(config.use_gab).to_le_bytes())?;
        put(&config.value_weight.to_le_bytes())?;
        put(&self.step.to_le_bytes())?;
        put(&self.boards.to_le_bytes())?;
        slabs
            .into_iter()
            .flatten()
            .try_for_each(|x| put(&x.to_le_bytes()))?;
        return output.write_all(&hash.to_le_bytes());
    }

    pub(crate) fn read(input: &mut impl BufRead) -> io::Result<Self> {
        let mut hash = BASIS;
        let mut take = |bytes: &mut [u8]| {
            input.read_exact(bytes)?;
            hash = fnv(hash, bytes);
            Ok::<_, io::Error>(())
        };
        let mut magic = [0; MAGIC.len()];
        take(&mut magic)?;
        let mut words = [[0; 4]; 9];
        for word in &mut words {
            take(word)?;
        }
        let [version, width, blocks, mlp, heads, mode, gab, weight, step] =
            words.map(u32::from_le_bytes);
        if magic != MAGIC || version != VERSION || gab > 1 {
            return Err(ErrorKind::InvalidData.into());
        }
        let size = |n: u32| usize::try_from(n).map_err(io::Error::other);
        let config = V2Config {
            width: size(width)?,
            blocks: size(blocks)?,
            mlp: size(mlp)?,
            heads: size(heads)?,
            use_gab: gab == 1,
            value_weight: f32::from_bits(weight),
            policy_mode: MODES
                .into_iter()
                .find(|&m| code(m) == mode)
                .ok_or(ErrorKind::InvalidData)?,
        };
        let mut boards = [0; 8];
        take(&mut boards)?;
        let layout = V2Layout::new(&config)?;
        let mut slab = |n: usize| {
            (0..n)
                .map(|_| {
                    let mut word = [0; 4];
                    take(&mut word)?;
                    Ok(f32::from_le_bytes(word))
                })
                .collect::<io::Result<Vec<_>>>()
        };
        let saved = Self {
            config,
            step,
            boards: u64::from_le_bytes(boards),
            master: slab(layout.values)?,
            first: slab(layout.values)?,
            second: slab(layout.tail_range().len())?,
        };
        let mut sum = [0; 8];
        input.read_exact(&mut sum)?;
        if u64::from_le_bytes(sum) != hash || !input.fill_buf()?.is_empty() {
            return Err(ErrorKind::InvalidData.into());
        }
        return Ok(saved);
    }
}

/// The BF16 net of a save, on one GPU.
pub(crate) fn read_net(
    client: &Client,
    state: &Path,
) -> io::Result<(Dispatch, V2Model<Projection>)> {
    let saved = V2Checkpoint::read(&mut BufReader::new(File::open(state)?))?;
    let layout = V2Layout::new(&saved.config)?;
    let mut d = Dispatch::new(client, Size::Xl)?;
    let master = d.upload(saved.master)?;
    let model = d.read_v2(&layout, &master)?;
    return Ok((d, model));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lays_out_weights() {
        let small = V2Config {
            width: 128,
            blocks: 2,
            mlp: 128,
            heads: 2,
            ..V2Config::main_1024()
        };
        let gab = V2Config {
            use_gab: true,
            ..V2Config::pilot_512()
        };
        for (config, hidden) in [
            (V2Config::main_1024(), &[60, 15, 15][..]),
            (V2Config::fallback_768(), &[60, 15, 15]),
            (gab, &[32, 8, 8]),
            // Up and down join the square shape.
            (small, &[12]),
        ] {
            let layout = V2Layout::new(&config).unwrap();
            let counts = layout.hidden_groups().iter().map(|g| g.count);
            assert_eq!(counts.collect::<Vec<_>>(), hidden, "{config:?}");
            let mut end = 0;
            for g in layout.hidden_groups() {
                assert_eq!(g.start, end, "{config:?} {g:?}");
                end = end.strict_add(g.count.strict_mul(g.i).strict_mul(g.o));
            }
            assert_eq!(layout.tail_range(), end..layout.values, "{config:?}");
            // The policy matrix opens the tail.
            assert_eq!(layout.starts[0], end, "{config:?}");
            let mut spans = groups(&config)
                .iter()
                .zip(&layout.starts)
                .map(|(g, &start)| (start, start.strict_add(g.i.strict_mul(g.o)), g.place))
                .collect::<Vec<_>>();
            spans.sort_unstable();
            let mut end = 0usize;
            for (start, next, place) in spans {
                assert_eq!(start, end.next_multiple_of(128), "{config:?} {start}");
                let matrix = place != Place::Vector;
                assert_eq!(start < layout.matrices, matrix, "{config:?} {start}");
                // CUDA aligns views to 512 bytes; matrices are viewed in BF16.
                let elements = if matrix { 256 } else { 128 };
                assert!(start.is_multiple_of(elements), "{config:?} {start}");
                end = next;
            }
            assert_eq!(end.next_multiple_of(128), layout.values, "{config:?}");
        }
        let odd = V2Config {
            mlp: 1500,
            ..V2Config::main_1024()
        };
        assert!(V2Layout::new(&odd).is_err());
    }

    #[test]
    fn starts_from_the_seed() {
        let config = V2Config {
            width: 128,
            blocks: 1,
            mlp: 256,
            heads: 2,
            ..V2Config::main_1024()
        };
        let layout = V2Layout::new(&config).unwrap();
        let values = layout.initial(0);
        // Policy, input, value, squares, final gain and readout, then Q.
        let group = |k: usize, n: usize| &values[layout.starts[k]..layout.starts[k] + n];
        for row in group(1, 64 * 128).chunks(64) {
            assert!(row[..22].iter().all(|x| x.abs() > 0.0 && x.abs() < 0.37));
            assert!(row[22..].iter().all(|x| x.to_bits() == 0));
        }
        assert!(group(3, 64 * 128).iter().all(|x| x.abs() < 0.02));
        assert!(
            group(4, 128)
                .iter()
                .all(|x| x.to_bits() == 1.0f32.to_bits())
        );
        assert!(group(5, READOUT).iter().all(|x| x.to_bits() == 0));
        // Uniform on ±sqrt(3 / 128): variance 1 / 128, five sigma of its mean.
        let q = group(6, 128 * 128);
        let variance = q.iter().map(|x| x * x).sum::<f32>() / 128.0;
        assert!((variance - 1.0).abs() < 0.04, "{variance}");
        assert_ne!(q, group(7, 128 * 128));
        assert_ne!(q, &layout.initial(1)[layout.starts[6]..][..128 * 128]);
    }

    #[test]
    fn checkpoint_round_trip() {
        let config = V2Config {
            width: 128,
            blocks: 1,
            mlp: 128,
            heads: 2,
            use_gab: true,
            value_weight: 0.25,
            policy_mode: PolicyMode::VisitsMinusOne,
        };
        let mut saved = V2Checkpoint::initial(&config, 3).unwrap();
        (saved.step, saved.boards) = (17, 1 << 40);
        saved.first[5] = -0.5;
        saved.second[9] = 0.25;
        let mut bytes = Vec::new();
        saved.write(&mut bytes).unwrap();
        let read = V2Checkpoint::read(&mut bytes.as_slice()).unwrap();
        assert_eq!((read.config, read.step, read.boards), (config, 17, 1 << 40));
        assert_eq!(
            (read.master, read.first, read.second),
            (
                saved.master.clone(),
                saved.first.clone(),
                saved.second.clone()
            )
        );

        let last = bytes.len().strict_sub(1);
        for at in [0, 9, 60, 4096, last] {
            let mut changed = bytes.clone();
            changed[at] ^= 1;
            assert!(V2Checkpoint::read(&mut changed.as_slice()).is_err(), "{at}");
        }
        assert!(V2Checkpoint::read(&mut &bytes[..last]).is_err());
        bytes.push(0);
        assert!(V2Checkpoint::read(&mut bytes.as_slice()).is_err());
        saved.master[0] = f32::NAN;
        assert!(saved.write(&mut Vec::new()).is_err());
    }
}
