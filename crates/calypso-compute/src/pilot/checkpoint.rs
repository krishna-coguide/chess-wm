use super::model::{RECALL, Size, layout};
use super::{BATCH_GAMES, SAMPLE_GAMES, SEED, drawable};
use std::fs::File;
use std::io::{self, BufRead, BufReader, BufWriter, ErrorKind, Read, Write};
use std::path::Path;

pub(crate) const FILE: &str = "checkpoint";
const VERSION: u32 = 1;
const STEPS_PER_PASS: std::ops::RangeInclusive<usize> =
    SAMPLE_GAMES.div_ceil(BATCH_GAMES)..=SAMPLE_GAMES;
// Six little-endian words (24 bytes), then 24,711,216 bytes in model order:
// FP32 masters, one momentum per weight and the AdamW second moments.
fn values(size: Size) -> usize {
    let model = layout(size);
    return model.values.strict_mul(3).strict_sub(model.adam);
}

pub(crate) struct Checkpoint {
    pub(crate) pass: u32,
    pub(crate) step: u32,
    pub(crate) roots: u32,
    pub(crate) mean: f32,
    pub(crate) values: Vec<f32>,
}

// The same games in the same order give the same step count on every pass.
fn validate(saved: &Checkpoint) -> io::Result<()> {
    if !matches!(saved.pass, 2 | 4)
        || !saved.step.is_multiple_of(saved.pass)
        || !STEPS_PER_PASS
            .contains(&usize::try_from(saved.step / saved.pass).expect("u32 step fits in usize"))
        || saved.roots == 0
        || !saved.mean.is_finite()
        || saved.mean < 0.0
    {
        return Err(ErrorKind::InvalidData.into());
    }
    return Ok(());
}

fn write_checkpoint(output: &mut impl Write, saved: &Checkpoint) -> io::Result<()> {
    if saved.values.len() != values(Size::Pilot) {
        return Err(ErrorKind::InvalidData.into());
    }
    validate(saved)?;
    let header = [
        VERSION,
        saved.pass,
        saved.step,
        SEED,
        saved.roots,
        saved.mean.to_bits(),
    ];
    for word in header {
        output.write_all(&word.to_le_bytes())?;
    }
    return write_values(output, &saved.values);
}

pub(super) fn write_values(output: &mut impl Write, values: &[f32]) -> io::Result<()> {
    if values.iter().any(|x| !x.is_finite()) {
        return Err(ErrorKind::InvalidData.into());
    }
    return values
        .iter()
        .try_for_each(|x| output.write_all(&x.to_le_bytes()));
}

pub(super) fn read_payload(input: &mut impl BufRead, n: usize) -> io::Result<Vec<f32>> {
    let values = (0..n)
        .map(|_| {
            let mut word = [0; 4];
            input.read_exact(&mut word)?;
            Ok(f32::from_le_bytes(word))
        })
        .collect::<io::Result<Vec<_>>>()?;
    if values.iter().any(|x| !x.is_finite()) || input.take(1).read_until(0, &mut Vec::new())? != 0 {
        return Err(ErrorKind::InvalidData.into());
    }
    return Ok(values);
}

pub(crate) fn read_checkpoint(input: &mut impl BufRead) -> io::Result<Checkpoint> {
    let mut header = [[0; 4]; 6];
    for word in &mut header {
        input.read_exact(word)?;
    }
    let [version, pass, step, seed, roots, mean] = header.map(u32::from_le_bytes);
    if version != VERSION || seed != SEED {
        return Err(ErrorKind::InvalidData.into());
    }
    let values = read_payload(input, values(Size::Pilot))?;
    let saved = Checkpoint {
        pass,
        step,
        roots,
        mean: f32::from_bits(mean),
        values,
    };
    validate(&saved)?;
    return Ok(saved);
}

pub(crate) fn write_save(saved: &Checkpoint) -> io::Result<()> {
    let mut output = BufWriter::new(File::create_new(FILE)?);
    write_checkpoint(&mut output, saved)?;
    output.flush()?;
    return output.get_ref().sync_all();
}

const XL_VERSION: u32 = 5;

// The recall gain and visit vectors: their physical start and total length.
fn recall() -> io::Result<(usize, usize)> {
    let model = layout(Size::Xl);
    let (groups, _) = model.offsets.as_chunks::<2>();
    let [.., [start, gain], [_, visits]] = groups else {
        return Err(ErrorKind::InvalidInput.into());
    };
    let size = |x: u32| usize::try_from(x).expect("model offsets fit in usize");
    return Ok((size(*start), size(*gain).strict_add(size(*visits))));
}

// Weights of an XL state; versions before 5 lack the recall groups.
fn xl_size(version: u32) -> io::Result<u32> {
    let mut n = layout(Size::Xl).values;
    if version < XL_VERSION {
        n = n.strict_sub(recall()?.1);
    }
    return Ok(u32::try_from(n).expect("XL length fits"));
}

// Version 5 stores the recall gain and visit vectors in each of the three
// slabs right before the displacement table that ends it (model.rs::layout).
// Older states get them at their start values with zero moments, so their
// forward is unchanged bit for bit.
fn upgrade(old: &[f32]) -> io::Result<Vec<f32>> {
    let model = layout(Size::Xl);
    let (start, added) = recall()?;
    let table = model.values.strict_sub(start).strict_sub(added);
    let n = model.values.strict_sub(added);
    let (d, ..) = Size::Xl.shape();
    let mut values = Vec::new();
    values.try_reserve(old.len().strict_add(added.strict_mul(3)))?;
    let mut at = 0usize;
    for (len, [gain, vector]) in [
        (n, RECALL),
        (n, [0.0; 2]),
        (n.strict_sub(model.adam), [0.0; 2]),
    ] {
        let end = at.strict_add(len);
        let split = end.strict_sub(table);
        values.extend(&old[at..split]);
        values.extend(vec![gain; d]);
        values.extend(vec![vector; added.strict_sub(d)]);
        values.extend(&old[split..end]);
        at = end;
    }
    return Ok(values);
}

// The three FP32 slabs of an XL state after a header of `version`.
pub(super) fn read_slabs(input: &mut impl BufRead, version: u32) -> io::Result<Vec<f32>> {
    if version == XL_VERSION {
        return read_payload(input, values(Size::Xl));
    }
    let old = values(Size::Xl).strict_sub(recall()?.1.strict_mul(3));
    return upgrade(&read_payload(input, old)?);
}

// Version 5, as 4 with XL's recall groups (upgrade). Version 4: XL header
// with the depth weights, the pool weights, one cursor
// per started pool and the exact list prefix, then the same three FP32
// slabs as Pilot. Versions 2 and 3 have one cursor and no pool weights;
// version 2 has no depth weights and loads as its fixed mix, one visit on
// a third of updates, else four. A cursor points past committed games of a
// listed file, not read-ahead.
#[derive(Default)]
pub(super) struct Progress {
    pub pools: Vec<(u64, u32)>,
    pub cursors: Vec<Cursor>,
    pub trained: u64,
    pub moves: u64,
    pub skips: u64,
    pub skipped: u64,
    pub skipped_moves: u64,
    pub vetoes: [u64; 3],
    pub streak: u64,
    pub saved: u64,
    pub list: String,
}

#[derive(Clone, Copy)]
pub(super) struct Cursor {
    pub file: usize,
    pub line: u64,
    pub plies: u64,
}

impl Progress {
    pub(super) fn write_header(
        &self,
        out: &mut impl Write,
        roots: u32,
        moves: u32,
        multiplier: f64,
        step: u32,
        depths: &[u32],
    ) -> io::Result<()> {
        let k = u32::try_from(depths.len()).expect("depth count fits in u32");
        for x in [
            XL_VERSION,
            xl_size(XL_VERSION)?,
            SEED,
            roots,
            moves,
            step,
            k,
        ]
        .iter()
        .chain(depths)
        {
            out.write_all(&x.to_le_bytes())?;
        }
        let count = |n: usize| u64::try_from(n).expect("count fits in u64");
        let pools = self
            .pools
            .iter()
            .flat_map(|&(stage, weight)| [stage, u64::from(weight)]);
        let cursors = self
            .cursors
            .iter()
            .flat_map(|c| [count(c.file), c.line, c.plies]);
        let [a, b, c] = self.vetoes;
        for x in [multiplier.to_bits(), count(self.pools.len())]
            .into_iter()
            .chain(pools)
            .chain([count(self.cursors.len())])
            .chain(cursors)
            .chain([self.trained, self.moves, self.skips, self.skipped])
            .chain([self.skipped_moves, a, b, c])
            .chain([self.streak, self.saved, count(self.list.len())])
        {
            out.write_all(&x.to_le_bytes())?;
        }
        return out.write_all(self.list.as_bytes());
    }
}

// Returns the version, the pass and update limits, the optimizer step, the
// multiplier and the depth weights. Every count and the list length are
// bounded before allocation.
pub(super) fn read_header(
    input: &mut impl BufRead,
    room: usize,
) -> io::Result<(Progress, [u32; 4], f64, Vec<u32>)> {
    let mut header = [[0; 4]; 6];
    for word in &mut header {
        input.read_exact(word)?;
    }
    let [version, size, seed, roots, limit, step] = header.map(u32::from_le_bytes);
    if !(2..=XL_VERSION).contains(&version) || [size, seed] != [xl_size(version)?, SEED] {
        return Err(ErrorKind::InvalidData.into());
    }
    let mut read = || -> io::Result<u32> {
        let mut word = [0; 4];
        input.read_exact(&mut word)?;
        Ok(u32::from_le_bytes(word))
    };
    let depths = if version == 2 {
        vec![1, 0, 0, 2]
    } else {
        let k = usize::try_from(read()?).map_err(io::Error::other)?;
        if k > Size::Xl.shape().4 {
            return Err(ErrorKind::InvalidData.into());
        }
        (0..k).map(|_| read()).collect::<io::Result<Vec<_>>>()?
    };
    let mut word = || -> io::Result<u64> {
        let mut bytes = [0; 8];
        input.read_exact(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    };
    let rate = f64::from_bits(word()?);
    let bounded = |n: u64| {
        usize::try_from(n)
            .ok()
            .filter(|&n| n <= room)
            .ok_or(ErrorKind::InvalidData)
    };
    let (mut pools, mut cursors) = (Vec::new(), 1);
    if version >= 4 {
        for _ in 0..bounded(word()?)? {
            let (stage, weight) = (word()?, word()?);
            pools.push((stage, u32::try_from(weight).map_err(io::Error::other)?));
        }
        cursors = bounded(word()?)?;
    }
    let cursors = (0..cursors)
        .map(|_| {
            Ok(Cursor {
                file: usize::try_from(word()?).map_err(io::Error::other)?,
                line: word()?,
                plies: word()?,
            })
        })
        .collect::<io::Result<Vec<_>>>()?;
    let mut progress = Progress {
        pools,
        cursors,
        trained: word()?,
        moves: word()?,
        skips: word()?,
        skipped: word()?,
        skipped_moves: word()?,
        vetoes: [word()?, word()?, word()?],
        streak: word()?,
        saved: word()?,
        list: String::new(),
    };
    let len = usize::try_from(word()?).map_err(io::Error::other)?;
    if len > room || !rate.is_finite() || rate <= 0.0 || !drawable(&depths) {
        return Err(ErrorKind::InvalidData.into());
    }
    let mut list = vec![0; len];
    input.read_exact(&mut list)?;
    progress.list = String::from_utf8(list).map_err(|_| ErrorKind::InvalidData)?;
    return Ok((progress, [version, roots, limit, step], rate, depths));
}

// An XL state's pass roots, update moves, optimizer step, rate multiplier
// and depth weights.
pub(super) struct Header {
    pub(super) roots: u32,
    pub(super) moves: u32,
    pub(super) step: u32,
    pub(super) multiplier: f64,
    pub(super) depths: Vec<u32>,
}

// A whole XL state file: its header and the three slabs.
pub(super) fn read_state(path: &Path) -> io::Result<(Header, Vec<f32>)> {
    let file = File::open(path)?;
    let bytes = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
    let old = values(Size::Xl).strict_sub(recall()?.1.strict_mul(3));
    let room = bytes.saturating_sub(old.strict_mul(size_of::<f32>()));
    let mut input = BufReader::new(file);
    let (_, [version, roots, moves, step], multiplier, depths) = read_header(&mut input, room)?;
    let values = read_slabs(&mut input, version)?;
    let header = Header {
        roots,
        moves,
        step,
        multiplier,
        depths,
    };
    return Ok((header, values));
}

/// FP32 masters, deepest weighted depth, pass roots, optimizer step and
/// rate multiplier of a version 2 to 5 XL state, after checking its header
/// and the whole finite payload through EOF. The counts and list can't
/// exceed what the smaller, pre-version 5 payload leaves of the file.
pub(super) fn read_masters(path: &Path) -> io::Result<(Vec<f32>, usize, usize, u32, f64)> {
    let (header, values) = read_state(path)?;
    let roots = usize::try_from(header.roots).expect("u32 fits");
    return Ok((
        values[..layout(Size::Xl).values].to_vec(),
        header.depths.len(),
        roots,
        header.step,
        header.multiplier,
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn xl_header() {
        let saved = |pools: &[(u64, u32)], cursors: &[Cursor]| Progress {
            pools: pools.to_vec(),
            cursors: cursors.to_vec(),
            trained: 3,
            moves: 8,
            skips: 4,
            skipped: 6,
            skipped_moves: 19,
            vetoes: [7, 9, 11],
            streak: 2,
            saved: 12,
            list: "S1 train-0001.uci 1 3\n".into(),
        };
        let cursor = |file, line, plies| Cursor { file, line, plies };
        let one = [cursor(1, 2, 5)];
        let two = [cursor(1, 2, 5), cursor(0, 7, 9)];
        let room = saved(&[], &[]).list.len();
        // Version 4 is version 5 without the recall groups in its size word.
        // Version 3 is version 4 with no pools and one cursor, without the
        // pool and cursor counts after the multiplier. Version 2 also lacks
        // the depth weights (from byte 24) and loads as one visit on a third
        // of updates, else four.
        for (version, depths, pools, cursors, cut, less, ok) in [
            (
                5,
                &[50, 20, 15, 15][..],
                &[(1, 9), (2, 1)][..],
                &two[..],
                0,
                0,
                true,
            ),
            (4, &[1], &[], &one, 0, 0, true),
            (3, &[50, 20, 15, 15], &[], &one, 0, 0, true),
            (2, &[1], &[], &one, 0, 0, true),
            (4, &[1], &[(1, 9)], &two, 1, 0, false),
            (3, &[1], &[], &one, 1, 0, false),
            (2, &[1], &[], &one, 1, 0, false),
            (4, &[1], &[], &one, 0, 1, false),
            (1, &[1], &[], &one, 0, 0, false),
            (4, &[1, 0], &[], &one, 0, 0, false),
            (4, &[], &[], &one, 0, 0, false),
            (4, &[1, 1, 1, 1, 1], &[], &one, 0, 0, false),
        ] {
            let mut bytes = Vec::new();
            saved(pools, cursors)
                .write_header(&mut bytes, 1024, 8192, 0.5, 2, depths)
                .unwrap();
            let end = depths.len().strict_add(1).strict_mul(4).strict_add(24);
            let full = bytes.clone();
            if version < 4 {
                bytes.drain(end.strict_add(8)..end.strict_add(24));
            }
            if version == 2 {
                bytes.drain(24..end);
            }
            bytes[0] = version;
            bytes[4..8].copy_from_slice(&xl_size(u32::from(version)).unwrap().to_le_bytes());
            bytes.truncate(bytes.len().strict_sub(cut));
            let loaded = read_header(&mut bytes.as_slice(), room.strict_sub(less));
            let row = format!("{version} {depths:?} {pools:?} {cut} {less}");
            assert_eq!(loaded.is_ok(), ok, "{row}");
            if let Ok((p, [read, roots, moves, step], multiplier, weights)) = loaded {
                assert_eq!(read, u32::from(version), "{row}");
                let expected = if version == 2 {
                    &[1, 0, 0, 2][..]
                } else {
                    depths
                };
                assert_eq!(
                    (roots, moves, step, multiplier.to_bits(), &weights[..]),
                    (1024, 8192, 2, 0.5f64.to_bits(), expected),
                    "{row}"
                );
                let mut again = Vec::new();
                p.write_header(&mut again, roots, moves, multiplier, step, &weights)
                    .unwrap();
                let rest = weights.len().strict_add(1).strict_mul(4).strict_add(24);
                assert_eq!(
                    (&again[..24], &again[rest..]),
                    (&full[..24], &full[end..]),
                    "{row}"
                );
            }
        }
        // A pool count beyond the room fails before allocation.
        let mut bytes = Vec::new();
        saved(&[(1, 9)], &one)
            .write_header(&mut bytes, 1024, 8192, 0.5, 2, &[1])
            .unwrap();
        bytes[40..48].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(read_header(&mut bytes.as_slice(), room).is_err());
        // Each version names its own size.
        for (version, size) in [(5, xl_size(4).unwrap()), (4, xl_size(5).unwrap())] {
            let mut bytes = Vec::new();
            saved(&[], &one)
                .write_header(&mut bytes, 1024, 8192, 0.5, 2, &[1])
                .unwrap();
            bytes[0] = version;
            bytes[4..8].copy_from_slice(&size.to_le_bytes());
            assert!(
                read_header(&mut bytes.as_slice(), room).is_err(),
                "{version}"
            );
        }
    }

    #[test]
    fn upgrades_xl_states() {
        // Tag the first and last value of every older group in each slab; the
        // recall groups (last two) take their start values and zero moments.
        let model = layout(Size::Xl);
        let (start, added) = recall().unwrap();
        let n = model.values.strict_sub(added);
        let mut old = vec![0.0f32; n.strict_mul(3).strict_sub(model.adam)];
        let (groups, _) = model.offsets.as_chunks::<2>();
        let (kept, _) = groups.split_at(groups.len().strict_sub(2));
        let place = |at: usize| if at < start { at } else { at.strict_sub(added) };
        let mut tags = Vec::new();
        for (slab, (from, base)) in [(0, 0), (0, n), (model.adam, n.strict_mul(2))]
            .into_iter()
            .enumerate()
        {
            for [at, len] in kept.iter().map(|g| g.map(|x| usize::try_from(x).unwrap())) {
                if at < from {
                    continue;
                }
                for i in [at, at.strict_add(len).strict_sub(1)] {
                    let tag = f32::from(u16::try_from(tags.len()).unwrap()) + 1.0;
                    old[base.strict_add(place(i)).strict_sub(from)] = tag;
                    tags.push((slab, i, tag));
                }
            }
        }
        let new = upgrade(&old).unwrap();
        assert_eq!(new.len(), values(Size::Xl));
        let offset = [
            0,
            model.values,
            model.values.strict_mul(2).strict_sub(model.adam),
        ];
        for (slab, i, tag) in tags {
            let at = offset[slab].strict_add(i);
            assert_eq!(new[at].to_bits(), tag.to_bits(), "{slab} {i}");
        }
        let (d, ..) = Size::Xl.shape();
        for (slab, [gain, vector]) in [(0, RECALL), (1, [0.0; 2]), (2, [0.0; 2])] {
            let at = offset[slab].strict_add(start);
            let (head, rest) = new[at..at.strict_add(added)].split_at(d);
            assert!(head.iter().all(|x| x.to_bits() == gain.to_bits()), "{slab}");
            assert!(
                rest.iter().all(|x| x.to_bits() == vector.to_bits()),
                "{slab}"
            );
        }
        let sum = |values: &[f32]| values.iter().map(|&x| f64::from(x)).sum::<f64>();
        assert_eq!(sum(&new), sum(&old) + 1024.0 * 0.25);
    }

    #[test]
    fn saved_update() {
        // Distinct finite bit patterns expose any reordering or loss of precision.
        for (size, bytes) in [(Size::Pilot, 24_711_216), (Size::Xl, 1_023_372_480)] {
            assert_eq!(values(size).strict_mul(size_of::<f32>()), bytes, "{bytes}");
        }
        let n = values(Size::Pilot);
        let mut saved = Checkpoint {
            pass: 2,
            step: 132,
            roots: 8123,
            mean: 9.25,
            values: (0..n)
                .map(|i| f32::from_bits(0x3f80_0000u32.strict_add(u32::try_from(i).unwrap())))
                .collect(),
        };
        let mut bytes = Vec::new();
        write_checkpoint(&mut bytes, &saved).unwrap();
        let error = write_checkpoint(&mut &mut [0; 25][..], &saved).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::WriteZero);
        let loaded = read_checkpoint(&mut bytes.as_slice()).unwrap();
        assert_eq!((loaded.pass, loaded.step), (2, 132));
        assert_eq!(loaded.roots, 8123);
        assert_eq!(loaded.mean.to_bits(), 9.25f32.to_bits());
        assert_eq!(loaded.values.len(), saved.values.len());
        let mut pairs = loaded.values.iter().zip(&saved.values);
        assert!(pairs.all(|(x, y)| x.to_bits() == y.to_bits()));

        for (pass, step, valid) in [(4, 256, true), (3, 192, false), (2, 131, false)] {
            saved.pass = pass;
            saved.step = step;
            assert_eq!(validate(&saved).is_ok(), valid, "{pass} {step}");
        }
        saved.step = 128;
        saved.values[0] = f32::NAN;
        assert!(write_checkpoint(&mut Vec::new(), &saved).is_err());

        let size = bytes.len();
        bytes.push(0);
        for (version, len, kind) in [
            (0, size, ErrorKind::InvalidData),
            (1, size.strict_sub(1), ErrorKind::UnexpectedEof),
            (1, bytes.len(), ErrorKind::InvalidData),
        ] {
            bytes[0] = version;
            let error = read_checkpoint(&mut &bytes[..len]).err().unwrap();
            assert_eq!(error.kind(), kind, "{version} {len}");
        }
    }
}
