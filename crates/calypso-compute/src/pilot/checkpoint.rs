use super::model::{Size, layout};
use super::{BATCH_GAMES, SAMPLE_GAMES, SEED};
use std::fs::File;
use std::io::{self, BufRead, BufWriter, ErrorKind, Read, Write};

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
        || saved.values.iter().any(|x| !x.is_finite())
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
    return saved
        .values
        .iter()
        .try_for_each(|x| output.write_all(&x.to_le_bytes()));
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
    let values = (0..values(Size::Pilot))
        .map(|_| {
            let mut word = [0; 4];
            input.read_exact(&mut word)?;
            Ok(f32::from_le_bytes(word))
        })
        .collect::<io::Result<Vec<_>>>()?;
    if input.take(1).read_until(0, &mut Vec::new())? != 0 {
        return Err(ErrorKind::InvalidData.into());
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn saved_update() {
        // Distinct finite bit patterns expose any reordering or loss of precision.
        for (size, bytes) in [(Size::Pilot, 24_711_216), (Size::Xl, 1_023_311_040)] {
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
