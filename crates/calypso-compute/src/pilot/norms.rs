use super::checkpoint::read_masters;
use super::model::{Size, layout};
use super::update::{Group, rate};
use std::io;
use std::path::Path;

// model.rs::groups order: 13 input, cross and output groups, then blocks of
// eight (two gains, Q, K, V, O, up, down): spatial, time, prepare, middle
// and finish.
const HEAD: usize = 13;
const BLOCK: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Class {
    Embeddings,
    Gains,
    Cross,
    Readout,
    SpatialTime,
    Prepare,
    Middle,
    Finish,
}

impl Class {
    const ALL: [Self; 8] = [
        Self::Embeddings,
        Self::Gains,
        Self::Cross,
        Self::Readout,
        Self::SpatialTime,
        Self::Prepare,
        Self::Middle,
        Self::Finish,
    ];

    const fn as_str(self) -> &'static str {
        match self {
            Self::Embeddings => "embeddings",
            Self::Gains => "gains",
            Self::Cross => "cross",
            Self::Readout => "readout",
            Self::SpatialTime => "spatial+time",
            Self::Prepare => "prepare",
            Self::Middle => "middle",
            Self::Finish => "finish",
        }
    }
}

// One class: its values, their RMS and the median relative Muon step.
struct Row {
    class: Class,
    values: u32,
    rms: f64,
    step: Option<f64>,
}

fn class(group: usize, stages: usize, pairs: usize) -> Class {
    let Some(block) = group.checked_sub(HEAD) else {
        return match group {
            0..=4 => Class::Embeddings,
            7..=10 => Class::Cross,
            12 => Class::Readout,
            _ => Class::Gains,
        };
    };
    let middle = stages.strict_add(2);
    return match block / BLOCK {
        _ if block % BLOCK < 2 => Class::Gains,
        0 | 1 => Class::SpatialTime,
        b if b < middle => Class::Prepare,
        b if b < middle.strict_add(pairs.strict_mul(2)) => Class::Middle,
        _ => Class::Finish,
    };
}

// Per class: values, RMS over them and the median over its Muon matrices of
// the relative step; then the Q K V O up down RMS of each middle block. An
// orthogonalized Muon update of a min x max matrix has Frobenius norm about
// sqrt(min), so muon_finish's eta x 0.2 x sqrt(max) gives an update RMS of
// 0.2 x eta, with eta = rate(size, shape, factor x multiplier), factor 1.
fn summarize(size: Size, masters: &[f32], multiplier: f64) -> ([Row; 8], Vec<[f64; 6]>) {
    let layout = layout(size);
    let (_, _, stages, pairs, _) = size.shape();
    let (offsets, _) = layout.offsets.as_chunks::<2>();
    let start = |g: usize| usize::try_from(offsets[g][0]).expect("model offsets fit in usize");
    // Exact squares, summed in FP64 in element order.
    let sums = (0..offsets.len())
        .map(|g| {
            let n = usize::try_from(offsets[g][1]).expect("model offsets fit in usize");
            let values = &masters[start(g)..start(g).strict_add(n)];
            values.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>()
        })
        .collect::<Vec<_>>();
    let rms = |g: usize| (sums[g] / f64::from(offsets[g][1])).sqrt();
    let step = |g: usize| {
        let &(i, o, ..) = layout.hidden.iter().find(|&&(i, o, count, first)| {
            let end = first.strict_add(count.strict_mul(i).strict_mul(o));
            (first..end).contains(&start(g))
        })?;
        Some(0.2 * f64::from(rate(size, &Group::Hidden(i, o), multiplier)) / rms(g))
    };
    let groups = |c: Class| (0..offsets.len()).filter(move |&g| class(g, stages, pairs) == c);
    let classes = Class::ALL.map(|c| {
        let n = groups(c).map(|g| offsets[g][1]).fold(0, u32::strict_add);
        let squares = groups(c).map(|g| sums[g]).sum::<f64>();
        let mut steps = groups(c).filter_map(&step).collect::<Vec<_>>();
        steps.sort_unstable_by(f64::total_cmp);
        let median = steps.len().checked_sub(1).map(|last| {
            let half = steps.len() / 2;
            steps[last / 2].midpoint(steps[half])
        });
        Row {
            class: c,
            values: n,
            rms: (squares / f64::from(n)).sqrt(),
            step: median,
        }
    });
    let middle = groups(Class::Middle).map(&rms).collect::<Vec<_>>();
    let (blocks, _) = middle.as_chunks::<6>();
    return (classes, blocks.to_vec());
}

/// Weight RMS of an XL state's FP32 masters per group class, the median
/// relative Muon step per class (update RMS over weight RMS at schedule
/// factor 1, past warmup) and each tied middle block's Q K V O up down RMS,
/// as fixed-column text. Reads one state of about 1 GB.
pub fn read_norms(path: &Path) -> io::Result<String> {
    let (masters, _, _, step, multiplier) = read_masters(path)?;
    let (classes, middle) = summarize(Size::Xl, &masters, multiplier);
    let mut lines = vec![
        format!(
            "{} step={step} multiplier={multiplier} factor=1 (past warmup)",
            path.display()
        ),
        format!(
            "{:<12} {:>10} {:>10} {:>10}",
            "class", "values", "rms", "rel_step"
        ),
    ];
    lines.extend(classes.iter().map(|row| {
        let step = row
            .step
            .map_or_else(|| String::from("-"), |s| format!("{s:.4e}"));
        let (n, rms) = (row.values, row.rms);
        format!("{:<12} {n:>10} {rms:>10.4e} {step:>10}", row.class.as_str())
    }));
    let names = ["q", "k", "v", "o", "up", "down"].map(|name| format!("{name:>10}"));
    lines.push(format!("{:<12}{}", "block", names.join(" ")));
    lines.extend(middle.iter().enumerate().map(|(b, row)| {
        let row = row.map(|x| format!("{x:>10.4e}"));
        format!("middle {b:<5}{}", row.join(" "))
    }));
    return Ok(lines.join("\n"));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_classes() {
        use Class::{Cross, Embeddings, Finish, Gains, Middle, Prepare, Readout, SpatialTime};
        // Pilot: one block per stage and one middle pair; XL: three and four.
        for (stages, pairs, group, expected) in [
            (1, 1, 0, Embeddings),
            (1, 1, 4, Embeddings),
            (1, 1, 6, Gains),
            (1, 1, 7, Cross),
            (1, 1, 11, Gains),
            (1, 1, 12, Readout),
            (1, 1, 13, Gains),
            (1, 1, 15, SpatialTime),
            (1, 1, 28, SpatialTime),
            (1, 1, 31, Prepare),
            (1, 1, 37, Gains),
            (1, 1, 39, Middle),
            (1, 1, 52, Middle),
            (1, 1, 55, Finish),
            (3, 4, 31, Prepare),
            (3, 4, 52, Prepare),
            (3, 4, 53, Gains),
            (3, 4, 55, Middle),
            (3, 4, 116, Middle),
            (3, 4, 119, Finish),
            (3, 4, 140, Finish),
        ] {
            assert_eq!(
                class(group, stages, pairs),
                expected,
                "{stages} {pairs} {group}"
            );
        }
    }

    #[test]
    fn pilot_norms() {
        let model = layout(Size::Pilot);
        let (offsets, _) = model.offsets.as_chunks::<2>();
        let mut masters = vec![1.0f32; model.values];
        // Gain 5, cross Q and K, policy, spatial up, second middle Q and down.
        for (group, value) in [
            (5, 3.0),
            (7, 4.0),
            (8, 2.0),
            (12, 0.25),
            (19, 2.0),
            (47, 2.0),
            (52, 0.5),
        ] {
            let [start, n] = offsets[group].map(|x| usize::try_from(x).unwrap());
            masters[start..start.strict_add(n)].fill(value);
        }
        let (classes, middle) = summarize(Size::Pilot, &masters, 0.5);
        // Every Pilot hidden rate is 0.01 x 0.5 in FP32; the median relative
        // steps are 0.2 x eta over 1 or, for cross, the midpoint of over 2 and over 1.
        let step = 0.2 * f64::from(0.005f32);
        // Sums of squares are exact; only the division and root round.
        for (actual, expected) in classes.iter().zip([
            (Class::Embeddings, 56_964, 1.0, None),
            (Class::Gains, 3_456, (5_504.0f64 / 3_456.0).sqrt(), None),
            (Class::Cross, 98_304, 6.5f64.sqrt(), Some(0.75 * step)),
            (Class::Readout, 98_304, 0.25, None),
            (Class::SpatialTime, 655_360, 1.6f64.sqrt(), Some(step)),
            (Class::Prepare, 524_288, 1.0, Some(step)),
            (Class::Middle, 1_048_576, 1.093_75f64.sqrt(), Some(step)),
            (Class::Finish, 524_288, 1.0, Some(step)),
        ]) {
            let Row {
                class,
                values: n,
                rms,
                step: median,
            } = *actual;
            let row = format!("{expected:?}");
            assert_eq!(
                (class, n, rms.to_bits()),
                (expected.0, expected.1, expected.2.to_bits()),
                "{row}"
            );
            match (median, expected.3) {
                // One product, one division and a midpoint: a few FP64 roundings.
                (Some(a), Some(b)) => assert!((a - b).abs() <= 4.0 * f64::EPSILON * b, "{row} {a}"),
                (a, b) => assert_eq!(a, b, "{row}"),
            }
        }
        assert_eq!(middle, [[1.0; 6], [2.0, 1.0, 1.0, 1.0, 1.0, 0.5]]);
    }
}
