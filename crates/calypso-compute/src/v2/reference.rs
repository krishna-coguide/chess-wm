//! Host f64 reference of the v2 net and its loss, written from the plan and
//! not from the kernels. No BF16 rounding, so central differences here are
//! exact enough to judge the device gradient.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

const SQUARES: usize = 64;
const CHANNELS: usize = 64;
const SUFFIXES: usize = 5;
const MOVES: usize = SQUARES * SQUARES * SUFFIXES;
const HIDDEN: usize = 128;
const COMPRESSED: usize = 32;
const LATENT: usize = 256;
const OUTCOMES: usize = 3;

pub(crate) struct Boards {
    pub(crate) planes: Vec<f64>,
    pub(crate) offsets: Vec<usize>,
    pub(crate) cells: Vec<usize>,
    pub(crate) targets: Vec<f64>,
    pub(crate) wdl: Vec<f64>,
}

/// Groups in this order: input, squares, final gain, policy, value weight,
/// value bias, readout weight, readout bias, then per block the attention
/// gain, Q, K, V, O, the feed-forward gain, up, down and the displacement
/// table. A net with the dynamic bias goes on with compress, reduce and
/// expand per block and ends with the shared projection. A matrix from i to
/// o is stored [o][i].
pub(crate) struct Net {
    pub(crate) width: usize,
    pub(crate) mlp: usize,
    pub(crate) blocks: usize,
    pub(crate) value_weight: f64,
    pub(crate) groups: Vec<Vec<f64>>,
}

pub(crate) const HEAD: usize = 8;
pub(crate) const BLOCK: usize = 9;
const GAB: usize = 3;

fn count(n: usize) -> f64 {
    return f64::from(u32::try_from(n).unwrap());
}

// All terms are positive, so nothing cancels.
fn erf(x: f64) -> f64 {
    let mut term = x;
    let mut sum = x;
    let mut n = 1.0;
    while term.abs() > 1e-18 * sum.abs() {
        term *= 2.0 * x * x / (2.0 * n + 1.0);
        sum += term;
        n += 1.0;
    }
    return 2.0 / PI.sqrt() * (-x * x).exp() * sum;
}

pub(crate) fn gelu(x: f64) -> f64 {
    let t = x.clamp(-16.0, 16.0);
    return x * 0.5 * (1.0 + erf(t * FRAC_1_SQRT_2));
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    return a.iter().zip(b).map(|(x, y)| x * y).sum();
}

fn product(x: &[f64], w: &[f64], i: usize) -> Vec<f64> {
    return x
        .chunks(i)
        .flat_map(|row| w.chunks(i).map(|column| dot(row, column)))
        .collect();
}

fn norm(x: &[f64], gain: &[f64]) -> Vec<f64> {
    return x
        .chunks(gain.len())
        .flat_map(|row| {
            let scale = 1.0 / (dot(row, row) / count(gain.len()) + 1e-6).sqrt();
            row.iter().zip(gain).map(move |(x, g)| g * x * scale)
        })
        .collect();
}

fn softmax(scores: &[f64]) -> Vec<f64> {
    let top = scores.iter().fold(f64::MIN, |m, &x| m.max(x));
    let total: f64 = scores.iter().map(|x| (x - top).exp()).sum();
    return scores.iter().map(|x| (x - top).exp() / total).collect();
}

/// Cross-entropy in nats of targets that sum to one, and p - t.
pub(crate) fn cross_entropy(scores: &[f64], targets: &[f64]) -> (f64, Vec<f64>) {
    let top = scores.iter().fold(f64::MIN, |m, &x| m.max(x));
    let total: f64 = scores.iter().map(|x| (x - top).exp()).sum();
    let terms = scores.iter().zip(targets);
    let loss = terms.map(|(x, t)| t * (top - x + total.ln())).sum();
    let p = softmax(scores);
    return (loss, p.iter().zip(targets).map(|(p, t)| p - t).collect());
}

// One board's score bias [head, query, key] from its rows: 32 channels per
// square, 256 for the board, LayerNorm without weights, GELU, 256 per head.
fn dynamic_bias(n: &[f64], [compress, reduce, expand, shared]: [&[f64]; 4]) -> Vec<f64> {
    let flat = product(n, compress, n.len() / SQUARES);
    let z = product(&flat, reduce, SQUARES * COMPRESSED);
    let mean = z.iter().sum::<f64>() / count(LATENT);
    let variance = z.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / count(LATENT);
    let scale = 1.0 / (variance + 1e-6).sqrt();
    let a = z.iter().map(|x| gelu((x - mean) * scale));
    let heads = product(&a.collect::<Vec<_>>(), expand, LATENT);
    return product(&heads, shared, LATENT);
}

// One board's rows [64, width]. An empty bias adds nothing.
fn attention(n: &[f64], [q, k, v]: [&[f64]; 3], shift: &[f64], bias: &[f64]) -> Vec<f64> {
    let width = n.len() / SQUARES;
    let [q, k, v] = [q, k, v].map(|w| product(n, w, width));
    let mut y = vec![0.0; n.len()];
    for head in 0..width / CHANNELS {
        let span = |row: usize| row * width + head * CHANNELS..row * width + (head + 1) * CHANNELS;
        for query in 0..SQUARES {
            let scores = (0..SQUARES)
                .map(|key| {
                    let rank = 7 + key / 8 - query / 8;
                    let file = 7 + key % 8 - query % 8;
                    let offset = shift[head * 225 + rank * 15 + file];
                    let bias = bias.get((head * SQUARES + query) * SQUARES + key);
                    dot(&q[span(query)], &k[span(key)]) / 8.0 + offset + bias.unwrap_or(&0.0)
                })
                .collect::<Vec<_>>();
            for (key, a) in (0..).zip(softmax(&scores)) {
                let values = &v[span(key)];
                y[span(query)]
                    .iter_mut()
                    .zip(values)
                    .for_each(|(y, v)| *y += a * v);
            }
        }
    }
    return y;
}

impl Net {
    fn group(&self, block: usize, index: usize) -> &[f64] {
        return &self.groups[HEAD + block * BLOCK + index];
    }

    /// One board's scores [origin, destination, suffix] and W/D/L logits.
    pub(crate) fn forward(&self, planes: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let add = |x: &mut [f64], y: Vec<f64>| x.iter_mut().zip(y).for_each(|(x, y)| *x += y);
        let mut x = product(planes, &self.groups[0], CHANNELS);
        add(&mut x, self.groups[1].clone());
        let gab = &self.groups[HEAD + self.blocks * BLOCK..];
        for b in 0..self.blocks {
            let read = norm(&x, self.group(b, 0));
            let qkv = [1, 2, 3].map(|i| self.group(b, i));
            let bias = gab.last().map(|shared| {
                let own = |i: usize| gab[b * GAB + i].as_slice();
                dynamic_bias(&read, [own(0), own(1), own(2), shared])
            });
            let y = attention(&read, qkv, self.group(b, 8), &bias.unwrap_or_default());
            add(&mut x, product(&y, self.group(b, 4), self.width));
            let z = product(&norm(&x, self.group(b, 5)), self.group(b, 6), self.width);
            let a = z.into_iter().map(gelu).collect::<Vec<_>>();
            add(&mut x, product(&a, self.group(b, 7), self.mlp));
        }
        let x = norm(&x, &self.groups[2]);
        let uw = product(&x, &self.groups[3], self.width);
        let stride = (1 + SUFFIXES) * CHANNELS;
        let slot = |square: usize, i: usize| {
            let start = square * stride + i * CHANNELS;
            &uw[start..start + CHANNELS]
        };
        let scores = (0..MOVES)
            .map(|cell| {
                let (origin, key) = (cell / (SQUARES * SUFFIXES), cell / SUFFIXES % SQUARES);
                dot(slot(origin, 0), slot(key, 1 + cell % SUFFIXES)) / 8.0
            })
            .collect();
        let pooled = (0..self.width)
            .map(|c| x.iter().skip(c).step_by(self.width).sum::<f64>() / count(SQUARES))
            .collect::<Vec<_>>();
        let z = product(&pooled, &self.groups[4], self.width);
        let a = z.iter().zip(&self.groups[5]).map(|(z, b)| gelu(z + b));
        let mut logits = product(&a.collect::<Vec<_>>(), &self.groups[6], HIDDEN);
        assert_eq!(logits.len(), OUTCOMES);
        add(&mut logits, self.groups[7].clone());
        return (scores, logits);
    }

    /// Summed policy and value cross-entropy, before any division by rows.
    pub(crate) fn loss(&self, boards: &Boards) -> (f64, f64) {
        let mut total = (0.0, 0.0);
        let planes = boards.planes.chunks(SQUARES * CHANNELS);
        for ((planes, &[start, end]), wdl) in planes
            .zip(boards.offsets.array_windows())
            .zip(boards.wdl.chunks(OUTCOMES))
        {
            let (scores, logits) = self.forward(planes);
            let cells = &boards.cells[start..end];
            let legal = cells.iter().map(|&c| scores[c]).collect::<Vec<_>>();
            total.0 += cross_entropy(&legal, &boards.targets[start..end]).0;
            total.1 += cross_entropy(&logits, wdl).0;
        }
        return total;
    }

    /// d(policy + value_weight * value) / d(groups[group][index]) by central
    /// difference, still summed over the boards.
    pub(crate) fn slope(&mut self, boards: &Boards, group: usize, index: usize) -> f64 {
        let step = 1e-5;
        let start = self.groups[group][index];
        let [up, down] = [step, -step].map(|h| {
            self.groups[group][index] = start + h;
            let (policy, value) = self.loss(boards);
            policy + self.value_weight * value
        });
        self.groups[group][index] = start;
        return (up - down) / (2.0 * step);
    }
}
