use crate::rows::{TAIL, add, curve, gelu, gelu_backward, slope};
use cubecl::prelude::barrier::{Barrier, copy_async};
use cubecl::prelude::*;
use cubecl::{e2m1x2, e4m3};

pub(crate) const TILE: usize = 64;
pub(crate) const PLANE: usize = 32;
pub(crate) const GROUP: usize = 16;
pub(crate) const REDUCE: usize = 256;
pub(crate) const UNITS: usize = 128;
pub(crate) const SPLITS: usize = 8;
const WORD: u64 = 0xffff_ffff;

// One 64x64 tile per cube, four planes in row-major order. Each plane owns
// two groups of 16 rows by four groups of 8 columns; lane 4h+t serves two
// adjacent columns on each of rows h and h+8 in each group pair.
// (depth, n, rows) is (I, O, 0) for Y, (O, I, 0) for dX and (64, I, O)
// for dW. Only dW contracts a board and stores one O by I matrix per split.
// Y and dX reach it only where ff_tiled's shapes do not apply.
#[cube(launch, no_contraction)]
pub(crate) fn ff_product(
    left: &[u32],
    ls: &[Vector<u8, Const<4>>],
    right: &[u32],
    rs: &[Vector<u8, Const<4>>],
    pair: &[f32],
    out: &mut [f32],
    bad: &mut [u32],
    #[comptime] depth: usize,
    #[comptime] n: usize,
    #[comptime] rows: usize,
) {
    let plane = ABSOLUTE_POS / PLANE;
    let lane = ABSOLUTE_POS % PLANE;
    let h = lane / 4;
    let t = lane % 4;
    let mut tile_row = CUBE_POS / (n / TILE);
    let mut split = 0usize;
    let mut first = 0usize;
    let mut end = (depth / TILE).runtime();
    if comptime!(depth == TILE) {
        let boards = pair.len() / 2;
        let splits = select(boards < SPLITS, boards, SPLITS);
        split = tile_row / (rows / TILE);
        tile_row %= rows / TILE;
        first = split * boards / splits;
        end = (split + 1) * boards / splits;
    }
    let row = tile_row * TILE + (plane % 4 / 2) * 32 + h;
    let col = CUBE_POS % (n / TILE) * TILE + (plane % 2) * 32;
    let def = cmma::MmaDefinition::<e2m1x2, e2m1x2, f32>::new_scaled::<e4m3>(
        16usize, 8usize, 64usize, 4usize,
    );
    let mut sums = Array::<Vector<f32, Const<2>>>::new(16usize);
    let mut totals = Array::<f32>::new(32usize);
    for step in first..end {
        let mut left_base = step;
        let mut right_base = step;
        if comptime!(depth == TILE) {
            left_base = step * rows;
            right_base = step * n;
        }
        // Eight code words and one four-byte scale vector per K64 row.
        // The low pair of lanes in each quartet supplies A scales, the first B.
        let mut row_words = Array::<Vector<e2m1x2, Const<4>>>::new(8usize);
        let mut cols = Array::<Vector<e2m1x2, Const<4>>>::new(8usize);
        let mut sa = Array::<Vector<e4m3, Const<4>>>::new(2usize);
        let mut sb = Array::<Vector<e4m3, Const<4>>>::new(4usize);
        #[unroll]
        for m in 0..2usize {
            let base = row + 16 * m;
            let z = left_base + (base + 8 * (t % 2)) * (depth / TILE);
            sa[m] = Vector::<e4m3, Const<4>>::reinterpret(ls[z]);
            #[unroll]
            for a in 0..4usize {
                let z = left_base + (base + 8 * (a % 2)) * (depth / TILE);
                let word = left[8 * z + t + 4 * (a / 2)];
                row_words[4 * m + a] = Vector::<e2m1x2, Const<4>>::reinterpret(word);
            }
        }
        #[unroll]
        for j in 0..4usize {
            let z = right_base + (col + 8 * j + h) * (depth / TILE);
            sb[j] = Vector::<e4m3, Const<4>>::reinterpret(rs[z]);
            #[unroll]
            for b in 0..2usize {
                let word = right[8 * z + t + 4 * b];
                cols[2 * j + b] = Vector::<e2m1x2, Const<4>>::reinterpret(word);
            }
        }
        #[unroll]
        for m in 0..2usize {
            let mut a = Array::<Vector<e2m1x2, Const<4>>>::new(4usize);
            a[0] = row_words[4 * m];
            a[1] = row_words[4 * m + 1];
            a[2] = row_words[4 * m + 2];
            a[3] = row_words[4 * m + 3];
            #[unroll]
            for j in 0..4usize {
                let offset = 8 * m + 2 * j;
                let mut b = Array::<Vector<e2m1x2, Const<4>>>::new(2usize);
                let mut c = Array::<Vector<f32, Const<2>>>::new(2usize);
                b[0] = cols[2 * j];
                b[1] = cols[2 * j + 1];
                if comptime!(depth != TILE) {
                    c[0] = sums[offset];
                    c[1] = sums[offset + 1];
                }
                let d = def.execute_scaled(&a, &b, &c, sa[m], sb[j]);
                sums[offset] = d[0];
                sums[offset + 1] = d[1];
            }
        }
        if comptime!(depth == TILE) {
            let r1 = pair[2 * step];
            let r2 = pair[2 * step + 1];
            #[unroll]
            for i in 0..16usize {
                #[unroll]
                for j in 0..2usize {
                    totals[2 * i + j] += restore(sums[i].extract(j), r1, r2);
                }
            }
        }
    }
    let mut failures = 0u32;
    #[unroll]
    for i in 0..16usize {
        let y = row + (i / 8) * 16 + (i % 2) * 8;
        let x = col + (i % 8 / 2) * 8 + 2 * t;
        #[unroll]
        for j in 0..2usize {
            let value = if comptime!(depth == TILE) {
                totals[2 * i + j]
            } else {
                restore(
                    sums[i].extract(j),
                    pair[2 * tile_row],
                    pair[2 * tile_row + 1],
                )
            };
            let failed = invalid(value);
            failures += select(failed, 1u32, 0u32);
            out[(split * rows + y) * n + x + j] = select(failed, 0.0, value);
        }
    }
    let total = count(failures, UNITS, PLANE);
    if lane == 0 {
        bad[plane] = total;
    }
}

// Three K128 code slots of 384 rows, two K512 scale slots and three barriers.
#[cfg(feature = "cuda")]
pub(crate) const TILED_SHARED: usize = 3 * 384 * 64 + 2 * 384 * 32 + 3 * 8;

// 256x128 output tiles over K128 stages in three slots. A row's 64 code
// bytes of a stage arrive as one request; scale words travel in K512 chunks
// of 32 bytes per row. Each slot has its own barrier, so a stage is awaited
// only when consumed, two stages after it was requested.
#[cube(launch, no_contraction)]
pub(crate) fn ff_tiled(
    left: &[u32],
    ls: &[Vector<u8, Const<4>>],
    right: &[u32],
    rs: &[Vector<u8, Const<4>>],
    pair: &[f32],
    out: &mut [f32],
    bad: &mut [u32],
    #[comptime] depth: usize,
    #[comptime] n: usize,
    #[comptime] rows_fast: bool,
) {
    tiled(
        (left, ls),
        (right, rs),
        pair,
        bad,
        ComptimeOption::new_Some(out),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        comptime!((depth, n, rows_fast, false, false)),
    );
}

// The consumers of the FP32 product run in the epilogue on the values
// ff_tiled would store, with the arithmetic of ff_cast, ff_skip,
// ff_gelu_scanned and ff_gelu_backward_scanned. Their failures go to
// `flags`, laid out as `bad`. Scans leave per-board partials for ff_settle:
// `maxima` and `failures` hold one section per scan of (n / 16) per board.
#[cube(launch, no_contraction)]
pub(crate) fn ff_tiled_cast(
    left: &[u32],
    ls: &[Vector<u8, Const<4>>],
    right: &[u32],
    rs: &[Vector<u8, Const<4>>],
    pair: &[f32],
    out: &mut [u16],
    bad: &mut [u32],
    flags: &mut [u32],
    #[comptime] depth: usize,
    #[comptime] n: usize,
    #[comptime] rows_fast: bool,
) {
    tiled(
        (left, ls),
        (right, rs),
        pair,
        bad,
        ComptimeOption::new_None(),
        ComptimeOption::new_Some((out, flags)),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        comptime!((depth, n, rows_fast, false, false)),
    );
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_tiled_skip(
    left: &[u32],
    ls: &[Vector<u8, Const<4>>],
    right: &[u32],
    rs: &[Vector<u8, Const<4>>],
    pair: &[f32],
    x: &[u16],
    out: &mut [u16],
    bad: &mut [u32],
    flags: &mut [u32],
    #[comptime] depth: usize,
    #[comptime] n: usize,
    #[comptime] rows_fast: bool,
) {
    tiled(
        (left, ls),
        (right, rs),
        pair,
        bad,
        ComptimeOption::new_None(),
        ComptimeOption::new_Some((out, flags)),
        ComptimeOption::new_Some(x),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        comptime!((depth, n, rows_fast, false, false)),
    );
}

// Z stays in FP32; the plain scan of the activation is section 0.
#[cube(launch, no_contraction)]
pub(crate) fn ff_tiled_gelu(
    left: &[u32],
    ls: &[Vector<u8, Const<4>>],
    right: &[u32],
    rs: &[Vector<u8, Const<4>>],
    pair: &[f32],
    z: &mut [f32],
    activation: &mut [u16],
    bad: &mut [u32],
    flags: &mut [u32],
    maxima: &mut [f32],
    failures: &mut [u32],
    #[comptime] depth: usize,
    #[comptime] n: usize,
    #[comptime] rows_fast: bool,
) {
    tiled(
        (left, ls),
        (right, rs),
        pair,
        bad,
        ComptimeOption::new_Some(z),
        ComptimeOption::new_Some((activation, flags)),
        ComptimeOption::new_None(),
        ComptimeOption::new_None(),
        ComptimeOption::new_Some((maxima, failures)),
        comptime!((depth, n, rows_fast, true, true)),
    );
}

// The product is dA. Sections: the rotated activation, then plain and rotated dZ.
#[cube(launch, no_contraction)]
pub(crate) fn ff_tiled_reverse(
    left: &[u32],
    ls: &[Vector<u8, Const<4>>],
    right: &[u32],
    rs: &[Vector<u8, Const<4>>],
    pair: &[f32],
    z: &[f32],
    activation: &mut [u16],
    dz: &mut [u16],
    bad: &mut [u32],
    flags: &mut [u32],
    maxima: &mut [f32],
    failures: &mut [u32],
    #[comptime] depth: usize,
    #[comptime] n: usize,
    #[comptime] rows_fast: bool,
) {
    tiled(
        (left, ls),
        (right, rs),
        pair,
        bad,
        ComptimeOption::new_None(),
        ComptimeOption::new_Some((dz, flags)),
        ComptimeOption::new_None(),
        ComptimeOption::new_Some((z, activation)),
        ComptimeOption::new_Some((maxima, failures)),
        comptime!((depth, n, rows_fast, false, true)),
    );
}

// One board's scan from the partials of the tiled producers, as ff_scan settles it.
#[cube(launch)]
pub(crate) fn ff_settle(
    maxima: &[f32],
    failures: &[u32],
    g: &mut [f32],
    bad: &mut [u32],
    #[comptime] section: usize,
    #[comptime] units: usize,
) {
    let i = (section * g.len() + CUBE_POS) * units + ABSOLUTE_POS % units;
    settle(maxima[i], failures[i], g, bad, CUBE_POS, units);
}

// BF16 bits as `write_bf16` checks them.
#[cube]
pub(crate) fn rounded(value: f32, rejected: bool) -> (u16, bool) {
    let bits = narrow(value);
    (bits, rejected || invalid(value) || invalid(widen(bits)))
}

#[cube]
fn tiled(
    a: (&[u32], &[Vector<u8, Const<4>>]),
    b: (&[u32], &[Vector<u8, Const<4>>]),
    pair: &[f32],
    bad: &mut [u32],
    mut fp32: ComptimeOption<&mut [f32]>,
    mut bf16: ComptimeOption<(&mut [u16], &mut [u32])>,
    skip: ComptimeOption<&[u16]>,
    mut saved: ComptimeOption<(&[f32], &mut [u16])>,
    mut scans: ComptimeOption<(&mut [f32], &mut [u32])>,
    #[comptime] shape: (usize, usize, bool, bool, bool),
) {
    let (depth, n, rows_fast, activate, columns) = comptime!(shape);
    let (left, ls) = a;
    let (right, rs) = b;
    let unit = ABSOLUTE_POS % 256;
    let lane = unit % PLANE;
    let h = lane / 4;
    let t = lane % 4;
    let boards = pair.len() / 2;
    let (grid_row, tile_col) = if comptime!(rows_fast) {
        let down = boards / 4;
        (CUBE_POS % down, CUBE_POS / down)
    } else {
        (CUBE_POS / (n / 128), CUBE_POS % (n / 128))
    };
    let origin = (grid_row * 256, tile_col * 128);
    let row = unit / 128 * 128;
    let col = unit % 128 / PLANE * PLANE;
    let stages = comptime!(depth / 128);
    let mut codes = Shared::<[u32]>::new_aligned_slice(3usize * 384 * 16, 16usize);
    let mut scales = Shared::<[Vector<u8, Const<4>>]>::new_aligned_slice(2usize * 384 * 8, 16usize);
    let mut full = Sequence::<Shared<Barrier>>::new();
    #[unroll]
    for _ in 0..3usize {
        full.push(Barrier::shared(CUBE_DIM, UNIT_POS == 0));
    }
    #[unroll]
    for stage in 0..3usize {
        fill(
            (left, ls),
            (right, rs),
            (codes.as_mut_slice(), scales.as_mut_slice()),
            stage,
            origin,
            depth,
        );
        let barrier = full.index(stage);
        barrier.commit_copy_async();
        barrier.arrive();
    }
    let mut sums = Array::<f32>::new(128usize);
    for stage in 0..stages {
        let slot = stage % 3;
        #[unroll]
        for b in 0..3usize {
            if slot == b {
                full.index(b).wait_parity(u32::cast_from(stage / 3 % 2));
            }
        }
        #[unroll]
        for s in 0..2usize {
            let step = 2 * stage + s;
            multiply(
                (codes.as_slice(), scales.as_slice()),
                (slot, s, step / 8 % 2, step % 8),
                (row, col),
                &mut sums,
            );
        }
        // Every warp has read this slot before it is refilled.
        sync_cube();
        if stage + 3 < stages {
            fill(
                (left, ls),
                (right, rs),
                (codes.as_mut_slice(), scales.as_mut_slice()),
                stage + 3,
                origin,
                depth,
            );
            #[unroll]
            for b in 0..3usize {
                if slot == b {
                    let barrier = full.index(b);
                    barrier.commit_copy_async();
                    barrier.arrive();
                }
            }
        }
    }
    // Each warp turns its 128x32 block into whole 128-byte rows through a
    // private 4 KiB staging area, 32 rows at a time.
    let (top, left_col) = origin;
    let base = unit / PLANE * 1024;
    let board = grid_row * 4 + row / TILE;
    let column = left_col + col;
    let plane = 4 * (board * (n / TILE) + column / TILE) + column % TILE / PLANE;
    #[unroll]
    for q in 0..4usize {
        let mut failures = 0u32;
        #[unroll]
        for i in 16 * q..16 * q + 16 {
            let m = i / 8;
            let r = m % 2 * 16 + i % 2 * 8 + h;
            let c = i % 8 / 2 * 8 + 2 * t;
            let offset = 2 * ((top + row + 16 * m) / TILE);
            let mut bits = Vector::<u32, Const<2>>::empty();
            #[unroll]
            for j in 0..2usize {
                let value = restore(sums[2 * i + j], pair[offset], pair[offset + 1]);
                let failed = invalid(value);
                failures += select(failed, 1u32, 0u32);
                bits.insert(j, select(failed, 0.0, value).to_bits());
            }
            let at = base + r * 32 + ((c / 4) ^ (r % 8)) * 4 + c % 4;
            let staged = codes
                .as_mut_slice()
                .as_vectorized_mut()
                .with_vector_size_mut::<Const<2>>();
            staged[at / 2] = bits;
        }
        sync_plane();
        #[comptime]
        match &mut fp32 {
            ComptimeOption::Some(out) =>
            {
                #[unroll]
                for p in 0..8usize {
                    let r = 4 * p + lane / 8;
                    let c = lane % 8;
                    let lines = codes
                        .as_slice()
                        .as_vectorized()
                        .with_vector_size::<Const<4>>();
                    let words = lines[(base + r * 32 + (c ^ (r % 8)) * 4) / 4];
                    let y = top + row + 32 * q + r;
                    let wide = out.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
                    wide[(y * n + column + 4 * c) / 4] =
                        Vector::<f32, Const<4>>::reinterpret(words);
                }
            }
            ComptimeOption::None => {}
        }
        let slot = plane + q / 2 * (n / TILE) * 4 + q % 2 * 2;
        #[comptime]
        match &mut bf16 {
            ComptimeOption::Some((out, flags)) => {
                let mut consumed = 0u32;
                // Each row segment's inputs load before the first use.
                let mut inputs = Array::<f32>::new(32usize);
                if comptime!(!columns) {
                    // Casts and skips keep the rows of the FP32 store.
                    #[comptime]
                    match skip {
                        ComptimeOption::Some(x) => {
                            let lines = x.as_vectorized().with_vector_size::<Const<4>>();
                            #[unroll]
                            for p in 0..8usize {
                                let y = top + row + 32 * q + 4 * p + lane / 8;
                                let near = lines[(y * n + column + 4 * (lane % 8)) / 4];
                                #[unroll]
                                for k in 0..4usize {
                                    inputs[4 * p + k] = widen(near.extract(k));
                                }
                            }
                        }
                        ComptimeOption::None => {}
                    }
                    #[unroll]
                    for p in 0..8usize {
                        let r = 4 * p + lane / 8;
                        let c = lane % 8;
                        let lines = codes
                            .as_slice()
                            .as_vectorized()
                            .with_vector_size::<Const<4>>();
                        let words = lines[(base + r * 32 + (c ^ (r % 8)) * 4) / 4];
                        let values = Vector::<f32, Const<4>>::reinterpret(words);
                        let mut bits = Vector::<u16, Const<4>>::empty();
                        #[unroll]
                        for k in 0..4usize {
                            let v = values.extract(k);
                            let mut stored = v;
                            #[comptime]
                            match skip {
                                ComptimeOption::Some(_) => {
                                    stored = add(inputs[4 * p + k], v);
                                }
                                ComptimeOption::None => {}
                            }
                            let (rounded_bits, failed) = rounded(stored, false);
                            bits.insert(k, select(failed, 0u16, rounded_bits));
                            consumed += select(failed, 1u32, 0u32);
                        }
                        let y = top + row + 32 * q + r;
                        let lines = out.as_vectorized_mut().with_vector_size_mut::<Const<4>>();
                        lines[(y * n + column + 4 * c) / 4] = bits;
                    }
                } else {
                    // GELU and its reverse take one column per lane, so each
                    // lane holds whole 16-row scan groups of its board. Saved
                    // Z arrives in rows through a second staging area.
                    #[comptime]
                    match &mut saved {
                        ComptimeOption::Some((z, _)) => {
                            let lines = z.as_vectorized().with_vector_size::<Const<4>>();
                            #[unroll]
                            for p in 0..8usize {
                                let y = top + row + 32 * q + 4 * p + lane / 8;
                                let near = lines[(y * n + column + 4 * (lane % 8)) / 4];
                                #[unroll]
                                for k in 0..4usize {
                                    inputs[4 * p + k] = near.extract(k);
                                }
                            }
                            #[unroll]
                            for p in 0..8usize {
                                let r = 4 * p + lane / 8;
                                let c = lane % 8;
                                let mut words = Vector::<u32, Const<4>>::empty();
                                #[unroll]
                                for k in 0..4usize {
                                    words.insert(k, inputs[4 * p + k].to_bits());
                                }
                                let staged = codes
                                    .as_mut_slice()
                                    .as_vectorized_mut()
                                    .with_vector_size_mut::<Const<4>>();
                                staged[(base + 8192 + r * 32 + (c ^ (r % 8)) * 4) / 4] = words;
                            }
                            sync_plane();
                        }
                        ComptimeOption::None => {}
                    }
                    let mut peaks = Array::<f32>::new(3usize);
                    let mut fails = Array::<u32>::new(3usize);
                    #[unroll]
                    for s in 0..3usize {
                        peaks[s] = 0.0;
                        fails[s] = 0u32;
                    }
                    #[unroll]
                    for half in 0..2usize {
                        let mut values = Array::<f32>::new(GROUP);
                        let mut forward = Array::<f32>::new(GROUP);
                        #[unroll]
                        for j in 0..GROUP {
                            let r = half * GROUP + j;
                            let at = r * 32 + ((lane / 4) ^ (r % 8)) * 4 + lane % 4;
                            let v = f32::from_bits(codes[base + at]);
                            let i = (top + row + 32 * q + r) * n + column + lane;
                            // The value stored in `out`, as `keep` stores it.
                            let mut stored = v;
                            let mut rejected = invalid(v);
                            let mut also = false;
                            #[comptime]
                            match &mut saved {
                                ComptimeOption::Some((_, rebuilt)) => {
                                    let x = f32::from_bits(codes[base + 8192 + at]);
                                    let t = x.clamp(-TAIL, TAIL);
                                    let e = curve(t);
                                    let b = slope(t);
                                    let (bits, failed) = rounded(gelu(x, e), invalid(x));
                                    rebuilt[i] = select(failed, 0u16, bits);
                                    forward[j] = select(failed, 0.0, widen(bits));
                                    stored = gelu_backward(x, stored, e, b);
                                    rejected = invalid(x) || rejected;
                                    also = failed;
                                }
                                ComptimeOption::None => {
                                    let t = stored.clamp(-TAIL, TAIL);
                                    stored = gelu(stored, curve(t));
                                }
                            }
                            let (bits, failed) = rounded(stored, rejected);
                            out[i] = select(failed, 0u16, bits);
                            values[j] = select(failed, 0.0, widen(bits));
                            consumed += select(failed || also, 1u32, 0u32);
                        }
                        if comptime!(activate) {
                            let (top, failed) = screen(values.as_mut_slice(), false);
                            peaks[0] = peaks[0].max(top);
                            fails[0] += failed;
                        } else {
                            let (top, failed) = screen(forward.as_mut_slice(), true);
                            peaks[0] = peaks[0].max(top);
                            fails[0] += failed;
                            let (top, failed) = screen(values.as_mut_slice(), false);
                            peaks[1] = peaks[1].max(top);
                            fails[1] += failed;
                            let (top, failed) = screen(values.as_mut_slice(), true);
                            peaks[2] = peaks[2].max(top);
                            fails[2] += failed;
                        }
                    }
                    #[comptime]
                    match &mut scans {
                        ComptimeOption::Some((maxima, failures)) => {
                            let sections = comptime!(if activate { 1usize } else { 3usize });
                            let partial =
                                (board + q / 2) * (n / GROUP) + column / PLANE * 2 + q % 2;
                            #[unroll]
                            for s in 0..sections {
                                let top = plane_max(peaks[s]);
                                let failed = plane_sum(fails[s]);
                                if lane == 0 {
                                    maxima[s * boards * (n / GROUP) + partial] = top;
                                    failures[s * boards * (n / GROUP) + partial] = failed;
                                }
                            }
                        }
                        ComptimeOption::None => {}
                    }
                }
                let total = plane_sum(consumed);
                if lane == 0 {
                    flags[slot] = total;
                }
            }
            ComptimeOption::None => {}
        }
        sync_plane();
        let total = plane_sum(failures);
        if lane == 0 {
            bad[slot] = total;
        }
    }
}

// Rows 0..255 hold A and 256..383 hold B. A row's four 16-byte K lines
// rotate by (row / 2) % 4 so eight consecutive rows of one line cover all
// banks; the two halves of a scale chunk swap every four rows.
#[cube]
fn fill(
    a: (&[u32], &[Vector<u8, Const<4>>]),
    b: (&[u32], &[Vector<u8, Const<4>>]),
    target: (&mut [u32], &mut [Vector<u8, Const<4>>]),
    stage: usize,
    origin: (usize, usize),
    #[comptime] depth: usize,
) {
    let (left, ls) = a;
    let (right, rs) = b;
    let (codes, scales) = target;
    let (top, first) = origin;
    let unit = ABSOLUTE_POS % 256;
    let blocks = comptime!(depth / TILE);
    let slot = stage % 3 * 384 * 16;
    #[unroll]
    for q in 0..6usize {
        let line = unit + q * 256;
        let r = line / 4;
        let c = line % 4;
        let at = slot + r * 16 + (c ^ (r / 2 % 4)) * 4;
        if comptime!(q < 4) {
            let src = ((top + r) * blocks + 2 * stage) * 8 + c * 4;
            copy_async(&left[src..src + 4], &mut codes[at..at + 4], 4u32);
        } else {
            let src = ((first + r - 256) * blocks + 2 * stage) * 8 + c * 4;
            copy_async(&right[src..src + 4], &mut codes[at..at + 4], 4u32);
        }
    }
    if stage.is_multiple_of(4) {
        let chunk = stage / 4;
        let slot = chunk % 2 * 384 * 8;
        #[unroll]
        for q in 0..3usize {
            let line = unit + q * 256;
            let r = line / 2;
            let half = line % 2;
            let at = slot + r * 8 + (half ^ (r / 4 % 2)) * 4;
            if comptime!(q < 2) {
                let src = (top + r) * blocks + 8 * chunk + 4 * half;
                copy_async(&ls[src..src + 4], &mut scales[at..at + 4], 16u32);
            } else {
                let src = (first + r - 256) * blocks + 8 * chunk + 4 * half;
                copy_async(&rs[src..src + 4], &mut scales[at..at + 4], 16u32);
            }
        }
    }
}

// One K64 step of a 128x32 warp block: eight A row groups by four B column
// groups, accumulated in step order.
#[cube]
fn multiply(
    stage: (&[u32], &[Vector<u8, Const<4>>]),
    position: (usize, usize, usize, usize),
    corner: (usize, usize),
    sums: &mut Array<f32>,
) {
    let (codes, scales) = stage;
    let (slot, s, chunk, word) = position;
    let (row, col) = corner;
    let lane = ABSOLUTE_POS % PLANE;
    let h = lane / 4;
    let t = lane % 4;
    let def = cmma::MmaDefinition::<e2m1x2, e2m1x2, f32>::new_scaled::<e4m3>(
        16usize, 8usize, 64usize, 4usize,
    );
    let codes_at = slot * 384 * 16;
    let a_line = ((2 * s + lane / 16) ^ (lane % 16 / 2 % 4)) * 4;
    let b_line = ((2 * s + lane / 8 % 2) ^ (lane % 8 / 2 % 4)) * 4;
    let scale_at = chunk * 384 * 8 + ((word / 4) ^ (h / 4 % 2)) * 4 + word % 4;
    let mut cols = Array::<Vector<e2m1x2, Const<4>>>::new(8usize);
    let mut sb = Array::<Vector<e4m3, Const<4>>>::new(4usize);
    #[unroll]
    for j in 0..4usize {
        let r = 256 + col + 8 * j;
        let start = codes_at + (r + lane % 8) * 16 + b_line;
        let frag = def.load_matrix::<u32, Const<1>>(
            &codes[start..start + 4],
            cmma::MatrixIdent::B,
            2usize,
            false,
        );
        sb[j] = Vector::<e4m3, Const<4>>::reinterpret(scales[scale_at + (r + h) * 8]);
        #[unroll]
        for k in 0..2usize {
            cols[2 * j + k] = Vector::<e2m1x2, Const<4>>::reinterpret(frag[k].extract(0usize));
        }
    }
    #[unroll]
    for m in 0..8usize {
        let r = row + 16 * m;
        let start = codes_at + (r + lane % 16) * 16 + a_line;
        let frag = def.load_matrix::<u32, Const<1>>(
            &codes[start..start + 4],
            cmma::MatrixIdent::A,
            4usize,
            false,
        );
        // Lanes 4h and 4h+1 supply the scales for rows h and h+8.
        let sa =
            Vector::<e4m3, Const<4>>::reinterpret(scales[scale_at + (r + h + 8 * (t % 2)) * 8]);
        let mut a = Array::<Vector<e2m1x2, Const<4>>>::new(4usize);
        #[unroll]
        for k in 0..4usize {
            a[k] = Vector::<e2m1x2, Const<4>>::reinterpret(frag[k].extract(0usize));
        }
        #[unroll]
        for j in 0..4usize {
            let offset = 16 * m + 4 * j;
            let mut b = Array::<Vector<e2m1x2, Const<4>>>::new(2usize);
            let mut c = Array::<Vector<f32, Const<2>>>::new(2usize);
            b[0] = cols[2 * j];
            b[1] = cols[2 * j + 1];
            #[unroll]
            for q in 0..2usize {
                let mut pair = Vector::<f32, Const<2>>::new(sums[offset + 2 * q]);
                pair.insert(1usize, sums[offset + 2 * q + 1]);
                c[q] = pair;
            }
            let d = def.execute_scaled(&a, &b, &c, sa, sb[j]);
            #[unroll]
            for q in 0..2usize {
                sums[offset + 2 * q] = d[q].extract(0usize);
                sums[offset + 2 * q + 1] = d[q].extract(1usize);
            }
        }
    }
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_merge(partials: &[f32], dw: &mut [f32], bad: &mut [u32]) {
    let cell = ABSOLUTE_POS;
    let mut sum = 0.0f32;
    for split in 0..partials.len() / dw.len() {
        sum += partials[split * dw.len() + cell];
    }
    let failed = invalid(sum);
    dw[cell] = select(failed, 0.0, sum);
    let total = count(select(failed, 1u32, 0u32), UNITS, PLANE);
    let lane = cell % PLANE;
    if lane == 0 {
        bad[cell / PLANE] = total;
    }
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_factors(left_g: &[f32], right_g: &[f32], pair: &mut [f32]) {
    let r = ABSOLUTE_POS;
    if r < left_g.len() {
        balance(
            left_g[r],
            right_g[r % right_g.len()],
            &mut pair[2 * r..2 * r + 2],
        );
    }
}

// Both g are positive normals. Redistribute only powers of two so neither
// multiply loses range that the other factor could have restored.
#[cube]
fn balance(a: f32, b: f32, pair: &mut [f32]) {
    let total = (a.to_bits() >> 23) + (b.to_bits() >> 23);
    let half = total >> 1;
    pair[0] = inverse(a, half);
    pair[1] = inverse(b, total - half);
}

#[cube]
fn inverse(g: f32, exponent: u32) -> f32 {
    return 1.0 / f32::from_bits((g.to_bits() & 0x007f_ffff) | (exponent << 23));
}

#[cube]
fn restore(sum: f32, r1: f32, r2: f32) -> f32 {
    return (sum * r1) * r2;
}

#[cube]
pub(crate) fn invalid(value: f32) -> bool {
    return (value.to_bits() & 0x7fff_ffff) >= 0x7f80_0000;
}

#[cube]
fn outer(maximum: f32) -> f32 {
    // Floor the actual divisor: a speculative divide by the predecessor overflows.
    let threshold = 2688.0f32 / f32::MAX;
    let quotient = 2688.0 / maximum.max(threshold);
    let scaled = select(maximum < threshold, f32::MAX, quotient);
    return select(maximum.to_bits() == 0, 1.0f32, scaled);
}

#[cube]
fn local_scale(maximum: f32, g: f32) -> f32 {
    return (maximum * g / 6.0).min(448.0);
}

#[cube]
fn bracket(x: f32, g: f32, s: f32, counts: &mut [u32], p: &mut [f32], i: usize) -> u32 {
    let mut lower = 0u32;
    if s > 0.0 {
        let v = x.abs() * g / s;
        counts[1] += select(v > 6.0, 1u32, 0u32);
        let z = v.min(6.0);
        let mut k = select(z < 0.5, 0u32, 1u32);
        p[i] = 2.0 * z - select(z < 0.5, 0.0, 1.0);
        if z >= 1.0 {
            // Exponent and high fraction bit give the lower code 2..7.
            // Remaining bits give the exact distance to the next level in grid units.
            let bits = z.to_bits();
            k = (bits >> 22) - 252;
            p[i] = f32::from_bits(0x3f80_0000 | ((bits & 0x003f_ffff) << 1)) - 1.0;
        }
        lower = ((x.to_bits() >> 28) & 8) | k;
    }
    return lower;
}

#[cube]
fn encode(x: f32, lower: u32, p: f32, counts: &mut [u32]) -> u32 {
    let high = p > 0.5 || (p.to_bits() == 0x3f00_0000 && lower & 1 != 0);
    let code = lower + select(high, 1u32, 0u32);
    if x.abs() > 0.0 && code & 7 == 0 {
        counts[0] += 1;
    }
    return code;
}

// Philox4x32-10. A product fits in WORD² and a key increment in 2·WORD.
#[cube]
pub(crate) fn philox(words: &mut [u64], key_lo: u64, key_hi: u64) {
    let mut k = key_lo & WORD;
    let mut l = key_hi & WORD;
    for round in 0..10u32 {
        let p = 0xd251_1f53u64 * (words[0] & WORD);
        let q = 0xcd9e_8d57u64 * (words[2] & WORD);
        words[0] = (q >> 32) ^ (words[1] & WORD) ^ k;
        words[1] = q & WORD;
        words[2] = (p >> 32) ^ (words[3] & WORD) ^ l;
        words[3] = p & WORD;
        if round < 9 {
            k = (k + 0x9e37_79b9u64) & WORD;
            l = (l + 0xbb67_ae85u64) & WORD;
        }
    }
}

// The four low-to-high words address consecutive K slots in the chosen pack.
#[cube]
fn tag(width: u32, slot: u32, matrix: u32, visit: u32, #[comptime] rotated: bool) -> u32 {
    let quartet = if comptime!(rotated) {
        (1u32 << 22) | (slot >> 2)
    } else {
        (((slot / width) << 11) | (slot % width)) >> 2
    };
    // Split the seven matrix bits around visit, XL, rotation and digit.
    return quartet
        | ((matrix & 15) << 15)
        | (visit << 19)
        | select(width >= 1024, 1u32 << 21, 0u32)
        | ((matrix >> 4) << 26)
        | select(width == 256 || width == 1024, 1u32 << 29, 0u32);
}

#[cube]
fn prefix(p: f32, word: u32) -> f32 {
    let u = f32::from_bits(0x3f80_0000 | (word >> 9)) - 1.0;
    return ((p - u) * 8_388_608.0).clamp(0.0, 1.0);
}

// `philox` on 32-bit words: each product is one 32x32->64 multiply.
#[cube]
fn philox32(words: &mut [u32], key_lo: u32, key_hi: u32) {
    let mut k = key_lo;
    let mut l = key_hi;
    for round in 0..10u32 {
        let p = u64::cast_from(words[0]) * 0xd251_1f53u64;
        let q = u64::cast_from(words[2]) * 0xcd9e_8d57u64;
        words[0] = u32::cast_from(q >> 32) ^ words[1] ^ k;
        words[1] = u32::cast_from(q);
        words[2] = u32::cast_from(p >> 32) ^ words[3] ^ l;
        words[3] = u32::cast_from(p);
        if round < 9 {
            k = u32::cast_from((u64::cast_from(k) + 0x9e37_79b9u64) & WORD);
            l = u32::cast_from((u64::cast_from(l) + 0xbb67_ae85u64) & WORD);
        }
    }
}

#[cube]
fn sample(p: &mut [f32], group: usize, width: usize, draw: &[u32], #[comptime] rotated: bool) {
    let board = group / (width * 4);
    let start = group % (width * 4) * GROUP;
    let mut words = Array::<u32>::new(4usize);
    for quartet in 0..4usize {
        let slot = u32::cast_from(start + quartet * 4);
        let base = tag(u32::cast_from(width), slot, draw[3], draw[4], rotated);
        // Seven 23-bit digits resolve even the smallest subnormal p. 0 and 1 absorb.
        for digit in 0..7u32 {
            words[0] = base | (digit << 23);
            words[1] = draw[2];
            words[2] = draw[5 + 2 * board];
            words[3] = draw[6 + 2 * board];
            philox32(words.as_mut_slice(), draw[0], draw[1]);
            let mut pending = false;
            for j in 0..4usize {
                let i = quartet * 4 + j;
                let next = prefix(p[i], words[j]);
                p[i] = next;
                pending = pending || (next > 0.0 && next < 1.0);
            }
            if !pending {
                break;
            }
        }
    }
}

#[cube]
pub(crate) fn widen(bits: u16) -> f32 {
    return f32::from_bits(u32::cast_from(bits) << 16);
}

#[cube]
fn bf16_bits(value: f32) -> u32 {
    // Canonical quiet NaN for invalid inputs. Even -MAX (0xff7f_ffff) plus
    // the largest tie-to-even bias (0x8000) fits in u32.
    let bits = select(invalid(value), 0x7fc0_0000u32, value.to_bits());
    return (bits + 0x7fff + ((bits >> 16) & 1)) >> 16;
}

#[cube]
pub(crate) fn narrow(value: f32) -> u16 {
    return u16::cast_from(bf16_bits(value));
}

// Every plane publishes its sum before any leader reads, even on invalid rows
// and tails. The same barrier publishes the maxima in ff_scan.
#[cube]
pub(crate) fn count(value: u32, #[comptime] units: usize, #[comptime] span: usize) -> u32 {
    let unit = ABSOLUTE_POS % units;
    let mut slots = Shared::<[u32]>::new_slice(units / PLANE);
    let sum = plane_sum(value);
    let lane = unit % PLANE;
    if lane == 0 {
        slots[unit / PLANE] = sum;
    }
    sync_cube();
    let start = unit / span * span;
    let mut total = 0u32;
    if unit == start {
        for i in 0..span / PLANE {
            total += slots[start / PLANE + i];
        }
    }
    return total;
}

#[cube]
fn peak(slots: &[f32]) -> f32 {
    let mut maximum = 0.0f32;
    let mut i = 0usize;
    while i < slots.len() {
        maximum = maximum.max(slots[i].abs());
        i += 1;
    }
    return maximum;
}

// A scan covers one whole weight matrix or one real board, never a batch maximum.
#[cube(launch, no_contraction)]
pub(crate) fn ff_scan(input: &[u16], g: &mut [f32], bad: &mut [u32], #[comptime] rotated: bool) {
    let unit = ABSOLUTE_POS % REDUCE;
    let groups = input.len() / g.len() / GROUP;
    let mut maximum = 0.0f32;
    let mut failures = 0u32;
    for step in 0..groups / REDUCE {
        let group = CUBE_POS * groups + step * REDUCE + unit;
        let mut values = Array::<f32>::new(GROUP);
        gather(input, group, groups / 4, values.as_mut_slice(), rotated);
        let (top, failed) = screen(values.as_mut_slice(), rotated);
        maximum = maximum.max(top);
        failures += failed;
    }
    settle(maximum, failures, g, bad, CUBE_POS, REDUCE);
}

// The peak of one group's finite values and its failures. A rotated group
// is rejected whole before any butterfly, even for a single NaN.
#[cube]
pub(crate) fn screen(values: &mut [f32], #[comptime] rotated: bool) -> (f32, u32) {
    let mut rejected = 0u32;
    if comptime!(rotated) {
        let mut j = 0usize;
        while j < GROUP {
            rejected += select(invalid(values[j]), 1u32, 0u32);
            j += 1;
        }
        if rejected == 0 {
            rotate(values);
        }
    }
    let mut maximum = 0.0f32;
    let mut failures = rejected;
    if rejected == 0 {
        let mut j = 0usize;
        while j < GROUP {
            let value = values[j];
            if invalid(value) {
                failures += 1;
            } else {
                maximum = maximum.max(value.abs());
            }
            j += 1;
        }
    }
    (maximum, failures)
}

// One board's outer scale and failures from every unit's share.
#[cube]
pub(crate) fn settle(
    maximum: f32,
    failures: u32,
    g: &mut [f32],
    bad: &mut [u32],
    board: usize,
    #[comptime] units: usize,
) {
    let (result, total) = share(maximum, failures, units);
    if UNIT_POS == 0 {
        bad[board] = total;
        g[board] = outer(select(total == 0, result, 0.0));
    }
}

// The cube's peak and failure total, valid in unit zero.
#[cube]
pub(crate) fn share(maximum: f32, failures: u32, #[comptime] units: usize) -> (f32, u32) {
    let unit = ABSOLUTE_POS % units;
    let mut maxima = Shared::<[f32]>::new_slice(units);
    maxima[unit] = maximum;
    let total = count(failures, units, units);
    let mut result = 0.0f32;
    if unit == 0 {
        result = peak(maxima.as_slice());
    }
    (result, total)
}

// One part of a weight matrix per cube: one plain group per unit.
#[cube(launch, no_contraction)]
pub(crate) fn ff_scan_parts(input: &[u16], peaks: &mut [f32], failures: &mut [u32]) {
    let mut values = Array::<f32>::new(GROUP);
    load(input, ABSOLUTE_POS * GROUP, 1usize, values.as_mut_slice());
    let (top, failed) = screen(values.as_mut_slice(), false);
    let (result, total) = share(top, failed, REDUCE);
    if UNIT_POS == 0 {
        peaks[CUBE_POS] = result;
        failures[CUBE_POS] = total;
    }
}

// One cube per board (or whole matrix) folds its equal share of the parts'
// peaks and failures into the outer scale.
#[cube(launch, no_contraction)]
pub(crate) fn ff_settle_parts(peaks: &[f32], failures: &[u32], g: &mut [f32], bad: &mut [u32]) {
    let parts = peaks.len() / g.len();
    let mut maximum = 0.0f32;
    let mut total = 0u32;
    let mut i = UNIT_POS as usize;
    while i < parts {
        maximum = maximum.max(peaks[CUBE_POS * parts + i]);
        total += failures[CUBE_POS * parts + i];
        i += REDUCE;
    }
    settle(maximum, total, g, bad, CUBE_POS, REDUCE);
}

// Fold one or two independent count fields, each bounded by 2^30 elements.
#[cube(launch, no_contraction)]
pub(crate) fn ff_totals(input: &[u32], out: &mut [u32], #[comptime] fields: usize) {
    let chunks = out.len() / fields;
    let length = input.len() / fields;
    let field = CUBE_POS / chunks;
    let chunk = CUBE_POS % chunks;
    let unit = ABSOLUTE_POS % REDUCE;
    let mut value = 0u32;
    for i in 0..16usize {
        let index = (chunk * 16 + i) * REDUCE + unit;
        if index < length {
            value += input[field * length + index];
        }
    }
    let total = count(value, REDUCE, REDUCE);
    if unit == 0 {
        out[CUBE_POS] = total;
    }
}

#[cube]
fn load(input: &[u16], start: usize, stride: usize, values: &mut [f32]) {
    let mut i = 0usize;
    while i < GROUP {
        values[i] = widen(input[start + i * stride]);
        i += 1;
    }
}

#[cube]
fn gather(
    input: &[u16],
    group: usize,
    width: usize,
    values: &mut [f32],
    #[comptime] rotated: bool,
) {
    if comptime!(rotated) {
        // Adjacent units read adjacent channels, one block of 16 squares each.
        load(
            input,
            group / width * GROUP * width + group % width,
            width,
            values,
        );
    } else {
        load(input, group * GROUP, 1usize, values);
    }
}

#[cube]
fn rotate(values: &mut [f32]) {
    // Signs belong to source slots. Scale first to avoid overflowing valid sums.
    let mut i = 0usize;
    while i < GROUP {
        values[i] *= select((0x7888usize >> i) & 1 == 0, 0.25f32, -0.25f32);
        i += 1;
    }
    #[unroll]
    for stage in 0..4usize {
        let stride = 1usize << stage;
        #[unroll]
        for pair in 0..8usize {
            let i = pair / stride * 2 * stride + pair % stride;
            let a = values[i];
            let b = values[i + stride];
            values[i] = a + b;
            values[i + stride] = a - b;
        }
    }
}

#[cube]
fn quantize(
    values: &[f32],
    maximum: f32,
    g: f32,
    lower: &mut [u32],
    p: &mut [f32],
    counts: &mut [u32],
) -> u8 {
    let scale = e4m3::cast_from(local_scale(maximum, g));
    let s = f32::cast_from(scale);
    for i in 0..GROUP {
        lower[i] = bracket(values[i], g, s, counts, p, i);
    }
    return scale.to_bits();
}

#[cube]
fn pack(
    values: &[f32],
    lower: &[u32],
    p: &[f32],
    counts: &mut [u32],
    group: usize,
    codes: &mut [u32],
) {
    for word in 0..2usize {
        let mut bits = 0u32;
        for j in 0..8usize {
            let i = word * 8 + j;
            let code = encode(values[i], lower[i], p[i], counts);
            bits |= code << (4 * u32::cast_from(j));
        }
        codes[group * 2 + word] = bits;
    }
}

// One aligned plane owns each count slot, so its lanes sum without a barrier.
#[cube]
fn publish(local: &[u32], counts: &mut [u32], plane: usize) {
    let underflow = plane_sum(local[0]);
    let clipped = plane_sum(local[1]);
    let lane = ABSOLUTE_POS % PLANE;
    if lane == 0 {
        counts[plane] = underflow;
        counts[counts.len() / 2 + plane] = clipped;
    }
}

#[cube]
fn pack_board(
    input: &[u16],
    g: &[f32],
    bad: &[u32],
    draw: &[u32],
    codes: &mut [u32],
    scales: &mut [u8],
    counts: &mut [u32],
    #[comptime] rotated: bool,
    #[comptime] gradient: bool,
) {
    let width = input.len() / g.len() / TILE;
    let unit = ABSOLUTE_POS;
    let board = unit / (4 * width);
    let valid = bad[board] == 0;
    let mut values = Array::<f32>::new(GROUP);
    if valid {
        gather(input, unit, width, values.as_mut_slice(), rotated);
    }
    pack_group(
        &mut values,
        (valid, g[board]),
        (unit, width),
        draw,
        codes,
        scales,
        counts,
        rotated,
        gradient,
    );
}

// Pack group `unit` of a board `width` wide from its 16 gathered values,
// as they read back from BF16. A plane of 32 consecutive units shares a count slot.
#[cube]
pub(crate) fn pack_group(
    values: &mut Array<f32>,
    board: (bool, f32),
    position: (usize, usize),
    draw: &[u32],
    codes: &mut [u32],
    scales: &mut [u8],
    counts: &mut [u32],
    #[comptime] rotated: bool,
    #[comptime] gradient: bool,
) {
    let (valid, g) = board;
    let (unit, width) = position;
    let group = if comptime!(rotated) {
        (unit / (4 * width) * width + unit % width) * 4 + unit / width % 4
    } else {
        unit
    };
    let mut lower = Array::<u32>::new(GROUP);
    let mut p = Array::<f32>::new(GROUP);
    let mut local = Array::<u32>::new(2usize);
    let mut byte = 0u8;
    if valid {
        if comptime!(rotated) {
            rotate(values.as_mut_slice());
        }
        byte = quantize(
            values.as_slice(),
            peak(values.as_slice()),
            g,
            lower.as_mut_slice(),
            p.as_mut_slice(),
            local.as_mut_slice(),
        );
        if comptime!(gradient) {
            sample(p.as_mut_slice(), group, width, draw, rotated);
        }
    }
    scales[group] = byte;
    pack(
        values.as_slice(),
        lower.as_slice(),
        p.as_slice(),
        local.as_mut_slice(),
        group,
        codes,
    );
    publish(local.as_slice(), counts, unit / PLANE);
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_inputs(
    input: &[u16],
    g: &[f32],
    bad: &[u32],
    codes: &mut [u32],
    scales: &mut [u8],
    counts: &mut [u32],
    #[comptime] rotated: bool,
) {
    // No draw binding for X: the fourth slice is unused at expansion time.
    pack_board(input, g, bad, bad, codes, scales, counts, rotated, false);
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_gradients(
    input: &[u16],
    g: &[f32],
    bad: &[u32],
    draw: &[u32],
    codes: &mut [u32],
    scales: &mut [u8],
    counts: &mut [u32],
    #[comptime] rotated: bool,
) {
    pack_board(input, g, bad, draw, codes, scales, counts, rotated, true);
}

#[cube(launch, no_contraction)]
pub(crate) fn ff_weights(
    input: &[u16],
    g: &[f32],
    bad: &[u32],
    codes: &mut [u32],
    scales: &mut [u8],
    transposed: &mut [u32],
    transposed_scales: &mut [u8],
    counts: &mut [u32],
    #[comptime] i: usize,
    #[comptime] o: usize,
) {
    // Two orientations read the same 16x16 square of original BF16 weights.
    let lane = ABSOLUTE_POS % PLANE;
    let tiles = i / GROUP;
    let valid = bad[0] == 0;
    let row = CUBE_POS / tiles;
    let col = CUBE_POS % tiles;
    let mut values = Array::<f32>::new(GROUP);
    let mut maximum = 0.0f32;
    if valid {
        let base = (row * i + col) * GROUP;
        let stride = select(lane < GROUP, 1usize, i);
        let offset = select(lane < GROUP, lane * i, lane % GROUP);
        load(input, base + offset, stride, values.as_mut_slice());
        maximum = peak(values.as_slice());
    }
    let mut maxima = Shared::<[f32]>::new_slice(PLANE);
    maxima[lane] = maximum;
    sync_cube();
    if lane == 0 {
        // The only reader of the original slots finishes before replacing slot zero.
        let result = peak(maxima.as_slice());
        maxima[0] = result;
    }
    sync_cube();
    let mut lower = Array::<u32>::new(GROUP);
    let mut p = Array::<f32>::new(GROUP);
    let mut local = Array::<u32>::new(2usize);
    let mut byte = 0u8;
    if valid {
        byte = quantize(
            values.as_slice(),
            maxima[0],
            g[0],
            lower.as_mut_slice(),
            p.as_mut_slice(),
            local.as_mut_slice(),
        );
    }
    if lane < GROUP {
        let group = (row * GROUP + lane) * tiles + col;
        scales[group] = byte;
        pack(
            values.as_slice(),
            lower.as_slice(),
            p.as_slice(),
            local.as_mut_slice(),
            group,
            codes,
        );
    } else {
        let group = (col * GROUP + lane % GROUP) * (o / GROUP) + row;
        transposed_scales[group] = byte;
        pack(
            values.as_slice(),
            lower.as_slice(),
            p.as_slice(),
            local.as_mut_slice(),
            group,
            transposed,
        );
        // Count W once, in its original orientation.
        local[0] = 0u32;
        local[1] = 0u32;
    }
    publish(local.as_slice(), counts, ABSOLUTE_POS / PLANE);
}

#[cfg(test)]
#[cfg(feature = "cuda")]
mod live_tests;

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "cuda")]
    use crate::test_support::compile;
    use crate::test_support::{BUFFER, setup};
    #[cfg(feature = "cuda")]
    use BufferIOAttr::{ReadOnly, WriteOnly};
    use cubecl::ir::dialect::matrix::MmaManualScaledOp;
    use cubecl::ir::prelude::Op;
    use cubecl::ir::rewrite::visit_all_ops_of_type;

    fn nearest(x: f32, g: f32, s: f32, counts: &mut [u32]) -> u32 {
        let mut p = [0.0];
        let lower = bracket(x, g, s, counts, &mut p, 0);
        return encode(x, lower, p[0], counts);
    }

    #[test]
    fn scales_and_codes() {
        for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(invalid(x), "{x}");
        }
        for bits in [0, 0x8000_0000, 0x0001_0000, 0x7f7f_0000, 0xff7f_0000] {
            assert!(!invalid(f32::from_bits(bits)), "{bits:x}");
        }
        let threshold = f32::from_bits(0x0528_0001);
        assert_eq!(outer(0.0).to_bits(), 1.0f32.to_bits());
        assert_eq!(outer(threshold.next_down()).to_bits(), f32::MAX.to_bits());
        assert_eq!(outer(threshold).to_bits(), 0x7f7f_fffe);
        let g = outer(448.0);
        for (a, byte) in [
            (1.0 / 1024.0, 0),
            (3.0 / 1024.0, 2),
            (15.0 / 1024.0, 8),
            (17.0, 88),
            (19.0, 90),
            (432.0, 126),
        ] {
            let scale = e4m3::from_f32(local_scale(a, g));
            assert_eq!(scale.to_bits(), byte, "{a}");
        }
        for (tie, lower, even) in [
            (0.25f32, 0u32, 0),
            (0.75, 1, 2),
            (1.25, 2, 2),
            (1.75, 3, 4),
            (2.5, 4, 4),
            (3.5, 5, 6),
            (5.0, 6, 6),
        ] {
            for (x, code) in [
                (tie.next_down(), lower),
                (tie, even),
                (tie.next_up(), lower.strict_add(1)),
            ] {
                assert_eq!(nearest(x, 1.0, 1.0, &mut [0; 2]), code, "{x}");
                assert_eq!(nearest(-x, 1.0, 1.0, &mut [0; 2]), code | 8, "-{x}");
            }
        }
        for (x, scale, code, counts) in [
            (0.0, 0.0, 0, [0, 0]),
            (-0.0, 16.0, 8, [0, 0]),
            (-1.0, 0.0, 0, [1, 0]),
            (-0.5, 16.0, 8, [1, 0]),
            (16.0, 16.0, 7, [0, 0]),
            (17.0, 16.0, 7, [0, 1]), // 17*6/16 = 6.375 before clipping.
        ] {
            let mut actual = [0; 2];
            assert_eq!(nearest(x, g, scale, &mut actual), code, "{x} {scale}");
            assert_eq!(actual, counts, "{x} {scale}");
        }
        // Multiplying by the rounded reciprocal of 28 would round up to the tie at 1.75.
        let g = outer(1.078_125);
        let s = e4m3::from_f32(local_scale(69.0 / 1024.0, g)).to_f32();
        assert_eq!(s.to_bits(), 28.0f32.to_bits());
        assert_eq!(nearest(161.0 / 8192.0, g, s, &mut [0; 2]), 3);
    }

    #[test]
    fn rounds_bf16_operands() {
        for (tie, lower, even) in [
            (0x3f80_8000, 0x3f80u32, 0x3f80),
            (0x3f81_8000, 0x3f81, 0x3f82),
        ] {
            let x = f32::from_bits(tie);
            for (v, code) in [
                (x.next_down(), lower),
                (x, even),
                (x.next_up(), lower.strict_add(1)),
            ] {
                assert_eq!(bf16_bits(v), code, "{v}");
                assert_eq!(bf16_bits(-v), code | 0x8000, "-{v}");
            }
        }
        // GELU and feedback at -1, 0, 1, then both sparse rows at ±257/256
        // and their unrounded skip sums (2.6875 and -1.31640625).
        for (bits, code) in [
            (0xbe22_7686, 0xbe22),
            (0xbe2a_a14d, 0xbe2b),
            (0, 0),
            (0x3f80_0000, 0x3f80),
            (0x3f57_625f, 0x3f57),
            (0x400a_aa15, 0x400b),
            (0x3f58_77d2, 0x3f58),
            (0xbe22_20ba, 0xbe22),
            (0x400a_c8df, 0x400b),
            (0xbf01_6a78, 0xbf01),
            (0x402c_0000, 0x402c),
            (0xbfa8_8000, 0xbfa8),
            (f32::MAX.to_bits(), 0x7f80),
            (0xffff_ffff, 0x7fc0),
        ] {
            assert_eq!(bf16_bits(f32::from_bits(bits)), code, "{bits:x}");
        }
    }

    #[test]
    fn restores_separately() {
        let sum = 64.0 * 2688.0 * 2688.0;
        let tiny = f32::from_bits(0x1e80_0000); // 2^-66
        let large = f32::from_bits(0x7f00_0000); // 2^127
        let small = f32::from_bits(0x0580_0000); // 2^-116
        for (a, b, subtotal, bits) in [
            (tiny, tiny, sum, f32::MIN_POSITIVE.to_bits()),
            (large, small, sum, 131_072.0f32.to_bits()),
            (large, small, 1.0 / 65_536.0, 0x3194_9b93),
            (large, large, sum, f32::INFINITY.to_bits()),
        ] {
            for (x, y) in [(a, b), (b, a)] {
                let mut pair = [0.0; 2];
                balance(outer(x), outer(y), &mut pair);
                let value = restore(subtotal, pair[0], pair[1]);
                assert_eq!(value.to_bits(), bits, "{x} {y} {subtotal}");
                assert_eq!(
                    invalid(value),
                    bits == f32::INFINITY.to_bits(),
                    "{x} {y} {subtotal}"
                );
            }
        }
    }

    #[test]
    fn rotates_square_blocks() {
        let signs = [
            1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0,
        ];
        let mut concentrated = [0.0; GROUP];
        concentrated[0] = 4.0;
        let largest = f32::from_bits(0x7f7f_0000);
        let signed = signs.map(|x| x * largest);
        let mut impulse = [0.0; GROUP];
        impulse[0] = f32::from_bits(0x0001_0000);
        for (case, mut values, expected) in [
            ("constant", [1.0; GROUP], signs),
            ("concentrated", signs, concentrated),
            ("largest", [largest; GROUP], signed),
            ("tiny", impulse, [f32::from_bits(0x0000_4000); GROUP]),
            (
                "order",
                [
                    0., 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12., 13., 14., 15.,
                ],
                [
                    0., 2., 1., -3., 8., 10., 9., -11., 4., 6., 5., -7., -12., -14., -13., 15.,
                ],
            ),
        ] {
            rotate(&mut values);
            assert_eq!(
                values.map(f32::to_bits),
                expected.map(f32::to_bits),
                "{case}"
            );
        }
        let mut overflow = signed;
        rotate(&mut overflow);
        assert!(invalid(overflow[0]));
        // At stride one the 1 is lost; summing the opposite powers first gives 1/4.
        let mut cancellation = [0.0; GROUP];
        cancellation[0] = 33_554_432.0;
        cancellation[1] = 1.0;
        cancellation[2] = -33_554_432.0;
        rotate(&mut cancellation);
        assert_eq!(cancellation[0].to_bits(), 0);
    }

    #[test]
    fn replays_gradient_draws() {
        // Random123 v1.14.0 philox4x32 10, then first and last dW quartets.
        for (counter, key, expected) in [
            (
                [0; 4],
                [0; 2],
                [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8],
            ),
            (
                [WORD; 4],
                [WORD; 2],
                [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd],
            ),
            (
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
                [0xa409_3822, 0x299f_31d0],
                [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1],
            ),
            (
                [u64::from(tag(512, 0, 0, 0, true)), 0, 0, 0],
                [0; 2],
                [0xafe7_44ba, 0x321a_fe1f, 0x89b7_0e82, 0xc044_4372],
            ),
            (
                [u64::from(tag(512, 32_764, 2, 2, true)), 1, 0x7fff, 0],
                [11, 22],
                [0x53e9_c0ba, 0x899b_6506, 0xc922_cb3b, 0xd7f2_8924],
            ),
            (
                [
                    u64::from(tag(2048, 131_068, 10, 3, true)),
                    WORD,
                    0x1234_5678,
                    0x9abc_def0,
                ],
                [1, 2],
                [0x46a2_caca, 0xda54_b811, 0xc824_5eb1, 0x45c3_20b6],
            ),
        ] {
            let mut words = counter;
            philox(&mut words, key[0], key[1]);
            assert_eq!(words, expected, "{counter:x?} {key:x?}");
        }
        for (width, slot, matrix, visit, expected) in [
            (1024, 0, 2, 0, 0x2021_0000),
            (1024, 0, 18, 0, 0x2421_0000),
            (1024, 0, 18, 1, 0x2429_0000),
            (256, 16_380, 17, 2, 0x2410_fe3f),
        ] {
            assert_eq!(
                tag(width, slot, matrix, visit, false),
                expected,
                "{width} {slot} {matrix} {visit}"
            );
        }
        for (slot, bits, high) in [(0, 0x3ecc_4fd2, false), (4, 0x3f78_e4cd, true)] {
            let base = tag(512, slot, 0, 0, false);
            let mut p = f32::from_bits(bits);
            for digit in 0..2 {
                let mut words = [u64::from(base | (digit << 23)), 0, 0, 0];
                philox(&mut words, 0, 0);
                p = prefix(p, u32::try_from(words[0]).unwrap());
                if digit == 0 {
                    assert_eq!(p.to_bits(), 0.5f32.to_bits(), "{slot}");
                }
            }
            assert_eq!(p > 0.5, high, "{slot}");
        }
        let mut p = f32::from_bits(1);
        for _ in 0..6 {
            p = prefix(p, 0);
        }
        assert_eq!(prefix(p, 0).to_bits(), 1.0f32.to_bits());
        assert_eq!(prefix(p, 0x0020_0000).to_bits(), 0);

        for (rotated, expected) in [(false, 32_780), (true, 32_813)] {
            let mut promotions = 0u32;
            for occurrence in 0..16_384u64 {
                let mut words = [u64::from(tag(512, 0, 0, 0, rotated)), 0, occurrence, 0];
                philox(&mut words, 0, 0);
                for word in words {
                    let p = prefix(0.5, u32::try_from(word).unwrap());
                    promotions = promotions.strict_add(u32::from(p > 0.5));
                }
            }
            assert_eq!(promotions, expected, "rotated={rotated}");
        }
    }

    // Each rectangular Y also covers dX for the opposite projection.
    const PRODUCTS: [(usize, usize, usize); 12] = [
        (256, 512, 0),
        (1024, 2048, 0),
        (512, 256, 0),
        (2048, 1024, 0),
        (256, 256, 0),
        (64, 256, 256),
        (64, 256, 512),
        (64, 512, 256),
        (1024, 1024, 0),
        (64, 1024, 1024),
        (64, 1024, 2048),
        (64, 2048, 1024),
    ];

    fn product(depth: usize, n: usize, rows: usize) -> KernelDefinition {
        let (settings, device, target) = setup(128);
        let kernel = ff_product::FfProduct::new(
            settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
            depth, n, rows,
        );
        return define_kernel(&kernel).unwrap();
    }

    #[test]
    fn expands_products() {
        for (depth, n, rows) in PRODUCTS {
            let scope = product(depth, n, rows).body;
            let errors = scope.pop_errors();
            assert!(errors.is_empty(), "{depth} {n} {rows}: {errors:?}");
            let module = scope.state().module.get_operation();
            let mut found = false;
            visit_all_ops_of_type::<MmaManualScaledOp, _>(
                scope.ctx(),
                &mut found,
                module,
                |ctx, f, op| {
                    let shape = op.shape(ctx);
                    assert_eq!(
                        (shape.m, shape.n, shape.k, op.scales_factor(ctx).0),
                        (16, 8, 64, 4)
                    );
                    *f = true;
                },
            );
            assert!(found, "{depth} {n} {rows}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_products_to_sm120() {
        for (depth, n, rows_fast) in [(1024, 2048, true), (2048, 1024, false)] {
            let (settings, device, target) = setup(256);
            let kernel = ff_tiled::FfTiled::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
                depth, n, rows_fast,
            );
            println!("ff_tiled depth={depth} n={n} rows_fast={rows_fast}");
            compile(
                define_kernel(&kernel).unwrap(),
                &[
                    ReadOnly, ReadOnly, ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly,
                ],
            );
        }
        for (depth, n, rows) in PRODUCTS {
            println!("ff_product depth={depth} n={n} rows={rows}");
            compile(
                product(depth, n, rows),
                &[
                    ReadOnly, ReadOnly, ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly,
                ],
            );
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn lowers_packs_to_sm120() {
        let one_input = [ReadOnly, WriteOnly, WriteOnly];
        for rotated in [false, true] {
            let (settings, device, target) = setup(256);
            let scan =
                ff_scan::FfScan::new(settings, device, target, BUFFER, BUFFER, BUFFER, rotated);
            println!("ff_scan rotated={rotated}");
            compile(define_kernel(&scan).unwrap(), &one_input);

            let (settings, device, target) = setup(128);
            let inputs = ff_inputs::FfInputs::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, rotated,
            );
            println!("ff_inputs rotated={rotated}");
            compile(
                define_kernel(&inputs).unwrap(),
                &[
                    ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly,
                ],
            );

            let (settings, device, target) = setup(128);
            let gradients = ff_gradients::FfGradients::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
                rotated,
            );
            println!("ff_gradients rotated={rotated}");
            compile(
                define_kernel(&gradients).unwrap(),
                &[
                    ReadOnly, ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly,
                ],
            );
        }
        for (i, o) in [
            (256, 256),
            (256, 512),
            (512, 256),
            (1024, 1024),
            (1024, 2048),
            (2048, 1024),
        ] {
            let (settings, device, target) = setup(32);
            let weights = ff_weights::FfWeights::new(
                settings, device, target, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER, BUFFER,
                BUFFER, i, o,
            );
            println!("ff_weights i={i} o={o}");
            compile(
                define_kernel(&weights).unwrap(),
                &[
                    ReadOnly, ReadOnly, ReadOnly, WriteOnly, WriteOnly, WriteOnly, WriteOnly,
                    WriteOnly,
                ],
            );
        }
        let (settings, device, target) = setup(128);
        let merge = ff_merge::FfMerge::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(define_kernel(&merge).unwrap(), &one_input);
        let (settings, device, target) = setup(128);
        let factors = ff_factors::FfFactors::new(settings, device, target, BUFFER, BUFFER, BUFFER);
        compile(
            define_kernel(&factors).unwrap(),
            &[ReadOnly, ReadOnly, WriteOnly],
        );
        for fields in [1, 2] {
            let (settings, device, target) = setup(256);
            let totals = ff_totals::FfTotals::new(settings, device, target, BUFFER, BUFFER, fields);
            println!("ff_totals fields={fields}");
            compile(define_kernel(&totals).unwrap(), &[ReadOnly, WriteOnly]);
        }
    }
}
