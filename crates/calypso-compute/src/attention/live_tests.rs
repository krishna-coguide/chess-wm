use super::*;
use crate::expansion::{ff_scan, ff_settle_parts};
use crate::position::{attn_rotate, attn_tag, attn_tags};
use crate::test_support::{self, Trial, arg, grid};
use cubecl::std::tensor::TensorHandle;

#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn attention_on_sm120() {
    test_support::on_cuda(|client| {
        assert_eq!(client.properties().identity.fingerprint, "ptx_sm120");
        pilot_board(client.clone());
        pilot_square(client.clone());
        flash_scans(client.clone());
        pilot_cross(client);
    });
}

fn exact(name: &str, values: &[f32], expected: impl Fn(usize) -> f32) {
    for (i, &value) in (0usize..).zip(values) {
        let target = expected(i);
        if target.abs().to_bits() == 0 {
            assert_eq!(value.abs().to_bits(), 0, "{name}[{i}]");
        } else {
            assert_eq!(value.to_bits(), target.to_bits(), "{name}[{i}]");
        }
    }
}

fn pilot_board(client: Client) {
    const D: usize = 256;
    const N: usize = KEYS * D;
    const ROWS: usize = KEYS * 4;
    const SHIFTS: usize = 4 * OFFSETS;
    const LAST: usize = 63 * D;
    let mut trial = Trial::new(client.clone());
    let units = CubeDim::new_1d(64);
    let layout = trial.upload(vec![4u32]);
    // Head zero: a1 Q=(0,1), dY=(1,0); h8 K=(1,8), V=(1,0).
    let mut q = vec![0u16; N];
    q[1] = 0x3f80;
    let mut k = vec![0u16; N];
    k[LAST] = 0x3f80;
    k[LAST + 1] = 0x4100;
    let mut v = vec![0u16; N];
    v[LAST] = 0x3f80;
    let mut dy = vec![0u16; N];
    dy[0] = 0x3f80;
    let [q, k, v, dy] = [q, k, v, dy].map(|values| trial.upload(values));
    let [a, ds] = [(); 2].map(|()| trial.upload(vec![f32::NAN; ROWS * KEYS]));
    let [bq, bz] = [(); 2].map(|()| trial.status(ROWS, 1, 1));
    trial.wait();
    for (left, right, out, bad) in [(&q, &k, &a, &bq), (&dy, &v, &ds, &bz)] {
        attn_dot::launch(
            &client,
            grid(ROWS / 64),
            units,
            arg(&layout),
            arg(left),
            arg(right),
            arg(out),
            arg(bad),
        );
    }
    trial.check_status(false);
    for (name, tensor, corner) in [("QK", &a, 8.0), ("Z", &ds, 1.0)] {
        exact(name, &trial.read(tensor), |i| {
            if i == 63 { corner } else { 0.0 }
        });
    }

    // Map kernels normalize scores elsewhere; this is the shifted softmax.
    let a = trial.upload(vec![1.0f32 / 64.0; ROWS * KEYS]);
    let bs = trial.status(ROWS, 1, 1);
    let [y, dq] = [(); 2].map(|()| trial.upload(vec![f32::NAN; N]));
    let [dv, dk] = [(); 2].map(|()| trial.upload(vec![0.0f32; N]));
    let [by, bq, bv, bk] = [(); 4].map(|()| trial.status(N, 1, 1));
    let grad = trial.upload(vec![0.0f32; SHIFTS]);
    let bg = trial.status(SHIFTS, 1, 1);
    trial.wait();
    attn_backward::launch(
        &client,
        grid(ROWS / 64),
        units,
        arg(&layout),
        arg(&a),
        arg(&ds),
        arg(&bs),
    );
    // One board is one stripe.
    attn_shift::launch(&client, grid(SHIFTS), units, arg(&ds), arg(&grad), arg(&bg));
    for (scaled, weights, right, out, bad, left, total, status) in [
        (false, &a, &v, &y, &by, &dy, &dv, &bv),
        (true, &ds, &k, &dq, &bq, &q, &dk, &bk),
    ] {
        attn_read::launch(
            &client,
            grid(N / 64),
            units,
            arg(&layout),
            arg(weights),
            arg(right),
            arg(out),
            arg(bad),
            scaled,
        );
        attn_keys::launch(
            &client,
            grid(N / 64),
            units,
            arg(&layout),
            arg(weights),
            arg(left),
            arg(total),
            arg(status),
            scaled,
        );
    }
    trial.check_status(false);

    // Only a1 has nonzero mean Z (1/64). Every resulting coefficient fits
    // BF16; all products and sums are exact.
    let corner = 63.0 / 4096.0;
    let other = -1.0 / 4096.0;
    exact("dS", &trial.read(&ds), |i| match i {
        63 => corner,
        i if i < 63 => other,
        _ => 0.0,
    });
    for (name, tensor) in [("Y", &y), ("dV", &dv)] {
        exact(name, &trial.read(tensor), |i| {
            if i.is_multiple_of(D) { 1.0 / 64.0 } else { 0.0 }
        });
    }
    exact("dQ", &trial.read(&dq), |i| match i {
        0 => corner / 8.0,
        1 => corner,
        _ => 0.0,
    });
    exact("dK", &trial.read(&dk), |i| {
        if i == LAST + 1 {
            corner / 8.0
        } else if i % D == 1 {
            other / 8.0
        } else {
            0.0
        }
    });
    exact("shift", &trial.read(&grad), |i| {
        if i == 224 {
            corner
        } else if (7..15).contains(&(i / 15)) && i % 15 >= 7 {
            other
        } else {
            0.0
        }
    });
    println!("Pilot board: checked scores, reads and feedback");
}

// The pilot_board inputs on each of three boards. Two stripes put boards 0
// and 2 in one cube per head and leave board 1 alone in the other. A map's
// -2 at a1-h8 takes over the shift's -1 there; Pilot has one bank. A route
// also adds X = 1 at a1-h8 before the softmax reverse, doubling dS, and
// GC = 2/4096 at a1-f1 after it, cancelling dS there. The prepare block's
// H = 1/64 at a1-h8 centers to the same dS, doubling it; its map is zero in
// head 0 and BF16 tanh of the centered scores on the a1 row of head 1,
// whose shift 32/63 at a1-h8 centers to 1/2 and -1/126 elsewhere.
fn pilot_square(client: Client) {
    const D: usize = 256;
    const N: usize = KEYS * D;
    const BOARDS: usize = 3;
    const STRIPES: usize = 2;
    const SHIFTS: usize = 4 * OFFSETS;
    const LAST: usize = 63 * D;
    let boards = |cells: &[(usize, u16)]| {
        let mut values = vec![0u16; BOARDS * N];
        for board in 0..BOARDS {
            for &(i, bits) in cells {
                values[board * N + i] = bits;
            }
        }
        return values;
    };
    let wide = |cells: &[(usize, f32)]| {
        let mut values = vec![0.0f32; BOARDS * N];
        for board in 0..BOARDS {
            for &(i, value) in cells {
                values[board * N + i] = value;
            }
        }
        return values;
    };
    for (mapped, route, prepare) in [
        (false, false, false),
        (true, false, false),
        (true, true, false),
        (false, false, true),
    ] {
        let mut trial = Trial::new(client.clone());
        let units = CubeDim::new_1d(128);
        let cubes = grid(4 * STRIPES);
        let q = boards(&[(1, 0x3f80)]);
        let k = boards(&[(LAST, 0x3f80), (LAST + 1, 0x4100)]);
        let v = boards(&[(LAST, 0x3f80)]);
        let dy = boards(&[(0, 0x3f80)]);
        let map = boards(&[(63, 0xc000)]);
        let [q, k, v, dy, map] = [q, k, v, dy, map].map(|values| trial.upload(values));
        let x = trial.upload(wide(&[(63, 1.0)]));
        let gc = trial.upload(wide(&[(5, 2.0 / 4096.0)]));
        let h = trial.upload(wide(&[(63, 1.0 / 64.0)]));
        let mut shift = vec![0.0f32; SHIFTS];
        if !mapped {
            shift[224] = -1.0;
        }
        if prepare {
            shift[OFFSETS + 224] = 32.0 / 63.0;
        }
        let shift = trial.upload(shift);
        let [y, dq, dk, dv, saved] = [(); 5].map(|()| trial.upload(vec![0x7fc0u16; BOARDS * N]));
        let [parts, ds, sc, a] =
            [STRIPES, BOARDS, BOARDS, BOARDS].map(|n| trial.upload(vec![f32::NAN; n * N]));
        let grad = trial.upload(vec![0.0f32; SHIFTS]);
        let [by, bd] = [(); 2].map(|()| trial.status(4 * STRIPES, 1, 1));
        let qk = trial.upload(vec![0.0f32; 4 * STRIPES]);
        let [fp, bp] = [2, 6].map(|scans| trial.upload(vec![f32::NAN; scans * 4 * BOARDS]));
        let [ff, bf] = [2, 6].map(|scans| trial.upload(vec![7u32; scans * 4 * BOARDS]));
        let bg = trial.status(SHIFTS, 1, 1);
        trial.wait();
        if prepare {
            square::attn_square_prepare::launch(
                &client,
                cubes.clone(),
                units,
                arg(&q),
                arg(&k),
                arg(&v),
                arg(&shift),
                arg(&saved),
                arg(&y),
                arg(&fp),
                arg(&ff),
                arg(&by),
            );
            square::attn_square_prepare_backward::launch(
                &client,
                cubes,
                units,
                arg(&q),
                arg(&k),
                arg(&v),
                arg(&shift),
                arg(&h),
                arg(&dy),
                arg(&dq),
                arg(&dk),
                arg(&dv),
                arg(&parts),
                arg(&bp),
                arg(&bf),
                arg(&bd),
            );
        } else if route {
            square::attn_square_route::launch(
                &client,
                cubes.clone(),
                units,
                arg(&q),
                arg(&k),
                arg(&v),
                arg(&shift),
                arg(&map),
                arg(&saved),
                arg(&sc),
                arg(&a),
                arg(&y),
                arg(&fp),
                arg(&ff),
                arg(&by),
                arg(&qk),
                0,
                false,
            );
            square::attn_square_route_backward::launch(
                &client,
                cubes,
                units,
                arg(&q),
                arg(&k),
                arg(&v),
                arg(&shift),
                arg(&saved),
                arg(&x),
                arg(&gc),
                arg(&dy),
                arg(&dq),
                arg(&dk),
                arg(&dv),
                arg(&parts),
                arg(&ds),
                arg(&bp),
                arg(&bf),
                arg(&bd),
                0,
            );
        } else if mapped {
            square::attn_square_map::launch(
                &client,
                cubes.clone(),
                units,
                arg(&q),
                arg(&k),
                arg(&v),
                arg(&shift),
                arg(&map),
                arg(&saved),
                arg(&y),
                arg(&fp),
                arg(&ff),
                arg(&by),
                arg(&qk),
                0,
                false,
            );
            square::attn_square_map_backward::launch(
                &client,
                cubes,
                units,
                arg(&q),
                arg(&k),
                arg(&v),
                arg(&shift),
                arg(&saved),
                arg(&dy),
                arg(&dq),
                arg(&dk),
                arg(&dv),
                arg(&parts),
                arg(&ds),
                arg(&bp),
                arg(&bf),
                arg(&bd),
                0,
            );
        } else {
            square::attn_square::launch(
                &client,
                cubes.clone(),
                units,
                arg(&q),
                arg(&k),
                arg(&v),
                arg(&shift),
                arg(&y),
                arg(&fp),
                arg(&ff),
                arg(&by),
            );
            square::attn_square_backward::launch(
                &client,
                cubes,
                units,
                arg(&q),
                arg(&k),
                arg(&v),
                arg(&shift),
                arg(&dy),
                arg(&dq),
                arg(&dk),
                arg(&dv),
                arg(&parts),
                arg(&bp),
                arg(&bf),
                arg(&bd),
            );
        }
        attn_shift::launch(
            &client,
            grid(SHIFTS),
            CubeDim::new_1d(64),
            arg(&parts),
            arg(&grad),
            arg(&bg),
        );
        trial.check_status(false);
        same_scans(&client, &mut trial, &[&y], &fp, &ff, BOARDS);
        same_scans(&client, &mut trial, &[&dq, &dk, &dv], &bp, &bf, BOARDS);

        // The bias cancels 8/8, so A is 1/64 as in pilot_board. Same values
        // on every board; the shift gradient adds all three.
        let scale = if route || prepare { 2.0 } else { 1.0 };
        let corner = scale * 63.0 / 4096.0;
        let other = -scale / 4096.0;
        let read = |tensor| {
            return trial
                .read::<u16>(tensor)
                .into_iter()
                .map(|bits| f32::from_bits(u32::from(bits) << 16))
                .collect::<Vec<_>>();
        };
        for (name, tensor) in [("Y", &y), ("dV", &dv)] {
            exact(name, &read(tensor), |i| {
                if i.is_multiple_of(D) { 1.0 / 64.0 } else { 0.0 }
            });
        }
        exact("dQ", &read(&dq), |i| match i % N {
            0 => corner / 8.0,
            1 => corner,
            _ => 0.0,
        });
        exact("dK", &read(&dk), |i| {
            if i % N == LAST + 1 {
                corner / 8.0
            } else if route && i % N == 5 * D + 1 {
                0.0
            } else if i % D == 1 {
                other / 8.0
            } else {
                0.0
            }
        });
        // a1-f1 is offset (7, 12).
        exact("shift", &trial.read(&grad), |i| {
            if i == 224 {
                3.0 * corner
            } else if route && i == 117 {
                0.0
            } else if (7..15).contains(&(i / 15)) && i % 15 >= 7 {
                3.0 * other
            } else {
                0.0
            }
        });
        if mapped {
            exact(
                "saved",
                &read(&saved),
                |i| if i % N == 63 { -2.0 } else { 0.0 },
            );
            exact("dS", &trial.read(&ds), |i| match i % N {
                63 => corner,
                i if i < 63 => other,
                _ => 0.0,
            });
        }
        if prepare {
            exact("map", &read(&saved), |i| match i % N {
                127 => 237.0 / 512.0,
                64..127 => -65.0 / 8192.0,
                _ => 0.0,
            });
        }
        if route {
            // Fresh a1 scores are 1 at h8 and 0 elsewhere: mean 1/64.
            exact("SC", &trial.read(&sc), |i| match i % N {
                63 => 63.0 / 64.0,
                i if i < 63 => -1.0 / 64.0,
                _ => 0.0,
            });
            exact("A", &trial.read(&a), |_| 1.0 / 64.0);
        }
    }

    // Scores of 1e38 are finite, but their row sum is not: the map would be
    // tanh(-inf) everywhere, so every unit of every cube reports.
    let mut trial = Trial::new(client.clone());
    let zeros = trial.upload(vec![0u16; BOARDS * N]);
    let shift = trial.upload(vec![1e38f32; SHIFTS]);
    let [map, y] = [(); 2].map(|()| trial.upload(vec![0u16; BOARDS * N]));
    let bad = trial.upload(vec![0u32; 4 * STRIPES]);
    let peaks = trial.upload(vec![0.0f32; 2 * 4 * BOARDS]);
    let failures = trial.upload(vec![0u32; 2 * 4 * BOARDS]);
    trial.wait();
    square::attn_square_prepare::launch(
        &client,
        grid(4 * STRIPES),
        CubeDim::new_1d(128),
        arg(&zeros),
        arg(&zeros),
        arg(&zeros),
        arg(&shift),
        arg(&map),
        arg(&y),
        arg(&peaks),
        arg(&failures),
        arg(&bad),
    );
    trial.wait();
    assert_eq!(trial.read::<u32>(&bad), vec![128u32; 4 * STRIPES]);
    println!("Pilot square: checked three boards in two stripes, with a map, a route and prepare");
}

// Each scan the flash kernels leave in parts, settled per board, equals
// `ff_scan` of the BF16 values they stored: plain, then rotated, per tensor.
fn same_scans(
    client: &Client,
    trial: &mut Trial,
    stored: &[&TensorHandle],
    peaks: &TensorHandle,
    failures: &TensorHandle,
    boards: usize,
) {
    let reduce = CubeDim::new_1d(256);
    let peaks = trial.read::<f32>(peaks);
    let failures = trial.read::<u32>(failures);
    let parts = peaks.len() / (2 * stored.len());
    for (scan, rotated) in (0..2 * stored.len()).zip([false, true].into_iter().cycle()) {
        let slab = scan * parts..(scan + 1) * parts;
        let p = trial.upload(peaks[slab.clone()].to_vec());
        let f = trial.upload(failures[slab].to_vec());
        let [want, got] = [(); 2].map(|()| {
            (
                trial.upload(vec![f32::NAN; boards]),
                trial.upload(vec![7u32; boards]),
            )
        });
        trial.wait();
        ff_scan::launch(
            client,
            grid(boards),
            reduce,
            arg(stored[scan / 2]),
            arg(&want.0),
            arg(&want.1),
            rotated,
        );
        ff_settle_parts::launch(
            client,
            grid(boards),
            reduce,
            arg(&p),
            arg(&f),
            arg(&got.0),
            arg(&got.1),
        );
        trial.wait();
        let [want_g, got_g] = [&want.0, &got.0].map(|g| {
            trial
                .read::<f32>(g)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        });
        assert_eq!(got_g, want_g, "scale, scan {scan}");
        assert_eq!(
            trial.read::<u32>(&got.1),
            trial.read::<u32>(&want.1),
            "failures, scan {scan}"
        );
    }
}

// Scans of busy outputs. Board 1 has a NaN in V's head 1. Board 2 has
// eightfold Q and K, so each row nearly picks one key, and V up to 3e38: its
// Y keeps the spread and some rotated groups overflow. Exact BF16 sixteenths
// elsewhere.
fn flash_scans(client: Client) {
    const D: usize = 256;
    const N: usize = KEYS * D;
    const BOARDS: usize = 3;
    const STRIPES: usize = 2;
    let values = |stream: usize| {
        let mut values: Vec<f32> = (0..BOARDS * N)
            .map(|i| {
                let word = (i ^ stream.strict_mul(0x9e37)).wrapping_mul(2_654_435_761) >> 7;
                (word % 33) as f32 / 16.0 - 1.0
            })
            .collect();
        let scale = match stream {
            1 | 2 => 8.0,
            3 => 3e38,
            _ => 1.0,
        };
        values[2 * N..].iter_mut().for_each(|x| *x *= scale);
        if stream == 3 {
            values[N + 9 * D + 70] = f32::NAN;
        }
        return values
            .into_iter()
            .map(|v| u16::try_from(v.to_bits() >> 16).unwrap())
            .collect::<Vec<_>>();
    };
    let mut trial = Trial::new(client.clone());
    let [q, k, v, dy] = [1, 2, 3, 4].map(|stream| trial.upload(values(stream)));
    let shift = trial.upload(vec![0.0f32; 4 * OFFSETS]);
    let [y, dq, dk, dv] = [(); 4].map(|()| trial.upload(vec![0u16; BOARDS * N]));
    let parts = trial.upload(vec![0.0f32; STRIPES * N]);
    let [fp, bp] = [2, 6].map(|scans| trial.upload(vec![f32::NAN; scans * 4 * BOARDS]));
    let [ff, bf] = [2, 6].map(|scans| trial.upload(vec![7u32; scans * 4 * BOARDS]));
    let [by, bd] = [(); 2].map(|()| trial.upload(vec![0u32; 4 * STRIPES]));
    trial.wait();
    let units = CubeDim::new_1d(128);
    square::attn_square::launch(
        &client,
        grid(4 * STRIPES),
        units,
        arg(&q),
        arg(&k),
        arg(&v),
        arg(&shift),
        arg(&y),
        arg(&fp),
        arg(&ff),
        arg(&by),
    );
    square::attn_square_backward::launch(
        &client,
        grid(4 * STRIPES),
        units,
        arg(&q),
        arg(&k),
        arg(&v),
        arg(&shift),
        arg(&dy),
        arg(&dq),
        arg(&dk),
        arg(&dv),
        arg(&parts),
        arg(&bp),
        arg(&bf),
        arg(&bd),
    );
    trial.wait();
    // Parts are [scan, board, head]. The NaN fails Y's plain scan in board
    // 1 head 1; board 2 overflows some rotated groups of Y.
    let failures = trial.read::<u32>(&ff);
    assert!(failures[4 + 1] > 0, "{failures:?}");
    assert!(failures[12 + 8..].iter().any(|&f| f > 0), "{failures:?}");
    same_scans(&client, &mut trial, &[&y], &fp, &ff, BOARDS);
    same_scans(&client, &mut trial, &[&dq, &dk, &dv], &bp, &bf, BOARDS);
    println!("Flash scans: checked plain and rotated scans of Y, dQ, dK and dV");
}

fn pilot_cross(client: Client) {
    const H: usize = 128;
    const N: usize = KEYS * H;
    const ROWS: usize = KEYS * 2;
    const BLACK: usize = 4 * H + 64;
    const TAG: usize = 60 * H + 64;
    let mut trial = Trial::new(client.clone());
    let units = CubeDim::new_1d(64);
    // Games [0,1), [1,4). Slot 2 is Black, one ply into the second game.
    let layout = trial.upload(vec![2u32, 64, 2, 1, 0, 0, 1, 1, 4, 1, 4, 1, 4]);
    let absolute = trial.upload((0u32..64).map(|square| square ^ 56u32).collect());
    let mut tags = vec![0.0f32; N];
    tags[TAG] = 0.25;
    let mut q = vec![0.0f32; N];
    q[BLACK] = 0.75;
    let mut dq = vec![0.0f32; N];
    dq[BLACK + 1] = 1.0;
    let [tags, q, dq] = [tags, q, dq].map(|values| trial.upload(values));
    let dtags = trial.upload(vec![f32::NAN; N]);
    let [bt, bf, bi, bg] = [N, N / 2, N / 2, N].map(|n| trial.status(n, 1, 1));
    trial.wait();
    attn_tag::launch(
        &client,
        grid(N / 64),
        units,
        arg(&absolute),
        arg(&tags),
        arg(&q),
        arg(&bt),
    );
    for (x, bad, inverse) in [(&q, &bf, false), (&dq, &bi, true)] {
        attn_rotate::launch(
            &client,
            grid(N / 2 / 64),
            units,
            arg(&layout),
            arg(x),
            arg(bad),
            inverse,
        );
    }
    attn_tags::launch(
        &client,
        grid(N / 64),
        units,
        arg(&absolute),
        arg(&dq),
        arg(&dtags),
        arg(&bg),
    );
    trial.check_status(false);
    // First pair of the second head, angle ±1. Allow 1e-6 absolute at
    // unit scale for FP32 power, multiplication and trig rounding.
    let cos = 0.540_302_3;
    let sin = 0.841_471;
    for (name, tensor, cell, x, y) in [
        ("Q", &q, BLACK, cos, sin),
        ("dQ", &dq, BLACK, sin, cos),
        ("dTags", &dtags, TAG, sin, cos),
    ] {
        for (i, value) in (0usize..).zip(trial.read::<f32>(tensor)) {
            if i == cell {
                assert!((value - x).abs() <= 1e-6, "{name}[{i}]");
            } else if i == cell.strict_add(1) {
                assert!((value - y).abs() <= 1e-6, "{name}[{i}]");
            } else {
                assert_eq!(value.abs().to_bits(), 0, "{name}[{i}]");
            }
        }
    }

    // Independent BF16 inputs: last square's Q and dY are both a unit
    // impulse in head zero. Poison the other game and the future slot.
    let mut impulse = vec![0u16; N];
    impulse[63 * H] = 0x3f80;
    let impulse = trial.upload(impulse);
    let mut k = vec![0u16; 4 * H];
    k[0] = 0x7fc0;
    k[H] = 0x4100;
    k[3 * H] = 0x7fc0;
    let k = trial.upload(k);
    let a = trial.upload(vec![f32::NAN; 2 * ROWS]);
    let bad = trial.status(ROWS, 1, 1);
    trial.wait();
    attn_dot::launch(
        &client,
        grid(ROWS / 64),
        units,
        arg(&layout),
        arg(&impulse),
        arg(&k),
        arg(&a),
        arg(&bad),
    );
    trial.check_status(false);
    exact("cross QK", &trial.read(&a), |i| {
        if i == 63 * 4 { 8.0 } else { 0.0 }
    });

    let mut prior = vec![0.0f32; 4 * H];
    prior[0] = 1.0;
    prior[H] = 1.0;
    let dv = trial.upload(prior);
    let [ba, bv] = [ROWS, 4 * H].map(|n| trial.status(n, 1, 1));
    trial.wait();
    attn_history::launch(
        &client,
        grid(ROWS / 64),
        units,
        arg(&layout),
        arg(&a),
        arg(&ba),
    );
    attn_keys::launch(
        &client,
        grid(4 * H / 64),
        units,
        arg(&layout),
        arg(&a),
        arg(&impulse),
        arg(&dv),
        arg(&bv),
        false,
    );
    trial.check_status(false);
    // Scores (1,0): one exp(-1), addition and division at unit scale.
    // Both probabilities are safely inside their BF16 rounding intervals.
    for (i, row) in (0usize..).zip(trial.read::<f32>(&a).chunks(2)) {
        if i == 63 * 2 {
            assert!((row[0] - 0.731_058_6).abs() <= 1e-6);
            assert!((row[1] - 0.268_941_43).abs() <= 1e-6);
        } else {
            assert_eq!(row[0].to_bits(), 0.5f32.to_bits(), "row {i}");
            assert_eq!(row[1].to_bits(), 0.5f32.to_bits(), "row {i}");
        }
    }
    exact("cross dV", &trial.read(&dv), |i| match i {
        0 => 1.0,
        H => 1.0 + 187.0 / 256.0,
        i if i == 2 * H => 69.0 / 256.0,
        _ => 0.0,
    });
    println!("Pilot cross: checked tags, rotations, prefix and carried feedback");
}
