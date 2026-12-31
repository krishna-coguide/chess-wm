use super::*;
use crate::rows::{
    GAIN_LANES, ff_cast, ff_gain_total, ff_gelu, ff_gelu_backward, ff_norm, ff_norm_backward,
    ff_norm_gain, ff_skip,
};
use crate::test_support::{self, Trial, arg, grid};
use crate::wide::test_support::ff_wide;
use crate::wide::{
    ff_wide_cast, ff_wide_gelu, ff_wide_reverse, ff_wide_skip, ff_wide_staged, ff_wide_sum,
};
use cubecl::e2m1;
use cubecl::features::ScaledMmaConfig;
use cubecl::std::tensor::TensorHandle;

#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn pilot_on_sm120() {
    test_support::on_cuda(|client| qualify(client, 256, 512));
}

#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn xl_on_sm120() {
    test_support::on_cuda(|client| qualify(client, 1024, 2048));
}

#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn feedforward_on_sm120() {
    test_support::on_cuda(|client| {
        qualify(client.clone(), 512, 256);
        pilot_time(client);
    });
}

// Each fused epilogue against ff_tiled and the kernels it replaces: outputs,
// product statuses and scans bit for bit, consumer failures in total.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn fused_tiles_on_sm120() {
    use crate::rows::{
        ff_cast, ff_gelu, ff_gelu_backward, ff_gelu_backward_scanned, ff_gelu_scanned, ff_skip,
    };
    test_support::on_cuda(|client| {
        assert!(client.properties().hardware.max_shared_memory_size >= TILED_SHARED);
        let words = |count: usize, stream: u64| -> Vec<u32> {
            (0..count)
                .map(|index| {
                    let mut words = [u64::try_from(index).unwrap(), stream, 0, 0];
                    philox(&mut words, 55, 66);
                    u32::try_from(words[0]).unwrap()
                })
                .collect()
        };
        let boards = 8usize;
        let m = boards.strict_mul(TILE);
        // One board overflows the product; the factors scale the rest near unit size.
        let mut factors: Vec<f32> = (0..2 * boards).map(|i| [0.01, 0.02][i % 2]).collect();
        factors[10] = 2.0f32.powi(100);
        factors[11] = 2.0f32.powi(100);
        let units = CubeDim::new_1d(u32::try_from(UNITS).unwrap());
        let reduce = CubeDim::new_1d(u32::try_from(REDUCE).unwrap());
        for (mode, depth, n, rows_fast) in [
            ("cast", 1024, 1024, false),
            ("skip", 2048, 1024, false),
            ("gelu", 1024, 2048, true),
            ("reverse", 1024, 2048, true),
        ] {
            let mut trial = Trial::new(client.clone());
            let left = [
                trial.upload(words(m * depth / 8, 1)),
                trial.upload(
                    words(m * depth / GROUP, 2)
                        .into_iter()
                        .map(|w| u8::try_from(0x30 + w % 24).unwrap())
                        .collect::<Vec<u8>>(),
                ),
            ];
            let right = [
                trial.upload(words(n * depth / 8, 3)),
                trial.upload(
                    words(n * depth / GROUP, 4)
                        .into_iter()
                        .map(|w| u8::try_from(0x30 + w % 24).unwrap())
                        .collect::<Vec<u8>>(),
                ),
            ];
            let pair = trial.upload(factors.clone());
            let cells = m.strict_mul(n);
            // A NaN and an infinity in a BF16 skip input and in a saved Z.
            let mut x: Vec<u16> = random(cells, 7)
                .iter()
                .map(|v| u16::try_from(v.to_bits() >> 16).unwrap())
                .collect();
            x[3 * n + 17] = 0x7fc0;
            x[300 * n + 1000] = 0x7f80;
            let mut z: Vec<f32> = random(cells, 8).iter().map(|v| v * 3.0).collect();
            z[5 * n + 7] = f32::NAN;
            z[260 * n + 99] = f32::INFINITY;
            let x = trial.upload(x);
            let z = trial.upload(z);
            let [y, z_fused] = [(); 2].map(|()| trial.upload(vec![f32::NAN; cells]));
            let [o0, o1, r0, r1, e0, e1] = [(); 6].map(|()| trial.upload(vec![0x7fc0u16; cells]));
            let [bad0, bad1, flags] = [(); 3].map(|()| trial.upload(vec![u32::MAX; cells / 1024]));
            let each = trial.upload(vec![u32::MAX; cells / UNITS]);
            let per_board = trial.upload(vec![u32::MAX; boards]);
            let sections = match mode {
                "gelu" => 1,
                "reverse" => 3,
                _ => 0,
            };
            let parts = (sections * boards * (n / GROUP)).max(1);
            let maxima = trial.upload(vec![f32::NAN; parts]);
            let failures = trial.upload(vec![u32::MAX; parts]);
            let scans = [(); 6].map(|()| {
                (
                    trial.upload(vec![f32::NAN; boards]),
                    trial.upload(vec![u32::MAX; boards]),
                )
            });
            trial.wait();
            let tiles = grid(cells / 32_768);
            let threads = CubeDim::new_1d(256);
            let operands = || {
                [
                    arg(&left[0]),
                    arg(&left[1]),
                    arg(&right[0]),
                    arg(&right[1]),
                    arg(&pair),
                ]
            };
            let [a, b, c, d, e] = operands();
            ff_tiled::launch(
                &client,
                tiles.clone(),
                threads,
                a,
                b,
                c,
                d,
                e,
                arg(&y),
                arg(&bad0),
                depth,
                n,
                rows_fast,
            );
            let [a, b, c, d, e] = operands();
            let rows = grid(cells / UNITS);
            match mode {
                "cast" => {
                    ff_cast::launch(&client, rows, units, arg(&y), arg(&o0), arg(&each));
                    ff_tiled_cast::launch(
                        &client,
                        tiles,
                        threads,
                        a,
                        b,
                        c,
                        d,
                        e,
                        arg(&o1),
                        arg(&bad1),
                        arg(&flags),
                        depth,
                        n,
                        rows_fast,
                    );
                }
                "skip" => {
                    ff_skip::launch(&client, rows, units, arg(&x), arg(&y), arg(&o0), arg(&each));
                    ff_tiled_skip::launch(
                        &client,
                        tiles,
                        threads,
                        a,
                        b,
                        c,
                        d,
                        e,
                        arg(&x),
                        arg(&o1),
                        arg(&bad1),
                        arg(&flags),
                        depth,
                        n,
                        rows_fast,
                    );
                }
                "gelu" => {
                    ff_gelu::launch(&client, rows, units, arg(&y), arg(&e0), arg(&each));
                    ff_gelu_scanned::launch(
                        &client,
                        grid(boards),
                        reduce,
                        arg(&y),
                        arg(&o0),
                        arg(&per_board),
                        arg(&scans[0].0),
                        arg(&scans[0].1),
                    );
                    ff_tiled_gelu::launch(
                        &client,
                        tiles,
                        threads,
                        a,
                        b,
                        c,
                        d,
                        e,
                        arg(&z_fused),
                        arg(&o1),
                        arg(&bad1),
                        arg(&flags),
                        arg(&maxima),
                        arg(&failures),
                        depth,
                        n,
                        rows_fast,
                    );
                }
                _ => {
                    ff_gelu_backward::launch(
                        &client,
                        rows,
                        units,
                        arg(&z),
                        arg(&y),
                        arg(&e0),
                        arg(&e1),
                        arg(&each),
                    );
                    ff_gelu_backward_scanned::launch(
                        &client,
                        grid(boards),
                        reduce,
                        arg(&z),
                        arg(&y),
                        arg(&r0),
                        arg(&o0),
                        arg(&per_board),
                        arg(&scans[0].0),
                        arg(&scans[0].1),
                        arg(&scans[1].0),
                        arg(&scans[1].1),
                        arg(&scans[2].0),
                        arg(&scans[2].1),
                    );
                    ff_tiled_reverse::launch(
                        &client,
                        tiles,
                        threads,
                        a,
                        b,
                        c,
                        d,
                        e,
                        arg(&z),
                        arg(&r1),
                        arg(&o1),
                        arg(&bad1),
                        arg(&flags),
                        arg(&maxima),
                        arg(&failures),
                        depth,
                        n,
                        rows_fast,
                    );
                }
            }
            for s in 0..sections {
                ff_settle::launch(
                    &client,
                    grid(boards),
                    CubeDim::new_1d(u32::try_from(n / GROUP).unwrap()),
                    arg(&maxima),
                    arg(&failures),
                    arg(&scans[3 + s].0),
                    arg(&scans[3 + s].1),
                    s,
                    n / GROUP,
                );
            }
            trial.wait();
            assert_eq!(trial.read::<u16>(&o1), trial.read::<u16>(&o0), "{mode}");
            let status = trial.read::<u32>(&bad0);
            assert!(status.iter().any(|&count| count > 0) && !status.contains(&u32::MAX));
            assert_eq!(trial.read::<u32>(&bad1), status, "{mode}");
            let total = |t: &TensorHandle| trial.read::<u32>(t).iter().sum::<u32>();
            let consumed = total(&flags);
            assert_eq!(consumed, total(&each), "{mode}");
            assert_eq!(consumed > 0, mode == "skip" || mode == "reverse", "{mode}");
            if mode == "gelu" {
                let z = trial.read::<f32>(&z_fused);
                check_exact("fused z", &z, &trial.read::<f32>(&y));
            }
            if mode == "reverse" {
                assert_eq!(trial.read::<u16>(&r1), trial.read::<u16>(&r0), "activation");
            }
            for s in 0..sections {
                let bits = |t: &TensorHandle| {
                    trial
                        .read::<f32>(t)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(bits(&scans[3 + s].0), bits(&scans[s].0), "{mode} scan {s}");
                assert_eq!(
                    trial.read::<u32>(&scans[3 + s].1),
                    trial.read::<u32>(&scans[s].1),
                    "{mode} scan failures {s}"
                );
            }
            println!(
                "{mode} K={depth} N={n}: fused epilogue matches, {consumed} consumer failures"
            );
        }
    });
}

// The fused reverse matches ff_norm_backward bit for bit, and dgain matches a
// binary64 sum of the same products: FP32 and BF16 parts, three terms and one,
// with a NaN row and an overflowing row, near the XL live size (1,023 roots of
// 64 squares), so lanes 448 to 511 take 127 rows and end on a group of three.
// Prints both kernels' time per call.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn norm_gain_on_sm120() {
    use crate::rows::{ff_norm_backward_narrow, ff_norm_gain_narrow};
    use std::time::SystemTime;
    // Per channel, relative to the sum of the products' magnitudes: two
    // product roundings and 127 + 3 + 127 ordered additions (a lane's rows,
    // ff_gain_total's lanes per unit, its cube fold): 259 x 2^-24 < 1.6e-5.
    const TOLERANCE: f64 = 1.6e-5;
    const REPEATS: u32 = 20;
    // Milliseconds per call between two drains.
    fn per_call(trial: &Trial, launch: impl Fn()) -> f64 {
        trial.wait();
        let start = SystemTime::now();
        for _ in 0..REPEATS {
            launch();
        }
        trial.wait();
        let elapsed = SystemTime::now().duration_since(start).unwrap();
        return 1000.0 * elapsed.as_secs_f64() / f64::from(REPEATS);
    }
    test_support::on_cuda(|client| {
        const ROWS: usize = 65_472;
        const WIDTH: usize = 1024;
        let n = ROWS * WIDTH;
        let units = CubeDim::new_1d(128);
        let widen = |b: &u16| f32::from_bits(u32::from(*b) << 16);
        let sixteenths = |stream| {
            random(n, stream)
                .iter()
                .map(|v| v / 16.0)
                .collect::<Vec<f32>>()
        };
        let mut x = sixteenths(1);
        x[5 * WIDTH + 17] = f32::NAN;
        let host_x = bits(x);
        let mut parts = [2, 3, 4].map(sixteenths);
        parts[0][7 * WIDTH..8 * WIDTH].fill(3e38);
        let gain: Vec<f32> = random(WIDTH, 5).iter().map(|v| 1.0 + v / 64.0).collect();
        let host_inv: Vec<f32> = random(ROWS, 6).iter().map(|v| 1.0 / (17.0 + v)).collect();
        let host_direct = sixteenths(7);
        for narrow in [false, true] {
            // The values the kernels widen.
            let parts = parts.clone().map(|p| {
                if narrow {
                    bits(p).iter().map(widen).collect()
                } else {
                    p
                }
            });
            for terms in [1, 3] {
                let mut trial = Trial::new(client.clone());
                let x = trial.upload(host_x.clone());
                let gain = trial.upload(gain.clone());
                let inv = trial.upload(host_inv.clone());
                let direct = trial.upload(host_direct.clone());
                let [first, second, third] = parts.clone().map(|p| {
                    if narrow {
                        trial.upload(bits(p))
                    } else {
                        trial.upload(p)
                    }
                });
                let [dx0, dx1] = [(); 2].map(|()| trial.upload(vec![f32::NAN; n]));
                let [g0, g1] = [(); 2].map(|()| trial.upload(vec![0x7fc0u16; n]));
                let partials = trial.upload(vec![f32::NAN; GAIN_LANES * WIDTH]);
                let dgain = trial.upload(vec![f32::NAN; WIDTH]);
                let b0 = trial.upload(vec![7u32; ROWS]);
                let b1 = trial.upload(vec![7u32; GAIN_LANES]);
                let total = trial.upload(vec![7u32; WIDTH]);
                trial.wait();
                let reverse = || {
                    let launch = if narrow {
                        ff_norm_backward_narrow::launch
                    } else {
                        ff_norm_backward::launch
                    };
                    launch(
                        &client,
                        grid(ROWS),
                        units,
                        arg(&x),
                        arg(&gain),
                        arg(&inv),
                        arg(&first),
                        arg(&second),
                        arg(&third),
                        arg(&direct),
                        arg(&dx0),
                        arg(&g0),
                        arg(&b0),
                        terms,
                        true,
                        true,
                    );
                };
                let fused = || {
                    let launch = if narrow {
                        ff_norm_gain_narrow::launch
                    } else {
                        ff_norm_gain::launch
                    };
                    launch(
                        &client,
                        grid(GAIN_LANES),
                        units,
                        arg(&x),
                        arg(&gain),
                        arg(&inv),
                        arg(&first),
                        arg(&second),
                        arg(&third),
                        arg(&direct),
                        arg(&dx1),
                        arg(&g1),
                        arg(&partials),
                        arg(&b1),
                        (terms, true, true),
                        WIDTH / 128,
                    );
                };
                reverse();
                fused();
                ff_gain_total::launch(
                    &client,
                    grid(WIDTH),
                    units,
                    arg(&partials),
                    arg(&dgain),
                    arg(&total),
                );
                trial.wait();
                let label = format!("narrow {narrow}, terms {terms}");
                let f32_bits = |t: &TensorHandle| {
                    trial
                        .read::<f32>(t)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect::<Vec<_>>()
                };
                assert_eq!(f32_bits(&dx1), f32_bits(&dx0), "dx, {label}");
                assert_eq!(trial.read::<u16>(&g1), trial.read::<u16>(&g0), "g, {label}");
                // Rows 5 and 7 fail, in lanes 5 and 7; only channel 17 sees the NaN.
                let failing = |t: &TensorHandle| {
                    (0..)
                        .zip(trial.read::<u32>(t))
                        .filter(|&(_, b)| b > 0)
                        .map(|r| r.0)
                        .collect::<Vec<usize>>()
                };
                assert_eq!(failing(&b0), [5, 7], "{label}");
                assert_eq!(failing(&b1), [5, 7], "{label}");
                assert_eq!(failing(&total), [17], "{label}");
                // Row by row, each channel in row order.
                let mut sums = vec![(0.0f64, 0.0f64); WIDTH];
                for (row, &a) in host_inv.iter().enumerate() {
                    for (c, (sum, magnitude)) in sums.iter_mut().enumerate() {
                        let i = row * WIDTH + c;
                        let dy = if terms == 1 {
                            parts[0][i]
                        } else {
                            (parts[0][i] + parts[1][i]) + parts[2][i]
                        };
                        let product = f64::from(widen(&host_x[i])) * f64::from(a) * f64::from(dy);
                        *sum += product;
                        *magnitude += product.abs();
                    }
                }
                let dgain = trial.read::<f32>(&dgain);
                for (c, (&got, (sum, magnitude))) in dgain.iter().zip(sums).enumerate() {
                    if c == 17 {
                        assert!(got.is_nan(), "dgain[17] = {got}, {label}");
                    } else {
                        let error = (f64::from(got) - sum).abs();
                        assert!(
                            error <= TOLERANCE * magnitude,
                            "dgain[{c}] = {got}, expected {sum}, error {error}, {label}"
                        );
                    }
                }
                // x, the terms, direct and dx, g: the bytes both kernels move.
                let bytes = n * (12 + terms * if narrow { 2 } else { 4 });
                let fused_ms = per_call(&trial, fused);
                let reverse_ms = per_call(&trial, reverse);
                println!(
                    "{label}: ff_norm_gain {fused_ms:.3} ms/call ({:.0} GB/s), ff_norm_backward {reverse_ms:.3} ms/call",
                    f64::from(u32::try_from(bytes).unwrap()) / fused_ms / 1e6
                );
            }
        }
    });
}

// Producers that scan what they store must match their plain kernels and
// `ff_scan` of their output; `ff_norm_packed` also matches `ff_inputs` of
// `ff_norm`'s rows.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn producer_scans_on_sm120() {
    use crate::rows::{ff_cast_scanned, ff_gelu_backward_scanned, ff_gelu_scanned, ff_norm_packed};
    test_support::on_cuda(|client| {
        const BOARDS: usize = 3;
        const WIDTH: usize = 256;
        let n = BOARDS * TILE * WIDTH;
        let values = |stream| {
            let mut v: Vec<f32> = random(n, stream).iter().map(|x| x * 0.37).collect();
            // A NaN, an infinity and a BF16 overflow in board 1. Board 2 nears
            // the BF16 maximum, so its rotated groups overflow.
            v[TILE * WIDTH + 5] = f32::NAN;
            v[TILE * WIDTH + 17 * WIDTH + 9] = f32::INFINITY;
            v[TILE * WIDTH + 40 * WIDTH + 200] = f32::MAX;
            v[2 * TILE * WIDTH..].iter_mut().for_each(|x| *x *= 5e37);
            v
        };
        let mut trial = Trial::new(client.clone());
        let [x, y] = [values(3), values(4)].map(|v| trial.upload(v));
        let units = CubeDim::new_1d(u32::try_from(UNITS).unwrap());
        let reduce = CubeDim::new_1d(u32::try_from(REDUCE).unwrap());
        let half = || vec![0u16; n];
        let scan = |trial: &mut Trial| {
            (
                trial.upload(vec![f32::NAN; BOARDS]),
                trial.upload(vec![7u32; BOARDS]),
            )
        };
        let [c0, c1, g0, g1, a0, a1, d0, d1] = [(); 8].map(|()| trial.upload(half()));
        let [bc0, bg0, bb0] = [(); 3].map(|()| trial.upload(vec![0u32; n / UNITS]));
        let [bc1, bg1, bb1] = [(); 3].map(|()| trial.upload(vec![0u32; BOARDS]));
        let cast = [scan(&mut trial), scan(&mut trial)];
        let gelu = scan(&mut trial);
        let back = [scan(&mut trial), scan(&mut trial), scan(&mut trial)];
        trial.wait();
        ff_cast::launch(
            &client,
            grid(n / UNITS),
            units,
            arg(&x),
            arg(&c0),
            arg(&bc0),
        );
        ff_cast_scanned::launch(
            &client,
            grid(BOARDS),
            reduce,
            arg(&x),
            arg(&c1),
            arg(&bc1),
            arg(&cast[0].0),
            arg(&cast[0].1),
            arg(&cast[1].0),
            arg(&cast[1].1),
        );
        ff_gelu::launch(
            &client,
            grid(n / UNITS),
            units,
            arg(&x),
            arg(&g0),
            arg(&bg0),
        );
        ff_gelu_scanned::launch(
            &client,
            grid(BOARDS),
            reduce,
            arg(&x),
            arg(&g1),
            arg(&bg1),
            arg(&gelu.0),
            arg(&gelu.1),
        );
        ff_gelu_backward::launch(
            &client,
            grid(n / UNITS),
            units,
            arg(&x),
            arg(&y),
            arg(&a0),
            arg(&d0),
            arg(&bb0),
        );
        ff_gelu_backward_scanned::launch(
            &client,
            grid(BOARDS),
            reduce,
            arg(&x),
            arg(&y),
            arg(&a1),
            arg(&d1),
            arg(&bb1),
            arg(&back[0].0),
            arg(&back[0].1),
            arg(&back[1].0),
            arg(&back[1].1),
            arg(&back[2].0),
            arg(&back[2].1),
        );
        let rows = BOARDS * TILE;
        let source = trial.upload(bits(values(5)));
        let gain = trial.upload(random(WIDTH, 6));
        let n0 = trial.upload(half());
        let [i0, i1, i2] = [(); 3].map(|()| trial.upload(vec![f32::NAN; rows]));
        let packs = [(); 4].map(|()| {
            (
                trial.upload(vec![7u32; n / 8]),
                trial.upload(vec![7u8; n / 16]),
                trial.upload(vec![7u32; n / 256]),
            )
        });
        let bn0 = trial.upload(vec![0u32; rows]);
        let [bn1, bn2] = [(); 2].map(|()| trial.upload(vec![0u32; BOARDS]));
        let norms = [scan(&mut trial), scan(&mut trial)];
        trial.wait();
        ff_norm::launch(
            &client,
            grid(rows),
            units,
            arg(&source),
            arg(&gain),
            arg(&n0),
            arg(&i0),
            arg(&bn0),
        );
        for ((inv, flags), (outer, bad), (codes, scales, counts), rotated) in [
            ((&i1, &bn1), &norms[0], &packs[0], false),
            ((&i2, &bn2), &norms[1], &packs[1], true),
        ] {
            ff_norm_packed::launch(
                &client,
                grid(BOARDS),
                reduce,
                arg(&source),
                arg(&gain),
                arg(inv),
                arg(flags),
                arg(outer),
                arg(bad),
                arg(codes),
                arg(scales),
                arg(counts),
                rotated,
            );
        }
        trial.wait();
        let old = trial
            .read::<f32>(&i0)
            .iter()
            .map(|v| v.to_bits())
            .collect::<Vec<_>>();
        for inv in [&i1, &i2] {
            let new = trial
                .read::<f32>(inv)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>();
            assert_eq!(new, old, "inverse RMS");
        }
        let checks = [
            (&c1, false, &cast[0]),
            (&c1, true, &cast[1]),
            (&g1, false, &gelu),
            (&a1, true, &back[0]),
            (&d1, false, &back[1]),
            (&d1, true, &back[2]),
            (&n0, false, &norms[0]),
            (&n0, true, &norms[1]),
        ];
        let expected = checks.map(|(source, rotated, _)| {
            let outer = trial.upload(vec![f32::NAN; BOARDS]);
            let bad = trial.upload(vec![7u32; BOARDS]);
            trial.wait();
            ff_scan::launch(
                &client,
                grid(BOARDS),
                reduce,
                arg(source),
                arg(&outer),
                arg(&bad),
                rotated,
            );
            (outer, bad)
        });
        // The packed norms store no rows; their failures still match `ff_norm`.
        for (stored, flags, old_flags) in [
            (Some((&c1, &c0)), &bc1, &bc0),
            (Some((&g1, &g0)), &bg1, &bg0),
            (Some((&a1, &a0)), &bb1, &bb0),
            (Some((&d1, &d0)), &bb1, &bb0),
            (None, &bn1, &bn0),
            (None, &bn2, &bn0),
        ] {
            if let Some((stored, reference)) = stored {
                assert_eq!(trial.read::<u16>(stored), trial.read::<u16>(reference));
            }
            let old = trial.read::<u32>(old_flags);
            let old = old
                .chunks(old.len() / BOARDS)
                .map(|b| b.iter().any(|&c| c != 0));
            let new = trial.read::<u32>(flags).into_iter().map(|c| c != 0);
            assert!(old.eq(new), "failure flags");
        }

        for (index, ((_, rotated, (outer, bad)), (want, want_bad))) in
            checks.iter().zip(&expected).enumerate()
        {
            let [got, want] = [outer, want].map(|t| {
                trial
                    .read::<f32>(t)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            });
            assert_eq!(got, want, "scan {index} rotated={rotated}");
            assert_eq!(
                trial.read::<u32>(bad),
                trial.read::<u32>(want_bad),
                "failures {index}"
            );
        }
        assert!(trial.read::<u32>(&cast[1].1)[2] > 0, "rotated overflow");
        // Only board 0 is finite: the others' codes and counts are never used.
        assert_eq!(trial.read::<u32>(&norms[0].1)[0], 0, "finite board");
        let board = TILE * WIDTH;
        for (rotated, (want, want_bad), fused, reference) in [
            (false, &expected[6], &packs[0], &packs[2]),
            (true, &expected[7], &packs[1], &packs[3]),
        ] {
            ff_inputs::launch(
                &client,
                grid(n / (GROUP * UNITS)),
                units,
                arg(&n0),
                arg(want),
                arg(want_bad),
                arg(&reference.0),
                arg(&reference.1),
                arg(&reference.2),
                rotated,
            );
            trial.wait();
            let codes = [fused, reference].map(|p| trial.read::<u32>(&p.0)[..board / 8].to_vec());
            assert_eq!(codes[0], codes[1], "codes rotated={rotated}");
            let [got, want] = [fused, reference].map(|p| trial.read::<u8>(&p.1));
            assert_eq!(got, want, "scales rotated={rotated}");
            let [got, want] = [fused, reference].map(|p| {
                let counts = trial.read::<u32>(&p.2);
                let (underflows, clips) = counts.split_at(n / 512);
                [&underflows[..board / 512], &clips[..board / 512]].concat()
            });
            assert_eq!(got, want, "counts rotated={rotated}");
        }
    });
}

// Parts and a settle per board give the scales of `ff_scan` with one cube per board.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn matrix_scan_on_sm120() {
    test_support::on_cuda(|client| {
        let n = 256 * 512;
        let parts = n / (GROUP * REDUCE);
        let reduce = CubeDim::new_1d(u32::try_from(REDUCE).unwrap());
        let mut failing = random(n, 8);
        failing[n - 3] = f32::NAN;
        for (values, boards) in [
            (random(n, 8), 1),
            (failing.clone(), 1),
            (vec![0.0; n], 1),
            (failing, 2),
        ] {
            let mut trial = Trial::new(client.clone());
            let source = trial.upload(bits(values));
            let peaks = trial.upload(vec![f32::NAN; parts]);
            let failures = trial.upload(vec![7u32; parts]);
            let [old, new] = [(); 2].map(|()| {
                (
                    trial.upload(vec![f32::NAN; boards]),
                    trial.upload(vec![7u32; boards]),
                )
            });
            trial.wait();
            ff_scan::launch(
                &client,
                grid(boards),
                reduce,
                arg(&source),
                arg(&old.0),
                arg(&old.1),
                false,
            );
            ff_scan_parts::launch(
                &client,
                grid(parts),
                reduce,
                arg(&source),
                arg(&peaks),
                arg(&failures),
            );
            ff_settle_parts::launch(
                &client,
                grid(boards),
                reduce,
                arg(&peaks),
                arg(&failures),
                arg(&new.0),
                arg(&new.1),
            );
            trial.wait();
            let [want, got] = [&old.0, &new.0].map(|t| {
                trial
                    .read::<f32>(t)
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>()
            });
            assert_eq!(got, want, "scale, {boards} boards");
            assert_eq!(
                trial.read::<u32>(&new.1),
                trial.read::<u32>(&old.1),
                "failures, {boards} boards"
            );
        }
    });
}

#[cube(launch)]
fn philox32_answers(input: &[u32], out: &mut [u32]) {
    let base = ABSOLUTE_POS * 6;
    let mut words = Array::<u32>::new(4usize);
    for j in 0..4usize {
        words[j] = input[base + j];
    }
    philox32(words.as_mut_slice(), input[base + 4], input[base + 5]);
    for j in 0..4usize {
        out[ABSOLUTE_POS * 4 + j] = words[j];
    }
}

// The device generator meets the Random123 answers that `philox` replays on the host.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn philox32_on_sm120() {
    test_support::on_cuda(|client| {
        let cases: [([u32; 4], [u32; 2], [u32; 4]); 3] = [
            (
                [0; 4],
                [0; 2],
                [0x6627_e8d5, 0xe169_c58d, 0xbc57_ac4c, 0x9b00_dbd8],
            ),
            (
                [u32::MAX; 4],
                [u32::MAX; 2],
                [0x408f_276d, 0x41c8_3b0e, 0xa20b_c7c6, 0x6d54_51fd],
            ),
            (
                [0x243f_6a88, 0x85a3_08d3, 0x1319_8a2e, 0x0370_7344],
                [0xa409_3822, 0x299f_31d0],
                [0xd16c_fe09, 0x94fd_cceb, 0x5001_e420, 0x2412_6ea1],
            ),
        ];
        let mut trial = Trial::new(client.clone());
        let input = cases
            .iter()
            .flat_map(|(counter, key, _)| counter.iter().chain(key))
            .copied();
        let input = trial.upload(input.collect::<Vec<_>>());
        let out = trial.upload(vec![0u32; 4 * cases.len()]);
        trial.wait();
        philox32_answers::launch(
            &client,
            grid(1),
            CubeDim::new_1d(u32::try_from(cases.len()).unwrap()),
            arg(&input),
            arg(&out),
        );
        trial.wait();
        let expected = cases
            .iter()
            .flat_map(|(.., answer)| *answer)
            .collect::<Vec<_>>();
        assert_eq!(trial.read::<u32>(&out), expected);
    });
}

// Random codes and scales, a different factor pair per board and one board
// that overflows. The 256x128 tiles reproduce v3 bit for bit, statuses included.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn tiles_on_sm120() {
    test_support::on_cuda(|client| {
        assert!(client.properties().hardware.max_shared_memory_size >= TILED_SHARED);
        let words = |count: usize, stream: u64| -> Vec<u32> {
            (0..count)
                .map(|index| {
                    let mut words = [u64::try_from(index).unwrap(), stream, 0, 0];
                    philox(&mut words, 33, 44);
                    u32::try_from(words[0]).unwrap()
                })
                .collect()
        };
        // E4M3 scales from 0.5 up to 3.75.
        let scales = |count: usize, stream: u64| -> Vec<u8> {
            words(count, stream)
                .into_iter()
                .map(|word| u8::try_from(0x30 + word % 24).unwrap())
                .collect()
        };
        let boards = 8usize;
        let m = boards.strict_mul(TILE);
        let mut factors: Vec<f32> = (0..2 * boards)
            .map(|i| [0.25, 0.5, 1.0, 0.125][i % 4])
            .collect();
        factors[10] = 2.0f32.powi(100);
        factors[11] = 2.0f32.powi(100);
        for (depth, n, rows_fast) in [(1024, 2048, true), (2048, 1024, false), (1024, 1024, false)]
        {
            let mut trial = Trial::new(client.clone());
            let left = [
                trial.upload(words(m * depth / 8, 1)),
                trial.upload(scales(m * depth / GROUP, 2)),
            ];
            let right = [
                trial.upload(words(n * depth / 8, 3)),
                trial.upload(scales(n * depth / GROUP, 4)),
            ];
            let pair = trial.upload(factors.clone());
            let cells = m.strict_mul(n);
            let [control, tiled] = [(); 2].map(|()| {
                (
                    trial.upload(vec![f32::NAN; cells]),
                    trial.upload(vec![u32::MAX; cells / 1024]),
                )
            });
            trial.wait();
            ff_product::launch(
                &client,
                grid(cells / 4096),
                CubeDim::new_1d(128),
                arg(&left[0]),
                arg(&left[1]),
                arg(&right[0]),
                arg(&right[1]),
                arg(&pair),
                arg(&control.0),
                arg(&control.1),
                depth,
                n,
                0,
            );
            ff_tiled::launch(
                &client,
                grid(cells / 32_768),
                CubeDim::new_1d(256),
                arg(&left[0]),
                arg(&left[1]),
                arg(&right[0]),
                arg(&right[1]),
                arg(&pair),
                arg(&tiled.0),
                arg(&tiled.1),
                depth,
                n,
                rows_fast,
            );
            let expected = trial.read::<f32>(&control.0);
            check_exact("tiles", &trial.read::<f32>(&tiled.0), &expected);
            let status = trial.read::<u32>(&control.1);
            assert!(status.iter().any(|&count| count > 0) && !status.contains(&u32::MAX));
            assert_eq!(trial.read::<u32>(&tiled.1), status);
            println!("K={depth}, N={n}, rows_fast={rows_fast}: tiles match v3");
        }
    });
}

// A split dW gives each depth slice the unsplit product of that slice, bit
// for bit, and ff_wide_sum adds them in slice order. A NaN in one slice
// reaches the summed status.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn split_wide_on_sm120() {
    test_support::on_cuda(|client| {
        let (i, o, m, splits) = (256usize, 128usize, 4096usize, 8usize);
        let mut seed = 7u32;
        let mut draw = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            0x3e80u16.strict_add(u16::try_from(seed >> 24).unwrap())
        };
        let g: Vec<u16> = (0..m * o).map(|_| draw()).collect();
        let x: Vec<u16> = (0..m * i).map(|_| draw()).collect();
        let cells = o * i;
        let tiles = (o / 64) * (i / 64);
        let planes = (o / 16) * (i / 32);
        let dw = |trial: &mut Trial, g: &TensorHandle, x: &TensorHandle, splits: usize| {
            let out = trial.upload(vec![f32::NAN; splits * cells]);
            let bad = trial.upload(vec![u32::MAX; splits * planes]);
            trial.wait();
            ff_wide_staged::launch(
                &client,
                grid(splits * tiles),
                CubeDim::new_1d(128),
                arg(g),
                arg(x),
                arg(&out),
                arg(&bad),
                i,
                o,
                false,
                true,
                64usize,
                2usize,
                splits,
            );
            assert!(trial.read::<u32>(&bad).iter().all(|&v| v == 0));
            trial.read::<f32>(&out)
        };
        for poison in [false, true] {
            let mut g = g.clone();
            if poison {
                g[5 * (m / splits) * o + 3] = 0x7fc0;
            }
            let mut trial = Trial::new(client.clone());
            let depth = m / splits;
            let mut expected = Vec::new();
            for s in 0..splits {
                let gs = trial.upload(g[s * depth * o..(s + 1) * depth * o].to_vec());
                let xs = trial.upload(x[s * depth * i..(s + 1) * depth * i].to_vec());
                if poison && s == 5 {
                    expected.extend(vec![f32::NAN; cells]);
                    continue;
                }
                expected.extend(dw(&mut trial, &gs, &xs, 1));
            }
            let (gh, xh) = (trial.upload(g.clone()), trial.upload(x.clone()));
            let out = trial.upload(vec![f32::NAN; splits * cells]);
            let bad = trial.upload(vec![u32::MAX; splits * planes]);
            let total = trial.upload(vec![f32::NAN; cells]);
            let summed = trial.upload(vec![u32::MAX; cells / 128]);
            trial.wait();
            ff_wide_staged::launch(
                &client,
                grid(splits * tiles),
                CubeDim::new_1d(128),
                arg(&gh),
                arg(&xh),
                arg(&out),
                arg(&bad),
                i,
                o,
                false,
                true,
                64usize,
                2usize,
                splits,
            );
            ff_wide_sum::launch(
                &client,
                grid(cells / 128),
                CubeDim::new_1d(128),
                arg(&out),
                arg(&total),
                arg(&summed),
            );
            let parts = trial.read::<f32>(&out);
            let status = trial.read::<u32>(&bad);
            let sums = trial.read::<f32>(&total);
            let flags = trial.read::<u32>(&summed);
            if poison {
                assert!(status[5 * planes..6 * planes].iter().any(|&v| v > 0));
                assert!(flags.iter().any(|&v| v > 0));
                assert!(status[..5 * planes].iter().all(|&v| v == 0));
                continue;
            }
            for (j, (p, q)) in parts.iter().zip(&expected).enumerate() {
                assert_eq!(p.to_bits(), q.to_bits(), "part cell {j}");
            }
            assert!(status.iter().all(|&v| v == 0) && flags.iter().all(|&v| v == 0));
            for c in 0..cells {
                let mut sum = expected[c];
                for s in 1..splits {
                    sum += expected[s * cells + c];
                }
                assert_eq!(sums[c].to_bits(), sum.to_bits(), "sum cell {c}");
            }
            println!("split dW i={i} o={o} m={m} splits={splits} poison={poison}: ok");
        }
    });
}

// The fused epilogues store what ff_cast and ff_skip make of the staged FP32
// product, bit for bit, and what ff_gelu and ff_gelu_backward make of it
// within the fits' error, with matching vetoes. M=200 tails the row tile;
// one poisoned row overflows.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn wide_epilogues_on_sm120() {
    test_support::on_cuda(|client| {
        let (i, o, m) = (256usize, 512usize, 200usize);
        let mut seed = 11u32;
        let mut draw = |n: usize| -> Vec<u16> {
            (0..n)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    let sign = u16::try_from(seed >> 31).unwrap() << 15;
                    sign | 0x3e00u16.strict_add(u16::try_from(seed >> 22 & 0x1ff).unwrap())
                })
                .collect()
        };
        let units = CubeDim::new_1d(128);
        for poison in [false, true] {
            let mut x = draw(m * i);
            let mut g = draw(m * o);
            if poison {
                for k in 0..i {
                    x[37 * i + k] = 0x7f70;
                }
                for k in 0..o {
                    g[41 * o + k] = 0x7f70;
                }
            }
            let w = draw(o * i);
            let skip = draw(m * o);
            let mut trial = Trial::new(client.clone());
            let [xh, gh, wh, sh] = [x, g, w, skip].map(|v| trial.upload(v));
            let f32s = |trial: &mut Trial, n: usize| trial.upload(vec![f32::NAN; n]);
            let u16s = |trial: &mut Trial, n: usize| trial.upload(vec![0x7fc0u16; n]);
            let flags = |trial: &mut Trial, n: usize| trial.upload(vec![u32::MAX; n]);
            let (y, da) = (f32s(&mut trial, m * o), f32s(&mut trial, m * i));
            let planes_y = m.div_ceil(16) * (o / 32);
            let planes_x = m.div_ceil(16) * (i / 32);
            let [by, bx] = [planes_y, planes_x].map(|n| flags(&mut trial, n));
            trial.wait();
            let staged = |left: &TensorHandle, out: &TensorHandle, bad: &TensorHandle, dx: bool| {
                let cols = if dx { i } else { o };
                ff_wide_staged::launch(
                    &client,
                    grid(m.div_ceil(128) * (cols / 128)),
                    units,
                    arg(left),
                    arg(&wh),
                    arg(out),
                    arg(bad),
                    i,
                    o,
                    dx,
                    false,
                    128usize,
                    2usize,
                    1usize,
                );
            };
            staged(&xh, &y, &by, false);
            staged(&gh, &da, &bx, true);
            // References from the separate kernels on the FP32 products.
            let ny = m * o;
            let nx = m * i;
            let [cast, skipped, act] = [(); 3].map(|()| u16s(&mut trial, ny));
            let [act_r, dz] = [(); 2].map(|()| u16s(&mut trial, nx));
            let [b_cast, b_skip, b_act] = [(); 3].map(|()| flags(&mut trial, ny / 128));
            let b_rev = flags(&mut trial, nx / 128);
            trial.wait();
            ff_cast::launch(
                &client,
                grid(ny / 128),
                units,
                arg(&y),
                arg(&cast),
                arg(&b_cast),
            );
            ff_skip::launch(
                &client,
                grid(ny / 128),
                units,
                arg(&sh),
                arg(&y),
                arg(&skipped),
                arg(&b_skip),
            );
            ff_gelu::launch(
                &client,
                grid(ny / 128),
                units,
                arg(&y),
                arg(&act),
                arg(&b_act),
            );
            // Z for the reverse is the forward product of the same rows.
            let z = trial.upload(trial.read::<f32>(&y)[..nx].to_vec());
            trial.wait();
            ff_gelu_backward::launch(
                &client,
                grid(nx / 128),
                units,
                arg(&z),
                arg(&da),
                arg(&act_r),
                arg(&dz),
                arg(&b_rev),
            );
            // The fused forms.
            let [f_cast, f_skip, f_act] = [(); 3].map(|()| u16s(&mut trial, ny));
            let [f_act_r, f_dz] = [(); 2].map(|()| u16s(&mut trial, nx));
            let f_z = f32s(&mut trial, ny);
            let st: [_; 8] =
                std::array::from_fn(|k| flags(&mut trial, if k < 6 { planes_y } else { planes_x }));
            trial.wait();
            let tiles_y = grid(m.div_ceil(128) * (o / 128));
            let tiles_x = grid(m.div_ceil(128) * (i / 128));
            ff_wide_cast::launch(
                &client,
                tiles_y.clone(),
                units,
                arg(&xh),
                arg(&wh),
                arg(&f_cast),
                arg(&st[0]),
                arg(&st[1]),
                i,
                o,
                false,
            );
            ff_wide_skip::launch(
                &client,
                tiles_y.clone(),
                units,
                arg(&xh),
                arg(&wh),
                arg(&sh),
                arg(&f_skip),
                arg(&st[2]),
                arg(&st[3]),
                i,
                o,
            );
            ff_wide_gelu::launch(
                &client,
                tiles_y,
                units,
                arg(&xh),
                arg(&wh),
                arg(&f_z),
                arg(&f_act),
                arg(&st[4]),
                arg(&st[5]),
                i,
                o,
            );
            ff_wide_reverse::launch(
                &client,
                tiles_x,
                units,
                arg(&gh),
                arg(&wh),
                arg(&z),
                arg(&f_act_r),
                arg(&f_dz),
                arg(&st[6]),
                arg(&st[7]),
                i,
                o,
            );
            let same16 = |a: &TensorHandle, b: &TensorHandle, what: &str| {
                assert_eq!(
                    trial.read::<u16>(a),
                    trial.read::<u16>(b),
                    "{what} poison={poison}"
                );
            };
            same16(&f_cast, &cast, "cast");
            same16(&f_skip, &skipped, "skip");
            // The fitted GELU: its error (2.2e-6 and 1.3e-5 |G|) and one BF16
            // unit, at most 1/128 of the value. A veto discards the pass.
            if !poison {
                let widen = |b: u16| f32::from_bits(u32::from(b) << 16);
                let near = |a: &TensorHandle, b: &TensorHandle, g: &[f32], what: &str| {
                    let pairs = trial.read::<u16>(a).into_iter().zip(trial.read::<u16>(b));
                    for (j, (a, b)) in pairs.enumerate() {
                        let (a, b) = (widen(a), widen(b));
                        let scale = g.get(j).map_or(1.0, |g| g.abs().max(1.0));
                        assert!(
                            (a - b).abs() <= 2e-5 * scale + b.abs() / 128.0,
                            "{what} {j}: {a} vs {b}"
                        );
                    }
                };
                near(&f_act, &act, &[], "gelu");
                near(&f_act_r, &act_r, &[], "rebuilt activation");
                near(&f_dz, &dz, &trial.read::<f32>(&da), "dz");
            }
            let zf: Vec<u32> = trial
                .read::<f32>(&f_z)
                .iter()
                .map(|v| v.to_bits())
                .collect();
            let zy: Vec<u32> = trial.read::<f32>(&y).iter().map(|v| v.to_bits()).collect();
            assert_eq!(zf, zy, "z poison={poison}");
            let any = |h: &TensorHandle| trial.read::<u32>(h).iter().any(|&v| v != 0);
            let product_y = any(&by);
            let product_x = any(&bx);
            assert_eq!(product_y, poison);
            assert_eq!(product_x, poison);
            for (k, reference) in [(0, &b_cast), (2, &b_skip), (4, &b_act)] {
                assert!(
                    !any(&st[k + 1]) || any(reference),
                    "flags {k} poison={poison}"
                );
                assert_eq!(any(&st[k]), product_y, "bad {k} poison={poison}");
                assert_eq!(any(&st[k + 1]), any(reference), "flags {k} poison={poison}");
            }
            assert_eq!(any(&st[6]), product_x);
            assert_eq!(any(&st[7]), any(&b_rev), "reverse flags poison={poison}");
            println!("wide epilogues poison={poison}: ok");
        }
    });
}

struct Pack {
    codes: TensorHandle,
    scales: TensorHandle,
}

impl Trial {
    fn pack(&mut self, n: usize) -> Pack {
        return Pack {
            codes: self.upload(vec![0x8888_8888u32; n / 8]),
            scales: self.upload(vec![0x80u8; n / GROUP]),
        };
    }

    fn decode(&self, pack: &Pack, seeded: bool, expected: impl Fn(usize) -> (u8, u8)) -> Vec<f64> {
        let codes = self.read::<u32>(&pack.codes);
        let scales = self.read::<u8>(&pack.scales);
        assert!(!codes.contains(&0x8888_8888));
        return (0..codes.len().strict_mul(8))
            .map(|slot| {
                let code =
                    u8::try_from((codes[slot / 8] >> (slot % 8).strict_mul(4)) & 15).unwrap();
                let byte = scales[slot / GROUP];
                if !seeded {
                    assert_eq!((code, byte), expected(slot), "slot {slot}");
                }
                // Seeded nonempty groups have scale >=1: q*s lies on a 1/16
                // grid. Even 2048 products sum exactly in f64 (<2^34 on a 1/256 grid).
                let scale = e4m3::from_bits(byte).to_f32();
                let min = if seeded { 1.0 } else { 0.0 };
                assert!((min..=448.0).contains(&scale) && byte < 127, "scale {byte}");
                f64::from(e2m1::from_bits(code).to_f32()) * f64::from(scale)
            })
            .collect();
    }
}

fn qualify(client: Client, i: usize, o: usize) {
    let w = i.strict_mul(o);
    let x = i.strict_mul(128);
    let g = o.strict_mul(128);
    assert_eq!(client.properties().identity.fingerprint, "ptx_sm120");
    let config = ScaledMmaConfig {
        a_type: e2m1x2::cube_type(),
        b_type: e2m1x2::cube_type(),
        cd_type: f32::cube_type(),
        scales_type: e4m3::cube_type(),
        m: 16,
        n: 8,
        k: 64,
        scales_factor: 4,
    };
    assert!(client.features().matmul.scaled_mma.contains(&config));
    for seeded in [false, true] {
        let mut trial = Trial::new(client.clone());
        let (inputs, gradients, weights) = if seeded {
            (random(x, 0), random(g, 1), random(w, 2))
        } else {
            let mut weights = vec![0.0; w];
            weights[19usize.strict_mul(i).strict_add(47)] = 1.0;
            weights[20usize.strict_mul(i).strict_add(46)] = 0.5;
            weights[w.strict_sub(1)] = -0.5;
            (
                boards(i, 47, [[1.0, -0.5], [4.0, 1.0]]),
                boards(o, 19, [[2.0, 1.0], [-0.5, 0.125]]),
                weights,
            )
        };
        let [a, b, weight] = [inputs, gradients, weights].map(|values| trial.upload(bits(values)));
        let draw = trial.upload(vec![0u32, 0, 0, 0, 0, 0, 0, 1, 0]);
        let scans = [
            (&a, false, 2),
            (&a, true, 2),
            (&b, false, 2),
            (&b, true, 2),
            (&weight, false, 1),
        ];
        let scales =
            scans.map(|(_, _, n)| (trial.upload(vec![f32::NAN; n]), trial.status(n, 1, 0)));
        trial.wait();
        for ((source, rotated, n), (outer, bad)) in scans.into_iter().zip(&scales) {
            ff_scan::launch(
                &client,
                grid(n),
                CubeDim::new_1d(256),
                arg(source),
                arg(outer),
                arg(bad),
                rotated,
            );
        }
        trial.check_status(seeded);
        let [sx, sxr, sg, sgr, sw] = scales.each_ref().map(|(scale, _)| trial.read::<f32>(scale));
        if seeded {
            for values in [&sx, &sxr, &sg, &sgr, &sw] {
                assert!(values.iter().all(|value| (42.0..=2688.0).contains(value)));
            }
        } else {
            for values in [&sx, &sxr] {
                check_exact("X scale", values, &[2688.0, 672.0]);
            }
            for values in [&sg, &sgr] {
                check_exact("G scale", values, &[1344.0, 5376.0]);
            }
            check_exact("W scale", &sw, &[2688.0]);
        }
        let [(xa, xb), (xr, xrb), (ga, gb), (gr, grb), (wa, wb)] = &scales;
        let [px, rx, pg, rg, pw, wt] = [x, x, g, g, w, w].map(|n| trial.pack(n));
        let [cx, crx, cg, crg] = [x, x, g, g].map(|n| trial.status(n / 512, 2, 512));
        let cw = trial.status(w / 256, 2, 256);
        let pairs = [(); 3].map(|()| trial.upload(vec![f32::NAN; 4]));
        trial.wait();
        for (outer, bad, pack, count, rotated) in
            [(xa, xb, &px, &cx, false), (xr, xrb, &rx, &crx, true)]
        {
            ff_inputs::launch(
                &client,
                grid(x / 2048),
                CubeDim::new_1d(128),
                arg(&a),
                arg(outer),
                arg(bad),
                arg(&pack.codes),
                arg(&pack.scales),
                arg(count),
                rotated,
            );
        }
        for (outer, bad, pack, count, rotated) in
            [(ga, gb, &pg, &cg, false), (gr, grb, &rg, &crg, true)]
        {
            ff_gradients::launch(
                &client,
                grid(g / 2048),
                CubeDim::new_1d(128),
                arg(&b),
                arg(outer),
                arg(bad),
                arg(&draw),
                arg(&pack.codes),
                arg(&pack.scales),
                arg(count),
                rotated,
            );
        }
        ff_weights::launch(
            &client,
            grid(w / 256),
            CubeDim::new_1d(32),
            arg(&weight),
            arg(wa),
            arg(wb),
            arg(&pw.codes),
            arg(&pw.scales),
            arg(&wt.codes),
            arg(&wt.scales),
            arg(&cw),
            i,
            o,
        );
        for ((left, right), pair) in [(xa, wa), (ga, wa), (gr, xr)].into_iter().zip(&pairs) {
            ff_factors::launch(
                &client,
                grid(1),
                CubeDim::new_1d(128),
                arg(left),
                arg(right),
                arg(pair),
            );
        }
        trial.check_status(seeded);
        for (pair, divisors) in pairs.iter().zip([
            [2688.0, 2688.0, 1344.0, 1344.0],
            [1344.0, 2688.0, 2688.0, 5376.0],
            [1344.0, 2688.0, 1344.0, 2688.0],
        ]) {
            let values = trial.read::<f32>(pair);
            if seeded {
                assert!(values.iter().all(|&value| value.is_finite() && value > 0.0));
            } else {
                check_exact("factors", &values, &divisors.map(|v| 1.0 / v));
            }
        }
        // 6 and -6 have codes 7 and 15. Scale bytes 126/118/110 mean 448/224/112.
        let exact_x = [[(7, 126), (15, 118)], [(7, 126), (7, 110)]];
        let exact_g = [[(7, 126), (7, 118)], [(15, 126), (7, 110)]];
        let decode = |pack: &Pack, width, channel, expected, rotated| {
            trial.decode(pack, seeded, |slot| {
                board_code(slot, width, channel, expected, rotated)
            })
        };
        let left_x = decode(&px, i, 47, exact_x, false);
        let left_g = decode(&pg, o, 19, exact_g, false);
        let right_x = decode(&rx, i, 47, exact_x, true);
        let rotated_g = decode(&rg, o, 19, exact_g, true);
        let forward_w = trial.decode(&pw, seeded, |slot| weight_code(slot / i, slot % i, i, o));
        let backward_w = trial.decode(&wt, seeded, |slot| weight_code(slot % o, slot / o, i, o));

        let shapes = [
            (&px, &pw, i, o, g),
            (&pg, &wt, o, i, x),
            (&rg, &rx, TILE, i, w.strict_mul(2)),
        ];
        let products = shapes.map(|(_, _, _, _, n)| {
            (
                trial.upload(vec![f32::NAN; n]),
                trial.status(n / 1024, 1, 0),
            )
        });
        let dw = trial.upload(vec![f32::NAN; w]);
        let invalid = trial.status(w / PLANE, 1, 0);
        trial.wait();
        for (((left, right, depth, cols, n), pair), (out, bad)) in
            shapes.into_iter().zip(&pairs).zip(&products)
        {
            ff_product::launch(
                &client,
                grid(n / 4096),
                CubeDim::new_1d(128),
                arg(&left.codes),
                arg(&left.scales),
                arg(&right.codes),
                arg(&right.scales),
                arg(pair),
                arg(out),
                arg(bad),
                depth,
                cols,
                if depth == TILE { o } else { 0 },
            );
        }
        ff_merge::launch(
            &client,
            grid(w / UNITS),
            CubeDim::new_1d(128),
            arg(&products[2].0),
            arg(&dw),
            arg(&invalid),
        );
        trial.check_status(seeded);
        let [y, dx, parts] = products.map(|(out, _)| trial.read::<f32>(&out));
        let merged = trial.read::<f32>(&dw);
        if seeded {
            check_dots("Y", &left_x, &forward_w, i, o, &sx, &sw, &y, None);
            check_dots("dX", &left_g, &backward_w, o, i, &sg, &sw, &dx, None);
            check_dots(
                "dW",
                &rotated_g,
                &right_x,
                TILE,
                i,
                &sgr,
                &sxr,
                &parts,
                Some(&merged),
            );
        } else {
            check_exact("Y", &y, &boards(o, 19, [[1.0, 0.25], [4.0, -0.5]]));
            check_exact("dX", &dx, &boards(i, 47, [[2.0, -0.5], [-0.5, -0.0625]]));
            // One board per split: each contributes 64 copies of GᵀX.
            for (name, actual, values) in [
                ("A", &parts[..w], [128.0, -64.0, 64.0, -32.0]),
                ("B", &parts[w..], [-128.0, -32.0, 32.0, 8.0]),
                ("dW", &merged, [0.0, -96.0, 96.0, -24.0]),
            ] {
                let mut expected = vec![0.0; w];
                let mut rows = expected.chunks_mut(i);
                let first = rows.nth(19).unwrap();
                first[47] = values[0];
                first[i.strict_sub(1)] = values[1];
                let last = rows.next_back().unwrap();
                last[47] = values[2];
                last[i.strict_sub(1)] = values[3];
                check_exact(name, actual, &expected);
            }
        }
        println!("I={i}, O={o}, seeded={seeded}: checked Y, dX, dW splits and merge");
    }
}

// These fixture inputs are already exactly representable as BF16.
fn bits(values: Vec<f32>) -> Vec<u16> {
    return values
        .into_iter()
        .map(|v| u16::try_from(v.to_bits() >> 16).unwrap())
        .collect();
}

fn sparse(n: usize, cells: &[(usize, f32)]) -> Vec<f32> {
    let mut values = vec![0.0; n];
    for &(i, value) in cells {
        values[i] = value;
    }
    return values;
}

fn pilot_time(client: Client) {
    const C: usize = 128;
    const H: usize = 2 * C;
    const W: usize = H * C;
    let mut trial = Trial::new(client.clone());
    let mut input = vec![1.0; C];
    input.extend([-1.0; C]);
    let x = trial.upload(bits(input.clone()));
    let mut scales = vec![1.0f32; C];
    scales[1] = 2.0;
    let gain = trial.upload(scales);
    let up = trial.upload(bits(sparse(W, &[(0, 1.0), (1, 1.0 / 512.0)])));
    let down = trial.upload(bits(sparse(W, &[(2 * H, 2.0)])));
    let direct = sparse(2 * C, &[(2, 1.0 + 1.0 / 1024.0), (C + 2, 3.0)]);
    let incoming = trial.upload(direct.clone());

    let [norm, act, skip, g, dz, gd, rebuilt] =
        [2 * C, 2 * H, 2 * C, 2 * C, 2 * H, 2 * C, 2 * H].map(|n| trial.upload(vec![0x7fc0u16; n]));
    let [inv, dg, indirect, dx, partials] =
        [2, C, 2 * C, 2 * C, GAIN_LANES * C].map(|n| trial.upload(vec![f32::NAN; n]));
    let z = trial.upload(vec![f32::NAN; 2 * H]);
    // The trainer's fused GELU forms: one 128-row tile, H / 32 planes.
    let [bn, ba, fa, bs, bg, bz, fz, b_gain, b_norm, b_add] =
        [2, 8, 8, 2, 2, 8, 8, C, GAIN_LANES, 2].map(|n| trial.status(n, 1, 0));
    trial.wait();

    let wide = |trial: &mut Trial,
                left: &TensorHandle,
                right: &TensorHandle,
                i: usize,
                o: usize,
                dx,
                dw| {
        // M=2 tails the row tile for Y and dX and the depth tile for dW.
        let rows = if dw { o } else { 2 };
        let cols = if dx || dw { i } else { o };
        let cubes = rows.div_ceil(16).strict_mul(cols / PLANE);
        let out = trial.upload(vec![f32::NAN; rows.strict_mul(cols)]);
        let bad = trial.status(cubes, 1, 0);
        trial.wait();
        let tiles = rows.div_ceil(128).strict_mul(cols / 128);
        ff_wide_staged::launch(
            &client,
            grid(tiles),
            CubeDim::new_1d(128),
            arg(left),
            arg(right),
            arg(&out),
            arg(&bad),
            i,
            o,
            dx,
            dw,
            128usize,
            2usize,
            1usize,
        );
        out
    };
    let units = CubeDim::new_1d(128);
    ff_norm::launch(
        &client,
        grid(2),
        units,
        arg(&x),
        arg(&gain),
        arg(&norm),
        arg(&inv),
        arg(&bn),
    );
    ff_wide_gelu::launch(
        &client,
        grid(H / 128),
        units,
        arg(&norm),
        arg(&up),
        arg(&z),
        arg(&act),
        arg(&ba),
        arg(&fa),
        C,
        H,
    );
    let update = wide(&mut trial, &act, &down, H, C, false, false);
    ff_skip::launch(
        &client,
        grid(2),
        units,
        arg(&x),
        arg(&update),
        arg(&skip),
        arg(&bs),
    );

    ff_cast::launch(&client, grid(2), units, arg(&incoming), arg(&g), arg(&bg));
    let d_down = wide(&mut trial, &g, &act, H, C, false, true);
    ff_wide_reverse::launch(
        &client,
        grid(H / 128),
        units,
        arg(&g),
        arg(&down),
        arg(&z),
        arg(&rebuilt),
        arg(&dz),
        arg(&bz),
        arg(&fz),
        H,
        C,
    );
    let d_up = wide(&mut trial, &dz, &norm, C, H, false, true);
    let dn = wide(&mut trial, &dz, &up, C, H, true, false);
    // The branch alone with the gain partials: 510 of the cubes have no rows.
    ff_norm_gain::launch(
        &client,
        grid(GAIN_LANES),
        units,
        arg(&x),
        arg(&gain),
        arg(&inv),
        arg(&dn),
        arg(&dn),
        arg(&dn),
        arg(&dn),
        arg(&indirect),
        arg(&x),
        arg(&partials),
        arg(&b_norm),
        (1, false, false),
        C / 128,
    );
    ff_gain_total::launch(
        &client,
        grid(C),
        units,
        arg(&partials),
        arg(&dg),
        arg(&b_gain),
    );
    // Then the fused residual add and BF16 copy.
    ff_norm_backward::launch(
        &client,
        grid(2),
        units,
        arg(&x),
        arg(&gain),
        arg(&inv),
        arg(&dn),
        arg(&dn),
        arg(&dn),
        arg(&incoming),
        arg(&dx),
        arg(&gd),
        arg(&b_add),
        1,
        true,
        true,
    );
    trial.check_status(false);

    // The two active z values are ±257/256. Binary64 Gaussian references
    // rounded to BF16 give A and dZ below. All sparse dyadic dots fit FP32.
    let bf = |name: &str, tensor: &TensorHandle, expected: &[f32]| {
        let values: Vec<_> = trial
            .read::<u16>(tensor)
            .into_iter()
            .map(|v| f32::from_bits(u32::from(v) << 16))
            .collect();
        check_exact(name, &values, expected);
    };
    let fp = |name: &str, tensor: &TensorHandle, expected: &[f32]| {
        check_exact(name, &trial.read(tensor), expected);
    };
    let mut normalized = input.clone();
    normalized[1] = 2.0;
    normalized[C + 1] = -2.0;
    bf("norm", &norm, &normalized);
    fp(
        "z",
        &z,
        &sparse(2 * H, &[(0, 257.0 / 256.0), (H, -257.0 / 256.0)]),
    );
    for (name, activation) in [("A", &act), ("rebuilt A", &rebuilt)] {
        bf(
            name,
            activation,
            &sparse(2 * H, &[(0, 0.84375), (H, -81.0 / 512.0)]),
        );
    }
    fp(
        "update",
        &update,
        &sparse(2 * C, &[(2, 1.6875), (C + 2, -81.0 / 256.0)]),
    );
    input[2] = 2.6875;
    input[C + 2] = -1.3125;
    bf("skip", &skip, &input);
    bf("G", &g, &sparse(2 * C, &[(2, 1.0), (C + 2, 3.0)]));
    fp("dDown", &d_down, &sparse(W, &[(2 * H, 189.0 / 512.0)]));
    let p = 2.171_875;
    let q = -129.0 / 256.0;
    bf("dZ", &dz, &sparse(2 * H, &[(0, p), (H, q)]));
    let weights: Vec<_> = (0..W)
        .map(|i| if i < C { (p - q) * normalized[i] } else { 0.0 })
        .collect();
    fp("dUp", &d_up, &weights);
    fp(
        "dN",
        &dn,
        &sparse(2 * C, &[(0, p), (1, p / 512.0), (C, q), (C + 1, q / 512.0)]),
    );

    // a = 1/sqrt(1.000001). Two ulps cover sqrt and reciprocal.
    // Fewer than 20 FP32 roundings on sparse norm terms of magnitude <2.68.
    let a = f32::from_bits(0x3f7f_fff8);
    for value in trial.read::<f32>(&inv) {
        assert!((value - a).abs() <= f32::EPSILON);
    }
    let gains = trial.read::<f32>(&dg);
    let branch = trial.read::<f32>(&indirect);
    let total = trial.read::<f32>(&dx);
    let copy = trial.read::<u16>(&gd);
    for (c, value) in (0usize..).zip(gains) {
        let w = match c {
            0 => 1.0,
            1 => 1.0 / 512.0,
            _ => 0.0,
        };
        assert!((value - a * (p - q) * w).abs() <= 5e-6, "gain[{c}]");
        let scaled = if c == 1 { 2.0 * w } else { w };
        for (i, z_grad) in [(c, p), (C.strict_add(c), q)] {
            let expected = a * z_grad * (scaled - a * a * 257.0 / 32768.0);
            assert!((branch[i] - expected).abs() <= 5e-6, "branch[{i}]");
            assert_eq!(
                total[i].to_bits(),
                (branch[i] + direct[i]).to_bits(),
                "dX1[{i}]"
            );
            assert_eq!(u32::from(copy[i]), bf16_bits(total[i]), "G1[{i}]");
        }
    }
    println!("Pilot time: checked both rows and gradients");
}

fn boards(width: usize, channel: usize, values: [[f32; 2]; 2]) -> Vec<f32> {
    let mut result = vec![0.0; width.strict_mul(128)];
    for (r, row) in (0usize..).zip(result.chunks_mut(width)) {
        row[channel] = values[r / TILE][0];
        row[width.strict_sub(1)] = values[r / TILE][1];
    }
    return result;
}

fn random(n: usize, stream: u64) -> Vec<f32> {
    // Integers in [-16,16] are exact BF16. The rotated FP32 magnitude is at most 64.
    return (0..n)
        .map(|index| {
            let mut words = [u64::try_from(index).unwrap(), stream, 0, 0];
            philox(&mut words, 11, 22);
            f32::from(u16::try_from(words[0] % 33).unwrap()) - 16.0
        })
        .collect();
}

fn board_code(
    slot: usize,
    width: usize,
    channel: usize,
    table: [[(u8, u8); 2]; 2],
    rotated: bool,
) -> (u8, u8) {
    let board = slot / width / TILE;
    let c = if rotated {
        slot / TILE % width
    } else {
        slot % width
    };
    for (index, (code, scale)) in [channel, width.strict_sub(1)].into_iter().zip(table[board]) {
        if c == index {
            // Rotating a constant column reproduces its magnitude with these signs.
            let negative = rotated && [3, 7, 11, 12, 13, 14].contains(&(slot % GROUP));
            return (if negative { code ^ 8 } else { code }, scale);
        }
        if !rotated && c / GROUP == index / GROUP {
            return (0, scale);
        }
    }
    return (0, 0);
}

fn weight_code(row: usize, col: usize, i: usize, o: usize) -> (u8, u8) {
    // A whole 16² tile shares a scale, even on its empty rows and columns.
    if row / GROUP == 1 && col / GROUP == 2 {
        let code = match (row, col) {
            (19, 47) => 7,
            (20, 46) => 5,
            _ => 0,
        };
        return (code, 126);
    }
    if row >= o.strict_sub(GROUP) && col >= i.strict_sub(GROUP) {
        let corner = row == o.strict_sub(1) && col == i.strict_sub(1);
        return (if corner { 15 } else { 0 }, 118);
    }
    return (0, 0);
}

fn check_exact(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (cell, &value) in (0usize..).zip(actual) {
        let target = expected[cell];
        if target.abs().to_bits() == 0 {
            assert_eq!(value.abs().to_bits(), 0, "{name}[{cell}]");
        } else {
            assert_eq!(value.to_bits(), target.to_bits(), "{name}[{cell}]");
        }
    }
}

#[cube]
fn dot(left: &[f64], right: &[f64], out: &mut [f64]) {
    let (sum, mass) = left
        .iter()
        .zip(right)
        .fold((0.0f64, 0.0f64), |(sum, mass), (a, b)| {
            let term = *a * *b;
            (sum + term, mass + term.abs())
        });
    out[0] = sum;
    out[1] = mass;
}

fn check_dots(
    name: &str,
    left: &[f64],
    right: &[f64],
    depth: usize,
    cols: usize,
    a: &[f32],
    b: &[f32],
    actual: &[f32],
    merge: Option<&[f32]>,
) {
    // Rejection screen, not an ISA guarantee. 1+gamma(n,u) = 1/(1-nu).
    // One ulp per dot term plus scaling, then four FP32 roundings for the
    // two reciprocals and multiplies. dW adds one board per split and merges two.
    let u = f64::from(f32::EPSILON) / 2.0;
    let factor = |n: f64, unit| 1.0 / (1.0 - n * unit);
    let product = factor(f64::from(u32::try_from(depth).unwrap()) + 2.0, 2.0 * u) * factor(4.0, u);
    let partial = if merge.is_some() {
        product * factor(2.0, u)
    } else {
        product
    };
    let tiny = f64::from(f32::from_bits(1)) / 2.0;
    let cells = actual.len() / 2;
    let mut nonzero = [false; 2];
    for cell in 0..cells {
        let mut total = 0.0;
        let mut mass = 0.0;
        for (board, active) in (0usize..).zip(&mut nonzero) {
            let index = board.strict_mul(cells).strict_add(cell);
            let row = (index / cols).strict_mul(depth);
            let base = if merge.is_some() {
                board.strict_mul(cols)
            } else {
                0
            };
            let col = base.strict_add(cell % cols).strict_mul(depth);
            let mut reference = [0.0; 2];
            dot(
                &left[row..row.strict_add(depth)],
                &right[col..col.strict_add(depth)],
                &mut reference,
            );
            let scale = f64::from(a[board]) * f64::from(b[board % b.len()]);
            let value = reference[0] / scale;
            let magnitude = reference[1] / scale;
            let bound =
                (partial - 1.0) * magnitude + if merge.is_some() { 4.0 * tiny } else { tiny };
            let result = actual[index];
            assert!(
                (f64::from(result) - value).abs() <= bound,
                "{name}[{index}]: {result} vs {value} ± {bound}"
            );
            *active |= value.abs() > bound;
            total += value;
            mass += magnitude;
        }
        if let Some(merged) = merge {
            let bound = (product * factor(3.0, u) - 1.0) * mass + 7.0 * tiny;
            let result = merged[cell];
            assert!(
                (f64::from(result) - total).abs() <= bound,
                "merge[{cell}]: {result} vs {total} ± {bound}"
            );
        }
    }
    assert_eq!(nonzero, [true; 2], "{name}");
}

// The trainer's staged shapes with row and depth tails, clean and with NaN,
// Inf*0, Inf-Inf and FP32 overflow: outputs equal ff_wide bit for bit and
// both flag exactly the planes whose operands or sums leave the finite range.
#[test]
#[ignore = "requires an SM120 GPU"]
fn staged_wide_on_sm120() {
    test_support::on_cuda(|client| {
        let cases: [(usize, usize, bool, bool, usize); 16] = [
            (256, 256, false, false, 17),
            (256, 256, false, false, 2),
            (256, 256, false, false, 300),
            (1024, 2048, false, false, 200),
            (1024, 384, false, false, 150),
            (64, 1024, false, false, 77),
            (256, 256, true, false, 2),
            (256, 256, true, false, 300),
            (2048, 1024, true, false, 130),
            (1024, 384, true, false, 150),
            (256, 256, false, true, 17),
            (256, 256, false, true, 300),
            (1024, 2048, false, true, 70),
            (64, 1024, false, true, 333),
            (1024, 384, false, true, 150),
            (256, 128, false, true, 1),
        ];
        let mut seed = 0x1234_5678u32;
        for (i, o, dx, dw, m) in cases {
            let reverse = dx || dw;
            let (width, n) = if reverse { (o, i) } else { (i, o) };
            let rows = if dw { o } else { m };
            let depth = if dw { m } else { width };
            let cols = n;
            let planes = rows.div_ceil(16).strict_mul(cols / 32);
            let a_at = |r: usize, k: usize| {
                if dw {
                    k.strict_mul(width).strict_add(r)
                } else {
                    r.strict_mul(width).strict_add(k)
                }
            };
            let b_at = |c: usize, k: usize| {
                if reverse {
                    k.strict_mul(i).strict_add(c)
                } else {
                    c.strict_mul(i).strict_add(k)
                }
            };
            let right_len = if dw { m.strict_mul(i) } else { i.strict_mul(o) };
            for poison in 0..5usize {
                let mut draw = || {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    0x3e80u16.strict_add(u16::try_from(seed >> 24).unwrap())
                };
                let mut left: Vec<u16> = (0..m.strict_mul(width)).map(|_| draw()).collect();
                let mut right: Vec<u16> = (0..right_len).map(|_| draw()).collect();
                let mut flagged = vec![false; planes];
                let row_band = |flagged: &mut Vec<bool>, r: usize| {
                    for x in 0..cols / 32 {
                        flagged[(r / 16).strict_mul(cols / 32).strict_add(x)] = true;
                    }
                };
                match poison {
                    1 => {
                        left[a_at(0, depth.strict_sub(1))] = 0x7fc0;
                        row_band(&mut flagged, 0);
                    }
                    2 => {
                        let k = depth / 2;
                        for r in 0..rows {
                            left[a_at(r, k)] = 0;
                        }
                        right[b_at(cols.strict_sub(1), k)] = 0x7f80;
                        for y in 0..rows.div_ceil(16) {
                            flagged[y.strict_mul(cols / 32).strict_add(cols.strict_sub(1) / 32)] =
                                true;
                        }
                    }
                    3 if depth >= 2 => {
                        left[a_at(rows.strict_sub(1), 0)] = 0x7f80;
                        left[a_at(rows.strict_sub(1), 1)] = 0xff80;
                        row_band(&mut flagged, rows.strict_sub(1));
                    }
                    4 if depth >= 2 => {
                        let r = 33.min(rows.strict_sub(1));
                        for k in 0..depth {
                            left[a_at(r, k)] = 0x7f70;
                        }
                        row_band(&mut flagged, r);
                    }
                    _ => {}
                }
                let mut trial = Trial::new(client.clone());
                let l = trial.upload(left);
                let rt = trial.upload(right);
                let [y0, y1] =
                    [(); 2].map(|()| trial.upload(vec![f32::NAN; rows.strict_mul(cols)]));
                let [b0, b1] = [(); 2].map(|()| trial.upload(vec![u32::MAX; planes]));
                trial.wait();
                ff_wide::launch(
                    &client,
                    grid(planes),
                    CubeDim::new_1d(32),
                    arg(&l),
                    arg(&rt),
                    arg(&y0),
                    arg(&b0),
                    i,
                    o,
                    dx,
                    dw,
                );
                // As Dispatch::wide: 128 squares, 64 for a dW they don't divide.
                let whole = rows.is_multiple_of(128) && cols.is_multiple_of(128);
                let size = if !dw || whole { 128usize } else { 64 };
                assert!(cols.is_multiple_of(size) && (!dw || rows.is_multiple_of(size)));
                ff_wide_staged::launch(
                    &client,
                    grid(rows.div_ceil(size).strict_mul(cols / size)),
                    CubeDim::new_1d(128),
                    arg(&l),
                    arg(&rt),
                    arg(&y1),
                    arg(&b1),
                    i,
                    o,
                    dx,
                    dw,
                    size,
                    2usize,
                    1usize,
                );
                trial.wait();
                let [r0, r1] = [&y0, &y1].map(|y| trial.read::<f32>(y));
                let [s0, s1] = [&b0, &b1].map(|b| trial.read::<u32>(b));
                let mut nan = 0usize;
                for (j, (p, q)) in r0.iter().zip(&r1).enumerate() {
                    assert!(
                        p.to_bits() == q.to_bits() || (p.is_nan() && q.is_nan()),
                        "{i} {o} {dx} {dw} m={m} poison={poison} cell {j}: {p} vs {q}"
                    );
                    nan += usize::from(!p.is_finite());
                }
                if poison == 0 {
                    assert_eq!(nan, 0);
                }
                for (name, s) in [("direct", &s0), ("staged", &s1)] {
                    let got: Vec<bool> = s.iter().map(|&v| v != 0).collect();
                    assert!(s.iter().all(|&v| v <= 32), "{name} count");
                    assert_eq!(
                        got, flagged,
                        "{name} {i} {o} {dx} {dw} m={m} poison={poison} {s:?}"
                    );
                }
                println!(
                    "ok i={i} o={o} dx={dx} dw={dw} m={m} poison={poison} planes={planes} flagged={} nonfinite={nan} counts={:?}",
                    flagged.iter().filter(|&&f| f).count(),
                    s1.iter().filter(|&&v| v != 0).take(4).collect::<Vec<_>>()
                );
            }
        }
    });
}
