use super::*;
use crate::test_support;
use cubecl::future::block_on;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

pub(super) fn check(run: impl Fn(&mut Dispatch) + std::panic::UnwindSafe) {
    test_support::on_cuda(move |client| {
        let result = catch_unwind(AssertUnwindSafe(|| {
            for size in [Size::Xl, Size::Pilot] {
                let mut d = Dispatch::new(&client, size).unwrap();
                run(&mut d);
            }
        }));
        block_on(client.sync()).expect("drain CUDA stream");
        if let Err(payload) = result {
            resume_unwind(payload);
        }
    });
}

fn cell(h: usize, i: usize, j: usize) -> usize {
    return i
        .strict_mul(maps::WIDTH)
        .strict_add(h.strict_mul(KEYS))
        .strict_add(j);
}

fn paired(d: &mut Dispatch) -> (TensorHandle, TensorHandle, TensorHandle) {
    let mut a = vec![1.0f32 / 64.0; KEYS * maps::WIDTH];
    for (h, i, j) in [(0, 0usize, 2usize), (1, 4, 6)] {
        let x = i.strict_add(1);
        let y = j.strict_add(1);
        a[cell(h, i, j)] += 1.0 / 128.0;
        a[cell(h, x, y)] += 1.0 / 128.0;
        a[cell(h, i, y)] -= 1.0 / 128.0;
        a[cell(h, x, j)] -= 1.0 / 128.0;
    }
    let mut e = vec![0u16; KEYS * maps::WIDTH];
    e[cell(1, 2, 6)] = 0x3f80;
    let heads = d.upload(vec![4u32]).unwrap();
    let a = d.upload(a).unwrap();
    let e = d.upload(e).unwrap();
    return (heads, a, e);
}

#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn forward() {
    check(|d| {
        let layout = layout(d.size);
        let offsets = d.upload(layout.offsets.clone()).unwrap();
        let master = d.read_initial(&layout, &offsets, SEED).unwrap();
        let model = d.read_model(&layout, &master).unwrap();
        for visits in [1, d.size.shape().4] {
            // Two companion slots precede the four-ply game. Its
            // first three inputs agree, including the changed target.
            let [a, b, c] = [
                "e2e4 e7e5 g1f3 b8c6\nd2d4 d7d5\n",
                "e2e4 e7e5 f1c4 g8f6\nd2d4 d7d5\n",
                "e2e4 e7e5 g1f3 b8c6\ng1f3 g8f6\n",
            ]
            .map(|line| {
                let batch = read_batch(&mut line.as_bytes(), &mut None, 2, BATCH_ROOTS)
                    .unwrap()
                    .unwrap();
                let logits = d
                    .forward(&model, batch, &deepest(visits), true, 0.0)
                    .unwrap()
                    .head
                    .logits;
                d.read_totals().unwrap();
                let scores = d.read_values(&logits).unwrap();
                assert!(scores.iter().all(|x| x.is_finite()));
                scores
            });
            let reveal = MOVE_COUNT.strict_mul(5);
            for i in MOVE_COUNT.strict_mul(2)..reveal {
                assert_eq!(a[i].to_bits(), b[i].to_bits(), "{visits} {i}");
                assert_eq!(a[i].to_bits(), c[i].to_bits(), "{visits} {i}");
            }
            assert!(
                (reveal..a.len()).any(|i| a[i].to_bits() != b[i].to_bits()),
                "{visits}"
            );
        }

        if d.size == Size::Xl {
            check_bank(d);
            return;
        }
        // Disjoint row and column contrasts select one old cell
        // through the odd transpose and its neighbor's right factor.
        let (_, a, e) = paired(d);
        let (m, _) = d.transport(&a, &e, 0).unwrap();
        d.read_totals().unwrap();
        let values = d.read_values(&m).unwrap();
        let mut expected = vec![0.0f32; KEYS * maps::WIDTH];
        for (i, j, sign) in [(4, 0, 1.0f32), (4, 1, -1.0), (5, 0, -1.0), (5, 1, 1.0)] {
            expected[cell(1, i, j)] = sign / 16_384.0;
        }
        for (x, y) in values.into_iter().zip(expected) {
            assert_eq!((x - y).abs().to_bits(), 0, "{x} {y}");
        }

        let last = u32::try_from(MOVE_COUNT.strict_sub(1)).unwrap();
        let targets = d.upload(vec![last; 2]).unwrap();
        let mut scores = vec![16_777_216.0f32; MOVE_COUNT];
        scores.extend(vec![0.0; MOVE_COUNT]);
        scores[MOVE_COUNT] = 10_000.0;
        scores[MOVE_COUNT.strict_mul(2).strict_sub(1)] = -10_000.0;
        let logits = d.upload(scores).unwrap();
        let losses = d.loss(&logits, &targets).unwrap();
        d.read_totals().unwrap();
        let losses = d.read_values(&losses).unwrap();
        // The uniform sum is exact. Allow two FP32 ulps for ln(20480).
        let expected = 9.927_204f32;
        assert!((losses[0] - expected).abs() <= 2.0 * (expected.next_up() - expected));
        assert_eq!(losses[1].to_bits(), 20_000.0f32.to_bits());
        let poison = d.upload(vec![f32::NAN; MOVE_COUNT * 2]).unwrap();
        d.loss(&poison, &targets).unwrap();
        assert_eq!(d.read_totals().unwrap_err().kind(), ErrorKind::InvalidData);
    });
}

// The recall forward (below) and reverse on exact dyadic values. Reverse: visits 1 and `main` over 128
// rows, root 2 or 1/2 by channel parity, gain 1/4, dX 1 at visit 1 and the
// row mod 4 at `main`. Every sum is exact in FP32 in any order, so the root,
// gain and visit-vector gradients must equal the derivative of
// x + gain * root + v_k bit for bit; a NaN dX must fail the status read.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn recall() {
    check(|d| {
        let (width, .., main) = d.size.shape();
        let rows = 128usize;
        let n = rows.strict_mul(width);
        let root = (0..n).map(|i| if i % 2 == 0 { 0x4000u16 } else { 0x3f00 });
        let recalled = d.upload(root.collect()).unwrap();
        let gain = d.upload(vec![0.25f32; width]).unwrap();
        let first = d.upload(vec![1.0f32; n]).unwrap();
        let row = |i: usize| f32::from(u8::try_from(i / width % 4).unwrap());
        let last = d.upload((0..n).map(row).collect()).unwrap();
        // Forward: x in {0, 1, 2}, gain 1/4 on even and 1/2 on odd channels,
        // row k of the visit vectors k. Every sum is exact in BF16; past
        // `main` visits read the last row.
        let x = (0..n).map(|i| [0u16, 0x3f80, 0x4000][i % 3]);
        let x = d.upload(x.collect()).unwrap();
        let halves = (0..width).map(|c| if c % 2 == 0 { 0.25f32 } else { 0.5 });
        let halves = d.upload(halves.collect()).unwrap();
        let k = |i: usize| f32::from(u8::try_from(i / width).unwrap());
        let rows_k = (0..main.strict_mul(width)).map(k);
        let visits = d.upload(rows_k.collect()).unwrap();
        for visit in [1, main, main.strict_add(1)] {
            let sum = d.recall(&x, &recalled, &halves, &visits, visit).unwrap();
            d.read_totals().unwrap();
            let bits = u16::from_bytes(&d.client.read_one(sum.handle).unwrap()).to_vec();
            let row = f32::from(u8::try_from(visit.min(main).strict_sub(1)).unwrap());
            for (i, &b) in bits.iter().enumerate() {
                let (gain, root) = if i % 2 == 0 { (0.25, 2.0) } else { (0.5, 0.5) };
                let x = [0.0f32, 1.0, 2.0][i % 3];
                let expected = (x + gain * root + row).to_bits() >> 16;
                assert_eq!(u32::from(b), expected, "visit {visit} {i}");
            }
        }
        let droot = d.zeros(n).unwrap();
        let gains = d.zeros(GAIN_LANES.strict_mul(width)).unwrap();
        let vectors = d
            .zeros(GAIN_LANES.strict_mul(main).strict_mul(width))
            .unwrap();
        for (dx, visit) in [(&last, main), (&first, 1)] {
            let partials = [&droot, &gains, &vectors];
            d.recall_backward(dx, &recalled, &gain, partials, visit)
                .unwrap();
        }
        let dgain = d.zeros(width).unwrap();
        let dvisits = d.zeros(main.strict_mul(width)).unwrap();
        d.recall_totals(&gains, &vectors, &dgain, &dvisits).unwrap();
        d.read_totals().unwrap();
        let droot = d.read_values(&droot).unwrap();
        for (i, x) in droot.into_iter().enumerate() {
            let expected = 0.25 * row(i) + 0.25;
            assert_eq!(x.to_bits(), expected.to_bits(), "{i}");
        }
        // Sum of dX over rows: 128 at visit 1, 32 x (0 + 1 + 2 + 3) at `main`.
        for (c, x) in d.read_values(&dgain).unwrap().into_iter().enumerate() {
            let expected = if c % 2 == 0 { 640.0f32 } else { 160.0 };
            assert_eq!(x.to_bits(), expected.to_bits(), "{c}");
        }
        for (i, x) in d.read_values(&dvisits).unwrap().into_iter().enumerate() {
            let expected = match i / width {
                0 => 128.0f32,
                k if k == main.strict_sub(1) => 192.0,
                _ => 0.0,
            };
            assert_eq!(x.to_bits(), expected.to_bits(), "{i}");
        }
        let poison = d.upload(vec![f32::NAN; n]).unwrap();
        d.recall_backward(&poison, &recalled, &gain, [&first, &gains, &vectors], 1)
            .unwrap();
        assert_eq!(d.read_totals().unwrap_err().kind(), ErrorKind::InvalidData);
    });
}

fn check_bank(d: &mut Dispatch) {
    // Head 8 has a nonzero map, but partner 9 has uniform attention.
    // M and fresh S vanish, so that map halves exactly. The same impulses
    // in other banks must survive without affecting either softmax.
    let n = 2 * 64 * 1024;
    let row = 70usize.strict_mul(1024);
    let active = row.strict_add(512);
    // Board 1, query 6, bank head 0, key 0 in the compact bank layout.
    let bank = 64 * 256 + 6 * 256;
    let others = [0, 256, 768].map(|i| row.strict_add(i));
    let mut e = vec![0u16; n];
    let mut h = vec![0.0f32; n];
    for i in others.into_iter().chain([active]) {
        e[i] = 0x3f80;
        h[i] = 1.0;
    }
    let compact = d.upload(vec![4u32]).unwrap();
    let shift = d.zeros(16 * 225).unwrap();
    let e = d.upload(e).unwrap();
    // Zero Q and K. Both blocks read key 0 of V in channel 0 of the four
    // impulse heads.
    let qk = d.upload(vec![0u16; n]).unwrap();
    let mut v = vec![0u16; n];
    for i in others.into_iter().chain([active]) {
        v[i - 6 * 1024] = 0x3f80;
    }
    let v = d.upload(v).unwrap();
    let ([route_y, _, sc, a], _) = d.board_route(&shift, &qk, &qk, &v, &e, 2).unwrap();
    let next = d.route_map(&a, &sc, e, 2).unwrap();
    let (y, saved, _) = d.board_map(&shift, &qk, &qk, &v, &next.e, 2).unwrap();
    let h = d.upload(h).unwrap();
    let b = d.zeros(n / 4).unwrap();
    let (t, transport) = next.route.as_ref().unwrap();
    let [x, gc, df] = d.route_feedback(&b, t, &h, transport).unwrap();
    // The route's softmax reverse with zero dY V, as its fused kernel does.
    d.backward(&compact, &a, &x, n / 4 / KEYS).unwrap();
    d.map_backward(&df, &h, &x, 2).unwrap();
    d.read_totals().unwrap();
    let bytes = d.client.read_one(next.e.handle).unwrap();
    let e = u16::from_bytes(&bytes);
    let de = d.read_values(&h).unwrap();
    let ds = d.read_values(&x).unwrap()[bank] + d.read_values(&gc).unwrap()[bank];
    assert_eq!(e[active], 0x3f00);
    // With partner 9 uniform and receiving no feedback, only the half
    // carry and the centered half through tanh(0) reach head 8.
    assert_eq!(de[active].to_bits(), 0.5f32.to_bits());
    assert_eq!(ds.to_bits(), (63.0f32 / 128.0).to_bits());
    for i in others {
        assert_eq!(e[i], 0x3f80, "{i}");
        assert_eq!(de[i].to_bits(), 1.0f32.to_bits(), "{i}");
    }
    let p = d.read_values(&a).unwrap();
    assert!(p[bank] > p[bank.strict_add(1)]);
    let saved = u16::from_bytes(&d.client.read_one(saved.handle).unwrap()).to_vec();
    assert_eq!(saved[bank], 0x3f00);
    for y in [route_y, y] {
        let y = u16::from_bytes(&d.client.read_one(y.handle).unwrap()).to_vec();
        assert!(y[active] > 0x3c80 && y[active] < 0x3f80, "{}", y[active]);
        for i in others {
            assert_eq!(y[i], 0x3c80, "{i}");
        }
    }
}

fn check_policy(d: &mut Dispatch) {
    // Orthogonal U and W give uniform scores. The last origin and last
    // suffix carry 2 and 1 in different channels on both boards.
    let n = KEYS * policy::WIDTH;
    let mut row = vec![0u16; n];
    row[63 * policy::WIDTH] = 0x4000;
    row[n.strict_sub(1)] = 0x3f80;
    let uw = d.upload(row.repeat(2)).unwrap();
    let targets = d.upload(vec![20_479u32, 0]).unwrap();
    let scores = d.zeros(2 * MOVE_COUNT).unwrap();
    d.loss(&scores, &targets).unwrap();
    let duw = d
        .policy_backward(&targets, None, &scores, &uw, 2.0)
        .unwrap();
    d.read_totals().unwrap();
    let values = d.read_values(&duw).unwrap();
    // BF16 rounding of (1/20480 - indicator)/16.
    let positive = 205.0f32 / 67_108_864.0;
    for (row, g) in values.chunks(n).zip([-1.0 / 16.0, positive]) {
        assert_eq!(row[63].to_bits(), positive.to_bits());
        assert_eq!(row[63 * policy::WIDTH + 63].to_bits(), g.to_bits());
        assert_eq!(row[63 * policy::WIDTH + 320].to_bits(), (2.0 * g).to_bits());
    }
}

fn check_maps(d: &mut Dispatch) {
    let (heads, a, e) = paired(d);
    let (_, transport) = d.transport(&a, &e, 0).unwrap();
    let n = KEYS * maps::WIDTH;
    let mut t = vec![0.0f32; n];
    let mut h = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    // H = future + Buse/2. In head 1 only L[4,0] = 1 survives.
    for (head, q, k, future) in [(1, 4, 0usize, 3.0), (2, 9, 9, 1.0)] {
        h[cell(head, q, k)] = future;
        h[cell(head, q, k.strict_add(1))] = 1.0;
        b[cell(head, q, k)] = 2.0;
        b[cell(head, q, k.strict_add(1))] = -2.0;
    }
    let probe = cell(2, 9, 9);
    t[probe] = 0.462_117_16;
    let t = d.upload(t).unwrap();
    let h = d.upload(h).unwrap();
    let b = d.upload(b).unwrap();
    let [x, gc, df] = d.route_feedback(&b, &t, &h, &transport).unwrap();
    // The route's softmax reverse with zero dY V, as its fused kernel does.
    d.backward(&heads, &a, &x, n / KEYS).unwrap();
    d.map_backward(&df, &h, &x, 0).unwrap();
    d.read_totals().unwrap();
    let gc = d.read_values(&gc).unwrap();
    let ds = d.read_values(&x).unwrap();
    let ds = ds.iter().zip(&gc).map(|(x, g)| x + g).collect::<Vec<_>>();
    let de = d.read_values(&h).unwrap();
    // Partner and own dR impulses give B=(3/128)(125/128)(63/8192).
    // The own dS subtracts 1/32; odd J transposes into row 2, not 6.
    let scale = 134_217_728.0f32;
    for (actual, units) in [
        (ds[cell(0, 0, 2)], 23_625.0f32),
        (ds[cell(1, 4, 6)], -4_170_679.0),
        (de[cell(1, 4, 6)], 23_625.0 / 2.0),
        (de[cell(1, 2, 6)], 8066.0),
        (de[cell(1, 2, 7)], -8190.0),
        (de[cell(1, 6, 2)], 2.0),
    ] {
        assert_eq!(actual.to_bits(), (units / scale).to_bits(), "{units}");
    }
    assert_eq!(de[probe].to_bits(), 1.0f32.to_bits());
    // tanh(.5) without carry rounding. Allow a few FP32 operations for the
    // derivative and centering in the uniform head.
    let value = ds[probe];
    assert!(
        (value - (63.0 / 64.0) * 0.786_447_7).abs() <= 2e-6,
        "{value}"
    );
    // A NaN route reaches only dF, which this reverse leaves to the map
    // update: the fused transport product's own status must veto.
    let poisoned = Transport {
        r: d.upload(vec![f32::NAN; n]).unwrap(),
        ..transport
    };
    let h = d.zeros(n).unwrap();
    d.route_feedback(&b, &t, &h, &poisoned).unwrap();
    assert!(d.read_totals().is_err());
}

fn check_update(d: &mut Dispatch) {
    let layout = layout(d.size);
    let offsets = d.upload(layout.offsets.clone()).unwrap();
    let n = layout.values;
    let adam = n.strict_sub(layout.adam);
    let mut state = Training {
        layout,
        offsets,
        step: 0,
        master: d.zeros(n).unwrap(),
        first: d.zeros(n).unwrap(),
        second: d.zeros(adam).unwrap(),
    };
    // Global clip maps (3,4) to (.6,.8) across the last tall matrix
    // W[511,17] and the displacement tail. Then advance with zero gradient.
    let hidden = 1_965_841;
    let tail = n.strict_sub(1);
    let mut g = vec![0.0f32; n];
    g[hidden] = 3.0;
    g[tail] = 4.0;
    // Five BF16 polynomial steps from X = 1 end at 0.698_220_7, emulated
    // exactly: products of one nonzero BF16 pair are exact in FP32.
    for (step, m, first, second, w, weight) in [
        (1, 0.03, 0.08, 0.032, -0.031_597_864f32, -0.001f32),
        (2, 0.0285, 0.072, 0.0304, -0.063_195_73, -0.001_678_647_7),
    ] {
        let values = d.upload(g).unwrap();
        let (_, total) = d
            .gradient_norm(&state.layout, &state.offsets, &values)
            .unwrap();
        d.read_totals().unwrap();
        d.read_update(
            &mut state,
            Gradient { values, total },
            1.0,
            1.0,
            &[],
            None,
            1.0,
        )
        .unwrap();
        assert_eq!(state.step, step);
        // Same moment and Adam bounds as update::tests. The Muon rate and
        // its square root add at most a few FP32 ulps to the emulated weight.
        let eps = 4.0 * f32::EPSILON;
        let tolerance = 2.0 * eps * w.abs();
        for (tensor, i, x, tx, y, ty) in [
            (
                &state.master,
                hidden,
                w,
                tolerance,
                weight,
                4.0 * eps * weight.abs(),
            ),
            (&state.first, hidden, m, eps * m, first, eps * first),
        ] {
            let values = d.read_values(tensor).unwrap();
            assert!((values[i] - x).abs() <= tx, "{step} {x}");
            assert!((values[tail] - y).abs() <= ty, "{step} {y}");
            assert!((0..tail).all(|j| j == i || values[j].abs().to_bits() == 0));
        }
        let values = d.read_values(&state.second).unwrap();
        let last = adam.strict_sub(1);
        assert!((values[last] - second).abs() <= eps * second, "{step}");
        assert!(values[..last].iter().all(|x| x.abs().to_bits() == 0));
        g = vec![0.0f32; n];
    }
    g[tail] = f32::NAN;
    let gradient = d.upload(g).unwrap();
    d.gradient_norm(&state.layout, &state.offsets, &gradient)
        .unwrap();
    let error = d.read_totals().unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidData);
    assert_eq!(state.step, 2);
}

fn initial_training(d: &mut Dispatch) -> Training {
    let layout = layout(d.size);
    let offsets = d.upload(layout.offsets.clone()).unwrap();
    let n = layout.values;
    let master = d.read_initial(&layout, &offsets, SEED).unwrap();
    return Training {
        second: d.zeros(n.strict_sub(layout.adam)).unwrap(),
        first: d.zeros(n).unwrap(),
        layout,
        offsets,
        master,
        step: 0,
    };
}

fn check_training(d: &mut Dispatch) {
    let mut state = initial_training(d);
    let layout = &state.layout;
    let mut model = d.read_model(layout, &state.master).unwrap();
    let batch = || {
        let mut input = "e2e4 e7e5 g1f3 b8c6\nd2d4 d7d5\n".as_bytes();
        read_batch(&mut input, &mut None, 2, BATCH_ROOTS)
            .unwrap()
            .unwrap()
    };
    // Independent pre-clip probe. Do not split the real train_step's
    // terminal check or read intermediate results while an update is pending.
    let exits = deepest(d.size.shape().4);
    let saved = d.forward(&model, batch(), &exits, true, 0.0).unwrap();
    d.loss(&saved.head.logits, &saved.targets).unwrap();
    let slab = d.zeros(layout.values).unwrap();
    d.sync_writes().unwrap();
    let grad = d.gradients(layout, &slab).unwrap();
    let calls = d
        .reverse(layout, &model, &grad, saved, 1, 6, &exits, false, None)
        .unwrap();
    d.merge_tied(&slab, &grad, &calls, false).unwrap();
    d.read_totals().unwrap();
    // Read each logical group independently of the physical merge spans.
    // train_step draws the Pilot mix for both sizes: 3 then 1 visits.
    let (middle, steps) = match d.size {
        Size::Pilot => (37usize..53, &[3, 1][..]),
        Size::Xl => (53..117, &[3][..]),
    };
    assert_eq!(calls.len(), d.size.shape().4);
    let (groups, _) = layout.offsets.as_chunks::<2>();
    for i in middle.clone() {
        let [start, n] = groups[i].map(|x| usize::try_from(x).unwrap());
        let read = |parent| {
            let view = d.view::<f32>(parent, start, n).unwrap();
            d.read_values(&view).unwrap()
        };
        let mut sum = read(&calls[0]);
        for call in &calls[1..] {
            for (value, contribution) in sum.iter_mut().zip(read(call)) {
                *value += contribution;
            }
        }
        for (j, (actual, expected)) in (0..).zip(read(&slab).into_iter().zip(sum)) {
            assert_eq!(actual.to_bits(), expected.to_bits(), "{i} {j}");
        }
    }
    drop((grad, calls, slab));
    let mut before = d.read_values(&state.master).unwrap();
    for &expected in steps {
        let (next, depth, mean) = d.train_step(&mut state, model, batch()).unwrap();
        model = next;
        assert_eq!(depth, expected);
        assert!(mean.is_finite());
        let after = d.read_values(&state.master).unwrap();
        // Feature, start event, final gain, policy, route Q and use Q.
        let (groups, _) = state.layout.offsets.as_chunks::<2>();
        for group in [
            0,
            3,
            11,
            12,
            middle.start.strict_add(2),
            middle.start.strict_add(10),
        ] {
            let [start, len] = groups[group].map(|x| usize::try_from(x).unwrap());
            let len = if group == 3 { d.size.shape().1 } else { len };
            assert!(
                (start..start.strict_add(len)).any(|i| before[i].to_bits() != after[i].to_bits()),
                "{group} {depth}"
            );
        }
        before = after;
    }
    if d.size == Size::Xl {
        check_passes(d, &state, &model);
    }
}

fn check_passes(d: &mut Dispatch, state: &Training, model: &Model<Projection>) {
    let batch = |line: &str| {
        read_batch(&mut line.as_bytes(), &mut None, 2, BATCH_ROOTS)
            .unwrap()
            .unwrap()
    };
    let short = "d2d4 d7d5\n";
    let long = "e2e4 e7e5 g1f3\n";
    let tensors = [&state.master, &state.first, &state.second];
    let before = tensors.map(|tensor| d.read_values(tensor).unwrap());
    let mut poison = batch(short);
    poison.features[0] = f32::NAN;
    let veto = d
        .read_accumulation(state, model, vec![poison], 2, &[1])
        .unwrap();
    assert!(veto.is_none());
    for (tensor, old) in tensors.into_iter().zip(before) {
        let new = d.read_values(tensor).unwrap();
        for (a, b) in old.into_iter().zip(new) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    // After the veto attempt 8, which logs score peaks, uses the same draws
    // in both partitions. Two visits exercise the two-slab tied merge.
    let whole = vec![batch(&format!("{short}{long}"))];
    let split = vec![batch(short), batch(long)];
    let [a, b] = [whole, split].map(|passes| {
        let (gradient, mean, norm, _, diag) = d
            .read_accumulation(state, model, passes, PEAK_ATTEMPTS, &[0, 1])
            .unwrap()
            .unwrap();
        (d.read_values(&gradient.values).unwrap(), mean, norm, diag)
    });
    // Same five losses summed in the same order in FP64.
    assert_eq!(a.1.to_bits(), b.1.to_bits());
    let whole = batch(&format!("{short}{long}"));
    check_diagnostics(d, model, whole, a.2, &a.3, &b.3);
    // FP32 rejection screen at each group's peak, not an ISA guarantee.
    // At most 5*64 terms per wide dot, 4 visits and a pass join. Only
    // displacement folds 5*64 terms across all 39 calls. Budget one ulp
    // per term in both orders (2*gamma_n).
    let (groups, _) = state.layout.offsets.as_chunks::<2>();
    for (group, pair) in (0..).zip(groups) {
        let [start, n] = pair.map(|x| usize::try_from(x).unwrap());
        let range = start..start.strict_add(n);
        let x = &a.0[range.clone()];
        let peak = x.iter().map(|v| v.abs()).fold(0.0, f32::max);
        let terms = if group == 2 {
            39.0 * 320.0
        } else {
            320.0 + 4.0
        };
        let nu = terms * f32::EPSILON;
        let bound = 2.0 * nu / (1.0 - nu) * peak;
        for (i, (&left, &right)) in (0..).zip(x.iter().zip(&b.0[range])) {
            assert!(
                (left - right).abs() <= bound,
                "group {group} cell {i}: {left} vs {right} +/- {bound}"
            );
        }
    }
}

// Largest |Q·K|/8 of BF16 [board, square, head, channel] rows over boards
// and heads in FP64, and the largest sum of absolute products of a dot, /8.
fn score_peak(q: &[u16], k: &[u16], width: usize) -> (f64, f64) {
    let value = |bits: u16| f64::from(f32::from_bits(u32::from(bits) << 16));
    let (mut peak, mut size) = (0.0f64, 0.0f64);
    for board in 0..q.len() / KEYS.strict_mul(width) {
        let at = |square: usize, head: usize| {
            (board.strict_mul(KEYS).strict_add(square))
                .strict_mul(width)
                .strict_add(head.strict_mul(CHANNELS))
        };
        for head in 0..width / CHANNELS {
            for i in 0..KEYS {
                for j in 0..KEYS {
                    let terms = (0..CHANNELS).map(|c| {
                        value(q[at(i, head).strict_add(c)]) * value(k[at(j, head).strict_add(c)])
                    });
                    let (dot, abs) = terms.fold((0.0, 0.0), |(s, t), x| (s + x, t + x.abs()));
                    peak = peak.max(dot.abs() / 8.0);
                    size = size.max(abs / 8.0);
                }
            }
        }
    }
    return (peak, size);
}

// The logged diagnostics of one update in two partitions (a, b) against a
// separate forward of the same games, which repeats the update's forward.
fn check_diagnostics(
    d: &mut Dispatch,
    model: &Model<Projection>,
    batch: Batch,
    norm: f32,
    a: &Diagnostics,
    b: &Diagnostics,
) {
    // Same boards, same products: per-board results do not depend on passes.
    let bits = |x: &Diagnostics| x.peaks.iter().map(|p| p.to_bits()).collect::<Vec<_>>();
    assert_eq!(bits(a), bits(b));
    assert_eq!(a.log_z.to_bits(), b.log_z.to_bits());
    // The total and the four part sums cover at most 141 nonnegative FP32
    // partials each way (140 units each), plus a root and a square per norm
    // (3 units each).
    let total = f64::from(norm).powi(2);
    let parts = a.rest.iter().fold(f64::from(a.middle).powi(2), |s, &x| {
        s + f64::from(x).powi(2)
    });
    let eps = f64::from(f32::EPSILON);
    assert!(a.middle > 0.0 && a.rest.iter().all(|&x| x > 0.0));
    assert!(
        (parts - total).abs() <= 429.0 * eps * total,
        "{parts} vs {total}"
    );

    let saved = d.forward(model, batch, &[0, 1], true, 0.0).unwrap();
    d.read_totals().unwrap();
    let logits = d.read_values(&saved.head.logits).unwrap();
    let (rows, _) = logits.as_chunks::<MOVE_COUNT>();
    let sum = rows
        .iter()
        .map(|row| {
            let top = row.iter().fold(f64::MIN, |m, &x| m.max(f64::from(x)));
            let total: f64 = row.iter().map(|&x| (f64::from(x) - top).exp()).sum();
            top + total.ln()
        })
        .sum::<f64>();
    let log_z = sum / f64::from(u32::try_from(rows.len()).unwrap());
    // The bound policy_on_sm120 allows each FP32 loss against FP64.
    assert!(
        (a.log_z - log_z).abs() <= 2e-5 * log_z.abs().max(1.0),
        "{log_z}"
    );
    let read =
        |t: &TensorHandle| u16::from_bytes(&d.client.read_one(t.handle.clone()).unwrap()).to_vec();
    let calls = saved
        .visits
        .iter()
        .flat_map(|v| v.pairs.iter().flat_map(|p| [&p.route, &p.use_block]));
    assert_eq!(a.peaks.len(), model.middle.len().strict_mul(2));
    for (call, board) in (0..).zip(calls) {
        let [q, k] = [&board.read.q, &board.read.k].map(read);
        let (peak, size) = score_peak(&q, &k, d.size.shape().0);
        // 64 exact BF16 products summed in FP32 by the matrix units, which
        // need not round to nearest: two units per addition.
        let error = (f64::from(a.peaks[call]) - peak).abs();
        assert!(
            error <= 128.0 * eps * size,
            "call {call}: {} vs {peak}",
            a.peaks[call]
        );
    }
}

#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn step() {
    check(|d| {
        block::live_tests::check_history(d);
        if d.size == Size::Pilot {
            check_policy(d);
            check_maps(d);
        }
        check_training(d);
        if d.size == Size::Pilot {
            check_update(d);
        }
    });
}

// One visit: no middle block's input depends on its own weights. A scale of
// exactly 1/2 commutes with the BF16 casts, the NVFP4 global scale and the
// FP32 sums, so the clipped block's peak is exactly tau = peak / 4.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn qk_clip() {
    check(|d| {
        let state = initial_training(d);
        let peaks = |d: &mut Dispatch| {
            let model = d.read_model(&state.layout, &state.master).unwrap();
            let mut input = "e2e4 e7e5 g1f3 b8c6\nd2d4 d7d5\n".as_bytes();
            let batch = read_batch(&mut input, &mut None, 2, BATCH_ROOTS)
                .unwrap()
                .unwrap();
            d.peaks = Some(Vec::new());
            d.forward(&model, batch, &[1], true, 0.0).unwrap();
            let found = d.peaks.take().unwrap();
            d.read_totals().unwrap();
            let top = |qk| {
                d.read_values(qk)
                    .unwrap()
                    .into_iter()
                    .fold(0.0f32, f32::max)
            };
            found.iter().map(top).collect::<Vec<_>>()
        };
        let before = d.read_values(&state.master).unwrap();
        let old = peaks(d);
        let top = old.iter().copied().fold(0.0f32, f32::max);
        d.scale_groups(&state, &qk_clips(&old, d.size, top))
            .unwrap();
        let same = d.read_values(&state.master).unwrap();
        assert!(
            before
                .iter()
                .zip(&same)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );

        let last = old.len().strict_sub(1);
        let tau = old[last] / 4.0;
        let mut only = vec![0.0f32; last];
        only.push(old[last]);
        let clips = qk_clips(&only, d.size, tau);
        assert_eq!(clips.len(), 2);
        d.scale_groups(&state, &clips).unwrap();
        d.sync_writes().unwrap();
        let after = d.read_values(&state.master).unwrap();
        let (groups, _) = state.layout.offsets.as_chunks::<2>();
        let scaled = clips.iter().map(|&(group, s)| {
            assert_eq!(s.to_bits(), 0.5f32.to_bits());
            let [start, n] = groups[group].map(|x| usize::try_from(x).unwrap());
            start..start.strict_add(n)
        });
        let scaled = scaled.collect::<Vec<_>>();
        for (i, (a, b)) in (0..).zip(before.iter().zip(&after)) {
            let expected = if scaled.iter().any(|r| r.contains(&i)) {
                a * 0.5
            } else {
                *a
            };
            assert_eq!(b.to_bits(), expected.to_bits(), "{i}");
        }
        let new = peaks(d);
        for (b, (x, y)) in (0..).zip(old.iter().zip(&new)) {
            let expected = if b == last { tau } else { *x };
            assert_eq!(y.to_bits(), expected.to_bits(), "{b}: {x} -> {y}");
        }
    });
}

// ALLDEPTHS is linear in its exits: the gradient for weights W is the sum
// over exits k of W_k / sum W times the gradient with exit k alone (K = k
// visits; the forward up to exit k is the same). Shares that are powers of
// two scale BF16 G exactly, so a group differs only by NVFP4 stochastic
// rounding of G: an exit's draw code, and in a tied visit one rounding of
// the exits' summed G instead of one per exit. Each group's L2 error is held
// to twice the L2 gap between two draws of the reference (attempts 3 and 5),
// plus four FP32 ulps of each merged term. A group with no NVFP4 product in
// its backward (policy, final gain, last finish block) has no gap, so it
// must match to those ulps.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn exits_sum_gradients() {
    check(|d| {
        let state = initial_training(d);
        let model = d.read_model(&state.layout, &state.master).unwrap();
        let weights = match d.size {
            Size::Pilot => &[1, 0, 1][..],
            Size::Xl => &[1, 0, 2, 1],
        };
        let total = weights.iter().sum::<u32>();
        let gradient = |d: &mut Dispatch, attempt, exits: &[u32]| {
            let mut input = "e2e4 e7e5 g1f3 b8c6\nd2d4 d7d5\n".as_bytes();
            let batch = read_batch(&mut input, &mut None, 2, BATCH_ROOTS)
                .unwrap()
                .unwrap();
            let (g, ..) = d
                .read_accumulation(&state, &model, vec![batch], attempt, exits)
                .unwrap()
                .unwrap();
            d.read_values(&g.values).unwrap()
        };
        // The deepest exit first, as merge_visits adds them.
        let reference = |d: &mut Dispatch, attempt| {
            let mut sum = vec![0.0f32; state.layout.values];
            let mut size = sum.clone();
            for (i, &w) in weights.iter().enumerate().rev().filter(|&(_, &w)| w > 0) {
                let share =
                    f32::from(u16::try_from(w).unwrap()) / f32::from(u16::try_from(total).unwrap());
                let g = gradient(d, attempt, &deepest(i.strict_add(1)));
                for ((s, a), x) in sum.iter_mut().zip(&mut size).zip(g) {
                    *s += x * share;
                    *a += (x * share).abs();
                }
            }
            (sum, size)
        };
        let all = gradient(d, 3, weights);
        let (a, size) = reference(d, 3);
        let (b, _) = reference(d, 5);
        let l2 = |x: &[f32], y: &[f32]| {
            let squares = x
                .iter()
                .zip(y)
                .map(|(&p, &q)| (f64::from(p) - f64::from(q)).powi(2));
            squares.sum::<f64>().sqrt()
        };
        let eps = f64::from(f32::EPSILON);
        let (groups, _) = state.layout.offsets.as_chunks::<2>();
        for (group, pair) in (0..).zip(groups) {
            let [start, n] = pair.map(|x| usize::try_from(x).unwrap());
            let r = start..start.strict_add(n);
            let error = l2(&all[r.clone()], &a[r.clone()]);
            let gap = l2(&a[r.clone()], &b[r.clone()]);
            let ulps = 4.0 * eps * l2(&size[r], &vec![0.0; n]);
            println!(
                "width {} group {group}: error {error:e} gap {gap:e}",
                d.size.shape().0
            );
            assert!(
                error <= 2.0 * gap + ulps,
                "group {group}: {error} > 2 * {gap} + {ulps}"
            );
        }
    });
}

// One update from the initial weights, without and with MuonH. Moments and
// AdamW weights do not depend on it. With it every hidden matrix keeps its
// FP64 norm up to the FP32 sums of both squared norms (k = n/256 terms per
// unit, then 256 partials: gamma_(k+255) each, Higham (4.4)), plus a unit
// each for the square root, quotient and product. Pilot has no decay, so
// there each matrix is the plain update times s = |W| / |W'| and its drift
// slot holds |s - 1|.
#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn sphere() {
    use crate::expansion::REDUCE;
    check(|d| {
        let state = initial_training(d);
        let model = d.read_model(&state.layout, &state.master).unwrap();
        let mut input = "e2e4 e7e5 g1f3 b8c6\nd2d4 d7d5\n".as_bytes();
        let batch = read_batch(&mut input, &mut None, 2, BATCH_ROOTS)
            .unwrap()
            .unwrap();
        let (gradient, ..) = d
            .read_accumulation(&state, &model, vec![batch], 1, &[1])
            .unwrap()
            .unwrap();
        drop(model);
        let layout = &state.layout;
        let g = d.read_values(&gradient.values).unwrap()[..layout.values].to_vec();
        let tensors = [&state.master, &state.first, &state.second];
        let before = tensors.map(|t| d.read_values(t).unwrap());
        let spans = layout.hidden.iter().flat_map(|&(i, o, count, start)| {
            let n = i.strict_mul(o);
            (0..count).map(move |m| {
                let at = start.strict_add(m.strict_mul(n));
                at..at.strict_add(n)
            })
        });
        let drift = d.zeros(spans.clone().count()).unwrap();
        let [plain, on] = [None, Some(&drift)].map(|sphere| {
            let [master, first, second] = before.clone().map(|v| d.upload(v).unwrap());
            let mut state = Training {
                layout: model::layout(d.size),
                offsets: d.upload(layout.offsets.clone()).unwrap(),
                master,
                first,
                second,
                step: 0,
            };
            let values = d.upload(g.clone()).unwrap();
            let (_, total) = d
                .gradient_norm(&state.layout, &state.offsets, &values)
                .unwrap();
            d.read_totals().unwrap();
            let gradient = Gradient { values, total };
            d.read_update(&mut state, gradient, 1.0, 1.0, &[], sphere, 1.0)
                .unwrap();
            [&state.master, &state.first, &state.second].map(|t| d.read_values(t).unwrap())
        });
        let [a, b] = [&plain, &on].map(|[w, m, v]| w[layout.adam..].iter().chain(m).chain(v));
        assert!(a.zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
        let norm = |w: &[f32]| w.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
        let unit = f64::from(f32::EPSILON) / 2.0;
        let mut worst = 0.0f64;
        for (range, slot) in spans.zip(d.read_values(&drift).unwrap()) {
            let k = range.len().div_ceil(REDUCE).strict_add(REDUCE - 1);
            let k = f64::from(u32::try_from(k).unwrap()) * unit;
            let bound = k / (1.0 - k) + 3.0 * unit;
            let radius = norm(&before[0][range.clone()]);
            let error = (norm(&on[0][range.clone()]) / radius - 1.0).abs();
            worst = worst.max(error);
            assert!(error <= bound, "{range:?}: {error} > {bound}");
            if d.size == Size::Pilot {
                let s = radius / norm(&plain[0][range.clone()]);
                let slot = f64::from(slot);
                assert!(
                    (slot - (s - 1.0).abs()).abs() <= s * bound,
                    "{range:?}: {slot} vs {s}"
                );
                for (x, y) in plain[0][range.clone()].iter().zip(&on[0][range]) {
                    let x = f64::from(*x);
                    assert!((f64::from(*y) - x * s).abs() <= s * bound * x.abs());
                }
            }
        }
        let width = d.size.shape().0;
        println!("width {width}: largest relative norm change {worst:e}");
    });
}

#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn uci() {
    use std::fmt::Write;

    check(|d| {
        if d.size == Size::Pilot {
            return;
        }
        for depth in [1, 2, d.size.shape().4] {
            let layout = layout(d.size);
            let offsets = d.upload(layout.offsets.clone()).unwrap();
            let master = d.read_initial(&layout, &offsets, SEED).unwrap();
            let model = d.read_model(&layout, &master).unwrap();
            let line = "e2e4 e7e5 g1f3 b8c6\n";
            let batch = read_batch(&mut line.as_bytes(), &mut None, 1, BATCH_ROOTS)
                .unwrap()
                .unwrap();
            let logits = d
                .forward(&model, batch, &deepest(depth), true, 0.0)
                .unwrap()
                .head
                .logits;
            d.read_totals().unwrap();
            let rows = d.read_values(&logits).unwrap();
            let (decisions, mass, top) = d
                .read_illegal(&model, &mut line.as_bytes(), 1, BATCH_ROOTS, depth)
                .unwrap();
            drop((model, master, offsets));
            let mean = mass / f64::from(decisions);
            assert!((0.0..=1.0).contains(&mean), "depth {depth}: {mean}");
            let mut tops = 0;
            // Row t of the training game sees only its first t moves: the start,
            // then Black, White and Black to move, the last row included.
            let mut game = game::initial();
            let mut input = String::from("uci\nisready\nucinewgame\n");
            let mut expected =
                String::from("id name Calypso XL\nid author chess-wm\nuciok\nreadyok\n");
            let (rows, _) = rows.as_chunks::<MOVE_COUNT>();
            let mut played = String::new();
            for (row, text) in rows.iter().zip(line.split_whitespace()) {
                writeln!(input, "position startpos moves{played}\ngo wtime 1 btime 1").unwrap();
                let mv = game::choose(&game, row).unwrap();
                writeln!(expected, "bestmove {mv}").unwrap();
                let options = game::legal_moves(&game);
                let legal = options.iter().map(|&mv| {
                    let cell = game::play(&mut game.clone(), mv).unwrap();
                    row[cell]
                });
                let peak = row.iter().copied().fold(f32::MIN, f32::max);
                tops += u32::from(legal.fold(f32::MIN, f32::max) < peak);
                let next = game::parse_uci(&game, text).unwrap();
                game::play(&mut game, next).unwrap();
                write!(played, " {text}").unwrap();
            }
            assert_eq!((decisions, top), (4, tops), "depth {depth}");
            input.push_str("quit\n");
            let mut output = Vec::new();
            read_write_uci(
                &d.client,
                None,
                Some(depth),
                &mut input.as_bytes(),
                &mut output,
                |_| Ok(()),
            )
            .unwrap();
            assert_eq!(
                String::from_utf8(output).unwrap(),
                expected,
                "depth {depth}"
            );
        }
    });
}

#[test]
#[ignore = "requires an SM120 GPU"]
fn xl_update_timing() {
    time_xl_updates(1024, false, None);
}

#[test]
#[ignore = "requires an SM120 GPU"]
fn xl_update_timing_sphere() {
    time_xl_updates(1024, true, None);
}

#[test]
#[ignore = "requires an SM120 GPU"]
fn xl_update_timing_2048() {
    time_xl_updates(2048, false, None);
}

#[test]
#[ignore = "requires an SM120 GPU"]
fn xl_update_timing_4096() {
    time_xl_updates(4096, false, None);
}

// ALLDEPTHS at the run's pass: four visits with an exit after each.
#[test]
#[ignore = "requires an SM120 GPU"]
fn xl_update_timing_alldepths() {
    time_xl_updates(1088, false, Some(&[1, 1, 1, 1]));
}

// One pass of `roots` real moves per update on the training path, with or
// without MuonH, at drawn depths or with fixed ALLDEPTHS exits. The
// projection is a real 8,192-move update: 8,192 / roots passes, one update.
fn time_xl_updates(roots: u32, sphere: bool, exits: Option<&[u32]>) {
    use cubecl::MemoryScope;
    use std::fmt::Write;
    use std::time::SystemTime;

    const WARMUP: u32 = 2;
    const TIMED: u32 = 10;

    // As in whole_game_batches, the knights return together only every 40 plies.
    let game = |plies: u32| {
        let mut game = String::from("f2f3 d7d5 g2g4 e7e5");
        let white = "b1a3 a3c4 c4e3 e3g2 g2f4 f4d3 d3f2 f2e4 e4c3 c3b1";
        let black = "b8a6 a6c5 c5d7 d7b8";
        let pairs = white.split(' ').cycle().zip(black.split(' ').cycle());
        for (w, b) in pairs.take(usize::try_from(plies.strict_sub(4) / 2).unwrap()) {
            write!(game, " {w} {b}").unwrap();
        }
        game.push('\n');
        game
    };
    // Games of 128 plies, then one with the rest.
    let rest = roots % 128;
    let count = usize::try_from(roots / 128).unwrap();
    let mut games = game(128).repeat(count);
    if rest > 0 {
        games.push_str(&game(rest));
    }
    let count = count.strict_add(usize::from(rest > 0));
    check(|d| {
        if d.size == Size::Pilot {
            return;
        }
        let mut state = initial_training(d);
        let mut model = d.read_model(&state.layout, &state.master).unwrap();
        let matrices = state.layout.hidden.iter().map(|h| h.2).sum::<usize>();
        let drift = sphere.then(|| d.zeros(matrices).unwrap());
        let mut passes = 0.0;
        let mut updates = 0.0;
        let mut min = f64::MAX;
        let mut max = 0.0f64;
        // Fast (one visit) and main attempts: summed passes_ms and count.
        let mut by_visits = [(0.0, 0u32); 2];
        for attempt in 1..=WARMUP.strict_add(TIMED) {
            let batch = read_batch(&mut games.as_bytes(), &mut None, count, BATCH_ROOTS)
                .unwrap()
                .unwrap();
            assert_eq!(batch.targets.len(), usize::try_from(roots).unwrap());
            let start = SystemTime::now();
            let exits =
                exits.map_or_else(|| deepest(draw(attempt, 0, &[1, 0, 0, 2])), <[_]>::to_vec);
            let depth = exits.len();
            let (gradient, loss, ..) = d
                .read_accumulation(&state, &model, vec![batch], attempt, &exits)
                .unwrap()
                .expect("XL update vetoed");
            let split = SystemTime::now();
            drop(model);
            model = d
                .read_update(&mut state, gradient, 1.0, 1.0, &[], drift.as_ref(), 1.0)
                .unwrap();
            let end = SystemTime::now();
            assert!(loss.is_finite(), "attempt {attempt}");
            if attempt <= WARMUP {
                continue;
            }
            let passes_ms = 1000.0 * split.duration_since(start).unwrap().as_secs_f64();
            let update_ms = 1000.0 * end.duration_since(split).unwrap().as_secs_f64();
            let total_ms = passes_ms + update_ms;
            passes += passes_ms;
            updates += update_ms;
            min = min.min(total_ms);
            max = max.max(total_ms);
            let visits = &mut by_visits[usize::from(depth > 1)];
            visits.0 += passes_ms;
            visits.1 = visits.1.strict_add(1);
            println!(
                "attempt={attempt} visits={depth} loss={loss} passes_ms={passes_ms:.3} update_ms={update_ms:.3} total_ms={total_ms:.3}"
            );
        }
        let usage = d.client.memory_report(MemoryScope::CurrentStream).usage();
        let passes_ms = passes / f64::from(TIMED);
        let update_ms = updates / f64::from(TIMED);
        let mean = passes_ms + update_ms;
        let moves_s = 1000.0 * f64::from(roots) / mean;
        let pass_count = 8192 / roots;
        let projected = 8_192_000.0 / (f64::from(pass_count) * passes_ms + update_ms);
        println!(
            "XL roots={roots} mean_ms={mean:.3} min_ms={min:.3} max_ms={max:.3} moves/s={moves_s:.1} mean_passes_ms={passes_ms:.3} mean_update_ms={update_ms:.3} projected_{pass_count}_pass_moves/s={projected:.1}"
        );
        let [(fast, fast_n), (main, main_n)] = by_visits;
        assert!(
            exits.is_some() || (fast_n >= 3 && main_n >= 3),
            "{fast_n} fast, {main_n} main"
        );
        println!(
            "XL roots={roots} fast_passes_ms={:.3} fast_attempts={fast_n} main_passes_ms={:.3} main_attempts={main_n} in_use_bytes={} reserved_bytes={}",
            fast / f64::from(fast_n),
            main / f64::from(main_n),
            usage.in_use_bytes,
            usage.reserved_bytes
        );
    });
}
