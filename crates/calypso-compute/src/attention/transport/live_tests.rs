use super::*;
use crate::test_support::{self, Trial, arg, grid};

const BOARDS: usize = 5;
const N: usize = BOARDS * KEYS * WIDTH;
const HEADS: usize = WIDTH / CHANNELS;

fn widen(bits: u16) -> f64 {
    return f64::from(f32::from_bits(u32::from(bits) << 16));
}

// Index of row y, column x of the head panel of one [board, head] cube.
fn at(cube: usize, y: usize, x: usize) -> usize {
    let first = (cube / HEADS)
        .strict_mul(KEYS * WIDTH)
        .strict_add(cube % HEADS * CHANNELS);
    return first.strict_add(y.strict_mul(WIDTH)).strict_add(x);
}

// Exact sums of 64 products per cell: (value, sum of |terms|).
fn product(
    left: impl Fn(usize, usize, usize) -> f64,
    right: impl Fn(usize, usize, usize) -> f64,
) -> Vec<(f64, f64)> {
    let mut out = vec![(0.0, 0.0); N];
    for cube in 0..BOARDS * HEADS {
        for y in 0..KEYS {
            for x in 0..CHANNELS {
                let (mut sum, mut mass) = (0.0, 0.0);
                for k in 0..KEYS {
                    let term = left(cube, y, k) * right(cube, k, x);
                    sum += term;
                    mass += term.abs();
                }
                out[at(cube, y, x)] = (sum, mass);
            }
        }
    }
    return out;
}

// Frozen before the first device run. FP32 MMA sums of 64 terms stay
// within 2^-17 of their absolute mass (twice gamma_64). A BF16 intermediate
// (dU) or output (U) adds at most 2^-9 relative per term or value: 2^-8.
fn close(name: &str, actual: &[f32], prior: Option<&[f32]>, exact: &[(f64, f64)], rounded: f64) {
    for (i, (&value, &(sum, mass))) in actual.iter().zip(exact).enumerate() {
        let base = prior.map_or(0.0, |p| f64::from(p[i]));
        let target = base + sum;
        let bound =
            rounded * (mass + target.abs()) + mass * 2f64.powi(-17) + target.abs() * 2f64.powi(-23);
        let error = (f64::from(value) - target).abs();
        assert!(error <= bound, "{name}[{i}]: {value} vs {target} ± {bound}");
    }
}

#[test]
#[ignore = "requires a full RTX PRO 6000 Blackwell Server Edition GPU"]
fn transport_on_sm120() {
    test_support::on_cuda(|client| {
        let mut seed = 0x9e37_79b9u32;
        let mut draw = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            // BF16 values of either sign in [1/8, 1/4).
            0x3e00u16.strict_add(u16::try_from(seed >> 25).unwrap())
                | u16::try_from(seed & 0x8000).unwrap()
        };
        // R and L are FP32 but BF16-exact, so only intermediates round.
        let [r, l, f, partner, u_in, df0, drp0]: [Vec<u16>; 7] =
            [(); 7].map(|()| (0..N).map(|_| draw()).collect());
        let fp32 = |bits: &[u16]| -> Vec<f32> {
            bits.iter()
                .map(|&b| f32::from_bits(u32::from(b) << 16))
                .collect()
        };
        let (r32, l32, df_prior, drp_prior) = (fp32(&r), fp32(&l), fp32(&df0), fp32(&drp0));

        let mut trial = Trial::new(client.clone());
        let cubes = BOARDS * HEADS;
        let units = CubeDim::new_1d(128);
        let rt = trial.upload(r32.clone());
        let lt = trial.upload(l32.clone());
        let [ft, pt, ut] = [&f, &partner, &u_in].map(|v| trial.upload(v.clone()));
        let u = trial.upload(vec![0x7fc0u16; N]);
        let [m, dr] = [(); 2].map(|()| trial.upload(vec![f32::NAN; N]));
        let df = trial.upload(df_prior.clone());
        let drp = trial.upload(drp_prior.clone());
        let [bf, bb] = [(); 2].map(|()| trial.status(cubes, 1, 0));
        trial.wait();
        attn_transport::launch(
            &client,
            grid(cubes),
            units,
            arg(&rt),
            arg(&ft),
            arg(&pt),
            arg(&u),
            arg(&m),
            arg(&bf),
        );
        attn_transport_backward::launch(
            &client,
            grid(cubes),
            units,
            arg(&rt),
            arg(&ft),
            arg(&pt),
            arg(&ut),
            arg(&lt),
            arg(&dr),
            arg(&df),
            arg(&drp),
            arg(&bb),
        );
        trial.check_status(false);

        let get = |v: &[u16], c: usize, y: usize, x: usize| widen(v[at(c, y, x)]);
        // U = R F; M = U Partnerᵀ from the U the kernel stored.
        let u_out: Vec<u16> = trial.read(&u);
        let ue = product(|c, y, k| get(&r, c, y, k), |c, k, x| get(&f, c, k, x));
        let u_f32: Vec<f32> = fp32(&u_out);
        close("U", &u_f32, None, &ue, 2f64.powi(-8));
        let me = product(
            |c, y, k| get(&u_out, c, y, k),
            |c, k, x| get(&partner, c, x, k),
        );
        close("M", &trial.read::<f32>(&m), None, &me, 0.0);
        // dU = L Partner stays in the kernel as BF16.
        let due = product(|c, y, k| get(&l, c, y, k), |c, k, x| get(&partner, c, k, x));
        let du = |c: usize, y: usize, x: usize| due[at(c, y, x)].0;
        let dre = product(du, |c, k, x| get(&f, c, x, k));
        close("dR", &trial.read::<f32>(&dr), None, &dre, 2f64.powi(-8));
        let dfe = product(|c, y, k| get(&r, c, k, y), du);
        close(
            "dF",
            &trial.read::<f32>(&df),
            Some(&df_prior),
            &dfe,
            2f64.powi(-8),
        );
        let drpe = product(|c, y, k| get(&l, c, k, y), |c, k, x| get(&u_in, c, k, x));
        close(
            "dRp",
            &trial.read::<f32>(&drp),
            Some(&drp_prior),
            &drpe,
            0.0,
        );
        println!("transport: {cubes} board heads within frozen bounds");
    });
}
