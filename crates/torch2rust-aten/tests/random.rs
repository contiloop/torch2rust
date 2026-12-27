// SPDX-License-Identifier: BSD-3-Clause

//! Compares the random numbers of the CPU generator with those of the reference PyTorch. See
//! `tests/parity/suites/aten_random.py`.
//!
//! On a Mac every bit is the same. PyTorch for other systems rounds real numbers differently in the
//! last place: it multiplies and adds in two steps, and has its own sine and logarithm for x86. The
//! numbers of torch2rust are those of the Mac everywhere, so there they are compared within the usual
//! tolerance. Integers and states are the same on all systems.

use torch2rust_aten::distributions_helper::{
    BernoulliDistribution, NormalDistribution, UniformRealDistribution, uniform_int_full_range,
};
use torch2rust_aten::mt19937_rng_engine::Mt19937;
use torch2rust_aten::{
    CPUGeneratorImpl, Generator, GeneratorOpts, Tensor, ops, with_cpu_generator,
};
use torch2rust_c10::{DEFAULT_RNG_SEED_VAL, DeviceType, ErrorKind, ScalarType};
use torch2rust_parity::{Case, Suite, TensorData, Tolerance};

const SEED: u64 = 7;

/// The tests of `torch2rust-cpu` include this file, and have their own version of this function.
#[allow(dead_code)]
fn register_backend() {
    torch2rust_parity::reference::register();
}

fn suite() -> Suite {
    crate::register_backend();
    Suite::load("aten_random")
}

fn cases<'s>(suite: &'s Suite, op: &str) -> Vec<&'s Case> {
    let cases: Vec<&Case> = suite.cases.iter().filter(|case| case.op == op).collect();
    assert!(!cases.is_empty(), "the suite has no case for {op}");
    cases
}

/// Generators of their own, because the tests run at the same time.
fn generator(seed: u64) -> Generator {
    Generator::new().manual_seed(seed)
}

fn empty(count: i64, dtype: ScalarType) -> Tensor {
    ops::empty::call(&[count], Some(dtype), None, None, None, None).unwrap()
}

fn dtype(case: &Case) -> ScalarType {
    ScalarType::from_name(case.args["dtype"].as_str().unwrap()).unwrap()
}

fn bytes(tensor: &Tensor) -> Vec<u8> {
    torch2rust_aten::at_dispatch_stored_types!(tensor.dtype(), "bytes", T => {
        tensor.try_with_data::<T, _>(|data| {
            data.iter().flat_map(|value| to_bytes((*value).into(), tensor.dtype())).collect()
        })
    })
    .unwrap()
}

fn to_bytes(value: torch2rust_c10::Scalar, dtype: ScalarType) -> Vec<u8> {
    match dtype {
        ScalarType::Half => {
            value.to::<torch2rust_c10::f16>().unwrap().to_bits().to_le_bytes().to_vec()
        }
        ScalarType::BFloat16 => {
            value.to::<torch2rust_c10::bf16>().unwrap().to_bits().to_le_bytes().to_vec()
        }
        ScalarType::Char => value.to::<i8>().unwrap().to_le_bytes().to_vec(),
        ScalarType::Short => value.to::<i16>().unwrap().to_le_bytes().to_vec(),
        ScalarType::Float => value.to::<f32>().unwrap().to_le_bytes().to_vec(),
        ScalarType::Double => value.to::<f64>().unwrap().to_le_bytes().to_vec(),
        ScalarType::Long => value.to::<i64>().unwrap().to_le_bytes().to_vec(),
        ScalarType::Int => value.to::<i32>().unwrap().to_le_bytes().to_vec(),
        ScalarType::UInt16 => value.to::<u16>().unwrap().to_le_bytes().to_vec(),
        ScalarType::UInt32 => value.to::<u32>().unwrap().to_le_bytes().to_vec(),
        ScalarType::UInt64 => value.to::<u64>().unwrap().to_le_bytes().to_vec(),
        ScalarType::Byte => vec![value.to::<u8>().unwrap()],
        ScalarType::Bool => vec![u8::from(value.to::<bool>().unwrap())],
        other => panic!("no case has the type {other}"),
    }
}

fn check(case: &Case, actual: &Tensor) {
    check_bytes(case, &bytes(actual), &case.outputs[0]);
}

fn check_bytes(case: &Case, actual: &[u8], expected: &TensorData) {
    assert_eq!(actual.len(), expected.bytes.len(), "{}: the length differs", case.name);
    if !cfg!(target_vendor = "apple") && expected.dtype.starts_with("float") {
        let actual = TensorData { bytes: actual.to_vec(), ..expected.clone() };
        let result = actual.check(expected, Tolerance::cpu(&expected.dtype));
        return result.unwrap_or_else(|why| panic!("{}: {why}", case.name));
    }
    let size = expected.bytes.len() / expected.shape.iter().product::<usize>().max(1);
    let wrong = (0..actual.len()).filter(|i| actual[*i] != expected.bytes[*i]).map(|i| i / size);
    let wrong: std::collections::BTreeSet<usize> = wrong.collect();
    assert!(wrong.is_empty(), "{}: {} elements differ: {wrong:?}", case.name, wrong.len());
}

#[test]
fn the_engine_gives_the_same_numbers() {
    let suite = suite();
    for case in cases(&suite, "engine") {
        let mut generator = CPUGeneratorImpl::new(case.args["seed"].as_u64().unwrap());
        let count = case.outputs[0].bytes.len() / 8;
        let numbers = (0..count).map(|_| uniform_int_full_range::<i64>(&mut generator));
        check_bytes(
            case,
            &numbers.flat_map(i64::to_le_bytes).collect::<Vec<_>>(),
            &case.outputs[0],
        );
    }
}

/// However the numbers are divided into blocks, also across the places where the state is mixed.
#[test]
fn blocks_have_the_numbers_of_single_draws() {
    for seed in [0, 5489] {
        let (mut single, mut blocks) = (Mt19937::new(seed), Mt19937::new(seed));
        for size in [0, 1, 5, 617, 1, 623, 624, 625, 0, 2000, 3, 1248] {
            let mut block = vec![0; size];
            blocks.fill(&mut block);
            let expected: Vec<u32> = (0..size).map(|_| single.random()).collect();
            assert!(block == expected && blocks == single, "a block of {size} numbers");
        }
    }
}

/// The reference implementation of the authors gives this number with the seed 5489, which the C++
/// standard names for `std::mt19937`.
#[test]
fn the_ten_thousandth_number_is_the_one_of_the_standard() {
    let mut engine = Mt19937::new(5489);
    let last = (0..10_000).map(|_| engine.random()).last();
    assert_eq!(last, Some(4_123_659_995));
}

#[test]
fn uniform() {
    let suite = suite();
    for case in cases(&suite, "uniform") {
        let [from, to] = ["from", "to"].map(|key| case.args[key].as_f64().unwrap());
        let tensor = empty(500, dtype(case));
        check(case, &ops::uniform_::call(&tensor, from, to, Some(&generator(SEED))).unwrap());
    }
}

#[test]
fn normal() {
    let suite = suite();
    for case in cases(&suite, "normal") {
        let [mean, std] = ["mean", "std"].map(|key| case.args[key].as_f64().unwrap());
        let tensor = empty(case.args["count"].as_i64().unwrap(), dtype(case));
        check(case, &ops::normal_::call(&tensor, mean, std, Some(&generator(SEED))).unwrap());
    }
}

#[test]
fn random() {
    let suite = suite();
    for case in cases(&suite, "random") {
        let tensor = empty(300, dtype(case));
        check(case, &ops::random_::call(&tensor, Some(&generator(SEED))).unwrap());
    }
}

#[test]
fn random_from_to() {
    let suite = suite();
    for case in cases(&suite, "random_from_to") {
        let (from, to) = (case.args["from"].as_i64().unwrap(), case.args["to"].as_i64());
        let tensor = empty(300, dtype(case));
        check(case, &ops::random__from::call(&tensor, from, to, Some(&generator(SEED))).unwrap());
    }
}

#[test]
fn bernoulli() {
    let suite = suite();
    for case in cases(&suite, "bernoulli") {
        let tensor = empty(500, ScalarType::Float);
        let p = case.args["p"].as_f64().unwrap();
        check(case, &ops::bernoulli__float::call(&tensor, p, Some(&generator(SEED))).unwrap());
    }
    for case in cases(&suite, "bernoulli_tensor") {
        let numbers: Vec<f64> = (0..500).map(f64::from).collect();
        let p = if dtype(case).is_reduced_floating_type() {
            let rounded = Tensor::from_vec(numbers, [500])
                .try_to(dtype(case))
                .unwrap()
                .try_to(ScalarType::Double)
                .unwrap();
            ops::div_scalar::call(&rounded, 499.0.into()).unwrap().try_to(dtype(case)).unwrap()
        } else if dtype(case) == ScalarType::Float {
            Tensor::from_vec(numbers.into_iter().map(|x| x as f32 / 499.0).collect(), [500])
        } else {
            Tensor::from_vec(numbers.into_iter().map(|x| x / 499.0).collect(), [500])
        };
        check(case, &ops::bernoulli::call(&p, Some(&generator(SEED))).unwrap());
    }
}

#[test]
fn randperm() {
    let suite = suite();
    for case in cases(&suite, "randperm") {
        let n = case.args["n"].as_i64().unwrap();
        let randperm = ops::randperm_generator::call;
        let generator = generator(SEED);
        check(case, &randperm(n, Some(&generator), None, None, None, None).unwrap());
    }
}

fn state(generator: &Generator) -> Vec<u8> {
    generator.get_state().to_vec()
}

/// The bytes that mean something. The original leaves the others as they were in memory.
fn meaningful(state: &[u8]) -> Vec<u8> {
    let mut state = state.to_vec();
    let after_engine = 24 + 8 * 624;
    // Two numbers that nothing uses, and what follows the flags of one byte.
    for unused in [0..8, 16..24, 25..32, 37..40] {
        state[after_engine + unused.start..after_engine + unused.end].fill(0);
    }
    state
}

#[test]
fn states_have_the_format_of_pytorch() {
    let suite = suite();
    let case = cases(&suite, "states")[0];
    let generator = generator(case.args["seed"].as_u64().unwrap());
    let mut own = vec![state(&generator)];
    ops::normal_::call(&empty(3, ScalarType::Float), 0.0, 1.0, Some(&generator)).unwrap();
    own.push(state(&generator));
    ops::uniform_::call(&empty(700, ScalarType::Float), 0.0, 1.0, Some(&generator)).unwrap();
    own.push(state(&generator));
    for (i, (own, expected)) in own.iter().zip(&case.outputs).enumerate() {
        assert_eq!(own.len(), expected.bytes.len());
        let (own, expected) = (meaningful(own), meaningful(&expected.bytes));
        let wrong: Vec<usize> = (0..own.len()).filter(|i| own[*i] != expected[*i]).collect();
        assert!(wrong.is_empty(), "state {i} differs at the bytes {wrong:?}");
    }
}

/// A state of PyTorch continues with the numbers that PyTorch would draw.
#[test]
fn states_can_be_restored() {
    let suite = suite();
    let case = cases(&suite, "states")[0];
    let saved = |i: usize| Tensor::from_slice(&case.outputs[i].bytes, [5056]);
    let restored = Generator::new();
    restored.set_state(&saved(1));
    ops::uniform_::call(&empty(700, ScalarType::Float), 0.0, 1.0, Some(&restored)).unwrap();
    assert_eq!(meaningful(&state(&restored)), meaningful(&case.outputs[2].bytes));

    let error = restored.try_set_state(&Tensor::from_slice(&[0u8; 8], [8])).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Runtime);
    let error = restored.try_set_state(&Tensor::from_slice(&[0f32; 5056], [5056])).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Type);
}

#[test]
fn generators_are_independent() {
    crate::register_backend();
    let first = generator(3);
    let copy = first.clone_state();
    assert!(first == first.clone() && first != copy);
    let draw = |generator: &Generator| {
        let tensor = empty(5, ScalarType::Double);
        ops::normal_::call(&tensor, 0.0, 1.0, Some(generator)).unwrap().to_vec::<f64>()
    };
    let numbers = draw(&first);
    assert_eq!(draw(&copy), numbers);
    assert_ne!(draw(&first), numbers);
    assert_eq!(first.initial_seed(), 3);
    assert_ne!(first.seed(), 3);
    assert_ne!(draw(&first), numbers);
    assert_eq!(draw(&first.manual_seed(3)), numbers);
    assert_eq!(Generator::new().initial_seed(), DEFAULT_RNG_SEED_VAL);
    let missing = GeneratorOpts { device: DeviceType::CUDA.into() };
    let error = Generator::try_new_opts(missing).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotImplemented);
}

#[test]
fn distributions_check_their_arguments() {
    crate::register_backend();
    let tensor = empty(3, ScalarType::Float);
    let kind = |result: torch2rust_c10::Result<Tensor>| result.unwrap_err().kind();
    assert_eq!(kind(ops::uniform_::call(&tensor, 1.0, 0.0, None)), ErrorKind::Runtime);
    assert_eq!(kind(ops::normal_::call(&tensor, 0.0, -1.0, None)), ErrorKind::Runtime);
    assert_eq!(kind(ops::bernoulli__float::call(&tensor, 1.5, None)), ErrorKind::Runtime);
    assert_eq!(kind(ops::random__from::call(&tensor, 5, Some(5), None)), ErrorKind::Runtime);
    assert!(UniformRealDistribution::<f32>::new(1.0, 0.0).is_err());
}

/// A kernel may draw one number at a time.
#[test]
fn single_numbers() {
    let mut first = CPUGeneratorImpl::new(1);
    let mut second = CPUGeneratorImpl::new(1);
    let normal = NormalDistribution::<f64>::new(1.0, 2.0);
    // Two numbers come from one draw of two uniform numbers.
    let _pair = [normal.sample(&mut first), normal.sample(&mut first)];
    let _two = [second.random64(), second.random64()];
    assert_eq!(first.random(), second.random());
    assert!(BernoulliDistribution::<f64>::new(1.0).sample(&mut first));
    assert!(!BernoulliDistribution::<f64>::new(0.0).sample(&mut first));
}

/// Threads that draw from one generator take turns.
#[test]
fn a_shared_generator_is_locked_for_each_draw() {
    let shared = generator(11);
    let draw_block = |generator: &Generator| {
        with_cpu_generator(Some(generator), |g| (0..100).map(|_| g.random()).collect::<Vec<_>>())
            .unwrap()
    };
    let mut blocks: Vec<Vec<u32>> = std::thread::scope(|scope| {
        let workers: Vec<_> = (0..8).map(|_| scope.spawn(|| draw_block(&shared))).collect();
        workers.into_iter().map(|worker| worker.join().unwrap()).collect()
    });
    let alone = generator(11);
    let mut expected: Vec<Vec<u32>> = (0..8).map(|_| draw_block(&alone)).collect();
    blocks.sort();
    expected.sort();
    assert_eq!(blocks, expected);
}

#[test]
fn fills_and_following_draws() {
    let suite = suite();
    for case in cases(&suite, "fill") {
        let g = generator(SEED);
        let [n, step] = ["count", "step"].map(|k| case.args[k].as_i64().unwrap());
        let x = ops::slice::call(&empty(n * step, dtype(case)), 0, None, None, step).unwrap();
        let params = &case.args["params"];
        let a = params[0].as_f64().unwrap();
        let b = || params[1].as_f64().unwrap();
        match case.args["name"].as_str().unwrap() {
            "exponential_" => ops::exponential_::call(&x, a, Some(&g)),
            "geometric_" => ops::geometric_::call(&x, a, Some(&g)),
            "cauchy_" => ops::cauchy_::call(&x, a, b(), Some(&g)),
            "log_normal_" => ops::log_normal_::call(&x, a, b(), Some(&g)),
            name => panic!("{name}"),
        }
        .unwrap();
        check(case, &x.contiguous());
        assert!(
            meaningful(&state(&g)) == meaningful(&case.outputs[1].bytes),
            "state after {}",
            case.name
        );
        let next = ops::normal_::call(&empty(3, ScalarType::Float), 0., 1., Some(&g)).unwrap();
        check_bytes(case, &bytes(&next), &case.outputs[2]);
    }
}

#[test]
fn poisson_binomial_gamma_dirichlet_and_following_draws() {
    let suite = suite();
    let check_state_and_next = |case: &Case, g: &Generator| {
        assert!(
            meaningful(&state(g)) == meaningful(&case.outputs[1].bytes),
            "state after {}",
            case.name
        );
        let next = ops::normal_::call(&empty(3, ScalarType::Float), 0., 1., Some(g)).unwrap();
        check_bytes(case, &bytes(&next), &case.outputs[2]);
    };
    for case in cases(&suite, "poisson") {
        let g = generator(SEED);
        let rates = Tensor::from_slice(&[0.0_f64, 0.5, 3.0, 9.5, 10.0, 15.0, 50.0, 120.0], [8])
            .try_to(dtype(case))
            .unwrap();
        let out = ops::poisson::call(&rates, Some(&g)).unwrap();
        check(case, &out);
        check_state_and_next(case, &g);
    }
    let bad = Tensor::from_slice(&[-1.0_f32, 2.0], [2]);
    assert_eq!(
        ops::poisson::call(&bad, Some(&generator(SEED))).unwrap_err().kind(),
        ErrorKind::Runtime
    );

    for case in cases(&suite, "binomial") {
        let g = generator(SEED);
        let dt = dtype(case);
        let count = Tensor::from_slice(&[0.0_f64, 5.0, 15.0, 30.0, 50.0, 100.0, 20.0, 40.0], [8])
            .try_to(dt)
            .unwrap();
        let prob = Tensor::from_slice(&[0.5_f64, 0.3, 0.2, 0.5, 0.8, 0.75, 0.0, 1.0], [8])
            .try_to(dt)
            .unwrap();
        let out = ops::binomial::call(&count, &prob, Some(&g)).unwrap();
        check(case, &out);
        check_state_and_next(case, &g);
    }

    for case in cases(&suite, "standard_gamma") {
        let g = generator(SEED);
        let alpha = Tensor::from_slice(&[0.0_f64, 0.25, 0.75, 1.0, 2.5, 10.0, 50.0], [7])
            .try_to(dtype(case))
            .unwrap();
        let out = ops::_standard_gamma::call(&alpha, Some(&g)).unwrap();
        check(case, &out);
        check_state_and_next(case, &g);
    }

    for case in cases(&suite, "sample_dirichlet") {
        let g = generator(SEED);
        let alpha = Tensor::from_slice(&[0.5_f64, 1.5, 3.0, 10.0, 0.25, 4.0], [2, 3])
            .try_to(dtype(case))
            .unwrap();
        let out = ops::_sample_dirichlet::call(&alpha, Some(&g)).unwrap();
        check(case, &out);
        check_state_and_next(case, &g);
    }

    for case in cases(&suite, "rrelu") {
        let g = generator(SEED);
        let dt = dtype(case);
        let x = Tensor::from_slice(&[-2.0_f64, 0.0, 1.5, -0.5, 3.0, -4.0], [6]).try_to(dt).unwrap();
        let noise = empty(6, dt);
        let out = ops::rrelu_with_noise::call(&x, &noise, 0.1.into(), 0.3.into(), true, Some(&g))
            .unwrap();
        check(case, &out);
        check_bytes(case, &bytes(&noise), &case.outputs[1]);
        assert!(
            meaningful(&state(&g)) == meaningful(&case.outputs[2].bytes),
            "state after {}",
            case.name
        );
        let next = ops::normal_::call(&empty(3, ScalarType::Float), 0., 1., Some(&g)).unwrap();
        check_bytes(case, &bytes(&next), &case.outputs[3]);
    }
}

#[test]
fn rrelu_training_resizes_undersized_outputs() {
    // PyTorch CPU training writes past an undersized out. Its functional call in
    // aten_random supplies the output and noise for the same input and seed.
    let suite = suite();
    for case in cases(&suite, "rrelu") {
        let dt = dtype(case);
        let x = Tensor::from_slice(&[-2.0_f64, 0.0, 1.5, -0.5, 3.0, -4.0], [6]).try_to(dt).unwrap();
        for count in [0, 1] {
            let out = empty(count, dt);
            let noise = empty(6, dt);
            let g = generator(SEED);
            let result = ops::rrelu_with_noise_out::call(
                &x,
                &noise,
                0.1.into(),
                0.3.into(),
                true,
                Some(&g),
                &out,
            )
            .unwrap();
            assert_eq!(out.sizes(), x.sizes());
            check(case, &out);
            check(case, &result);
            check_bytes(case, &bytes(&noise), &case.outputs[1]);
        }
    }
}

#[test]
fn sobol_engine_matches_pytorch() {
    let suite = suite();
    let case = cases(&suite, "sobol")[0];
    // Unscrambled dim=5: draw 4 (first point is 0 + 3 drawn), fast_forward 3, draw 2 (f64).
    let ss = ops::zeros::call(&[5, 30], Some(ScalarType::Long), None, None, None).unwrap();
    ops::_sobol_engine_initialize_state_::call(&ss, 5).unwrap();
    let quasi = ops::zeros::call(&[5], Some(ScalarType::Long), None, None, None).unwrap();
    let first = ops::zeros::call(&[1, 5], Some(ScalarType::Float), None, None, None).unwrap();
    let (rest, quasi) =
        ops::_sobol_engine_draw::call(&quasi, 3, &ss, 5, 0, Some(ScalarType::Float)).unwrap();
    let d1 = ops::cat::call(&[first, rest], -2).unwrap();
    check_bytes(case, &bytes(&d1), &case.outputs[0]);
    ops::_sobol_engine_ff_::call(&quasi, 3, &ss, 5, 3).unwrap();
    let (d2, _) =
        ops::_sobol_engine_draw::call(&quasi, 2, &ss, 5, 6, Some(ScalarType::Double)).unwrap();
    check_bytes(case, &bytes(&d2), &case.outputs[1]);

    // Scrambled dim=4, seed=19: exact match with PyTorch SobolEngine.
    let g = generator(19);
    let ss2 = ops::zeros::call(&[4, 30], Some(ScalarType::Long), None, None, None).unwrap();
    ops::_sobol_engine_initialize_state_::call(&ss2, 4).unwrap();
    let shift_ints = ops::randint_generator::call(
        2,
        &[4, 30],
        Some(&g),
        Some(ScalarType::Long),
        None,
        None,
        None,
    )
    .unwrap();
    let pow2 = ops::pow_scalar::call(
        2.into(),
        &ops::arange_start::call(0.into(), 30.into(), Some(ScalarType::Long), None, None, None)
            .unwrap(),
    )
    .unwrap();
    let shift = ops::mv::call(&shift_ints, &pow2).unwrap();
    let ltm = ops::tril::call(
        &ops::randint_generator::call(
            2,
            &[4, 30, 30],
            Some(&g),
            Some(ScalarType::Long),
            None,
            None,
            None,
        )
        .unwrap(),
        0,
    )
    .unwrap();
    ops::_sobol_engine_scramble_::call(&ss2, &ltm, 4).unwrap();
    let first2 = ops::div_scalar::call(&shift, ((1i64 << 30) as f64).into())
        .unwrap()
        .try_to(ScalarType::Float)
        .unwrap();
    let first2 = ops::reshape::call(&first2, &[1, 4]).unwrap();
    let (rest2, _) =
        ops::_sobol_engine_draw::call(&shift, 4, &ss2, 4, 0, Some(ScalarType::Float)).unwrap();
    let d3 = ops::cat::call(&[first2, rest2], -2).unwrap();
    check_bytes(case, &bytes(&d3), &case.outputs[2]);
}
