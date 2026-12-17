use alba_ai_ops::*;
use alba_model::{ColorDomain, ImageF32};
use glam::Vec3;
use serde_json::{Value, json};

fn execute(delta: [Value; 3]) -> alba_model::Result<[f32; 3]> {
    let code = PixelProgram {
        delta,
        ..Default::default()
    }
    .compile()?;
    let mut img = ImageF32::new(1, 1, ColorDomain::WORKING);
    code.execute(&mut img)?;
    Ok(img.pixel(0, 0))
}

#[test]
fn exact_stack_and_ast_limits() {
    let run = |v| execute([v, 0.into(), 0.into()]);
    let mut stack = Value::from(1);
    for _ in 1..MAX_STACK {
        stack = json!(["Add", 1, stack]);
    }
    assert_eq!(run(stack.clone()).unwrap()[0], 32.);
    assert!(run(json!(["Add", 1, stack])).is_err());

    let mut unary = Value::from(-1);
    for _ in 0..48 {
        unary = json!(["Abs", unary]);
    }
    assert_eq!(run(unary.clone()).unwrap()[0], 1.);
    assert!(run(json!(["Abs", unary])).is_err());
}

#[test]
fn shared_instruction_limit_includes_last_channel() {
    // 左结合的 42 个加法和 43 个常量只占两个栈位，独立测指令预算。
    let mut sum = Value::from(1);
    for _ in 0..42 {
        sum = json!(["Add", sum, 1]);
    }
    let last = json!(["Abs", sum]);
    assert_eq!(MAX_OPS, 3 * 85 + 1);
    assert_eq!(
        execute([sum.clone(), sum.clone(), last.clone()]).unwrap(),
        [43.; 3]
    );
    assert!(execute([sum.clone(), sum, json!(["Abs", last])]).is_err());
}

#[test]
fn all_28_pairs_separate_identical_inputs_only_when_requested() {
    // 同底片隔离场景差异。用所有像素的实测均值独立复算，避免复用抽样指纹。
    let mut src = ImageF32::new(48, 32, ColorDomain::WORKING);
    for y in 0..src.height {
        for x in 0..src.width {
            let v = 0.08 + x as f32 * 0.009 + y as f32 * 0.001;
            src.set_pixel(x, y, [v * 1.2, v, v * 0.7]);
        }
    }
    let fp = vec![PhotoFingerprint::extract(&src).unwrap(); 8];
    let render = |diversity, workers| {
        let plans = HeterogeneousStylePlanner {
            taste: TasteBias::default(),
            diversity,
        }
        .plan(&fp);
        let jobs = plans
            .into_iter()
            .map(|p| (src.clone(), p.program))
            .collect();
        let batch = run_heterogeneous_batch(jobs, workers).unwrap();
        assert_eq!(batch.images.len(), 8);
        assert_eq!(batch.report.items.len(), 8);
        assert_eq!(batch.report.mean_ms, batch.report.total_ms / 8.);
        let mut means = vec![];
        let mut sum = 0_f64;
        let mut min = f64::INFINITY;
        let mut pairs = 0;
        for (j, img) in batch.images.into_iter().enumerate() {
            let img = img.unwrap();
            let mean = img
                .data
                .as_chunks::<3>()
                .0
                .iter()
                .map(|rgb| to_lab(Vec3::from_slice(rgb)).as_dvec3())
                .sum::<glam::DVec3>()
                / f64::from(src.width * src.height);
            let item = &batch.report.items[j];
            assert_eq!(item.index, j);
            let reported = Vec3::from(item.fingerprint.as_ref().unwrap().mean_lab);
            assert!(reported.as_dvec3().distance(mean) < 5e-6);
            for &other in &means {
                let d = mean.distance(other);
                sum += d * d;
                min = min.min(d);
                pairs += 1;
            }
            means.push(mean);
        }
        assert_eq!(pairs, 28);
        let rms = (sum / 28.).sqrt();
        let colors: Vec<_> = means
            .iter()
            .map(|m| PhotoFingerprint {
                mean_lab: m.as_vec3().to_array(),
                ..Default::default()
            })
            .collect();
        assert!((f64::from(style_spread(&colors)) - rms).abs() < 1e-6);
        println!("diversity={diversity} workers={workers} pairs={pairs} min={min:.8} rms={rms:.8}");
        if diversity == 0. {
            assert_eq!(rms, 0.);
        } else {
            assert!(min > 1e-5 && rms > 0.01);
        }
        means
    };
    render(0., 4);
    assert_eq!(render(1., 1), render(1., 4));
}
