//! JSON 表达式是数字、变量名或前缀数组，例如 ["Mul","R",0.5]。
use super::*;
use serde_json::Value;
/// 三个输出共享的指令预算。
pub const MAX_OPS: usize = 256;
/// 操作数栈最多 32 个浮点数。
pub const MAX_STACK: usize = 32;
/// 每个通道表达式产生一个增量。
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
pub enum DeltaSpace {
    #[default]
    Rgb,
    OkLab,
}
/// 表达式不含跳转、循环、状态或外部调用。
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PixelProgram {
    pub delta: [Value; 3],
    pub space: DeltaSpace,
    pub opacity: f32,
}
impl Default for PixelProgram {
    fn default() -> Self {
        Self {
            delta: [0.into(), 0.into(), 0.into()],
            space: DeltaSpace::Rgb,
            opacity: 1.,
        }
    }
}
#[derive(Clone, Copy, Debug)]
enum Op {
    Const(f32),
    Read(usize),
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Min,
    Max,
    Clamp,
    Mix,
    Smoothstep,
    Sin,
    Cos,
    Exp,
    Log,
    Abs,
    Sqrt,
    Sigmoid,
    Select,
}
const NAMES: [&str; 12] = [
    "R", "G", "B", "L", "A", "B_ok", "Hue", "Chroma", "X", "Y", "BlurL", "Edge",
];
fn emit(v: &Value, out: &mut Vec<Op>, depth: usize, stack: usize) -> Result<()> {
    if depth > 48 || stack >= MAX_STACK || out.len() >= MAX_OPS {
        return Err(err("表达式超过深度、栈或指令预算"));
    }
    let op = match v {
        Value::Number(x) => {
            let a = x.as_f64().ok_or_else(|| err("常量无效"))? as f32;
            if !a.is_finite() {
                return Err(err("常量溢出"));
            }
            Op::Const(a)
        }
        Value::String(s) => Op::Read(
            NAMES
                .iter()
                .position(|&n| n == s)
                .ok_or_else(|| err("未知像素变量"))?,
        ),
        Value::Array(nodes) => {
            let (op, n) = match nodes.first().and_then(Value::as_str).unwrap_or_default() {
                "Add" => (Op::Add, 2),
                "Sub" => (Op::Sub, 2),
                "Mul" => (Op::Mul, 2),
                "Div" => (Op::Div, 2),
                "Pow" => (Op::Pow, 2),
                "Min" => (Op::Min, 2),
                "Max" => (Op::Max, 2),
                "Clamp" => (Op::Clamp, 3),
                "Mix" => (Op::Mix, 3),
                "Smoothstep" => (Op::Smoothstep, 3),
                "Select" => (Op::Select, 3),
                "Sin" => (Op::Sin, 1),
                "Cos" => (Op::Cos, 1),
                "Exp" => (Op::Exp, 1),
                "Log" => (Op::Log, 1),
                "Abs" => (Op::Abs, 1),
                "Sqrt" => (Op::Sqrt, 1),
                "Sigmoid" => (Op::Sigmoid, 1),
                _ => return Err(err("未知像素指令")),
            };
            if nodes.len() != n + 1 {
                return Err(err("像素指令元数不符"));
            }
            for (i, a) in nodes[1..].iter().enumerate() {
                emit(a, out, depth + 1, stack + i)?
            }
            op
        }
        _ => return Err(err("表达式应为数字、变量或前缀数组")),
    };
    if out.len() >= MAX_OPS {
        return Err(err("像素指令过多"));
    }
    out.push(op);
    Ok(())
}
/// 返回（结果, 非有限中间值替换次数, 首个异常指令位置）。
fn eval(ops: &[Op], vars: &[f32; 12]) -> (f32, u32, usize) {
    let mut stack = [0.; MAX_STACK];
    let mut n = 0usize;
    let mut bad = 0u32;
    let mut first = usize::MAX;
    for (pos, &op) in ops.iter().enumerate() {
        use Op::*;
        let v = match op {
            Const(x) => x,
            Read(i) => vars[i],
            Sin | Cos | Exp | Log | Abs | Sqrt | Sigmoid => {
                n -= 1;
                let x: f32 = stack[n];
                match op {
                    Sin => x.sin(),
                    Cos => x.cos(),
                    Exp => x.exp(),
                    Log => x.ln(),
                    Abs => x.abs(),
                    Sqrt => x.sqrt(),
                    _ => 1. / (1. + (-x).exp()),
                }
            }
            Clamp | Mix | Smoothstep | Select => {
                n -= 3;
                let (a, b, c) = (stack[n], stack[n + 1], stack[n + 2]);
                match op {
                    Clamp => a.max(b).min(c),
                    Mix => a + (b - a) * c,
                    Smoothstep => smooth((c - a) / (b - a)),
                    _ => {
                        if a > 0. {
                            b
                        } else {
                            c
                        }
                    }
                }
            }
            _ => {
                n -= 2;
                let (a, b) = (stack[n], stack[n + 1]);
                match op {
                    Add => a + b,
                    Sub => a - b,
                    Mul => a * b,
                    Div => a / b,
                    Pow => a.powf(b),
                    Min => a.min(b),
                    _ => a.max(b),
                }
            }
        };
        stack[n] = if v.is_finite() {
            v
        } else {
            bad += 1;
            first = first.min(pos);
            0.
        };
        n += 1;
    }
    (stack[0], bad, first)
}

/// 一次执行的数值异常统计：除零、负数开方等非有限中间结果按 0 继续，这里记下次数与首个出事的节点。
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct VmStats {
    #[serde(default)]
    pub first_bad_node_pixels: u64,
    #[serde(default)]
    pub non_finite_pixels: u64,
    /// 非有限中间结果被替换为 0 的次数（全图累计）。
    pub non_finite_replaced: u64,
    /// 最终输出仍非有限、因此保留原像素的像素数。
    pub pixels_kept_original: u64,
    /// 首个出现非有限结果的节点，如 `"G 通道第 3 条指令 Div"`。
    pub first_bad_node: Option<String>,
}
/// 已验证的无跳转字节码，三个通道按顺序存储。
pub struct Bytecode {
    code: Vec<Op>,
    ends: [usize; 3],
    space: DeltaSpace,
    opacity: f32,
}
impl PixelProgram {
    /// 编译期验证元数、最大栈深、AST 深度和总指令数。
    pub fn compile(&self) -> Result<Bytecode> {
        let mut code = Vec::new();
        let mut ends = [0; 3];
        for (v, end) in self.delta.iter().zip(&mut ends) {
            emit(v, &mut code, 0, 0)?;
            *end = code.len();
        }
        if !self.opacity.is_finite() {
            return Err(err("透明度不是有限数"));
        }
        Ok(Bytecode {
            code,
            ends,
            space: self.space,
            opacity: self.opacity.clamp(0., 1.),
        })
    }
    pub(crate) fn apply(&self, i: &mut ImageF32) -> Result<()> {
        self.compile()?.execute(i).map(|_| ())
    }
    /// 编译并执行，返回数值异常统计。
    pub fn run(&self, i: &mut ImageF32) -> Result<VmStats> {
        self.compile()?.execute(i)
    }
}
impl Bytecode {
    /// 按行并行执行。非有限指令结果归零，溢出的输出保留原像素；两者都计入返回的统计。
    pub fn execute(&self, i: &mut ImageF32) -> Result<VmStats> {
        check(i)?;
        let (w, h) = dims(i);
        let reads = |lo, hi| {
            self.code
                .iter()
                .any(|op| matches!(op,Op::Read(j) if (lo..=hi).contains(j)))
        };
        let lab = matches!(self.space, DeltaSpace::OkLab) || reads(3, 7);
        let polar = reads(6, 7);
        let light = if reads(10, 11) {
            i.data
                .par_chunks_exact(3)
                .map(|p| to_lab(Vec3::from_slice(p)).x)
                .collect()
        } else {
            Vec::new()
        };
        let soft = if reads(10, 10) {
            blur(&light, w, h, 1.5)
        } else {
            Vec::new()
        };
        let edge = reads(11, 11);
        let [a, b, _] = self.ends;
        use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
        let hits: Vec<_> = (0..self.code.len()).map(|_| AtomicU64::new(0)).collect();
        let replaced = AtomicU64::new(0);
        let kept = AtomicU64::new(0);
        let first = AtomicUsize::new(usize::MAX);
        edit(i, |k, p| {
            let l = if lab { to_lab(p) } else { Vec3::ZERO };
            let pol = if polar { matrix::polar(l) } else { Vec3::ZERO };
            let (x, y) = uv(k, w, h);
            let e = if edge {
                let (dx, dy) = grad(&light, k, w, h);
                dx.hypot(dy)
            } else {
                0.
            };
            let vars = [
                p.x,
                p.y,
                p.z,
                l.x,
                l.y,
                l.z,
                pol.z,
                pol.y,
                x,
                y,
                soft.get(k).copied().unwrap_or_default(),
                e,
            ];
            let (dr, nr, fr) = eval(&self.code[..a], &vars);
            let (dg, ng, fg) = eval(&self.code[a..b], &vars);
            let (db, nb, fb) = eval(&self.code[b..], &vars);
            let n = nr + ng + nb;
            if n > 0 {
                replaced.fetch_add(u64::from(n), Relaxed);
                let f = fr.min(fg.saturating_add(a)).min(fb.saturating_add(b));
                hits[f].fetch_add(1, Relaxed);
                first.fetch_min(f, Relaxed);
            }
            let d = vec3(dr, dg, db);
            let q = match self.space {
                DeltaSpace::Rgb => p + d,
                DeltaSpace::OkLab => from_lab(l + d),
            };
            let out = p.lerp(q, self.opacity);
            if out.is_finite() {
                out
            } else {
                kept.fetch_add(1, Relaxed);
                p
            }
        });
        let first = first.into_inner();
        Ok(VmStats {
            first_bad_node_pixels: hits.get(first).map_or(0, |c| c.load(Relaxed)),
            non_finite_pixels: hits.iter().map(|v| v.load(Relaxed)).sum(),
            non_finite_replaced: replaced.into_inner(),
            pixels_kept_original: kept.into_inner(),
            first_bad_node: (first != usize::MAX).then(|| {
                let (ch, start) = if first < a {
                    ("R", 0)
                } else if first < b {
                    ("G", a)
                } else {
                    ("B", b)
                };
                format!(
                    "{ch} 通道第 {} 条指令 {:?}",
                    first - start + 1,
                    self.code[first]
                )
            }),
        })
    }
}
