# Alba（晨曦）研发规矩 —— 所有写代码的模型先读这一页

Alba 是纯 Rust 的 RAW 后期软件：无头核心引擎 + Tauri v2 桌面壳 + CLI + MCP + 全源云端大模型接入层。
架构总览：`docs/ARCHITECTURE_OVERVIEW.md`。
交付用简体中文、北京时间。提交信息不加任何 AI 共同作者行或 "Generated with"。

## 1. 只守三条线（其余一律不加）

| 线 | 怎么守 |
|---|---|
| **算得对** | 每个 GPU 算子配 CPU f32 参考实现，`xtask parity` 对拍（≤ 1/255，ΔE2000 ≤ 0.5）；`xtask shaders` 静态校验 WGSL；真 RAW 金样回归 |
| **旧文件永远能开** | 持久化结构缺字段取默认、未知字段进 `extra` 原样写回；`insta` 快照锁格式；SQLite 只增不改 |
| **不丢数据** | 原片只读；侧车写临时文件 → 刷盘 → 原子改名；删除只进回收站；`cargo deny` 拦传染性许可 |

**不写防御性代码**：不加锁、只读模式、权限检查、确认墙、拒收式输入校验、审计/历史日志层、自动备份、兜底分支、多轮重试、
为“以防万一”写的测试。用户在软件里什么都能做：重名能建、能改、能删、能找回，缺字段的文件也能导入（带提示，不拒收）。
出错就带着真实原因报出来，不静默吞掉、不悄悄换默认值。

## 2. 分层（`cargo xtask layers` 守门）

依赖只能指向同层或更低层。层号写在每个 crate 的 `Cargo.toml`：`[package.metadata.alba] layer = N`。

| 层 | crate |
|---|---|
| L0 | `alba-model`（契约：配方、标识、RAW 元数据、核心 Trait；只依赖 serde/serde_json/thiserror/blake3） |
| L1 | `alba-raw`、`alba-color` |
| L2 | `alba-pipeline` |
| L3 | `alba-gpu`、`alba-cache`、`alba-catalog`、`alba-cull`、`alba-review`、`alba-taste`、`alba-export`、`alba-hostshare` |
| L4 | `alba-llm`（全源云端大模型/本地网关/本地执行器）、`alba-app`（唯一 Command Registry：GUI / CLI / MCP 走同一套命令） |
| L5 | `alba-mcp`、`alba-cli` |
| L6 | `apps/*`（只有这一层能碰 tauri / wry / winit / egui） |

新功能先在 `alba-cli` 无头跑通，再接界面。

## 3. Rust 2024 写法（精选自 rust-skills / Pragmatic Rust Guidelines）

1. 错误：库统一返回 `alba_model::Result`（`thiserror`）；xtask、CLI、应用入口用 `anyhow`。库里不对业务数据 `unwrap`；真不变量用 `expect("为什么不会失败")`。测试里随意。
2. 借用优先：参数用 `&str`、`&[T]`、`&Path`；不为过借用检查而 `.clone()` 大数据（像素缓冲一律借用或移动）。
3. 泛型优先；`Box<dyn Trait>` 只用在真要运行时切换的地方（解码器、渲染后端、品味引擎）。
4. 并发：CPU 密集用 rayon / 线程池，不塞进 async；锁不跨 `.await`；有界队列，不无限排队。
5. `unsafe` 只用于 SIMD、FFI、GPU 映射，每处写 `// SAFETY:` 说明。
6. 数值：计算与存储保留原始精度（f32/f64、u16 码值），显示时才取位；单位写进字段名（`_ev` `_k` `_ms` `_px` `_deg` `_pct`）。
7. 持久化结构：`#[serde(default)]` + `#[serde(flatten)] extra: Extra`；字段只加不改名不删；取值会增长的枚举用 `open_enum!`（未知取值原文保留）；带 `kind` 的变体枚举要有 `Other(Value)` 兜住新形状。
8. 公共项写一行中文文档注释，说明含义和单位。
9. `cargo fmt` + `cargo clippy --workspace --all-targets` 零告警。

## 4. 依赖

- 先登记到根 `Cargo.toml` 的 `[workspace.dependencies]`，crate 里写 `xxx.workspace = true`。
- 许可只收 MIT / Apache-2.0 / BSD-2/3 / ISC / Zlib / Unicode-3.0 / CC0（`deny.toml`）；GPL / LGPL / AGPL 一律不进（如 `rawler`、`dssim-core`）。
- rc 版钉 `=x.y.z`；git 依赖锁 `rev`。本机 MSVC 无 Clang：不引入要 Clang/CMake 的 C/C++ 构建依赖。
- 商业预设、RAW 原片、参考图不进仓库，只按本机路径 + sha256 引用（`.gitignore` 已排除）。

## 5. 多模型协作

1. **一卡一分支 / worktree**：只改卡上写明的文件；发现别处该改，写进交回建议，不动手。
2. **异族二审，最多两轮**：Astra 写 → Opus 审，Opus 写 → Astra 审，Neon 写 → Astra 审；审完即合，不开第三轮。
3. **短输出**：自查只跑 `cargo xtask ci --quick`，成功每项一行，失败只贴最后 40 行；交回贴验收命令原样输出、用时。
4. 有疑问放 `提问_<卡号>_<北京时间>.md`，按最合理的做法先继续。

## 6. 常用命令

```text
cargo xtask ci --quick        # fmt + clippy + layers + shaders + test
cargo xtask ci                # 再加 cargo deny check licenses
cargo xtask layers            # 分层依赖门禁
cargo xtask shaders           # naga 校验全部 .wgsl
cargo nextest run --workspace # 或 cargo test --workspace
INSTA_UPDATE=always cargo test -p alba-model   # 有意改格式时更新快照，提交前看 diff
```
