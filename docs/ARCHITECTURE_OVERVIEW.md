# Alba（晨曦）系统架构总览

> **软件名称**：Alba（晨曦）｜**开源许可**：`MIT OR Apache-2.0`｜**工具链**：Rust Edition 2024（1.95+，纯 Rust 核心零 Clang 依赖）

## 1. 设计目标与第一性原理

Alba（晨曦）面向专业与进阶摄影师，围绕四条核心架构原则构建：

1. **吞吐与帧预算解耦**：目录选片零 RAW 解码直抽内嵌预览（实测并行约 2.2–9 ms/张）；单图解码采用纯 Rust `flashraw`（实测 45.4 MP 14-bit NEF 中位数 46.9 ms，100.7 MP DNG 中位数 316.4 ms，全幅 36 亿采样点与 LibRaw 零误差）；交互调色全程驻留 3072px RGBA16F GPU 视口代理与分级缓存（48 MiB），拖动滑块仅更新 Uniform 并重跑末段融合着色器，配合帧抢占锁定 4K 60fps（p95 < 16 ms）；100% 局部检视按 512² 瓦片按需精算；导出走独立有界并发队列。
2. **场景线性色彩科学**：全链路在 **Scene-referred Linear Rec.2020 (D65)** 计算，保留减黑电平后的负噪声与 >1.0 高光值；采用传感器顶部堆积峰白电平检测 + 逐文件 DNG `WhiteLevel` 严格截断；洁净室实现 `inpaint-opposed` 高光重建、边缘感知 RCD 去马赛克、DNG `OpcodeList3`（`WarpRectilinear` / `GainMap`）一次逆采样；末端单次保色相色调映射（AgX / Sigmoid）、OkLCh 感知调色、识别输入色域的 33³ `.cube` 3D LUT 与 `moxcms` 纯 Rust SIMD ICC 显示/输出转换；每个 WGSL 着色器均配 CPU f32 数学标准参考对拍（误差 ΔE ≤ 0.5）。
3. **云端大模型一等自由操控 + 本地毫秒级品味双系统**：
   - `alba-llm` 统一接入四类来源：本地聚合网关（Magpie / llama-swap / Ollama / OneAPI / LiteLLM）、官方云端直连 API（Anthropic / OpenAI / Gemini / DeepSeek / OpenRouter / 自定义兼容端点）、本地订阅执行器（Claude Code / Codex / Antigravity / Pi）以及反向原生 `rmcp` MCP 服务；
   - 云端大模型与人类摄影师共享 `alba-app` 唯一命令总线，具备 100% 对等的看图、调参、蒙版、分支、选片、对比与导出自由操控权，支持**前台 60fps 同屏看调**与**后台无头静默批量托管（断点续跑）**双工作态；
   - `alba-taste` 沉淀四层纯 Rust 毫秒级品味引擎（场景分桶 Bradley-Terry、Sequential Gallery 偏好贝叶斯优化、人工微调差值 Δθ、OkLab Match Look + 离线错峰 FedPAIE/PrefLUT 自蒸馏与 PCVP 防塌缩验证），将云端大脑与用户共同确认的审美固化为离线高速批修肌肉记忆。
4. **苹果级暗房美学与零防御设计**：严守 ISO 3664 零色偏中性灰光学底线（静室暗房默认主壳 + `B` 键昼夜中性灰切换 + `Z` 键 100% 光学放大镜 + `2`/`4` 同步双镜/四方对照 + 二维光学基因星图）；软件内一切记录支持重名新建、修改、软删除回收站恢复；SQLite WAL + 原子化版本 `.alba.json` 侧车（未知字段原样透传、老版本永兼容、原片永只读）。

## 2. 单向分层 Workspace 结构

由 `cargo xtask layers` 在 CI 自动强制校验单向依赖方向：

- **L0**：`alba-model` — 零重依赖数据结构与 Trait 契约
- **L1**：`alba-raw`（`flashraw` 主解码 + 堆积峰白电平 + DNG Opcode 解析）、`alba-color`（矩阵/DCP/ICC/OkLab/AgX/LUT）
- **L2**：`alba-pipeline`（节点图编译、WGSL 超级内核、CPU f32 标准参考实现）
- **L3**：`alba-gpu`、`alba-cache`、`alba-catalog`、`alba-cull`、`alba-review`、`alba-taste`、`alba-export`、`alba-hostshare`
- **L4**：`alba-llm`（全源云端大模型与本地执行器接入 + 后台批托管）、`alba-app`（唯一权威命令总线与双系统路由器）
- **L5**：`alba-mcp`（官方 `rmcp` MCP Server）、`alba-cli`（纯无头批处理 CLI）
- **L6**：`apps/alba-desktop`（Tauri v2 + 零拷贝 GPU 画布 + 自动更新与一键反馈）、`apps/ui`（React 19 + TS + Tailwind v4）、`apps/alba-onnx-worker`（短命 GPU ONNX 子进程，退出即 100% 归还显存）、`sidecar/alba-trainer`（离线 Python 错峰自蒸馏与 PCVP 验证侧车）

## 3. 硬件与显存零冲突架构

- 主进程 ONNX 推理锁定 CPU 执行器（0 MB 常驻 AI 显存）；
- 批量视觉嵌入与语义蒙版走短命子进程 `alba-onnx-worker`（Win32 Job Object 托管，退出由操作系统瞬间释放 100% 显存）；
- 离线深度学习自蒸馏完全解耦至 `sidecar/alba-trainer`，日常修图零 Python 依赖；
- 可选插件 `alba-hostshare`（默认关闭）支持在共享主机高算力独占窗口自动平滑切回 CPU 等价管线。
