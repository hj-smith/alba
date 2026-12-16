# Alba（晨曦）

> **Blazing-fast, scene-referred Rust + GPU RAW photo post-processing software with Apple-grade darkroom craft and Cloud-LLM-First full-control automation.**
>
> 以纯 Rust 极速引擎为核心，融合场景线性色彩科学、ISO 3664 零色偏中性灰暗房体验与全源云端大模型自由操控的下一代 RAW 照片后处理软件。

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-b4732a.svg)](#license)
[![Rust 2024](https://img.shields.io/badge/Rust-Edition%202024%20(1.95%2B)-1d1d1f.svg)](#architecture)

---

## 核心特性 / Highlights

- **极致速度（Pure Rust + GPU 分级代理）**
  - 目录选片零 RAW 解码直抽内嵌预览（并行约 9 ms/张，百张秒览）；
  - 45–100 MP RAW 纯 Rust 解包、3072px RGBA16F 视口金字塔分级缓存与帧抢占，实现 4K 画布 **60 fps（p95 < 16 ms）** 丝滑调色与 100% 原生局部瓦片精算；
  - 有界并发分块无头导出，前台修图永不掉帧。
- **场景线性色彩科学（Scene-Referred Linear Rec.2020）**
  - 保留减黑电平后的负噪声与超 1.0 高光，内置传感器堆积峰白电平检测 + DNG `WhiteLevel` 严格截断；
  - 洁净室实现 `inpaint-opposed` 高光重建、边缘感知 RCD 去马赛克、DNG `OpcodeList3`（`WarpRectilinear` / `GainMap`）一次逆采样；
  - 解析式 **AgX / Sigmoid** 色调映射、**OkLCh** 8 色 HSL 与三向色轮、`.cube` 3D LUT（识别输入色域）与纯 Rust SIMD **`moxcms`** 显示器 ICC 校色；
  - 每个 GPU WGSL 算子配纯 CPU f32 数学标准答案自动对拍（误差 ΔE ≤ 0.5）。
- **云端大模型一等自由操控 + 本地品味双系统（Cloud-LLM-First）**
  - **全来源接入（`alba-llm`）**：开箱直连本地聚合网关（Magpie / llama-swap / Ollama / OneAPI / LiteLLM）、官方云端直连 API（Anthropic / OpenAI / Gemini / DeepSeek / OpenRouter / 自定义兼容端点）与本地订阅执行器（Claude Code / Codex / Antigravity / Pi）；
  - **双向全权限掌控**：原生 `rmcp` MCP Server + 统一命令总线让大模型拥有与人类 100% 对等的暗房操控权，原生支持**前台 60fps 同屏看调**与**后台无头静默批量托管（断点续跑、不抢前台）**双工作态；
  - **持续进化的纯 Rust 品味引擎（`alba-taste`）**：场景分桶 Bradley-Terry 排序（< 2 ms）、2×2 Sequential Gallery 偏好贝叶斯优化、人工微调差值 Δθ 记忆、OkLab 单参考图 Match Look、SHA-256 强绑定灵感基因库，以及错峰自蒸馏自适应 3D LUT（FedPAIE / PrefLUT + PCVP 防塌缩验证）。
- **苹果级克制体验与零防御设计**
  - 严守 ISO 3664 零色偏中性灰暗房光学规范，支持静室暗房默认主壳、`B` 键昼夜双中性灰切换、`Z` 键 100% 光学放大镜、`2`/`4` 同步双镜/四方对照与二维光学基因星图；
  - 零防御产品哲学：重名能建、能改、能删进回收站找回；SQLite WAL + 版本化 `.alba.json` 原子侧车（未知字段原样透传、老版本永远能开、原片永只读）。

---

## 架构分层 / Architecture

详见 [docs/ARCHITECTURE_OVERVIEW.md](docs/ARCHITECTURE_OVERVIEW.md)。全工程遵循单向分层依赖（由 `cargo xtask layers` 自动守门）：

```text
L0  alba-model        零重依赖数据契约、AlbaEditRecipe 分支树与核心 Trait
L1  alba-raw          纯 Rust RAW 解码、内嵌预览快抽与堆积峰白电平检测
    alba-color        相机矩阵/DCP、moxcms ICC、OkLab/OkLCh、AgX/Sigmoid、.cube LUT
L2  alba-pipeline     节点图编译、WGSL 超级内核 + CPU f32 数学标准参考
L3  alba-gpu          wgpu 分级缓存、帧抢占与 GPU/CPU 等价对拍
    alba-cache        xxh3 内容哈希与多级磁盘/内存预览缓存
    alba-catalog      SQLite WAL 账本、.alba.json 原子侧车、软删回收站、预设与灵感库
    alba-cull         纯 Rust 极速离线选片、连拍聚类与同场景组内一致性校准
    alba-review       2×2 轻预览拼图、192px 无损 WebP 原生裁片与分通道溢出统计
    alba-taste        分场景 Bradley-Terry、Sequential Gallery GP、Δθ、Match Look、OOD 路由
    alba-export       有界并发分块无头导出（JPEG/TIFF16/WebP/AVIF/JXL/PSD16）
    alba-hostshare    可选本机 GPU/CPU 资源礼让插件（默认关闭）
L4  alba-llm          全源云端大模型、本地网关与本地执行器接入层 + 后台批托管
    alba-app          唯一权威命令总线（GUI / CLI / MCP 三端同源）
L5  alba-mcp          官方 rmcp 原生 MCP Server（stdio / Streamable HTTP / 活窗直连）
    alba-cli          无头批处理与自动化命令行工具
L6  apps/alba-desktop Tauri v2 + 零拷贝 GPU 画布 + React 19 苹果级交互界面
    apps/alba-onnx-worker 短命 GPU ONNX 子进程（退出即 100% 归还显存）
    sidecar/alba-trainer  离线错峰自蒸馏与 PCVP 验证侧车（日常修图 0 Python 依赖）
```

---

## 快速构建与检验 / Development

需要 Rust 1.95+（Edition 2024），纯 Rust 核心无需安装 Clang/LLVM：

```bash
# 运行快速检查（fmt + clippy + 分层门禁 + WGSL 校验 + 单元测试）
cargo xtask ci --quick

# 运行完整检查（含 cargo-deny 许可证合规门禁）
cargo xtask ci
```

---

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option.
