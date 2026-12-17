# Alba（晨曦）

> **Next-generation pure-Rust + GPU RAW darkroom, super-human programmatic AI imaging engine, 4-tier computational multi-image fusion studio, spectral film/optical physics lab, and Android/iPhone remote darkroom companion.**
>
> 以 **25-Crate 纯 Rust 多核并行 + DX12/WebGPU 场景线性引擎**为核心，融合 ISO 3664 苹果级三态自适应暗房、打破人类滑块上限的超人类 AI 程序化影像引擎、从九宫格到 45–100 MP 生成式高频超融的 4 阶多图融合工坊、三层卤化银胶片化学与 ISO 21496-1 Ultra HDR 大师实验室、**25 工具原生 MCP 开放生态**，以及 **Android / iPhone 随身暗房遥控器与沙发审片台**的下一代通用 RAW 照片后处理软件。

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-b4732a.svg)](#license)
[![Rust 2024](https://img.shields.io/badge/Rust-Edition%202024%20(1.95%2B)-1d1d1f.svg)](#architecture)
[![Workspace](https://img.shields.io/badge/Workspace-25%20Pure%20Rust%20Crates-2e7d32.svg)](#architecture)

---

## 核心特性 / Highlights

### 1. 极致 Rust + GPU 性能与场景线性色彩科学
- **零导入秒开选片（`alba-cull`）**：无需漫长 Catalog 导入，直抽内嵌预览（并行约 2–4 ms/张）、自动清晰度/过曝评估与连拍聚类。
- **纯 Rust 极速解码与常驻 DX12 GPU（`alba-raw`, `alba-pipeline`, `alba-app`）**：`flashraw` 45.4 MP NEF 约 47 ms、100.7 MP DNG 约 316 ms（全幅 36 亿采样点与 LibRaw 零误差）；常驻 DX12 GPU 单例 + 两级 LRU 缓存 + Rayon 多核并行；448 字节 Uniform 零拷贝 60fps WebGPU 暗房画布。
- **Scene-Referred Linear Rec.2020 (D65)**：`inpaint-opposed` 高光重建、RCD 去马赛克、DNG `OpcodeList3` 几何畸变一次逆采样、解析式 AgX / Sigmoid / Filmic、OkLCh 8 色 HSL & 3-Way 色轮、四面体 3D LUT、本机 `.dcp` 相机配置直读与 `moxcms` 纯 Rust SIMD ICC 校色；CPU f32 vs DX12 GPU 数值对拍最大 ΔE00 `0.00057`。
- **全套专业后期算子（`alba-postproc`）**：6 类局部蒙版（含布尔合成与引导滤波边缘细化）、清晰度/纹理/暗通道去雾/双通道保边降噪/Sobel 边缘遮罩锐化、单应透视校正与自动内接、高光保护暗角、确定性多频银盐颗粒、Poisson 梯度域无缝污点修复。
- **12 档专业出版 / HDR / VFX 导出（`alba-pro-export`, `alba-masterlab`）**：JPEG、TIFF 16-bit、PNG 16-bit、WebP、**16-bit PSD（300 DPI + ICC）**、**8/10-bit AVIF（sRGB / Display-P3 / Rec.2020 PQ·HLG HDR）**、**OpenEXR 16F/32F**，以及 **ISO 21496-1 / XMP MPF Ultra HDR Gain Map JPEG**（HDR 屏高光直接点亮，SDR 屏 100% 兼容）。

### 2. 超人类 AI 程序化引擎 &「千图千面」高速并行批修（`alba-ai-ops`）
- 突破传统 20 个固定滑块上限，支持大模型与高级用户以结构化 JSON 驱动 9 阶段纯 Rust 浮点像素引擎：
  - **3D 自由色彩流形**（33³ RBF 锚点四面体插值 + 梯度防反转）与 **4D 空间色场**；
  - **Cholesky / Sliced-Wasserstein 最优传输**色彩分布对齐；
  - **2.5D 虚拟重打光与光学大气**（太阳光 / 点光 / 16 步体积丁达尔光束 / 轮廓光 / 景深雾 / CineStill 红晕 / Pro-Mist 黑柔）；
  - **五频段保边小波雕塑**（Micro/Fine/Medium/Coarse/Macro）与 **PatchMatch 梯度域消除**；
  - **沙盒像素表达式虚拟机（`PixelProgram`）**（无跳转 256 指令预算，自由编程任意数学配方）；
  - **生成式低清 × 高清原片高频保真回嵌**与 **「千图千面」异质化高速多核批处理**（自动按每张图指纹规划不重样的独立 `AiProgram`，Rayon 多核并行出片）。

### 3. 从极简拼图到超越极限的 4 阶多图融合引擎（`alba-hypercompose` + `alba-merge`）
- **Tier 1 · 极简日常刚需**：自由 R×C 九宫格 / 横竖无缝长图（SDF 抗锯齿圆角 + 自动主色调背景）、电影三联画 / 杂志画册 / 拍立得哈苏 **EXIF 胶片相框与水印**（自动读 RAW EXIF）、经典胶片 4 模式**双重曝光**。
- **Tier 2 · 专业计算摄影**：包围曝光 **HDR 去鬼影合成**、广角**全景接片**、**Sigma 降噪堆栈**、每层独立仿射/混合模式/4 类软蒙版/OkLab 调和的 **Burt–Adelson 多频金字塔无痕拼贴**、**全焦点景深堆栈**、**时空魔法合成**（星轨/彗星拖尾 / 模拟 ND1000 长曝光 / 日夜时光切片 / 动态频闪残影）。
- **Tier 3 · 突破物理与生成式上限**：**生成式低清 × 45–100 MP 原片高频超融**（光流回正微漂移 + NCC 结构置信门控）、**多帧手持亚像素 2× 超分辨率**（防鬼影 Lanczos Drizzle）、**前向能量 Seam Carving 护主体无缝改画幅**。
- **Tier 4 · 超越想象力融合**：连拍多帧 **「黄金瞬间」DP 最小能量弯曲接缝融合**、**跨素材物理材质与光学眩光频域迁移**、**多参考图 OkLab Bures–Wasserstein-2 质心风格基因混酿**、**景深代理 Z-Buffer 0 空洞 3D 微视差多帧序列**（桌面端内置鼠标悬停立体倾斜交互预览器）。

### 4. 大师光学物理、逆向调色、策展与联机暗房（`alba-masterlab`）
- **三层卤化银化学胶片实验室**：R/G/B 独立 H-D 特性曲线（趾部/反差/肩部）+ 3×3 DIR 层间色彩抑制矩阵 + 分层色噪颗粒 + 片基红晕（内置 Portra 400 / Velvia 50 / CineStill 800T / Ilford HP5 / Alba Dawn 200，可自由调参发明新胶片）。
- **物理线性合成光圈散景**（圆 / 多边形叶片 / Petzval 旋焦 / 肥皂泡亮环）+ **2× 变形宽银幕镜头拉丝炫光**。
- **深度白盒逆向调色（`DeepReverseGrade`）**：任意参考图自动数学反演出可编辑白盒 `AlbaEditRecipe`；支持 **Tone / Color / Detail 三轴独立基因杂交**与一键派生 6 大流派。
- **跨机位组图光影连续性统一（Huber 鲁棒估计）** + **叙事自动策展（连拍去重 + 开篇/过渡/高潮/收尾排布）** + **实时软打样与超色域警告** + **联机拍摄热文件夹全自动暗房（`WatchFolder`）**。

### 5. 6 大旗舰级产品交互与全源 AI / 跨端协同生态
- **画布「所指即所得 Pin-to-AI」（`P` 键）+ AI 可回放修图故事线（Interactive Storyboard）**：在 60fps 画布落针标注半径与指令直达大模型；AI 调修步骤可 850ms 逐帧动态回放、按步开关、0–200% 缩放或任意步分叉。
- **三态自适应工作台（`极简 Instant` / `专业 Pro` / `实验室 HyperLab`）**：新手 3 秒看真缩略图 6 流派光桌一键出大片；专业摄影师享全功能暗房与软打样；极客与 AI 玩家畅游 5 页签实验室、SVG 6 维个人美学 DNA 雷达图、多风格人格隔离与跨四端确定性 **`.alba-flow.json`** 动作工作流。
- **全源大模型 & 25 工具原生 MCP（`alba-llm`, `alba-mcp`）**：直连本地网关（Magpie / llama-swap / Ollama / OneAPI）、官方云端 API 与本地订阅执行器（Claude / Codex / Antigravity / Pi），支持本机 **Codex CLI GPT 原生生图 + 原片 45–100 MP 细节超清融合**，并对外暴露 **25 个官方 `rmcp` MCP 工具**。
- **Android / iPhone 随身暗房遥控器 & 沙发审片台（`alba-sync`, `apps/alba-ios`, `apps/alba-mobile-nsh`, `apps/alba-mobile`）**：提供纯 SwiftUI 原生 iPhone 版（`apps/alba-ios`，支持免 Mac 通过 `xtool` 构建与签名）、原生构建 Android / iOS 工程（`apps/alba-mobile-nsh`）及 Expo 跨平台版；手机随时收图入离线队列 → 电脑端自动反演调色配方；支持并发冲突保护的沙发全屏打星/旗标审片与远程下发批量精修指令（移动端正式签名发布指引见 [docs/MOBILE_RELEASE_SIGNING.md](docs/MOBILE_RELEASE_SIGNING.md)）。

---

## 架构分层 / Architecture（25 Pure Rust Crates）

详见 [docs/ARCHITECTURE_OVERVIEW.md](docs/ARCHITECTURE_OVERVIEW.md)。全工程严格遵守单向分层依赖（由 `cargo xtask layers` 在 CI 自动守门）：

```text
L0  alba-model            零重依赖数据契约、AlbaEditRecipe 分支树与核心 Trait
L1  alba-raw              纯 Rust RAW 解码（flashraw）、内嵌预览快抽与 DNG Opcode 解析
    alba-color            相机矩阵、moxcms ICC、OkLab/OkLCh、AgX/Sigmoid、.cube LUT
L2  alba-pipeline         WGSL 超级计算核（raw.wgsl + finish.wgsl）与 CPU f32 数值标准参考
    alba-postproc         6 类蒙版、保边滤波、去雾/降噪/锐化、单应透视、暗角颗粒、Poisson 修复
L3  alba-ai-ops           超人类 AI 程序化引擎（3D RBF 流形、虚拟重打光、小波雕塑、像素 VM、千图千面）
    alba-hypercompose     4 阶 11 算子纯 Rust 多图融合引擎（九宫格/EXIF相框/金字塔拼贴/超融/3D视差）
    alba-masterlab        三层银盐胶片、线性散景、变形炫光、逆向调色、策展、Ultra HDR、热文件夹
    alba-merge            HDR 包围去鬼影合成、广角全景接片、多帧 Sigma 降噪堆栈
    alba-pro-export       16-bit PSD、8/10-bit Display-P3/PQ/HLG AVIF、OpenEXR 16F/32F
    alba-gpu / alba-cache / alba-catalog / alba-cull / alba-review / alba-taste / alba-export / alba-hostshare
L4  alba-llm              全源云端大模型、本地网关与本地执行器接入 + 后台断点续跑批托管
    alba-sync             多端配对、灵感入库、沙发审片与远程暗房遥控 HTTP 服务（Open Pairing v0.1）
    alba-app              唯一权威引擎与命令中枢（DCP、MonetGPT 标定、统一确定性 .alba-flow.json 工作流）
L5  alba-mcp              官方 rmcp 原生 MCP Server（25 个全权限工具，stdio）
    alba-cli              全功能无头命令行工具（`alba`）
L6  apps/alba-desktop     Tauri v2 原生桌面壳（零拷贝 WebGPU 画布 + .msi / -setup.exe 安装包）
    apps/ui               React 19 + TypeScript + Tailwind v4 + WebGPU 液态玻璃三态暗房界面
    apps/alba-ios         iPhone 纯 SwiftUI 原生伴侣应用（Swift 6 + xtool，iOS 17+，Alba.ipa）
    apps/alba-mobile-nsh  Android + iPhone 原生手机伴侣应用（nsh.dev，含 iOS 原生共享扩展）
    apps/alba-mobile      Android + iPhone Expo React Native 手机伴侣应用
    apps/alba-onnx-worker 短命 GPU ONNX 子进程（Win32 Job Object，退出即 100% 归还显存）
    sidecar/alba-trainer  离线错峰 FedPAIE / PrefLUT / PCVP 自蒸馏 Python 侧车（日常修图 0 Python 依赖）
```

---

## 快速上手 / Quick Start

### 1. 构建与工程门禁（Rust 1.95+，Edition 2024，零 Clang 依赖）

```bash
# 全仓格式化、零警告 Clippy、25-Crate 分层校验、许可证合规与测试
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo xtask layers
cargo deny check licenses
cargo nextest run --workspace

# CPU f32 vs DX12/Vulkan GPU 数值精度对拍
cargo xtask parity
```

### 2. 无头命令行 `alba`

```bash
# 极速零导入选片与性能基准
alba cull /path/to/raws
alba bench /path/to/raws --develop-samples 4

# 场景线性全后期显影（支持 .jpg / .tif / .png / .webp / .psd / .avif / .exr）与 Ultra HDR 增益图导出
alba develop photo.NEF -o out.psd --exposure 0.3 --highlights -45 --clarity 20 --dehaze 12 --save-sidecar
alba ultra-hdr photo.NEF -o photo_uhdr.jpg

# 三层银盐化学胶片 + 物理线性散景 + 变形炫光 / 深度逆向拆解参考图 / 实时软打样
alba film-lab photo.NEF -o film.jpg --preset cinestill800t --halation --bokeh swirl --flare blue_cyan
alba reverse-grade master_ref.jpg --out-recipe reversed.alba.json
alba soft-proof photo.NEF --target print --out-warning gamut_warn.jpg

# 超人类「千图千面」异质化并行批修 / 组图连续性 / 叙事策展 / 四端统一 .alba-flow.json / 联机热文件夹
alba hetero-batch /path/to/raws -o /path/to/out --diversity 0.85 --save-sidecar
alba series-match shot1.NEF shot2.NEF shot3.NEF --save-sidecars
alba curate /path/to/raws/*.NEF -k 9
alba run-flow look.alba-flow.json photo.NEF -o out.jpg --save-sidecar
alba watch-folder /tethered/in -o /tethered/out --flow look.alba-flow.json

# 4 阶多图创意拼图与超越极限融合（以及 HDR / 全景 / 堆栈）
alba compose --op story --mode polaroid --title "ALBA DAWN" a.NEF b.NEF c.NEF -o story.jpg
alba compose --op super-fusion raw_100mp.DNG gen_edit.png -o super_fused.jpg
alba compose --op parallax photo.NEF -o ./parallax_frames --frames 8
alba hdr-merge brk1.NEF brk2.NEF brk3.NEF -o hdr.exr

# 启动原生 25 工具 MCP 服务与手机多端协同服务
alba-mcp --catalog alba-catalog.db
alba sync-server --bind 0.0.0.0:8787 --pair --ai-analyzer
```

### 3. 桌面原生软件、安装包与移动端构建

```bash
# 构建前端并打包原生 Windows .msi / -setup.exe 安装包
cd apps/ui && pnpm install && pnpm build
cd ../alba-desktop && ../ui/node_modules/.bin/tauri build

# 构建原生 Android / iOS 手机伴侣（SwiftUI iPhone / nsh.dev / Expo 跨平台）
cd apps/alba-ios && swift test && xtool dev build --configuration release --ipa
cd ../alba-mobile-nsh && nsh check && nsh test && nsh build android
cd ../alba-mobile && npm ci && npm run typecheck && npm test
```

---

## License

Dual-licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT License](LICENSE-MIT), at your option. Zero GPL/LGPL/AGPL dependencies (enforced in CI via `deny.toml`). Full third-party copyright and license notices (including Liquid Glass UI components) are bundled in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
