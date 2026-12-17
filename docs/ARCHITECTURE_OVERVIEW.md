# Alba（晨曦）系统架构总览

> **软件名称**：Alba（晨曦）｜**开源许可**：`MIT OR Apache-2.0`｜**工具链**：Rust Edition 2024（1.95+，25 Pure Rust Crates，零 Clang/GPL 依赖）

## 1. 第一性原理与六大核心设计支柱

1. **极致 Rust 性能与分级零拷贝管线**：
   - 选片阶段零 RAW 解码直抽内嵌预览（并行约 2–4 ms/张）；
   - `flashraw` 纯 Rust 解码（45.4 MP NEF 约 47 ms，100.7 MP DNG 约 316 ms，与 LibRaw 全幅 0 误差）；
   - 常驻 DX12 GPU 单例（`OnceLock<Gpu>` / `OnceLock<RawGpu>`）+ 传感器与线性底图两级 LRU 缓存 + Rayon 全多图并行加载；
   - 桌面交互走 448 字节 Uniform 零拷贝 WebGPU 管线（4K 全特效 60fps），导出走独立有界并发队列。
2. **场景线性色彩科学（Scene-Referred Linear Rec.2020 D65）**：
   - 全流程保留负噪声与 >1.0 高光能量：`inpaint-opposed` 高光重建、RCD 去马赛克、DNG `OpcodeList3` 几何逆采样、解析式 AgX / Sigmoid / Filmic、OkLCh 8 色 HSL & 3-Way 色轮、四面体 3D LUT、本机 `.dcp` 相机配置直读、`moxcms` SIMD ICC 校色；
   - 完整专业后期算子（`alba-postproc`）与三层卤化银胶片化学 / 线性光学散景 / 2× 变形炫光 / ISO 21496-1 Ultra HDR 增益图 / 实时软打样（`alba-masterlab`）；
   - 每个 GPU WGSL 计算核均配 CPU f32 数学参考对拍（`cargo xtask parity`，最大 ΔE00 `0.00057`）。
3. **超人类 AI 程序化后期 + 4 阶多图融合**：
   - `alba-ai-ops` 打破常规滑块上限：3D RBF 色彩流形、4D 空间色场、Cholesky/SW 最优传输、2.5D 虚拟重打光与体积丁达尔光束、景深雾/红晕/黑柔、5 频段保边小波雕塑、PatchMatch 修复、沙盒 `PixelProgram` 表达式 VM、生成式高频桥接与「千图千面」多核异质化批处理；
   - `alba-hypercompose` + `alba-merge` 覆盖从 1 阶九宫格/长图/EXIF 胶片相框/双重曝光，到 2 阶 HDR/全景/堆栈/金字塔无痕拼贴/景深与时空合成，到 3 阶生成式 45–100 MP 高频超融/手持 2× 超分/前向能量改画幅，再到 4 阶黄金瞬间最小割缝/跨材质眩光迁移/多参考 W2 风格混酿/0 空洞 3D 微视差。
4. **全源大模型自由操控 + 本地品味闭环 + 25 工具原生 MCP**：
   - `alba-llm` 统一接入本地网关、官方云端 API 与本地订阅执行器，支持前台 60fps 实时对话看调（含画布 `Pin-to-AI` 落针与交互式分镜故事线回放）与后台 SQLite/JSON 检查点批托管；
   - `alba-taste`（分场景 BT / Sequential Gallery GP / Δθ / Match Look）+ `alba-masterlab::DeepReverseGrade`（任意参考图自动白盒逆向拆解）+ 短命子进程 `alba-onnx-worker` + 离线侧车 `sidecar/alba-trainer`（FedPAIE / PrefLUT / PCVP）；
   - `alba-mcp` 通过官方 `rmcp` stdio 暴露 **25 个全权限工具**，让任何外部 AI 代理调用 Alba 全套引擎。
5. **三态自适应桌面壳 + 统一确定性工作流（`.alba-flow.json`）**：
   - 顶栏一键切换 `极简 Instant`（真缩略图 6 流派光桌一键出片）/ `专业 Pro`（ISO 3664 暗房 + 软打样）/ `实验室 HyperLab`（5 页签：光桌杂交逆向 / 胶片散景物理 / `AiProgram` 编程 / 千图千面·策展·联机暗房 / SVG 6 维美学 DNA 雷达图）；
   - `alba-app::workflow::AlbaWorkflow` 把白盒、后期、`AiProgram` 与 `OpticalLab` 打包成 `.alba-flow.json`，在桌面端、CLI、热文件夹与 MCP 四端输出 100% 确定性一致的像素；会话 WAL 守护与零防御软删除确保永不丢活、原片永只读。
6. **Android + iPhone 随身暗房遥控器 & 沙发审片台 2.0**：
   - Open Pairing Protocol v0.1（6 位一次性配对码 + SHA-256 可吊销 Bearer 令牌 + Keychain/Keystore 加密 + 离线 SQLite WAL 发件箱）；
   - 手机系统原生分享随手发图 → 电脑端自动并发提取 VLM 品味卡片 + 纯 Rust `DeepReverseGrade` 白盒配方基因；
   - 手机端实时浏览电脑批修进度与鉴权成片墙、沙发全屏打星/旗标审片、一键套用灵感基因并可远程发指令遥控电脑 GPU 重算单张或启动千图千面批修。

## 2. 25-Crate 单向分层结构（`cargo xtask layers` 自动守门）

- **L0**：`alba-model`
- **L1**：`alba-color`、`alba-raw`
- **L2**：`alba-pipeline`、`alba-postproc`
- **L3**：`alba-ai-ops`、`alba-cache`、`alba-catalog`、`alba-cull`、`alba-export`、`alba-gpu`、`alba-hostshare`、`alba-hypercompose`、`alba-masterlab`、`alba-merge`、`alba-pro-export`、`alba-review`、`alba-taste`
- **L4**：`alba-app`、`alba-llm`、`alba-sync`
- **L5**：`alba-cli`、`alba-mcp`
- **L6**：`alba-desktop`、`alba-onnx-worker`（前端 `apps/ui`、移动端 `apps/alba-mobile`、离线训练侧车 `sidecar/alba-trainer`）

## 3. 显存零冲突与原生安全治理

- 主进程 ONNX 锁定 CPU EP（0 MB 常驻 AI 显存）；批量视觉嵌入与语义蒙版走短命进程 `alba-onnx-worker`（Win32 Job Object 托管，退出瞬间 OS 级 100% 回收显存）；
- 离线自蒸馏解耦在 `sidecar/alba-trainer`，日常修图零 Python 依赖；
- `alba-hostshare` 礼让插件可在共享主机高算力窗口自动退让，保障系统零卡顿；
- 桌面关闭窗口自动优雅释放内嵌同步服务与热文件夹监听线程，确保零残留后台进程。
