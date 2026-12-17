//! Alba（晨曦）L5 原生 MCP Server（官方 Rust SDK `rmcp`，stdio）。
//!
//! - [`AlbaControlSurface`]：暗房全权限操控面 Trait，由 `alba-app` 注入；
//! - [`AlbaMcpServer`]：把操控面翻译成 18 个 MCP 工具；
//! - [`CatalogSurface`]：真实 `alba-catalog` + `alba-review` 拼成的参考实现，渲染器可替换。

mod catalog_surface;
mod server;
mod surface;

pub use catalog_surface::{CatalogSurface, FileImageRenderer, PreviewRenderer};
pub use server::{AlbaMcpServer, Empty, TOOL_NAMES};
pub use surface::*;
