//! 离线四方对照 HTML：一张单文件网页，图片 base64 内嵌，无任何外链，断网、拷 U 盘都能开。

use std::fmt::Write as _;
use std::path::Path;

use alba_model::{AlbaError, Result};
use base64::Engine as _;

use crate::crops::CropTile;
use crate::diag::Diagnostics;

/// 对照里的一方。
pub struct ReportPanel {
    pub label: String,
    /// 图像字节（JPEG / PNG / WebP）
    pub image: Vec<u8>,
    pub mime: String,
    pub diagnostics: Diagnostics,
    pub notes: String,
}

/// 附加的 100% 裁片拼图。
pub struct ReportCrops {
    pub title: String,
    pub webp: Vec<u8>,
    pub tiles: Vec<CropTile>,
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn data_uri(mime: &str, bytes: &[u8]) -> String {
    format!(
        "data:{mime};base64,{}",
        base64::engine::general_purpose::STANDARD.encode(bytes)
    )
}

fn pct_cell(v: f64, warn: f64) -> String {
    let cls = if v >= warn { " class=\"warn\"" } else { "" };
    format!("<td{cls}>{:.2}%</td>", v * 100.0)
}

fn stats_table(d: &Diagnostics) -> String {
    let mut t =
        String::from("<table><tr><th></th><th>R</th><th>G</th><th>B</th><th>合计</th></tr>");
    if let Some(l) = &d.linear {
        let _ = write!(
            t,
            "<tr><th>线性 &gt;1.0</th>{}{}{}{}</tr><tr><th>线性 &lt;0</th>{}{}{}{}</tr>\
             <tr><th>线性最大值</th><td>{:.3}</td><td>{:.3}</td><td>{:.3}</td><td></td></tr>",
            pct_cell(l.over_frac[0], 0.005),
            pct_cell(l.over_frac[1], 0.005),
            pct_cell(l.over_frac[2], 0.005),
            pct_cell(l.over_any_frac, 0.005),
            pct_cell(l.under_frac[0], 0.005),
            pct_cell(l.under_frac[1], 0.005),
            pct_cell(l.under_frac[2], 0.005),
            pct_cell(l.under_any_frac, 0.005),
            l.max[0],
            l.max[1],
            l.max[2],
        );
    }
    if let Some(o) = &d.output {
        let _ = write!(
            t,
            "<tr><th>输出 ≥254</th>{}{}{}{}</tr><tr><th>输出 ≤2</th>{}{}{}{}</tr>",
            pct_cell(o.clip_frac[0], 0.005),
            pct_cell(o.clip_frac[1], 0.005),
            pct_cell(o.clip_frac[2], 0.005),
            pct_cell(o.clip_all_frac, 0.005),
            pct_cell(o.black_frac[0], 0.005),
            pct_cell(o.black_frac[1], 0.005),
            pct_cell(o.black_frac[2], 0.005),
            pct_cell(o.dead_black_frac, 0.005),
        );
    }
    t.push_str("</table>");
    if let Some(o) = &d.output {
        let peak = o
            .luma_histogram_64
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .max(1) as f64;
        t.push_str("<svg class=\"hist\" viewBox=\"0 0 256 48\" preserveAspectRatio=\"none\" aria-label=\"亮度直方图\">");
        for (i, v) in o.luma_histogram_64.iter().enumerate() {
            let h = (*v as f64 / peak * 46.0).max(if *v > 0 { 0.5 } else { 0.0 });
            let _ = write!(
                t,
                "<rect x=\"{}\" y=\"{:.2}\" width=\"3.6\" height=\"{:.2}\"/>",
                i * 4,
                48.0 - h,
                h
            );
        }
        t.push_str("</svg>");
    }
    t
}

/// 生成四方对照网页（1…4 方均可）。
pub fn four_way_report(
    title: &str,
    subtitle: &str,
    panels: &[ReportPanel],
    crops: Option<&ReportCrops>,
) -> String {
    let mut h = String::new();
    let _ = write!(
        h,
        r#"<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{t}</title>
<style>
:root{{--bg:#151517;--panel:#1f1f22;--line:#2e2e33;--ink:#e8e6e1;--mute:#9a978f;--warn:#e0634f;--accent:#c9a86a}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:14px/1.55 "PingFang SC","Microsoft YaHei",system-ui,sans-serif}}
header{{padding:28px 32px 8px}}h1{{margin:0;font-size:22px;font-weight:600;letter-spacing:.02em}}
header p{{margin:6px 0 0;color:var(--mute)}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(420px,1fr));gap:18px;padding:18px 32px}}
figure{{margin:0;background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
figure img{{display:block;width:100%;height:auto;background:#000}}
figcaption{{padding:12px 14px 14px}}.label{{font-weight:600;font-size:15px}}.badge{{display:inline-block;min-width:22px;padding:1px 6px;margin-right:8px;border-radius:5px;background:var(--accent);color:#151517;text-align:center;font-weight:700}}
.notes{{color:var(--mute);margin:4px 0 8px;white-space:pre-wrap}}
table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:12.5px}}
th,td{{padding:3px 6px;border-bottom:1px solid var(--line);text-align:right}}th:first-child{{text-align:left;color:var(--mute);font-weight:400}}
td.warn{{color:var(--warn);font-weight:600}}
svg.hist{{width:100%;height:48px;margin-top:8px;fill:#8d8a82}}
section.crops{{padding:8px 32px 32px}}section.crops h2{{font-size:16px;font-weight:600}}
section.crops img{{max-width:100%;image-rendering:pixelated;border:1px solid var(--line);border-radius:6px}}
.boxes{{color:var(--mute);font-size:12.5px}}
@media (max-width:520px){{header,.grid,section.crops{{padding-left:16px;padding-right:16px}}.grid{{grid-template-columns:1fr}}}}
</style></head><body><header><h1>{t}</h1><p>{s}</p></header><div class="grid">"#,
        t = esc(title),
        s = esc(subtitle)
    );
    for (i, p) in panels.iter().enumerate() {
        let badge = (b'A' + i as u8) as char;
        let _ = write!(
            h,
            r#"<figure><img alt="{l}" src="{src}"><figcaption><div class="label"><span class="badge">{badge}</span>{l}</div><div class="notes">{n}</div>{table}</figcaption></figure>"#,
            l = esc(&p.label),
            src = data_uri(&p.mime, &p.image),
            n = esc(&p.notes),
            table = stats_table(&p.diagnostics)
        );
    }
    h.push_str("</div>");
    if let Some(c) = crops {
        let _ = write!(
            h,
            r#"<section class="crops"><h2>{}</h2><img alt="100% 裁片" src="{}"><p class="boxes">"#,
            esc(&c.title),
            data_uri("image/webp", &c.webp)
        );
        for t in &c.tiles {
            let _ = write!(
                h,
                "{}：原图 x={} y={} 宽={} 高={}<br>",
                esc(&t.label),
                t.crop.x,
                t.crop.y,
                t.crop.w,
                t.crop.h
            );
        }
        h.push_str("</p></section>");
    }
    h.push_str("</body></html>");
    h
}

/// 写网页文件（同目录临时文件再改名，不会留下半个文件）。
pub fn write_report(path: &Path, html: &str) -> Result<()> {
    let tmp = path.with_extension("html.tmp");
    std::fs::write(&tmp, html).map_err(|e| AlbaError::io(&tmp, e))?;
    std::fs::rename(&tmp, path).map_err(|e| AlbaError::io(path, e))
}
