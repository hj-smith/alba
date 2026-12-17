//! 矢量文字排版：用 `ab_glyph` 加载系统自带的中英文矢量字体，抗锯齿光栅化任意 UTF-8 文本
//! （中文标题、相机型号、版权水印）。按序探测 Windows / macOS / Linux 常见字体，
//! 逐字选第一个含该字形的字体；系统一个字体都找不到时才退回内置 5×7 点阵（覆盖全部可见 ASCII）。

use std::sync::OnceLock;

use ab_glyph::{Font, FontArc, FontVec, PxScale, ScaleFont, point};
use alba_model::ImageF32;

/// 按优先级探测的字体文件（中文优先，再补拉丁字体）。
const FONT_CANDIDATES: &[&str] = &[
    "C:\\Windows\\Fonts\\msyh.ttc",
    "C:\\Windows\\Fonts\\msyhbd.ttc",
    "C:\\Windows\\Fonts\\simhei.ttf",
    "C:\\Windows\\Fonts\\simsun.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/wenquanyi/wqy-microhei/wqy-microhei.ttc",
    "C:\\Windows\\Fonts\\segoeui.ttf",
    "C:\\Windows\\Fonts\\arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans.ttf",
];

struct Fonts {
    list: Vec<FontArc>,
    names: Vec<String>,
}

fn fonts() -> &'static Fonts {
    static FONTS: OnceLock<Fonts> = OnceLock::new();
    FONTS.get_or_init(|| {
        let mut list = Vec::new();
        let mut names = Vec::new();
        let mut has_cjk = false;
        for path in FONT_CANDIDATES {
            let Ok(data) = std::fs::read(path) else {
                continue;
            };
            let Ok(font) = FontVec::try_from_vec_and_index(data, 0) else {
                continue;
            };
            let cjk = font.glyph_id('晨').0 != 0;
            // 一个中文字体 + 一个拉丁字体就够了
            if cjk && has_cjk {
                continue;
            }
            has_cjk |= cjk;
            list.push(FontArc::new(font));
            names.push((*path).to_string());
            if has_cjk && list.len() >= 2 {
                break;
            }
        }
        Fonts { list, names }
    })
}

/// 当前生效的矢量字体文件路径（空表示退回内置点阵）。
pub fn loaded_font_paths() -> Vec<String> {
    fonts().names.clone()
}

struct Placed {
    font: usize,
    glyph: ab_glyph::Glyph,
}

/// 文字排版结果：字形、总宽、行高与基线。
struct Layout {
    glyphs: Vec<Placed>,
    width: f32,
    height: f32,
}

fn pick_font(f: &Fonts, ch: char) -> usize {
    f.list
        .iter()
        .position(|font| font.glyph_id(ch).0 != 0)
        .unwrap_or(0)
}

fn layout(text: &str, px: f32) -> Layout {
    let f = fonts();
    let scale = PxScale::from(px);
    let primary = f.list[0].as_scaled(scale);
    let ascent = f
        .list
        .iter()
        .map(|font| font.as_scaled(scale).ascent())
        .fold(primary.ascent(), f32::max);
    let descent = f
        .list
        .iter()
        .map(|font| font.as_scaled(scale).descent())
        .fold(primary.descent(), f32::min);
    let mut caret = 0.0f32;
    let mut prev: Option<(usize, ab_glyph::GlyphId)> = None;
    let mut glyphs = Vec::new();
    for ch in text.chars() {
        if ch.is_control() {
            continue;
        }
        let fi = pick_font(f, ch);
        let sf = f.list[fi].as_scaled(scale);
        let id = sf.glyph_id(ch);
        if let Some((pf, pid)) = prev
            && pf == fi
        {
            caret += sf.kern(pid, id);
        }
        glyphs.push(Placed {
            font: fi,
            glyph: id.with_scale_and_position(scale, point(caret, ascent)),
        });
        caret += sf.h_advance(id);
        prev = Some((fi, id));
    }
    Layout {
        glyphs,
        width: caret,
        height: ascent - descent,
    }
}

/// 文本在给定字号（像素高）下的宽度与行高（像素）。
pub fn measure_text(text: &str, px: f32) -> (u32, u32) {
    if fonts().list.is_empty() {
        let s = bitmap_scale(px);
        return (bitmap_width(text, s), 7 * s);
    }
    let l = layout(text, px.max(4.0));
    (l.width.ceil() as u32, l.height.ceil() as u32)
}

/// 把文本光栅化成覆盖率蒙版（行主序，0…1）。
pub fn rasterize_text(text: &str, px: f32) -> (u32, u32, Vec<f32>) {
    let f = fonts();
    if f.list.is_empty() {
        let s = bitmap_scale(px);
        let w = bitmap_width(text, s);
        let h = 7 * s;
        let mut m = vec![0.0f32; (w * h) as usize];
        bitmap_draw(text, s, |x, y| {
            if x < w && y < h {
                m[(y * w + x) as usize] = 1.0;
            }
        });
        return (w, h, m);
    }
    let l = layout(text, px.max(4.0));
    let w = l.width.ceil().max(1.0) as u32 + 2;
    let h = l.height.ceil().max(1.0) as u32 + 2;
    let mut m = vec![0.0f32; (w * h) as usize];
    for g in l.glyphs {
        if let Some(o) = f.list[g.font].outline_glyph(g.glyph) {
            let b = o.px_bounds();
            o.draw(|gx, gy, c| {
                let x = b.min.x as i32 + gx as i32 + 1;
                let y = b.min.y as i32 + gy as i32 + 1;
                if x >= 0 && y >= 0 && (x as u32) < w && (y as u32) < h {
                    let i = (y as u32 * w + x as u32) as usize;
                    m[i] = m[i].max(c.clamp(0.0, 1.0));
                }
            });
        }
    }
    (w, h, m)
}

/// 覆盖率蒙版按 alpha 叠到画布 (x0, y0)，返回覆盖率 > 0.1 的像素数。
pub fn blend_mask(
    canvas: &mut ImageF32,
    mask: (u32, u32, &[f32]),
    x0: i32,
    y0: i32,
    color: [f32; 3],
    opacity: f32,
) -> usize {
    let (w, h, m) = mask;
    let a0 = opacity.clamp(0.0, 1.0);
    let (cw, ch) = (canvas.width as i32, canvas.height as i32);
    let mut drawn = 0;
    for y in 0..h as i32 {
        let py = y0 + y;
        if py < 0 || py >= ch {
            continue;
        }
        for x in 0..w as i32 {
            let px = x0 + x;
            if px < 0 || px >= cw {
                continue;
            }
            let c = m[(y * w as i32 + x) as usize];
            if c <= 0.0 {
                continue;
            }
            let a = a0 * c;
            let i = (py as usize * canvas.width as usize + px as usize) * 3;
            for (k, c) in color.iter().enumerate() {
                canvas.data[i + k] = canvas.data[i + k] * (1.0 - a) + c * a;
            }
            if c > 0.1 {
                drawn += 1;
            }
        }
    }
    drawn
}

/// 在画布 (x0, y0)（行框左上角）以字号 `px` 抗锯齿印刻文本，返回着色像素数。
pub fn draw_text(
    canvas: &mut ImageF32,
    text: &str,
    x0: i32,
    y0: i32,
    px: f32,
    color: [f32; 3],
    opacity: f32,
) -> usize {
    let (w, h, m) = rasterize_text(text, px);
    blend_mask(canvas, (w, h, &m), x0 - 1, y0 - 1, color, opacity)
}

// ───────────── 内置点阵兜底（系统没有任何矢量字体时） ─────────────

fn bitmap_scale(px: f32) -> u32 {
    ((px / 8.0).round() as u32).max(1)
}

fn bitmap_width(text: &str, s: u32) -> u32 {
    let n = text.chars().count() as u32;
    if n == 0 { 0 } else { n * 6 * s - s }
}

fn bitmap_draw(text: &str, s: u32, mut put: impl FnMut(u32, u32)) {
    let mut cx = 0u32;
    for ch in text.chars() {
        let rows = crate::simple_collage::glyph_5x7(ch);
        for (ry, &bits) in rows.iter().enumerate() {
            for rx in 0..5u32 {
                if (bits >> (4 - rx)) & 1 == 1 {
                    for sy in 0..s {
                        for sx in 0..s {
                            put(cx + rx * s + sx, ry as u32 * s + sy);
                        }
                    }
                }
            }
        }
        cx += 6 * s;
    }
}
