// Alba（晨曦）全功能专业暗房零拷贝显影着色器 (Shared WebGPU + Rust wgpu/naga 31 + DX12 HLSL SM5.1)
// 许可证：MIT OR Apache-2.0
// 设计约束：
// 1. 100% 零拷贝 GPU 实时渲染：所有滑块/曲线/蒙版/污点交互仅写入 448B Uniform + 1152B Storage + 1KB 曲线纹理，严禁跨 IPC 传像素。
// 2. 所有结构体成员严格 16 字节对齐（全 vec4<f32>），所有非统一分支采样均采用 textureSampleLevel(..., 0.0)。
// 3. 局部与成片效果 → 线性 Rec.2020 光影/饱和度/亮度及 RGB 曲线
//    → 显色 → OkLCh 和分级 → 四面体 LUT → sRGB 输出。

struct DevelopUniforms {
    // x: exposure_ev (-4..4), y: contrast (-100..100), z: highlights (-100..100), w: shadows (-100..100)
    tone_a: vec4<f32>,
    // x: whites (-100..100), y: blacks (-100..100), z: temp_offset (-1..1), w: tint_offset (-1..1)
    tone_b: vec4<f32>,
    // x: vibrance (-100..100), y: saturation (-100..100), z: lut_strength (0..1), w: tone_mapper (0..3)
    color_a: vec4<f32>,
    // x: zoom, y: pan_x (uv), z: pan_y (uv), w: image_aspect
    view_a: vec4<f32>,
    // x: canvas_aspect, y: show_original (0/1), z: show_clipping (0/1), w: split_curtain_x (<0 off, 0..1 active)
    view_b: vec4<f32>,
    // x: loupe_active (0/1), y: loupe_uv_x, z: loupe_uv_y, w: loupe_radius_px
    loupe_a: vec4<f32>,
    // x: canvas_w, y: canvas_h, z: img_w, w: img_h
    loupe_b: vec4<f32>,
    // x: clarity (-100..100), y: texture (-100..100), z: dehaze (-100..100), w: sharpening (0..150)
    detail_a: vec4<f32>,
    // x: sharpen_radius (0.5..3), y: sharpen_masking (0..100), z: denoise_luma (0..100), w: denoise_color (0..100)
    detail_b: vec4<f32>,
    // x: vignette_amount (-100..100), y: vignette_midpoint (0..100), z: vignette_roundness (-100..100), w: vignette_feather (0..100)
    effects_a: vec4<f32>,
    // x: grain_amount (0..100), y: grain_size (1..100), z: grain_roughness (0..100), w: show_mask_overlay (0/1)
    effects_b: vec4<f32>,
    // x: crop_x, y: crop_y, z: crop_w, w: crop_h (normalized 0..1)
    crop_rect: vec4<f32>,
    // x: crop_mode_active (0/1), y: flip_h (0/1), z: flip_v (0/1), w: selected_mask_idx (<0 = all)
    geom_flags: vec4<f32>,
    // 3x3 逆单应性矩阵行 0 + mask_count
    homog_r0: vec4<f32>,
    // 3x3 逆单应性矩阵行 1 + spot_count
    homog_r1: vec4<f32>,
    // 3x3 逆单应性矩阵行 2 + curve_active (0/1)
    homog_r2: vec4<f32>,
    // 8 色 OkLCh HSL: 每色 (hue_shift -1..1, sat -1..1, lum -1..1, 0)
    hsl: array<vec4<f32>, 8>,
    // 3-Way 色彩分级色轮: (hue_rad, sat_01, lum_n11, balance_or_blend)
    grade_sh: vec4<f32>,   // w = balance (-1..1)
    grade_mid: vec4<f32>,  // w = blending (0..1)
    grade_hi: vec4<f32>,   // w = hsl_active (0/1)
    grade_gl: vec4<f32>,   // w = grade_active (0/1)
};

struct MaskLayerGpu {
    // x: kind (0=linear,1=radial,2=luma,3=color,4=ai_sky,5=ai_subject), y: enabled, z: invert, w: opacity (0..1)
    header: vec4<f32>,
    // linear: (x1, y1, x2, y2)
    // radial: (cx, cy, rx, ry)
    // luma:   (min_01, max_01, feather_01, 0)
    // color:  (target_hue_rad, hue_tol_rad, min_sat_01, feather_01)
    // ai_sky / ai_subject: (feather_01, focus_x, focus_y, 0)
    geo_a: vec4<f32>,
    // radial: (cos_angle, sin_angle, feather_01, image_aspect)
    geo_b: vec4<f32>,
    // (exposure_ev, contrast, highlights, shadows)
    adj_a: vec4<f32>,
    // (temp_offset_n11, tint_offset_n11, saturation_n11, clarity_n11)
    adj_b: vec4<f32>,
};

struct SpotHealGpu {
    // (x, y, src_x, src_y)
    coords: vec4<f32>,
    // (radius, feather_01, opacity_01, mode: 0=heal, 1=clone)
    params: vec4<f32>,
};

struct LocalData {
    masks: array<MaskLayerGpu, 8>,
    spots: array<SpotHealGpu, 16>,
};

@group(0) @binding(0) var<uniform> u: DevelopUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var lut_tex: texture_3d<f32>;
@group(0) @binding(4) var curve_tex: texture_2d<f32>;
@group(0) @binding(5) var<storage, read> local_buf: LocalData;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

const PI: f32 = 3.14159265359;
const TWO_PI: f32 = 6.28318530718;

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = positions[vid];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

// ── 色彩编码与色彩空间转换 ──

fn srgb_to_linear_ch(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow(max((c + 0.055) / 1.055, 0.0), 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_ch(rgb.r),
        srgb_to_linear_ch(rgb.g),
        srgb_to_linear_ch(rgb.b),
    );
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(max(x, 1e-7), 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(rgb.r),
        linear_to_srgb_ch(rgb.g),
        linear_to_srgb_ch(rgb.b),
    );
}

fn signed_cbrt(x: f32) -> f32 {
    return sign(x) * pow(max(abs(x), 1e-12), 1.0 / 3.0);
}

fn rec709_to_rec2020(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.6274039 * c.r + 0.3292830 * c.g + 0.0433131 * c.b,
        0.0690973 * c.r + 0.9195404 * c.g + 0.0113623 * c.b,
        0.0163914 * c.r + 0.0880133 * c.g + 0.8955953 * c.b,
    );
}

fn rec2020_to_rec709(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        1.6604910 * c.r - 0.5876411 * c.g - 0.07284986 * c.b,
        -0.12455048 * c.r + 1.1328999 * c.g - 0.008349423 * c.b,
        -0.018150764 * c.r - 0.1005789 * c.g + 1.1187297 * c.b,
    );
}

fn luma_rec2020(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2627002, 0.67799807, 0.059301715));
}

fn luma_rec709(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn linear_srgb_to_oklab(c: vec3<f32>) -> vec3<f32> {
    let l = 0.4122214708 * c.r + 0.5363325363 * c.g + 0.0514459929 * c.b;
    let m = 0.2119034982 * c.r + 0.6806995451 * c.g + 0.1073969566 * c.b;
    let s = 0.0883024619 * c.r + 0.2817188376 * c.g + 0.6299787005 * c.b;

    let l_ = signed_cbrt(l);
    let m_ = signed_cbrt(m);
    let s_ = signed_cbrt(s);

    return vec3<f32>(
        0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
        1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
        0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
    );
}

fn oklab_to_linear_srgb(lab: vec3<f32>) -> vec3<f32> {
    let l_ = lab.x + 0.3963377774 * lab.y + 0.2158037573 * lab.z;
    let m_ = lab.x - 0.1055613458 * lab.y - 0.0638541728 * lab.z;
    let s_ = lab.x - 0.0894841775 * lab.y - 1.2914855480 * lab.z;

    let l = l_ * l_ * l_;
    let m = m_ * m_ * m_;
    let s = s_ * s_ * s_;

    return vec3<f32>(
        4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
        -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
        -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s,
    );
}

// ── 色调映射算子 ──

fn tonemap_agx(v:vec3f)->vec3f {
    let inset=mat3x3f(
        vec3f(0.85662717,0.13731897,0.11189821),
        vec3f(0.09512124,0.761242,0.07679942),
        vec3f(0.04825159,0.10143906,0.81130236));
    let outset=mat3x3f(
        vec3f(1.1271006,-0.14132977,-0.14132977),
        vec3f(-0.11060664,1.1578237,-0.11060664),
        vec3f(-0.01649394,-0.01649394,1.2519364));
    let x=(log2(max(inset*v,vec3f(0.000001)))+12.47393)/16.5;
    let d=(saturate(x)-10.0/16.5)*2.4;
    let limit=select(vec3f(0.7151983),vec3f(0.5656756),d<vec3f(0));
    let y=0.4894371+d/pow(1.0+pow(abs(d)/limit,vec3f(1.5)),vec3f(1.0/1.5));
    return outset*pow(max(y,vec3f(0)),vec3f(2.4));
}

fn tonemap_sigmoid(v:vec3f)->vec3f {
    let t=pow(max(v,vec3f(0)),vec3f(1.35));
    return t/(t+0.82*pow(0.18,0.35));
}

fn tonemap_filmic(v:vec3f)->vec3f {
    let x=max(v,vec3f(0));
    return x/(1.0+x);
}

// ── 几何变换与坐标映射 ──

fn get_effective_aspect() -> f32 {
    let img_aspect = max(u.view_a.w, 0.01);
    if (u.geom_flags.x > 0.5) {
        return img_aspect;
    }
    let cw = max(u.crop_rect.z, 0.02);
    let ch = max(u.crop_rect.w, 0.02);
    return max(img_aspect * (cw / ch), 0.01);
}

fn map_canvas_uv_to_displayed_uv(canvas_uv: vec2<f32>) -> vec2<f32> {
    let zoom = max(u.view_a.x, 0.05);
    let pan = vec2<f32>(u.view_a.y, u.view_a.z);
    let eff_aspect = get_effective_aspect();
    let canvas_aspect = max(u.view_b.x, 0.01);

    var p = canvas_uv - vec2<f32>(0.5, 0.5);
    if (canvas_aspect > eff_aspect) {
        p.x = p.x * (canvas_aspect / eff_aspect);
    } else {
        p.y = p.y * (eff_aspect / canvas_aspect);
    }
    p = p / (zoom * 0.94);
    return p + vec2<f32>(0.5, 0.5) - pan;
}

fn apply_inverse_geometry(img_uv_in: vec2<f32>) -> vec2<f32> {
    var uv = img_uv_in;
    if (u.geom_flags.y > 0.5) {
        uv.x = 1.0 - uv.x;
    }
    if (u.geom_flags.z > 0.5) {
        uv.y = 1.0 - uv.y;
    }
    // 3×3 逆单应性投影（拉直 + 水平/垂直透视梯形校正）
    let nx = u.homog_r0.x * uv.x + u.homog_r0.y * uv.y + u.homog_r0.z;
    let ny = u.homog_r1.x * uv.x + u.homog_r1.y * uv.y + u.homog_r1.z;
    let nw = u.homog_r2.x * uv.x + u.homog_r2.y * uv.y + u.homog_r2.z;
    let safe_w = select(nw, 1e-4, abs(nw) < 1e-4);
    return vec2<f32>(nx / safe_w, ny / safe_w);
}

// ── 实时污点消除（最多 16 个斑点：泊松光照感知 Heal / 羽化仿制 Clone） ──

fn sample_src_display(uv: vec2<f32>) -> vec3<f32> {
    let raw = textureSampleLevel(src_tex, linear_sampler, uv, 0.0).rgb;
    if (u.hsl[1].w > 0.5) {
        return linear_to_srgb(saturate(rec2020_to_rec709(max(raw, vec3<f32>(0.0)))));
    }
    return raw;
}

fn sample_with_spots(src_uv: vec2<f32>, img_uv: vec2<f32>) -> vec3<f32> {
    let is_linear_rec2020 = u.hsl[1].w > 0.5;
    var col = textureSampleLevel(src_tex, linear_sampler, src_uv, 0.0).rgb;
    let spot_count = u32(clamp(round(u.homog_r1.w), 0.0, 16.0));
    if (spot_count == 0u) {
        return col;
    }
    let img_aspect = max(u.view_a.w, 0.01);
    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        if (i >= spot_count) {
            break;
        }
        let sp = local_buf.spots[i];
        let rad = max(sp.params.x, 0.002);
        let feather = clamp(sp.params.y, 0.02, 1.0);
        let opacity = clamp(sp.params.z, 0.0, 1.0);
        let is_clone = sp.params.w > 0.5;

        // 归一化到短边保持正圆
        let d_raw = img_uv - sp.coords.xy;
        var d_metric = d_raw;
        if (img_aspect >= 1.0) {
            d_metric.x = d_raw.x * img_aspect;
        } else {
            d_metric.y = d_raw.y / img_aspect;
        }
        let dist = length(d_metric);
        if (dist < rad) {
            let inner = rad * (1.0 - feather * 0.85);
            let w = (1.0 - smoothstep(inner, rad, dist)) * opacity;
            let src_patch_img_uv = clamp(sp.coords.zw + d_raw, vec2<f32>(0.001), vec2<f32>(0.999));
            let src_patch_uv = clamp(apply_inverse_geometry(src_patch_img_uv), vec2<f32>(0.001), vec2<f32>(0.999));
            var patch_rgb = textureSampleLevel(src_tex, linear_sampler, src_patch_uv, 0.0).rgb;

            if (!is_clone) {
                // Heal 泊松亮度/色偏自适应：匹配目标点环带光照与源点环带光照
                let ring_off = vec2<f32>(rad / max(img_aspect, 1.0), rad * min(img_aspect, 1.0)) * 0.95;
                let dst_avg = (
                    textureSampleLevel(src_tex, linear_sampler, clamp(apply_inverse_geometry(sp.coords.xy + vec2<f32>(ring_off.x, 0.0)), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb +
                    textureSampleLevel(src_tex, linear_sampler, clamp(apply_inverse_geometry(sp.coords.xy - vec2<f32>(ring_off.x, 0.0)), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb +
                    textureSampleLevel(src_tex, linear_sampler, clamp(apply_inverse_geometry(sp.coords.xy + vec2<f32>(0.0, ring_off.y)), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb +
                    textureSampleLevel(src_tex, linear_sampler, clamp(apply_inverse_geometry(sp.coords.xy - vec2<f32>(0.0, ring_off.y)), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb
                ) * 0.25;
                let src_avg = (
                    textureSampleLevel(src_tex, linear_sampler, clamp(apply_inverse_geometry(sp.coords.zw + vec2<f32>(ring_off.x, 0.0)), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb +
                    textureSampleLevel(src_tex, linear_sampler, clamp(apply_inverse_geometry(sp.coords.zw - vec2<f32>(ring_off.x, 0.0)), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb +
                    textureSampleLevel(src_tex, linear_sampler, clamp(apply_inverse_geometry(sp.coords.zw + vec2<f32>(0.0, ring_off.y)), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb +
                    textureSampleLevel(src_tex, linear_sampler, clamp(apply_inverse_geometry(sp.coords.zw - vec2<f32>(0.0, ring_off.y)), vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb
                ) * 0.25;
                let ratio = clamp((dst_avg + vec3<f32>(0.04)) / (src_avg + vec3<f32>(0.04)), vec3<f32>(0.5), vec3<f32>(2.0));
                if (is_linear_rec2020) {
                    patch_rgb = max(patch_rgb * ratio, vec3<f32>(0.0));
                } else {
                    patch_rgb = clamp(patch_rgb * ratio, vec3<f32>(0.0), vec3<f32>(1.0));
                }
            }
            col = mix(col, patch_rgb, w);
        }
    }
    return col;
}

// ── 实时多尺度细节预处理（降噪 / USM+Masking / Texture / Clarity / Dehaze） ──

fn apply_spatial_detail_and_denoise(
    center_srgb: vec3<f32>,
    src_uv: vec2<f32>,
    local_clarity_boost: f32,
) -> vec3<f32> {
    let clarity = clamp(u.detail_a.x * 0.01 + local_clarity_boost, -1.5, 1.5);
    let texture_amt = u.detail_a.y * 0.01;
    let dehaze = u.detail_a.z * 0.01;
    let sharp_amt = u.detail_a.w * 0.01;
    let sharp_rad = clamp(u.detail_b.x, 0.5, 3.0);
    let sharp_mask = u.detail_b.y * 0.01;
    let dn_luma = u.detail_b.z * 0.01;
    let dn_color = u.detail_b.w * 0.01;

    var col = center_srgb;

    let need_fine = abs(sharp_amt) > 1e-4 || abs(texture_amt) > 1e-4 || dn_luma > 1e-4 || dn_color > 1e-4;
    let need_wide = abs(clarity) > 1e-4 || abs(dehaze) > 1e-4;

    let texel = vec2<f32>(1.0 / max(u.loupe_b.z, 1.0), 1.0 / max(u.loupe_b.w, 1.0));

    if (need_fine) {
        let step_f = texel * sharp_rad;
        let s0 = sample_src_display(clamp(src_uv + vec2<f32>(step_f.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)));
        let s1 = sample_src_display(clamp(src_uv - vec2<f32>(step_f.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)));
        let s2 = sample_src_display(clamp(src_uv + vec2<f32>(0.0, step_f.y), vec2<f32>(0.0), vec2<f32>(1.0)));
        let s3 = sample_src_display(clamp(src_uv - vec2<f32>(0.0, step_f.y), vec2<f32>(0.0), vec2<f32>(1.0)));
        let blur_fine = (s0 + s1 + s2 + s3) * 0.25;

        // 与 detail::denoise 相同的 5×5 OkLab 双边核与 Sobel 纹理保护。
        if dn_luma>0.0 || dn_color>0.0 {
            let center=linear_srgb_to_oklab(srgb_to_linear(col));
            let sl=0.012+0.055*dn_luma;
            let sc=0.04+0.14*dn_color;
            var norm=vec3f(0);
            var sum=vec3f(0);
            var grad=vec2f(0);
            for(var y=-2;y<=2;y++){
                for(var x=-2;x<=2;x++){
                    let offset=vec2f(f32(x),f32(y));
                    let uv=src_uv+texel*offset;
                    let neighbor=sample_src_display(clamp(uv,texel*0.5,1.0-texel*0.5));
                    let q=linear_srgb_to_oklab(srgb_to_linear(neighbor));
                    if abs(x)<=1 && abs(y)<=1 {
                        grad+=offset*(vec2f(2)-abs(offset.yx))*q.x;
                    }
                    if any(uv<vec2f(0)) || any(uv>=vec2f(1)) {continue;}
                    let delta=q-center;
                    let dl=delta.x*delta.x;
                    let space=1.0/(1.0+0.22*dot(offset,offset));
                    let lum=1.0+dl/(sl*sl);
                    let chroma=1.0+dl*95.0+dot(delta.yz,delta.yz)/(sc*sc);
                    let weights=vec3f(space/(lum*lum),vec2f(space/(chroma*chroma)));
                    sum+=q*weights;
                    norm+=weights;
                }
            }
            let structure=smoothstep(0.004,0.029,length(grad)*0.25);
            let blend=dn_luma*(1.0-(1.0-dn_luma)*structure);
            col=linear_to_srgb(oklab_to_linear_srgb(mix(center,sum/norm,vec3f(blend,dn_color,dn_color))));
        }

        // USM 边缘锐化 + Masking 边缘阈值（保护平滑天空与肤色）
        if (sharp_amt > 1e-4) {
            let hf = col - blur_fine;
            let edge_mag = length(hf);
            let mask_thr = sharp_mask * 0.14;
            let edge_mask = smoothstep(mask_thr, mask_thr + 0.055, edge_mag);
            let micro=1.0+0.35*(1.0-smoothstep(0.0,0.04,edge_mag));
            let delta=clamp(hf*sharp_amt*micro*edge_mask,vec3f(-0.04),vec3f(0.04));
            col=saturate(col+delta);
        }

        // Texture（高频微质感反差）
        if (abs(texture_amt) > 1e-4) {
            let step_t = texel * 2.5;
            let t0 = sample_src_display(clamp(src_uv + vec2<f32>(step_t.x, step_t.y), vec2<f32>(0.0), vec2<f32>(1.0)));
            let t1 = sample_src_display(clamp(src_uv + vec2<f32>(-step_t.x, step_t.y), vec2<f32>(0.0), vec2<f32>(1.0)));
            let t2 = sample_src_display(clamp(src_uv + vec2<f32>(step_t.x, -step_t.y), vec2<f32>(0.0), vec2<f32>(1.0)));
            let t3 = sample_src_display(clamp(src_uv + vec2<f32>(-step_t.x, -step_t.y), vec2<f32>(0.0), vec2<f32>(1.0)));
            let blur_tex = (t0 + t1 + t2 + t3) * 0.25;
            let mid_hf = col - blur_tex;
            let y_c = luma_rec709(col);
            let mid_w = 4.0 * y_c * (1.0 - y_c);
            col = clamp(col + mid_hf * (texture_amt * 0.82) * (0.35 + 0.65 * mid_w), vec3<f32>(0.0), vec3<f32>(1.0));
        }
    }

    if (need_wide) {
        let step_w = texel * 11.0;
        let w0 = sample_src_display(clamp(src_uv + vec2<f32>(step_w.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)));
        let w1 = sample_src_display(clamp(src_uv - vec2<f32>(step_w.x, 0.0), vec2<f32>(0.0), vec2<f32>(1.0)));
        let w2 = sample_src_display(clamp(src_uv + vec2<f32>(0.0, step_w.y), vec2<f32>(0.0), vec2<f32>(1.0)));
        let w3 = sample_src_display(clamp(src_uv - vec2<f32>(0.0, step_w.y), vec2<f32>(0.0), vec2<f32>(1.0)));
        let w4 = sample_src_display(clamp(src_uv + vec2<f32>(step_w.x, step_w.y) * 0.72, vec2<f32>(0.0), vec2<f32>(1.0)));
        let w5 = sample_src_display(clamp(src_uv + vec2<f32>(-step_w.x, step_w.y) * 0.72, vec2<f32>(0.0), vec2<f32>(1.0)));
        let w6 = sample_src_display(clamp(src_uv + vec2<f32>(step_w.x, -step_w.y) * 0.72, vec2<f32>(0.0), vec2<f32>(1.0)));
        let w7 = sample_src_display(clamp(src_uv + vec2<f32>(-step_w.x, -step_w.y) * 0.72, vec2<f32>(0.0), vec2<f32>(1.0)));
        let blur_wide = (w0 + w1 + w2 + w3 + w4 + w5 + w6 + w7) * 0.125;

        // Clarity（中灰局部对比度增强）
        if (abs(clarity) > 1e-4) {
            let local_diff = col - blur_wide;
            let y_c = luma_rec709(col);
            let mid_bell = clamp(4.0 * y_c * (1.0 - y_c), 0.15, 1.0);
            col = clamp(col + local_diff * (clarity * 0.72) * mid_bell, vec3<f32>(0.0), vec3<f32>(1.0));
        }

        // Dehaze（基于暗通道先验的大气透射率还原 / 负值柔雾）
        if (abs(dehaze) > 1e-4) {
            let dark_local = min(min(col.r, col.g), col.b);
            let dark_wide = min(min(blur_wide.r, blur_wide.g), blur_wide.b);
            let dark_ch = mix(dark_local, dark_wide, 0.55);
            let airlight = vec3<f32>(0.93, 0.95, 0.98);
            if (dehaze > 0.0) {
                let trans = clamp(1.0 - dehaze * 0.78 * dark_ch, 0.24, 1.0);
                let restored = (col - airlight * (1.0 - trans)) / trans;
                // 适度提纯色彩与微降灰雾基底
                let y_r = luma_rec709(max(restored, vec3<f32>(0.0)));
                let sat_boost = mix(vec3<f32>(y_r), restored, 1.0 + dehaze * 0.22);
                col = clamp(sat_boost, vec3<f32>(0.0), vec3<f32>(1.0));
            } else {
                let fog = abs(dehaze) * 0.55;
                col = clamp(mix(col, airlight, fog * (0.45 + 0.55 * dark_ch)), vec3<f32>(0.0), vec3<f32>(1.0));
            }
        }
    }

    return col;
}

// ── 8 层局部调整蒙版权重评估 ──

fn wrap_angle_dist(a: f32, b: f32) -> f32 {
    var d = abs(a - b);
    if (d > PI) {
        d = TWO_PI - d;
    }
    return d;
}

// geo_b.xy 未提供时使用旧画布的椭圆半轴。坐标端点在角像素中心。
fn semantic_prior(mask:MaskLayerGpu,uv:vec2f,rgb:vec3f)->f32 {
    let y=luma_rec709(rgb);
    let feather=clamp(mask.geo_a.x,0.08,1.0);
    if mask.header.x==4.0 {
        let top=1.0-smoothstep(0.32,0.72,uv.y);
        let blue=saturate((rgb.b-rgb.g*0.45-rgb.r*0.25)*2.2+y*0.75);
        let feature=max(blue,smoothstep(0.24,0.68,y)*0.92);
        return smoothstep(0.18,0.18+feather*0.6,top*(0.45+0.55*feature));
    }
    let radius=select(vec2f(0.68/1.15,0.68/1.35),mask.geo_b.xy,all(mask.geo_b.xy>vec2f(0)));
    let d=length((uv-mask.geo_a.yz)/max(radius,vec2f(0.001)));
    let radial=1.0-smoothstep(0.18/0.68,1.0,d);
    let salience=smoothstep(0.14,0.42,uv.y)*(1.0-smoothstep(0.86,0.99,y));
    return smoothstep(0.12,0.12+feather*0.55,radial*(0.42+0.58*salience));
}

fn guided_prior(mask:MaskLayerGpu,img_uv:vec2f)->f32 {
    let size=vec2i(textureDimensions(src_tex));
    let center=clamp(vec2i(img_uv*vec2f(size)),vec2i(0),size-1);
    var sum=vec4f(0);
    var count=0.0;
    var guide=0.0;
    for(var y=-1;y<=1;y++){
        for(var x=-1;x<=1;x++){
            let px=center+vec2i(x,y);
            if any(px<vec2i(0)) || any(px>=size) {continue;}
            let uv=vec2f(px)/vec2f(max(size-1,vec2i(1)));
            let src=apply_inverse_geometry((vec2f(px)+0.5)/vec2f(size));
            let rgb=sample_src_display(src);
            let l=luma_rec2020(rec709_to_rec2020(srgb_to_linear(rgb)));
            let a=semantic_prior(mask,uv,rgb);
            sum+=vec4f(l,a,l*l,l*a);
            count+=1.0;
            if x==0 && y==0 {guide=l;}
        }
    }
    let m=sum/count;
    let slope=(m.w-m.x*m.y)/(max(m.z-m.x*m.x,0.0)+0.0004);
    return saturate(m.y+slope*(guide-m.x));
}

fn eval_mask_weight(mask: MaskLayerGpu, img_uv: vec2<f32>, raw_srgb: vec3<f32>) -> f32 {
    if (mask.header.y < 0.5 || mask.header.w <= 1e-4) {
        return 0.0;
    }
    let kind = i32(round(mask.header.x));
    var w = 0.0;

    if (kind == 0) {
        // 线性渐变：p1 -> p2，p1 侧权重=1，p2 侧权重=0
        let p1 = mask.geo_a.xy;
        let p2 = mask.geo_a.zw;
        let dir = p2 - p1;
        let len2 = max(dot(dir, dir), 1e-5);
        let t = dot(img_uv - p1, dir) / len2;
        w = 1.0 - smoothstep(0.0, 1.0, t);
    } else if (kind == 1) {
        // 径向椭圆 + 旋转 + 羽化
        let center = mask.geo_a.xy;
        let radii = max(mask.geo_a.zw, vec2<f32>(0.01));
        let cos_a = mask.geo_b.x;
        let sin_a = mask.geo_b.y;
        let feather = clamp(mask.geo_b.z, 0.02, 1.0);
        let aspect = max(mask.geo_b.w, 0.1);
        var d = img_uv - center;
        d.x = d.x * aspect;
        let rot = vec2<f32>(
            d.x * cos_a + d.y * sin_a,
            -d.x * sin_a + d.y * cos_a,
        );
        let rx_scaled = max(radii.x * aspect, 0.01);
        let ry_scaled = max(radii.y, 0.01);
        let nd = length(vec2<f32>(rot.x / rx_scaled, rot.y / ry_scaled));
        let inner = max(0.0, 1.0 - feather);
        w = 1.0 - smoothstep(inner, 1.0, nd);
    } else if (kind == 2) {
        // 明度范围 (luma_range)
        let y = luma_rec709(raw_srgb);
        let lmin = mask.geo_a.x;
        let lmax = max(mask.geo_a.y, lmin + 0.01);
        let f = max(mask.geo_a.z, 0.02);
        let lo = smoothstep(lmin - f, lmin + f * 0.25, y);
        let hi = 1.0 - smoothstep(lmax - f * 0.25, lmax + f, y);
        w = clamp(lo * hi, 0.0, 1.0);
    } else if (kind == 3) {
        // 颜色范围 (color_range, OkLCh 色相 + 饱和度门限)
        let lab = linear_srgb_to_oklab(srgb_to_linear(raw_srgb));
        let chroma = length(lab.yz);
        let hue = atan2(lab.z, lab.y + 1e-6);
        let target_h = mask.geo_a.x;
        let tol = max(mask.geo_a.y, 0.08);
        let min_sat = mask.geo_a.z * 0.22;
        let f = max(mask.geo_a.w, 0.05);
        let h_dist = wrap_angle_dist(hue, target_h);
        let h_w = 1.0 - smoothstep(tol * (1.0 - f * 0.6), tol * (1.0 + f * 0.7), h_dist);
        let c_w = smoothstep(min_sat, min_sat + 0.045, chroma);
        w = clamp(h_w * c_w, 0.0, 1.0);
    } else {
        w=guided_prior(mask,img_uv);
    }

    if (mask.header.z > 0.5) {
        w = 1.0 - w;
    }
    return clamp(w * mask.header.w, 0.0, 1.0);
}

// ── 8 色 OkLCh HSL 实时运算 ──

fn wheel(w:vec4f)->vec3f {
    return vec3f(w.z*0.2,w.y*0.15*vec2f(cos(w.x),sin(w.x)));
}

fn grade(v:vec3f)->vec3f {
    let a=mat3x3f(
        vec3f(0.616755784,0.265133053,0.100102626),
        vec3f(0.360198408,0.635839343,0.203906521),
        vec3f(0.023045823,0.0990275666,0.69599086))*v;
    let lms=sign(a)*pow(abs(a),vec3f(1.0/3.0));
    let lab=vec3f(dot(lms,vec3f(0.21045426,0.7936178,-0.004072047)),
        dot(lms,vec3f(1.9779985,-2.4285922,0.4505937)),
        dot(lms,vec3f(0.025904037,0.78277177,-0.80867577)));
    let chroma=length(lab.yz);
    var angle=0.0;
    if chroma>0.0000001 {angle=atan2(lab.z,lab.y);}
    var h=degrees(angle);
    if h<28.0 {h+=360.0;}
    let centers=array<f32,9>(28,55,100,145,195,260,300,340,388);
    var k=0u;
    while k<7u && h>centers[k+1] {k++;}
    let blend=smoothstep(centers[k],centers[k+1],h);
    let change=mix(u.hsl[k].xyz,u.hsl[(k+1)%8].xyz,blend)*smoothstep(0.005,0.05,chroma);
    angle+=change.x*radians(30.0);
    let curved=vec3f(lab.x+change.z*0.2,vec2f(cos(angle),sin(angle))*chroma*(1.0+change.y));
    let x=curved.x-u.grade_sh.w*0.2;
    let w=0.05+u.grade_mid.w*0.25;
    let sh=1.0-smoothstep(0.3-w,0.3+w,x);
    let hi=smoothstep(0.7-w,0.7+w,x);
    let r=curved+wheel(u.grade_sh)*sh+wheel(u.grade_mid)*(1.0-sh-hi)+wheel(u.grade_hi)*hi+wheel(u.grade_gl);
    let l=vec3f(dot(r,vec3f(1,0.39633778,0.21580376)),
        dot(r,vec3f(1,-0.105561346,-0.06385417)),
        dot(r,vec3f(1,-0.08948418,-1.2914855)));
    return mat3x3f(
        vec3f(2.13990688,-0.884735882,-0.0485737287),
        vec3f(-1.24638963,2.16323113,-0.454503179),
        vec3f(0.106482744,-0.278495103,1.50307691))*(l*l*l);
}

fn curve_channel(x:f32,c:u32)->f32 {
    let t=saturate(x)*255.0;
    let i=min(i32(t),254);
    let a=textureLoad(curve_tex,vec2i(i,0),0)[c];
    let b=textureLoad(curve_tex,vec2i(i+1,0),0)[c];
    return mix(a,b,t-f32(i))+(x-saturate(x));
}

fn apply_tone_curve(v:vec3f)->vec3f {
    let y=luma_rec2020(v);
    let adjusted=v+(curve_channel(y,3u)-y);
    return vec3f(curve_channel(adjusted.x,0u),curve_channel(adjusted.y,1u),curve_channel(adjusted.z,2u));
}

fn tetra(v:vec3f)->vec3f {
    let p=saturate(v)*16.0;
    let a=min(vec3i(p),vec3i(15));
    let f=p-vec3f(a);
    var i=0u;
    var j=1u;
    var k=2u;
    if f[i]<f[j] {let t=i;i=j;j=t;}
    if f[j]<f[k] {let t=j;j=k;k=t;}
    if f[i]<f[j] {let t=i;i=j;j=t;}
    var b=a;
    let c0=textureLoad(lut_tex,b,0).rgb;
    b[i]++;
    let c1=textureLoad(lut_tex,b,0).rgb;
    b[j]++;
    let c2=textureLoad(lut_tex,b,0).rgb;
    let c3=textureLoad(lut_tex,a+1,0).rgb;
    return c0+f[i]*(c1-c0)+f[j]*(c2-c1)+f[k]*(c3-c2);
}

fn noise(p:vec2u,seed:u32)->f32 {
    var z=((p.x*0x9e3779b9u) ^ (p.y*0x85ebca6bu)) ^ seed;
    z=(z^(z>>16u))*0x7feb352du;
    z=(z^(z>>15u))*0x846ca68bu;
    return f32((z^(z>>16u))>>8u)*(2.0/16777216.0)-1.0;
}

fn octave(p:vec2f,seed:u32)->f32 {
    let a=vec2u(p);
    let f=smoothstep(vec2f(0),vec2f(1),fract(p));
    let row0=mix(noise(a,seed),noise(a+vec2u(1,0),seed),f.x);
    let row1=mix(noise(a+vec2u(0,1),seed),noise(a+1u,seed),f.x);
    return mix(row0,row1,f.y);
}

// 与后期管线一致，颗粒固定在成片像素上，缩放和平移不改种子。
fn apply_vignette_and_grain(v:vec3f,uv:vec2f)->vec3f {
    let size=max(round(u.loupe_b.zw*u.crop_rect.zw),vec2f(1));
    let px=clamp(uv*size-0.5,vec2f(0),size-1.0);
    var col=v;
    if u.effects_a.x!=0.0 {
        let center=(size-1.0)*0.5;
        let r=u.effects_a.z*0.01;
        let axes=max(mix(center,vec2f(min(center.x,center.y)),max(r,0.0)),vec2f(0.5));
        let d=abs(px-center)/axes;
        let dist=mix(length(d)*sqrt(0.5),max(d.x,d.y),max(-r,0.0));
        let mid=0.3+0.007*u.effects_a.y;
        let width=max(0.005*u.effects_a.w,0.0001);
        // hsl[0].w 为预留的暗角高光保护量（0…1），旧配方为零。
        let guard=select(1.0,1.0-u.hsl[0].w*smoothstep(0.38,0.95,luma_rec2020(col)),u.effects_a.x<0.0);
        col*=exp2(u.effects_a.x*0.02*guard*smoothstep(mid-width,mid+width,dist));
    }
    if u.effects_b.x>0.0 {
        let p=px/(1.0+u.effects_b.y*0.045);
        let k=0.1+0.008*u.effects_b.z;
        let n=octave(p,17u)+k*octave(p*2.0,31u)+k*k*octave(p*4.0,71u);
        let l=saturate(luma_rec2020(col));
        col+=u.effects_b.x*0.00055*n*(4.0*l*(1.0-l));
    }
    return col;
}

fn global_tone(input_rgb:vec3f)->vec3f {
    var v=input_rgb*exp2(u.tone_a.x);
    let y=max(luma_rec2020(v),0.0);
    let l=y/(y+0.18);
    let ev=u.tone_a.y*0.01*(l-0.5)*2.0+u.tone_a.z*0.01*l*l
        +u.tone_a.w*0.01*(1.0-l)*(1.0-l)+u.tone_b.x*0.01*l*l*l*l;
    v=v*exp2(ev)+u.tone_b.y*0.01*0.04*(1.0-l);
    let gray=vec3f(luma_rec2020(v));
    let sat=max(1.0+u.color_a.y*0.01,0.0)*(1.0+u.color_a.x*0.01*
        (1.0-saturate(max(v.x,max(v.y,v.z))-min(v.x,min(v.y,v.z)))));
    return gray+(v-gray)*sat;
}

fn map_and_grade(input_rgb:vec3f)->vec3f {
    var v=input_rgb;
    let mode=i32(round(u.color_a.w));
    if mode==0 {v=tonemap_agx(v);}
    if mode==1 {v=tonemap_sigmoid(v);}
    if mode==2 {v=tonemap_filmic(v);}
    if u.grade_hi.w>0.5 || u.grade_gl.w>0.5 {v=grade(v);}
    return rec2020_to_rec709(v);
}

fn apply_look(rgb2020:vec3f)->vec3f {
    var rgb709=map_and_grade(rgb2020);
    if u.color_a.z>0.0 {
        let input_rgb=saturate(rgb709);
        let mapped=srgb_to_linear(tetra(linear_to_srgb(input_rgb)));
        rgb709+=(mapped-input_rgb)*saturate(u.color_a.z);
    }
    return rgb709;
}

fn encode_output(rgb709:vec3f)->vec3f {
    let out_srgb=linear_to_srgb(rgb709);
    if u.color_a.y<=-100.0 {return vec3f(luma_rec709(out_srgb));}
    return out_srgb;
}

// ── 完整单像素显影管线 ──

struct DevelopResult {
    rgb: vec3<f32>,
    mask_overlay: f32,
};

fn develop_pixel_full(
    raw_srgb: vec3<f32>,
    src_uv: vec2<f32>,
    img_uv: vec2<f32>,
    crop_uv: vec2<f32>,
) -> DevelopResult {
    // u.hsl[1].w 为 input_mode：0 = sRGB 显示代理纹理；1 = 真 Scene-Linear Rec.2020 RGBA16F 底图（跳过 sRGB 解码与二次映射）
    let is_linear_rec2020 = u.hsl[1].w > 0.5;
    let mask_eval_srgb = select(
        raw_srgb,
        linear_to_srgb(saturate(rec2020_to_rec709(max(raw_srgb, vec3<f32>(0.0))))),
        is_linear_rec2020,
    );

    // 0. 预先聚合局部蒙版权重（提取 clarity 增幅 & 红膜叠加罩层）
    let mask_count = u32(clamp(round(u.homog_r0.w), 0.0, 8.0));
    let selected_mask_idx = i32(round(u.geom_flags.w));
    var mask_weights = array<f32, 8>(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    var local_clarity = 0.0;
    var overlay_w = 0.0;

    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        if (i >= mask_count) {
            break;
        }
        let w = eval_mask_weight(local_buf.masks[i], img_uv, mask_eval_srgb);
        mask_weights[i] = w;
        if (w > 1e-4) {
            local_clarity = local_clarity + local_buf.masks[i].adj_b.w * w;
            if (selected_mask_idx < 0 || i32(i) == selected_mask_idx) {
                overlay_w = max(overlay_w, w);
            }
        }
    }

    // 1 & 2. 实时空间细节、降噪、锐化、去朦胧 + Scene-referred Linear Rec.2020 入口
    var rgb2020: vec3<f32>;
    if (is_linear_rec2020) {
        let lin_base = max(raw_srgb, vec3<f32>(0.0));
        let need_spatial = abs(u.detail_a.x + local_clarity * 100.0) > 0.01
            || abs(u.detail_a.y) > 0.01
            || abs(u.detail_a.z) > 0.01
            || u.detail_a.w > 0.01
            || u.detail_b.z > 0.01
            || u.detail_b.w > 0.01;
        if (need_spatial) {
            let detailed_preview = apply_spatial_detail_and_denoise(mask_eval_srgb, src_uv, local_clarity);
            let base_lin_preview = max(rec709_to_rec2020(srgb_to_linear(mask_eval_srgb)), vec3<f32>(1e-4));
            let det_lin_preview = max(rec709_to_rec2020(srgb_to_linear(detailed_preview)), vec3<f32>(0.0));
            let ratio = clamp(det_lin_preview / base_lin_preview, vec3<f32>(0.25), vec3<f32>(4.0));
            rgb2020 = lin_base * ratio;
        } else {
            rgb2020 = lin_base;
        }
    } else {
        let detailed_srgb = apply_spatial_detail_and_denoise(raw_srgb, src_uv, local_clarity);
        rgb2020 = rec709_to_rec2020(srgb_to_linear(detailed_srgb));
    }

    // 3. 全局相对色温 / 色调偏移（能量守恒白平衡增益）
    let temp = clamp(u.tone_b.z, -1.0, 1.0);
    let tint = clamp(u.tone_b.w, -1.0, 1.0);
    let wb_gain = vec3<f32>(
        exp2(temp * 0.45 + tint * 0.18),
        exp2(-tint * 0.26),
        exp2(-temp * 0.48 + tint * 0.18),
    );
    let wb_norm = dot(wb_gain, vec3<f32>(0.2627002, 0.67799807, 0.059301715));
    rgb2020 = rgb2020 * (wb_gain / max(wb_norm, 0.1));

    // 4. 叠加 8 层局部蒙版调色（曝光 / 对比 / 高光 / 阴影 / 色温 / 色调）
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        if (i >= mask_count) {
            break;
        }
        let w = mask_weights[i];
        if (w <= 1e-4) {
            continue;
        }
        let m = local_buf.masks[i];
        let warm=m.adj_b.x*0.5;
        let shift=m.adj_b.y*0.3;
        var q=rgb2020*exp2(vec3f(warm+shift,-shift,-warm+shift)+m.adj_a.x);
        let l=pow(max(luma_rec2020(q),0.0),1.0/3.0);
        let high=smoothstep(0.52,0.82,l);
        let low=1.0-smoothstep(0.25,0.6,l);
        let black=1.0-smoothstep(0.12,0.4,l);
        let white=smoothstep(0.75,1.0,l);
        let ev=m.adj_a.y*clamp(l-pow(0.18,1.0/3.0),-0.6,0.6)*2.0
            +m.adj_a.z*high*(1.0-0.6*white)+m.adj_a.w*low*(1.0-0.6*black);
        q*=exp2(ev*0.01);
        if m.adj_b.z!=0.0 {
            let lab=linear_srgb_to_oklab(rec2020_to_rec709(q));
            q=rec709_to_rec2020(oklab_to_linear_srgb(vec3f(lab.x,lab.yz*(1.0+m.adj_b.z))));
        }
        rgb2020=mix(rgb2020,q,w);
    }

    rgb2020=global_tone(apply_vignette_and_grain(rgb2020,crop_uv));
    if u.homog_r2.w>0.5 {rgb2020=apply_tone_curve(rgb2020);}
    let out_srgb=encode_output(apply_look(rgb2020));

    var res: DevelopResult;
    res.rgb = clamp(out_srgb, vec3<f32>(0.0), vec3<f32>(1.0));
    res.mask_overlay = overlay_w;
    return res;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let canvas_size = vec2<f32>(max(u.loupe_b.x, 1.0), max(u.loupe_b.y, 1.0));
    let img_size = vec2<f32>(max(u.loupe_b.z, 1.0), max(u.loupe_b.w, 1.0));
    let frag_px = in.uv * canvas_size;

    let loupe_active = u.loupe_a.x > 0.5;
    let loupe_center_px = vec2<f32>(u.loupe_a.y, u.loupe_a.z) * canvas_size;
    let loupe_radius = max(u.loupe_a.w, 40.0);
    let dist_loupe = length(frag_px - loupe_center_px);

    var disp_uv = map_canvas_uv_to_displayed_uv(in.uv);
    var in_loupe = false;

    if (loupe_active && dist_loupe <= loupe_radius + 2.0) {
        if (dist_loupe > loupe_radius - 1.5) {
            return vec4<f32>(0.886, 0.706, 0.471, 0.96);
        }
        let anchor_disp_uv = map_canvas_uv_to_displayed_uv(vec2<f32>(u.loupe_a.y, u.loupe_a.z));
        let delta_px = frag_px - loupe_center_px;
        let eff_w = select(img_size.x * max(u.crop_rect.z, 0.02), img_size.x, u.geom_flags.x > 0.5);
        let eff_h = select(img_size.y * max(u.crop_rect.w, 0.02), img_size.y, u.geom_flags.x > 0.5);
        disp_uv = anchor_disp_uv + vec2<f32>(delta_px.x / max(eff_w, 1.0), delta_px.y / max(eff_h, 1.0));
        in_loupe = true;
    }

    if (disp_uv.x < 0.0 || disp_uv.x > 1.0 || disp_uv.y < 0.0 || disp_uv.y > 1.0) {
        if (in_loupe) {
            return vec4<f32>(0.094, 0.094, 0.102, 1.0);
        }
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let crop_mode = u.geom_flags.x > 0.5;
    let crop_origin = u.crop_rect.xy;
    let crop_size = max(u.crop_rect.zw, vec2<f32>(0.02));

    // 将显示 UV 映射为完整图像空间 UV 与裁切框内归一化 UV
    var img_uv = disp_uv;
    var crop_uv = disp_uv;
    if (!crop_mode) {
        img_uv = crop_origin + disp_uv * crop_size;
        crop_uv = disp_uv;
    } else {
        img_uv = disp_uv;
        crop_uv = (disp_uv - crop_origin) / crop_size;
    }

    // 逆投影几何变换（拉直 + 透视 + 翻转）
    let src_uv = apply_inverse_geometry(img_uv);
    if (src_uv.x < 0.0 || src_uv.x > 1.0 || src_uv.y < 0.0 || src_uv.y > 1.0) {
        // 旋转/透视出界区域渲染深中性暗灰
        return vec4<f32>(0.06, 0.06, 0.07, 1.0);
    }

    // 原图对比或卷帘左侧
    let curtain_x = u.view_b.w;
    let is_curtain_left = (curtain_x >= 0.0) && (in.uv.x < curtain_x) && !in_loupe;
    if (u.view_b.y > 0.5 || is_curtain_left) {
        let pure_raw = textureSampleLevel(src_tex, linear_sampler, src_uv, 0.0).rgb;
        if (u.hsl[1].w > 0.5) {
            let disp = linear_to_srgb(saturate(rec2020_to_rec709(tonemap_agx(max(pure_raw, vec3<f32>(0.0))))));
            return vec4<f32>(disp, 1.0);
        }
        return vec4<f32>(pure_raw, 1.0);
    }

    if (curtain_x >= 0.0 && !in_loupe && abs(in.uv.x - curtain_x) * canvas_size.x < 1.0) {
        return vec4<f32>(0.886, 0.706, 0.471, 0.95);
    }

    // 实时污点消除采样
    let raw_srgb = sample_with_spots(src_uv, img_uv);
    let dev = develop_pixel_full(raw_srgb, src_uv, img_uv, crop_uv);
    var final_rgb = dev.rgb;

    // 裁切模式：裁切框外区域柔和压暗 65%，突出构图边界
    if (crop_mode) {
        let outside_crop = img_uv.x < crop_origin.x
            || img_uv.x > (crop_origin.x + crop_size.x)
            || img_uv.y < crop_origin.y
            || img_uv.y > (crop_origin.y + crop_size.y);
        if (outside_crop) {
            final_rgb = final_rgb * 0.34;
        }
    }

    // O 键暗房经典玫瑰红蒙版叠加预览
    if (u.effects_b.w > 0.5 && dev.mask_overlay > 1e-4) {
        final_rgb = mix(final_rgb, vec3<f32>(0.92, 0.16, 0.22), clamp(dev.mask_overlay * 0.55, 0.0, 0.75));
    }

    // 可选高光 / 暗部溢出警示叠层 (J 键)
    if (u.view_b.z > 0.5) {
        let max_c = max(final_rgb.r, max(final_rgb.g, final_rgb.b));
        let min_c = min(final_rgb.r, min(final_rgb.g, final_rgb.b));
        if (max_c >= 0.996) {
            final_rgb = mix(final_rgb, vec3<f32>(0.878, 0.353, 0.310), 0.75);
        } else if (min_c <= 0.004) {
            final_rgb = mix(final_rgb, vec3<f32>(0.290, 0.561, 0.906), 0.75);
        }
    }

    return vec4<f32>(final_rgb, 1.0);
}
