// Alba（晨曦）共享零拷贝显影着色器 (Shared Frontend WebGPU + Rust wgpu/naga WGSL)
// 许可证：MIT OR Apache-2.0
// 设计约束：所有滑块交互仅更新 112 字节 Uniform 缓冲，严禁跨 IPC 传输像素。
// 管线顺序：线性化 -> Rec.2020 工作空间 -> 曝光 2^EV -> 相对白平衡 -> 影调(高光/阴影/白/黑/对比)
//          -> 解析式 AgX / Sigmoid / Filmic / Neutral 色调映射 -> OkLCh 自然饱和度 -> 3D LUT 强度混合 -> 输出 sRGB

struct DevelopUniforms {
    // x: exposure_ev (-5..5), y: contrast (-100..100), z: highlights (-100..100), w: shadows (-100..100)
    tone_a: vec4<f32>,
    // x: whites (-100..100), y: blacks (-100..100), z: temp_offset (-1..1), w: tint_offset (-1..1)
    tone_b: vec4<f32>,
    // x: vibrance (-100..100), y: saturation (-100..100), z: lut_strength (0..1), w: tone_mapper (0=AgX,1=Sigmoid,2=Filmic,3=Neutral)
    color_a: vec4<f32>,
    // x: zoom, y: pan_x (uv), z: pan_y (uv), w: image_aspect
    view_a: vec4<f32>,
    // x: canvas_aspect, y: show_original (0/1), z: show_clipping (0/1), w: split_curtain_x (<0 off, 0..1 active)
    view_b: vec4<f32>,
    // x: loupe_active (0/1), y: loupe_uv_x, z: loupe_uv_y, w: loupe_radius_px
    loupe_a: vec4<f32>,
    // x: canvas_w, y: canvas_h, z: img_w, w: img_h
    loupe_b: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: DevelopUniforms;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;
@group(0) @binding(3) var lut_tex: texture_3d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    // 无顶点缓冲全屏三角形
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

fn srgb_to_linear_ch(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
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
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(rgb.r),
        linear_to_srgb_ch(rgb.g),
        linear_to_srgb_ch(rgb.b),
    );
}

fn signed_cbrt(x: f32) -> f32 {
    return sign(x) * pow(abs(x), 1.0 / 3.0);
}

// Rec.709 Linear <-> Rec.2020 Linear (D65)
fn rec709_to_rec2020(c: vec3<f32>) -> vec3<f32> {
    let r = 0.6274039 * c.r + 0.3292830 * c.g + 0.0433131 * c.b;
    let g = 0.0690973 * c.r + 0.9195404 * c.g + 0.0113623 * c.b;
    let b = 0.0163914 * c.r + 0.0880133 * c.g + 0.8955953 * c.b;
    return vec3<f32>(r, g, b);
}

fn rec2020_to_rec709(c: vec3<f32>) -> vec3<f32> {
    let r = 1.6604910 * c.r - 0.5876411 * c.g - 0.0728499 * c.b;
    let g = -0.1245505 * c.r + 1.1328999 * c.g - 0.0083494 * c.b;
    let b = -0.0181508 * c.r - 0.1005789 * c.g + 1.1187297 * c.b;
    return vec3<f32>(r, g, b);
}

fn luma_rec2020(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2627, 0.6780, 0.0593));
}

// 解析式 Troy Sobotka AgX（6 阶多项式对比曲线 + Inset/Outset 矩阵）
fn agx_default_contrast_approx(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2
        - 40.14 * x4 * x
        + 31.96 * x4
        - 6.868 * x2 * x
        + 0.4298 * x2
        + 0.1191 * x
        - 0.00232;
}

fn tonemap_agx(val_in: vec3<f32>) -> vec3<f32> {
    let val = max(val_in, vec3<f32>(0.0));
    // AgX Inset Matrix (Rec.709 linear)
    let inset = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
    );
    let outset = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
    );
    var v = inset * val;
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    v = clamp(log2(max(v, vec3<f32>(1e-6))), vec3<f32>(min_ev), vec3<f32>(max_ev));
    v = (v - min_ev) / (max_ev - min_ev);
    v = agx_default_contrast_approx(v);
    v = outset * v;
    // AgX 输出已接近显示编码，转回线性供后续 OkLCh 统一处理
    let clipped = clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
    return pow(clipped, vec3<f32>(2.2));
}

fn tonemap_sigmoid(val_in: vec3<f32>) -> vec3<f32> {
    let c = max(val_in, vec3<f32>(0.0));
    let k = 1.6;
    let p = pow(c, vec3<f32>(k));
    return p / (p + vec3<f32>(0.24));
}

fn tonemap_filmic(val_in: vec3<f32>) -> vec3<f32> {
    let x = max(val_in, vec3<f32>(0.0));
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Björn Ottosson Linear sRGB <-> OkLab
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

fn develop_pixel(src_srgb: vec3<f32>) -> vec3<f32> {
    // 1. 线性化并转至 Scene-referred Linear Rec.2020
    var rgb2020 = rec709_to_rec2020(srgb_to_linear(src_srgb));

    // 2. 物理曝光 2^EV
    let exposure_ev = u.tone_a.x;
    rgb2020 = rgb2020 * exp2(exposure_ev);

    // 3. 相对色温 / 色调偏移（能量守恒白平衡增益）
    let temp = clamp(u.tone_b.z, -1.0, 1.0);
    let tint = clamp(u.tone_b.w, -1.0, 1.0);
    let wb_gain = vec3<f32>(
        exp2(temp * 0.45 + tint * 0.18),
        exp2(-tint * 0.26),
        exp2(-temp * 0.48 + tint * 0.18),
    );
    let wb_norm = dot(wb_gain, vec3<f32>(0.2627, 0.6780, 0.0593));
    rgb2020 = rgb2020 * (wb_gain / max(wb_norm, 0.1));

    // 4. 场景线性高光 / 阴影 / 白 / 黑（保色相亮度比值缩放）
    let luma = max(luma_rec2020(rgb2020), 1e-5);
    let highlights = u.tone_a.z * 0.01;
    let shadows = u.tone_a.w * 0.01;
    let whites = u.tone_b.x * 0.01;
    let blacks = u.tone_b.y * 0.01;

    let hi_w = smoothstep(0.28, 1.4, luma);
    let sh_w = 1.0 - smoothstep(0.02, 0.32, luma);
    let wh_w = smoothstep(0.55, 2.2, luma);
    let bl_w = 1.0 - smoothstep(0.0, 0.14, luma);

    let tone_ev = highlights * 1.15 * hi_w
        + shadows * 1.35 * sh_w
        + whites * 0.75 * wh_w
        + blacks * 0.85 * bl_w;
    rgb2020 = rgb2020 * exp2(tone_ev);

    // 5. 围绕 18% 中性灰的平滑场景对比度
    let contrast = u.tone_a.y * 0.01;
    if (abs(contrast) > 1e-4) {
        let pivot = 0.18;
        let power = exp2(contrast * 0.65);
        let y_now = max(luma_rec2020(rgb2020), 1e-5);
        let y_new = pivot * pow(y_now / pivot, power);
        rgb2020 = rgb2020 * (y_new / y_now);
    }

    // 6. 转回 Linear Rec.709 并执行末端色调映射（默认解析式 AgX）
    var rgb709 = max(rec2020_to_rec709(rgb2020), vec3<f32>(0.0));
    let tm_mode = i32(round(u.color_a.w));
    if (tm_mode == 0) {
        rgb709 = tonemap_agx(rgb709);
    } else if (tm_mode == 1) {
        rgb709 = tonemap_sigmoid(rgb709);
    } else if (tm_mode == 2) {
        rgb709 = tonemap_filmic(rgb709);
    } else {
        rgb709 = clamp(rgb709, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 7. OkLCh 感知自然饱和度（Vibrance）与全局饱和度（Saturation）
    let vibrance = u.color_a.x * 0.01;
    let saturation = u.color_a.y * 0.01;
    if (abs(vibrance) > 1e-4 || abs(saturation) > 1e-4) {
        let lab = linear_srgb_to_oklab(rgb709);
        let chroma = length(lab.yz);
        let vib_mask = 1.0 - smoothstep(0.04, 0.28, chroma);
        let chroma_scale = max(0.0, (1.0 + saturation * 0.85) * (1.0 + vibrance * 0.72 * vib_mask));
        let lab_adj = vec3<f32>(lab.x, lab.y * chroma_scale, lab.z * chroma_scale);
        rgb709 = clamp(oklab_to_linear_srgb(lab_adj), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    // 8. 编码至显示 sRGB 并做 Identity-Residual 3D LUT 强度混合
    var out_srgb = linear_to_srgb(rgb709);
    let lut_strength = clamp(u.color_a.z, 0.0, 1.0);
    if (lut_strength > 1e-4) {
        let lut_size = 17.0;
        let lut_coord = out_srgb * ((lut_size - 1.0) / lut_size) + vec3<f32>(0.5 / lut_size);
        let lut_rgb = textureSampleLevel(lut_tex, linear_sampler, lut_coord, 0.0).rgb;
        out_srgb = mix(out_srgb, lut_rgb, lut_strength);
    }
    return clamp(out_srgb, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn map_canvas_uv_to_image_uv(canvas_uv: vec2<f32>) -> vec2<f32> {
    let zoom = max(u.view_a.x, 0.05);
    let pan = vec2<f32>(u.view_a.y, u.view_a.z);
    let img_aspect = max(u.view_a.w, 0.01);
    let canvas_aspect = max(u.view_b.x, 0.01);

    var p = canvas_uv - vec2<f32>(0.5, 0.5);
    if (canvas_aspect > img_aspect) {
        p.x = p.x * (canvas_aspect / img_aspect);
    } else {
        p.y = p.y * (img_aspect / canvas_aspect);
    }
    // 留出 6% 光学呼吸边（zoom == 1.0 时默认完整嵌合）
    p = p / (zoom * 0.94);
    return p + vec2<f32>(0.5, 0.5) - pan;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let canvas_size = vec2<f32>(max(u.loupe_b.x, 1.0), max(u.loupe_b.y, 1.0));
    let img_size = vec2<f32>(max(u.loupe_b.z, 1.0), max(u.loupe_b.w, 1.0));
    let frag_px = in.uv * canvas_size;

    // 检测 Z 键 100% 局部光学放大镜
    let loupe_active = u.loupe_a.x > 0.5;
    let loupe_center_px = vec2<f32>(u.loupe_a.y, u.loupe_a.z) * canvas_size;
    let loupe_radius = max(u.loupe_a.w, 40.0);
    let dist_loupe = length(frag_px - loupe_center_px);

    var sample_uv = map_canvas_uv_to_image_uv(in.uv);
    var in_loupe = false;

    if (loupe_active && dist_loupe <= loupe_radius + 2.0) {
        // 放大镜边框（克制晨曦柔金 #E2B478）
        if (dist_loupe > loupe_radius - 1.5) {
            return vec4<f32>(0.886, 0.706, 0.471, 0.96);
        }
        let anchor_img_uv = map_canvas_uv_to_image_uv(vec2<f32>(u.loupe_a.y, u.loupe_a.z));
        // 严格 1:1 像素步进
        let delta_px = frag_px - loupe_center_px;
        sample_uv = anchor_img_uv + (delta_px / img_size);
        in_loupe = true;
    }

    // 图像边界之外返回透明，使底衬 ISO 3664 昼夜中性灰透出
    if (sample_uv.x < 0.0 || sample_uv.x > 1.0 || sample_uv.y < 0.0 || sample_uv.y > 1.0) {
        if (in_loupe) {
            return vec4<f32>(0.094, 0.094, 0.102, 1.0);
        }
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let raw_srgb = textureSampleLevel(src_tex, linear_sampler, sample_uv, 0.0).rgb;

    // 按住 `\` 瞬切原图对比，或双镜卷帘左侧显示原图
    let curtain_x = u.view_b.w;
    let is_curtain_left = (curtain_x >= 0.0) && (in.uv.x < curtain_x) && !in_loupe;
    if (u.view_b.y > 0.5 || is_curtain_left) {
        return vec4<f32>(raw_srgb, 1.0);
    }

    // 卷帘分割发丝线
    if (curtain_x >= 0.0 && !in_loupe && abs(in.uv.x - curtain_x) * canvas_size.x < 1.0) {
        return vec4<f32>(0.886, 0.706, 0.471, 0.95);
    }

    var final_rgb = develop_pixel(raw_srgb);

    // 可选高光 / 暗部溢出警示叠层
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
