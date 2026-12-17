//! `AlbaEditRecipe`：`.alba.json` 侧车里的一版编辑。人工、预设、AI 都写同一种配方。
//!
//! 数值约定（与 Lightroom/ACR 滑块同口径，方便 XMP 预设直接映射）：
//! - `*_ev` 为曝光档；`temperature_k` 为开尔文；
//! - 其余影调/色彩滑块为 −100…100，0 为不动；
//! - 位置、半径为相对图像宽高的 0…1 坐标，原点在左上；
//! - `strength` 为 0…1。
//!
//! 兼容：每个结构缺字段取默认值，未知字段收进 `extra` 原样写回；
//! 不认识的滤镜形状整段保留在 [`FilterShape::Other`]。

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Value;

use crate::{AssetId, ColorDomain, Extra, RecipeId};

/// 本版本写出的配方格式版本。读到更高版本的文件照常打开，版本号原样写回。
pub const CURRENT_SCHEMA_VERSION: u32 = 1;

/// 一版完整编辑。`parent_recipe_id` 串起分支树：任何一版都能再分出新支。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AlbaEditRecipe {
    pub schema_version: u32,
    pub recipe_id: RecipeId,
    pub asset_id: AssetId,
    /// 从哪一版分出来；`None` 是这张照片的根版本
    pub parent_recipe_id: Option<RecipeId>,
    /// 用户给这一版起的名字（可重名）
    pub label: String,
    pub global: GlobalWhiteboxParams,
    /// 参数化局部滤镜（DeepLPF：渐变 / 径向 / 多项式）
    pub filters: Vec<DeepLpfFilter>,
    /// 语义蒙版局部编辑（天空、主体、皮肤……）
    pub regions: Vec<SemanticRegionEdit>,
    /// 外观层 3D LUT，按顺序叠加
    pub luts: Vec<AdaptiveLutLayer>,
    /// 降噪与遮罩锐化细节参数（默认中性时不写出，保持旧版快照与侧车完全兼容）
    #[serde(default, skip_serializing_if = "DetailParams::is_default")]
    pub detail: DetailParams,
    /// 裁切后暗角与银盐颗粒效果
    #[serde(default, skip_serializing_if = "EffectsParams::is_default")]
    pub effects: EffectsParams,
    /// 透视梯形、自动内接与镜像几何扩展
    #[serde(default, skip_serializing_if = "PerspectiveParams::is_default")]
    pub perspective: PerspectiveParams,
    /// 非破坏污点消除 / 仿制笔印列表
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spots: Vec<SpotEdit>,
    pub provenance: EditProvenance,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for AlbaEditRecipe {
    fn default() -> Self {
        Self {
            schema_version: CURRENT_SCHEMA_VERSION,
            recipe_id: RecipeId::default(),
            asset_id: AssetId::default(),
            parent_recipe_id: None,
            label: String::new(),
            global: GlobalWhiteboxParams::default(),
            filters: Vec::new(),
            regions: Vec::new(),
            luts: Vec::new(),
            detail: DetailParams::default(),
            effects: EffectsParams::default(),
            perspective: PerspectiveParams::default(),
            spots: Vec::new(),
            provenance: EditProvenance::default(),
            extra: Extra::new(),
        }
    }
}

impl AlbaEditRecipe {
    /// 一张照片的根版本（中性显影）。
    pub fn new(asset_id: AssetId, recipe_id: RecipeId) -> Self {
        Self {
            recipe_id,
            asset_id,
            ..Self::default()
        }
    }

    /// 从这一版分出新支：内容照抄，父版本指向自己，来源清空待新作者填写。
    pub fn branch(&self, recipe_id: RecipeId) -> Self {
        Self {
            recipe_id,
            parent_recipe_id: Some(self.recipe_id.clone()),
            provenance: EditProvenance::default(),
            ..self.clone()
        }
    }

    pub fn from_json(text: &str) -> serde_json::Result<Self> {
        serde_json::from_str(text)
    }

    /// 侧车写盘用的格式（缩进两格，键顺序固定）。
    pub fn to_json(&self) -> serde_json::Result<String> {
        serde_json::to_string_pretty(self)
    }
}

open_enum! {
    /// 末端色调映射。
    #[derive(Default)]
    pub enum ToneMapper(Other) {
        #[default]
        Agx = "agx",
        Sigmoid = "sigmoid",
        Filmic = "filmic",
        /// 不做色调映射（直接裁切）
        Neutral = "neutral",
    }
}

/// 全局白盒参数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GlobalWhiteboxParams {
    /// 色温（K）；`None` = 用拍摄时白平衡
    pub temperature_k: Option<f32>,
    /// 色调（绿 − / 品 +），−150…150；`None` = 拍摄时
    pub tint: Option<f32>,
    pub exposure_ev: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub whites: f32,
    pub blacks: f32,
    pub texture: f32,
    pub clarity: f32,
    pub dehaze: f32,
    pub vibrance: f32,
    pub saturation: f32,
    /// 高光重建（inpaint-opposed）是否开启
    pub highlight_reconstruction: bool,
    /// 镜头与 DNG 几何校正（WarpRectilinear 等）是否开启
    pub lens_correction: bool,
    pub tone_curve: ToneCurve,
    /// OkLCh 8 个色相扇区：红、橙、黄、绿、青、蓝、紫、品
    pub hsl: [HslBand; 8],
    pub color_grading: ColorGrading,
    pub tone_mapper: ToneMapper,
    pub crop: Crop,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for GlobalWhiteboxParams {
    fn default() -> Self {
        Self {
            temperature_k: None,
            tint: None,
            exposure_ev: 0.0,
            contrast: 0.0,
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            texture: 0.0,
            clarity: 0.0,
            dehaze: 0.0,
            vibrance: 0.0,
            saturation: 0.0,
            highlight_reconstruction: true,
            lens_correction: true,
            tone_curve: ToneCurve::default(),
            hsl: Default::default(),
            color_grading: ColorGrading::default(),
            tone_mapper: ToneMapper::default(),
            crop: Crop::default(),
            extra: Extra::new(),
        }
    }
}

/// 曲线控制点（输入, 输出），0…1；空表示直线。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToneCurve {
    pub luma: Vec<[f32; 2]>,
    pub red: Vec<[f32; 2]>,
    pub green: Vec<[f32; 2]>,
    pub blue: Vec<[f32; 2]>,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 一个 OkLCh 色相扇区的调整。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HslBand {
    /// 色相偏移（度）
    pub hue_shift_deg: f32,
    pub chroma: f32,
    pub lightness: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 三向色彩分级。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ColorGrading {
    pub shadows: GradeWheel,
    pub midtones: GradeWheel,
    pub highlights: GradeWheel,
    pub global: GradeWheel,
    /// 阴影/高光分界偏移，−100…100
    pub balance: f32,
    /// 三区过渡宽度，0…100
    pub blending: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for ColorGrading {
    fn default() -> Self {
        Self {
            shadows: GradeWheel::default(),
            midtones: GradeWheel::default(),
            highlights: GradeWheel::default(),
            global: GradeWheel::default(),
            balance: 0.0,
            blending: 50.0,
            extra: Extra::new(),
        }
    }
}

/// 色轮：色相（度）+ 色度 0…100 + 明度 −100…100。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GradeWheel {
    pub hue_deg: f32,
    pub chroma: f32,
    pub luminance: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 裁切与旋转（相对坐标）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Crop {
    pub left: f32,
    pub top: f32,
    pub right: f32,
    pub bottom: f32,
    /// 旋转角（度，逆时针为正）
    pub angle_deg: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for Crop {
    fn default() -> Self {
        Self {
            left: 0.0,
            top: 0.0,
            right: 1.0,
            bottom: 1.0,
            angle_deg: 0.0,
            extra: Extra::new(),
        }
    }
}

/// 局部调整量（叠加在全局之上的增量，口径同全局滑块）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalAdjust {
    pub exposure_ev: f32,
    pub contrast: f32,
    pub highlights: f32,
    pub shadows: f32,
    pub temperature: f32,
    pub tint: f32,
    pub saturation: f32,
    pub clarity: f32,
    pub dehaze: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

/// 一个参数化局部滤镜。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DeepLpfFilter {
    pub id: String,
    pub enabled: bool,
    pub shape: FilterShape,
    pub strength: f32,
    pub adjust: LocalAdjust,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for DeepLpfFilter {
    fn default() -> Self {
        Self {
            id: String::new(),
            enabled: true,
            shape: FilterShape::Graduated(GraduatedShape::default()),
            strength: 1.0,
            adjust: LocalAdjust::default(),
            extra: Extra::new(),
        }
    }
}

/// 滤镜形状。JSON 里用 `kind` 区分；不认识的 `kind` 整段原样保留在 `Other`。
#[derive(Debug, Clone, PartialEq)]
pub enum FilterShape {
    Graduated(GraduatedShape),
    Radial(RadialShape),
    Polynomial(PolynomialShape),
    Other(Value),
}

/// 渐变：`start` 处效果满，`end` 处降为 0。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraduatedShape {
    pub start: [f32; 2],
    pub end: [f32; 2],
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for GraduatedShape {
    fn default() -> Self {
        Self {
            start: [0.5, 0.0],
            end: [0.5, 0.5],
            extra: Extra::new(),
        }
    }
}

/// 径向（椭圆）：`radius` 为相对宽高的半轴。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RadialShape {
    pub center: [f32; 2],
    pub radius: [f32; 2],
    pub angle_deg: f32,
    /// 羽化 0…1
    pub feather: f32,
    /// 作用在椭圆外
    pub invert: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for RadialShape {
    fn default() -> Self {
        Self {
            center: [0.5, 0.5],
            radius: [0.25, 0.25],
            angle_deg: 0.0,
            feather: 0.5,
            invert: false,
            extra: Extra::new(),
        }
    }
}

/// 多项式滤镜（DeepLPF 三次形式）：系数作用于 (x, y, 亮度) 的单项式。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PolynomialShape {
    pub degree: u8,
    pub coeffs: Vec<f32>,
    #[serde(flatten)]
    pub extra: Extra,
}

#[derive(Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum KnownShapeRef<'a> {
    Graduated(&'a GraduatedShape),
    Radial(&'a RadialShape),
    Polynomial(&'a PolynomialShape),
}

#[derive(Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum KnownShape {
    Graduated(GraduatedShape),
    Radial(RadialShape),
    Polynomial(PolynomialShape),
}

impl Serialize for FilterShape {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Graduated(s) => KnownShapeRef::Graduated(s).serialize(serializer),
            Self::Radial(s) => KnownShapeRef::Radial(s).serialize(serializer),
            Self::Polynomial(s) => KnownShapeRef::Polynomial(s).serialize(serializer),
            Self::Other(value) => value.serialize(serializer),
        }
    }
}

impl<'de> Deserialize<'de> for FilterShape {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        Ok(match KnownShape::deserialize(&value) {
            Ok(KnownShape::Graduated(s)) => Self::Graduated(s),
            Ok(KnownShape::Radial(s)) => Self::Radial(s),
            Ok(KnownShape::Polynomial(s)) => Self::Polynomial(s),
            Err(_) => Self::Other(value),
        })
    }
}

/// 语义蒙版局部编辑。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SemanticRegionEdit {
    pub id: String,
    pub enabled: bool,
    pub selector: MaskSelector,
    pub strength: f32,
    pub adjust: LocalAdjust,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for SemanticRegionEdit {
    fn default() -> Self {
        Self {
            id: String::new(),
            enabled: true,
            selector: MaskSelector::default(),
            strength: 1.0,
            adjust: LocalAdjust::default(),
            extra: Extra::new(),
        }
    }
}

/// 蒙版选择器：配方只存“选什么”，像素蒙版换图后自动重算。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaskSelector {
    /// 语义标签，例如 `sky`、`subject`、`person.skin`
    pub label: String,
    /// 分割模型名，例如 `segformer-b0`、`birefnet-lite`
    pub model: String,
    /// 概率阈值 0…1
    pub threshold: f32,
    /// 引导滤波保边半径（像素，按全分辨率计）
    pub refine_radius_px: f32,
    pub invert: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for MaskSelector {
    fn default() -> Self {
        Self {
            label: String::new(),
            model: String::new(),
            threshold: 0.5,
            refine_radius_px: 8.0,
            invert: false,
            extra: Extra::new(),
        }
    }
}

open_enum! {
    /// LUT 层的来源。
    #[derive(Default)]
    pub enum LutKind(Other) {
        /// 外部 .cube 文件
        #[default]
        CubeFile = "cube_file",
        /// PrefLUT 偏好画像生成的残差 LUT
        PrefLut = "pref_lut",
        /// FedPAIE 蒸馏的 CLUT
        FedpaieClut = "fedpaie_clut",
        /// 参考图 Match Look 烘焙的残差 LUT
        MatchLook = "match_look",
    }
}

/// 外观层 3D LUT（Identity-Residual：`strength` 0 = 不变，1 = LUT 全量）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AdaptiveLutLayer {
    pub id: String,
    pub enabled: bool,
    pub kind: LutKind,
    /// LUT 来源：文件路径或 `sha256:<hex>` 资产引用
    pub source: String,
    /// LUT 期望的输入色彩域（.cube 注释识别所得）
    pub input_domain: ColorDomain,
    /// 每边格点数（17 / 33 / 65）
    pub size: u32,
    pub strength: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for AdaptiveLutLayer {
    fn default() -> Self {
        Self {
            id: String::new(),
            enabled: true,
            kind: LutKind::default(),
            source: String::new(),
            input_domain: ColorDomain::Srgb,
            size: 33,
            strength: 1.0,
            extra: Extra::new(),
        }
    }
}

open_enum! {
    /// 这一版是谁做的。
    #[derive(Default)]
    pub enum EditAuthor(Other) {
        #[default]
        Human = "human",
        Preset = "preset",
        /// 快系统：本地模型直接出图
        AiSystem1 = "ai_system1",
        /// 慢系统：Agent / VLM 推理后出图
        AiSystem2 = "ai_system2",
        MatchLook = "match_look",
        /// 从外部 XMP 等导入
        Import = "import",
    }
}

/// 细节参数：OkLab 亮度/色度降噪与 Sobel 遮罩锐化。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DetailParams {
    /// 明度降噪 0…100
    pub luminance_denoise: f32,
    /// 色度降噪 0…100
    pub color_denoise: f32,
    /// 锐化强度 0…150
    pub sharpen_amount: f32,
    /// 锐化高斯半径 0.5…3.0 px
    pub sharpen_radius: f32,
    /// 细小明度差通过量 0…100
    pub sharpen_detail: f32,
    /// Sobel 结构门限遮罩（保护天空等平坦区）0…100
    pub sharpen_masking: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for DetailParams {
    fn default() -> Self {
        Self {
            luminance_denoise: 0.0,
            color_denoise: 0.0,
            sharpen_amount: 0.0,
            sharpen_radius: 1.0,
            sharpen_detail: 25.0,
            sharpen_masking: 0.0,
            extra: Extra::new(),
        }
    }
}

impl DetailParams {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// 光学效果：裁切后高光保护暗角与银盐胶片颗粒。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EffectsParams {
    /// 暗角强度 −100…100（负值压暗）
    pub vignette_amount: f32,
    /// 暗角中点 0…100
    pub vignette_midpoint: f32,
    /// 暗角圆度 −100…100
    pub vignette_roundness: f32,
    /// 暗角羽化 0…100
    pub vignette_feather: f32,
    /// 暗角高光保护 0…100
    pub vignette_highlights: f32,
    /// 胶片颗粒强度 0…100
    pub grain_amount: f32,
    /// 颗粒大小 0…100
    pub grain_size: f32,
    /// 颗粒粗糙度 0…100
    pub grain_roughness: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for EffectsParams {
    fn default() -> Self {
        Self {
            vignette_amount: 0.0,
            vignette_midpoint: 50.0,
            vignette_roundness: 0.0,
            vignette_feather: 50.0,
            vignette_highlights: 0.0,
            grain_amount: 0.0,
            grain_size: 25.0,
            grain_roughness: 50.0,
            extra: Extra::new(),
        }
    }
}

impl EffectsParams {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// 透视校正与镜像扩展（与 `global.crop` 合并为单次 Catmull–Rom 齐次逆采样）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PerspectiveParams {
    /// 垂直梯形校正 −100…100
    pub vertical: f32,
    /// 水平梯形校正 −100…100
    pub horizontal: f32,
    /// 旋转/透视后自动内接裁去黑角
    pub auto_inscribe: bool,
    /// 等比缩放倍率（默认 1.0）
    pub scale: f32,
    /// 宽高比微调（默认 1.0）
    pub aspect: f32,
    pub flip_h: bool,
    pub flip_v: bool,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for PerspectiveParams {
    fn default() -> Self {
        Self {
            vertical: 0.0,
            horizontal: 0.0,
            auto_inscribe: false,
            scale: 1.0,
            aspect: 1.0,
            flip_h: false,
            flip_v: false,
            extra: Extra::new(),
        }
    }
}

impl PerspectiveParams {
    pub fn is_default(&self) -> bool {
        *self == Self::default()
    }
}

/// 单笔非破坏污点修复 / 仿制笔印（坐标与半径按图像宽/短边归一化，代理与全分辨率一致）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SpotEdit {
    pub id: String,
    /// `"heal"`（梯度域无缝融合）或 `"clone"`（羽化仿制）
    pub mode: String,
    pub target_xy: [f32; 2],
    /// 省略时自动搜索最佳相似源区
    pub source_xy: Option<[f32; 2]>,
    /// 相对图像短边的半径比例（0.002…0.25）
    pub radius_norm: f32,
    pub feather: f32,
    pub opacity: f32,
    #[serde(flatten)]
    pub extra: Extra,
}

impl Default for SpotEdit {
    fn default() -> Self {
        Self {
            id: String::new(),
            mode: "heal".into(),
            target_xy: [0.5, 0.5],
            source_xy: None,
            radius_norm: 0.015,
            feather: 0.35,
            opacity: 1.0,
            extra: Extra::new(),
        }
    }
}

/// 来源记录：谁、用什么、参考了什么。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EditProvenance {
    pub author: EditAuthor,
    /// 写出这一版的软件，例如 `alba 0.1.0`
    pub tool: String,
    /// AI 模型名（人工编辑为 `None`）
    pub model: Option<String>,
    /// 套用的预设或参考图（路径或 `sha256:<hex>`）
    pub preset_ref: Option<String>,
    pub note: String,
    /// 创建时间，Unix 毫秒（UTC）
    pub created_at_ms: i64,
    #[serde(flatten)]
    pub extra: Extra,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn branch_points_to_parent_and_keeps_content() {
        let mut root = AlbaEditRecipe::new(AssetId::new("a"), RecipeId::new("r1"));
        root.global.exposure_ev = 0.7;
        root.provenance.author = EditAuthor::AiSystem1;

        let child = root.branch(RecipeId::new("r2"));
        assert_eq!(child.parent_recipe_id, Some(RecipeId::new("r1")));
        assert_eq!(child.asset_id, root.asset_id);
        assert_eq!(child.global, root.global);
        assert_eq!(child.provenance.author, EditAuthor::Human);

        let grandchild = child.branch(RecipeId::new("r3"));
        assert_eq!(grandchild.parent_recipe_id, Some(RecipeId::new("r2")));
    }

    #[test]
    fn known_shape_does_not_leak_kind_into_extra() {
        let shape: FilterShape =
            serde_json::from_str(r#"{"kind":"radial","center":[0.3,0.4],"feather":0.2}"#).unwrap();
        let FilterShape::Radial(radial) = &shape else {
            panic!("应识别为径向：{shape:?}");
        };
        assert!(radial.extra.is_empty());
        assert_eq!(radial.center, [0.3, 0.4]);
        assert_eq!(radial.radius, [0.25, 0.25]);
    }

    #[test]
    fn unknown_shape_is_kept_verbatim() {
        let text = r#"{"kind":"luminosity_range","range":[0.2,0.8],"smooth":3}"#;
        let shape: FilterShape = serde_json::from_str(text).unwrap();
        assert!(matches!(shape, FilterShape::Other(_)));
        let back: Value = serde_json::to_value(&shape).unwrap();
        assert_eq!(back, serde_json::from_str::<Value>(text).unwrap());
    }
}
