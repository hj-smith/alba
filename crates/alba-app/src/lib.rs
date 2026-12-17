//! Alba（晨曦）L4 统一应用协调中枢。
//!
//! UI（`alba-desktop`）、无头命令行（`alba-cli`）、外部工具服务（`alba-mcp`）、
//! 多端同步服务（`alba-sync`）以及云端大模型编排（`alba-llm`）全部通过这里的统一引擎、
//! 命令注册表与事件总线驱动底层显影、选片、品味与导出管线。

pub mod ai_tools;
pub mod calibrate;
pub mod codex_gen;
pub mod commands;
pub mod dcp;
pub mod engine;
pub mod feedback;
pub mod hypercompose_ops;
pub mod masterlab_ops;
pub mod postproc_bridge;
pub mod pro_ops;
pub mod settings;
pub mod sync_bridge;
pub mod updater;
pub mod workflow;

pub use ai_tools::{
    AiDarkroomReport, AiExecutedStep, DarkroomToolExecutor, run_ai_batch_folder,
    run_ai_darkroom_edit, run_ai_darkroom_edit_with_recipe as run_ai_darkroom_session,
    run_ai_darkroom_edit_with_recipe,
};
pub use alba_ai_ops::{AiProgram, TasteBias};
pub use alba_export::write_bytes_noclobber;
pub use alba_masterlab::{
    CuratedStory, LayerTone, ReversedGradeReport, WatchEvent, WatchEventKind, WatchHandle,
    WatchStats,
};
pub use alba_merge::StackMode;
pub use calibrate::{CalibrationSample, ImageOklabSummary, SliderCalibrationTable};
pub use codex_gen::{
    CodexPhotoGenReport, CodexPhotoGenRequest, ExecutorModelChoice, generate_codex_photo,
    generate_codex_photo_with_provider, list_local_executor_models,
};
pub use commands::{AppCommand, AppEvent, CommandResponse, LogRingBuffer};
pub use dcp::{DcpProfile, discover_dcp_for_camera, parse_dcp_bytes, parse_dcp_file};
pub use engine::{
    DevelopOptions, DevelopedPhoto, FolderScanSummary, LinearProxyF16, ScannedRawItem,
    SidecarWriteGuard, SidecarWriteStatus, TaskClass, branch_from_head, calibrate_raw_sliders,
    canonical_asset_id, canonical_asset_id_cached, clear_engine_caches,
    develop_raw_to_edited_linear, develop_raw_to_linear, develop_raw_to_linear_proxy_f16,
    develop_raw_to_photo, encode_crop_lossless_webp, encode_jpeg_preview, export_developed_photo,
    export_raw_file, is_raw_file, match_look_raw_with_reference, new_recipe_id,
    next_process_write_guard, read_sidecar_file, read_sidecar_head_recipe, scan_and_cull_folder,
    sidecar_branch_revision, write_sidecar_atomic, write_sidecar_branch_atomic,
    write_sidecar_rating_flag, write_sidecar_rating_flag_checked, write_sidecar_recipe_checked,
    write_sidecar_recipe_guarded,
};
pub use feedback::{FeedbackBundle, FeedbackInput, build_feedback_bundle};
pub use hypercompose_ops::{
    BestMomentRichConfig, DoubleExposureRichConfig, FreeformLayerRequest, GridRichConfig,
    MaterialTransferRichConfig, ParallaxRichConfig, ParallaxSequenceOutput, StoryRichConfig,
    SuperFusionRichConfig, TemporalRichConfig, compose_best_moment, compose_best_moment_rich,
    compose_depth_parallax, compose_depth_parallax_rich, compose_double_exposure,
    compose_double_exposure_rich, compose_focus_stack, compose_freeform_layers,
    compose_freeform_rich, compose_generative_super_fusion, compose_material_transfer,
    compose_material_transfer_rich, compose_multi_ref_style, compose_retarget, compose_simple_grid,
    compose_simple_grid_rich, compose_story_collage, compose_story_collage_rich,
    compose_super_fusion_rich, compose_super_res, compose_temporal_blend, compose_temporal_rich,
};
pub use masterlab_ops::{
    OpticalLabConfig, OpticalLabParams, OpticalPreviewOutput, SeriesContinuityReport,
    SeriesFrameCorrectionItem, SoftProofOutput, SoftProofPreviewOutput, SoftProofSpace,
    apply_optical_lab_linear, apply_optical_lab_with_depth, compute_soft_proof_with_layers,
    crossbreed_recipes, curate_story_files, export_ultra_hdr_raw, harmonize_series_files,
    reverse_grade_from_bytes, reverse_grade_from_path, reversed_report_to_compact_json,
    run_optical_lab_file, six_look_variants, soft_proof_file, start_watch_folder_darkroom,
    validate_watch_export_format,
};
pub use postproc_bridge::recipe_to_postproc;
pub use pro_ops::{
    AiProgramRunOutput, ComputationalMergeOutput, HeteroBatchSummary, HeteroItemSummary,
    apply_ai_program_to_file, count_ai_program_stages, export_raw_pro, merge_raws_hdr,
    reserve_non_clobber_path, run_hetero_batch_raws, stack_raws_denoise, stitch_raws_panorama,
};
pub use settings::{AlbaSettings, BackdropTheme, UiDensity};
pub use sync_bridge::{AlbaStudioCommandExecutor, LlmStyleAnalyzer, parse_style_card};
pub use updater::{ReleaseManifest, UpdateCheckResult, compare_semver};
pub use workflow::{AlbaWorkflow, WorkflowRunOutput, run_workflow_on_file};

#[cfg(test)]
mod integration_tests;
