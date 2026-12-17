//! 表结构。只增不改：新版本只加表、加列（带默认值），老库打开时自动补齐。

use alba_model::Result;
use rusqlite::Connection;

use crate::util::store_err;

/// 当前表结构版本（`PRAGMA user_version`）。
pub const SCHEMA_VERSION: i32 = 1;

const V1: &str = r#"
CREATE TABLE IF NOT EXISTS assets (
    asset_id        TEXT PRIMARY KEY,
    file_name       TEXT NOT NULL DEFAULT '',
    byte_len        INTEGER,
    width_px        INTEGER,
    height_px       INTEGER,
    captured_at_ms  INTEGER,
    camera          TEXT NOT NULL DEFAULT '',
    lens            TEXT NOT NULL DEFAULT '',
    rating          INTEGER NOT NULL DEFAULT 0,
    flag            INTEGER NOT NULL DEFAULT 0,
    color_label     TEXT NOT NULL DEFAULT '',
    head_recipe_id  TEXT,
    created_at_ms   INTEGER NOT NULL,
    updated_at_ms   INTEGER NOT NULL,
    deleted_at_ms   INTEGER,
    extra_json      TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS locations (
    location_id     INTEGER PRIMARY KEY,
    asset_id        TEXT NOT NULL REFERENCES assets(asset_id),
    path            TEXT NOT NULL UNIQUE,
    seen_at_ms      INTEGER NOT NULL,
    missing_since_ms INTEGER
);
CREATE INDEX IF NOT EXISTS locations_asset ON locations(asset_id);

CREATE TABLE IF NOT EXISTS recipes (
    recipe_id        TEXT PRIMARY KEY,
    asset_id         TEXT NOT NULL REFERENCES assets(asset_id),
    parent_recipe_id TEXT,
    label            TEXT NOT NULL DEFAULT '',
    author           TEXT NOT NULL DEFAULT '',
    recipe_json      TEXT NOT NULL,
    created_at_ms    INTEGER NOT NULL,
    updated_at_ms    INTEGER NOT NULL,
    deleted_at_ms    INTEGER
);
CREATE INDEX IF NOT EXISTS recipes_asset ON recipes(asset_id, created_at_ms);
CREATE INDEX IF NOT EXISTS recipes_parent ON recipes(parent_recipe_id);

CREATE TABLE IF NOT EXISTS albums (
    album_id        TEXT PRIMARY KEY,
    name            TEXT NOT NULL DEFAULT '',
    description     TEXT NOT NULL DEFAULT '',
    sort_order      INTEGER NOT NULL DEFAULT 0,
    created_at_ms   INTEGER NOT NULL,
    updated_at_ms   INTEGER NOT NULL,
    deleted_at_ms   INTEGER,
    extra_json      TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS album_items (
    album_id        TEXT NOT NULL REFERENCES albums(album_id),
    asset_id        TEXT NOT NULL REFERENCES assets(asset_id),
    position        INTEGER NOT NULL DEFAULT 0,
    added_at_ms     INTEGER NOT NULL,
    PRIMARY KEY (album_id, asset_id)
);

CREATE TABLE IF NOT EXISTS presets (
    preset_id       TEXT PRIMARY KEY,
    kind            TEXT NOT NULL DEFAULT 'user',
    name            TEXT NOT NULL DEFAULT '',
    source_name     TEXT NOT NULL DEFAULT '',
    bundle          TEXT NOT NULL DEFAULT '',
    format          TEXT NOT NULL DEFAULT '',
    path            TEXT NOT NULL DEFAULT '',
    file_name       TEXT NOT NULL DEFAULT '',
    byte_len        INTEGER,
    sha256          TEXT NOT NULL DEFAULT '',
    semantic_sha256 TEXT NOT NULL DEFAULT '',
    tags_json       TEXT NOT NULL DEFAULT '[]',
    scenes_json     TEXT NOT NULL DEFAULT '[]',
    template_json   TEXT,
    source_json     TEXT,
    lut_size        INTEGER,
    preview_path    TEXT NOT NULL DEFAULT '',
    duplicate_of    TEXT,
    source_library  TEXT NOT NULL DEFAULT '',
    favorite        INTEGER NOT NULL DEFAULT 0,
    note            TEXT NOT NULL DEFAULT '',
    created_at_ms   INTEGER NOT NULL,
    updated_at_ms   INTEGER NOT NULL,
    deleted_at_ms   INTEGER,
    extra_json      TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS presets_kind ON presets(kind);
CREATE INDEX IF NOT EXISTS presets_sha ON presets(sha256);

CREATE TABLE IF NOT EXISTS preset_pairs (
    pair_id         INTEGER PRIMARY KEY,
    name            TEXT NOT NULL DEFAULT '',
    preset_ids_json TEXT NOT NULL DEFAULT '[]',
    source_library  TEXT NOT NULL DEFAULT '',
    created_at_ms   INTEGER NOT NULL,
    deleted_at_ms   INTEGER,
    extra_json      TEXT NOT NULL DEFAULT '{}',
    UNIQUE (source_library, name, preset_ids_json)
);

CREATE TABLE IF NOT EXISTS inspirations (
    sha256          TEXT PRIMARY KEY,
    title           TEXT NOT NULL DEFAULT '',
    source          TEXT NOT NULL DEFAULT '',
    thumb_path      TEXT NOT NULL DEFAULT '',
    thumb_sha256    TEXT NOT NULL DEFAULT '',
    embedding       BLOB,
    embedding_model TEXT NOT NULL DEFAULT '',
    embedding_dim   INTEGER NOT NULL DEFAULT 0,
    style_card_json TEXT NOT NULL DEFAULT 'null',
    tags_json       TEXT NOT NULL DEFAULT '[]',
    note            TEXT NOT NULL DEFAULT '',
    created_at_ms   INTEGER NOT NULL,
    updated_at_ms   INTEGER NOT NULL,
    deleted_at_ms   INTEGER,
    extra_json      TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS comparisons (
    comparison_id   TEXT PRIMARY KEY,
    scene           TEXT NOT NULL DEFAULT '',
    asset_id        TEXT,
    chosen_recipe_id TEXT NOT NULL DEFAULT '',
    rejected_recipe_ids_json TEXT NOT NULL DEFAULT '[]',
    chosen_recipe_json TEXT NOT NULL DEFAULT 'null',
    rejected_recipes_json TEXT NOT NULL DEFAULT '[]',
    note            TEXT NOT NULL DEFAULT '',
    created_at_ms   INTEGER NOT NULL,
    deleted_at_ms   INTEGER,
    extra_json      TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS comparisons_scene ON comparisons(scene, created_at_ms);

CREATE TABLE IF NOT EXISTS delta_thetas (
    delta_id        TEXT PRIMARY KEY,
    scene           TEXT NOT NULL DEFAULT '',
    asset_id        TEXT,
    ai_recipe_id    TEXT NOT NULL DEFAULT '',
    user_recipe_id  TEXT NOT NULL DEFAULT '',
    ai_params_json  TEXT NOT NULL,
    user_params_json TEXT NOT NULL,
    delta_json      TEXT NOT NULL,
    created_at_ms   INTEGER NOT NULL,
    deleted_at_ms   INTEGER,
    extra_json      TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS delta_thetas_scene ON delta_thetas(scene, created_at_ms);

CREATE TABLE IF NOT EXISTS jobs (
    job_id          TEXT PRIMARY KEY,
    kind            TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'queued',
    spec_json       TEXT NOT NULL DEFAULT 'null',
    progress_done   INTEGER NOT NULL DEFAULT 0,
    progress_total  INTEGER,
    checkpoint_json TEXT NOT NULL DEFAULT 'null',
    result_json     TEXT NOT NULL DEFAULT 'null',
    error           TEXT NOT NULL DEFAULT '',
    created_at_ms   INTEGER NOT NULL,
    updated_at_ms   INTEGER NOT NULL,
    started_at_ms   INTEGER,
    finished_at_ms  INTEGER,
    deleted_at_ms   INTEGER
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, created_at_ms);
"#;

pub(crate) fn migrate(conn: &Connection) -> Result<()> {
    let version: i32 = conn
        .query_row("PRAGMA user_version", [], |r| r.get(0))
        .map_err(store_err)?;
    // 所有建表语句都是 IF NOT EXISTS，重复执行无副作用；以后的版本在这里追加 ALTER TABLE ADD COLUMN。
    conn.execute_batch(V1).map_err(store_err)?;
    if version < SCHEMA_VERSION {
        conn.pragma_update(None, "user_version", SCHEMA_VERSION)
            .map_err(store_err)?;
    }
    Ok(())
}
