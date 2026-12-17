import * as SQLite from 'expo-sqlite';

let dbPromise: Promise<SQLite.SQLiteDatabase> | null = null;

const SCHEMA_SQL = `
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS meta (
  key TEXT PRIMARY KEY NOT NULL,
  value TEXT NOT NULL
);

-- 离线发件箱：身份 = (server_id, content_sha)，meta_version 每次改元数据 +1，
-- synced_meta_version 是电脑端已确认的版本；server_id = '' 表示还没绑定电脑。
CREATE TABLE IF NOT EXISTS outbox_entries (
  id TEXT PRIMARY KEY NOT NULL,
  server_id TEXT NOT NULL DEFAULT '',
  content_sha TEXT NOT NULL,
  meta_version INTEGER NOT NULL DEFAULT 1,
  synced_meta_version INTEGER NOT NULL DEFAULT 0,
  local_uri TEXT NOT NULL,
  filename TEXT NOT NULL,
  mime_type TEXT NOT NULL,
  scene_bucket TEXT NOT NULL,
  polarity TEXT NOT NULL,
  note TEXT NOT NULL DEFAULT '',
  tags_json TEXT NOT NULL DEFAULT '[]',
  auto_analyze_with_llm INTEGER NOT NULL DEFAULT 1,
  source_app TEXT,
  status TEXT NOT NULL DEFAULT 'pending',
  attempts INTEGER NOT NULL DEFAULT 0,
  last_error TEXT,
  remote_id TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  UNIQUE (server_id, content_sha)
);
CREATE INDEX IF NOT EXISTS idx_outbox_entries_server ON outbox_entries(server_id, status, created_at);

CREATE TABLE IF NOT EXISTS local_inspirations (
  id TEXT PRIMARY KEY NOT NULL,
  sha256 TEXT NOT NULL,
  image_uri TEXT NOT NULL,
  thumbnail_url TEXT,
  scene_bucket TEXT NOT NULL,
  polarity TEXT NOT NULL,
  note TEXT NOT NULL DEFAULT '',
  tags_json TEXT NOT NULL DEFAULT '[]',
  oklab_swatches_json TEXT NOT NULL DEFAULT '[]',
  auto_analyze_with_llm INTEGER NOT NULL DEFAULT 1,
  style_card_json TEXT,
  source_app TEXT,
  sync_status TEXT NOT NULL DEFAULT 'queued',
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL,
  deleted_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_inspirations_updated ON local_inspirations(updated_at DESC);

CREATE TABLE IF NOT EXISTS pending_votes (
  id TEXT PRIMARY KEY NOT NULL,
  duel_id TEXT NOT NULL,
  scene_bucket TEXT NOT NULL,
  chosen_option_id TEXT NOT NULL,
  rejected_option_ids_json TEXT NOT NULL,
  created_at TEXT NOT NULL,
  synced INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_votes_synced ON pending_votes(synced, created_at);
`;

async function initDatabase(): Promise<SQLite.SQLiteDatabase> {
  const db = await SQLite.openDatabaseAsync('alba_mobile_v1.db');
  await db.execAsync(SCHEMA_SQL);
  await migrateOutboxV1(db);

  const row = await db.getFirstAsync<{ value: string }>('SELECT value FROM meta WHERE key = ?', ['client_id']);
  if (!row) {
    const id = `alba_mob_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    await db.runAsync('INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)', ['client_id', id]);
  }
  return db;
}

/** 旧版发件箱（按 SHA 全局唯一）整表搬进新表：未绑定电脑，已传的记为版本 1 已确认。 */
async function migrateOutboxV1(db: SQLite.SQLiteDatabase): Promise<void> {
  const old = await db.getFirstAsync<{ name: string }>(
    "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'outbox_items'",
  );
  if (!old) return;
  await db.withTransactionAsync(async () => {
    await db.execAsync(`
      INSERT OR IGNORE INTO outbox_entries (
        id, server_id, content_sha, meta_version, synced_meta_version, local_uri, filename, mime_type,
        scene_bucket, polarity, note, tags_json, auto_analyze_with_llm, source_app, status, attempts,
        last_error, remote_id, created_at, updated_at
      )
      SELECT id, '', sha256, 1, CASE WHEN status = 'synced' THEN 1 ELSE 0 END, local_uri, filename, mime_type,
        scene_bucket, polarity, note, tags_json, auto_analyze_with_llm, source_app,
        CASE WHEN status = 'uploading' THEN 'pending' ELSE status END, attempts,
        last_error, remote_id, created_at, updated_at
      FROM outbox_items;
      DROP TABLE outbox_items;
    `);
  });
}

export function getDb(): Promise<SQLite.SQLiteDatabase> {
  if (!dbPromise) dbPromise = initDatabase();
  return dbPromise;
}
