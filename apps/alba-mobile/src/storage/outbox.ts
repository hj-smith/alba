import { Directory, File, Paths } from 'expo-file-system';
import type {
  InspirationItem,
  OutboxEntry,
  PendingTasteVote,
  Polarity,
  SceneBucketId,
  StyleGeneCard,
} from '../types';
import {
  OutboxQueue,
  type EnqueueResult,
  type FlushSummary,
  type OutboxStorageAdapter,
} from '../engine/outboxQueue';
import { base64ToUint8Array, sha256Bytes } from '../engine/sha256';
import {
  ingestInspiration,
  submitTasteVote,
  type AlbaTarget,
} from '../engine/syncProtocol';
import { normalizeServerUrl } from '../engine/url';
import { getDb } from './db';

type OutboxRow = {
  id: string;
  server_id: string;
  content_sha: string;
  meta_version: number;
  synced_meta_version: number;
  local_uri: string;
  filename: string;
  mime_type: string;
  scene_bucket: string;
  polarity: string;
  note: string;
  tags_json: string;
  auto_analyze_with_llm: number;
  source_app: string | null;
  status: string;
  attempts: number;
  last_error: string | null;
  remote_id: string | null;
  created_at: string;
  updated_at: string;
};

type LocalInspirationRow = {
  id: string;
  sha256: string;
  image_uri: string;
  thumbnail_url: string | null;
  scene_bucket: string;
  polarity: string;
  note: string;
  tags_json: string;
  oklab_swatches_json: string;
  auto_analyze_with_llm: number;
  style_card_json: string | null;
  source_app: string | null;
  sync_status: string;
  created_at: string;
  updated_at: string;
  deleted_at: string | null;
};

type PendingVoteRow = {
  id: string;
  duel_id: string;
  scene_bucket: string;
  chosen_option_id: string;
  rejected_option_ids_json: string;
  created_at: string;
  synced: number;
};

function parseStringArray(json: string): string[] {
  try {
    const parsed = JSON.parse(json);
    return Array.isArray(parsed) ? parsed.map(String) : [];
  } catch {
    return [];
  }
}

function rowToOutboxEntry(row: OutboxRow): OutboxEntry {
  return {
    id: row.id,
    serverId: row.server_id,
    sha256: row.content_sha,
    metaVersion: row.meta_version,
    syncedMetaVersion: row.synced_meta_version,
    localUri: row.local_uri,
    filename: row.filename,
    mimeType: row.mime_type,
    sceneBucket: row.scene_bucket,
    polarity: row.polarity as Polarity,
    note: row.note,
    tags: parseStringArray(row.tags_json),
    autoAnalyzeWithLlm: row.auto_analyze_with_llm === 1,
    sourceApp: row.source_app ?? undefined,
    status: row.status as OutboxEntry['status'],
    attempts: row.attempts,
    lastError: row.last_error ?? undefined,
    remoteId: row.remote_id ?? undefined,
    createdAt: row.created_at,
    updatedAt: row.updated_at,
  };
}

function rowToInspiration(row: LocalInspirationRow): InspirationItem {
  let styleCard: StyleGeneCard | null = null;
  if (row.style_card_json) {
    try {
      styleCard = JSON.parse(row.style_card_json) as StyleGeneCard;
    } catch {
      styleCard = null;
    }
  }
  return {
    id: row.id,
    sha256: row.sha256,
    imageUri: row.image_uri,
    thumbnailUrl: row.thumbnail_url ?? undefined,
    sceneBucket: row.scene_bucket,
    polarity: row.polarity as Polarity,
    note: row.note,
    tags: parseStringArray(row.tags_json),
    oklabSwatches: parseStringArray(row.oklab_swatches_json),
    autoAnalyzeWithLlm: row.auto_analyze_with_llm === 1,
    styleCard,
    sourceApp: row.source_app ?? undefined,
    syncStatus: row.sync_status as InspirationItem['syncStatus'],
    createdAt: row.created_at,
    updatedAt: row.updated_at,
    deletedAt: row.deleted_at,
  };
}

class SqliteOutboxAdapter implements OutboxStorageAdapter {
  async findByIdentity(serverId: string, sha256: string): Promise<OutboxEntry | null> {
    const db = await getDb();
    const row = await db.getFirstAsync<OutboxRow>(
      'SELECT * FROM outbox_entries WHERE server_id = ? AND content_sha = ? LIMIT 1',
      [serverId, sha256],
    );
    return row ? rowToOutboxEntry(row) : null;
  }

  async get(id: string): Promise<OutboxEntry | null> {
    const db = await getDb();
    const row = await db.getFirstAsync<OutboxRow>('SELECT * FROM outbox_entries WHERE id = ?', [id]);
    return row ? rowToOutboxEntry(row) : null;
  }

  async listAll(): Promise<OutboxEntry[]> {
    const db = await getDb();
    const rows = await db.getAllAsync<OutboxRow>('SELECT * FROM outbox_entries ORDER BY created_at DESC');
    return rows.map(rowToOutboxEntry);
  }

  async insert(entry: OutboxEntry): Promise<void> {
    const db = await getDb();
    await db.runAsync(
      `INSERT INTO outbox_entries (
        id, server_id, content_sha, meta_version, synced_meta_version, local_uri, filename, mime_type,
        scene_bucket, polarity, note, tags_json, auto_analyze_with_llm, source_app, status, attempts,
        last_error, remote_id, created_at, updated_at
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
      [
        entry.id,
        entry.serverId,
        entry.sha256,
        entry.metaVersion,
        entry.syncedMetaVersion,
        entry.localUri,
        entry.filename,
        entry.mimeType,
        entry.sceneBucket,
        entry.polarity,
        entry.note,
        JSON.stringify(entry.tags),
        entry.autoAnalyzeWithLlm ? 1 : 0,
        entry.sourceApp ?? null,
        entry.status,
        entry.attempts,
        entry.lastError ?? null,
        entry.remoteId ?? null,
        entry.createdAt,
        entry.updatedAt,
      ],
    );
  }

  async update(entry: OutboxEntry): Promise<void> {
    const db = await getDb();
    await db.runAsync(
      `UPDATE outbox_entries
       SET server_id = ?, meta_version = ?, synced_meta_version = ?, local_uri = ?, scene_bucket = ?,
           polarity = ?, note = ?, tags_json = ?, auto_analyze_with_llm = ?, status = ?, attempts = ?,
           last_error = ?, remote_id = ?, updated_at = ?
       WHERE id = ?`,
      [
        entry.serverId,
        entry.metaVersion,
        entry.syncedMetaVersion,
        entry.localUri,
        entry.sceneBucket,
        entry.polarity,
        entry.note,
        JSON.stringify(entry.tags),
        entry.autoAnalyzeWithLlm ? 1 : 0,
        entry.status,
        entry.attempts,
        entry.lastError ?? null,
        entry.remoteId ?? null,
        entry.updatedAt,
        entry.id,
      ],
    );
  }

  async remove(id: string): Promise<void> {
    const db = await getDb();
    await db.runAsync('DELETE FROM outbox_entries WHERE id = ?', [id]);
  }
}

const sqliteAdapter = new SqliteOutboxAdapter();
const outboxQueue = new OutboxQueue(sqliteAdapter);

/**
 * Copies a shared/picked image into the app's durable sandbox folder and computes content SHA-256
 * so offline captures survive OS temp cache eviction and deduplicate cleanly on desktop ingest.
 */
async function persistImageAndHash(sourceUri: string, filename: string): Promise<{ localUri: string; sha256: string }> {
  const safeName = filename.replace(/[^a-zA-Z0-9._-]/g, '_');
  let localUri = sourceUri;
  let base64 = '';

  // 立刻把图片字节复制进 App 沙盒：分享来的临时 URI 之后被系统清掉也不影响续传；
  // 摘要只按真实字节算（读不到就直接报错，不拿 URI 凑一个假摘要）
  if (sourceUri.startsWith('data:')) {
    base64 = sourceUri.split(',')[1] ?? '';
  } else {
    const outboxDir = new Directory(Paths.document, 'alba-outbox');
    if (!outboxDir.exists) {
      outboxDir.create({ intermediates: true, idempotent: true });
    }
    const targetFile = new File(outboxDir, `${Date.now()}_${safeName}`);
    const sourceFile = new File(sourceUri);
    if (sourceFile.uri !== targetFile.uri) {
      sourceFile.copy(targetFile);
      localUri = targetFile.uri;
    }
    base64 = await new File(localUri).base64();
  }
  if (!base64) {
    throw new Error(`手机上找不到这张图片：${filename}，请重新选图`);
  }
  return { localUri, sha256: sha256Bytes(base64ToUint8Array(base64)) };
}

export async function enqueueOfflineInspiration(input: {
  sourceUri: string;
  filename: string;
  mimeType: string;
  sceneBucket: SceneBucketId;
  polarity: Polarity;
  note: string;
  tags: string[];
  autoAnalyzeWithLlm: boolean;
  sourceApp?: string;
  /** 指定目标电脑；不填则首次续传时归给当时连接的电脑。 */
  serverUrl?: string;
}): Promise<EnqueueResult> {
  const { localUri, sha256 } = await persistImageAndHash(input.sourceUri, input.filename);
  const res = await outboxQueue.enqueue({
    sha256,
    localUri,
    filename: input.filename,
    mimeType: input.mimeType,
    sceneBucket: input.sceneBucket,
    polarity: input.polarity,
    note: input.note,
    tags: input.tags,
    autoAnalyzeWithLlm: input.autoAnalyzeWithLlm,
    sourceApp: input.sourceApp,
    serverId: input.serverUrl ? normalizeServerUrl(input.serverUrl) : '',
  });

  // Clean up duplicate sandbox copy when deduplicating against an existing SHA-256 entry
  if (res.deduplicated && localUri !== res.entry.localUri && localUri.includes('alba-outbox')) {
    try {
      const dupFile = new File(localUri);
      if (dupFile.exists) dupFile.delete();
    } catch {
      // Best-effort cleanup of duplicate temp copy
    }
  }

  await upsertLocalInspiration({
    id: res.entry.remoteId ?? res.entry.id,
    sha256: res.entry.sha256,
    imageUri: res.entry.localUri,
    sceneBucket: res.entry.sceneBucket,
    polarity: res.entry.polarity,
    note: res.entry.note,
    tags: res.entry.tags,
    oklabSwatches: [],
    autoAnalyzeWithLlm: res.entry.autoAnalyzeWithLlm,
    sourceApp: res.entry.sourceApp,
    syncStatus: res.entry.status === 'synced' ? 'synced' : 'queued',
    createdAt: res.entry.createdAt,
    updatedAt: res.entry.updatedAt,
    deletedAt: null,
  });

  return res;
}

export async function listOutboxEntries(): Promise<OutboxEntry[]> {
  return sqliteAdapter.listAll();
}

export async function getPendingOutboxCount(): Promise<number> {
  const list = await sqliteAdapter.listAll();
  return list.filter((item) => item.metaVersion > item.syncedMetaVersion).length;
}

export async function clearSyncedOutboxEntries(): Promise<void> {
  const db = await getDb();
  await db.runAsync(
    "DELETE FROM outbox_entries WHERE status = 'synced' AND synced_meta_version >= meta_version",
  );
}

export async function removeOutboxEntry(id: string): Promise<void> {
  await sqliteAdapter.remove(id);
}

export async function flushOutboxToDesktop(target: AlbaTarget): Promise<FlushSummary> {
  const summary = await outboxQueue.flushPending(normalizeServerUrl(target.serverUrl), async (entry) => {
    let imageBase64 = '';
    if (entry.localUri.startsWith('data:')) {
      imageBase64 = entry.localUri.split(',')[1] ?? '';
    } else {
      imageBase64 = await new File(entry.localUri).base64();
    }
    const response = await ingestInspiration(target, {
      sha256: entry.sha256,
      filename: entry.filename,
      mimeType: entry.mimeType,
      imageBase64,
      sceneBucket: entry.sceneBucket,
      polarity: entry.polarity,
      note: entry.note,
      tags: entry.tags,
      autoAnalyzeWithLlm: entry.autoAnalyzeWithLlm,
      sourceApp: entry.sourceApp,
      capturedAt: entry.createdAt,
    });
    await upsertLocalInspiration({
      ...response.inspiration,
      imageUri: response.inspiration.imageUri || entry.localUri,
      syncStatus: 'synced',
    });
    return {
      remoteId: response.inspiration.id,
      deduplicated: response.deduplicated,
      analysisDeferred: response.inspiration.llmAnalysisDeferred === true,
    };
  });

  await flushPendingTasteVotes(target);
  return summary;
}

export async function upsertLocalInspiration(item: InspirationItem): Promise<void> {
  const db = await getDb();
  await db.runAsync(
    `INSERT OR REPLACE INTO local_inspirations (
      id, sha256, image_uri, thumbnail_url, scene_bucket, polarity, note, tags_json,
      oklab_swatches_json, auto_analyze_with_llm, style_card_json, source_app, sync_status,
      created_at, updated_at, deleted_at
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    [
      item.id,
      item.sha256,
      item.imageUri,
      item.thumbnailUrl ?? null,
      item.sceneBucket,
      item.polarity,
      item.note,
      JSON.stringify(item.tags),
      JSON.stringify(item.oklabSwatches),
      item.autoAnalyzeWithLlm ? 1 : 0,
      item.styleCard ? JSON.stringify(item.styleCard) : null,
      item.sourceApp ?? null,
      item.syncStatus,
      item.createdAt,
      item.updatedAt,
      item.deletedAt ?? null,
    ],
  );
}

export async function listLocalInspirations(includeDeleted = false): Promise<InspirationItem[]> {
  const db = await getDb();
  const sql = includeDeleted
    ? 'SELECT * FROM local_inspirations ORDER BY updated_at DESC'
    : 'SELECT * FROM local_inspirations WHERE deleted_at IS NULL ORDER BY updated_at DESC';
  const rows = await db.getAllAsync<LocalInspirationRow>(sql);
  return rows.map(rowToInspiration);
}

export async function updateLocalInspirationMetadata(
  id: string,
  patch: { note?: string; tags?: string[]; sceneBucket?: SceneBucketId; polarity?: Polarity; deletedAt?: string | null },
): Promise<void> {
  const db = await getDb();
  const row = await db.getFirstAsync<LocalInspirationRow>('SELECT * FROM local_inspirations WHERE id = ?', [id]);
  if (!row) return;
  const current = rowToInspiration(row);
  await upsertLocalInspiration({
    ...current,
    note: patch.note ?? current.note,
    tags: patch.tags ?? current.tags,
    sceneBucket: patch.sceneBucket ?? current.sceneBucket,
    polarity: patch.polarity ?? current.polarity,
    deletedAt: patch.deletedAt !== undefined ? patch.deletedAt : current.deletedAt,
    updatedAt: new Date().toISOString(),
  });
}

export async function queueOfflineTasteVote(vote: Omit<PendingTasteVote, 'id' | 'createdAt' | 'synced'>): Promise<PendingTasteVote> {
  const db = await getDb();
  const item: PendingTasteVote = {
    ...vote,
    id: `vote_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`,
    createdAt: new Date().toISOString(),
    synced: false,
  };
  await db.runAsync(
    `INSERT INTO pending_votes (id, duel_id, scene_bucket, chosen_option_id, rejected_option_ids_json, created_at, synced)
     VALUES (?, ?, ?, ?, ?, ?, 0)`,
    [
      item.id,
      item.duelId,
      item.sceneBucket,
      item.chosenOptionId,
      JSON.stringify(item.rejectedOptionIds),
      item.createdAt,
    ],
  );
  return item;
}

export async function listPendingTasteVotes(): Promise<PendingTasteVote[]> {
  const db = await getDb();
  const rows = await db.getAllAsync<PendingVoteRow>(
    'SELECT * FROM pending_votes WHERE synced = 0 ORDER BY created_at ASC',
  );
  return rows.map((row) => ({
    id: row.id,
    duelId: row.duel_id,
    sceneBucket: row.scene_bucket,
    chosenOptionId: row.chosen_option_id,
    rejectedOptionIds: parseStringArray(row.rejected_option_ids_json),
    createdAt: row.created_at,
    synced: row.synced === 1,
  }));
}

export async function flushPendingTasteVotes(target: AlbaTarget): Promise<number> {
  const pending = await listPendingTasteVotes();
  if (pending.length === 0) return 0;
  const db = await getDb();
  let flushed = 0;
  for (const vote of pending) {
    // Drop non-syncable offline practice placeholders so they never block real votes
    if (vote.duelId.startsWith('offline_') || vote.chosenOptionId.startsWith('opt_')) {
      await db.runAsync('UPDATE pending_votes SET synced = 1 WHERE id = ?', [vote.id]);
      continue;
    }
    try {
      await submitTasteVote(target, {
        eventId: vote.id,
        duelId: vote.duelId,
        sceneBucket: vote.sceneBucket,
        chosenOptionId: vote.chosenOptionId,
        rejectedOptionIds: vote.rejectedOptionIds,
        votedAt: vote.createdAt,
      });
      await db.runAsync('UPDATE pending_votes SET synced = 1 WHERE id = ?', [vote.id]);
      flushed += 1;
    } catch (err) {
      // Permanent 4xx error on a single vote: skip it so subsequent valid votes still sync
      const status = (err as { status?: number })?.status;
      if (typeof status === 'number' && status >= 400 && status < 500 && status !== 401 && status !== 429) {
        await db.runAsync('UPDATE pending_votes SET synced = 1 WHERE id = ?', [vote.id]);
        continue;
      }
      break;
    }
  }
  return flushed;
}
