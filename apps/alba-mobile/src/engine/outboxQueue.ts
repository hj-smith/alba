import type { OutboxEntry, Polarity, SceneBucketId } from '../types';

export type EnqueueInput = {
  sha256: string;
  localUri: string;
  filename: string;
  mimeType: string;
  sceneBucket: SceneBucketId;
  polarity: Polarity;
  note: string;
  tags: string[];
  autoAnalyzeWithLlm: boolean;
  sourceApp?: string;
  /** 目标电脑；不填 = 暂不绑定，首次续传时归给当时连接的电脑。 */
  serverId?: string;
};

export interface OutboxStorageAdapter {
  /** 按身份（目标电脑 + 内容摘要）查找。 */
  findByIdentity(serverId: string, sha256: string): Promise<OutboxEntry | null>;
  get(id: string): Promise<OutboxEntry | null>;
  listAll(): Promise<OutboxEntry[]>;
  insert(entry: OutboxEntry): Promise<void>;
  update(entry: OutboxEntry): Promise<void>;
  remove(id: string): Promise<void>;
}

export type OutboxUploader = (
  entry: OutboxEntry,
) => Promise<{ remoteId: string; deduplicated?: boolean; analysisDeferred?: boolean }>;

export type EnqueueResult = {
  entry: OutboxEntry;
  deduplicated: boolean;
};

export type FlushSummary = {
  attempted: number;
  synced: number;
  failed: number;
  remaining: number;
  /** 已送达电脑、但电脑暂未接入大模型分析（llm_analysis_deferred）的张数 */
  deferred?: number;
};

function makeOutboxId(): string {
  const rand = Math.random().toString(36).slice(2, 10);
  return `out_${Date.now().toString(36)}_${rand}`;
}

/** 还有没传到（或没确认）的元数据版本。 */
export function needsUpload(e: OutboxEntry): boolean {
  return e.status !== 'uploading' && e.metaVersion > e.syncedMetaVersion;
}

function sameMeta(a: OutboxEntry, b: Pick<OutboxEntry, 'sceneBucket' | 'polarity' | 'note' | 'tags' | 'autoAnalyzeWithLlm'>) {
  return (
    a.sceneBucket === b.sceneBucket &&
    a.polarity === b.polarity &&
    a.note === b.note &&
    a.autoAnalyzeWithLlm === b.autoAnalyzeWithLlm &&
    JSON.stringify(a.tags) === JSON.stringify(b.tags)
  );
}

/**
 * 离线发件箱。一条记录的身份是（目标电脑 server_id, 内容摘要 content_sha），元数据每改一次 meta_version +1；
 * 上传成功只确认当时发出的那个版本，上传途中改的备注不会被旧快照覆盖，会在下一轮继续发。
 * 换电脑：同一张图对新电脑是新记录，旧电脑那条原样保留。设备上用 SQLite，测试里用内存实现。
 */
export class OutboxQueue {
  private readonly store: OutboxStorageAdapter;
  private flushing = false;

  constructor(store: OutboxStorageAdapter) {
    this.store = store;
  }

  async enqueue(input: EnqueueInput, nowIso = new Date().toISOString()): Promise<EnqueueResult> {
    const serverId = input.serverId ?? '';
    const existing = await this.store.findByIdentity(serverId, input.sha256);
    if (existing) {
      const next = {
        sceneBucket: input.sceneBucket,
        polarity: input.polarity,
        note: input.note || existing.note,
        tags: input.tags.length > 0 ? input.tags : existing.tags,
        autoAnalyzeWithLlm: input.autoAnalyzeWithLlm,
      };
      const changed = !sameMeta(existing, next);
      const metaVersion = existing.metaVersion + (changed ? 1 : 0);
      const updated: OutboxEntry = {
        ...existing,
        ...next,
        // 旧的本地副本找不到了就换成这次的新副本
        localUri: existing.localUri || input.localUri,
        metaVersion,
        // 失败的重新排队；上传中的保持，结束时按版本判断
        status:
          existing.status === 'uploading'
            ? 'uploading'
            : metaVersion > existing.syncedMetaVersion
              ? 'pending'
              : existing.status,
        updatedAt: nowIso,
      };
      await this.store.update(updated);
      return { entry: updated, deduplicated: true };
    }

    const entry: OutboxEntry = {
      id: makeOutboxId(),
      serverId,
      sha256: input.sha256,
      metaVersion: 1,
      syncedMetaVersion: 0,
      localUri: input.localUri,
      filename: input.filename,
      mimeType: input.mimeType,
      sceneBucket: input.sceneBucket,
      polarity: input.polarity,
      note: input.note,
      tags: input.tags,
      autoAnalyzeWithLlm: input.autoAnalyzeWithLlm,
      sourceApp: input.sourceApp,
      status: 'pending',
      attempts: 0,
      createdAt: nowIso,
      updatedAt: nowIso,
    };
    await this.store.insert(entry);
    return { entry, deduplicated: false };
  }

  /** App 被系统杀掉时停在 `uploading` 的记录放回待传。 */
  async recoverInterruptedUploads(nowIso = new Date().toISOString()): Promise<number> {
    const all = await this.store.listAll();
    let recovered = 0;
    for (const entry of all) {
      if (entry.status === 'uploading') {
        await this.store.update({ ...entry, status: 'pending', updatedAt: nowIso });
        recovered += 1;
      }
    }
    return recovered;
  }

  /** 还没绑定电脑的待传记录归给 `serverId`；那台电脑已有同图记录时把新元数据并进去。 */
  async claimUnassigned(serverId: string, nowIso = new Date().toISOString()): Promise<number> {
    let claimed = 0;
    for (const e of await this.store.listAll()) {
      if (e.serverId !== '' || !needsUpload(e)) continue;
      const twin = await this.store.findByIdentity(serverId, e.sha256);
      if (twin) {
        const changed = !sameMeta(twin, e);
        const metaVersion = twin.metaVersion + (changed ? 1 : 0);
        await this.store.update({
          ...twin,
          sceneBucket: e.sceneBucket,
          polarity: e.polarity,
          note: e.note || twin.note,
          tags: e.tags.length > 0 ? e.tags : twin.tags,
          autoAnalyzeWithLlm: e.autoAnalyzeWithLlm,
          localUri: twin.localUri || e.localUri,
          metaVersion,
          status: metaVersion > twin.syncedMetaVersion ? 'pending' : twin.status,
          updatedAt: nowIso,
        });
        await this.store.remove(e.id);
      } else {
        await this.store.update({ ...e, serverId, updatedAt: nowIso });
      }
      claimed += 1;
    }
    return claimed;
  }

  private async remaining(serverId: string): Promise<number> {
    const all = await this.store.listAll();
    return all.filter((e) => (e.serverId === serverId || e.serverId === '') && e.metaVersion > e.syncedMetaVersion)
      .length;
  }

  async flushPending(
    serverId: string,
    uploader: OutboxUploader,
    nowIso = () => new Date().toISOString(),
  ): Promise<FlushSummary> {
    if (this.flushing) {
      return { attempted: 0, synced: 0, failed: 0, remaining: await this.remaining(serverId) };
    }
    this.flushing = true;
    try {
      await this.recoverInterruptedUploads(nowIso());
      await this.claimUnassigned(serverId, nowIso());
      const items = (await this.store.listAll()).filter((e) => e.serverId === serverId && needsUpload(e));
      let attempted = 0;
      let synced = 0;
      let failed = 0;
      let deferred = 0;

      for (const item of items) {
        attempted += 1;
        const uploading: OutboxEntry = {
          ...item,
          status: 'uploading',
          attempts: item.attempts + 1,
          updatedAt: nowIso(),
        };
        await this.store.update(uploading);
        const sentVersion = uploading.metaVersion;

        try {
          const res = await uploader(uploading);
          // 重新读：上传期间可能又改了备注（版本更高），只确认发出去的版本
          const current = (await this.store.get(item.id)) ?? uploading;
          const confirmed = Math.max(current.syncedMetaVersion, sentVersion);
          await this.store.update({
            ...current,
            syncedMetaVersion: confirmed,
            status: current.metaVersion > confirmed ? 'pending' : 'synced',
            remoteId: res.remoteId,
            lastError: undefined,
            updatedAt: nowIso(),
          });
          synced += 1;
          if (res.analysisDeferred) deferred += 1;
        } catch (err) {
          const current = (await this.store.get(item.id)) ?? uploading;
          await this.store.update({
            ...current,
            status: 'failed',
            lastError: err instanceof Error ? err.message : String(err),
            updatedAt: nowIso(),
          });
          failed += 1;
        }
      }

      return { attempted, synced, failed, deferred, remaining: await this.remaining(serverId) };
    } finally {
      this.flushing = false;
    }
  }
}

const copy = (row: OutboxEntry): OutboxEntry => ({ ...row, tags: [...row.tags] });

export class MemoryOutboxStore implements OutboxStorageAdapter {
  private readonly rows = new Map<string, OutboxEntry>();

  async findByIdentity(serverId: string, sha256: string): Promise<OutboxEntry | null> {
    for (const row of this.rows.values()) {
      if (row.serverId === serverId && row.sha256 === sha256) return copy(row);
    }
    return null;
  }

  async get(id: string): Promise<OutboxEntry | null> {
    const row = this.rows.get(id);
    return row ? copy(row) : null;
  }

  async listAll(): Promise<OutboxEntry[]> {
    return [...this.rows.values()].sort((a, b) => a.createdAt.localeCompare(b.createdAt)).map(copy);
  }

  async insert(entry: OutboxEntry): Promise<void> {
    this.rows.set(entry.id, copy(entry));
  }

  async update(entry: OutboxEntry): Promise<void> {
    this.rows.set(entry.id, copy(entry));
  }

  async remove(id: string): Promise<void> {
    this.rows.delete(id);
  }
}
