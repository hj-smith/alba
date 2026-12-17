import type {
  GalleryFinishItem,
  InspirationItem,
  Polarity,
  ReversedRecipe,
  SceneBucketId,
  StudioBatchJob,
  StudioCommand,
  StudioCommandRequest,
  StudioReview,
  TasteDuelRound,
} from '../types';
import { baseAndOrigin, joinApi, normalizeServerUrl, transportError } from './url';

export type AlbaTarget = {
  serverUrl: string;
  deviceToken?: string;
};

export type FetchLike = (input: string, init?: RequestInit) => Promise<Response>;

export type ProbeAlbaResult = {
  ok: boolean;
  isAlba: boolean;
  serverName?: string;
  protocolVersion?: string;
  detail: string;
};

export type PairExchangeResult = {
  deviceId: string;
  token: string;
  serverName: string;
  protocolVersion: string;
};

export type IngestInspirationPayload = {
  sha256: string;
  filename: string;
  mimeType: string;
  imageBase64: string;
  sceneBucket: SceneBucketId;
  polarity: Polarity;
  note: string;
  tags: string[];
  autoAnalyzeWithLlm: boolean;
  sourceApp?: string;
  capturedAt?: string;
};

export type IngestInspirationResponse = {
  ok: boolean;
  deduplicated?: boolean;
  inspiration: InspirationItem;
};

export type PatchInspirationPayload = {
  sceneBucket?: SceneBucketId;
  polarity?: Polarity;
  note?: string;
  tags?: string[];
  autoAnalyzeWithLlm?: boolean;
};

export type VoteTasteDuelPayload = {
  eventId?: string;
  duelId: string;
  sceneBucket: SceneBucketId;
  chosenOptionId: string;
  rejectedOptionIds: string[];
  votedAt?: string;
};

/** Builds a React Native `<Image source={...} />` object attaching Bearer auth for remote Alba thumbnails. */
export function buildAuthImageSource(
  uri: string,
  deviceToken?: string | null,
): { uri: string; headers?: Record<string, string> } {
  const clean = uri.trim();
  if ((clean.startsWith('http://') || clean.startsWith('https://')) && deviceToken?.trim()) {
    return {
      uri: clean,
      headers: { Authorization: `Bearer ${deviceToken.trim()}` },
    };
  }
  return { uri: clean };
}

export class AlbaHttpError extends Error {
  readonly status: number;

  constructor(status: number, detail: string) {
    super(`${status >= 500 ? '电脑端暂时出了点问题，请稍后再试' : '电脑端没有接受这次操作'}（代码 ${status}）${detail ? ` · ${detail}` : ''}`);
    this.status = status;
  }
}

export function buildAlbaHeaders(target: AlbaTarget, json = false): Record<string, string> {
  const { origin, referer } = baseAndOrigin(target.serverUrl);
  const headers: Record<string, string> = {
    Accept: 'application/json',
    Origin: origin,
    Referer: referer,
  };
  if (json) headers['Content-Type'] = 'application/json';
  if (target.deviceToken?.trim()) {
    headers.Authorization = `Bearer ${target.deviceToken.trim()}`;
  }
  return headers;
}

export async function parseHttpError(response: Response): Promise<AlbaHttpError> {
  const raw = (await response.text().catch(() => '')).trim();
  let detail = raw || response.statusText;
  if (raw.startsWith('{')) {
    try {
      const parsed = JSON.parse(raw) as { error?: unknown; message?: unknown };
      if (typeof parsed.error === 'string' && parsed.error.trim()) detail = parsed.error.trim();
      else if (typeof parsed.message === 'string' && parsed.message.trim()) detail = parsed.message.trim();
    } catch {
      // Preserve raw response detail
    }
  }
  return new AlbaHttpError(response.status, detail);
}

/**
 * Core HTTP helper with single automatic retry on transient 5xx responses (e.g. NAS reverse-proxy blips).
 */
export async function albaRequest<T>(
  target: AlbaTarget,
  apiPath: string,
  options: {
    method?: 'GET' | 'POST' | 'PATCH' | 'PUT' | 'DELETE';
    body?: unknown;
    timeoutMs?: number;
    retryOn5xx?: boolean;
    fetchImpl?: FetchLike;
    signal?: AbortSignal;
  } = {},
): Promise<T> {
  const blocked = transportError(target.serverUrl);
  if (blocked) throw new Error(blocked);
  const url = joinApi(target.serverUrl, apiPath);
  const method = options.method ?? 'GET';
  const maxAttempts = options.retryOn5xx === false ? 1 : 2;
  const timeoutMs = options.timeoutMs ?? 15000;
  const fetcher: FetchLike = options.fetchImpl ?? fetch;

  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    const ctrl = new AbortController();
    const onAbort = () => ctrl.abort(options.signal?.reason);
    options.signal?.addEventListener('abort', onAbort, { once: true });
    const timer = setTimeout(() => ctrl.abort(), timeoutMs);

    try {
      const response = await fetcher(url, {
        method,
        headers: buildAlbaHeaders(target, options.body !== undefined),
        body: options.body !== undefined ? JSON.stringify(options.body) : undefined,
        signal: ctrl.signal,
      });

      if (response.status >= 500 && attempt < maxAttempts) {
        await new Promise((resolve) => setTimeout(resolve, 450));
        continue;
      }

      if (!response.ok) {
        throw await parseHttpError(response);
      }

      if (response.status === 204 || response.status === 205) {
        return {} as T;
      }
      const text = await response.text();
      return (text ? JSON.parse(text) : {}) as T;
    } catch (err) {
      if (err instanceof AlbaHttpError && err.status < 500) {
        throw err;
      }
      if (attempt < maxAttempts && !options.signal?.aborted) {
        await new Promise((resolve) => setTimeout(resolve, 450));
        continue;
      }
      if (ctrl.signal.aborted && !options.signal?.aborted) {
        throw new Error('电脑长时间没有回应，请检查电脑是否开机、Alba 是否在运行');
      }
      throw err;
    } finally {
      clearTimeout(timer);
      options.signal?.removeEventListener('abort', onAbort);
    }
  }
  throw new Error('连不上电脑，请稍后再试');
}

/**
 * Verifies a user-supplied URL really points to an Alba sync server rather than an unrelated root website.
 * Includes single retry on transient 5xx responses.
 */
export async function probeAlbaServer(
  serverUrl: string,
  deviceToken?: string,
  fetchImpl: FetchLike = fetch,
): Promise<ProbeAlbaResult> {
  const normalized = normalizeServerUrl(serverUrl);
  if (!normalized) {
    return { ok: false, isAlba: false, detail: '请填写电脑地址' };
  }
  const blocked = transportError(normalized);
  if (blocked) return { ok: false, isAlba: false, detail: blocked };
  const { origin, referer } = baseAndOrigin(normalized);
  const headers: Record<string, string> = {
    Accept: 'application/json, text/html;q=0.9',
    Origin: origin,
    Referer: referer,
  };
  if (deviceToken?.trim()) {
    headers.Authorization = `Bearer ${deviceToken.trim()}`;
  }

  for (let attempt = 1; attempt <= 2; attempt++) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 9000);
    try {
      const healthRes = await fetchImpl(joinApi(normalized, '/api/health'), {
        method: 'GET',
        headers,
        signal: ctrl.signal,
      });

      if (healthRes.status >= 500 && attempt < 2) {
        await new Promise((r) => setTimeout(r, 450));
        continue;
      }

      if (healthRes.ok) {
        const ct = healthRes.headers.get('content-type') ?? '';
        if (ct.includes('application/json')) {
          const body = (await healthRes.json().catch(() => null)) as Record<string, unknown> | null;
          const service = typeof body?.service === 'string' ? body.service.toLowerCase() : '';
          const appName = typeof body?.app === 'string' ? body.app.toLowerCase() : '';
          const looksAlba =
            body?.ok === true &&
            (!service && !appName ? true : service.includes('alba') || appName.includes('alba'));
          if (looksAlba) {
            const serverName = typeof body?.serverName === 'string' ? body.serverName : 'Alba Desktop';
            const protocolVersion = typeof body?.protocolVersion === 'string' ? body.protocolVersion : '0.1';
            return {
              ok: true,
              isAlba: true,
              serverName,
              protocolVersion,
              detail: `已找到电脑：${serverName}`,
            };
          }
          if (body && (service || appName)) {
            return {
              ok: false,
              isAlba: false,
              detail: `这个地址上运行的是别的程序（${body.service ?? body.app}），不是 Alba 电脑端；请核对端口号，或地址后面的访问路径（例如 /alba）。`,
            };
          }
        }
      }

      const rootRes = await fetchImpl(normalized, { method: 'GET', headers, signal: ctrl.signal });
      if (rootRes.status === 401 || rootRes.status === 403) {
        return {
          ok: true,
          isAlba: true,
          detail: '已找到电脑，输入配对码即可连接',
        };
      }
      const html = await rootRes.text().catch(() => '');
      if (/<title>[^<]*Alba[^<]*<\/title>/i.test(html) || html.includes('alba-sync')) {
        return { ok: true, isAlba: true, detail: '已找到 Alba 电脑端' };
      }
      if (rootRes.status < 500) {
        return {
          ok: false,
          isAlba: false,
          detail: '这个地址打开的是别的网页，不是 Alba 电脑端；如果电脑上显示的地址后面带有访问路径（例如 /alba），请一并填上。',
        };
      }
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 450));
        continue;
      }
      return { ok: false, isAlba: false, detail: '电脑端暂时不稳定，请稍后再试' };
    } catch (err) {
      if (attempt < 2) {
        await new Promise((r) => setTimeout(r, 450));
        continue;
      }
      return {
        ok: false,
        isAlba: false,
        detail: ctrl.signal.aborted
          ? '电脑 9 秒没有回应，请检查电脑上的 Alba 是否在运行，以及手机和电脑是否连在同一网络'
          : err instanceof Error
            ? err.message
            : String(err),
      };
    } finally {
      clearTimeout(timer);
    }
  }
  return { ok: false, isAlba: false, detail: '连不上电脑上的 Alba' };
}

/** Open Pairing Protocol v0.1: exchange a one-time 6-digit code for a revocable Bearer token. */
export async function exchangeDevicePairingCode(
  serverUrl: string,
  code: string,
  deviceName: string,
  platform: 'ios' | 'android' = 'ios',
  fetchImpl: FetchLike = fetch,
): Promise<PairExchangeResult> {
  const data = await albaRequest<Record<string, unknown>>(
    { serverUrl },
    '/api/device-pair/exchange',
    {
      method: 'POST',
      body: { code: code.trim(), deviceName: deviceName.trim() || 'Alba Mobile', platform },
      timeoutMs: 10000,
      retryOn5xx: true,
      fetchImpl,
    },
  );
  if (!data.token || !data.deviceId) {
    throw new Error('电脑端返回的配对信息不完整，请在电脑上重新生成配对码再试');
  }
  return {
    deviceId: String(data.deviceId),
    token: String(data.token),
    serverName: String(data.serverName || 'Alba Desktop'),
    protocolVersion: String(data.protocolVersion || '0.1'),
  };
}

export async function pingPairedServer(
  target: AlbaTarget,
  fetchImpl: FetchLike = fetch,
): Promise<{ ok: boolean; serverName?: string; detail: string }> {
  try {
    const data = await albaRequest<Record<string, unknown>>(target, '/api/device-pair/ping', {
      method: 'GET',
      timeoutMs: 8000,
      retryOn5xx: true,
      fetchImpl,
    });
    if (data.ok === true) {
      const serverName = typeof data.serverName === 'string' ? data.serverName : 'Alba Desktop';
      return { ok: true, serverName, detail: `已连接 ${serverName}` };
    }
    return { ok: false, detail: '连接凭证已失效，请重新配对' };
  } catch (err) {
    return { ok: false, detail: err instanceof Error ? err.message : String(err) };
  }
}

function polarityToSentiment(p: Polarity): string {
  if (p === 'reference') return 'reference_only';
  if (p === 'avoid') return 'dislike';
  return p;
}

function sentimentToPolarity(s: unknown): Polarity {
  if (s === 'love' || s === 'like') return s;
  if (s === 'avoid' || s === 'dislike') return 'avoid';
  return 'reference';
}

function normalizeInspirationItem(raw: Record<string, unknown>, serverUrl: string): InspirationItem {
  const id = String(raw.id ?? '');
  const thumbPath = id ? joinApi(serverUrl, `/api/inspirations/${encodeURIComponent(id)}/thumb`) : '';
  const rawPalette = Array.isArray(raw.oklabSwatches)
    ? raw.oklabSwatches
    : Array.isArray(raw.palette_hex)
      ? raw.palette_hex
      : [];
  const rawStyleCard = (raw.styleCard ?? raw.style_card) as Record<string, unknown> | null | undefined;
  // Rust 的 serde(flatten) 会把 extra 里的配方直接放到风格卡上。
  const extra = rawStyleCard?.extra as Record<string, unknown> | undefined;
  const recipe = extra?.reversed_recipe ?? rawStyleCard?.reversed_recipe ??
    rawStyleCard?.reversedRecipe ?? raw.reversedRecipe ?? raw.reversed_recipe;
  const reversedRecipe = recipe && typeof recipe === 'object' && !Array.isArray(recipe)
    ? recipe as ReversedRecipe
    : undefined;
  let styleCard: InspirationItem['styleCard'] = null;
  if (rawStyleCard || reversedRecipe) {
    const card = rawStyleCard ?? {};
    const summary = typeof card.summary === 'string' ? card.summary : '';
    const rules = Array.isArray(card.memory_rules)
      ? card.memory_rules.map(String).join('；')
      : typeof card.explicitMemory === 'string'
        ? card.explicitMemory
        : '';
    styleCard = {
      reversedRecipe: reversedRecipe && !reversedRecipe.mood && typeof card.mood === 'string'
        ? { ...reversedRecipe, mood: card.mood }
        : reversedRecipe,
      lightingRatio: String(card.lightingRatio ?? card.lighting ?? summary),
      colorTone: String(card.colorTone ?? card.mood ?? summary),
      whiteboxDirection: String(card.whiteboxDirection ?? summary),
      explicitMemory: rules,
      modelName:
        typeof card.modelName === 'string'
          ? card.modelName
          : typeof card.analyzer === 'string'
            ? card.analyzer
            : undefined,
      generatedAt: typeof card.generatedAt === 'string' ? card.generatedAt : undefined,
    };
  }
  const now = new Date().toISOString();
  return {
    id,
    sha256: String(raw.sha256 ?? ''),
    imageUri: String(raw.imageUri ?? thumbPath),
    thumbnailUrl: String(raw.thumbnailUrl ?? thumbPath),
    sceneBucket: String(raw.sceneBucket ?? raw.scene_bucket ?? 'landscape') as SceneBucketId,
    polarity: sentimentToPolarity(raw.polarity ?? raw.sentiment),
    note: String(raw.note ?? ''),
    tags: Array.isArray(raw.tags) ? raw.tags.map(String) : [],
    oklabSwatches: rawPalette.map(String),
    autoAnalyzeWithLlm: Boolean(
      raw.autoAnalyzeWithLlm ?? (raw.llm_analysis_queued === true || raw.llm_analysis_deferred === true),
    ),
    llmAnalysisDeferred: raw.llm_analysis_deferred === true ? true : undefined,
    styleCard,
    sourceApp:
      typeof raw.sourceApp === 'string'
        ? raw.sourceApp
        : typeof raw.source_app === 'string'
          ? raw.source_app
          : undefined,
    syncStatus: 'synced',
    createdAt: String(raw.createdAt ?? raw.created_at ?? now),
    updatedAt: String(raw.updatedAt ?? raw.updated_at ?? now),
    deletedAt: (raw.deletedAt ?? raw.trashed_at ?? null) as string | null,
  };
}

export function buildIngestInspirationRequest(target: AlbaTarget, payload: IngestInspirationPayload) {
  const rawImage = payload.imageBase64 || (payload as unknown as { image?: string }).image || '';
  return {
    url: joinApi(target.serverUrl, '/api/inspirations/ingest'),
    method: 'POST' as const,
    headers: {
      ...buildAlbaHeaders(target, true),
      'X-Idempotency-Key': payload.sha256,
    },
    body: {
      // Single canonical base64 field (avoids doubling request payload size)
      image: rawImage,
      sha256: payload.sha256,
      filename: payload.filename,
      mimeType: payload.mimeType,
      scene_bucket: payload.sceneBucket,
      sentiment: polarityToSentiment(payload.polarity),
      note: payload.note,
      tags: payload.tags,
      trigger_llm_analysis: payload.autoAnalyzeWithLlm,
      source_app: payload.sourceApp,
      capturedAt: payload.capturedAt ?? new Date().toISOString(),
    },
  };
}

export async function ingestInspiration(
  target: AlbaTarget,
  payload: IngestInspirationPayload,
  fetchImpl: FetchLike = fetch,
): Promise<IngestInspirationResponse> {
  const blocked = transportError(target.serverUrl);
  if (blocked) throw new Error(blocked);
  const req = buildIngestInspirationRequest(target, payload);
  const fetcher = fetchImpl;
  for (let attempt = 1; attempt <= 2; attempt++) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), 30000);
    try {
      const response = await fetcher(req.url, {
        method: req.method,
        headers: req.headers,
        body: JSON.stringify(req.body),
        signal: ctrl.signal,
      });
      if (response.status >= 500 && attempt < 2) {
        await new Promise((r) => setTimeout(r, 450));
        continue;
      }
      if (!response.ok) {
        throw await parseHttpError(response);
      }
      const raw = (await response.json()) as Record<string, unknown>;
      if (raw.inspiration && typeof raw.inspiration === 'object') {
        return {
          ok: raw.ok !== false,
          deduplicated: Boolean(raw.deduplicated),
          inspiration: normalizeInspirationItem(raw.inspiration as Record<string, unknown>, target.serverUrl),
        };
      }
      return {
        ok: true,
        deduplicated: Boolean(raw.deduplicated),
        inspiration: normalizeInspirationItem(raw, target.serverUrl),
      };
    } finally {
      clearTimeout(timer);
    }
  }
  throw new Error('灵感图没能发送到电脑，稍后会自动重试');
}

export async function listInspirations(
  target: AlbaTarget,
  options: { includeDeleted?: boolean; sceneBucket?: SceneBucketId } = {},
  fetchImpl: FetchLike = fetch,
): Promise<InspirationItem[]> {
  const params = new URLSearchParams();
  if (options.includeDeleted) params.set('scope', 'all');
  if (options.sceneBucket) params.set('scene', options.sceneBucket);
  const query = params.toString();
  const path = query ? `/api/inspirations?${query}` : '/api/inspirations';
  const data = await albaRequest<unknown>(target, path, { fetchImpl });
  const rawList = Array.isArray(data)
    ? data
    : Array.isArray((data as { items?: unknown[] })?.items)
      ? (data as { items: unknown[] }).items
      : [];
  return rawList.map((item) => normalizeInspirationItem(item as Record<string, unknown>, target.serverUrl));
}

export async function patchInspiration(
  target: AlbaTarget,
  id: string,
  patch: PatchInspirationPayload,
  fetchImpl: FetchLike = fetch,
): Promise<InspirationItem> {
  const body: Record<string, unknown> = {};
  if (patch.note !== undefined) body.note = patch.note;
  if (patch.tags !== undefined) body.tags = patch.tags;
  if (patch.polarity !== undefined) body.sentiment = polarityToSentiment(patch.polarity);
  if (patch.sceneBucket !== undefined) body.scene_bucket = patch.sceneBucket;
  const data = await albaRequest<Record<string, unknown>>(
    target,
    `/api/inspirations/${encodeURIComponent(id)}`,
    { method: 'PATCH', body, fetchImpl },
  );
  const item = (data.item && typeof data.item === 'object' ? data.item : data) as Record<string, unknown>;
  return normalizeInspirationItem(item, target.serverUrl);
}

export async function softDeleteInspiration(
  target: AlbaTarget,
  id: string,
  fetchImpl: FetchLike = fetch,
): Promise<void> {
  await albaRequest(target, `/api/inspirations/${encodeURIComponent(id)}`, {
    method: 'DELETE',
    fetchImpl,
  });
}

export async function restoreInspiration(
  target: AlbaTarget,
  id: string,
  fetchImpl: FetchLike = fetch,
): Promise<InspirationItem> {
  const data = await albaRequest<Record<string, unknown>>(
    target,
    `/api/inspirations/${encodeURIComponent(id)}/restore`,
    { method: 'POST', fetchImpl },
  );
  const item = (data.item && typeof data.item === 'object' ? data.item : data) as Record<string, unknown>;
  return normalizeInspirationItem(item, target.serverUrl);
}

export async function fetchTasteDuel(
  target: AlbaTarget,
  options: { sceneBucket?: SceneBucketId; mode?: 'pair' | 'quad' } = {},
  fetchImpl: FetchLike = fetch,
): Promise<TasteDuelRound | null> {
  const params = new URLSearchParams();
  const count = options.mode === 'quad' ? 4 : 2;
  params.set('count', String(count));
  if (options.sceneBucket) params.set('scene', options.sceneBucket);
  const data = await albaRequest<Record<string, unknown>>(
    target,
    `/api/taste/duel?${params.toString()}`,
    { fetchImpl },
  );
  if (data.duel && typeof data.duel === 'object') {
    return data.duel as TasteDuelRound;
  }
  if (data.ready === false) return null;
  const candidates = Array.isArray(data.candidates) ? data.candidates.map(String) : [];
  if (candidates.length < count) return null;
  const labels = ['A', 'B', 'C', 'D'];
  return {
    duelId: `duel-${Date.now()}`,
    sceneBucket: options.sceneBucket ?? 'landscape',
    mode: candidates.length >= 4 ? 'quad' : 'pair',
    roundIndex: 1,
    prompt: '哪一张更贴近你的摄影审美与光影氛围？',
    options: candidates.map((cid, idx) => ({
      id: cid,
      recipeId: cid,
      label: `方案 ${labels[idx] ?? idx + 1}`,
      previewUrl: joinApi(target.serverUrl, `/api/inspirations/${encodeURIComponent(cid)}/thumb`),
    })),
    engineHint: '已连上电脑 · 你的每次选择都会用来学习你的风格偏好',
  };
}

export async function submitTasteVote(
  target: AlbaTarget,
  vote: VoteTasteDuelPayload,
  fetchImpl: FetchLike = fetch,
): Promise<{ ok: boolean; btSamples?: number }> {
  const res = await albaRequest<Record<string, unknown>>(target, '/api/taste/vote', {
    method: 'POST',
    body: {
      id: vote.eventId,
      chosen: vote.chosenOptionId,
      rejected: vote.rejectedOptionIds,
      scene: vote.sceneBucket,
      chosenOptionId: vote.chosenOptionId,
      rejectedOptionIds: vote.rejectedOptionIds,
      sceneBucket: vote.sceneBucket,
      duelId: vote.duelId,
      votedAt: vote.votedAt ?? new Date().toISOString(),
    },
    fetchImpl,
  });
  return {
    ok: res.ok !== false && Boolean(res.id || res.ok !== false),
    btSamples: typeof res.btSamples === 'number' ? res.btSamples : undefined,
  };
}

export async function fetchStudioJobs(
  target: AlbaTarget,
  fetchImpl: FetchLike = fetch,
): Promise<StudioBatchJob[]> {
  const data = await albaRequest<{ jobs?: Array<Record<string, unknown>> }>(target, '/api/jobs', { fetchImpl });
  const list = Array.isArray(data.jobs) ? data.jobs : [];
  return list.map((j) => {
    const statusRaw = String(j.status ?? 'queued');
    const status: StudioBatchJob['status'] =
      statusRaw === 'done'
        ? 'completed'
        : ['running', 'paused', 'failed', 'completed', 'partial_failed'].includes(statusRaw)
          ? (statusRaw as StudioBatchJob['status'])
          : 'queued';
    const n = pickCounts(j);
    return {
      id: String(j.id ?? ''),
      title: String(j.title ?? '灵感风格分析'),
      sceneBucket: typeof j.sceneBucket === 'string' ? (j.sceneBucket as SceneBucketId) : undefined,
      modelName: String(j.modelName ?? 'alba-sync · StyleAnalyzer'),
      status,
      totalCount: n.total ?? 1,
      succeededCount: n.succeeded ?? (status === 'completed' ? 1 : 0),
      failedCount: n.failed ?? (status === 'failed' ? 1 : 0),
      progressPercent: Number(j.progressPercent ?? (status === 'completed' ? 100 : status === 'running' ? 50 : 0)),
      updatedAt: String(j.updatedAt ?? j.created_at ?? new Date().toISOString()),
    };
  });
}

export async function fetchRecentGallery(
  target: AlbaTarget,
  limit = 24,
  fetchImpl: FetchLike = fetch,
): Promise<GalleryFinishItem[]> {
  const data = await albaRequest<unknown>(
    target,
    `/api/gallery/recent?limit=${encodeURIComponent(String(limit))}`,
    { fetchImpl },
  );
  const rawList = Array.isArray(data)
    ? data
    : Array.isArray((data as { items?: unknown[] })?.items)
      ? (data as { items: unknown[] }).items
      : [];
  return rawList.map((raw) => normalizeGalleryItem(raw as Record<string, unknown>, target.serverUrl));
}

function normalizeGalleryItem(r: Record<string, unknown>, serverUrl: string): GalleryFinishItem {
  const id = String(r.id ?? '');
  const thumb = joinApi(serverUrl, `/api/gallery/${encodeURIComponent(id)}/thumb`);
  function imageUrl(value: unknown) {
    if (typeof value !== 'string' || !value) return undefined;
    if (value.startsWith('/')) return joinApi(serverUrl, value);
    // 只向配对电脑发送令牌。
    return value.startsWith(baseAndOrigin(serverUrl).origin + '/') ? value : undefined;
  }
  return {
    id,
    filename: String(r.filename ?? ''),
    sceneBucket: String(r.sceneBucket ?? r.scene_bucket ?? ''),
    thumbnailUrl: imageUrl(r.thumbnailUrl ?? r.thumbnail_url) ?? thumb,
    previewUrl: imageUrl(r.previewUrl ?? r.preview_url),
    rating: Number(r.rating ?? 0),
    flag: r.flag === 1 || r.flag === -1 ? r.flag : 0,
    recipeLabel: String(r.recipeLabel ?? r.recipe_label ?? '已导出成片'),
    finishedAt: String(r.finishedAt ?? r.finished_at ?? ''),
    revision: Number.isFinite(Number(r.revision)) && r.revision != null ? Number(r.revision) : undefined,
  };
}

/** 刷新成片列表时，不让修订号更旧的服务端快照覆盖本机已确认的更新审片。 */
export function keepNewerReview(local: GalleryFinishItem[], incoming: GalleryFinishItem[]): GalleryFinishItem[] {
  return incoming.map((next) => {
    const mine = local.find((x) => x.id === next.id);
    return mine?.revision !== undefined && next.revision !== undefined && mine.revision > next.revision
      ? { ...next, rating: mine.rating, flag: mine.flag, revision: mine.revision }
      : next;
  });
}

/** 批量结果的成功、失败、总数：兼容 camelCase、snake_case、桌面批修字段与 extra 嵌套。 */
export function pickCounts(raw: Record<string, unknown>): {
  succeeded?: number;
  failed?: number;
  skipped?: number;
  total?: number;
} {
  const pick = (keys: string[]) => {
    const extra = (raw.extra && typeof raw.extra === 'object' ? raw.extra : {}) as Record<string, unknown>;
    for (const src of [raw, extra])
      for (const k of keys) {
        const v = src[k];
        if (v !== undefined && v !== null && v !== '' && Number.isFinite(Number(v))) return Number(v);
      }
    return undefined;
  };
  return {
    succeeded: pick(['succeededCount', 'succeeded_count', 'succeeded', 'completedPhotos', 'completed_photos', 'completed_count', 'doneCount', 'done_count']),
    failed: pick(['failedCount', 'failed_count', 'failed', 'failedPhotos', 'failed_photos']),
    skipped: pick(['skippedCount', 'skipped_count', 'skipped']),
    total: pick(['totalCount', 'total_count', 'total', 'totalPhotos', 'total_photos']),
  };
}

const COMMAND_STATES: StudioCommand['status'][] = ['queued', 'running', 'paused', 'done', 'failed', 'partial_failed', 'cancelled'];

export function normalizeStudioCommand(raw: Record<string, unknown>): StudioCommand {
  const statusRaw = String(raw.status ?? 'queued') as StudioCommand['status'];
  const n = pickCounts(raw);
  const cmd = { ...(raw as unknown as StudioCommand) };
  cmd.status = COMMAND_STATES.includes(statusRaw) ? statusRaw : 'queued';
  if (n.succeeded !== undefined) cmd.succeededCount = n.succeeded;
  if (n.failed !== undefined) cmd.failedCount = n.failed;
  if (n.skipped !== undefined) cmd.skippedCount = n.skipped;
  if (n.total !== undefined) cmd.totalCount = n.total;
  return cmd;
}

const COMMAND_STATUS_TEXT: Record<StudioCommand['status'], string> = {
  queued: '排队中',
  running: '执行中',
  paused: '已暂停',
  done: '已完成',
  failed: '执行失败',
  partial_failed: '部分失败',
  cancelled: '已取消',
};

/** 部分失败显示成功/失败计数，绝不显示成「已完成」。 */
export function commandStatusText(
  cmd: Pick<StudioCommand, 'status' | 'succeededCount' | 'failedCount' | 'skippedCount' | 'totalCount'>,
): string {
  const label = COMMAND_STATUS_TEXT[cmd.status] ?? `未知状态 ${String(cmd.status)}`;
  if (cmd.status !== 'partial_failed') return label;
  const parts = [
    cmd.succeededCount !== undefined && `成功 ${cmd.succeededCount}`,
    cmd.failedCount !== undefined && `失败 ${cmd.failedCount}`,
    !!cmd.skippedCount && `跳过 ${cmd.skippedCount}`,
    cmd.totalCount !== undefined && `共 ${cmd.totalCount}`,
  ].filter(Boolean);
  return parts.length ? `${label} · ${parts.join(' / ')}` : `${label} · 部分照片未处理，请在电脑查看明细`;
}

/** 返回电脑已保存的审片结果。 */
export async function submitStudioReview(
  target: AlbaTarget,
  review: StudioReview,
  fetchImpl: FetchLike = fetch,
): Promise<GalleryFinishItem> {
  const data = await albaRequest<Record<string, unknown>>(target, '/api/studio/review', {
    method: 'POST', body: review, retryOn5xx: false, fetchImpl,
  });
  return normalizeGalleryItem(data, target.serverUrl);
}

/** 每次提交会生成新任务，网络中断时不能自动重发。 */
export function submitStudioCommand(
  target: AlbaTarget,
  command: StudioCommandRequest,
  fetchImpl: FetchLike = fetch,
): Promise<StudioCommand> {
  return albaRequest<Record<string, unknown>>(target, '/api/studio/command', {
    method: 'POST', body: command, retryOn5xx: false, fetchImpl,
  }).then(normalizeStudioCommand);
}

/** 返回最新的远程任务，最近下发的排在最前。 */
export function fetchStudioCommands(
  target: AlbaTarget,
  fetchImpl: FetchLike = fetch,
): Promise<StudioCommand[]> {
  return albaRequest<Array<Record<string, unknown>>>(target, '/api/studio/commands', { fetchImpl }).then((rows) =>
    (Array.isArray(rows) ? rows : []).map(normalizeStudioCommand),
  );
}
