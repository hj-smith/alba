import type { Grant } from "./vault";

/**
 * 明文 HTTP 只用于这些局域网地址：本机回环、RFC 1918 私网、Tailscale CGNAT、IPv4/IPv6 链路本地、IPv6 ULA、
 * mDNS（.local）与只在局域网 DNS 里解析的名字（单段主机名如 darkroom、.lan、.home.arpa）。
 * 公网域名、公网 IPv4 与公网 IPv6 一律只走 HTTPS，没有开关能放宽。
 */
export function isPrivateHost(hostname: string) {
  const h = hostname.replace(/^\[|\]$/g, "").replace(/\.$/, "").toLowerCase();
  if (!h) return false;
  if (h === "localhost" || h.endsWith(".localhost") || /\.(local|lan|home\.arpa)$/.test(h)) return true;
  const v4 = /^(\d+)\.(\d+)\.(\d+)\.(\d+)$/.exec(h);
  if (v4) {
    const a = Number(v4[1]),
      b = Number(v4[2]);
    return (
      a === 127 ||
      a === 10 ||
      (a === 172 && b >= 16 && b <= 31) ||
      (a === 192 && b === 168) ||
      (a === 100 && b >= 64 && b <= 127) ||
      (a === 169 && b === 254)
    );
  }
  // ::1 回环、fc00::/7 ULA、fe80::/10 链路本地；其余 IPv6（如 2001:db8::1）都是公网
  if (h.includes(":")) return h === "::1" || /^f[cd]/.test(h) || /^fe[89ab]/.test(h);
  // 单段主机名（如 darkroom）只在局域网 DNS 中解析
  return !h.includes(".");
}
export function plainHttpBlocked(base: string) {
  const url = new URL(base);
  return url.protocol === "http:" && !isPrivateHost(url.hostname);
}
const httpsOnly = "为了保护隐私，通过公网连接电脑时仅支持加密连接（HTTPS）；同一局域网内可直接连接";
/** 未写协议时：本机与局域网补 http://，其余一律补 https://（含带端口的公网主机与裸公网 IPv6）。 */
export function normalize(input: string) {
  let value = input.trim();
  if (!value || /[\s\\?#@]/.test(value)) throw Error("请照抄电脑上显示的地址（不要带空格、?、# 或 @）");
  if (!value.includes("://")) {
    const host = value.split("/")[0]!;
    if (!host.startsWith("[") && host.split(":").length > 2)
      value = "[" + host + "]" + value.slice(host.length);
    let hostname = "";
    try {
      hostname = new URL("http://" + value).hostname;
    } catch {
      throw Error("电脑地址或端口号不对，请核对后再试");
    }
    value = (isPrivateHost(hostname) ? "http://" : "https://") + value;
  }
  if (!/^https?:\/\/[^/]/i.test(value)) throw Error("地址只能以 http:// 或 https:// 开头");
  const url = new URL(value);
  if (!url.hostname || url.port === "0" || url.username || url.password)
    throw Error("电脑地址或端口号不对，请核对后再试");
  if (plainHttpBlocked(url.href)) throw Error(httpsOnly);
  return url.href.replace(/\/+$/, "");
}

export const paths = {
  health: "/api/health",
  exchange: "/api/device-pair/exchange",
  ping: "/api/device-pair/ping",
  ingest: "/api/inspirations/ingest",
  library: "/api/inspirations",
  recent: "/api/gallery/recent",
  review: "/api/studio/review",
  command: "/api/studio/command",
  commands: "/api/studio/commands",
};

export type Session = Grant & { token: string };
export type Meta = {
  note: string;
  tags: string[];
  sentiment: "like" | "dislike" | "reference_only" | "love";
};
export type Recipe = Partial<
  Record<
    "exposure_ev" | "contrast" | "highlights" | "shadows" | "temperature_k" | "vibrance" | "saturation",
    number
  >
> & { mood?: string; summary?: string };
type WithRecipe = {
  extra?: { reversed_recipe?: Recipe };
  reversed_recipe?: Recipe;
  reversedRecipe?: Recipe;
};
export type Inspiration = WithRecipe &
  Meta & {
    id: string;
    sha256: string;
    filename: string;
    palette_hex: string[];
    style_card?: WithRecipe & { summary?: string; analyzer?: string };
    deduplicated?: boolean;
    llm_analysis_queued?: boolean;
    /** 已送达电脑，但电脑当前没有接入大模型分析，接上后才会分析。 */
    llm_analysis_deferred?: boolean;
  };
/** 灵感的分析进度。已有风格卡或配方即视为分析完成，不再显示等待。 */
export function analysis(item: Inspiration) {
  if (item.style_card?.summary || recipe(item)) return "";
  if (item.llm_analysis_deferred) return "已送达电脑，等待大模型分析";
  if (item.llm_analysis_queued) return "已送达电脑，大模型分析排队中";
  return "";
}
/** 列表刷新时 GET 不带回执字段，沿用上次回执里的分析进度，直到电脑返回风格卡。 */
export function carryAnalysis(previous: Inspiration[], incoming: Inspiration[]) {
  return incoming.map((next) => {
    const old = previous.find((p) => p.id === next.id);
    if (!old || next.llm_analysis_deferred !== undefined || next.llm_analysis_queued !== undefined)
      return next;
    if (!old.llm_analysis_deferred && !old.llm_analysis_queued) return next;
    return {
      ...next,
      llm_analysis_deferred: old.llm_analysis_deferred,
      llm_analysis_queued: old.llm_analysis_queued,
    };
  });
}
export type Photo = {
  id: string;
  filename: string;
  rating: number;
  flag: number;
  recipe_label?: string;
  finished_at: string;
  /** 服务端每次合并审片改动递增的修订号（旧服务端没有此字段）。 */
  revision?: number;
};
/** 刷新成片列表时，不让修订号更旧的服务端快照覆盖本机已确认的更新审片。 */
export function keepNewerReview(local: Photo[], incoming: Photo[]) {
  return incoming.map((next) => {
    const mine = local.find((p) => p.id === next.id);
    return mine?.revision !== undefined &&
      next.revision !== undefined &&
      mine.revision > next.revision
      ? { ...next, rating: mine.rating, flag: mine.flag, revision: mine.revision }
      : next;
  });
}
export const personas = {
  commercial: "通透交付",
  "film-art": "胶片艺术",
  editorial: "高对比纪实",
  sandbox: "大胆尝试",
};
export type Command =
  | { command: "redevelop" | "apply_inspiration"; targetId: string; prompt: string }
  | { command: "hetero_batch"; persona: keyof typeof personas; diversity: 0.2 | 0.55 | 0.85 };
export type Receipt = {
  id: string;
  command: Command["command"];
  status: string;
  resultSummary?: string;
  prompt?: string;
  updatedAt: string;
  extra?: Record<string, unknown>;
};
function pickCount(row: Receipt, keys: string[]) {
  for (const src of [row as unknown as Record<string, unknown>, row.extra ?? {}])
    for (const k of keys) {
      const v = src[k];
      if (v !== undefined && v !== null && v !== "" && Number.isFinite(Number(v))) return Number(v);
    }
}
/** 批量任务的成功、失败、总数，兼容 camelCase、snake_case 与桌面批修字段。 */
export function counts(row: Receipt) {
  return {
    ok: pickCount(row, ["succeededCount", "succeeded_count", "succeeded", "completedPhotos", "completed_photos", "doneCount", "done_count"]),
    failed: pickCount(row, ["failedCount", "failed_count", "failed", "failedPhotos", "failed_photos"]),
    skipped: pickCount(row, ["skippedCount", "skipped_count", "skipped"]),
    total: pickCount(row, ["totalCount", "total_count", "total", "totalPhotos", "total_photos"]),
  };
}
export const terminal = ["done", "failed", "partial_failed", "cancelled"];
export function status(row: Receipt) {
  const labels: Record<string, string> = {
    queued: "排队中",
    running: "执行中",
    paused: "已暂停",
    done: "已完成",
    failed: "失败",
    partial_failed: "部分失败",
    cancelled: "已取消",
  };
  let text = labels[row.status] ?? "未知状态 " + row.status;
  if (row.status === "partial_failed") {
    const n = counts(row);
    const parts = [
      n.ok !== undefined && "成功 " + n.ok,
      n.failed !== undefined && "失败 " + n.failed,
      !!n.skipped && "跳过 " + n.skipped,
      n.total !== undefined && "共 " + n.total,
    ].filter(Boolean);
    text += parts.length ? " · " + parts.join(" / ") : " · 部分照片未处理，请在电脑查看明细";
  }
  return (
    text +
    (row.resultSummary
      ? " · " + row.resultSummary
      : row.status === "failed"
        ? " · 电脑未返回原因"
        : "")
  );
}
// Rust restarts running jobs as queued. Completed receipts remain terminal.
export function reconcile(previous: Receipt[], incoming: Receipt[]) {
  return incoming.map((next) => {
    const old = previous.find((p) => p.id === next.id);
    return old && terminal.includes(old.status) && next.status !== old.status
      ? old
      : next;
  });
}
export function recipe(item: WithRecipe & { style_card?: WithRecipe; styleCard?: WithRecipe }) {
  for (const src of [item.style_card, item.styleCard, item]) {
    const value = src?.extra?.reversed_recipe ?? src?.reversed_recipe ?? src?.reversedRecipe;
    if (value && typeof value === "object" && !Array.isArray(value)) return value;
  }
}
export function exchangeBody(code: string, platform: string) {
  if (!/^\d{6}$/.test(code)) throw Error("请输入 6 位数字配对码");
  return { code, deviceName: "Alba · " + platform, platform };
}
export function ingestBody(meta: Meta, filename: string, image: string) {
  return {
    image,
    filename,
    source_app: "Alba NSH",
    note: meta.note,
    tags: meta.tags,
    sentiment: meta.sentiment,
    trigger_llm_analysis: true,
  };
}
export function thumb(kind: "gallery" | "inspirations", id: string) {
  return "/api/" + kind + "/" + encodeURIComponent(id) + "/thumb";
}
type Target = { base: string; token?: string };
/** 把电脑端返回的错误换成人话；状态码留在括号里，方便对照电脑端记录。 */
function explain(status: number, detail: string) {
  if (status === 401) return "连接凭证已失效，请到“设备”页解除配对后重新连接";
  if (status === 403)
    return "当前手机为“仅浏览”权限，如需评分或批量修图，请在电脑端“连接手机”中开启完整权限";
  if (status === 409) return "电脑端已有更新的改动，已为你保留电脑上的最新版本";
  const head = status >= 500 ? "电脑端暂时出了点问题，请稍后再试" : "电脑端没有接受这次操作";
  return head + "（代码 " + status + "）" + (detail ? " · " + detail : "");
}
async function request<T>(
  server: Target,
  path: string,
  body?: object,
  binary = false,
  method = body ? "POST" : "GET",
): Promise<T> {
  if (plainHttpBlocked(server.base)) throw Error(httpsOnly);
  const headers: Record<string, string> = { Accept: binary ? "image/*" : "application/json" };
  if (server.token) headers.Authorization = "Bearer " + server.token;
  if (body) headers["Content-Type"] = "application/json";
  const ctrl = new AbortController(),
    timer = setTimeout(() => ctrl.abort(), path === paths.ingest ? 45000 : 12000);
  try {
    const r = await fetch(server.base + path, {
      method,
      headers,
      body: body ? JSON.stringify(body) : undefined,
      redirect: "error",
      signal: ctrl.signal,
      cache: "no-store",
    });
    if (!r.ok) throw Error(explain(r.status, (await r.text()).slice(0, 240)));
    if (binary) return URL.createObjectURL(await r.blob()) as T;
    return (await r.json()) as T;
  } finally {
    clearTimeout(timer);
  }
}
export async function probe(base: string) {
  const info = await request<{ app: string; ok: boolean; serverName: string; protocolVersion: string }>(
    { base },
    paths.health,
  );
  if (!info.ok || info.app !== "alba" || info.protocolVersion !== "0.1")
    throw Error("这个地址上没有找到 Alba 电脑端，请核对地址和端口");
  return info;
}
export async function exchange(base: string, code: string, os: string): Promise<Session> {
  const body = exchangeBody(code, os);
  await probe(base);
  const g = await request<Session & { ok: boolean }>({ base }, paths.exchange, body);
  if (!g.ok || !g.token || !g.deviceId || !g.serverName || g.protocolVersion !== "0.1")
    throw Error("电脑端返回的配对信息不完整，请在电脑上重新生成配对码再试");
  return {
    base,
    deviceId: g.deviceId,
    serverName: g.serverName,
    protocolVersion: g.protocolVersion,
    token: g.token,
  };
}
export async function ping(s: Session) {
  const r = await request<{ ok: boolean; deviceId: string; serverName: string }>(s, paths.ping);
  if (!r.ok || r.deviceId !== s.deviceId || r.serverName !== s.serverName)
    throw Error("这个地址上的电脑已经换了，请重新配对");
}
export const api = {
  photos: (s: Session) => request<Photo[]>(s, paths.recent),
  library: (s: Session) => request<Inspiration[]>(s, paths.library),
  commands: (s: Session) => request<Receipt[]>(s, paths.commands),
  send: (s: Session, cmd: Command) => request<Receipt>(s, paths.command, cmd),
  review: (s: Session, p: Photo) =>
    request<Photo>(s, paths.review, {
      entryId: p.id,
      rating: p.rating,
      flag: p.flag,
      // 本机这张照片所基于的服务端修订号；旧服务端忽略此字段
      ...(p.revision === undefined ? {} : { expectedRevision: p.revision }),
    }),
  ingest: (s: Session, body: ReturnType<typeof ingestBody>) =>
    request<Inspiration>(s, paths.ingest, body),
  edit: (s: Session, id: string, m: Meta) =>
    request<Inspiration>(s, paths.library + "/" + encodeURIComponent(id), m, false, "PATCH"),
  thumb: (s: Session, path: string) => request<string>(s, path, undefined, true),
};
