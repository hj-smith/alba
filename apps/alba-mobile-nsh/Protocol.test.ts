import { expect, test } from "nsh/test";
import {
  normalize,
  exchangeBody,
  ingestBody,
  recipe,
  reconcile,
  status,
  thumb,
  paths,
  analysis,
  carryAnalysis,
  keepNewerReview,
  isPrivateHost,
  plainHttpBlocked,
  type Inspiration,
  type Photo,
  type Receipt,
} from "./src/protocol";
import { enqueue, keyOf, latest, settle, sha, serverId } from "./src/queue";
import { Buffer } from "buffer";
const sha256 = sha(Buffer.from("abc"));
const a = serverId({ base: "https://a", serverName: "暗房", deviceId: "1" }),
  b = serverId({ base: "https://b", serverName: "暗房", deviceId: "2" });
const img = { content_sha: sha256, filename: "a.jpg", size: 3, mime: "image/jpeg" };
const meta = { note: "蓝调", tags: ["阴影"], sentiment: "like" as const };

test("局域网、IPv6、Tailscale 与反代子路径", () => {
  expect(normalize(" 192.168.1.5:10001/ ")).toBe("http://192.168.1.5:10001");
  expect(normalize("100.101.3.6:8080")).toBe("http://100.101.3.6:8080");
  expect(normalize("darkroom.lab.ts.net/alba/")).toBe("https://darkroom.lab.ts.net/alba");
  expect(normalize("https://PC.local:443/alba///")).toBe("https://pc.local/alba");
  expect(normalize("fd00::1")).toBe("http://[fd00::1]");
  expect(normalize("[::1]:9000")).toBe("http://[::1]:9000");
});
test("地址不能夹带凭据、查询串、片段或无效端口", () => {
  for (const v of [
    "",
    "file:///tmp",
    "ftp://x",
    "https://user:pass@host",
    "http://",
    "http://pc:0",
    "pc:99999",
    "a b",
    "a#b",
    "pc?token=x",
    "http://999.999.999.999",
  ])
    expect(() => normalize(v)).toThrow();
});
test("配对码保留前导零，严格 6 位", () => {
  expect(exchangeBody("000001", "android")).toEqual({
    code: "000001",
    deviceName: "Alba · android",
    platform: "android",
  });
  for (const v of ["12345", "1234567", "12 456", "abcdef"])
    expect(() => exchangeBody(v, "ios")).toThrow();
});
test("Rust JSON ingest 使用 image 和扁平元数据，缩略图限制在当前服务器", () => {
  expect(ingestBody(meta, img.filename, "YWJj")).toEqual({
    image: "YWJj",
    filename: "a.jpg",
    note: "蓝调",
    tags: ["阴影"],
    sentiment: "like",
    source_app: "Alba NSH",
    trigger_llm_analysis: true,
  });
  expect(paths.ping).toBe("/api/device-pair/ping");
  expect(thumb("gallery", "a/b")).toBe("/api/gallery/a%2Fb/thumb");
  expect(thumb("inspirations", "abc")).toBe("/api/inspirations/abc/thumb");
});
test("SHA256 已知向量，重复入队与改备注重排，旧回执不能误删", () => {
  expect(sha256).toBe("ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  const first = enqueue([], a, img, meta);
  expect(enqueue(first, a, img, meta)).toBe(first);
  const edit = enqueue(first, a, img, { ...meta, note: "暖色" });
  expect(edit).toHaveLength(1);
  expect(JSON.parse(keyOf(edit[0]))).toEqual([a, sha256, 2]);
  expect(latest(settle(edit, first[0]), a)[0].note).toBe("暖色");
});
test("换服、失败留存、重启恢复、重试成功与再次编辑", () => {
  expect(a).not.toBe(serverId({ base: "https://a", serverName: "暗房", deviceId: "3" }));
  const rows = enqueue(enqueue([], a, img, meta), b, img, meta);
  const failed = settle(rows, rows[0], "离线");
  const restart = JSON.parse(JSON.stringify(failed));
  expect(latest(restart, a)[0].error).toBe("离线");
  expect(latest(restart, b)[0].error).toBeUndefined();
  const done = settle(restart, rows[0]);
  expect(latest(done, a)).toHaveLength(0);
  expect(latest(done, b)).toHaveLength(1);
  expect(enqueue(done, a, img, meta)).toBe(done);
  const changed = enqueue(done, a, img, { ...meta, tags: [] }, "remote");
  expect(latest(changed, a)[0]).toMatchObject({ meta_version: 2, patch: "remote", tags: [] });
});
test("兼容扁平、嵌套与 camelCase 配方，保留零值", () => {
  const r = { exposure_ev: 0, saturation: -0.13, temperature_k: 5300 };
  for (const item of [
    { extra: { reversed_recipe: r } },
    { reversed_recipe: r },
    { reversedRecipe: r },
    { style_card: { extra: { reversed_recipe: r } } },
    { style_card: { reversed_recipe: r } },
    { styleCard: { reversedRecipe: r } },
  ])
    expect(recipe(item)).toEqual(r);
  expect(recipe({})).toBeUndefined();
});
test("命令回执允许重启后重新排队，终态不受迟到消息影响", () => {
  const job = (status: string): Receipt => ({
    id: "j",
    command: "redevelop",
    status,
    updatedAt: "now",
  });
  const q = [job("queued")],
    run = [job("running")],
    done = [job("done")],
    fail = [job("failed")];
  expect(reconcile(q, run)).toEqual(run);
  expect(reconcile(run, q)).toEqual(q);
  expect(reconcile(run, done)).toEqual(done);
  expect(reconcile(run, fail)).toEqual(fail);
  expect(reconcile(done, q)).toEqual(done);
  expect(reconcile(fail, run)).toEqual(fail);
  expect(status({ ...fail[0], resultSummary: "无法读取 RAW" })).toBe("失败 · 无法读取 RAW");
  expect(status(job("new"))).toContain("未知状态");
});
test("公网主机默认补 HTTPS，带端口也一样；私网与本机补 HTTP", () => {
  expect(normalize("example.com:8787")).toBe("https://example.com:8787");
  expect(normalize("photo.example.com/alba/")).toBe("https://photo.example.com/alba");
  expect(normalize("8.8.8.8:8787")).toBe("https://8.8.8.8:8787");
  expect(normalize("172.32.0.1:8787")).toBe("https://172.32.0.1:8787");
  expect(normalize("localhost:8787")).toBe("http://localhost:8787");
  expect(normalize("127.0.0.1:8787")).toBe("http://127.0.0.1:8787");
  expect(normalize("10.0.2.2:8787")).toBe("http://10.0.2.2:8787");
  expect(normalize("172.20.1.2:8787")).toBe("http://172.20.1.2:8787");
  expect(normalize("192.168.31.7")).toBe("http://192.168.31.7");
  expect(normalize("studio.local:8787")).toBe("http://studio.local:8787");
  expect(normalize("darkroom:8787")).toBe("http://darkroom:8787");
  expect(normalize("[::1]")).toBe("http://[::1]");
  expect(normalize("::1")).toBe("http://[::1]");
  expect(normalize("fd7a:115c:a1e0::1")).toBe("http://[fd7a:115c:a1e0::1]");
  expect(normalize("fe80::1")).toBe("http://[fe80::1]");
  expect(normalize("2001:db8::5")).toBe("https://[2001:db8::5]");
  expect(normalize("2001:db8::1")).toBe("https://[2001:db8::1]");
  expect(normalize("[2001:db8::1]:8787/alba/")).toBe("https://[2001:db8::1]:8787/alba");
});
test("明文 HTTP 只放行局域网地址，公网域名、公网 IPv4/IPv6 一律拦下", () => {
  for (const pub of ["http://example.com:8787", "http://nas.example.com/alba", "http://8.8.8.8", "http://172.32.0.1:8787",
    "http://100.128.0.1", "http://[2001:db8::1]:8787"]) {
    expect(() => normalize(pub)).toThrow("仅支持加密连接（HTTPS）");
    expect(plainHttpBlocked(pub)).toBe(true);
    expect(plainHttpBlocked(pub.replace("http:", "https:"))).toBe(false);
  }
  for (const lan of ["http://localhost:8787", "http://127.0.0.1:8787", "http://[::1]:8787", "http://10.0.0.8",
    "http://172.16.0.1", "http://172.31.9.9", "http://192.168.1.5:8787", "http://100.64.0.1", "http://100.127.1.1",
    "http://studio.local:8787", "http://[fd7a::1]", "http://[fe80::1]", "http://darkroom:8787", "http://nas.lan"]) {
    expect(normalize(lan)).toBe(lan);
    expect(plainHttpBlocked(lan)).toBe(false);
  }
  for (const h of ["127.0.0.1", "10.1.2.3", "172.16.0.1", "172.31.255.255", "192.168.0.1", "100.64.0.1", "100.127.0.1",
    "::1", "[::1]", "fd7a::1", "fc00::1", "[fe80::1]", "studio.local", "localhost", "darkroom", "x.home.arpa"])
    expect(isPrivateHost(h)).toBe(true);
  for (const h of ["172.15.0.1", "172.32.0.1", "100.63.0.1", "100.128.0.1", "11.0.0.1", "8.8.8.8", "example.com",
    "nas.example.com", "2001:db8::1", "[2001:db8::1]", "2606:4700::1111"])
    expect(isPrivateHost(h)).toBe(false);
});
const inspiration = (extra: Partial<Inspiration>): Inspiration => ({
  id: "i1",
  sha256,
  filename: "a.jpg",
  palette_hex: [],
  ...meta,
  ...extra,
});
test("分析已推迟时显示等待，不误报完成；刷新列表沿用回执状态直到风格卡返回", () => {
  const deferred = inspiration({ llm_analysis_queued: false, llm_analysis_deferred: true });
  expect(analysis(deferred)).toBe("已送达电脑，等待大模型分析");
  expect(analysis(inspiration({ llm_analysis_queued: true }))).toContain("排队");
  expect(analysis(inspiration({}))).toBe("");
  const listed = inspiration({});
  expect(analysis(carryAnalysis([deferred], [listed])[0])).toBe("已送达电脑，等待大模型分析");
  const analysed = inspiration({ style_card: { summary: "低反差暖调" } });
  expect(analysis(carryAnalysis([deferred], [analysed])[0])).toBe("");
});
test("部分失败带成功/失败计数，不显示成全部完成，且视为终态", () => {
  const job = (status: string, extra: Partial<Receipt> = {}): Receipt => ({
    id: "b",
    command: "hetero_batch",
    status,
    updatedAt: "now",
    ...extra,
  });
  const partial = job("partial_failed", { extra: { succeededCount: 8, failedCount: 2, totalCount: 10 } });
  expect(status(partial)).toBe("部分失败 · 成功 8 / 失败 2 / 共 10");
  expect(status(partial)).not.toContain("已完成");
  expect(status(job("partial_failed", { succeeded_count: 3, failed_count: 1 } as Partial<Receipt>))).toBe(
    "部分失败 · 成功 3 / 失败 1",
  );
  expect(status(job("partial_failed"))).toContain("部分照片未处理");
  expect(
    status(job("partial_failed", { succeeded_count: 7, failed_count: 1, skipped_count: 2 } as Partial<Receipt>)),
  ).toBe("部分失败 · 成功 7 / 失败 1 / 跳过 2");
  expect(reconcile([partial], [job("queued")])).toEqual([partial]);
});
test("审片修订号：更旧的服务端快照不覆盖本机已确认的新评分", () => {
  const photo = (rating: number, revision?: number): Photo => ({
    id: "p",
    filename: "p.jpg",
    rating,
    flag: 0,
    finished_at: "t",
    revision,
  });
  expect(keepNewerReview([photo(5, 3)], [photo(1, 2)])[0]).toMatchObject({ rating: 5, revision: 3 });
  expect(keepNewerReview([photo(5, 3)], [photo(2, 4)])[0]).toMatchObject({ rating: 2, revision: 4 });
  expect(keepNewerReview([photo(5)], [photo(2)])[0].rating).toBe(2);
});
