import { open, test, expect } from "nsh/test";
import { Buffer } from "buffer";
import { sha } from "./src/queue";

const base = "http://home:8317";
const png = Buffer.from(
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=",
  "base64",
);
const grant = {
  ok: true,
  serverName: "家中暗房",
  protocolVersion: "0.1",
  deviceId: "abcd",
  token: "private-bearer",
};
const photo = {
  id: "p42",
  rating: 3,
  flag: 0,
  filename: "海边.jpg",
  finished_at: "2026",
  recipe_label: "胶片",
  revision: 7,
};
const network = {
  [base + "/api/health"]: { body: { ...grant, app: "alba" } },
  ["POST " + base + "/api/device-pair/exchange"]: { body: grant },
  [base + "/api/device-pair/ping"]: { body: grant },
  [base + "/api/studio/commands"]: { body: [] },
  [base + "/api/inspirations"]: { body: [] },
  [base + "/api/gallery/recent"]: { body: [photo] },
  [base + "/api/gallery/p42/thumb"]: { body: "thumb" },
  ["POST " + base + "/api/studio/review"]: { status: 500, body: "磁盘只读" },
  ["POST " + base + "/api/studio/command"]: {
    body: { id: "job", command: "redevelop", status: "queued" },
  },
};
async function paired(routes: import("nsh/test").OpenOptions["network"] = network) {
  const a = await open("./App.tsx", { platform: "windows", height: 1200, network: routes, clock: {} });
  await a.press("connect");
  await a.type("address", "home:8317");
  await a.type("code", "023456");
  await a.type("pass", "abcdefgh");
  await a.press("配对");
  await a.waitFor("在线 · 刷新");
  return a;
}
test("手机首屏与连接入口", async () => {
  const a = await open("./App.tsx", { platform: "android" });
  expect(a.texts()).toContain("从相册选图");
  await a.press("拍照");
  expect(a.openedUrls()).toEqual(["alba-camera://capture"]);
  await a.press("connect");
  expect(a.texts()).toContain("连接电脑");
  await a.press("切换至日间中性灰");
  expect(a.storage().day).toBe("1");
});
test("配对请求与授权、缩略图、失败回滚、遥控重算", async () => {
  const a = await paired();
  const pair = a.requests().find((r) => r.url.endsWith("/exchange"))!;
  expect(JSON.parse(pair.body!)).toEqual({
    code: "023456",
    platform: "windows",
    deviceName: "Alba · windows",
  });
  expect(JSON.stringify(a.storage())).not.toContain(grant.token);
  await a.press("审片");
  await a.press("photo-p42");
  await a.press("5 星");
  await a.waitUntil(() => a.texts().some((t) => t.includes("已恢复")));
  expect(a.texts().filter((t) => t === "★")).toHaveLength(3);
  await a.press("压高光提暗部");
  await a.press("重算这张照片");
  const requests = a.requests();
  const preview = requests.find((r) => r.url.endsWith("/gallery/p42/thumb"))!;
  expect(Object.values(preview.headers)).toContain("Bearer " + grant.token);
  expect(JSON.parse(requests.find((r) => r.url.endsWith("/review"))!.body!)).toEqual({
    entryId: "p42",
    rating: 5,
    flag: 0,
    expectedRevision: 7,
  });
  expect(JSON.parse(requests.find((r) => r.url.endsWith("/command"))!.body!)).toEqual({
    command: "redevelop",
    targetId: "p42",
    prompt: "压高光提暗部",
  });
});
test("通过系统选图后离线保存原图、标签与偏好", async () => {
  const a = await open("./App.tsx", { platform: "ios", height: 1250 });
  a.onPick(() => [{ name: "海边.png", data: png, type: "image/png" }]);
  await a.press("从相册选图");
  await a.waitFor("note");
  await a.type("note", "想保留阴影");
  await a.type("tags", "海边，海边、盛夏");
  await a.press("避雷");
  await a.press("存入灵感库");
  await a.waitFor("想保留阴影");
  const [r] = JSON.parse(a.storage()["outbox.v1"]);
  expect(r).toMatchObject({
    server_id: "",
    meta_version: 1,
    note: "想保留阴影",
    sentiment: "dislike",
    tags: ["海边", "盛夏"],
  });
  expect(r.content_sha).toBe(sha(png));
});

const item = {
  id: sha(png),
  sha256: sha(png),
  note: "日落",
  tags: ["海"],
  sentiment: "like",
  filename: "海.png",
  palette_hex: ["#000000", "#202020", "#404040", "#808080", "#FFFFFF"],
  style_card: {
    analyzer: "vision",
    summary: "金色光影",
    reversed_recipe: { exposure_ev: 0.3, contrast: 0.12, temperature_k: 5300 },
  },
};

test("批修风格、幅度与配方套用命令严格按 Rust 字段发送", async () => {
  const a = await paired({
    ...network,
    [base + "/api/inspirations"]: { body: [item] },
    [base + "/api/inspirations/*/thumb"]: { body: "thumb" },
  });
  await a.press("审片");
  await a.press("批量修图");
  await a.press("胶片艺术");
  await a.press("多变 85%");
  await a.press("开始批量精修");
  await a.press("灵感");
  await a.waitFor("调色参数方案");
  expect(a.texts()).toContain("金色光影");
  await a.press("在电脑上套用这套调色");
  expect(
    a
      .requests()
      .filter((r) => r.url.endsWith("/command"))
      .map((r) => JSON.parse(r.body!)),
  ).toEqual([
    { command: "hetero_batch", persona: "film-art", diversity: 0.85 },
    { command: "apply_inspiration", targetId: item.id, prompt: "" },
  ]);
});
test("失败保留、重试、确认 SHA 后清理图片、配对解除", async () => {
  let attempts = 0;
  const a = await paired({
    ...network,
    ["POST " + base + "/api/inspirations/ingest"]: () =>
      ++attempts === 1
        ? { status: 503, body: "电脑忙" }
        : { body: { ...item, deduplicated: false, llm_analysis_queued: true } },
  });
  a.onPick(() => [{ name: "海.png", data: png, type: "image/png" }]);
  await a.press("灵感");
  await a.press("从相册选图");
  await a.waitFor("note");
  await a.type("note", "日落");
  await a.type("tags", "海");
  await a.press("存入灵感库");
  const row = () => JSON.parse(a.storage()["outbox.v1"] ?? "[]")[0];
  await a.waitUntil(() => !!row()?.error);
  expect(row().error).toContain("503");
  expect(a.storage()["image." + item.sha256]).toBe(png.toString("base64"));
  await a.clock!.fastForward(5100);
  await a.waitUntil(() => !!row()?.sent);
  const req = a.requests().filter((r) => r.url.endsWith("/ingest"));
  expect(req).toHaveLength(2);
  expect(JSON.parse(req[1].body!)).toEqual({
    image: png.toString("base64"),
    filename: "海.png",
    source_app: "Alba NSH",
    note: "日落",
    tags: ["海"],
    sentiment: "like",
    trigger_llm_analysis: true,
  });
  expect(a.storage()["image." + item.sha256]).toBeUndefined();
  await a.press("设备");
  await a.press("解除配对");
  expect(a.storage().computer).toBeUndefined();
  expect(row().sent).toBe(true);
});
test("拒绝对非 Alba 服务发送配对码", async () => {
  const a = await open("./App.tsx", {
    platform: "windows",
    network: { [base + "/api/health"]: { body: { ok: true, app: "other", protocolVersion: "0.1" } } },
  });
  await a.press("connect");
  await a.type("address", "home:8317");
  await a.type("code", "023456");
  await a.type("pass", "abcdefgh");
  await a.press("配对");
  expect(a.requests()).toHaveLength(1);
  expect(a.texts().join(" ")).toContain("没有找到 Alba");
});

test("轮询显示排队、运行、失败原因，提交断网时禁止自动重发", async () => {
  let tick = 0;
  const a = await paired({
    ...network,
    [base + "/api/studio/commands"]: () => {
      const status = ["queued", "running", "failed"][Math.min(tick++, 2)];
      return {
        body: [
          {
            id: "j",
            command: "redevelop",
            status,
            resultSummary: status === "failed" ? "磁盘已满" : undefined,
          },
        ],
      };
    },
    ["POST " + base + "/api/studio/command"]: { error: "offline" },
  });
  await a.press("审片");
  expect(a.texts().join(" ")).toContain("排队中");
  await a.clock!.fastForward(5100);
  expect(a.texts().join(" ")).toContain("执行中");
  await a.clock!.fastForward(5100);
  expect(a.texts().join(" ")).toContain("失败 · 磁盘已满");
  await a.press("批量修图");
  await a.press("开始批量精修");
  await a.clock!.fastForward(30000);
  expect(a.requests().filter((r) => r.url.endsWith("/command"))).toHaveLength(1);
  expect(a.texts().join(" ")).toContain("不会自动重发");
});
test("云端改备注走 PATCH，保留标签与偏好", async () => {
  const a = await paired({
    ...network,
    [base + "/api/inspirations"]: { body: [item] },
    [base + "/api/inspirations/*/thumb"]: { body: "thumb" },
    ["PATCH " + base + "/api/inspirations/" + item.id]: { body: { ...item, note: "日落余晖" } },
  });
  await a.press("灵感");
  await a.press("改备注");
  await a.type("note", "余晖");
  await a.press("保存修改");
  await a.waitUntil(() => a.requests().some((r) => r.method === "PATCH"));
  expect(JSON.parse(a.requests().find((r) => r.method === "PATCH")!.body!)).toEqual({
    note: "日落余晖",
    tags: ["海"],
    sentiment: "like",
  });
  expect(a.requests().some((r) => r.url.endsWith("/ingest"))).toBe(false);
});

test("重启仅凭本机口令解锁，不重复交换一次性配对码", async () => {
  const first = await paired();
  const app = await open("./App.tsx", { platform: "android", storage: first.storage(), network });
  await app.press("connect");
  expect(app.texts().join(" ")).toContain("等待解锁");
  await app.type("pass", "abcdefgh");
  await app.press("解锁");
  await app.waitFor("在线 · 刷新");
  expect(app.requests().some((r) => r.url.endsWith("/exchange"))).toBe(false);
  const ping = app.requests().find((r) => r.url.endsWith("/device-pair/ping"))!;
  expect(Object.values(ping.headers)).toContain("Bearer " + grant.token);
});

test("留用、淘汰与撤销旗标以电脑回执为准", async () => {
  const a = await paired({
    ...network,
    ["POST " + base + "/api/studio/review"]: (r) => ({
      body: { ...photo, flag: JSON.parse(r.body!).flag },
    }),
  });
  await a.press("审片");
  await a.press("photo-p42");
  await a.press("留用");
  await a.press("淘汰");
  await a.press("淘汰");
  expect(
    a
      .requests()
      .filter((r) => r.url.endsWith("/review"))
      .map((r) => JSON.parse(r.body!).flag),
  ).toEqual([1, -1, 0]);
});
test("同图再分享后旧任务送达不删新草稿的副本；分析推迟显示等待；部分失败显示计数", async () => {
  let ready = false;
  const a = await paired({
    ...network,
    ["POST " + base + "/api/inspirations/ingest"]: () =>
      ready
        ? {
            body: {
              ...item,
              style_card: undefined,
              deduplicated: false,
              llm_analysis_queued: false,
              llm_analysis_deferred: true,
            },
          }
        : { status: 503, body: "电脑忙" },
    [base + "/api/studio/commands"]: {
      body: [
        {
          id: "b",
          command: "hetero_batch",
          status: "partial_failed",
          succeededCount: 8,
          failedCount: 2,
          totalCount: 10,
        },
      ],
    },
  });
  a.onPick(() => [{ name: "海.png", data: png, type: "image/png" }]);
  await a.press("灵感");
  await a.press("从相册选图");
  await a.waitFor("note");
  await a.type("note", "日落");
  await a.press("存入灵感库");
  const row = () => JSON.parse(a.storage()["outbox.v1"] ?? "[]")[0];
  await a.waitUntil(() => !!row()?.error);
  await a.press("从相册选图");
  await a.waitFor("note");
  ready = true;
  await a.clock!.fastForward(5100);
  await a.waitUntil(() => !!row()?.sent);
  expect(a.storage()["image." + item.sha256]).toBe(png.toString("base64"));
  await a.waitUntil(() => a.texts().join(" ").includes("已送达电脑，等待大模型分析"));
  expect(a.texts().join(" ")).not.toContain("已完成");
  await a.press("审片");
  expect(a.texts().join(" ")).toContain("部分失败 · 成功 8 / 失败 2 / 共 10");
});
test("公网明文地址始终被拦下，局域网明文地址直接放行", async () => {
  const probe = async (url: string) => {
    const a = await open("./App.tsx", {
      platform: "android",
      height: 1400,
      network: { ...network, [url + "/api/health"]: { body: { ...grant, app: "alba" } } },
    });
    await a.press("connect");
    await a.type("address", url);
    await a.press("测试连接");
    return a;
  };
  for (const url of ["http://nas.example.com:8317", "http://8.8.8.8:8317", "http://[2001:db8::1]:8317"]) {
    const a = await probe(url);
    await a.waitUntil(() => a.texts().some((t) => t.includes("仅支持加密连接（HTTPS）")));
    expect(a.requests()).toHaveLength(0);
    expect(a.texts().some((t) => t.includes("允许局域网明文 HTTP"))).toBe(false);
  }
  const lan = await probe("http://home:8317");
  await lan.waitUntil(() => lan.texts().some((t) => t.includes("已找到电脑")));
});
