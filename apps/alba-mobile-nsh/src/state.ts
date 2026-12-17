import {
  cleanup,
  effect,
  untracked,
  lifecycle,
  Picker,
  platform,
  signal,
  Storage,
  UrlScheme,
} from "nsh";
import { Haptics, isAvailable } from "nsh/mobile";
import { readFile, unlink } from "fs/promises";
import {
  analysis,
  api,
  carryAnalysis,
  exchange,
  keepNewerReview,
  normalize,
  ping,
  probe,
  reconcile,
  type Command,
  type Inspiration,
  type Meta,
  type Photo,
  type Receipt,
  type Session,
} from "./protocol";
import {
  settle as settleRow,
  change,
  deliver,
  enqueue,
  keyOf,
  latest,
  persistImage,
  queue,
  readImage,
  release,
  serverId,
  storeKey,
  type ImageRef,
  type Row,
} from "./queue";
import { lock, unlock, type Locked } from "./vault";
import { listen } from "../native/android/share";
import { camera, inbox } from "./mobile";

export const section = signal(0),
  day = signal(false),
  notice = signal(""),
  failure = signal(""),
  networkError = signal("");
export const session = signal<Session | null>(null),
  saved = signal<Locked | null>(null),
  online = signal(false);
export const address = signal(""),
  password = signal(""),
  code = signal(""),
  busy = signal(false);
export const library = signal<Inspiration[]>([]),
  photos = signal<Photo[]>([]),
  selected = signal(""),
  jobs = signal<Receipt[]>([]);
export const drafts = signal<ImageRef[]>([]),
  preview = signal(""),
  editing = signal<{ image: ImageRef; patch?: string; owner: string } | null>(null);
export const note = signal(""),
  tags = signal(""),
  preference = signal<Meta["sentiment"]>("like"),
  reviewing = signal(false),
  sending = signal(false);
export const activeId = () => (saved() ? serverId(saved()!) : "");
export const pending = () => latest(queue(), activeId());
export const photo = () => photos().find((p) => p.id === selected());
export function goto(i: number) {
  section.set(i);
  selected.set("");
  notice.set("");
  if (isAvailable) Haptics.selection();
}
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
export function report(e: unknown) {
  failure.set(message(e));
  if (isAvailable) Haptics.notification("error");
}
export async function run(fn: () => Promise<void>) {
  failure.set("");
  notice.set("");
  try {
    await fn();
  } catch (e) {
    report(e);
  }
}
export async function toggle() {
  await Storage.setItem("day", day() ? "0" : "1");
  day.set(!day());
}
function reset() {
  session.set(null);
  online.set(false);
  library.set([]);
  photos.set([]);
  selected.set("");
  jobs.set([]);
  networkError.set("");
  password.set("");
  code.set("");
}
export async function pair() {
  if (busy()) return;
  busy.set(true);
  try {
    const g = saved();
    const pass = password();
    if (pass.length < 8) throw Error("请设置至少 8 位解锁密码");
    const s = g
      ? { ...g, token: await unlock(g, pass) }
      : await exchange(normalize(address()), code(), platform.os);
    const stored = g ?? (await lock(s, s.token, pass));
    await Storage.setItem("computer", JSON.stringify(stored));
    saved.set(stored);
    address.set(s.base);
    password.set("");
    code.set("");
    session.set(s);
    notice.set("已连接 " + s.serverName);
    if (isAvailable) Haptics.notification("success");
    await sync(true);
  } finally {
    busy.set(false);
  }
}
export async function unpair() {
  if (busy()) return;
  await Storage.removeItem("computer");
  saved.set(null);
  reset();
  if (editing()) {
    editing.set(null);
    note.set("");
    tags.set("");
    preference.set("like");
    await showDraft();
  }
  notice.set("已解除配对。还没发出的照片仍留在手机上，重新连接原来的电脑后可以继续发送。");
}
export async function check() {
  const s = session();
  if (s) {
    try {
      await ping(s);
    } catch (e) {
      online.set(false);
      throw e;
    }
    if (session() !== s) return;
    online.set(true);
    networkError.set("");
    notice.set(s.serverName + " · 连接正常");
  } else {
    const h = await probe(normalize(address()));
    notice.set(h.serverName + " · 已找到电脑，输入配对码即可连接");
  }
}

let syncing = false,
  refreshAgain = false,
  ticks = 0;
export async function sync(full = false) {
  const s = session();
  if (!s) return;
  if (syncing) {
    refreshAgain ||= full;
    return;
  }
  syncing = true;
  try {
    const rows = latest(queue(), serverId(s));
    if (full || !online() || rows.length) {
      await ping(s);
      if (session() !== s) return;
      online.set(true);
    }
    for (const row of rows) {
      if (session() !== s || !pending().some((r) => keyOf(r) === keyOf(row))) continue;
      try {
        const ack = await deliver(s, row);
        await change((q) => settleRow(q, row));
        if (session() === s) {
          library.set([ack, ...library().filter((i) => i.id !== ack.id)]);
          const waiting = analysis(ack);
          if (waiting) notice.set((row.note || row.filename) + " · " + waiting);
        }
      } catch (err) {
        await change((q) => settleRow(q, row, message(err)));
        continue;
      }
      if (!row.patch) await discardUnused(row);
    }
    if (session() !== s) return;
    const before = jobs();
    const commands = await api.commands(s);
    if (session() !== s) return;
    if (jobs() === before) jobs.set(reconcile(before, commands));
    if (full || rows.length || ++ticks % 4 === 0) {
      const stamp = photos();
      const [items, images] = await Promise.all([api.library(s), api.photos(s)]);
      if (session() !== s) return;
      library.set(carryAnalysis(library(), items));
      if (photos() === stamp && !reviewing()) {
        photos.set(keepNewerReview(photos(), images));
        if (selected() && !photo()) selected.set("");
      }
    }
    networkError.set("");
    online.set(true);
  } catch (err) {
    if (session() === s) {
      online.set(false);
      networkError.set("同步失败 · " + message(err));
    }
  } finally {
    syncing = false;
    if (refreshAgain) {
      refreshAgain = false;
      void sync(true);
    }
  }
}

// 同一哈希的本地副本被草稿、编辑中的照片和未发队列共享。落盘与释放走同一条串行链，
// 释放前等草稿与发件箱写完再核对引用，避免同图再次接收与旧任务清理交错时误删新副本。
let imageChain: Promise<unknown> = Promise.resolve();
function withImages<T>(task: () => Promise<T>): Promise<T> {
  const next = imageChain.then(task);
  imageChain = next.catch(() => {
    /* returned to caller */
  });
  return next;
}
export function referenced(hash: string) {
  return (
    drafts().some((d) => d.content_sha === hash) ||
    editing()?.image.content_sha === hash ||
    queue().some((r) => !r.sent && !r.patch && r.content_sha === hash)
  );
}
function discardUnused(img: ImageRef) {
  return withImages(async () => {
    await draftWrite;
    await change((q) => q);
    if (!referenced(img.content_sha)) await release(img);
  });
}
export async function command(cmd: Command) {
  const s = session();
  if (!s) throw Error("请先到设备页解锁配对");
  if (sending()) return;
  sending.set(true);
  try {
    const ack = await api.send(s, cmd);
    if (session() !== s) return;
    jobs.set([ack, ...jobs().filter((j) => j.id !== ack.id)]);
    goto(1);
    notice.set("电脑已收到 · 可在下方查看进度");
    if (isAvailable) Haptics.notification("success");
  } catch (e) {
    throw Error(message(e) + " · 为避免重复修图，不会自动重发，请先看看任务列表里是否已经有这项任务");
  } finally {
    sending.set(false);
  }
}
export async function review(change: Partial<Pick<Photo, "rating" | "flag">>) {
  const s = session(),
    old = photo();
  if (!s || !old || reviewing()) return;
  const next = { ...old, ...change };
  const replace = (p: Photo) => {
    if (session() === s) photos.update((list) => list.map((x) => (x.id === old.id ? p : x)));
  };
  reviewing.set(true);
  replace(next);
  if (isAvailable) Haptics.selection();
  try {
    const ack = await api.review(s, next);
    if (ack.id !== old.id) throw Error("电脑返回了另一张照片");
    replace(ack);
  } catch (e) {
    replace(old);
    throw Error("没保存成功，已恢复原来的星级和标记 · " + message(e));
  } finally {
    reviewing.set(false);
  }
}

const imageRef = (r: ImageRef) => ({
  content_sha: r.content_sha,
  mime: r.mime,
  filename: r.filename,
  size: r.size,
});
let draftWrite = Promise.resolve();
function changeDrafts(update: (list: ImageRef[]) => ImageRef[]) {
  const save = draftWrite.then(async () => {
    const next = update(drafts());
    await Storage.setItem("drafts", JSON.stringify(next));
    drafts.set(next);
  });
  draftWrite = save.catch(() => {
    /* returned to caller */
  });
  return save;
}
async function showDraft() {
  const target = editing(),
    d = target?.image ?? drafts()[0];
  preview.set("");
  if (!d || target?.patch) return;
  const data = await readImage(d);
  if ((editing()?.image ?? drafts()[0]) === d) preview.set("data:" + d.mime + ";base64," + data);
}
async function receive(bytes: Uint8Array, name: string, mime: string) {
  await withImages(async () => {
    const img = await persistImage(bytes, name, mime);
    await changeDrafts((list) =>
      list.some((r) => r.content_sha === img.content_sha) ? list : [...list, img],
    );
  });
  goto(0);
  await showDraft();
}
export async function pick(take = false) {
  const files = take
    ? await camera()
    : await Picker.pickImages({
        multiple: true,
        limit: 16,
        maxDimension: 2560,
        quality: 0.9,
        format: "compatible",
      });
  for (const { file } of files)
    await receive(new Uint8Array(await file.arrayBuffer()), file.name, file.type || "image/jpeg");
}
async function receivePaths(paths: string[], owned = false) {
  const errors: string[] = [];
  for (const path of paths) {
    try {
      const name = path.split(/[\\/]/).pop()!;
      await receive(
        await readFile(path),
        name,
        /\.png$/i.test(name) ? "image/png" : /\.webp$/i.test(name) ? "image/webp" : "image/jpeg",
      );
      if (owned) await unlink(path);
    } catch (e) {
      errors.push(message(e));
    }
  }
  if (errors.length) throw Error(errors.join(" · "));
}
export async function edit(item: Row | Inspiration) {
  const pendingRow =
    "content_sha" in item ? item : pending().find((r) => r.content_sha === item.sha256);
  const image = pendingRow
    ? imageRef(pendingRow)
    : { content_sha: (item as Inspiration).sha256, filename: item.filename, size: 0, mime: "" };
  editing.set({
    image,
    patch: pendingRow ? pendingRow.patch : (item as Inspiration).id,
    owner: activeId(),
  });
  const m = pendingRow ?? item;
  note.set(m.note);
  tags.set(m.tags.join("，"));
  preference.set(m.sentiment);
  await showDraft();
}
export async function closeEdit() {
  editing.set(null);
  note.set("");
  tags.set("");
  preference.set("like");
  await showDraft();
}
export async function saveDraft() {
  if (busy()) return;
  const edit = editing(),
    img = edit?.image ?? drafts()[0];
  if (!img) throw Error("请先挑选一张照片");
  const id = edit?.owner ?? activeId();
  const m: Meta = {
    note: note().trim(),
    tags: [
      ...new Set(
        tags()
          .split(/[,，、\s]+/)
          .filter(Boolean),
      ),
    ],
    sentiment: preference(),
  };
  busy.set(true);
  try {
    await change((rows) => enqueue(rows, id, img, m, edit?.patch));
    if (!edit) await changeDrafts((list) => list.filter((d) => d.content_sha !== img.content_sha));
    await closeEdit();
    await discardUnused(img);
    notice.set(id ? "已保存 · 联网后自动同步" : "已保存到手机，配对后可发送");
    if (isAvailable) Haptics.notification("success");
    void sync(true);
  } finally {
    busy.set(false);
  }
}
export const recoverable = () =>
  queue().filter((r) => {
    const s = saved();
    if (!s || !r.server_id || r.sent || r.server_id === activeId()) return false;
    const [base, name] = JSON.parse(r.server_id);
    return s.base === base && s.serverName === name;
  });
export async function assign(row: Row) {
  const id = activeId();
  if (!id || (row.server_id && !recoverable().includes(row))) throw Error("请先重新配对原电脑");
  if (pending().some((r) => r.content_sha === row.content_sha))
    throw Error("这张照片有修改正在同步，完成后再恢复");
  await change((rows) =>
    enqueue(
      rows.filter((r) => keyOf(r) !== keyOf(row)),
      id,
      imageRef(row),
      { note: row.note, tags: row.tags, sentiment: row.sentiment },
      row.patch,
    ),
  );
  void sync(true);
}
export async function skip() {
  const img = drafts()[0];
  if (!img) return;
  await changeDrafts((list) => list.slice(1));
  await closeEdit();
  await discardUnused(img);
}
let importing = false;
async function drain() {
  if (importing) return;
  importing = true;
  try {
    await receivePaths(await inbox(), true);
  } finally {
    importing = false;
  }
}
export function start() {
  const ready = signal(false);
  const loaded = run(async () => {
    const g: Locked | null = JSON.parse((await Storage.getItem("computer")) ?? "null");
    saved.set(g);
    address.set(g?.base ?? "");
    day.set((await Storage.getItem("day")) === "1");
    queue.set(JSON.parse((await Storage.getItem(storeKey)) ?? "[]"));
    drafts.set(JSON.parse((await Storage.getItem("drafts")) ?? "[]"));
    ready.set(true);
    await showDraft();
  });
  cleanup(
    listen(
      (paths) =>
        void run(async () => {
          await loaded;
          await receivePaths(paths);
        }),
    ),
  );
  cleanup(
    UrlScheme.on("open", ({ url }) => {
      if (/^alba:\/\/share(?:[/?#]|$)/.test(url))
        void run(async () => {
          await loaded;
          if (new URL(url).searchParams.get("error")) throw Error("相机未能保存照片，请从相册选图");
          await drain();
        });
    }),
  );
  effect(() => {
    if (!ready() || lifecycle() !== "active") return;
    untracked(() => {
      void sync(true);
      void drain().catch(report);
    });
    const timer = setInterval(() => void sync(), 5000);
    return () => clearInterval(timer);
  });
}
