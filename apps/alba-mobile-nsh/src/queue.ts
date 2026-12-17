import { createHash } from "crypto";
import { Buffer } from "buffer";
import { readFile, writeFile, exists, unlink } from "fs/promises";
import process from "process";
import { Storage, signal } from "nsh";
import { api, ingestBody, type Meta, type Session } from "./protocol";

export type ImageRef = { content_sha: string; filename: string; size: number; mime: string };
export type Row = ImageRef &
  Meta & { server_id: string; meta_version: number; error?: string; sent?: boolean; patch?: string };
export const queue = signal<Row[]>([]);
export const keyOf = (r: Row) => JSON.stringify([r.server_id, r.content_sha, r.meta_version]);
export const serverId = (s: { base: string; serverName: string; deviceId: string }) =>
  JSON.stringify([s.base, s.serverName, s.deviceId]);
export const sha = (bytes: Uint8Array) => createHash("sha256").update(bytes).digest("hex");
export const latest = (rows: Row[], id: string) => rows.filter((r) => r.server_id === id && !r.sent);
export function enqueue(
  rows: Row[],
  server_id: string,
  image: ImageRef,
  meta: Meta,
  patch?: string,
): Row[] {
  const old = rows.find((r) => r.server_id === server_id && r.content_sha === image.content_sha);
  if (
    old &&
    old.note === meta.note &&
    old.sentiment === meta.sentiment &&
    JSON.stringify(old.tags) === JSON.stringify(meta.tags)
  )
    return rows;
  const row = {
    content_sha: image.content_sha,
    filename: image.filename,
    size: image.size,
    mime: image.mime,
    ...meta,
    server_id,
    meta_version: (old?.meta_version ?? 0) + 1,
    patch,
  };
  return [...rows.filter((r) => r !== old), row];
}
// A response for an earlier edit cannot acknowledge its replacement.
export function settle(rows: Row[], item: Row, error?: string) {
  return rows.map((r) => (keyOf(r) === keyOf(item) ? { ...r, sent: !error, error } : r));
}
// Embedded hosts may provide Storage but no private filesystem.
const hasFiles = process.dataDir !== null;
const chunk = 4 * 1024 * 1024;
function path(hash: string, n: number) {
  return "alba-" + hash + "-" + n + ".bin";
}
export async function persistImage(
  bytes: Uint8Array,
  filename: string,
  mime: string,
): Promise<ImageRef> {
  if (!bytes.length || bytes.length > 32 * 1024 * 1024) throw Error("照片是空的，或超过 32 MB");
  const content_sha = sha(bytes);
  if (!hasFiles) await Storage.setItem("image." + content_sha, Buffer.from(bytes).toString("base64"));
  else
    for (let offset = 0; offset < bytes.length; offset += chunk)
      await writeFile(path(content_sha, offset), bytes.subarray(offset, offset + chunk));
  return { content_sha, size: bytes.length, filename, mime };
}
export async function readImage(img: ImageRef) {
  const bytes = hasFiles
    ? Buffer.alloc(img.size)
    : Buffer.from((await Storage.getItem("image." + img.content_sha)) ?? "", "base64");
  if (hasFiles)
    for (let offset = 0; offset < img.size; offset += chunk)
      bytes.set(await readFile(path(img.content_sha, offset)), offset);
  if (sha(bytes) !== img.content_sha) throw Error("手机上暂存的照片已损坏，请重新选图");
  return bytes.toString("base64");
}
export async function release(img: ImageRef) {
  if (!hasFiles) return Storage.removeItem("image." + img.content_sha);
  for (let offset = 0; offset < img.size; offset += chunk) {
    const file = path(img.content_sha, offset);
    if (await exists(file)) await unlink(file);
  }
}

export const storeKey = "outbox.v1";
let writing = Promise.resolve();
export function change(update: (rows: Row[]) => Row[]) {
  const save = writing.then(async () => {
    const next = update(queue());
    if (next === queue()) return;
    await Storage.setItem(storeKey, JSON.stringify(next));
    queue.set(next);
  });
  writing = save.catch(() => {
    /* the caller displays the failed write */
  });
  return save;
}
export async function deliver(s: Session, row: Row) {
  if (row.server_id !== serverId(s)) throw Error("这张灵感属于另一台电脑");
  const meta = { note: row.note, tags: row.tags, sentiment: row.sentiment };
  const result = row.patch
    ? await api.edit(s, row.patch, meta)
    : await api.ingest(s, ingestBody(meta, row.filename, await readImage(row)));
  if (!result.id || result.sha256 !== row.content_sha) throw Error("电脑收到的照片和手机上的不一致，请稍后重试");
  return result;
}
