import { Buffer } from "buffer";
import { randomBytes } from "crypto";

export type Grant = { base: string; serverName: string; deviceId: string; protocolVersion: string };
export type Locked = Grant & { salt: string; iv: string; ciphertext: string };

async function key(password: string, salt: string) {
  if (password.length < 8) throw Error("请设置至少 8 位解锁密码");
  const material = await crypto.subtle.importKey("raw", Buffer.from(password), "PBKDF2", false, [
    "deriveKey",
  ]);
  return crypto.subtle.deriveKey(
    { name: "PBKDF2", salt: Buffer.from(salt, "base64"), iterations: 600000, hash: "SHA-256" },
    material,
    { name: "AES-GCM", length: 256 },
    false,
    ["encrypt", "decrypt"],
  );
}

function params(g: Grant, iv: string) {
  return {
    name: "AES-GCM",
    iv: Buffer.from(iv, "base64"),
    additionalData: Buffer.from(JSON.stringify([g.base, g.serverName, g.deviceId, g.protocolVersion])),
  };
}

export async function lock(g: Grant, token: string, password: string): Promise<Locked> {
  const salt = randomBytes(16).toString("base64"),
    iv = randomBytes(12).toString("base64");
  const encrypted = await crypto.subtle.encrypt(
    params(g, iv),
    await key(password, salt),
    Buffer.from(token),
  );
  return {
    base: g.base,
    serverName: g.serverName,
    deviceId: g.deviceId,
    protocolVersion: g.protocolVersion,
    salt,
    iv,
    ciphertext: Buffer.from(encrypted).toString("base64"),
  };
}

export async function unlock(g: Locked, password: string) {
  const secret = await key(password, g.salt);
  try {
    return Buffer.from(
      await crypto.subtle.decrypt(params(g, g.iv), secret, Buffer.from(g.ciphertext, "base64")),
    ).toString();
  } catch {
    throw Error("解锁密码不对，或保存的配对信息已损坏（可解除配对后重新连接）");
  }
}
