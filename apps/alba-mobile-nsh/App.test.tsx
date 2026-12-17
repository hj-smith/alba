import { expect, test } from "nsh/test";
import { lock, unlock } from "./src/vault";
test("配对令牌加密、解锁与地址绑定", async () => {
  const g = await lock(
    { base: "http://pc", serverName: "家", deviceId: "1", protocolVersion: "0.1" },
    "secret-token",
    "abcdefgh",
  );
  expect(JSON.stringify(g).includes("secret-token")).toBe(false);
  expect(await unlock(g, "abcdefgh")).toBe("secret-token");
  let error = "";
  try {
    await unlock({ ...g, base: "http://other" }, "abcdefgh");
  } catch (e) {
    error = String(e);
  }
  expect(error).toContain("解锁密码不对");
});
