import { open, test, expect } from "nsh/test";
test("桌面预览可进入三页", async () => {
  const app = await open("./App.tsx", { platform: "windows" });
  await app.waitFor("从相册选图");
  await app.press("审片");
  expect(app.texts()).toContain("沙发审片");
  await app.press("设备");
  expect(app.texts()).toContain("设备与设置");
  await app.press("灵感");
  expect(app.texts()).toContain("灵感库");
});
