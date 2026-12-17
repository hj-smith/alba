import { openUrl, platform, type PickedImage } from "nsh";
import { exists, readdir } from "fs/promises";

export async function camera(): Promise<PickedImage[]> {
  if (platform.os !== "android" || !(await openUrl("alba-camera://capture")).opened)
    throw Error("这个版本暂不能直接拍照，请用系统相机拍好后分享给 Alba");
  return [];
}

export async function inbox() {
  if (platform.os !== "android" || !(await exists("incoming"))) return [];
  return (await readdir("incoming"))
    .filter((f) => /^[a-f0-9-]+\.jpg$/.test(f))
    .map((f) => "incoming/" + f);
}
