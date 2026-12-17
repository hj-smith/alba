#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out="$PWD/native/ios/build"
mkdir -p "$out/native/android" "$out/AlbaShare.appex"
cp -R assets src "$out/"
mkdir -p "$out/.nsh"
cp App.tsx tsconfig.json "$out/"
cp native/android/share.ts "$out/native/android/"
cp native/ios/mobile.ts.in "$out/src/mobile.ts"
cp native/ios/Info.plist "$out/AlbaShare.appex/"
xcrun --sdk iphoneos swiftc -swift-version 5 -O -application-extension \
  -target arm64-apple-ios15.0 -sdk "$(xcrun --sdk iphoneos --show-sdk-path)" \
  -parse-as-library -module-name AlbaShare -Xlinker -e -Xlinker _NSExtensionMain \
  native/ios/ShareController.swift -o "$out/AlbaShare.appex/AlbaShare"
python3 - <<'PY'
import json, pathlib
conf = json.loads(pathlib.Path("nsh.json").read_text())
del conf["android"]
conf["capabilities"]["fs"]["read"] = [p for p in conf["capabilities"]["fs"]["read"] if not p.startswith("/data/")]
conf["ios"]["extensions"] = [{"path":"AlbaShare.appex","entitlements":conf["ios"]["entitlements"]}]
conf["dependencies"] = {"nsh-extra":{"version":"=0.10.0","features":["camera"]},"alba-inbox":{"path":"../bridge"}}
pathlib.Path("native/ios/build/nsh.json").write_text(json.dumps(conf, ensure_ascii=False, indent=2))
PY
cd "$out"
nsh check
nsh package --target ios "$@"
