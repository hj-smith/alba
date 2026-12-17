"""对照当前检出的 alba-sync Rust 契约，并用已构建的 alba.exe sync-server 真跑一遍 HTTP 往返。

必需字段少了即失败；服务端新增字段分两类：客户端已消费的可选字段（必须在 protocol.ts 里有对应），
其余新增字段只列出不判错（JSON 新增键对旧客户端无害）。

用法：python -X utf8 -B verify_sync.py [--no-live] [--exe 路径]
实机部分在临时目录、随机空闲回环端口启动服务，结束后在 finally 中结束进程并删除临时目录。
"""
import base64
import hashlib
import json
import os
import plistlib
import re
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from xml.etree import ElementTree

here = Path(__file__).resolve().parent
repo = here.parents[1]
rust = repo / "crates/alba-sync/src"
server, store, ingest, upload = [
    (rust / name).read_text(encoding="utf-8")
    for name in ("server.rs", "store.rs", "ingest.rs", "server/uploads.rs")
]
client = (here / "src/protocol.ts").read_text(encoding="utf-8")
notes: list[str] = []

routes = {
    "health": "get", "exchange": "post", "ping": "get", "ingest": "post",
    "library": "get", "recent": "get", "review": "post", "command": "post", "commands": "get"
}
for key, method in routes.items():
    path = re.search(r'\b' + key + r'\s*:\s*"(/api/[^"]+)"', client)[1]
    assert re.search(r'\.route\(\s*"' + re.escape(path) + r'",\s*' + method + r'\(', server), (path, method)
for path, method in (("/api/inspirations/{id}", "patch"), ("/api/gallery/{id}/thumb", "get"),
                     ("/api/inspirations/{id}/thumb", "get"), ("/api/studio/reviews/pending", "get")):
    assert f'.route("{path}", {method}(' in server, path
assert re.search(r'\.route\(\s*"/api/studio/reviews/pending/\{id\}/ack",\s*post\(', server), "审片 ACK 路由"


def fields(source, name, required, optional="", known="", camel=False):
    """required 全部在场才算通过；optional 是客户端消费的可选字段，须在 protocol.ts 中出现；
    known 是客户端有意不读的已知字段；其余视为服务端新增字段，只列出。"""
    m = re.search(r"struct " + name + r"\s*\{([^}]+)\}", source)
    assert m, name
    actual = re.findall(r"^\s*(?:pub(?:\([^)]*\))? )?(\w+)\s*:", m[1], flags=re.M)
    if camel:
        assert 'rename_all = "camelCase"' in source[m.start()-160:m.start()], name
        actual = [re.sub(r"_(.)", lambda x: x[1].upper(), field) for field in actual]
    missing = [f for f in required.split() if f not in actual]
    assert not missing, (name, "缺少必需字段", missing)
    for f in optional.split():
        if f in actual:
            assert re.search(r"\b" + f + r"\b", client), (name, "服务端已提供但客户端未处理", f)
    extra = [f for f in actual if f not in (required + " " + optional + " " + known).split()]
    if extra:
        notes.append(f"{name} 新增字段（客户端忽略）：{' '.join(extra)}")
    return actual


fields(server, "Exchange", "code deviceName platform", camel=True)
fields(server, "ReviewReq", "entryId rating flag", "expectedRevision", camel=True)
fields(server, "CommandReq", "command targetId prompt persona diversity", camel=True)
fields(upload, "Encoded", "image preview meta")
fields(ingest, "Metadata", "patch filename source_app source_url trigger_llm_analysis")
fields(ingest, "Patch", "note tags scene_bucket sentiment")
fields(store, "Receipt", "item deduplicated llm_analysis_queued", "llm_analysis_deferred")
fields(store, "Inspiration", "id sha256 filename palette_hex style_card note tags sentiment", "",
       "asset_id source_app source_url scene_bucket oklab_summary created_at updated_at trashed_at extra")
fields(store, "GalleryEntry", "id filename finished_at rating flag", "recipe_label revision",
       "raw_path scene_bucket thumbnail_url extra")
fields(store, "PendingReview", "id entry_id device_id rating flag reviewed_at", "revision", "raw_path extra")
fields(store, "StudioCommand", "id command status updatedAt",
       "prompt resultSummary succeededCount failedCount skippedCount",
       "deviceId targetId persona diversity createdAt snapshot extra", camel=True)
for source, name in ((upload, "meta"), (ingest, "patch"), (store, "item")):
    assert re.search(r"#\[serde\(flatten\)\]\s+(pub )?" + name + ":", source)
for name in ("redevelop", "apply_inspiration", "hetero_batch"):
    assert f'"{name}"' in server and f'"{name}"' in client
for state in ("queued", "running", "done", "failed", "partial_failed"):
    assert f"{state}:" in client or f'"{state}"' in client, ("客户端未映射命令状态", state)
# 审片 ACK 带修订号（R3-06）：服务端须接受 expected_revision / expectedRevision，旧快照的 ACK 不能清掉新改动
ack = re.search(r"struct AckRevision\s*\{([^}]+)\}", server)
assert ack and '"expected_revision"' in ack[1] and '"expectedRevision"' in ack[1], "审片 ACK 未接受 expected_revision"
# 设备权限（R3-11）：Device 带 scopes，只读设备禁写；PATCH /api/v1/devices/{id}/scopes 合入后须为 PATCH
pairing = (rust / "pairing.rs").read_text(encoding="utf-8")
assert re.search(r"struct Device\s*\{[^}]*\bscopes\s*:\s*Vec<String>", pairing), "Device 缺 scopes"
assert '"review_only"' in server, "服务端未按 review_only 限制写入"
scopes_route = re.search(r'\.route\(\s*"/api/v1/devices/\{id\}/scopes",\s*(\w+)\(', server)
if scopes_route:
    assert scopes_route[1] == "patch", ("设备权限路由应为 PATCH", scopes_route[1])
else:
    notes.append("PATCH /api/v1/devices/{id}/scopes 尚未合入本检出（W3-1），移动端不调用此管理路由")
assert 'eq_ignore_ascii_case("bearer")' in server
assert '"protocolVersion":"0.1"' in server
print("alba-sync 静态契约 · 14 条路由、11 个 Rust 结构必需字段齐全，可选字段客户端已处理，5 种命令状态有映射，"
      "审片 ACK 接受 expected_revision，设备带 scopes"
      + ("，PATCH /api/v1/devices/{id}/scopes 已就位" if scopes_route else ""))
for line in notes:
    print("  说明 ·", line)

# 这两项检查不依赖 Xcode 或 APK。
conf = json.loads((here / "nsh.json").read_text(encoding="utf-8"))
for tag in conf["android"]["application"] + conf["android"]["queries"]:
    ElementTree.fromstring('<root xmlns:android="http://schemas.android.com/apk/res/android">' + tag + "</root>")
capture = next(t for t in conf["android"]["application"] if "bridge.Capture" in t)
assert 'android:exported="false"' in capture and "intent-filter" not in capture, "相机入口须为非导出、无 intent-filter"
with (here / "native/ios/Info.plist").open("rb") as fp:
    info = plistlib.load(fp)
assert info["CFBundleIdentifier"] == conf["id"] + ".share"
assert info["NSExtension"]["NSExtensionPointIdentifier"] == "com.apple.share-services"
assert "group.com.hjsmith.alba" in conf["ios"]["entitlements"]["com.apple.security.application-groups"]
print("Android 清单片段可解析、相机入口非导出，iOS 扩展 ID 和 App Group 匹配")

# ---------------------------------------------------------------- 实机往返
RECEIPT_REQUIRED = {"id", "sha256", "filename", "palette_hex", "note", "tags", "sentiment",
                    "deduplicated", "llm_analysis_queued"}
RECEIPT_OPTIONAL = {"llm_analysis_deferred"}
COMMAND_REQUIRED = {"id", "command", "status", "updatedAt"}
COMMAND_STATES = {"queued", "running", "paused", "done", "failed", "partial_failed", "cancelled"}


def png(width=16, height=16):
    raw = b"".join(b"\x00" + b"".join(bytes((x * 16 % 256, y * 16 % 256, 128)) for x in range(width))
                   for y in range(height))
    chunk = lambda kind, data: struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def call(base, path, body=None, token=None, method=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data, method=method or ("POST" if data else "GET"))
    req.add_header("Accept", "application/json")
    if data:
        req.add_header("Content-Type", "application/json")
    if token:
        req.add_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def keys_check(name, obj, required, optional=frozenset()):
    missing = sorted(required - obj.keys())
    assert not missing, (name, "实机响应缺少必需字段", missing)
    extra = sorted(obj.keys() - required - optional)
    if extra:
        print(f"  说明 · {name} 实机响应另有字段（客户端忽略）：{' '.join(extra)}")


def live(exe: Path):
    tmp = Path(tempfile.mkdtemp(prefix="alba-verify-"))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [str(exe), "sync-server", "--bind", f"127.0.0.1:{port}", "--data", str(tmp / "data"), "--pair"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=tmp,
        creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
    )
    lines: list[str] = []
    threading.Thread(target=lambda: [lines.append(l.decode("utf-8", "replace")) for l in proc.stdout],
                     daemon=True).start()
    try:
        code = None
        deadline = time.time() + 30
        while time.time() < deadline and not (code and any("监听" in l for l in lines)):
            assert proc.poll() is None, ("alba.exe 提前退出", "".join(lines))
            code = next((m[1] for l in lines if (m := re.search(r"配对码 (\d{6})", l))), None)
            time.sleep(0.1)
        assert code, ("没有读到配对码", "".join(lines))
        health = call(base, "/api/health")
        assert health["ok"] and health["app"] == "alba" and health["protocolVersion"] == "0.1", health
        grant = call(base, "/api/device-pair/exchange",
                     {"code": code, "deviceName": "Alba · verify", "platform": "android"})
        token = grant["token"]
        assert grant["ok"] and grant["protocolVersion"] == "0.1" and grant["deviceId"], grant
        ping = call(base, "/api/device-pair/ping", token=token)
        assert ping["deviceId"] == grant["deviceId"] and ping["serverName"] == grant["serverName"]
        image = png()
        receipt = call(base, "/api/inspirations/ingest", {
            "image": base64.b64encode(image).decode(), "filename": "verify.png", "source_app": "Alba NSH",
            "note": "契约实测", "tags": ["验证"], "sentiment": "like", "trigger_llm_analysis": True,
        }, token)
        keys_check("Receipt", receipt, RECEIPT_REQUIRED, RECEIPT_OPTIONAL | {
            "asset_id", "source_app", "source_url", "scene_bucket", "oklab_summary", "style_card",
            "created_at", "updated_at", "trashed_at"})
        assert receipt["sha256"] == hashlib.sha256(image).hexdigest(), "回执 SHA-256 与原图不符"
        assert receipt["llm_analysis_deferred"] is True and receipt["llm_analysis_queued"] is False, \
            ("未接分析钩子时应为已推迟", receipt["llm_analysis_queued"], receipt.get("llm_analysis_deferred"))
        again = call(base, "/api/inspirations/ingest", {
            "image": base64.b64encode(image).decode(), "filename": "verify.png", "note": "契约实测",
            "tags": ["验证"], "sentiment": "like", "trigger_llm_analysis": True}, token)
        assert again["deduplicated"] is True and again["id"] == receipt["id"], "同图二次上传应去重"
        listed = call(base, "/api/inspirations", token=token)
        assert any(i["id"] == receipt["id"] for i in listed)
        edited = call(base, "/api/inspirations/" + receipt["id"],
                      {"note": "改备注", "tags": ["验证"], "sentiment": "love"}, token, "PATCH")
        assert edited["note"] == "改备注" and edited["sha256"] == receipt["sha256"]
        recent = call(base, "/api/gallery/recent", token=token)
        assert isinstance(recent, list)
        pending = call(base, "/api/studio/reviews/pending", token=token)
        assert isinstance(pending, list)
        for row in pending:
            keys_check("PendingReview", row, {"id", "entry_id", "device_id", "rating", "flag", "reviewed_at"},
                       {"revision", "raw_path"})
        # 审片 ACK 一律显式带修订号；修订号对不上（含不存在的记录）时不得确认
        stale = call(base, "/api/studio/reviews/pending/verify-missing/ack", {"expected_revision": 0}, token)
        assert stale["acked"] is False, stale
        for row in pending:
            acked = call(base, f"/api/studio/reviews/pending/{row['id']}/ack",
                         {"expected_revision": row.get("revision", 0)}, token)
            assert acked["acked"] is True, (row, acked)
        cmd = call(base, "/api/studio/command",
                   {"command": "hetero_batch", "persona": "commercial", "diversity": 0.55}, token)
        keys_check("StudioCommand", cmd, COMMAND_REQUIRED, {
            "deviceId", "targetId", "prompt", "persona", "diversity", "resultSummary", "createdAt",
            "snapshot", "succeeded_count", "failed_count", "skipped_count"})
        seen = set()
        for _ in range(40):
            rows = call(base, "/api/studio/commands", token=token)
            row = next(r for r in rows if r["id"] == cmd["id"])
            seen.add(row["status"])
            if row["status"] not in ("queued", "running"):
                break
            time.sleep(0.25)
        assert seen <= COMMAND_STATES, ("出现客户端未映射的命令状态", seen - COMMAND_STATES)
        try:
            call(base, "/api/inspirations", token="wrong")
            raise AssertionError("错误令牌不应通过")
        except urllib.error.HTTPError as e:
            assert e.code in (401, 403), e.code
        print(f"alba.exe 实机往返 · 127.0.0.1:{port} 配对、Ping、上传回执（llm_analysis_deferred=true）、"
              f"去重、列表、PATCH、成片、审片 ACK（expected_revision）、批修指令（状态 {'→'.join(sorted(seen))}）、错误令牌拒绝")
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=15)
        if proc.stdout:
            proc.stdout.close()
        shutil.rmtree(tmp, ignore_errors=False)
        assert not tmp.exists()
        with socket.socket() as s:
            s.bind(("127.0.0.1", port))  # 端口已释放
        print(f"已结束 alba.exe（PID {proc.pid}），删除临时目录，端口 {port} 已释放")


if "--no-live" not in sys.argv:
    exe = Path(sys.argv[sys.argv.index("--exe") + 1]) if "--exe" in sys.argv else \
        Path(os.environ.get("ALBA_EXE", repo / "target/release/alba.exe"))
    assert exe.is_file(), f"找不到 {exe}，先 cargo build --release -p alba-cli，或用 --no-live 只做静态检查"
    live(exe)
