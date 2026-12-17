import React, { useEffect, useState } from "react";
import { KeyRound, RefreshCw, Shield, Smartphone, Trash2, Wifi, X } from "lucide-react";
import { GlassButton } from "@/components/liquid-glass";
import {
  albaBridge,
  type PairedDeviceDto,
  type SyncInspirationDto,
  type SyncStatusDto,
} from "../lib/tauriBridge";
import { useAccessibleModal } from "../lib/useAccessibleModal";

interface MobileSyncModalProps {
  open: boolean;
  onClose: () => void;
}

const PREVIEW_STATUS: SyncStatusDto = {
  running: false,
  bind_addr: "0.0.0.0:8787",
  share_url: "http://127.0.0.1:8787/share",
  pairing_enabled: false,
  active_code: null,
  code_expires_at: null,
  devices: [],
  inspiration_count: 0,
};

export const MobileSyncModal: React.FC<MobileSyncModalProps> = ({ open, onClose }) => {
  const [status, setStatus] = useState<SyncStatusDto>(PREVIEW_STATUS);
  const [inspirations, setInspirations] = useState<SyncInspirationDto[]>([]);
  const [bindAddr, setBindAddr] = useState("0.0.0.0:8787");
  const [pairingScope, setPairingScope] = useState<"full" | "review_only">("full");
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState<string | null>(null);
  const dialogRef = useAccessibleModal<HTMLDivElement>(open, onClose);

  const refresh = async () => {
    if (!albaBridge.isDesktop()) return;
    try {
      const [s, list] = await Promise.all([
        albaBridge.syncGetStatus(),
        albaBridge.syncListInspirations(),
      ]);
      setStatus(s);
      setInspirations(list);
    } catch (e) {
      setMessage(`读取手机连接状态失败：${String(e)}`);
    }
  };

  useEffect(() => {
    if (open) void refresh();
  }, [open]);

  if (!open) return null;

  const handleStart = async () => {
    if (!albaBridge.isDesktop()) {
      setMessage("网页预览模式暂不支持开启手机连接，请在桌面端 Alba 中使用。");
      return;
    }
    setBusy(true);
    setMessage(null);
    try {
      const next = await albaBridge.syncStartServer(bindAddr.trim() || "0.0.0.0:8787");
      setStatus(next);
      setMessage(`手机连接服务已开启：${next.share_url}`);
    } catch (e) {
      setMessage(`启动失败：${String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    if (!albaBridge.isDesktop()) return;
    setBusy(true);
    setMessage(null);
    try {
      const next = await albaBridge.syncStopServer();
      setStatus(next);
      setMessage("手机连接服务已停止");
    } catch (e) {
      setMessage(`停止失败：${String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  const handleNewCode = async () => {
    if (!albaBridge.isDesktop()) {
      setMessage("请在桌面端 Alba 中生成 6 位配对码");
      return;
    }
    setBusy(true);
    try {
      const scopes = pairingScope === "review_only" ? ["review_only"] : undefined;
      const next = await albaBridge.syncCreatePairingCode(scopes);
      setStatus(next);
      setMessage(
        pairingScope === "review_only"
          ? "已生成 5 分钟有效的一次性 6 位配对码（仅看片与发灵感）"
          : "已生成 5 分钟有效的一次性 6 位配对码（完整远程修图权限）",
      );
    } catch (e) {
      setMessage(`生成配对码失败：${String(e)}`);
    } finally {
      setBusy(false);
    }
  };

  const isDeviceReviewOnly = (dev: PairedDeviceDto): boolean =>
    Array.isArray(dev.scopes) && dev.scopes.length > 0 && dev.scopes.every((s) => s === "review_only");

  const handleToggleDeviceScope = async (dev: PairedDeviceDto) => {
    if (!albaBridge.isDesktop()) return;
    const currentlyReviewOnly = isDeviceReviewOnly(dev);
    const nextScopes = currentlyReviewOnly ? [] : ["review_only"];
    setBusy(true);
    try {
      const res = await albaBridge.syncSetDeviceScopes(dev.id, nextScopes);
      if (res.ok) {
        setStatus(res.data);
        setMessage(
          currentlyReviewOnly
            ? `已将「${dev.name}」设为完整远程修图权限`
            : `已将「${dev.name}」设为仅看片与发灵感`,
        );
      } else {
        setMessage(
          res.unsupported
            ? "当前版本暂不支持在线修改设备权限，请更新后重试"
            : `修改设备权限失败：${res.error}`,
        );
      }
    } finally {
      setBusy(false);
    }
  };

  const handleRevoke = async (deviceId: string) => {
    if (!albaBridge.isDesktop()) return;
    try {
      const next = await albaBridge.syncRevokeDevice(deviceId);
      setStatus(next);
      setMessage("已断开并移除该设备");
    } catch (e) {
      setMessage(`移除失败：${String(e)}`);
    }
  };

  return (
    <div
      className="alba-modal-backdrop fixed inset-0 z-50 flex items-center justify-center p-4"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="mobile-sync-modal-title"
        tabIndex={-1}
        className="alba-modal-surface flex max-h-[84vh] w-full max-w-[640px] flex-col overflow-hidden rounded-2xl outline-none"
        style={{
          color: "var(--alba-text)",
        }}
        onClick={(e) => e.stopPropagation()}
      >
        <div
          className="flex items-center justify-between border-b px-4 py-3"
          style={{ borderColor: "var(--alba-border)" }}
        >
          <div className="flex items-center gap-2">
            <Smartphone size={16} style={{ color: "var(--alba-accent)" }} />
            <div>
              <h2 id="mobile-sync-modal-title" className="text-[13px] font-semibold">
                连接手机
              </h2>
              <p className="text-[10px]" style={{ color: "var(--alba-muted)" }}>
                同一 Wi-Fi 下扫码或输入配对码，随时看片、发灵感与远程修图
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 hover:opacity-80"
            style={{ color: "var(--alba-muted)" }}
          >
            <X size={15} />
          </button>
        </div>

        <div className="flex-1 space-y-3 overflow-y-auto p-4 text-[12px]">
          <section
            className="rounded-lg border p-3"
            style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
          >
            <div className="mb-2 flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-medium">
                <Wifi size={13} style={{ color: status.running ? "#71B37D" : "var(--alba-muted)" }} />
                {status.running
                  ? "连接服务已开启 · 同一 Wi-Fi 下可直接连接"
                  : "连接服务未开启"}
              </span>
              <button
                type="button"
                onClick={() => void refresh()}
                className="flex items-center gap-1 rounded px-2 py-0.5 text-[10px]"
                style={{ background: "var(--alba-panel)", color: "var(--alba-muted)" }}
              >
                <RefreshCw size={10} /> 刷新
              </button>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <GlassButton
                size="sm"
                material="tinted"
                disabled={busy}
                onClick={() => void (status.running ? handleStop() : handleStart())}
                className={
                  status.running
                    ? "bg-white/85 px-3.5 text-[11px] text-[#1c1c1e] dark:bg-[#32323a] dark:text-[#ececef]"
                    : "bg-[#733f07] px-3.5 text-[11px] text-white dark:bg-[#e2b478] dark:text-[#18181a]"
                }
              >
                {status.running ? "停止连接" : "开启连接"}
              </GlassButton>
              <GlassButton
                size="sm"
                material="tinted"
                data-testid="sync-create-code-btn"
                disabled={busy || !status.running}
                onClick={() => void handleNewCode()}
                icon={<KeyRound />}
                iconPosition="start"
                className="bg-white/85 px-3.5 text-[11px] text-[#1c1c1e] dark:bg-[#32323a] dark:text-[#ececef]"
              >
                生成 6 位配对码
              </GlassButton>
            </div>

            <details className="mt-2 text-[10px]" style={{ color: "var(--alba-muted)" }}>
              <summary className="cursor-pointer select-none">高级网络设置（自定义监听地址与端口）</summary>
              <div className="mt-1.5 flex items-center gap-2">
                <span className="shrink-0">监听地址</span>
                <input
                  value={bindAddr}
                  onChange={(e) => setBindAddr(e.target.value)}
                  placeholder="默认局域网端口 8787"
                  className="min-w-[160px] flex-1 rounded border px-2.5 py-1 font-mono text-[10px] outline-none"
                  style={{
                    background: "var(--alba-panel)",
                    borderColor: "var(--alba-border)",
                    color: "var(--alba-text)",
                  }}
                />
              </div>
            </details>

            {/* 配对权限选择器（完整遥控 vs 仅审片只读安全模式） */}
            <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[10px]">
              <span className="flex items-center gap-1" style={{ color: "var(--alba-muted)" }}>
                <Shield size={11} />
                配对权限：
              </span>
              <button
                type="button"
                data-testid="pairing-scope-full"
                onClick={() => setPairingScope("full")}
                className="rounded-md border px-2 py-1 font-medium transition-colors"
                style={{
                  background: pairingScope === "full" ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                  borderColor: pairingScope === "full" ? "var(--alba-accent)" : "var(--alba-border)",
                  color: pairingScope === "full" ? "var(--alba-accent)" : "var(--alba-muted)",
                }}
              >
                完整远程修图权限
              </button>
              <button
                type="button"
                data-testid="pairing-scope-review-only"
                onClick={() => setPairingScope("review_only")}
                className="rounded-md border px-2 py-1 font-medium transition-colors"
                style={{
                  background: pairingScope === "review_only" ? "var(--alba-accent-soft)" : "var(--alba-panel)",
                  borderColor: pairingScope === "review_only" ? "var(--alba-accent)" : "var(--alba-border)",
                  color: pairingScope === "review_only" ? "var(--alba-accent)" : "var(--alba-muted)",
                }}
              >
                仅看片与发灵感
              </button>
            </div>

            {status.active_code && (
              <div
                className="mt-3 flex items-center justify-between rounded-md border px-3 py-2"
                style={{
                  background: "var(--alba-accent-soft)",
                  borderColor: "var(--alba-accent)",
                }}
              >
                <div>
                  <div className="text-[10px]" style={{ color: "var(--alba-muted)" }}>
                    在手机端 Alba 或手机浏览器打开 {status.share_url} 并输入：
                  </div>
                  <div
                    className="font-mono text-[22px] font-bold tracking-[0.25em]"
                    style={{ color: "var(--alba-accent)" }}
                  >
                    {status.active_code}
                  </div>
                </div>
                <span className="text-[10px]" style={{ color: "var(--alba-muted)" }}>
                  5 分钟一次有效
                </span>
              </div>
            )}

            {message && (
              <div className="mt-2 text-[11px]" style={{ color: "var(--alba-accent)" }}>
                {message}
              </div>
            )}
          </section>

          <section
            className="rounded-lg border p-3"
            style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
          >
            <div className="mb-2 flex items-center justify-between text-[11px]">
              <span className="font-medium">已连接设备（{status.devices.length}）</span>
              <span style={{ color: "var(--alba-muted)" }}>
                收到灵感：{status.inspiration_count} 张
              </span>
            </div>
            {status.devices.length === 0 ? (
              <div className="py-2 text-[11px]" style={{ color: "var(--alba-muted)" }}>
                暂无已连接设备。开启连接后，在同一 Wi-Fi 下用手机输入 6 位配对码，即可快速看片或分享喜欢的参考图给电脑端。
              </div>
            ) : (
              <div className="space-y-1.5">
                {status.devices.map((dev) => {
                  const reviewOnly = isDeviceReviewOnly(dev);
                  return (
                    <div
                      key={dev.id}
                      className="flex flex-wrap items-center justify-between gap-2 rounded border px-2.5 py-1.5 text-[11px]"
                      style={{ borderColor: "var(--alba-border)", background: "var(--alba-panel)" }}
                    >
                      <div className="flex items-center gap-2">
                        <span className="font-medium">{dev.name}</span>
                        <span
                          className="rounded-full border px-1.5 py-0.2 text-[9px] font-medium"
                          style={{
                            borderColor: reviewOnly ? "var(--alba-info)" : "var(--alba-accent)",
                            color: reviewOnly ? "var(--alba-info)" : "var(--alba-accent)",
                          }}
                        >
                          {reviewOnly ? "仅看片" : "完整权限"}
                        </span>
                        <span className="text-[10px]" style={{ color: "var(--alba-muted)" }}>
                          {dev.platform} · {dev.revoked_at ? "已移除" : "已连接"}
                        </span>
                      </div>
                      {!dev.revoked_at && (
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={busy}
                            data-testid={`sync-toggle-scope-${dev.id}`}
                            onClick={() => void handleToggleDeviceScope(dev)}
                            className="rounded border px-2 py-0.5 text-[10px] hover:opacity-80 disabled:opacity-40"
                            style={{
                              borderColor: "var(--alba-border-strong)",
                              color: "var(--alba-text)",
                            }}
                          >
                            {reviewOnly ? "设为完整权限" : "设为仅看片"}
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleRevoke(dev.id)}
                            className="flex items-center gap-1 rounded px-2 py-0.5 text-[10px] hover:opacity-80"
                            style={{ color: "#E06C75" }}
                          >
                            <Trash2 size={11} /> 移除
                          </button>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            )}
          </section>

          {inspirations.length > 0 && (
            <section
              className="rounded-lg border p-3"
              style={{ background: "var(--alba-surface)", borderColor: "var(--alba-border)" }}
            >
              <div className="mb-2 text-[11px] font-medium">
                手机新评分与灵感
              </div>
              <div className="space-y-2">
                {inspirations.slice(0, 6).map((item) => (
                  <div
                    key={item.id}
                    className="rounded border p-2 text-[11px]"
                    style={{ borderColor: "var(--alba-border)", background: "var(--alba-panel)" }}
                  >
                    <div className="flex items-center justify-between">
                      <span className="font-medium">{item.filename}</span>
                      <div className="flex items-center gap-1">
                        {item.palette_hex.map((hex, i) => (
                          <span
                            key={`${item.id}-sw-${i}`}
                            className="inline-block h-3 w-3 rounded-sm border"
                            style={{ background: hex, borderColor: "rgba(255,255,255,0.2)" }}
                            title={hex}
                          />
                        ))}
                      </div>
                    </div>
                    <div className="mt-1 text-[10px]" style={{ color: "var(--alba-muted)" }}>
                      {item.summary}
                      {item.note ? ` · 备注：${item.note}` : ""}
                    </div>
                  </div>
                ))}
              </div>
            </section>
          )}
        </div>
      </div>
    </div>
  );
};
