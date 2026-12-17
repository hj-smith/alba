import React, { useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import * as Clipboard from 'expo-clipboard';
import * as Constants from 'expo-constants';
import * as Linking from 'expo-linking';
import { Ionicons } from '@expo/vector-icons';
import { CONNECTION_LABELS, useDesktopStatus } from '../engine/connectionState';
import { buildGitHubIssueUrl, buildSanitizedFeedbackBundle } from '../engine/feedbackBundle';
import {
  exchangeDevicePairingCode,
  pingPairedServer,
  probeAlbaServer,
} from '../engine/syncProtocol';
import { isTailscaleAddress, normalizeServerUrl, transportError } from '../engine/url';
import {
  clearSyncedOutboxEntries,
  flushOutboxToDesktop,
} from '../storage/outbox';
import {
  getByokApiKey,
  getRemoteDeviceToken,
  setByokApiKey,
  setRemoteDeviceToken,
} from '../storage/secrets';
import type { AlbaPalette } from '../theme';
import type { AppSettings, ByokProvider, ThemeMode } from '../types';

type Props = {
  palette: AlbaPalette;
  settings: AppSettings;
  pendingOutboxCount: number;
  totalOutboxCount: number;
  onUpdateSettings: (next: AppSettings) => Promise<void>;
  onOutboxChanged: () => void;
};

const THEME_OPTIONS: ReadonlyArray<{ id: ThemeMode; label: string; desc: string }> = [
  { id: 'night', label: '夜间暗房', desc: '深色背景' },
  { id: 'day', label: '日间 50% 灰', desc: '中性灰背景' },
  { id: 'system', label: '跟随系统', desc: '自动' },
];

const BYOK_PROVIDERS: ReadonlyArray<{ id: ByokProvider; label: string }> = [
  { id: 'openai', label: 'OpenAI' },
  { id: 'anthropic', label: 'Claude' },
  { id: 'gemini', label: 'Gemini' },
  { id: 'custom', label: '自定义' },
];

export default function SettingsScreen({
  palette: p,
  settings,
  pendingOutboxCount,
  totalOutboxCount,
  onUpdateSettings,
  onOutboxChanged,
}: Props) {
  const connection = useDesktopStatus();
  const [serverInput, setServerInput] = useState(settings.serverUrl);
  const [pairCode, setPairCode] = useState('');
  const [deviceLabel, setDeviceLabel] = useState(Platform.OS === 'ios' ? 'iPhone' : 'Android');
  const [probing, setProbing] = useState(false);
  const [pairing, setPairing] = useState(false);
  const [probeFeedback, setProbeFeedback] = useState('');
  const [probeOk, setProbeOk] = useState<boolean | null>(null);
  const [byokKeyInput, setByokKeyInput] = useState('');
  const [byokNotice, setByokNotice] = useState('');
  const [outboxNotice, setOutboxNotice] = useState('');

  useEffect(() => {
    setServerInput(settings.serverUrl);
  }, [settings.serverUrl]);

  useEffect(() => {
    void getByokApiKey(settings.byokProvider).then(setByokKeyInput);
  }, [settings.byokProvider]);

  /** Supports pasting a scanned QR payload (`alba://pair?server=...&code=123456` or JSON). */
  async function pasteQrPayload() {
    const raw = (await Clipboard.getStringAsync()).trim();
    if (!raw) {
      setProbeFeedback('剪贴板是空的。可以先用手机扫描电脑端“连接手机”里的二维码，再复制扫到的内容。');
      return;
    }
    try {
      if (raw.startsWith('{')) {
        const parsed = JSON.parse(raw) as { server?: string; url?: string; code?: string };
        if (parsed.server || parsed.url) setServerInput(String(parsed.server || parsed.url));
        if (parsed.code) setPairCode(String(parsed.code));
        setProbeFeedback('已从剪贴板读到配对信息，点「一键配对」即可连接。');
        return;
      }
      if (raw.includes('://')) {
        const u = new URL(raw);
        const s = u.searchParams.get('server') || u.searchParams.get('url');
        const c = u.searchParams.get('code');
        if (s) setServerInput(s);
        else setServerInput(raw);
        if (c) setPairCode(c);
        setProbeFeedback('已从剪贴板填入电脑地址和配对码。');
        return;
      }
      setServerInput(raw);
      setProbeFeedback('已填入剪贴板里的地址，可以点「测试连接」试一下。');
    } catch {
      setServerInput(raw);
    }
  }

  async function handleProbeServer() {
    const normalized = normalizeServerUrl(serverInput);
    if (!normalized) {
      setProbeOk(false);
      setProbeFeedback('请填写电脑地址：照抄电脑端“连接手机”里显示的地址即可。');
      return;
    }
    setProbing(true);
    setProbeFeedback('');
    try {
      const token = await getRemoteDeviceToken();
      const result = await probeAlbaServer(normalized, token || undefined);
      setProbeOk(result.ok && result.isAlba);
      setProbeFeedback(result.detail);
      if (result.ok && result.isAlba) {
        setServerInput(normalized);
        await onUpdateSettings({
          ...settings,
          serverUrl: normalized,
          serverName: result.serverName || settings.serverName,
          protocolVersion: result.protocolVersion || settings.protocolVersion,
        });
      }
    } finally {
      setProbing(false);
    }
  }

  async function handlePairDesktop() {
    const normalized = normalizeServerUrl(serverInput);
    if (!normalized) {
      setProbeOk(false);
      setProbeFeedback('请先填写电脑地址。');
      return;
    }
    if (!pairCode.trim()) {
      setProbeOk(false);
      setProbeFeedback('请输入电脑上显示的 6 位配对码。');
      return;
    }

    setPairing(true);
    setProbeFeedback('');
    try {
      const precheck = await probeAlbaServer(normalized);
      if (!precheck.ok || !precheck.isAlba) {
        setProbeOk(false);
        setProbeFeedback(precheck.detail);
        return;
      }
      const platform = Platform.OS === 'android' ? 'android' : 'ios';
      const exchanged = await exchangeDevicePairingCode(normalized, pairCode, deviceLabel, platform);
      await setRemoteDeviceToken(exchanged.token);

      const verified = await pingPairedServer({ serverUrl: normalized, deviceToken: exchanged.token });
      await onUpdateSettings({
        ...settings,
        serverUrl: normalized,
        deviceId: exchanged.deviceId,
        serverName: verified.serverName || exchanged.serverName,
        protocolVersion: exchanged.protocolVersion,
      });

      setPairCode('');
      setProbeOk(true);
      setProbeFeedback(`已连接：${verified.serverName || exchanged.serverName}`);
      connection.retry();
    } catch (err) {
      setProbeOk(false);
      setProbeFeedback(err instanceof Error ? err.message : String(err));
    } finally {
      setPairing(false);
    }
  }

  async function handleUnbind() {
    await setRemoteDeviceToken('');
    await onUpdateSettings({
      ...settings,
      deviceId: '',
      serverName: '',
    });
    setProbeOk(null);
    setProbeFeedback('已解除配对。手机上暂存的参考图都还在。');
  }

  async function handleSaveByok() {
    await setByokApiKey(settings.byokProvider, byokKeyInput);
    setByokNotice(byokKeyInput.trim() ? '密钥已在本机加密保存。' : '已删除这个服务的密钥。');
  }

  async function handleRetryOutbox() {
    if (!settings.serverUrl.trim()) {
      setOutboxNotice('请先连接电脑。');
      return;
    }
    const token = await getRemoteDeviceToken();
    const res = await flushOutboxToDesktop({
      serverUrl: settings.serverUrl,
      deviceToken: token || undefined,
    });
    onOutboxChanged();
    setOutboxNotice(
      `本次发送 ${res.attempted} 张 · 成功 ${res.synced} 张 · 还剩 ${res.remaining} 张` +
        (res.deferred ? ` · ${res.deferred} 张已送达电脑，等待大模型分析` : ''),
    );
  }

  async function handleCleanSynced() {
    await clearSyncedOutboxEntries();
    onOutboxChanged();
    setOutboxNotice('已清理发送过的记录，还没发出的照片都在。');
  }

  async function handleOpenFeedback() {
    const version = Constants.default.expoConfig?.version ?? '0.1.0';
    const bundle = buildSanitizedFeedbackBundle({
      appVersion: version,
      platform: `${Platform.OS} ${Platform.Version}`,
      connectionState: connection.state,
      connectionReason: connection.reason,
      pendingOutboxCount,
      settings,
    });
    await Clipboard.setStringAsync(bundle);
    const url = buildGitHubIssueUrl('[Mobile] 体验反馈 / 问题报告', bundle);
    await Linking.openURL(url).catch(() => {});
  }

  return (
    <ScrollView
      style={[styles.container, { backgroundColor: p.canvas }]}
      contentContainerStyle={styles.content}
      keyboardShouldPersistTaps="handled"
    >
      <View style={styles.header}>
        <Text style={[styles.title, { color: p.text }]}>连接电脑</Text>
        <Text style={[styles.subtitle, { color: p.muted }]}>
          在家用同一个 Wi-Fi，或在外远程，都能连上家里的电脑
        </Text>
      </View>

      {/* Desktop Pairing Card */}
      <View style={[styles.card, { backgroundColor: p.panel, borderColor: p.border }]}>
        <View style={styles.cardHeaderRow}>
          <Text style={[styles.sectionTitle, { color: p.text }]}>电脑连接与配对</Text>
          <Pressable onPress={pasteQrPayload} style={[styles.ghostBtn, { borderColor: p.border }]}>
            <Ionicons name="qr-code-outline" size={14} color={p.accent} />
            <Text style={[styles.ghostBtnText, { color: p.accent }]}>粘贴配对信息</Text>
          </Pressable>
        </View>

        <View style={[styles.statusBar, { backgroundColor: p.surface }]}>
          <Text style={[styles.statusLine, { color: p.text }]}>
            状态：{CONNECTION_LABELS[connection.state]}
            {settings.serverName ? ` · ${settings.serverName}` : ''}
          </Text>
          {settings.serverUrl ? (
            <Text style={[styles.statusSub, { color: p.muted }]} numberOfLines={1}>
              {normalizeServerUrl(settings.serverUrl)}
              {isTailscaleAddress(settings.serverUrl) ? ' · 远程私人网络（Tailscale）' : ''}
            </Text>
          ) : null}
          {connection.reason && connection.state !== 'connected' ? (
            <Text style={[styles.statusSub, { color: p.muted }]}>{connection.reason}</Text>
          ) : null}
        </View>

        <Text style={[styles.fieldLabel, { color: p.muted }]}>电脑地址</Text>
        <TextInput
          value={serverInput}
          onChangeText={setServerInput}
          autoCapitalize="none"
          autoCorrect={false}
          placeholder="照抄电脑上显示的地址，如 192.168.1.10:3920"
          placeholderTextColor={p.subtle}
          style={[styles.input, { backgroundColor: p.surface, borderColor: p.border, color: p.text }]}
        />
        <Text style={[styles.cardSub, { color: transportError(serverInput) ? p.danger : p.muted }]}>
          {transportError(serverInput) ||
            '为了保护隐私，通过公网连接电脑时仅支持加密连接（HTTPS）；同一局域网内可直接连接。'}
        </Text>

        <View style={styles.twoCol}>
          <View style={{ flex: 1 }}>
            <Text style={[styles.fieldLabel, { color: p.muted }]}>6 位配对码</Text>
            <TextInput
              value={pairCode}
              onChangeText={setPairCode}
              keyboardType="number-pad"
              maxLength={8}
              placeholder="输入电脑上显示的配对码"
              placeholderTextColor={p.subtle}
              style={[styles.input, { backgroundColor: p.surface, borderColor: p.border, color: p.text }]}
            />
          </View>
          <View style={{ flex: 1 }}>
            <Text style={[styles.fieldLabel, { color: p.muted }]}>本机显示名称</Text>
            <TextInput
              value={deviceLabel}
              onChangeText={setDeviceLabel}
              placeholder="iPhone / Android"
              placeholderTextColor={p.subtle}
              style={[styles.input, { backgroundColor: p.surface, borderColor: p.border, color: p.text }]}
            />
          </View>
        </View>

        <View style={styles.btnRow}>
          <Pressable
            onPress={handleProbeServer}
            disabled={probing}
            style={[styles.secondaryBtn, { backgroundColor: p.surface, borderColor: p.borderStrong }]}
          >
            {probing ? (
              <ActivityIndicator size="small" color={p.accent} />
            ) : (
              <Text style={[styles.secondaryBtnText, { color: p.text }]}>测试连接</Text>
            )}
          </Pressable>
          <Pressable
            onPress={handlePairDesktop}
            disabled={pairing}
            style={[styles.primaryBtn, { backgroundColor: p.accent }]}
          >
            {pairing ? (
              <ActivityIndicator size="small" color={p.accentFg} />
            ) : (
              <Text style={[styles.primaryBtnText, { color: p.accentFg }]}>一键配对</Text>
            )}
          </Pressable>
        </View>

        {settings.deviceId ? (
          <View style={styles.pairedFooter}>
            <Text style={[styles.pairedText, { color: p.muted }]}>
              已连接：{settings.serverName || 'Alba 电脑端'}
            </Text>
            <Pressable onPress={handleUnbind}>
              <Text style={[styles.unbindText, { color: p.danger }]}>解除配对</Text>
            </Pressable>
          </View>
        ) : null}

        {probeFeedback ? (
          <Text
            style={[
              styles.feedbackText,
              { color: probeOk === true ? p.ok : probeOk === false ? p.danger : p.accent },
            ]}
          >
            {probeFeedback}
          </Text>
        ) : null}
      </View>

      {/* 本机数据的加密范围 */}
      <View style={[styles.card, { backgroundColor: p.panel, borderColor: p.border }]}>
        <Text style={[styles.sectionTitle, { color: p.text }]}>手机上的数据保护</Text>
        <Text style={[styles.cardSub, { color: p.muted }]}>
          连接凭证和 AI 服务密钥放在手机系统自带的安全区里（iPhone 钥匙串 / 安卓密钥库），本机高强度加密保存，不会出现在相册或其他应用里。
          待发送的照片、手机上的灵感库副本、备注和标签放在应用自己的私有空间里，其他应用读不到；照片送达电脑后，手机上仍会保留一份灵感库副本。
          为了保护隐私，通过公网连接电脑时仅支持加密连接（HTTPS）；同一局域网内可直接连接，但同一网络里的其他设备有可能看到传输的照片，请只在家里、工作室等可信网络中使用。
        </Text>
      </View>

      {/* ISO 3664 Theme Switcher */}
      <View style={[styles.card, { backgroundColor: p.panel, borderColor: p.border }]}>
        <Text style={[styles.sectionTitle, { color: p.text }]}>看片背景</Text>
        <Text style={[styles.cardSub, { color: p.muted }]}>
          中性的深色或灰色背景，不会干扰你对照片颜色的判断
        </Text>
        <View style={styles.themeRow}>
          {THEME_OPTIONS.map((opt) => {
            const active = settings.themeMode === opt.id;
            return (
              <Pressable
                key={opt.id}
                onPress={() => void onUpdateSettings({ ...settings, themeMode: opt.id })}
                style={[
                  styles.themeBtn,
                  {
                    backgroundColor: active ? p.accentSoft : p.surface,
                    borderColor: active ? p.accent : p.border,
                  },
                ]}
              >
                <Text style={[styles.themeLabel, { color: active ? p.accent : p.text }]}>{opt.label}</Text>
                <Text style={[styles.themeDesc, { color: p.muted }]}>{opt.desc}</Text>
              </Pressable>
            );
          })}
        </View>
      </View>

      {/* Offline Outbox Management */}
      <View style={[styles.card, { backgroundColor: p.panel, borderColor: p.border }]}>
        <Text style={[styles.sectionTitle, { color: p.text }]}>待同步列表</Text>
        <Text style={[styles.cardSub, { color: p.muted }]}>
          断网时先暂存，连上后自动发送 · 待发送 {pendingOutboxCount} 张 · 共 {totalOutboxCount} 条记录（同一张图不会重复发送）
        </Text>
        <View style={styles.btnRow}>
          <Pressable
            onPress={handleRetryOutbox}
            style={[styles.secondaryBtn, { backgroundColor: p.surface, borderColor: p.borderStrong }]}
          >
            <Text style={[styles.secondaryBtnText, { color: p.text }]}>立即发送</Text>
          </Pressable>
          <Pressable
            onPress={handleCleanSynced}
            style={[styles.secondaryBtn, { backgroundColor: p.surface, borderColor: p.border }]}
          >
            <Text style={[styles.secondaryBtnText, { color: p.muted }]}>清理已发送记录</Text>
          </Pressable>
        </View>
        {outboxNotice ? <Text style={[styles.feedbackText, { color: p.accent }]}>{outboxNotice}</Text> : null}
      </View>

      {/* Optional Mobile BYOK Key */}
      <View style={[styles.card, { backgroundColor: p.panel, borderColor: p.border }]}>
        <Text style={[styles.sectionTitle, { color: p.text }]}>可选：手机单独使用的 AI 分析密钥</Text>
        <Text style={[styles.cardSub, { color: p.muted }]}>
          本机加密保存，只在不连电脑、用手机单独分析时才会用到
        </Text>
        <View style={styles.providerRow}>
          {BYOK_PROVIDERS.map((prov) => {
            const active = settings.byokProvider === prov.id;
            return (
              <Pressable
                key={prov.id}
                onPress={() => void onUpdateSettings({ ...settings, byokProvider: prov.id })}
                style={[
                  styles.providerChip,
                  {
                    backgroundColor: active ? p.accentSoft : p.surface,
                    borderColor: active ? p.accent : p.border,
                  },
                ]}
              >
                <Text style={[styles.providerText, { color: active ? p.accent : p.text }]}>{prov.label}</Text>
              </Pressable>
            );
          })}
        </View>
        <TextInput
          value={byokKeyInput}
          onChangeText={setByokKeyInput}
          secureTextEntry
          autoCapitalize="none"
          autoCorrect={false}
          placeholder="粘贴 AI 服务的密钥（API Key），留空保存即删除"
          placeholderTextColor={p.subtle}
          style={[styles.input, { backgroundColor: p.surface, borderColor: p.border, color: p.text }]}
        />
        <Pressable
          onPress={handleSaveByok}
          style={[styles.secondaryBtn, { backgroundColor: p.surface, borderColor: p.borderStrong, marginTop: 8 }]}
        >
          <Text style={[styles.secondaryBtnText, { color: p.text }]}>保存密钥</Text>
        </Pressable>
        {byokNotice ? <Text style={[styles.feedbackText, { color: p.ok }]}>{byokNotice}</Text> : null}
      </View>

      {/* One-Tap Sanitized Feedback */}
      <View style={[styles.card, { backgroundColor: p.panel, borderColor: p.border }]}>
        <Text style={[styles.sectionTitle, { color: p.text }]}>问题反馈</Text>
        <Text style={[styles.cardSub, { color: p.muted }]}>
          一键复制故障诊断信息（不含隐私与原片），并打开反馈页面
        </Text>
        <Pressable
          onPress={handleOpenFeedback}
          style={[styles.secondaryBtn, { backgroundColor: p.surface, borderColor: p.borderStrong, marginTop: 10 }]}
        >
          <Ionicons name="bug-outline" size={16} color={p.accent} />
          <Text style={[styles.secondaryBtnText, { color: p.text }]}>复制故障诊断信息并反馈</Text>
        </Pressable>
      </View>
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  content: { padding: 16, gap: 14, paddingBottom: 34 },
  header: { gap: 2 },
  title: { fontSize: 22, fontWeight: '700', letterSpacing: -0.3 },
  subtitle: { fontSize: 12 },
  card: {
    borderRadius: 16,
    borderWidth: StyleSheet.hairlineWidth,
    padding: 14,
  },
  cardHeaderRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 10,
  },
  sectionTitle: { fontSize: 14, fontWeight: '700' },
  cardSub: { fontSize: 11, marginTop: 3, lineHeight: 16 },
  ghostBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 9,
    paddingVertical: 5,
    borderRadius: 999,
    borderWidth: StyleSheet.hairlineWidth,
  },
  ghostBtnText: { fontSize: 11, fontWeight: '600' },
  statusBar: { borderRadius: 10, padding: 10, marginBottom: 10, gap: 3 },
  statusLine: { fontSize: 13, fontWeight: '600' },
  statusSub: { fontSize: 11 },
  fieldLabel: { fontSize: 11, fontWeight: '600', marginTop: 8, marginBottom: 5 },
  input: {
    borderRadius: 10,
    borderWidth: StyleSheet.hairlineWidth,
    paddingHorizontal: 11,
    paddingVertical: 9,
    fontSize: 13,
  },
  twoCol: { flexDirection: 'row', gap: 8 },
  btnRow: { flexDirection: 'row', gap: 8, marginTop: 12 },
  primaryBtn: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 11,
    borderRadius: 10,
  },
  primaryBtnText: { fontSize: 13, fontWeight: '700' },
  secondaryBtn: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    paddingVertical: 11,
    borderRadius: 10,
    borderWidth: StyleSheet.hairlineWidth,
  },
  secondaryBtnText: { fontSize: 13, fontWeight: '600' },
  pairedFooter: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginTop: 10,
  },
  pairedText: { fontSize: 11, flex: 1 },
  unbindText: { fontSize: 12, fontWeight: '600' },
  feedbackText: { fontSize: 12, marginTop: 10, lineHeight: 17 },
  themeRow: { flexDirection: 'row', gap: 8, marginTop: 10 },
  themeBtn: {
    flex: 1,
    alignItems: 'center',
    paddingVertical: 10,
    borderRadius: 10,
    borderWidth: 1,
    gap: 2,
  },
  themeLabel: { fontSize: 12, fontWeight: '700' },
  themeDesc: { fontSize: 10 },
  providerRow: { flexDirection: 'row', gap: 7, marginTop: 10, marginBottom: 8 },
  providerChip: {
    flex: 1,
    alignItems: 'center',
    paddingVertical: 7,
    borderRadius: 8,
    borderWidth: StyleSheet.hairlineWidth,
  },
  providerText: { fontSize: 11, fontWeight: '600' },
});
