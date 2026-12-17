import React, { useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  Pressable,
  ScrollView,
  StyleSheet,
  Switch,
  Text,
  TextInput,
  View,
} from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import * as Clipboard from 'expo-clipboard';
import { Ionicons } from '@expo/vector-icons';
import ConnectionPill from '../components/ConnectionPill';
import { useDesktopStatus } from '../engine/connectionState';
import {
  enqueueOfflineInspiration,
  flushOutboxToDesktop,
  listOutboxEntries,
} from '../storage/outbox';
import { getRemoteDeviceToken } from '../storage/secrets';
import type { AlbaPalette } from '../theme';
import {
  POLARITY_OPTIONS,
  SCENE_BUCKET_OPTIONS,
  type AppSettings,
  type OutboxEntry,
  type Polarity,
  type SceneBucketId,
  type SharedIncomingImage,
} from '../types';

type Props = {
  palette: AlbaPalette;
  settings: AppSettings;
  incomingImages: SharedIncomingImage[];
  pendingOutboxCount: number;
  outboxEntries: OutboxEntry[];
  onConsumeIncoming: () => void;
  onAddIncoming: (items: SharedIncomingImage[]) => void;
  onOutboxChanged: () => void;
  onOpenSettings: () => void;
};

export default function CaptureScreen({
  palette: p,
  settings,
  incomingImages,
  pendingOutboxCount,
  outboxEntries,
  onConsumeIncoming,
  onAddIncoming,
  onOutboxChanged,
  onOpenSettings,
}: Props) {
  const connection = useDesktopStatus();
  const [sceneBucket, setSceneBucket] = useState<SceneBucketId>(settings.defaultSceneBucket || 'landscape');
  const [customScene, setCustomScene] = useState('');
  const [polarity, setPolarity] = useState<Polarity>('love');
  const [note, setNote] = useState('');
  const [tagsText, setTagsText] = useState('');
  const [autoAnalyzeWithLlm, setAutoAnalyzeWithLlm] = useState(settings.autoAnalyzeWithLlm);
  const [submitting, setSubmitting] = useState(false);
  const [retrying, setRetrying] = useState(false);
  const [statusMessage, setStatusMessage] = useState<string>('');
  const [uploadProgress, setUploadProgress] = useState<{ done: number; total: number } | null>(null);

  const effectiveScene = customScene.trim() || sceneBucket;
  const pendingItems = useMemo(
    () => outboxEntries.filter((e) => e.status === 'pending' || e.status === 'failed' || e.status === 'uploading'),
    [outboxEntries],
  );

  async function pickFromGallery() {
    const perm = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!perm.granted) {
      setStatusMessage('未授予相册权限，可在系统设置中开启。');
      return;
    }
    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ['images'],
      allowsMultipleSelection: true,
      selectionLimit: 20,
      quality: 0.92,
    });
    if (result.canceled || !result.assets.length) return;
    const now = new Date().toISOString();
    onAddIncoming(
      result.assets.map((asset, idx) => ({
        uri: asset.uri,
        filename: asset.fileName || `gallery_${Date.now()}_${idx + 1}.jpg`,
        mimeType: asset.mimeType || 'image/jpeg',
        sourceApp: '系统相册',
        receivedAt: now,
      })),
    );
    setStatusMessage(`已添加 ${result.assets.length} 张参考图，准备标注并同步。`);
  }

  async function captureWithCamera() {
    const perm = await ImagePicker.requestCameraPermissionsAsync();
    if (!perm.granted) {
      setStatusMessage('未授予相机权限，可在系统设置中开启。');
      return;
    }
    const result = await ImagePicker.launchCameraAsync({
      mediaTypes: ['images'],
      quality: 0.92,
    });
    if (result.canceled || !result.assets.length) return;
    const asset = result.assets[0]!;
    onAddIncoming([
      {
        uri: asset.uri,
        filename: asset.fileName || `camera_${Date.now()}.jpg`,
        mimeType: asset.mimeType || 'image/jpeg',
        sourceApp: '随手拍',
        receivedAt: new Date().toISOString(),
      },
    ]);
    setStatusMessage('已拍摄现场参考图。');
  }

  async function pasteFromClipboard() {
    try {
      const hasImage = await Clipboard.hasImageAsync();
      if (hasImage) {
        const img = await Clipboard.getImageAsync({ format: 'jpeg' });
        if (img?.data) {
          onAddIncoming([
            {
              uri: img.data.startsWith('data:') ? img.data : `data:image/jpeg;base64,${img.data}`,
              filename: `clipboard_${Date.now()}.jpg`,
              mimeType: 'image/jpeg',
              sourceApp: '剪贴板',
              receivedAt: new Date().toISOString(),
            },
          ]);
          setStatusMessage('已从剪贴板粘贴 1 张参考图。');
          return;
        }
      }
      const text = (await Clipboard.getStringAsync()).trim();
      if (text) {
        setNote((prev) => (prev ? `${prev} ${text}` : text));
        setStatusMessage('剪贴板里没有图片，已把文字填进备注。');
      } else {
        setStatusMessage('剪贴板为空。');
      }
    } catch (err) {
      setStatusMessage(`读取剪贴板失败：${err instanceof Error ? err.message : String(err)}`);
    }
  }

  async function handleSendToAlba() {
    if (incomingImages.length === 0 || submitting) return;
    setSubmitting(true);
    setUploadProgress({ done: 0, total: incomingImages.length });
    setStatusMessage('');

    const parsedTags = tagsText
      .split(/[,，\s]+/)
      .map((t) => t.trim())
      .filter(Boolean);

    try {
      let dedupCount = 0;
      for (let i = 0; i < incomingImages.length; i++) {
        const img = incomingImages[i]!;
        const res = await enqueueOfflineInspiration({
          sourceUri: img.uri,
          filename: img.filename,
          mimeType: img.mimeType,
          sceneBucket: effectiveScene,
          polarity,
          note: note.trim(),
          tags: parsedTags,
          autoAnalyzeWithLlm,
          sourceApp: img.sourceApp,
        });
        if (res.deduplicated) dedupCount += 1;
        setUploadProgress({ done: i + 1, total: incomingImages.length });
      }

      const token = await getRemoteDeviceToken();
      if (settings.serverUrl.trim()) {
        const flush = await flushOutboxToDesktop({
          serverUrl: settings.serverUrl,
          deviceToken: token || undefined,
        });
        if (flush.synced > 0 && flush.failed === 0) {
          setStatusMessage(
            `已发送 ${flush.synced} 张参考图到电脑${dedupCount > 0 ? `（其中 ${dedupCount} 张电脑上已有，没有重复保存）` : ''}。` +
              (flush.deferred ? `其中 ${flush.deferred} 张已送达电脑，等电脑端开启分析后再处理。` : ''),
          );
        } else {
          setStatusMessage(
            `已存进待同步列表，连上电脑后会自动发送（还有 ${flush.remaining} 张待发送）。`,
          );
        }
      } else {
        setStatusMessage(
          `已存进待同步列表（共 ${incomingImages.length} 张），到「连接」页连上电脑后自动发送。`,
        );
      }

      onConsumeIncoming();
      setNote('');
      setTagsText('');
      onOutboxChanged();
    } catch (err) {
      setStatusMessage(`没能保存：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setSubmitting(false);
      setUploadProgress(null);
    }
  }

  async function handleManualRetryOutbox() {
    if (!settings.serverUrl.trim()) {
      setStatusMessage('还没连接电脑，请先到「连接」页连接。');
      onOpenSettings();
      return;
    }
    setRetrying(true);
    try {
      const token = await getRemoteDeviceToken();
      const summary = await flushOutboxToDesktop({
        serverUrl: settings.serverUrl,
        deviceToken: token || undefined,
      });
      await listOutboxEntries();
      onOutboxChanged();
      if (summary.synced > 0 && summary.remaining === 0) {
        setStatusMessage(`待同步的照片已全部发送（${summary.synced} 张）。`);
      } else if (summary.attempted === 0) {
        setStatusMessage('现在没有待发送的照片。');
      } else {
        setStatusMessage(`已发送 ${summary.synced} 张，还有 ${summary.remaining} 张会在连上电脑后继续发送。`);
      }
    } catch (err) {
      setStatusMessage(`发送失败：${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setRetrying(false);
    }
  }

  return (
    <ScrollView
      style={[styles.container, { backgroundColor: p.canvas }]}
      contentContainerStyle={styles.content}
      keyboardShouldPersistTaps="handled"
    >
      <View style={styles.header}>
        <View>
          <Text style={[styles.title, { color: p.text }]}>随手收图</Text>
          <Text style={[styles.subtitle, { color: p.muted }]}>
            系统分享 · 相册 · 剪贴板 · 没网也能先存着
          </Text>
        </View>
        <ConnectionPill
          palette={p}
          state={connection.state}
          serverName={connection.serverName}
          pendingCount={pendingOutboxCount}
          onPress={onOpenSettings}
        />
      </View>

      {/* Quick acquisition bar */}
      <View style={[styles.card, { backgroundColor: p.panel, borderColor: p.border }]}>
        <View style={styles.actionRow}>
          <Pressable
            style={[styles.sourceBtn, { backgroundColor: p.surface, borderColor: p.border }]}
            onPress={pickFromGallery}
          >
            <Ionicons name="images-outline" size={18} color={p.accent} />
            <Text style={[styles.sourceBtnText, { color: p.text }]}>相册多选</Text>
          </Pressable>
          <Pressable
            style={[styles.sourceBtn, { backgroundColor: p.surface, borderColor: p.border }]}
            onPress={captureWithCamera}
          >
            <Ionicons name="camera-outline" size={18} color={p.accent} />
            <Text style={[styles.sourceBtnText, { color: p.text }]}>随手拍</Text>
          </Pressable>
          <Pressable
            style={[styles.sourceBtn, { backgroundColor: p.surface, borderColor: p.border }]}
            onPress={pasteFromClipboard}
          >
            <Ionicons name="clipboard-outline" size={18} color={p.accent} />
            <Text style={[styles.sourceBtnText, { color: p.text }]}>粘贴图</Text>
          </Pressable>
        </View>

        {incomingImages.length > 0 ? (
          <View style={styles.previewSection}>
            <View style={styles.previewHeader}>
              <Text style={[styles.sectionLabel, { color: p.muted }]}>
                本次待收参考图（{incomingImages.length} 张）
              </Text>
              <Pressable onPress={onConsumeIncoming}>
                <Text style={[styles.clearText, { color: p.muted }]}>清空</Text>
              </Pressable>
            </View>
            <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.thumbStrip}>
              {incomingImages.map((img, idx) => (
                <View key={`${img.uri}_${idx}`} style={[styles.thumbBox, { borderColor: p.borderStrong }]}>
                  <Image source={{ uri: img.uri }} style={styles.thumbImg} resizeMode="cover" />
                  {img.sourceApp ? (
                    <View style={[styles.thumbTag, { backgroundColor: p.panelGlass }]}>
                      <Text style={[styles.thumbTagText, { color: p.text }]} numberOfLines={1}>
                        {img.sourceApp}
                      </Text>
                    </View>
                  ) : null}
                </View>
              ))}
            </ScrollView>
          </View>
        ) : (
          <View style={[styles.emptyDrop, { backgroundColor: p.surface, borderColor: p.border }]}>
            <Ionicons name="share-outline" size={24} color={p.subtle} />
            <Text style={[styles.emptyTitle, { color: p.text }]}>在任何 App 点系统「分享」选 Alba 晨曦</Text>
            <Text style={[styles.emptyHint, { color: p.muted }]}>
              在小红书、Instagram、相册或浏览器里看到好片，一键发给 Alba；地铁上没网也会先存在手机里，同一张图不会重复保存。
            </Text>
          </View>
        )}
      </View>

      {/* Scene bucket + Polarity + Taste note */}
      <View style={[styles.card, { backgroundColor: p.panel, borderColor: p.border }]}>
        <Text style={[styles.sectionLabel, { color: p.muted }]}>场景分类（和电脑端一致）</Text>
        <View style={styles.chipWrap}>
          {SCENE_BUCKET_OPTIONS.map((item) => {
            const active = !customScene.trim() && sceneBucket === item.id;
            return (
              <Pressable
                key={item.id}
                onPress={() => {
                  setCustomScene('');
                  setSceneBucket(item.id);
                }}
                style={[
                  styles.chip,
                  {
                    backgroundColor: active ? p.accentSoft : p.surface,
                    borderColor: active ? p.accent : p.border,
                  },
                ]}
              >
                <Text style={[styles.chipText, { color: active ? p.accent : p.text }]}>{item.label}</Text>
              </Pressable>
            );
          })}
        </View>
        <TextInput
          value={customScene}
          onChangeText={setCustomScene}
          placeholder="或直接输入自定义场景（如：雪山日出、胶片扫街）"
          placeholderTextColor={p.subtle}
          style={[styles.input, { backgroundColor: p.surface, borderColor: p.border, color: p.text }]}
        />

        <Text style={[styles.sectionLabel, { color: p.muted, marginTop: 14 }]}>喜欢程度</Text>
        <View style={styles.polarityRow}>
          {POLARITY_OPTIONS.map((opt) => {
            const active = polarity === opt.id;
            const activeColor = opt.id === 'avoid' ? p.danger : p.accent;
            return (
              <Pressable
                key={opt.id}
                onPress={() => setPolarity(opt.id)}
                style={[
                  styles.polarityBtn,
                  {
                    backgroundColor: active ? p.surfaceHover : p.surface,
                    borderColor: active ? activeColor : p.border,
                  },
                ]}
              >
                <Text style={[styles.polaritySymbol, { color: active ? activeColor : p.muted }]}>
                  {opt.symbol}
                </Text>
                <Text style={[styles.polarityLabel, { color: active ? p.text : p.muted }]}>
                  {opt.label}
                </Text>
              </Pressable>
            );
          })}
        </View>

        <Text style={[styles.sectionLabel, { color: p.muted, marginTop: 14 }]}>一句话备注</Text>
        <TextInput
          value={note}
          onChangeText={setNote}
          placeholder="例：喜欢这个高光通透感和克制暗部，暗部保留冷青细节"
          placeholderTextColor={p.subtle}
          multiline
          style={[styles.input, styles.noteInput, { backgroundColor: p.surface, borderColor: p.border, color: p.text }]}
        />

        <TextInput
          value={tagsText}
          onChangeText={setTagsText}
          placeholder="可选标签（用空格或逗号分隔）"
          placeholderTextColor={p.subtle}
          style={[styles.input, { backgroundColor: p.surface, borderColor: p.border, color: p.text, marginTop: 8 }]}
        />

        <View style={styles.switchRow}>
          <View style={styles.switchTextCol}>
            <Text style={[styles.switchTitle, { color: p.text }]}>让电脑自动分析这张图的风格</Text>
            <Text style={[styles.switchSub, { color: p.muted }]}>
              同步到电脑后，自动总结光比、色调、调色方向和你的偏好
            </Text>
          </View>
          <Switch
            value={autoAnalyzeWithLlm}
            onValueChange={setAutoAnalyzeWithLlm}
            trackColor={{ false: p.surface, true: p.accentSoft }}
            thumbColor={autoAnalyzeWithLlm ? p.accent : p.subtle}
          />
        </View>

        <Pressable
          onPress={handleSendToAlba}
          disabled={incomingImages.length === 0 || submitting}
          style={[
            styles.primaryBtn,
            {
              backgroundColor: incomingImages.length === 0 ? p.surface : p.accent,
              opacity: submitting ? 0.75 : 1,
            },
          ]}
        >
          {submitting ? (
            <ActivityIndicator size="small" color={p.accentFg} />
          ) : (
            <Ionicons
              name="paper-plane-outline"
              size={17}
              color={incomingImages.length === 0 ? p.subtle : p.accentFg}
            />
          )}
          <Text
            style={[
              styles.primaryBtnText,
              { color: incomingImages.length === 0 ? p.subtle : p.accentFg },
            ]}
          >
            {uploadProgress
              ? `正在保存 ${uploadProgress.done}/${uploadProgress.total}…`
              : incomingImages.length > 0
                ? `发送 ${incomingImages.length} 张到电脑`
                : '请先选择或分享图片'}
          </Text>
        </Pressable>

        {statusMessage ? (
          <Text style={[styles.statusText, { color: p.accent }]}>{statusMessage}</Text>
        ) : null}
      </View>

      {/* Offline Outbox Queue Status Card */}
      {pendingItems.length > 0 && (
        <View style={[styles.card, { backgroundColor: p.panel, borderColor: p.border }]}>
          <View style={styles.previewHeader}>
            <Text style={[styles.sectionLabel, { color: p.text }]}>
              待同步列表（{pendingItems.length}）
            </Text>
            <Pressable
              onPress={handleManualRetryOutbox}
              disabled={retrying}
              style={[styles.retryBtn, { backgroundColor: p.accentSoft }]}
            >
              <Text style={[styles.retryBtnText, { color: p.accent }]}>
                {retrying ? '发送中…' : '立即发送'}
              </Text>
            </Pressable>
          </View>
          {pendingItems.slice(0, 5).map((item) => (
            <View key={item.id} style={[styles.outboxRow, { borderTopColor: p.border }]}>
              <View style={{ flex: 1 }}>
                <Text style={[styles.outboxFile, { color: p.text }]} numberOfLines={1}>
                  {item.filename}
                </Text>
                <Text style={[styles.outboxMeta, { color: p.muted }]} numberOfLines={1}>
                  已尝试发送 {item.attempts} 次
                  {item.lastError ? ` · ${item.lastError}` : ''}
                </Text>
              </View>
              <Text style={[styles.outboxStatus, { color: item.status === 'failed' ? p.danger : p.accent }]}>
                {item.status === 'uploading' ? '发送中' : item.status === 'failed' ? '稍后重试' : '等待发送'}
              </Text>
            </View>
          ))}
        </View>
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  content: { padding: 16, gap: 14, paddingBottom: 32 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 10,
  },
  title: { fontSize: 22, fontWeight: '700', letterSpacing: -0.3 },
  subtitle: { fontSize: 12, marginTop: 2 },
  card: {
    borderRadius: 16,
    borderWidth: StyleSheet.hairlineWidth,
    padding: 14,
  },
  actionRow: {
    flexDirection: 'row',
    gap: 8,
  },
  sourceBtn: {
    flex: 1,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 6,
    paddingVertical: 11,
    borderRadius: 12,
    borderWidth: StyleSheet.hairlineWidth,
  },
  sourceBtnText: { fontSize: 13, fontWeight: '600' },
  previewSection: { marginTop: 14 },
  previewHeader: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    marginBottom: 8,
  },
  clearText: { fontSize: 12 },
  thumbStrip: { gap: 10 },
  thumbBox: {
    width: 96,
    height: 96,
    borderRadius: 12,
    overflow: 'hidden',
    borderWidth: StyleSheet.hairlineWidth,
  },
  thumbImg: { width: '100%', height: '100%' },
  thumbTag: {
    position: 'absolute',
    left: 4,
    right: 4,
    bottom: 4,
    borderRadius: 6,
    paddingHorizontal: 5,
    paddingVertical: 2,
  },
  thumbTagText: { fontSize: 10 },
  emptyDrop: {
    marginTop: 12,
    borderRadius: 12,
    borderWidth: StyleSheet.hairlineWidth,
    padding: 16,
    alignItems: 'center',
    gap: 6,
  },
  emptyTitle: { fontSize: 14, fontWeight: '600', textAlign: 'center' },
  emptyHint: { fontSize: 12, textAlign: 'center', lineHeight: 18 },
  sectionLabel: { fontSize: 12, fontWeight: '600', marginBottom: 8 },
  chipWrap: { flexDirection: 'row', flexWrap: 'wrap', gap: 7, marginBottom: 10 },
  chip: {
    paddingHorizontal: 11,
    paddingVertical: 6,
    borderRadius: 999,
    borderWidth: StyleSheet.hairlineWidth,
  },
  chipText: { fontSize: 12, fontWeight: '500' },
  input: {
    borderRadius: 10,
    borderWidth: StyleSheet.hairlineWidth,
    paddingHorizontal: 12,
    paddingVertical: 10,
    fontSize: 13,
  },
  noteInput: { minHeight: 68, textAlignVertical: 'top' },
  polarityRow: { flexDirection: 'row', gap: 8 },
  polarityBtn: {
    flex: 1,
    alignItems: 'center',
    paddingVertical: 9,
    borderRadius: 10,
    borderWidth: 1,
    gap: 2,
  },
  polaritySymbol: { fontSize: 15, fontWeight: '700' },
  polarityLabel: { fontSize: 11, fontWeight: '600' },
  switchRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: 12,
    marginTop: 14,
    marginBottom: 14,
  },
  switchTextCol: { flex: 1 },
  switchTitle: { fontSize: 13, fontWeight: '600' },
  switchSub: { fontSize: 11, marginTop: 2, lineHeight: 16 },
  primaryBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 8,
    paddingVertical: 13,
    borderRadius: 12,
  },
  primaryBtnText: { fontSize: 14, fontWeight: '700' },
  statusText: { fontSize: 12, marginTop: 10, lineHeight: 18 },
  retryBtn: { paddingHorizontal: 10, paddingVertical: 5, borderRadius: 999 },
  retryBtnText: { fontSize: 12, fontWeight: '600' },
  outboxRow: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 10,
    paddingVertical: 9,
    borderTopWidth: StyleSheet.hairlineWidth,
  },
  outboxFile: { fontSize: 13, fontWeight: '500' },
  outboxMeta: { fontSize: 11, marginTop: 2 },
  outboxStatus: { fontSize: 11, fontWeight: '600' },
});
