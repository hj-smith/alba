import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Image,
  Modal,
  Pressable,
  RefreshControl,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import SwatchRow from '../components/SwatchRow';
import StudioCommandButton from '../components/StudioCommandButton';
import { useDesktopStatus } from '../engine/connectionState';
import {
  buildAuthImageSource,
  listInspirations,
  patchInspiration,
  restoreInspiration,
  softDeleteInspiration,
} from '../engine/syncProtocol';
import {
  listLocalInspirations,
  updateLocalInspirationMetadata,
  upsertLocalInspiration,
} from '../storage/outbox';
import { getRemoteDeviceToken } from '../storage/secrets';
import type { AlbaPalette } from '../theme';
import {
  polarityInfo,
  SCENE_BUCKET_OPTIONS,
  sceneBucketLabel,
  type AppSettings,
  type InspirationItem,
  type ReversedRecipe,
  type StyleGeneCard,
} from '../types';

type Props = {
  palette: AlbaPalette;
  settings: AppSettings;
  refreshTick: number;
  onChanged: () => void;
};

const PARAMETERS = [
  ['exposure_ev', '曝光'], ['contrast', '反差'], ['highlights', '高光'],
  ['shadows', '阴影'], ['saturation', '饱和'], ['vibrance', '自然饱和'],
  ['temperature_k', '色温'],
] as const;

function RecipeCard({ palette: p, recipe, children }: React.PropsWithChildren<{
  palette: AlbaPalette;
  recipe: ReversedRecipe;
}>) {
  return (
    <View style={[styles.recipe, { backgroundColor: p.surface, borderColor: p.borderStrong }]}>
      <View style={styles.parameters}>
        <Ionicons name="options-outline" size={18} color={p.accent} />
        <Text style={[styles.recipeTitle, { color: p.text }]}>调色参数方案</Text>
        {recipe.mood ? (
          <Text style={[styles.mood, { backgroundColor: p.accentSoft, color: p.accent }]}>{recipe.mood}</Text>
        ) : null}
      </View>
      <View style={styles.parameters}>
        {PARAMETERS.map(([key, label]) => {
          const value = recipe[key];
          if (typeof value !== 'number') return null;
          const unit = key === 'exposure_ev' ? ' EV' : key === 'temperature_k' ? ' K' : '';
          const sign = value > 0 && key !== 'temperature_k' ? '+' : '';
          return (
            <View key={key} style={[styles.parameter, { backgroundColor: p.panel }]}>
              <Text style={{ color: p.muted, fontSize: 12 }}>{label}</Text>
              <Text style={[styles.value, { color: p.text }]}>{sign}{Number(value.toFixed(3))}{unit}</Text>
            </View>
          );
        })}
      </View>
      {recipe.summary ? <Text style={[styles.geneLine, { color: p.muted }]}>{recipe.summary}</Text> : null}
      {children}
    </View>
  );
}

function geneLines(card: StyleGeneCard) {
  const rows = [
    ['光比', card.lightingRatio], ['色调', card.colorTone],
    ['调色方向', card.whiteboxDirection], ['你的偏好', card.explicitMemory],
  ];
  return rows.filter(([, value], i) => value && rows.findIndex((row) => row[1] === value) === i);
}

export default function InspirationsScreen({ palette: p, settings, refreshTick, onChanged }: Props) {
  const connection = useDesktopStatus();
  const [items, setItems] = useState<InspirationItem[]>([]);
  const [showTrash, setShowTrash] = useState(false);
  const [sceneFilter, setSceneFilter] = useState<string>('all');
  const [refreshing, setRefreshing] = useState(false);
  const [selected, setSelected] = useState<InspirationItem | null>(null);
  const [editNote, setEditNote] = useState('');
  const [editTags, setEditTags] = useState('');
  const [editScene, setEditScene] = useState('');
  const [feedback, setFeedback] = useState('');
  const [authToken, setAuthToken] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setRefreshing(true);
    try {
      const local = await listLocalInspirations(true);
      const merged = new Map<string, InspirationItem>();
      for (const item of local) merged.set(item.sha256 || item.id, item);

      const token = await getRemoteDeviceToken();
      setAuthToken(token || null);
      if (settings.serverUrl.trim() && connection.state === 'connected') {
        try {
          const remote = await listInspirations(
            { serverUrl: settings.serverUrl, deviceToken: token || undefined },
            { includeDeleted: true },
          );
          for (const r of remote) {
            const existingLocal = merged.get(r.sha256 || r.id);
            const normalized: InspirationItem = {
              ...r,
              imageUri: existingLocal?.imageUri?.startsWith('file:') ? existingLocal.imageUri : r.imageUri,
              syncStatus: 'synced',
            };
            merged.set(normalized.sha256 || normalized.id, normalized);
            await upsertLocalInspiration(normalized);
          }
        } catch {
          // Keep local offline cache seamlessly when remote request blips
        }
      }

      const sorted = [...merged.values()].sort((a, b) => b.updatedAt.localeCompare(a.updatedAt));
      setItems(sorted);
    } finally {
      setRefreshing(false);
    }
  }, [connection.state, settings.serverUrl]);

  useEffect(() => {
    void loadAll();
  }, [loadAll, refreshTick]);

  const filtered = useMemo(() => {
    return items.filter((item) => {
      const isDeleted = Boolean(item.deletedAt);
      if (showTrash !== isDeleted) return false;
      if (sceneFilter !== 'all' && item.sceneBucket !== sceneFilter) return false;
      return true;
    });
  }, [items, sceneFilter, showTrash]);

  const leftCol = useMemo(() => filtered.filter((_, idx) => idx % 2 === 0), [filtered]);
  const rightCol = useMemo(() => filtered.filter((_, idx) => idx % 2 === 1), [filtered]);

  function openDetail(item: InspirationItem) {
    setSelected(item);
    setEditNote(item.note);
    setEditTags(item.tags.join(', '));
    setEditScene(item.sceneBucket);
    setFeedback('');
  }

  async function saveEdits() {
    if (!selected) return;
    const tags = editTags
      .split(/[,，\s]+/)
      .map((t) => t.trim())
      .filter(Boolean);
    const nextScene = editScene.trim() || selected.sceneBucket;

    await updateLocalInspirationMetadata(selected.id, {
      note: editNote.trim(),
      tags,
      sceneBucket: nextScene,
    });

    if (settings.serverUrl.trim() && connection.state === 'connected' && selected.syncStatus === 'synced') {
      const token = await getRemoteDeviceToken();
      try {
        await patchInspiration(
          { serverUrl: settings.serverUrl, deviceToken: token || undefined },
          selected.id,
          { note: editNote.trim(), tags, sceneBucket: nextScene },
        );
      } catch (err) {
        setFeedback(`已保存在手机上，稍后会自动同步到电脑：${err instanceof Error ? err.message : String(err)}`);
      }
    }
    setSelected(null);
    onChanged();
    void loadAll();
  }

  async function handleSoftDelete(item: InspirationItem) {
    const now = new Date().toISOString();
    await updateLocalInspirationMetadata(item.id, { deletedAt: now });
    if (settings.serverUrl.trim() && connection.state === 'connected' && item.syncStatus === 'synced') {
      const token = await getRemoteDeviceToken();
      await softDeleteInspiration(
        { serverUrl: settings.serverUrl, deviceToken: token || undefined },
        item.id,
      ).catch(() => {});
    }
    setSelected(null);
    onChanged();
    void loadAll();
  }

  async function handleRestore(item: InspirationItem) {
    await updateLocalInspirationMetadata(item.id, { deletedAt: null });
    if (settings.serverUrl.trim() && connection.state === 'connected' && item.syncStatus === 'synced') {
      const token = await getRemoteDeviceToken();
      await restoreInspiration(
        { serverUrl: settings.serverUrl, deviceToken: token || undefined },
        item.id,
      ).catch(() => {});
    }
    setSelected(null);
    onChanged();
    void loadAll();
  }

  function renderCard(item: InspirationItem, tall: boolean) {
    const pol = polarityInfo(item.polarity);
    const localUri = item.imageUri?.startsWith('file:') ? item.imageUri : '';
    const previewUri =
      connection.state === 'connected'
        ? item.thumbnailUrl || localUri || item.imageUri
        : localUri || item.thumbnailUrl || item.imageUri;
    return (
      <Pressable
        key={item.id}
        onPress={() => openDetail(item)}
        style={[styles.card, { backgroundColor: p.panel, borderColor: p.border }]}
      >
        <View style={[styles.imageWrap, { height: tall ? 184 : 148, backgroundColor: p.surface }]}>
          {previewUri ? (
            <Image source={buildAuthImageSource(previewUri, authToken)} style={styles.image} resizeMode="cover" />
          ) : (
            <Ionicons name="image-outline" size={26} color={p.subtle} />
          )}
          <View style={[styles.syncBadge, { backgroundColor: p.panelGlass }]}>
            <Text style={[styles.syncBadgeText, { color: item.syncStatus === 'synced' ? p.ok : p.accent }]}>
              {item.syncStatus === 'synced' ? '已同步' : '本地暂存'}
            </Text>
          </View>
        </View>

        <View style={styles.cardBody}>
          <View style={styles.metaTop}>
            <Text style={[styles.sceneTag, { color: p.accent, backgroundColor: p.accentSoft }]}>
              {sceneBucketLabel(item.sceneBucket)}
            </Text>
            <Text style={[styles.polarityText, { color: item.polarity === 'avoid' ? p.danger : p.muted }]}>
              {pol.symbol} {pol.label}
            </Text>
          </View>

          {item.oklabSwatches.length > 0 && (
            <View style={{ marginTop: 6 }}>
              <SwatchRow swatches={item.oklabSwatches} palette={p} size={11} />
            </View>
          )}

          {item.note ? (
            <Text style={[styles.notePreview, { color: p.text }]} numberOfLines={2}>
              {item.note}
            </Text>
          ) : null}

          {item.styleCard ? (
            <View style={[styles.geneHint, { backgroundColor: p.surface }]}>
              <Text style={[styles.geneHintText, { color: p.muted }]} numberOfLines={2}>
                {item.styleCard.reversedRecipe
                  ? ['调色参数方案', item.styleCard.reversedRecipe.mood || item.styleCard.reversedRecipe.summary].filter(Boolean).join(' · ')
                  : geneLines(item.styleCard).map(([, value]) => value).join(' · ') || '风格分析卡'}
              </Text>
            </View>
          ) : item.syncStatus === 'synced' && item.autoAnalyzeWithLlm ? (
            <View style={[styles.geneHint, { backgroundColor: p.surface }]}>
              <Text style={[styles.geneHintText, { color: p.accent }]} numberOfLines={2}>
                已送达电脑，等待大模型分析
              </Text>
            </View>
          ) : null}
        </View>
      </Pressable>
    );
  }

  return (
    <View style={[styles.container, { backgroundColor: p.canvas }]}>
      <View style={styles.header}>
        <View>
          <Text style={[styles.title, { color: p.text }]}>灵感库</Text>
          <Text style={[styles.subtitle, { color: p.muted }]}>
            {showTrash ? '回收站 · 随时找回' : `全部参考图 · ${filtered.length} 张`}
          </Text>
        </View>
        <Pressable
          onPress={() => setShowTrash((v) => !v)}
          style={[
            styles.trashToggle,
            { backgroundColor: showTrash ? p.accentSoft : p.panel, borderColor: p.border },
          ]}
        >
          <Ionicons
            name={showTrash ? 'arrow-undo-outline' : 'trash-outline'}
            size={15}
            color={showTrash ? p.accent : p.muted}
          />
          <Text style={[styles.trashToggleText, { color: showTrash ? p.accent : p.text }]}>
            {showTrash ? '返回主库' : '回收站'}
          </Text>
        </Pressable>
      </View>

      <ScrollView
        horizontal
        showsHorizontalScrollIndicator={false}
        style={styles.filterBar}
        contentContainerStyle={styles.filterContent}
      >
        <Pressable
          onPress={() => setSceneFilter('all')}
          style={[
            styles.filterChip,
            {
              backgroundColor: sceneFilter === 'all' ? p.accentSoft : p.panel,
              borderColor: sceneFilter === 'all' ? p.accent : p.border,
            },
          ]}
        >
          <Text style={[styles.filterText, { color: sceneFilter === 'all' ? p.accent : p.text }]}>全部</Text>
        </Pressable>
        {SCENE_BUCKET_OPTIONS.map((opt) => {
          const active = sceneFilter === opt.id;
          return (
            <Pressable
              key={opt.id}
              onPress={() => setSceneFilter(opt.id)}
              style={[
                styles.filterChip,
                {
                  backgroundColor: active ? p.accentSoft : p.panel,
                  borderColor: active ? p.accent : p.border,
                },
              ]}
            >
              <Text style={[styles.filterText, { color: active ? p.accent : p.text }]}>{opt.label}</Text>
            </Pressable>
          );
        })}
      </ScrollView>

      <ScrollView
        style={{ flex: 1 }}
        contentContainerStyle={styles.masonryScroll}
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={loadAll} tintColor={p.accent} />}
      >
        {filtered.length === 0 ? (
          <View style={[styles.emptyBox, { backgroundColor: p.panel, borderColor: p.border }]}>
            <Ionicons name="sparkles-outline" size={26} color={p.subtle} />
            <Text style={[styles.emptyTitle, { color: p.text }]}>
              {showTrash ? '回收站是空的' : '还没有参考图'}
            </Text>
            <Text style={[styles.emptyHint, { color: p.muted }]}>
              {showTrash
                ? '删除的参考图会先放在这里，随时可以恢复。'
                : '在「收图」页选图，或从手机上其他 App 分享照片给 Alba，这里就会显示画面主色调和风格分析。'}
            </Text>
          </View>
        ) : (
          <View style={styles.masonryRow}>
            <View style={styles.masonryCol}>{leftCol.map((item, idx) => renderCard(item, idx % 2 === 0))}</View>
            <View style={styles.masonryCol}>{rightCol.map((item, idx) => renderCard(item, idx % 2 === 1))}</View>
          </View>
        )}
      </ScrollView>

      {/* Inspiration Detail + Style Gene Card Modal */}
      <Modal visible={Boolean(selected)} animationType="slide" transparent onRequestClose={() => setSelected(null)}>
        <View style={styles.modalBackdrop}>
          <View style={[styles.modalSheet, { backgroundColor: p.panel, borderColor: p.borderStrong }]}>
            {selected && (
              <ScrollView keyboardShouldPersistTaps="handled" automaticallyAdjustKeyboardInsets
                showsVerticalScrollIndicator={false} contentContainerStyle={{ gap: 12, paddingBottom: 16 }}>
                <View style={styles.modalHeader}>
                  <Text style={[styles.modalTitle, { color: p.text }]}>风格分析与备注</Text>
                  <Pressable onPress={() => setSelected(null)}>
                    <Ionicons name="close" size={22} color={p.muted} />
                  </Pressable>
                </View>

                <Image
                  source={buildAuthImageSource(
                    connection.state === 'connected'
                      ? selected.thumbnailUrl || selected.imageUri
                      : selected.imageUri?.startsWith('file:')
                        ? selected.imageUri
                        : selected.thumbnailUrl || selected.imageUri,
                    authToken,
                  )}
                  style={[styles.detailImage, { backgroundColor: p.surface }]}
                  resizeMode="contain"
                />

                {selected.oklabSwatches.length > 0 && (
                  <View style={styles.swatchSection}>
                    <Text style={[styles.fieldLabel, { color: p.muted }]}>画面主色调</Text>
                    <SwatchRow swatches={selected.oklabSwatches} palette={p} size={18} />
                  </View>
                )}

                {selected.styleCard?.reversedRecipe && (
                  <RecipeCard palette={p} recipe={selected.styleCard.reversedRecipe}>
                    <StudioCommandButton
                      key={selected.id}
                      palette={p}
                      target={{ serverUrl: settings.serverUrl, deviceToken: authToken ?? undefined }}
                      payload={{
                        command: 'apply_inspiration', targetId: selected.id,
                        prompt: selected.note || '套用这张灵感的调色',
                      }}
                      label="在电脑上套用到当前照片"
                      disabledReason={selected.deletedAt ? '请先恢复这张灵感图' :
                        selected.syncStatus !== 'synced' ? '等待灵感图同步到电脑' : undefined}
                    />
                  </RecipeCard>
                )}

                {selected.styleCard && geneLines(selected.styleCard).length > 0 ? (
                  <View style={[styles.geneCard, { backgroundColor: p.surface, borderColor: p.border }]}>
                    <Text style={[styles.geneTitle, { color: p.accent }]}>
                      风格分析卡{selected.styleCard.modelName ? ` · ${selected.styleCard.modelName}` : ''}
                    </Text>
                    {geneLines(selected.styleCard).map(([label, value]) => (
                      <Text key={label} style={[styles.geneLine, { color: p.text }]}>
                        {selected.styleCard?.lightingRatio === selected.styleCard?.colorTone && label === '光比'
                          ? value : `${label} · ${value}`}
                      </Text>
                    ))}
                  </View>
                ) : selected.styleCard?.reversedRecipe ? null : (
                  <View style={[styles.geneCard, { backgroundColor: p.surface, borderColor: p.border }]}>
                    <Text style={[styles.geneLine, { color: selected.syncStatus === 'synced' && selected.autoAnalyzeWithLlm ? p.accent : p.muted }]}>
                      {selected.syncStatus === 'synced' && selected.autoAnalyzeWithLlm
                        ? '已送达电脑，等待大模型分析。电脑端开启分析后才会生成风格分析卡，现在还没有结果。'
                        : '同步到电脑后，大模型会自动总结这张图的光比、色调、调色方向和你的偏好。'}
                    </Text>
                  </View>
                )}

                <Text style={[styles.fieldLabel, { color: p.muted }]}>场景</Text>
                <TextInput
                  value={editScene}
                  onChangeText={setEditScene}
                  style={[styles.input, { backgroundColor: p.surface, borderColor: p.border, color: p.text }]}
                />

                <Text style={[styles.fieldLabel, { color: p.muted }]}>备注</Text>
                <TextInput
                  value={editNote}
                  onChangeText={setEditNote}
                  multiline
                  style={[styles.input, { minHeight: 64, backgroundColor: p.surface, borderColor: p.border, color: p.text }]}
                />

                <Text style={[styles.fieldLabel, { color: p.muted }]}>标签（用逗号或空格分隔）</Text>
                <TextInput
                  value={editTags}
                  onChangeText={setEditTags}
                  style={[styles.input, { backgroundColor: p.surface, borderColor: p.border, color: p.text }]}
                />

                {feedback ? <Text style={{ fontSize: 12, color: p.accent }}>{feedback}</Text> : null}

                <View style={styles.modalActions}>
                  {selected.deletedAt ? (
                    <Pressable
                      onPress={() => handleRestore(selected)}
                      style={[styles.secondaryBtn, { borderColor: p.ok }]}
                    >
                      <Text style={[styles.secondaryBtnText, { color: p.ok }]}>从回收站恢复</Text>
                    </Pressable>
                  ) : (
                    <Pressable
                      onPress={() => handleSoftDelete(selected)}
                      style={[styles.secondaryBtn, { borderColor: p.danger }]}
                    >
                      <Text style={[styles.secondaryBtnText, { color: p.danger }]}>移入回收站</Text>
                    </Pressable>
                  )}
                  <Pressable onPress={saveEdits} style={[styles.saveBtn, { backgroundColor: p.accent }]}>
                    <Text style={[styles.saveBtnText, { color: p.accentFg }]}>保存修改</Text>
                  </Pressable>
                </View>
              </ScrollView>
            )}
          </View>
        </View>
      </Modal>
    </View>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  header: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 16,
    paddingTop: 14,
    paddingBottom: 10,
  },
  title: { fontSize: 22, fontWeight: '700', letterSpacing: -0.3 },
  subtitle: { fontSize: 12, marginTop: 2 },
  trashToggle: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
    paddingHorizontal: 11,
    paddingVertical: 6,
    borderRadius: 999,
    borderWidth: StyleSheet.hairlineWidth,
  },
  trashToggleText: { fontSize: 12, fontWeight: '600' },
  filterBar: { maxHeight: 42 },
  filterContent: { paddingHorizontal: 16, gap: 7, alignItems: 'center' },
  filterChip: {
    paddingHorizontal: 11,
    paddingVertical: 6,
    borderRadius: 999,
    borderWidth: StyleSheet.hairlineWidth,
  },
  filterText: { fontSize: 12, fontWeight: '500' },
  masonryScroll: { padding: 14, paddingBottom: 30 },
  masonryRow: { flexDirection: 'row', gap: 10 },
  masonryCol: { flex: 1, gap: 10 },
  card: {
    borderRadius: 14,
    borderWidth: StyleSheet.hairlineWidth,
    overflow: 'hidden',
  },
  imageWrap: {
    width: '100%',
    alignItems: 'center',
    justifyContent: 'center',
  },
  image: { width: '100%', height: '100%' },
  syncBadge: {
    position: 'absolute',
    top: 7,
    right: 7,
    paddingHorizontal: 7,
    paddingVertical: 3,
    borderRadius: 999,
  },
  syncBadgeText: { fontSize: 10, fontWeight: '600' },
  cardBody: { padding: 10 },
  metaTop: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 6 },
  sceneTag: { fontSize: 10, fontWeight: '600', paddingHorizontal: 6, paddingVertical: 2, borderRadius: 6 },
  polarityText: { fontSize: 10, fontWeight: '600' },
  notePreview: { fontSize: 12, marginTop: 6, lineHeight: 17 },
  geneHint: { marginTop: 7, padding: 7, borderRadius: 8 },
  geneHintText: { fontSize: 11, lineHeight: 15 },
  emptyBox: {
    borderRadius: 16,
    borderWidth: StyleSheet.hairlineWidth,
    padding: 28,
    alignItems: 'center',
    gap: 8,
    marginTop: 18,
  },
  emptyTitle: { fontSize: 15, fontWeight: '600' },
  emptyHint: { fontSize: 12, textAlign: 'center', lineHeight: 18 },
  modalBackdrop: {
    flex: 1,
    backgroundColor: 'rgba(0, 0, 0, 0.65)',
    justifyContent: 'flex-end',
  },
  modalSheet: {
    maxHeight: '88%',
    borderTopLeftRadius: 20,
    borderTopRightRadius: 20,
    borderTopWidth: StyleSheet.hairlineWidth,
    padding: 16,
  },
  modalHeader: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  modalTitle: { fontSize: 16, fontWeight: '700' },
  detailImage: { width: '100%', height: 220, borderRadius: 12 },
  swatchSection: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  geneCard: { borderRadius: 12, borderWidth: StyleSheet.hairlineWidth, padding: 12, gap: 5 },
  recipe: { borderRadius: 16, borderWidth: StyleSheet.hairlineWidth, padding: 14, gap: 12 },
  recipeTitle: { fontWeight: '700', fontSize: 15, flexGrow: 1 },
  parameters: { flexDirection: 'row', flexWrap: 'wrap', gap: 7, alignItems: 'center' },
  parameter: { flexDirection: 'row', alignItems: 'center', gap: 6, borderRadius: 24, paddingVertical: 7, paddingHorizontal: 11 },
  value: { fontVariant: ['tabular-nums'], fontSize: 13, fontWeight: '600' },
  mood: { borderRadius: 8, paddingVertical: 4, paddingHorizontal: 8, fontSize: 12, fontWeight: '600' },
  geneTitle: { fontSize: 13, fontWeight: '700', marginBottom: 2 },
  geneLine: { fontSize: 12, lineHeight: 18 },
  fieldLabel: { fontSize: 12, fontWeight: '600' },
  input: {
    borderRadius: 10,
    borderWidth: StyleSheet.hairlineWidth,
    paddingHorizontal: 11,
    paddingVertical: 9,
    fontSize: 13,
  },
  modalActions: { flexDirection: 'row', gap: 10, marginTop: 6 },
  secondaryBtn: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 12,
    borderRadius: 12,
    borderWidth: 1,
  },
  secondaryBtnText: { fontSize: 13, fontWeight: '600' },
  saveBtn: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 12,
    borderRadius: 12,
  },
  saveBtnText: { fontSize: 13, fontWeight: '700' },
});
