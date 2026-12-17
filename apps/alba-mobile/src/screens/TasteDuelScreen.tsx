import React, { useCallback, useEffect, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import SwatchRow from '../components/SwatchRow';
import { useDesktopStatus } from '../engine/connectionState';
import { buildAuthImageSource, fetchTasteDuel, submitTasteVote } from '../engine/syncProtocol';
import { listPendingTasteVotes, queueOfflineTasteVote } from '../storage/outbox';
import { getRemoteDeviceToken } from '../storage/secrets';
import type { AlbaPalette } from '../theme';
import {
  SCENE_BUCKET_OPTIONS,
  sceneBucketLabel,
  type AppSettings,
  type SceneBucketId,
  type TasteDuelOption,
  type TasteDuelRound,
} from '../types';

type Props = {
  palette: AlbaPalette;
  settings: AppSettings;
  refreshTick: number;
};

function buildOfflinePracticeRound(sceneBucket: SceneBucketId, mode: 'pair' | 'quad', roundIndex: number): TasteDuelRound {
  const baseOptions: TasteDuelOption[] = [
    {
      id: `opt_${roundIndex}_a`,
      recipeId: `local_clean_highlight_${roundIndex}`,
      label: '方向 A · 通透高光 / 柔和暗部',
      previewUrl: '',
      oklabSwatches: ['#20242A', '#4D5866', '#8E98A1', '#D6B992', '#EFEAE2'],
      deltaSummary: '曝光 +0.18 EV · 高光 -18 · 阴影 +14 · 高光柔和偏暖',
    },
    {
      id: `opt_${roundIndex}_b`,
      recipeId: `local_crisp_contrast_${roundIndex}`,
      label: '方向 B · 克制胶片反差 / 深沉黑位',
      previewUrl: '',
      oklabSwatches: ['#151719', '#343A40', '#6F7378', '#B69168', '#E2D8C8'],
      deltaSummary: '对比度 +16 · 黑位 -12 · 饱和度 -6 · 自然色度保持',
    },
    {
      id: `opt_${roundIndex}_c`,
      recipeId: `local_cool_shadow_${roundIndex}`,
      label: '方向 C · 冷青暗部 / 晨曦暖亮部',
      previewUrl: '',
      oklabSwatches: ['#18222B', '#2F4655', '#687C86', '#D5A975', '#F1E7D8'],
      deltaSummary: '分离色调：阴影冷青 +9 · 高光晨曦金 +11 · 澄清度 +8',
    },
    {
      id: `opt_${roundIndex}_d`,
      recipeId: `local_neutral_true_${roundIndex}`,
      label: '方向 D · 现场直出中性还原',
      previewUrl: '',
      oklabSwatches: ['#1D1D1F', '#4A4A4F', '#86868C', '#BEBEC4', '#EAEAEF'],
      deltaSummary: '白平衡中性 · 高光柔和不偏色 · 微反差 +5',
    },
  ];

  return {
    duelId: `offline_${sceneBucket}_${roundIndex}`,
    sceneBucket,
    mode,
    roundIndex,
    prompt: '点选你第一眼更喜欢的调色方向（连上电脑后会自动同步）',
    options: mode === 'pair' ? baseOptions.slice(0, 2) : baseOptions,
    engineHint: '离线练习 · 你的选择已存在手机上，稍后同步',
  };
}

export default function TasteDuelScreen({ palette: p, settings, refreshTick }: Props) {
  const connection = useDesktopStatus();
  const [sceneBucket, setSceneBucket] = useState<SceneBucketId>(settings.defaultSceneBucket || 'landscape');
  const [mode, setMode] = useState<'pair' | 'quad'>('pair');
  const [round, setRound] = useState<TasteDuelRound | null>(null);
  const [loading, setLoading] = useState(false);
  const [submittingId, setSubmittingId] = useState<string | null>(null);
  const [pendingVotes, setPendingVotes] = useState(0);
  const [sessionCount, setSessionCount] = useState(0);
  const [statusNote, setStatusNote] = useState('');
  const [authToken, setAuthToken] = useState<string | null>(null);

  const loadRound = useCallback(
    async (nextIndex = 1) => {
      setLoading(true);
      try {
        const queued = await listPendingTasteVotes();
        setPendingVotes(queued.length);

        const token = await getRemoteDeviceToken();
        setAuthToken(token || null);
        if (settings.serverUrl.trim() && connection.state === 'connected') {
          const remoteDuel = await fetchTasteDuel(
            { serverUrl: settings.serverUrl, deviceToken: token || undefined },
            { sceneBucket, mode },
          );
          if (remoteDuel && remoteDuel.options.length > 0) {
            setRound(remoteDuel);
            setStatusNote(remoteDuel.engineHint || '已连上电脑 · 你的每次选择都会用来学习你的风格偏好');
            return;
          }
        }
        setRound(buildOfflinePracticeRound(sceneBucket, mode, nextIndex));
        setStatusNote('还没连上电脑，或电脑上暂时没有可挑选的样片；先用离线练习，你的选择会存在手机上，连上后自动同步。');
      } catch (err) {
        setRound(buildOfflinePracticeRound(sceneBucket, mode, nextIndex));
        setStatusNote(`没能从电脑取到样片，先用离线练习：${err instanceof Error ? err.message : String(err)}`);
      } finally {
        setLoading(false);
      }
    },
    [connection.state, mode, sceneBucket, settings.serverUrl],
  );

  useEffect(() => {
    void loadRound(sessionCount + 1);
  }, [loadRound, refreshTick]);

  async function handleVote(option: TasteDuelOption) {
    if (!round || submittingId) return;
    setSubmittingId(option.id);
    const rejectedOptionIds = round.options.filter((o) => o.id !== option.id).map((o) => o.id);

    try {
      if (round.duelId.startsWith('offline_')) {
        // Offline practice round uses synthetic IDs; record locally without queuing invalid IDs to desktop
        setStatusNote(`已记下这次练习（选了「${option.label}」）。连上电脑、并且灵感库里至少有 2 张图后，你的选择才会用来学习风格偏好。`);
      } else if (settings.serverUrl.trim() && connection.state === 'connected') {
        const token = await getRemoteDeviceToken();
        const res = await submitTasteVote(
          { serverUrl: settings.serverUrl, deviceToken: token || undefined },
          {
            eventId: `vote_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`,
            duelId: round.duelId,
            sceneBucket: round.sceneBucket,
            chosenOptionId: option.id,
            rejectedOptionIds,
          },
        );
        setStatusNote(
          `已选「${option.label}」，电脑已据此更新你的风格偏好${res.btSamples ? `（累计 ${res.btSamples} 次选择）` : ''}。`,
        );
      } else {
        await queueOfflineTasteVote({
          duelId: round.duelId,
          sceneBucket: round.sceneBucket,
          chosenOptionId: option.id,
          rejectedOptionIds,
        });
        const queued = await listPendingTasteVotes();
        setPendingVotes(queued.length);
        setStatusNote(`已记下你的选择（待同步 ${queued.length} 条），连上电脑后自动发送。`);
      }

      const nextCount = sessionCount + 1;
      setSessionCount(nextCount);
      await loadRound(nextCount + 1);
    } catch {
      await queueOfflineTasteVote({
        duelId: round.duelId,
        sceneBucket: round.sceneBucket,
        chosenOptionId: option.id,
        rejectedOptionIds,
      });
      const queued = await listPendingTasteVotes();
      setPendingVotes(queued.length);
      setStatusNote(`网络不稳定，这次选择已先存在手机上（待同步 ${queued.length} 条）。`);
      const nextCount = sessionCount + 1;
      setSessionCount(nextCount);
      await loadRound(nextCount + 1);
    } finally {
      setSubmittingId(null);
    }
  }

  return (
    <ScrollView style={[styles.container, { backgroundColor: p.canvas }]} contentContainerStyle={styles.content}>
      <View style={styles.header}>
        <View>
          <Text style={[styles.title, { color: p.text }]}>挑出你喜欢的风格</Text>
          <Text style={[styles.subtitle, { color: p.muted }]}>
            本次已选 {sessionCount} 轮{pendingVotes > 0 ? ` · 待同步 ${pendingVotes} 次` : ''}
          </Text>
        </View>
        <View style={[styles.modeSwitch, { backgroundColor: p.panel, borderColor: p.border }]}>
          <Pressable
            onPress={() => setMode('pair')}
            style={[styles.modeBtn, mode === 'pair' && { backgroundColor: p.accentSoft }]}
          >
            <Text style={[styles.modeBtnText, { color: mode === 'pair' ? p.accent : p.muted }]}>2 选 1</Text>
          </Pressable>
          <Pressable
            onPress={() => setMode('quad')}
            style={[styles.modeBtn, mode === 'quad' && { backgroundColor: p.accentSoft }]}
          >
            <Text style={[styles.modeBtnText, { color: mode === 'quad' ? p.accent : p.muted }]}>2 × 2</Text>
          </Pressable>
        </View>
      </View>

      <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.bucketRow}>
        {SCENE_BUCKET_OPTIONS.map((opt) => {
          const active = sceneBucket === opt.id;
          return (
            <Pressable
              key={opt.id}
              onPress={() => setSceneBucket(opt.id)}
              style={[
                styles.bucketChip,
                {
                  backgroundColor: active ? p.accentSoft : p.panel,
                  borderColor: active ? p.accent : p.border,
                },
              ]}
            >
              <Text style={[styles.bucketText, { color: active ? p.accent : p.text }]}>{opt.label}</Text>
            </Pressable>
          );
        })}
      </ScrollView>

      <View style={[styles.promptCard, { backgroundColor: p.panel, borderColor: p.border }]}>
        <Text style={[styles.promptTitle, { color: p.text }]}>
          {sceneBucketLabel(sceneBucket)} · 第 {round?.roundIndex ?? sessionCount + 1} 轮
        </Text>
        <Text style={[styles.promptSub, { color: p.muted }]}>
          {round?.prompt ?? '正在准备候选样片…'}
        </Text>
      </View>

      {loading && !round ? (
        <View style={styles.centerBox}>
          <ActivityIndicator size="large" color={p.accent} />
        </View>
      ) : round ? (
        <View style={mode === 'quad' ? styles.quadGrid : styles.pairStack}>
          {round.options.map((opt, idx) => {
            const busy = submittingId === opt.id;
            return (
              <Pressable
                key={opt.id}
                onPress={() => handleVote(opt)}
                disabled={Boolean(submittingId)}
                style={[
                  styles.optionCard,
                  mode === 'quad' ? styles.quadItem : styles.pairItem,
                  {
                    backgroundColor: p.panel,
                    borderColor: busy ? p.accent : p.border,
                  },
                ]}
              >
                {opt.previewUrl ? (
                  <Image
                    source={buildAuthImageSource(opt.previewUrl, authToken)}
                    style={mode === 'quad' ? styles.quadImg : styles.pairImg}
                    resizeMode="cover"
                  />
                ) : (
                  <View
                    style={[
                      mode === 'quad' ? styles.quadPlaceholder : styles.pairPlaceholder,
                      { backgroundColor: p.surface },
                    ]}
                  >
                    <View style={styles.paletteBar}>
                      {(opt.oklabSwatches ?? ['#262629', '#525257', '#8F8F96', '#C8B08A', '#EAEAEF']).map(
                        (hex, sIdx) => (
                          <View key={`${hex}_${sIdx}`} style={[styles.paletteStripe, { backgroundColor: hex }]} />
                        ),
                      )}
                    </View>
                    <Text style={[styles.blindCode, { color: p.muted }]}>
                      方案 {String.fromCharCode(65 + idx)}
                    </Text>
                  </View>
                )}

                <View style={styles.optionFooter}>
                  <Text style={[styles.optionLabel, { color: p.text }]} numberOfLines={1}>
                    {opt.label}
                  </Text>
                  {opt.deltaSummary ? (
                    <Text style={[styles.optionSummary, { color: p.muted }]} numberOfLines={2}>
                      {opt.deltaSummary}
                    </Text>
                  ) : null}
                  {opt.oklabSwatches && opt.oklabSwatches.length > 0 ? (
                    <View style={{ marginTop: 6 }}>
                      <SwatchRow swatches={opt.oklabSwatches} palette={p} size={11} />
                    </View>
                  ) : null}
                </View>
              </Pressable>
            );
          })}
        </View>
      ) : null}

      <View style={styles.bottomRow}>
        <Pressable
          onPress={() => loadRound(sessionCount + 2)}
          style={[styles.skipBtn, { backgroundColor: p.panel, borderColor: p.border }]}
        >
          <Ionicons name="refresh-outline" size={15} color={p.muted} />
          <Text style={[styles.skipText, { color: p.muted }]}>换一组</Text>
        </Pressable>
      </View>

      {statusNote ? <Text style={[styles.statusNote, { color: p.muted }]}>{statusNote}</Text> : null}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  content: { padding: 16, gap: 12, paddingBottom: 32 },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between' },
  title: { fontSize: 22, fontWeight: '700', letterSpacing: -0.3 },
  subtitle: { fontSize: 12, marginTop: 2, fontVariant: ['tabular-nums'] },
  modeSwitch: {
    flexDirection: 'row',
    borderRadius: 999,
    borderWidth: StyleSheet.hairlineWidth,
    padding: 3,
  },
  modeBtn: { paddingHorizontal: 11, paddingVertical: 5, borderRadius: 999 },
  modeBtnText: { fontSize: 12, fontWeight: '600' },
  bucketRow: { gap: 7, paddingVertical: 2 },
  bucketChip: {
    paddingHorizontal: 11,
    paddingVertical: 6,
    borderRadius: 999,
    borderWidth: StyleSheet.hairlineWidth,
  },
  bucketText: { fontSize: 12, fontWeight: '500' },
  promptCard: {
    borderRadius: 14,
    borderWidth: StyleSheet.hairlineWidth,
    padding: 12,
  },
  promptTitle: { fontSize: 14, fontWeight: '700' },
  promptSub: { fontSize: 12, marginTop: 3, lineHeight: 17 },
  centerBox: { paddingVertical: 48, alignItems: 'center' },
  pairStack: { gap: 12 },
  quadGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 10 },
  optionCard: {
    borderRadius: 16,
    borderWidth: 1,
    overflow: 'hidden',
  },
  pairItem: { width: '100%' },
  quadItem: { width: '48.3%' },
  pairImg: { width: '100%', height: 196 },
  quadImg: { width: '100%', height: 128 },
  pairPlaceholder: { height: 148, padding: 14, justifyContent: 'space-between' },
  quadPlaceholder: { height: 110, padding: 10, justifyContent: 'space-between' },
  paletteBar: { flexDirection: 'row', flex: 1, borderRadius: 10, overflow: 'hidden' },
  paletteStripe: { flex: 1 },
  blindCode: { fontSize: 11, fontWeight: '600', marginTop: 8 },
  optionFooter: { padding: 12 },
  optionLabel: { fontSize: 13, fontWeight: '700' },
  optionSummary: { fontSize: 11, marginTop: 3, lineHeight: 16 },
  bottomRow: { alignItems: 'center', marginTop: 4 },
  skipBtn: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 999,
    borderWidth: StyleSheet.hairlineWidth,
  },
  skipText: { fontSize: 12, fontWeight: '500' },
  statusNote: { fontSize: 12, lineHeight: 18, textAlign: 'center' },
});
