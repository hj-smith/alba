import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AppState,
  Image,
  Pressable,
  RefreshControl,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import ConnectionPill from '../components/ConnectionPill';
import { BatchDialog, ReviewDialog } from '../components/StudioDialogs';
import { studioError } from '../components/StudioCommandButton';
import { useDesktopStatus } from '../engine/connectionState';
import {
  buildAuthImageSource, commandStatusText, fetchRecentGallery, fetchStudioCommands, fetchStudioJobs, keepNewerReview,
  submitStudioReview,
} from '../engine/syncProtocol';
import { getRemoteDeviceToken } from '../storage/secrets';
import type { AlbaPalette } from '../theme';
import {
  sceneBucketLabel,
  STUDIO_PERSONAS,
  type AppSettings,
  type GalleryFinishItem,
  type StudioBatchJob,
  type StudioCommand,
} from '../types';

type Props = {
  palette: AlbaPalette;
  settings: AppSettings;
  pendingOutboxCount: number;
  refreshTick: number;
  onOpenSettings: () => void;
};

const JOB_STATUS_TEXT: Record<StudioBatchJob['status'], string> = {
  queued: '排队中',
  running: '修图中',
  paused: '已暂停',
  completed: '已完成',
  failed: '需检查',
  partial_failed: '部分失败',
};

const COMMAND_NAMES = {
  hetero_batch: '智能批量精修',
  apply_inspiration: '套用灵感',
  redevelop: '单张高清重算',
};

function CommandRow({ palette: p, item }: { palette: AlbaPalette; item: StudioCommand }) {
  const color =
    item.status === 'failed' || item.status === 'partial_failed' ? p.danger : item.status === 'done' ? p.ok : p.accent;
  const description = item.command === 'hetero_batch'
    ? [item.persona && (STUDIO_PERSONAS[item.persona] || item.persona),
        item.diversity != null && `变化程度 ${Math.round(item.diversity * 100)}%`].filter(Boolean).join(' · ')
    : item.prompt;
  return (
    <View style={[styles.commandRow, { borderColor: p.border }]}>
      <View style={styles.jobHeader}>
        <Text numberOfLines={1} style={[styles.commandName, { color: p.text }]}>
          {COMMAND_NAMES[item.command]}{description ? ` · ${description}` : ''}
        </Text>
        <Text style={[styles.jobStatus, { color }]}>{commandStatusText(item)}</Text>
      </View>
      {item.resultSummary ? (
        <Text style={[styles.noticeText, { color: item.status === 'failed' || item.status === 'partial_failed' ? p.danger : p.muted }]}>
          {item.resultSummary}
        </Text>
      ) : null}
    </View>
  );
}

export default function StudioScreen({
  palette: p,
  settings,
  pendingOutboxCount,
  refreshTick,
  onOpenSettings,
}: Props) {
  const connection = useDesktopStatus();
  const [jobs, setJobs] = useState<StudioBatchJob[]>([]);
  const [gallery, setGallery] = useState<GalleryFinishItem[]>([]);
  const [refreshing, setRefreshing] = useState(Boolean(settings.serverUrl));
  const [errorText, setErrorText] = useState('');
  const [authToken, setAuthToken] = useState('');
  const [commands, setCommands] = useState<StudioCommand[]>([]);
  const [queueError, setQueueError] = useState('');
  const [queueLoading, setQueueLoading] = useState(true);
  const [queueTick, setQueueTick] = useState(0);
  const [expanded, setExpanded] = useState(false);
  const [batchOpen, setBatchOpen] = useState(false);
  const [selectedId, setSelectedId] = useState('');
  const [review, setReview] = useState<{ id: string; saving: boolean; message: string; error: boolean }>();
  const selected = gallery.find((item) => item.id === selectedId);
  const target = { serverUrl: settings.serverUrl, deviceToken: authToken };
  const galleryVersion = useRef(0);
  const reviewInFlight = useRef(false);
  const pendingOutputs = useRef(new Set<string>());
  const loadingId = useRef(0);

  const loadStudio = useCallback(async () => {
    const request = ++loadingId.current;
    const version = galleryVersion.current;
    if (!settings.serverUrl.trim()) {
      setJobs([]);
      setGallery([]);
      setErrorText('');
      return;
    }
    setRefreshing(true);
    setErrorText('');
    try {
      const token = await getRemoteDeviceToken();
      if (request !== loadingId.current) return;
      setAuthToken(token);
      if (!token) return;
      setQueueTick((tick) => tick + 1);
      const target = { serverUrl: settings.serverUrl, deviceToken: token || undefined };
      const [jobList, recentItems] = await Promise.allSettled([
        fetchStudioJobs(target),
        fetchRecentGallery(target, 18),
      ]);
      if (request !== loadingId.current) return;
      const errors = [];
      if (jobList.status === 'fulfilled') setJobs(jobList.value);
      else errors.push(`修图进度 · ${studioError(jobList.reason)}`);
      if (recentItems.status === 'rejected') errors.push(`成片 · ${studioError(recentItems.reason)}`);
      else if (version === galleryVersion.current && !reviewInFlight.current) {
        setGallery((prev) => keepNewerReview(prev, recentItems.value));
        setReview((last) => last?.error ? undefined : last);
      }
      setErrorText(errors.join('\n'));
    } finally {
      if (request === loadingId.current) setRefreshing(false);
    }
  }, [settings.serverUrl]);

  useEffect(() => {
    void loadStudio();
  }, [loadStudio, refreshTick, connection.state]);

  // 命令队列单独刷新，旧版电脑没有这个接口时仍可查看成片与后台进度。
  useEffect(() => {
    if (!settings.serverUrl || !authToken) return;
    let active = true;
    let timer: ReturnType<typeof setTimeout>;
    async function refreshQueue() {
      if (AppState.currentState !== 'active') return;
      try {
        const list = await fetchStudioCommands({ serverUrl: settings.serverUrl, deviceToken: authToken });
        if (!active) return;
        setCommands(list);
        setQueueError('');
        let newOutput = false;
        for (const cmd of list) {
          if (cmd.command === 'apply_inspiration') continue;
          if (cmd.status === 'queued' || cmd.status === 'running') pendingOutputs.current.add(cmd.id);
          else if (pendingOutputs.current.delete(cmd.id) && (cmd.status === 'done' || cmd.status === 'partial_failed'))
            newOutput = true;
        }
        if (newOutput) void loadStudio();
        if (AppState.currentState === 'active' && list.some((c) => c.status === 'queued' || c.status === 'running')) {
          timer = setTimeout(refreshQueue, 4500);
        }
      } catch (err) {
        if (active) setQueueError(`任务列表暂时没更新 · ${studioError(err)}，下拉可重试。`);
      } finally {
        if (active) setQueueLoading(false);
      }
    }
    void refreshQueue();
    const subscription = AppState.addEventListener('change', (state) => {
      clearTimeout(timer);
      if (state === 'active') setQueueTick((tick) => tick + 1);
    });
    return () => {
      active = false;
      clearTimeout(timer);
      subscription.remove();
    };
  }, [authToken, queueTick, settings.serverUrl, loadStudio]);

  function commandSent(receipt: StudioCommand) {
    pendingOutputs.current.add(receipt.id);
    setCommands((list) => [receipt, ...list.filter((item) => item.id !== receipt.id)]);
    setQueueTick((tick) => tick + 1);
  }

  async function saveReview(rating: number, flag: GalleryFinishItem['flag']) {
    if (!selected || reviewInFlight.current) return;
    const before = selected;
    const id = before.id;
    function update(item: GalleryFinishItem) {
      setGallery((list) => list.map((entry) => entry.id === id ? item : entry));
    }
    // 写入期间及写入前发起的旧请求都不能覆盖这次审片。
    reviewInFlight.current = true;
    update({ ...before, rating, flag });
    setReview({ id, saving: true, message: '正在同步到电脑…', error: false });
    try {
      const saved = await submitStudioReview(target, {
        entryId: id,
        rating,
        flag,
        ...(before.revision === undefined ? {} : { expectedRevision: before.revision }),
      });
      update(saved);
      setReview({ id, saving: false, message: '已同步到电脑', error: false });
    } catch (err) {
      update(before);
      setReview({ id, saving: false, error: true,
        message: `没能确认同步，已恢复原来的标记 · ${studioError(err)}。连上电脑后下拉刷新看看。` });
    } finally {
      reviewInFlight.current = false;
      galleryVersion.current++;
    }
  }

  return (
    <>
      <ScrollView
        style={[styles.container, { backgroundColor: p.canvas }]}
        contentContainerStyle={styles.content}
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={loadStudio} tintColor={p.accent} />}
      >
        <View style={styles.header}>
          <View style={{ flex: 1 }}>
            <Text style={[styles.title, { color: p.text }]}>沙发审片台</Text>
            <Text style={[styles.subtitle, { color: p.muted }]}>在沙发上打星、挑片、远程修图</Text>
          </View>
          <ConnectionPill
            palette={p}
            state={connection.state}
            serverName={connection.serverName}
            pendingCount={pendingOutboxCount}
            onPress={onOpenSettings}
          />
        </View>

        {refreshing && !authToken ? (
          <Text style={[styles.emptyHint, { color: p.muted }]}>正在连接电脑…</Text>
        ) : !settings.serverUrl.trim() || !authToken ? (
          <View style={[styles.emptyCard, { backgroundColor: p.panel, borderColor: p.border }]}>
            <Ionicons name="desktop-outline" size={28} color={p.subtle} />
            <Text style={[styles.emptyTitle, { color: p.text }]}>还没连接电脑</Text>
            <Text style={[styles.emptyHint, { color: p.muted }]}>
              在「连接」页填入家里电脑的地址和 6 位配对码，就能在手机上查看修图进度和最新成片。
            </Text>
            <Pressable onPress={onOpenSettings} style={[styles.actionBtn, { backgroundColor: p.accent }]}>
              <Text style={[styles.actionBtnText, { color: p.accentFg }]}>去连接电脑</Text>
            </Pressable>
          </View>
        ) : (
          <>
            <View style={[styles.remote, { backgroundColor: p.panel, borderColor: p.border }]}>
              <Pressable
                accessibilityRole="button"
                onPress={() => setBatchOpen(true)}
                style={({ pressed }) => [styles.trigger, { backgroundColor: p.accent, opacity: pressed ? 0.75 : 1 }]}
              >
                <Ionicons name="options-outline" size={20} color={p.accentFg} />
                <Text style={[styles.triggerLabel, { color: p.accentFg }]}>智能批量精修（按片定制风格）</Text>
                <Ionicons name="chevron-forward" size={16} color={p.accentFg} />
              </Pressable>
              <View style={styles.jobHeader}>
                <Text style={[styles.sectionHeading, { color: p.muted }]}>最近发给电脑的任务</Text>
                {commands.length > 3 && (
                  <Pressable hitSlop={8} onPress={() => setExpanded(!expanded)}>
                    <Text style={[styles.jobStatus, { color: p.accent }]}>{expanded ? '收起' : `查看全部 ${commands.length} 条`}</Text>
                  </Pressable>
                )}
              </View>
              {queueError ? <Text style={[styles.noticeText, { color: p.danger }]}>{queueError}</Text> : null}
              {!commands.length && !queueError && (
                <Text style={[styles.noticeText, { color: p.muted }]}>{queueLoading ? '正在读取任务…' : '还没有发过任务'}</Text>
              )}
              {(expanded ? commands : commands.slice(0, 3)).map((item) => (
                <CommandRow key={item.id} palette={p} item={item} />
              ))}
            </View>
            {errorText ? (
              <View style={[styles.noticeCard, { backgroundColor: p.panel, borderColor: p.border }]}>
                <Text style={[styles.noticeText, { color: p.muted }]}>
                  {errorText}，下拉可刷新重试。
                </Text>
              </View>
            ) : null}

            <Text style={[styles.sectionHeading, { color: p.muted, marginTop: 8 }]}>
              最近修好成片（{gallery.length}）
            </Text>
            {gallery.length === 0 ? (
              <View style={[styles.emptyRowCard, { backgroundColor: p.panel, borderColor: p.border }]}>
                <Text style={[styles.emptyHint, { color: p.muted }]}>
                  暂无最近导出成片，电脑端导出后会自动出现在这里。
                </Text>
              </View>
            ) : (
              <View style={styles.galleryGrid}>
                {gallery.map((item) => (
                  <Pressable
                    key={item.id}
                    accessibilityRole="button"
                    onPress={() => setSelectedId(item.id)}
                    style={({ pressed }) => [styles.galleryCard, {
                      backgroundColor: p.panel, borderColor: p.border, opacity: pressed ? 0.72 : 1,
                    }]}
                  >
                    <Image
                      source={buildAuthImageSource(item.thumbnailUrl, authToken)}
                      style={[styles.galleryImg, { backgroundColor: p.surface }]}
                      resizeMode="cover"
                    />
                    {item.rating || item.flag ? (
                      <View style={[styles.badge, { backgroundColor: p.panelGlass }]}>
                        {item.rating > 0 && <Text style={[styles.jobStatus, { color: p.accent }]}>★ {item.rating}</Text>}
                        {item.flag !== 0 && (
                          <Text style={[styles.jobStatus, { color: item.flag === 1 ? p.ok : p.danger }]}>
                            {item.flag === 1 ? '留用' : '排除'}
                          </Text>
                        )}
                      </View>
                    ) : null}
                    <View style={styles.galleryMeta}>
                      <Text style={[styles.galleryName, { color: p.text }]} numberOfLines={1}>
                        {item.filename}
                      </Text>
                      <Text style={[styles.gallerySub, { color: p.muted }]} numberOfLines={1}>
                        {sceneBucketLabel(item.sceneBucket)} · {item.recipeLabel}
                      </Text>
                      {review?.id === item.id && (review.error || review.saving) && (
                        <Text style={[styles.noticeText, { color: review.error ? p.danger : p.muted }]}>
                          {review.saving ? '正在同步…' : '没能同步 · 已恢复原来的标记'}
                        </Text>
                      )}
                    </View>
                  </Pressable>
                ))}
              </View>
            )}

            <Text style={[styles.sectionHeading, { color: p.muted }]}>
              电脑上的批量修图（{jobs.length}）
            </Text>
            {jobs.length === 0 ? (
              <View style={[styles.emptyRowCard, { backgroundColor: p.panel, borderColor: p.border }]}>
                <Text style={[styles.emptyHint, { color: p.muted }]}>
                  电脑上现在没有正在进行的批量修图。
                </Text>
              </View>
            ) : (
              jobs.map((job) => {
                const pct = Math.max(0, Math.min(100, Math.round(job.progressPercent)));
                const statusColor =
                  job.status === 'completed'
                    ? p.ok
                    : job.status === 'failed' || job.status === 'partial_failed'
                      ? p.danger
                      : p.accent;
                return (
                  <View key={job.id} style={[styles.jobCard, { backgroundColor: p.panel, borderColor: p.border }]}>
                    <View style={styles.jobHeader}>
                      <View style={{ flex: 1 }}>
                        <Text style={[styles.jobTitle, { color: p.text }]} numberOfLines={1}>
                          {job.title}
                        </Text>
                        <Text style={[styles.jobMeta, { color: p.muted }]} numberOfLines={1}>
                          AI 模型：{job.modelName}
                          {job.sceneBucket ? ` · ${sceneBucketLabel(job.sceneBucket)}` : ''}
                        </Text>
                      </View>
                      <Text style={[styles.jobStatus, { color: statusColor }]}>
                        {JOB_STATUS_TEXT[job.status]}
                      </Text>
                    </View>

                    <View style={[styles.progressTrack, { backgroundColor: p.surface }]}>
                      <View style={[styles.progressFill, { width: `${pct}%`, backgroundColor: statusColor }]} />
                    </View>

                    <View style={styles.jobStats}>
                      <Text style={[styles.statText, { color: p.text }]}>{pct}%</Text>
                      <Text style={[styles.statText, { color: p.muted }]}>
                        成功 {job.succeededCount} / 失败 {job.failedCount} / 共 {job.totalCount} 张
                      </Text>
                    </View>
                  </View>
                );
              })
            )}
          </>
        )}
      </ScrollView>
      {batchOpen && (
        <BatchDialog palette={p} target={target} onClose={() => setBatchOpen(false)}
          onSent={(receipt) => { commandSent(receipt); setBatchOpen(false); }} />
      )}
      {selected && (
        <ReviewDialog
          key={selected.id} palette={p} target={target} item={selected} commands={commands}
          onClose={() => setSelectedId('')} onSent={commandSent} onReview={saveReview}
          saving={Boolean(review?.saving)}
          message={review?.id === selected.id ? review.message : review?.saving ? '上一张正在同步…' : ''}
          error={review?.id === selected.id && review.error}
        />
      )}
    </>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1 },
  content: { padding: 16, gap: 12, paddingBottom: 32 },
  header: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 10 },
  title: { fontSize: 22, fontWeight: '700', letterSpacing: -0.3 },
  subtitle: { fontSize: 12, marginTop: 2 },
  remote: { padding: 12, gap: 10, borderRadius: 16, borderWidth: StyleSheet.hairlineWidth },
  trigger: {
    flexDirection: 'row', alignItems: 'center', gap: 10, minHeight: 48,
    paddingHorizontal: 14, paddingVertical: 10, borderRadius: 12,
  },
  triggerLabel: { flex: 1, fontSize: 15, fontWeight: '700' },
  commandRow: { gap: 5, paddingTop: 9, borderTopWidth: StyleSheet.hairlineWidth },
  commandName: { flex: 1, fontSize: 13, fontWeight: '600' },
  badge: {
    position: 'absolute', top: 8, left: 8, flexDirection: 'row', gap: 6,
    paddingHorizontal: 8, paddingVertical: 5, borderRadius: 12,
  },
  sectionHeading: { fontSize: 12, fontWeight: '600', marginTop: 4 },
  emptyCard: {
    borderRadius: 16,
    borderWidth: StyleSheet.hairlineWidth,
    padding: 24,
    alignItems: 'center',
    gap: 10,
    marginTop: 8,
  },
  emptyRowCard: {
    borderRadius: 14,
    borderWidth: StyleSheet.hairlineWidth,
    padding: 16,
  },
  emptyTitle: { fontSize: 15, fontWeight: '700' },
  emptyHint: { fontSize: 12, textAlign: 'center', lineHeight: 18 },
  actionBtn: { paddingHorizontal: 18, paddingVertical: 10, borderRadius: 10, marginTop: 4 },
  actionBtnText: { fontSize: 13, fontWeight: '700' },
  noticeCard: { borderRadius: 12, borderWidth: StyleSheet.hairlineWidth, padding: 12 },
  noticeText: { fontSize: 12, lineHeight: 17 },
  jobCard: {
    borderRadius: 14,
    borderWidth: StyleSheet.hairlineWidth,
    padding: 14,
    gap: 10,
  },
  jobHeader: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', gap: 10 },
  jobTitle: { fontSize: 14, fontWeight: '700' },
  jobMeta: { fontSize: 11, marginTop: 2 },
  jobStatus: { fontSize: 12, fontWeight: '700' },
  progressTrack: { height: 6, borderRadius: 999, overflow: 'hidden' },
  progressFill: { height: '100%', borderRadius: 999 },
  jobStats: { flexDirection: 'row', justifyContent: 'space-between' },
  statText: { fontSize: 12, fontVariant: ['tabular-nums'] },
  galleryGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 10 },
  galleryCard: {
    width: '48%',
    borderRadius: 12,
    borderWidth: StyleSheet.hairlineWidth,
    overflow: 'hidden',
  },
  galleryImg: { width: '100%', height: 126 },
  galleryMeta: { padding: 8 },
  galleryName: { fontSize: 12, fontWeight: '600' },
  gallerySub: { fontSize: 10, marginTop: 2 },
});
