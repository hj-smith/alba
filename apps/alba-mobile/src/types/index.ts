export type TabKey = 'capture' | 'inspirations' | 'taste' | 'studio' | 'settings';

export type ThemeMode = 'night' | 'day' | 'system';

export type Polarity = 'love' | 'like' | 'reference' | 'avoid';

export type BuiltinSceneBucket =
  | 'landscape'
  | 'snow_mountain'
  | 'forest_water'
  | 'night'
  | 'portrait'
  | 'architecture'
  | 'aerial'
  | 'film';

/** Open enum string matching desktop `alba-model::SceneBucket`: accepts built-ins or any custom user label. */
export type SceneBucketId = BuiltinSceneBucket | (string & {});

export type SceneBucketOption = {
  id: BuiltinSceneBucket;
  label: string;
};

export const SCENE_BUCKET_OPTIONS: readonly SceneBucketOption[] = [
  { id: 'landscape', label: '风光' },
  { id: 'snow_mountain', label: '雪山' },
  { id: 'forest_water', label: '林水' },
  { id: 'night', label: '夜景' },
  { id: 'portrait', label: '人像' },
  { id: 'architecture', label: '建筑' },
  { id: 'aerial', label: '航拍' },
  { id: 'film', label: '胶片' },
];

export const POLARITY_OPTIONS: ReadonlyArray<{
  id: Polarity;
  label: string;
  symbol: string;
  weight: number;
}> = [
  { id: 'love', label: '很喜欢', symbol: '♥', weight: 2.0 },
  { id: 'like', label: '喜欢', symbol: '👍', weight: 1.0 },
  { id: 'reference', label: '仅参考', symbol: '📌', weight: 0.4 },
  { id: 'avoid', label: '避雷', symbol: '✕', weight: -1.5 },
];

export function sceneBucketLabel(bucket: string): string {
  const found = SCENE_BUCKET_OPTIONS.find((item) => item.id === bucket);
  return found ? found.label : bucket || '未分类';
}

export function polarityInfo(polarity: Polarity) {
  return POLARITY_OPTIONS.find((item) => item.id === polarity) ?? POLARITY_OPTIONS[1]!;
}

export type DesktopConnection = 'local' | 'checking' | 'connected' | 'offline' | 'unpaired';

/** 电脑端反推的白盒参数，保留原始量纲与精度。 */
export type ReversedRecipe = {
  exposure_ev?: number;
  contrast?: number;
  highlights?: number;
  shadows?: number;
  temperature_k?: number;
  vibrance?: number;
  saturation?: number;
  mood?: string;
  summary?: string;
};

export type StyleGeneCard = {
  reversedRecipe?: ReversedRecipe;
  lightingRatio: string;
  colorTone: string;
  whiteboxDirection: string;
  explicitMemory: string;
  modelName?: string;
  generatedAt?: string;
};

export type InspirationItem = {
  id: string;
  sha256: string;
  imageUri: string;
  thumbnailUrl?: string;
  sceneBucket: SceneBucketId;
  polarity: Polarity;
  note: string;
  tags: string[];
  oklabSwatches: string[];
  autoAnalyzeWithLlm: boolean;
  /** 上传回执：已送达但电脑暂未接入大模型分析，接上后才分析 */
  llmAnalysisDeferred?: boolean;
  styleCard?: StyleGeneCard | null;
  sourceApp?: string;
  syncStatus: 'synced' | 'queued' | 'uploading' | 'failed';
  createdAt: string;
  updatedAt: string;
  deletedAt?: string | null;
};

export type OutboxItemStatus = 'pending' | 'uploading' | 'synced' | 'failed';

export type OutboxEntry = {
  id: string;
  /** 目标电脑（规范化后的服务地址）；'' = 还没绑定电脑，首次续传时归给当时的电脑。 */
  serverId: string;
  /** 图片内容 SHA-256（content_sha）。 */
  sha256: string;
  /** 元数据版本：每次改备注 / 标签 / 场景 +1。 */
  metaVersion: number;
  /** 电脑端已确认收到的元数据版本；小于 metaVersion 就还要再传。 */
  syncedMetaVersion: number;
  localUri: string;
  filename: string;
  mimeType: string;
  sceneBucket: SceneBucketId;
  polarity: Polarity;
  note: string;
  tags: string[];
  autoAnalyzeWithLlm: boolean;
  sourceApp?: string;
  status: OutboxItemStatus;
  attempts: number;
  lastError?: string;
  remoteId?: string;
  createdAt: string;
  updatedAt: string;
};

export type TasteDuelOption = {
  id: string;
  recipeId: string;
  label: string;
  previewUrl: string;
  oklabSwatches?: string[];
  deltaSummary?: string;
};

export type TasteDuelRound = {
  duelId: string;
  sceneBucket: SceneBucketId;
  mode: 'pair' | 'quad';
  roundIndex: number;
  prompt: string;
  options: TasteDuelOption[];
  engineHint?: string;
};

export type PendingTasteVote = {
  id: string;
  duelId: string;
  sceneBucket: SceneBucketId;
  chosenOptionId: string;
  rejectedOptionIds: string[];
  createdAt: string;
  synced: boolean;
};

export type StudioBatchJob = {
  id: string;
  title: string;
  sceneBucket?: SceneBucketId;
  modelName: string;
  status: 'queued' | 'running' | 'paused' | 'completed' | 'failed' | 'partial_failed';
  totalCount: number;
  succeededCount: number;
  failedCount: number;
  progressPercent: number;
  startedAt?: string;
  updatedAt: string;
};

export type GalleryFinishItem = {
  id: string;
  filename: string;
  sceneBucket: SceneBucketId;
  thumbnailUrl: string;
  previewUrl?: string;
  rating: number;
  flag: -1 | 0 | 1;
  recipeLabel: string;
  finishedAt: string;
  /** 服务端每次合并审片改动递增的修订号（旧服务端没有） */
  revision?: number;
};

export type StudioReview = Pick<GalleryFinishItem, 'rating' | 'flag'> & {
  entryId: string;
  /** 本机这张成片所基于的服务端修订号；旧服务端忽略此字段 */
  expectedRevision?: number;
};

export const STUDIO_PERSONAS = {
  commercial: '通透交付',
  'film-art': '胶片艺术',
  editorial: '高对比纪实',
  sandbox: '大胆尝试',
};

export type StudioCommandRequest =
  | { command: 'hetero_batch'; persona: keyof typeof STUDIO_PERSONAS; diversity: number }
  | { command: 'apply_inspiration' | 'redevelop'; targetId: string; prompt: string };

export type StudioCommand = {
  id: string;
  command: StudioCommandRequest['command'];
  status: 'queued' | 'running' | 'paused' | 'done' | 'failed' | 'partial_failed' | 'cancelled';
  resultSummary?: string;
  /** partial_failed 等批量结果的成功、失败与总张数（服务端提供时） */
  succeededCount?: number;
  failedCount?: number;
  skippedCount?: number;
  totalCount?: number;
  prompt?: string;
  targetId?: string;
  persona?: keyof typeof STUDIO_PERSONAS;
  diversity?: number;
  createdAt: string;
  updatedAt: string;
};

export type ByokProvider = 'openai' | 'anthropic' | 'gemini' | 'custom';

export type AppSettings = {
  serverUrl: string;
  deviceId: string;
  serverName: string;
  protocolVersion: string;
  themeMode: ThemeMode;
  defaultSceneBucket: SceneBucketId;
  autoAnalyzeWithLlm: boolean;
  byokProvider: ByokProvider;
  byokBaseUrl: string;
  byokModel: string;
};

export type SharedIncomingImage = {
  uri: string;
  filename: string;
  mimeType: string;
  sourceApp?: string;
  receivedAt: string;
};
