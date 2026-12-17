import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { createRequire, registerHooks } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const projectRoot = path.resolve(__dirname, '..');

// Allow Node 24 native TS stripping to resolve extensionless relative TS imports from src/
registerHooks({
  resolve(specifier, context, nextResolve) {
    if (
      (specifier.startsWith('./') || specifier.startsWith('../')) &&
      context.parentURL?.startsWith('file:') &&
      !path.extname(specifier)
    ) {
      const parentDir = path.dirname(fileURLToPath(context.parentURL));
      const directTs = path.resolve(parentDir, `${specifier}.ts`);
      if (fs.existsSync(directTs)) {
        return { url: pathToFileURL(directTs).href, shortCircuit: true };
      }
      const indexTs = path.resolve(parentDir, specifier, 'index.ts');
      if (fs.existsSync(indexTs)) {
        return { url: pathToFileURL(indexTs).href, shortCircuit: true };
      }
    }
    return nextResolve(specifier, context);
  },
});

const { normalizeServerUrl, baseAndOrigin, joinApi, isTailscaleAddress, isPrivateHost, transportError } = await import(
  pathToFileURL(path.join(projectRoot, 'src/engine/url.ts')).href
);
const { sha256Text, sha256Bytes, base64ToUint8Array } = await import(
  pathToFileURL(path.join(projectRoot, 'src/engine/sha256.ts')).href
);
const {
  resolveDesktopProbeState,
  INITIAL_FAILURE_WINDOW,
  OFFLINE_GRACE_MS,
  OFFLINE_MIN_FAILURES,
  CONNECTED_POLL_MS,
  RETRY_POLL_MS,
} = await import(pathToFileURL(path.join(projectRoot, 'src/engine/connectionMachine.ts')).href);
const { OutboxQueue, MemoryOutboxStore } = await import(
  pathToFileURL(path.join(projectRoot, 'src/engine/outboxQueue.ts')).href
);
const {
  probeAlbaServer,
  exchangeDevicePairingCode,
  pingPairedServer,
  buildIngestInspirationRequest,
  ingestInspiration,
  listInspirations,
  buildAuthImageSource,
  fetchRecentGallery,
  fetchStudioCommands,
  commandStatusText,
  normalizeStudioCommand,
  keepNewerReview,
  submitStudioCommand,
  submitStudioReview,
  submitTasteVote,
} = await import(pathToFileURL(path.join(projectRoot, 'src/engine/syncProtocol.ts')).href);
const { sanitizeDiagnosticText, buildSanitizedFeedbackBundle } = await import(
  pathToFileURL(path.join(projectRoot, 'src/engine/feedbackBundle.ts')).href
);

const require = createRequire(import.meta.url);
const sharePlugin = require(path.join(projectRoot, 'plugins/withAlbaShareReceiver.js'));

function mockResponse(status, body, contentType = 'application/json') {
  const text = typeof body === 'string' ? body : JSON.stringify(body);
  return new Response(text, {
    status,
    headers: { 'content-type': contentType },
  });
}

test('1. Subpath URL normalization: LAN, Tailscale, IPv6, and reverse-proxy subpaths', () => {
  assert.equal(normalizeServerUrl('192.168.1.50:3920/'), 'http://192.168.1.50:3920');
  assert.equal(normalizeServerUrl('100.88.12.9:3920'), 'http://100.88.12.9:3920');
  assert.equal(normalizeServerUrl('alba-host.tail1234.ts.net/alba/'), 'https://alba-host.tail1234.ts.net/alba');
  assert.equal(normalizeServerUrl('https://photo.example.com/alba///'), 'https://photo.example.com/alba');
  assert.equal(normalizeServerUrl('fd7a:115c:a1e0::1'), 'http://[fd7a:115c:a1e0::1]');
  assert.equal(normalizeServerUrl('studio.local:3920'), 'http://studio.local:3920');

  assert.equal(isTailscaleAddress('100.88.12.9:3920'), true);
  assert.equal(isTailscaleAddress('alba-host.tail1234.ts.net'), true);
  assert.equal(isTailscaleAddress('192.168.1.50:3920'), false);

  assert.equal(joinApi('https://photo.example.com/alba/', '/api/health'), 'https://photo.example.com/alba/api/health');
  assert.equal(
    joinApi('https://photo.example.com/alba', 'api/inspirations/ingest'),
    'https://photo.example.com/alba/api/inspirations/ingest',
  );
  const parts = baseAndOrigin('https://photo.example.com/alba/');
  assert.equal(parts.base, 'https://photo.example.com/alba');
  assert.equal(parts.origin, 'https://photo.example.com');
  assert.equal(parts.referer, 'https://photo.example.com/alba/');
});

test('2. Praxis 18s / 3-consecutive-failure debounced connection state machine', () => {
  assert.equal(OFFLINE_GRACE_MS, 18000);
  assert.equal(OFFLINE_MIN_FAILURES, 3);

  const t0 = 1_000_000;
  // Failure 1 at t0: stays connected
  const r1 = resolveDesktopProbeState('connected', INITIAL_FAILURE_WINDOW, 'failed', t0, t0 + 1000);
  assert.equal(r1.state, 'connected');
  assert.equal(r1.tracker.consecutiveFailures, 1);
  assert.equal(r1.nextDelayMs, RETRY_POLL_MS);

  // Failure 2 at t0 + 10s: still connected
  const r2 = resolveDesktopProbeState(r1.state, r1.tracker, 'failed', t0 + 9000, t0 + 10000);
  assert.equal(r2.state, 'connected');
  assert.equal(r2.tracker.consecutiveFailures, 2);

  // Failure 3 at t0 + 15s (< 18s grace): still connected
  const r3Early = resolveDesktopProbeState(r2.state, r2.tracker, 'failed', t0 + 14000, t0 + 15000);
  assert.equal(r3Early.state, 'connected');
  assert.equal(r3Early.tracker.consecutiveFailures, 3);

  // Failure 4 at t0 + 18.5s (>= 3 failures AND >= 18s): flips to offline
  const r4Offline = resolveDesktopProbeState(r3Early.state, r3Early.tracker, 'failed', t0 + 18000, t0 + 18500);
  assert.equal(r4Offline.state, 'offline');
  assert.equal(r4Offline.recovered, false);

  // Recovery from offline -> connected emits recovered=true and resets tracker
  const rRecovered = resolveDesktopProbeState('offline', r4Offline.tracker, 'connected', t0 + 22000, t0 + 22200);
  assert.equal(rRecovered.state, 'connected');
  assert.equal(rRecovered.recovered, true);
  assert.equal(rRecovered.tracker.consecutiveFailures, 0);
  assert.equal(rRecovered.nextDelayMs, CONNECTED_POLL_MS);

  // 401/403 immediately switches to unpaired
  const rUnpaired = resolveDesktopProbeState('connected', INITIAL_FAILURE_WINDOW, 'unpaired', t0, t0 + 200);
  assert.equal(rUnpaired.state, 'unpaired');
});

test('3. Offline outbox queue: SHA-256 vector, idempotent dedupe, retry, and flush', async () => {
  // Official FIPS 180-4 SHA-256 test vector for "abc"
  assert.equal(
    sha256Text('abc'),
    'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad',
  );
  const bytesHash = sha256Bytes(base64ToUint8Array(Buffer.from('alba-raw-look').toString('base64')));
  assert.equal(bytesHash, sha256Text('alba-raw-look'));

  const store = new MemoryOutboxStore();
  const queue = new OutboxQueue(store);

  const first = await queue.enqueue({
    sha256: bytesHash,
    localUri: 'file:///sandbox/photo1.jpg',
    filename: 'photo1.jpg',
    mimeType: 'image/jpeg',
    sceneBucket: 'snow_mountain',
    polarity: 'love',
    note: '通透高光',
    tags: ['雪山'],
    autoAnalyzeWithLlm: true,
    sourceApp: 'Instagram',
  });
  assert.equal(first.deduplicated, false);

  // Re-sharing identical image bytes updates metadata in-place without creating duplicate record
  const duplicate = await queue.enqueue({
    sha256: bytesHash,
    localUri: 'file:///sandbox/photo1_copy.jpg',
    filename: 'photo1.jpg',
    mimeType: 'image/jpeg',
    sceneBucket: 'snow_mountain',
    polarity: 'love',
    note: '通透高光 + 冷青暗部',
    tags: ['雪山', '冷青'],
    autoAnalyzeWithLlm: true,
    sourceApp: 'Instagram',
  });
  assert.equal(duplicate.deduplicated, true);
  assert.equal(duplicate.entry.id, first.entry.id);
  assert.equal((await store.listAll()).length, 1);

  // First flush fails (e.g. subway offline) -> stays failed with attempts=1
  const failRes = await queue.flushPending('http://192.168.1.8:8765', async () => {
    throw new Error('network down');
  });
  assert.equal(failRes.attempted, 1);
  assert.equal(failRes.synced, 0);
  assert.equal(failRes.failed, 1);
  assert.equal(failRes.remaining, 1);
  // 首次续传时归给当时连接的电脑
  const afterFail = await store.findByIdentity('http://192.168.1.8:8765', bytesHash);
  assert.equal(afterFail?.status, 'failed');
  assert.equal(afterFail?.attempts, 1);

  // Reconnect flush succeeds -> transitions to synced with remoteId
  const okRes = await queue.flushPending('http://192.168.1.8:8765', async (entry) => ({
    remoteId: `insp_${entry.sha256.slice(0, 8)}`,
  }));
  assert.equal(okRes.synced, 1);
  assert.equal(okRes.remaining, 0);
  const afterOk = await store.findByIdentity('http://192.168.1.8:8765', bytesHash);
  assert.equal(afterOk?.status, 'synced');
  assert.equal(afterOk?.attempts, 2);
  assert.equal(afterOk?.remoteId, `insp_${bytesHash.slice(0, 8)}`);
  assert.equal(afterOk?.metaVersion, 2);
  assert.equal(afterOk?.syncedMetaVersion, 2);
});

test('3b. Outbox identity (server_id, content_sha, meta_version): switch desktop, edit during upload, retry', async () => {
  const A = 'http://192.168.1.8:8765';
  const B = 'https://nas.example.com/alba';
  const store = new MemoryOutboxStore();
  const queue = new OutboxQueue(store);
  const base = {
    sha256: sha256Text('photo-42'),
    localUri: 'file:///sandbox/alba-outbox/42.jpg',
    filename: '42.jpg',
    mimeType: 'image/jpeg',
    sceneBucket: 'snow_mountain',
    polarity: 'love',
    tags: [],
    autoAnalyzeWithLlm: false,
  };
  await queue.enqueue({ ...base, note: '第一版' });

  // 上传途中用户又改了备注：上传完成只确认发出的版本 1，新备注保留并继续待传
  const sentNotes = [];
  const r1 = await queue.flushPending(A, async (entry) => {
    sentNotes.push(entry.note);
    if (sentNotes.length === 1) {
      const res = await queue.enqueue({ ...base, note: '上传中改的备注', serverId: A });
      assert.equal(res.deduplicated, true);
    }
    return { remoteId: 'insp_42' };
  });
  assert.equal(r1.synced, 1);
  assert.equal(r1.remaining, 1);
  let row = await store.findByIdentity(A, base.sha256);
  assert.equal(row.note, '上传中改的备注');
  assert.equal(row.metaVersion, 2);
  assert.equal(row.syncedMetaVersion, 1);
  assert.equal(row.status, 'pending');

  // 断网：失败后保留，联网后发第 2 版
  const r2 = await queue.flushPending(A, async () => {
    throw new Error('offline');
  });
  assert.equal(r2.failed, 1);
  row = await store.findByIdentity(A, base.sha256);
  assert.equal(row.status, 'failed');
  assert.equal(row.note, '上传中改的备注');
  const r3 = await queue.flushPending(A, async (entry) => {
    sentNotes.push(entry.note);
    return { remoteId: 'insp_42' };
  });
  assert.equal(r3.synced, 1);
  assert.equal(r3.remaining, 0);
  assert.deepEqual(sentNotes, ['第一版', '上传中改的备注']);
  row = await store.findByIdentity(A, base.sha256);
  assert.equal(row.syncedMetaVersion, 2);
  assert.equal(row.status, 'synced');

  // 同图同元数据再分享给 A：不产生新版本，不再上传
  await queue.enqueue({ ...base, note: '上传中改的备注', serverId: A });
  assert.equal((await queue.flushPending(A, async () => ({ remoteId: 'x' }))).attempted, 0);

  // 换电脑：同一张图对 B 是新记录，A 那条原样保留
  await queue.enqueue({ ...base, note: '给新电脑' });
  const toB = [];
  const r4 = await queue.flushPending(B, async (entry) => {
    toB.push(entry.serverId);
    return { remoteId: 'nas_42' };
  });
  assert.equal(r4.synced, 1);
  assert.deepEqual(toB, [B]);
  const all = await store.listAll();
  assert.equal(all.length, 2);
  assert.equal((await store.findByIdentity(A, base.sha256)).note, '上传中改的备注');
  assert.equal((await store.findByIdentity(B, base.sha256)).remoteId, 'nas_42');

  // 绑定 B 时给 A 的待传内容不会被发到 B，也不会丢
  await queue.enqueue({ ...base, note: 'A 的第三版', serverId: A });
  const r5 = await queue.flushPending(B, async () => ({ remoteId: 'nas_42' }));
  assert.equal(r5.attempted, 0);
  row = await store.findByIdentity(A, base.sha256);
  assert.equal(row.metaVersion, 3);
  assert.equal(row.status, 'pending');

  // 未绑定的新改动在 A 上续传时并进 A 的记录，不留重复行
  await queue.enqueue({ ...base, note: 'A 的第四版' });
  const r6 = await queue.flushPending(A, async (entry) => ({ remoteId: entry.note }));
  assert.equal(r6.synced, 1);
  row = await store.findByIdentity(A, base.sha256);
  assert.equal(row.remoteId, 'A 的第四版');
  assert.equal(row.syncedMetaVersion, row.metaVersion);
  assert.equal((await store.listAll()).length, 2);
});

test('4. Pairing protocol, wrong-root guard, 5xx single retry, and ingest request builder', async () => {
  // 4a. Wrong root webpage detection (e.g. OpenList HTML instead of Alba /alba subpath)
  const wrongRootFetch = async (url) => {
    if (url.endsWith('/api/health')) return mockResponse(404, 'Not Found', 'text/plain');
    return mockResponse(200, '<html><title>OpenList</title></html>', 'text/html');
  };
  const badProbe = await probeAlbaServer('https://nas.example.com', undefined, wrongRootFetch);
  assert.equal(badProbe.ok, false);
  assert.equal(badProbe.isAlba, false);
  assert.match(badProbe.detail, /访问路径/);

  // 4b. Single retry on transient 502 reverse-proxy blip
  let healthCalls = 0;
  const flakyAlbaFetch = async (url) => {
    assert.equal(url, 'https://nas.example.com/alba/api/health');
    healthCalls += 1;
    if (healthCalls === 1) return mockResponse(502, 'Bad Gateway', 'text/plain');
    return mockResponse(200, { ok: true, service: 'alba-sync', serverName: 'Studio-PC', protocolVersion: '0.1' });
  };
  const okProbe = await probeAlbaServer('https://nas.example.com/alba/', undefined, flakyAlbaFetch);
  assert.equal(okProbe.ok, true);
  assert.equal(okProbe.isAlba, true);
  assert.equal(okProbe.serverName, 'Studio-PC');
  assert.equal(healthCalls, 2);

  // 4c. Device pairing exchange & authenticated ping
  const pairFetch = async (url, init) => {
    if (url.endsWith('/api/device-pair/exchange')) {
      const payload = JSON.parse(String(init?.body));
      assert.equal(payload.code, '482910');
      assert.equal(payload.platform, 'ios');
      return mockResponse(200, {
        deviceId: 'dev_iphone_01',
        token: 'tok_revocable_xyz',
        serverName: 'Studio-PC',
        protocolVersion: '0.1',
      });
    }
    assert.equal(init?.headers?.Authorization, 'Bearer tok_revocable_xyz');
    return mockResponse(200, { ok: true, serverName: 'Studio-PC' });
  };
  const paired = await exchangeDevicePairingCode('https://nas.example.com/alba', '482910', 'My iPhone', 'ios', pairFetch);
  assert.equal(paired.token, 'tok_revocable_xyz');
  const ping = await pingPairedServer(
    { serverUrl: 'https://nas.example.com/alba', deviceToken: paired.token },
    pairFetch,
  );
  assert.equal(ping.ok, true);
  assert.equal(ping.serverName, 'Studio-PC');

  // 4d. Inspiration ingest request builder + 5xx single retry + taste vote
  const req = buildIngestInspirationRequest(
    { serverUrl: 'https://nas.example.com/alba/', deviceToken: 'tok_123' },
    {
      sha256: 'deadbeef',
      filename: 'dawn.jpg',
      mimeType: 'image/jpeg',
      imageBase64: 'AAAA',
      sceneBucket: 'landscape',
      polarity: 'love',
      note: '晨曦暖高光',
      tags: ['风光'],
      autoAnalyzeWithLlm: true,
    },
  );
  assert.equal(req.url, 'https://nas.example.com/alba/api/inspirations/ingest');
  assert.equal(req.headers['X-Idempotency-Key'], 'deadbeef');
  assert.equal(req.headers.Authorization, 'Bearer tok_123');

  let ingestCalls = 0;
  const ingestRes = await ingestInspiration(
    { serverUrl: 'https://nas.example.com/alba', deviceToken: 'tok_123' },
    req.body,
    async () => {
      ingestCalls += 1;
      if (ingestCalls === 1) return mockResponse(503, 'Service Unavailable', 'text/plain');
      return mockResponse(200, {
        ok: true,
        inspiration: {
          id: 'insp_1',
          sha256: 'deadbeef',
          imageUri: '/thumbs/insp_1.jpg',
          sceneBucket: 'landscape',
          polarity: 'love',
          note: '晨曦暖高光',
          tags: ['风光'],
          oklabSwatches: ['#18181A', '#E2B478'],
          autoAnalyzeWithLlm: true,
          syncStatus: 'synced',
          createdAt: '2026-12-16T00:00:00Z',
          updatedAt: '2026-12-16T00:00:00Z',
        },
      });
    },
  );
  assert.equal(ingestCalls, 2);
  assert.equal(ingestRes.inspiration.id, 'insp_1');

  const voteRes = await submitTasteVote(
    { serverUrl: 'https://nas.example.com/alba', deviceToken: 'tok_123' },
    { duelId: 'd_1', sceneBucket: 'landscape', chosenOptionId: 'opt_a', rejectedOptionIds: ['opt_b'] },
    async (url, init) => {
      assert.equal(url, 'https://nas.example.com/alba/api/taste/vote');
      const body = JSON.parse(String(init?.body));
      assert.equal(body.chosenOptionId, 'opt_a');
      return mockResponse(200, { ok: true, btSamples: 42 });
    },
  );
  assert.equal(voteRes.btSamples, 42);

  // 4e. Feedback sanitizer strips private IPs, Tailscale IPs, and tokens
  const clean = sanitizeDiagnosticText('Failed Bearer secret123 on 192.168.1.8 and 100.77.88.99');
  assert.ok(!clean.includes('secret123'));
  assert.ok(!clean.includes('192.168.1.8'));
  assert.ok(!clean.includes('100.77.88.99'));
  const bundle = buildSanitizedFeedbackBundle({
    appVersion: '0.1.0',
    platform: 'ios 19',
    connectionState: 'offline',
    connectionReason: 'timeout at 100.80.1.2',
    pendingOutboxCount: 3,
    settings: {
      serverUrl: 'https://private.example.com/alba',
      deviceId: 'dev_1',
      serverName: 'HomePC',
      protocolVersion: '0.1',
      themeMode: 'night',
      defaultSceneBucket: 'landscape',
      autoAnalyzeWithLlm: true,
      byokProvider: 'openai',
      byokBaseUrl: '',
      byokModel: '',
    },
  });
  assert.ok(!bundle.includes('100.80.1.2'));
  assert.ok(!bundle.includes('private.example.com'));
  assert.match(bundle, /subpath=true/);
});

test('5. Expo Config Plugin: Android Manifest SEND/SEND_MULTIPLE & iOS plist/entitlements & Share Extension', () => {
  // 5a. Android manifest transformation + idempotency
  const sampleManifest = {
    manifest: {
      application: [
        {
          activity: [
            {
              $: { 'android:name': '.MainActivity' },
              'intent-filter': [],
            },
          ],
        },
      ],
    },
  };
  sharePlugin.applyAndroidShareIntentFilters(sampleManifest);
  sharePlugin.applyAndroidShareIntentFilters(sampleManifest); // Must be idempotent
  const mainActivity = sampleManifest.manifest.application[0].activity[0];
  assert.equal(mainActivity.$['android:launchMode'], 'singleTask');
  const filters = mainActivity['intent-filter'];
  assert.equal(filters.length, 2);
  assert.equal(filters[0].action[0].$['android:name'], 'android.intent.action.SEND');
  assert.equal(filters[0].data[0].$['android:mimeType'], 'image/*');
  assert.equal(filters[1].action[0].$['android:name'], 'android.intent.action.SEND_MULTIPLE');
  assert.equal(filters[1].data[0].$['android:mimeType'], 'image/*');

  // 5b. iOS Info.plist & Entitlements transformation
  const plist = sharePlugin.applyIosShareInfoPlist({}, { shareUrlScheme: 'alba', appGroupIdentifier: 'group.com.hjsmith.alba' });
  assert.equal(plist.ITSAppUsesNonExemptEncryption, false);
  assert.equal(plist.NSAppTransportSecurity.NSAllowsLocalNetworking, true);
  assert.equal(plist.AlbaAppGroupIdentifier, 'group.com.hjsmith.alba');
  assert.equal(plist.CFBundleURLTypes[0].CFBundleURLSchemes[0], 'alba');

  const entitlements = sharePlugin.applyIosShareEntitlements({}, { appGroupIdentifier: 'group.com.hjsmith.alba' });
  assert.deepEqual(entitlements['com.apple.security.application-groups'], ['group.com.hjsmith.alba']);

  // 5c. iOS Share Extension source files exist and match contract
  const swiftSrc = fs.readFileSync(path.join(projectRoot, 'ios-share-extension/ShareViewController.swift'), 'utf8');
  const extPlist = fs.readFileSync(path.join(projectRoot, 'ios-share-extension/Info.plist'), 'utf8');
  const extEnt = fs.readFileSync(path.join(projectRoot, 'ios-share-extension/AlbaShareExtension.entitlements'), 'utf8');
  assert.match(swiftSrc, /UTType\.image/);
  assert.match(swiftSrc, /group\.com\.hjsmith\.alba/);
  assert.match(swiftSrc, /share\?batch=/);
  assert.match(extPlist, /NSExtensionActivationSupportsImageWithMaxCount/);
  assert.match(extPlist, /com\.apple\.share-services/);
  assert.match(extEnt, /group\.com\.hjsmith\.alba/);
});

const studio = { serverUrl: 'https://nas.example.com/alba', deviceToken: 'paired_123' };
const auth = { Authorization: 'Bearer paired_123' };

test('6. 逆向配方兼容嵌套扩展、Rust 展开字段和顶层字段，风格卡 JSON 可离线回读', async () => {
  const recipe = {
    exposure_ev: -0.35, contrast: 12, highlights: -38, shadows: 0, temperature_k: 5210,
    vibrance: 16, saturation: -8, mood: '清冷', summary: '保留雪峰层次', black_lift_pct: 3.4,
  };
  const items = await listInspirations(studio, {}, async () => mockResponse(200, [
    { id: 'a', styleCard: { extra: { reversed_recipe: recipe }, lightingRatio: '侧逆光' } },
    { id: 'b', style_card: { reversed_recipe: recipe, memory_rules: ['保留高光'] } },
    { id: 'c', reversedRecipe: recipe },
    { id: 'd', styleCard: { reversedRecipe: recipe } },
    { id: 'e', style_card: { summary: '旧卡片' } },
    { id: 'f' },
  ]));
  for (const item of items.slice(0, 4)) {
    const stored = JSON.parse(JSON.stringify(item.styleCard));
    assert.deepEqual(stored.reversedRecipe, recipe);
  }
  assert.equal(items[0].styleCard.lightingRatio, '侧逆光');
  assert.equal(items[1].styleCard.explicitMemory, '保留高光');
  assert.equal(items[4].styleCard.whiteboxDirection, '旧卡片');
  assert.equal(items[4].styleCard.reversedRecipe, undefined);
  assert.equal(items[5].styleCard, null);
});

const galleryEntry = {
  id: 'entry-1', filename: '峰顶.jpg', scene_bucket: 'snow_mountain', recipe_label: '青橙 2383',
  thumbnail_url: '/api/gallery/entry-1/thumb', finished_at: '2026-12-16T09:00:00Z', rating: 4, flag: 1,
};

test('7. 最近成片支持相对路径和反代前缀，缩略图及预览带 Bearer，本地图片不带', async () => {
  const [item, legacy] = await fetchRecentGallery(studio, 18, async (url, init) => {
    assert.equal(url, studio.serverUrl + '/api/gallery/recent?limit=18');
    assert.equal(init.headers.Authorization, auth.Authorization);
    return mockResponse(200, [
      { ...galleryEntry, preview_url: '/api/gallery/entry-1/preview' },
      { id: 'old', thumbnailUrl: 'https://other.example.com/unsafe' },
    ]);
  });
  assert.equal(item.recipeLabel, '青橙 2383');
  assert.equal(item.sceneBucket, 'snow_mountain');
  assert.equal(item.rating, 4);
  assert.equal(item.flag, 1);
  assert.equal(legacy.flag, 0);
  assert.equal(legacy.rating, 0);
  assert.equal(legacy.thumbnailUrl, studio.serverUrl + '/api/gallery/old/thumb');
  for (const [url, suffix] of [[item.thumbnailUrl, 'thumb'], [item.previewUrl, 'preview']]) {
    assert.deepEqual(buildAuthImageSource(url, ' paired_123 '), {
      uri: studio.serverUrl + '/api/gallery/entry-1/' + suffix, headers: auth,
    });
  }
  assert.deepEqual(buildAuthImageSource('file:///local.jpg', 'secret'), { uri: 'file:///local.jpg' });
  assert.deepEqual(buildAuthImageSource(item.thumbnailUrl, null), { uri: item.thumbnailUrl });
});

function checkStudioPost(url, init, route, expected) {
  assert.equal(url, studio.serverUrl + '/api/studio/' + route);
  assert.equal(init.method, 'POST');
  assert.equal(init.headers.Authorization, auth.Authorization);
  assert.equal(init.headers['Content-Type'], 'application/json');
  assert.deepEqual(JSON.parse(init.body), expected);
}

test('8. 审片提交星级和数值旗标，并读取电脑端保存的成片记录', async () => {
  for (const [rating, flag] of [[5, 1], [1, -1], [0, 0]]) {
    const body = { entryId: galleryEntry.id, rating, flag };
    const saved = await submitStudioReview(studio, body, async (url, init) => {
      checkStudioPost(url, init, 'review', body);
      return mockResponse(200, { ...galleryEntry, rating, flag });
    });
    assert.equal(saved.id, body.entryId);
    assert.equal(saved.rating, rating);
    assert.equal(saved.flag, flag);
    assert.equal(saved.thumbnailUrl, studio.serverUrl + galleryEntry.thumbnail_url);
  }
  const withRevision = { entryId: galleryEntry.id, rating: 4, flag: 0, expectedRevision: 7 };
  await submitStudioReview(studio, withRevision, async (url, init) => {
    checkStudioPost(url, init, 'review', withRevision);
    return mockResponse(200, { ...galleryEntry, rating: 4, flag: 0, revision: 8 });
  });
  await assert.rejects(submitStudioReview(studio, { entryId: 'gone', rating: 4, flag: 0 },
    async () => mockResponse(404, { error: '找不到成片' })), /404.*找不到成片/);
});

test('9. 三种命令原样下发并读取队列回执，未收到响应时不重复派发', async () => {
  const requests = [
    { command: 'apply_inspiration', targetId: 'insp-1', prompt: '套用灵感白盒基因' },
    { command: 'hetero_batch', persona: 'film-art', diversity: 0.85 },
    { command: 'redevelop', targetId: 'entry-1', prompt: '压暗雪峰高光' },
  ];
  for (const body of requests) {
    const receipt = { ...body, id: 'cmd-1', status: 'queued' };
    const result = await submitStudioCommand(studio, body, async (url, init) => {
      checkStudioPost(url, init, 'command', body);
      return mockResponse(200, receipt);
    });
    assert.deepEqual(result, receipt);
  }
  let calls = 0;
  await assert.rejects(submitStudioCommand(studio, requests[2], async () => {
    calls++;
    return mockResponse(503, { error: '电脑端忙' });
  }), /503.*电脑端忙/);
  assert.equal(calls, 1);
});

test('10. 远程队列 GET 读取四种状态、执行摘要与错误信息', async () => {
  const list = ['queued', 'running', 'done', 'failed'].map((status, i) => ({
    id: 'cmd-' + i, status, command: 'redevelop', targetId: 'entry-1',
    resultSummary: [null, null, '新成片已回传', '原片未绑定'][i],
  }));
  const result = await fetchStudioCommands(studio, async (url, init) => {
    assert.equal(url, studio.serverUrl + '/api/studio/commands');
    assert.equal(init.method, 'GET');
    assert.equal(init.headers.Authorization, auth.Authorization);
    assert.equal(init.body, undefined);
    return mockResponse(200, list);
  });
  assert.deepEqual(result, list);
});

test('11. 未写协议：公网（含裸公网 IPv6）补 HTTPS，局域网补 HTTP；明文 HTTP 只放行局域网，公网一律拦下', async () => {
  assert.equal(normalizeServerUrl('example.com:8787'), 'https://example.com:8787');
  assert.equal(normalizeServerUrl('8.8.8.8:8787'), 'https://8.8.8.8:8787');
  assert.equal(normalizeServerUrl('172.32.0.1:8787'), 'https://172.32.0.1:8787');
  assert.equal(normalizeServerUrl('172.20.1.2:8787'), 'http://172.20.1.2:8787');
  assert.equal(normalizeServerUrl('10.0.2.2:8787'), 'http://10.0.2.2:8787');
  assert.equal(normalizeServerUrl('localhost:8787'), 'http://localhost:8787');
  assert.equal(normalizeServerUrl('[::1]:8787'), 'http://[::1]:8787');
  assert.equal(normalizeServerUrl('[2001:db8::5]:8787'), 'https://[2001:db8::5]:8787');
  assert.equal(normalizeServerUrl('darkroom:8787'), 'http://darkroom:8787');
  // 裸 IPv6：公网补 https://[…]，回环 / ULA / 链路本地补 http://[…]
  assert.equal(normalizeServerUrl('2001:db8::1'), 'https://[2001:db8::1]');
  assert.equal(normalizeServerUrl('2001:db8::1/alba/'), 'https://[2001:db8::1]/alba');
  assert.equal(normalizeServerUrl('2606:4700::1111'), 'https://[2606:4700::1111]');
  assert.equal(normalizeServerUrl('::1'), 'http://[::1]');
  assert.equal(normalizeServerUrl('fc00::8'), 'http://[fc00::8]');
  assert.equal(normalizeServerUrl('fe80::1'), 'http://[fe80::1]');
  assert.equal(new URL(normalizeServerUrl('2001:db8::1')).hostname, '[2001:db8::1]');
  assert.equal(transportError('2001:db8::1'), '');
  assert.equal(joinApi('2001:db8::1', '/api/health'), 'https://[2001:db8::1]/api/health');

  for (const h of ['127.0.0.1', '10.1.2.3', '172.16.0.1', '172.31.9.9', '192.168.0.1', '100.64.0.1', '100.127.0.1',
    '::1', '[::1]', 'fd7a::1', 'fc00::1', '[fe80::1]', 'nas.local', 'localhost', 'darkroom', 'x.home.arpa'])
    assert.equal(isPrivateHost(h), true, h);
  for (const h of ['172.15.0.1', '172.32.0.1', '100.63.0.1', '100.128.0.1', '11.0.0.1', '8.8.8.8', 'example.com',
    'nas.example.com', '2001:db8::1', '[2001:db8::1]', '2606:4700::1111'])
    assert.equal(isPrivateHost(h), false, h);

  // 公网域名 / 公网 IPv4 / 公网 IPv6 的明文 HTTP 一律拦下，没有开关能放宽
  for (const pub of ['http://nas.example.com:8787', 'http://example.com', 'http://8.8.8.8:8787', 'http://172.32.0.1',
    'http://100.128.0.1', 'http://[2001:db8::1]:8787']) {
    assert.match(transportError(pub), /仅支持加密连接（HTTPS）/, pub);
    assert.equal(transportError(pub.replace('http:', 'https:')), '', pub);
  }
  for (const lan of ['http://localhost:8787', 'http://127.0.0.1', 'http://[::1]:8787', 'http://10.0.0.8',
    'http://172.16.0.1', 'http://172.31.9.9', 'http://192.168.1.8:8787', 'http://100.64.0.1', 'http://100.127.1.1',
    'http://studio.local', 'http://[fd7a::1]', 'http://[fe80::1]', 'http://darkroom:8787'])
    assert.equal(transportError(lan), '', lan);

  for (const pub of ['http://nas.example.com:8787', 'http://[2001:db8::1]:8787']) {
    let called = false;
    const blocked = await probeAlbaServer(pub, undefined, async () => {
      called = true;
      return mockResponse(200, { ok: true });
    });
    assert.equal(blocked.ok, false);
    assert.match(blocked.detail, /HTTPS/);
    assert.equal(called, false, '被拦下的明文请求不能发出');
    await assert.rejects(
      fetchStudioCommands({ serverUrl: pub, deviceToken: 't' }, async () => {
        called = true;
        return mockResponse(200, []);
      }),
      /HTTPS/,
    );
    assert.equal(called, false);
  }
  const lan = await fetchStudioCommands({ serverUrl: 'http://192.168.1.8:8787', deviceToken: 't' }, async () =>
    mockResponse(200, []),
  );
  assert.deepEqual(lan, []);
});

test('12. 上传回执 llm_analysis_deferred=true 记为已送达待分析，发件箱汇总推迟张数', async () => {
  const res = await ingestInspiration(
    { serverUrl: 'http://192.168.1.8:8787', deviceToken: 'tok' },
    { sha256: 'abc', filename: 'a.png', mimeType: 'image/png', imageBase64: 'AAAA', sceneBucket: 'landscape',
      polarity: 'love', note: '', tags: [], autoAnalyzeWithLlm: true },
    async () => mockResponse(200, {
      id: 'i1', sha256: 'abc', filename: 'a.png', palette_hex: [], note: '', tags: [], sentiment: 'love',
      deduplicated: false, llm_analysis_queued: false, llm_analysis_deferred: true,
    }),
  );
  assert.equal(res.inspiration.llmAnalysisDeferred, true);
  assert.equal(res.inspiration.autoAnalyzeWithLlm, true, '推迟也算已请求分析，界面显示等待而不是完成');
  assert.equal(res.inspiration.styleCard ?? null, null);

  const queue = new OutboxQueue(new MemoryOutboxStore());
  await queue.enqueue({ sha256: 'abc', localUri: 'file:///a.png', filename: 'a.png', mimeType: 'image/png',
    sceneBucket: 'landscape', polarity: 'love', note: '', tags: [], autoAnalyzeWithLlm: true });
  const flush = await queue.flushPending('http://192.168.1.8:8787', async () => ({ remoteId: 'i1', analysisDeferred: true }));
  assert.equal(flush.synced, 1);
  assert.equal(flush.deferred, 1);
});

test('13. partial_failed 带成功/失败计数且不显示成已完成；审片修订号旧快照不覆盖新评分', () => {
  const partial = normalizeStudioCommand({
    id: 'b', command: 'hetero_batch', status: 'partial_failed', updatedAt: 'now', createdAt: 'now',
    extra: { succeeded_count: 8, failed_count: 2, total_count: 10 },
  });
  assert.equal(partial.status, 'partial_failed');
  assert.equal(commandStatusText(partial), '部分失败 · 成功 8 / 失败 2 / 共 10');
  assert.doesNotMatch(commandStatusText(partial), /已完成/);
  assert.equal(commandStatusText(normalizeStudioCommand({ id: 'c', command: 'redevelop', status: 'partial_failed' })),
    '部分失败 · 部分照片未处理，请在电脑查看明细');
  assert.equal(commandStatusText(normalizeStudioCommand({ id: 'd', command: 'redevelop', status: 'done' })), '已完成');
  assert.equal(
    commandStatusText(normalizeStudioCommand({ id: 'f', command: 'hetero_batch', status: 'partial_failed', succeeded_count: 7, failed_count: 1, skipped_count: 2 })),
    '部分失败 · 成功 7 / 失败 1 / 跳过 2',
  );
  assert.equal(normalizeStudioCommand({ id: 'e', command: 'redevelop', status: 'weird' }).status, 'queued');

  const photo = (rating, revision) => ({ id: 'p', filename: 'p.jpg', sceneBucket: '', thumbnailUrl: '', rating, flag: 0,
    recipeLabel: '', finishedAt: '', revision });
  assert.equal(keepNewerReview([photo(5, 3)], [photo(1, 2)])[0].rating, 5);
  assert.equal(keepNewerReview([photo(5, 3)], [photo(2, 4)])[0].rating, 2);
  assert.equal(keepNewerReview([photo(5)], [photo(2)])[0].rating, 2);
});
