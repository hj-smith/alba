import { NativeEventEmitter, NativeModules, Platform } from 'react-native';
import * as Linking from 'expo-linking';
import { File, Paths } from 'expo-file-system';
import type { SharedIncomingImage } from '../types';

type NativeShareModuleShape = {
  consumePendingSharedImages?: () => Promise<
    Array<{ uri: string; filename?: string; mimeType?: string; sourceApp?: string }>
  >;
  readAppGroupBatch?: (batchId: string) => Promise<
    Array<{ uri: string; filename?: string; mimeType?: string; sourceApp?: string }>
  >;
};

const nativeShareModule = NativeModules.AlbaShareReceiver as NativeShareModuleShape | undefined;

function guessFilename(uri: string, index: number): string {
  const clean = uri.split('?')[0] ?? uri;
  const part = clean.split('/').pop();
  if (part && part.includes('.')) return decodeURIComponent(part);
  return `alba_share_${Date.now()}_${index + 1}.jpg`;
}

function guessMimeType(filename: string): string {
  const lower = filename.toLowerCase();
  if (lower.endsWith('.png')) return 'image/png';
  if (lower.endsWith('.webp')) return 'image/webp';
  if (lower.endsWith('.heic') || lower.endsWith('.heif')) return 'image/heic';
  return 'image/jpeg';
}

/**
 * Parses `alba://share?batch=...` or `alba://share?uri=...` deep links fired by iOS Share Extension
 * or Android Intent bridge into normalized `SharedIncomingImage[]`.
 */
export async function resolveIncomingShareUrl(url: string): Promise<SharedIncomingImage[]> {
  if (!url) return [];
  const parsed = Linking.parse(url);
  const hostOrPath = `${parsed.hostname ?? ''}/${parsed.path ?? ''}`.replace(/^\/+|\/+$/g, '');
  if (!hostOrPath.startsWith('share')) return [];

  const params = parsed.queryParams ?? {};
  const now = new Date().toISOString();

  // iOS Share Extension batch manifest inside App Group container
  const batchId = typeof params.batch === 'string' ? params.batch : undefined;
  if (batchId) {
    if (nativeShareModule?.readAppGroupBatch) {
      const items = await nativeShareModule.readAppGroupBatch(batchId);
      return items.map((item, idx) => {
        const filename = item.filename || guessFilename(item.uri, idx);
        return {
          uri: item.uri,
          filename,
          mimeType: item.mimeType || guessMimeType(filename),
          sourceApp: item.sourceApp || 'iOS 分享面板',
          receivedAt: now,
        };
      });
    }
    try {
      const sharedDir = Paths.appleSharedContainers?.['group.com.hjsmith.alba'];
      if (sharedDir) {
        const manifestFile = new File(sharedDir, 'AlbaShareBatches', batchId, 'batch.json');
        if (manifestFile.exists) {
          const parsedManifest = JSON.parse(await manifestFile.text()) as {
            images?: Array<{ uri: string; filename?: string; mimeType?: string; sourceApp?: string }>;
          };
          if (Array.isArray(parsedManifest.images)) {
            return parsedManifest.images.map((item, idx) => {
              const filename = item.filename || guessFilename(item.uri, idx);
              return {
                uri: item.uri,
                filename,
                mimeType: item.mimeType || guessMimeType(filename),
                sourceApp: item.sourceApp || 'iOS 分享面板',
                receivedAt: now,
              };
            });
          }
        }
      }
    } catch {
      // Fall through to manifest/uri query params
    }
  }

  // Fallback direct manifest file path passed via query param
  const manifestUri = typeof params.manifest === 'string' ? params.manifest : undefined;
  if (manifestUri) {
    try {
      const raw = await new File(manifestUri).text();
      const parsedManifest = JSON.parse(raw) as {
        images?: Array<{ uri: string; filename?: string; mimeType?: string; sourceApp?: string }>;
      };
      if (Array.isArray(parsedManifest.images)) {
        return parsedManifest.images.map((item, idx) => {
          const filename = item.filename || guessFilename(item.uri, idx);
          return {
            uri: item.uri,
            filename,
            mimeType: item.mimeType || guessMimeType(filename),
            sourceApp: item.sourceApp || (Platform.OS === 'ios' ? 'iOS 分享面板' : 'Android 分享面板'),
            receivedAt: now,
          };
        });
      }
    } catch {
      // Ignore unreadable temporary manifest
    }
  }

  const rawUris = params.uri;
  const uris = Array.isArray(rawUris) ? rawUris : typeof rawUris === 'string' ? [rawUris] : [];
  const sourceApp = typeof params.source === 'string' ? params.source : undefined;
  return uris
    .filter((u) => Boolean(u && u.trim()))
    .map((uri, idx) => {
      const filename = guessFilename(uri, idx);
      return {
        uri,
        filename,
        mimeType: guessMimeType(filename),
        sourceApp,
        receivedAt: now,
      };
    });
}

/**
 * Drains pending shared images captured by Android `AlbaShareReceiver` or iOS Share Extension.
 */
export async function consumeNativePendingShares(): Promise<SharedIncomingImage[]> {
  if (!nativeShareModule?.consumePendingSharedImages) return [];
  try {
    const list = await nativeShareModule.consumePendingSharedImages();
    const now = new Date().toISOString();
    return (list ?? []).map((item, idx) => {
      const filename = item.filename || guessFilename(item.uri, idx);
      return {
        uri: item.uri,
        filename,
        mimeType: item.mimeType || guessMimeType(filename),
        sourceApp: item.sourceApp || (Platform.OS === 'android' ? 'Android 系统分享' : 'iOS 系统分享'),
        receivedAt: now,
      };
    });
  } catch {
    return [];
  }
}

export function subscribeIncomingShares(onImages: (images: SharedIncomingImage[]) => void): () => void {
  const unsubscribes: Array<() => void> = [];

  void Linking.getInitialURL().then((initial) => {
    if (!initial) return;
    void resolveIncomingShareUrl(initial).then((images) => {
      if (images.length > 0) onImages(images);
    });
  });

  const urlSub = Linking.addEventListener('url', ({ url }) => {
    void resolveIncomingShareUrl(url).then((images) => {
      if (images.length > 0) onImages(images);
    });
  });
  unsubscribes.push(() => urlSub.remove());

  void consumeNativePendingShares().then((images) => {
    if (images.length > 0) onImages(images);
  });

  if (nativeShareModule) {
    const emitter = new NativeEventEmitter(NativeModules.AlbaShareReceiver);
    const nativeSub = emitter.addListener('onAlbaSharedImages', (rawPayload: unknown) => {
      const payload = rawPayload as Array<{ uri: string; filename?: string; mimeType?: string; sourceApp?: string }>;
      if (!Array.isArray(payload) || payload.length === 0) return;
      const now = new Date().toISOString();
      onImages(
        payload.map((item, idx) => {
          const filename = item.filename || guessFilename(item.uri, idx);
          return {
            uri: item.uri,
            filename,
            mimeType: item.mimeType || guessMimeType(filename),
            sourceApp: item.sourceApp,
            receivedAt: now,
          };
        }),
      );
    });
    unsubscribes.push(() => nativeSub.remove());
  }

  return () => {
    for (const fn of unsubscribes) fn();
  };
}
