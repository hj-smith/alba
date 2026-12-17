const fs = require('node:fs');
const path = require('node:path');
const {
  withAndroidManifest,
  withDangerousMod,
  withEntitlementsPlist,
  withInfoPlist,
  withMainActivity,
  withMainApplication,
} = require('@expo/config-plugins');

const DEFAULT_APP_GROUP = 'group.com.hjsmith.alba';
const DEFAULT_SCHEME = 'alba';

/**
 * Pure AndroidManifest transformer: idempotently injects SEND and SEND_MULTIPLE
 * intent filters for `image/*` onto MainActivity so Alba appears in Android's system Share Sheet.
 */
function applyAndroidShareIntentFilters(androidManifest) {
  const manifest = androidManifest.manifest ?? androidManifest;
  const app = manifest.application?.[0];
  if (!app || !Array.isArray(app.activity)) {
    return androidManifest;
  }

  const mainActivity =
    app.activity.find((act) => {
      const name = act.$?.['android:name'] ?? '';
      return name === '.MainActivity' || name.endsWith('.MainActivity');
    }) ?? app.activity[0];

  if (!mainActivity) return androidManifest;
  mainActivity.$ = mainActivity.$ ?? {};
  // singleTask ensures sharing into an already-running Alba delivers via onNewIntent cleanly
  mainActivity.$['android:launchMode'] = 'singleTask';

  mainActivity['intent-filter'] = mainActivity['intent-filter'] ?? [];

  const requiredActions = [
    'android.intent.action.SEND',
    'android.intent.action.SEND_MULTIPLE',
  ];

  for (const actionName of requiredActions) {
    const alreadyExists = mainActivity['intent-filter'].some((filter) => {
      const actions = filter.action ?? [];
      const dataList = filter.data ?? [];
      const hasAction = actions.some((a) => a.$?.['android:name'] === actionName);
      const hasImageMime = dataList.some((d) => d.$?.['android:mimeType'] === 'image/*');
      return hasAction && hasImageMime;
    });

    if (!alreadyExists) {
      mainActivity['intent-filter'].push({
        action: [{ $: { 'android:name': actionName } }],
        category: [{ $: { 'android:name': 'android.intent.category.DEFAULT' } }],
        data: [{ $: { 'android:mimeType': 'image/*' } }],
      });
    }
  }

  return androidManifest;
}

/**
 * Pure iOS Info.plist transformer: ensures URL scheme (`alba://share`), local networking,
 * and non-exempt encryption flag are present for Share Extension handoff and LAN/Tailscale sync.
 */
function applyIosShareInfoPlist(infoPlist, options = {}) {
  const scheme = options.shareUrlScheme || DEFAULT_SCHEME;
  const appGroup = options.appGroupIdentifier || DEFAULT_APP_GROUP;

  const urlTypes = Array.isArray(infoPlist.CFBundleURLTypes) ? [...infoPlist.CFBundleURLTypes] : [];
  const hasScheme = urlTypes.some(
    (entry) => Array.isArray(entry.CFBundleURLSchemes) && entry.CFBundleURLSchemes.includes(scheme),
  );
  if (!hasScheme) {
    urlTypes.push({
      CFBundleTypeRole: 'Editor',
      CFBundleURLName: 'com.hjsmith.alba.share',
      CFBundleURLSchemes: [scheme],
    });
  }
  infoPlist.CFBundleURLTypes = urlTypes;
  infoPlist.AlbaAppGroupIdentifier = appGroup;
  infoPlist.ITSAppUsesNonExemptEncryption = false;
  infoPlist.NSAppTransportSecurity = {
    ...(infoPlist.NSAppTransportSecurity ?? {}),
    NSAllowsLocalNetworking: true,
  };
  return infoPlist;
}

/**
 * Pure iOS entitlements transformer: adds `group.com.hjsmith.alba` App Group.
 */
function applyIosShareEntitlements(entitlements, options = {}) {
  const appGroup = options.appGroupIdentifier || DEFAULT_APP_GROUP;
  const groups = new Set(entitlements['com.apple.security.application-groups'] ?? []);
  groups.add(appGroup);
  entitlements['com.apple.security.application-groups'] = [...groups];
  return entitlements;
}

function buildAndroidShareBridgeKotlin(packageName) {
  return `package ${packageName}.share

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.OpenableColumns
import com.facebook.react.bridge.Arguments
import com.facebook.react.bridge.WritableArray
import com.facebook.react.bridge.WritableMap
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.CopyOnWriteArrayList

data class SharedImageRecord(
  val uri: String,
  val filename: String,
  val mimeType: String,
  val sourceApp: String?
)

object AlbaShareBridge {
  private val pendingQueue = CopyOnWriteArrayList<SharedImageRecord>()
  @Volatile var onEmit: ((List<SharedImageRecord>) -> Unit)? = null

  fun handleIntent(context: Context, intent: Intent?) {
    if (intent == null) return
    val action = intent.action ?: return
    val type = intent.type ?: ""
    if (!type.startsWith("image/") && type != "*/*") return

    val uris = mutableListOf<Uri>()
    when (action) {
      Intent.ACTION_SEND -> {
        val single = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
          intent.getParcelableExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
          @Suppress("DEPRECATION")
          intent.getParcelableExtra(Intent.EXTRA_STREAM)
        }
        if (single != null) uris.add(single)
      }
      Intent.ACTION_SEND_MULTIPLE -> {
        val multiple = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
          intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM, Uri::class.java)
        } else {
          @Suppress("DEPRECATION")
          intent.getParcelableArrayListExtra(Intent.EXTRA_STREAM)
        }
        if (multiple != null) uris.addAll(multiple)
      }
      else -> return
    }

    if (uris.isEmpty()) return
    val sourceApp = intent.getStringExtra("android.intent.extra.REFERRER_NAME")
      ?: intent.getStringExtra("com.android.browser.application_id")
    val staged = uris.mapIndexedNotNull { idx, uri -> copyContentUriToSharedDir(context, uri, idx, sourceApp) }
    if (staged.isEmpty()) return

    val listener = onEmit
    if (listener != null) {
      listener.invoke(staged)
    } else {
      pendingQueue.addAll(staged)
    }
  }

  fun drainPending(): List<SharedImageRecord> {
    val snapshot = pendingQueue.toList()
    pendingQueue.clear()
    return snapshot
  }

  fun toWritableArray(items: List<SharedImageRecord>): WritableArray {
    val array = Arguments.createArray()
    for (item in items) {
      val map: WritableMap = Arguments.createMap()
      map.putString("uri", item.uri)
      map.putString("filename", item.filename)
      map.putString("mimeType", item.mimeType)
      if (item.sourceApp != null) map.putString("sourceApp", item.sourceApp)
      array.pushMap(map)
    }
    return array
  }

  private fun copyContentUriToSharedDir(
    context: Context,
    contentUri: Uri,
    index: Int,
    sourceApp: String?
  ): SharedImageRecord? {
    return try {
      val resolver = context.contentResolver
      val mime = resolver.getType(contentUri) ?: "image/jpeg"
      val ext = when {
        mime.contains("png") -> "png"
        mime.contains("webp") -> "webp"
        mime.contains("heic") || mime.contains("heif") -> "heic"
        else -> "jpg"
      }
      var displayName = "alba_share_\${System.currentTimeMillis()}_\${index + 1}.\$ext"
      resolver.query(contentUri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
        if (cursor.moveToFirst()) {
          val col = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
          if (col >= 0) {
            val raw = cursor.getString(col)
            if (!raw.isNullOrBlank()) displayName = raw
          }
        }
      }
      val dir = File(context.filesDir, "alba-shared").apply { mkdirs() }
      val safeName = displayName.replace(Regex("[^a-zA-Z0-9._-]"), "_")
      val destFile = File(dir, "\${System.currentTimeMillis()}_\${index}_\$safeName")
      resolver.openInputStream(contentUri)?.use { input ->
        FileOutputStream(destFile).use { output -> input.copyTo(output) }
      } ?: return null

      SharedImageRecord(
        uri = Uri.fromFile(destFile).toString(),
        filename = displayName,
        mimeType = mime,
        sourceApp = sourceApp
      )
    } catch (_: Exception) {
      null
    }
  }
}
`;
}

function buildAndroidShareModuleKotlin(packageName) {
  return `package ${packageName}.share

import com.facebook.react.bridge.Promise
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.bridge.ReactContextBaseJavaModule
import com.facebook.react.bridge.ReactMethod
import com.facebook.react.modules.core.DeviceEventManagerModule

class AlbaShareReceiverModule(private val reactContext: ReactApplicationContext) :
  ReactContextBaseJavaModule(reactContext) {

  override fun getName(): String = "AlbaShareReceiver"

  override fun initialize() {
    super.initialize()
    AlbaShareBridge.onEmit = { items ->
      if (reactContext.hasActiveReactInstance()) {
        reactContext
          .getJSModule(DeviceEventManagerModule.RCTDeviceEventEmitter::class.java)
          .emit("onAlbaSharedImages", AlbaShareBridge.toWritableArray(items))
      }
    }
  }

  override fun invalidate() {
    AlbaShareBridge.onEmit = null
    super.invalidate()
  }

  @ReactMethod
  fun consumePendingSharedImages(promise: Promise) {
    val items = AlbaShareBridge.drainPending()
    promise.resolve(AlbaShareBridge.toWritableArray(items))
  }

  @ReactMethod
  fun addListener(@Suppress("UNUSED_PARAMETER") eventName: String) {}

  @ReactMethod
  fun removeListeners(@Suppress("UNUSED_PARAMETER") count: Int) {}
}
`;
}

function buildAndroidSharePackageKotlin(packageName) {
  return `package ${packageName}.share

import com.facebook.react.ReactPackage
import com.facebook.react.bridge.NativeModule
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.uimanager.ViewManager

class AlbaShareReceiverPackage : ReactPackage {
  override fun createNativeModules(reactContext: ReactApplicationContext): List<NativeModule> =
    listOf(AlbaShareReceiverModule(reactContext))

  override fun createViewManagers(reactContext: ReactApplicationContext): List<ViewManager<*, *>> =
    emptyList()
}
`;
}

function buildIosAppGroupReaderSwift(appGroup) {
  return `import Foundation
import React

@objc(AlbaShareReceiver)
final class AlbaShareReceiver: RCTEventEmitter {
  private let appGroupId = "${appGroup}"

  override static func requiresMainQueueSetup() -> Bool { false }

  override func supportedEvents() -> [String]! {
    ["onAlbaSharedImages"]
  }

  @objc(readAppGroupBatch:resolver:rejecter:)
  func readAppGroupBatch(
    _ batchId: String,
    resolver resolve: RCTPromiseResolveBlock,
    rejecter reject: RCTPromiseRejectBlock
  ) {
    guard let container = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: appGroupId) else {
      resolve([])
      return
    }
    let manifestURL = container
      .appendingPathComponent("AlbaShareBatches", isDirectory: true)
      .appendingPathComponent(batchId, isDirectory: true)
      .appendingPathComponent("batch.json")

    guard let data = try? Data(contentsOf: manifestURL),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let images = obj["images"] as? [[String: Any]] else {
      resolve([])
      return
    }
    resolve(images)
  }

  @objc(consumePendingSharedImages:rejecter:)
  func consumePendingSharedImages(
    _ resolve: RCTPromiseResolveBlock,
    rejecter reject: RCTPromiseRejectBlock
  ) {
    guard let container = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: appGroupId) else {
      resolve([])
      return
    }
    let pendingFile = container.appendingPathComponent("pending_batch.json")
    guard let data = try? Data(contentsOf: pendingFile),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let images = obj["images"] as? [[String: Any]] else {
      resolve([])
      return
    }
    try? FileManager.default.removeItem(at: pendingFile)
    resolve(images)
  }
}
`;
}

function buildIosAppGroupReaderObjC() {
  return `#import <React/RCTBridgeModule.h>
#import <React/RCTEventEmitter.h>

@interface RCT_EXTERN_MODULE(AlbaShareReceiver, RCTEventEmitter)

RCT_EXTERN_METHOD(readAppGroupBatch:(NSString *)batchId
                  resolver:(RCTPromiseResolveBlock)resolve
                  rejecter:(RCTPromiseRejectBlock)reject)

RCT_EXTERN_METHOD(consumePendingSharedImages:(RCTPromiseResolveBlock)resolve
                  rejecter:(RCTPromiseRejectBlock)reject)

@end
`;
}

function withAlbaShareReceiver(config, options = {}) {
  const appGroupIdentifier = options.appGroupIdentifier || DEFAULT_APP_GROUP;
  const shareUrlScheme = options.shareUrlScheme || DEFAULT_SCHEME;

  config = withAndroidManifest(config, (mod) => {
    mod.modResults = applyAndroidShareIntentFilters(mod.modResults);
    return mod;
  });

  config = withInfoPlist(config, (mod) => {
    mod.modResults = applyIosShareInfoPlist(mod.modResults, { appGroupIdentifier, shareUrlScheme });
    return mod;
  });

  config = withEntitlementsPlist(config, (mod) => {
    mod.modResults = applyIosShareEntitlements(mod.modResults, { appGroupIdentifier });
    return mod;
  });

  // Generate Android Kotlin Share Bridge + Module + Package
  config = withDangerousMod(config, [
    'android',
    async (mod) => {
      const pkg = config.android?.package || 'com.hjsmith.alba';
      const pkgPath = pkg.replace(/\./g, path.sep);
      const shareDir = path.join(mod.modRequest.platformProjectRoot, 'app', 'src', 'main', 'java', pkgPath, 'share');
      fs.mkdirSync(shareDir, { recursive: true });
      fs.writeFileSync(path.join(shareDir, 'AlbaShareBridge.kt'), buildAndroidShareBridgeKotlin(pkg), 'utf8');
      fs.writeFileSync(path.join(shareDir, 'AlbaShareReceiverModule.kt'), buildAndroidShareModuleKotlin(pkg), 'utf8');
      fs.writeFileSync(path.join(shareDir, 'AlbaShareReceiverPackage.kt'), buildAndroidSharePackageKotlin(pkg), 'utf8');
      return mod;
    },
  ]);

  // Wire MainActivity.kt to forward SEND / SEND_MULTIPLE intents to AlbaShareBridge
  config = withMainActivity(config, (mod) => {
    const pkg = config.android?.package || 'com.hjsmith.alba';
    let contents = mod.modResults.contents;
    const importLine = `import ${pkg}.share.AlbaShareBridge`;
    if (!contents.includes(importLine)) {
      contents = contents.replace(/(package [^\n]+\n)/, `$1${importLine}\nimport android.content.Intent\n`);
    }
    if (!contents.includes('AlbaShareBridge.handleIntent(this, intent)')) {
      contents = contents.replace(
        /super\.onCreate\([^\n]*\)/,
        (match) => `${match}\n    AlbaShareBridge.handleIntent(this, intent)`,
      );
      if (!contents.includes('override fun onNewIntent(')) {
        contents = contents.replace(
          /\n\}\s*$/,
          `\n  override fun onNewIntent(intent: Intent) {\n    super.onNewIntent(intent)\n    setIntent(intent)\n    AlbaShareBridge.handleIntent(this, intent)\n  }\n}\n`,
        );
      }
    }
    mod.modResults.contents = contents;
    return mod;
  });

  // Register AlbaShareReceiverPackage in MainApplication.kt
  config = withMainApplication(config, (mod) => {
    const pkg = config.android?.package || 'com.hjsmith.alba';
    let contents = mod.modResults.contents;
    const importLine = `import ${pkg}.share.AlbaShareReceiverPackage`;
    if (!contents.includes(importLine)) {
      contents = contents.replace(/(package [^\n]+\n)/, `$1${importLine}\n`);
    }
    if (!contents.includes('AlbaShareReceiverPackage()')) {
      contents = contents.replace(
        /PackageList\(this\)\.packages\.apply\s*\{/,
        (match) => `${match}\n              add(AlbaShareReceiverPackage())`,
      );
    }
    mod.modResults.contents = contents;
    return mod;
  });

  // Stage iOS Share Extension & App Group native reader files during prebuild
  config = withDangerousMod(config, [
    'ios',
    async (mod) => {
      const iosRoot = mod.modRequest.platformProjectRoot;
      const projectRoot = mod.modRequest.projectRoot;
      const extSrcDir = path.join(projectRoot, 'ios-share-extension');
      const extDstDir = path.join(iosRoot, 'AlbaShareExtension');
      fs.mkdirSync(extDstDir, { recursive: true });
      if (fs.existsSync(extSrcDir)) {
        for (const name of fs.readdirSync(extSrcDir)) {
          fs.copyFileSync(path.join(extSrcDir, name), path.join(extDstDir, name));
        }
      }

      const appBridgeDir = path.join(iosRoot, 'AlbaShareBridge');
      fs.mkdirSync(appBridgeDir, { recursive: true });
      fs.writeFileSync(
        path.join(appBridgeDir, 'AlbaShareReceiver.swift'),
        buildIosAppGroupReaderSwift(appGroupIdentifier),
        'utf8',
      );
      fs.writeFileSync(
        path.join(appBridgeDir, 'AlbaShareReceiver.m'),
        buildIosAppGroupReaderObjC(),
        'utf8',
      );
      return mod;
    },
  ]);

  return config;
}

module.exports = withAlbaShareReceiver;
module.exports.applyAndroidShareIntentFilters = applyAndroidShareIntentFilters;
module.exports.applyIosShareInfoPlist = applyIosShareInfoPlist;
module.exports.applyIosShareEntitlements = applyIosShareEntitlements;
