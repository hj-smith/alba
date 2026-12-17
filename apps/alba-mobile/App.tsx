import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ActivityIndicator,
  Keyboard,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { StatusBar } from 'expo-status-bar';
import { SafeAreaProvider, SafeAreaView } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { DesktopConnectionContext, useDesktopConnection } from './src/engine/connectionState';
import { subscribeIncomingShares } from './src/engine/shareBridge';
import CaptureScreen from './src/screens/CaptureScreen';
import InspirationsScreen from './src/screens/InspirationsScreen';
import SettingsScreen from './src/screens/SettingsScreen';
import StudioScreen from './src/screens/StudioScreen';
import TasteDuelScreen from './src/screens/TasteDuelScreen';
import { getDb } from './src/storage/db';
import {
  flushOutboxToDesktop,
  listOutboxEntries,
} from './src/storage/outbox';
import { getRemoteDeviceToken } from './src/storage/secrets';
import { DEFAULT_SETTINGS, loadSettings, saveSettings } from './src/storage/settings';
import { useAlbaPalette } from './src/theme';
import type { AppSettings, OutboxEntry, SharedIncomingImage, TabKey } from './src/types';

const TABS: ReadonlyArray<{
  key: TabKey;
  label: string;
  icon: keyof typeof Ionicons.glyphMap;
  activeIcon: keyof typeof Ionicons.glyphMap;
}> = [
  { key: 'capture', label: '收图', icon: 'add-circle-outline', activeIcon: 'add-circle' },
  { key: 'inspirations', label: '灵感库', icon: 'grid-outline', activeIcon: 'grid' },
  { key: 'taste', label: '挑风格', icon: 'contrast-outline', activeIcon: 'contrast' },
  { key: 'studio', label: '审片', icon: 'images-outline', activeIcon: 'images' },
  { key: 'settings', label: '连接', icon: 'link-outline', activeIcon: 'link' },
];

export default function App() {
  const [ready, setReady] = useState(false);
  const [settings, setSettings] = useState<AppSettings>(DEFAULT_SETTINGS);
  const [activeTab, setActiveTab] = useState<TabKey>('capture');
  const [incomingImages, setIncomingImages] = useState<SharedIncomingImage[]>([]);
  const [outboxEntries, setOutboxEntries] = useState<OutboxEntry[]>([]);
  const [refreshTick, setRefreshTick] = useState(0);
  const [keyboardVisible, setKeyboardVisible] = useState(false);

  const p = useAlbaPalette(settings.themeMode);

  const refreshOutbox = useCallback(async () => {
    const entries = await listOutboxEntries();
    setOutboxEntries(entries);
    setRefreshTick((n) => n + 1);
  }, []);

  const handleReconnect = useCallback(() => {
    setRefreshTick((n) => n + 1);
    if (!settings.serverUrl.trim()) return;
    void (async () => {
      const token = await getRemoteDeviceToken();
      await flushOutboxToDesktop({
        serverUrl: settings.serverUrl,
        deviceToken: token || undefined,
      }).catch(() => {});
      await refreshOutbox();
    })();
  }, [refreshOutbox, settings.serverUrl]);

  const connection = useDesktopConnection(ready ? settings : null, handleReconnect);
  const connectionValue = useMemo(
    () => ({
      state: connection.state,
      reason: connection.reason,
      serverName: connection.serverName,
      retry: connection.retry,
    }),
    [connection.reason, connection.retry, connection.serverName, connection.state],
  );

  useEffect(() => {
    void Promise.all([getDb(), loadSettings()]).then(async ([, loaded]) => {
      setSettings(loaded);
      setOutboxEntries(await listOutboxEntries());
      setReady(true);
    });
  }, []);

  useEffect(() => {
    const unsubscribe = subscribeIncomingShares((images) => {
      setIncomingImages((prev) => [...prev, ...images]);
      setActiveTab('capture');
    });
    return unsubscribe;
  }, []);

  useEffect(() => {
    const show = Keyboard.addListener(
      Platform.OS === 'ios' ? 'keyboardWillShow' : 'keyboardDidShow',
      () => setKeyboardVisible(true),
    );
    const hide = Keyboard.addListener(
      Platform.OS === 'ios' ? 'keyboardWillHide' : 'keyboardDidHide',
      () => setKeyboardVisible(false),
    );
    return () => {
      show.remove();
      hide.remove();
    };
  }, []);

  // Silent auto-flush whenever connection turns green while pending items exist
  const pendingOutboxCount = useMemo(
    () => outboxEntries.filter((e) => e.status === 'pending' || e.status === 'failed' || e.status === 'uploading').length,
    [outboxEntries],
  );

  useEffect(() => {
    if (connection.state !== 'connected' || pendingOutboxCount === 0 || !settings.serverUrl.trim()) return;
    handleReconnect();
  }, [connection.state, handleReconnect, pendingOutboxCount, settings.serverUrl]);

  const handleUpdateSettings = useCallback(async (next: AppSettings) => {
    await saveSettings(next);
    setSettings(next);
    setRefreshTick((n) => n + 1);
  }, []);

  if (!ready) {
    return (
      <SafeAreaProvider>
        <StatusBar style={p.mode === 'night' ? 'light' : 'dark'} />
        <View style={[styles.loading, { backgroundColor: p.canvas }]}>
          <ActivityIndicator size="large" color={p.accent} />
        </View>
      </SafeAreaProvider>
    );
  }

  return (
    <SafeAreaProvider>
      <DesktopConnectionContext.Provider value={connectionValue}>
        <StatusBar style={p.mode === 'night' ? 'light' : 'dark'} />
        <SafeAreaView style={[styles.shell, { backgroundColor: p.canvas }]} edges={['top']}>
          <View style={styles.stage}>
            {activeTab === 'capture' && (
              <CaptureScreen
                palette={p}
                settings={settings}
                incomingImages={incomingImages}
                pendingOutboxCount={pendingOutboxCount}
                outboxEntries={outboxEntries}
                onConsumeIncoming={() => setIncomingImages([])}
                onAddIncoming={(items) => setIncomingImages((prev) => [...prev, ...items])}
                onOutboxChanged={() => void refreshOutbox()}
                onOpenSettings={() => setActiveTab('settings')}
              />
            )}
            {activeTab === 'inspirations' && (
              <InspirationsScreen
                palette={p}
                settings={settings}
                refreshTick={refreshTick}
                onChanged={() => void refreshOutbox()}
              />
            )}
            {activeTab === 'taste' && (
              <TasteDuelScreen palette={p} settings={settings} refreshTick={refreshTick} />
            )}
            {activeTab === 'studio' && (
              <StudioScreen
                palette={p}
                settings={settings}
                pendingOutboxCount={pendingOutboxCount}
                refreshTick={refreshTick}
                onOpenSettings={() => setActiveTab('settings')}
              />
            )}
            {activeTab === 'settings' && (
              <SettingsScreen
                palette={p}
                settings={settings}
                pendingOutboxCount={pendingOutboxCount}
                totalOutboxCount={outboxEntries.length}
                onUpdateSettings={handleUpdateSettings}
                onOutboxChanged={() => void refreshOutbox()}
              />
            )}
          </View>

          {!keyboardVisible && (
            <SafeAreaView
              style={[styles.tabBarWrap, { backgroundColor: p.panel, borderTopColor: p.border }]}
              edges={['bottom']}
            >
              <View style={styles.tabBar}>
                {TABS.map((tab) => {
                  const active = activeTab === tab.key;
                  const showBadge = tab.key === 'capture' && pendingOutboxCount > 0;
                  return (
                    <Pressable
                      key={tab.key}
                      onPress={() => setActiveTab(tab.key)}
                      style={styles.tabItem}
                      accessibilityRole="tab"
                      accessibilityLabel={tab.label}
                      accessibilityState={{ selected: active }}
                    >
                      <View>
                        <Ionicons
                          name={active ? tab.activeIcon : tab.icon}
                          size={22}
                          color={active ? p.accent : p.muted}
                        />
                        {showBadge && (
                          <View style={[styles.tabBadge, { backgroundColor: p.accent }]}>
                            <Text style={[styles.tabBadgeText, { color: p.accentFg }]}>
                              {pendingOutboxCount > 99 ? '99' : pendingOutboxCount}
                            </Text>
                          </View>
                        )}
                      </View>
                      <Text
                        style={[
                          styles.tabLabel,
                          { color: active ? p.accent : p.muted, fontWeight: active ? '700' : '500' },
                        ]}
                      >
                        {tab.label}
                      </Text>
                    </Pressable>
                  );
                })}
              </View>
            </SafeAreaView>
          )}
        </SafeAreaView>
      </DesktopConnectionContext.Provider>
    </SafeAreaProvider>
  );
}

const styles = StyleSheet.create({
  loading: { flex: 1, alignItems: 'center', justifyContent: 'center' },
  shell: { flex: 1 },
  stage: { flex: 1 },
  tabBarWrap: {
    borderTopWidth: StyleSheet.hairlineWidth,
  },
  tabBar: {
    flexDirection: 'row',
    height: 56,
    alignItems: 'center',
    justifyContent: 'space-around',
  },
  tabItem: {
    flex: 1,
    alignItems: 'center',
    justifyContent: 'center',
    gap: 3,
    paddingVertical: 5,
  },
  tabLabel: { fontSize: 11 },
  tabBadge: {
    position: 'absolute',
    top: -4,
    right: -10,
    minWidth: 16,
    height: 16,
    borderRadius: 999,
    alignItems: 'center',
    justifyContent: 'center',
    paddingHorizontal: 3,
  },
  tabBadgeText: {
    fontSize: 9,
    fontWeight: '700',
    fontVariant: ['tabular-nums'],
  },
});
