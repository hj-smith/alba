import AsyncStorage from '@react-native-async-storage/async-storage';
import type { AppSettings } from '../types';

const SETTINGS_STORAGE_KEY = 'alba.mobile.settings.v1';

export const DEFAULT_SETTINGS: AppSettings = {
  serverUrl: '',
  deviceId: '',
  serverName: '',
  protocolVersion: '0.1',
  themeMode: 'night',
  defaultSceneBucket: 'landscape',
  autoAnalyzeWithLlm: true,
  byokProvider: 'openai',
  byokBaseUrl: '',
  byokModel: '',
};

export async function loadSettings(): Promise<AppSettings> {
  try {
    const raw = await AsyncStorage.getItem(SETTINGS_STORAGE_KEY);
    const loaded = raw ? { ...DEFAULT_SETTINGS, ...(JSON.parse(raw) as Partial<AppSettings>) } : DEFAULT_SETTINGS;
    return loaded;
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export async function saveSettings(settings: AppSettings): Promise<void> {
  await AsyncStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
}
