import * as SecureStore from 'expo-secure-store';
import type { ByokProvider } from '../types';

const DEVICE_TOKEN_KEY = 'alba_remote_device_token_v1';
const BYOK_KEY_PREFIX = 'alba_byok_api_key_v1_';

export async function getRemoteDeviceToken(): Promise<string> {
  try {
    return (await SecureStore.getItemAsync(DEVICE_TOKEN_KEY)) ?? '';
  } catch {
    return '';
  }
}

export async function setRemoteDeviceToken(token: string): Promise<void> {
  const trimmed = token.trim();
  if (!trimmed) {
    await SecureStore.deleteItemAsync(DEVICE_TOKEN_KEY);
    return;
  }
  await SecureStore.setItemAsync(DEVICE_TOKEN_KEY, trimmed, {
    keychainAccessible: SecureStore.AFTER_FIRST_UNLOCK_THIS_DEVICE_ONLY,
  });
}

export async function getByokApiKey(provider: ByokProvider): Promise<string> {
  try {
    return (await SecureStore.getItemAsync(`${BYOK_KEY_PREFIX}${provider}`)) ?? '';
  } catch {
    return '';
  }
}

export async function setByokApiKey(provider: ByokProvider, apiKey: string): Promise<void> {
  const trimmed = apiKey.trim();
  const slot = `${BYOK_KEY_PREFIX}${provider}`;
  if (!trimmed) {
    await SecureStore.deleteItemAsync(slot);
    return;
  }
  await SecureStore.setItemAsync(slot, trimmed, {
    keychainAccessible: SecureStore.AFTER_FIRST_UNLOCK_THIS_DEVICE_ONLY,
  });
}
