import { useColorScheme } from 'react-native';
import type { ThemeMode } from '../types';

export type AlbaPalette = {
  mode: 'night' | 'day';
  canvas: string;
  panel: string;
  panelGlass: string;
  surface: string;
  surfaceHover: string;
  border: string;
  borderStrong: string;
  text: string;
  muted: string;
  subtle: string;
  accent: string;
  accentFg: string;
  accentSoft: string;
  danger: string;
  info: string;
  ok: string;
};

/**
 * ISO 3664 暗房中性灰配色（与桌面端 `apps/ui/src/index.css` 100% 字节级一致）
 */
export const NIGHT_PALETTE: AlbaPalette = {
  mode: 'night',
  canvas: '#18181a',
  panel: '#222225',
  panelGlass: 'rgba(34, 34, 37, 0.92)',
  surface: '#2a2a2e',
  surfaceHover: '#323237',
  border: 'rgba(255, 255, 255, 0.08)',
  borderStrong: 'rgba(255, 255, 255, 0.16)',
  text: '#ececef',
  muted: '#9898a0',
  subtle: '#66666e',
  accent: '#e2b478',
  accentFg: '#18181a',
  accentSoft: 'rgba(226, 180, 120, 0.15)',
  danger: '#e05a4f',
  info: '#4a8fe7',
  ok: '#58b87a',
};

/**
 * ISO 3664 日间 50% 中性灯箱灰：严禁偏暖纸黄或高饱和彩色背景，保证白天看图零色偏
 */
export const DAY_PALETTE: AlbaPalette = {
  mode: 'day',
  canvas: '#c8c8cc',
  panel: '#dfdfe3',
  panelGlass: 'rgba(226, 226, 230, 0.94)',
  surface: '#e9e9ed',
  surfaceHover: '#dcdce2',
  border: 'rgba(0, 0, 0, 0.1)',
  borderStrong: 'rgba(0, 0, 0, 0.2)',
  text: '#1c1c1e',
  muted: '#57575e',
  subtle: '#787880',
  accent: '#b8762c',
  accentFg: '#ffffff',
  accentSoft: 'rgba(184, 118, 44, 0.15)',
  danger: '#c63f35',
  info: '#2d6ec4',
  ok: '#2e8a52',
};

export function resolvePalette(themeMode: ThemeMode, systemScheme: 'light' | 'dark' | null | undefined): AlbaPalette {
  if (themeMode === 'day') return DAY_PALETTE;
  if (themeMode === 'night') return NIGHT_PALETTE;
  return systemScheme === 'light' ? DAY_PALETTE : NIGHT_PALETTE;
}

export function useAlbaPalette(themeMode: ThemeMode): AlbaPalette {
  const systemScheme = useColorScheme();
  return resolvePalette(themeMode, systemScheme);
}
