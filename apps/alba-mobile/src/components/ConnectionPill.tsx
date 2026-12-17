import React from 'react';
import { Pressable, StyleSheet, Text, View } from 'react-native';
import { CONNECTION_LABELS } from '../engine/connectionMachine';
import type { AlbaPalette } from '../theme';
import type { DesktopConnection } from '../types';

type Props = {
  palette: AlbaPalette;
  state: DesktopConnection;
  serverName?: string;
  pendingCount?: number;
  onPress?: () => void;
};

export default function ConnectionPill({ palette: p, state, serverName, pendingCount = 0, onPress }: Props) {
  const dotColor =
    state === 'connected'
      ? p.ok
      : state === 'checking'
        ? p.accent
        : state === 'unpaired'
          ? p.danger
          : p.subtle;

  const label =
    state === 'connected' && serverName
      ? serverName
      : CONNECTION_LABELS[state];

  return (
    <Pressable
      onPress={onPress}
      style={[
        styles.pill,
        {
          backgroundColor: p.panel,
          borderColor: p.border,
        },
      ]}
      accessibilityRole="button"
      accessibilityLabel={`电脑连接状态：${label}`}
    >
      <View style={[styles.dot, { backgroundColor: dotColor }]} />
      <Text style={[styles.label, { color: p.text }]} numberOfLines={1}>
        {label}
      </Text>
      {pendingCount > 0 && (
        <View style={[styles.badge, { backgroundColor: p.accentSoft }]}>
          <Text style={[styles.badgeText, { color: p.accent }]}>待传 {pendingCount}</Text>
        </View>
      )}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  pill: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 6,
    paddingHorizontal: 10,
    paddingVertical: 5,
    borderRadius: 999,
    borderWidth: StyleSheet.hairlineWidth,
    maxWidth: 220,
  },
  dot: {
    width: 7,
    height: 7,
    borderRadius: 999,
  },
  label: {
    fontSize: 12,
    fontWeight: '500',
  },
  badge: {
    paddingHorizontal: 6,
    paddingVertical: 2,
    borderRadius: 999,
  },
  badgeText: {
    fontSize: 10,
    fontWeight: '600',
    fontVariant: ['tabular-nums'],
  },
});
