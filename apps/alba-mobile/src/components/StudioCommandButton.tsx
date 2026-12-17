import React, { useState } from 'react';
import { ActivityIndicator, Pressable, StyleSheet, Text, View } from 'react-native';
import { Ionicons } from '@expo/vector-icons';
import { AlbaHttpError, commandStatusText, submitStudioCommand, type AlbaTarget } from '../engine/syncProtocol';
import type { AlbaPalette } from '../theme';
import type { StudioCommand, StudioCommandRequest } from '../types';


export function studioError(error: unknown): string {
  if (error instanceof AlbaHttpError) {
    if (error.status === 401) return '连接凭证已失效，请到「连接」页重新配对电脑';
    if (error.status === 403) return '当前手机为“仅浏览”权限，如需评分或批量修图，请在电脑端“连接手机”中开启完整权限';
    if (error.status === 409) return '电脑端已有更新的改动，已为你保留最新版本';
  }
  if (error instanceof TypeError) return '无法连接电脑，请检查网络和电脑端 Alba 是否在线';
  return error instanceof Error ? error.message : String(error);
}

type Props = {
  palette: AlbaPalette;
  target: AlbaTarget;
  payload: StudioCommandRequest;
  label: string;
  disabledReason?: string;
  commands?: StudioCommand[];
  onSent?: (receipt: StudioCommand) => void;
};

export default function StudioCommandButton({
  palette: p, target, payload, label, disabledReason, commands, onSent,
}: Props) {
  const [sending, setSending] = useState(false);
  const [error, setError] = useState('');
  const [sent, setSent] = useState<StudioCommand>();
  const receipt = commands?.find((c) => c.id === sent?.id) ?? sent;
  const reason = !target.serverUrl || !target.deviceToken
    ? '请先在「连接」页连接电脑'
    : disabledReason;
  const disabled = sending || Boolean(reason);
  const failed = receipt?.status === 'failed' || receipt?.status === 'partial_failed';

  async function send() {
    setSending(true);
    setSent(undefined);
    setError('');
    try {
      const result = await submitStudioCommand(target, payload);
      setSent(result);
      onSent?.(result);
    } catch (err) {
      setError(`没确认电脑已收到 · ${studioError(err)}。为避免重复修图，重发前请先到「审片」看看任务列表。`);
    } finally {
      setSending(false);
    }
  }

  return (
    <View style={{ gap: 8 }}>
      <Pressable
        accessibilityRole="button"
        accessibilityState={{ disabled, busy: sending }}
        disabled={disabled}
        onPress={send}
        style={({ pressed }) => [
          styles.button,
          { backgroundColor: p.accent, opacity: disabled && !sending ? 0.5 : pressed ? 0.75 : 1 },
        ]}
      >
        {sending ? <ActivityIndicator color={p.accentFg} /> : (
          <Ionicons name="paper-plane-outline" size={17} color={p.accentFg} />
        )}
        <Text style={[styles.label, { color: p.accentFg }]}>{sending ? '正在发送…' : label}</Text>
      </Pressable>
      {error || receipt || reason ? (
        <Text accessibilityLiveRegion="polite" style={[styles.message, {
          color: error || failed ? p.danger : receipt ? p.ok : p.muted,
        }]}>
          {error || (receipt
            ? [`电脑已收到 · ${commandStatusText(receipt)}`, receipt.resultSummary].filter(Boolean).join(' · ')
            : reason)}
        </Text>
      ) : null}
      {receipt && payload.command === 'apply_inspiration' && !failed && (
        <Text style={[styles.message, { color: p.muted }]}>可在「审片」查看进度；这套调色会出现在电脑端的待套用列表里。</Text>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  button: {
    flexDirection: 'row', alignItems: 'center', justifyContent: 'center', gap: 8,
    minHeight: 46, borderRadius: 12, paddingHorizontal: 12, paddingVertical: 10,
  },
  label: { flexShrink: 1, textAlign: 'center', fontSize: 14, fontWeight: '700' },
  message: { fontSize: 12, lineHeight: 18 },
});
