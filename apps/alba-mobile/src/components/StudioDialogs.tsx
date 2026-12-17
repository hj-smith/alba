import React, { useState } from 'react';
import {
  ActivityIndicator, Image, Keyboard, Modal, Pressable, ScrollView, StyleSheet,
  Text, TextInput, useWindowDimensions, View,
} from 'react-native';
import { SafeAreaView } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import { buildAuthImageSource, type AlbaTarget } from '../engine/syncProtocol';
import type { AlbaPalette } from '../theme';
import { STUDIO_PERSONAS, sceneBucketLabel, type GalleryFinishItem, type StudioCommand } from '../types';
import StudioCommandButton from './StudioCommandButton';

type DialogProps = {
  palette: AlbaPalette;
  target: AlbaTarget;
  onClose: () => void;
  onSent: (receipt: StudioCommand) => void;
};

const DIVERSITY = [
  { value: 0.2, name: '统一' }, { value: 0.55, name: '均衡' }, { value: 0.85, name: '多变' },
];

function Close({ palette: p, onClose }: Pick<DialogProps, 'palette' | 'onClose'>) {
  return (
    <Pressable accessibilityRole="button" accessibilityLabel="关闭" onPress={onClose} style={styles.iconButton}>
      <Ionicons name="close" size={24} color={p.text} />
    </Pressable>
  );
}

function Choice({ palette: p, selected, label, onPress }: {
  palette: AlbaPalette; selected: boolean; label: string; onPress: () => void;
}) {
  return (
    <Pressable
      accessibilityRole="button"
      accessibilityState={{ selected }}
      onPress={onPress}
      style={[styles.choice, {
        backgroundColor: selected ? p.accentSoft : p.surface,
        borderColor: selected ? p.accent : p.border,
      }]}
    >
      <Text style={[styles.choiceText, { color: selected ? p.accent : p.text }]}>{label}</Text>
    </Pressable>
  );
}

export function BatchDialog({ palette: p, target, onClose, onSent }: DialogProps) {
  const [persona, setPersona] = useState<keyof typeof STUDIO_PERSONAS>('commercial');
  const [diversity, setDiversity] = useState(0.85);
  return (
    <Modal animationType="slide" transparent onRequestClose={onClose}>
      <View style={styles.backdrop}>
        <SafeAreaView edges={['bottom', 'left', 'right']} style={[styles.sheet, { backgroundColor: p.panel }]}>
          <ScrollView contentContainerStyle={styles.body}>
            <View style={styles.row}>
              <Text style={[styles.title, { flex: 1, color: p.text }]}>智能批量精修（按片定制风格）</Text>
              <Close palette={p} onClose={onClose} />
            </View>
            <Text style={[styles.heading, { color: p.muted }]}>修图风格</Text>
            <View style={styles.choices}>
              {(Object.keys(STUDIO_PERSONAS) as (keyof typeof STUDIO_PERSONAS)[]).map((id) => (
                <Choice key={id} palette={p} selected={id === persona}
                  label={STUDIO_PERSONAS[id]} onPress={() => setPersona(id)} />
              ))}
            </View>
            <Text style={[styles.heading, { color: p.muted }]}>每张之间的变化程度 · {Math.round(diversity * 100)}%</Text>
            <View style={styles.row}>
              {DIVERSITY.map(({ value, name }) => (
                <Choice key={value} palette={p} selected={value === diversity}
                  label={name} onPress={() => setDiversity(value)} />
              ))}
            </View>
            <Text style={[styles.hint, { color: p.muted }]}>数值越高，每张照片的风格差异越大。发送后，请在电脑端创意工坊里选好要修的那批照片。</Text>
            <StudioCommandButton palette={p} target={target} payload={{ command: 'hetero_batch', persona, diversity }}
              label="开始批量精修" onSent={onSent} />
          </ScrollView>
        </SafeAreaView>
      </View>
    </Modal>
  );
}

const PROMPTS = ['压暗雪峰高光', '电影感青橙色调', '提亮暗部通透', '黑白银盐'];

type ReviewProps = DialogProps & {
  item: GalleryFinishItem;
  commands: StudioCommand[];
  saving: boolean;
  message: string;
  error: boolean;
  onReview: (rating: number, flag: GalleryFinishItem['flag']) => void;
};

export function ReviewDialog({
  palette: p, target, onClose, onSent, item, commands, saving, message, error, onReview,
}: ReviewProps) {
  const { height } = useWindowDimensions();
  const [prompt, setPrompt] = useState('');
  const [imageState, setImageState] = useState<'loading' | 'loaded' | 'error'>('loading');
  const [attempt, setAttempt] = useState(0);
  const [focus, setFocus] = useState(false);
  const uri = item.previewUrl || item.thumbnailUrl;
  function toggleFocus() {
    Keyboard.dismiss();
    setFocus(!focus);
  }

  const image = (
    <Pressable
      accessibilityRole="button"
      accessibilityLabel={imageState === 'error' ? '重新加载预览' : focus ? '回到审片工具' : '全屏查看成片'}
      onPress={() => {
        if (imageState !== 'error') return toggleFocus();
        setImageState('loading');
        setAttempt((n) => n + 1);
      }}
      style={[styles.photo, focus ? { flex: 1 } : { height: Math.max(210, height * 0.41) }]}
    >
      <Image key={attempt} source={buildAuthImageSource(uri, target.deviceToken)}
        resizeMode="contain" style={StyleSheet.absoluteFill}
        onLoad={() => setImageState('loaded')} onError={() => setImageState('error')} />
      {imageState === 'loading' && <ActivityIndicator color={p.accent} />}
      {imageState === 'error' && (
        <Text style={[styles.hint, { color: p.muted }]}>无法加载预览 · 轻点重试</Text>
      )}
      {imageState === 'loaded' && (
        <View style={[styles.expand, { backgroundColor: p.panelGlass }]}>
          <Ionicons name={focus ? 'contract-outline' : 'expand-outline'} size={17} color={p.text} />
        </View>
      )}
    </Pressable>
  );

  return (
    <Modal animationType="fade" presentationStyle="fullScreen" onRequestClose={focus ? toggleFocus : onClose}>
      <SafeAreaView style={{ flex: 1, backgroundColor: p.canvas }}>
        {focus ? image : (
          <>
            <View style={[styles.row, { paddingHorizontal: 16 }]}>
              <View style={{ flex: 1 }}>
                <Text style={[styles.heading, { color: p.text }]} numberOfLines={1}>{item.filename}</Text>
                <Text style={[styles.hint, { color: p.muted }]} numberOfLines={2}>
                  {sceneBucketLabel(item.sceneBucket)} · {item.recipeLabel}
                </Text>
              </View>
              <Close palette={p} onClose={onClose} />
            </View>
            <ScrollView keyboardShouldPersistTaps="handled" automaticallyAdjustKeyboardInsets>
              {image}
              <View style={styles.body}>
                <View style={styles.row}>
                  {[1, 2, 3, 4, 5].map((star) => (
                    <Pressable key={star} accessibilityRole="button" accessibilityLabel={`${star} 星`}
                      accessibilityState={{ selected: item.rating === star, disabled: saving }}
                      disabled={saving} onPress={() => onReview(star, item.flag)}
                      style={({ pressed }) => [styles.iconButton, { flex: 1, opacity: pressed ? 0.6 : 1 }]}>
                      <Ionicons name={item.rating >= star ? 'star' : 'star-outline'}
                        size={28} color={item.rating >= star ? p.accent : p.muted} />
                    </Pressable>
                  ))}
                </View>
                <View style={styles.row}>
                  {([1, -1] as const).map((flag) => {
                    const active = item.flag === flag;
                    const color = active ? (flag === 1 ? p.ok : p.danger) : p.muted;
                    return (
                      <Pressable key={flag} accessibilityRole="button"
                        accessibilityState={{ selected: active, disabled: saving }}
                        disabled={saving} onPress={() => onReview(item.rating, active ? 0 : flag)}
                        style={[styles.choice, { borderColor: active ? color : p.borderStrong, backgroundColor: p.panel }]}>
                        <Ionicons name={flag === 1 ? 'flag' : 'close-circle-outline'} size={17} color={color} />
                        <Text style={[styles.choiceText, { color }]}>{flag === 1 ? '留用' : '排除'}</Text>
                      </Pressable>
                    );
                  })}
                </View>
                <View style={styles.row}>
                  {saving && <ActivityIndicator color={p.accent} />}
                  <Text accessibilityLiveRegion="polite" style={[styles.hint, {
                    flex: 1, color: error ? p.danger : saving || !message ? p.muted : p.ok,
                  }]}>
                    {message || '点星级或留用/排除就会同步到电脑，再点一次同一个标记可取消。'}
                  </Text>
                </View>

                <View style={[styles.redevelop, { borderColor: p.borderStrong }]}>
                  <Text style={[styles.heading, { color: p.text }]}>发送到电脑高清重算</Text>
                  <View style={styles.choices}>
                    {PROMPTS.map((text) => (
                      <Choice key={text} palette={p} selected={prompt === text} label={text} onPress={() => setPrompt(text)} />
                    ))}
                  </View>
                  <TextInput accessibilityLabel="重算要求" value={prompt} onChangeText={setPrompt} multiline
                    placeholder="写下希望调整的光线、颜色或风格" placeholderTextColor={p.muted}
                    style={[styles.input, { color: p.text, backgroundColor: p.panel, borderColor: p.borderStrong }]} />
                  <StudioCommandButton palette={p} target={target} label="发送重算任务"
                    payload={{ command: 'redevelop', targetId: item.id, prompt: prompt.trim() }}
                    commands={commands} disabledReason={prompt.trim() ? undefined : '选择快捷要求，或输入自己的调整意见'}
                    onSent={(receipt) => { Keyboard.dismiss(); onSent(receipt); }} />
                </View>
              </View>
            </ScrollView>
          </>
        )}
      </SafeAreaView>
    </Modal>
  );
}

const styles = StyleSheet.create({
  backdrop: { flex: 1, backgroundColor: 'rgba(0,0,0,0.58)', justifyContent: 'flex-end' },
  sheet: { borderTopLeftRadius: 22, borderTopRightRadius: 22, maxHeight: '92%' },
  body: { padding: 16, gap: 12, paddingBottom: 24 },
  row: { flexDirection: 'row', alignItems: 'center', gap: 8 },
  title: { fontSize: 19, fontWeight: '700' },
  heading: { fontSize: 15, fontWeight: '600' },
  hint: { fontSize: 12, lineHeight: 18 },
  choices: { flexDirection: 'row', flexWrap: 'wrap', gap: 8 },
  choice: {
    flexDirection: 'row', flexGrow: 1, flexBasis: '42%', gap: 6, flexShrink: 1,
    minHeight: 44, paddingHorizontal: 8, paddingVertical: 8, borderRadius: 12,
    justifyContent: 'center', alignItems: 'center', borderWidth: 1,
  },
  choiceText: { fontSize: 13, fontWeight: '600', textAlign: 'center', flexShrink: 1 },
  iconButton: { minHeight: 44, minWidth: 44, alignItems: 'center', justifyContent: 'center' },
  photo: { width: '100%', alignItems: 'center', justifyContent: 'center' },
  expand: { position: 'absolute', bottom: 10, right: 12, padding: 8, borderRadius: 20 },
  redevelop: { gap: 12, paddingTop: 16, borderTopWidth: StyleSheet.hairlineWidth },
  input: {
    fontSize: 14, lineHeight: 21, paddingHorizontal: 12, paddingVertical: 12,
    borderWidth: StyleSheet.hairlineWidth, borderRadius: 12, textAlignVertical: 'top', minHeight: 72,
  },
});
