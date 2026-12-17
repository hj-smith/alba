import React from 'react';
import { StyleSheet, View } from 'react-native';
import type { AlbaPalette } from '../theme';

type Props = {
  swatches: string[];
  palette: AlbaPalette;
  size?: number;
};

export default function SwatchRow({ swatches, palette: p, size = 12 }: Props) {
  const list = swatches.slice(0, 5);
  if (list.length === 0) return null;
  return (
    <View style={styles.row} accessibilityLabel={`画面主色调`}>
      {list.map((hex, index) => (
        <View
          key={`${hex}_${index}`}
          style={[
            styles.dot,
            {
              width: size,
              height: size,
              borderRadius: size / 2,
              backgroundColor: hex,
              borderColor: p.borderStrong,
            },
          ]}
        />
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  row: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 5,
  },
  dot: {
    borderWidth: StyleSheet.hairlineWidth,
  },
});
