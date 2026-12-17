// Generates crisp minimal ISO 3664 darkroom + dawn gold PNG icons for Alba Mobile.
import fs from 'node:fs';
import path from 'node:path';
import zlib from 'node:zlib';

const assetsDir = path.resolve(import.meta.dirname, '..', 'assets');
fs.mkdirSync(assetsDir, { recursive: true });

function crc32(buf) {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c ^= buf[i];
    for (let k = 0; k < 8; k++) c = (c >>> 1) ^ (0xedb88320 & -(c & 1));
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type, data) {
  const len = Buffer.alloc(4);
  len.writeUInt32BE(data.length, 0);
  const typeBuf = Buffer.from(type, 'ascii');
  const crcBuf = Buffer.alloc(4);
  crcBuf.writeUInt32BE(crc32(Buffer.concat([typeBuf, data])), 0);
  return Buffer.concat([len, typeBuf, data, crcBuf]);
}

function encodePng(width, height, rgba) {
  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // RGBA
  const raw = Buffer.alloc((width * 4 + 1) * height);
  for (let y = 0; y < height; y++) {
    raw[y * (width * 4 + 1)] = 0;
    rgba.copy(raw, y * (width * 4 + 1) + 1, y * width * 4, (y + 1) * width * 4);
  }
  const idat = zlib.deflateSync(raw, { level: 9 });
  return Buffer.concat([sig, pngChunk('IHDR', ihdr), pngChunk('IDAT', idat), pngChunk('IEND', Buffer.alloc(0))]);
}

function renderAlbaEmblem(size, transparentBg = false) {
  const buf = Buffer.alloc(size * size * 4);
  const cx = size / 2;
  const cy = size / 2;
  const outerR = size * 0.34;
  const innerR = size * 0.255;
  const horizonY = size * 0.56;
  const lineHalf = size * 0.018;

  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      const idx = (y * size + x) * 4;
      const dx = x - cx;
      const dy = y - cy;
      const dist = Math.hypot(dx, dy);

      // Base darkroom neutral gray (#18181A)
      let r = 0x18;
      let g = 0x18;
      let b = 0x1a;
      let a = transparentBg ? 0 : 255;

      // Subtle inner aperture surface (#222225)
      if (dist <= outerR * 1.18 && !transparentBg) {
        r = 0x22;
        g = 0x22;
        b = 0x25;
      }

      // Dawn gold (#E2B478) aperture arc above horizon + clean horizon bar
      const onArc = dist >= innerR && dist <= outerR && y <= horizonY;
      const onHorizon = Math.abs(y - horizonY) <= lineHalf && Math.abs(dx) <= outerR * 1.08;
      if (onArc || onHorizon) {
        r = 0xe2;
        g = 0xb4;
        b = 0x78;
        a = 255;
      }

      buf[idx] = r;
      buf[idx + 1] = g;
      buf[idx + 2] = b;
      buf[idx + 3] = a;
    }
  }
  return encodePng(size, size, buf);
}

fs.writeFileSync(path.join(assetsDir, 'icon.png'), renderAlbaEmblem(256, false));
fs.writeFileSync(path.join(assetsDir, 'adaptive-icon.png'), renderAlbaEmblem(256, true));
fs.writeFileSync(path.join(assetsDir, 'splash-icon.png'), renderAlbaEmblem(256, false));
fs.writeFileSync(path.join(assetsDir, 'favicon.png'), renderAlbaEmblem(64, false));
console.log('Generated Alba Mobile assets in', assetsDir);
