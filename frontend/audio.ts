// The server accepts 16 kHz signed little-endian PCM and sends 24 kHz replies.
export function encodeFrames(frames: readonly Float32Array[]): ArrayBuffer {
  const data = new DataView(new ArrayBuffer(frames.reduce((n, frame) => n + frame.length, 0) * 2));
  let offset = 0;
  for (const frame of frames) {
    for (const sample of frame) {
      data.setInt16(offset, Math.max(-32768, Math.min(32767, Math.round(sample * 32767))), true);
      offset += 2;
    }
  }
  return data.buffer;
}

export function decodeReply(data: ArrayBuffer) {
  if (data.byteLength < 6 || data.byteLength % 2 !== 0) throw new Error("Invalid audio packet");
  const view = new DataView(data);
  const samples = new Float32Array((data.byteLength - 4) / 2);
  for (let i = 0; i < samples.length; i++) samples[i] = view.getInt16(4 + i * 2, true) / 32768;
  return { turn: view.getUint32(0, true), samples };
}

// Integrate each input sample over its share of a 16 kHz output sample.
// Integer weights avoid drift across worklet blocks at rates such as 44.1 kHz.
export class MicFramer {
  private readonly rate: number;
  private weight = 0;
  private sum = 0;
  private frame = new Float32Array(320);
  private fill = 0;

  constructor(rate: number) {
    if (!Number.isSafeInteger(rate) || rate < 8000) throw new RangeError("Invalid microphone sample rate");
    this.rate = rate;
  }

  push(channels: readonly Float32Array[], post: (frame: Float32Array<ArrayBuffer>) => void): void {
    const length = channels[0]?.length ?? 0;
    for (let i = 0; i < length; i++) {
      let mono = 0;
      for (const channel of channels) mono += channel[i] ?? 0;
      mono /= channels.length;

      let remaining = 16000;
      while (remaining > 0) {
        const portion = Math.min(remaining, this.rate - this.weight);
        this.sum += mono * portion;
        this.weight += portion;
        remaining -= portion;
        if (this.weight === this.rate) {
          this.frame[this.fill++] = this.sum / this.rate;
          this.weight = this.sum = 0;
          if (this.fill === this.frame.length) {
            post(this.frame);
            this.frame = new Float32Array(320);
            this.fill = 0;
          }
        }
      }
    }
  }
}
