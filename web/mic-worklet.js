// Captures mic audio at the context's native rate, resamples to 16 kHz mono and posts 20 ms Float32 frames.
class MicProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.ratio = sampleRate / 16000;
    this.pos = 0; // fractional read position into `this.buf`
    this.buf = new Float32Array(0);
    this.frame = new Float32Array(320);
    this.fill = 0;
  }

  process(inputs) {
    const input = inputs[0];
    if (!input || !input.length) return true;
    // mix down to mono
    const n = input[0].length;
    const mono = new Float32Array(n);
    for (let c = 0; c < input.length; c++) {
      const ch = input[c];
      for (let i = 0; i < n; i++) mono[i] += ch[i] / input.length;
    }
    const joined = new Float32Array(this.buf.length + n);
    joined.set(this.buf);
    joined.set(mono, this.buf.length);
    // linear-interpolation resampler (a light low-pass comes from averaging across the step)
    let pos = this.pos;
    while (pos + this.ratio < joined.length - 1) {
      const lo = Math.floor(pos);
      const hi = Math.min(joined.length - 1, Math.floor(pos + this.ratio));
      let acc = 0;
      for (let k = lo; k <= hi; k++) acc += joined[k];
      this.frame[this.fill++] = acc / (hi - lo + 1);
      if (this.fill === 320) {
        this.port.postMessage(this.frame.slice(0));
        this.fill = 0;
      }
      pos += this.ratio;
    }
    const keep = Math.floor(pos);
    this.buf = joined.slice(keep);
    this.pos = pos - keep;
    return true;
  }
}

registerProcessor("mic-processor", MicProcessor);
