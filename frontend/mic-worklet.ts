import { MicFramer } from "./audio.ts";

// These globals exist only in the AudioWorkletGlobalScope.
declare const sampleRate: number;
declare class AudioWorkletProcessor {
  readonly port: MessagePort;
}
declare function registerProcessor(name: string, processor: typeof MicProcessor): void;

class MicProcessor extends AudioWorkletProcessor {
  private readonly framer = new MicFramer(sampleRate);

  process(inputs: Float32Array[][]): boolean {
    this.framer.push(inputs[0] ?? [], (frame) => {
      this.port.postMessage(frame, [frame.buffer]);
    });
    return true;
  }
}

registerProcessor("mic-processor", MicProcessor);
