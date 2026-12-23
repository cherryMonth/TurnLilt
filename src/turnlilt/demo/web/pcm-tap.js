"use strict";

const BATCH_SAMPLES = 512;

class TurnLiltTap extends AudioWorkletProcessor {
  constructor() {
    super();
    this.batch = new Float32Array(BATCH_SAMPLES);
    this.used = 0;
  }

  process(inputs, outputs) {
    // Keep every output silent, including while the input is disconnected.
    for (const output of outputs) for (const channel of output) channel.fill(0);

    const samples = inputs[0]?.[0];
    if (!samples?.length) {
      this.used = 0;
      return true;
    }

    for (let pos = 0; pos < samples.length;) {
      const count = Math.min(BATCH_SAMPLES - this.used, samples.length - pos);
      const part = count === samples.length ? samples : samples.subarray(pos, pos + count);
      this.batch.set(part, this.used);
      pos += count;
      this.used += count;
      if (this.used === BATCH_SAMPLES) {
        this.port.postMessage(this.batch, [this.batch.buffer]);
        this.batch = new Float32Array(BATCH_SAMPLES);
        this.used = 0;
      }
    }
    return true;
  }
}

registerProcessor("turnlilt-16k", TurnLiltTap);
