"use strict";
// The caller owns all audio buffers. No channel is opened before a user action.
window.TurnLiltCapture = Object.freeze({
  async start(signal, onSamples, onEnded) {
    if (!signal || signal.aborted || document.hidden ||
        !navigator.mediaDevices?.getUserMedia || !window.AudioContext)
      throw new Error("无法开始采音");
    const ctx = new AudioContext({sampleRate: 16000, latencyHint: "interactive"});
    let source, stream, processor, stopped = false;
    function stop() {
      if (stopped) return;
      stopped = true;
      signal.removeEventListener("abort", stop);
      if (stream) for (const track of stream.getTracks()) {
        track.removeEventListener("ended", unexpected);
        track.stop();
      }
      if (processor) {
        if (processor.port) {
          processor.port.onmessage = null;
          processor.port.close();
        } else processor.onaudioprocess = null;
        processor.disconnect();
      }
      if (source) source.disconnect();
      if (ctx.state !== "closed") ctx.close().catch(()=>{});
    }
    function unexpected() {
      if (stopped) return;
      stop();
      onEnded();
    }
    function deliver(samples) {
      if (signal.aborted || stopped) return;
      if (document.hidden) return unexpected();
      onSamples(samples);
    }
    signal.addEventListener("abort", stop, {once:true});
    try {
      // Let Web Audio resample from the physical input rate using its native filter.
      if (ctx.sampleRate !== 16000) throw new Error("采样率不支持");
      await ctx.resume();
      if (stopped || document.hidden) throw new Error("已取消");
      if (ctx.audioWorklet) {
        await ctx.audioWorklet.addModule("/pcm-tap.js");
        if (stopped || document.hidden) throw new Error("已取消");
        processor = new AudioWorkletNode(ctx, "turnlilt-16k", {
          numberOfInputs:1, numberOfOutputs:1, outputChannelCount:[1],
          channelCount:1, channelCountMode:"explicit"
        });
        processor.port.onmessage = e => deliver(e.data);
        processor.onprocessorerror = unexpected;
      } else {
        processor = ctx.createScriptProcessor(1024,1,1);
        processor.onaudioprocess = e => {
          e.outputBuffer.getChannelData(0).fill(0);
          deliver(e.inputBuffer.getChannelData(0).slice());
        };
      }
      if (stopped || document.hidden) throw new Error("已取消");
      const incoming = await navigator.mediaDevices.getUserMedia({
        audio:{channelCount:1,echoCancellation:true,noiseSuppression:true},video:false
      });
      if (stopped || signal.aborted || document.hidden) {
        incoming.getTracks().forEach(t=>t.stop());
        throw new Error("已取消");
      }
      stream = incoming;
      if (!stream.getAudioTracks().some(t => t.readyState === "live")) throw new Error("设备已断开");
      for (const t of stream.getTracks()) t.addEventListener("ended", unexpected, {once:true});
      source = ctx.createMediaStreamSource(stream);
      source.connect(processor);
      processor.connect(ctx.destination);
      return {stop};
    } catch (e) {
      stop();
      throw e;
    }
  }
});
