import test from 'node:test';
import assert from 'node:assert/strict';
import { createTurnLiltTranscription, generateTurnLiltSpeech, turnLiltCapabilities } from '../adapters/airi/turnlilt-provider.mjs';

class FakeSocket {
  constructor() { this.listeners = new Map(); this.readyState = 1; this.sent = []; }
  addEventListener(name, fn) { const list = this.listeners.get(name) ?? []; list.push(fn); this.listeners.set(name, list); }
  send(value) { this.sent.push(value); }
  close() { this.readyState = 3; }
  async emit(name, data) { for (const fn of this.listeners.get(name) ?? []) await fn({ data }); }
}

const waitTick = () => new Promise(resolve => setTimeout(resolve, 0));

test('maps AIRI snapshots and finishes an externally bounded input', async () => {
  let socket;
  const result = createTurnLiltTranscription({
    token: 'local-test-token',
    inputAudioStream: new ReadableStream({ start(controller) { controller.enqueue(new Uint8Array(4)); controller.close(); } }),
    webSocketFactory: () => (socket = new FakeSocket()),
  });
  const reader = result.fullStream.getReader();
  await socket.emit('open');
  await socket.emit('message', JSON.stringify({ event: 'ready' }));
  await socket.emit('message', JSON.stringify({ event: 'authorized', turn: 1 }));
  await socket.emit('message', JSON.stringify({ event: 'listen' }));
  await waitTick();
  assert.deepEqual(JSON.parse(socket.sent[0]), { op: 'auth', token: 'local-test-token' });
  assert.equal(JSON.parse(socket.sent[1]).op, 'start');
  assert.equal(socket.sent[2] instanceof ArrayBuffer, true);
  assert.equal(JSON.parse(socket.sent[3]).op, 'finish');
  await socket.emit('message', JSON.stringify({ event: 'live', turn: 1, text: '往左' }));
  await socket.emit('message', JSON.stringify({ event: 'draft', turn: 1, text: '往右' }));
  const first = await reader.read();
  const second = await reader.read();
  assert.deepEqual(first.value, { type: 'transcript.text.snapshot', text: '往左', isFinal: false, locale: 'und', startMilliseconds: 0, durationMilliseconds: 0, turn: 1 });
  assert.equal(second.value.text, '往右');
  assert.equal(second.value.isFinal, true);
  await socket.emit('message', JSON.stringify({ event: 'stopped' }));
  assert.equal(await result.text, '往右');
  assert.equal(turnLiltCapabilities.transcription.streamInput, true);
});

test('aborting stops the socket and rejects the stream', async () => {
  let socket;
  const controller = new AbortController();
  const result = createTurnLiltTranscription({
    token: 'local-test-token', signal: controller.signal,
    inputAudioStream: new ReadableStream({ start() {} }),
    webSocketFactory: () => (socket = new FakeSocket()),
  });
  const reader = result.fullStream.getReader();
  controller.abort(new Error('cancelled'));
  await assert.rejects(reader.read(), /cancelled/);
  await assert.rejects(result.text, /cancelled/);
  assert.equal(socket.readyState, 3);
});


test('speech helper uses AIRI OpenAI-compatible WAV fields', async () => {
  let request
  const audio = new Uint8Array([82, 73, 70, 70]).buffer
  const output = await generateTurnLiltSpeech({
    token: 'local-test-token', input: '你好',
    fetchImpl: async (url, options) => {
      request = { url: String(url), options }
      return { ok: true, arrayBuffer: async () => audio }
    },
  })
  assert.deepEqual([...new Uint8Array(output)], [82, 73, 70, 70])
  assert.equal(request.url, 'http://127.0.0.1:17866/v1/audio/speech')
  assert.equal(request.options.headers.Authorization, 'Bearer local-test-token')
  assert.deepEqual(JSON.parse(request.options.body), {
    model: 'turnlilt-tts', input: '你好', voice: 'alloy', speed: 1, response_format: 'wav',
  })
  assert.equal(turnLiltCapabilities.speech.streamOutput, false)
})

test('speech helper can request AIRI-compatible PCM output', async () => {
  let request
  await generateTurnLiltSpeech({
    token: 'local-test-token', input: '你好', responseFormat: 'pcm',
    fetchImpl: async (_url, options) => {
      request = JSON.parse(options.body)
      return { ok: true, arrayBuffer: async () => new ArrayBuffer(0) }
    },
  })
  assert.equal(request.response_format, 'pcm')
})

test('keeps noisy self-correction as replacement snapshots and exposes interruption', async () => {
  let socket
  const interruptions = []
  const result = createTurnLiltTranscription({
    token: 'local-test-token',
    onInterruption: value => interruptions.push(value),
    inputAudioStream: new ReadableStream({ start(controller) { controller.close(); } }),
    webSocketFactory: () => (socket = new FakeSocket()),
  })
  const reader = result.fullStream.getReader()
  await socket.emit('open')
  await socket.emit('message', JSON.stringify({ event: 'ready' }))
  await socket.emit('message', JSON.stringify({ event: 'listen' }))
  await socket.emit('message', JSON.stringify({ event: 'authorized', turn: 2 }))
  await socket.emit('message', JSON.stringify({ event: 'live', turn: 2, text: '打开窗' }))
  await socket.emit('message', JSON.stringify({ event: 'live', turn: 2, text: '打开窗户' }))
  await socket.emit('message', JSON.stringify({ event: 'interrupt', turn: 2, cause: 'barge-in' }))
  await socket.emit('message', JSON.stringify({ event: 'draft', turn: 2, text: '打开窗帘' }))
  const values = [await reader.read(), await reader.read(), await reader.read()]
  assert.deepEqual(values.map(item => item.value.text), ['打开窗', '打开窗户', '打开窗帘'])
  assert.deepEqual(values.map(item => item.value.isFinal), [false, false, true])
  assert.deepEqual(interruptions, [{ turn: 2, cause: 'barge-in' }])
  await socket.emit('message', JSON.stringify({ event: 'stopped' }))
  await result.text
})
