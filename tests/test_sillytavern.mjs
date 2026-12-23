import test from 'node:test';
import assert from 'node:assert/strict';
import { appendDraft, pcm16, transcribe } from '../adapters/sillytavern/client.js';

test('send one signed little-endian clip and preserve the draft', async () => {
    const token = 'x'.repeat(36);
    const audio = new Float32Array([-2, 0, 1]);
    const send = async (url, options) => {
        assert.equal(url, 'http://127.0.0.1:17865/v1/transcribe');
        assert.equal(options.headers.Authorization, 'Bearer ' + token);
        assert.equal(options.headers['X-TurnLilt-Consent'], '1');
        assert.equal(options.redirect, 'error');
        assert.deepEqual(Array.from(new Uint8Array(options.body)), [1, 128, 0, 0, 255, 127]);
        return { ok: true, json: async () => ({ draft: 'go', review: 'stay' }) };
    };
    assert.equal(await transcribe(audio, token, new AbortController().signal, send), 'go');
    assert.throws(() => pcm16(new Float32Array([NaN])));
    assert.throws(() => pcm16(new Float32Array(26 * 16000 + 1)));
});

test('never auto-send, cross a chat boundary or overwrite typing', () => {
    const calls = [];
    const input = { value: 'typing', dispatchEvent: event => calls.push(event.type) };
    const controller = new AbortController();
    assert.equal(appendDraft(input, 'old', 'one', 'two', controller.signal), false);
    assert.equal(appendDraft(input, 'go', 'one', 'one', controller.signal), true);
    controller.abort();
    assert.equal(appendDraft(input, 'late', 'one', 'one', controller.signal), false);
    assert.equal(input.value, 'typing go');
    assert.deepEqual(calls, ['input']);
});
