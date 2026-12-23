import assert from 'node:assert/strict';
import { test } from 'node:test';
import { setImmediate } from 'node:timers/promises';

function deferred() {
    let resolve;
    const promise = new Promise(done => { resolve = done; });
    return { promise, resolve };
}

class Element {
    handlers = new Map();
    events = [];
    value = '';
    disabled = false;

    addEventListener(name, fn) { this.handlers.set(name, fn); }
    dispatchEvent(event) { this.events.push(event.type); }
    click(isTrusted = true) { return this.handlers.get('click')({ isTrusted }); }
}

let loadNumber = 0;

async function mount(t) {
    const token = new Element();
    const record = new Element();
    const cancel = new Element();
    const status = new Element();
    const sent = [];
    const permission = deferred();
    const response = deferred();
    const currentChat = new Map();
    const events = new Map();
    let chat = 'first';
    let panel;
    let stopped = 0;
    let prompts = 0;
    const track = { stop() { stopped++; } };
    const stream = {
        getTracks() { return [track]; },
        getAudioTracks() { return [track]; },
    };
    const ui = {
        querySelector(selector) { return selector === 'input' ? token : status; },
        querySelectorAll() { return [record, cancel]; },
    };
    const settings = { append(element) { panel = element; } };
    const document = {
        hidden: false,
        querySelector(selector) {
            if (selector === '#extensions_settings') return settings;
            assert.equal(selector, '#send_textarea');
            return currentChat.get(chat);
        },
        getElementById() { return panel; },
        createElement() { return ui; },
        addEventListener(name, fn) { events.set(name, fn); },
    };
    const globals = {
        document,
        window: { addEventListener(name, fn) { events.set(name, fn); } },
        navigator: { mediaDevices: {
            getUserMedia() { prompts++; return permission.promise; },
        } },
        jQuery: callback => callback(),
        SillyTavern: { getContext: () => ({
            getCurrentChatId: () => chat,
            eventSource: { on(name, fn) { events.set(name, fn); } },
            eventTypes: { CHAT_CHANGED: 'chat-changed' },
        }) },
        MediaRecorder: class {
            state = 'inactive';
            mimeType = 'audio/webm';
            start() { this.state = 'recording'; }
            stop() {
                this.state = 'inactive';
                queueMicrotask(() => {
                    this.ondataavailable({ data: new Blob([new Uint8Array([0])]) });
                    this.onstop();
                });
            }
        },
        OfflineAudioContext: class {
            async decodeAudioData() {
                return { getChannelData: () => new Float32Array([0.125, -0.125]) };
            }
        },
        fetch: async (url, options) => {
            sent.push({ url, options });
            return response.promise;
        },
    };
    for (const [name, value] of Object.entries(globals)) {
        const prior = Object.getOwnPropertyDescriptor(globalThis, name);
        Object.defineProperty(globalThis, name, { value, configurable: true, writable: true });
        t.after(() => {
            if (prior) Object.defineProperty(globalThis, name, prior);
            else delete globalThis[name];
        });
    }
    currentChat.set('first', new Element());
    currentChat.set('second', new Element());
    const extension = new URL('../adapters/sillytavern/index.js', import.meta.url);
    extension.searchParams.set('test', String(++loadNumber));
    await import(extension.href);
    token.value = 't'.repeat(32);

    return {
        token, record, cancel, status, currentChat, sent,
        get stopped() { return stopped; },
        get prompts() { return prompts; },
        switchChat(notify = true) {
            chat = 'second';
            if (notify) events.get('chat-changed')();
        },
        hide() {
            document.hidden = true;
            events.get('visibilitychange')();
        },
        grant() { permission.resolve(stream); },
        respond(draft) { response.resolve({ ok: true, json: async () => ({ draft }) }); },
        async start() {
            const pending = record.click();
            permission.resolve(stream);
            await pending;
            assert.equal(record.textContent, '结束并识别');
        },
        async finish() {
            await record.click();
            await setImmediate();
            assert.equal(sent.length, 1);
        },
    };
}

test('cancelling the microphone prompt stops a late permission grant', async t => {
    const ui = await mount(t);
    const opening = ui.record.click();
    assert.equal(ui.prompts, 1);
    await ui.cancel.click();
    ui.grant();
    await opening;
    assert.equal(ui.stopped, 1);
    assert.equal(ui.sent.length, 0);
    assert.match(ui.status.textContent, /已取消/);
});

test('a synthetic record click never requests microphone access', async t => {
    const ui = await mount(t);
    await ui.record.click(false);
    assert.equal(ui.prompts, 0);
    assert.equal(ui.sent.length, 0);
});

test('finishing capture appends a draft to the current unsent message', async t => {
    const ui = await mount(t);
    const input = ui.currentChat.get('first');
    input.value = '已有文字';
    assert.equal(ui.prompts, 0);
    await ui.start();
    await ui.finish();
    assert.equal(ui.stopped, 1);
    assert.equal(input.value, '已有文字');
    ui.respond('新增草稿');
    await setImmediate();
    assert.equal(input.value, '已有文字 新增草稿');
    assert.deepEqual(input.events, ['input']);
    assert.equal(ui.currentChat.get('second').value, '');
});

for (const [label, discard] of [
    ['chat switch', ui => ui.switchChat()],
    ['hidden page', ui => ui.hide()],
    ['cancel button', ui => ui.cancel.click()],
]) {
    test(`${label} aborts recognition and discards an in-flight draft`, async t => {
        const ui = await mount(t);
        await ui.start();
        await ui.finish();
        discard(ui);
        assert.equal(ui.sent[0].options.signal.aborted, true);
        ui.respond('过时草稿');
        await setImmediate();
        for (const input of ui.currentChat.values()) {
            assert.equal(input.value, '');
            assert.deepEqual(input.events, []);
        }
    });
}

test('a changed chat ID prevents insertion without a chat event', async t => {
    const ui = await mount(t);
    await ui.start();
    await ui.finish();
    ui.switchChat(false);
    ui.respond('过时草稿');
    await setImmediate();
    assert.equal(ui.currentChat.get('first').value, '');
    assert.equal(ui.currentChat.get('second').value, '');
    assert.match(ui.status.textContent, /聊天已切换/);
});
