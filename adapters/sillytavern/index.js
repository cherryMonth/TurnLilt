import { appendDraft, transcribe } from './client.js';

function mount() {
    const panel = document.querySelector('#extensions_settings');
    if (!panel || document.getElementById('turnlilt')) return;
    const context = SillyTavern.getContext();
    const ui = document.createElement('fieldset');
    ui.id = 'turnlilt';
    ui.innerHTML = `
        <legend>听澜 · TurnLilt</legend>
        <label>本地服务令牌
            <input class="text_pole" type="password" autocomplete="off" placeholder="仅在本页使用">
        </label>
        <p>确认周围只有自己后开始录音。最长 25 秒，文字只填入当前输入框。</p>
        <button type="button" class="menu_button">开始录音</button>
        <button type="button" class="menu_button" disabled>取消</button>
        <p role="status"></p>`;
    panel.append(ui);
    const token = ui.querySelector('input');
    const [record, cancel] = ui.querySelectorAll('button');
    const status = ui.querySelector('[role=status]');
    const chat = () => SillyTavern.getContext().getCurrentChatId();
    let active;

    function release(session) {
        clearTimeout(session.timer);
        if (session.recorder?.state === 'recording') session.recorder.stop();
        session.stream?.getTracks().forEach(track => track.stop());
    }

    function reset(session, message) {
        if (!session || session !== active) return;
        active = null;
        session.controller.abort();
        release(session);
        record.disabled = token.disabled = false;
        cancel.disabled = true;
        record.textContent = '开始录音';
        status.textContent = message;
    }

    function finish(session) {
        if (session !== active || session.recorder?.state !== 'recording') return;
        record.disabled = true;
        status.textContent = '本机识别中…';
        release(session);
        session.timer = setTimeout(() => reset(session, '识别超时，未填入文字。'), 45000);
    }

    async function decode(session, blob) {
        if (session !== active) return;
        const signal = session.controller.signal;
        try {
            const audio = new OfflineAudioContext(1, 1, 16000);
            const decoded = await audio.decodeAudioData(await blob.arrayBuffer());
            if (signal.aborted || document.hidden || chat() !== session.chat) {
                return reset(session, '会话已变化，已丢弃。');
            }
            const draft = await transcribe(decoded.getChannelData(0), token.value.trim(), signal);
            if (session !== active || document.hidden) return reset(session, '已取消。');
            const inserted = appendDraft(document.querySelector('#send_textarea'), draft,
                session.chat, chat(), signal);
            reset(session, inserted ? '草稿已填入，请检查后发送。' : '聊天已切换或输入框不可用。');
        } catch {
            reset(session, '未取得草稿。请检查本地服务、令牌、允许的来源及录音长度。');
        }
    }

    record.addEventListener('click', async event => {
        if (!event.isTrusted) return;
        if (active) return finish(active);
        if (!chat() || document.hidden) {
            status.textContent = '请在当前页面打开一个聊天。';
            return;
        }
        if (!/^[A-Za-z0-9_-]{32,128}$/.test(token.value.trim())) {
            status.textContent = '请先输入本地服务令牌。';
            return;
        }
        const session = { controller: new AbortController(), chat: chat() };
        active = session;
        cancel.disabled = false;
        record.disabled = token.disabled = true;
        status.textContent = '等待麦克风授权…';
        try {
            session.stream = await navigator.mediaDevices.getUserMedia({
                audio: { channelCount: 1, noiseSuppression: true, echoCancellation: true },
                video: false,
            });
            if (active !== session || document.hidden || session.chat !== chat()) {
                release(session);
                return reset(session, '已取消。');
            }
            const recorder = session.recorder = new MediaRecorder(session.stream);
            const chunks = [];
            recorder.ondataavailable = e => { if (active === session) chunks.push(e.data); };
            recorder.onerror = () => reset(session, '录音失败。');
            recorder.onstop = () => decode(session, new Blob(chunks, { type: recorder.mimeType }));
            session.stream.getAudioTracks().forEach(track => {
                track.onended = () => reset(session, '麦克风已断开。');
            });
            recorder.start();
            session.timer = setTimeout(() => finish(session), 25000);
            record.textContent = '结束并识别';
            status.textContent = '正在录音…';
            record.disabled = false;
        } catch {
            reset(session, '无法录音，请检查浏览器权限。');
        }
    });

    const discard = () => reset(active, '已取消，未填入文字。');
    cancel.addEventListener('click', discard);
    context.eventSource.on(context.eventTypes.CHAT_CHANGED, discard);
    document.addEventListener('visibilitychange', () => { if (document.hidden) discard(); });
    window.addEventListener('pagehide', discard);
}

jQuery(mount);
