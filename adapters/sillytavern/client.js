// The extension owns chat state. TurnLilt receives only one PCM clip.
export function pcm16(samples) {
    if (!samples.length || samples.length > 26 * 16000) throw new Error('length');
    const bytes = new DataView(new ArrayBuffer(samples.length * 2));
    samples.forEach((value, i) => {
        if (!Number.isFinite(value)) throw new Error('invalid audio');
        bytes.setInt16(i * 2, Math.round(32767 * Math.max(-1, Math.min(1, value))), true);
    });
    return bytes.buffer;
}

export async function transcribe(samples, token, signal, request = fetch) {
    if (!/^[A-Za-z0-9_-]{32,128}$/.test(token)) throw new Error('token');
    const result = await request('http://127.0.0.1:17865/v1/transcribe', {
        method: 'POST', redirect: 'error', credentials: 'omit', cache: 'no-store', signal,
        headers: {
            'Content-Type': 'application/octet-stream',
            'Authorization': 'Bearer ' + token,
            'X-TurnLilt-Consent': '1',
            'X-TurnLilt-Review': 'off',
        },
        body: pcm16(samples),
    });
    if (!result.ok) throw new Error('HTTP ' + result.status);
    const { draft } = await result.json();
    if (typeof draft !== 'string' || !draft.trim()) throw new Error('empty');
    return draft.trim();
}

export function appendDraft(input, draft, originalChat, currentChat, signal) {
    if (!input || input.disabled || signal.aborted || !originalChat || currentChat !== originalChat) {
        return false;
    }
    input.value += (input.value ? ' ' : '') + draft;
    input.dispatchEvent(new Event('input', { bubbles: true }));
    return true;
}
