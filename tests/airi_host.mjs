// AIRI v0.16.2 local provider contract. No browser, microphone or playback.
import { Buffer } from 'node:buffer';

const origin = 'http://localhost:5173';
let phase = 'input';
let status;

function check(value) {
    if (!value) throw new Error('contract mismatch');
}

function checkWave(wav) {
    check(wav.toString('ascii', 0, 4) === 'RIFF');
    check(wav.readUInt32LE(4) + 8 === wav.length);
    check(wav.toString('ascii', 8, 12) === 'WAVE');
    let format = false;
    let frames = 0;
    for (let pos = 12; pos < wav.length;) {
        const id = wav.toString('ascii', pos, pos + 4);
        const size = wav.readUInt32LE(pos + 4);
        const start = pos + 8;
        check(start + size + (size & 1) <= wav.length);
        if (id === 'fmt ') {
            check(size >= 16 && wav.readUInt16LE(start) === 1);
            check(wav.readUInt16LE(start + 2) === 2 && wav.readUInt32LE(start + 4) === 48000);
            check(wav.readUInt32LE(start + 8) === 192000 && wav.readUInt16LE(start + 12) === 4);
            check(wav.readUInt16LE(start + 14) === 16);
            format = true;
        } else if (id === 'data') {
            check(format && size > 0 && size % 4 === 0);
            frames += size / 4;
        }
        pos = start + size + (size & 1);
    }
    check(frames > 0);
}

async function main() {
    const port = Number(process.argv[2]);
    check(Number.isInteger(port) && port > 0 && port < 65536);
    const base = 'http://127.0.0.1:' + port + '/v1/';
    const chunks = [];
    for await (const chunk of process.stdin) chunks.push(chunk);
    const bytes = Buffer.concat(chunks);
    const line = bytes.indexOf(10);
    check(line >= 32 && line <= 128 && bytes.length > line + 1);
    const token = bytes.toString('ascii', 0, line);
    const signal = AbortSignal.timeout(140000);

    async function request(path, method, body, json = false) {
        // Node fetch does not issue browser CORS preflights automatically.
        phase = path + ' preflight';
        status = undefined;
        const options = await fetch(base + path, {
            method: 'OPTIONS', signal, redirect: 'error',
            headers: {
                Origin: origin,
                'Access-Control-Request-Method': method,
                'Access-Control-Request-Headers': json ? 'authorization,content-type' : 'authorization',
            },
        });
        phase = path + ' preflight';
        status = options.status;
        check(options.ok && options.headers.get('access-control-allow-origin') === origin);
        const allowed = options.headers.get('access-control-allow-headers')?.toLowerCase().split(/,\s*/);
        check(allowed?.includes('authorization') && (!json || allowed.includes('content-type')));
        check(options.headers.get('access-control-allow-methods')?.split(/,\s*/).includes(method));

        phase = path;
        status = undefined;
        const headers = { Origin: origin, Authorization: 'Bearer ' + token };
        if (json) headers['Content-Type'] = 'application/json';
        const response = await fetch(base + path, { method, body, headers, signal, redirect: 'error' });
        phase = path;
        status = response.status;
        check(response.ok && response.headers.get('access-control-allow-origin') === origin);
        return response;
    }

    const models = await (await request('models', 'GET')).json();
    check(Array.isArray(models.data) && models.data.some(m => m.id === 'turnlilt-tts'));

    const form = new FormData();
    form.set('model', 'turnlilt');
    form.set('file', new File([bytes.subarray(line + 1)], 'recording.wav', { type: 'audio/wav' }));
    form.set('response_format', 'verbose_json');
    form.append('timestamp_granularities[]', 'segment');
    const body = JSON.stringify({ model: 'turnlilt-tts', voice: 'alloy', input: '你好。', speed: 1 });
    const [speech, transcript] = await Promise.all([
        request('audio/speech', 'POST', body, true),
        request('audio/transcriptions', 'POST', form),
    ]);
    phase = 'transcript';
    status = transcript.status;
    const result = await transcript.json();
    check(typeof result.text === 'string' && result.text.trim().length > 0);
    phase = 'wave';
    status = speech.status;
    check(speech.headers.get('content-type')?.split(';')[0] === 'audio/wav');
    checkWave(Buffer.from(await speech.arrayBuffer()));
}

main().catch(() => {
    // Never print server bodies, input samples, authorization headers or user text.
    process.stderr.write('AIRI replay failed at ' + phase + ' (' + (status ?? 'no status') + ')\n');
    process.exitCode = 1;
});
