/**
 * AIRI-compatible local bridge for TurnLilt.
 *
 * The OpenAI-compatible AIRI providers remain available through /v1/audio/*.
 * This module adapts AIRI's native streaming transcription shape to the
 * authenticated TurnLilt WebSocket. It keeps complete replacement snapshots,
 * so a correction never gets appended to an older hypothesis.
 */

const SAMPLE_RATE = 16_000
const DEFAULT_BASE = 'ws://127.0.0.1:17866/v1/stream'

function asBytes(value) {
  if (value instanceof ArrayBuffer) return value
  if (ArrayBuffer.isView(value)) return value.buffer.slice(value.byteOffset, value.byteOffset + value.byteLength)
  throw new TypeError('Expected PCM16 ArrayBuffer')
}

function endpoint(baseUrl) {
  const url = new URL(baseUrl || DEFAULT_BASE)
  if (url.protocol === 'http:') url.protocol = 'ws:'
  if (url.protocol === 'https:') url.protocol = 'wss:'
  if (url.protocol !== 'ws:' && url.protocol !== 'wss:') throw new TypeError('Expected a ws:// or wss:// endpoint')
  if (!url.pathname.endsWith('/v1/stream')) url.pathname = `${url.pathname.replace(/\/$/, '')}/v1/stream`
  return url
}

function snapshot(text, isFinal, turn) {
  return {
    type: 'transcript.text.snapshot',
    text,
    isFinal,
    locale: 'und',
    startMilliseconds: 0,
    durationMilliseconds: 0,
    turn,
  }
}

/**
 * Adapt an AIRI PCM ReadableStream to a TurnLilt native stream result.
 * The input is 16 kHz mono PCM16, matching AIRI's Hearing worklet.
 */
export function createTurnLiltTranscription({
  inputAudioStream,
  token,
  baseUrl = DEFAULT_BASE,
  signal,
  model = 'turnlilt',
  interruption = 'natural',
  paddingMs = 800,
  onInterruption,
  webSocketFactory = url => new WebSocket(url),
}) {
  if (!(inputAudioStream instanceof ReadableStream)) throw new TypeError('inputAudioStream is required')
  if (typeof token !== 'string' || !token) throw new TypeError('A local TurnLilt token is required')
  if (signal?.aborted) throw signal.reason

  const url = endpoint(baseUrl)
  let socket
  let reader
  let settled = false
  let finalText = ''
  let currentTurn = 0
  let rejectText
  let resolveText
  const text = new Promise((resolve, reject) => { resolveText = resolve; rejectText = reject })
  const output = new ReadableStream({
    start(controller) {
      const emit = (value) => {
        if (settled) return
        if (value.event === 'preview' || value.event === 'live') {
          finalText = value.text || ''
          controller.enqueue(snapshot(finalText, false, value.turn ?? currentTurn))
          return
        }
        if (value.event === 'draft') {
          finalText = value.text || ''
          controller.enqueue(snapshot(finalText, true, value.turn ?? currentTurn))
          return
        }
        if (value.event === 'interrupt') {
          if (typeof onInterruption === 'function') {
            onInterruption({ turn: value.turn ?? currentTurn, cause: value.cause || 'turnlilt' })
          }
          return
        }
        if (value.event === 'authorized') currentTurn = value.turn ?? currentTurn + 1
        if (value.event === 'error') finish(new Error(value.message || 'TurnLilt stream failed'))
        if (value.event === 'stopped') finish()
      }
      const fail = error => finish(error instanceof Error ? error : new Error(String(error)))
      const finish = error => {
        if (settled) return
        settled = true
        try { reader?.releaseLock() } catch {}
        try { if (socket && socket.readyState < 2) socket.close() } catch {}
        if (error) {
          try { controller.error(error) } catch {}
          rejectText(error)
        } else {
          try { controller.close() } catch {}
          resolveText(finalText)
        }
      }
      const abort = () => {
        try { if (socket?.readyState === 1) socket.send(JSON.stringify({ op: 'stop' })) } catch {}
        finish(signal.reason || new DOMException('Aborted', 'AbortError'))
      }
      signal?.addEventListener('abort', abort, { once: true })
      socket = webSocketFactory(url)
      socket.binaryType = 'arraybuffer'
      socket.addEventListener('error', () => fail(new Error('TurnLilt WebSocket error')))
      socket.addEventListener('message', async event => {
        if (settled || typeof event.data !== 'string') return
        let value
        try { value = JSON.parse(event.data) } catch { return }
        emit(value)
        if (value.event === 'ready') {
          socket.send(JSON.stringify({
            op: 'start', mode: 'manual', consent: true, policy: 'off', review: false,
            semantic: false, end_ms: 512, interruption, model,
          }))
          return
        }
        if (value.event === 'listen') {
          try {
            reader = inputAudioStream.getReader()
            while (!settled) {
              const next = await reader.read()
              if (next.done) break
              socket.send(asBytes(next.value))
            }
            if (!settled) socket.send(JSON.stringify({ op: 'finish', padding_ms: paddingMs }))
          } catch (error) { fail(error) }
          return
        }
      })
      socket.addEventListener('open', () => {
        // The TurnLilt server authenticates before it starts the Connection loop.
        socket.send(JSON.stringify({ op: 'auth', token }))
      })
    },
    cancel() {
      try { reader?.cancel() } catch {}
      try { if (socket?.readyState === 1) socket.send(JSON.stringify({ op: 'stop' })) } catch {}
    },
  })
  const [fullStream, textStreamSource] = output.tee()
  const textStream = textStreamSource.pipeThrough(new TransformStream({
    transform(value, controller) { controller.enqueue(value.text) },
  }))
  return { fullStream, text, textStream, sampleRate: SAMPLE_RATE }
}


/** Call the AIRI OpenAI-compatible speech provider locally. */
export async function generateTurnLiltSpeech({
  input,
  token,
  baseUrl = 'http://127.0.0.1:17866/v1/',
  model = 'turnlilt-tts',
  voice = 'alloy',
  speed = 1,
  responseFormat = 'wav',
  signal,
  fetchImpl = fetch,
}) {
  if (typeof input !== 'string' || !input.trim()) throw new TypeError('Speech input is required')
  if (typeof token !== 'string' || !token) throw new TypeError('A local TurnLilt token is required')
  const url = new URL('audio/speech', baseUrl.endsWith('/') ? baseUrl : `${baseUrl}/`)
  const response = await fetchImpl(url, {
    method: 'POST',
    signal,
    headers: {
      Authorization: `Bearer ${token}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({ model, input, voice, speed, response_format: responseFormat }),
  })
  if (!response.ok) throw new Error(`TurnLilt speech failed: ${response.status}`)
  return response.arrayBuffer()
}

/** Return AIRI's explicit capability projection for this local bridge. */
export const turnLiltCapabilities = Object.freeze({
  transcription: { protocol: 'native', generateOutput: false, streamInput: true, streamOutput: true },
  speech: { protocol: 'http', generateOutput: true, streamInput: false, streamOutput: false },
})
