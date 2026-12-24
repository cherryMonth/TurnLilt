# 在 AIRI 使用本机听澜

通过 AIRI 的两个 OpenAI Compatible 音频提供方接入。AIRI 采集和分段，听澜把一段 WAV 转成文字，也可以把文字合成完整 WAV。两项可以独立选择。聊天、人设、播放、暂停、恢复和取消由 AIRI 负责。

## 1. 启动本地服务

先按[模型准备](../../docs/models.md)配置 `TURNLILT_MODELS`。转写使用 X-ASR。需要发声时还要安装 `.[tts]` 并准备 MOSS-TTS-Nano。

```powershell
python -m turnlilt.backends check xasr
python -m turnlilt airi --origin http://localhost:5173
```

上例适用于从该地址打开的本地 AIRI 网页，端口和主机名须与地址栏一致。纯本机原生请求没有 Origin 时可直接运行 `python -m turnlilt airi`。若从文件加载的桌面端发送 `Origin: null`，可在仅信任本机环境时改用 `python -m turnlilt airi --desktop-file-origin`。这会允许持有专用令牌的其他不透明来源，无法仅凭 null 识别 AIRI。普通服务不接受该选项。不要打开通配来源或把监听地址改到公网。

服务仅绑定 127.0.0.1。交互终端显示一枚仅本次有效的本地令牌。只把它填入对应的本机音频提供方，勿复用聊天服务的 API Key，勿截图分享。无人值守启动由本机进程管理器注入 `TURNLILT_AIRI_TOKEN`，与普通服务的令牌独立。Ctrl+C 终止服务。重新启动后更新 AIRI 保存的令牌。

## 2. 在设置里填入

打开 Settings → Providers，分别选择 Transcription 和 Speech 下的 OpenAI Compatible。先设置本机地址，再输入本次令牌。保存后在 Modules → Hearing 和 Speech 里选择对应的提供方。只接入转写时跳过发声配置。

| 字段 | 听写 | 发声 |
| --- | --- | --- |
| Base URL | `http://127.0.0.1:17866/v1/` | 同左，保留末尾斜线 |
| API Key | 本次本地令牌 | 同左 |
| Model | 手填 `turnlilt` | `turnlilt-tts` |
| 其他 | 不需要指定语言 | Voice 填 `alloy`，Speed 选 1，格式留空或 WAV |

转写的兼容提供方允许手填模型。AIRI 的默认值 `whisper-1` 和 `tts-1` 也作为本地别名接受。语音只有本地模型自带的一种音色，`alloy` 只是兼容字段。不会调用外部语音 API。可在 Speech 的试听区先测试一句短文本。

**录音许可交给 AIRI 管理。** 仅在本人授权的单人输入中打开麦克风。启动专用服务即允许该授权宿主以本地令牌提交已获许可的单段录音，听澜不自行采集。AIRI 自身可能把文字用于聊天、改写、意图判断或记录。做本地转写对照时关闭其语义裁决、文本改写和自动提交，确认宿主的数据流向。撤回时停止 AIRI 收音并作废旧请求和旧播放。

## 3. 支持边界

| 路径 | 输入与结果 |
| --- | --- |
| `GET /v1/models` | 列出两个本机模型标识 |
| `POST /v1/audio/transcriptions` | 有 Content-Length 的 multipart 表单。字段 model、file，文件为 16 kHz 单声道 PCM16 WAV，最长 26 秒。返回 JSON 的 text 字段。关闭二次复核 |
| `POST /v1/audio/speech` | JSON 的 model、input 和 voice，最多 180 字符。默认返回 48 kHz 双声道 WAV，也接受 `response_format=pcm` 返回 AIRI 可消费的 24 kHz 单声道 PCM16。`generateTurnLiltSpeech` 是同一接口的 fetch 封装 |
| `WS /v1/stream` | AIRI 原生 16 kHz PCM 流。首帧使用本地令牌认证，`live/preview` 是完整替换快照，`finish` 明确结束输入，`interrupt` 交给宿主播放控制层 |
| `GET /v1/health` | 本机令牌验证及忙闲状态 |

HTTP 请求使用 Bearer 认证。浏览器 WebSocket 不能设置自定义请求头，因此原生流在首个 JSON 帧使用同一令牌认证，Origin 仍受服务启动参数限制。本地服务允许同时转写一段录音并合成一句话。合成期间提交新录音不需要等待合成结束。同一方向的第二个请求返回 409，不排队。任一方向有任务时 health 的 busy 为真。新转写不会自动停止旧音频，暂停与丢弃过期回复仍由 AIRI 处理。AIRI 的 verbose_json 路径使用 text 回退，没有伪造分段、时间戳或置信度。可接受 language、temperature、prompt 字段，本地固定模型不会使用这些提示。没有自动改用其他服务。普通 `turnlilt serve` 和专用 `turnlilt airi` 的路由分开，避免改变其他宿主的授权协议。

这条路径按 AIRI v0.16.2 的[转写提供方](https://github.com/moeru-ai/airi/blob/v0.16.2/packages/provider-inference/src/providers/cloud/openai-audio/index.ts#L234-L270)、[Hearing 的 WAV 编码](https://github.com/moeru-ai/airi/blob/v0.16.2/packages/stage-ui/src/stores/modules/hearing.ts)、[语音配置](https://github.com/moeru-ai/airi/blob/v0.16.2/packages/stage-pages/src/pages/settings/providers/speech/openai-compatible-audio-speech.vue)与 [xsAI 表单](https://github.com/moeru-ai/xsai/blob/v0.5.1/packages/generate-transcription/src/index.ts)实现。AIRI 的 OpenAI Compatible 提供方只在段末发文件。需要 AIRI 原生 Sherpaw 流式形状时，使用仓库里的 [`turnlilt-provider.mjs`](turnlilt-provider.mjs)。它接收 AIRI 的 16 kHz PCM `ReadableStream`，把 `live/preview` 映射为可替换的 `transcript.text.snapshot`，把 `draft` 映射为 `isFinal: true`，并以显式 `finish` 结束当前输入。取消时会停止 WebSocket，迟到事件会被丢弃。服务端的 `interrupt` 事件会通过可选的 `onInterruption` 回调交给 AIRI 的 VoiceController，播放层应先静音并丢弃旧播放队列，再接受新一轮语音。合成仍走本地 OpenAI Compatible `audio/speech`，由 [`generateTurnLiltSpeech`](turnlilt-provider.mjs) 提供浏览器调用封装。较新的 AIRI 可将 `responseFormat: 'pcm'` 传给该封装。它提供格式兼容，生成仍在服务端完成后一次返回，因此能力表的 `streamOutput` 继续为 `false`。

[协议检查](../../tests/test_airi.py)覆盖分离的路由、输入格式、限长与并发。[本机联测](../../tests/test_airi_host.py)以 Node 的 File 和 FormData 模拟宿主，通过回环 HTTP 同时请求真实转写与合成模型。[桌面端联测记录](../../benchmarks/results/airi-desktop-v1.md)记录了 AIRI 0.16.2 窗口启动、回环健康检查、真实本地模型请求和未覆盖的设备边界。它不把接口联测当作 AIRI 桌面界面、真实设备、宿主播放与系统权限的正式验收。
