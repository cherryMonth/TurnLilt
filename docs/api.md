# TurnLilt API v1

一份通用协议服务多个宿主。整句与流式路径共享音频格式、首遍模型、分数计算和独立复核。两种接口都不调用 LLM、发送聊天消息或控制实际音频设备。HTTP 路径中的 `v1` 表示协议版本，包版本独立。客户端应忽略新增字段和不认识的事件。

- 已有 VAD 或手动结束录音的宿主用 `POST /v1/transcribe`。一次请求只消费一条初稿。
- 要实时字幕、自动断句、边说边打断时用 `/v1/stream`。宿主根据话轮和意愿决定是否提交。
- 只想听一段文字时用 `POST /v1/speech`。流式连接占用服务时使用同一连接的 `tts`。

[AIRI 专用入口](../adapters/airi/README.md)使用独立的 `turnlilt airi` 命令和会话令牌，仅提供本机模型列表、OpenAI 兼容的分段转写和完整 WAV 合成。下文的原生 `turnlilt serve` 路由与授权规则保持独立。

## 连接与授权

`turnlilt serve` 监听 `http://127.0.0.1:17865`。可用 `--port` 调整。浏览器必须显式配置一个完整来源，例如 `--origin http://127.0.0.1:8000`。限制为本机回环来源，不接受通配符、路径、查询参数、系统代理或来自其他网页的请求。调用方不要将令牌放在 URL 内。

在交互终端启动时生成一次随机令牌，重启后失效。也可由启动器为服务与可信客户端进程提供同一个 `TURNLILT_TOKEN`，推荐用 `secrets.token_urlsafe(32)` 生成。服务在非交互模式下必须从环境读取。允许 32 到 128 个 ASCII 字母、数字、下划线或短横线。令牌授权本地连接，语音处理另需用户明确许可。

### HTTP

可将 [OpenAPI 3.1 描述](openapi.yaml) 导入本地接口工具，生成整句转写和语音合成客户端。实时 WebSocket 的消息顺序和生命周期见下节。

所有 HTTP 请求带 `Authorization: Bearer <本地令牌>`。以下是把一段经过用户授权的原始 PCM 交给服务的最小示例。

```python
import http.client
import json
import os

def recognize(pcm, consent):
    if consent is not True:
        raise PermissionError("Recording permission required")
    conn = http.client.HTTPConnection("127.0.0.1", 17865, timeout=45)
    try:
        conn.request("POST", "/v1/transcribe", pcm, headers={
            "Authorization": "Bearer " + os.environ["TURNLILT_TOKEN"],
            "Content-Type": "application/octet-stream",
            "X-TurnLilt-Consent": "1",
            "X-TurnLilt-Review": "auto",
        })
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(response.status)
        return json.loads(response.read())
    finally:
        conn.close()
```

| 方法 | 请求 | 结果 |
| --- | --- | --- |
| `GET /v1/health` | 无正文 | `{"api":1,"busy":false}`，反映进程可用性，不预加载权重 |
| `POST /v1/transcribe` | `application/octet-stream`，原始 PCM16LE，16 kHz 单声道，2 到 832000 字节，偶数长度。必须有 `X-TurnLilt-Consent: 1` | 转写结果 JSON |
| `POST /v1/speech` | `application/json`，例如 `{"text":"你好。"}`，1 到 180 字符，包含可发音文字 | `audio/wav`，48 kHz 双声道 PCM16 |

PCM 不带 WAV 头。不要直接提交 WebM、Opus 或浮点数组。宿主须先解码、重采样和转换。可选头 `X-TurnLilt-Review` 的值为 `off`（默认）、`auto` 或 `always`。请求复核时 HTTP 会等到复核结束或失败。

```json
{"draft":"走左边","score":0.31,"review":"走右边","review_state":"complete"}
```

这是一个有分歧的示例。初稿 `draft` 总是字符串，可能为空。`score` 是最低已输出单元的分数或 `null`。复核状态为 `skipped`、`complete` 或 `unavailable`，只有完成时 `review` 才有候选文字。宿主应保留原稿，必要时让用户确认，禁止把两稿当成两次发言。

| HTTP 状态 | 行为 |
| --- | --- |
| 400 / 413 / 415 | 检查正文、大小、格式和复核策略 |
| 401 / 403 | 检查令牌、目标 Host、Origin 和录音授权 |
| 408 / 409 | 请求体读取超时，或另一个任务正占用服务 |
| 503 | 所需模型或后端不可用，先检查本地文件和运行库 |

业务错误正文形如 `{"error":"consent_required"}`。不返回原音、原文或异常堆栈。HTTP 断开不会保证立即停止已经进入原生库的计算，调用者应作废对应请求，避免自动重发。每个服务进程同时接受一个推理请求或一条已认证的流式连接。

### WebSocket

连接 `ws://127.0.0.1:17865/v1/stream`。下列每行分别发一个 JSON 文本帧。必须在 5 秒内鉴权。服务发送 `ready` 后才能启动，收到 `listen` 后才能推送二进制 PCM。未授权关闭码 1008，繁忙关闭码 1013。示例中的令牌只是占位文字。

```json
{"op":"auth","token":"<本地会话令牌>"}
{"op":"start","mode":"manual","consent":true,"policy":"auto","semantic":true,"end_ms":1088,"interruption":"natural"}
```

- 可先以完全相同的参数发送 `prepare`，等 `prepared` 后再 `start`。每次收音上限 90 秒，从准备或直接启动时计时。断开或超时会停止。建议实时发送 1024 字节一帧（32 ms），每帧限制 2 到 6400 字节、偶数长度。不要在上一次 `stopped` 前重开。
- `policy` 默认 `auto`，可选 `off`、`always`、`average`。流式默认语义断句，可设 `semantic:false`。推荐 `end_ms` 为 1088、1216 或 2016。打断策略建议使用 `natural`，亦可选 `voice`、`words` 和 `patient`。
- 播放开始时发 `{"op":"bot","playing":true}`。暂时让出话头期间仍保留播放上下文。播放结束或彻底丢弃后发 `{"op":"bot","playing":false}`。
- 发 `{"op":"tts","text":"你好。"}` 获得一个完整 WAV 二进制帧或 `tts-error`。同时只允许一个合成任务。可用 `warm-tts` 预热。发 `{"op":"cancel"}` 获得 `cancelled`，取消合成并清除播放标记，宿主同时停止自己的播放器。
- 发 `{"op":"finish","padding_ms":800}` 结束当前由宿主划定的收音输入。服务在内存中补有限尾部静音，等待当前 `draft` 和 `end` 事件后发送 `stopped`，随后仍可在同一连接上重新 `start`。AIRI 原生流式桥接使用这个操作，避免把 AIRI 已经做过的断句再拼成另一条稿。
- 发 `{"op":"stop"}` 获得 `stopped`，停止整次听写、在途复核和合成。它是撤销操作。等待成稿时请继续发送真实的尾部静音，不能以 stop 代替断句。客户端隐藏、换人、换聊天、撤销授权或断线时立即关闭采集并作废旧结果。

| 服务端事件 | 宿主建议 |
| --- | --- |
| `ready / prepared / listen` | 连接已接受、模型已准备、可以提交音频 |
| `authorized` | 检测到本次授权范围内的人声，按 `turn` 暂停当前音轨，不代表声纹匹配 |
| `preview / live` | 展示可变字幕，不发送给聊天模型 |
| `draft` | 收到当前识别段的句末初稿。若允许提交，对当前连接、收音轮次和 `turn` 去重 |
| `decision` | `review` 布尔值表示是否安排复核，同时给出 `score`。关闭复核时没有该事件 |
| `review` | 回填同一 `turn` 的候选 `text`。为空表示无可用复核稿 |
| `segment-stop / end` | 识别段或话轮边界，不保证另一分支的事件已到齐 |
| `short-final` | 仅恢复此次暂停且仍有效的同一音轨 |
| `hold-final / empty-final` | 含义不明或无文字，保持暂停 |
| `interrupt` | 丢弃旧语音，同时撤销过时的回复和口型 |
| `unknown / error / stopped` | 忽略无主事件，错误或停止时关闭采集和旧播放，重开需重新授权 |

文本事件示例为 `{"event":"draft","turn":1,"text":"等一下"}`。每次启动后 `turn` 重新从 1 计数。收到 `draft` 不意味着对方希望得到回答。新宿主可参考 [demo 的播放器和双稿处理](../src/turnlilt/demo/web/ui.js) 与 [真实流式测试](../tests/test_models.py)。

### 哪些事件可以依赖

1. 每次 `start` 建立新的收音范围。用宿主自己的连接编号、收音次数和 `turn` 对齐字幕与复核。会话重开后不得只凭相同的 `turn` 回填。
2. `interrupt` 可能由中间稿提前触发。立刻让对应旧输出失效，不能等 `draft` 或重复恢复已丢弃的音轨。打断旧输出和提交新问题是两个动作。
3. `decision.review=true` 表示已选择复核，不能据此认定子进程已接收音频。后续轮次可先到，`end` 也不能作为复核已到齐的依据。复核关闭时无需等待 `decision`。协议没有统一的「所有候选均已结束」事件。
4. `cancelled` 确认服务已处理合成取消请求。协议不携带合成请求号和块序号，无法按序号识别在途 WAV。宿主应串行请求，撤销后丢弃旧输出。需要隔离无法确定来源的音频时，关闭旧连接并使其回调失效。

[生命周期与播放器状态图](design.md) · [模型与接口测试](testing.md)

### 进程内调用

[VoiceBackend](../src/turnlilt/api.py) 定义整句转写、语音合成和资源关闭。可通过 `create_app(token, backend=...)` 注入其他实现。实时连接由单独的 `stream_factory(ws)` 提供，需要实现异步 `run` 和 `shutdown`。替换整句后端不会自动改变流式识别。常规 Python 调用优先使用 [LocalVoice](../examples/clip.py)。
