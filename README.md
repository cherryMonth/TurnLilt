# 听澜 · TurnLilt

**给单人语音应用用的本地中英转写和话轮控制组件。** 当虚拟角色正在说话，用户插了一句「嗯」或「等一下」，听澜把暂停、续播或打断的信号交给宿主。宿主决定是否回答，并控制实际播放。

[固定基准](benchmarks/baseline/README.md) · [看实测结果](benchmarks/README.md) · [理解架构](docs/design.md) · [接入 API](docs/api.md) · [准备模型](docs/models.md) · [运行测试](docs/testing.md)

## 适合我的项目吗？

| 需要解决的问题 | 建议入口 | 当前能力 |
| --- | --- | --- |
| AIRI 本地听写和发声 | [AIRI 音频适配器](adapters/airi/README.md) | 支持 OpenAI Compatible 整句 WAV，也提供 AIRI 原生 PCM 流式转写桥接。AIRI 负责录音、播放和角色控制 |
| 录完一句，填进输入框 | [SillyTavern 扩展](adapters/sillytavern/README.md) | 录音结束后追加草稿，用户自己发送 |
| 已有分句器，只需返回文字 | [Open-LLM-VTuber 适配器](adapters/open-llm-vtuber/README.md) 或 [HTTP](docs/api.md#http) | 单段最多 26 秒。先看下方对照再决定是否替换 |
| 播报时允许插话、附和与改口 | [实时协议](docs/api.md#websocket) | 连续送入 PCM，接收字幕、话轮与播放控制事件。需自行接线到播放器 |
| 从一小段文字生成本地语音 | [语音合成](docs/api.md#http) | 返回完整 WAV，尚无渐进式首包 |

**0.1.0 是单人预览版。** 每次实时收音最多 90 秒。麦克风、说话人身份、角色、聊天模型、记录和播放器归宿主。三个宿主适配器都接整句转写，AIRI 还支持整句合成。分句和播放逻辑保留在宿主。核心在本机 CPU 上推理，无需云端密钥。[数据边界](docs/privacy.md)

## 接入后会发生什么？

以角色播报路线时用户插话为例。宿主先报告正在播放。检测到人声后，听澜给出 `authorized`，宿主暂停并保留原位置。

| 用户说的话 | 自然模式可能发出的事件 | 宿主该做什么 |
| --- | --- | --- |
| 「嗯」 | `short-final` | 只恢复刚才暂停的同一条音轨 |
| 「等一下」 | `interrupt` | 丢弃旧语音，撤销对应生成和口型 |
| 「往左……不，改走右边」 | `live` 字幕变化，随后有 `draft`，可能另有 `review` | 等待句末再决定是否提交。两稿有分歧时保留原稿供核对 |

这是预期行为。噪声和停顿可能让改口被提前截断。[一次插话的执行过程](docs/design.md#一次插话的时间线) · [实际误切案例](benchmarks/README.md#一次带噪改口为什么失败)

## 现在的效果

Windows，i9-14900KF，32 GiB 内存。下表区分已分句识别、实时回放和实际播放。每行只在自己的实验条件下成立。

| 实验 | 结果 | 选型含义 |
| --- | --- | --- |
| [实时 X-ASR 降低 CPU 占用](benchmarks/results/stream-threads/README.md) | 同一组 45 条输入，平均 CPU 从 12.27% 降到 0.67%。真人单稿中位延迟从 1172 升到 1211 ms，一次交对仍为 23/28 | 适合给游戏留出 CPU。AIRI 等整段转写接口的线程数不变 |
| [真人实时回放，关闭复核，固定版本](benchmarks/results/baseline-v1/tables.md) | AIRI、OLVT、听澜一次交对 20、22、23 段，共 28 段。共同单稿 24 段的中位耗时为 1207、1287、1172 ms | 外部方案重放本机组件。改口、资源占用和英文错误率仍需分开比较 |
| [65 段公开真人语音，两路同音频](benchmarks/results/paired.md) | 听澜首遍 / VTuber 的 SenseVoice，[去除停顿标记后](benchmarks/README.md#humdial-计分勘误)中文 CER 1.01% / 0.34%，英文 WER 10.14% / 6.88%，整句耗时中位数 390 / 186 ms | 已经分好句且主要追求听写速度时，建议保留原识别器 |
| [16 次模拟插话](benchmarks/README.md#用户插话时能否让出话头) | 12/13 次预期打断、3/3 次附和得到相应信号，1 次误切无法评分。起声至暂停信号中位 273 ms | 可以试接可恢复的暂停。尚未测扬声器实际停声 |
| [说完多久有稿](benchmarks/results/tables.md) | 15 条单段有效样本，停声至初稿中位 1.336 秒，P95 为 1.409 秒 | 等到初稿再回复的路径已超出 1 秒首声目标 |
| [本地发声](benchmarks/results/tts.json) | 5 次热请求收到整份 WAV 中位 2.907 秒 | 适合先试听，连续对话仍有明显等待 |

**还缺的验证**包括真实游戏负载、回声与误打断、跨 90 秒通话和用户听到回复的时间。多个环节的中位数不能相加当作真实对话时延。[评测报告与失败记录](benchmarks/README.md) · [复现协议](benchmarks/protocol.md)

## 快速启动

从源码根目录执行。已验证 Windows x64、Python 3.13。安装依赖需要软件源，权重由你按[模型准备](docs/models.md)导入。启动时不会下载模型。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install .
python -m turnlilt --help
```

| 想试的功能 | 导入的模型组 | 额外依赖 |
| --- | --- | --- |
| 整句识别 | `xasr` | 无 |
| 实时字幕与断句 | `xasr vad smart` | 无 |
| 按需复核 | 加 `term` | `python -m pip install ".[review]"` |
| 本地合成 | `moss` | `python -m pip install ".[tts]"` |

### 本机体验

```powershell
python -m turnlilt.backends check xasr vad smart
turnlilt demo
```

在页面确认独处。只准备了上面三组模型时，关闭句末复核。点「开始听写」，试说一句带停顿的改口。按 Esc 停止。演示页不会自动发送聊天消息。

### 接入应用

`turnlilt serve` 默认监听 `127.0.0.1:17865`，交互终端显示一次会话令牌。浏览器扩展需指定来源，例如 `turnlilt serve --origin http://127.0.0.1:8000`。不要公开终端截图。使用 [API v1](docs/api.md) 对接其他进程，或在 Python 中复用一个 `LocalVoice` 实例处理多句。

```python
from turnlilt import LocalVoice

async def recognize(pcm16: bytes, user_consented: bool) -> str:
    async with LocalVoice() as voice:
        result = await voice.transcribe(pcm16, consent=user_consented)
        return result.draft
```

输入为 16 kHz 单声道 PCM16 小端字节。[完整 WAV 示例](examples/clip.py) · [HTTP 接口定义](docs/openapi.yaml) · [贡献前测试](docs/testing.md)

## 许可

原创代码和文档使用 [MIT](LICENSE)。第三方依赖、语料和模型权重各自保留原许可。仓库不含权重、录音或宿主程序。
