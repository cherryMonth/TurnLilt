# 听澜 · TurnLilt

**给聊天应用和虚拟角色用的本地中英语音组件。** 你可以交给它一句录音，也可以一边说话一边接收字幕、断句和打断事件。识别、复核和合成在本机 CPU 上运行。选择角色、调用大模型、发送消息和实际播放由接入方负责。

[快速启动](#快速启动) · [API v1](docs/api.md) · [设计原理](docs/design.md) · [模型准备](docs/models.md) · [测试](docs/testing.md) · [隐私与发布](docs/privacy.md)

```mermaid
flowchart LR
    ST[SillyTavern 扩展] --> API[TurnLilt v1]
    VT[Open-LLM-VTuber ASR] --> API
    APP[其他应用] --> API
    API -->|已有分段| ASR[X-ASR]
    API -->|实时 PCM| P[Pipecat + Silero + Smart Turn]
    P --> ASR
    P --> E[暂停 / 续播 / 打断]
    ASR --> D[完整初稿]
    ASR -->|指定复核或分数不足| Q[Qwen3-ASR 复核稿]
    API -->|文字| M[MOSS 本地 WAV]
```

## 选一种接入方式

| 你在做什么 | 入口 | 已有能力 |
| --- | --- | --- |
| 手动体验听写与打断 | `turnlilt demo` | 单人浏览器试用、双栏核对、合成试听，单次最多 90 秒 |
| 给酒馆输入框增加语音输入 | [SillyTavern 适配器](adapters/sillytavern/README.md) | 点击录音，结束后追加到草稿，切换聊天会丢弃旧结果 |
| 替换虚拟主播的句末识别 | [Open-LLM-VTuber 适配器](adapters/open-llm-vtuber/README.md) | 接收宿主切好的一句话，返回一个字符串 |
| 开发新应用 | [Python](examples/clip.py) · [HTTP 和 WebSocket](docs/api.md) | 已分句识别、可选复核、本地合成、实时话轮事件 |

0.1.0 是单人预览版。两个适配器先接入整句识别，保留宿主原来的对话、播放和 TTS。需要全双工交互时，接入通用流式协议，并在播放器落实暂停与恢复。这里只能判断有无人声，不能认出哪一个人在说话。

## 快速启动

已在 Windows x64 和 Python 3.13 上验证核心路径。建议为语音服务使用独立环境。下列命令在源码根目录执行。

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install ".[review,tts,test]"
python -m turnlilt --help
```

仅需整句识别时可用 `python -m pip install .`。安装依赖需要访问软件源。仓库不带模型，程序不会自动下载。先按[模型准备](docs/models.md)导入文件，默认保存在用户目录下的 `.turnlilt/models`。

| 功能 | 模型组 | 可选依赖 |
| --- | --- | --- |
| 整句转写 | `xasr` | 无 |
| 实时听写 | `xasr vad smart` | 关闭语义断句后可省略 smart |
| 独立复核 | `term` | `review` |
| 语音合成 | `moss` | `tts` |

```powershell
python -m turnlilt.backends check xasr vad smart
turnlilt demo
```

在页面确认独处，点「开始听写」。只有前三组模型时，把句末复核调到关闭。按 Esc 停止。示例界面不会自动开启聊天或发送音频。需要全部功能时执行 `python -m turnlilt.backends check` 验证五组权重。

### 启动接入服务

```powershell
turnlilt serve
```

默认只监听 `127.0.0.1:17865`。交互启动时生成随机会话令牌，在本地终端显示一次。浏览器扩展需额外指定自己的来源，例如 `turnlilt serve --origin http://127.0.0.1:8000`。请勿公开终端截图。宿主可走独立进程，不需要安装相同版本的 Python 或 Pipecat。

### 从 Python 调用

```python
from turnlilt import LocalVoice

async def recognize(pcm16: bytes, user_consented: bool) -> str:
    async with LocalVoice() as voice:
        result = await voice.transcribe(pcm16, consent=user_consented)
        return result.draft
```

输入为 16 kHz 单声道 PCM16 小端字节，最多 26 秒。连续多次识别时在外层复用一个实例。完整 WAV 示例见 [examples/clip.py](examples/clip.py)。

## 代码布局

| 路径 | 职责 |
| --- | --- |
| [api.py](src/turnlilt/api.py) / [server.py](src/turnlilt/server.py) | 进程内接口、HTTP 边界、授权和单客户端资源调度 |
| [stream.py](src/turnlilt/stream.py) | 流式命令、收音状态、超时和合成取消 |
| [engine.py](src/turnlilt/engine.py) / [binding.py](src/turnlilt/binding.py) | Pipecat 帧、分段、首遍、复核选择、插话策略 |
| [review_worker.py](src/turnlilt/review_worker.py) | 进程隔离、管道传输和取消 |
| [backends](src/turnlilt/backends) | 模型导入与校验、推理、权重转换 |
| [demo](src/turnlilt/demo) | 独立本地演示页 |
| [adapters](adapters) | 宿主专用代码，核心包不会导入它们 |
| [tests](tests) | 协议、管线、取消、适配器与选择性真模型回放 |

## 验证和许可

```sh
python -m pytest -q -m "not models"
node --test tests/test_sillytavern.mjs tests/test_extension_ui.mjs
```

可以先跑无模型测试。[测试说明](docs/testing.md)区分协议替身、本机推理和待验证的现场体验。

原创代码和文档采用 [MIT](LICENSE)。第三方软件及模型权重各自保留原许可，分发模型或用于商业场景前请核对上游条款。项目没有捆绑模型、录音、聊天模型或任何宿主程序。
