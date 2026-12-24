# AIRI 桌面联测记录

这份记录只保存接口状态和耗时，不保存录音、转写原文、令牌或本机路径。它对应 TurnLilt `4beaf50` 之后的本地构建与 AIRI `0.16.2` 桌面程序。

## 环境与边界

- Windows x64，AIRI `0.16.2`，通过 `winget` 的 `MoeruAI.AIRI` 包启动
- TurnLilt 仅绑定 `127.0.0.1:17866`，使用 AIRI 专用令牌和 `Origin: null`
- 使用已经校验的本地模型目录和公开 FLEURS 中文样本。没有打开系统麦克风，没有上传音频
- 桌面角色窗口已启动并可见。AIRI 的设置页自动化点击受到窗口缩放坐标差异影响，本轮没有替桌面端填写提供方或授予麦克风权限

## 结果

| 检查 | 结果 | 观测 |
| --- | --- | --- |
| `GET /v1/health` | 通过 | HTTP 200，`busy=false` |
| `GET /v1/models` | 通过 | 返回 `turnlilt` 与 `turnlilt-tts` |
| `POST /v1/audio/transcriptions` | 通过 | HTTP 200，单段本地样本约 6.94 s |
| `POST /v1/audio/speech` WAV | 通过 | HTTP 200，约 1.32 s，307244 字节 RIFF/WAVE |
| `POST /v1/audio/speech` PCM | 通过 | HTTP 200，约 7.94 s，76800 字节，24 kHz 单声道，格式为 `audio/pcm` |
| AIRI 原生 WebSocket 桥 | 通过 | Node 回归 4/4，包含替换快照、显式 finish、取消、打断回调 |

在独立 AIRI 实例的同一回环服务上又做了一次原生桥实测。Node 适配器回放 `barge15-noisy` 收到 5 个替换快照，其中 3 个是最终稿。直接用 AIRI 的 `playing=true` 信号回放 `barge01-noisy`，收到 1 次 `interrupt`。`barge15-noisy` 的非播放改口回放收到 2 个 draft，最终结果仍由最后一个替换快照给出。测试输出只保留事件计数和文本长度哈希。

TTS 第一次请求暴露了本机缺少 `sentencepiece` 的依赖缺口，补齐 `sentencepiece==0.2.3` 后再次请求通过。正式部署应把该依赖列入安装检查，不能把首次 503 当作模型失败。

PCM 请求是在重新启动服务后的冷启动中测得，WAV 数值来自已预热实例，不能直接当作格式间的延迟对比。

## 未覆盖

本记录不代表 AIRI 的真实麦克风、系统音频输出、播放队列或权限弹窗已经验收。下一次桌面验收应由用户在 AIRI 设置中选择本地转写与发声提供方，在看到系统麦克风授权提示后亲自确认，再复测自然打断和改口。
