# 验证与复现

本页验证接口、生命周期和适配器。评估效果请看[评测报告](../benchmarks/README.md)和[复现命令](../benchmarks/protocol.md)。仓库根目录可直接复算两张表，无需载入模型。

```sh
python -m benchmarks.summary benchmarks/results
python -m benchmarks.summary benchmarks/results --paired
```

[服务与资源表](../benchmarks/results/tables.md) · [同音频识别对照表](../benchmarks/results/paired.md)

## 不用下载模型的测试

在源码根目录使用独立环境，安装 `python -m pip install ".[test]"` 后执行。浏览器适配器的测试使用 Node.js 24 内置测试工具，无需 npm 包。

```sh
python -m pytest -q -m "not models"
node --test tests/test_sillytavern.mjs tests/test_extension_ui.mjs
```

默认跳过需要可选宿主源码和真实权重的用例。无权重测试仍需要 Python 运行依赖，部分测试会启动一次性回环端口和可撤销的本地测试子进程。测试不需要云端 API、麦克风或音箱。

| 范围 | 正例 | 反例 |
| --- | --- | --- |
| 模型目录与音频处理 | 验证固定清单、PCM 转换、分窗 | 散列不匹配、目录越界、异常重复文本 |
| Pipecat 管线 | 复核筛选、短附和、继续新句、复用进程 | 授权缺失、停播、旧复核晚到、阻塞子进程 |
| HTTP / WebSocket | 同源与显式许可、二进制音频、WAV | 错误来源、无令牌、奇数长度、超限和争用 |
| 演示服务 | 单次握手、准备、试听 | 断开、取消、过期结果和旧会话 |
| 酒馆适配器 | 录音结束后在输入框追加草稿 | 脚本点击、切换聊天、取消、迟到权限、隐藏页面 |
| VTuber 适配器 | 宿主异步转写、PCM 归一化、26 秒边界 | NaN、多声道、超长、撤销等待后结果丢弃 |

## 本地真实模型与宿主接口

准备五组模型和 `review,tts,test` 依赖。选择一段有明确语音的 16 kHz 单声道 16 位 PCM WAV，建议 2 到 5 秒，最多 20 秒。只使用允许用于测试的合成或公开样本。测试会把样本送给同机临时服务。宿主路径应指向可信的源码，测试会执行该 Python 文件。

```powershell
$env:TURNLILT_TEST_WAV = (Resolve-Path ./private/fixture.wav).Path
$env:TURNLILT_VTUBER_ASR_INTERFACE = (Resolve-Path ../Open-LLM-VTuber/src/open_llm_vtuber/asr/asr_interface.py).Path
python -m turnlilt.backends check
python -m pytest -q
node --test tests/test_sillytavern.mjs tests/test_extension_ui.mjs
```

- [test_models.py](../tests/test_models.py) 走本机 HTTP 和 WebSocket，要求独立复核返回非空结果、生成有效 48 kHz WAV、实时接口能出现分句、首遍和复核事件，并完成停止。
- [test_hosts.py](../tests/test_hosts.py) 使用宿主真实 ASR 接口类及 Node 中的酒馆客户端，传入相同的音频，验证共用 HTTP 服务返回相同的非空初稿。测试只替换酒馆端口为本机随机端口。
- [test_vtuber.py](../tests/test_vtuber.py) 在服务端注入替身以稳定重现取消时机。已经发出的整段识别可能在宿主取消后完成。禁止把迟到稿插入后续对话。
- [test_pipeline.py](../tests/test_pipeline.py) 使用可控识别分数和阻塞子进程，验证旧进程回收、新句先显示、下一会话重建。测试以启动信号同步，避免仅凭复核决策事件推断进程已启动。

## 发布前检查

构建工具可独立安装。建议在新环境安装生成的 wheel 后离开源码目录执行 `turnlilt --help` 和模型校验。源码分发包应含三种宿主的接入说明和实时基准，Python wheel 应含演示网页、工作线程脚本、后端与转换器。

```sh
python -m pip install build
python -m build
```

验证平台为 Windows x64、Python 3.13.11、Node.js 24、Open-LLM-VTuber 1.2.1 接口类。使用本机已有第三方依赖与固定模型。首版 wheel 在源码目录外安装到独立目标目录，禁用 pytest 的源码路径注入，40 项 Python 测试、9 项 Node 测试通过。加入基准套件后，用五组真实模型、宿主接口类和外置合成样本执行源码回归，65 项 Python 测试、9 项 Node 测试通过。两个适配器返回相同的非空初稿，只能证明这条样本的接口一致性。

新增双路评测后同一环境回归 74 项 Python、9 项 Node 测试通过。[裁音与双路调用测试](../tests/test_compare.py)用替身验证裁切、预热顺序和结果隐私。[报告测试](../tests/test_bench_runner.py)从归档计数复算两个表格，拒绝错配的音频清单和条目顺序。实际识别结果来自另外的模型评测。

已测公开真人录音片段。尚未做跨平台全新联网安装、现场开麦、扬声器回声、宿主完整 UI、游戏帧率或长时间稳定性验收。

### 现场复测建议

先测静音和环境噪声，再说一条带方向改口的中英混合句。播放期间分别尝试短附和、明确停止和新的长问题。检查短附和只恢复原音轨，停止后旧音轨和口型不再继续。切换聊天或隐藏窗口，确认设备立即关闭且草稿不会跨聊天返回。计时应区分起声到暂停信号、实际扬声器停声、停声到初稿、初稿到复核和聊天回复开始播放。性能结果应连同硬件、模型摘要、冷启动、独立样本数和负载条件记录。
