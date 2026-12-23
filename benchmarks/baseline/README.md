# 本地语音基准 v1

[看固定成绩](../results/baseline-v1/tables.md) · [服务事件与合成](../results/baseline-v1/service.json) · [输入签名](signature.py) · [公开配对统计](report.py)

问题是用户说完一句话之后，要等多久才能得到一份没有提前提交、内容也正确的稿件。固定的外部参照取 AIRI 桌面本地推荐路径、Open-LLM-VTuber 默认路径，内部参照为听澜 [ba25949](https://github.com/cherryMonth/TurnLilt/tree/ba259499cf0ed21cc9146b7e3915ef69406aaa61) 的 X-ASR。**三者均在本机关闭二次复核和 LLM 后处理。** 基准里的 AIRI 是它自带的本地路径。[把 AIRI 接到听澜](../../adapters/airi/README.md)会变成另一种配置。

## 如何读表

- **只对同一段音频计时。** 每 32 ms 送入 512 个实际采样，首尾补入可观察的前导和尾部静音。以标注话尾为零点，只有一个非空稿且在话尾后到达时进入单稿延迟统计。P50 取中位数，P95 取最近秩。比较新旧版本的速度差只用双方都有效的配对，报告有效数。
- **所有题都计质量。** 归一化后中文和混说按字、英文按词。多个稿按序拼接后评分，漏稿计删除。只有一份未提前的稿件且编辑数为零才算一次交对。发声检测、字幕、完整稿和播放控制分别计时，不能用首字替代终稿。
- **CPU 和内存看整段回放。** Windows x64，i9-14900KF，32 个逻辑处理器，32 GiB RAM。每个方案单独进程预热后以 1 倍速运行，进程树 CPU 时间除以实际墙钟和 32。RSS 每 250 ms 采样，可能低估瞬时峰值。各后端明确指定 CPU，独立显存没有可靠读数。两侧都不含完整宿主、浏览器、音频设备和云服务。
- **保留失败。** 句中停顿会拆稿，AIRI 和 OLVT 也有漏掉后半句的情况。真人 28 段中六条路径共同有效单稿只有 24 段。1.7B 最慢两句原测 12.95 和 10.70 秒，事后各复测一次为 5.15 和 4.46 秒。原测仍在分位数内。

## 固定输入

| 组别 | 取样和用途 |
| --- | --- |
| 真人 28 | [HumDial 固定修订](https://huggingface.co/datasets/ASLP-lab/HumDial-FDBench/tree/ed1770a6265ffe9f0e5cd999290936ccab43482b) 的 [56 份对话索引](humdial.txt)。每个语种和类别用第一份的首段、第二份的末段，各保留至多 120 ms 录音前后文。只在参考中去掉字面停顿标记。共 202 个中文字和 147 个英文词 |
| 扰动 14 | 每类的首个中文、第二个英文样本，复用 [disturb](../generate.py) 加入 12–18 dB 噪声、250–700 ms 停顿和 40–100 ms 失声。话尾相应后移。与原组共享来源 |
| 阴性 3 | 静音、白噪声和单脉冲。独立报告误出稿次数 |
| 游戏 16 | [pressure 固定序列](../cases.json) 中 12 句干净、4 句带扰动，含 11 句改口、撤销和转向。只考逐字转写，不推断游戏操作结果 |

前 45 条采用固定随机顺序。每个样本独立建会话，音频不接触麦克风、聊天模型或扬声器。另用原有 [WebSocket 回放](../streaming.py) 连发游戏序列，观察宿主正在播放时的暂停、恢复和打断事件。跨句测试与逐句识别分列。一次收音仍限制为 90 秒。

## 路径与资源

| 代号 | 声学和断句路径 | 额外文件 |
| --- | --- | --- |
| airi | [AIRI v0.16.2](https://github.com/moeru-ai/airi/blob/v0.16.2/packages/stage-ui/src/libs/voice/voice-activity-plugin.ts) 选择本地 [Sherpaw 0.3.0](https://github.com/moeru-ai/sherpaw/blob/v0.3.0/packages/xsai-transcription/src/session.ts) 的 1 线程 X-ASR。Silero 门限 0.60 / 0.18，至少 300 ms 人声，连续 1200 ms 静音后结束，不补尾部零样本 | 复用听澜 xasr，按 [AIRI 权重归档](https://huggingface.co/moeru-ai/sherpaw-x-asr-zh-en-480ms-int8/tree/d9ab70a45493b97ae76e08574fcbc5ad0c5d0039) 顺序核对摘要。`TURNLILT_AIRI_VAD` 指向 [Silero FP32](https://huggingface.co/onnx-community/silero-vad/blob/e71cae966052b992a7eca6b17738916ce0eca4ec/onnx/model.onnx) |
| olvt | [OLVT v1.2.1](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/3afa41014b4548a0842e9ee2f576f4b164b48886/config_templates/conf.default.yaml) 的 Python 识别类，4 线程 SenseVoice。按 [Web 前端](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber-Web/blob/3d57a9a0125a0ca13e5d096f7092e4e494ed389e/src/renderer/src/context/vad-context.tsx) 重放 V5，20 帧前置、35 帧收尾、至少 9 个正帧 | `TL_VT` 指向受信任的固定后端仓库，`TL_FRONT` 指向 [Web 构建](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber-Web/tree/06a659b114fff788cf0daaa86e484576db4975bf)。需 requests、tqdm 和下行的权重。只在此分支导入已核对摘要的宿主代码 |
| sv | 听澜的 Silero 6.3 和 Smart Turn v3.2，收到分段后用 SenseVoice INT8 4 线程识别 | `SV_ROOT` 指向含 model.int8.onnx、tokens.txt 的 [SenseVoice 目录](../protocol.md) |
| x | 听澜原生单人会话，X-ASR 480 ms，1088 ms 静音，语义判断可延长 128 ms。冻结数据使用 3 线程，重放使用当前安装的实现 | [准备本机模型](../../docs/models.md)并设置 `TURNLILT_MODELS` |
| m6 / m17 | 听澜同款断句，Qwen3-ASR 6 线程，分别替换主识别器。仅基准进程内有效 | `TURNLILT_QWEN_06B` 和 `TURNLILT_QWEN_17B` 分别指向 [0.6B](https://huggingface.co/mccma/sherpa-onnx-qwen3-asr-0.6B-q8-2026-12-11/tree/b1f0cd6f992d8ab43abac98980b0dcee7992e9a1)、[1.7B](https://huggingface.co/mccma/sherpa-onnx-qwen3-asr-1.7B-q8-2026-12-10/tree/f3a7b44c355ddfa4c2ecdd571e16a2bd7c127b24) 的 ONNX 目录 |

AIRI 和 OLVT 用原生 ONNX Runtime 重放，不含浏览器 WASM 和宿主传输。AIRI 初始未选服务时没有唯一的语音模型。这里关闭了语义裁决和文字改写。Qwen 采用[官方前缀回退策略](https://github.com/QwenLM/Qwen3-ASR/blob/main/qwen_asr/inference/qwen3_asr.py)的本机实现，每 2 秒重送累计音频，前两步不固定文本，之后回退 5 个词元，最后处理实际余块。直接保留生成的 token ID，官方实现会重新分词。未运行 vLLM，无跨块声学或 KV 缓存。[代码和校验摘要](weights.py)只使用本地已准备的文件。

## 复算与重放

从仓库根目录执行。只读已发布计数仅需 Python 3.11+ 标准库。

```powershell
python -m benchmarks.baseline.report
```

重放需安装项目的 bench 依赖并准备[完整合成语料](../protocol.md)，真人目录需包含索引对应的 test/ 下的 WAV 和 JSON。每个方案使用单独进程和新文件。示例只测当前听澜。

```powershell
$corpus = '../turnlilt-audio'
$public = '../humdial'
$out = "../run-$(Get-Date -Format yyyyMMdd-HHmmss)"
python -m benchmarks.baseline.replay x --corpus $corpus --humdial $public --output "$out/real.json"
python -m benchmarks.baseline.replay x --corpus $corpus --game --output "$out/game.json"
python -m benchmarks.baseline.report --candidate "$out/real.json" --game-candidate "$out/game.json"
python -m benchmarks.run stream --corpus $corpus --policy off --output "$out/stream.json"
python -m benchmarks.run long --corpus $corpus --output "$out/long.json"
python -m benchmarks.run tts --output "$out/tts.json"
```

如需单独比较某组，可以只提供其中一个候选参数。替换 x 为路径代号可重放其他方案。未签名匹配的本地合成语音可独立测量，不能与固定输入直接配对。运行会核对输入顺序、标注、参考和带留白的 PCM 摘要，并拒绝混入复核事件的结果。每次保留起声和完整稿分位、错误数、早交、无稿、拆稿、控制结果和资源，尤其检查带噪改口 barge15-noisy。

**验收边界**　服务回调不等于设备停声。完整 WAV 耗时不能推算首个可播包。长段吞吐绕过话轮控制，不证明能连续通话一小时。真实游戏负载、回声、物理停播、宿主回调过期与显存峰值仍需独立验证。
