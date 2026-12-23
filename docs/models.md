# 本地模型准备

TurnLilt 在 CPU 上运行五组固定权重。实时听写用 16 kHz 单声道 X-ASR 480 ms，独立复核用 Qwen3-ASR 1.7B TermFT Q8_0。Silero 6.3 检测语音活动，Smart Turn v3.2 结合声学上下文判断话轮是否结束。MOSS-TTS-Nano 生成 48 kHz 双声道语音。

设置环境变量 `TURNLILT_MODELS` 为模型目录的绝对路径。默认目录为 `~/.turnlilt/models`。下载和转换由使用者显式执行，运行时从选定目录读取，逐文件核对内置的 [SHA-256 清单](../src/turnlilt/backends/manifest.py)。目录可放在 Git 工作树之外。

```powershell
$env:TURNLILT_MODELS = Join-Path $env:USERPROFILE 'turnlilt-models'
python -m turnlilt.backends check xasr vad smart
python -m turnlilt.backends check
```

```bash
export TURNLILT_MODELS="$HOME/turnlilt-models"
python -m turnlilt.backends check xasr vad smart
python -m turnlilt.backends check
```

把已取得的文件放在以下相对路径，或使用下一节的本地导入命令。

```text
TURNLILT_MODELS/
  xasr/
    encoder.int8.onnx
    decoder.onnx
    joiner.int8.onnx
    tokens.txt
  term/
    term.gguf
  moss/
    browser_poc_manifest.json
    tokenizer.model
    moss_tts_prefill.onnx
    moss_tts_decode_step.onnx
    moss_tts_local_fixed_sampled_frame.onnx
    moss_tts_global_shared.data
    moss_tts_local_shared.data
    moss_audio_tokenizer_decode_step.onnx
    moss_audio_tokenizer_decode_shared.data
  silero.onnx
  smart-turn-v3.2-cpu.onnx
```

## 从公开来源准备文件

### X-ASR

取 2026-06-05 版 sherpa-onnx X-ASR 480 ms 中英标点 Transducer 的四个文件。可从逐文件镜像取得，也可解开 ModelScope 的 `sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05.tar.bz2`，其归档 SHA-256 为 `fa5f63d618e5a01526e275a358bb7772e403f84808a4769fba52cffd8160bf74`。四个文件分别用清单固定。 [X-ASR 上游](https://huggingface.co/GilgameshWind/X-ASR-zh-en) · [逐文件镜像](https://huggingface.co/lorneluo/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8-2026-06-05/tree/main) · [ModelScope 发布包](https://modelscope.cn/models/adaada88/sherpa-onnx-x-asr-480ms-streaming-zipformer-transducer-zh-en-punct-int8/files)

本地得到四个文件后执行 `python -m turnlilt.backends import xasr ./xasr-download`。TurnLilt 使用 Sherpa 的流式接口，中间结果由模型增量解码，语句结束时补一小段内存静音让解码器吐完，分段由话轮层决定。

### TermFT Q8_0

冻结构建使用本地生成的 `term.gguf`。转换需要以下两份公开输入。

| 输入 | 修订 | SHA-256 |
| --- | --- | --- |
| [MoYoYoTech TermFT 的 `model.safetensors`](https://huggingface.co/MoYoYoTech/Qwen3-ASR-1.7B-TermFT-MLX-8bit/blob/94a9881bc4d499309d47de4ba39b7cab47bde5f5/model.safetensors) | `94a9881bc4d499309d47de4ba39b7cab47bde5f5` | `316b22f82b49ee40f49b6a022ee954b9e3b98dacbc89bfebfa7508de78c09d00` |
| [Maxkuo 的 `Qwen3-ASR-1.7B-zh-TW-Q8_0.gguf`](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-GGUF/blob/f8c9aef94329e30f6c408a6d5c9255d83367a406/Qwen3-ASR-1.7B-zh-TW-Q8_0.gguf) | `f8c9aef94329e30f6c408a6d5c9255d83367a406` | `86376ba5f4d1ca8c9be23da31c9fd1c0f7ee2c2d8e3a74fe2e764d76a6aced80` |

模板从起始位置读取 5,978,907 字节，到张量目录结束，前缀 SHA-256 为 `13884ac5f45844da30915f86675582bfb294db2d219b2b5a3f94abdbb23f0ccb`。它提供架构、词表和张量布局。全部学习权重来自 TermFT，转换器按 MLX 分组规则反量化，再编码 GGML Q8_0，另外计算前端的梅尔滤波器和窗函数。转换器校验源文件、模板前缀和输出摘要。输入约 4.65 GB，另为输出准备约 2.19 GB 磁盘空间，按复制导入时再为目标文件留约 2.19 GB。 [转换源码](../src/turnlilt/backends/convert_termft.py)

```sh
python -m turnlilt.backends.convert_termft ./model.safetensors ./Qwen3-ASR-1.7B-zh-TW-Q8_0.gguf ./term.gguf
python -m turnlilt.backends import term ./term.gguf
python -m turnlilt.backends check term
```

预期输出为 2,185,031,008 字节，SHA-256 为 `74042770d9dec333f8d800d6c85139a2e2b97714014342353efafcc140ebda73`。转换采用与冻结版相同的算术和张量排列。出错时可检查同目录的 `term.gguf.partial`，处理后再用一个新的目标路径重跑。加 `--check-headers` 并省略输出参数，可用相同输入检查头部、张量布局、词表和转换算术。完整源文件摘要在转换时核验。

TermFT 模型卡标注 Apache-2.0，GGUF 模板模型卡标注 CC BY-SA 4.0。仓库提供离线转换器，使用者自行取得输入。若要再分发生成文件，应分别核查两份上游授权以及所用元数据的署名和再分发条件。 [TermFT 模型卡](https://huggingface.co/MoYoYoTech/Qwen3-ASR-1.7B-TermFT-MLX-8bit/tree/94a9881bc4d499309d47de4ba39b7cab47bde5f5) · [模板模型卡](https://huggingface.co/Maxkuo/Qwen3-ASR-1.7B-zh-TW-GGUF/tree/f8c9aef94329e30f6c408a6d5c9255d83367a406)

运行使用 PyPI 的 `transcribe-cpp==0.6.0`，由其依赖 `transcribe-cpp-native==0.6.0.*` 的入口点在安装环境中发现共享库。TurnLilt 校验原生版本并以 `backend="cpu"` 建立会话。原 Windows x64 的 wheel 分别为 `transcribe_cpp-0.6.0-py3-none-any.whl`（SHA-256 `332a5bd73a62b6d63d6b2f06e4b52d9b3c2322de3674ba34609e75947cfae6b1`）和 `transcribe_cpp_native-0.6.0-py3-none-win_amd64.whl`（SHA-256 `962831b15077339d2b2fbf3a70d8ade163e67941577f5ffbee3797e5a7d20d4f`）。同一子进程复用一次权重加载，每段接收最多 26 秒的 16 kHz 单声道 float32 PCM。 [transcribe.cpp 源码](https://github.com/handy-computer/transcribe.cpp) · [Python 包](https://pypi.org/project/transcribe-cpp/0.6.0/) · [原生运行库](https://pypi.org/project/transcribe-cpp-native/0.6.0/)

### MOSS-TTS-Nano

从官方 `MOSS-TTS-Nano-100M-ONNX` 的修订 `1a901c370ea95b087bb36ed0b6e227c51c9801ef` 取得目录树中前七个文件。从官方 `MOSS-Audio-Tokenizer-Nano-ONNX` 修订 `ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae` 取得最后两个文件。把九个文件置于同一目录，保持 ONNX 外部权重的文件名，再执行 `python -m turnlilt.backends import moss ./moss-download`。 [TTS 固定版](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M-ONNX/tree/1a901c370ea95b087bb36ed0b6e227c51c9801ef) · [音频解码器固定版](https://huggingface.co/OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano-ONNX/tree/ceff0d0749bfb3fa2d61149794ec6feef0d1e1ae)

适配器按官方四个 ONNX 图执行预填充、增量解码、采样和音频解码，从模型清单选用 Yuewen 预设。实际消费首个音频块时加载，也可显式调用 `prepare()` 预热，按顺序复用同一实例。`stream()` 输出小端 PCM16，`synthesize()` 返回内存中的 WAV，可用 Event 在生成块边界取消。

### Silero 和 Smart Turn

- **Silero VAD 6.3** 从 [PyPI 的 6.3 wheel](https://pypi.org/project/silero-vad/6.3/#files) 取 `silero_vad-6.3-py3-none-any.whl`，SHA-256 为 `4ac390372ab796e13051684f3f61bb87e2ee49ed947626285f4d55a19e6a3b90`。执行 `python -m turnlilt.backends silero ./silero_vad-6.3-py3-none-any.whl` 会验摘要，读取包内的 `silero_vad/data/silero_vad.onnx` 并导入为 `silero.onnx`。运行时由 Pipecat 的 ONNX 适配器处理每个 512 采样帧。
- **Smart Turn v3.2 CPU** 从固定版本获取 `smart-turn-v3.2-cpu.onnx`，修订 `f766f81d3cfdf7737ac64aad813d91bbfd56bf93`。执行 `python -m turnlilt.backends import smart ./smart-turn-v3.2-cpu.onnx` 后，启用端点判断时由 Pipecat 本地分析器读取。 [Smart Turn 固定版](https://huggingface.co/pipecat-ai/smart-turn-v3/blob/f766f81d3cfdf7737ac64aad813d91bbfd56bf93/smart-turn-v3.2-cpu.onnx)

## 本地导入与校验

已有权重可用 `python -m turnlilt.backends import <模型组> <本地路径>` 导入。X-ASR 和 MOSS 传目录，其余可直接传文件。命令逐文件核对原件，写入前验证目标内容，保留已有文件。原件和模型根在同一支持硬链接的卷时可加 `--hardlink` 减少磁盘占用。硬链接与原件共享内容，保留版本时应避免就地改文件。最后执行 `python -m turnlilt.backends check` 核完整五组。

本机基线是 Windows x64、Python 3.13、NumPy 2.3.5、Sherpa-ONNX 2.0.4、ONNX Runtime 1.32.0、SentencePiece 0.2.3 和 Pipecat 1.19.0。其他平台的安装取决于相应运行库的 wheel 或本地构建。用固定的中英文合成语句回读时，应分别记录 X-ASR 中间与最终文本、TermFT 独立结果、端点触发和 MOSS 音频格式。设备接入、现场听感及互动停播需要单独验证。
