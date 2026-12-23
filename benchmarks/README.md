# 听澜基准测试

[独立版汇总表](results/tables.md) · [实时逐事件](results/stream.json) · [整句初稿](results/quality-off.json) · [按需复核](results/quality.json) · [长口述](results/long.json) · [复核取消](results/cancel.json) · [合成](results/tts.json) · [历史模拟负载](results/historical-v05.json)

实测对象为 TurnLilt 0.1.0 的 `0a63534` 语音代码。基准与测量脚本在后一个提交中加入，未改变推理实现。Windows x64、i9-14900KF、32 个逻辑处理器、32 GiB RAM、RTX 4080 SUPER。模型均用 CPU。每项单独启动进程，按本机进程树采样。这里没有同时运行游戏模拟器，机器的其他后台活动未固定。

## 先看结果

- **交谈时延**　按原速送入 16 句，15 句得到单一完整初稿，停声后等待中位 1.336 秒，P95 为 1.409 秒。起声到第一段文字中位 699 ms。额外复核有 12 个可配对样本，初稿到复核中位 1.771 秒。这个速度尚不能保证对方说完后 1 秒内听到回复。
- **打断和附和**　模拟播放期间，12 次确认打断和 3 次短附和符合预期。起声到可逆暂停信号中位 272.5 ms，到确认丢弃旧播放中位 2.403 秒。另有 1 句误切，无法按整句评分。测试不操作扬声器。
- **录完一句再转写**　同一组 72 条短录音，分别关掉和开启按需复核。各自排除首次请求后，HTTP 完整返回的中位用时为 310 ms 和 1540 ms。这个入口已由宿主决定句尾，不包含等说完的时间。
- **识别质量**　短句中，22 条干净中文的初稿 CER 为 3.40%，8 条干净混说为 8.20%。6 条干净英文共 45 个词，未出现词错误。含停顿、噪声和缺样时，各组分别为 2.64%、9.02% 和 4.44%。样本小，噪声版偶然分数更好不能证明噪声有益。
- **复核取舍**　72 条中有 46 条返回复核稿，其中 14 条编辑错误减少、28 条持平、4 条增加。仅在有复核稿的相同样本内比较，中英混说与中文的合计字符错误率从 7.00% 降到 4.00%，英文词错误率从 3.08% 降到 0%。不能据此自动替换全部初稿。
- **长口述**　6 条独立长稿的干净版与扰动版共 757.46 秒。使用同一个 X-ASR 模型逐包尽快解码，耗时合计 55.97 秒，整体 RTF 约 0.074。该项不经过 VAD，不能推断实时长通话断句成功率。
- **复核取消**　确认复核子进程已接收音频且仍在计算，发送停止后 52.44 ms 收到回执，进程已回收，98.26 ms 后可重新听写。一次观测，重开时关闭复核，不含下一次重新加载权重。
- **发声**　首个完整 WAV 用时 9.38 秒，后续五次中位 2.91 秒。热运行 RTF 中位 1.2185，超过了生成音频自身的时长。当前 API 等整份 WAV 返回，不支持分块首包、请求号或逐块取消确认。
- **资源**　流式回放进程树平均占整机 CPU 的 15.98%，RSS 采样峰值 2954.9 MiB。整句关闭复核时 RSS 峰值 387.2 MiB，按需复核时 2880.8 MiB。语音进程的独立显存用量未测得，保留为 `null`。

### 需要保留的反例

[barge15-noisy](results/stream.json) 对应「别说 left 了，快改成 right flank」。已送入的音频还没到标注句尾，第一段就提交了初稿，随后同一条输入内又出现第二段。报告把它记为 `split` 和提前截断，并排除在完整初稿时延和单次播放控制判定之外。其他 15 条的计时不代表 16 条全部通过。

整句复核中，`barge07-noisy`、`barge14-noisy`、`barge15-clean`、`barge18-clean` 比各自初稿的编辑错误更多。结果文件保留每条计数和分母。测试不会根据参考答案挑选较好的一稿返回。

## 如何重跑

从源码根目录执行，使用独立 Python 环境。安装依赖需要软件源。五组权重按[模型准备](../docs/models.md)放在仓库外。各测量入口只用本机推理和回环服务，合成的测试音频不会播放。请准备空的外置语料目录及新的结果目录，避免覆盖原件。

```powershell
python -m pip install ".[bench,test]"
python -m turnlilt.backends check
python benchmarks/generate.py --output ../turnlilt-audio
python -m benchmarks.run quality --corpus ../turnlilt-audio --policy off --output ../turnlilt-run/quality-off.json
python -m benchmarks.run quality --corpus ../turnlilt-audio --policy auto --output ../turnlilt-run/quality.json
python -m benchmarks.run long --corpus ../turnlilt-audio --output ../turnlilt-run/long.json
python -m benchmarks.run stream --corpus ../turnlilt-audio --policy auto --output ../turnlilt-run/stream.json
python -m benchmarks.run cancel --corpus ../turnlilt-audio --output ../turnlilt-run/cancel.json
python -m benchmarks.run tts --output ../turnlilt-run/tts.json
python -m benchmarks.summary ../turnlilt-run --output ../turnlilt-run/tables.md
```

只查看现有报告时，执行 `python -m benchmarks.summary benchmarks/results`。无需权重。运行 `python -m pytest -q -m "not models"` 检查生成器、评分函数和流式错配。要核对外置语料，在测试前设置 `TURNLILT_BENCHMARK_AUDIO` 为外置语料目录。试跑 16 句时生成命令可加 `--suite pressure`，再单跑 stream。完整对照必须使用同一套全量样本。

### 样本与标注

[固定文本与播放顺序](cases.json) 有 24 条打断、6 条短附和、6 条静音请求和 6 条长口述。静音请求是说出「别说话」等句子，并非无声录音。离线 [Windows SAPI 渲染](voices.ps1) 使用 Microsoft Huihui Desktop、Microsoft Kangkang、Microsoft Yaoyao 和 Microsoft Zira Desktop。生成器需要这些语音和可用的 System.Speech。其他系统可读取在 Windows 上生成的外置目录。音色版本差异会影响 PCM。

[生成器](generate.py) 对每条源录音制作干净、扰动两个版本，共 84 个 WAV、997.98 秒。固定种子为 2026122307 加源序号。扰动包括连续风声、键盘点击、提示音、12/15/18 dB 目标信噪比、句中插入停顿以及部分缺样。短句插入 250/450/700 ms 的停顿并丢失 40/60/100 ms 信号。长稿分三处插入 320/850/1600 ms 停顿和三处 40/80/160 ms 缺样。每条从干净音频标出起声与停声，插入停顿后映射时间轴。运行器在计时前按清单核对 PCM SHA-256。

本组语音来自合成器，以往用于开发和选型，不能充当独立真人测试集。重复跑不同策略、干净和带噪版本都不增加独立文本数。提交的结果只带用例标识、数值、事件和环境版本。请勿把真实用户音频、个人文本、路径、令牌或运行日志放进公开结果。

### 计分和边界

| 入口 | 口径 |
| --- | --- |
| [quality](quality.py) | HTTP `/v1/transcribe` 逐条计时到读完响应。排除首个请求，后续首次触发复核仍按实际耗时计。超过 26 秒的 12 条明确跳过，交由 long 单独测。P95 用相邻顺序统计量线性插值 |
| [long](run.py) | 16 kHz 单声道 PCM16LE，每 512 采样一次送入 X-ASR，一个文件只在末尾清空一次解码器。加载时间单列，参考文本评分在计时外 |
| [stream](streaming.py) | `/v1/stream` 逐包按 1 倍速提交，32 ms 一包，句前后分别补 320 和 1810 ms。16 句含 4 条扰动，按 90 秒上限和收尾预算分两组。P95 取最近秩，小样本下等于最大值 |
| [cancel](cancel.py) | 原生复核收到音频后等待约 250 ms 再停止，重开同一连接观察 500 ms。未能确认在途计算时直接报错 |
| [tts](run.py) | `/v1/speech` 传入六条固定短句，计时到完整 WAV 到达。校验 48 kHz 双声道格式，首个请求包含冷加载，不评主观听感 |

CER 和 WER 按替换、删除、插入的编辑总数除以参考单元总数，不对每句百分比做算术平均。文本经 NFKC 和大小写折叠。中文及混说按字符计，英文按词计。保留数字写法，数字之间的小数点或逗号也保留，不把数字词和阿拉伯数字做等价转换。RTF 为处理时长除以音频时长，越低越快。

流式的 `authorized` 表示允许暂停的起声信号，`interrupt` 表示确定丢弃旧播放。每条开始前发 `bot.playing=true`，不会真正播放音频。用收到授权事件时已提交的 PCM 游标匹配语音窗口，后续事件按组号和 turn 归属。过早结束、漏检、多切及无法归属的事件单列。若服务器极度积压，事件可能跨过下一样本的起声窗口，当前协议没有服务端原始帧偏移可供完全消歧。Pipecat 会提示 1088 ms 停顿和其默认时延假设不一致，报告采用客户端实际单调时钟，不使用框架估算。

单连接每次收音最多 90 秒。分组回放不能验证跨 90 秒的改口或一小时连续会话。迟到复核只归回原段，宿主应按 [API v1 的生命周期](../docs/api.md)处理。停止与重开之间不允许旧稿再次触发提交。

资源用 psutil 约每 250 ms 采一次进程树，包含同进程的测试客户端、服务器、推理和复核子进程。CPU 比例按累计处理器时间除以墙钟时间和逻辑处理器数，退出进程最后一小段可能漏计。RSS 是各进程驻留集之和，可能重复计共享页，也会漏掉短峰。内存预载样本后才开始计时。单项的持续时间包含启动和清理。

## 旧版十分钟模拟负载

[历史 V05 摘要](results/historical-v05.json) 独立保留在抽离前的原型数据区。使用低优先级 CPU 向量计算、CUDA 矩阵乘和约 4 GiB 占位显存模拟游戏负载，另并行合成 14 份 WAV。前三次尝试触发资源保护，之后调低 CPU 负载并加强保护检查才完成。

同一套 16 句录音分 7 轮回放，累计音频 607.74 秒。112 份初稿、84 份复核、91 次确认打断、21 次附和。停声到初稿 P50 为 1360.22 ms，P95 为 1451.95 ms。通话期语音进程树平均占整机 CPU 的 17.07%，平均 RSS 3766.97 MiB。整卡已用显存平均 6988 MiB，无法分离语音进程显存。没有运行真实游戏。

该历史摘要只供参考，不纳入独立版汇总。它包含原统计文件摘要和逐轮指标，未附旧实验环境与负载生成器。公开生成器替换了部分称呼和扰动，不能拿两个版本直接计算提速比例。
