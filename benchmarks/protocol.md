# 听澜评测协议

服务基准首发于 `95e6f0d`，另增同音频双路对照，两者均沿用 `0a63534` 的语音实现。归档结果使用 Windows x64、Python 3.13.11、i9-14900KF、32 个逻辑处理器、32 GiB RAM，模型均在 CPU 上推理。[服务基准](#复现)使用合成音频，[双路对照](#同音频双路对照)另含标注切好的公开录音。现场录放、回声、宿主 UI、对话首声和长时间稳定性需另行验证。 [结果导读](README.md) · [逐项结果](results/tables.md)

## 复现

从源码根目录执行。全套输入生成需要 Windows、本机 PowerShell、`System.Speech` 和下文列出的 SAPI 语音。已有外置语料时可跳过生成，其他平台的推理结果按该平台单列。依赖安装可使用软件源或预先准备的本地包。先按模型说明导入全部五组权重，命令中的 `../turnlilt-models` 指向实际模型目录。以下示例使用仓库外的环境、语料和结果目录。 [模型权重与摘要](../docs/models.md)

```powershell
py -3.13 -m venv ../turnlilt-bench-env
$benchPython = '../turnlilt-bench-env/Scripts/python.exe'
& $benchPython --version
& $benchPython -m pip install ".[bench,test]" "aiohttp==3.14.5" "psutil==7.2.2"
$env:TURNLILT_MODELS = (Resolve-Path ../turnlilt-models).Path
& $benchPython -m turnlilt.backends check

$corpus = '../turnlilt-audio'
$run = "../turnlilt-run-$(Get-Date -Format yyyyMMdd-HHmmss)"
& $benchPython -m benchmarks.generate --suite all --output $corpus
& $benchPython -m benchmarks.run tts --output "$run/tts.json"
& $benchPython -m benchmarks.run cancel --corpus $corpus --output "$run/cancel.json"
& $benchPython -m benchmarks.run long --corpus $corpus --output "$run/long.json"
& $benchPython -m benchmarks.run stream --corpus $corpus --policy auto --output "$run/stream.json"
& $benchPython -m benchmarks.run quality --corpus $corpus --policy off --output "$run/quality-off.json"
& $benchPython -m benchmarks.run quality --corpus $corpus --policy auto --output "$run/quality.json"
& $benchPython -m benchmarks.summary $run --output "$run/tables.md"
```

语料目录须新建或为空，结果文件须使用新路径。逐条检查退出码，再继续下一项。每个测量命令启动一个进程和一个新服务或解码器。只复算已发布的表格，可在源码根目录执行 `python -m benchmarks.summary benchmarks/results`，无需权重和 WAV。只检查语料生成约束，可对已生成的外置全量语料执行下列测试。 [运行器](run.py) · [表格生成器](summary.py) · [语料验证](../tests/test_fixtures.py)

```powershell
$env:TURNLILT_BENCHMARK_AUDIO = (Resolve-Path $corpus).Path
& $benchPython -m pytest -q tests/test_fixtures.py
```

只跑流式压力序列时，可改用 `python -m benchmarks.generate --suite pressure --output ../turnlilt-pressure`，然后将 `stream` 命令的 `--corpus` 指向该目录。生成器为 16 条入选文本各写两种版本，流式入口仍只读取固定的 16 份。压力子集与全量清单的摘要不同，完整汇总须使用同一全量清单。

单项所需权重可按入口校验。`long` 和关闭复核的 `quality` 用 `xasr`，打开复核加 `term`。`stream` 在此基础上使用 `vad`、`smart`，`cancel` 需要全部四组识别权重。`tts` 使用 `moss`。 [模型组和校验命令](../docs/models.md)

## 同音频双路对照

这是独立的整句识别实验。第一组采用 [HumDial-FDBench 公开录音](https://huggingface.co/datasets/ASLP-lab/HumDial-FDBench/tree/ed1770a6265ffe9f0e5cd999290936ccab43482b)，第二组用上节合成短句。两组均独立运行。语音入口与服务基准保持一致的权重和 CPU 设置。本次未控制后台任务和系统缓存。

1. **真人音频。** 取 `Humdial-Track2-Test.zip` 中[固定索引](humdial.txt)对应的 35 对 WAV 和 JSON，保留解压后的 `test/` 层级。每个场景 3 份中文和 2 份英文，覆盖追问、否定、复述、换题、等待、停顿、附和。按标注 `speech_segments` 顺序，起止秒数乘 16000 后向下取整，两侧各留 1920 个采样点，截到文件边界。共 39 段中文和 26 段英文，约 299 秒。`hd01-2` 表示索引首行的第二段。来自同一对话的片段相关。索引沿用本地选型子集，未随机抽样。没有把标注句尾的优势计作自动断句能力。导入时只在 HumDial 参考文本里把字面标记 `[break]` 换成一个空格，再计算清单摘要和参考单元。普通单词 `break`、模型输出和其他数据集保持原样。只有标记的空参考会被拒绝。[原报告计分勘误](README.md#humdial-计分勘误)
2. **合成音频。** 同一份 84 条清单，按清单顺序取不超过 26 秒的 72 份短音频。与 `quality.json` 的 72 次成功请求逐个核对。两组清单都包含逐段 PCM 摘要和参考文字，用有序列表的规范 JSON 计算 `corpus_sha256`。两路只复用清单和音频，各自独立返回结果。
3. **识别入口。** 一路为听澜 `LocalVoice.transcribe`，X-ASR 480 ms INT8，3 线程，复核关闭。另一路实际调用 [Open-LLM-VTuber 1.2.1 的 ASR 类](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/3afa41014b4548a0842e9ee2f576f4b164b48886/src/open_llm_vtuber/asr/sherpa_onnx_asr.py)，按[模板](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/3afa41014b4548a0842e9ee2f576f4b164b48886/config_templates/conf.default.yaml)使用 SenseVoice INT8、4 线程、ITN 开启。两者共用 sherpa-onnx 2.0.4。实测使用本地 2024-07-17 版 INT8 权重。模型、词表和被导入的宿主源码须与[固定摘要](compare.py)相符。仅用可信源码，脚本会在当前解释器执行外部 ASR 模块。
4. **时钟与顺序。** 同一进程分别用第一条符合条件的音频预热一次，预热计时剔除，正式测量仍含该条。每条两路串行处理，先跑的一路按「听澜、VTuber、VTuber、听澜」循环。计时从各自异步入口到取得文本，听澜收 PCM16 字节并在内部转换、计算分数，另一侧收预转换的 float32 数组。加载、评分和文件读取排除。两路入口成本与线程数不同，这是现有配置对照。P50 取中位数，P95 取最近秩。输入输出无网络往返或宿主前端。
5. **按需复核。** 同一批输入另起进程跑 HTTP `quality --policy auto`。上报整批候选覆盖、热请求分组延迟、候选子集配对编辑数以及首遍与进程内对照不一致的段数。对照汇总要求清单摘要、有效条数、顺序、语言、变体和参考单元一致。中途失败应保留报错，不能只选成功子集拼表。

沿用上节的 `$benchPython`、`$corpus`、`$run` 和 `quality.json`。先在本地准备宿主 v1.2.1 源码、包含 `model.int8.onnx` 和 `tokens.txt` 的权重目录、以及上述数据集。对照脚本只读本地文件。使用已有发布结果时，只需最后的复算命令，并将 `$run` 换成 `benchmarks/results`。

```powershell
& $benchPython -m pip install "requests==2.34.2" "loguru==0.7.3" "tqdm==4.70.2"
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
$vt = '../Open-LLM-VTuber'
$sv = '../sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17'
$hd = '../Humdial-Track2-Test'
& $benchPython -m benchmarks.compare --vtuber $vt --weights $sv --corpus $corpus --output "$run/paired-synthetic.json"
& $benchPython -m benchmarks.compare --vtuber $vt --weights $sv --humdial $hd --output "$run/paired-humdial.json"
& $benchPython -m benchmarks.run quality --humdial $hd --policy auto --output "$run/humdial-review.json"
& $benchPython -m benchmarks.summary $run --paired
```

本机已有的真人样本按文件名摘要缓存。测量时用索引映射到相同的 WAV 和 JSON，无需重新解压。发布命令直接读取解压目录。合成对照首次通过进程内调用运行，再用上述命令换一个输出名 `paired-synthetic-repeat.json` 复跑。首轮和复跑分列。首轮摘要与行顺序不变，计时随负载有波动。

[双路结果](results/paired.md) · [真实语音复核](results/humdial-review.json) · [配对和异常检查](../tests/test_compare.py) · [汇总完整性测试](../tests/test_bench_runner.py)

## 合成语料和标注

42 条固定的中英合成文本含 24 条打断、6 条附和、6 条口头静音请求和 6 条长口述。静音请求本身有语音。语种分布为 26 条中文、7 条英文、9 条混说。中文使用 Microsoft Huihui Desktop、Microsoft Kangkang、Microsoft Yaoyao，英文使用 Microsoft Zira Desktop。带切换标记的混说片段可换声线。用语和文本曾用于开发，样本口音、说话人和声学条件覆盖有限。两种版本及多次运行共用原文本，不能按独立真人样本累计。 [固定文本、语速和回放顺序](cases.json) · [SAPI 渲染](voices.ps1)

每条生成干净与扰动 WAV，合计 84 份 16 kHz 单声道 PCM16LE。扰动使用固定种子和源序号，加入风声、点击、提示音以及 12、15 或 18 dB 的目标混合信噪比，再加入缺样。短句插入 250、450 或 700 ms 句中停顿，长句有三处固定停顿。起声和停声是干净音频上连续两个 10 ms 帧超过 RMS 阈值时得到的首尾边界，扰动版再按插入的停顿平移时间轴。标注是自动代理，声线和 SAPI 版本变化会改变 PCM 与时间点。运行器在计时前读完整语料，验证路径、格式、每段最长 80 秒、标注范围和 PCM 摘要。报告保存有顺序的清单摘要，做配对比较前应核对摘要一致。 [生成和标注算法](generate.py) · [加载与校验](run.py)

## 各项指标的起止时钟

| 项目 | 计时和分母 |
| --- | --- |
| 整句 `quality` | 从 HTTP `/v1/transcribe` 调用到读完响应并解析 JSON，使用客户端单调时钟。宿主已给定整句，句尾等待从计时起点前排除。RTF = 请求耗时 / 输入 PCM 时长。首个实际请求单列，后续成功请求计算 P50/P95，采用线性插值，期间第一次触发复核的实际耗时仍计入。72 条短句测量，原证另外 12 条超出 26 秒上限并标记跳过。 |
| 长口述 `long` | 同一个 X-ASR 模型逐文件新建流，按每块最多 512 样本尽快解码，计时从创建流到最终清空解码器。模型加载单列，文本计分在计时外。样本为 6 条长文本的 12 份音频。整体 RTF = 解码总时长 / 音频总时长。该项测离线吞吐，实时 VAD、语义断句和复核的观测来自短句流式测试。 |
| 流式 `stream` | 用同一已鉴权 WS 连接分组开启 90 秒内的会话，加载也占预算。固定使用单人手动授权、1088 ms 端点、语义断句和 `natural` 打断。固定 12 份干净、4 份扰动，按 1 倍速每次发最多 512 样本（32 ms），每份文件额外前补 320 ms、后补 1810 ms。预留 8 秒收尾和 2 秒停止预算，实际排空最多 32 秒且受会话截止约束。归档这次分成两组，其他机器按实际启动耗时分组。 |
| 取消 `cancel` | 仅 `barge07-clean`，前补 320 ms、后补 2000 ms，按 1 倍速送入。使用 `always`，收到复核选择、确认原生进程已接收音频且约 250 ms 后仍在途，才发送 `stop`。停止延迟从发送前的客户端时间到 `stopped`，重开延迟从同一时间到 `listen`。重开用 `off` 并观察 500 ms，计时范围止于可重新听写。 |
| 合成 `tts` | 对 6 条固定文本逐一调用 HTTP `/v1/speech`，从发起请求到读完整个 WAV 响应体。检查 WAV 头的 48 kHz、双声道、16 位和非空帧数，RTF = 请求耗时 / WAV 帧数所给时长。第一条含模型加载，后 5 条报告中位耗时和中位 RTF。各条文本不同，冷、热结果各自保留。 |

[整句实现](quality.py) · [长口述和合成实现](run.py) · [流式实现](streaming.py) · [取消实现](cancel.py)

### 流式归属和有效分母

- 从每组开始回放时启动客户端单调时钟。事件到达时间减去计划 PCM 时间轴上标注的起声或停声时间，得到对应延迟。首段文字取首个非空 `preview`、`live` 或 `draft`，常规首段只取 `live`。停声到初稿需要单一非空 `draft` 且没有提前截断信号。初稿到复核用两个到达时间之差。起声到暂停、到确认打断分别观察 `authorized` 与唯一 `interrupt` 信号。各分布报告自己的有效 `n`，P50 取中位数，P95 取排序后的最近秩 `ceil(0.95 × n)`。
- 在每组内用 `authorized` 到达时的**已提交音频游标**匹配唯一的标注语音窗口，范围起声前最多 96 ms 到停声后最多 350 ms，并受该文件回放边界约束。后续事件按组和 turn 归回该段。拥塞时，客户端游标和服务端分析位置会偏离，保留无归属、歧义和发包时差。拆成多段、无授权、提前截断、空稿、重复或缺项分别记录。这里的初稿只表示分段和最终稿信号符合规则。WER 与 CER 在独立整句输入上计算，无法为流式文本计分。
- 每份回放先发 `bot.playing=true`。附和预期唯一 `short-final`，其余预期唯一 `interrupt`。缺失或冲突按结果归类，多段和无归属保留为不可评。提前截断排除该条的初稿等待，其他指标按各自条件判断。报告已安排、已开始、正确、错误、不可评及无归属的数目。仅有 `stopped` 回执时还须检查 `drained` 和各事件是否齐备。 [逐事件原证](results/stream.json)

### 文本与复核

WER/CER 用替换、删除和插入总数除以参考词数或字符数，以同类参考单元微平均。NFKC 后折叠大小写，英文按词计并保留词中的撇号，中文和混说按字符计。两数字之间的点或逗号保留，数字词与阿拉伯数字分别计。空转写按删除计。空参考在质量 JSON 中单列插入和误触发，不进 WER/CER 分母。当前公开清单的参考均非空。交叉表也排除空参考对应的编辑数。 [评分源码](quality.py) · [表格源码](summary.py)

`off` 只出初稿。`auto` 用初稿 token 的最低分，低于或等于约 0.42748 或分数不可用时尝试独立复核。`always` 对每个可复核段尝试。原始 token 分数可供定位，不能当作真实正确率。复核覆盖以成功转写为分母，仅在同一批非空候选上对照初稿和复核错误率。保留跳过、不可用及编辑数变好、变差、持平，始终分别计分。 [整句策略](../src/turnlilt/api.py) · [流式策略](../src/turnlilt/binding.py)

## 公平比较、失败与发布

- 固定入口、语料摘要、样本顺序与分组条件、PCM 预处理、模型和依赖版本、复核与端点策略。对照同一台机器、CPU 线程数与后台负载，记录电源状态、并行任务及运行顺序。运行器将 OMP、OpenBLAS、MKL 的线程环境变量设为 1，推理线程数仍由各后端设定。每组独立进程并单列首次请求，系统文件缓存保持为实际状态。重复运行保留全部结果及失败，公布有效分母和范围。
- 资源从语料预载后到进程内任务清理完毕，用 psutil 约每 250 ms 采样本机进程树。CPU 占比为累计 CPU 秒 / 墙钟秒 / 逻辑处理器数。RSS 为各进程驻留集相加，包含同进程测试客户端、服务和复核子进程，可能重复计共享页或漏短峰。退出进程的最后一段 CPU 时间也可能缺失。显存字段 `null` 表示缺测。 [采样实现](run.py)
- 校验、鉴权或运行失败须保留退出状态或结果中的失败字段。HTTP 错误与超长跳过分开。流式需核对分组结束、可评数、迟到和缺失事件。取消试验须实际确认在途、回执时进程已回收、观察窗口内未返回旧稿。条件缺失则保留为未证或失败。汇总表只在完整同源报告到齐后生成，表格成功不能替代逐项验收。
- 使用合成音频或有使用权的公开语料。只分享匿名用例 ID、数值、事件种类与版本摘要。WAV、含参考文本和路径的语料清单、用户录音、识别原文、会话令牌、日志及本机路径在发布前排除。 [隐私边界](../docs/privacy.md)

[历史 V05](results/historical-v05.json) 可查看旧原型的十分钟模拟负载摘要。旧语料和负载程序没有随当前仓库发布，且公开生成条件已变化。以上命令复现的是独立版的负载设定和口径，历史结果保留独立基线。
