# 听澜架构设计

**设计问题**　角色在讲解路线，用户说「嗯」时要让一下再接着说，说「等一下」时要停住，说「往左……不，往右」时又要把改口听完。判断「有人开始说话」「可以结束上一段播报」「可以把这一句交给聊天模型」需要不同的证据。

听澜把前两项作为独立信号交给宿主，第三项由宿主结合聊天上下文和用户意愿决定。下文对应 0.1.0 的默认单人模式。[API v1](api.md) · [数据边界](privacy.md) · [实测与反例](../benchmarks/README.md)

## 谁负责什么

选用 [Pipecat 的帧处理管线](https://docs.pipecat.ai/pipecat/learn/pipeline) 组织实时音频。听澜适配本地模型并把帧转换为宿主能处理的事件。宿主握有收音许可和播放位置，只有它可以撤销或恢复一段真实输出。

```mermaid
flowchart LR
    User["用户"] <-->|麦克风与扬声器| Host["宿主或演示页<br/>授权、聊天、播放"]
    Host <-->|宿主决定何时调用| Chat["对话模型、角色和记录"]
    subgraph Local["本机听澜进程"]
        Entry["aiohttp 回环服务"]
        Clip["整句转写与 WAV 请求"]
        Stream["Pipecat 实时管线"]
        Entry -->|"HTTP"| Clip
        Entry -->|"WebSocket"| Stream
        CPU["CPU 模型<br/>X-ASR、Silero、Smart Turn、MOSS-TTS"]
        Clip --> CPU
        Stream --> CPU
    end
    Host -->|PCM、控制消息或合成文字| Entry
    Entry -->|转写、播放信号或 WAV| Host
    Review["本机 TermFT 复核子进程"]
    CPU -.->|"读取只读权重"| Weights["外置模型目录"]
    Clip <-->|匿名管道| Review
    Stream <-->|匿名管道| Review
    Review -.->|"读取只读权重"| Weights
```

### 组件与并发

| 执行位置 | 所有权和交接 |
| --- | --- |
| 宿主或浏览器 | 管理录音、提交和音轨标识。演示页的 AudioWorklet 发送 16 kHz 单声道 PCM16LE，每 512 个采样点一包，约 32 ms。 [采集](../src/turnlilt/demo/web/capture.js) · [分包](../src/turnlilt/demo/web/pcm-tap.js) |
| aiohttp 事件循环 | 持有已认证连接、当前收音尝试和回调。普通服务中，一个推理 HTTP 请求或一整条已认证的实时连接占用同一个槽位，即使连接暂未收音。转入实时连接前释放闲置的整句模型。 [服务入口](../src/turnlilt/server.py) · [连接生命周期](../src/turnlilt/stream.py) |
| AIRI 专用服务 | 本地转写与合成各使用一个独立后端，按需加载对应模型。合成时允许提交一段新录音。同一方向的第二个请求返回 409。调用方注入单个共享后端时仍然串行处理。[接入说明](../adapters/airi/README.md) |
| Pipecat 异步任务 | `PipelineWorker` 接收帧，负责音频分段、转写帧流转、话轮处理和逐段复核队列。每次收音有独立的会话和从 1 起算的 `turn`。听澜把回调绑到触发它的会话和话轮。 [会话](../src/turnlilt/engine.py) · [处理器接线](../src/turnlilt/binding.py) |
| 工作线程与独立子进程 | 模型预热、主识别、复核调用和合成中的阻塞工作通过 `asyncio.to_thread` 等方式交给工作线程。每个整句后端内部串行，实时主识别与逐段复核可以重叠。实时 X-ASR 按 32 ms 包处理，给主识别器配置 1 个推理线程。AIRI 等宿主一次送入完整录音，整句后端保留 3 个推理线程。两者都不限制宿主或其他模型的总线程数。[线程数对照](../benchmarks/results/stream-threads/README.md)独立复核子进程通过匿名管道串行接收浮点采样、返回 UTF-8 文本，可单独终止和回收。 [整句后端](../src/turnlilt/api.py) · [复核进程](../src/turnlilt/review_worker.py) |

通用服务使用 `/v1/stream`，演示页经自己的本地入口使用同一套 `Connection`。已分段接口使用 `/v1/transcribe` 或进程内 `VoiceBackend`。要换整句实现，可注入新的 `VoiceBackend`。要换实时识别器，还须适配增量解码、句末收尾和分数，并复验话轮和停止路径。 [服务入口](../src/turnlilt/server.py) · [演示入口](../src/turnlilt/demo/server.py) · [接口契约](api.md)

## 一次插话的时间线

下面是播放期间一次短附和的典型路径，假定复核关闭。箭头表示协议事件，音轨操作在宿主本地完成。其他语句可能在成稿前就触发打断。

```mermaid
sequenceDiagram
    participant H as 宿主与播放器
    participant S as 听澜实时服务
    H->>S: auth
    S-->>H: ready
    H->>S: start，已获单人收音许可
    S-->>H: listen
    H->>S: bot，playing=true
    H->>S: 持续提供语音和静音 PCM
    S-->>H: authorized，turn=1
    H->>H: 暂停音轨并保留位置
    S-->>H: draft，turn=1，嗯
    S-->>H: short-final，turn=1
    H->>H: 音轨仍有效，原位置续播
```

1. **先连接，再开始收音。** 来源和目标地址校验失败时拒绝请求。WebSocket 鉴权通过后启动首遍模型加载并发 `ready`，此时仅表示已接收连接。宿主取得单人收音许可后发 `start`，也可先以相同参数 `prepare → prepared`。只有收到 `listen` 才送 PCM。准备或启动失败会发 `error`。未就绪送包、非法参数或包长度不合法会停止当前尝试并报错。 [服务入口](../src/turnlilt/server.py) · [启动与送包](../src/turnlilt/stream.py)
2. **检测起声，让出话头。** Silero 的起声窗口约 96 ms，识别入口保留 480 ms 前置音频。宿主开始播放时先报告 `bot: playing=true`。自然模式收到 `authorized(turn)` 时暂停对应音轨并记住暂停位置，继续收音并保留逻辑播放标记。VAD 只能判断人声活动，单人授权和设备控制仍在宿主。 [人声入口](../src/turnlilt/engine.py) · [演示暂停逻辑](../src/turnlilt/demo/web/ui.js)
3. **展示字幕，等待改口。** X-ASR 中英在线模型增量输出 `live`。尚无普通中间稿且复核队列无待处理段时，可信前缀可由独立短流产生展示用 `preview`。例如刚听到「走左边」时先显示字幕。后半句「不，改走右边」到了再按完整初稿决定是否提交。只有主识别帧参与插话规则，预览和复核结果留在展示层。 [首遍与预览](../src/turnlilt/binding.py) · [模型适配](../src/turnlilt/backends/asr.py)
4. **断句，出初稿，再决定复核。** 默认 VAD 静音参数为 1088 ms，Smart Turn v3.2 的附加停止等待配置为 128 ms。实际边界还受模型判定、帧和调度影响。X-ASR 在内存中补零完成收尾，有文字时先发 `draft`。开启复核时，发布 `decision` 后，选中的音频段才送入独立复核队列。默认按最低已输出单元分数触发，阈值约 0.4275，缺分或分数不可用也复核。它衡量已输出单元，漏词可能没有对应低分。 [断句与复核选择](../src/turnlilt/binding.py) · [收尾解码](../src/turnlilt/backends/asr.py)
5. **复核可以晚到。** 第二遍重新识别同段音频，`review(turn)` 回填原来的行，为空表示无可用候选。新句可先出初稿，旧句继续排队或解码。宿主分别保留两稿，数字、否定词或方向有冲突时可让用户确认。`segment-stop` 是识别段边界，`end` 是话轮边界，跨分支事件可交错。判定是否提交、续播或结束时，分别等待所需事件并核对连接、收音尝试、`turn` 与音轨标识。 [帧过滤与回填](../src/turnlilt/engine.py) · [事件契约](api.md)

### 暂停、续播与确认打断

```mermaid
stateDiagram-v2
    [*] --> Playing
    Playing --> Paused: authorized 命中当前音轨
    Paused --> Playing: short-final 且暂停音轨仍有效
    Paused --> Held: hold-final 或 empty-final
    Held --> Playing: 用户手动续播
    Paused --> Discarded: interrupt
    Playing --> Discarded: interrupt 或停止
    Paused --> Discarded: 停止或切换会话
    Held --> Discarded: 停止或切换会话
    Discarded --> [*]
```

自然模式用主识别的词数规则确认较长插话。完整识别为「停」这类明确指令也可以确认打断。「嗯」这类短附和可产生 `short-final` 并恢复同一音轨。「嗯，不」这类短改口或没听清的片段可能保持暂停，等用户手动决定。确认 `interrupt` 后，宿主丢弃对应音轨，同时使该轮生成、待播队列和口型失效。`voice` 模式起声即确认，适合更看重立即打断的场合，也更易被短反馈或噪声触发。 [起始策略与回调归属](../src/turnlilt/binding.py) · [演示播放状态](../src/turnlilt/demo/web/ui.js)

### 停止与重新开始

`stop` 是撤销。连接先清除当前尝试，会话随后关闭并取消 Pipecat 任务。复核工作会在取锁前后和分段解码之间校验会话归属。若正在复核旧会话，立即终止其子进程并等待回收，下次复核重新装载。旧尝试的回调被过滤，宿主还要作废可能已经在途的结果。需要最后一稿时，继续发送真实尾部静音等待断句。 [连接停止](../src/turnlilt/stream.py) · [复核归属](../src/turnlilt/binding.py) · [进程回收](../src/turnlilt/review_worker.py)

每次实时收音自 `prepare` 或直接 `start` 起最多 90 秒，同时限制输入为 90 秒对应的 PCM 字节数。显式停止和到期均在收音清理完成后发 `stopped`。断线则直接清理连接。重新收音需要重新授权。原生主识别和合成可能仍在执行当前调用，复核的进程终止能力只覆盖复核本身。 [时限与关闭](../src/turnlilt/stream.py) · [会话取消](../src/turnlilt/engine.py)

## 为什么这样拆分

| 设计选择 | 得到的能力 | 成本与验证 |
| --- | --- | --- |
| 先暂停，随后确认打断 | 短附和时有机会从原位置续播 | 播放器要保留音轨和播放位置。检查[附和与打断的分母](../benchmarks/README.md#用户插话时能否让出话头) |
| 分开初稿和候选 | 复核较慢时，下一句仍可出字幕 | 多占用内存，候选也可能改错。检查[同一句的两稿](../benchmarks/results/paired.md) |
| 让复核独占一个子进程 | 停止收音能终止正在执行的原生复核 | 重新加载有开销。现有[取消记录](../benchmarks/results/cancel.json)仅一次 |
| 在本机 CPU 推理 | 不需要为识别加载 GPU 推理模型 | 仍与游戏争用 CPU 和内存。[采样](../benchmarks/results/tables.md)未隔离显存，也未测帧率 |

## 选哪条路径

- **宿主已经分好句。** 用整句转写直接收尾解码，单段最多 26 秒。HTTP 默认关闭复核，开启按需复核时等待候选返回。一次请求只对应一条初稿，复核稿供核对。这条路径可复用现有 VTuber 的分句和播放控制，接入实时话轮需要接连续 PCM 和事件。 [整句后端](../src/turnlilt/api.py) · [VTuber 接线](../adapters/open-llm-vtuber/README.md)
- **需要边听边让话。** 用实时连接，宿主连续送语音和静音。缩短停顿参数可更早收尾，也更容易把犹豫或改口切成两段。现有回放保留了一条噪声下提前切段的反例。复核可改善数字或术语，也有变差的样本，并占用额外 CPU 和内存。重要内容可先显示初稿，待候选回填后再由用户确认。 [时延、误切、复核与资源数据](../benchmarks/README.md)
- **只需要试听。** `/v1/speech` 或实时连接内的 `tts` 返回一份完整的 48 kHz 双声道 WAV。MOSS-TTS 内部生成 PCM 块，服务在内存拼成 WAV 后才交给宿主。实时 `cancel` 设置取消标记，合成线程在检查点协作退出。宿主同时停自己的播放器，并丢弃可能在途的音频。协议当前以整份响应为单位，流式首包、请求标识和逐块取消仍是缺口。 [合成实现](../src/turnlilt/backends/synthesis.py) · [取消语义](api.md) · [完整 WAV 基准](../benchmarks/README.md)

基准把停声到初稿、起声到暂停信号和起声到确认打断分别计时。整句 HTTP 耗时从提交已分段音频开始，和实时等待句尾的口径不同。声音实际停下的时间、真人噪声下的表现和跨 90 秒连续使用需要独立验证。Pipecat 升级时应覆盖真实音频、迟到回填、关闭重开和取消，因为当前实现使用其分段序号和队列内部状态。 [测量口径与复现](../benchmarks/README.md) · [测试入口](testing.md)
