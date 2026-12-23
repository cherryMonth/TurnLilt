# Open-LLM-VTuber · ASR 适配器

针对 Open-LLM-VTuber v1.2.1 的 `ASRInterface`。宿主负责开麦、单人授权和 VAD，向 `transcribe_np` 传入 16 kHz 单声道浮点数组。适配器只返回一个字符串，沿用宿主现有的 LLM、TTS 和口型。语音进程可以有自己的 Python 环境。

## 在宿主侧接线

下面是针对 v1.2.1 的源码接线示例。修改自己的宿主分支，并保留原配置以便回退。听澜仓库不会自动改写任何宿主文件。

1. 在独立环境启动 `turnlilt serve`。只需 `xasr` 权重。把终端生成的本地令牌通过宿主进程的 `TURNLILT_TOKEN` 环境变量提供给它。配置结构可能被宿主记录，请勿写入 YAML。宿主和听澜必须在同一网络命名空间，容器内的回环地址指向容器自己。
2. 将 [turnlilt_asr.py](turnlilt_asr.py) 放到宿主的 `src/open_llm_vtuber/asr/`，与 [asr_interface.py](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/v1.2.1/src/open_llm_vtuber/asr/asr_interface.py) 同级。
3. 在 [asr_factory.py](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/v1.2.1/src/open_llm_vtuber/asr/asr_factory.py) 的 `ASRFactory.get_asr_system` 函数开头插入分支。

```python
if system_name == "turnlilt":
    from .turnlilt_asr import VoiceRecognition
    return VoiceRecognition(**kwargs)
```

4. 在 [config_manager/asr.py](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/v1.2.1/src/open_llm_vtuber/config_manager/asr.py) 的 `ASRConfig` 定义前增加以下类型。

```python
from pydantic import BaseModel, StrictBool

class TurnLiltConfig(BaseModel):
    consent: StrictBool = False
    port: int = 17865
    timeout: int = 45
```

在 `ASRConfig.asr_model` 原有的 `Literal[...]` 中追加 `"turnlilt"`，保留原选项。在 `ASRConfig` 类体增加字段 `turnlilt: Optional[TurnLiltConfig] = None`。[ServiceContext](https://github.com/Open-LLM-VTuber/Open-LLM-VTuber/blob/v1.2.1/src/open_llm_vtuber/service_context.py) 会根据模型名查找对应字段，调用 `model_dump()` 后交给工厂。

5. 在宿主正在使用的角色配置中合并以下片段。只有已明确允许语音处理并能保证单人的环境才启用。该配置无法检测房间里是否有其他人，宿主在用户撤销许可后必须停止采集和提交。

```yaml
asr_config:
  asr_model: turnlilt
  turnlilt:
    consent: true
    port: 17865
    timeout: 45
```

## 数据与限制

- 允许 `[-1, 1]` 浮点单声道数组，范围外削峰，非有限值、非一维及超过 26 秒的片段会被拒绝。空数组返回空字符串。采样率由宿主保证。请在宿主完成切段，禁止静默截断长句。
- 通过 [POST /v1/transcribe](../../docs/api.md) 请求初稿，默认不复核。超时、服务繁忙或拒绝时直接报错，不自动重发。取消异步等待会丢弃结果，已经进入线程的 HTTP 请求可能继续执行。需要立即撤销在途复核时使用流式接口的 `stop`。
- [宿主接口测试](../../tests/test_vtuber.py) 可加载真实 ASRInterface。它不启动虚拟形象，不代表整个工厂、角色配置、设备和话轮已经联调通过。切回原 `asr_model` 并撤销上述源码改动即可回退。
