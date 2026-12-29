# 保存和复用语音配置

## 创建一次，在多个入口使用

在项目目录里运行下列命令。把 `suis_auto` 换成本机模板名。第一条仅保存设置，后续命令各自独立运行。

```powershell
python desktop.py --auto-start --voice suis_auto --warm-voice suis_auto --device auto --strategy auto --steps 6 --save-config voice.local.json
python desktop.py --config voice.local.json
python chat.py "今天有什么安排？" --model your-model --config voice.local.json
python server.py --config voice.local.json
```

桌面和聊天命令支持 `--save-config`。聊天命令仍需提供提问和模型名。仅保存语音设置，提问、聊天模型、API 地址、密钥、音频和转写内容不写入配置。仓库默认忽略 `*.local.json`。

手动启动的服务只读取 `device`、`port` 和 `warm_voice`。选择克隆声音和生成参数时，客户端也要加载该文件。已有服务的设备无法通过客户端切换。CPU 线程、性能核与 CUDA 图仍由原有服务参数控制。

## 临时覆盖或写回

```powershell
python desktop.py --config voice.local.json --device cpu --metrics
python desktop.py --config voice.local.json --no-auto-start --no-metrics --save-config voice.local.json
```

优先级从高到低为本轮 SDK 调用、显式 CLI 或 SDK 参数、配置文件、原有默认值。只在启动或构造客户端时读文件。修改配置后重新启动客户端即可。未指定文件时不自动加载或保存。写回时先在同目录创建临时文件，再原子替换。不同机器可分别保存多份文件。

## JSON 字段

UTF-8 JSON 对象可只写部分字段。遇到未知键、重复键、无效类型或越界值会报错。声音名称由服务在预热或合成时检查是否存在。

| 字段 | 默认值 | 用途 |
|---|---|---|
| `voice`、`warm_voice` | `null` | 合成模板和新服务预热模板，可独立设置 |
| `mode` | `auto` | 自动、普通 `regular` 或极致 `ultimate` 克隆 |
| `language` | `auto` | 非自然语言拒读提示语种，例如 `zh` |
| `steps` | 6 | 推理步数，1 至 50 |
| `strategy` | `auto` | CPU 自动整轮缓冲，CUDA、MPS 保持原有调度。手动指定 `complete`、`buffered`、`realtime` 使用[分段策略](voice-client.md) |
| `initial_ms` | 500 | 初始缓冲毫秒数，1 至 10000 |
| `device` | `auto` | 推理设备，可选 `cpu`、`cuda`、`cuda:N`、`mps` |
| `port` | 9880 | 本机端口，1 至 65535 |
| `auto_start` | `false` | 启用[服务托管](lifecycle.md) |
| `startup_timeout` | 180 | 等待服务就绪的秒数，必须大于零 |
| `metrics` | `false` | 启用性能报告 |

## Python SDK

```python
import asyncio
from voice_client import VoiceClient, VoiceConfig

async def main():
    config = VoiceConfig(voice="suis_auto", auto_start=True, strategy="auto")
    config.save("assistant.local.json")
    async with VoiceClient.from_config("assistant.local.json", metrics=True) as client:
        turn = await client.start(language="zh")
        await turn.write("你好，今天想聊点什么？")
        await turn.finish()

asyncio.run(main())
```

`VoiceConfig.load(path)` 返回只读配置。也可直接传入 `VoiceClient.from_config(config)`。使用原有 `VoiceClient(...)` 的程序无需改动。
