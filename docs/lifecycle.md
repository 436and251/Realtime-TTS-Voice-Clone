# 本地服务生命周期

原有的 `python server.py`、HTTP、WebSocket 和 `VoiceClient()` 调用保持可用。默认由用户管理服务。需要让桌面助手负责启动和退出时，开启自动托管。

## 从命令行启动

```powershell
python desktop.py --auto-start --device cpu --voice suis_auto --warm-voice suis_auto
python desktop.py --auto-start --device cuda:0 --port 9880
python chat.py "简单介绍一下自己" --model your-model --auto-start --device auto
```

每条命令可独立运行。将模板名和聊天模型名替换为本机配置。聊天命令只管理语音服务，大模型接口仍需单独提供。需要跨多轮复用模型时，使用交互式桌面客户端或长驻的 SDK 上下文。

- `--device auto` 复用已有设备。新进程沿用服务端 CUDA、MPS、CPU 的选择顺序。指定设备与已有服务不符时会报错。
- `--warm-voice` 仅在新进程启动时生效。`--voice` 选择实际合成模板。已有进程会照常按需编码。
- `--startup-timeout` 默认 180 秒，慢速磁盘或首次加载时可调大。超时后还需等待进程回收。
- 如需指定 CPU 线程、性能核、CUDA 图或缓存容量，先用原有 `server.py` 参数启动，再让客户端复用。

Windows 服务默认将 Numba 编译缓存放在当前用户临时目录下的 `voice-maker-numba`，避免首次读取模板时反复尝试写入虚拟环境。已设置的非空 `NUMBA_CACHE_DIR` 优先。若仍在模型加载后等待超时，请确认该目录可写，或在当前 PowerShell 中运行 `$env:NUMBA_CACHE_DIR = Join-Path $env:TEMP 'voice-maker-numba'` 后重试。模板名末尾不要加反斜杠。

## 在桌面助手中集成

```python
import asyncio
from voice_client import VoiceClient

async def main():
    async with VoiceClient(auto_start=True, device="auto", voice="suis_auto") as client:
        print(client.service.state, client.service.pid, client.service.device)
        for text in ("你好。", "今天想聊点什么？"):
            turn = await client.start()
            await turn.write(text)
            await turn.finish()

asyncio.run(main())
```

也可通过 `from voice_client import LocalService, ServiceState` 单独管理。使用 `async with LocalService(port=9880) as service`，在上下文内照常调用已有客户端。手动调用 `await service.start()` 时，在 finally 中执行 `await service.close()`。

## 复用与退出规则

1. 仅连接本机 127.0.0.1。模型和可选预热完成后，`GET /v1/health` 返回服务标识、就绪状态、设备和进程号。旧版端点返回 404 时检查 `/v1/status`。身份检查用于识别误占端口，不提供安全认证。
2. 同一事件循环、同一端口的托管客户端共享进程，最后一个释放时关闭。其他进程或事件循环只借用，无法阻止所有者退出。多个独立应用需要长期共享时，请手动启动服务。
3. `service.owned` 表示当前事件循环持有进程句柄。仅独占的托管实例允许 `await service.restart()`，请先结束当前播放。手动启动的服务不会被接管、关闭或重启。
4. 关闭时通过私有管道通知服务退出。父进程意外退出也会关闭管道。显式关闭默认等待 15 秒，再强制结束托管进程树，可通过 `LocalService(shutdown_timeout=30)` 调整。没有远程关停接口。
5. 状态有 `stopped`、`starting`、`ready`、`stopping`、`failed`。托管进程异常退出后可显式重启，或关闭客户端后重新创建。借用服务的状态反映上次连接结果。合成期间不轮询 HTTP，不自动重播中断的语音。
