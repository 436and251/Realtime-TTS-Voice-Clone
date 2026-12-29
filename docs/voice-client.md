# VoiceClient 桌面语音 SDK

[返回使用指南](../README.md) · [性能报告](metrics.md)

从项目根目录执行 `python server.py --device auto`，等待本地服务就绪。客户端和服务可在两个进程中运行。客户端默认连接 `ws://127.0.0.1:9880/v1/dialogue`，只负责文本传输、会话状态和本地播放。示例里的 `suis_auto` 请替换为本机已有模板，也可省略 `voice`。

## 已有异步文本流

```python
import asyncio
from voice_client import VoiceClient

async def deltas():
    yield "你好，"
    yield "欢迎回来。"

async def main():
    async with VoiceClient(voice="suis_auto", language="zh") as client:
        report = await client.play(deltas(), strategy="auto", metrics=True)
        print(report)

asyncio.run(main())
```

每次提供新增的自然语言文本，保留英文单词之间的空格。上游负责分离工具调用、代码和文件内容。传入本轮专用的异步迭代器，结束或取消时 SDK 会调用其可用的 `aclose()`。若要从另一任务打断，调用 `await client.interrupt()`。被打断的 `play()` 会抛出 `asyncio.CancelledError`。

## 按事件写入

```python
import asyncio
from voice_client import VoiceClient

def changed(session, state):
    print(session.id, state.value)

async def main():
    async with VoiceClient(language="zh", on_state=changed) as client:
        turn = await client.start(voice="suis_auto", steps=6)
        await turn.write("我看了一下")
        await turn.flush()
        await turn.write("今天下午有空。")
        await turn.finish()

asyncio.run(main())
```

- 在同一个事件循环里为每个独立播放通道复用一个客户端。上下文会预加载音频库，正常排空后可复用声卡。手动创建的客户端用完需 `await client.close()`。
- `start()` 立即返回本地会话，连接在后台建立。构造函数提供默认参数，每轮可以覆盖 `voice`、`mode`、`strategy`、`steps`、`initial_ms`、`language` 和观测选项。端口通过 `VoiceClient(port=9880)` 指定。
- `write()` 和 `flush()` 按顺序进入本地队列，返回成功不代表服务端已经合成。每轮由一个生产者按顺序写入，队列默认上限 64 条，可通过 `queue_size` 调整。队列满时写入会等待。服务端每轮仍限 16,384 字符。
- `flush()` 请求立即断句，后续仍可写入。门控拒读时 `turn.rejected` 变为真，后续写入返回 `False`。此时应停止提交正文，调用 `finish()` 等待提示语播完。
- `finish()` 停止接收新文本，等待排队文本发送完成并排空播放设备。多次调用只发送一次结束帧。可选 `metrics=True` 返回[性能报告](metrics.md)，默认返回 `None`。
- `wait()` 仅等待，不主动结束输入。取消等待者不会停止播放，需要停止时显式调用 `interrupt()`。服务或设备异常会从 `finish()`、`wait()` 或 `play()` 抛出。
- `await client.replace(...)` 和新一轮 `start()` 都会取消上一轮。应持有各自的会话对象，旧会话的 `interrupt()` 或 `close()` 不会停止新一轮。旧会话的等待者会收到 `asyncio.CancelledError`。正在执行的底层推理可能要等当前计算块完成才能释放。
- `await client.close()` 会打断当前回答，等待连接清理并关闭设备。关闭后如需再次使用，请创建新的客户端。

## 打断与上游取消

手动停止用 `await client.interrupt()`。新回答直接调用 `await client.replace(...)`、`await client.start(...)` 或 `await client.play(...)`，不需要先等旧回答的网络连接关闭。只想取消某个指定回答时，调用它自己的 `await turn.interrupt()`。旧会话不会取消新会话。

`client.play(deltas())` 会取消正在获取下一段文本的任务，并关闭支持 `aclose()` 的迭代器。如果大模型由独立的生产任务驱动，可在客户端或单轮选项里提供同步回调 `on_cancel(session, reason)`。推荐将回调绑定到本轮专属的生产任务或停止信号。

```python
import asyncio

async def speak_reply(client, deltas):
    stop = asyncio.Event()
    turn = await client.start(on_cancel=lambda session, reason: stop.set())

    async def produce():
        async for text in deltas:
            if stop.is_set() or not await turn.write(text):
                return

    producer = asyncio.create_task(produce())
    stopping = asyncio.create_task(stop.wait())
    try:
        await asyncio.wait((producer, stopping), return_when=asyncio.FIRST_COMPLETED)
        if producer.done():
            await producer
        return await turn.finish()
    finally:
        stopping.cancel()
        producer.cancel()
        await asyncio.gather(producer, stopping, return_exceptions=True)
        await turn.close()
```

回调每轮最多执行一次，首次原因保存在 `turn.cancel_reason`。正常完成时不调用回调，原因保持 `None`。

| 原因 | 含义 |
|---|---|
| `interrupted` | 主动打断或取消本轮播放任务 |
| `replaced` | 新一轮接替旧回答 |
| `closed` | 客户端关闭尚未结束的会话 |
| `upstream_cancelled` | 上游异步文本流自行取消 |
| `server_cancelled` | 服务端返回取消事件 |
| `rejected` | 朗读门控拒绝后续文本，停止生产，保留提示语播放 |
| `failed` | 服务、连接、播放器或生产任务失败 |

回调在事件循环里执行，应快速返回。仅停止本轮的外部生产者，避免取消负责等待提示语播完的任务。长时间运行的第三方请求需要由上层调用其取消接口，SDK 无法强制终止不响应取消的线程。输入停止原因和最终状态分别记录，例如拒读提示播完后状态为 `completed`。

打断时优先取消本地播放与文本发送，丢弃未播音频。如果服务端尚未返回终止事件，客户端尝试在 100 毫秒内发出原有协议的 `cancel` 帧，发送失败时通过断开连接取消。该时限仅针对发帧。播放器清理、连接关闭和上游退出分别耗时，服务端已经启动的原生计算仍需等当前块返回。可使用[性能报告](metrics.md)区分停播和推理释放耗时。

## 整轮播放调度

本地服务在每轮开始时按推理设备和 `strategy` 选择调度方式。更新服务和客户端后重启即可生效。`VoiceClient`、`Speaker` 和命令行共用同一个播放器。

| 设备与策略 | 开播时机 |
|---|---|
| CPU + `auto`（默认） | 文本仍逐段合成。客户端持续收包，在服务确认本轮完成后一次启动播放 |
| CUDA、MPS + `auto` | 沿用服务端分段 RTF 判断，首包到达后立即交给播放器 |
| 任意设备 + `realtime`、`buffered`、`complete` | 沿用原来的分段策略，不额外等待整轮结束。慢 CPU 可能出现间断 |

CPU 的整轮策略优先保证连续性。即使首段生成很快，后续文字和音频也可能迟到，因此不凭首段速度提前开播。`flush()` 只提交断句。使用 `start()` 后要调用 `finish()`，使用异步文本流时要让迭代器正常结束。持续不结束的文本源请按回答分轮，或显式选择 `realtime`。整轮策略保留原始 PCM、自然停顿和语速。打断、替换或出错时丢弃未播音频。

```powershell
python -X utf8 desktop.py --voice suis_auto --language zh --strategy auto --metrics
```

对话服务在 CPU 的 `auto` 模式下向原有 `start` 响应增加 `"playback":"turn"`。自定义客户端可据此暂存 PCM，收到 `done` 再播放。没有该字段时客户端按原协议流式播放。HTTP 和 `/v1/speech` 不变。

整轮音频按包保留在内存，上限为 256 MiB 或 65,536 包，先到者为准。48 kHz 单声道 PCM16 每分钟约 5.5 MiB。超限时本轮报错，不落盘、不截断播放。请拆分过长回答或选 `buffered`。性能报告中的 `peak_buffer_ms` 会包含整轮预存的音频。比较不同策略时可同时关注首播延迟、`underruns` 和 `underrun_ms`。

## 状态与事件

`client.current` 是最近一次会话，`client.state` 反映其状态。每轮有独立的 `session.id`，即使未启用性能观测也可用。它与服务端性能报告的 `trace_id` 分开管理。

| VoiceState | 触发条件 |
|---|---|
| IDLE | 尚未开始或客户端已关闭 |
| RECEIVING | 本地任务已建立，可以接收文本 |
| GENERATING | 收到首个服务端分段事件 |
| BUFFERING | 接收首包音频并开始写入播放器 |
| PLAYING | 输出流已启动，不代表扬声器已经发出人声 |
| COMPLETED | 收到完成事件，设备已排空 |
| INTERRUPTED | 本轮取消或被替换 |
| FAILED | 连接、输入流、服务或播放异常，可读取 `session.error` |

状态按本轮首次到达的阶段推进。播放时仍可继续写入，后续分段不会让状态回退。空回复可直接完成。同步回调 `on_state(session, state)` 在事件循环运行，避免阻塞。旧会话的终止事件可能晚于新会话开始，更新当前窗口前可检查 `session is client.current`。

原有 `from desktop import Speaker`、命令行、HTTP 和 WebSocket 协议保持可用。旧版 `Speaker.play()` 立即返回任务，SDK 的 `client.play()` 是协程，需要后台播放时可用 `asyncio.create_task(client.play(deltas()))`。
