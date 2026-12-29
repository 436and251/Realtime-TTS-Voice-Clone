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
