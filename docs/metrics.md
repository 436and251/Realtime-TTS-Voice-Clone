# 对话性能报告

[返回使用指南](../README.md)

启动本地服务后，在客户端按需开启观测。适用于 `/v1/dialogue`，交互模式和 `--stdin` 都可以使用。服务端无需启动参数。

```powershell
python -X utf8 desktop.py --voice suis_auto --language zh --strategy auto --metrics
```

替换为本机已有的声音名称。每轮结束、失败或打断后，客户端向标准错误写一行 JSON。默认关闭，不保存音频、正文或报告文件。报告包括模板名称，分享前请检查。未发生或未测到的事件记为 `null`。

## Python 客户端

```python
from desktop import Speaker

async def speak(deltas, upstream_ttft_ms=None):
    async with Speaker() as speaker:
        return await speaker.play(
            deltas, voice="suis_auto", language="zh", strategy="auto",
            metrics=True, ttft_ms=upstream_ttft_ms,
        )
```

`deltas` 是异步文本流。正常结束后任务返回字典。传入同步回调 `on_metrics=reports.append` 也会开启观测，并在失败或取消时交付部分报告。回调在事件循环里运行，避免阻塞。原有异常和取消语义保持不变。未开启时任务仍返回 `None`。

## 客户端指标

客户端以调用 `Speaker.play()` 创建本轮观测的时刻为零点。初次开启会包含客户端分析库初始化时间。对比性能时应分别记录冷启动和预热后的结果。

| 字段 | 含义 |
|---|---|
| `outcome` / `gate_rejected` | 任务结果为 done、interrupted 或 failed，另标记是否触发拒读 |
| `ttft_ms` | 由上游提供的大模型首个 Token 耗时，单位毫秒，未提供则留空 |
| `first_text_ms` | 客户端从异步流取得首个非空白文本块 |
| `playback` | 客户端实际调度方式，`turn` 为整轮就绪后播放，`stream` 为流式播放 |
| `turn_wait_ms` | 整轮模式从首个 PCM 包到首次输出回调的时间，含后续合成等待。流式或未开播时为空 |
| `first_packet_ms` | 收到第一包 PCM |
| `first_playback_ms` | 音频回调首次向输出缓冲区写入服务端 PCM，包括静音 |
| `first_signal_ms` | 首个绝对幅值达到 128 的 PCM16 采样所在回调时刻，加上块内偏移 |
| `text_to_signal_ms` | 客户端首个非空白文本到首个有效信号的间隔 |
| `played_ms` | 交给输出回调的原始 PCM 时长，不含补零 |
| `peak_buffer_ms` / `buffer_ms` | 本轮播放队列峰值和结束时未播的 PCM 时长，打断时后者为丢弃量 |
| `underruns` / `underrun_ms` | 播放中缺数据而补零的连续区间数和总时长，恢复供给时确认，排除尾部填充 |
| `max_gap_ms` | 不同分段有效信号之间最长的 PCM 静音，不包含缺包补零 |
| `interrupt_ms` | 调用 `Speaker.interrupt()` 或替换回答到播放器清理完成，未启动接收任务时可能为空 |
| `total_ms` | 整轮任务耗时，含连接和结束清理 |

幅值阈值约为 −48 dBFS，噪声也可能越过阈值。回调时间只能估计信号交付时刻，无法测得物理扬声器发声或停止时间。实测硬件延迟需另做回环录音。欠载统计仅覆盖客户端队列，不含驱动内部故障。

## 服务端指标

自定义客户端在首帧发送 `{"type":"start","metrics":true}`。服务在原有 `start` 响应里附带 `trace_id`，在 `done` 或 `cancelled` 附带 `metrics` 对象。Python 客户端将该对象放入报告的 `server`。没有新增中间消息。未开启时沿用原协议。

服务端从首个非空白文本块开始计时。两端使用各自的单调时钟，请在同一端计算时间差。

| 字段 | 含义 |
|---|---|
| `device` / `steps` / `segments` | 实际设备、推理步数、断句后入队段数，拒读或取消时可能有未生成的段 |
| `first_segment_ms` | 首段准备入队，可观察断句等待 |
| `first_inference_ms` | 工作线程首次开始处理生成器，包含后续模板准备的起点 |
| `first_generated_ms` | 模型返回首个非空音频块 |
| `first_send_ms` | 开始发送首包 PCM，包含播放策略缓冲和裁剪等待 |
| `queue_ms` | 每次申请模型到工作线程开始处理的累计等待，不含文本等待和上一句尚未提交下一句的时间 |
| `generation_ms` | 工作线程推进生成器的累计墙钟时间，含模板准备和重试，不含分包发送和下游背压 |
| `generated_ms` | 模型生成的原始音频总时长，裁剪、变速前统计 |
| `rtf` | 生成耗时除以原始音频时长，大于 1 表示本轮生成慢于原速播放 |

例如首块生成很早但发送较晚时，先检查缓冲策略。若首包很早到达、播放回调启动很晚，请先看 `playback` 和 `turn_wait_ms`。CPU 的 `auto` 会等整轮合成完成。流式模式下再检查设备初始化。若回调及时但有效信号很晚，再检查前导静音。

打断会优先停播，连接提前关闭时 `server` 可能为空。若服务取消了已取得模型的生成任务，工作线程在关闭生成器后通过 `uvicorn.error` 的 INFO 日志输出 `trace_id` 和 `cancel_release_ms`，可与客户端报告关联。该值从服务端启动取消清理算起，不包含网络传输。正在执行的原生计算仍需返回，取消响应不会等待清理结束。
