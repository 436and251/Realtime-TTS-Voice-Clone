# 让大模型边回答边合成语音

[返回使用指南](../README.md) · [VoiceClient SDK](voice-client.md) · [性能指标](metrics.md)

`chat.py` 发起一轮聊天请求，实时显示回答，并将新增正文交给本机语音服务。聊天服务需自行运行，提供兼容 Chat Completions 的 `POST /v1/chat/completions` 流式 SSE 接口。模型名以你的服务为准。Voice Maker 不会自动下载或常驻聊天模型。

## 本机运行

下面假设聊天服务在 `127.0.0.1:11434`，已提供名为 `qwen2.5:0.5b` 的模型。请根据实际情况替换地址、模型和模板名。已有 Python 3.12 环境可先运行 `python -m pip install "httpx>=0.27,<1"`。

第一个终端启动语音服务。

```powershell
python -X utf8 server.py --device auto --warm-voice suis_auto
```

第二个终端发起一轮提问。

```powershell
python -X utf8 chat.py "我已经工作了两个小时，请温柔地提醒我休息。" `
  --base-url http://127.0.0.1:11434/v1 --model qwen2.5:0.5b `
  --voice suis_auto --language zh --strategy auto --metrics
```

- `--base-url` 是聊天 API 根地址，脚本会追加 `/chat/completions`。默认值如上。语音服务端口用 `--port` 设置，默认为 9880。
- 需要鉴权时可为当前进程提供 `VOICE_LLM_API_KEY`。仅在确认目标服务可信时设置。远程服务请使用 HTTPS。提问和口语化提示会发送给配置的聊天服务，声音模板和音频留在本机。不要把密钥写在命令或代码中。
- 标准输出显示可见正文，启用 `--metrics` 时标准错误输出本轮 JSON。这里的 `ttft_ms` 从发起聊天请求计到首个可见非空白文本增量，跳过角色、推理和工具事件。
- Ctrl+C 可取消本轮。SDK 打断、替换或门控拒读也会关闭正在读取的 HTTP 响应。远端是否立即释放计算资源由提供方决定。
- CPU 默认边收文本边合成，等整轮就绪再连续播放。CUDA 和 MPS 沿用原有流式策略。若聊天模型和 TTS 同机运行，两者会争用计算与内存资源。

## 在助手中使用

```python
import httpx
from chat_stream import ChatStream
from voice_client import VoiceClient

async def ask(prompt):
    async with httpx.AsyncClient(timeout=90, trust_env=False) as http:
        async with VoiceClient(voice="suis_auto", language="zh") as voice:
            stream = ChatStream(http, "qwen2.5:0.5b", prompt)
            report = await voice.play(stream, metrics=True)
            report["ttft_ms"] = stream.ttft_ms
            return report
```

每轮新建一个 `ChatStream`。多轮调用时可在外层复用 HTTP 客户端和 VoiceClient。单次请求只含口语化系统提示和这一轮提问。已有自己的大模型 SDK、上下文管理或工具调度时，可继续用 `VoiceClient.play()` 接收处理好的异步文本流。

## 输入边界

适配器只读取首选回答的字符串 `delta.content`，跳过独立推理字段、工具参数、用量和 SSE 注释，并隐藏成对的小写 `<think>` 标签内的文本。请让上游将私有思考和工具调用放在独立字段中。混入普通正文的未标记思考无法可靠识别。代码、文件和工具执行仍由上层助手处理，语音服务继续逐段检查朗读边界。

接口应返回 `text/event-stream`，以 `[DONE]` 或正常结束原因收尾。认证错误、异常截断、非文本内容或长度限制会让本轮失败，客户端不自动重试，避免重复朗读已经播出的内容。
