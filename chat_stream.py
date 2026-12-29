"""Chat Completions SSE adapter for VoiceClient. No model or audio imports."""

import json
from time import perf_counter

import httpx


LOCAL_API = "http://127.0.0.1:11434/v1"
SPOKEN_REPLY = (
    "请用与用户提问相同的语言，简短、自然地口头回答。只输出适合朗读的正文。"
    "不要输出思考过程、代码、公式、网址、Markdown 或工具调用。"
)


class VisibleText:
    """Hide inline thinking, retaining only an unfinished tag between deltas."""

    def __init__(self):
        self.hidden = False
        self.prefix = ""

    def feed(self, text):
        text = self.prefix + text
        self.prefix = ""
        visible = []
        while text:
            tag = "</think>" if self.hidden else "<think>"
            index = text.find(tag)
            if index < 0:
                for size in range(min(len(text), len(tag) - 1), 0, -1):
                    if text.endswith(tag[:size]):
                        self.prefix = text[-size:]
                        text = text[:-size]
                        break
                if not self.hidden:
                    visible.append(text)
                break
            if not self.hidden:
                visible.append(text[:index])
            self.hidden = not self.hidden
            text = text[index + len(tag):]
        return "".join(visible)


async def events(response):
    lines = []
    async for line in response.aiter_lines():
        if line.startswith("data:"):
            lines.append(line[5:].removeprefix(" "))
        elif not line and lines:
            yield "\n".join(lines)
            lines.clear()
    if lines:
        yield "\n".join(lines)


def decode(data):
    try:
        event = json.loads(data)
        if "error" in event:
            raise RuntimeError("大模型服务返回了错误事件")
        choices = event["choices"]
        if choices == []:  # Optional usage data.
            return "", False
        choice = choices[0]
        reason = choice.get("finish_reason")
        if reason not in (None, "stop", "tool_calls", "function_call"):
            raise RuntimeError("大模型回答未正常完成")
        delta = choice.get("delta") or {}
        text = delta.get("content")
        if text is not None and not isinstance(text, str):
            raise TypeError
        if choice.get("index", 0) != 0 or delta.get("role", "assistant") != "assistant":
            return "", False
        return text or "", reason is not None
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        raise RuntimeError("大模型流式响应格式无效") from None


class ChatStream:
    """Consume one answer. The caller owns and may reuse the HTTP client."""

    def __init__(self, http: httpx.AsyncClient, model, prompt, *, base_url=LOCAL_API, api_key=None):
        self.http = http
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.prompt = prompt
        self.ttft_ms = None

    async def __aiter__(self):
        headers = {"Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        messages = [{"role": "system", "content": SPOKEN_REPLY}, {"role": "user", "content": self.prompt}]
        payload = {"model": self.model, "messages": messages, "stream": True}
        visible = VisibleText()
        start = perf_counter()
        try:
            async with self.http.stream("POST", self.url, json=payload, headers=headers,
                                        follow_redirects=False) as response:
                if response.status_code != 200:
                    raise RuntimeError(f"大模型请求失败，HTTP {response.status_code}")
                if response.headers.get("content-type", "").split(";")[0].strip() != "text/event-stream":
                    raise RuntimeError("大模型接口没有返回 SSE 数据流")
                async for data in events(response):
                    if data.strip() == "[DONE]":
                        break
                    text, done = decode(data)
                    if text:
                        content = visible.feed(text)
                        if content:
                            if self.ttft_ms is None and content.strip():
                                self.ttft_ms = round((perf_counter() - start) * 1000, 3)
                            yield content
                    if done:
                        break
                else:
                    raise RuntimeError("大模型连接提前结束，未收到结束标记")
                if visible.prefix and not visible.hidden:
                    yield visible.prefix
        except httpx.HTTPError:
            raise RuntimeError("大模型连接失败或超时，请检查接口地址和服务状态") from None
