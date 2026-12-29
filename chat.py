"""Stream a Chat Completions reply into the existing local VoiceClient."""

import argparse
import asyncio
from contextlib import aclosing
import json
import os
import sys

import httpx

from chat_stream import ChatStream, LOCAL_API
from voice_client import VoiceClient
from voice_service.config_cli import client_args, dialogue_options
from voice_service.lifecycle import service_context


async def speak_reply(http, voice, model, prompt, *, base_url=LOCAL_API, api_key=None, metrics=False):
    source = ChatStream(http, model, prompt, base_url=base_url, api_key=api_key)

    async def display():
        async with aclosing(aiter(source)) as stream:
            async for text in stream:
                print(text, end="", flush=True)
                yield text

    def publish(report):
        print(flush=True)
        report["ttft_ms"] = source.ttft_ms
        print(json.dumps(report, ensure_ascii=False), file=sys.stderr)

    try:
        return await voice.play(display(), on_metrics=publish if metrics else None)
    finally:
        if not metrics:
            print(flush=True)


async def main():
    parser = argparse.ArgumentParser(description="将大模型流式回答交给本地语音服务")
    parser.add_argument("prompt", help="本轮提问")
    parser.add_argument("--model", required=True, help="聊天服务提供的模型名")
    parser.add_argument("--base-url", default=LOCAL_API, help="Chat Completions API 根地址，含 /v1")
    args = client_args(parser)
    if args is None:
        return
    if not args.prompt.strip() or not args.model.strip():
        parser.error("提问和模型名称不能为空")
    async with service_context(args):
        await run_console(args)


async def run_console(args):
    async with httpx.AsyncClient(timeout=httpx.Timeout(90, connect=10), trust_env=False) as http:
        async with VoiceClient(args.port, **dialogue_options(args)) as voice:
            await speak_reply(http, voice, args.model, args.prompt, base_url=args.base_url,
                              api_key=os.getenv("VOICE_LLM_API_KEY"), metrics=args.metrics)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (RuntimeError, OSError, ValueError) as exc:
        raise SystemExit(f"语音对话失败，{exc}")
