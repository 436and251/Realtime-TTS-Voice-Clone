"""Share voice flags between desktop and chat. Resolve settings once at startup."""

import argparse

from .config import VoiceConfig
from .lifecycle import add_service_options


def parse_config(parser, argv=None, *, server=False):
    # Preserve explicit overrides even when they equal a built-in default.
    parser.add_argument("--config", help="读取本地 JSON 语音配置")
    fields = ("port", "device", "warm_voice") if server else VoiceConfig.model_fields
    defaults = {key: parser.get_default(key) for key in fields}
    parser.set_defaults(**dict.fromkeys(fields))
    args = parser.parse_args(argv)
    if args.config is not None:
        try:
            config = VoiceConfig.load(args.config)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        defaults = config.model_dump(include=set(fields))
    for key, value in defaults.items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    return args


def client_args(parser, argv=None):
    parser.add_argument("--voice")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--port", type=int, default=9880, help="本地语音服务端口")
    parser.add_argument("--strategy", default="auto", choices=["auto", "buffered", "complete", "realtime"])
    parser.add_argument("--mode", choices=["auto", "regular", "ultimate"])
    parser.add_argument("--steps", type=int)
    parser.add_argument("--initial-ms", type=int)
    parser.add_argument("--metrics", action=argparse.BooleanOptionalAction, default=False,
                        help="向标准错误输出每轮性能 JSON")
    parser.add_argument("--save-config", help="保存合并后的语音设置到 JSON 并退出")
    add_service_options(parser)
    args = parse_config(parser, argv)
    values = {key: getattr(args, key) for key in VoiceConfig.model_fields}
    for key in ("mode", "steps", "initial_ms"):
        if values[key] is None:
            del values[key]
    try:
        config = VoiceConfig(**values)
        if args.save_config is not None:
            config.save(args.save_config)
            return None
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    # Keep existing client frames unchanged when no new options are supplied.
    for key in values:
        setattr(args, key, getattr(config, key))
    return args


def dialogue_options(args):
    options = dict(voice=args.voice, language=args.language, strategy=args.strategy)
    for name in ("mode", "steps", "initial_ms"):
        value = getattr(args, name)
        if value is not None:
            options[name] = value
    return options
