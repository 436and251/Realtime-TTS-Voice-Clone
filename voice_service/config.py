"""Validated, immutable settings for a local voice client and its service."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import ConfigDict, Field, ValidationError, field_validator

from .notices import language_code
from .requests import Options, Timing
from .voices import valid_voice_name


def unique_keys(pairs):
    values = {}
    for key, value in pairs:
        if key in values:
            raise ValueError("配置文件含重复字段")
        values[key] = value
    return values


class VoiceConfig(Options, Timing):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False,
                              hide_input_in_errors=True)
    port: int = Field(9880, ge=1, le=65535)
    device: str = Field("auto", pattern=r"^(auto|cpu|mps|cuda(:[0-9]+)?)$")
    warm_voice: str | None = None
    auto_start: bool = False
    startup_timeout: float = Field(180.0, gt=0)
    metrics: bool = False

    @field_validator("voice", "warm_voice")
    @classmethod
    def check_name(cls, name):
        if name is not None and not valid_voice_name(name):
            raise ValueError("无效的声音名称")
        return name

    @field_validator("language")
    @classmethod
    def check_language(cls, value):
        return language_code(value)

    @classmethod
    def load(cls, path):
        path = Path(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
            return cls.model_validate(data)
        except ValidationError as exc:
            issue = exc.errors(include_input=False)[0]
            field = next(iter(issue["loc"]), None)
            label = field if field in cls.model_fields else "未知字段或文件结构"
            raise ValueError(f"配置文件 {path} 无效，请检查 {label}") from None
        except ValueError as exc:
            raise ValueError(f"配置文件 {path} 需要有效的 UTF-8 JSON，字段不能重复") from exc

    def save(self, path):
        """Replace only JSON settings, leaving the old file intact on failure."""
        path = Path(path)
        if path.suffix.lower() != ".json" or path.is_symlink():
            raise ValueError("请指定普通 .json 配置文件")
        if path.exists():
            self.load(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = NamedTemporaryFile(dir=path.parent, delete=False, encoding="utf8", mode="w")
        pending = Path(temp.name)
        try:
            with temp:
                temp.write(self.model_dump_json(indent=2) + "\n")
            os.replace(pending, path)
        finally:
            pending.unlink(missing_ok=True)
