from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

from .gate import SpeechGate


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    language: str = Field(default="auto", max_length=32, description="非自然语言提示语种")
    voice: str | None = Field(default=None, min_length=1, max_length=100)
    mode: Literal["auto", "regular", "ultimate"] = "auto"
    steps: int = Field(default=6, ge=1, le=50)


class Speech(Options):
    input: str = Field(min_length=1, max_length=16384, description="可朗读文本最长 500 字符")
    _gate: SpeechGate = PrivateAttr()

    @model_validator(mode="after")
    def check_speech(self):
        self._gate = SpeechGate.check(self.input, self.language)
        if not self.rejected and len(self.input) > 500:
            raise ValueError("可朗读文本最长 500 字符")
        return self

    @property
    def rejected(self):
        return self._gate.rejected

    def spoken_text(self):
        return self._gate.spoken(self.input)


class Timing(BaseModel):
    strategy: Literal["auto", "realtime", "buffered", "complete"] = "auto"
    initial_ms: int = Field(default=500, ge=1, le=10000)


class Stream(Speech, Timing):
    pass
