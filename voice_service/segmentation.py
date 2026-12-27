"""Incremental, bounded sentence splitting with a time-sensitive first clause."""

import re
from time import monotonic

_ABBREVIATION = re.compile(r"\b(?:mr|mrs|ms|dr|prof|e\.g|i\.e|[a-z])\.$", re.I)
_END = "。！？?\n\r"
_PAUSE = "，；、"
_TRAILING = _END + "! ”’」』…"
_CLAUSE = re.compile(r"[\u3400-\u9fffぁ-ヿ]{6,18}[，、]")
_KANA = re.compile(r"[ぁ-ヿ]")


class Segmenter:
    def __init__(self, *, early_clause=False):
        self.chars = []
        self.depth = 0
        self.can_split_early = early_clause
        self.early = False
        self.started = None

    def flush(self):
        text = "".join(self.chars).strip()
        self.chars.clear()
        self.depth = 0
        if text:
            self.can_split_early = False
        return [text] if text else []

    def feed(self, delta):
        ready = []
        for char in delta:
            if self.chars and not self.depth:
                last = self.chars[-1]
                if last == "!" and char != "=":
                    ready.extend(self.flush())
                elif last == "," and len(self.chars) >= 20 and char.isspace():
                    ready.extend(self.flush())
                elif last == "." and char.isspace() and not _ABBREVIATION.search(
                    "".join(self.chars[-10:])
                ):
                    ready.extend(self.flush())
            if not self.chars and (char.isspace() or char in _TRAILING):
                continue

            if self.can_split_early and self.started is None:
                self.started = monotonic()
            self.chars.append(char)
            if char in "(（":
                self.depth += 1
            elif char in ")）" and self.depth:
                self.depth -= 1

            size = len(self.chars)
            if size >= 240 or char in "\r\n":
                ready.extend(self.flush())
            elif not self.depth and (
                char in _END or (size >= 20 and char in _PAUSE)
                or (size >= 180 and char.isspace())
            ):
                ready.extend(self.flush())
        # Keep the full context if the sentence already arrived in this delta.
        if (self.can_split_early and self.chars and self.chars[-1] in "，、"
                and monotonic() - self.started >= 0.2):
            clause = "".join(self.chars)
            # Chinese enumeration commas often separate individual nouns.
            if _CLAUSE.fullmatch(clause) and (clause.endswith("，") or _KANA.search(clause)):
                self.early = True
                ready.extend(self.flush())
        return ready
