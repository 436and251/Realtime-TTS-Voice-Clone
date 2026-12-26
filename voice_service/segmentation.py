"""Incremental, bounded sentence splitting independent of transport frames."""

import re

_ABBREVIATION = re.compile(r"\b(?:mr|mrs|ms|dr|prof|e\.g|i\.e|[a-z])\.$", re.I)
_END = "。！？?\n\r"
_PAUSE = "，；、"
_TRAILING = _END + "! ”’」』…"


class Segmenter:
    def __init__(self):
        self.chars = []
        self.depth = 0

    def flush(self):
        text = "".join(self.chars).strip()
        self.chars.clear()
        self.depth = 0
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
        return ready
