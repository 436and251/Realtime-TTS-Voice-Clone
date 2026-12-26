"""Classify input before voice selection. Never decode or store opaque payloads."""

from dataclasses import dataclass
import re
import unicodedata

from .notices import language_code, notice_for


# Match strong structural signals, leaving prose punctuation and style tags intact.
_MARKUP = re.compile(
    r"\x60|~~~|https?://|www\.|data:[^\s,]*;base64,|</?[a-z][\w:-]*(?:\s[^<>]*)?/?>"
    r"|<!doctype\b|<!--|\[[^\]\n]{1,150}\]\(|\|[ :]*-{3,}[ :]*\|"
    r"|^[ \t]*#{1,6}\s+|\{\s*['\"][^\n]{1,80}?['\"]\s*:|\[\s*(?:\d+|['\"][^\n]{0,80}?['\"])\s*,",
    re.I | re.M,
)
_CODE = re.compile(
    r"(?<![\w])(?:def|class|function|const|let|var|async def)\s+[a-z_]\w*\s*[:=({;]"
    r"|^[ \t]*(?:import\s+[\w.]+|from\s+[\w.]+\s+import\b|(?-i:return)\s+\S+|#include\b)"
    r"|^[ \t]*(?:for|if|while)\s+[^\n]{1,160}[:{][ \t]*$"
    r"|\bselect\s+.{1,200}?\s+from\s+\w+"
    r"|(?<![a-z0-9_])(?:print|printf|console\.log|alert|eval|exec|range|len|sum|sqrt)\s*\("
    r"|(?<![\w.])[a-z_]\w*(?:\.[a-z_]\w*)*\([^()\n]{0,200}\)"
    r"|[a-z]:\\[\w.-]+\\|\b0x[0-9a-f]+\b|=>|->|:=|&&|\|\||[{};][ \t]*$"
    r"|^[ \t]*(?:[$>][ \t]+)?(?:git|pip3?|npm|python3?|curl|sudo|docker|uv|bash|powershell|ls|echo|cd)"
    r"[ \t]+(?!(?:is|are|was|can|has|will)\b)\S+",
    re.I | re.ASCII | re.M,
)
_MATH = re.compile(
    r"\\(?:[()[\]]|frac|sqrt|sum|int|begin|end|alpha|beta|pi|times|left|right|mathrm|mathbf|lim)"
    r"|\$[^$\n]{1,200}\$(?!\d)|[=∫∑√≈≠≤≥∞∏∂∇±×÷∝∈∉∪∩]"
    r"|(?<![\d-])\d-\d(?![\d-])|[a-zA-Zα-ω]_\d+"
    r"|(?<![a-zA-Z0-9_])(?:\d+(?:\.\d+)?|[a-zA-Zα-ω]|\))\s*"
    r"(?:[+*^]|(?<!\d)-|[/−])\s*(?:\d|[a-zA-Zα-ω](?![a-zA-Z])|\()"
)
_SUPERSCRIPT = re.compile(r"[⁰¹²³⁴-⁹₀-₉]")
_TOKEN = re.compile(r"(?<![A-Za-z0-9+/_-])[A-Za-z0-9+/_-]{4,}={0,2}")


def opaque_token(token):
    # Base64 shares its alphabet with ordinary words. Require multiple signals.
    core = token.rstrip("=")
    if len(token) % 4 == 0 and token.endswith("="):
        return True
    if len(core) >= 32 and "-" not in core:
        return True
    if re.fullmatch("[A-Z]{3}[a-z]|[A-Z][a-z][0-9][a-z]", core):
        return True
    # Product names and version labels often end with a capitalized acronym.
    if re.fullmatch(r"[A-Z][a-z]+[A-Z]{2,}\d+", core):
        return False
    return (len(core) >= 7 and len(core) % 4 != 1
            and sum(c.isupper() for c in core) >= 2
            and any(c.islower() for c in core)
            and (any(c.isdigit() for c in core) or len(core) >= 16))


def prose_prefix(text):
    """Return None for allowed input, or only the prose before the first signal."""
    if not any(c.isalpha() for c in text):
        return ""
    # NFKC flattens exponents into digits. Preserve their position as math boundaries.
    normalized = unicodedata.normalize("NFKC", _SUPERSCRIPT.sub("∑", text))
    positions = []
    for pattern in (_MARKUP, _CODE, _MATH):
        match = pattern.search(normalized)
        if match:
            positions.append(match.start())
    for match in _TOKEN.finditer(normalized):
        if opaque_token(match[0]):
            positions.append(match.start())
            break
    if not positions:
        return None
    return normalized[:min(positions)].strip()


@dataclass(frozen=True)
class SpeechGate:
    hint: str
    prefix: str | None

    @classmethod
    def check(cls, text, hint="auto"):
        return cls(language_code(hint), prose_prefix(text))

    @property
    def rejected(self):
        return self.prefix is not None

    def spoken(self, text):
        if self.rejected:
            return notice_for(self.hint, self.prefix)
        return text
