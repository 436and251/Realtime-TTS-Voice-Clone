"""Local voice lookup, language selection and per-model feature reuse."""

from functools import lru_cache
from pathlib import Path
import re


@lru_cache(maxsize=1)
def detector():
    from lingua import LanguageDetectorBuilder

    return (LanguageDetectorBuilder.from_all_languages()
            .with_minimum_relative_distance(0.1).build())


def language(text):
    spoken = re.sub(r"^(?:\s*(?:\([^()]*\)|（[^（）]*）)\s*)+", "", text)
    if not any(c.isalpha() for c in spoken):
        return None
    lang = detector().detect_language_of(spoken)
    return lang.iso_code_639_1.name.lower() if lang else None


def valid_voice_name(name):
    return (0 < len(name) <= 100 and name == name.strip()
            and not name.startswith(".") and not name.endswith(".")
            and not re.search(r'[/\\:<>|"?*\x00-\x1f]', name))


class VoiceLibrary:
    def __init__(self, root: Path):
        self.root = root.resolve()

    def find(self, name):
        if not valid_voice_name(name):
            raise ValueError("无效的声音名称")
        folder = self.root / name
        audio = folder / "prompt.wav"
        for path in (folder, audio, audio.with_suffix(".txt")):
            if path.resolve() != path:
                raise ValueError("声音库不接受重定向路径")
        if not audio.is_file():
            raise ValueError("找不到参考音频")
        return audio

    def names(self):
        if not self.root.exists():
            return []
        names = []
        for folder in self.root.iterdir():
            try:
                self.find(folder.name)
            except ValueError:
                continue
            names.append(folder.name)
        return sorted(names)


def read_transcript(path):
    try:
        return path.with_suffix(".txt").read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeError):
        return ""


def resolve_transcript(mode, path, target):
    """Only ultimate cloning passes a transcript to the model."""
    if path is None:
        if mode != "auto":
            raise ValueError(f"{mode} 模式需要参考音频")
        return None
    if mode == "regular":
        return None
    text = read_transcript(path)
    if mode == "ultimate":
        if not text:
            raise ValueError(f"极致克隆需要有效的 UTF-8 转写文件 {path.with_suffix('.txt').name}")
        return text
    if not text:
        return None
    source = language(text)
    return text if source and source == language(target) else None


class VoiceCache:
    """One LRU per resident model. Never cache generated speech or user input."""

    def __init__(self, prepare, capacity=10):
        @lru_cache(maxsize=capacity)
        def cached(path, version, transcript):
            return prepare(path, transcript)

        self.cached = cached

    def resolve(self, path, mode, target):
        text = resolve_transcript(mode, path, target)
        if path is None:
            return None
        return self._features(path, text)

    def warm(self, path):
        self._features(path, None)
        if self.cached.cache_info().maxsize > 1 and (text := read_transcript(path)):
            self._features(path, text)

    def _features(self, path, text):
        path = path.resolve()
        if not path.is_file():
            raise ValueError(f"找不到参考音频 {path.name}")
        stat = path.stat()
        version = (stat.st_mtime_ns, stat.st_size, stat.st_ino)
        return self.cached(path, version, text)
