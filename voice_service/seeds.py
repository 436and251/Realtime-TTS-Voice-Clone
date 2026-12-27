"""Optional, locally reviewed seeds for the first two adaptive clauses."""
from contextlib import contextmanager
from functools import lru_cache
import json
import logging
from weakref import ref


@lru_cache(maxsize=32)
def _read(path, version):
    entries = {}
    seen = set()
    for profile in json.loads(path.read_text(encoding="utf-8-sig")):
        key = profile["mode"], profile["steps"]
        language = profile["language"]
        if (key, language) in seen or language == "auto":
            raise ValueError("Expected unique profiles with explicit languages")
        seen.add((key, language))
        blocked = profile.get("rejected", [])
        if not isinstance(blocked, list) or any(type(n) is not int for n in blocked):
            raise ValueError("Expected a list of rejected seed integers")
        rejected = set(blocked)
        for text, seed in profile["approved"].items():
            if type(seed) is int and 0 <= seed < 2**64 and seed not in rejected:
                entries[text, *key, language] = seed
                auto = text, *key, "auto"
                # Ambiguous hints must not silently select a different language.
                entries[auto] = None if auto in entries else seed
    return entries


def lookup(prompt, text, mode, steps, language):
    path = prompt.with_name("seeds.json")
    try:
        stat = path.stat()
        profiles = _read(path, (stat.st_mtime_ns, stat.st_size, stat.st_ino))
        return profiles.get((text, mode, steps, language))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        logging.getLogger(__name__).warning("Ignoring invalid seed archive %s", path)
        return None


@contextmanager
def seeded(link, voice, text, steps, device):
    """Save only RNG state, never pin a cached GPU prompt during a client pause."""
    first, link.started = not link.started, True
    if link.path is None or not voice or device == "mps":
        yield
        return
    source = voice.get("ref_audio_feat")
    if source is None:
        yield
        return
    previous, link.rng = link.rng, None
    if first:
        mode = "ultimate" if voice.get("mode") == "ref_continuation" else "regular"
        seed = lookup(link.path, text, mode, steps, link.language)
        if seed is None:
            yield
            return
    elif previous is None or previous[0]() is not source:
        yield
        return

    import torch

    target = torch.device(device)
    generator = (torch.cuda.default_generators[target.index]
                 if target.type == "cuda" else torch.default_generator)
    original = generator.get_state()
    try:
        if previous is None:
            generator.manual_seed(seed)
        else:
            generator.set_state(previous[1])
        yield
        if previous is None:
            link.rng = ref(source), generator.get_state()
    finally:
        generator.set_state(original)
