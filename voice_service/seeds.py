"""Optional, locally reviewed seeds for the first two adaptive clauses."""
from contextlib import contextmanager
from functools import lru_cache
import json
import logging
from weakref import ref


@lru_cache(maxsize=32)
def _profiles(contents):
    entries = {}
    seen = set()
    for profile in json.loads(contents):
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
                tempo = profile.get("tempo", {}).get(str(seed), 1.0)
                if type(tempo) not in (float, int) or not 0.9 <= tempo <= 1.0:
                    tempo = 1.0
                entries[text, *key, language] = seed, tempo
                auto = text, *key, "auto"
                # Ambiguous hints must not silently select a different language.
                entries[auto] = None if auto in entries else (seed, tempo)
    return entries


def _selection(prompt, text, mode, steps, language):
    path = prompt.with_name("seeds.json")
    try:
        # Same-size edits can share a timestamp. Cache parsing by file contents.
        profiles = _profiles(path.read_bytes())
        return profiles.get((text, mode, steps, language))
    except FileNotFoundError:
        return None
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        logging.getLogger(__name__).warning("Ignoring invalid seed archive %s", path)
        return None


def lookup(prompt, text, mode, steps, language):
    entry = _selection(prompt, text, mode, steps, language)
    return entry[0] if entry else None


@contextmanager
def seeded(link, voice, text, steps, device):
    """Save only RNG state, never pin a cached GPU prompt during a client pause."""
    first, link.started = not link.started, True
    current, link.tempo = link.tempo, 1.0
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
        entry = _selection(link.path, text, mode, steps, link.language)
        if entry is None:
            yield
            return
        seed, link.tempo = entry
    elif previous is None or previous[0]() is not source:
        yield
        return
    else:
        link.tempo = current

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
