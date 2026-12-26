from pathlib import Path


def test_code_files_have_at_most_300_lines():
    root = Path(__file__).resolve().parents[1]
    excluded = {"pretrained_models", "references", "outputs", "venv", "node_modules"}
    oversized = {}
    for file in root.rglob("*.py"):
        path = file.relative_to(root)
        if any(p.startswith(".") or p in excluded for p in path.parts):
            continue
        count = len(file.read_text(encoding="utf-8").splitlines())
        if count > 300:
            oversized[str(path)] = count
    assert not oversized, oversized
