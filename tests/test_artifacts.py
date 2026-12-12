"""Check distribution completeness without a network connection."""

import gzip
import hashlib
import json
from pathlib import Path
import re

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_score_integrity_and_fields():
    archive = ROOT / "reproduction" / "table1_pi05"
    lines = (archive / "SHA256SUMS").read_text().splitlines()
    assert len(lines) == 6
    for line in lines:
        expected, name = line.split()
        payload = (archive / name).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == expected
        for row in json.loads(gzip.decompress(payload)):
            assert set(row) == {"task", "episode", "rollout_seed", "label", "scores"}
            assert all(
                isinstance(row[k], int)
                for k in ("task", "episode", "rollout_seed", "label")
            )


def test_media_inventory():
    directory = ROOT / "docs"
    runs = json.loads(
        (directory / "runs.js").read_text().split("=", 1)[1].strip().rstrip(";")
    )
    assert len(runs) == 9
    for run, info in runs.items():
        assert info["alarm"] is None or 0 <= info["alarm"] < info["frames"]
        for view in ("alarm", "layer", "all"):
            video = directory / "media" / f"{run}-{view}.mp4"
            with video.open("rb") as f:
                assert f.read(8)[4:] == b"ftyp"


def test_citation_and_local_links():
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text())
    assert len(citation["authors"]) == 10
    assert citation["preferred-citation"]["authors"] == citation["authors"]
    for path in ROOT.rglob("*.md"):
        if any(part.startswith(".") for part in path.relative_to(ROOT).parts):
            continue
        for target in re.findall(r"\]\(([^)]+)\)", path.read_text()):
            if not target.startswith(("https://", "#")):
                assert (path.parent / target.split("#")[0]).exists(), (path, target)
