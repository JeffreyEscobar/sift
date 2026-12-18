"""Datasets: a bundled product-docs sample and the public SciFact benchmark."""

from __future__ import annotations

import json
import tarfile
import urllib.request
from importlib import resources
from pathlib import Path

from sift_rag.types import Document, Query

_SCIFACT_FILES = {"corpus.jsonl", "claims_dev.jsonl", "claims_train.jsonl"}
SCIFACT_URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"


def _read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def load_sample() -> tuple[list[Document], list[Query]]:
    root = resources.files("sift_rag") / "data"
    with resources.as_file(root) as base:
        docs = [
            Document(d["id"], d["text"], d.get("title", ""))
            for d in _read_jsonl(Path(base) / "corpus.jsonl")
        ]
        queries = [
            Query(q["id"], q["query"], frozenset(q["relevant"]))
            for q in _read_jsonl(Path(base) / "queries.jsonl")
        ]
    return docs, queries


def download_scifact(dest: Path) -> Path:
    """SciFact (Wadden et al., 2020): 5,183 abstracts and expert-written claims.
    License CC BY-NC 2.0, so it is downloaded on demand, not committed."""
    target = dest / "scifact"
    if (target / "corpus.jsonl").exists():
        return target
    dest.mkdir(parents=True, exist_ok=True)
    archive = dest / "scifact.tar.gz"
    urllib.request.urlretrieve(SCIFACT_URL, archive)
    with tarfile.open(archive) as tar:
        for member in tar.getmembers():
            name = Path(member.name).name
            if member.isfile() and name in _SCIFACT_FILES:
                extracted = tar.extractfile(member)
                assert extracted is not None
                target.mkdir(parents=True, exist_ok=True)
                (target / name).write_bytes(extracted.read())
    archive.unlink()
    return target


def load_scifact(dest: Path, split: str = "dev") -> tuple[list[Document], list[Query]]:
    base = download_scifact(dest)
    docs = [
        Document(str(d["doc_id"]), " ".join(d["abstract"]), d["title"])
        for d in _read_jsonl(base / "corpus.jsonl")
    ]
    queries = []
    for c in _read_jsonl(base / f"claims_{split}.jsonl"):
        relevant = frozenset(str(x) for x in (c.get("cited_doc_ids") or []))
        if relevant:
            queries.append(Query(str(c["id"]), c["claim"], relevant))
    return docs, queries
