# Copyright (c) 2026 Ilya Sergeev. Licensed under the MIT License.

"""HuggingFace reference detection and sizing for code blocks.

Translates the established notebook practice — ``load_dataset("org/name")``,
``AutoModel.from_pretrained("org/name")`` — into ``hf://`` data-bridge URLs,
so the download happens *before* the container starts: the IO lands in the
measured download phase (honest cu_io / disk sizing, not billed as compute)
and the hub-cache layout (``#layout=cache``) lets the unmodified user code
find the pre-downloaded snapshot through ``HF_HOME``.

Only literal repo ids translate; dynamic references are reported back so the
adapter can warn that their IO will run inside execution.
"""

from __future__ import annotations

import ast
import fnmatch
import json
import os
import re
from pathlib import Path
from typing import Any

import httpx

# load_dataset() first args that are packaged builders, not Hub repos.
_DATASET_BUILDERS = frozenset({
    "json", "csv", "parquet", "text", "pandas", "arrow",
    "imagefolder", "audiofolder", "videofolder", "webdataset", "sql",
})

# Fragment appended to emitted URLs: hub-cache layout on the worker.
CACHE_FRAGMENT = "#layout=cache"


_SKIP = object()  # literal, but not a Hub repo (local path) — ignore silently


def _literal_repo_id(node: ast.Call):
    """First positional arg: repo id str, _SKIP (local path), or None (dynamic)."""
    if not node.args:
        return None
    arg = node.args[0]
    if not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)):
        return None
    repo_id = arg.value
    if repo_id.startswith((".", "/", "~")):
        return _SKIP
    return repo_id


def detect_hf_refs(code: str) -> tuple[list[str], list[str]]:
    """Detect HuggingFace Hub references in a code block.

    Returns ``(urls, dynamic)``:

    - *urls* — ``hf://datasets/...`` / ``hf://models/...`` for literal repo
      ids (first-appearance order, deduplicated), ready for ``data_urls``;
    - *dynamic* — human-readable descriptions of Hub calls whose repo id is
      not a literal (cannot be pre-fetched).
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return [], []

    urls: list[str] = []
    dynamic: list[str] = []
    seen: set[str] = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id == "load_dataset":
            kind = "datasets"
        elif isinstance(func, ast.Attribute) and func.attr == "from_pretrained":
            kind = "models"
        else:
            continue

        repo_id = _literal_repo_id(node)
        if repo_id is _SKIP:
            continue  # literal local path — nothing to pre-fetch
        if repo_id is None:
            name = func.id if isinstance(func, ast.Name) else f"...{func.attr}"
            dynamic.append(f"{name}(...)")
            continue
        if kind == "datasets" and repo_id in _DATASET_BUILDERS:
            continue  # packaged builder (local files), not a Hub repo

        url = f"hf://{kind}/{repo_id}"
        if url not in seen:
            seen.add(url)
            urls.append(url)

    return urls, dynamic


# A revision pinned to a commit never changes its files: its size is cached
# on disk and the Hub is asked once per (repo, commit, file scope).
_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def _cache_path() -> Path:
    root = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(root) / "krauncher" / "hf_sizes.json"


def _cache_load() -> dict[str, int]:
    try:
        return json.loads(_cache_path().read_text())
    except Exception:
        return {}


def _cache_store(cache: dict[str, int]) -> None:
    try:
        path = _cache_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(cache, sort_keys=True))
        tmp.replace(path)
    except Exception:
        pass


def _parse_hf_url(url: str) -> tuple[str, str, str | None, list[str]]:
    """``(api type, repo id, revision, allow patterns)`` of an ``hf://`` URL,
    read as the worker's data bridge reads it (cas-worker downloader.py)."""
    path, _, frag = url.removeprefix("hf://").partition("#")
    parts = path.strip("/").split("/")
    if parts[0] in ("datasets", "models"):
        repo_type, rest = parts[0], parts[1:]
    else:
        repo_type, rest = "models", parts
    revision = "/".join(rest[2:]) or None
    opts = dict(p.partition("=")[::2] for p in frag.split("&") if "=" in p)
    allow = [a.strip() for a in opts.get("allow", "").split(",") if a.strip()]
    return repo_type, "/".join(rest[:2]), revision, allow


def _allowed(name: str, allow: list[str]) -> bool:
    """snapshot_download's scoping: fnmatch, a pattern ending in / is a folder."""
    return not allow or any(fnmatch.fnmatch(name, a + "*" if a.endswith("/") else a) for a in allow)


async def hf_size_mb(urls: list[str], *, timeout: float = 5.0) -> float | None:
    """Total size (MB) of the files ``hf://`` URLs download, via the public Hub
    API, best-effort: the URL's revision and its ``#allow=`` scope are applied.

    Feeds the analysis phase (cu_io / disk) and the data bridge's declared
    download volume. Returns None when nothing could be resolved (private
    repo, network).
    """
    total = 0
    resolved = False
    cache = _cache_load()
    cache_dirty = False
    async with httpx.AsyncClient(timeout=timeout) as session:
        for url in urls:
            repo_type, repo_id, revision, allow = _parse_hf_url(url)
            key = f"{repo_type}/{repo_id}@{revision}#{','.join(allow)}"
            pinned = bool(revision and _COMMIT.match(revision))
            if pinned and key in cache:
                total += cache[key]
                resolved = True
                continue
            api = f"https://huggingface.co/api/{repo_type}/{repo_id}"
            if revision:
                api += f"/revision/{revision}"
            try:
                resp = await session.get(api, params={"blobs": "true"})
                if resp.status_code != 200:
                    continue
                siblings: list[dict[str, Any]] = resp.json().get("siblings") or []
                size = sum(s.get("size") or 0 for s in siblings
                           if _allowed(s.get("rfilename") or "", allow))
            except Exception:
                continue
            total += size
            resolved = True
            if pinned:
                cache[key] = size
                cache_dirty = True
    if cache_dirty:
        _cache_store(cache)
    return total / (1 << 20) if resolved else None


async def download_size_mb(urls: list[str], *, timeout: float = 5.0) -> float | None:
    """Total size (MB) of the data bridge's ``download_urls``, best-effort.

    ``hf://`` through :func:`hf_size_mb`; ``http(s)://`` by the Content-Length
    of a HEAD. ``s3://`` and URLs that give no length are left out (the client
    carries no S3 signer). None when nothing could be sized.
    """
    hf_urls = [u for u in urls if u.startswith("hf://")]
    total = await hf_size_mb(hf_urls, timeout=timeout) if hf_urls else None
    http_urls = [u for u in urls if u.startswith(("http://", "https://"))]
    if http_urls:
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as session:
            for url in http_urls:
                try:
                    resp = await session.head(url)
                    length = int(resp.headers.get("content-length") or 0)
                except Exception:
                    continue
                if resp.status_code == 200 and length > 0:
                    total = (total or 0.0) + length / (1 << 20)
    return total
