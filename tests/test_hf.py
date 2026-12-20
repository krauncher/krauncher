# Copyright (c) 2026 Ilya Sergeev. Licensed under the MIT License.

"""Tests for HuggingFace reference detection and sizing (krauncher.hf)."""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from krauncher.hf import detect_hf_refs, hf_size_mb


def test_detect_load_dataset_literal():
    urls, dynamic = detect_hf_refs('ds = load_dataset("ylecun/mnist")\n')
    assert urls == ["hf://datasets/ylecun/mnist"]
    assert dynamic == []


def test_detect_canonical_dataset_id():
    urls, _ = detect_hf_refs('ds = load_dataset("imdb", split="train")\n')
    assert urls == ["hf://datasets/imdb"]


def test_detect_from_pretrained_model():
    code = 'model = AutoModel.from_pretrained("bert-base-uncased")\n'
    urls, _ = detect_hf_refs(code)
    assert urls == ["hf://models/bert-base-uncased"]


def test_builders_are_not_hub_repos():
    urls, dynamic = detect_hf_refs('ds = load_dataset("json", data_files="x.json")\n')
    assert urls == [] and dynamic == []


def test_local_paths_skipped():
    code = (
        'm = AutoModel.from_pretrained("./checkpoint")\n'
        'ds = load_dataset("/data/mydir")\n'
    )
    urls, dynamic = detect_hf_refs(code)
    assert urls == [] and dynamic == []


def test_dynamic_reference_reported():
    code = "name = pick_model()\nm = AutoModel.from_pretrained(name)\n"
    urls, dynamic = detect_hf_refs(code)
    assert urls == []
    assert dynamic == ["...from_pretrained(...)"]


def test_dedup_and_order():
    code = (
        'a = load_dataset("org/ds1")\n'
        'b = AutoTokenizer.from_pretrained("org/m1")\n'
        'c = load_dataset("org/ds1")\n'
    )
    urls, _ = detect_hf_refs(code)
    assert urls == ["hf://datasets/org/ds1", "hf://models/org/m1"]


def test_syntax_error_is_empty():
    assert detect_hf_refs("def broken(:\n") == ([], [])


def _mock_session(payloads: dict[str, dict]):
    """AsyncClient mock: URL path suffix -> JSON payload."""
    session = AsyncMock()
    session.__aenter__.return_value = session

    async def _get(url, params=None):
        resp = MagicMock()
        for suffix, payload in payloads.items():
            if url.endswith(suffix):
                resp.status_code = 200
                resp.json.return_value = payload
                return resp
        resp.status_code = 404
        return resp

    session.get = _get
    return session


def test_hf_size_mb_sums_siblings():
    payloads = {
        "datasets/ylecun/mnist": {"siblings": [{"size": 10 << 20}, {"size": 1 << 20}]},
    }
    with patch("krauncher.hf.httpx.AsyncClient", return_value=_mock_session(payloads)):
        size = asyncio.run(hf_size_mb(["hf://datasets/ylecun/mnist"]))
    assert size == 11.0


def test_hf_size_mb_none_when_unresolved():
    with patch("krauncher.hf.httpx.AsyncClient", return_value=_mock_session({})):
        assert asyncio.run(hf_size_mb(["hf://datasets/none/gone"])) is None


def test_hf_size_mb_partial_resolution():
    payloads = {"models/org/m1": {"siblings": [{"size": 2 << 20}]}}
    with patch("krauncher.hf.httpx.AsyncClient", return_value=_mock_session(payloads)):
        size = asyncio.run(hf_size_mb(["hf://models/org/m1", "hf://datasets/none/gone"]))
    assert size == 2.0


SHA = "ac9b0614ab3cd7f77219e18ba494dfd93956c348"


def test_hf_size_mb_applies_revision_and_allow(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    payloads = {f"models/org/m/revision/{SHA}": {"siblings": [
        {"rfilename": "model.ckpt", "size": 8 << 20},
        {"rfilename": "config.json", "size": 1 << 20},
        {"rfilename": "other.bin", "size": 100 << 20},
    ]}}
    url = f"hf://models/org/m/{SHA}#allow=model.ckpt,*.json"
    with patch("krauncher.hf.httpx.AsyncClient", return_value=_mock_session(payloads)):
        assert asyncio.run(hf_size_mb([url])) == 9.0


def test_hf_size_mb_caches_a_pinned_commit_only(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    pinned = f"hf://models/org/m/{SHA}"
    payloads = {f"models/org/m/revision/{SHA}": {"siblings": [{"rfilename": "w", "size": 3 << 20}]},
                "models/org/m/revision/main": {"siblings": [{"rfilename": "w", "size": 5 << 20}]}}
    with patch("krauncher.hf.httpx.AsyncClient", return_value=_mock_session(payloads)):
        assert asyncio.run(hf_size_mb([pinned, "hf://models/org/m/main"])) == 8.0
    # the Hub gone: the pinned commit answers from the cache, the branch does not
    with patch("krauncher.hf.httpx.AsyncClient", return_value=_mock_session({})):
        assert asyncio.run(hf_size_mb([pinned])) == 3.0
        assert asyncio.run(hf_size_mb(["hf://models/org/m/main"])) is None


def test_download_size_mb_adds_http_lengths_and_skips_s3(tmp_path, monkeypatch):
    from krauncher.hf import download_size_mb
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    session = _mock_session({f"models/org/m/revision/{SHA}": {"siblings": [{"rfilename": "w", "size": 4 << 20}]}})

    async def _head(url):
        resp = MagicMock()
        resp.status_code = 200 if url.endswith("a.tar.gz") else 404
        resp.headers = {"content-length": str(2 << 20)}
        return resp

    session.head = _head
    urls = [f"hf://models/org/m/{SHA}", "https://x/a.tar.gz", "https://x/gone", "s3://b/clip.mp4"]
    with patch("krauncher.hf.httpx.AsyncClient", return_value=session):
        assert asyncio.run(download_size_mb(urls)) == 6.0
