"""The stdlib downloader. The network part runs only with RUACCENT_TEST_NETWORK=1."""
import os
from pathlib import Path

import pytest

from ruaccent.v2 import hub


def test_cache_dir_precedence(tmp_path, monkeypatch):
    monkeypatch.delenv("RUACCENT_CACHE", raising=False)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    assert hub.cache_dir() == tmp_path / "ruaccent"
    monkeypatch.setenv("RUACCENT_CACHE", str(tmp_path / "x"))
    assert hub.cache_dir() == tmp_path / "x"
    assert hub.cache_dir(tmp_path / "y") == tmp_path / "y"     # the argument wins over the environment


def test_pipeline_resolve_fetches_tier_dirs_and_stress_patch(tmp_path, monkeypatch):
    from ruaccent.v2.pipeline import Pipeline

    seen = {}

    def fake_download(repo, patterns=(), revision="main", cache=None, quiet=False):
        seen.update(repo=repo, patterns=patterns)
        return tmp_path

    monkeypatch.setattr(hub, "download", fake_download)
    Pipeline._resolve(None, None, "small")
    assert "stress_patch.json.gz" in seen["patterns"]
    assert "homograph_small/" in seen["patterns"]
    assert "stress_small/" in seen["patterns"]
    assert "dictionary/" not in seen["patterns"]

    seen.clear()
    Pipeline._resolve(None, None, "small", use_dictionary=True)
    assert "dictionary/" in seen["patterns"]


def test_request_adds_auth_header_when_hf_token_set(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "secret-tok")
    req = hub._request("https://huggingface.co/test")
    assert req.get_header("Authorization") == "Bearer secret-tok"
    assert req.get_header("User-agent") == hub.USER_AGENT


def test_list_files_follows_pagination(monkeypatch):
    import io
    import json
    import urllib.request

    pages = {
        f"{hub.ENDPOINT}/api/models/org/repo/tree/main?recursive=1": (
            json.dumps([{"type": "file", "path": "a/x.bin", "size": 4}, {"type": "directory", "path": "a"}]).encode(),
            f'<{hub.ENDPOINT}/page2>; rel="next"',
        ),
        f"{hub.ENDPOINT}/page2": (
            json.dumps([{"type": "file", "path": "b/y.bin", "size": 3}]).encode(),
            "",
        ),
    }

    class FakeResp(io.BytesIO):
        def __init__(self, body, link):
            super().__init__(body)
            self.headers = {"Link": link}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=60: FakeResp(*pages[req.full_url]))
    assert hub.list_files("org/repo") == [("a/x.bin", 4), ("b/y.bin", 3)]


def test_download_offline_atomic_resume_and_errors(tmp_path, monkeypatch):
    import io
    import urllib.error
    import urllib.request

    payload = b"hello world"
    monkeypatch.setattr(hub, "list_files", lambda repo, rev="main": [("dir/f.bin", len(payload))])

    # 1. no matching pattern raises
    with pytest.raises(RuntimeError, match="no files matching"):
        hub.download("org/repo", ["other/"], cache=tmp_path, quiet=True)

    # 2. fresh download writes atomically and removes .part
    class FakeResp(io.BytesIO):
        def __init__(self, data, status=200):
            super().__init__(data)
            self.status = status

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    calls = []

    def fake_open(req, timeout=120):
        calls.append(req.get_header("Range"))
        rng = req.get_header("Range")
        if rng and rng.startswith("bytes="):
            off = int(rng.split("=")[1].rstrip("-"))
            return FakeResp(payload[off:], status=206)
        return FakeResp(payload, status=200)

    monkeypatch.setattr(urllib.request, "urlopen", fake_open)
    root = hub.download("org/repo", ["dir/"], cache=tmp_path, quiet=True)
    dst = root / "dir/f.bin"
    assert dst.read_bytes() == payload and not list(root.rglob("*.part"))
    assert calls == [None]

    # 3. second call skips existing file of matching size
    hub.download("org/repo", ["dir/"], cache=tmp_path, quiet=True)
    assert calls == [None]

    # 4. partial .part resumes via HTTP 206 Range
    dst.unlink()
    part = dst.with_suffix(".bin.part")
    part.write_bytes(payload[:5])
    hub.download("org/repo", ["dir/"], cache=tmp_path, quiet=True)
    assert dst.read_bytes() == payload and calls[-1] == "bytes=5-"

    # 5. HTTP 401 cleans .part and mentions HF_TOKEN
    dst.unlink()

    def raise_401(req, timeout=120):
        raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, None)

    monkeypatch.setattr(urllib.request, "urlopen", raise_401)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        hub.download("org/repo", ["dir/"], cache=tmp_path, quiet=True)
    assert not part.exists()

    # 6. size mismatch cleans .part and raises
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=120: FakeResp(b"short", status=200))
    with pytest.raises(RuntimeError, match="got 5 bytes"):
        hub.download("org/repo", ["dir/"], cache=tmp_path, quiet=True)
    assert not part.exists()


@pytest.mark.skipif(not os.environ.get("RUACCENT_TEST_NETWORK"), reason="set RUACCENT_TEST_NETWORK=1")
def test_download_and_skip(tmp_path):
    f = "dictionary/omographs.json.gz"
    root = hub.download("ruaccent/accentuator", [f], cache=tmp_path, quiet=True)
    got = root / f
    assert got.exists() and got.stat().st_size > 1000
    before = got.stat().st_mtime_ns
    hub.download("ruaccent/accentuator", [f], cache=tmp_path, quiet=True)
    assert got.stat().st_mtime_ns == before        # already there: not fetched again
    assert not list(Path(root).rglob("*.part"))    # no leftovers


@pytest.mark.skipif(not os.environ.get("RUACCENT_TEST_NETWORK"), reason="set RUACCENT_TEST_NETWORK=1")
def test_unknown_pattern_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="no files matching"):
        hub.download("ruaccent/accentuator", ["does-not-exist/"], cache=tmp_path, quiet=True)


@pytest.mark.skipif(not os.environ.get("RUACCENT_TEST_NETWORK"), reason="set RUACCENT_TEST_NETWORK=1")
def test_resume_continues_a_partial_file(tmp_path):
    """A 700 MB model on a flaky link must not start over: the .part is continued with a Range request."""
    import urllib.request

    f = "nn/nn_omograph/tiny2.1/model.onnx"
    root = tmp_path / "ruaccent--accentuator" / "main"
    (root / f).parent.mkdir(parents=True, exist_ok=True)
    head = root / (f + ".part")
    req = hub._request(f"{hub.ENDPOINT}/ruaccent/accentuator/resolve/main/{f}")
    with urllib.request.urlopen(req, timeout=60) as r:
        head.write_bytes(r.read(1_000_000))
    hub.download("ruaccent/accentuator", [f], cache=tmp_path, quiet=True)
    done = root / f
    assert done.exists() and done.stat().st_size > 1_000_000
    assert not list(root.rglob("*.part"))
