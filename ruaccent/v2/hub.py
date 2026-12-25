"""Stdlib-only Hugging Face Hub downloader with atomic writes and HTTP Range resume.

Uses the Hub's tree-listing and file-resolve endpoints directly via ``urllib`` so v2 requires no
``huggingface_hub`` dependency. Files are cached under ``~/.cache/ruaccent/<repo>/<revision>/``
(overridable via ``RUACCENT_CACHE`` or the ``cache`` argument). Set ``HF_TOKEN`` for private repos.
"""
import json
import os
import shutil
import sys
import urllib.error
import urllib.request
from pathlib import Path

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
USER_AGENT = "ruaccent/2"


def _request(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    return req


def cache_dir(cache=None):
    if cache:
        return Path(cache)
    env = os.environ.get("RUACCENT_CACHE")
    if env:
        return Path(env)
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "ruaccent"


def list_files(repo, revision="main"):
    """-> [(path, size)] for every file in the repository. The listing is paginated; follow the Link header."""
    url = f"{ENDPOINT}/api/models/{repo}/tree/{revision}?recursive=1"
    out = []
    while url:
        with urllib.request.urlopen(_request(url), timeout=60) as r:
            out += [(i["path"], i.get("size", 0)) for i in json.load(r) if i.get("type") == "file"]
            link = r.headers.get("Link", "")
        url = None
        for part in link.split(","):
            if 'rel="next"' in part and "<" in part:
                url = part[part.index("<") + 1: part.index(">")]
    return out


def download(repo, patterns=(), revision="main", cache=None, quiet=False):
    """Download every file whose path starts with one of `patterns` (all of them when empty).

    Returns the local directory that mirrors the repository root.
    """
    root = cache_dir(cache) / repo.replace("/", "--") / revision
    root.mkdir(parents=True, exist_ok=True)
    prefixes = tuple(p.rstrip("*") for p in patterns) or ("",)
    wanted = [(p, n) for p, n in list_files(repo, revision) if p.startswith(prefixes)]
    if not wanted:
        raise RuntimeError(f"{repo}@{revision} has no files matching {list(prefixes)}")
    for path, size in wanted:
        dst = root / path
        if dst.exists() and (not size or dst.stat().st_size == size):
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = f"{ENDPOINT}/{repo}/resolve/{revision}/{path}"
        tmp = dst.with_suffix(dst.suffix + ".part")
        have = tmp.stat().st_size if tmp.exists() else 0
        if have and size and have >= size:        # a stale .part from an interrupted run of a different revision
            tmp.unlink()
            have = 0
        if not quiet:
            print(f"ruaccent: downloading {path} ({size / 1e6:.1f} MB"
                  f"{f', resuming at {have / 1e6:.1f} MB' if have else ''})", file=sys.stderr, flush=True)
        req = _request(url)
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                # a server that ignores Range answers 200 and sends the whole file: start over rather than append
                mode = "ab" if have and r.status == 206 else "wb"
                with open(tmp, mode) as f:
                    shutil.copyfileobj(r, f, 1 << 20)
        except urllib.error.HTTPError as e:
            if e.code == 416:                     # "range not satisfiable": the .part is already the whole file
                pass
            else:
                tmp.unlink(missing_ok=True)
                raise RuntimeError(f"cannot download {url}: HTTP {e.code}. "
                                   f"For a private repository set HF_TOKEN.") from None
        got_size = tmp.stat().st_size
        if size and got_size != size:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(f"{path}: got {got_size} bytes, the listing says {size}")
        tmp.replace(dst)
    return root
