# SPDX-License-Identifier: Apache-2.0
"""Download a Hugging Face model repository with the Python standard library only.

    python3 scripts/hf_download.py ORG/NAME DEST [--revision main] [--jobs 4]

Every file of the repository goes to DEST/<path>. A file is written to <path>.part first and renamed
when complete, so an interrupted download resumes where it stopped (HTTP range requests). Large (LFS)
files are checked against the SHA-256 the Hub publishes; small files against their size. DEST/.complete
is written once everything is in place. HF_TOKEN (or HUGGING_FACE_HUB_TOKEN) is sent when set, for
gated repositories. HF_ENDPOINT overrides https://huggingface.co.
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
CHUNK = 8 << 20
_print_lock = threading.Lock()


def request(url, headers=None):
    h = {"User-Agent": "crocinfer-download/1"}
    if TOKEN:
        h["Authorization"] = f"Bearer {TOKEN}"
    h.update(headers or {})
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60)


def say(msg):
    with _print_lock:
        print(msg, flush=True)


def list_files(repo, revision):
    url = f"{ENDPOINT}/api/models/{repo}/tree/{urllib.parse.quote(revision, safe='')}?recursive=true"
    try:
        with request(url) as r:
            entries = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            sys.exit(f"{repo}: access denied (HTTP {e.code}). If the model is gated, accept its terms on "
                     f"{ENDPOINT}/{repo} and set HF_TOKEN.")
        if e.code == 404:
            sys.exit(f"{repo}: not found on {ENDPOINT} (HTTP 404)")
        raise
    return [e for e in entries if e.get("type") == "file"]


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(CHUNK):
            h.update(b)
    return h.hexdigest()


def fetch(repo, revision, entry, dest):
    rel = entry["path"]
    size = entry.get("size", 0)
    lfs = entry.get("lfs") or {}
    sha = lfs.get("oid")
    size = lfs.get("size", size)
    out = os.path.join(dest, rel)
    if os.path.exists(out) and os.path.getsize(out) == size:
        return rel, "present"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    part = out + ".part"
    url = f"{ENDPOINT}/{repo}/resolve/{urllib.parse.quote(revision, safe='')}/{urllib.parse.quote(rel)}"
    for attempt in range(1, 6):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            os.remove(part)
            have = 0
        try:
            if have < size:
                headers = {"Range": f"bytes={have}-"} if have else {}
                with request(url, headers) as r, open(part, "ab" if have and r.status == 206 else "wb") as f:
                    if have and r.status != 206:
                        have = 0  # the server ignored the range: start over
                    t0, done = time.time(), have
                    while b := r.read(CHUNK):
                        f.write(b)
                        done += len(b)
                        if size >= 1 << 30 and time.time() - t0 > 30:
                            say(f"  {rel}: {done / size:5.1%} of {size / 1e9:.1f} GB")
                            t0 = time.time()
            got = os.path.getsize(part)
            if got != size:
                raise IOError(f"size {got}, expected {size}")
            if sha and sha256_of(part) != sha:
                os.remove(part)
                raise IOError("SHA-256 mismatch (downloaded again)")
            os.replace(part, out)
            return rel, f"{size / 1e9:.2f} GB" if size >= 1e8 else "ok"
        except (urllib.error.URLError, IOError, TimeoutError, ConnectionError) as e:
            if attempt == 5:
                raise RuntimeError(f"{rel}: {e}") from e
            say(f"  {rel}: {e}; retrying ({attempt}/5)")
            time.sleep(5 * attempt)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("repo")
    ap.add_argument("dest")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    os.makedirs(a.dest, exist_ok=True)
    files = list_files(a.repo, a.revision)
    total = sum((e.get("lfs") or {}).get("size", e.get("size", 0)) for e in files)
    say(f"{a.repo}: {len(files)} files, {total / 1e9:.1f} GB -> {a.dest}")
    with concurrent.futures.ThreadPoolExecutor(max(1, a.jobs)) as ex:
        for rel, status in ex.map(lambda e: fetch(a.repo, a.revision, e, a.dest), files):
            say(f"  {rel}: {status}")
    with open(os.path.join(a.dest, ".complete"), "w") as f:
        f.write(f"{a.repo}@{a.revision}\n")
    say("download complete")


if __name__ == "__main__":
    main()
