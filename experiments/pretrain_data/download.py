"""Resumable HF dataset download into data/pretrain/<name>/.

usage: python -I download.py NAME REPO_ID REVISION PATTERN [PATTERN ...] [--workers N] [--dest DIR]
Re-running resumes (snapshot_download skips completed files).
--dest (default data/pretrain) is the parent dir; files land in DEST/NAME.
"""
import os, sys, time, argparse
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ap = argparse.ArgumentParser()
ap.add_argument("name"); ap.add_argument("repo"); ap.add_argument("revision")
ap.add_argument("patterns", nargs="+"); ap.add_argument("--workers", type=int, default=8)
ap.add_argument("--dest", default="data/pretrain")
a = ap.parse_args()
dest = os.path.join(ROOT, a.dest)
os.environ.setdefault("HF_HOME", os.path.join(dest, ".hf_home"))
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
from huggingface_hub import snapshot_download

out = os.path.join(dest, a.name)
os.makedirs(out, exist_ok=True)
for attempt in range(20):
    try:
        t = time.time()
        p = snapshot_download(repo_id=a.repo, repo_type="dataset", revision=a.revision,
                              allow_patterns=a.patterns, local_dir=out, max_workers=a.workers)
        print(f"DONE {a.name} -> {p} in {time.time()-t:.0f}s", flush=True)
        break
    except Exception as e:
        print(f"attempt {attempt} failed: {type(e).__name__}: {e}; retrying in 60s", flush=True)
        time.sleep(60)
else:
    sys.exit(1)
