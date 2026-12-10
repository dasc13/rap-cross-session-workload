# run_manifest.py -- provenance record written by every C1-related script (plan v1.2, section 8).
import os, sys, json, hashlib, platform, subprocess, datetime

_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, ".."))


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def git_state():
    def run(*a):
        try:
            return subprocess.check_output(["git", "-C", ROOT, *a], stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    dirty = run("status", "--porcelain", "--untracked-files=all", "--", "src/*.py", "doc/Paper1_Locked_Analysis_Plan.md")
    return {"commit": run("rev-parse", "HEAD"), "clean": dirty == "", "uncommitted_or_untracked": dirty or ""}


def versions():
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for m in ("numpy", "scipy", "pandas", "torch", "mne", "braindecode", "timm"):
        try:
            out[m] = __import__(m).__version__
        except Exception:
            pass
    try:
        import torch
        out["cuda"] = torch.version.cuda
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:
        pass
    return out


def write(out_dir, script, args, extra=None, hash_files=()):
    rec = {
        "script": script,
        "timestamp_local": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": sys.argv,
        "args": vars(args) if hasattr(args, "__dict__") else args,
        "git": git_state(),
        "versions": versions(),
        "input_sha256": {os.path.relpath(p, ROOT): sha256(p) for p in hash_files if os.path.exists(p)},
    }
    rec.update(extra or {})
    path = os.path.join(out_dir, "run_manifest.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=2, default=str)
    return path
