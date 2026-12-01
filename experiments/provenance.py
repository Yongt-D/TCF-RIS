"""Run provenance for result JSON files: commit, command, environment, hardware."""
from __future__ import annotations
import os, platform, subprocess, sys, time


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=os.path.dirname(os.path.abspath(__file__)),
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return None


def collect(**extra):
    """Return a dict to store under the "provenance" key of a result JSON."""
    commit = _git("rev-parse", "HEAD")
    if commit is not None:
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no"))
    else:   # deployed with git archive on a machine without git: REVISION holds the archived commit, dirty is unknown
        rev = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "REVISION")
        commit, dirty = (open(rev).read().strip() if os.path.exists(rev) else None), None
    info = {"commit": commit, "dirty": dirty,
            "command": [sys.executable, *sys.argv], "host": platform.node(), "platform": platform.platform(),
            "python": platform.python_version(), "recorded": time.strftime("%F %T %z")}
    try:
        import torch
        info.update(torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
    except ImportError:
        pass
    for mod in ("torchvision", "open_clip", "numpy"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    info.update(extra)
    return info
