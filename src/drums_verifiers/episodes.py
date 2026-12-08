"""Episode videos: the frames of a few sampled training episodes, kept so the Drums console can show the model at work.

The runner (templates/common/drums_rl.py, Reporter) turns this on for a training run by setting DRUMS_EPISODE_FRAMES to a
directory, after the console said the run records (`GET .../training-runs/<id>/recording`). It is off otherwise, and
then nothing here runs. When it is on:

* A rollout is sampled or not from its env id alone (`sampled`), so DrumsEnv and the rollout's tool server, which are
  separate processes, agree without talking. The share is DRUMS_EPISODE_SAMPLE (default 0.06: about 8 of a 128-episode
  step).
* For a sampled rollout, DrumsEnv writes the first screenshot and, once the episode is scored, `meta.json` (task,
  reward, validity, time). The tool server writes the screenshot after each action, with the action. Each frame is a WebP
  still at most 960 px wide (`FrameRecorder.write_frame`, the one place a frame is written).
* The runner (standard library only, so it reads these files itself: drums_rl.py `read_episode`) picks the best,
  median and worst reward of each step's sample, uploads those and deletes every frame it has read. A file `OFF` in the
  directory (the console said recording is off) stops all writes.

Never recorded: a desktop used to sign in to an app (`purpose == "app_login"` in its labels or the task's metadata).
Held-out tasks never reach a training rollout; the console refuses them as well.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

FRAMES_ENV = "DRUMS_EPISODE_FRAMES"
SAMPLE_ENV = "DRUMS_EPISODE_SAMPLE"
DEFAULT_SAMPLE = 0.06
WIDTH = 960
QUALITY = 60
MAX_FRAMES = 120
OFF_FILE = "OFF"


def sample_rate(env: dict | None = None) -> float:
    raw = (env if env is not None else os.environ).get(SAMPLE_ENV)
    try:
        rate = float(raw) if raw not in (None, "") else DEFAULT_SAMPLE
    except ValueError:
        rate = DEFAULT_SAMPLE
    return min(1.0, max(0.0, rate))


def sampled(env_id: str, rate: float) -> bool:
    """Whether the rollout on this env is recorded: the same answer in every process, from the env id alone."""
    if rate <= 0 or not env_id:
        return False
    if rate >= 1:
        return True
    h = int(hashlib.sha256(env_id.encode()).hexdigest()[:8], 16)
    return h < rate * 0x1_0000_0000


def is_app_login(*metas: dict | None) -> bool:
    """A desktop used to sign in to an app is never recorded: `purpose` (or `labels.purpose`) is "app_login" in any of
    the given metadata maps (the desktop's record, its labels, the task's data)."""
    for m in metas:
        if not isinstance(m, dict):
            continue
        labels = m.get("labels") if isinstance(m.get("labels"), dict) else {}
        if m.get("purpose") == "app_login" or labels.get("purpose") == "app_login":
            return True
    return False


def webp_frame(png: bytes, width: int = WIDTH, quality: int = QUALITY) -> tuple[bytes, int, int]:
    """The screenshot as a WebP still at most `width` px wide: (bytes, width, height)."""
    from PIL import Image
    im = Image.open(io.BytesIO(png)).convert("RGB")
    if im.width > width:
        im = im.resize((width, max(1, round(im.height * width / im.width))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=quality, method=4)
    return buf.getvalue(), im.width, im.height


class FrameRecorder:
    """The frames of one sampled rollout, in `<root>/<env id>/`: `NNN.webp` and `NNN.json` (the action that led to the
    frame, and when), then `meta.json` once the episode is scored."""

    def __init__(self, root: Path, env_id: str):
        self.root = root
        self.dir = root / env_id
        self.env_id = env_id

    @classmethod
    def for_env(cls, env_id: str | None, *metas: dict | None, root: str | os.PathLike | None = None,
                rate: float | None = None) -> FrameRecorder | None:
        """The recorder of this rollout, or None: recording off, not sampled, stopped by the console, or an app-login
        desktop."""
        base = root if root is not None else os.environ.get(FRAMES_ENV)
        if not base or not env_id or is_app_login(*metas):
            return None
        r = cls(Path(base), env_id)
        if r.stopped() or not sampled(env_id, sample_rate() if rate is None else rate):
            return None
        return r

    def stopped(self) -> bool:
        return (self.root / OFF_FILE).exists()

    def write_frame(self, png: bytes, action: dict | None = None) -> bool:
        """The one place a frame is written. Returns False when nothing was written (stopped, full, or an error: a
        recording problem never touches the episode)."""
        try:
            if self.stopped():
                return False
            self.dir.mkdir(parents=True, exist_ok=True)
            n = len(list(self.dir.glob("*.webp")))
            if n >= MAX_FRAMES:
                return False
            data, w, h = webp_frame(png)
            (self.dir / f"{n:03d}.json").write_text(json.dumps({"action": action, "t": round(time.time(), 3), "width": w, "height": h}))
            tmp = self.dir / f".{n:03d}.webp.tmp"
            tmp.write_bytes(data)
            tmp.rename(self.dir / f"{n:03d}.webp")
            return True
        except Exception:  # noqa: BLE001 - recording is best effort
            return False

    def finish(self, meta: dict) -> bool:
        """The episode's facts, written last (atomically), which marks the frames complete for the runner."""
        try:
            if self.stopped() or not self.dir.is_dir():
                return False
            tmp = self.dir / ".meta.json.tmp"
            tmp.write_text(json.dumps({**meta, "env": self.env_id, "t_end": round(time.time(), 3)}, default=str))
            tmp.rename(self.dir / "meta.json")
            return True
        except Exception:  # noqa: BLE001
            return False
