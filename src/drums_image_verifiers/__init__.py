"""Deterministic verifiers for image edit and image generation tasks.

Every verifier has the same shape as the desktop checkers in drums_tasks.verifier:

    check(kind, input, output, expected, **opts) -> {"score": 1.0 | 0.0, "info": {...}}

- `input`: the image the model was given (None for text-to-image);
- `output`: the image the model produced;
- `expected`: the task's expected state: the target image (`expected["target"]`) and whatever the check reads
  (change boxes, text, colours).

Images can be PIL images, numpy arrays (H, W, 3) or paths. A verifier never sees the model, the prompt or the other
tasks. `ready_check` is the gate a task passes before it is ready: the target passes, the unchanged input fails, and
the same call agrees with itself.

Kinds: `ui_state`, `masked_preservation`, `ocr_region`, `palette`. A custom verifier is a Python function
`verify(input, output, expected, **opts)` returning the same dict (`load_custom`).
"""
from __future__ import annotations

from .core import KINDS, VerifierError, as_array, check, load_custom, ready_check

__all__ = ["KINDS", "VerifierError", "as_array", "check", "load_custom", "ready_check"]
