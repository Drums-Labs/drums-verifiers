"""Loaded by every Python process of a supervised (SFT) run when drums_rl puts this directory on PYTHONPATH, which it
does only for [sft] loader_start_method. It does nothing unless DRUMS_LOADER_START_METHOD is set.

prime-rl's SFT DataLoader forks its worker from a trainer that has already started CUDA and compiled its kernels; on
screenshot conversations that worker segfaulted intermittently. A forkserver (or spawn) worker starts from a clean
process instead. prime-rl does not expose the DataLoader's multiprocessing context, so the default start method is set
here, before prime-rl runs."""
import os

_method = os.environ.get("DRUMS_LOADER_START_METHOD", "")
if _method in ("forkserver", "spawn"):
    import multiprocessing

    multiprocessing.set_start_method(_method, force=True)
