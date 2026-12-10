"""Loaded by every Python process of a supervised (SFT) run when drums_rl puts this directory on PYTHONPATH, which it
does only for [sft] loader_sharing_strategy. It does nothing unless DRUMS_LOADER_SHARING_STRATEGY is set.

prime-rl's SFT DataLoader worker (forked, as usual) hands decoded screenshots to the trainer as shared-memory tensors;
it segfaulted intermittently. With "file_system", torch shares those tensors through named files instead of passing
file descriptors. prime-rl does not expose this, so it is set here, before prime-rl runs. torch is imported only when
the variable is set."""
import os

_strategy = os.environ.get("DRUMS_LOADER_SHARING_STRATEGY", "")
if _strategy == "file_system":
    try:
        import torch.multiprocessing
    except ImportError:            # a process of the tree without torch (the system Python): nothing to set
        pass
    else:
        torch.multiprocessing.set_sharing_strategy(_strategy)
