"""PsycAI backend package.

Everything in this module runs before any model library is imported, and the
order is load-bearing on macOS.

The problem: torch ships its own `libomp.dylib` (in `torch/lib/`) while the
LightGBM wheel links `@rpath/libomp.dylib`, which resolves to the Homebrew
copy. Two LLVM OpenMP runtimes end up live in one process, and the result is
either a segfault on the first LightGBM call (torch imported first) or a
deadlock while loading torch weights (LightGBM imported first) — both were
reproduced on this machine.

The fix, verified over repeated runs: pin OpenMP to a single thread before any
OpenMP runtime initialises, then import lightgbm ahead of torch. The models
here are small enough that single-threaded CPU inference is not a bottleneck.

To restore multithreading, launch the process with the interpreter pointed at
torch's copy of the runtime instead, so only one image is ever loaded:

    DYLD_LIBRARY_PATH="$(python -c 'import torch,os;print(os.path.dirname(torch.__file__)+"/lib")')" \\
        uvicorn app.main:app

That has to be set in the environment before exec — dyld reads it at process
start, so it cannot be set from inside Python.
"""

import os

# Must precede any import that initialises an OpenMP runtime. Only set when the
# operator has not chosen a value: raising this without the DYLD_LIBRARY_PATH
# workaround above re-opens the deadlock.
os.environ.setdefault("OMP_NUM_THREADS", "1")

try:  # pragma: no cover - only meaningful when the GBM backend is LightGBM
    import lightgbm as _lightgbm  # noqa: F401  (import order matters, see above)
except Exception:  # pragma: no cover - sklearn-hgb artifacts don't need it
    pass
