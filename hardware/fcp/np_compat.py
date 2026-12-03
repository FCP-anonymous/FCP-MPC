"""Let numpy 1.x unpickle objects written by numpy >= 2.

numpy 2 moved ``numpy.core`` to ``numpy._core``; pickles from a numpy-2 env
reference ``numpy._core.multiarray``.  Registering aliases makes such pickles
load in the numpy-1 robot env.  Import for its side effect; a no-op on numpy 2.
"""
import sys

import numpy as _np

if not hasattr(_np, "_core"):
    import numpy.core as _core  # noqa: E402
    import numpy.core.multiarray as _multiarray  # noqa: E402
    import numpy.core.numeric as _numeric  # noqa: E402

    sys.modules.setdefault("numpy._core", _core)
    sys.modules.setdefault("numpy._core.multiarray", _multiarray)
    sys.modules.setdefault("numpy._core.numeric", _numeric)
    sys.modules.setdefault("numpy._core._multiarray_umath",
                           sys.modules.get("numpy.core._multiarray_umath", _multiarray))
