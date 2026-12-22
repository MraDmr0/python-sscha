"""
Selection of the backend for the Fourier-space kernels of the SSCHA.

A backend is any object exposing the functions in KERNELS with the
signatures of fourier_gradient.jl (numpy arrays in, numpy arrays out).
Available backends: "torch" (sscha.TorchKernels), "julia" (sscha.JuliaExt).
Choose with SSCHA_FOURIER_BACKEND = auto | torch | julia | none.
"""
import importlib.util
import os
import threading

from sscha.Parallel import pprint as print

KERNELS = (
    "get_gradient_fourier",
    "get_opposite_q",
    "get_upsilon_fourier",
    "vector_r2q",
    "vector_q2r",
    "multiply_matrix_vector_fourier",
    "multiply_vector_vector_fourier",
)

_ENV  = "SSCHA_FOURIER_BACKEND"
_lock = threading.RLock()
_backend = None
_name    = None

def _has(mod):
    """Check if a module is importable."""
    return importlib.util.find_spec(mod) is not None


def _requested():
    """Return the requested backend, or "auto" if not specified."""
    b = os.environ.get(_ENV, "auto").strip().lower()
    if b not in ("auto", "torch", "julia", "none"):
        raise ValueError("{}={!r}: use auto, torch, julia or none".format(_ENV, b))
    return b


def _candidates():
    """Return the list of candidate backends, in order of preference."""
    req = _requested()
    if req != "auto":
        return [] if req == "none" else [req]
    return ["torch", "julia"]          # ordine da decidere col benchmark


def available():
    """Cheap check, no backend is initialized."""
    import sscha.JuliaExt as JuliaExt
    for b in _candidates():
        if b == "torch" and _has("torch"):
            return True
        if b == "julia" and JuliaExt.available():
            return True
    return False


def get():
    """Return the (lazily initialized) backend."""
    global _backend, _name
    if _backend is not None:
        return _backend
    with _lock:
        if _backend is not None:
            return _backend
        errors = []
        for b in _candidates():
            try:
                if b == "torch":
                    from sscha.TorchKernels import TorchKernels
                    _backend = TorchKernels(
                        device=os.environ.get("SSCHA_TORCH_DEVICE", "auto"))
                else:
                    import sscha.JuliaExt as JuliaExt
                    _backend = JuliaExt.get_main()
                _name = b
                break
            except Exception as e:
                errors.append("{}: {}".format(b, e))
        if _backend is None:
            raise ImportError("No Fourier backend available.\n"
                              "Install torch or juliacall.\n" + "\n".join(errors))
        print("[sscha] Fourier backend: {}".format(name()))
        return _backend


def name():
    if _name == "torch":
        return "torch ({})".format(_backend.describe())
    return _name or "none"