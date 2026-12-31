"""NumPy adapter for the local release library."""
import ctypes as ct
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

D, S, V = ct.c_double, ct.c_size_t, ct.c_void_p
P = ct.POINTER(D)
Eval = ct.CFUNCTYPE(D, V, P, P, P, P)
Hess = ct.CFUNCTYPE(None, V, P, P, P)
METHODS = ("active", "ip", "linear-active", "linear-ip", "trf", "lm",
           "root-trf", "root-lm", "barrier", "sqp")
STATUS = ("converged", "limit", "numerical", "infeasible", "stalled", "invalid")


class Input(ct.Structure):
    _fields_ = [("method", ct.c_int), ("hessian", ct.c_int)]
    _fields_ += [(k, S) for k in ("n", "m", "eq", "r", "max_iter")]
    _fields_ += [("tol", D)]
    _fields_ += [(k, P) for k in ("x", "lower", "upper", "matrix", "vector", "a", "b")]
    _fields_ += [("ctx", V), ("eval", Eval), ("hess", Hess)]


class Report(ct.Structure):
    _fields_ = [("value", D), ("optimality", D), ("violation", D), ("iterations", S)]


_name = {"darwin": "libfmincon_core.dylib", "win32": "fmincon_core.dll"}.get(
    sys.platform, "libfmincon_core.so")
_path = Path(__file__).resolve().parents[1] / "target" / "release" / _name
_solve = ct.CDLL(os.environ.get("FMINCON_LIB", str(_path))).fm_solve
_solve.argtypes = [ct.POINTER(Input), ct.POINTER(Report)]
_solve.restype = ct.c_int


def solve(method, x0, *, lower=-np.inf, upper=np.inf, matrix=None, vector=None,
          a=None, b=None, eq=0, fun=None, m=0, r=0, hessian="bfgs",
          tol=1e-8, max_iter=200):
    """See fmincon.h for dimensions. fun returns (residual, J) or (f, g, c, J)."""
    x = np.array(x0, dtype=float, order="C", copy=True)
    if x.ndim != 1 or not x.size:
        raise ValueError("x0 must be a nonempty vector")
    n = x.size
    mid = METHODS.index(method)
    if mid < 4:
        if vector is None or matrix is None or (a is None) != (b is None):
            raise ValueError("supply matrix, vector and optional paired a, b")
        m = 0 if b is None else len(b)
        r = n if mid < 2 else len(vector)
    elif fun is None:
        raise ValueError("missing fun")
    if not (0 <= eq <= m and r >= 0 and 0 <= max_iter <= sys.maxsize):
        raise ValueError("invalid dimensions or iteration limit")
    if 4 <= mid < 8 and (m or not r):
        raise ValueError("least squares requires r > 0 and m = 0")
    if max(m, r) > sys.maxsize:
        raise ValueError("dimension overflow")
    keep = []

    def ptr(v, shape, broadcast=False):
        if v is None:
            return P()
        arr = np.ascontiguousarray(np.broadcast_to(v, shape) if broadcast else v, dtype=float)
        if arr.shape != shape:
            raise ValueError(f"expected shape {shape}, got {arr.shape}")
        keep.append(arr)
        return arr.ctypes.data_as(P)

    def put(dst, v, shape):
        arr = np.asarray(v, dtype=float)
        if arr.size or np.prod(shape):
            if arr.shape != shape:
                raise ValueError(f"callback expected shape {shape}, got {arr.shape}")
            np.ctypeslib.as_array(dst, shape=shape)[:] = arr

    errors = []

    @Eval
    def evaluate(_, xx, g, c, j):
        try:
            result = fun(np.ctypeslib.as_array(xx, (n,)).copy())
            if mid < 8:
                residual, jac = result
                put(g, residual, (r,))
                put(j, jac, (r, n))
                return 0.
            value, grad, cons, jac = result
            put(g, grad, (n,))
            put(c, cons, (m,))
            put(j, jac, (m, n))
            return float(value)
        except BaseException as exc:
            errors.append(exc)
            g[0] = np.nan
            return np.nan

    @Hess
    def second(_, xx, lam, h):
        try:
            value = hessian(np.ctypeslib.as_array(xx, (n,)).copy(),
                            np.ctypeslib.as_array(lam, (m,)).copy())
            put(h, value, (n, n))
        except BaseException as exc:
            errors.append(exc)
            h[0] = np.nan

    hid = 1 if callable(hessian) else {"bfgs": 0, "sr1": 2}[hessian]
    problem = Input(mid, hid, n, m, eq, r, max_iter, tol, ptr(x, (n,)),
                    ptr(lower, (n,), True), ptr(upper, (n,), True),
                    ptr(matrix, (r, n)), ptr(vector, (r,)), ptr(a, (m, n)),
                    ptr(b, (m,)), None, evaluate, second)
    out = Report()
    status = _solve(ct.byref(problem), ct.byref(out))
    if errors:
        raise errors[0]
    if status == 5:
        raise ValueError("invalid problem")
    return SimpleNamespace(x=x, status=STATUS[status], success=status == 0,
                           **{name: getattr(out, name) for name, _ in out._fields_})
