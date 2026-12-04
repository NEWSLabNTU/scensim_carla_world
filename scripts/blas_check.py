#!/usr/bin/env python3
"""Does this host's BLAS multiply right? (#88)

OpenBLAS 0.3.20 (Ubuntu 22.04's) picks its kernel from the CPU at load time. On a hosted
runner's Intel Xeon 6973P-C it picked "Cooperlake", and float64 matmul then gave wrong
numbers (992 of 1000 rows of a 1000x9 to 2 MLP). This prints the BLAS numpy loaded, the
kernel OpenBLAS chose, and checks numpy's float64 and float32 matmul, and torch's when it
imports, against np.einsum(..., optimize=False), which calls no BLAS.

    python3 scripts/blas_check.py        exit 0: every product agrees; 1: one does not

Run it with the interpreter and environment the work uses (OPENBLAS_CORETYPE, if set,
changes the kernel; the output names it)."""
import ctypes
import os
import platform
import sys

import numpy as np

TOL = {np.float64: 1e-9, np.float32: 1e-3}   # relative to the result's scale


def cpu_model():
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def blas_libraries():
    """The BLAS shared objects this process has mapped (numpy's, and torch's if loaded)."""
    seen = []
    try:
        for line in open("/proc/self/maps"):
            path = line.split()[-1] if len(line.split()) >= 6 else ""
            name = os.path.basename(path)
            if ("blas" in name or "lapack" in name) and path not in seen and "cublas" not in name:
                seen.append(path)
    except OSError:
        pass
    return seen


# the symbol's spellings: Ubuntu's OpenBLAS, the 64-bit-integer builds numpy's wheels bundle,
# and scipy-openblas (numpy 2.x wheels, e.g. the Isaac venv's), whose names are prefixed
PREFIXES = ("", "scipy_")
SUFFIXES = ("", "64_")


def _symbol(lib, stem):
    for pre in PREFIXES:
        for suf in SUFFIXES:
            try:
                f = getattr(lib, f"{pre}{stem}{suf}")
            except AttributeError:
                continue
            f.restype = ctypes.c_char_p
            return f
    return None


def openblas_cores(paths):
    """(library, corename, config) for each mapped OpenBLAS library: each one detects the CPU
    on its own, and numpy's matmul runs in libblas (cblas_dgemm) or its bundled OpenBLAS."""
    out = []
    for p in paths:
        try:
            lib = ctypes.CDLL(p)
        except OSError:
            continue
        name, config = _symbol(lib, "openblas_get_corename"), _symbol(lib, "openblas_get_config")
        if name is not None:
            out.append((p, name().decode(), config().decode() if config else "?"))
    return out


def no_blas(a, b):
    return np.einsum("ik,kj->ij", a.astype(np.float64), b.astype(np.float64), optimize=False)


def cases(rng, dtype):
    """Shapes from #88's MLP and a few others, small and large."""
    for m, k, n in ((1000, 9, 256), (1000, 256, 128), (1000, 128, 64), (1000, 64, 2),
                    (3, 3, 3), (64, 64, 64), (513, 257, 129), (2000, 300, 300)):
        yield (m, k, n), rng.standard_normal((m, k)).astype(dtype), \
            rng.standard_normal((k, n)).astype(dtype)


def check(label, mul, dtype, rng):
    bad = []
    worst = 0.0
    for shape, a, b in cases(rng, dtype):
        got = np.asarray(mul(a, b), dtype=np.float64)
        want = no_blas(a, b)
        err = float(np.abs(got - want).max() / max(1.0, float(np.abs(want).max())))
        worst = max(worst, err)
        if not err < TOL[dtype]:
            bad.append(f"{shape}: {err:.3g}")
    print(f"{label}: {'ok' if not bad else 'WRONG'} (worst relative error {worst:.3g}"
          f"{'; ' + ', '.join(bad) if bad else ''})")
    return not bad


def main():
    print(f"host {platform.node()}, CPU {cpu_model()}, python {platform.python_version()}, "
          f"numpy {np.__version__}")
    print(f"OPENBLAS_CORETYPE={os.environ.get('OPENBLAS_CORETYPE', '(unset)')}")
    rng = np.random.default_rng(88)
    ok = check("numpy float64 matmul", np.matmul, np.float64, rng)
    ok &= check("numpy float32 matmul", np.matmul, np.float32, rng)
    try:
        import torch
    except ImportError:
        torch = None
    if torch is not None:
        print(f"torch {torch.__version__}")
        tmul = lambda a, b: (torch.from_numpy(a) @ torch.from_numpy(b)).numpy()
        ok &= check("torch float64 matmul", tmul, np.float64, rng)
        ok &= check("torch float32 matmul", tmul, np.float32, rng)
    libs = blas_libraries()
    cores = openblas_cores(libs)
    for path, name, config in cores:
        print(f"OpenBLAS core: {name} in {path} ({config})")
    if not cores:
        print(f"BLAS: not OpenBLAS ({', '.join(libs) or 'no BLAS library found mapped'})")
    print("result:", "ok" if ok else "WRONG: this host's BLAS gives wrong products (#88)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
