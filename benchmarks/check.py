"""Run solver parity and time the equality-constrained portfolio KKT kernel."""
import json
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time

import numpy as np
import scipy
from scipy import linalg, optimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings"))
from fmincon import solve


def output(*args, stdin=None):
    return subprocess.check_output(args, input=stdin, text=True).strip()


def compare(result, expected, atol=2e-7):
    if not result.success:
        raise RuntimeError(result)
    np.testing.assert_allclose(result.x, expected, rtol=0, atol=atol)


def parity():
    def residual(x):
        return [10 * (x[1] - x[0]**2), 1 - x[0]], [[-20*x[0], 10], [-1, 0]]

    x0 = [-1.2, 1.]
    root = optimize.root(lambda x: residual(x)[0], x0)
    assert root.success
    fit = optimize.least_squares(lambda x: residual(x)[0], x0, bounds=(-2, [0.8, 2]))
    assert fit.success
    for method in ("lm", "trf"):
        compare(solve("root-" + method, x0, fun=residual, r=2), root.x)
        compare(solve(method, x0, fun=residual, r=2, lower=-2, upper=[0.8, 2]), fit.x)

    def circle(x):
        d = x - [2, 1]
        return d @ d / 2, d, [x @ x - 1], [2*x]

    ref = optimize.minimize(lambda x: circle(x)[0], [0.3, 0.4], method="SLSQP",
                            constraints=dict(type="ineq", fun=lambda x: 1-x@x),
                            options={"ftol": 1e-12})
    assert ref.success
    for method in ("barrier", "sqp"):
        for h in ("bfgs", "sr1", lambda x, l: (1 + 2*l[0])*np.eye(2)):
            compare(solve(method, [0.3, 0.4], m=1, fun=circle, hessian=h), ref.x)

    def hs071(x):
        a, b, c, d = x
        t = a+b+c
        return (a*d*t+c, [d*(t+a), a*d, a*d+1, a*t],
                [x@x-40, 25-np.prod(x)], [2*x, -np.prod(x)/x])

    def curvature(x, lam):
        a, b, c, d = x
        t = 2*a+b+c
        h = np.array([[2*d, d, d, t], [d, 0, 0, a], [d, 0, 0, a], [t, a, a, 0]])
        cross = -lam[1]*np.prod(x)/np.outer(x, x)
        np.fill_diagonal(cross, 2*lam[0])
        return h + cross

    start = [1., 5., 5., 1.]
    ref = optimize.minimize(lambda x: hs071(x)[0], start, method="SLSQP",
                            jac=lambda x: hs071(x)[1], bounds=[(1., 5.)]*4,
                            constraints=[dict(type="eq", fun=lambda x: x@x-40),
                                         dict(type="ineq", fun=lambda x: np.prod(x)-25)],
                            options={"ftol": 1e-11})
    assert ref.success
    for method in ("barrier", "sqp"):
        for h in ("bfgs", "sr1", curvature):
            result = solve(method, start, lower=1, upper=5, fun=hs071, m=2, eq=1, hessian=h)
            compare(result, ref.x, 1e-6)
            assert result.violation <= 1e-8 and result.optimality <= 1e-8

    design = np.array([[1., 0.], [0., 2.], [1., 1.]])
    target = np.array([1., 1., 1.])
    ref = optimize.lsq_linear(design, target, bounds=(0, 0.6))
    assert ref.success
    for method in ("active", "ip"):
        compare(solve("linear-"+method, [0., 0.], matrix=design, vector=target,
                      lower=0, upper=0.6), ref.x)
        data = "2 1 1 2 0 0 2 -2 0 1 1 1 0 0 0.75 1 0.5 0.5"
        np.testing.assert_allclose(json.loads(output("target/release/fmincon-cli",
                                                     method, stdin=data)), [.75, .25],
                                   atol=1e-7, rtol=0)


def measure(n, rust):
    i = np.arange(n)
    a = np.ones((n+1, n+1))
    a[:-1, :-1] = 1 / (1 + np.abs(i[:, None] - i))
    a[-1, -1] = 0
    b = np.zeros(n+1)
    b[-1] = 1
    ref = linalg.solve(a, b, assume_a="gen")
    for method in ("active", "ip"):
        compare(solve(method, np.zeros(n), matrix=a[:-1, :-1], vector=np.zeros(n),
                      a=[np.ones(n)], b=[1.], eq=1), ref[:-1], 1e-12)

    rows = {}

    def record(name, times, x):
        np.testing.assert_allclose(x, ref, atol=1e-13, rtol=0)
        err = float(np.max(np.abs(a @ x - b)))
        assert len(times) == 10 and min(times) > 0 and err < 1e-13
        rows[name] = dict(median_seconds=statistics.median(times[1:]),
                          seconds=times[1:], max_residual=err,
                          raw_weighted_sum=float(np.dot(x, np.arange(1, n+2))),
                          checksum=sum((j+1)*round(float(v)*10**12) for j, v in enumerate(x)))

    for key, lines in (("rust", rust), ("clang", output(f"target/reference{n}").splitlines())):
        *samples, vector = lines
        record(key, list(map(float, samples)), np.array(json.loads(vector)))

    for key, func in (("numpy", np.linalg.solve),
                      ("scipy", lambda a, b: linalg.solve(a, b, assume_a="gen"))):
        times = []
        for _ in range(10):
            start = time.perf_counter()
            for _ in range(2000):
                x = func(a, b)
            times.append((time.perf_counter()-start)/2000)
        record(key, times, x)
    assert len({t["checksum"] for t in rows.values()}) == 1
    for t in rows.values():
        t["rust_speedup"] = t["median_seconds"]/rows["rust"]["median_seconds"]
    for name, t in rows.items():
        print(n, name, t["median_seconds"]*1e6, "us", t["rust_speedup"], "x", t["checksum"])
    return rows


def main():
    parity()
    samples = output("target/release/bench").splitlines()
    assert len(samples) == 22
    measurements = {"17x17": measure(16, samples[:11]), "65x65": measure(64, samples[11:])}
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        cpu = output("sysctl", "-n", "machdep.cpu.brand_string")
    result = dict(host=platform.platform(), cpu=cpu, rustc=output("rustc", "-V"),
                  clang=output("clang", "--version").splitlines()[0],
                  c_flags="-O3 -ffp-contract=off", python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, warmup_batches=1,
                  batches=9, solves_per_batch=2000, kernel="portfolio KKT",
                  checksum="sum((i+1) * round(x[i] * 1e12)) including the multiplier",
                  measurements=measurements)
    Path(__file__).with_name("results.json").write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
