# fmincon-rs

Continuous constrained optimization in Rust. The core has no third-party dependencies. It exposes a Rust API and a C ABI, with a NumPy adapter and a quadratic-program command line.

## Methods

All arrays use row-major `f64` storage. Supply the first `eq` constraint rows as equalities and the rest as upper inequalities. Infinite bounds are allowed.

| Rust entry point | Model and algorithm |
| --- | --- |
| `fmincon` | Minimize $f(x)$ under $c_E(x)=0$, $c_I(x)\le0$ and box bounds. Choose a primal-dual interior point method or line-search SQP. Both accept the exact Lagrangian Hessian, Powell-damped BFGS or SR1. |
| `lsqnonlin` | Minimize $\frac12\lVert r(x)\rVert_2^2$ in a box. Coleman–Li reflective trust region or projected Levenberg–Marquardt, with Givens QR. |
| `fsolve` | Same steps as nonlinear least squares. Success requires $\lVert r\rVert_\infty$ within tolerance. |
| `quadprog` | Minimize $x^T Hx/2+g^T x$ for symmetric positive semidefinite $H$, linear constraints and bounds. Primal active set or Mehrotra predictor-corrector. |
| `lsqlin` | Constrained linear fit via $H=A^T A$ and $g=-A^T b$. Reports half the squared residual. |

Interior steps eliminate inequality slacks $s$ and multipliers $z$ to form $H+J_I^T\operatorname{diag}(z/s)J_I$. The affine step estimates centering for the second-order correction. SQP solves a convexified quadratic model of each linearization and backtracks on an absolute constraint penalty. Reflective steps scale coordinates by the square root of the distance to the bound in the downhill direction and compare truncated, reflected and Cauchy steps.

## Rust

Use `fmincon-core` from `crates/fmincon-core`. This example solves $x^2=2$ with a nonnegative bound.

```rust
use fmincon_core::{fsolve, Bounds, LeastMethod, Options, Status};

fn main() {
    let sol = fsolve(
        |x, r, j| {
            r[0] = x[0] * x[0] - 2.0;
            j[0] = 2.0 * x[0];
        },
        &[1.0], 1,
        Bounds { lower: &[0.0], upper: &[f64::INFINITY] },
        LeastMethod::Reflective, Options::default(),
    );
    assert_eq!(sol.status, Status::Converged);
    assert!((sol.x[0] - 2.0_f64.sqrt()).abs() < 1e-8);
}
```

For NLP implement [Problem](crates/fmincon-core/src/nlp.rs). Fill every gradient, constraint and Jacobian entry. Exact mode requires the Hessian of $f+\lambda^T c$. Inspect `status`, `optimality` and `violation` before using the result.

## CLI and bindings

Build with `cargo build --release`. The QP CLI accepts `active` or `ip`. Supply whitespace-separated `n m eq H g A b lower upper x0` on stdin, with $m$ linear rows and $n$ variables. This example returns weights of 0.75 and 0.25.

```sh
echo '2 1 1  2 0 0 2  -2 0  1 1  1  0 0  0.75 1  0.5 0.5' | target/release/fmincon-cli active
```

Link against `fmincon_core` using [fmincon.h](bindings/fmincon.h). The [Python adapter](bindings/fmincon.py) loads the release library or the path in `FMINCON_LIB`.

```python
from bindings.fmincon import solve

fit = solve("lm", [1.0], lower=0, r=1,
            fun=lambda x: ([x[0]**2 - 2], [[2*x[0]]]))
assert fit.success
```

Python methods are `active`, `ip`, `linear-active`, `linear-ip`, `trf`, `lm`, `root-trf`, `root-lm`, `barrier` and `sqp`. Use `matrix, vector` for quadratic or linear objectives, `a, b, eq` for linear constraints. NLP callbacks return `(value, gradient, constraints, jacobian)`. Pass `m`, `eq` and optionally `hessian="sr1"` or a callable accepting `(x, multipliers)`.

## Kernel benchmark

[Measured results](benchmarks/results.json) on Apple M5 Max. Each entry is the median time per solve in microseconds across nine batches of 2,000 solves after one warmup batch. Parentheses show reference time divided by Rust time.

| KKT order | Rust | Clang -O3 | NumPy | SciPy |
| --- | ---: | ---: | ---: | ---: |
| 17×17 | 0.619 | 0.680 (1.10×) | 2.751 (4.45×) | 8.969 (14.50×) |
| 65×65 | 11.430 | 16.264 (1.42×) | 17.616 (1.54×) | 30.849 (2.70×) |

The benchmark solves the budget-constrained minimum-variance KKT system with analytical covariance $H_{ij}=1/(1+|i-j|)$ and a unit budget. It times the linear solve including input reset, excluding process startup and model construction. Timings do not measure full optimizers. Host load and CPU scheduling affect the ratios. The verifier compares the entire solution, including the multiplier, to SciPy with absolute tolerance `1e-13`. Integer checksums use round-to-nearest at a scale of $10^{12}$. Raw floating-point sums can differ in the last bits.

Run `scripts/verify.sh` with Rust, rustfmt, Clippy, Clang and uv. It runs the local release gates and regenerates the JSON. No hosted CI is configured.

## Limits

- Smooth local optimization requires analytic derivatives. There is no global optimality, infeasibility or unboundedness certificate. SQP can stall when a linearization is infeasible.
- QP callers must supply an exactly symmetric, convex Hessian. Normal equations amplify conditioning problems in linear least squares. The nonlinear QR has no column pivoting.
- Solver inputs and KKT assembly are dense. Sparse LU supports triplets and reusable factors, but automatic sparse dispatch still needs the dense assembly buffer. Factor creation allocates for fill. Large sparse models can exhaust memory.
- Only the local validation cases and benchmark host have been exercised for this release. Validate tolerances and scaling on the intended problem before deployment.

[Validation ledger](docs/CODEBASE_LEDGER.md) · [MIT license](LICENSE)
