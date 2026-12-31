# Codebase ledger

## 2026-12-30 | Initial local release

| Module | Contract |
| --- | --- |
| `crates/fmincon-core/src/lib.rs` | Shared options, status, bounds and solution metrics. Default tolerance 1e-8 and 200 iterations. |
| `nlp.rs` | Infeasible-start primal-dual steps and line-search SQP. Fixed variables become equalities. Exact, BFGS and SR1 models receive diagonal regularization when needed. |
| `qp.rs` | Active-set blocking and multiplier deletion, interior projection, predictor-corrector and linear fits. SQP reuses the working set and numerical buffers. Dual order is linear rows, lower bounds, upper bounds. |
| `least.rs` | Scaled Givens QR with a reused triangular factor. Reflective trust region and projected LM. Stationarity alone cannot certify a root. |
| `linalg.rs` | Two-column pivoted elimination. KKT order at least 64 with fewer than one eighth nonzero entries selects sparse pivoted LU. Column lists track fill, triangular solves use contiguous factors. |
| `ffi.rs`, `bindings/` | C layout and NumPy callback bridge. Caller owns arrays. The C API updates x in place. |
| `crates/fmincon-cli/src/` | QP stdin driver and in-process timing binary. |

### VERIFIED locally

- [Release gate](../scripts/verify.sh) passed formatting, Clippy with warnings denied, 10 Rust tests, release build, compiled C API smoke test, CLI checks and the hosted-workflow exclusion.
- [Parity harness](../benchmarks/check.py) exercised both algorithms per solver family. The circle and four-variable constrained problem cover all three Hessian choices in both NLP methods. The latter checks feasibility and optimality at 1e-8. The root and bounded fit use the Rosenbrock residual.
- [Kernel measurements](../benchmarks/results.json) include raw samples, versions and residuals. Rust, C, NumPy and SciPy matched integer checksums 4177694176624 (order 17) and 25915876032800 (order 65). The native timers exclude process startup.

### Open limits

Dense model storage bounds problem size even with sparse factorization. No infeasibility certificate or SQP restoration phase. The timing evidence covers dense KKT solves only. MATLAB parity and performance on other hosts remain unverified.
