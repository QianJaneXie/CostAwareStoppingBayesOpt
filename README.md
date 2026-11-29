# CostAwareStoppingBayesOpt
 Cost-aware Stopping for Bayesian Optimization on Bayesian regret and AutoML Benchmarks

## Combinations of acquisiton function and stopping rules
- **Acquisition fuctions**:
  - the Pandora's Box Gittins index (PBGI)
  - log expected improvement per cost (LogEIPC)
  - lower confidence bound (LCB)
  - Thompson sampling (TS)
- **Our stopping rule**:
  - PBGI/LogEIPC
- **Baseline stopping rules**:
  - LogEIPC-med
  - UCB-LCB
  - gap of expected minimum simple regrets (SRGap-med)
  - probabilistic regret bound (PRB)
  - global stopping strategy (GSS)
  - Convergence
  - Hindsight 

The implementation of PBGI, LogEIPC, and LCB can be found in `pandora_automl/acquisition`.
 
## Unknown-cost LogEIPC

`LogExpectedImprovementWithCost` defaults to `inverse_cost=False` (LogEIPC-exp).
With `unknown_cost=True` and `cost_exponent=1`, it evaluates
`log(EI(x)) - log(E[c(x)])`. For a Gaussian posterior on log cost with mean
`mu` and variance `var`, the log expected cost is `mu + var / 2`.
This is the expected-cost formulation matching PBGI and the stopping-rule
analysis in [Cost-aware Stopping for Bayesian Optimization, Section 3.2 and
Appendix C.3.4](https://arxiv.org/html/2507.12453v6#A3.SS3.SSS4.Px1).

For the previous inverse-cost behavior (LogEIPC-inv), explicitly pass
`inverse_cost=True`. This evaluates `log(EI(x)) + log(E[1/c(x)])` when
`cost_exponent=1`. The option can also be passed through
`BayesianOptimizer.iterate(..., inverse_cost=True)` or
`BayesianOptimizer.run(..., inverse_cost=True)`.

For a general `cost_exponent=alpha`, the exp and inv variants use
`log(EI(x)) - log(E[c(x)^alpha])` and
`log(EI(x)) + log(E[c(x)^(-alpha)])`, respectively.
In particular, `E[c(x)^alpha]` differs from `E[c(x)]^alpha`.
The stopping-rule correspondence above concerns `alpha=1`.
Known-cost evaluation continues to use `log(EI(x)) - alpha * log(c(x))`.
The non-log `ExpectedImprovementWithCost` retains its inverse-cost definition.

## Contexts
- **Experiments**
  - 1D Bayesian regret
  - 8D Bayesian regret (continuous optimizer)
  - Empirical (LCBench, NATS-Bench)
    - Known cost (proxy time, actual time)
    - Unknown cost 
  - Timing
- **Illustrations**
  - Stopping behaviors of PBGI and LogEIPC under large and small uniform evaluation costs
  - Smoothing (moving average) of LogEIPC acquisition values in 8D Bayesian regret experiments to avoid wiggles due to imperfect continuous acquisition function optimization
  - Comparison of two variants of PBGI stopping rules: the before-posterior-update (this-round) stopping
rule and the after-posterior-update (next-round) stopping rule.
