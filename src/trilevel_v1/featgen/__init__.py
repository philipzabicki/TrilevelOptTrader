"""Causal, stateful feature generators and incremental pseudo-boost-gain selection against the Oracle targets.

Contract: docs/feature_generators_contract.md. Modules:
  ma          stateful moving-average kernels (Numba), one step function per kind for batch / chunk / live
  indicators  composite indicators (MACD, Bollinger, Keltner, ADX, Stochastic, Chaikin) on the MA kernels
  profiles    volume profile (VP) and reaction profile (RP), stateful, relative units
  registry    generator specs: parameter domains, outputs, units, warm-up, state, semantics version, cost
  data        OHLCV / BASE / Oracle targets -> aligned numpy arrays (Polars only)
  loss        target / prediction contract, advantage-regression loss, gradients, decision metrics
  probe       histogram stump proxy (diagonal Newton gain) + chronological evaluation of a frozen correction
  search      selection rounds, OOF baseline, finalists, atomic checkpoints, resume
"""
