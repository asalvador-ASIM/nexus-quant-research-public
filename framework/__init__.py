"""
Nexus Quant Research — Anti-Overfitting Backtesting Framework

Modules:
  data_loader     — load and validate 1-minute OHLCV bar data
  apex_sim        — standalone Apex Trader Funding challenge simulator + MC
  holdout_splits  — chronological 60/20/20 partition management + TestDataGuard
  reporting       — metrics computation, JSON/Markdown report emission, gate evaluation
  lookahead_tests — pytest-based tests for lookahead bias and data integrity
"""
