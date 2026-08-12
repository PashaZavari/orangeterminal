# Contributing

Contributions are welcome, especially around mathematical validation, cross-asset calibration, data-provider adapters, runtime optimization, and out-of-sample testing.

1. Fork the repository and create a focused branch.
2. Install with `pip install -e ".[dev]"`.
3. Add tests for behavioral or mathematical changes.
4. Run `pytest` and `ruff check src tests app examples`.
5. Explain any change to the published score specification in the pull request.

Changes to the 0–100 Orange Score formula require a new specification version. Implementation optimizations that preserve numerical behavior do not.
