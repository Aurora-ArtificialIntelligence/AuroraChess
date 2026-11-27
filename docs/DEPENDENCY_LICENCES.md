# Dependency and Licence Inventory

This engineering inventory is not legal advice. Review the exact artefact and platform before distribution.

| Component | Licence metadata | Purpose | Required |
| :--- | :--- | :--- | :--- |
| PyTorch | Apache-2.0, BSD, MIT and related notices | model, SDPA, training and device runtime | Yes |
| PyYAML | MIT | YAML configuration | Yes |
| pytest 9.1.1 | MIT | test gate | Development only |
| pytest-cov 7.0.0 | MIT | coverage | Development only |
| mypy 2.3.0 | MIT | type gate for Python 3.14 analysis | Development only |
| ONNX Runtime | MIT | optional future export runtime | Optional and not validated |
| Stockfish executable | GPL | external Standard/Chess960 mentor or QA process | User supplied |
| Fairy-Stockfish executable | GPL | external variant mentor or QA process | User supplied |

The production board, notation and UCI-process client are independently authored AuroraChess code. No third-party Python chess-rules package is installed by project metadata, imported by production, or included in release artefacts.

Before publishing a wheel, container or application, resolve the exact dependency graph, inspect native libraries bundled with the selected PyTorch build, retain required notices, record redistributed components, and reject unreviewed code, weights, datasets or assets with incompatible terms. `scripts/audit_licenses.py` is a detection aid, not a legal determination.
