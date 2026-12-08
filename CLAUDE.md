@AGENTS.md

# Claude Code map of lya_interface

## What it is
- Cobaya components that evaluate the native cup1d P1D likelihood (emulator `forest_mpg_gp` = ForestFlow
  Arinyo + P3D->P1D projection, or `lace_mpg` = LaCE direct P1D), optionally joint with Vega xi3D (DR2 BAO).
- Thin wrappers over cup1d/LaCE/ForestFlow (sibling checkouts `../cup1d`, `../LaCE`, `../ForestFlow`):
  kernels, IGM, contaminants, covariance, blinding all come from cup1d. Cobaya owns priors and CAMB.
- Plus tooling: bounded minimizer, local errors, MCMC run preparation, chain post-processing.

## Layout (src/lya_interface/)
- `theory/` Cobaya Theories: `LyaCosmology` (CAMB -> immutable snapshot + star params),
  `P1DEmulatorTheory` (IGM + emulator -> raw P1D). Own CLAUDE.md.
- `likelihoods/` `Cup1DLikelihood` (P1D data), `VegaLikelihood` (xi3D). Own CLAUDE.md.
- `cup1d_bridge.py` everything read from a native cup1d YAML (backend, registry, IGM, projection, blinding).
- `cosmology.py` `CobayaCosmologySnapshot` (frozen LaCE `BaseCosmology` built from Cobaya products).
- `parameters.py` / `names.py` public<->native ownership (`igm_`, `p1d_`, `metal_`, `xi3d_` prefixes).
- `configuration.py` `load_configuration` (YAML overlays, path resolution); `from_cup1d.py` YAML generator.
- `fit.py`/`fit_core.py`/`errors.py`/`plots.py` minimization + errors; `mcmc_setup.py`, `unit_cube.py`,
  `initial_conditions.py`, `posterior.py` MCMC prep and chain reading. `igm/` only re-exports cup1d IGM.
- The modules above are mapped in `src/lya_interface/CLAUDE.md`.
- `examples/` interface YAMLs (+ Vega `.ini`); `scripts/` CLI (see `scripts/README.md`); `notebooks/`
  are jupytext `.py`; `docs/` Sphinx (`docs/likelihood_evaluation.rst` = one evaluation end to end).
- `src/lya_interface/adapters/` is a stale `__pycache__`-only folder (git-ignored); ignore it.

## Entry points
- `Fit(config_yaml)` -> `.minimize()`, `.estimate_errors()`, `.save()` / `Fit.from_results()` (`fit.py`).
- `python examples/evaluate_point.py <yaml>`: one-point evaluation (runs a sampler if YAML has one).
- `python scripts/config_from_cup1d.py <cup1d_yaml> <out_yaml>`: regenerate interface YAML.
- `scripts/prepare_mcmc.py` (-> `mcmc_setup.prepare_run`), `scripts/run_mcmc.py`, `scripts/chain_*.py`.

## How it plugs together (Cobaya graph)
`camb` -> `LyaCosmology` (`lya_cosmology` snapshot, `Delta2star`/`nstar`/`alphastar`) ->
`P1DEmulatorTheory` (`forestflow_p1d`, `forestflow_coefficients`, ...) -> `Cup1DLikelihood.logp`
(cup1d `ExternalP1DLikelihood.evaluate_from_p1d`) and/or `VegaLikelihood.logp`.
- Component names in YAML are full dotted paths, e.g. `lya_interface.theory.p1d_emulator.P1DEmulatorTheory`.
- Generated YAMLs carry `native_config` + `native_fingerprint`; components refuse to run
  (`NativeConfigurationChanged`) when the cup1d YAML/defaults changed -> regenerate, never hand-edit.
- Joint YAMLs overlay a base via `interface_base:` and add `VegaLikelihood` under `likelihood`.

## Tests
- One `scientific` test: `pytest -q` (~20 s; env with cup1d/LaCE/ForestFlow/cobaya installed editable, e.g.
  the `lace` conda env). `tests/test_dr1_baseline.py` generates the Cobaya YAML of cup1d's
  `configs/cm2026/cm2026_base.yaml` in a tmp dir and checks the chi2 at its reference point against the stored
  value (676.97707; cup1d's own reference agrees to 5e-8). Skips without the LaCE model bundle.
- Package must be installed (`pip install -e .`): `__init__` imports the setuptools-scm `_version.py`.

## Nested CLAUDE.md files
- `src/lya_interface/CLAUDE.md`, `src/lya_interface/theory/CLAUDE.md`,
  `src/lya_interface/likelihoods/CLAUDE.md`.
