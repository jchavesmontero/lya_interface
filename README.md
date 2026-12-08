# lya_interface

Full **cup1d P1D data likelihood** in Cobaya: CAMB → immutable cosmology →
native IGM histories and emulator inputs → the cup1d emulator (ForestFlow GP
`forest_mpg_gp`: Arinyo coefficients projected to P1D; or LaCE GP `lace_mpg`:
P1D directly) → uncontaminated P1D → native cup1d contaminants, resolution,
rebinning and correlated covariance. What is called for one point, and the
YAML key behind every choice, is described in
[How the P1D likelihood is evaluated in Cobaya](docs/likelihood_evaluation.rst).

cupix remains deferred. An optional Vega adapter can consume the same
ForestFlow coefficient bundle at Vega's effective redshift. It deliberately
retains Vega's fixed native linear template, so this is a hybrid approximation
rather than a cosmology-consistent template replacement. Do not combine this
with the compressed `cobaya_lya_p1d` likelihood for the same data.

With the cup1d Kaiser silicon model (`metal_model`), P1D and Vega share one set
of silicon parameters. The correspondence between the two codes, the settings it
requires, the remaining differences (redshift evolution through `alpha_<line>`,
CIV, damping options, units) and the approximations of each code are listed in
[Silicon metals in cup1d and Vega](docs/metals_cup1d_vega.rst). For a joint
P1D + ξ3D fit, fit P1D first and pass the saved fit as `metal_alpha_reference`.

## Install and run

Use Python 3.12+ and compatible sibling checkouts of LaCE, ForestFlow and cup1d
(the interface calls `cup1d.likelihood.external`, `cup1d.theory.projection` and
`cup1d.emulator.factory`). From the sibling-repository parent:

```bash
for repo in LaCE ForestFlow cup1d lya_interface; do make -C "$repo" install; done
cd lya_interface
make test   # installs the test extra and runs pytest
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/evaluate_point.py
```

The P1D YAMLs are generated from cup1d configurations (`scripts/config_from_cup1d.py`)
and store a fingerprint of the native configuration: if the cup1d YAML or the
cup1d defaults change, initialization fails until the YAML is regenerated.
They have no sampler block: chains are set up by `scripts/prepare_mcmc.py` and
`scripts/run_mcmc.py`, minimizations by the notebooks (`lya_interface.fit_core.minimize_point`).
The Python loader resolves example paths when running from another directory.
`--point` accepts a JSON mapping overriding sampled reference values, `--output`
overrides a sampler's output prefix, and `--provenance /path/to/file.json` saves
revisions, checksums, settings and the resolved registry/request. Create its
parent directory first.

`examples/vega_native_reference.yaml` is a reproducible adapter reference for
the supplied Lyα Vega configuration. It exercises Vega in native-template mode
with `chi2(include_priors=False)` and migrates its Gaussian priors to Cobaya
once. It is not a ForestFlow-coupled scientific fit. Coupled mode requires a
P1DEmulatorTheory configuration, `small scale nl = forestflow` in the Vega data
INI, a documented fixed template `h` (the supplied template has H0=67.36), and
the fixed-template/effective-redshift/zero-cross-covariance assumptions stated
in the architecture document.

`examples/vega_forestflow_main.ini` and
`examples/vega_lyaxlya_forestflow.ini` are the non-destructive derived Vega
INI pair for coupled mode. They retain the native data, distortion, metal,
peak/smooth and template choices while selecting the new correction.
`examples/joint_validation_vega_forestflow.yaml` combines those INIs with the
small P1D validation fixture; it is a smoke-test example, not a calibrated
CM2026 production fit.

The examples inherit cup1d's **CM2026 baseline**: `examples/dr1_cm2026_base_evaluate.yaml`
with the LaCE GP `lace_mpg` (from `cup1d/configs/cm2026/cm2026_base.yaml`), the
others with the ForestFlow GP `forest_mpg_gp` and, for the joint fits with DESI DR2 BAO,
the fiducial cosmology `Planck18_noBAO_wnu` (the Vega template;
`cup1d/configs/cm2026/native_cm2026_forestmpggp*.yaml`). They use DESIY1_QMLE3, cup1d's converged
numerical defaults (`k_rebin_factor: 32`, `n_k_emu: 64`, flat `As`/`ns` priors over
the training mean +- 2 sigma, the `projection` block of the cup1d defaults:
split Gauss-Legendre `k_mu` rule with 32+32 nodes), four-node MPG-central IGM histories, the full native
contaminant/resolution configuration, statistical covariance factor 1.05, full
emulator covariance and the training hull (`use_hull: true`,
`hull_margin: 0.05`, `hull_reject: true`, read from the native YAML at run time by cup1d's `TrainingDomain`). `scripts/config_from_cup1d.py` generates an equivalent
configuration from any cup1d YAML (e.g. `examples/hires_forestflow_evaluate.yaml`)
and re-syncs the `As`/`ns` bounds of hand-written examples.
All 53 baseline parameters are sampled using exported native fiducial values
and bounds. The native YAML is a sparse override of maintained cup1d defaults;
the Cobaya parameter export was checked against native parameter definitions.

The calibrated emulator covariance (`covariance_asset`:
`ForestFlow/data/covariance/l1O_cov_forest_mpg_gp.npy` or
`LaCE/data/covariance/l1O_cov_CH24_mpgcen_gpr.npy`, the files native cup1d
reads; both are in git) **is required** whenever `cov_factor.val_emu` is
nonzero. It is never silently disabled. Native DESI
blinding offsets are applied to exported star diagnostics without changing
physical predictions or unblinding the data. The notebook does not display
fitted cosmological parameters. The default policy still rejects blinded data
unless `blinding_policy: native` is explicitly selected.

`examples/validation_demo.yaml` and `examples/native_demo.yaml` retain the
previous small unblinded Karacayli2022 configuration solely as a scientific
regression fixture, with explicitly disabled emulator covariance. Its numerical
results do not validate the full CM2026 covariance or fit. No covariance or
trained model is generated by this implementation. The short MCMC run is not
a converged posterior.

Emulator weights, MPG training-domain/IGM summaries and public data must already
be available (they are in the sibling repositories). Do not retrain to use the
interface.

## Optional DESI DR2 Lyα BAO check

The optional likelihood is Cobaya's built-in `bao.desi_dr2.desi_bao_lya`, using
the [official DESI DR2 Lyα defaults](https://github.com/CobayaSampler/cobaya/blob/master/cobaya/likelihoods/bao/desi_dr2/desi_bao_lya.yaml).
It is not enabled in the baseline examples. Install the official BAO data once:

```bash
cobaya-install bao.desi_dr2.desi_bao_lya --packages-path /path/to/cobaya_packages --just-data --no-set-global
python examples/evaluate_point.py examples/desidr2_lya_bao_only.yaml --packages-path /path/to/cobaya_packages
python examples/evaluate_point.py examples/cup1d_desidr2_lya_bao.yaml --packages-path /path/to/cobaya_packages
```

The BAO-only example varies H0 and needs neither the emulator nor its
covariance. The combined configuration retains the CM2026 P1D settings
and requires those assets. It shares **one CAMB provider**, and the command-line
output separates component log-likelihoods from their total. In the walkthrough,
set `USE_DESI_DR2_LYA_BAO = True` and, if needed, `BAO_PACKAGES_PATH`. P1D plots
continue to report P1D-only diagnostics; minimization uses the total likelihood.

For now this is a check using an **independence approximation**: no measured
P1D–BAO cross-covariance is included. CM2026 fixes the background parameters,
so BAO adds a constant with respect to its current sampled parameters, rather
than constraining As/ns or IGM coefficients. A broader joint analysis must
explicitly vary compatible background parameters and validate that approximation.
The optional overlay uses `additional_likelihoods` with `load_configuration`;
it deliberately does not replace the existing P1D likelihood. Pass this overlay
through the Python runner, not directly to `cobaya-run`.

## Interactive notebooks

The forward model evaluates the emulator once per point for all redshifts and
coalesces unique redshift/k-grid requests into one P1D evaluation
(`cup1d.theory.projection.project_fused` for ForestFlow,
`emulate_request` for LaCE), on `n_k_emu` log-spaced k per row. Ragged grids
are padded with valid endpoint values and trimmed before observation handling.
The observation backend uses cup1d's columnar contaminant, resolution and
rebinning kernels; the correlated covariance contraction stays native.
Cobaya and Nelder–Mead still request one parameter point at a time. This is
not simultaneous evaluation of multiple optimizer points, and small packing,
ragged-grid and linear-interpolation loops remain. No measured speedup is
claimed solely from changing the execution path.

The generated examples enforce the native pairwise training hull
(cup1d's `TrainingDomain`, hull expanded by `1 + hull_margin` about the
training mean) with the native `use_hull`, `hull_reject` and `hull_margin`;
with `hull_reject: false` outside points are kept and counted, as natively.
Notebook minimization (`lya_interface.fit_core.minimize_point`) uses cup1d's
Nelder–Mead restarts (`cup1d.inference.minimize.nelder_mead_restarts`) in the
unit cube of the prior bounds and retains the best valid evaluation without
treating a failed optimization as converged.

Install the optional notebook tools with `python -m pip install -e '.[notebooks]'`
from this repository, launch `jupyter lab`, and select the kernel from the
environment containing the sibling editable installs. Restart the kernel and
run cells in order. These notebooks require the same existing scientific assets
as the command-line demonstration; none retrains or writes scientific assets.

- [Likelihood walkthrough](notebooks/01_likelihood_walkthrough.py): evaluate
  a point, inspect derived quantities and emulator inputs, separate data likelihood
  from posterior, plot data/model panels at every redshift, optionally minimize,
  and replot the actual best-fitting point with cup1d's native renderers.
- [Parameters and caching](notebooks/02_parameters_and_caching.py): change
  nuisance, IGM and cosmology parameters, verify dependency reuse and cached
  restoration, and plot a small conditional likelihood slice.
- [DR1 P1D minimization with `forest_mpg_gp`](notebooks/05_dr1_p1d_forestmpggp_minimization.py)
  and [with Kaiser metals](notebooks/06_dr1_p1d_forestmpggp_kaiser_minimization.py):
  CM2026 fits through the Cobaya graph only.
- [DR1 P1D with `lace_mpg`: Cobaya vs native cup1d](notebooks/07_dr1_p1d_lace_cobaya_vs_cup1d.py):
  chi2 at the native best fit, minimization from the same initial conditions,
  Gauss-Newton errors.
- [Kaiser silicon model](notebooks/metals.py) shared by P1D and ξ3D.
- Validation: [native vs interface for `hires_forestflow`](notebooks/tests/hires_forestflow_validation.py)
  and [accuracy of the As/ns rescalings of the linear power](notebooks/tests/linear_power_rescaling.py).
- [Joint DESI DR1 P1D + DR2 Lyα BAO](notebooks/joint_DR1P1D_DR2BAO.py): DR1 P1D
  with `forest_mpg_gp` and the four DESI DR2 BAO correlations fitted with Vega
  (`examples/joint_dr1p1d_forestmpggp_dr2bao.yaml`), sharing cosmology, IGM and
  ForestFlow. Starts from the `forest_mpg_gp` initial conditions, minimizes
  jointly, plots both models and the (Δ²_star, n_star, α_∥, α_⊥) local-error
  triangle, and saves/restores the fit.
- [Joint DESI DR1 cup1d + Vega Y3 mock](notebooks/04_joint_cup1d_vega_mock.py):
  vary `As`, `ns`, four mean-flux nodes, selected cup1d/Vega nuisances and
  `ap`/`at`; inspect shared Arinyo coefficients; plot both data branches;
  then optionally run a bounded joint minimization and replot its actual best
  valid point. This is a fixed-template, zero-cross-covariance smoke fit, not
  a consistency test between the two data sets.

These use the CM2026 configuration and its asset/numerical limitations described
above. The walkthrough's `RUN_MINIMIZATION` flag is off by default; enable it
to fit all sampled parameters without writing fit products. Jupytext pairs each notebook with a Python
source in `# %%` format, including Markdown cells. **Only `.py` sources belong in
Git**; `.ipynb` files and their outputs remain local and are ignored.

After a fresh clone, create the local notebooks (from the repository root):

```bash
jupytext --sync notebooks/*.py
```

The repository's `jupytext.toml` enables pairing. With Jupytext installed in the
Jupyter server environment, saving a notebook updates its `.py` partner. After
editing the Python source outside Jupyter, run the same `--sync` command, then
reload the notebook. Sync uses the newer file's inputs and preserves local
notebook outputs; avoid simultaneous unsynchronized edits to both partners.
In VS Code, use `--sync` or the Jupytext Sync extension rather than assuming
ordinary notebook saves synchronize automatically. See the
[Jupytext pairing documentation](https://jupytext.readthedocs.io/).

## Tests and documentation

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 pytest -q -s
```

The suite is one `scientific` regression (`tests/test_dr1_baseline.py`): the DR1
baseline chi2 through the Cobaya route, compared with its stored reference. It uses
real CAMB, weights, histories and observations; missing assets are not successful
validation.

The documentation (Sphinx, built with `make docs` into
`docs/_build/html/index.html`; sources in [`docs/`](docs/index.rst)) covers
installation, the workflow, the pages below and the API reference:

- [Architecture](docs/architecture.rst)
- [How the P1D likelihood is evaluated in Cobaya](docs/likelihood_evaluation.rst)
- [Parameter mapping](docs/parameter_mapping.rst)
- [Scientific conventions](docs/scientific_conventions.rst)
- [Silicon metals in cup1d and Vega](docs/metals_cup1d_vega.rst)
- [Validation and limitations](docs/validation.rst)
- [Workflow](docs/workflow.rst)

Please cite Cobaya, CAMB, ForestFlow, cup1d/LaCE, the Arinyo flux-power model,
and the selected dataset (DESI DR1 for CM2026, Karacayli et al. 2022 for the regression fixture), following upstream
citation guidance. This wrapper does not replace those requirements.
