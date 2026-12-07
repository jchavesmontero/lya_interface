# src/lya_interface: top-level modules

Cobaya components live in `theory/` and `likelihoods/` (own CLAUDE.md). Everything here builds,
evaluates or post-processes those graphs. `igm/__init__.py` only re-exports `cup1d.models.igm`.

## Modules -> key names
- `cup1d_bridge.py` the only place reading a native cup1d YAML for the components.
  - `native_configuration(path, native_fingerprint)` -> `(Args, igm_names, nuisance_names)`; raises on
    native Gaussian/star priors (must be explicit Cobaya priors) and on fingerprint mismatch.
  - `make_backend(...)` -> cup1d `ExternalP1DLikelihood` (data, Contaminants, Systematics, emulator
    covariance, `fiducial_M`) + `ParameterRegistry`; sets `backend.native_args`.
  - `registry_for`, `make_igm`, `native_blinding`, `project_request` (wraps cup1d `project_fused`),
    `star_parameters`, `blind_star_parameters`, `DERIVED_ALIASES`.
  - Errors: `ModelDomainError` (reject point -> `-inf`), `NumericalCoverageError` (config error, raise),
    `NativeConfigurationChanged`.
- `cosmology.py` `CobayaCosmologySnapshot`: frozen dataclass over a LaCE `BaseCosmology`; read-only
  arrays, `identity` = sha256 of all arrays. Only exact requested redshifts are answerable
  (`_index` raises `NumericalCoverageError` otherwise).
- `parameters.py` `Parameter`, `ParameterRegistry(definitions, igm, nuisance)` (`mapping(owner)` for
  owner in IGM/nuisance/cosmology/derived), `route(values, mapping)` (strict: key sets must match,
  values finite). `COSMOLOGY` = public cosmology names.
- `names.py` prefixes `IGM_PREFIX`/`P1D_PREFIX`/`METAL_PREFIX`/`XI3D_PREFIX`; `nuisance_public_name`
  (Kaiser Si families -> `metal_`, else `p1d_`), `native_name`, `current_name`/`translate_legacy`
  (old result files used `p1d_` for metals and bare Vega names).
- `configuration.py` `load_configuration(path)`: `interface_base` overlay, `additional_likelihoods`,
  `parameter_overrides`, `fixed_parameters`, `reference_point`, `native_config`,
  `sample_in_unit_cube`; resolves asset paths (`<pkg>:<path>` via `resolve_package_path`, `pkg` in
  `PACKAGE_ROOTS` or `lya_interface:` = `CHECKOUT_PREFIX`). `portable_path`, `freeze_native_config`.
- `from_cup1d.py` builds a native cup1d `Analysis` once and writes the interface YAML:
  `interface_info_from_cup1d`, `write_interface_config`, `sync_cosmo_priors`, `component_defaults`.
- `fit_core.py` `evaluate_point` (P1D `LikelihoodResult` + rebinned model), `evaluate_components`,
  `minimize_point` (Nelder-Mead in unit cube on -log posterior, restarts, eval budget),
  `goodness_of_fit`, `near_prior_bounds`, `star_values`, `cup1d_component`/`vega_component`,
  `native_args`, `is_blinded`; dataclasses `PointFit`, `GoodnessOfFit`, `JointGoodnessOfFit`.
- `fit.py` `Fit` (config + `cobaya.model.get_model`): `minimize`, `estimate_errors`, `near_bounds`,
  `star_values`, plot helpers, `save` (pickled dict via `np.save`, `FORMAT_VERSION`) / `from_results`,
  context manager (`close`).
- `errors.py` `estimate_local_errors` (`gauss_newton` = J^T C^-1 J over P1D/Vega, or
  `finite_difference`), `propagate_local_errors`, `sample_emcee`; `LocalErrors`, `PropagatedErrors`.
- `plots.py` `plot_point`, `plot_point_with_residuals`, `plot_star_ellipse`, `plot_vega_point`,
  `plot_local_triangle` (cup1d house style).
- `mcmc_setup.py` run-folder pipeline: `prepare_run` -> `load_fit`, `ensure_best_fit`,
  `write_proposal_covmat` (`regularized_covariance`, `MAX_FRACTION`), `write_production_yaml`
  (`MCMC_SETTINGS`), `plot_best_fit`; file names in `RunPaths`.
- `unit_cube.py` `unit_cube_params` (flat prior `x` -> sampled `x_cube` in [0,1], `CUBE_SUFFIX`),
  covariance conversions, `write_prior_bounds`/`read_prior_bounds`.
- `initial_conditions.py` cup1d global IC files: `global_ic_point`, `save_global_ic`, `is_global_ic`,
  `ic_native_values`, `clip_to_prior`, `public_otypes`/`convert_point_otypes`.
- `posterior.py` Cobaya chains -> cup1d `PosteriorSamples`: `chain_prefix`, `read_chains`,
  `load_posterior`, `RunContext`, `native_models`, `best_point`, `best_fit_entries`.
- `provenance.py` `file_identity` (path + sha256), `collect` (config, dependency revisions, assets).

## Call chain (analysis side)
`Fit(yaml)` -> `load_configuration` -> `get_model(info)` -> `minimize` -> `fit_core.minimize_point`
-> `model.logposterior` per trial -> `estimate_errors` -> `errors.estimate_local_errors` -> `save`.
MCMC: `scripts/prepare_mcmc.py` -> `mcmc_setup.prepare_run`; `scripts/run_mcmc.py` freezes YAML,
covmat, prior bounds and native config into `chain_<n>/`.

## Pitfalls
- Defaults of minimizer/error settings come from the native YAML (`minimizer.*`, `errors.*` via
  cup1d `inference_setting` on `native_args(model)`); `Fit.estimate_errors` passes
  `method="gauss_newton"` explicitly, so it never uses the native `errors.method`.
- `Fit(drop_derived=True)` removes `derived: true` params; star params are computed explicitly.
- `Fit` raises `FileNotFoundError` for a missing `covariance_asset`; never disable it silently.
- `make_backend` requires `fiducial_M` keys equal (as floats) to every data redshift; the generator
  writes `round(z, 6)` keys.
- `sample_in_unit_cube` changes only top-level `params`; components keep physical
  `parameter_definitions` for routing. `load_configuration` errors if they disagree otherwise.
- Blinding (`blinding_policy: native`) shifts exported star diagnostics only, never predictions.
- Some public helpers use a bare `*` (`format_goodness_of_fit`, `plot_point`, `sample_emcee`) despite
  the AGENTS.md rule; do not copy that pattern, do not bulk-rewrite either.
