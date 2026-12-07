# likelihoods/: Cobaya Likelihood components (data terms only, no native priors)

## cup1d.py -> `Cup1DLikelihood(Likelihood)`
- Options: `native_config`, `native_fingerprint`, `parameter_definitions`, `covariance_asset`,
  `fiducial_M` (z -> H(z)/(1+z) km/s/Mpc), `include_logdet` (None: native), `blinding_policy`
  (`reject` default; generated YAMLs use `native`).
- `initialize` -> `cup1d_bridge.make_backend` -> cup1d `ExternalP1DLikelihood` + registry;
  `mapping = registry.mapping("nuisance")` (public `p1d_*` and `metal_*`).
- `get_requirements`: `forestflow_p1d` = serialized `backend.get_prediction_request()`; plus
  `lya_blinding` when `blinding_policy == "native"`.
- `logp`: invalid prediction -> `-inf`; else `backend.evaluate_from_p1d(powers, context,
  route(params, mapping), metal_moments).loglike`.
- Synthetic data labels are refused; blinded data need `blinding_policy: native`; nonzero native
  `cov_factor["val_emu"]` without `covariance_asset` raises `FileNotFoundError`.

## vega.py -> `VegaLikelihood(Likelihood)` (xi3D via `vega.vega_interface.VegaInterface`)
- Options: `native_config` (Vega main `.ini`), `parameter_mapping` (public -> native str or list),
  `velocity_parameters` (km/s -> Mpc/h), `metal_model` (cup1d YAML with Kaiser metals),
  `fixed_native_parameters`, `template_h`, `use_forestflow`, `lya_tracer`, `prior_policy`
  (`reject`/`external`), `metal_alpha_reference`, `growth_from_cosmology`.
- Hybrid model: native Vega template stays fixed; ForestFlow supplies at Vega's `z_eff` only
  `bias`, `bias_eta` (Vega derives beta), the nonlinear factor `forestflow_dnl`
  (`ArinyoModel.nonlinear_correction`) and, with metals, `forestflow_metal_pressure`.
- `get_requirements`: `forestflow_coefficients` at `[zeff]` and `lya_cosmology` (for `growth_rate`).
- Shared metals: `_load_metal_model` takes cup1d `Contaminants(...).metal_models["Si_kaiser"]`;
  `metal_parameters` = same public `metal_*` names as the P1D likelihood; `metal_values` evaluates
  bias/beta/decorrelation at `zeff` (`_SILICON` maps cup1d line -> Vega line name).
- `metal_alpha_reference` (a `Fit.save` file, public mapping, or cup1d global IC file) fixes Vega's
  `alpha_<line>` once at init via `metal_amplitude_exponents` (d ln|b| / d ln(1+z) at `zeff`,
  `main_config_zeff`); passed as `parameter_overrides` (vega_fork-only kwarg).
  `metal_alpha_at(point)` checks a best fit against the frozen `metal_alpha`.
- Call chain: `logp` -> `parameters_for_evaluation` (routing + injection; also for plots) ->
  `data_chi2` (Vega `chi2(include_priors=False)` if supported, else `chi2 - compute_prior_chi2`).
- `reference_point(reference)` -> public values (legacy names translated).

## Pitfalls
- Native Vega Gaussian priors: `prior_policy: reject` raises if any exist; `external` requires each
  to be sampled in Cobaya or fixed exactly at its Gaussian mean.
- With `use_forestflow`, `bias_/bias_eta_/beta_<lya_tracer>` are popped from Vega's params/limits:
  do not map them. `template_h` must be positive (converts Vega h/Mpc grids, never sampled H0).
- Corrections are floored at `np.finfo(float).tiny` (Vega takes square roots).
- Missing coefficients (theory rejected the point) -> `logp` returns `-inf` via a string match on
  the `ValueError` message "coefficients are unavailable"; keep that message if editing.
- Silicon bias/beta set by both `metal_model` and `parameter_mapping` raises; same for `alpha_*`.
- A model may hold only one `Cup1DLikelihood` (`fit_core.cup1d_component` enforces it).
