# theory/: Cobaya Theory components

## lya_cosmology.py -> `LyaCosmology(Theory)`
- Cosmology only (never IGM/contaminants). Provides `lya_cosmology` (a `CobayaCosmologySnapshot`),
  `lya_blinding`, and derived params `Delta2star`, `nstar`, `alphastar` (`DERIVED_ALIASES`).
- `must_provide`: merges requested redshifts (+ `z_star`, + YAML `redshifts`) and asks CAMB for
  `Pk_interpolator` (`delta_nonu` and `delta_tot`, linear), `Hubble`, `fsigma8`, `sigma8_z`.
  A `lya_blinding` request (from `Cup1DLikelihood` with `blinding_policy: native`) loads
  `cup1d_bridge.native_blinding`; conflicting native configs raise.
- `calculate`: samples the Pk interpolator on `snapshot_nodes` log-k points up to `kmax_iMpc`, copies
  into the frozen snapshot (no live provider/CAMB kept), computes stars, blinds only `state["derived"]`.
- `_growth_rate_cb`: f of CDM+baryons = fsigma8/sigma8_z * sigma8_tot/sigma8_cb (`_sigma_R`), fixes
  the massive-neutrino bias of CAMB's fsigma8/sigma8 ratio.
- Requires input params `As`, `ns`, `nrun`, `mnu` (`get_requirements`).

## p1d_emulator.py -> `P1DEmulatorTheory(Theory)`
- Options: `native_config`, `native_fingerprint`, `parameter_definitions`, `emulator_label`,
  `projection`, `use_hull`/`hull_reject`/`hull_margin`, `cosmology_domain`, `derived_redshifts`.
- `initialize`: `native_configuration` (fingerprint check) -> `emulator_label` must equal the native
  one -> hull settings default to native -> `make_igm`, `registry_for` (`mapping("IGM")`) ->
  `cosmology_domain` must cover `H0 ombh2 omch2 mnu nnu omk nrun` -> cup1d `set_emulator` ->
  `make_integrator(projection)`. `metal_moments` on iff native `metal_model_type == "Kaiser"`
  (requires ForestFlow). `n_k` = native `n_k_emu`.
- `set_emulator(emulator)`: wraps with cup1d `as_emulator`; inputs must be exactly
  {Delta2_p, n_p, mF, gamma, sigT_Mpc, kF_Mpc} (+ optional alpha_p).
- `must_provide`: takes one `PredictionRequest` from `forestflow_p1d` (a second, different request
  raises: combine data groups in one likelihood) and `forestflow_coefficients` redshifts (Vega);
  checks emulator z coverage and k range (`_check_k_range`, skipped for hand-built test components
  without `native_args`); builds `TrainingDomain`; requests `lya_cosmology` at all redshifts.
- `calculate` chain: cosmology-domain check -> `route` IGM params -> cup1d `emulator_inputs` (snapshot
  linP params at `kp_iMpc`, `M = get_dkms_diMpc`) -> `admissible_inputs` -> hull `admit` ->
  ForestFlow: `emulator.arinyo` -> `ArinyoModel` + `LinearTheoryGrid` -> `cup1d_bridge.project_request`
  (P1D and optional metal moments in one pass); LaCE: cup1d `emulate_request` (no Arinyo: coefficient
  products `None`, bias diagnostics NaN).
- Products (all `MappingProxyType`): `forestflow_p1d` {valid, powers, context (`PredictionContext`),
  inputs, cosmology_id, metal_moments}, `forestflow_arinyo`, `forestflow_coefficients` (keyed by z),
  `forestflow_diagnostics` (mean_flux, tau_eff, T0_K, gamma, sigT_kms, kF_kms, Delta2_p, n_p, bias,
  bias_eta, beta, ...). Names say "forestflow" even with LaCE.
- Derived columns: `diagnostic_column_name(q, z)` = `<q>_z_<float.hex(z)>` for each
  `DIAGNOSTIC_QUANTITIES` x `derived_redshifts`.
- `hull_checks` / `hull_rejections` properties mirror native `Theory` counters.

## Pitfalls
- A `ModelDomainError` anywhere in `calculate` yields `forestflow_p1d = {valid: False, reason}` and
  `None` for the other products (likelihoods return `-inf`); any other exception propagates
  (`stop_at_error: True`). Do not catch broad errors into rejections.
- On rejection `state["derived"]` is `{}` even when `derived_redshifts` are configured.
- `project_request` is called with `kmax_iMpc=np.inf`: the k range is only checked at setup.
- `beta` diagnostic uses the snapshot growth rate: f * bias_eta / bias.
- Never create a CAMB/cosmology object per point here: everything comes from the snapshot
  (`_check_k_range` builds a LaCE `Cosmology` once, at setup, for the fiducial M(z)).
