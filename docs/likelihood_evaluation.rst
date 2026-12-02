How the P1D likelihood is evaluated in Cobaya
=============================================

This page describes the Cobaya route: what is generated from the native cup1d
configuration, what Cobaya calls for one parameter point, and which YAML key
controls each choice. The native route (cup1d's own ``Analysis``, minimizer
and emcee) is described in the cup1d documentation, page *How the likelihood
is evaluated* (``likelihood_evaluation``; sections *Setup*, *One evaluation*,
*Minimizer and sampler*, *Choices and YAML keys*, *What stays in code*). Both
routes share the same implementation of every physical step: IGM histories,
emulator inputs, emulator, training hull, P3D-to-P1D projection, observation
model, rebinning and covariance are cup1d functions called from both. What
differs is where the linear power comes from, how parameters are sampled, and
a few numerical conventions (listed at the end).

In what follows "native YAML" is the cup1d configuration (e.g.
``cup1d/configs/cm2026/cm2026_base.yaml``, a sparse overlay of
``cup1d/configs/cm2026/cm2026_defaults.yaml``) and "Cobaya YAML" is the
generated file (e.g. ``examples/dr1_cm2026_base_evaluate.yaml``).

1. From the native YAML to the Cobaya YAML
------------------------------------------

.. code-block:: bash

   python scripts/config_from_cup1d.py ../cup1d/configs/cm2026/cm2026_base.yaml \
       examples/dr1_cm2026_base_evaluate.yaml

``scripts/config_from_cup1d.py`` calls
``lya_interface.from_cup1d.write_interface_config``, which writes the output
of ``interface_info_from_cup1d``; this builds a native ``cup1d.Analysis``
from the native YAML (``Args.from_yaml``, ``create_output=False``) unless
one is passed. The generator refuses native Gaussian priors
(``NotImplementedError``), since they are not translated to Cobaya yet.

The Cobaya YAML has four components (CAMB and three lya_interface classes)
and a ``params`` block (no
sampler: the sampler is added by ``scripts/prepare_mcmc.py``/``run_mcmc.py``
or by the notebooks):

.. list-table::
   :header-rows: 1

   * - Component
     - Class
   * - ``camb``
     - Cobaya's CAMB
   * - ``lya_interface.theory.lya_cosmology.LyaCosmology``
     - linear-power snapshot and star parameters
   * - ``lya_interface.theory.p1d_emulator.P1DEmulatorTheory``
     - IGM, emulator inputs, hull, emulator, projection
   * - ``lya_interface.likelihoods.cup1d.Cup1DLikelihood``
     - observation model, rebinning, covariance

What is frozen in the Cobaya YAML
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These numbers are computed once from the native ``Analysis`` at generation and
written into the Cobaya YAML:

.. list-table::
   :header-rows: 1

   * - Cobaya YAML entry
     - Source in the native configuration
     - Code
   * - ``params.<name>.prior`` (``min``, ``max``), ``ref``
     - ``Likelihood.free_params`` (flat priors of every free parameter:
       ``cosmo_priors``, ``cosmo_prior_nsigma``, ``cosmo_prior_expansion``,
       ``nrun_prior_half_width``, ``fid_igm``/``fid_cont``/``fid_syst``
       ``flat_priors``, IGM prior options, ``cont_log_amp_min``; ``ref`` =
       native fiducial/IC value)
     - ``interface_info_from_cup1d``
   * - ``params.<name>.proposal``
     - ``proposal_fraction`` (0.01) of the prior range; argument of
       ``interface_info_from_cup1d``, not a native key
     - ``interface_info_from_cup1d``
   * - fixed ``H0``, ``ombh2``, ``omch2``, ``mnu``, ``nnu``, ``omk``,
       ``tau``, ``nrun`` (and any CAMB input away from CAMB's default, with a
       warning); ``camb.extra_args.pivot_scalar`` (and ``pivot_tensor``)
     - ``fid_cosmo_label``
     - ``fixed_cosmology``
   * - ``LyaCosmology.z_star``, ``k_star_ikms``
     - ``z_star``, ``kp_kms``
     - ``interface_info_from_cup1d``
   * - ``LyaCosmology.kmax_iMpc``
     - ``kmax`` of the fiducial LaCE cosmology (``get_kmax_linP_Mpc``)
     - ``interface_info_from_cup1d``
   * - ``P1DEmulatorTheory.emulator_label``
     - ``emulator_label`` (must still agree at run time)
     - ``P1DEmulatorTheory.initialize``
   * - ``P1DEmulatorTheory.projection``
     - ``projection``
     - ``make_integrator``
   * - ``P1DEmulatorTheory.cosmology_domain``
     - ``cup1d.theory.theory.cosmology_domain``: free parameters within their
       flat prior (``cosmo_priors``), fixed ones at their fiducial value;
       ``H0`` (when fixed) in ``cobaya_H0_domain``, widened to include the
       fiducial H0
     - ``P1DEmulatorTheory.calculate``
   * - ``camb.extra_args``
     - ``cobaya_camb_extra_args`` (+ ``pivot_scalar``/``pivot_tensor`` of
       ``fid_cosmo_label``)
     - ``component_defaults``
   * - ``LyaCosmology.snapshot_nodes``
     - ``cobaya_snapshot_nodes``
     - ``component_defaults``
   * - ``Cup1DLikelihood.covariance_asset``
     - the emulator covariance file native cup1d reads
       (``cup1d.likelihood.likelihood.emulator_covariance_path``:
       ``l1O_cov_<label>.npy`` in ``LaCE/data/covariance`` or
       ``ForestFlow/data/covariance``)
     - ``make_backend``
   * - ``Cup1DLikelihood.fiducial_M``
     - :math:`M(z) = H(z)/(1+z)` of ``fid_cosmo_label`` at every data
       redshift, used to project the emulator covariance
     - ``make_backend``
   * - ``native_config``, ``native_fingerprint`` (theory and likelihood)
     - path of the native YAML (``<package>:<path>`` inside a checkout) and
       ``Args.config_fingerprint()``
     - ``check_native_fingerprint``

``lya_interface.from_cup1d.component_defaults(args)`` writes nothing that is
not in the native YAML, except ``Cup1DLikelihood.blinding_policy: native``
(which is what makes the Cobaya route blind the star parameters as native
cup1d). ``stop_at_error`` keeps the class default (true).

What is read from the native YAML at run time
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``P1DEmulatorTheory.initialize`` and ``Cup1DLikelihood.initialize`` re-read
the native YAML through ``lya_interface.cup1d_bridge.native_configuration``
(``Args.from_yaml``). From it they take:

- the free IGM and nuisance coefficient names
  (``set_free_likelihood_parameters``) and the IGM histories (``fid_igm``,
  ``igm_params``; ``make_igm`` builds ``cup1d.models.igm.model_igm.IGM``,
  re-exported as ``lya_interface.igm.IGM``);
- ``n_k_emu`` (number of log-spaced k per redshift at which the emulator is
  evaluated) and whether the Kaiser metal model is on
  (``fid_cont.metal_model_type``);
- the data (``data_label``, scale cuts ``kmin_ikms``, ``kmax_ikms``,
  ``kmax_nyquist_fraction``, ``z_min``, ``z_max``, ``p1d_fname``,
  ``p1d_cov_fname``, ``cov_syst_type``, ...) through
  ``cup1d.p1ds.factory.set_p1d``;
- the contaminant and systematic models (``fid_cont``, ``fid_syst``,
  ``ic_correction``, ``syst_data_labels``), the covariance options
  (``cov_factor``, ``emu_cov_type``) and the rebinning (``k_rebin_factor``,
  ``k_rebin_margin``, ``shared_k_grid``);
- the training hull (``use_hull``, ``hull_reject``, ``hull_margin``; a value
  in the Cobaya YAML overrides it, e.g. ``use_hull: false`` in a test), the
  fiducial cosmology for the setup k-range check (``fid_cosmo_label``),
  ``include_logdet`` (a value of ``Cup1DLikelihood.include_logdet``
  overrides it), and the inference numerics used by ``minimize_point`` and
  ``estimate_local_errors`` (``minimizer``, ``errors``).

With ``blinding_policy: native``, ``LyaCosmology.must_provide`` reads the
blinding offsets from the same native YAML (``cup1d_bridge.native_blinding``,
which calls ``Blinding.from_data``) when the likelihood requests
``lya_blinding``.

Fingerprint check
^^^^^^^^^^^^^^^^^

``Args.config_fingerprint()`` is the SHA-256 of the fully resolved native
settings (``Args.to_config()``, machine-dependent paths excluded, canonical
JSON). Both components recompute it at initialization
(``check_native_fingerprint``) and raise ``NativeConfigurationChanged`` if it
differs from ``native_fingerprint``: a change of the native YAML *or* of the
cup1d defaults after generation would otherwise make the frozen numbers above
disagree with the settings re-read at run time. The fix is to regenerate the
Cobaya YAML. A hand-written YAML without ``native_fingerprint`` skips the
check. ``native_configuration`` also refuses native statistical priors
(``use_star_priors``, ``prior_Gauss_rms``, ``Gauss_priors`` in any section),
which Cobaya would otherwise silently ignore.

2. Initialization (once)
------------------------

1. ``Cup1DLikelihood.initialize`` → ``cup1d_bridge.make_backend``: reads the
   data (``set_p1d`` per ``data_label``; synthetic data labels are refused),
   checks ``fiducial_M`` covers every data redshift, loads the emulator
   covariance (``covariance_asset``; it may be omitted only if
   ``cov_factor.val_emu`` is zero everywhere), and builds
   ``cup1d.likelihood.external.ExternalP1DLikelihood`` with
   ``Contaminants(fid_cont, ic_correction)`` and ``Systematics(fid_syst)``.
   ``ExternalP1DLikelihood.__init__`` builds the rebinning grids
   (``cup1d.utils.rebinning.Rebinning(data, k_rebin_factor, shared_k_grid,
   k_rebin_margin)``) and the effective covariance with native cup1d's own
   ``cup1d.likelihood.likelihood.Likelihood.set_icov`` (statistical and
   systematic data covariance multiplied by ``cov_factor.val_stat**2`` and
   ``val_syst**2`` per redshift, plus the relative emulator covariance
   projected onto the data bins with ``fiducial_M``, times ``val_emu**2``,
   with the correlations selected by ``emu_cov_type``; the total multiplied
   by ``val_full**2``), and its Cholesky factors. It exposes a
   ``PredictionRequest``: the fine (pre-rebinning) k grid of every data set
   and redshift, the largest data k per row, and an identity hash of the
   data, covariance and settings.
2. ``get_requirements`` passes that request to ``P1DEmulatorTheory``
   (``forestflow_p1d``; the product names keep the historical
   ``forestflow_`` prefix also for LaCE) and, with native blinding, asks
   ``LyaCosmology`` for the blinding offsets (``lya_blinding``).
3. ``P1DEmulatorTheory.initialize``: checks the fingerprint and the emulator
   label, builds the IGM histories, the parameter registry (public Cobaya
   names such as ``igm_tau_eff_2``, ``metal_*``, ``p1d_*`` ↔ native names,
   :doc:`parameter_mapping`), the emulator
   (``cup1d.emulator.factory.set_emulator(emulator_label,
   projection=projection)``, the same ``Emulator`` object as native cup1d),
   and the quadrature
   (``cup1d.theory.projection.make_integrator(projection)``).
   ``P1DEmulatorTheory.set_emulator`` reads the emulator's pivot
   ``kp_Mpc``, its largest k (``Emulator.kmax_iMpc``) and its redshift
   coverage (``Emulator.zmin``, ``Emulator.zmax``); the smallest k
   (``Emulator.kmin_iMpc``) enters the setup check of the next step.
4. ``P1DEmulatorTheory.must_provide``: stores the request, forms the union of
   the P1D, coefficient (Vega) and ``derived_redshifts``, and makes native
   cup1d's setup checks with its functions: ``Emulator.check_redshifts`` on
   that union and ``cup1d.emulator.factory.check_emulator_k_range`` on the
   requested (fine) grids with the fiducial :math:`M(z)` of
   ``fid_cosmo_label`` (raise above the emulator's kmax, warn once below its
   kmin). With ``use_hull`` it builds ``cup1d.emulator.hull.TrainingDomain``
   (training points of the suite, expanded by ``1 + hull_margin``, policy
   ``hull_reject``), the class of native cup1d's ``Theory``. It then asks
   ``LyaCosmology`` for those redshifts.
5. ``LyaCosmology.must_provide``: asks CAMB for the linear ``delta_nonu``
   (baryons + CDM) and ``delta_tot`` power interpolators up to ``kmax_iMpc``
   at every requested redshift (plus ``z_star``), ``H(z)``, ``fsigma8(z)``
   and ``sigma8(z)``.

3. One evaluation
-----------------

Cobaya evaluates one parameter point at a time (no batch). Parameters are
physical values (with ``sample_in_unit_cube: true`` in a production YAML,
Cobaya samples ``<name>_cube`` in [0, 1] and maps it to
:math:`\min + (\max - \min)\, x`; see ``lya_interface.unit_cube``). The flat
priors are Cobaya's; points outside them never reach the theory.

.. code-block:: text

   Cobaya point (As, ns[, nrun], igm_*, metal_*, p1d_*)
    │
    ├─ camb                       CAMB at the exact requested redshifts
    │                             (transfer functions reused when only As/ns/nrun change)
    ├─ LyaCosmology.calculate     Pk_interpolator(delta_nonu) copied on snapshot_nodes
    │                             log-k nodes -> CobayaCosmologySnapshot (immutable);
    │                             f(z) = fsigma8/sigma8 x sigma8_tot/sigma8_cb;
    │                             derived Delta2star, nstar, alphastar at (z_star, k_star_ikms),
    │                             blinded with the native offsets (diagnostics only)
    ├─ P1DEmulatorTheory.calculate
    │   1. cosmology_domain check (H0, ombh2, ..., nrun)             -> reject
    │   2. (redshift coverage and k range: checked at setup, raise)
    │   3. emulator inputs: cup1d.theory.emulator_inputs.emulator_inputs
    │        Delta2_p, n_p (snapshot.get_linP_Mpc_params(z, kp_Mpc)),
    │        mF, gamma (IGM histories), sigT_Mpc = sigT_kms / M(z),
    │        kF_Mpc = kF_kms x M(z), with M(z) of the snapshot
    │   4. physical inputs (cup1d admissible_inputs): finite, 0 < mF < 1,
    │      Delta2_p, gamma, sigT, kF > 0                              -> reject
    │   5. training hull (cup1d TrainingDomain.admit): counted; outside
    │      -> reject with hull_reject: true, kept with hull_reject: false
    │   6a. ForestFlow (forest_mpg_gp): Emulator.arinyo(inputs) -> Arinyo coefficients;
    │       cup1d_bridge.project_request -> cup1d.theory.projection.project_fused:
    │       ArinyoModel + LinearTheoryGrid of the snapshot, P3D(k, mu) projected with
    │       the `projection` quadrature on n_k_emu log-spaced k per row (or every
    │       fine k), interpolated to the fine grid; Kaiser metal moments from the
    │       same pass if metal_model_type: Kaiser
    │   6b. LaCE (lace_mpg): cup1d.theory.projection.emulate_request ->
    │       Emulator.emulate_p1d_Mpc on the same rows
    │       (emulator P1D not finite and positive, cup1d admissible_p1d -> reject)
    │   7. P1D_kms = M(z) x P1D_Mpc; state["forestflow_p1d"] = powers + context
    │      (request identity, redshifts, mean flux, M(z))
    └─ Cup1DLikelihood.logp
        ExternalP1DLikelihood.evaluate_from_p1d
          apply_observation_model (cup1d.models.observation), per data-set group:
            P = (C_HCD x C_mul_metals x IC_corr x P_lya + C_add_metals) x C_res
            (C_res only for syst_data_labels; one contaminant pass per group of
             data sets sharing a fine grid, then each data set's resolution)
          Rebinning.rebinning onto the data bins
          chi2 = r^T C^-1 r with scipy cho_solve (gaussian_residual), per redshift
          block, or on the full data vector when the data set has a full covariance
        prediction not finite before or after the observation model -> -inf
        loglike = -chi2/2 (log det C only with include_logdet: true)

A rejected point (any ``ModelDomainError`` above, or a
``cup1d.theory.projection.InvalidPrediction`` of the projection/emulator)
stores an invalid ``forestflow_p1d`` product and ``Cup1DLikelihood.logp``
returns ``-inf``; a prediction that is not finite after the observation model
also gives ``-inf`` (``ExternalP1DLikelihood.evaluate_from_p1d``,
``valid=False``). No second CAMB call is made. Configuration errors
(``NumericalCoverageError``, redshifts or k outside the emulator range,
malformed grids, missing assets) raise instead of rejecting.

Caching: Cobaya reruns only the components whose inputs changed. A nuisance
change (``metal_*``, ``p1d_*``) reuses CAMB, the snapshot and the emulator;
an IGM change (``igm_*``) reuses CAMB and the snapshot; a change of
``As``/``ns`` reruns everything (CAMB reuses its transfer functions).

Derived parameters: ``Delta2star``, ``nstar``, ``alphastar`` (LaCE's
quadratic fit of :math:`\log P(k)` over :math:`k/k_\star` in [0.5, 2] at
``z_star``, from ``cup1d_bridge.star_parameters``), blinded through
``cup1d.utils.blinding`` when the data are blinded. Optional
``P1DEmulatorTheory.derived_redshifts`` adds per-redshift diagnostics
(``bias``, ``bias_eta``, ``beta``, ``mean_flux``, ``tau_eff``, ``T0_K``,
``gamma``, ``sigT_kms``, ``kF_kms``, ``Delta2_p``, ``n_p``).

4. Minimizer, errors and sampling on this route
-----------------------------------------------

- **Minimizer**: ``lya_interface.fit_core.minimize_point`` minimizes
  ``-log posterior`` of the Cobaya model (all likelihoods + Cobaya priors) in
  the unit cube of the prior bounds with cup1d's
  ``cup1d.inference.minimize.nelder_mead_restarts`` (the same Nelder-Mead
  restarts as native, with the native ``minimizer`` settings: ``neval``,
  ``chi2_tol``, ``xatol``, ``max_restarts``) under a total budget
  ``max_evals=10000`` (an argument). Rejected points have an infinite
  objective.
- **Local errors**: ``lya_interface.errors.estimate_local_errors``,
  Gauss-Newton :math:`J^T C^{-1} J` from the derivatives of the rebinned
  model (native ``errors`` settings: ``step`` 1e-4 in the unit cube,
  one-sided at a bound; ``method``; ``flat_prior_curvature``), plus the
  curvature of the Cobaya priors.
- **Sampling**: Cobaya's Metropolis sampler, one chain per MPI rank, set up by
  ``scripts/prepare_mcmc.py`` and run by ``scripts/run_mcmc.py``
  (``scripts/README.md``). ``lya_interface.errors.sample_emcee`` is a small
  serial emcee helper for tests, not the production sampler.

5. Choices and YAML keys on this route
--------------------------------------

"Native" is the native YAML (defaults in
``cup1d/configs/cm2026/cm2026_defaults.yaml``); "Cobaya" is the generated
YAML. Frozen entries need regeneration after a change (the fingerprint check
enforces it).

.. list-table::
   :header-rows: 1

   * - Choice
     - Key
     - Default
     - Where it acts
   * - Data sets
     - native ``data_label``
     - ``[DESIY1_QMLE3]``
     - ``make_backend`` → ``set_p1d`` (run time)
   * - Redshift range
     - native ``z_min``, ``z_max``
     - 2.2, 4.2
     - ``set_p1d`` (run time)
   * - Scale cuts
     - native ``kmin_ikms``, ``kmax_ikms``, ``kmax_nyquist_fraction``;
       ``reader_scale_cuts``
     - null → reader entry (DESI: 1e-3 s/km, 0.5 k_Nyq, ``max_cov`` 1e3)
     - data readers (run time)
   * - Smooth P1D of the emulator covariance
     - native ``smooth_p1d``
     - 0.3 x GCV, 4 iterations, median of 3
     - data readers (run time)
   * - Systematic covariance
     - native ``cov_syst_type``
     - ``red``
     - DESI reader (run time)
   * - Covariance factors
     - native ``cov_factor.val_stat/val_syst/val_emu/val_full``
     - 1.05/1.0/1.0/1.0
     - ``Likelihood.set_icov`` via ``ExternalP1DLikelihood`` (run time)
   * - Emulator-covariance correlations
     - native ``emu_cov_type``
     - ``full``
     - ``set_icov`` (run time)
   * - Emulator-covariance file
     - Cobaya ``covariance_asset``
     - ``l1O_cov_<label>.npy``
     - ``make_backend`` (frozen)
   * - Covariance projection M(z)
     - Cobaya ``fiducial_M``
     - from ``fid_cosmo_label``
     - ``set_icov`` (frozen)
   * - Quadratic form
     - none (always Cholesky)
     - —
     - ``gaussian_residual``; native ``covariance_method`` is ignored
   * - Covariance normalization
     - native ``include_logdet`` (Cobaya value overrides)
     - false
     - ``evaluate_from_p1d``
   * - Rebinning grid
     - native ``k_rebin_factor``, ``k_rebin_margin``, ``shared_k_grid``
     - 32, 0.05, true
     - ``Rebinning`` (run time)
   * - Emulator k sampling
     - native ``n_k_emu``
     - 64
     - ``project_fused``/``emulate_request`` (run time)
   * - Emulator
     - native ``emulator_label`` (Cobaya copy must agree)
     - ``lace_mpg``
     - ``set_emulator``
   * - P3D→P1D quadrature (ForestFlow)
     - ``projection`` (frozen copy in Cobaya)
     - ``k_mu``, k_perp 1e-4–100 /Mpc, split 0.4 /Mpc, 32+32 nodes
     - ``make_integrator``
   * - Training hull
     - native ``use_hull``, ``hull_reject``, ``hull_margin`` (Cobaya values
       override)
     - true, true, 0.05
     - ``TrainingDomain`` in ``must_provide``/``calculate`` (run time)
   * - Pivot redshifts
     - native ``fid_igm.z_0``, ``fid_cont.metal_z_0``, ``fid_cont.hcd_z_0``,
       ``fid_syst.z_0``
     - 3.0
     - ``make_igm``, ``Contaminants``, ``Systematics`` (run time)
   * - Minimizer and errors
     - native ``minimizer.*``, ``errors.*``
     - 1000, 0.1, 1e-6, null; ``gauss_newton``, 1e-4, true
     - ``minimize_point``, ``estimate_local_errors`` (run time)
   * - Fixed background cosmology
     - native ``fid_cosmo_label``
     - ``Planck18_wonu``
     - Cobaya fixed ``params`` (frozen)
   * - Admitted cosmology
     - native ``cosmo_priors`` (free parameters), ``cobaya_H0_domain``
     - [65, 70]
     - ``cosmology_domain`` (frozen)
   * - Star pivot
     - native ``z_star``, ``kp_kms`` → Cobaya ``z_star``, ``k_star_ikms``
     - 3, 0.009 s/km
     - ``LyaCosmology`` (frozen)
   * - Free parameters and flat priors
     - native ``fid_igm``, ``fid_cont``, ``fid_syst``, ``cosmo_priors``,
       ``cosmo_prior_nsigma``, ``fix_cosmo``, ``vary_alphas``, ...
     - see cup1d defaults
     - Cobaya ``params`` (frozen)
   * - IGM histories
     - native ``fid_igm``, ``igm_params``
     - CM2026
     - ``make_igm`` (run time)
   * - Contaminants
     - native ``fid_cont`` (metals, Kaiser options, HCD), ``ic_correction``
     - CM2026
     - ``Contaminants`` (run time)
   * - Resolution correction
     - native ``fid_syst``, ``syst_data_labels``
     - null = every data set
     - ``Systematics``, ``dataset_nuisance`` (run time)
   * - Linear power sampling
     - Cobaya ``LyaCosmology.kmax_iMpc`` (fiducial LaCE kmax), native
       ``cobaya_snapshot_nodes``
     - 200 /Mpc, 4096
     - ``LyaCosmology.calculate`` (frozen)
   * - CAMB settings
     - native ``cobaya_camb_extra_args``
     - matter power only, degenerate, 1 massive ν
     - Cobaya CAMB (frozen)
   * - Blinding
     - Cobaya ``blinding_policy``
     - ``native`` (class default ``reject``)
     - ``make_backend``, ``LyaCosmology``

.. _differences-from-the-native-route:

6. Differences from the native route
------------------------------------

.. list-table::
   :header-rows: 1

   * -
     - Native cup1d
     - Cobaya route
   * - Linear power
     - LaCE CAMB run once for ``fid_cosmo_label`` on
       ``z = linspace(0, 10, 256)``, interpolated in z, then rescaled per
       point for ``As``/``ns``
       (``lace.cosmo.rescale_cosmology.RescaledCosmology``)
     - Cobaya CAMB at the exact data redshifts per point (transfer functions
       reused), copied on 4096 log-k nodes
   * - Rejected point
     - posterior floor ``min_log_like`` (YAML, -1e100)
     - ``-inf``
   * - Quadratic form
     - ``covariance_method`` (``inverse`` default, or ``cholesky``)
     - always Cholesky (``cho_solve``)
   * - Evaluation
     - batched (``predict_batch`` → ``log_like_rows``)
     - one point per call
   * - Priors
     - ``Likelihood`` (flat + optional Gaussian/star priors)
     - Cobaya flat priors; native Gaussian/star priors refused
   * - Derived
     - blobs ``Delta2_star``, ``n_star`` (and ``alpha_star`` when ``nrun`` is
       free)
     - ``Delta2star``, ``nstar``, ``alphastar`` (+ optional per-z
       diagnostics)
   * - Sampler
     - emcee (single ensemble over MPI)
     - Cobaya Metropolis (one chain per rank)

Rejected points (A11): both routes exclude the point; with a floor of
``-1e100`` the native minimizer and emcee treat it as excluded, so the two
conventions are equivalent for inference. The Cholesky/inverse difference
changes chi2 only at round-off level.

Linear power (A12): the dense-z interpolation of native LaCE against the
exact provider redshifts of Cobaya shifts the joint chi2 by about -0.0231 to
-0.0236 at the tested As/ns/IGM/H0 points (validation record in
:doc:`validation`); ``notebooks/tests/linear_power_rescaling`` compares both
rescalings with direct CAMB runs, and
``notebooks/07_dr1_p1d_lace_cobaya_vs_cup1d.py`` compares the two
minimizations of the CM2026 ``lace_mpg`` baseline.

Cuts and domain checks of the two routes (after this change both routes apply
the same set, through the same cup1d functions):

.. list-table::
   :header-rows: 1

   * - Check
     - Native cup1d
     - Cobaya route
     - Shared code
   * - Flat priors
     - ``Likelihood`` (floor)
     - Cobaya priors, same bounds
     - ``Likelihood.free_params`` → generator
   * - Cosmology domain (background, running)
     - free parameters bounded by their flat priors; fixed ones cannot change
     - ``cosmology_domain`` per point (free: prior bounds; fixed: fiducial;
       H0 also ``cobaya_H0_domain`` for joint fits)
     - ``cup1d.theory.theory.cosmology_domain``
   * - Redshift coverage
     - setup, raises
     - setup (``must_provide``), raises (was: per point, reject)
     - ``Emulator.check_redshifts``
   * - Emulator k range
     - setup, raises above kmax of the evaluated grid, warns below kmin (was:
       largest data bin centre, no kmin)
     - setup, same (was: per point with the point's M(z), reject)
     - ``cup1d.emulator.factory.check_emulator_k_range``
   * - Physical inputs (finite, 0<mF<1, positive Delta2_p, gamma, sigT, kF)
     - per point, floor (was: none)
     - per point, reject
     - ``cup1d.theory.emulator_inputs.admissible_inputs``
   * - Star priors
     - ``use_star_priors``
     - refused at setup (not translated)
     - —
   * - Training hull
     - ``TrainingDomain``: reject or keep+count
     - same (was: skipped with ``hull_reject: false``; own construction)
     - ``cup1d.emulator.hull.TrainingDomain``
   * - Emulator P1D finite and positive
     - per point, floor (was: non-finite only)
     - per point, reject
     - ``cup1d.theory.projection.admissible_p1d``
   * - Non-finite after observation model
     - NaN chi2 → floor
     - ``-inf`` (was: raised)
     - ``ExternalP1DLikelihood.evaluate_from_p1d``

The redshift union of the Cobaya theory also contains the coefficient (Vega)
and ``derived_redshifts``; with P1D data only it is the native set.
