Workflow
========

This page goes from a native cup1d configuration to a likelihood evaluation,
a minimization and an MCMC run. :doc:`likelihood_evaluation` describes what
each step calls; paths are relative to the lya_interface checkout, with cup1d,
LaCE and ForestFlow as sibling checkouts (:doc:`installation`).

1. Generate the Cobaya YAML
---------------------------

The P1D Cobaya YAMLs are generated from cup1d configurations:

.. code-block:: bash

   python scripts/config_from_cup1d.py ../cup1d/configs/cm2026/cm2026_base.yaml \
       examples/dr1_cm2026_base_evaluate.yaml

The generated YAML stores a fingerprint of the native configuration: if the
cup1d YAML or the cup1d defaults change, initialization fails until the YAML
is regenerated. ``scripts/config_from_cup1d.py`` also re-syncs the
``As``/``ns`` bounds of hand-written examples. The YAMLs have no sampler
block: chains are set up by ``scripts/prepare_mcmc.py`` and
``scripts/run_mcmc.py``, minimizations by the notebooks or
:class:`lya_interface.fit.Fit`.

The examples inherit cup1d's **CM2026 baseline**:
``examples/dr1_cm2026_base_evaluate.yaml`` with the LaCE GP ``lace_mpg``
(from ``cup1d/configs/cm2026/cm2026_base.yaml``), the others with the
ForestFlow GP ``forest_mpg_gp`` and, for the joint fits with DESI DR2 BAO, the
fiducial cosmology ``Planck18_noBAO_wnu`` (the Vega template;
``cup1d/configs/cm2026/native_cm2026_forestmpggp*.yaml``). They use
DESIY1_QMLE3, cup1d's converged numerical defaults, four-node MPG-central IGM
histories, the full native contaminant/resolution configuration, statistical
covariance factor 1.05, the full emulator covariance and the training hull.
All 53 baseline parameters are sampled using exported native fiducial values
and bounds.

The calibrated emulator covariance (``covariance_asset``:
``ForestFlow/data/covariance/l1O_cov_forest_mpg_gp.npy`` or
``LaCE/data/covariance/l1O_cov_CH24_mpgcen_gpr.npy``, the files native cup1d
reads; both are in git) **is required** whenever ``cov_factor.val_emu`` is
nonzero; it is never silently disabled. Blinded data are rejected unless
``blinding_policy: native`` is selected (as in the CM2026 examples), which
applies the native DESI blinding offsets to the exported star diagnostics
without changing physical predictions (:doc:`parameter_mapping`).

``examples/validation_demo.yaml`` and ``examples/native_demo.yaml`` retain
the previous small unblinded Karacayli2022 configuration solely as a
scientific regression fixture, with explicitly disabled emulator covariance
(:doc:`validation`).

2. Evaluate a point
-------------------

.. code-block:: bash

   OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python examples/evaluate_point.py \
       examples/dr1_cm2026_base_evaluate.yaml

The Python loader (:func:`lya_interface.configuration.load_configuration`)
resolves example paths when running from another directory. ``--point``
accepts a JSON mapping overriding sampled reference values, ``--output``
overrides a sampler's output prefix, ``--packages-path`` sets the Cobaya
external-data directory (for BAO), and ``--provenance /path/to/file.json``
saves revisions, checksums, settings and the resolved registry/request
(create its parent directory first).

3. Minimize and estimate errors
-------------------------------

.. code-block:: python

   from lya_interface.fit import Fit

   fit = Fit("examples/dr1_cm2026_base_evaluate.yaml")
   best_fit = fit.minimize()            # Nelder-Mead restarts in the unit cube
   errors = fit.estimate_errors()       # Gauss-Newton local errors
   fit.save("minimizer_results.npy")    # restore with Fit.from_results

:func:`lya_interface.fit_core.minimize_point` uses cup1d's Nelder–Mead
restarts (``cup1d.inference.minimize.nelder_mead_restarts``) in the unit cube
of the prior bounds and retains the best valid evaluation without treating a
failed optimization as converged. The notebooks below run the CM2026 fits.

4. Run an MCMC
--------------

``scripts/prepare_mcmc.py`` prepares a run folder (best fit, Gauss-Newton and
proposal covariances, production YAML, best-fit figure) and
``scripts/run_mcmc.py`` runs Cobaya's Metropolis sampler, one chain per MPI
rank; ``scripts/chain_diagnostics.py`` and ``scripts/chain_plots.py`` inspect
the chains. ``scripts/README.md`` describes every script and the NERSC jobs.

Optional DESI DR2 Lyα BAO check
-------------------------------

The optional likelihood is Cobaya's built-in ``bao.desi_dr2.desi_bao_lya``,
using the `official DESI DR2 Lyα defaults
<https://github.com/CobayaSampler/cobaya/blob/master/cobaya/likelihoods/bao/desi_dr2/desi_bao_lya.yaml>`_.
It is not enabled in the baseline examples. Install the official BAO data
once:

.. code-block:: bash

   cobaya-install bao.desi_dr2.desi_bao_lya --packages-path /path/to/cobaya_packages --just-data --no-set-global
   python examples/evaluate_point.py examples/desidr2_lya_bao_only.yaml --packages-path /path/to/cobaya_packages
   python examples/evaluate_point.py examples/cup1d_desidr2_lya_bao.yaml --packages-path /path/to/cobaya_packages

The BAO-only example varies H0 and needs neither the emulator nor its
covariance. The combined configuration retains the CM2026 P1D settings and
requires those assets. It shares **one CAMB provider**, and the command-line
output separates component log-likelihoods from their total. In the
walkthrough, set ``USE_DESI_DR2_LYA_BAO = True`` and, if needed,
``BAO_PACKAGES_PATH``. P1D plots continue to report P1D-only diagnostics;
minimization uses the total likelihood.

For now this is a check using an **independence approximation**: no measured
P1D–BAO cross-covariance is included. CM2026 fixes the background parameters,
so BAO adds a constant with respect to its current sampled parameters, rather
than constraining As/ns or IGM coefficients. A broader joint analysis must
explicitly vary compatible background parameters and validate that
approximation. The optional overlay uses ``additional_likelihoods`` with
``load_configuration``; it deliberately does not replace the existing P1D
likelihood. Pass this overlay through the Python runner, not directly to
``cobaya-run``. Do not combine the full P1D likelihood with the compressed
``cobaya_lya_p1d`` likelihood for the same data.

Vega
----

An optional Vega adapter (``VegaLikelihood``) consumes the same ForestFlow
coefficient bundle at Vega's effective redshift. It deliberately retains
Vega's fixed native linear template, so this is a hybrid approximation rather
than a cosmology-consistent template replacement (:doc:`architecture`). With
the cup1d Kaiser silicon model, P1D and Vega share one set of silicon
parameters; for a joint P1D + ξ3D fit, fit P1D first and pass the saved fit as
``metal_alpha_reference`` (:doc:`metals_cup1d_vega`).

``examples/vega_native_reference.yaml`` is a reproducible adapter reference
for the supplied Lyα Vega configuration: Vega in native-template mode with
``chi2(include_priors=False)``, its Gaussian priors migrated to Cobaya once;
it is not a ForestFlow-coupled scientific fit. Coupled mode requires a
``P1DEmulatorTheory`` configuration, ``small scale nl = forestflow`` in the
Vega data INI, a documented fixed template ``h`` (the supplied template has
H0=67.36), and the fixed-template/effective-redshift/zero-cross-covariance
assumptions of :doc:`architecture`. ``examples/vega_forestflow_main.ini`` and
``examples/vega_lyaxlya_forestflow.ini`` are the derived Vega INI pair for
coupled mode, and ``examples/joint_validation_vega_forestflow.yaml`` combines
them with the small P1D validation fixture (a smoke test, not a calibrated
CM2026 production fit).

Notebooks
---------

Install the notebook extra, launch ``jupyter lab`` and select the kernel of
the environment containing the sibling editable installs. The notebooks are
tracked as Jupytext ``# %%`` Python sources only; create the local
``.ipynb`` files with

.. code-block:: bash

   jupytext --sync notebooks/*.py

- ``notebooks/01_likelihood_walkthrough.py``: evaluate a point, inspect
  derived quantities and emulator inputs, plot data/model panels at every
  redshift, optionally minimize (``RUN_MINIMIZATION``).
- ``notebooks/02_parameters_and_caching.py``: change nuisance, IGM and
  cosmology parameters, verify dependency reuse and cached restoration.
- ``notebooks/05_dr1_p1d_forestmpggp_minimization.py`` and
  ``notebooks/06_dr1_p1d_forestmpggp_kaiser_minimization.py``: CM2026 fits
  with ``forest_mpg_gp`` (with Kaiser metals in the second).
- ``notebooks/07_dr1_p1d_lace_cobaya_vs_cup1d.py``: ``lace_mpg``, Cobaya vs
  native cup1d (chi2 at the native best fit, minimization from the same
  initial conditions, Gauss-Newton errors).
- ``notebooks/metals.py``: the Kaiser silicon model shared by P1D and ξ3D.
- ``notebooks/tests/hires_forestflow_validation.py`` and
  ``notebooks/tests/linear_power_rescaling.py``: native vs interface for
  ``hires_forestflow`` and accuracy of the As/ns rescalings of the linear
  power.
- ``notebooks/joint_DR1P1D_DR2BAO.py``: DR1 P1D with ``forest_mpg_gp`` and
  the four DESI DR2 BAO correlations fitted with Vega.
- ``notebooks/04_joint_cup1d_vega_mock.py``: joint DESI DR1 cup1d + Vega Y3
  mock smoke fit.

The README describes each notebook in more detail.
