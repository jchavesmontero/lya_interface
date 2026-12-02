Architecture
============

.. code-block:: text

   CAMB (cosmological parameters)
     ↓ linear delta_nonu P(k,z), H(z), fsigma8(z), sigma8(z)
   LyaCosmology → immutable snapshot + Delta2star/nstar/alphastar
     ↓ snapshot                  ↑ no IGM or nuisance dependencies
   P1DEmulatorTheory ← igm_* → native cup1d IGM histories and emulator
     ↓ Arinyo coefficients (forest_mpg_gp) + uncontaminated ragged P1D (or lace_mpg P1D)
   Cup1DLikelihood ← p1d_* → native observation model → rebin → covariance
     ↓ data log likelihood only
   VegaLikelihood ← BAO nuisances + ForestFlow coefficient factor → native Vega χ²
     ↓ data log likelihood only (native Gaussian priors are registered once upstream)
   Cobaya → statistical priors → posterior, sampler or likelihood-only minimizer

``initialize`` loads static assets/configuration. The likelihood constructs a
static request from cup1d's fine ``Rebinning`` grids, passing only serialized
data through ``get_requirements``. The P1D emulator theory's ``must_provide``
requests the union of redshifts from ``LyaCosmology``, which requests
explicitly linear baryon+CDM power and matching background/growth from CAMB.
No live backend crosses this boundary, and no circular dependency is needed.

``calculate`` stores all point-dependent products in Cobaya state, including
derived outputs. Provider snapshots copy their arrays and never capture a
changing provider. A → B → A restores correct immutable states. Products have
explicit getters or ``get_can_provide``; star outputs use
``get_can_provide_params``. Cobaya registers only requested products:
diagnostic clients must request ``forestflow_arinyo`` before asking the
provider for it.

Nuisance-only changes reuse CAMB and ForestFlow. IGM-only changes rerun
emulation/projection but not CAMB. Cosmology changes invalidate all downstream
products. CAMB itself can reuse transfer functions for primordial-only
changes.

Requests retain ragged fine grids, original group/redshift ordering, units,
prediction stage, and a hash of resolved scientific
configuration/data/covariance. Emulation is deduplicated by redshift.
Identical ``(z, grid)`` projections within a point are reused. No unbounded
extra parameter cache is introduced; upstream projection geometry caching is
bounded.

Vega-only consumers request coefficient redshifts without requesting a P1D
projection. The theory evaluates the union of static P1D and Vega redshifts
once per point. Vega receives predicted ``bias`` and ``bias_eta`` plus a
bias-free ForestFlow nonlinear factor; its own tracer, Kaiser, metal, peak and
smooth handling is retained. Its template unit conversion requires documented
fixed template ``h``, never sampled H0. When Vega's native
``skip-nl-model-in-peak`` option is enabled, the ForestFlow factor is likewise
omitted from the peak-only call and retained for the smooth component.

All physics is cup1d's: the observation model, rebinning and covariance are
``cup1d.likelihood.external.ExternalP1DLikelihood`` (which reuses native
``Likelihood.set_icov``), the prediction contract and projection are
``cup1d.theory.projection``, the emulator is
``cup1d.emulator.factory.Emulator``, and the IGM histories are
``cup1d.models.igm``. No ForestFlow or LaCE code is copied here. How one
evaluation is assembled, and which YAML key controls each choice, is described
in :doc:`likelihood_evaluation`.

The implementation follows `Cobaya's dependency lifecycle
<https://cobaya.readthedocs.io/en/stable/theories_and_dependencies.html>`_
and `cosmological product contracts
<https://cobaya.readthedocs.io/en/stable/cosmo_theories_likes.html>`_.

IGM and derived-output contracts
--------------------------------

``lya_interface.igm`` re-exports cup1d's IGM classes (``cup1d.models.igm``:
``IGM``, ``IGM_model``, ``MeanFlux``, ``Thermal``, ``Pressure``), so a Cobaya
run evaluates exactly the native histories; the package only keeps the
``lya_interface.igm`` import path.

Set ``derived_redshifts`` on ``P1DEmulatorTheory`` to save scalar shared
diagnostics at those exact redshifts. Names use the exact floating-point
hexadecimal redshift encoding, not rounded decimals, and
``derived_output_mapping()`` records each column's quantity, redshift, and
units. The outputs include bias, bias_eta, beta, mean flux, tau_eff, T0,
gamma, thermal and pressure scales, and the ForestFlow pivot inputs. Invalid
zero bias produces ``NaN`` beta rather than a spurious finite value.

Modules
-------

The :doc:`api` documents every module.

Cobaya components:

- ``theory/lya_cosmology.py`` (``LyaCosmology``): CAMB products → immutable
  ``CobayaCosmologySnapshot`` (``cosmology.py``) and the derived star
  parameters.
- ``theory/p1d_emulator.py`` (``P1DEmulatorTheory``): emulator inputs,
  training hull, emulator (``cup1d.emulator.factory.set_emulator``:
  ForestFlow GP ``forest_mpg_gp`` with Arinyo projection, or LaCE GP
  ``lace_mpg``), raw P1D.
- ``likelihoods/cup1d.py`` (``Cup1DLikelihood``): wraps
  ``cup1d.likelihood.external.ExternalP1DLikelihood``.
- ``likelihoods/vega.py`` (``VegaLikelihood``): Vega adapter (BAO, ξ3D).

Bridge and configuration:

- ``cup1d_bridge.py``: everything read from a native cup1d YAML (settings and
  fingerprint check, parameter ownership, IGM, observation backend,
  blinding), the projection of Arinyo coefficients, star parameters and the
  failure classes (``ModelDomainError``, ``NumericalCoverageError``,
  ``NativeConfigurationChanged``).
- ``from_cup1d.py``: generates the P1D Cobaya YAMLs from cup1d YAMLs
  (``scripts/config_from_cup1d.py``).
- ``configuration.py`` (``load_configuration``, portable ``<package>:<path>``
  paths, ``interface_base`` overlays, unit-cube sampling), ``parameters.py``
  (``ParameterRegistry``, ``route``), ``names.py`` (public names: ``igm_``,
  ``metal_``, ``p1d_``, ``xi3d_`` prefixes), ``unit_cube.py`` (unit-cube
  parameters and covariances), ``provenance.py`` (file identities, run
  provenance).

Fits and chains:

- ``fit_core.py`` (point evaluation, goodness of fit, Nelder-Mead minimizer
  ``minimize_point``), ``errors.py`` (Gauss-Newton local errors, propagation,
  serial emcee helper), ``fit.py`` (``Fit``: saved fits),
  ``initial_conditions.py`` (cup1d initial-condition files ↔ Cobaya points),
  ``mcmc_setup.py`` (run folders, proposal covariance and production YAML for
  ``scripts/prepare_mcmc.py``), ``posterior.py`` (reading Cobaya chains,
  native names, best points), ``plots.py`` (figures and house style).
