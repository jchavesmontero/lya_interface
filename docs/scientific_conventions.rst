Scientific and numerical conventions
====================================

Linear power is explicitly **linear baryon+CDM** (``delta_nonu``, LaCE
``bc``), in :math:`\mathrm{Mpc}^3`. No total-matter substitution or implicit
Mpc/h conversion is permitted. The growth rate is that of baryons+CDM, CAMB
``fsigma8/sigma8`` times ``sigma8_tot/sigma8_cb``
(``LyaCosmology._growth_rate_cb``), matching LaCE. The bridge can represent
massive neutrinos, but the admitted domain (``cosmology_domain``, written by
the generator) fixes densities, neutrino mass, radiation, curvature and
running at the native fiducial cosmology (``fid_cosmo_label``) and admits H0
only within ``cobaya_H0_domain``; arbitrary extended cosmologies are not
supported merely because CAMB runs them. Radiation content, hierarchy,
primordial pivots and other settings are explicit in YAML/provenance.

With :math:`M = H(z)/(1+z)` in km/s/Mpc:

.. code-block:: text

   k_iMpc = M*k_ikms         P1D_kms = M*P1D_Mpc
   Plin_kms = M³*Plin_Mpc3   Cov_kms[i,j] = M[i]*M[j]*Cov_Mpc[i,j]
   sigT_Mpc = sigT_kms/M     kF_Mpc = kF_kms*M
   mF = exp(-tau_eff)

Read bundle labels/pivot/domain, never rely on incidental array ordering.
``alpha_p`` is optional; it is absent from the corrected six-input MPG bundle.
Arinyo uses :math:`(b + b_\eta f \mu^2)^2` (``bias``, ``bias_eta``); do not
rename bias_eta to beta. A diagnostic beta would be ``bias_eta*f/bias``.

Projection (ForestFlow only) uses the quadrature built by
``cup1d.theory.projection.make_integrator`` from the ``projection`` block of
the native cup1d YAML (copied into the Cobaya YAML by the generator, the same
quadrature as native cup1d). The default, ``rule: k_mu``, is ForestFlow's
``P1DIntegratorKMu``:

.. math::

   P_\mathrm{1D}(k_\parallel) = \frac{1}{2\pi} \int k^2\,
   P_\mathrm{3D}(k, \mu = k_\parallel / k)\, \mathrm{d}\ln k

with a split Gauss–Legendre rule, **32 nodes below** ``k_split_iMpc = 0.4``
**/Mpc and 32 above**, over transverse wavenumbers 1e-4–100 /Mpc.
``rule: k_perp`` selects ``P1DIntegrator``
(:math:`k_\perp^2 P_\mathrm{3D}\, \mathrm{d}\ln k_\perp / (2\pi)`,
``n_k_perp`` nodes, Simpson or Gauss–Legendre). The emulator is evaluated on
``n_k_emu`` log-spaced k per row and interpolated to the fine rebinning grid.
The current velocity conversion is included in the required maximum
hypotenuse. Both interpolation bounds and both local fitting intervals are
validated. CAMB's configured 200 /Mpc range is checked, not assumed
sufficient. Insufficient numerical coverage, malformed grids, missing assets
and incompatible metadata remain errors, not silently rejected sampled
points.

Scientific-domain checks use the training points of the emulator's
simulation suite (``cup1d.emulator.utils_sims.get_training_hc``: for MPG the
LaCE summaries ``mpg_emu_cosmo.npy`` and ``IGM_histories.npy``), cup1d's
pairwise hull (``cup1d.emulator.hull.Hull``) expanded by
``1 + hull_margin`` about the training mean (``hull_margin: 0.05`` in the
cup1d defaults; applied with the native ``use_hull`` and ``hull_reject``
through cup1d's ``TrainingDomain``), physical IGM restrictions, the emulator
redshift coverage (``Emulator.zmin``/``zmax``) and k coverage
(``kmax_1d_iMpc`` for ForestFlow, ``kmax_Mpc`` for LaCE), and explicit
background/radiation/neutrino support (``cosmology_domain``, H0 from
``cobaya_H0_domain``). The hull is that of the full training suite: an
emulator trained on a held-out or reduced set of simulations is still checked
against the full-suite hull. Changing ``hull_margin`` changes the
extrapolation policy and needs separate justification. The redshift bounds
come from the emulator (``Emulator.zmin``: the bundle's value or 2.0, the
lowest training snapshot; ``Emulator.zmax``: 4.6 for ``forest_mpg_gp``, 5.5
for ``lace_mpg``). Supported domain exclusions return minus infinity without
clipping into the domain.

The immutable snapshot copies power at 4096 log-k nodes, interpolating log
power in log k. Requested redshifts are selected by value. There is no k
extrapolation or interpolation to unrequested redshifts. Background/growth
arrays are copied too. Only the BaseCosmology subset needed here is
implemented; distances and arbitrary total-matter products are not provided.

Star defaults are z=3 and k=0.009 s/km, distinct from the emulator pivot
kp=0.7 /Mpc. LaCE's 100 logarithmic fitting nodes **include endpoints** of
k/kpivot=0.5–2. For :math:`\log P = a_0 + a_1 x + a_2 x^2`, the amplitude is
:math:`k_p^3 e^{a_0} / (2\pi^2)`, the slope :math:`a_1`, and the curvature
:math:`\mathbf{2 a_2}`. This is not primordial running. The compressed
reference's open-endpoint fit is a different convention; it is not silently
substituted.

The emulators are Gaussian processes (ForestFlow ``forest_mpg_gp``, LaCE
``lace_mpg``), built by ``cup1d.emulator.factory.set_emulator`` exactly as
native cup1d: predictions are deterministic and independent of batching,
ordering and repeated redshifts. ForestFlow's Arinyo coefficients come from
``Emulator.arinyo`` and are then projected (mean coefficients, not mean
projected powers). The emulator-error covariance is the calibrated
leave-one-out asset.

The shared scalar observation order is:

.. code-block:: text

   Ptotal = (CHCD * Cmul_metals * IC_corr * Plya + Cadd_metals) * Cres

Apply this on fine grids, then native measurement rebinning. Ragged grids and
original ordering are retained; padded cells never enter the external API.
Rebin factor one is identity. Full covariance, including cross-redshift
elements, is retained; per-z diagnostic :math:`\chi^2` need not sum to the
joint :math:`\chi^2`.

Covariance is frozen and data-scaled at initialization, including optional
native emulator error and **explicit frozen fiducial M(z)**. No unused
emulator or CAMB run is needed. Validate symmetry and positive definiteness;
never add arbitrary jitter or repair determinants with absolute values. The
result separates raw chi2_data, included logdet_cov, ndata, validity and
``loglike=-0.5*(chi2_data+logdet_cov)``. The constant ``ndata*log(2*pi)`` is
omitted. Fixed logdet can be omitted for inference; future
parameter-dependent covariance must include it and declare dependencies. The
full selected data vector is used, not diagnostic redshift masks.

Minimization (``lya_interface.fit_core.minimize_point``) uses cup1d's
derivative-free Nelder–Mead restarts
(``cup1d.inference.minimize.nelder_mead_restarts``) in the unit cube of the
Cobaya prior bounds and minimizes minus the log posterior (all configured
likelihoods plus Cobaya priors), as native cup1d. Both emulators are
deterministic Gaussian processes, so the objective has no sampling noise.
Local errors use the Gauss–Newton curvature :math:`J^T C^{-1} J`
(``lya_interface.errors.estimate_local_errors``).
