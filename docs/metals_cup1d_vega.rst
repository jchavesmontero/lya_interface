Silicon metals in cup1d (P1D) and Vega (3D correlation function)
================================================================

The Kaiser silicon model of cup1d (``metal_model_type: Kaiser``,
``cup1d.models.contaminants.metals.si_kaiser.SiKaiser``) and the metal model
of the Vega fork (``vega_fork``, ``small scale nl = forestflow``) describe the
same 3D power spectrum. ``VegaLikelihood`` passes the cup1d histories to Vega,
so a joint P1D + ξ3D fit shares one set of silicon parameters. This page lists
what is the same, what is not, and the approximations each code makes, so
that the two can be kept consistent.

Shared 3D model
---------------

For components :math:`a, b` (Lyα or a silicon line :math:`m`):

.. math::

   P_{ab}(k, \mu) = b_a b_b (1 + \beta_a \mu^2)(1 + \beta_b \mu^2)\,
   P_L(k)\, D_a D_b W_{ab}

.. list-table::
   :header-rows: 1

   * - Term
     - cup1d (P1D)
     - Vega fork (ξ)
   * - Lyα leg
     - :math:`\sqrt{D_\mathrm{NL}}`, ForestFlow Arinyo
     - ``forestflow_dnl`` (supplied by ``lya_interface``)
   * - Metal leg
     - pressure smoothing :math:`\exp(-(k/k_p)^2 / 2)`, ForestFlow
       :math:`k_p`
     - ``forestflow_metal_pressure``
   * - Lyα × metal damping :math:`W_{am}`
     - Gaussian :math:`\exp(-(k_\parallel \sigma_m)^2 / 2)` (default)
     - ``forestflow_metal_decorrelation``, same Gaussian
   * - Metal autos and metal × metal crosses
     - not damped, amplitude :math:`b_m b_n`
     - same
   * - SiII × SiII (SiII autos, crosses of SiII 1190/1193/1260)
     - optional :math:`f \exp(-(k_\parallel \sigma)^2 / 2)`
       (``f_SiIIxSiII``, ``sig_SiIIxSiII``)
     - ``forestflow_metal_sii_factor``,
       ``forestflow_metal_sii_decorrelation``
   * - Lines
     - SiIII(1207), SiII(1190), SiII(1193), SiII(1260)
     - same lines, plus CIV(eff)
   * - Metal betas
     - ``beta_SiIII``, ``beta_SiII`` (fiducial fixed at 0.5)
     - ``beta_<line>`` from cup1d
   * - HCD
     - not applied to the metal terms (added outside ``C_HCD``)
     - ``model-hcd`` only in ``[model]``, so not applied to metal pairs

In P1D the transverse integral turns this into moments (``A_j``, ``I_j`` of
``cup1d.theory.projection.project_metal_moments``) and the line offsets into
:math:`\cos(k\, \Delta v)`; in Vega the same power is Fourier transformed and
the line offsets enter through the metal distortion matrices.

Settings that make them consistent
----------------------------------

- cup1d: ``metal_model_type: Kaiser`` with the default Gaussian damping
  (``fid_cont.kaiser_damping: gaussian``, i.e.
  ``SiKaiser(damping="gaussian")``). ``damping="sigmoid"`` (the CM2026 form)
  has no Vega counterpart and breaks the correspondence.
- Vega: ``small scale nl = forestflow`` in both ``[model]`` and ``[metals]``,
  ``use_metal_autos = True`` (default; otherwise Vega drops every pair whose
  names both contain "SiII", which includes SiIII(1207)),
  ``fast_metals = False``, and the four silicon lines in ``in tracer1/2`` of
  ``[metals]``.
- ``VegaLikelihood``: ``metal_model`` set to the cup1d configuration of the
  P1D likelihood, so both read the same ``metal_`` parameters.

``examples/vega_dr2_lyaxlya_forestflow_kaiser.ini`` and
``examples/vega_dr2_lya_forestflow_kaiser_main.ini`` follow these settings.

Parameter routing and conversions
---------------------------------

``VegaLikelihood.metal_values`` evaluates the cup1d histories at Vega's
``z_eff`` for every point:

.. list-table::
   :header-rows: 1

   * - cup1d (P1D)
     - Vega
     - Conversion
   * - ``b_<line>`` (``ln abs(b)``, biases negative)
     - ``bias_<line>``
     - value at ``z_eff``, sign applied
   * - ``beta_<species>``
     - ``beta_<line>``
     - value at ``z_eff``
   * - ``sig_<species>`` (km/s)
     - ``forestflow_metal_decorrelation[<line>]`` (Mpc/h)
     - ``x kms_to_Mpch``
   * - ``f_SiIIxSiII``
     - ``forestflow_metal_sii_factor``
     - value at ``z_eff``; passed only if free in P1D
   * - ``sig_SiIIxSiII`` (km/s)
     - ``forestflow_metal_sii_decorrelation`` (Mpc/h)
     - ``x kms_to_Mpch``; passed only if free in P1D
   * - slope of ``ln abs(b_<line>)``
     - ``alpha_<line>``
     - set once from ``metal_alpha_reference``, see below

``kms_to_Mpch = (1 + z_fid) D_H(z_fid) / c``, with ``z_fid`` and ``D_H`` the
reference redshift (``ZREF``) and Hubble distance of the data file, i.e. the
fixed fiducial coordinates in which Vega measures separations.

Redshift evolution of the metal amplitudes
------------------------------------------

cup1d gives each line its own bias history, ``ln abs(b)`` interpolated in
``z`` between nodes. Vega weights each pixel pair of a metal matrix by the
amplitude evolution of its two legs,
:math:`((1 + z) / (1 + z_0))^\alpha D(z) / D(z_0)` with
:math:`z_0 = z_\mathrm{eff}` (estimator convention, ``new_metals = True``).
The matrices, and so the exponents ``alpha_<line>``, are fixed when Vega
initializes; Vega refuses to vary them.

The values at ``z_eff`` agree at every point. The evolution away from
``z_eff`` is set by ``metal_alpha_reference`` of ``VegaLikelihood``:

- unset: the ``alpha_<line>`` of the Vega INI (1 in the examples) are used,
  independently of the cup1d histories;
- a P1D fit saved with ``lya_interface.fit.Fit.save``, a mapping of public
  ``metal_`` values, or a cup1d global initial-conditions file: before Vega
  is built, each ``alpha_<line>`` is set to the slope
  :math:`\mathrm{d} \ln |b| / \mathrm{d} \ln(1 + z)` of the cup1d history at
  that point and ``z_eff`` (``metal_amplitude_exponents``; growth is applied
  separately in both codes, so the exponents describe the same quantity). The
  derived values are logged and kept in ``VegaLikelihood.metal_alpha``.

Recommended workflow: fit P1D first, save the fit, then run the joint
P1D + ξ3D fit with

.. code-block:: yaml

   likelihood:
     vega:
       metal_model: <cup1d configuration of the P1D likelihood>
       metal_alpha_reference: <P1D fit result written by Fit.save>

``Fit(config, metal_alpha_reference=...)`` overrides the configured reference
without editing the YAML. A fit result or mapping is stored as its ``metal_``
values, which ``Fit.save`` records and ``Fit.from_results`` reapplies, so a
result file can be the reference of the run that overwrites it. Only the
silicon biases ``metal_b_<line>_<i>`` are required; other ``metal_``
parameters missing from the reference keep their fiducial values, which do
not affect the exponents. ``notebooks/joint_DR1P1D_DR2BAO`` passes its
``START_FROM`` (the variation's own saved fit when it exists), so the
exponents and the starting point come from the same fit, and after minimizing
it prints the frozen exponents next to those of the new best fit
(``VegaLikelihood.metal_alpha_at``).

The exponents do not follow the sampled point, so they are self-consistent
only at a fixed point: rerun (each run takes them from the previous best fit)
until the two agree. They matter. For example, for
``joint_dr1p1d_forestmpggp_dr2bao_lya_kaiser_fixed_beta_rmin10_fixcosmo``
(2026-10-21; 300 evaluations, not converged):

.. list-table::
   :header-rows: 1

   * - ``alpha_<line>`` at ``z_eff = 2.33``
     - SiIII(1207)
     - SiII(1190)
     - SiII(1193)
     - SiII(1260)
   * - Kaiser global IC (P1D-only fit of notebook 06)
     - 0.27
     - 1.96
     - −0.94
     - 2.78
   * - best fit of that joint run
     - 0.32
     - 5.82
     - 1.10
     - −1.51

At that best fit, :math:`-2 \log L` rises from 2956.2 (IC exponents, those of
the fit) to 2989.0 with its own exponents: joint fits run with the IC
exponents are not self-consistent and must be rerun.

A power law also matches a node-interpolated history only to first order
around ``z_eff``.

Metal parameters other than the biases: no redshift evolution in Vega
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The exponents carry only the bias histories. Every other cup1d metal history
is evaluated at ``z_eff`` and applied in Vega as a constant over the redshift
range of the pixel pairs, whereas cup1d evaluates it at each P1D redshift:

.. list-table::
   :header-rows: 1

   * - cup1d history
     - Vega
     - Evolution in Vega
   * - ``beta_<species>``
     - ``beta_<line>`` in the metal correlation at ``z0 = z_eff``
     - none (fixed at 0.5 in ``kaiser_fixed_beta``, so no difference there)
   * - ``sig_<species>`` (Lyα × metal damping)
     - :math:`\exp(-(k_\parallel \sigma)^2 / 2)` on Lyα × metal, at run time
     - none
   * - ``f_SiIIxSiII``
     - factor on the SiII × SiII correlations, at run time
     - none
   * - ``sig_SiIIxSiII``
     - :math:`\exp(-(k_\parallel \sigma)^2 / 2)` on SiII × SiII, at run time
     - none

These are not in the metal matrices (which hold only the amplitude evolution
of each leg and the growth), so they need no exponents, but their evolution
is lost. A damping scale cannot be written as an amplitude exponent at all.
The evolution of ``f_SiIIxSiII`` is an amplitude, but it multiplies only the
SiII × SiII pairs; the per-line ``alpha_<line>`` also enter the Lyα × SiII
pairs, so it would need a pair-specific exponent, which Vega does not have.

Size at the fixed-cosmology ``RMIN = 10`` best fit above:
``f_SiIIxSiII = 1.037`` at ``z_eff`` with
:math:`\mathrm{d} \ln f / \mathrm{d} \ln(1 + z) = -0.09` (about 1–2% over the
pixel redshift range, on an already small term), and
``sig_SiIIxSiII = 2.7`` km/s with no evolution (negligible decorrelation).
Recheck if ``f_SiIIxSiII`` develops a strong evolution or the
``sig_<species>`` histories differ much between their nodes.

Other differences
-----------------

.. list-table::
   :header-rows: 1

   * - Item
     - cup1d
     - Vega fork
     - Impact
   * - CIV(eff)
     - not modelled
     - auto-correlation included
     - Vega-only term
   * - Redshift of the model
     - each P1D redshift bin with its own histories and ForestFlow
       coefficients
     - one ``z_eff`` for ``forestflow_dnl``, ``k_p`` and the metal parameters
     - evolution within the 3D sample only through ``alpha`` (biases);
       betas, damping scales and the SiII × SiII factor do not evolve, see
       above
   * - Lyα × metal damping options
     - Gaussian (default) or sigmoid
     - Gaussian only
     - keep Gaussian for joint fits
   * - SiII × SiII selection
     - by species (``SiII``)
     - exact SiII line names (``SiIII`` excluded)
     - same pairs
   * - ``fast_metals = True``
     - —
     - metal × metal correlations frozen at the first evaluation (only the
       SiII × SiII factor and decorrelation are recomputed); the metal
       pressure would not follow ``k_p``
     - keep ``fast_metals = False``
   * - Units of damping scales
     - km/s
     - Mpc/h
     - converted at the fiducial ``z_fid``, not at ``z_eff``

Approximations of each code
---------------------------

cup1d (P1D):

- The moments are projected on the ForestFlow quadrature; with ``n_k_emu``
  set (64 in ``cm2026_base_forestmpggp``) they are evaluated on a log-spaced
  grid and interpolated with a cubic spline in ``(ln k, ln abs(Q))``, as the
  Lyα P1D.
- The metal leg carries only pressure smoothing: no :math:`D_\mathrm{NL}` (no
  nonlinear growth or line-of-sight suppression of the metals), and no
  thermal broadening (Si lines are :math:`\sqrt{28}` times narrower than H).
- Pairs with offsets above ``dv_max_kms = 26000`` km/s are dropped (no silicon
  pair is).
- The metal terms are additive: rebinned and multiplied by the resolution
  kernel with the rest of the P1D, but not by the HCD contamination.

Vega fork (ξ3D):

- The linear template is the fixed native one; ForestFlow supplies only the
  bias-free nonlinear factor and ``k_p`` at ``z_eff`` (see
  :doc:`architecture`). The template ``h`` converts units; it is never the
  sampled H0.
- The undistorted metal correlation is evaluated at ``z0 = z_eff``; the metal
  matrices (estimator convention) carry the redshift evolution with the
  frozen ``alpha_<line>`` and the effective ``r_par`` of each true bin.
- The line offsets enter through the metal distortion matrices built from the
  stacked deltas at initialization, not as an exact
  :math:`\cos(k\, \Delta v)`.
- With ``fast_metals = True`` (not used here): frozen metal × metal shapes,
  shared Lyα × metal correlations for equal betas, fiducial growth rate in
  the metal terms (see the ``Metals`` docstring of the fork).
