"""Cobaya theory of the P1D emulators of cup1d: ForestFlow (Arinyo + projection) or LaCE (direct P1D)."""
from types import MappingProxyType
import numpy as np
from cobaya.theory import Theory
from lya_interface.cup1d_bridge import (ModelDomainError, PredictionContext, PredictionRequest,
                                        make_igm, native_configuration, project_request,
                                        registry_for)
from lya_interface.parameters import route


DIAGNOSTIC_QUANTITIES = ("bias", "bias_eta", "beta", "mean_flux", "tau_eff",
                         "T0_K", "gamma", "sigT_kms", "kF_kms", "Delta2_p", "n_p")


def diagnostic_column_name(quantity, redshift):
    """Return a collision-free scalar derived-column name for a redshift.

    The exact IEEE-754 hexadecimal representation, rather than a rounded
    decimal, makes distinct requested redshifts distinct output columns.
    """
    token = float(redshift).hex().replace("-", "m").replace(".", "p")
    return f"{quantity}_z_{token}"


class P1DEmulatorTheory(Theory):
    """Provide deterministic raw-P1D products to Cobaya graphs.

    The emulator is that of the native configuration (``emulator_label`` of
    ``native_config``): the ForestFlow Gaussian process (``forest_mpg_gp``:
    emulated Arinyo coefficients projected to P1D with the ``projection``
    quadrature) or the LaCE Gaussian process (``lace_mpg``: P1D emulated
    directly). An ``emulator_label`` in the Cobaya YAML must agree with it.
    A generated YAML stores ``native_fingerprint``, the hash of the resolved
    native configuration; initialization fails if it changed (regenerate the
    YAML with ``scripts/config_from_cup1d.py``). The emulator, its inputs
    (:func:`cup1d.theory.emulator_inputs.emulator_inputs` with the Cobaya
    cosmology snapshot), the Arinyo coefficients
    (:meth:`cup1d.emulator.factory.Emulator.arinyo`) and the training hull
    are those of native cup1d. With LaCE
    there are no Arinyo coefficients: the coefficient and Arinyo products are
    ``None`` and the bias diagnostics NaN.
    """
    stop_at_error: bool = True
    native_config: str | None = None
    # hash of the resolved native configuration at generation
    # (lya_interface.from_cup1d); checked at initialize, None skips the check
    native_fingerprint: str | None = None
    parameter_definitions: dict = {}
    # None: the emulator_label of native_config (a value must agree with it)
    emulator_label: str | None = None
    # ForestFlow P3D-to-P1D quadrature (cup1d.theory.projection.make_integrator):
    # the ``projection`` block of the native YAML, written by the generator
    projection: dict = {}
    # training hull (cup1d.emulator.hull.TrainingDomain, as native cup1d's
    # Theory): None takes use_hull, hull_reject and hull_margin of the native
    # configuration at run time; a value overrides it (tests, diagnostics)
    use_hull: bool | None = None
    hull_reject: bool | None = None
    hull_margin: float | None = None
    # admitted range of the cosmological parameters
    # (cup1d.theory.theory.cosmology_domain, written by the generator)
    cosmology_domain: dict = {}
    derived_redshifts: list = []

    def initialize(self):
        """Load IGM models, the cup1d emulator and the native P1D integrator.

        Raises
        ------
        ValueError
            If configuration, domain definitions, or emulator inputs are
            incompatible, or ``emulator_label`` differs from the native one.
        lya_interface.cup1d_bridge.NativeConfigurationChanged
            If the native configuration changed after this YAML was
            generated (``native_fingerprint``): regenerate it.
        """
        from cup1d.emulator.factory import set_emulator
        if not self.native_config or not self.parameter_definitions:
            raise ValueError("native_config and explicit parameter_definitions are required")
        native_args, igm_names, nuisance = native_configuration(
            self.native_config, native_fingerprint=self.native_fingerprint)
        if self.emulator_label is not None and self.emulator_label != native_args.emulator_label:
            raise ValueError(
                f"emulator_label {self.emulator_label!r} of the Cobaya YAML differs from "
                f"{native_args.emulator_label!r} of the native configuration {self.native_config}"
            )
        self.emulator_label = native_args.emulator_label
        self.native_args = native_args
        # training hull: the native settings unless overridden in this YAML
        for name in ("use_hull", "hull_reject", "hull_margin"):
            if getattr(self, name) is None:
                setattr(self, name, getattr(native_args, name))
        self.use_hull, self.hull_reject = bool(self.use_hull), bool(self.hull_reject)
        self.hull_margin = float(self.hull_margin)
        self.training_domain = None
        self.igm = make_igm(native_args, igm_names)
        self.registry = registry_for(native_args, self.parameter_definitions, igm_names, nuisance)
        # The Kaiser metal model of the P1D likelihood needs k_perp moments
        # from the same projection; compute them only when it is selected.
        self.metal_moments = native_args.fid_cont.get("metal_model_type") == "Kaiser"
        # native cup1d's n_k_emu: project on this many log-spaced k per
        # redshift and interpolate to the rebinning grid (None: every k).
        self.n_k = getattr(native_args, "n_k_emu", None)
        self.mapping = self.registry.mapping("IGM")
        if not {"H0", "ombh2", "omch2", "mnu", "nnu", "omk", "nrun"} <= set(self.cosmology_domain):
            raise ValueError("declare the admitted background, radiation, neutrino and running domain explicitly")
        for name, bounds in self.cosmology_domain.items():
            if len(bounds) != 2 or not np.all(np.isfinite(bounds)) or bounds[0] > bounds[1]:
                raise ValueError(f"invalid supported domain for {name}")
        self.params = {k: None for k in self.mapping}
        # the emulator of native cup1d, with the projection of this YAML
        self.set_emulator(set_emulator(self.emulator_label, projection=self.projection))
        if self.metal_moments and not self.emulator.forestflow:
            raise ValueError("the Kaiser metal model needs a ForestFlow emulator")
        from cup1d.theory.projection import make_integrator
        # ``rule: k_mu`` selects the split Gauss-Legendre ln k rule (cup1d's
        # native default); otherwise the ln k_perp rule.
        self.integrator = make_integrator(self.projection)
        self.derived_redshifts = tuple(float(z) for z in self.derived_redshifts)
        if len(set(self.derived_redshifts)) != len(self.derived_redshifts):
            raise ValueError("derived_redshifts must be unique")
        self.calls = 0
        self.request = None

    def set_emulator(self, emulator):
        """Use a cup1d emulator (or a model wrapped by ``as_emulator``).

        Sets the emulator inputs, pivot, maximum ``k_parallel`` and redshift
        coverage (``Emulator.zmin``/``zmax``, the domain native cup1d checks
        at setup).

        Parameters
        ----------
        emulator : cup1d.emulator.factory.Emulator or object
            Emulator; another object is wrapped by
            :func:`cup1d.emulator.factory.as_emulator`.
        """
        from cup1d.emulator.factory import as_emulator
        self.emulator = as_emulator(emulator)
        self.input_labels = list(self.emulator.emu_params)
        required = {"Delta2_p", "n_p", "mF", "gamma", "sigT_Mpc", "kF_Mpc"}
        if not required <= set(self.input_labels) or set(self.input_labels) - required - {"alpha_p"}:
            raise ValueError("unsupported emulator input labels")
        self.kp_iMpc = float(self.emulator.kp_Mpc)
        # ForestFlow: P1D fitting cut of the bundle; LaCE: its k range
        # (checked once at setup, cup1d.emulator.factory.check_emulator_k_range)
        self.kmax_iMpc = self.emulator.kmax_iMpc
        self.zmin = self.emulator.zmin
        self.zmax = self.emulator.zmax

    def get_can_support_params(self):
        """Declare public IGM coefficient names.

        Returns
        -------
        list of str
            Registry-mapped IGM parameters accepted by this component.
        """
        return list(self.mapping)

    def get_can_provide(self):
        """Declare raw P1D and Arinyo provider products.

        Returns
        -------
        list of str
            ``forestflow_p1d`` and ``forestflow_arinyo``.
        """
        return ["forestflow_p1d", "forestflow_arinyo", "forestflow_coefficients",
                "forestflow_diagnostics"]

    def get_can_provide_params(self):
        """Declare stable scalar diagnostics requested in configuration."""
        return [diagnostic_column_name(quantity, z) for z in self.derived_redshifts
                for quantity in DIAGNOSTIC_QUANTITIES]

    def derived_output_mapping(self):
        """Return column-to-quantity/redshift/unit provenance for saved output."""
        units = {"bias": "dimensionless", "bias_eta": "dimensionless",
                 "beta": "dimensionless", "mean_flux": "dimensionless",
                 "tau_eff": "dimensionless", "T0_K": "K", "gamma": "dimensionless",
                 "sigT_kms": "km/s", "kF_kms": "s/km", "Delta2_p": "dimensionless",
                 "n_p": "dimensionless"}
        return {diagnostic_column_name(quantity, z): {"quantity": quantity,
                "redshift": z, "units": units[quantity]}
                for z in self.derived_redshifts for quantity in DIAGNOSTIC_QUANTITIES}

    def get_requirements(self):
        """Request cosmology values used for explicit domain admission.

        Returns
        -------
        dict
            Required background, radiation, neutrino, and running parameters.
        """
        return {k: None for k in self.cosmology_domain}

    def must_provide(self, **requirements):
        """Install one immutable prediction request and the training hull.

        Parameters
        ----------
        **requirements
            Cobaya requests containing serialized ``forestflow_p1d`` grids.

        Returns
        -------
        dict
            Required immutable Lya cosmology redshifts.

        Raises
        ------
        ValueError
            If requests conflict or request no redshift.
        """
        super().must_provide(**requirements)
        coefficient_request = requirements.get("forestflow_coefficients", {})
        coefficient_redshifts = tuple(float(z) for z in coefficient_request.get("redshifts", ()))
        if "forestflow_p1d" in requirements:
            request = PredictionRequest.from_dict(requirements["forestflow_p1d"])
            if self.request and request.identity != self.request.identity:
                raise ValueError("multiple conflicting prediction requests; combine data groups in one likelihood")
            self.request = request
        p1d_redshifts = () if self.request is None else self.request.redshifts
        self.redshifts = tuple(sorted(set(p1d_redshifts) | set(coefficient_redshifts)
                                     | set(self.derived_redshifts)))
        if not self.redshifts:
            raise ValueError("the P1D emulator theory requires coefficient or P1D redshifts")
        # setup checks of native cup1d: redshift coverage and k range of the
        # emulator (configuration errors, not rejected points)
        self.emulator.check_redshifts(self.redshifts)
        if self.request is not None:
            self._check_k_range()
        if self.use_hull:
            from cup1d.emulator.hull import TrainingDomain
            # the training domain of native cup1d (Theory.set_fid_cosmo)
            self.training_domain = TrainingDomain.for_emulator(
                self.emulator, self.redshifts, margin=self.hull_margin, reject=self.hull_reject)
        return {"lya_cosmology": {"redshifts": list(self.redshifts)}}

    def _check_k_range(self):
        """Native cup1d's setup check of the evaluated k against the emulator range.

        The requested (fine) grids, converted with the fiducial ``M(z)`` of
        ``fid_cosmo_label`` (:func:`cup1d.emulator.factory.check_emulator_k_range`).
        """
        from cup1d.emulator.factory import check_emulator_k_range
        args = getattr(self, "native_args", None)
        if args is None:  # hand-built test components
            return
        from lace.cosmo.cosmology import Cosmology
        cosmo = Cosmology(cosmo_label=args.fid_cosmo_label)
        # the evaluated grids and the largest data bin of each redshift
        rows = []
        for group in self.request.groups:
            coverage = group.k_coverage_ikms or [np.max(k) for k in group.k_ikms]
            rows.extend((group.identifier, float(z), np.asarray(k), np.atleast_1d(c))
                        for z, k, c in zip(group.redshifts, group.k_ikms, coverage))
        check_emulator_k_range(self.emulator, rows, cosmo.get_dkms_dMpc)

    @property
    def hull_checks(self):
        """Points checked against the training hull (as native ``Theory.hull_checks``)."""
        return 0 if self.training_domain is None else self.training_domain.checks

    @property
    def hull_rejections(self):
        """Checked points outside the training hull (rejected or kept)."""
        return 0 if self.training_domain is None else self.training_domain.outside

    def initialize_with_provider(self, provider):
        """Store the Cobaya provider supplying immutable cosmology snapshots.

        Parameters
        ----------
        provider : cobaya.theory.Provider
            Provider from which ``lya_cosmology`` is retrieved per point.
        """
        self.provider = provider

    def calculate(self, state, want_derived=True, **params_values):
        """Evaluate the emulator inputs, Arinyo coefficients (ForestFlow) and raw P1D.

        Parameters
        ----------
        state : dict
            Cobaya state updated with immutable ``forestflow_p1d`` and
            ``forestflow_arinyo`` products.
        want_derived : bool, default=True
            Accepted Cobaya flag; this component exports no derived values.
        **params_values
            Physical cosmology and public IGM coefficient values.

        Notes
        -----
        The point is checked as in native cup1d, with cup1d's functions:
        cosmology domain (:func:`cup1d.theory.theory.cosmology_domain`),
        physical emulator inputs
        (:func:`cup1d.theory.emulator_inputs.admissible_inputs`), training
        hull (:class:`cup1d.emulator.hull.TrainingDomain`, which counts and,
        with ``hull_reject: false``, keeps outside points) and a finite,
        positive emulator P1D (:func:`cup1d.theory.projection.admissible_p1d`).
        A rejected point produces a valid immutable rejection product (no
        second CAMB calculation); configuration errors raise.
        """
        from cup1d.theory.emulator_inputs import admissible_inputs
        from cup1d.theory.projection import InvalidPrediction
        snapshot = self.provider.get_result("lya_cosmology")
        try:
            for name, bounds in self.cosmology_domain.items():
                value = params_values[name]
                if not bounds[0] <= value <= bounds[1]:
                    raise ModelDomainError(f"{name} outside explicitly admitted cosmology domain")
            # union of the P1D, coefficient and diagnostic redshifts (their
            # coverage is checked at setup, must_provide)
            zs = self.redshifts
            native = route({k: v for k, v in params_values.items() if k not in self.cosmology_domain}, self.mapping)
            from cup1d.theory.emulator_inputs import emulator_inputs
            z_array = np.array(zs)
            M = snapshot.get_dkms_diMpc(z_array)
            # the same mapping as native cup1d (Theory.get_emulator_calls)
            columns = emulator_inputs(self.input_labels, z_array,
                                      [snapshot.get_linP_Mpc_params(z, self.kp_iMpc) for z in zs],
                                      M, self.igm, like_params=native)
            if not admissible_inputs(columns, self.input_labels):
                raise ModelDomainError("nonphysical IGM/emulator input")
            inputs = [{k: float(columns[k][i]) for k in self.input_labels} for i in range(len(zs))]
            flux = columns["mF"]
            gamma = columns["gamma"]
            thermal = columns["sigT_Mpc"] * M     # km/s
            pressure = columns["kF_Mpc"] / M      # s/km
            if self.training_domain is not None and not self.training_domain.admit(columns):
                raise ModelDomainError("outside native training pairwise hull")
            arinyo = None
            if self.emulator.forestflow:
                ari = self.emulator.arinyo({k: columns[k] for k in self.input_labels})
                arinyo = {z: MappingProxyType({k: float(v[i]) for k, v in ari.items()})
                          for i, z in enumerate(zs)}
            self.calls += 1
            diagnostics = {}
            get_t0 = getattr(self.igm.models["T_model"], "get_T0", None)
            t0 = (get_t0(z_array, like_params=native) if get_t0 else np.full(len(zs), np.nan))
            for index, z in enumerate(zs):
                coeff = arinyo[z] if arinyo is not None else None
                bias = coeff["bias"] if coeff is not None else np.nan
                bias_eta = coeff["bias_eta"] if coeff is not None else np.nan
                beta = np.nan if (coeff is None or bias == 0) else snapshot.get_growth_rate(z) * bias_eta / bias
                diagnostics[z] = MappingProxyType(dict(
                    z=float(z), mean_flux=float(flux[index]),
                    tau_eff=float(-np.log(flux[index])), gamma=float(gamma[index]),
                    sigT_kms=float(thermal[index]), kF_kms=float(pressure[index]),
                    T0_K=float(t0[index]), Delta2_p=float(inputs[index]["Delta2_p"]),
                    n_p=float(inputs[index]["n_p"]), dkms_diMpc=float(M[index]),
                    bias=float(bias), bias_eta=float(bias_eta),
                    beta=float(beta), arinyo=coeff,
                ))
            state["forestflow_coefficients"] = MappingProxyType(arinyo) if arinyo is not None else None
            state["forestflow_diagnostics"] = MappingProxyType(diagnostics)
            moments = None
            if self.request is None:
                powers = None
            elif not self.emulator.forestflow:
                from cup1d.theory.projection import emulate_request
                try:
                    powers = emulate_request(self.request, snapshot, self.emulator,
                                             dict(zip(zs, inputs)), n_k=self.n_k)
                except InvalidPrediction as error:
                    raise ModelDomainError(str(error)) from error
            else:
                from forestflow.model.arinyo import ArinyoModel
                from forestflow.model.linear import LinearTheoryGrid
                model = ArinyoModel(fiducial_cosmology=snapshot)
                linear = LinearTheoryGrid(z=z_array, cosmology=snapshot)
                # One pass for the Lya P1D and, with the Kaiser metal model,
                # its metal moments; optionally on a coarse k grid.
                projected = project_request(
                    self.request, snapshot, model, linear, arinyo, self.integrator,
                    np.inf,  # k range checked at setup, as native cup1d
                    moments=self.metal_moments, n_k=self.n_k,
                )
                powers, moments = projected if self.metal_moments else (projected, None)
            if powers is not None:
                context = PredictionContext(self.request.identity, zs, tuple(flux), tuple(M))
                state["forestflow_p1d"] = MappingProxyType(dict(valid=True, powers=powers, context=context,
                    inputs=tuple(MappingProxyType(r) for r in inputs), cosmology_id=snapshot.identity,
                    metal_moments=moments))
            else:
                state["forestflow_p1d"] = MappingProxyType(dict(valid=True, powers=None, context=None,
                    inputs=tuple(MappingProxyType(r) for r in inputs), cosmology_id=snapshot.identity))
            state["forestflow_arinyo"] = MappingProxyType(arinyo) if arinyo is not None else None
        except ModelDomainError as error:
            state["forestflow_p1d"] = MappingProxyType(dict(valid=False, reason=str(error)))
            state["forestflow_arinyo"] = None
            state["forestflow_coefficients"] = None
            state["forestflow_diagnostics"] = None
        state["derived"] = ({column: diagnostics[z][quantity]
                             for z in self.derived_redshifts
                             for quantity in DIAGNOSTIC_QUANTITIES
                             for column in [diagnostic_column_name(quantity, z)]}
                            if want_derived and state["forestflow_diagnostics"] is not None else {})
