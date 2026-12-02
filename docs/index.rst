lya_interface documentation
===========================

lya_interface evaluates the full cup1d one-dimensional Lyman-alpha forest
power-spectrum (P1D) likelihood in Cobaya: CAMB, an immutable cosmology
snapshot, the native cup1d IGM histories and emulator inputs, the cup1d
emulator (the ForestFlow Gaussian process ``forest_mpg_gp``, whose Arinyo
coefficients are projected to P1D, or the LaCE Gaussian process ``lace_mpg``,
which emulates P1D directly), and the native cup1d contaminants, resolution,
rebinning and correlated covariance. An optional Vega adapter fits the
three-dimensional correlation function with the same ForestFlow coefficients,
and Cobaya's DESI DR2 Lyman-alpha BAO likelihood can be added as a check.

Every physical step is a cup1d function shared with the native cup1d route;
:doc:`likelihood_evaluation` describes what is called for one point and the
YAML key behind every choice.

.. toctree::
   :maxdepth: 2
   :caption: User guide

   installation
   workflow
   likelihood_evaluation
   architecture
   parameter_mapping
   scientific_conventions
   metals_cup1d_vega
   validation
   api

Indices and tables
------------------

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
