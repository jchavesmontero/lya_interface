API reference
=============

The modules are grouped by role; :doc:`likelihood_evaluation` explains how
the Cobaya components and the cup1d bridge fit together, and
:doc:`architecture` lists what each module does.

Package
-------

.. autosummary::
   :toctree: generated

   lya_interface

Cobaya components
-----------------

.. autosummary::
   :toctree: generated

   lya_interface.theory
   lya_interface.theory.lya_cosmology
   lya_interface.theory.p1d_emulator
   lya_interface.likelihoods
   lya_interface.likelihoods.cup1d
   lya_interface.likelihoods.vega

Bridge to cup1d
---------------

.. autosummary::
   :toctree: generated

   lya_interface.cup1d_bridge
   lya_interface.cosmology
   lya_interface.igm

Configuration and parameters
----------------------------

.. autosummary::
   :toctree: generated

   lya_interface.from_cup1d
   lya_interface.configuration
   lya_interface.parameters
   lya_interface.names
   lya_interface.unit_cube
   lya_interface.provenance

Fits and chains
---------------

.. autosummary::
   :toctree: generated

   lya_interface.fit_core
   lya_interface.errors
   lya_interface.fit
   lya_interface.initial_conditions
   lya_interface.mcmc_setup
   lya_interface.posterior
   lya_interface.plots
