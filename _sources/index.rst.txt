.. mbt documentation master file, created by
   sphinx-quickstart on Thu Jan 24 16:06:36 2019.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

.. image:: ../imgs/oq_vmtk_logo.png
   :alt: OQ-VMTK logo
   :width: 300px
   :align: center

Welcome to the OpenQuake Vulnerability Modeller's Toolkit documentation!
###########################################################################

.. note::

   **The OQ-VMTK paper is now published in** *Earthquake Spectra*. If you use
   OQ-VMTK, please cite:

   Nafeh, A.M.B., Aljawhari, K., Ettorre, A., Silva, V., and Crowley, H. (2026).
   The OpenQuake Vulnerability Modeller's Toolkit: An Open-Source Toolkit for
   Earthquake Vulnerability Modelling Applications. *Earthquake Spectra*, 43,
   e70154. https://doi.org/10.1002/esp4.70154

   See :doc:`contents/citation` for the BibTeX entry.

The OpenQuake Vulnerability Modeller's Toolkit (``oq-vmtk``) is an open source
library that provides an OpenSeesPy-based environment for modelling idealised
building class models such as single (SDOF) and multi-degree-of-freedom
(MDOF) systems and to carry out analysis via linear, nonlinear static, and nonlinear
dynamic approaches for regional vulnerability and risk assessment applications.
The vulnerability toolkit is developed by the Risk Team at the Global Earthquake
Model (GEM) Foundation. Contributions from external users are very welcome!

The ``oq-vmtk`` code is hosted on GitHub at the following link:
https://github.com/GEMScienceTools/oq-vmtk.

Currently, the ``oq-vmtk`` includes the following sub-modules:

- **Intensity Measure Calculator (imcalculator)**: Contains code used for
  processing spectra and intensity measure types from ground-motion records.
- **Intensity Measure Selection (imselection)**: Contains code for evaluating and
  comparing intensity measures using information-theoretic sufficiency metrics.
- **Model Calibration (calibration)**: Contains code used for calibrating MDOF models
  based on SDOF low-level parameters.
- **Model Building and Analysis (modeller)**: Contains code used to compile SDOF and
  MDOF models in OpenSeesPy and run distinct analyses such as linear (i.e., modal
  analysis), nonlinear static (e.g., static pushovers), and nonlinear time-history
  analyses.
- **Postprocessing (postprocessor)**: Contains code for postprocessing cloud and
  multiple stripe analyses to derive fragility and vulnerability models.
- **Storey Loss Function Generator (slfgenerator)**: Contains code for generating
  storey loss functions for a more refined loss assessment of building components.
- **Visualisation (plotter)**: Contains code for visualizing and graphically
  interpreting ``oq-vmtk`` outputs.

.. toctree::
   :maxdepth: 2
   :numbered:
   :caption: Contents:

   contents/installation
   contents/changelog
   contents/imc
   contents/ims
   contents/cal
   contents/mod
   contents/pos
   contents/slf
   contents/plo
   contents/demos
   contents/examples
   contents/citation

Indices and tables
==================

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
