Spectral Acceleration
=====================

.. automethod:: openquake.vmtk.imcalculator.imcalculator.get_sa

.. figure:: ../../_static/animations/response_spectrum.webp
   :alt: Animation: Construction of the tripartite response spectrum
   :width: 100%

   Each period T is a single-degree-of-freedom oscillator (5% damping) driven by the record. Its peak displacement Sd gives one point of the spectrum, shown on a tripartite plot where the pseudo-spectral velocity PSV = ωSd and pseudo-spectral acceleration PSA = ω²Sd/g are read along the axes and diagonals.

.. admonition:: Example
   :class: note

   .. code-block:: python

      import numpy as np
      from openquake.vmtk.imcalculator import imcalculator

      acc = np.loadtxt("openquake/vmtk/tests/test_data/acceleration.txt")
      im = imcalculator(acc, dt=0.005)

      sa_1s  = im.get_sa(period=1.0)
      sa_03s = im.get_sa(period=0.3)
      print(f"Sa(1.0s) = {sa_1s:.4f} g,  Sa(0.3s) = {sa_03s:.4f} g")
