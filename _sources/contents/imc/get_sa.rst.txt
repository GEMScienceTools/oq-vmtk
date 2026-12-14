Spectral Acceleration
=====================

.. automethod:: openquake.vmtk.imcalculator.imcalculator.get_sa

.. figure:: ../../_static/animations/sa.webp
   :alt: Animation: Spectral acceleration at T = 0.3 s and T = 1 s
   :width: 100%

   The record drives an oscillator with the requested period (5% damping), here T = 0.3 s and then T = 1 s. Sa(T) is its peak displacement times ω²/g, computed at exactly the requested period. The full spectrum is shown only for reference.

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
