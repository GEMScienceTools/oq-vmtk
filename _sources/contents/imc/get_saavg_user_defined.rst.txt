User-Defined Average Spectral Acceleration
==========================================

.. automethod:: openquake.vmtk.imcalculator.imcalculator.get_saavg_user_defined

.. figure:: ../../_static/animations/saavg.webp
   :alt: Animation: Average spectral acceleration at T = 0.6 s
   :width: 100%

   AvgSA(T) is the geometric mean of Sa at 10 periods equally spaced between 0.2T and 1.5T, shown here for T = 0.6 s.

.. admonition:: Example
   :class: note

   .. code-block:: python

      import numpy as np
      from openquake.vmtk.imcalculator import imcalculator

      acc = np.loadtxt("openquake/vmtk/tests/test_data/acceleration.txt")
      im = imcalculator(acc, dt=0.005)

      periods = np.linspace(0.1, 1.0, 10)
      avg_sa = im.get_saavg_user_defined(periods_list=periods)
      print(f"User-defined AvgSa = {avg_sa:.4f} g")
