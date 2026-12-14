User-Defined Average Spectral Acceleration
==========================================

.. automethod:: openquake.vmtk.imcalculator.imcalculator.get_saavg_user_defined

.. figure:: ../../_static/animations/saavg_user_defined.webp
   :alt: Animation: Average spectral acceleration over a list of periods
   :width: 100%

   Sa is computed at each period in the list, and AvgSA is the geometric mean of these values. Unlike get_saavg, the periods are not tied to a conditioning period and need not be equally spaced.

.. admonition:: Example
   :class: note

   .. code-block:: python

      import numpy as np
      from openquake.vmtk.imcalculator import imcalculator

      acc = np.loadtxt("openquake/vmtk/tests/test_data/acceleration.txt")
      im = imcalculator(acc, dt=0.005)

      periods = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]
      avg_sa = im.get_saavg_user_defined(periods_list=periods)
      print(f"User-defined AvgSa = {avg_sa:.4f} g")
