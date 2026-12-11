Amplitude Intensity Measures
============================

.. automethod:: openquake.vmtk.imcalculator.imcalculator.get_amplitude_ims

.. figure:: ../../_static/animations/amplitude_ims.webp
   :alt: Animation: PGA, PGV and PGD of the example record
   :width: 100%

   PGA, PGV and PGD are the largest absolute values of the ground acceleration, velocity and displacement histories, marked as the record unfolds.

.. admonition:: Example
   :class: note

   .. code-block:: python

      import numpy as np
      from openquake.vmtk.imcalculator import imcalculator

      acc = np.loadtxt("openquake/vmtk/tests/test_data/acceleration.txt")
      im = imcalculator(acc, dt=0.005)

      pga, pgv, pgd = im.get_amplitude_ims()
      print(f"PGA = {pga:.4f} g,  PGV = {pgv:.2f} cm/s,  PGD = {pgd:.2f} cm")
