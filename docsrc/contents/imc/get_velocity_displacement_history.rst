Velocity and Displacement History
=================================

.. automethod:: openquake.vmtk.imcalculator.imcalculator.get_vel_disp_history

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

      vel, disp = im.get_vel_disp_history()
      pgv = max(abs(vel))
      pgd = max(abs(disp))
      print(f"PGV = {pgv:.2f} cm/s,  PGD = {pgd:.2f} cm")
