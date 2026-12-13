Velocity and Displacement History
=================================

.. automethod:: openquake.vmtk.imcalculator.imcalculator.get_vel_disp_history

.. figure:: ../../_static/animations/vel_disp_history.webp
   :alt: Animation: Integration of the ground acceleration into velocity and displacement
   :width: 100%

   The velocity at time t is the area under the acceleration up to t, and the displacement is the area under the velocity. Before integrating, the record is high-pass filtered (0.05 Hz by default) to remove baseline drift.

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
