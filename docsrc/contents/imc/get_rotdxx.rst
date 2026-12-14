Orientation-Independent Spectral Acceleration (RotDxx)
======================================================

.. automethod:: openquake.vmtk.imcalculator.imcalculator.get_rotdxx

.. figure:: ../../_static/animations/rotdxx.webp
   :alt: Animation: RotD50 and RotD100
   :width: 100%

   The response of an oscillator (T = 1 s) to the two horizontal components of NGA-West2 RSN1100 is rotated through 180 angles. RotD50 and RotD100 are the median and the maximum of the peak response over the angles. The RotDxx of the other IMs is shown in :doc:`get_rotdxx_ims`.

.. admonition:: Theoretical Background

   RotDxx is an orientation-independent intensity measure that summarises the
   spectral acceleration from two orthogonal horizontal ground-motion components
   by taking the *xx*-th percentile across all non-redundant rotation angles
   (Boore, 2010). It removes the arbitrary choice of sensor orientation and is
   therefore preferred for ground-motion selection and record scaling.

   **Rotated acceleration**

   For a rotation angle :math:`\theta \in [0°, 179°]`, the single-component
   acceleration is:

   .. math::

      a_\theta(t) = a_1(t)\cos\theta + a_2(t)\sin\theta

   where :math:`a_1` and :math:`a_2` are the two orthogonal horizontal
   components.

   **Linear superposition of SDOF responses**

   Because the SDOF oscillator is linear, the displacement response to the
   rotated excitation is:

   .. math::

      u(t,\theta) = \cos\theta\; u_1(t) + \sin\theta\; u_2(t)

   where :math:`u_1(t)` and :math:`u_2(t)` are the displacement histories for
   :math:`a_1` and :math:`a_2` respectively (computed as in
   :doc:`get_spectrum`). This means the oscillator is solved only twice per
   period (once per component), regardless of the number of rotation angles.
   The peak of :math:`u(t,\theta)` at every angle is read from the convex
   hull of the path :math:`(u_1(t), u_2(t))`: a linear function of the path
   reaches its maximum at a vertex of the hull, so this gives exactly the
   maximum over all time samples while searching only the hull vertices.

   **Spectral acceleration at angle** :math:`\theta`

   The pseudo-spectral acceleration at period :math:`T` for rotation angle
   :math:`\theta` is:

   .. math::

      PSA(T,\theta) = \omega^2\,\max_t\bigl|u(t,\theta)\bigr|\Big/g

   where :math:`\omega = 2\pi/T`.

   **RotDxx definition**

   RotDxx is the *xx*-th percentile of :math:`PSA(T, \theta)` over all 180
   rotation angles:

   .. math::

      \text{RotD}xx(T) = \text{percentile}_{xx}\bigl\{PSA(T,\theta) :
      \theta \in \{0°, 1°, \ldots, 179°\}\bigr\}

   Common choices are **RotD50** (median over all orientations, the
   horizontal-component definition adopted by most recent ground-motion
   models, e.g. NGA-West2) and **RotD100** (maximum, the largest possible
   single-component response).

.. admonition:: Example
   :class: note

   .. code-block:: python

      import numpy as np
      from openquake.vmtk.imcalculator import imcalculator

      acc1 = np.loadtxt("openquake/vmtk/tests/test_data/acceleration.txt")
      acc2 = acc1 * 0.85   # synthetic orthogonal component
      im = imcalculator(acc1, dt=0.005)

      periods, rotd50 = im.get_rotdxx(
          acc2, percentile=50, periods=np.array([0.3, 0.6, 1.0])
      )
      for t, sa in zip(periods, rotd50):
          print(f"RotD50(T={t:.1f}s) = {sa:.4f} g")

.. seealso::

   :doc:`get_rotdxx_ims` for the RotDxx of PGA/PGV/PGD, CAV, Arias
   Intensity, significant duration, AvgSA and FIV3.
