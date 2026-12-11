Filtered Incremental Velocity
=============================

.. automethod:: openquake.vmtk.imcalculator.imcalculator.get_FIV3

.. figure:: ../../_static/animations/fiv3.webp
   :alt: Animation: Filtered incremental velocity
   :width: 100%

   A window of length αT slides along the low-pass filtered record. Its integral is FIV(t), and FIV3 is the larger of the sum of its three largest peaks and the absolute sum of its three deepest troughs.

.. admonition:: Theoretical Background


   The Filtered Incremental Velocity (FIV3) is a duration- and pulse-sensitive
   intensity measure designed to improve collapse prediction for structures with
   period elongation (Dávalos & Miranda, 2019).

   **Low-pass filtering**

   The acceleration record is filtered with a second-order Butterworth
   low-pass filter, applied forwards and backwards (zero phase), with a
   cut-off frequency :math:`f_c = \beta / T`, where :math:`T` is the period
   of interest. This keeps the frequency content that drives a structure
   whose period lengthens as it is damaged. The filtered record is
   :math:`\ddot{u}_{gf}(t)`.

   **Filtered incremental velocity**

   The filtered acceleration is integrated over a sliding window of length
   :math:`\alpha T`, starting at every time :math:`t` at which the window
   still fits inside the record:

   .. math::

      \text{FIV}(t) = \int_{t}^{t + \alpha T} \ddot{u}_{gf}(\tau)\, d\tau

   The integral is evaluated with the trapezoidal rule over
   :math:`\lfloor \alpha T / \Delta t \rfloor` time steps.

   **FIV3**

   FIV3 combines the three largest peaks :math:`P_1, P_2, P_3` and the three
   deepest troughs :math:`V_1, V_2, V_3` of :math:`\text{FIV}(t)`:

   .. math::

      \text{FIV3} = \max\left( \sum_{i=1}^{3} P_i,\;
      \left| \sum_{i=1}^{3} V_i \right| \right)

   Dávalos and Miranda (2019) recommend :math:`\alpha = 0.7` and
   :math:`\beta = 0.85`.

   **Reference**

   Dávalos, H., and Miranda, E. (2019). Filtered incremental velocity: A
   novel approach in intensity measures for seismic collapse estimation.
   *Earthquake Engineering & Structural Dynamics*, 48(12), 1384–1405.

.. admonition:: Example
   :class: note

   .. code-block:: python

      import numpy as np
      from openquake.vmtk.imcalculator import imcalculator

      acc = np.loadtxt("openquake/vmtk/tests/test_data/acceleration.txt")
      im = imcalculator(acc, dt=0.005)

      fiv3, fiv, t, ugf, pks, trs = im.get_FIV3(
          period=0.3, alpha=0.7, beta=0.85
      )
      print(f"FIV3(T=0.3s) = {fiv3:.4f} g·s")
