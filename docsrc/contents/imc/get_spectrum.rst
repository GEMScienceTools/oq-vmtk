Response Spectrum
=================

.. automethod:: openquake.vmtk.imcalculator.imcalculator.get_spectrum

.. figure:: ../../_static/animations/response_spectrum.webp
   :alt: Animation: Construction of the tripartite response spectrum
   :width: 100%

   Each period T is a single-degree-of-freedom oscillator (5% damping) driven by the record. Its peak displacement Sd gives one point of the spectrum, shown on a tripartite plot where the pseudo-spectral velocity PSV = ωSd and pseudo-spectral acceleration PSA = ω²Sd/g are read along the axes and diagonals.

.. admonition:: Theoretical Background


   The response spectrum is computed by solving the equation of motion of a
   damped single-degree-of-freedom (SDOF) oscillator subjected to a base
   acceleration :math:`\ddot{u}_g(t)`, for a range of natural periods :math:`T`.

   **Equation of motion**

   .. math::

      m\,\ddot{u}(t) + c\,\dot{u}(t) + k\,u(t) = -m\,\ddot{u}_g(t)

   where :math:`m = 1` kg (unit mass), :math:`k = m\omega^2`,
   :math:`c = 2\xi m\omega`, :math:`\omega = 2\pi/T`, and :math:`\xi` is the
   damping ratio.

   **Exact solution for piecewise-linear excitation**

   The ground acceleration is taken as varying linearly between the record
   samples, for which the equation of motion has an exact solution over each
   time step (Nigam and Jennings, 1969). With the state
   :math:`\mathbf{x}_n = [u_n, \dot{u}_n]^T`, the oscillator starts at rest and
   advances as

   .. math::

      \mathbf{x}_{n+1} = \mathbf{A}\,\mathbf{x}_n
      + \mathbf{B}_0\,\ddot{u}_{g,n} + \mathbf{B}_1\,\ddot{u}_{g,n+1}

   where :math:`\mathbf{A}`, :math:`\mathbf{B}_0` and :math:`\mathbf{B}_1`
   depend only on :math:`\omega`, :math:`\xi` and :math:`\Delta t`. Unlike
   step-by-step integration schemes such as Newmark-beta, the solution has no
   period elongation or numerical damping, whatever the ratio
   :math:`\Delta t / T`.

   **Resampling of short periods**

   The peak response can occur between two record samples. Where the record
   has fewer than 10 samples per oscillator period, it is linearly
   interpolated onto a finer time step before solving (this does not change
   the ground motion, which is already piecewise linear). The resulting
   spectra reproduce those of the PEER NGA-West2 database to within
   :math:`10^{-6}`.

   **Reference**

   Nigam, N. C., and Jennings, P. C. (1969). Calculation of response spectra
   from strong-motion earthquake records. *Bulletin of the Seismological
   Society of America*, 59(2), 909–922.

   **Spectral quantities**

   The peak responses over the record duration yield the spectral values at period :math:`T`:

   .. math::

      S_d(T) = \max_t |u(t)|, \qquad
      PSV(T) = \omega\,S_d(T), \qquad
      PSA(T) = \omega^2 S_d(T) / g

   where :math:`S_d` is the (exact) spectral displacement, and :math:`PSV`,
   :math:`PSA` are the pseudo-spectral velocity and pseudo-spectral
   acceleration respectively — algebraic approximations derived from
   :math:`S_d`, not the true peak relative velocity or peak total
   acceleration of the oscillator.

.. admonition:: Example
   :class: note

   .. code-block:: python

      import numpy as np
      from openquake.vmtk.imcalculator import imcalculator

      acc = np.loadtxt("openquake/vmtk/tests/test_data/acceleration.txt")
      im = imcalculator(acc, dt=0.005)

      periods, sd, psv, psa = im.get_spectrum()
      print(f"Peak PSA = {max(psa):.3f} g at T = {periods[psa.argmax()]:.2f} s")
