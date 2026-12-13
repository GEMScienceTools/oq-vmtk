# Changelog

## Unreleased

### Changed
- `imcalculator` response spectra use the exact solution for
  piecewise-linear ground acceleration (Nigam and Jennings, 1969) in place of
  Newmark average-acceleration integration. Where the record has fewer than
  10 samples per oscillator period, it is linearly interpolated before
  solving. The RotD50 spectra of NGA-West2 RSN179 and RSN1100 now match the
  PEER flatfile to within 1e-6 at all 111 periods from 0.01 to 20 s. Newmark
  integration lengthened the oscillator period, underestimating short-period
  spectral accelerations (about 5% at T = 0.05 s for dt = 0.005 s). Results
  differ from v1.2.0 mainly below about 0.3 s; there is no switch back.
- `get_sa`, `get_saavg` and `get_saavg_user_defined` solve the oscillators at
  the requested periods instead of interpolating a 500-point spectrum from
  1e-5 to 4 s. This was off by about 1% at short periods and returned Sa(4 s)
  for any period above 4 s (`get_saavg` above T = 2.67 s). `get_sa` also
  accepts an array of periods.
- `get_rotdxx` and `get_rotdxx_saavg` find the peak at every rotation angle
  from the convex hull of the two components' displacement path. The result
  is the same as the maximum over every time sample, but faster.
- `get_cav` and `get_rotdxx_cav` integrate with the trapezoidal rule (was a
  rectangle sum; the difference is half a time step at each end of the record).
- `get_FIV3` integrates over the full window of `alpha * period`
  (`floor(alpha * period / dt)` time steps; it was one step shorter) and uses
  every window that fits inside the record.

- PGV and PGD are returned in cm/s and cm (as in the NGA-West2 database), and
  so are the velocity and displacement histories:
  `get_amplitude_ims`, `get_rotdxx_amplitude_ims` and `get_vel_disp_history`
  (were m/s and m). Code that converted them must drop the factor of 100.

### Documentation
- Every documented `imcalculator` method has its own animation of how its
  IM is calculated (16 in all, including one per RotDxx method;
  `docsrc/_static/animations/*.webp`, generated with
  `docsrc/make_im_animations.py`).
- The IntensityMeasureProcessing demo also computes FIV3 for the ESRM20
  records, adds a RotDxx section on the two components of NGA-West2 RSN1100
  (Kobe 1995, Abeno) with a check against the published RotD50 values, and is
  re-run with the new results. Its `imls_esrm20.pkl` output replaces the
  copies read by the FragilityAnalysis, IntensityMeasureSelection,
  ModifiedCloudAnalysis and StoreyLossFunctionApplication demos (the last three
  read only PGA, which is unchanged; IntensityMeasureSelection is re-run and
  its ranking of the IMs is unchanged).

### Tests
- `test_imcalculator` checks the RotD50 spectrum (22 periods, 0.01–20 s) and
  RotD50 PGA, PGV and PGD of NGA-West2 RSN1100 (Kobe 1995, Abeno) against the
  PEER flatfile, and the other IMs against the independent implementation in
  `djura.signal_processing`. The solver is also checked against closed-form
  step and ramp responses.

## v1.2.0 — 2026-10-09

First stable release of OQ-VMTK. This version is the starting point of the
changelog; the API documented here is the one supported going forward.

### Modules
- `calibration`: `calibrate_model()` derives storey-level force–deformation
  properties of MDOF stick-and-mass models from SDOF capacity curves
  (assumed power-law or eigenvector first-mode shape; soft-storey option).
- `modeller`: compiles and runs SDOF/MDOF models in OpenSeesPy — gravity and
  modal analysis, static (SPO) and cyclic (CPO) pushover, nonlinear
  time-history analysis (single records, sequences) and incremental dynamic
  analysis (IDA), with collapse detection and animated outputs.
- `imcalculator`: intensity measures (PGA, PGV, PGD, SA, AvgSA, Arias
  Intensity, CAV, D5–95, FIV3), RotDxx spectra; PGV/PGD are computed from
  drift-corrected (Boore, 2005) histories. RotDxx (e.g. RotD50) versions of
  PGA/PGV/PGD, CAV, Arias Intensity, D5–95, AvgSA and FIV3 are computed over
  180 rotation angles (`get_rotdxx_*`).
- `imselection`: IM ranking by efficiency, proficiency, practicality and
  relative sufficiency measure (RSM).
- `postprocessor`: probabilistic seismic demand models and fragility
  functions from Modified Cloud Analysis (classical, bootstrap, MCMC),
  Multiple Stripe Analysis and IDA; vulnerability functions with explicit
  uncertainty propagation; `calculate_risk` for AADP/AALR.
- `slfgenerator`: Monte Carlo storey loss functions from component
  inventories (independent or correlated components), returning the
  empirical 16th/50th/84th percentiles of the loss ratio vs. EDP.
- `plotter`: figures for the whole workflow with a uniform plotting grid.
- `utilities`: I/O helpers and OpenQuake Engine interoperability.

### Demos and documentation
- Thirteen demo notebooks covering the full workflow, including the
  `EQSpectraExample` supplement to the EQ Spectra paper.
- Sphinx documentation, `README.md` and `CITATION.cff`.
- Python 3.11–3.13 supported; CI on Linux, Windows and macOS ARM64 with
  platform-specific pinned requirements files.
