"""Unit tests for :class:`openquake.vmtk.imcalculator.imcalculator`.

Reference values
----------------
The expected values asserted below were computed from the acceleration record
at ``test_data/acceleration.txt`` (dt = 0.005 s) using an independent
implementation. They are not regression snapshots — they were verified against
the published reference for each IM:

* PGA / PGV / PGD: numerical integration of the record (trapezoidal rule),
  cross-checked against SeismoSignal (``highpass_hz=None``; the default
  drift-corrected values are tested to stay within 0.2% of them).
* Sa(T) and AvgSa(T): exact single-DOF response (Nigam & Jennings, 1969) at
  5% damping, solved at the requested periods; equal to 6 decimals to the
  independent implementation in ``djura.signal_processing``.
* Arias intensity: Arias (1970), checked against SeismoSignal.
* CAV: EPRI (1988), trapezoidal integral, checked against SeismoSignal.
* Significant duration (t5-95): Trifunac & Brady (1975), checked against
  SeismoSignal.
* FIV3: Davalos & Miranda (EESD, 2019), integration window of alpha*T; equal
  to 6 decimals to ``djura.signal_processing`` with the same zero-phase
  filter.

The spectra and peaks are also checked against the values PEER publishes for
NGA-West2 RSN1100 (``TestNGAWest2RSN1100``), and the IMs that PEER does not
publish against ``djura.signal_processing``.

* RotDxx (RotD50/RotD100) of PGA/PGV/PGD, CAV, Arias intensity, t5-95,
  AvgSA and FIV3: checked against a brute-force recomputation of the
  single-component IM on the record rotated to each of the 180 angles
  (synthetic pair), and against closed forms on the reference record when
  the second component is a scaled copy of the first.

Drift in these numerics is caught by CI on every pull request — see also
``docsrc/contents/validation.rst``.
"""

import os
import unittest
import numpy as np

from openquake.vmtk.imcalculator import imcalculator, _sdof_disp


class TestImCalculator(unittest.TestCase):

    # Test values
    pga_test = 0.54557
    pgv_test = 42.661  # cm/s
    pgd_test = 3.304  # cm
    sa03_test = 1.31240
    sa06_test = 0.78100
    sa10_test = 0.31055
    avgsa03_test = 1.20327
    avgsa06_test = 0.81143
    avgsa10_test = 0.43652
    periods_list = np.linspace(0.1, 1, 10)
    user_avgsa_test = 0.76262
    ai_test = 1.99202
    cav_test = 10.03464
    t595_test = 7.695
    fiv3_test = 0.073752

    def setUp(self):
        """
        Set up the imcalculator instance for each test.
        """
        cd = os.path.dirname(__file__)
        acc_test = np.loadtxt(
            os.path.join(cd, "test_data", "acceleration.txt")
        )
        dt_test = 0.005
        self.calculator = imcalculator(acc_test, dt_test)

    def test_get_sa(self):
        sa03 = self.calculator.get_sa(0.3)
        sa06 = self.calculator.get_sa(0.6)
        sa10 = self.calculator.get_sa(1.0)
        self.assertAlmostEqual(sa03, self.sa03_test, places=4)
        self.assertAlmostEqual(sa06, self.sa06_test, places=4)
        self.assertAlmostEqual(sa10, self.sa10_test, places=4)

    def test_get_saavg(self):
        sa_avg03 = self.calculator.get_saavg(0.3)
        sa_avg06 = self.calculator.get_saavg(0.6)
        sa_avg10 = self.calculator.get_saavg(1.0)
        self.assertAlmostEqual(sa_avg03, self.avgsa03_test, places=4)
        self.assertAlmostEqual(sa_avg06, self.avgsa06_test, places=4)
        self.assertAlmostEqual(sa_avg10, self.avgsa10_test, places=4)

    def test_get_saavg_user_defined(self):
        sa_avg_user = self.calculator.get_saavg_user_defined(
            self.periods_list
        )
        self.assertAlmostEqual(sa_avg_user, self.user_avgsa_test, places=4)

    def test_get_amplitude_ims(self):
        # Reference values are for plain trapezoidal integration
        pga, pgv, pgd = self.calculator.get_amplitude_ims(highpass_hz=None)
        self.assertAlmostEqual(pga, self.pga_test, places=4)
        self.assertAlmostEqual(pgv, self.pgv_test, places=2)
        self.assertAlmostEqual(pgd, self.pgd_test, places=2)

    def test_get_amplitude_ims_default_keeps_clean_record(self):
        # The default drift correction (0.05 Hz) must not alter a
        # well-processed record: within 0.2% of the reference values
        pga, pgv, pgd = self.calculator.get_amplitude_ims()
        self.assertAlmostEqual(pga, self.pga_test, places=4)
        self.assertLess(abs(pgv / self.pgv_test - 1), 2e-3)
        self.assertLess(abs(pgd / self.pgd_test - 1), 2e-3)

    def test_get_amplitude_ims_removes_baseline_drift(self):
        # Record with a known exact displacement that starts and ends at
        # rest: d(t) = D env(t) sin(w t), with a Gaussian envelope env;
        # acceleration = d''(t). A small constant acceleration offset
        # (baseline error) makes the displacement drift quadratically
        # when integrated as it is; the default high-pass removes it.
        dt, D, w, t0, s = 0.01, 0.05, 2 * np.pi, 30.0, 6.0
        t = np.arange(0, 60, dt)
        env = np.exp(-(((t - t0) / s) ** 2))
        d_env = env * (-2 * (t - t0) / s**2)
        dd_env = env * (4 * (t - t0) ** 2 / s**4 - 2 / s**2)
        disp_exact = D * env * np.sin(w * t)
        vel_exact = D * (d_env * np.sin(w * t) + env * w * np.cos(w * t))
        acc = D * (dd_env * np.sin(w * t) + 2 * d_env * w * np.cos(w * t)
                   - env * w**2 * np.sin(w * t))
        calc = imcalculator(acc / 9.81 + 0.001, dt)
        _, _, pgd_raw = calc.get_amplitude_ims(highpass_hz=None)
        _, pgv, pgd = calc.get_amplitude_ims()
        pgv_exact = 100 * np.max(np.abs(vel_exact))  # cm/s
        pgd_exact = 100 * np.max(np.abs(disp_exact))  # cm
        self.assertGreater(pgd_raw, 100 * pgd_exact)
        self.assertLess(abs(pgv / pgv_exact - 1), 0.01)
        self.assertLess(abs(pgd / pgd_exact - 1), 0.01)

    def test_get_vel_disp_history_matches_amplitude_ims(self):
        vel, disp = self.calculator.get_vel_disp_history()
        _, pgv, pgd = self.calculator.get_amplitude_ims()
        self.assertEqual(len(vel), len(self.calculator.acc))
        self.assertEqual(len(disp), len(self.calculator.acc))
        self.assertAlmostEqual(np.max(np.abs(vel)), pgv, places=12)
        self.assertAlmostEqual(np.max(np.abs(disp)), pgd, places=12)

    def test_get_amplitude_ims_rejects_invalid_corner(self):
        for bad in (0.0, -0.1, 0.5 / self.calculator.dt):
            with self.assertRaises(ValueError):
                self.calculator.get_amplitude_ims(highpass_hz=bad)

    def test_get_arias_intensity(self):
        ai = self.calculator.get_arias_intensity()
        self.assertAlmostEqual(ai, self.ai_test, places=3)

    def test_get_cav(self):
        cav = self.calculator.get_cav()
        self.assertAlmostEqual(cav, self.cav_test, places=3)

    def test_get_significant_duration(self):
        t595 = self.calculator.get_significant_duration()
        self.assertAlmostEqual(t595, self.t595_test, places=3)

    def test_get_fiv3(self):
        fiv3, _, _, _, _, _ = self.calculator.get_FIV3(
            period=0.3, alpha=1.0, beta=0.7
        )
        self.assertAlmostEqual(fiv3, self.fiv3_test, places=3)

    def test_get_rotdxx(self):
        # Use a zero second component so that rotated acceleration is
        # acc1 * cos(theta).  The max |cos(theta)| = 1 (at theta=0°),
        # so RotD100 equals the single-component SA at that period.
        # The median of |cos(theta)| over 0..179 degrees is cos(45°) =
        # sqrt(2)/2, so RotD50 equals SA * sqrt(2)/2.
        #
        # Reference SA is computed directly at T=0.3 s (not via
        # interpolation) so that it is consistent with how get_rotdxx
        # evaluates the spectrum.
        target_period = np.array([0.3])
        acc_zero = np.zeros_like(self.calculator.acc)

        _, _, _, psa_ref = self.calculator.get_spectrum(
            periods=target_period, damping_ratio=0.05
        )
        rotd100_expected = psa_ref[0]
        rotd50_expected = psa_ref[0] * np.sqrt(2) / 2

        _, rotd100 = self.calculator.get_rotdxx(
            acc_zero, percentile=100, periods=target_period
        )
        _, rotd50 = self.calculator.get_rotdxx(
            acc_zero, percentile=50, periods=target_period
        )

        self.assertAlmostEqual(rotd100[0], rotd100_expected, places=4)
        self.assertAlmostEqual(rotd50[0], rotd50_expected, places=4)


class TestRotDxxIMs(unittest.TestCase):
    """RotDxx of PGA/PGV/PGD, CAV, AI, D5-95, AvgSA and FIV3.

    The reference is brute force: the single-component method is
    recomputed on the accelerogram rotated to each of the 180 angles and
    the percentile across angles is taken.
    """

    dt = 0.01

    def setUp(self):
        rng = np.random.default_rng(3)
        t = np.arange(1500) * self.dt
        env = np.exp(-t / 5) * (1 - np.exp(-t))
        self.a1 = 0.25 * rng.standard_normal(len(t)) * env + 0.01
        self.a2 = 0.15 * rng.standard_normal(len(t)) * env
        self.calc = imcalculator(self.a1, self.dt)
        self.th = np.deg2rad(np.arange(180))

    def brute(self, func, q=50):
        vals = [
            func(imcalculator(np.cos(x) * self.a1 + np.sin(x) * self.a2,
                              self.dt))
            for x in self.th
        ]
        return np.percentile(vals, q, axis=0)

    def test_amplitude_ims(self):
        for q in (50, 100):
            got = self.calc.get_rotdxx_amplitude_ims(self.a2, q)
            ref = self.brute(lambda r: r.get_amplitude_ims(), q)
            np.testing.assert_allclose(got, ref, rtol=1e-8)

    def test_cav(self):
        got = self.calc.get_rotdxx_cav(self.a2)
        ref = self.brute(lambda r: r.get_cav())
        self.assertAlmostEqual(got, ref, places=10)

    def test_arias_and_duration(self):
        ai, dur = self.calc.get_rotdxx_arias_duration(self.a2)
        ref_ai = self.brute(lambda r: r.get_arias_intensity())
        ref_dur = self.brute(lambda r: r.get_significant_duration())
        self.assertAlmostEqual(ai, ref_ai, places=10)
        self.assertAlmostEqual(dur, ref_dur, places=10)

    def test_fiv3(self):
        got = self.calc.get_rotdxx_FIV3(self.a2, 1.0, 0.7, 0.85)
        ref = self.brute(lambda r: r.get_FIV3(1.0, 0.7, 0.85)[0])
        self.assertAlmostEqual(got, ref, places=10)

    def test_saavg_single_component(self):
        # a2 = 0: every angle scales the SA of a1 by |cos(theta)|, so
        # RotD100 = AvgSA and RotD50 = median(|cos|) * AvgSA
        zero = np.zeros_like(self.a1)
        plist = np.linspace(0.2, 1.5, 10)
        ref = self.calc.get_saavg_user_defined(plist)
        rd100 = self.calc.get_rotdxx_saavg(zero, periods_list=plist,
                                           percentile=100)
        rd50 = self.calc.get_rotdxx_saavg(zero, periods_list=plist)
        med = np.median(np.abs(np.cos(self.th)))
        # both are solved at the same periods, so the scaling is exact
        self.assertAlmostEqual(rd100 / ref, 1.0, places=10)
        self.assertAlmostEqual(rd50 / ref, med, places=10)

    def test_spectrum(self):
        # RotDxx PSA from the convex hull equals the brute-force maximum
        # over time of the spectrum of every rotated record
        periods = np.array([0.03, 0.2, 1.0, 3.0])
        for q in (50, 100):
            _, got = self.calc.get_rotdxx(self.a2, q, periods)
            ref = self.brute(lambda r: r.get_spectrum(periods)[3], q)
            np.testing.assert_allclose(got, ref, rtol=1e-10)

    def test_saavg_period_definition(self):
        a = self.calc.get_rotdxx_saavg(self.a2, period=1.0)
        b = self.calc.get_rotdxx_saavg(
            self.a2, periods_list=np.linspace(0.2, 1.5, 10)
        )
        self.assertEqual(a, b)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            self.calc.get_rotdxx_cav(self.a2[:-1])
        with self.assertRaises(ValueError):
            self.calc.get_rotdxx_saavg(self.a2)


class TestRotDxxScaledCopy(unittest.TestCase):
    """Closed forms on the reference record with acc2 = k * acc1.

    The rotated record is (cos(theta) + k sin(theta)) * acc1, so every IM
    is the single-component value times a known function of the angle.
    """

    k = 0.85

    def setUp(self):
        cd = os.path.dirname(__file__)
        acc = np.loadtxt(os.path.join(cd, "test_data", "acceleration.txt"))
        self.calc = imcalculator(acc, 0.005)
        self.acc2 = self.k * acc
        th = np.deg2rad(np.arange(180))
        self.f = np.abs(np.cos(th) + self.k * np.sin(th))

    def test_amplitude_ims(self):
        ref = np.array(self.calc.get_amplitude_ims())
        for q in (50, 100):
            got = self.calc.get_rotdxx_amplitude_ims(self.acc2, q)
            exp = ref * np.percentile(self.f, q)
            np.testing.assert_allclose(got, exp, rtol=1e-8)

    def test_cav(self):
        got = self.calc.get_rotdxx_cav(self.acc2)
        exp = self.calc.get_cav() * np.median(self.f)
        self.assertAlmostEqual(got, exp, places=8)

    def test_arias_and_duration(self):
        ai, dur = self.calc.get_rotdxx_arias_duration(self.acc2)
        exp_ai = self.calc.get_arias_intensity() * np.median(self.f**2)
        self.assertAlmostEqual(ai, exp_ai, places=8)
        # duration is invariant to the amplitude scaling
        self.assertAlmostEqual(
            dur, self.calc.get_significant_duration(), places=8
        )

    def test_rotd100_is_largest(self):
        a50 = self.calc.get_rotdxx_amplitude_ims(self.acc2, 50)
        a100 = self.calc.get_rotdxx_amplitude_ims(self.acc2, 100)
        self.assertTrue(all(b > a for a, b in zip(a50, a100)))


class TestExactSolver(unittest.TestCase):
    """The SDOF solver against closed-form solutions.

    The solver is exact for piecewise-linear ground acceleration, so a
    step (constant) and a ramp (linear) ground acceleration, starting at
    rest, are reproduced to round-off at any time step.
    """

    period, damping, dt = 0.7, 0.05, 0.02

    def setUp(self):
        self.t = np.arange(500) * self.dt
        self.w = 2 * np.pi / self.period
        self.wd = self.w * np.sqrt(1 - self.damping**2)

    def assert_matches(self, acc_m_s2, exact):
        got = _sdof_disp(acc_m_s2, self.dt, self.period, self.damping)
        err = np.max(np.abs(got - exact)) / np.max(np.abs(exact))
        self.assertLess(err, 1e-10)

    def test_step(self):
        a0, w, wd, z, t = 1.5, self.w, self.wd, self.damping, self.t
        exact = -a0 / w**2 * (1 - np.exp(-z * w * t) * (
            np.cos(wd * t) + z / np.sqrt(1 - z**2) * np.sin(wd * t)))
        self.assert_matches(np.full(t.size, a0), exact)

    def test_ramp(self):
        c, w, wd, z, t = 0.8, self.w, self.wd, self.damping, self.t
        # particular solution plus the free vibration that starts at rest
        c1 = -2 * z * c / w**3
        c2 = (c / w**2 + z * w * c1) / wd
        exact = (-c / w**2 * (t - 2 * z / w) + np.exp(-z * w * t) * (
            c1 * np.cos(wd * t) + c2 * np.sin(wd * t)))
        self.assert_matches(c * t, exact)

    def test_get_sa_solves_the_requested_periods(self):
        acc = np.sin(2 * np.pi * self.t) * np.exp(-self.t)
        calc = imcalculator(acc, self.dt)
        periods = np.array([0.1, 0.5, 6.0, 12.0])
        _, _, _, psa = calc.get_spectrum(periods)
        np.testing.assert_array_equal(calc.get_sa(periods), psa)
        self.assertEqual(calc.get_sa(6.0), psa[2])
        # beyond the old 4 s grid the result is not held constant
        self.assertNotAlmostEqual(calc.get_sa(12.0), calc.get_sa(6.0))

    def test_periods_must_be_positive(self):
        calc = imcalculator(np.ones(10), self.dt)
        with self.assertRaises(ValueError):
            calc.get_spectrum(np.array([0.0, 1.0]))


class TestNGAWest2RSN1100(unittest.TestCase):
    """NGA-West2 RSN1100: Kobe, Japan (1995), station Abeno, components
    000 and 090 (``test_data/RSN1100_KOBE_ABN*.txt``, in g, dt = 0.01 s).

    The RotD50 spectrum and peaks are compared with the values PEER
    publishes in the NGA-West2 flatfile
    (Updated_NGA_West2_Flatfile_RotD50_d050_public_version.xlsx). The IMs
    that PEER does not publish are compared with the independent
    implementation in ``djura.signal_processing`` (64-bit, exact solver,
    10 points per period, zero-phase FIV3 filter), whose values are
    copied below.
    """

    dt = 0.01

    # --- PEER NGA-West2 flatfile, 5% damping -------------------------------
    flatfile_periods = np.array([
        0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75,
        1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0, 15.0, 20.0])
    flatfile_sa_rotd50 = np.array([
        0.2132486, 0.2117389, 0.2266168, 0.227324, 0.3243693, 0.3219917,
        0.3662046, 0.3643574, 0.3779132, 0.4279818, 0.3520419, 0.2107354,
        0.2766168, 0.1495796, 0.08935207, 0.07054543, 0.08545477,
        0.03868238, 0.01387038, 0.006661201, 0.00294821, 0.001422391])
    # PGA (g), PGV (cm/s), PGD (cm)
    flatfile_peaks_rotd50 = (0.2105, 21.151, 10.589)

    # --- djura.signal_processing ------------------------------------------
    periods = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 4.0, 6.0])
    sa_000 = np.array([
        0.22797298321833398, 0.3007182539844377, 0.3752168768038267,
        0.3613616083571945, 0.34793911089861373, 0.3552874368823129,
        0.08962739637387174, 0.07126529294770755, 0.02232573839426703])
    sa_090 = np.array([
        0.22992073806584007, 0.3392363811568148, 0.36466578030047536,
        0.3255264243805263, 0.3547922058875839, 0.17446474169337736,
        0.09000613901790874, 0.08325132213558976, 0.03443579475631837])
    sa_rotd100 = np.array([
        0.24402521556680928, 0.34024226749785513, 0.39858958371179126,
        0.42697174412113464, 0.4295645077358388, 0.38543184570759154,
        0.09517163423345909, 0.10081358745227206, 0.03471247459437605])
    # AvgSA over 10 periods in [0.2T, 1.5T], component 000
    saavg_000 = {0.3: 0.396919902200286, 1.0: 0.23840410246823002,
                 3.0: 0.09146111635782277}
    arias_000 = 0.5806289670778866  # m/s
    cav_000 = 11.391187088130755  # m/s
    pgv_000 = 21.248798140256178  # cm/s, no drift correction
    pgd_000 = 7.976448458694796  # cm, no drift correction
    d595_000, d575_000 = 50.0, 10.71  # s
    fiv3_000 = {0.5: 0.04124626015351177, 1.0: 0.0378350707699742}  # g.s
    # RotD50 and RotD100 of Arias intensity (m/s) and CAV (m/s)
    arias_rotd = {50: 0.5812131206947351, 100: 0.5854044522634132}
    cav_rotd = {50: 11.717107582120684, 100: 12.107541249056968}

    @classmethod
    def setUpClass(cls):
        cd = os.path.join(os.path.dirname(__file__), "test_data")
        cls.acc_000 = np.loadtxt(os.path.join(cd, "RSN1100_KOBE_ABN000.txt"))
        cls.acc_090 = np.loadtxt(os.path.join(cd, "RSN1100_KOBE_ABN090.txt"))
        cls.calc = imcalculator(cls.acc_000, cls.dt)

    # Published by PEER -----------------------------------------------------
    def test_rotd50_spectrum_matches_nga_west2(self):
        _, sa = self.calc.get_rotdxx(self.acc_090, 50, self.flatfile_periods)
        np.testing.assert_allclose(sa, self.flatfile_sa_rotd50, rtol=1e-6)

    def test_rotd50_peaks_match_nga_west2(self):
        pga, pgv, pgd = self.calc.get_rotdxx_amplitude_ims(
            self.acc_090, 50, highpass_hz=None)
        np.testing.assert_allclose(
            (pga, pgv, pgd), self.flatfile_peaks_rotd50,
            rtol=1e-4)

    # Independent implementation (djura) ------------------------------------
    def test_component_spectra(self):
        calc_090 = imcalculator(self.acc_090, self.dt)
        np.testing.assert_allclose(
            self.calc.get_sa(self.periods), self.sa_000, rtol=1e-4)
        np.testing.assert_allclose(
            calc_090.get_sa(self.periods), self.sa_090, rtol=1e-4)

    def test_rotd100_spectrum(self):
        _, sa = self.calc.get_rotdxx(self.acc_090, 100, self.periods)
        np.testing.assert_allclose(sa, self.sa_rotd100, rtol=1e-4)

    def test_saavg(self):
        for period, ref in self.saavg_000.items():
            self.assertAlmostEqual(
                self.calc.get_saavg(period) / ref, 1.0, places=4)

    def test_arias_and_cav(self):
        self.assertAlmostEqual(
            self.calc.get_arias_intensity() / self.arias_000, 1.0, places=10)
        self.assertAlmostEqual(
            self.calc.get_cav() / self.cav_000, 1.0, places=10)
        for q in (50, 100):
            ai, _ = self.calc.get_rotdxx_arias_duration(self.acc_090, q)
            cav = self.calc.get_rotdxx_cav(self.acc_090, q)
            self.assertAlmostEqual(ai / self.arias_rotd[q], 1.0, places=10)
            self.assertAlmostEqual(cav / self.cav_rotd[q], 1.0, places=10)

    def test_pgv_pgd(self):
        _, pgv, pgd = self.calc.get_amplitude_ims(highpass_hz=None)
        self.assertAlmostEqual(pgv / self.pgv_000, 1.0, places=10)
        self.assertAlmostEqual(pgd / self.pgd_000, 1.0, places=10)

    def test_significant_duration(self):
        # oq-vmtk ends at the first sample at or above the upper fraction,
        # djura at the last sample at or below it: at most one step apart
        for (start, end), ref in (((0.05, 0.95), self.d595_000),
                                  ((0.05, 0.75), self.d575_000)):
            got = self.calc.get_significant_duration(start, end)
            self.assertLessEqual(abs(got - ref), self.dt + 1e-9)

    def test_fiv3(self):
        for period, ref in self.fiv3_000.items():
            got = self.calc.get_FIV3(period, alpha=0.7, beta=0.85)[0]
            self.assertAlmostEqual(got / ref, 1.0, places=10)


if __name__ == "__main__":
    unittest.main()
