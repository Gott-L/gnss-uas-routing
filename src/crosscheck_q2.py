"""Released special-function cross-validation artifact (v3).

The certified q2 table (src/planner.py::_q2_table) uses a per-entry
envelope for the Marcum function Q_1(A, B) = ncx2.sf(B^2, 2, A^2):
scipy in the TRUSTED regime (value >= planner.SAFE_MIN) under the
relative allowance NUM_TOL (Assumption A1 in the paper), and the
analytic Chernoff bound in the flushed regime.

This artifact SUPPORTS (does not prove) A1:

  - every grid point in the trusted regime -- with NO exclusions --
    is bracketed by a certified interval from the Poisson-gamma
    series at 50 significant digits, with BOTH truncation tails
    explicitly bounded (upper tail: geometric majorant of the
    remaining Poisson mass times gamma-survival <= 1; lower tail:
    geometric majorant of the remaining mass times the gamma factor
    at the window edge, which upper-bounds every discarded term
    because gamma survival increases in the shape);
  - the float conversion is OUTWARD: the bracket is widened by one
    ulp on each side after conversion (np.nextafter), on top of a
    1e-40 relative pad applied inside mpmath;
  - brackets are extended adaptively until tighter than 1e-6
    relative (asserted), so containment is a meaningful test;
  - scipy's worst relative excursion outside its bracket is the
    reported headline, which NUM_TOL - 1 = 1e-4 must dominate;
  - the round-5 counterexample panel (r1 = 1.2272642040,
    b' = 2.68) is ALWAYS evaluated, first, and the flushed-regime
    Chernoff substitute is checked against certified lower brackets
    at every sampled flushed point.

-> results/crosscheck_q2.csv
Usage: venv/bin/python src/crosscheck_q2.py   (~20-40 min, 6 procs)
"""
import sys
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import mpmath as mp
from scipy.stats import ncx2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import planner as pl

RESULTS = Path(__file__).resolve().parent.parent / "results"
mp.mp.dps = 50
REL_TAIL = mp.mpf("1e-9")
PAD = mp.mpf("1e-40")


def _gamma_q_int(n, x):
    """Regularized upper incomplete gamma Q(n, x) for INTEGER shape n
    via the exact finite sum Q(n, x) = e^{-x} sum_{i<n} x^i / i!,
    evaluated by ascending recurrence in mpmath (no hypergeometric
    machinery; robust for any x). Also returns the last Poisson-gamma
    term g = e^{-x} x^{n-1}/(n-1)! for the caller's recurrence."""
    ex = mp.e ** (-x)
    t = mp.mpf(1)
    s = mp.mpf(1)
    for i in range(1, n):
        t = t * x / i
        s += t
    return ex * s, ex * t


def marcum_q1_bracket(a, b):
    """Certified bracket [lo, hi] for Q_1(a, b), outward-rounded to
    floats. Windowed Poisson-gamma series with the gamma survival
    advanced by the EXACT integer-shape recurrence
    Q(n+1, x) = Q(n, x) + e^{-x} x^n / n!; both truncation tails are
    bounded by geometric majorants of the Poisson mass (gamma factors
    bounded by 1 above the window and by the window-edge gamma value
    below it, valid since gamma survival increases in the shape)."""
    lam = mp.mpf(a) ** 2 / 2
    x = mp.mpf(b) ** 2 / 2
    if lam == 0:
        v, _ = _gamma_q_int(1, x)
        lo, hi = v * (1 - PAD), v * (1 + PAD)
    else:
        mean = float(lam)
        half = max(10.0 * np.sqrt(max(mean, 1.0)), 40.0)
        k0 = max(0, int(mean - half))
        logw = -lam + k0 * mp.log(lam) - mp.loggamma(k0 + 1)
        w = mp.e ** logw
        Q, g = _gamma_q_int(k0 + 1, x)   # survival at shape k0+1
        Q0 = Q                            # reused for the lower tail
        s = mp.mpf(0)
        k = k0
        while True:
            s += w * Q
            k += 1
            w = w * lam / k
            g = g * x / k                # e^{-x} x^k / k!
            Q = Q + g                    # survival at shape k+1
            if k > mean + half and k > mean:
                ratio = lam / (k + 1)
                tail_up = w / (1 - ratio)      # geometric majorant
                if tail_up < REL_TAIL * s:
                    break
        # lower tail: sum explicitly until the geometric majorant of
        # the REMAINDER is negligible, then add that majorant too;
        # every discarded term's gamma factor is <= Q(k0+1, x)
        low_mass = mp.mpf(0)
        if k0 > 0:
            logw0 = -lam + (k0 - 1) * mp.log(lam) - mp.loggamma(k0)
            w0 = mp.e ** logw0
            j = k0 - 1
            while j >= 0:
                rem = w0 / (1 - mp.mpf(j) / lam) if j < lam else \
                    w0 * (j + 1)
                if rem < REL_TAIL * s:
                    low_mass += rem            # bound the remainder
                    break
                low_mass += w0
                w0 = w0 * j / lam if j > 0 else mp.mpf(0)
                j -= 1
        low_tail = low_mass * Q0
        lo = s * (1 - PAD)
        hi = (s + tail_up + low_tail) * (1 + PAD)
    lo_f = np.nextafter(float(lo), 0.0)        # outward: down
    hi_f = np.nextafter(float(hi), np.inf)     # outward: up
    return lo_f, hi_f


def _one(args):
    r, bp, rho, s = args
    a = rho * r / s
    b = bp / s
    sc = float(ncx2.sf(b * b, 2, a * a))
    cher = float(np.exp(max(-0.5 * (b - a) ** 2, -700.0))) \
        if b > a else 1.0
    if sc >= pl.SAFE_MIN:
        lo, hi = marcum_q1_bracket(a, b)
        width = hi / lo - 1 if lo > 0 else np.inf
        exc = 0.0
        if sc > hi > 0:
            exc = sc / hi - 1.0
        elif lo > 0 and sc < lo:
            exc = sc / lo - 1.0
        return dict(r=r, bp=bp, a=a, b=b, scipy=sc, lo=lo, hi=hi,
                    bracket_width=width, rel_exc=exc,
                    cher_ok=True, regime="trusted")
    assert b > a, "flushed grid point with B <= A"
    lo, hi = marcum_q1_bracket(a, b)
    return dict(r=r, bp=bp, a=a, b=b, scipy=sc, lo=lo, hi=hi,
                bracket_width=np.nan, rel_exc=0.0,
                cher_ok=bool(cher >= lo), regime="flushed")


def main():
    rho = pl.rho_lag1()
    s = np.sqrt(1.0 - rho ** 2)
    r_vals = np.concatenate([np.linspace(0.01, 1.22, 30),
                             np.linspace(1.3, pl.B_HI, 12)])
    bp_vals = np.concatenate([[pl.B_LO], np.linspace(0.4, pl.B_HI, 30)])
    special = [(1.2272642040, 2.68)]   # round-5 counterexample, FIRST
    grid = special + [(float(r), float(bp)) for r in r_vals
                      for bp in bp_vals]
    with Pool(6) as pool:
        rows = pool.map(_one, [(r, bp, rho, s) for r, bp in grid],
                        chunksize=4)
    import pandas as pd
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "crosscheck_q2.csv", index=False)
    tr = df[df.regime == "trusted"]
    fl = df[df.regime == "flushed"]
    assert (tr.bracket_width < 1e-6).all(), \
        "a trusted bracket failed the 1e-6 tightness requirement"
    # DIRECT one-sided envelope assertion (Assumption A1): the
    # certified upper endpoint must lie under (1 + 9e-5) * scipy,
    # leaving NUM_TOL's residual slack (1.0001/1.00009 - 1, approx
    # 1e-5) untouched for float arithmetic
    A1_ENV = 1.0 + 9e-5
    assert (tr.hi <= A1_ENV * tr.scipy).all(), \
        "A1 envelope violated: certified hi above (1+9e-5)*scipy"
    assert fl.cher_ok.all(), "Chernoff below a certified lower bracket"
    worst = tr.rel_exc.abs().max()
    print(f"{len(df)} grid points, NO exclusions: {len(tr)} trusted "
          f"(all brackets < 1e-6 relative width, max "
          f"{tr.bracket_width.max():.2e}), {len(fl)} flushed "
          f"(Chernoff >= certified lower bracket at every point)")
    print(f"counterexample panel first row: regime="
          f"{df.iloc[0].regime}, scipy={df.iloc[0].scipy:.3e}, "
          f"lo={df.iloc[0].lo:.3e}, cher_ok={df.iloc[0].cher_ok}")
    print(f"max |relative excursion| of scipy outside its "
          f"outward-rounded bracket (trusted regime): {worst:.3e}")
    env = (tr.hi / tr.scipy).max()
    print(f"A1 one-sided envelope: max certified-hi/scipy = "
          f"{env:.12f} <= 1 + 9e-5 (asserted); NUM_TOL = "
          f"{pl.NUM_TOL} leaves ~1e-5 residual slack on top")


if __name__ == "__main__":
    main()
