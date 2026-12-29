"""Legacy map and clock code for the submission bridge, plus shared quadrature.
The revised search and endpoint correction are in routes.py. Only the directional
q2 is monotone in opposing threshold directions. Bound evaluations require A1.
Use the functions below route_schedule only for reproducing legacy diagnostics.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.stats import norm
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

DATA = Path(__file__).resolve().parent.parent / "data"
RES = 100.0
V = 15.0           # m/s
TAU_P, TAU_V = 8.0, 3.0   # error dynamics (as in our A3 model)
DT = 0.2
STEP = V * DT      # m between guidance samples (3 m)
B_LO, B_HI, B_STEP = 0.3, 8.5, 0.02


def load_sigma():
    z = np.load(DATA / "sigma.npz")
    return z["sigma"], int(z["nrows"]), int(z["ncols"])


def load_blocked():
    z = np.load(DATA / "sigma.npz")
    if "blocked" in z:
        return z["blocked"].astype(bool)
    return np.zeros((int(z["nrows"]), int(z["ncols"])), bool)


def _impulse():
    from scipy.signal import lfilter
    a_v = np.exp(-DT / TAU_V)
    a_p = np.exp(-DT / TAU_P)
    return lfilter([1.0 - a_p], [1.0, -a_p],
                   lfilter([1.0], [1.0, -a_v], np.eye(1, 8192).ravel()))


def rho_lag1():
    """Per-axis lag-1 autocorrelation of the discrete error process."""
    h = _impulse()
    return float((h[:-1] * h[1:]).sum() / (h ** 2).sum())


def kappa():
    """SD of the per-step increment of u divided by DT (1/s), i.e. the
    discrete analogue of the derivative SD: sqrt(2 (1 - rho)) / DT."""
    return float(np.sqrt(2.0 * (1.0 - rho_lag1())) / DT)


_RHO = None
_QSYM = None       # (B grid, upper-envelope q_sym table)


def _q2_table(n_r):
    """CERTIFIED upper bound of the inside-integral on the B grid.
    The integrand g(r) = w(r) Q_1(rho r/s, b'/s) with
    w(r) = r e^{-r^2/2} (unimodal, max at r=1) and Q_1 increasing in
    r. Per panel [r0, r1] (n_r grid points = n_r - 1 panels),
    g <= w_max(panel) * Q_1(rho r1/s, b'/s)
    with w_max = w(1) if the panel contains 1 else max(w(r0), w(r1)),
    so the panel-sum is a rigorous UPPER Riemann sum: quadrature error
    is one-sided by construction.

    Per-entry special-function envelope (Q1U below): scipy ncx2.sf is
    used only where it returns at least SAFE_MIN; there the assumed
    relative allowance NUM_TOL applies, backed by the dense
    certified-bracket cross-check in src/crosscheck_q2.py (released
    artifact) which is restricted to exactly this trusted regime.
    Wherever scipy returns less than SAFE_MIN -- the deep tail where
    its internal algorithm can flush values that are far above
    realmin to zero -- the value is REPLACED by the classical
    Chernoff bound on the Marcum function,
        Q_1(A, B) <= exp(-(B - A)^2 / 2)  for B > A
    (Simon & Alouini), evaluated in log space and floored at
    exp(-700) so it never underflows itself. The replacement is a
    proven upper bound, so no flushed-mass accounting is needed; its
    absolute size (<= max(SAFE_MIN, e^{-(B-A)^2/2}) per entry) is
    negligible at certificate level. B <= A cannot occur in the
    replaced regime (there Q_1 >= 1/2 up to exponentially small
    corrections, far above SAFE_MIN); this is asserted."""
    from scipy.stats import ncx2
    global _RHO
    if _RHO is None:
        _RHO = rho_lag1()
    s2 = 1.0 - _RHO ** 2
    s = np.sqrt(s2)
    B = np.arange(B_LO, B_HI + B_STEP / 2, B_STEP)
    rs = np.linspace(0.0, B_HI, n_r)
    dr = rs[1] - rs[0]
    r0, r1 = rs[:-1], rs[1:]
    w0 = r0 * np.exp(-0.5 * r0 ** 2)
    w1 = r1 * np.exp(-0.5 * r1 ** 2)
    wmax = np.maximum(w0, w1)
    inside = (r0 <= 1.0) & (1.0 <= r1)
    wmax[inside] = np.exp(-0.5)
    nc1 = (_RHO * r1) ** 2 / s2
    A_arg = _RHO * r1 / s               # Marcum first argument
    q2 = np.empty((B.size, B.size))
    for j, bp in enumerate(B):
        sf = ncx2.sf(bp ** 2 / s2, 2, nc1)
        Bm = bp / s                     # Marcum second argument
        flushed = sf < SAFE_MIN
        assert not (flushed & (Bm <= A_arg)).any(), \
            "sub-SAFE_MIN value with B <= A: envelope assumption broken"
        cher = np.exp(np.maximum(-0.5 * (Bm - A_arg) ** 2, -700.0))
        q1u = np.where(flushed, np.minimum(cher, 1.0), sf)
        panel = dr * wmax * q1u
        cum = np.concatenate([[0.0], np.cumsum(panel)])
        # upper bound at b = B[i]: include every panel that intersects
        # [0, b] (ceil indexing keeps one-sidedness)
        idx = np.minimum(np.ceil((B - 0.0) / dr).astype(int), r0.size)
        q2[:, j] = cum[idx]
    return B, q2


NUM_TOL = 1.0001   # ONE-SIDED multiplicative envelope (Assumption
                   # A1): the true Marcum value satisfies
                   # Q_true <= (1 + 9e-5) * Q_scipy in the trusted
                   # regime. NUM_TOL = 1 + 1e-4 leaves a residual
                   # multiplicative slack of 1.0001/1.00009 - 1
                   # = 9.9991e-6 beyond A1, dominating the
                   # elementary float pipeline (exp, products,
                   # cumsum over <= 16k panels, tails, potentials,
                   # indexing: relative error <= n*eps < 4e-12) by
                   # a factor of ~2.5e6 (six orders).
                   # crosscheck_q2.py asserts the envelope directly:
                   # (1 + 9e-5) * scipy >= certified hi at every
                   # trusted grid point. Quadrature error is
                   # one-sided by construction.
SAFE_MIN = 1e-250  # below this, scipy output is DISCARDED and the
                   # Chernoff envelope used instead (see _q2_table)


def _build_q2u():
    """Certified one-sided q2 table: upper Riemann sum with the
    per-entry special-function envelope (see _q2_table), times the
    relative trusted-regime allowance."""
    B, q_u = _q2_table(16000)
    return B, q_u * NUM_TOL


def _qsym_upper(b0, b1):
    """One-sided symmetric entry probability. q2(a, b) is increasing in
    a (larger inside region) and decreasing in b (higher exit level),
    both verified analytically from the integral form, so the corner
    (ceil a, floor b) upper-bounds each q2 term exactly; the symmetric
    combination inherits the bound term by term."""
    global _QSYM
    if _QSYM is None:
        _QSYM = _build_q2u()
    B, T = _QSYM
    n = B.size

    def q2u(a, b):
        i = np.clip(np.ceil((a - B_LO) / B_STEP).astype(int), 0, n - 1)
        j = np.clip(np.floor((b - B_LO) / B_STEP).astype(int), 0, n - 1)
        # above-grid inside level: add the analytic tail
        # P(|u| > B_HI) = e^{-B_HI^2/2} (~2e-16), keeping the lookup
        # one-sided for EVERY reachable b
        tail = np.where(a > B_HI, np.exp(-0.5 * B_HI ** 2), 0.0)
        return T[i, j] + tail

    v = 0.5 * (q2u(b0, b1) + q2u(b1, b0))
    # below-grid b: boundary inside the process core -> trivial bound
    v = np.where((b0 < B_LO) | (b1 < B_LO), 1.0, v)
    return v


def start_prob(sigma_val, W):
    return float(np.exp(-(W ** 2) / (2.0 * max(sigma_val, 1e-6) ** 2)))


def _grid_graph(nrows, ncols, blocked=None):
    idx = np.arange(nrows * ncols).reshape(nrows, ncols)
    us, vs, ls = [], [], []
    for dr, dc, L in [(0, 1, RES), (1, 0, RES),
                      (1, 1, RES * 2**.5), (1, -1, RES * 2**.5)]:
        r0, r1 = max(0, -dr), nrows - max(0, dr)
        c0, c1 = max(0, -dc), ncols - max(0, dc)
        u = idx[r0:r1, c0:c1].ravel()
        v = idx[r0 + dr:r1 + dr, c0 + dc:c1 + dc].ravel()
        us.append(u)
        vs.append(v)
        ls.append(np.full(u.size, L))
    eu = np.concatenate(us)
    ev = np.concatenate(vs)
    el = np.concatenate(ls)
    if blocked is not None and blocked.any():
        bf = blocked.ravel()
        keep = ~(bf[eu] | bf[ev])
        eu, ev, el = eu[keep], ev[keep], el[keep]
    return eu, ev, el


def route_schedule(path, sig_flat, ncols):
    """Canonical guidance schedule shared by certificate and MC: the
    DT-native time grid t_k = k DT, i.e. positions s_k = k V DT from
    the origin, k = 0 .. floor(L / (V DT)). Consecutive samples are
    exactly DT apart, so q2 at rho(DT) is the EXACT pairwise
    transition probability of the process; the trailing partial step
    (< STEP) is outside the event by definition and disclosed."""
    rc = np.stack([path // ncols, path % ncols], 1).astype(float)
    seg = np.diff(rc, axis=0)
    ds = np.hypot(seg[:, 0], seg[:, 1]) * RES
    cum = np.concatenate([[0.0], np.cumsum(ds)])
    L = float(cum[-1])
    pos = np.arange(0.0, L + 1e-9, STEP)
    sig = np.interp(pos, cum, sig_flat[path])
    return pos, sig, L


def route_certificate(path, sig_flat, W, ncols):
    """(length, one-sided certificate) on the canonical schedule."""
    s_pos, sig, L = route_schedule(path, sig_flat, ncols)
    b = W / np.maximum(sig, 1e-6)
    qs = _qsym_upper(b[:-1], b[1:]).sum()
    pot = 0.5 * (np.exp(-0.5 * b[0] ** 2) + np.exp(-0.5 * b[-1] ** 2))
    return L, float(qs + pot)


def edge_risk_sym(sig_flat, W, eu, ev, elen):
    """Symmetric per-edge PLANNING SURROGATE: a per-edge sub-schedule
    q_sym sum that guides the Lagrangian search. It is NOT the
    certificate; every accepted route is re-certified exactly on the
    canonical DT grid (route_certificate), and feasibility decisions
    use only that exact value."""
    su = np.maximum(sig_flat[eu], 1e-6)
    sv = np.maximum(sig_flat[ev], 1e-6)
    r = np.zeros_like(elen)
    for L in np.unique(np.round(elen, 6)):
        g = np.flatnonzero(np.abs(elen - L) < 1e-6)
        m = max(int(np.ceil(float(L) / STEP)), 1)
        fr = np.linspace(0.0, 1.0, m + 1)
        sq = su[g][:, None] + fr[None, :] * (sv[g] - su[g])[:, None]
        b = W / np.maximum(sq, 1e-6)
        r[g] = _qsym_upper(b[:, :-1], b[:, 1:]).sum(axis=1)
    return r


def _shortest(nn, eu, ev, w, src, dst):
    g = csr_matrix((np.concatenate([w, w]),
                    (np.concatenate([eu, ev]), np.concatenate([ev, eu]))),
                   shape=(nn, nn))
    dist, pred = dijkstra(g, indices=src, return_predecessors=True)
    if not np.isfinite(dist[dst]):
        return None
    path = [dst]
    while path[-1] != src:
        path.append(pred[path[-1]])
    return np.array(path[::-1])


def plan(sigma, src, dst, W, eps, mode="ccp", beta=0.1, blocked=None):
    nrows, ncols = sigma.shape
    nn = nrows * ncols
    eu, ev, elen = _grid_graph(nrows, ncols, blocked)
    sig_true = sigma.ravel()
    if mode == "uniform":
        sig_flat = np.full(nn, sigma.mean())
    else:
        sig_flat = sig_true
    if mode == "shortest":
        path = _shortest(nn, eu, ev, elen, src, dst)
        L, R = route_certificate(path, sig_true, W, ncols)
        return path, L, R
    if mode == "penalty":
        w = elen * (1.0 + beta * 0.5 * (sig_true[eu] + sig_true[ev]))
        path = _shortest(nn, eu, ev, w, src, dst)
        L, R = route_certificate(path, sig_true, W, ncols)
        return path, L, R
    r_e = edge_risk_sym(sig_flat, W, eu, ev, elen)

    def solve(lam):
        p = _shortest(nn, eu, ev, elen + lam * r_e, src, dst)
        Lp, Rtrue = route_certificate(p, sig_true, W, ncols)
        _, Rplan = route_certificate(p, sig_flat, W, ncols)
        return p, Lp, Rplan, Rtrue

    p0, L0, R0, Rt0 = solve(0.0)
    if R0 <= eps:
        return p0, L0, Rt0
    lam_lo, lam_hi = 0.0, 1e9
    best = None
    for _ in range(40):
        lam = np.sqrt(max(lam_lo, 1e-3) * lam_hi) if lam_lo > 0 else \
            0.5 * (lam_lo + lam_hi)
        p, Lp, Rp, Rt = solve(lam)
        if Rp <= eps:
            best = (p, Lp, Rt)
            lam_hi = lam
        else:
            lam_lo = lam
        if lam_hi / max(lam_lo, 1e-9) < 1.05:
            break
    if best is None:
        p, Lp, Rp, Rt = solve(lam_hi)
        best = (p, Lp, Rt)
    return best


def mc_violation(path, sigma, W, n_mc, rng, ncols, dist="gauss"):
    """Correlated rollouts checked at EXACTLY the certificate schedule:
    the DT-native filtered process, evaluated at every guidance sample
    of route_schedule. dist="t4" swaps innovations for unit-variance
    Student-t(4)."""
    from scipy.signal import lfilter
    s_pos, s_at, L = route_schedule(path, sigma.ravel(), ncols)
    n_steps = s_at.size
    a_v = np.exp(-DT / TAU_V)
    a_p = np.exp(-DT / TAU_P)
    scale = 1.0 / np.sqrt((_impulse() ** 2).sum())
    n_warm = int(8 * TAU_P / DT)
    sig_full = np.concatenate([np.full(n_warm, s_at[0]), s_at])
    viol_n, done = 0, 0
    while done < n_mc:
        nb = min(n_mc - done, 4000)
        if dist == "t4":
            Z = rng.standard_t(4, (nb, n_warm + n_steps, 2)) \
                / np.sqrt(2.0)
        else:
            Z = rng.standard_normal((nb, n_warm + n_steps, 2))
        v = lfilter([1.0], [1.0, -a_v], Z, axis=1)
        e = lfilter([1.0 - a_p], [1.0, -a_p], v, axis=1)
        e = e * scale * sig_full[None, :, None]
        mag = np.linalg.norm(e[:, n_warm:, :], axis=2)
        viol_n += int((mag > W).any(axis=1).sum())
        done += nb
    return viol_n / n_mc
