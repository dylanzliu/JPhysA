"""usage: python3 certify.py DIM N [--steps n] [--mu1]

Writes results/cert/dDIM_NN.json with the entries
  ext  Theorem 1 at the origin
  fd   the bound (27) at x = 1
  lat  Proposition 4
  der  Proposition 7 for zeta = 3, 2, 4
"""
import sys, json, math, time, os
import numpy as np
from flint import arb
import frgcert as F

DIM = int(sys.argv[1]); N = int(sys.argv[2])
MU1 = '--mu1' in sys.argv
NSTEPS = int(sys.argv[sys.argv.index('--steps') + 1]) if '--steps' in sys.argv else (2000 if DIM == 0 else 1200)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'cert')
os.makedirs(OUT, exist_ok=True)
X0 = 1.0
ZETAS = (3.0, 2.0, 4.0)
WHOLE = 14.0 if DIM == 0 else 10.0
SHIFT = (lambda t: t * t) if DIM == 0 else (lambda t: 1.0)
E1 = arb(1).exp()
T0 = time.time()

ts, cs, Ds = F.trajectory(DIM, N, NSTEPS)


def log(*a):
    print(*a, flush=True)


def mu_exact_f(t):
    if DIM == 3 and MU1:
        return 1.0
    return 1.0 + t * t if DIM == 0 else 1.0 + F.W0_MIN * math.exp(2 * t)


def mu_exact_lo(tmin):
    if DIM == 3 and MU1:
        return 1.0
    return F.lo(arb(1) + arb(tmin)**2) if DIM == 0 else F.lo(1 + arb(F.W0_MIN) * (2 * arb(tmin)).exp())


def pref(t):
    return t if DIM == 0 else 1.0


Q4 = float(cs[0][2])
EXACT = [arb(0), arb(1) / 2, arb(1) / 24] if DIM == 0 else [arb(1) / 10, arb(3) / 10, arb(1) / 50]
DC = [abs(arb(float(cs[0][n])) - EXACT[n]) for n in range(3)]


def B0_arb(beta, L):
    """B_0 of (19)."""
    b, La = arb(beta), arb(L); m = 4 * (b * La - 1)
    tau = (-m + (m * m + 48 * b * La).sqrt()) / (2 * b)
    return 2 * Q4 * (4 * La * tau**3 + tau**4) * (-b * (La + tau)).exp() / (1 - (-b * La).exp())**2


def rounding_barrier(beta):
    b = arb(beta)
    return DC[0], DC[1] * 2 / b**2 + DC[2] * 24 / b**4


def f0_arb(zeta, L):
    """Square root of (31)."""
    z, La = arb(zeta), arb(L); c = 2 * z
    tail = 64 * z * arb(Q4)**2 * (-c * La).exp() * (9 * La**2 * 24 / c**5 + 6 * La * 120 / c**6 + 720 / c**7)
    return tail.sqrt() + 2 * DC[1] / z + 19 * DC[2] / z**3


def fl_B0(beta, L):
    return F.up(B0_arb(beta, L))


def fl_defect(j, f):
    t = ts[j]; Q = F.Q_float(cs[j], N, SHIFT(t)); s = F.series_inverse(Q, N)
    y = f * f; Qv = np.polyval(Q[::-1], y); T = np.polyval(s[::-1], y)
    dl = (t * (T - 1 / Qv)) if DIM == 0 else (1 / Qv - T)
    return dl, Qv


def fl_ext_coeffs(j, L):
    c, d = cs[j], Ds[j]
    def der(coef, i):
        return sum(coef[n] * math.perm(2 * n, i) * L**(2 * n - i) for n in range(len(coef)) if 2 * n >= i)
    g = [der(c, i) for i in range(3)]; gd = [der(d, i) for i in range(3)]
    if DIM == 0:
        b1, b2 = gd[1], 0.5 * gd[2]
    else:
        b1 = gd[1] - 2.5 * g[1] + 0.5 * L * g[2]
        b2 = 0.5 * gd[2] - g[2]
    return b1, b2


def fl_rows(L, nf=900, stride=4):
    f = np.linspace(0, L, nf); rows = []
    for j in range(0, NSTEPS, stride):
        h = abs(ts[min(j + stride, NSTEPS)] - ts[j])
        dl, Qv = fl_defect(j, f)
        if Qv.min() <= 0:
            return None
        b1, b2 = fl_ext_coeffs(j, L)
        rows.append(dict(t=ts[j], h=h, mut=Qv.min(), adl=np.abs(dl), supd=np.abs(dl).max(),
                         dL=abs(dl[-1]), b1=abs(b1), b2=abs(b2), ddl=np.gradient(dl, f), f=f,
                         ab=pref(ts[j]) / (Qv.min() * mu_exact_f(ts[j])),
                         flux=max(pref(ts[j]) / Qv.min(), pref(ts[j]) / mu_exact_f(ts[j]))))
    return rows


def fl_barrier(rows, beta, L, window=False):
    A = 0.0; B = 0.0 if window else fl_B0(beta, L)
    ch = np.cosh(beta * rows[0]['f'])
    for r in rows:
        C = (r['adl'] / ch).max(); h = r['h']
        if not window:
            C = max(C, 2 * math.exp(-beta * L) * (r['dL'] + r['b1'] / (math.e * beta) + r['b2'] * (2 / (math.e * beta))**2))
        if DIM == 0:
            q = r['ab'] * beta**2; Bn = B * math.exp(q * h) + C * (math.expm1(q * h) / q if q > 0 else h)
            A += Bn - B; B = Bn
        else:
            p = r['ab'] * beta**2 + 3
            A = A * math.exp(3 * h) + (B + C / p) * (math.exp(p * h) - math.exp(3 * h)) + C * math.expm1(3 * h) / p
            B = B * math.exp(p * h) + C * math.expm1(p * h) / p
    return A, B


def fl_lateral(rows, gammas, L):
    M = Ia = 0.0
    for r in rows:
        h = r['h']; Ia += r['ab'] * h
        if DIM == 0:
            M += h * (r['flux'] + r['supd'])
        else:
            M = M * math.exp(3 * h) + (r['flux'] + r['supd']) * math.expm1(3 * h) / 3
    return [M * math.exp(g * g * Ia) / math.cosh(g * L) for g in gammas]


def fl_energy(rows, zeta, L):
    Z = F.up(f0_arb(zeta, L)); w = 1 / np.cosh(zeta * rows[0]['f'])**2; c = 2 * zeta
    for r in rows:
        a_, b_ = r['b1'], 2 * r['b2']; h = r['h']
        G2 = np.trapezoid(r['ddl']**2 * w, r['f']) + 4 * math.exp(-c * L) * (a_**2 / c + 2 * a_ * b_ / c**2 + 2 * b_**2 / c**3)
        kap = r['ab'] * zeta**2 + (0.0 if DIM == 0 else 2.75)
        Z = Z * math.exp(kap * h) + math.sqrt(zeta * G2) * (math.expm1(kap * h) / kap if kap > 0 else h)
    return Z


def fl_rho():
    f = np.linspace(0, 12, 24001); y = f * f; r = np.inf; tr = None
    for j in range(NSTEPS + 1):
        Qv = np.polyval(F.Q_float(cs[j], N, SHIFT(ts[j]))[::-1], y)
        neg = np.where(Qv <= 0)[0]
        if len(neg) and f[neg[0]] < r:
            r = f[neg[0]]; tr = ts[j]
    return r, tr


rho_f, t_rho = fl_rho()
log("d=%d N=%d  rho(float)=%s at t=%s" % (DIM, N, rho_f, t_rho))
FINITE = np.isfinite(rho_f)
FRAC = (0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98)
Lcand = [round(rho_f * x, 4) for x in FRAC] if FINITE else [WHOLE * x for x in (0.3, 0.4, 0.55, 0.7, 0.85, 1.0)]
betas = np.arange(0.5, 7.01, 0.25); gammas = np.arange(1.0, 12.01, 0.5)
rows_cache = {L: rr for L, rr in ((L, fl_rows(L)) for L in Lcand) if rr is not None}
bar_grid = [(fl_barrier(rr, b, L), L, b) for L, rr in rows_cache.items() if FINITE or L == WHOLE for b in betas]
ext_grid = [(AB[0], L, b) for AB, L, b in bar_grid]
best_ext = min(ext_grid, key=lambda z: z[0])
fd_grid = [(2 * AB[0] + AB[1] * (math.cosh(b * X0) - 1), L, b) for AB, L, b in bar_grid]
best_fd = min(fd_grid, key=lambda z: z[0])
beta_curve = [[float(b), v] for v, L, b in ext_grid if L == best_ext[1]]
L_curve = [[float(L), min(v for v, LL, b in ext_grid if LL == L)] for L in rows_cache if FINITE or L == WHOLE]
best_der = [] if MU1 else [min(((fl_energy(rr, z, L), L, z) for L, rr in rows_cache.items()), key=lambda q: q[0]) for z in ZETAS]
best_lat = None
if FINITE and not MU1:
    for L, rr in rows_cache.items():
        A_, b_ = min((fl_barrier(rr, b, L, window=True)[0], b) for b in betas)
        l_, g_ = min(zip(fl_lateral(rr, gammas, L), gammas))
        if best_lat is None or A_ + l_ < best_lat[0]:
            best_lat = (A_ + l_, A_, l_, L, b_, g_)
log("float: ext %.4e (L=%s beta=%.2f) | fd %.4e (L=%s beta=%.2f)" % (best_ext + best_fd))
log("float: der", best_der, "| lat", best_lat)


def kind_val(sc, a, b, kind, beta):
    yb = F.hull(a * a, b * b)
    if kind == 'Q':
        return F.lo(F.horner(sc['Q'], yb))
    d, _ = F.defect_on(sc, DIM, N, yb)
    if kind == 'sup':
        return F.up(abs(d))
    return F.up(abs(d) / arb(a * beta).cosh())


def sweep(sc, ext, kind, beta, nbox=48):
    br = F.grid_breaks(ext, nbox)
    fun = lambda u, v: kind_val(sc, u, v, kind, beta)
    if kind == 'Q':
        return min(F.box_min(fun, a, b) for a, b in zip(br[:-1], br[1:]))
    return max(F.box_max(fun, a, b) for a, b in zip(br[:-1], br[1:]))


def ext_coeffs_arb(sc, L):
    H = sc['H']; Hd = sc['Hd']; La = arb(L)
    def der(coef, i):
        v = arb(0)
        for n in range(len(coef)):
            if 2 * n >= i:
                v = v + coef[n] * math.perm(2 * n, i) * La**(2 * n - i)
        return v
    g = [der(H, i) for i in range(3)]; gd = [der(Hd, i) for i in range(3)]
    if DIM == 0:
        b1, b2 = gd[1], gd[2] / 2
    else:
        b1 = gd[1] - g[1] * 5 / 2 + La * g[2] / 2
        b2 = gd[2] / 2 - g[2]
    dL, _ = F.defect_on(sc, DIM, N, La * La)
    return F.up(abs(dL)), F.up(abs(b1)), F.up(abs(b2))


class Barrier:
    """A(s) and B(s) of (7) and (22)."""

    def __init__(self, beta, A0, B0):
        self.beta = arb(beta)
        self.A = self.Ai = arb(A0); self.B = self.Bi = arb(B0)

    def step(self, C, ab, h):
        if DIM == 0:
            q = ab * self.beta**2; e = (q * h).exp()
            Bn = self.B * e + C * (e - 1) / q; self.A = self.A + (Bn - self.B); self.B = Bn
            Bn = self.Bi * e; self.Ai = self.Ai + (Bn - self.Bi); self.Bi = Bn
        else:
            p = ab * self.beta**2 + 3; e3 = (3 * h).exp(); ep = (p * h).exp()
            self.A = self.A * e3 + (self.B + C / p) * (ep - e3) + C * (e3 - 1) / p
            self.B = self.B * ep + C * (ep - 1) / p
            self.Ai = self.Ai * e3 + self.Bi * (ep - e3); self.Bi = self.Bi * ep


def continued_barrier(beta, L):
    a0, b0 = rounding_barrier(beta)
    return Barrier(beta, a0, b0 + B0_arb(beta, L))


def ddefect_norm(sc, zeta, L):
    """Weighted norm of delta', with the tails (32)."""
    z = arb(zeta); c = 2 * z; br = F.grid_breaks(L, 240); G2 = arb(0)
    for a, b in zip(br[:-1], br[1:]):
        dd = F.ddefect_dy_on(sc, DIM, N, F.hull(a * a, b * b))
        sp = arb(F.up(2 * arb(b) * abs(dd)))
        G2 = G2 + sp**2 * ((z * b).tanh() - (z * a).tanh()) / z
    _, b1, b2 = ext_coeffs_arb(sc, L)
    a_, b_ = arb(b1), arb(2 * b2)
    G2 = G2 + 4 * (-c * arb(L)).exp() * (a_**2 / c + 2 * a_ * b_ / c**2 + 2 * b_**2 / c**3)
    return (z * G2).sqrt()


def run():
    Le, be = best_ext[1], best_ext[2]
    Lf, bf = best_fd[1], best_fd[2]
    bar = continued_barrier(be, Le); fdb = continued_barrier(bf, Lf)
    Z = [f0_arb(z, L) for _, L, z in best_der]; Zi = list(Z); Z0 = list(Z)
    do_lat = best_lat is not None
    if do_lat:
        Ll, bl, gl = best_lat[3], best_lat[4], best_lat[5]
        win = Barrier(bl, *rounding_barrier(bl))
        M = sum(DC[n] * arb(Ll)**(2 * n) for n in range(3)); Ia = arb(0)
    hist = []; steps = []
    for j in range(NSTEPS):
        sc = F.step_coeffs(DIM, N, cs[j], Ds[j], cs[j + 1], Ds[j + 1], ts[j], ts[j + 1])
        tmin, tmax = min(ts[j], ts[j + 1]), max(ts[j], ts[j + 1])
        h = arb(tmax) - arb(tmin); mu = arb(mu_exact_lo(tmin)); num = arb(tmax) if DIM == 0 else arb(1)
        cache = {}

        def mut_on(L):
            if L not in cache:
                cache[L] = sweep(sc, L, 'Q', None)
                if cache[L] <= 0:
                    raise RuntimeError('admissibility not certified (step %d, L=%s)' % (j, L))
            return cache[L]

        def C_ext(L, beta):
            C = sweep(sc, L, 'C', beta)
            dL, b1, b2 = ext_coeffs_arb(sc, L); eb = E1 * beta
            return arb(max(C, F.up(2 * (-arb(beta) * arb(L)).exp() * (dL + b1 / eb + b2 * (2 / eb)**2))))

        ab = num / (arb(mut_on(Le)) * mu); C = C_ext(Le, be); bar.step(C, ab, h)
        steps.append([float(ts[j]), float(ts[j + 1]), F.up(C), F.up(ab), mut_on(Le)])
        latv = None
        if not MU1:
            fdb.step(C if (Lf, bf) == (Le, be) else C_ext(Lf, bf), num / (arb(mut_on(Lf)) * mu), h)
            for i, (_, Ld, z) in enumerate(best_der):
                kap = num / (arb(mut_on(Ld)) * mu) * arb(z)**2 + (0 if DIM == 0 else arb(11) / 4)
                ek = (kap * h).exp()
                Z[i] = Z[i] * ek + ddefect_norm(sc, z, Ld) * (ek - 1) / kap; Zi[i] = Zi[i] * ek
        if do_lat:
            abl = num / (arb(mut_on(Ll)) * mu)
            win.step(arb(sweep(sc, Ll, 'C', bl)), abl, h)
            src = arb(max(F.up(num / arb(mut_on(Ll))), F.up(num / mu))) + sweep(sc, Ll, 'sup', None)
            M = M + h * src if DIM == 0 else M * (3 * h).exp() + src * ((3 * h).exp() - 1) / 3
            Ia = Ia + abl * h
            latv = M * (arb(gl)**2 * Ia).exp() / (arb(gl) * arb(Ll)).cosh()
        hist.append([float(ts[j + 1]), F.up(bar.A), None if latv is None else F.up(win.A), None if latv is None else F.up(latv)])
        if (j + 1) % (NSTEPS // 10) == 0:
            log("  step %4d/%d t=%.3f ext=%.3e der=%s  %.0fs" %
                (j + 1, NSTEPS, ts[j + 1], hist[-1][1], ' '.join('%.3e' % F.up(z) for z in Z), time.time() - T0))
    res = dict(ext=dict(L=float(Le), beta=float(be), bound=F.up(bar.A), B=F.up(bar.B),
                        B0=F.up(B0_arb(be, Le)), initial=F.up(bar.Ai)), fd=None, lat=None, der=[], history=hist, steps=steps)
    if not MU1:
        res['fd'] = dict(L=float(Lf), beta=float(bf), x0=X0, B0=F.up(B0_arb(bf, Lf)),
                         bound=F.up(2 * fdb.A + fdb.B * ((arb(bf) * X0).cosh() - 1)))
        res['der'] = [dict(L=float(L), zeta=float(z), bound=F.up(Z[i]), norm0=F.up(Z0[i]), initial=F.up(Zi[i]))
                      for i, (_, L, z) in enumerate(best_der)]
    if do_lat:
        res['lat'] = dict(L=float(Ll), beta=float(bl), gamma=float(gl), interior=hist[-1][2], lateral=hist[-1][3],
                          bound=hist[-1][2] + hist[-1][3])
    return res


def nonnegative(j):
    Q = F.step_coeffs(DIM, N, cs[j], Ds[j], cs[j + 1], Ds[j + 1], ts[j], ts[j + 1])['Q']
    mono = F._hermite_monomial(cs[j], Ds[j], cs[j + 1], Ds[j + 1], ts[j], ts[j + 1])
    h = float(ts[j + 1] - ts[j]); tau = F.hull(min(h, 0.0), max(h, 0.0)); sg = 1 if h > 0 else -1
    for n, q in enumerate(Q, start=1):
        c0, d0, a2, a3 = mono[n]
        if n > 1 and cs[j][n] == 0.0:
            q = sg * (d0 + tau * (a2 + tau * a3))
        if F.lo(q) < 0:
            return False
    return True


def rho_bracket():
    if not FINITE:
        return dict(rho='inf', coefficients_nonnegative=all(nonnegative(j) for j in range(NSTEPS)))
    jr = int(np.argmin([abs(t - t_rho) for t in ts]))
    Qn = F.Q_arb([arb(float(c)) for c in cs[jr]], N, arb(SHIFT(ts[jr])))
    grid = (round(0.001 * m, 3) for m in range(math.floor(990 * rho_f), math.ceil(1020 * rho_f)))
    hi = next((f for f in grid if F.up(F.horner(Qn, arb(f)**2)) < 0), None)
    lo_ = math.floor(998 * rho_f) / 1000
    for j in range(NSTEPS):
        sc = F.step_coeffs(DIM, N, cs[j], Ds[j], cs[j + 1], Ds[j + 1], ts[j], ts[j + 1])
        if sweep(sc, lo_, 'Q', None, nbox=96) <= 0:
            lo_ = None; break
    return dict(rho_lo=lo_, rho_hi=hi, t_at_boundary=float(t_rho))


res = run()
rb = {} if MU1 else rho_bracket()
out = dict(dim=DIM, N=N, nsteps=NSTEPS, mu1=MU1,
           float=dict(ext=best_ext[0], fd=best_fd[0], der=[v for v, _, _ in best_der],
                      lat=None if best_lat is None else best_lat[0], beta_curve=beta_curve, L_curve=L_curve),
           rho_float=(float(rho_f) if FINITE else 'inf'), **rb, **res,
           final_coeffs=[float(c) for c in cs[-1]], seconds=time.time() - T0)
fn = os.path.join(OUT, 'd%d_N%d%s.json' % (DIM, N, '_mu1' if MU1 else ''))
with open(fn, 'w') as fh:
    json.dump(out, fh, indent=1)
log("d=%d N=%d ext=%.4e fd=%s der=%s lat=%s %s %.0fs" %
    (DIM, N, out['ext']['bound'], out['fd'] and out['fd']['bound'], [d['bound'] for d in out['der']],
     out['lat'] and out['lat']['bound'], rb, out['seconds']))
