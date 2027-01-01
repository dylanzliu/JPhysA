"""Writes numbers.tex and the tables to src/."""
import json, math, os, glob
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
R = os.path.join(ROOT, 'results'); SRC = os.path.join(ROOT, 'src')
ref = json.load(open(os.path.join(R, 'reference.json')))
rs = json.load(open(os.path.join(R, 'rho_scan.json')))
ex = json.load(open(os.path.join(R, 'exact_d0.json')))
cert = {}
for fn in glob.glob(os.path.join(R, 'cert', 'd*_N*.json')):
    cert[os.path.basename(fn)[:-5]] = json.load(open(fn))


def sci_up(x, d=2):
    if x == 0:
        return '$0$'
    e = math.floor(math.log10(abs(x)))
    m = math.ceil(x / 10**(e - d + 1) - 1e-9) * 10**(-d + 1)
    if m >= 10:
        m /= 10; e += 1
    return r'$%.*f\times10^{%d}$' % (d - 1, m, e)


def sci(x, d=2):
    e = math.floor(math.log10(abs(x))); m = x / 10**e
    if round(m, d - 1) >= 10:
        m /= 10; e += 1
    return r'$%.*f\times10^{%d}$' % (d - 1, m, e)


def initial(x):
    return '$<10^{-12}$' if x < 1e-12 else sci_up(x)


def ratio(x):
    if x < 10:
        return '%.2f' % x
    if x < 100:
        return '%.1f' % x
    return '%d' % round(x)


def up_sig(x, d=2):
    e = math.floor(math.log10(abs(x)))
    return math.ceil(x / 10**(e - d + 1) - 1e-9) * 10**(e - d + 1)


def ref_err(dim, N):
    tr = ref['trunc']['d%d_N%d' % (dim, N)][-1]
    if dim == 0:
        return abs(tr[1] - ref['d0']['G0']), abs(tr[2] - ref['d0']['G01'])
    return abs(tr[1] - ref['d3']['u0']), abs(tr[2] - ref['d3']['u01'])


def decomposition(c):
    st = c['steps']; S = max(max(a, b) for a, b, *_ in st) if c['dim'] == 3 else None
    ini = c['ext']['initial']
    inj = sum(abs(b - a) * C for a, b, C, ab, mu in st)
    if c['dim'] == 0:
        return ini, inj, 0.0, c['ext']['bound'] - ini - inj
    amp = sum(abs(b - a) * C * math.exp(3 * (S - b)) for a, b, C, ab, mu in st)
    return ini, inj, amp - inj, c['ext']['bound'] - ini - amp


macros = {}
lines = []
rows = []
ratios0 = {}; share0 = {}
for N in range(2, 8):
    c = cert.get('d0_N%d' % N)
    if c is None:
        continue
    e0, _ = ref_err(0, N)
    b = c['ext']['bound']; ratios0[N] = b / e0
    ini, inj, _, dif = decomposition(c); share0[N] = ini / b
    lat = sci_up(c['lat']['bound']) if c['lat'] else '---'
    Lx = c['ext']['L']
    rows.append('%d & %s & %s & %s & %s & %s & %s & %s & %.2f & %.2f \\\\' %
                (N, sci(e0), sci_up(b), ratio(b / e0), initial(ini), sci_up(inj), sci_up(dif), lat, c['ext']['beta'], Lx))
tab = r"""\begin{table}[h]
\centering
\caption{Zero dimensions, $\lambda=1$, $\Lambda=4$, $k_0=0$: error relative to the
numerical reference at $k=0$, $\varphi=0$, the certificate of Theorem~\ref{thm:main} for
the continuation at $|\varphi|=L$ (Proposition~\ref{prop:cont}), and their ratio. The
certificate is split into the contribution of the initial error of the continuation,
$B_0(e^{\beta^2\int_0^S\bar a\,ds}-1)$, the defect injected along the flow,
$\int_0^SC\,ds$, and the diffusive growth of that defect. For $N\ge4$ the window
certificate of Proposition~\ref{prop:lateral} is also given. The barrier width $\beta$ and
the window $L$ minimise the certificate: $\beta$ on a grid of spacing $0.25$, $L$ on
fourteen values between $0.55\rho_N$ and $0.98\rho_N$; for $N=2,3$, where
$\rho_N=\infty$, $L=14$. Moving $\beta$ by $\pm0.5$ from the optimum changes the
certificate by \BetaSensitivity\ in either dimension. Certificates are upper bounds in ball
arithmetic, rounded up.}
\label{tab:d0}
\small\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.12}
\begin{tabular}{cccccccccc}
\hline\hline
$N$ & ref.\ error & certificate & ratio & initial & defect & diffusion & Prop.~\ref{prop:lateral} & $\beta$ & $L$ \\
\hline
""" + '\n'.join(rows) + r"""
\hline\hline
\end{tabular}
\end{table}
"""
open(os.path.join(SRC, 'tab_d0.tex'), 'w').write(tab)
macros['RatioDzeroNtwo'] = '%.1f' % (math.ceil(ratios0[2] * 10) / 10)
macros['RatioDzeroNthree'] = '%.1f' % (math.ceil(ratios0[3] * 10) / 10)
macros['InitialShareNfour'] = '%.1f' % (math.ceil(1000 * share0[4]) / 10)
macros['InitialShareMax'] = '%d' % math.ceil(100 * max(share0.values()))
macros['RatioDzeroRange'] = '%d' % math.ceil(max(ratios0[n] for n in range(2, 6) if n in ratios0))
lats = [cert['d0_N%d' % N]['lat']['bound'] for N in (5, 6, 7) if 'd0_N%d' % N in cert]
if lats:
    macros['LatDzeroRange'] = 'between %s and %s' % (sci_up(min(lats)), sci_up(max(lats)))
for N, name in ((4, 'four'), (5, 'five'), (6, 'six'), (7, 'seven')):
    if 'd0_N%d' % N in cert:
        macros['CertDzeroN' + name] = sci_up(cert['d0_N%d' % N]['ext']['bound'])

def rho_rows(dim, Ns):
    r = []; k = []
    for N in Ns:
        c = cert['d%d_N%d' % (dim, N)]
        if c.get('rho') == 'inf':
            assert c['coefficients_nonnegative']
            r.append(r'$\infty$'); k.append('---')
        else:
            r.append('$[%.3f,\\,%.3f]$' % (c['rho_lo'], c['rho_hi'])); k.append('%.2f' % c['t_at_boundary'])
    pad = [''] * (6 - len(r))
    return ' & '.join(r + pad), ' & '.join(k + pad)


r0, k0 = rho_rows(0, range(2, 8)); r3, k3 = rho_rows(3, range(2, 6))
tab = r"""\begin{table}[h]
\centering
\caption{Certified admissible radius of the vertex expansions in $d=0$
($\lambda=1$, $\Lambda=4$) and for the flow of section~\ref{sec:d3} in $d=3$: positivity of
$\tilde\Gamma_k''+R_k$ in $d=0$ and of $1+\tilde u''$ in $d=3$ is proved on
$|\varphi|\le\rho_-$ and $|x|\le\rho_-$ along the whole flow, and a sign change at
$\rho_+$ is exhibited at the scale shown, where positivity is first lost.}
\label{tab:rho}
\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.12}
\begin{tabular}{llcccccc}
\hline\hline
 & $N$ & 2 & 3 & 4 & 5 & 6 & 7 \\
\hline
$d=0$ & $[\rho_-,\rho_+]$ & """ + r0 + r""" \\
 & $k$ at the boundary & """ + k0 + r""" \\
$d=3$ & $[\rho_-,\rho_+]$ & """ + r3 + r""" \\
 & $s$ at the boundary & """ + k3 + r""" \\
\hline\hline
\end{tabular}
\end{table}
"""
open(os.path.join(SRC, 'tab_rho.tex'), 'w').write(tab)
vals = {}
for key, d in rs.items():
    if key == 'resolution':
        continue
    for N, (r, k) in d.items():
        if r is not None and int(N) <= 7:
            vals.setdefault(int(N), []).append(r)
spread = max(max(v) - min(v) for v in vals.values())
macros['RhoScanRange'] = 'up to %.1f' % (math.ceil(spread * 10) / 10)
res = max(abs(a[0] - b[0]) for a, b in rs['resolution'].values())
macros['RhoResolution'] = r'$%s$' % ('5\\times10^{-4}' if res < 5e-4 else '%.0e' % res)

rows = []; ratios3 = {}; mu1f = []; ini3 = []; latgap = []
for N in range(2, 6):
    c = cert.get('d3_N%d' % N)
    if c is None:
        continue
    e0, _ = ref_err(3, N)
    b = c['ext']['bound']; ratios3[N] = b / e0
    ini, inj, amp, dif = decomposition(c); ini3.append(ini)
    rows.append('%d & %s & %s & %s & %s & %s & %s & %s & %.2f & %.2f \\\\' %
                (N, sci(e0), sci_up(b), ratio(b / e0), initial(ini), sci_up(inj), sci_up(amp), sci_up(dif), c['ext']['beta'], c['ext']['L']))
    c1 = cert.get('d3_N%d_mu1' % N)
    if c1:
        mu1f.append(c1['ext']['bound'] / b)
    if N in (4, 5) and c['lat']:
        macros['LatDthreeN' + {4: 'four', 5: 'five'}[N]] = sci_up(c['lat']['bound'])
    if N in (4, 5):
        nm = {4: 'four', 5: 'five'}[N]
        macros['RhoDthreeN' + nm] = '$[%.3f,\\,%.3f]$' % (c['rho_lo'], c['rho_hi'])
        macros['RhoScaleDthreeN' + nm] = '%.2f' % c['t_at_boundary']
tab = r"""\begin{table}[h]
\centering
\caption{Three dimensions, $|\Delta t|=1.2$: error relative to the numerical
reference at $x=0$ and the certificate for the continuation at $|x|=L$, with
$\bar a_s=1/(\tilde\mu_s\mu_s)$ and $\mu_s$ from \eqref{eq:mud3}. The certificate is split
into the contribution of the initial error of the continuation,
$B_0e^{3S}(e^{\beta^2\int_0^S\bar a\,ds}-1)$, the defect injected along the flow,
$\int_0^SC\,ds$, its amplification by the scaling term, $\int_0^S(e^{3(S-s)}-1)C\,ds$, and
its diffusive growth. Parameters are chosen as in table~\ref{tab:d0}, with $L=10$ for
$N=2,3$.}
\label{tab:d3}
\small\setlength{\tabcolsep}{3pt}\renewcommand{\arraystretch}{1.12}
\begin{tabular}{cccccccccc}
\hline\hline
$N$ & ref.\ error & certificate & ratio & initial & defect & scaling & diffusion & $\beta$ & $L$ \\
\hline
""" + '\n'.join(rows) + r"""
\hline\hline
\end{tabular}
\end{table}
"""
open(os.path.join(SRC, 'tab_d3.tex'), 'w').write(tab)
macros['RatioDthreeNtwo'] = '%.1f' % (math.ceil(ratios3[2] * 10) / 10)
macros['InitialDthreeMax'] = sci_up(max(ini3), 1)
macros['RatioDthreeRange'] = '%d' % math.ceil(max(ratios3.values()))
if mu1f:
    macros['MuOneFactor'] = '%.0f to %.0f' % (min(mu1f), max(mu1f))

c = cert.get('d3_N2')
if c:
    h = np.array([[t, a] for t, a, *_ in c['history']])
    S = h[-1, 0]; ih = np.argmin(abs(h[:, 0] - S / 2))
    rate = math.log(h[-1, 1] / h[ih, 1]) / (S - h[ih, 0])
    macros['RateDthree'] = '%.2f' % rate
    macros['RateExcess'] = '%.2f' % (rate - 3)
    macros['BetaDthreeNtwo'] = '%.2f' % c['ext']['beta']
    last = c['steps'][-1]
    macros['AbarBetaEnd'] = '%.2f' % (last[3] * c['ext']['beta']**2)
    sec = [ab * c['ext']['beta']**2 for a, b, C, ab, mu in c['steps'] if a >= S / 2]
    macros['AbarBetaMean'] = '%.2f' % np.mean(sec)
    i = np.argmin(abs(h[:, 0] - 1.1))
    macros['LocalRateEnd'] = '%.2f' % (math.log(h[i + 10, 1] / h[i - 10, 1]) / (h[i + 10, 0] - h[i - 10, 0]))

from reference import dmat


def ref_dnorm(dim, c, d, xmax):
    x, du = DREF[dim]
    co = c['final_coeffs']; L = d['L']; z = d['zeta']
    p1 = lambda t: sum(co[n] * 2 * n * t**(2 * n - 1) for n in range(1, len(co)))
    p2 = lambda t: sum(co[n] * 2 * n * (2 * n - 1) * t**(2 * n - 2) for n in range(1, len(co)))
    ax = np.abs(x)
    dut = np.where(ax <= L, p1(ax), p1(L) + p2(L) * (ax - L)) * np.sign(x)
    m = ax <= xmax + 1e-9
    w = 0.5 * z / np.cosh(z * x[m])**2
    return math.sqrt(np.trapezoid((dut[m] - du[m])**2 * w, x[m]))


DREF = {}
for dim in (0, 3):
    x = np.array(ref['d%d' % dim]['wide']['x']); DREF[dim] = (x, dmat(x, 1) @ np.array(ref['d%d' % dim]['wide']['prof']))
XMAX = {0: (7.0, 7.8), 3: (6.0, 6.8)}
rows = []; fo = []; tails = []; derr = {}; zr = {2.0: [], 4.0: []}; zn = {2.0: [], 4.0: []}
for dim, Ns in ((0, range(2, 8)), (3, range(2, 6))):
    for N in Ns:
        c = cert['d%d_N%d' % (dim, N)]
        e0, e1 = ref_err(dim, N)
        if dim == 3:
            fo.append(e1 / e0)
        b = c['fd']['bound']; der = {d['zeta']: d for d in c['der']}
        d = der[3.0]; tn = ref_dnorm(dim, c, d, XMAX[dim][0])
        for dd in der.values():
            v = ref_dnorm(dim, c, dd, XMAX[dim][0])
            if dd is d:
                tails.append(ref_dnorm(dim, c, dd, XMAX[dim][1]) / v - 1)
            if dd is not d:
                zr[dd['zeta']].append(dd['bound'] / d['bound']); zn[dd['zeta']].append(v / tn)
        derr[(dim, N)] = d['bound'] / tn
        rows.append('%d & %d & %s & %s & %s & %s & %s & %s & %s \\\\' %
                    (dim, N, sci(e1), sci_up(b), ratio(b / e1), sci(tn), sci_up(d['bound']), ratio(d['bound'] / tn), initial(d['initial'])))
tab = r"""\begin{table}[h]
\centering
\caption{Field-dependent part of the error at the end of the flow. Left:
$|e(x)-e(0)|$ at $x=1$ relative to the numerical reference, against the certificate
\eqref{eq:fdbound}, with $\beta$ and $L$ chosen to minimise it. Right: $\|e'\|_\zeta$ in the
normalised weight \eqref{eq:weight} with $\zeta=3$ for every entry, against the certificate
of Proposition~\ref{prop:energy}, with $L$ chosen to minimise it. Both certificates and the
reference norms are for the continuation of Proposition~\ref{prop:cont}; the reference norms
are integrated over $|\varphi|\le7$ in $d=0$ and $|x|\le6$ in $d=3$. The last column is the
contribution of the initial norm $\|e'(0)\|_\zeta$ to the certificate.}
\label{tab:deriv}
\small\setlength{\tabcolsep}{4pt}\renewcommand{\arraystretch}{1.12}
\begin{tabular}{ccccccccc}
\hline\hline
 & & \multicolumn{3}{c}{$|e(1)-e(0)|$} & \multicolumn{4}{c}{$\|e'\|_\zeta$, $\zeta=3$} \\
$d$ & $N$ & reference & certificate & ratio & reference & certificate & ratio & initial \\
\hline
""" + '\n'.join(rows) + r"""
\hline\hline
\end{tabular}
\end{table}
"""
open(os.path.join(SRC, 'tab_deriv.tex'), 'w').write(tab)
macros['FdOverOriginMin'] = '%.1f' % (math.floor(min(fo) * 10) / 10)
macros['FdOverOriginMax'] = '%.1f' % (math.floor(max(fo) * 10) / 10)


def span(v):
    a, b = min(v), max(v); q = lambda t: 10**(math.floor(math.log10(t)) - 1)
    f = lambda t, u: ('%.*f' % (max(0, -math.floor(math.log10(u) + 1e-9)), t))
    return 'between %s and %s' % (f(math.floor(a / q(a)) * q(a), q(a)), f(math.ceil(b / q(b)) * q(b), q(b)))


keys = [(dim, N) for dim, Ns in ((0, range(2, 8)), (3, range(2, 6))) for N in Ns]
high = [i for i, k in enumerate(keys) if k[1] >= 4]
macros['ZetaTwoNorm'] = span(zn[2.0]); macros['ZetaTwoCert'] = span(zr[2.0])
macros['ZetaFourNorm'] = span([1 / v for v in zn[4.0]]); macros['ZetaFourCert'] = span([1 / zr[4.0][i] for i in high])
macros['DerRatioDzero'] = '%d' % math.ceil(max(derr[(0, N)] for N in range(2, 7)))
macros['NormTail'] = sci_up(max(map(abs, tails)), 1)

cv = ref['d0']['conv']
macros['RefDzeroConvStep'] = sci(cv['step'], 1); macros['RefDzeroConvGrid'] = sci(cv['grid'], 1)
macros['RefDzeroConvDomain'] = sci(max(cv['domain'], 1e-16), 1)
macros['RefDzeroExact'] = sci_up(max(ex['diff_G0'], ex['diff_G01']), 1)
macros['RefDzeroMinGtwo'] = '%.6f' % ref['d0']['min_G2_along_flow']
cv = ref['d3']['conv']
macros['RefDthreeConvStep'] = sci(cv['step'], 1); macros['RefDthreeConvGrid'] = sci(cv['grid'], 1)
macros['RefDthreeConvDomain'] = sci(max(cv['domain'], 1e-16), 1)
import frgcert as F
xm = []; xpeak = {}
for N in range(2, 6):
    c = cert.get('d3_N%d' % N)
    if c is None:
        continue
    ts, cs, Ds = F.trajectory(3, N, c['nsteps'])
    L = c['ext']['L']; be = c['ext']['beta']
    x = np.linspace(0, L, 4001); y = x * x
    for j in (len(ts) // 4, len(ts) // 2, 3 * len(ts) // 4):
        Q = F.Q_float(cs[j], N, 1.0); sv = F.series_inverse(Q, N)
        dl = np.abs(1 / np.polyval(Q[::-1], y) - np.polyval(sv[::-1], y))
        xm.append(x[np.argmax(dl / np.cosh(be * x))])
        xpeak.setdefault(N, []).append(xm[-1])
macros['XpeakDthreeNtwo'] = '%.1f' % np.median(xpeak[2])
macros['XpeakDthreeNfive'] = '%.1f' % np.median(xpeak[5])
sens = []
for key, c in cert.items():
    if key.endswith('_mu1'):
        continue
    bc = dict((round(b, 2), v) for b, v in c['float']['beta_curve'])
    b0 = round(c['ext']['beta'], 2); v0 = bc[b0]
    for db in (-0.5, 0.5):
        if round(b0 + db, 2) in bc:
            sens.append(bc[round(b0 + db, 2)] / v0 - 1)
macros['BetaSensitivity'] = 'at most %d per cent' % math.ceil(100 * max(sens))

with open(os.path.join(SRC, 'numbers.tex'), 'w') as fh:
    for k in sorted(macros):
        fh.write('\\newcommand{\\%s}{%s}\n' % (k, macros[k]))
