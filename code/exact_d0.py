"""Closed form (35) of the d = 0 flow at k = 0; writes results/exact_d0.json."""
import json, os
import mpmath as mp
import frgcert as F

mp.mp.dps = 30
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results')
LAM = mp.mpf(F.LAMBDA)


def cbrt(x):
    return mp.sign(x) * mp.cbrt(abs(x))


def W_start(y):
    y = abs(y); d = mp.sqrt(9 * y * y + (2 * (1 + LAM**2))**3); f = cbrt(3 * y + d) + cbrt(3 * y - d)
    return y * f - f**2 / 2 - f**4 / 24 - LAM**2 * f**2 / 2


def W(k, J):
    s2 = LAM**2 - k**2; r = (1 + LAM**2) / (1 + k**2)
    g = lambda y: mp.exp(W_start(y) - (y - J)**2 / (2 * s2))
    half = 14 * mp.sqrt(s2 * r); pts = mp.linspace(J * r - half, J * r + half, 33)
    m0, m1, m2 = (mp.quad(lambda y, p=p: y**p * g(y), pts) for p in range(3))
    mean = m1 / m0; var = m2 / m0 - mean**2
    return mp.log(m0 / mp.sqrt(2 * mp.pi * s2)), (mean - J) / s2, var / s2**2 - 1 / s2


def Gamma(k, phi):
    J = phi * (1 + k**2)
    while True:
        w, w1, w2 = W(k, J)
        step = (w1 - phi) / w2
        if abs(step) < mp.mpf(10)**-18:
            return J * phi - w - k**2 * phi**2 / 2
        J -= step


if __name__ == '__main__':
    ref = json.load(open(os.path.join(R, 'reference.json')))['d0']
    g0 = Gamma(mp.mpf(0), mp.mpf(0)); g1 = Gamma(mp.mpf(0), mp.mpf(1))
    out = dict(G0=mp.nstr(g0, 20), G01=mp.nstr(g1 - g0, 20),
               diff_G0=float(abs(g0 - ref['G0'])), diff_G01=float(abs(g1 - g0 - ref['G01'])))
    print(out)
    json.dump(out, open(os.path.join(R, 'exact_d0.json'), 'w'), indent=1)
