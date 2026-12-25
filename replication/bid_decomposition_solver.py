"""Independent implementation of the projected benchmark (Online Appendix, Section OA.10).

Nine bid ticks (0..8, tick 0.025), budgets 0..16 ticks, one fully endogenous rival (eta = 1),
hard scores a + 4s (ticks), uniform ties, no reserve, first or critical price,
D_s(m) = 0.12 + 0.13 s + 0.35 m, uniform KL reference on affordable ticks,
P belief nodes, M time cells with at most one arrival (prob v = 1 - exp(-H/M)).
"""
import numpy as np

TICK = 0.025
NA = 9          # bids 0..8
NB = 17         # budgets 0..16
NZ = 10         # marks: 0 = loss/abstain, 1+c = win with payment c ticks (c = 0..8)


def primitives(rule):
    """w[s,a,r,m], pay[s,a,r,m] (ticks), D[s,m]."""
    w = np.zeros((2, NA, 2, NA))
    pay = np.zeros((2, NA, 2, NA), dtype=int)
    for s in range(2):
        for a in range(1, NA):
            for r in range(2):
                for m in range(NA):
                    if m == 0:
                        w[s, a, r, m] = 1.0
                        pay[s, a, r, m] = a if rule == 'first' else 0
                        continue
                    A, B = a + 4 * s, m + 4 * r
                    w[s, a, r, m] = 1.0 if A > B else (0.5 if A == B else 0.0)
                    pay[s, a, r, m] = a if rule == 'first' else max(0, m + 4 * r - 4 * s)
    D = np.array([[0.12 + 0.13 * s + 0.35 * m * TICK for m in range(NA)] for s in range(2)])
    return w, pay, D


class Market:
    def __init__(self, rule, H=1.0, eps=0.12, M=24, P=41, b0=16, ref='uniform'):
        self.rule, self.H, self.eps, self.M, self.P, self.b0 = rule, H, eps, M, P, b0
        self.v = 1 - np.exp(-H / M)
        self.p = np.linspace(0, 1, P)
        self.w, self.pay, self.D = primitives(rule)
        # reference rho[b, a]
        rho = np.zeros((NB, NA))
        for b in range(NB):
            k = min(b, 8)
            if ref == 'uniform':
                rho[b, :k + 1] = 1.0
            else:  # Gaussian G0 centred at 0.10, sd 0.05 (OR1 Sec. 4)
                for a in range(k + 1):
                    rho[b, a] = np.exp(-((a * TICK - 0.10) ** 2) / (2 * 0.05 ** 2))
            rho[b] /= rho[b].sum()
        self.rho = rho

    # ---------- per-cell kernels given rival law q[r,m] ----------
    def cell(self, q):
        w, pay, D = self.w, self.pay, self.D
        # mark likelihoods ell[s,a,z], reward R[s,a], expected payment E[s,a] (money), gross
        ell = np.zeros((2, NA, NZ))
        R = np.zeros((2, NA)); EP = np.zeros((2, NA)); GR = np.zeros((2, NA))
        for s in range(2):
            ell[s, 0, 0] = 1.0
            for a in range(1, NA):
                pw = q * w[s, a]                       # [r,m]
                ell[s, a, 0] = 1 - pw.sum()
                for r in range(2):
                    for m in range(NA):
                        if pw[r, m] > 0:
                            ell[s, a, 1 + pay[s, a, r, m]] += pw[r, m]
                GR[s, a] = (pw * D[s][None, :]).sum()
                EP[s, a] = (pw * pay[s, a] * TICK).sum()
                R[s, a] = GR[s, a] - EP[s, a]
        return ell, R, EP, GR

    def interp(self, x):
        """indices and upper weights for linear interpolation on the node grid."""
        P = self.P
        y = np.clip(x, 0, 1) * (P - 1)
        i = np.minimum(np.floor(y).astype(int), P - 2)
        t = y - i
        return i, t

    def posts(self, ell):
        """u[p,a,z] mark probs and posterior interpolation (i,t)[p,a,z]."""
        p = self.p[:, None, None]
        u = (1 - p) * ell[0][None] + p * ell[1][None]
        with np.errstate(invalid='ignore', divide='ignore'):
            pp = np.where(u > 0, p * ell[1][None] / u, 0.0)
        i, t = self.interp(pp)
        return u, i, t

    def KV(self, V, u, i, t, a):
        """(K^a V)(b,p) for all b (rows) given V[b,p]; entries with a > b are garbage (masked later)."""
        out = np.zeros((NB, self.P))
        bidx = np.arange(NB)
        for z in range(NZ):
            uz = u[:, a, z]
            if not np.any(uz > 0):
                continue
            c = 0 if z == 0 else z - 1
            nb = np.clip(bidx - c, 0, NB - 1)
            iz, tz = i[:, a, z], t[:, a, z]
            val = (1 - tz)[None, :] * V[nb][:, iz] + tz[None, :] * V[nb][:, iz + 1]
            out += uz[None, :] * val
        return out

    # ---------- backward pass ----------
    def backward(self, q, monetary=False):
        M, P, eps = self.M, self.P, self.eps
        V = np.zeros((NB, P))
        self.pol = [None] * M
        self.cache = [None] * M
        self.Vnext = [None] * M
        ps = self.p
        for j in reversed(range(M)):
            ell, R, EP, GR = self.cell(q[j])
            u, i, t = self.posts(ell)
            C = np.full((NB, P, NA), -np.inf)
            for a in range(NA):
                Rp = (1 - ps) * R[0, a] + ps * R[1, a]
                if a == 0:
                    Ka = V.copy()
                else:
                    Ka = self.KV(V, u, i, t, a)
                for b in range(a, NB):
                    C[b, :, a] = Rp + Ka[b]
            if monetary:
                Hv = C.max(axis=2)
                pol = (C == Hv[:, :, None]).astype(float)
                pol /= pol.sum(axis=2, keepdims=True)
            else:
                lr = np.where(np.isfinite(C), C / eps + np.log(np.where(self.rho[:, None, :] > 0, self.rho[:, None, :], 1)), -np.inf)
                mx = lr.max(axis=2, keepdims=True)
                ex = np.exp(lr - mx)
                Z = ex.sum(axis=2, keepdims=True)
                pol = ex / Z
                Hv = eps * (mx[:, :, 0] + np.log(Z[:, :, 0]))
            self.pol[j] = pol
            self.cache[j] = (ell, R, EP, GR, u, i, t, C)
            self.Vnext[j] = V.copy()
            V = (1 - self.v) * V + self.v * Hv
        self.V0 = V
        return V

    # ---------- forward pass ----------
    def forward(self, mu0, pols=None):
        M, P, v = self.M, self.P, self.v
        pols = self.pol if pols is None else pols
        mu = mu0.copy()
        qhat = np.zeros((M, 2, NA))
        prof = gross = spend = kl = 0.0
        ps = self.p
        for j in range(M):
            ell, R, EP, GR, u, i, t, C = self.cache[j]
            pol = pols[j]
            mua = mu[:, :, None] * pol                # [b,p,a]
            qhat[j, 0] = ((1 - ps)[None, :, None] * mua).sum(axis=(0, 1))
            qhat[j, 1] = (ps[None, :, None] * mua).sum(axis=(0, 1))
            for a in range(NA):
                w0, w1 = (1 - ps), ps
                prof += v * (mua[:, :, a] * (w0 * R[0, a] + w1 * R[1, a])[None, :]).sum()
                gross += v * (mua[:, :, a] * (w0 * GR[0, a] + w1 * GR[1, a])[None, :]).sum()
                spend += v * (mua[:, :, a] * (w0 * EP[0, a] + w1 * EP[1, a])[None, :]).sum()
            with np.errstate(divide='ignore', invalid='ignore'):
                lk = np.where(pol > 0, pol * (np.log(pol) - np.log(np.where(self.rho[:, None, :] > 0, self.rho[:, None, :], 1))), 0.0)
            kl += v * (mu * lk.sum(axis=2)).sum()
            new = (1 - v) * mu
            for a in range(NA):
                m_a = v * mua[:, :, a]
                if a == 0:
                    new += m_a
                    continue
                for z in range(NZ):
                    uz = u[:, a, z]
                    if not np.any(uz > 0):
                        continue
                    c = 0 if z == 0 else z - 1
                    mass = m_a * uz[None, :]           # [b,p]
                    iz, tz = i[:, a, z], t[:, a, z]
                    for b in range(a, NB):
                        mb = mass[b]
                        if not mb.any():
                            continue
                        np.add.at(new[b - c], iz, mb * (1 - tz))
                        np.add.at(new[b - c], iz + 1, mb * tz)
            mu = new
        self.muT = mu
        return qhat, dict(profit=prof, gross=gross, spend=spend, kl=kl)

    def initial(self, disclosed=False):
        mu0 = np.zeros((NB, self.P))
        if disclosed:
            mu0[self.b0, 0] = 0.5; mu0[self.b0, -1] = 0.5
        else:
            mu0[self.b0, (self.P - 1) // 2] = 1.0
        return mu0

    def solve(self, disclosed=False, tol=2e-8, maxit=400, verbose=False):
        q = np.full((self.M, 2, NA), 0.5 / NA)
        mu0 = self.initial(disclosed)
        for it in range(maxit):
            self.backward(q)
            qhat, acc = self.forward(mu0)
            res = 0.5 * np.abs(qhat - q).sum(axis=(1, 2)).max()
            if verbose:
                print(it, res)
            if res < tol:
                self.q = q
                return q, acc, res, it
            q = 0.5 * (q + qhat)
        raise RuntimeError('no convergence')

    def best_response_value(self, q, disclosed=False):
        """Monetary best response against q (deterministic max)."""
        saved = (self.pol, self.cache, self.Vnext)
        self.backward(q, monetary=True)
        _, acc = self.forward(self.initial(disclosed))
        self.pol, self.cache, self.Vnext = saved
        return acc['profit']


if __name__ == '__main__':
    import time
    for rule in ('first', 'critical'):
        t0 = time.time()
        mk = Market(rule)
        q, acc, res, it = mk.solve()
        br = mk.best_response_value(q)
        print(rule, 'profit %.6f gross %.6f spend %.6f BR %.6f res %.1e it %d (%.1fs)'
              % (acc['profit'], acc['gross'], acc['spend'], br, res, it, time.time() - t0))
