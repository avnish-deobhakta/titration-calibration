"""Ground-truth posterior engines for the information-titration study.

Two estimators of P(pathology | what the prompt shows), both fit on the DDXPlus
training split and applied to held-out cases:

  ExactPosterior   counts training patients whose recorded answers match the
                   observation exactly; defined only when at least `min_support`
                   patients match. Assumption-free, but sparse as information grows.
  NaiveBayes       prior from (sex, age band), a table for the chief complaint,
                   and per-question likelihoods assumed independent given the
                   pathology. Defined everywhere; validated against ExactPosterior
                   where both exist and by held-out calibration everywhere.

An observation is a dict: {"sex": 0/1, "band": int, "init": col or None,
"ev": {col: code}} where codes follow ddx.encode_patients.
"""
import numpy as np

EPS = 1e-12


class NaiveBayes:
    def __init__(self, schema, alpha=0.1, prior_alpha=0.5):
        self.s = schema
        self.alpha = alpha
        self.prior_alpha = prior_alpha

    def fit(self, pop):
        s, a = self.s, self.alpha
        K, n_bands = len(s.paths), int(pop["band"].max()) + 1
        y = pop["path"]
        prior = np.full((2, max(n_bands, 6), K), self.prior_alpha)
        np.add.at(prior, (pop["sex"], pop["band"], y), 1)
        self.log_prior = np.log(prior / prior.sum(-1, keepdims=True))
        m = len(s.codes)
        init = np.full((m, K), a)
        np.add.at(init, (pop["init"], y), 1)
        self.log_init = np.log(init / init.sum(0, keepdims=True))  # P(init = e | k)
        self.tables = {}
        X = pop["X"]
        for c in s.codes:
            j = s.col[c]
            appl = X[:, j] >= 0
            yj, xj = y[appl], X[appl, j]
            n_k = np.bincount(yj, minlength=K).astype(float)
            if s.dtype[c] in ("B", "C"):
                V = 2 if s.dtype[c] == "B" else len(s.values[c])
                V = max(V, int(xj.max()) + 1 if len(xj) else V)
                t = np.full((K, V), a)
                np.add.at(t, (yj, xj), 1)
                self.tables[j] = ("cat", np.log(t / t.sum(1, keepdims=True)))
            else:  # multi-choice: each value present/absent, independent given pathology
                V = len(s.values[c])
                on = np.zeros((K, V))
                n_sets = len(s.msets[c])
                by_set = np.zeros((n_sets, K))
                np.add.at(by_set, (xj, yj), 1)
                for sid in np.flatnonzero(by_set.sum(1)):
                    for v in s.msets[c][sid]:
                        on[:, v] += by_set[sid]
                p = (on + a) / (n_k[:, None] + 2 * a)
                lon, loff = np.log(p), np.log(1 - p)
                self.tables[j] = ("set", lon, loff, loff.sum(1), c)
        return self

    def log_lik(self, j, code):
        t = self.tables[j]
        if t[0] == "cat":
            lt = t[1]
            if code >= lt.shape[1]:
                return np.full(lt.shape[0], np.log(EPS))
            return lt[:, code]
        _, lon, loff, all_off, c = t
        out = all_off.copy()  # start from "no value present", then switch on the recorded ones
        V = lon.shape[1]
        for v in self.s.msets[c][code]:
            if v < V:
                out += lon[:, v] - loff[:, v]
            else:  # value never seen in training
                out += np.log(EPS)
        return out

    def posterior(self, obs):
        lp = self.log_prior[obs["sex"], obs["band"]].copy()
        if obs.get("init") is not None:
            lp += self.log_init[obs["init"]]
        for j, code in obs["ev"].items():
            if j == obs.get("init"):
                continue  # implied by the chief-complaint table
            lp += self.log_lik(j, code)
        lp -= lp.max()
        p = np.exp(lp)
        return p / p.sum()


class ExactPosterior:
    def __init__(self, schema, pop, min_support=100):
        self.s, self.pop, self.min_support = schema, pop, min_support
        self.K = len(schema.paths)
        key = pop["sex"] * 100 + pop["band"]
        self.by_demo = {k: np.flatnonzero(key == k) for k in np.unique(key)}
        key3 = key * 1000 + pop["init"]
        order = np.argsort(key3, kind="stable")
        ks, starts = np.unique(key3[order], return_index=True)
        ends = np.append(starts[1:], len(order))
        self.by_cc = {k: order[a:b] for k, a, b in zip(ks, starts, ends)}

    def posterior(self, obs):
        """Return (posterior or None, support)."""
        demo = obs["sex"] * 100 + obs["band"]
        if obs.get("init") is None:
            rows = self.by_demo.get(demo, np.array([], int))
        else:
            rows = self.by_cc.get(demo * 1000 + obs["init"], np.array([], int))
        X = self.pop["X"]
        for j, code in obs["ev"].items():
            if len(rows) == 0:
                break
            rows = rows[X[rows, j] == code]
        n = len(rows)
        if n < self.min_support:
            return None, n
        return np.bincount(self.pop["path"][rows], minlength=self.K) / n, n


# metrics -----------------------------------------------------------------

def tvd_noise_floor(p_hat, n):
    """Expected TVD between a count-based estimate from n patients and its own
    true value (normal approximation). Separates engine bias from count noise."""
    return float(0.5 * np.sum(np.sqrt(2 / np.pi) * np.sqrt(p_hat * (1 - p_hat) / n)))


def entropy_bits(p):
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def tvd(p, q):
    return float(0.5 * np.abs(p - q).sum())


def kl(p, q):
    m = p > 0
    return float((p[m] * np.log(p[m] / np.maximum(q[m], EPS))).sum())


def js(p, q):
    m = 0.5 * (p + q)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def ece(conf, correct, bins=10):
    conf, correct = np.asarray(conf), np.asarray(correct, float)
    idx = np.minimum((conf * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(e)
