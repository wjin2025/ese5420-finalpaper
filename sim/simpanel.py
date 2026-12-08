"""Simulated panel with a known AUC (instructor's item 1).

A stationary panel of N stocks over D trading days with a weak linear signal and a common daily shock:

    x_itj = sqrt(kappa) * g_tj + sqrt(1 - kappa) * u_itj           (features; g = market part, u = stock part, both AR(1))
    z_it  = beta' x_it + sqrt(gamma) * c_t + sqrt(1 - gamma - |beta|^2) * e_it,   y_it = 1[z_it > 0]

c_t is the common next-day shock, shared by every stock on day t and independent of everything else, so it cannot be
predicted. gamma is its share of the label's latent variance (the pairwise correlation of the latent returns). There is
no drift and no temporal leakage by construction, so any optimism of a validation scheme comes from same-day dependence.

The true (population) AUC of any fitted model is known: it is computed on a fixed reference sample of independent rows,
with each row weighted by its true probability pi(x) = Phi(beta'x / sqrt(1 - |beta|^2)) instead of a sampled label
(this removes the label noise from the reference). For the oracle score beta'x the AUC is exactly
1/2 + (2/pi) * arcsin(|beta| / sqrt(2)), which checks the reference.
"""
import numpy as np
from scipy.stats import norm
from sklearn.base import BaseEstimator, TransformerMixin, ClassifierMixin
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from lightgbm import LGBMClassifier

SEED, K = 5420, 5
SIM = {
    'stocks': 60, 'days': 2500, 'days_per_year': 250,           # 10 development "years", about 150,000 stock-days
    'phi': [0.0, 0.0, 0.5, 0.5, 0.8, 0.8, 0.9, 0.9, 0.95, 0.95, 0.98, 0.98],   # persistence of the 12 features
    'kappa': 0.4,                                                 # market share of each feature's variance
    'beta_norm': 0.0555,                                          # oracle AUC 0.525
    'reference_rows': 1_000_000,
}
P = len(SIM['phi'])
BETA = np.zeros(P)
BETA[[0, 2, 4, 6, 8, 10]] = [1, -1, 1, 1, -1, 1]                   # weak signal spread over six features of all persistences
BETA *= SIM['beta_norm'] / np.linalg.norm(BETA)
ORACLE_AUC = 0.5 + 2 / np.pi * np.arcsin(SIM['beta_norm'] / np.sqrt(2))


def ar1(rng, shape, phi):
    """Stationary AR(1) series with unit variance along axis 0; phi has one value per last-axis column."""
    phi = np.asarray(phi)
    out = np.empty(shape)
    out[0] = rng.standard_normal(shape[1:])
    sd = np.sqrt(1 - phi ** 2)
    for t in range(1, shape[0]):
        out[t] = phi * out[t - 1] + sd * rng.standard_normal(shape[1:])
    return out


def simulate_panel(rng, gamma, days=None):
    """One development panel: X (rows = day-major, stock-minor), y, and the day of each row."""
    D, N, kappa = days or SIM['days'], SIM['stocks'], SIM['kappa']
    g = ar1(rng, (D, P), SIM['phi'])                               # market part of each feature, one value per day
    u = ar1(rng, (D, N, P), SIM['phi'])                            # stock part
    X = np.sqrt(kappa) * g[:, None, :] + np.sqrt(1 - kappa) * u
    c = rng.standard_normal(D)                                     # common next-day shock
    e = rng.standard_normal((D, N))
    z = X @ BETA + np.sqrt(gamma) * c[:, None] + np.sqrt(1 - gamma - BETA @ BETA) * e
    day = np.repeat(np.arange(D), N)
    return X.reshape(D * N, P), (z > 0).astype(float).ravel(), day


def reference_sample(seed=SEED + 99_999):
    """Independent rows from the stationary distribution of x, with their true probability of an up day."""
    r = np.random.default_rng(seed)
    X = r.standard_normal((SIM['reference_rows'], P))
    pi = norm.cdf(X @ BETA / np.sqrt(1 - BETA @ BETA))
    return X, pi


def population_auc(score, pi):
    """AUC over independent pairs of rows when row i is positive with probability pi_i (ties count one half)."""
    o = np.argsort(score, kind='mergesort')
    s, w1 = score[o], pi[o]
    w0 = 1 - w1
    block = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])
    pos, neg = np.add.reduceat(w1, block), np.add.reduceat(w0, block)
    below = np.cumsum(neg) - neg
    return float((pos * (below + 0.5 * neg)).sum() / (pos.sum() * neg.sum()))


def sim_folds(day, rng):
    """(train, validation) positions for the three schemes, built as in Step 5 of the notebook."""
    n, D = len(day), day.max() + 1
    fold_row = rng.permutation(n) % K                              # shuffled: rows at random
    fold_day = (rng.permutation(D) % K)[day]                       # date-grouped: whole days at random
    year = day // SIM['days_per_year']
    last = year.max()
    folds = {'shuffled': [(np.flatnonzero(fold_row != k), np.flatnonzero(fold_row == k)) for k in range(K)],
             'date_grouped': [(np.flatnonzero(fold_day != k), np.flatnonzero(fold_day == k)) for k in range(K)],
             'walk_forward': []}
    for v in range(last - K + 1, last + 1):                        # each of the last five years validated once
        first = v * SIM['days_per_year']
        folds['walk_forward'].append((np.flatnonzero(day < first - 1), np.flatnonzero(year == v)))   # one purged day
    return folds


# ---- the three models, with the frozen settings of the notebook ---------------------------------------------------------
class Clip(BaseEstimator, TransformerMixin):
    """Clip each feature to its 1st-99th percentile, learned on the training fold only."""
    def fit(self, X, y=None):
        self.lo_, self.hi_ = np.quantile(X, [0.01, 0.99], axis=0)
        return self

    def transform(self, X):
        return np.clip(X, self.lo_, self.hi_)


class NumpyMLP(ClassifierMixin, BaseEstimator):
    """The notebook's two-layer MLP (ReLU, logistic loss, Adam with L2 weight decay, PyTorch default initialisation),
    written in NumPy so that the simulation runs without PyTorch. Same width, epochs, batch size, learning rate, decay."""
    def __init__(self, hidden=32, epochs=10, batch_size=4096, lr=1e-3, weight_decay=1e-4, seed=SEED):
        self.hidden, self.epochs, self.batch_size, self.lr, self.weight_decay, self.seed = hidden, epochs, batch_size, lr, weight_decay, seed

    def _forward(self, X):
        W1, b1, W2, b2, W3, b3 = self.params_
        h1 = np.maximum(X @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        return h1, h2, (h2 @ W3 + b3)[:, 0]

    def fit(self, X, y):
        r = np.random.default_rng(self.seed)
        X, y = np.asarray(X, np.float32), np.asarray(y, np.float32)
        sizes = [X.shape[1], self.hidden, self.hidden, 1]
        self.params_ = []
        for a, b in zip(sizes[:-1], sizes[1:]):                    # nn.Linear default: U(-1/sqrt(fan_in), 1/sqrt(fan_in))
            bound = 1 / np.sqrt(a)
            self.params_ += [r.uniform(-bound, bound, (a, b)).astype(np.float32), r.uniform(-bound, bound, b).astype(np.float32)]
        m = [np.zeros_like(p) for p in self.params_]
        v = [np.zeros_like(p) for p in self.params_]
        step = 0
        for _ in range(self.epochs):
            for rows in np.array_split(r.permutation(len(X)), int(np.ceil(len(X) / self.batch_size))):
                xb, yb = X[rows], y[rows]
                h1, h2, logit = self._forward(xb)
                d = (1 / (1 + np.exp(-logit)) - yb)[:, None] / len(rows)      # d(mean BCE)/d(logit)
                W1, b1, W2, b2, W3, b3 = self.params_
                gW3, gb3 = h2.T @ d, d.sum(0)
                d2 = (d @ W3.T) * (h2 > 0)
                gW2, gb2 = h1.T @ d2, d2.sum(0)
                d1 = (d2 @ W2.T) * (h1 > 0)
                gW1, gb1 = xb.T @ d1, d1.sum(0)
                step += 1
                for i, gr in enumerate([gW1, gb1, gW2, gb2, gW3, gb3]):
                    gr = gr + self.weight_decay * self.params_[i]                 # Adam(weight_decay=...) adds L2 to the gradient
                    m[i] = 0.9 * m[i] + 0.1 * gr
                    v[i] = 0.999 * v[i] + 0.001 * gr * gr
                    mh, vh = m[i] / (1 - 0.9 ** step), v[i] / (1 - 0.999 ** step)
                    self.params_[i] -= (self.lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self._forward(np.asarray(X, np.float32))[2]))
        return np.column_stack([1 - p, p])


MODELS = {
    'logistic': lambda: make_pipeline(Clip(), StandardScaler(), LogisticRegression(C=1, max_iter=1000)),
    'lightgbm': lambda: LGBMClassifier(num_leaves=32, n_estimators=300, learning_rate=0.05, min_child_samples=200,
                                       subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                                       n_jobs=2, deterministic=True, force_row_wise=True, verbose=-1),
    'mlp': lambda: make_pipeline(Clip(), StandardScaler(), NumpyMLP(hidden=32)),
}
SCHEMES = ('shuffled', 'date_grouped', 'walk_forward')


def replicate(rep, gamma, models, ref):
    """One independent panel: for each model, the CV estimate of each scheme and the known AUC of the refit model."""
    rng = np.random.default_rng([SEED, rep])                     # same draws for every gamma: paired across gamma
    X, y, day = simulate_panel(rng, gamma)
    folds = sim_folds(day, rng)
    Xref, pi = ref
    rows = []
    for name in models:
        make = MODELS[name]
        true_auc = population_auc(make().fit(X, y).predict_proba(Xref)[:, 1], pi)
        row = {'rep': rep, 'gamma': gamma, 'model': name, 'true_auc': true_auc}
        for s in SCHEMES:
            row[f'cv_{s}'] = np.mean([roc_auc_score(y[va], make().fit(X[tr], y[tr]).predict_proba(X[va])[:, 1])
                                      for tr, va in folds[s]])
        rows.append(row)
    return rows
