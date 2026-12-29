"""Bounded extremum seeking (ES): sampling from a model through its values alone.

Companion code to A. Scheinker, "Gradient-Free Sampling from Generative Models via
Stochastic Bounded Extremum Seeking", ICLR 2027 (arXiv:2610.04568).

    from bounded_es import bounded_es
    x, info = bounded_es(J, x0, t0=0.0, t1=4.0, omega=1000)

J(x, t) receives the chains as an array of shape (n, d) and returns n numbers.
bounded_es_examples.ipynb has worked examples.
"""
import numpy as np


def _grid(d, t0, t1, omega, ratios, steps_per_period):
    """Dither frequencies and time step, shared by the sampler and its reference."""
    r = np.linspace(1.0, 1.75, d) if ratios is None else np.asarray(ratios, dtype=float)
    w = omega * r                                            # one frequency per coordinate
    n_steps = int(np.ceil((t1 - t0) * steps_per_period * w.max() / (2 * np.pi)))
    return w, (t1 - t0) / n_steps, n_steps


def bounded_es(J, x0, t0, t1, omega, k=1.0, alpha=1.0, f=None, g=np.sqrt(2.0),
               ratios=None, steps_per_period=10, seed=0, record_every=None):
    """Bounded extremum seeking sampler (Algorithm 1 of the paper), for n chains at once.

    J(x, t)  -> n numbers, one per chain. This is the only way the model is used:
                the sampler never asks for a gradient.
    x0       : array (n, d), the starting points of the n chains.
    t0, t1   : start and end time.
    omega    : base dither frequency; coordinate i is dithered at omega * ratios[i].
    k, alpha : gains; their product sets the strength of the drift that emerges.
    f(x, t)  -> array (n, d), a base drift (default: none).
    g        : diffusion coefficient, a number or a function of t.
    ratios   : d distinct numbers (default: evenly spaced in [1, 1.75]).
    steps_per_period : time steps per period of the fastest dither (10 or more).
    record_every     : also keep the chains every so many steps.

    Returns the chains at t1 and a dict with the number of steps (one evaluation
    of J per chain and step), the step size, and the recorded times and positions.
    """
    x = np.array(x0, dtype=float)
    n, d = x.shape
    w, dt, n_steps = _grid(d, t0, t1, omega, ratios, steps_per_period)
    g_of = g if callable(g) else (lambda t: g)
    rng = np.random.default_rng(seed)
    times, path = [], []
    for m in range(n_steps):
        t = t0 + m * dt
        if record_every and m % record_every == 0:
            times.append(t)
            path.append(x.copy())
        J_m = np.asarray(J(x, t), dtype=float)               # the one call to the model
        g_t = g_of(t)
        drift = g_t * np.sqrt(alpha * w) * np.cos(w * t + k * J_m[:, None])
        if f is not None:
            drift = drift + f(x, t)
        x = x + drift * dt + g_t * np.sqrt(dt) * rng.standard_normal((n, d))
    times.append(t1)
    path.append(x.copy())
    return x, {"steps": n_steps, "dt": dt, "t": np.array(times), "path": np.array(path)}


def averaged_sde(grad_J, x0, t0, t1, omega, k=1.0, alpha=1.0, f=None, g=np.sqrt(2.0),
                 ratios=None, steps_per_period=10, seed=0, record_every=None):
    """The limit that bounded ES follows as omega grows (Theorem 1 of the paper):

        dX = [ f - (k alpha / 2) g^2 grad J ] dt + g dW

    integrated with the same steps and, for the same seed, the same noise as
    bounded_es. It needs the gradient of J, and is here only to check the sampler.
    """
    x = np.array(x0, dtype=float)
    n, d = x.shape
    _, dt, n_steps = _grid(d, t0, t1, omega, ratios, steps_per_period)
    g_of = g if callable(g) else (lambda t: g)
    rng = np.random.default_rng(seed)
    times, path = [], []
    for m in range(n_steps):
        t = t0 + m * dt
        if record_every and m % record_every == 0:
            times.append(t)
            path.append(x.copy())
        g_t = g_of(t)
        drift = -(k * alpha / 2) * g_t ** 2 * grad_J(x, t)
        if f is not None:
            drift = drift + f(x, t)
        x = x + drift * dt + g_t * np.sqrt(dt) * rng.standard_normal((n, d))
    times.append(t1)
    path.append(x.copy())
    return x, {"steps": n_steps, "dt": dt, "t": np.array(times), "path": np.array(path)}


def log_density_from_score(score, n_nodes=16, base=None):
    """A scalar to evaluate for a model that returns only a score (the paper's line-integral surrogate).

    score(x, t) -> array (m, d). Returns a function (x, t) -> n numbers,

        integral over u in [0, 1] of < score(base + u (x - base), t), x - base > du,

    computed with n_nodes Gauss-Legendre nodes, so one value costs n_nodes score
    evaluations per chain. When the score is the gradient of log p_t, this is
    log p_t(x) - log p_t(base); otherwise it is biased. base defaults to the origin.
    """
    nodes, weights = np.polynomial.legendre.leggauss(n_nodes)
    nodes, weights = 0.5 * (nodes + 1.0), 0.5 * weights      # the rule on [0, 1]

    def log_p_hat(x, t):
        x = np.asarray(x, dtype=float)
        start = np.zeros(x.shape[1]) if base is None else np.asarray(base, dtype=float)
        step = x - start
        points = (start + nodes[:, None, None] * step).reshape(-1, x.shape[1])
        s = np.asarray(score(points, t), dtype=float).reshape(n_nodes, *x.shape)
        return np.einsum("q,qnd,nd->n", weights, s, step)

    return log_p_hat
