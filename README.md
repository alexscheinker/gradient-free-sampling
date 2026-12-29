# gradient-free-sampling
Sampling from generative models through their values alone, with no gradients: a short NumPy implementation of bounded extremum seeking (ES) and a notebook of examples. Code for the ICLR 2027 paper *Gradient-Free Sampling from Generative Models via Stochastic Bounded Extremum Seeking*.

[Paper (arXiv)](https://arxiv.org/abs/2610.04568) · [Project page](https://alexscheinker.github.io/gradientfree.html) · [Example notebook](bounded_es_examples.ipynb) · [Open the notebook in Colab](https://colab.research.google.com/github/alexscheinker/gradient-free-sampling/blob/main/bounded_es_examples.ipynb)

<p align="center">
  <img src="bounded_es_three_samplers.gif" width="460" alt="Animation of chains driven by bounded extremum seeking: they sample an energy model, run a reverse-time diffusion and follow a flow-matching model, using only function values">
  <br>
  <em>One law, three samplers. Each chain is given values of a function and nothing else.</em>
</p>

## Overview

Bounded ES moves every coordinate of a chain with noise plus a fast cosine dither whose phase is shifted by the value of a function $`J`$:

```math
dx_i=\Big[f_i+g\sqrt{\alpha\,\omega_i}\,\cos\big(\omega_i t+k\,J(x,t)\big)\Big]\,dt+g\,dW_i,\qquad \omega_i=\omega\,r_i .
```

As $`\omega`$ grows, the chains follow the stochastic differential equation

```math
d\bar x=\Big[f-\tfrac{k\alpha}{2}\,g^2\,\nabla J(\bar x,t)\Big]\,dt+g\,dW
```

driven by the same noise (Theorem 1 of the paper). The gradient appears in the limit, and nothing in the sampler computes it: the model is evaluated once per step, whatever the dimension. Choosing $`f`$, $`g`$, $`k`$, $`\alpha`$ and $`J`$ gives Langevin sampling of an energy model, the reverse-time SDE of a diffusion model, or a sampler that follows a target as it moves.

## Files

| File | What it is |
|:---|:---|
| `bounded_es.py` | The sampler (Algorithm 1 of the paper), a reference integrator of the limit equation for checks, and a helper for models that return only a score or a velocity. 116 lines, NumPy only. |
| `bounded_es_examples.ipynb` | The examples below, saved with their outputs. It carries its own copy of the three functions, so it also runs by itself, for instance in Colab. |

## Quick start

```python
import numpy as np
from bounded_es import bounded_es

def J(x, t):                                  # your model: n points in, n numbers out
    return 0.5 * (x ** 2).sum(axis=1)         # here, the energy of a standard normal

x0 = 3.0 * np.random.default_rng(0).standard_normal((500, 2))
x, info = bounded_es(J, x0, t0=0.0, t1=5.0, omega=1000)     # f = 0, g = sqrt(2), k = alpha = 1: Langevin
print(info["steps"], "evaluations of J per chain; spread of the samples:", round(float(x.std()), 2))
# 13927 evaluations of J per chain; spread of the samples: 1.02
```

`J` receives all the chains at once, as an array of shape `(n, d)`, and returns `n` numbers. That call is the sampler's only contact with the model.

## Examples in the notebook

Every example checks bounded ES against a twin: the limit equation integrated with the exact gradient and the same noise. The numbers are from the saved run.

| | The model returns | What the notebook shows |
|:---:|:---|:---|
| 1 | an energy: the four-mode Gaussian mixture of the paper's synthetic testbed | Langevin sampling from energy values. Each chain ends a median 0.059 mode widths from its twin, and the largest gap along the run falls with slope −0.48 against $`\omega`$ (theory: −1/2). A gain $`k=\lambda`$ samples $`p^{\lambda}`$. |
| 2 | an energy that changes in time | Chains find a target and follow it once round a circle. Lag and spread match the limit equation (0.491 against 0.485, and 0.497 against 0.500, at $`k=1`$). Too much gain for the frequency leaves chains behind: 15 of 100 at $`k=8`$, $`\omega=1000`$, none at $`\omega=4000`$. |
| 3 | the log-density of a diffusion model (two moons) | The reverse-time SDE from values of $`\log p_t`$. Chains end a median 0.033 from their twins, a third of the width of the data. |
| 4 | the velocity of a flow-matching model (eight modes on a ring) | A diffusion with the flow's marginals, from velocity values through a line integral of the score. 185 of 200 chains end in the same mode as their twin, the other 15 in a neighbouring mode. |

## Using your own model

Write `J(x, t)` around your model and pass it to `bounded_es`.

- **An energy-based model.** `J` is the energy. The defaults (`f=None`, `g=sqrt(2)`, `k=alpha=1`) give Langevin sampling of $`e^{-E}`$.
- **A diffusion model that returns a log-density** (a normalizing flow, an energy-parameterized diffusion model). Use `J = -log p` at forward time $`T-\tau`$, the base drift `f` equal to minus the forward drift, `g` equal to the forward diffusion coefficient, `k=1` and `alpha=2`. A constant added to $`\log p`$ drops out, so the log-density may be unnormalized.
- **A score, noise-prediction or velocity network**, which returns no scalar. `log_density_from_score` builds one from a line integral of the score. Each value then costs several network evaluations (16 in the notebook), and it is exact only when the learned score is the gradient of something.

Section 5 of the notebook has PyTorch templates for each case. They are templates and were not run against trained networks.

## Settings and cost

- **Step.** The time step resolves the fastest dither, with at least 10 steps per period. One step costs one evaluation of `J` per chain.
- **Frequency.** The gap to the limit equation closes like $`\omega^{-1/2}`$ at best, while the number of evaluations grows in proportion to $`\omega`$.
- **Gains.** The product $`k\alpha`$ sets the strength of the drift and, for a fixed energy, the temperature of the samples.
- **Scale of J.** $`J`$ sits inside a cosine. One dither swing, about $`g\sqrt{\alpha/\omega_i}`$ per coordinate, should change $`k\,J`$ by less than about a radian. Too much gain for the frequency loses the signal.
- **Dimension.** The dither frequencies must differ between coordinates, and the frequency needed grows at least in proportion to the dimension (Appendix C of the paper).

The paper does not claim to beat gradient-based samplers where gradients are available: bounded ES takes many small steps, and in pixel space it is not competitive with well-tuned backpropagation at practical evaluation budgets. It is for settings where backpropagation is unavailable: a simulator, a black-box scoring function, a compiled inference engine or a model behind an API; a target that drifts in time; the latent space of a frozen encoder–decoder.

## Requirements

Python 3 with NumPy and Matplotlib, and Jupyter for the notebook:

```
pip install -r requirements.txt
```

Tested with Python 3.13, NumPy 2.5 and Matplotlib 3.11. The notebook runs in about half a minute on two CPU cores.

## Citation

If you use this code or build on bounded ES sampling, please cite:

```bibtex
@inproceedings{scheinker2027gradientfree,
  title={Gradient-Free Sampling from Generative Models via Stochastic Bounded Extremum Seeking},
  author={Alexander Scheinker},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027},
  eprint={2610.04568},
  archivePrefix={arXiv},
  primaryClass={stat.ML},
  url={https://arxiv.org/abs/2610.04568}
}
```

## License

MIT. See [LICENSE](LICENSE).
