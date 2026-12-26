![wasserstein-dro-doe](assets/banner.svg)

[![tests](https://github.com/lunganlungpg/wasserstein-dro-doe/actions/workflows/tests.yml/badge.svg)](https://github.com/lunganlungpg/wasserstein-dro-doe/actions/workflows/tests.yml)

Field errors are skewed, heavy-tailed and different from plot to plot, and a few past seasons show them only roughly. This package looks for the layout and the plot weights with the smallest *worst-case* error over all error distributions within a Wasserstein distance of what was observed. It also shows when this helps and when it cannot.

**[Try it in the browser](https://lunganlungpg.github.io/wasserstein-dro-doe/)** · [Maths](docs/methods.md)

![A learned layout, the effect of the radius, and the comparison with other methods](assets/robust.svg)

## Quick start

```bash
git clone https://github.com/lunganlungpg/wasserstein-dro-doe
cd wasserstein-dro-doe
pip install -e ".[dev]"
pytest
python examples/run.py      # rebuilds results/ and assets/
```

```python
import numpy as np
import robustdoe as R

rng = np.random.default_rng(0)
sd = np.ones(16)
sd[[2, 9]] = 4  # two bad plots, unknown to us
past = sd * rng.standard_t(3, size=(10, 16))  # residuals of ten earlier seasons

S = R.moment(past)
radius, _ = R.choose_radius(past, rng.permutation(np.repeat(range(3), 5).tolist() + [-1]))
d = R.optimise(S, counts=[5, 5, 4], radius=radius)  # 14 of the 16 plots are used
print(d.treatment)  # -1: left out
print(round(d.risk.value, 2), f"gap {d.risk.gap:.1e}")  # guaranteed worst mean squared error
print(d.risk.weights.shape)  # estimates of the differences = weights @ yields

print(R.worst_sd(past.ravel(), radius=0.5) - past.std())  # 0.5, whatever the design
```

## What came out

Average squared error in 100 simulated fields with 24 plots, four of them three times as variable, in % of plain means in a random layout:

| Past seasons, errors | Observed moment trusted | Ledoit–Wolf shrinkage | Wasserstein ball | Truth known |
| --- | ---: | ---: | ---: | ---: |
| 5, normal | 83 | 86 | **86** | 27 |
| 5, heavy tails | 89 | 92 | **90** | 37 |
| 5, skewed | 90 | 93 | **91** | 34 |
| 10, normal | 66 | 72 | **69** | 28 |
| 10, heavy tails | 77 | 83 | **80** | 37 |
| 10, skewed | 77 | 85 | **79** | 34 |
| 20, normal | 75 | 52 | **53** | 28 |
| 20, heavy tails | 96 | 70 | **65** | 37 |
| 20, skewed | 95 | 77 | **66** | 34 |
| 5, heavy tails, 4 plots left out | 85 | 86 | **84** | 31 |
| 10, heavy tails, 4 plots left out | 71 | 65 | **66** | 32 |
| 20, heavy tails, 4 plots left out | 112 | 52 | **55** | 32 |

- **If all plots are alike, a robust design is the ordinary design.** For independent errors from one distribution the worst case multiplies every variance by the same number. Skewness and heavy tails do not change the best layout. This is proved in [the methods](docs/methods.md) and is a limit of the whole idea.
- **It helps when plots differ and are known only roughly.** Then the radius protects against plots that looked calm by luck. With 20 seasons on 24 plots, trusting the observed moment gained a quarter for normal errors and almost nothing for heavy-tailed or skewed ones, and did harm when plots could be left out. The robust design saved a third or more in all four cases.
- **Simple shrinkage is nearly as good.** Ledoit–Wolf shrinkage was equal within the noise of the simulation for normal errors, and somewhat worse for skewed errors with 10 or 20 seasons. The ball adds a guarantee: the reported worst case holds for every distribution within the radius.
- **Five seasons are too few to optimise the layout.** A random layout with robust weights was then as good as the optimised one, at 81 to 89 %.
- **The best radius is large,** about 1 to 3 times the total observed spread. A small radius is worse than plain means.
- **For heavy tails the estimator matters more than the design.** With independent $t_3$ errors Huber's estimator had 55 % of the squared error of means, with 5 % outliers 30 %. The best number of control plots changed only between 16 and 24 of about 60 plots.

```mermaid
flowchart LR
  E[Residuals of past seasons] --> S[Second moment S]
  E --> R[Radius, leaving out seasons]
  S --> B[Ball of distributions]
  R --> B
  B --> L[Layout by exchange]
  L --> F[Frank-Wolfe: least favourable moment]
  F --> W[Weights and guaranteed worst case]
```

## Limits

- The method needs residuals of the same plots from several seasons. These are rare. Uniformity trials, yield maps and long-term trials are sources.
- It assumes that plots which were variable stay variable.
- Weights that differ from plot to plot give up part of the protection of randomisation. Draw the labels of the treatments at random, and report plain means as well.
- `optimise` finds a local optimum of a quick criterion. The worst case reported for the result is exact.
- The guarantee is about the squared error of linear unbiased estimators. Medians and Huber's estimator are not covered by it.

## References

- Gelbrich, M. (1990). On a formula for the L² Wasserstein metric between measures on Euclidean and Hilbert spaces. *Mathematische Nachrichten* 147, 185–203.
- Huber, P. J. (1964). Robust estimation of a location parameter. *Annals of Mathematical Statistics* 35, 73–101.
- Kuhn, D., Mohajerin Esfahani, P., Nguyen, V. A. and Shafieezadeh-Abadeh, S. (2019). Wasserstein distributionally robust optimization: theory and applications in machine learning. *INFORMS TutORials in Operations Research*, 130–166.
- Ledoit, O. and Wolf, M. (2004). A well-conditioned estimator for large-dimensional covariance matrices. *Journal of Multivariate Analysis* 88, 365–411.
- Mohajerin Esfahani, P. and Kuhn, D. (2018). Data-driven distributionally robust optimization using the Wasserstein metric. *Mathematical Programming* 171, 115–166.
- Nguyen, V. A., Shafieezadeh-Abadeh, S., Kuhn, D. and Mohajerin Esfahani, P. (2023). Bridging Bayesian and minimax mean square error estimation via Wasserstein distributionally robust optimization. *Mathematics of Operations Research* 48, 1–37.

MIT licence. To cite, see [CITATION.cff](CITATION.cff).
