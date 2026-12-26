# Methods

## The ball

Let $\hat P$ be the observed distribution of the error vector $\varepsilon \in \mathbb R^n$ of the plots, with second moment $S = E_{\hat P}[\varepsilon\varepsilon^\top]$. The *Wasserstein-2 distance* of $P$ and $\hat P$ is the smallest root mean squared shift that turns one into the other. A robust design minimises the worst risk over all $P$ with $W_2(P, \hat P) \le \rho$.

**Worst case of a squared error.** An estimator $C y$ of the contrasts $L\beta$ that is unbiased, $C X = L$, has the total squared error $E[\varepsilon^\top A \varepsilon]$ with $A = C^\top C$. For $\gamma > \lambda_{\max}(A)$ let $T = \gamma(\gamma I - A)^{-1}$. If $\gamma$ satisfies

$$\sum_i \left( \frac{a_i}{\gamma - a_i} \right)^2 v_i^\top S v_i = \rho^2 ,$$

with the eigenvalues $a_i$ and eigenvectors $v_i$ of $A$, then the map $\varepsilon \mapsto T\varepsilon$ moves $\hat P$ by exactly $\rho$ and gives the largest value, $\mathrm{tr}(A\thinspace  T S T)$. If $S$ has no spread in the direction of the largest eigenvalue, the equation may have no solution; then the unused part of $\rho^2$ is added there.

Two consequences:

- **Only $S$ matters.** Skewness and heavy tails of $\hat P$ do not change the worst case of a squared error. They matter because they make $S$ hard to learn from few seasons.
- For a single contrast with weights $a$ the worst case is $\bigl(\sqrt{a^\top S a} + \rho \lVert a \rVert\bigr)^2$. The second term is smallest if the weights are spread evenly over many plots. The radius works against trusting a few plots that looked calm.

## Independent, identical errors

If the errors of the plots are independent draws from one unknown distribution $F$, and the ball is around the observed $\hat F$, then the largest standard deviation is $\hat\sigma + \rho$: stretch the sample around its mean by the factor $1 + \rho/\hat\sigma$. It cannot be larger, since the standard deviation of a difference is at most the sum of the standard deviations, for any coupling. The covariance of a linear estimator is $\sigma^2 C C^\top$, so every criterion that grows with the variance is multiplied by the same number for all designs.

**The best design does not depend on $\rho$ and not on the shape of $\hat F$.** A robust design is only different if the plots are not alike.

## The best estimator for a layout

$$\min_{C X = L} \ \max_{W_2(P, \hat P) \le \rho} E_P \lVert C \varepsilon \rVert^2 \thickspace =\thickspace  \max_{\Sigma \in \mathcal B} \ \min_{C X = L} \mathrm{tr}(C \Sigma C^\top), \qquad \mathcal B = \lbrace \Sigma : d(\Sigma, S) \le \rho\rbrace ,$$

with the distance of Gelbrich (1990),

$$d(\Sigma, S)^2 = \mathrm{tr}\thinspace \Sigma + \mathrm{tr}\thinspace S - 2\thinspace \mathrm{tr}\bigl(S^{1/2} \Sigma S^{1/2}\bigr)^{1/2} .$$

The order can be exchanged because the objective is convex in $C$ and linear in $\Sigma$, and $\mathcal B$ is convex and compact. The inner minimum is generalised least squares for $\Sigma$. So the robust estimator is generalised least squares for the *least favourable* $\Sigma$. The Frank–Wolfe method finds it: at the current $\Sigma$ compute $C$, find the worst case for this $C$ (above), and move towards it. The difference between the worst case of $C$ and the value at $\Sigma$ bounds the error, and is reported as `gap` (Nguyen et al. 2023 use the same idea for mean squared error estimation).

As $\rho \to \infty$ the estimator tends to plain means, as $\rho \to 0$ to generalised least squares with $S$.

## The layout

$\Sigma_\rho = \bigl(S^{1/2} + \tfrac{\rho}{\sqrt n} I\bigr)^2$ lies on the border of the ball and spreads the uncertainty equally. `optimise` exchanges the treatments of two plots, or of a plot and an empty one, as long as

$$\mathrm{tr}\bigl[ L\thinspace (X^\top \Sigma_\rho^{-1} X)^{-1} L^\top \bigr]$$

falls. With `exact=True` a second round uses the worst-case error itself. This is much slower and rarely changes the layout. The reported risk is always the exact worst case.

## The radius

`choose_radius` leaves out one season at a time, computes the weights from the others for a layout that was not optimised with the data, and measures the squared error in the season left out. Layouts optimised with the same seasons would make the past look too good.

**Season effects.** `moment` removes the mean of each season. Contrasts have weights that add up to zero, so they do not depend on it. A common effect of average size is put back to keep $S$ invertible, and it cancels in every contrast.

## Checks

- The worst case is reached by a second moment at distance $\rho$ and not exceeded by 300 random ones, also for singular $S$; closed form for one contrast.
- The transport map applied to a skewed sample gives the predicted value.
- The estimator is unbiased, and neither plain means nor generalised least squares nor 50 random neighbours have a smaller worst case. The gap is below 0.2 %.
- Both limits of the radius.
- Independent errors: the stretched sample has standard deviation $\hat\sigma + \rho$ and lies at distance $\rho$; 200 random shifts do not exceed it.
- For six plots and two treatments the layouts are compared with all possible ones.
- Shifts of whole seasons do not change the moment.
