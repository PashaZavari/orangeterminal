# Orange Score Standard — Specification 1.0.0

## 1. Purpose

The Orange Score is a deterministic mapping from the complete RDE Regime Probability Engine output to a scalar in \([0,100]\). Fifty is deliberately neutral. Higher values indicate a more favorable combination of expected direction, downside resilience, volatility conditions, and historically oriented Zeta–Möbius structure.

The score is **not** a probability that price will rise.

## 2. Horizon normalization

At horizon \(h\), define the expected move scale

\[
M_h = \widehat\sigma_h\sqrt{h/252},
\]

where \(\widehat\sigma_h\) is the probability-weighted annualized volatility forecast.

The default score horizons are \(H=\{5,20,60,100\}\) trading days with weights

\[
w=(0.15,0.35,0.30,0.20).
\]

Unavailable horizons are omitted and the remaining weights are renormalized.

## 3. Direction component

Let \(\bar R_h\) be expected simple return and \(p_h^+=P(R_h>0)\) under model-evidence weights. Define

\[
d_h=0.55\tanh\left(\frac{\bar R_h}{M_h}\right)
+0.45(2p_h^+-1).
\]

Then

\[
S_D = 50+50\sum_h w_h d_h.
\]

This is clipped to \([0,100]\).

## 4. Downside resilience

For a Gaussian return with standard deviation \(M_h\), the 10% quantile and 10% expected shortfall are approximately

\[
q_{0.10}^{(G)}=-1.2815516M_h,
\qquad
ES_{0.10}^{(G)}=-1.7549833M_h.
\]

For model quantile \(q_h\) and expected shortfall \(e_h\), define

\[
a_h=\frac{q_h-q_{0.10}^{(G)}}{M_h},
\qquad
b_h=\frac{e_h-ES_{0.10}^{(G)}}{M_h}.
\]

The downside component is

\[
S_R=50+50\sum_h w_h\left[
\frac12\tanh(a_h)+\frac12\tanh(b_h)
\right].
\]

Thus a Gaussian volatility-scaled downside distribution is approximately neutral; thinner downside tails score above 50 and heavier downside tails below 50.

## 5. Volatility health

Let \(z_V\) be the current robustly standardized log-volatility state. Only positive stress is directly penalized:

\[
z_V^+=\max(z_V,0).
\]

Let

\[
G_V=\sum_h w_h\log\frac{\widehat\sigma_h}{\widehat\sigma_0}.
\]

Then

\[
S_V=50+50\left[
-0.65\tanh\left(\frac{z_V^+}{2}\right)
-0.35\tanh\left(\frac{G_V}{0.25}\right)
\right].
\]

Low realized volatility is not automatically rewarded; elevated stress and projected volatility expansion are penalized.

## 6. Zeta–Möbius structure

The sign of the raw Zeta–Möbius state is not assumed to be universally bullish or bearish. Its orientation is estimated for each asset from the historical correlation

\[
\rho_Z=\operatorname{Corr}(Z_t,\log P_{t+20}-\log P_t),
\]

using winsorized historical observations.

Define

\[
o=\operatorname{sign}(\rho_Z),
\qquad
c=\min\left(\frac{|\rho_Z|}{0.30},1\right).
\]

For the 20-day ZM forecast \(\bar Z_{20}\), current value \(Z_0\), robust scale \(s_Z\), and probability \(p_Z\) that the oriented future ZM state is positive,

\[
u_Z=
0.40\tanh\left(\frac{o\bar Z_{20}}{s_Z}\right)
+0.30\tanh\left(\frac{o(\bar Z_{20}-Z_0)}{s_Z}\right)
+0.30(2p_Z-1).
\]

Then

\[
S_Z=50+50c\,u_Z.
\]

When historical evidence gives little relationship between the ZM state and future returns, \(c\approx0\) and the structural component automatically shrinks toward 50.

## 7. Raw health score

\[
S_{raw}=0.35S_D+0.25S_R+0.20S_V+0.20S_Z.
\]

## 8. Forecast-confidence shrinkage

Let \(D\in[0,100]\) be the trajectory-disagreement score. Define

\[
C=1-D/100,
\]

and

\[
m_C=0.35+0.65C.
\]

Rather than declaring uncertainty unhealthy, the score is shrunk toward neutral:

\[
S_C=50+m_C(S_{raw}-50).
\]

## 9. Manifold anomaly penalty

Let \(p_M\) be the percentile of current nearest-manifold distance relative to historical nearest-neighbor distances. No penalty is applied through the 80th percentile. Above it,

\[
A=15\,\mathrm{clip}\left(\frac{p_M-0.80}{0.20},0,1\right).
\]

If the manifold diagnostic is unavailable, \(A=0\) and the missing diagnostic is exposed separately.

## 10. Orange Score

\[
\boxed{
\text{Orange Score}=\mathrm{clip}(S_C-A,0,100)
}
\]

Classification:

- 80–100: **Strong**
- 60–79: **Healthy**
- 40–59: **Mixed**
- 20–39: **Weak**
- 0–19: **Critical**

## 11. Versioning rule

Any mathematical change to Sections 2–10 requires a specification-version change. Software optimizations that preserve the mapping do not.
