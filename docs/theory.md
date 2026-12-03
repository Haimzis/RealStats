# The statistics behind RealStats

This page explains what RealStats guarantees, under which conditions, and where each condition
is handled in the code. It summarizes the finite-sample analysis of RealStats in the accompanying
theory manuscript; theorem, lemma and remark numbers follow it. Every number quoted here is
reproduced by the test suite (`tests/test_guarantees.py`, `tests/test_diagnostics.py`) or by
`reproducibility/heldout_calibration.py`.

**Contents**
1. [The test RealStats performs](#1-the-test-realstats-performs)
2. [Four quantities govern validity and power](#2-four-quantities-govern-validity-and-power)
3. [Guarantees](#3-guarantees)
4. [Design rules, and where they live in the code](#4-design-rules-and-where-they-live-in-the-code)
5. [Selecting statistics without spoiling the calibration](#5-selecting-statistics-without-spoiling-the-calibration)
6. [Empirical p-values: exact ECDF, ties, binning, conformal](#6-empirical-p-values-exact-ecdf-ties-binning-conformal)
7. [Randomized statistics and noise seeding](#7-randomized-statistics-and-noise-seeding)
8. [Checking a deployment domain](#8-checking-a-deployment-domain)
9. [Numbers to remember](#9-numbers-to-remember)

---

## 1. The test RealStats performs

RealStats tests the null hypothesis *the image is real* without using fake images for
calibration. Given scalar statistics $s_1,\dots,s_M$ and $n$ real **reference** images
$X_1,\dots,X_n$, each statistic is calibrated by its empirical CDF and turned into a two-sided
empirical p-value,

$$
\hat F_j(t)=\frac1n\sum_{i=1}^n \mathbf 1\{s_j(X_i)\le t\},\qquad
\hat p_j(x)=2\min\bigl\{\hat F_j(s_j(x)),\,1-\hat F_j(s_j(x))\bigr\}.
$$

A group $I$ of $K=|I|$ statistics is selected, their p-values are aggregated into one score
$\hat P(x)=A\bigl((\hat p_j(x))_{j\in I}\bigr)$, and the image is declared fake if
$\hat P(x)\le\alpha$. The two aggregation rules of RealStats are

$$
\hat P_{\min}=1-\bigl(1-\min_j\hat p_j\bigr)^K\quad\text{(minimum-}p\text{)},\qquad
\hat P_{\mathrm{St}}=\Phi\Bigl(K^{-1/2}\sum_j\Phi^{-1}(\hat p_j)\Bigr)\quad\text{(Stouffer)}.
$$

With exact CDFs, independent statistics, and the same real-image distribution at calibration and
at deployment, $\hat P(X)$ is uniform on real images and the rule is an exact level-$\alpha$ test.
The analysis asks what happens when none of these holds exactly.

**Notation.** $P_0$ is the distribution of the reference (calibration) real images, $P_1$ that of
real images at deployment, and $Q$ that of fake images. $p_j$ (without hat) is the *oracle*
p-value computed with the true CDF $F_j$ of $s_j$ under $P_0$.

## 2. Four quantities govern validity and power

| Quantity | Meaning | Controlled by |
|---|---|---|
| **ECDF error** | $\hat F_j$ is estimated from $n$ images | reference-set size $n$ |
| **Dependence** $\gamma_{\rm dep}$ | excess of small oracle scores, $\sup_a \bigl(P_0\{A(p(X))\le a\}-a\bigr)_+$ | selecting nearly independent statistics; minimum-$p$ |
| **Real shift** $\gamma_{\rm shift}$ | $d_{\rm TV}$ between the laws of $p(X)$ under $P_1$ and $P_0$ | calibrating on images like the deployment ones |
| **Separation** | how often fakes fall in the tails of the statistics | choosing statistics that see the fakes |

The first three add to the type-I error; the fourth governs power. Two refinements matter in
practice:

* the shift term only needs the selected **p-values** to match, not the images; and only through
  the **rejection region**: $\gamma_{\rm shift}$ can be replaced by $P_1(B)-P_0(B)$ for the single
  event $B=\{A(p(X))\le\alpha+\text{ECDF error}\}$, which can be checked with a few hundred real
  images ([Section 8](#8-checking-a-deployment-domain));
* for minimum-$p$ the dependence term is at most $\bar\alpha-\alpha$ with
  $\bar\alpha=-\log(1-\alpha)=\alpha+O(\alpha^2)$, **whatever the dependence** (Lemma 1: a union bound).

## 3. Guarantees

All statements hold with probability at least $1-\delta$ over the reference images, under two
assumptions:

* **Sample splitting (Assumption 1).** The images on which the ECDFs are computed are i.i.d. from
  $P_0$ and independent of the images used to select $I$; test images are independent of them.
* **Continuity (Assumption 2).** Each $F_j$ is continuous (no ties). Ties from finite precision
  are broken at random.

### Theorem 1 — any Lipschitz aggregation rule (uniform ECDF control)

If $A$ is $L$-Lipschitz in $\|\cdot\|_\infty$ and $\varepsilon_n=\sqrt{\log(2K/\delta)/(2n)}$,

$$
\mathrm{FPR}\le\alpha+2L\varepsilon_n+\gamma_{\rm dep}+\gamma_{\rm shift},\qquad
\text{power}\ge Q\{A(p(X))\le\alpha-2L\varepsilon_n\}.
$$

Minimum-$p$ is $K$-Lipschitz, so a type-I excess $\eta$ needs $n\ge 2K^2\log(2K/\delta)/\eta^2$:
**quadratic** in $K/\alpha$ when $\eta\propto\alpha$ (1.9 million images for $K=10$, $\alpha=0.05$,
$\eta=\alpha/2$). Code: `guarantees.theorem1_fpr_bound`, `guarantees.theorem1_required_n`.

### Theorem 2 — minimum-$p$, tail-sensitive analysis

Minimum-$p$ rejects iff $\min_j\hat p_j\le t_\alpha=1-(1-\alpha)^{1/K}\approx\alpha/K$, so only two
extreme quantiles of each ECDF matter, and there the ECDF fluctuates on the scale
$\sqrt{t_\alpha/n}$ rather than $1/\sqrt n$. With $L_\delta=\log(4K/\delta)$ and
$\rho_n=2\sqrt{t_\alpha L_\delta/n}+4L_\delta/n$,

$$
\mathrm{FPR}\le\bar\alpha+K\rho_n+\gamma_{\rm shift}\quad\text{under any dependence among the statistics,}
$$

$$
\text{power}\ge Q\Bigl\{\min_j p_j(X)<t_\alpha-2\sqrt{t_\alpha L_\delta/n}\Bigr\}.
$$

A type-I excess $c\,\alpha$ needs $n$ of order $K L_\delta/(c^2\alpha)$: **linear** in $K/\alpha$.
For the Bonferroni score $\min\{1,K\min_j\hat p_j\}$, replace $\bar\alpha$ by $\alpha$ and $t_\alpha$
by $\alpha/K$. Code: `guarantees.theorem2_fpr_bound`, `guarantees.theorem2_required_n`,
`guarantees.theorem2_power_threshold`; the detector reports the bound for its own $n$, $K$,
$\alpha$, $\delta$ (`report_["guarantees"]`).

*If the statistics were selected on the reference images themselves* (v1, `selection="reuse"`),
the bound still holds with $L_\delta=\log(4M^2/\delta)$, a union over all $M$ candidates and all
possible thresholds (Remark 4). The Stouffer checks, in contrast, need held-out images.

**Corollary 1 (power).** If most fake images fall in the tail of *at least one* selected statistic,
$Q\{\min_j p_j(X)<\tau_{\alpha,n}\}\ge1-\beta$, then the power is at least $1-\beta$. A statistic is
worth adding when it flags fakes that the others miss; for minimum-$p$ it need not be independent
of them, but each addition lowers the per-statistic threshold $t_\alpha\approx\alpha/K$.

### Theorem 3 — order $K/\alpha$ cannot be avoided

An image whose statistic lies outside the range of the reference values gets $\hat p_j=0$ and is
rejected at any level; these $2K$ regions carry real mass of about $2K/n$. For independent
statistics and no shift, $P_{\mathcal D}\{\mathrm{FPR}\le r\}\ge1-\delta$ with $\delta\le1/2$ requires

$$
n\ \ge\ \frac{g_{1-\delta}}{\log\frac{1}{1-r}}\ >\ \Bigl(2K-\tfrac13\Bigr)\frac{1-r}{r},
$$

where $g_{1-\delta}$ is the $(1-\delta)$-quantile of $\mathrm{Gamma}(2K,1)$. Theorem 2 is therefore
rate-optimal up to its logarithmic factor. Code: `guarantees.theorem3_necessary_n`; the detector
warns when the calibration set is below this size.

### Stouffer aggregation

* **Clipping (Proposition 1).** Empirical p-values can be 0 or 1, so Stouffer's inputs are clipped
  to $[c,1-c]$. The clipped rule is $L_c$-Lipschitz with $L_c\le\sqrt K/(\sqrt{2\pi}\,c\,z_c)$,
  $z_c=\Phi^{-1}(1-c)$, and for independent statistics $\gamma_{\rm dep}\le2Kc$. No $c$ makes both
  terms small at practical $n$, so Theorem 1 is only a qualitative guarantee for Stouffer; in
  simulation, however, its ECDF error is negligible at $n=27{,}868$. Code: `stouffer_clip`
  (default `"auto"` $=1/(2n)$).
* **Dependence (Proposition 2).** If the probit-transformed p-values are jointly Gaussian with
  average pairwise correlation $\bar\rho$,
  $P_0\{\hat P_{\rm St}\le a\}=\Phi\bigl(\Phi^{-1}(a)/\sigma\bigr)$ with $\sigma^2=1+(K-1)\bar\rho$.
  For $K=10$, $\alpha=0.05$: $\bar\rho=0.02,\,0.05,\,0.1$ give $0.065,\,0.086,\,0.116$, whereas
  minimum-$p$ stays below $0.051$ under any dependence. Code:
  `guarantees.stouffer_fpr_under_correlation`, `diagnostics.probit_correlation`; the detector
  reports $\bar\rho$ on the selection images and the predicted type-I error.

## 4. Design rules, and where they live in the code

| Rule | Why | In the code |
|---|---|---|
| Use minimum-$p$ by default | valid under any dependence (Theorem 2, Lemma 1) | `aggregation="minp"` (`--ensemble_test minp`) |
| Use Stouffer only after screening and checking | inflated by positive correlation (Prop. 2) | level check, $\bar\rho$ report, warnings |
| Screen dependence on the **two-sided p-values**, not the raw statistics | Stouffer's inflation is driven by the probit p-values; tail dependence inflates it even with uncorrelated raw statistics (0.14 instead of 0.05 under a $t$ copula) | `selection.dependence_matrix` |
| Check calibration **at the level used** | the relevant error is the excess rejection rate at $\alpha$ | `calibration_check="level"` |
| Select on images that are **not** used for the ECDFs | Assumption 1 | `selection="split"`, `selection_fraction`, `split_seed` |
| Use the **exact** ECDF | the guarantees are for it; binning is anti-conservative in the right tail | `ecdf="exact"` |
| Break **ties** at random | Assumption 2 | `ties="randomize"` |
| Make the reference set large enough | order $K\log(K/\delta)/\alpha$ suffices, $K/\alpha$ is necessary | `report_["guarantees"]`, warnings |
| Draw **fresh noise** per image for randomized statistics | the noise is part of the observation | `--noise_seeding per_batch` ([Section 7](#7-randomized-statistics-and-noise-seeding)) |
| Check the **deployment domain** | shift is the largest error in practice | `RealStatsDetector.evaluate_real`, `diagnostics.images_to_certify` |

## 5. Selecting statistics without spoiling the calibration

RealStats selects a group of approximately independent statistics whose aggregate looks
calibrated. If the same images are used to select the statistics and to build their ECDFs, the
ECDFs are no longer independent of the selection, which Assumption 1 forbids. v2 therefore:

1. **splits** the reference images: image $i$ goes to the selection part iff
   `sha256(f"{split_seed}:{path_i}")` falls below `selection_fraction` (default 0.3). The split
   depends only on the path, so `inference.py` recomputes it without extra files;
2. computes in-sample two-sided p-values on the selection part and measures every pairwise
   dependence by the **bias-corrected Cramér's V** of a `bins x bins` table of p-values. (Under
   independence the uncorrected V is about $\sqrt{(\text{bins}-1)/n}$: 0.083 with 15 bins and 2,000
   images, above the usual thresholds; the corrected V stays near 0.) Pairs whose V cannot be
   computed count as dependent;
3. forms the graph of approximately independent pairs and enumerates its **maximal cliques**,
   single statistics included;
4. keeps a clique only if the rejection rate of its aggregate at $\alpha$ on the selection images is
   not significantly above $\alpha$ (one-sided exact binomial test, `check_significance`). For
   minimum-$p$ this essentially always passes, as the theory predicts; for Stouffer it removes
   correlated groups;
5. prefers cliques with more `preferred_statistics`, then larger ones, then less dependent ones;
6. builds the ECDFs of the chosen statistics on the **calibration part only**.

With the released split (27,868 reference images), a 30/70 split gives a *slightly better*
certificate than reusing all images with a union over 12 candidates (0.0716 versus 0.0732 at
$\alpha=0.05$, $K=4$), and a much better one when there are many candidates (0.0785 for 82).

## 6. Empirical p-values: exact ECDF, ties, binning, conformal

* **Exact ECDF** (`realstats.EmpiricalCDF`): one binary search per value. v1 evaluated a
  histogram CDF (`--cdf_bins`) at the right edge of the bin containing the value, which
  overstates $\hat F$ inside a bin: conservative in the left tail, **anti-conservative in the right
  tail**, and asymmetric outside the reference range. On the released manifold-bias statistic the
  difference is at most 0.0002, but it is not controlled in general. `realstats.BinnedCDF`
  reproduces v1.
* **Ties.** 121 of the 27,868 released manifold-bias reference values are tied (float32). With the
  plug-in formula, ties count toward the left tail only, so the right tail is anti-conservative for
  discrete statistics. `ties="randomize"` ranks a tied test value uniformly at random among the
  tied reference values, which is exactly what an infinitesimal jitter would do;
  `ties="conservative"` counts ties against rejection in both tails.
* **Outside the reference range** both tails give $\hat p=0$ (v1 gave the left tail the mass of the
  first bin). This is the resolution limit behind Theorem 3.
* **Conformal p-values** (`pvalue="conformal"`): $(1+\text{count})/(n+1)$ never vanishes and is valid
  on average over the reference set, but not with probability $1-\delta$ over it, and its two-sided
  version is at least $2/(n+1)$: minimum-$p$ cannot reject at all unless $n+1\ge2/t_\alpha\approx2K/\alpha$.
* **NaN statistics** give NaN p-values and are never flagged (v1 mapped them to $\hat p=0$, "fake").

## 7. Randomized statistics and noise seeding

RIGID-type statistics compare $f(x)$ with $f(x+\lambda\xi)$ for Gaussian noise $\xi$. The analysis
treats the noise as part of the observation, which requires each image to receive a fresh draw,
independent of the reference images and of the other statistics. v1 re-seeded the global
generator with the same seed at the start of every statistic, so

* the $i$-th reference image and the $i$-th test image received the **same** noise draw (a weak
  dependence between test and reference observations), and
* **all statistics** (all backbones and noise levels) used the same noise draw for a given image,
  which adds dependence between statistics that the independence screening then has to remove.

`--noise_seeding per_batch` (default) re-seeds before every batch from a hash of the statistic,
patch size, run seed and image paths. Noise is reproducible, does not depend on the order of
the batches, and is independent across statistics and between reference and test images. Because it changes the
values, v2 statistics are cached in separate directories (suffix `__noiseseed-v2`);
`--noise_seeding legacy` (implied by `--legacy`) reuses existing v1 caches.

## 8. Checking a deployment domain

Shift is invisible on the reference images and is the largest error in practice. On the real
images released with RealStats, with one statistic (no dependence error) calibrated on the
27,868 reference images:

* on all 65,028 held-out images, which follow the reference mixture, the false positive rate at
  $\alpha=0.05$ is 0.0497 (95% CI 0.0480–0.0514): the ECDF error (at most 0.006 here) is negligible;
* on one source at a time it ranges from **0.016 to 0.27** (LAION: 0.27; CycleGAN's real images:
  0.16; CRN and Deepfake: 0.016). Calibration on the mixture is an average over sources.

Because shift enters only through the rejection region, checking a domain needs no high-dimensional
shift test, only the false positive rate on real images from that domain:

| $\alpha$ | real images from the domain that certify FPR $\le1.5\alpha$ (95% confidence) |
|---|---|
| 0.05 | 304 |
| 0.01 | 1,616 |
| 0.001 | 16,197 |

provided that at most a fraction $\alpha$ of them is flagged. Code: `RealStatsDetector.evaluate_real`,
`diagnostics.fpr_summary`, `diagnostics.fpr_upper_bound`, `diagnostics.images_to_certify`;
`python reproducibility/heldout_calibration.py` reproduces all numbers above.

## 9. Numbers to remember

Reference-set sizes for minimum-$p$ with an ECDF-induced type-I excess $\eta=\alpha/2$
($\alpha=\delta=0.05$):

| $K$ | Theorem 1 (uniform) | Theorem 2 (tail-sensitive) | simulation, independent statistics | necessary (Theorem 3) |
|---|---|---|---|---|
| 5 | 423,866 | 18,156 | 788 | 198 |
| 10 | 1,917,269 | 40,512 | 1,204 | 352 |
| 20 | 8,556,304 | 89,424 | 1,749 | 642 |

At the reference-set size of RealStats ($n=27{,}868$, $K=4$ selected from $M=12$ on the same
images, no shift), Theorem 2 certifies a type-I error of at most 0.073 at $\alpha=0.05$ and 0.023 at
$\alpha=0.01$ under any dependence, whereas Theorem 1 gives 0.134 and 0.094 even for independent
statistics; the simulated 95% quantiles are 0.052 and 0.011. At $\alpha=0.001$ the reference set is
too small for a tight guarantee (0.0087).

### References

* Dvoretzky, Kiefer and Wolfowitz (1956); Massart (1990): the DKW inequality.
* Vovk (2013); Bates et al. (2023): Beta law of order statistics and calibration-conditional
  conformal guarantees.
* Šidák (1967); Tippett (1931); Stouffer et al. (1949): combination of p-values.
* Strube (1985); Hartung (1999): Stouffer's method under correlation.
* Bergsma (2013): bias-corrected Cramér's V.
* Clopper and Pearson (1934): exact binomial confidence intervals.
