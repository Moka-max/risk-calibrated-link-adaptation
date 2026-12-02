# IEEE Manuscript Package: Risk-Calibrated Predictive Link Adaptation

This package contains two submission-ready LaTeX manuscripts formatted for IEEE publications, accompanied by all numerical figures, BibTeX citations, and statistical audits.

---

## 1. Document Options Provided

### Option A: `paper_letters.tex` — IEEE Communications Letters (4 Pages)
* **Format:** Strict 4-page double-column letter.
* **Scope:** Concise letter format presenting the core contribution: probabilistic Gamma-GRU, distributional conformal calibration, Wilson-UCB empirical risk budgeting, Table I (Predictor RMSE), Table II (Comprehensive Baselines with Shannon capacity), Figure 4b (Pareto frontier), Figure 5b (Doppler sweep), and Figure 7 (Reliability diagram).
* **Target Venues:** *IEEE Communications Letters* or *IEEE Wireless Communications Letters*.

### Option B: `paper.tex` — IEEE Transactions (Full-Length, 10–12 Pages)
* **Format:** Comprehensive full journal paper (~52 KB LaTeX source).
* **Scope:** Full theoretical derivations (Clarke/Jakes autocorrelation, Gamma-GRU NLL, conformal PIT recalibration, soft Viterbi LLRs), 2 formal algorithms (Offline Recalibration & Online Link Adaptation), all 6 experimental tables (Tables I–VI), and 9 publication figures.
* **Target Venues:** *IEEE Transactions on Wireless Communications*, *IEEE Transactions on Communications*, or *IEEE TMLCN*.

---

## 2. Statistical Framing & Reviewer Defenses
Both manuscripts strictly implement the following statistical and empirical guidelines:
1. **Empirical Risk Control (No Deterministic SLA Overclaim):** The policy is framed as applying a *one-sided 95% Wilson-score upper confidence bound on the empirical physical failure probability*. We explicitly acknowledge that while mean BLER remains below 10% (0.48% to 8.17%), finite-sample bootstrap 95% confidence intervals reach $[0.019, 0.149]$ at $\eta=1.005$ and $[0.001, 0.180]$ at $\eta=2.011$ due to temporal fading burstiness and non-exchangeability.
2. **Constrained Optimality:** The proposed method is throughput-optimal *strictly within the reliability-compliant set*. Unconstrained point predictors achieve higher raw rates only by catastrophically violating the QoS SLA (reaching 28.6% BLER).
3. **Shannon Capacity Gap:** Continuous ergodic capacity ($C \approx 4.41$ bps/Hz) is explicitly benchmarked against the discrete codebook ceiling ($R_4 = 3.0$ bps/Hz) and outage backoff penalty.

---

## 3. How to Compile

### Overleaf (Recommended)
1. Upload `manuscript.zip` directly to [Overleaf](https://www.overleaf.com) via **New Project > Upload Project**.
2. Set either `paper_letters.tex` (for Letters) or `paper.tex` (for Transactions) as the main document.

### Local TeX Live / MiKTeX
```bash
pdflatex paper_letters   # or pdflatex paper
bibtex paper_letters
pdflatex paper_letters
pdflatex paper_letters
```
