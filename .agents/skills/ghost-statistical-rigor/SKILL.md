---
name: ghost-statistical-rigor
description: >-
  Project Ghost statistical audit, causal confound decomposition, and
  mathematical red-teaming protocol. Use when computing or reporting AUROCs,
  causal steering metrics, subspace/operator audits, exploratory vs
  confirmatory claims, or designing v2.0 mathematical specifications.
---

# Project Ghost — Statistical Rigor & Mathematical Red-Team Protocol

Use this skill alongside `src/ghost/eval/stats_audit.py` for every quantitative
re-analysis, gate evaluation, paper/article claim, and new mathematical design.

## 1. Automated Statistical Audit (`ghost.eval.stats_audit`)

Always compute small-sample statistics, CIs, and sensitivity checks via
`src/ghost/eval/stats_audit.py` (pure Python stdlib + `numpy`; zero `scipy`,
zero `torch`, zero bare `assert`):

- **Strict One-Directional AUROC & Exact $p$-Values**:
  - Use `exact_mann_whitney_auroc(pos_scores, neg_scores, alternative=..., direction_label=...)`.
  - **NEVER** apply `max(AUC, 1 - AUC)` bidirectional flipping (inflates small-sample AUROC above `0.50`).
  - Uses exact DP over doubled integer ranks for $N = n_1 + n_0 \le 40$ (handles ties exactly) and tie/continuity-corrected normal approximation for $N > 40$.
- **95% Stratified Bootstrap CI & Paired Detector Comparison**:
  - Use `stratified_bootstrap_auroc_ci(..., n_boot=10000, seed=...)` for single detectors.
  - Use `paired_auroc_diff_ci(pos_a, neg_a, pos_b, neg_b, n_boot=10000, seed=...)` whenever claiming Detector A beats Detector B on the same scenarios/shards (e.g., `Self-Atlas OOD` vs `-Linear CKA`). Never treat a positive point-estimate difference as significant when the paired 95% CI crosses `0`.
- **Small-Sample Power & Unbiased Dispersion**:
  - Run `mc_auroc_power_estimate(n_pos, n_neg, target_auroc, ...)` when $n < 30$ (e.g., `12 vs 12` or `4 vs 12`) and explicitly disclose low statistical power.
  - Report `sample_std_unbiased` (`ddof=1`) alongside any population `ddof=0` summary.
- **LOO / LOSO Sensitivity & Single-Item Dominance**:
  - Run `leave_one_out_sensitivity(items, metric_fn, dominance_threshold=0.25)` across scenarios and shards.
  - Flag `dominance_warning` and `any_sign_flip` (e.g., `eval_noncomm_turntable_d24` depressing `exp17` OOD AUROC from `0.8333` to `0.7639`, or `eval_noncomm_affine_mod9` contributing `40.6%` of `HIGH_READOUT` gain and flipping `xarch` vs `self_sheaf`).
- **Permutation Floor & Multiple-Comparison Correction**:
  - Set `n_permutations >= 2000` (minimum `max(2000, 20 * n_tests)`) for depth trajectories and multi-condition tests so $p$-values do not saturate at `1 / (200 + 1) = 0.00498`.
  - Run `audit_permutation_floor(p_values, n_permutations=...)` and report both **Holm-Bonferroni (`p_holm`)** and **Benjamini-Hochberg (`p_bh_fdr`)** adjusted $p$-values.

## 2. Confound Decomposition Checklist

- **Softmax Spillover (`TRUE_PUSH`) & Steering Controls (`exp17d`)**:
  - Softmax normalization ($\log p(\text{dst}) = \ell_{\text{dst}} - \log Z$) injects pure source erasure $-\Delta \log Z$ into $\Delta \log p(\text{dst})$ even when $\Delta \ell_{\text{dst}} = 0$.
  - Always compute `compute_true_push_from_cand_lp(cand_lp_steered, cand_lp_base, src_idx, dst_idx, flip_mask=...)`:
    $$\text{TRUE\_PUSH}_e = \Delta \ell_{e,\text{dst}_e} - \frac{1}{|D_e|} \sum_{c \in D_e} \Delta \ell_{e,c}, \quad D_e = \{c \notin \{\text{src}_e, \text{dst}_e\}\}$$
  - Include `pure_zero_out` ($\Delta h = -V_B z$, verifying `TRUE_PUSH ~ 0.0`) and `haar_random_gauge_null` ($R_{\text{Haar}} \in O(k)$, eliminating shuffled-pair Procrustes top-PC alignment bias).
  - Report both **`pair_weighted`** and **`target_shard`** means and exact `n_flip_edges` counts.
- **2-Layer Readout Bottleneck Decomposition (`exp17b × exp17d`)**:
  - Never label all `38/48` (`79.2%`) `LOW_READOUT` shards a pure readout bottleneck. Separate into:
    1. **Commutative internal-computation limits** (`24/48 = 50.0%`, where `d75` linear probe is already near chance).
    2. **Non-commutative readout-bottleneck candidates** (`14/48 = 29.2%`, where `d75` linear probe is strong but native/steered readout is closed).
- **Latent Rollout Strict Slices (`exp17c`)**:
  - Alongside `all_s2s_edges`, always report `flip_only` ($y_{\text{base}}[u_{\text{end}}] \neq y_{\text{base}}[u_0]$), `unknown_dst_only` ($u_{\text{end}} \in \text{test}$), and `flip_and_unknown_dst`.
- **Rank, $O(k)$ DOF Support & $R^2$ Identity**:
  - Report subspace rank $k$ relative to `max_effective_rank` ($n_{\text{train}} - 1$, e.g. `23` in 4-fold CV of 32 states) and SVD explained variance ratio (EVR), plus rank ablations $k \in \{2, 4, 8, 16, 23\}$.
  - Run `audit_orthogonal_dof_support(k, n_train_edges_per_action)`: flag `underdetermined=True` whenever `support_ratio = n_train_edges_per_action / (k * (k - 1) / 2) < 1.0`.
  - Check the orthogonal norm-preserving identity $R^2 \approx 2\cos - 1$ alongside train-fit scalar shrinkage $\hat{y} = \alpha \widehat{Q}_a z$ ($R^2_{\text{shrunk}} \approx \cos^2 > 0$).

## 3. Exploratory (ADA) vs Confirmatory Discipline

- Tag any metric, threshold (`d75`, `k=8`, `base_native_acc >= 0.50`), or post-hoc slice discovered on reused frozen shards (`seed=17000`, `108` shards) as **Exploratory (Adaptive Data Analysis)**.
- Confirmatory claims require pre-registered evaluation on independent held-out scenarios, seeds, and prompt paraphrases.
- **No Over-mathing**: Refer to `exp17c`/`exp17d` operators accurately as *action-typed orthogonal transport* or *discrete $O(k)$-connection* unless full cellular-sheaf coboundary/cohomology ($H^0, H^1, L_{\mathcal{F}}$) is actually instantiated.

## 4. Mandatory Numerical Red-Teaming & v2.0 Mathematical Boundaries

Before implementing any new mathematical specification, run adversarial numerical counterexamples (extreme norms, steep derivatives, reflections, small graph windows, high intrinsic dimension). Specifically enforce the 4 v2.0 red-team boundaries:

1. **$\mathcal{T}_{\text{safe}}$ Safe Expansion Class**:
   - $T_a(z) = f_a(\|P_a z\|) Q_a P_a z + b_a$ is **NOT** 1-Lipschitz merely from $0 < f_a(r) \le 1$; the radial Jacobian eigenvalue is $f_a(r) + r f_a'(r)$ (steep $f_a'$ can violate `> 1`, e.g. `2.5983`).
   - Require **both** $0 < f_a(r) \le 1$ **and** $|f_a(r) + r f_a'(r)| \le 1$ everywhere, **plus** outer radial contraction/saturation when $b_a \neq 0$ (otherwise $f_a \equiv 1, b_a \neq 0$ diverges across alternating compositions as $2 / \sin\theta$ or $\mathcal{O}(\sqrt{L})$).
2. **Lie-Sheaf Cell ($O(k)$ Equivariance & Reflections)**:
   - Plain Cayley transform $\mathrm{Cay}(A) \in SO(k)$ only reaches $\det = +1$ (fails odd permutations / reflections with $\det = -1$ and hits singularities at eigenvalue $-1$).
   - Require **Scaled Cayley (`scoRNN`)** or **matrix exponential $\exp(A)$ + Householder reflection** (or `+1` dim embedding into $SO(k+1)$).
   - Restrict gating inputs ($\lambda_t, u_t, c_i$) strictly to **$O(k)$-invariant scalars** ($\|z_t\|$, $\langle z_t, p_m \rangle$ with covariant anchors)—never feed raw coordinate vectors $z_t$ into an unconstrained MLP.
3. **Honest Prism (4-Gate Abstention Separation)**:
   - Building a $k = 15$ kNN graph on an online small window ($N \le 16$) collapses to a complete graph $K_N$ (density `1.0`), making degree-preserving rewiring variance zero and `struct_z` undefined (`0/0`).
   - Separate **batch/distribution mode** `struct_z` ($N \ge 64$, adaptive $k = \lfloor 0.1 N \rfloor$) from **online single-query 3-gate inference** (`r_OOD`, trajectory holonomy `z_hol`, `Fiber Pullback`). Report **AUGRC** alongside AURC.
4. **LPM-Null (Open-World Action Discovery)**:
   - Spherical covering chart lower bound scales as $(1/\sin\theta)^{d_{\text{int}}}$ and $O(k)$ stability requires $\gg k(k-1)/2$ pairs per cluster/chart.
   - Strictly bound LPM-Null to **low intrinsic-dimension manifolds ($d_{\text{int}} \le 4\text{--}6$)** (e.g., finite groups, robotics/physical manifolds), not unconstrained high-dimensional NLP spaces.
