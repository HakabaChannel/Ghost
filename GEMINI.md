# Project Ghost — Workspace Governance & Anti-Slip Rules

These workspace rules apply to every experiment, analysis, script, test, article, and doc edit in `c:\dev\Ghost`.

## 1. Six Anti-Slip Principles

1. **No point-estimate-only claims ($n < 30$ or detector comparisons)**:
   Always report 95% stratified bootstrap CIs, exact Mann-Whitney U $p$-values (strictly one-directional; **never** `max(AUC, 1 - AUC)`), paired AUROC difference CIs when comparing detectors, and LOO/LOSO sensitivity (`ddof=1` unbiased std alongside `ddof=0` on small samples).
2. **Decompose confounds upfront**:
   - Causal steering: always report `TRUE_PUSH` ($\Delta \ell_{\text{dst}} - \frac{1}{|C|-2}\sum_{c \notin \{\text{src},\text{dst}\}} \Delta \ell_c$) alongside `margin_flip` and `delta_lp_dst` to cancel Softmax $-\Delta \log Z$ spillover; include `pure_zero_out` and `haar_random_gauge_null` controls; distinguish `pair_weighted` vs `target_shard` means.
   - Latent rollouts: report `flip_only` and `unknown_dst_only` slices alongside `all_s2s_edges`.
   - Subspace & operator claims: report rank vs `max_effective_rank` ($n_{\text{train}} - 1$) and EVR, $O(k)$ DOF support ratio ($\text{edges\_per\_action} / \frac{k(k-1)}{2}$), and scalar-shrinkage $R^2$ ($\approx 2\cos - 1$ identity).
3. **Single Source of Truth — ban falsified/confounded metrics**:
   Never cite falsified or confounded numbers as positive independent evidence:
   - Never cite `exp17b` `u -> v` `AUROC = 1.000` as independent proof (lexical-overlap confound; `exp17c` `E17C-G3` FAIL).
   - Never state an undecomposed `"79% readout bottleneck"` (`38/48` `LOW_READOUT` shards = `24` commutative internal-computation limits [`50.0%`, `d75` linear probe `14.06%`] + `14` non-commutative readout-bottleneck candidates [`29.2%`]).
   - Never fabricate or extrapolate unrun GPU measurements.
4. **No Over-mathing & mandatory numerical red-teaming**:
   Use precise terminology (`action-typed orthogonal transport` / `discrete O(k)-connection` rather than over-claiming full cellular sheaf cohomology when only $Q_a \in O(k)$ and $R \in O(k)$ are used). Red-team every new mathematical spec with numerical counterexamples before implementation (e.g., $\mathcal{T}_{\text{safe}}$ radial Jacobian & outer contraction; Lie-Sheaf $\det = -1$ / $\lambda = -1$ & strict $O(k)$-invariant gating; Honest Prism batch `struct_z` vs online 3-gate separation; LPM-Null $d_{\text{int}} \le 4\text{--}6$ scope bound).
5. **Zero memory-filled citations or API assumptions**:
   Verify author order, paper titles/versions, and HuggingFace layer indexing (`outputs.hidden_states[L]` pre-layer vs post-block, `get_input_embeddings()`) directly from primary files or runtime probes—never from memory.
6. **Strict Exploratory (ADA) vs Confirmatory separation**:
   Metrics, thresholds, or subsets discovered on the same 108 frozen shards (`seed=17000`) are **exploratory** (Adaptive Data Analysis) until confirmed on independent held-out scenarios/seeds.

## 2. Environment, 3-Tier Pytest Cadence & Invariants

- **Execution Environment**: Always run Python and pytest via the WSL ext4 venv:
  - Python: `wsl -e /home/owner/.venvs/ghost/bin/python`
  - Pytest: `wsl -e /home/owner/.venvs/ghost/bin/pytest`
- **Memory-Safe Test Cadence (7.6 GiB WSL RAM — NEVER use `-n auto`)**:
  - **Tier 1 (fast loop)**: `wsl -e /home/owner/.venvs/ghost/bin/pytest -q -m "not slow" -n 3 --dist loadfile`
  - **Tier 2 (milestone close)**: `wsl -e /home/owner/.venvs/ghost/bin/pytest -q <active_slow_test_files> -m slow -n 2 --dist loadfile`
  - **Tier 3 (release pre-tag)**: `wsl -e /home/owner/.venvs/ghost/bin/pytest -q -m slow -n 2 --dist loadfile`
- **Layer Isolation (`INV-1`)**:
  - `src/ghost/core/` and `src/ghost/eval/`: Python stdlib + `numpy` + lower ghost core/eval layers only (**NO** `scipy`, `torch`, `transformers`, `pickle`, `ghost.worlds`, or bare `assert`).
  - `src/ghost/probe/`: no `torch`, `transformers`, `scipy`, `sklearn`, `pickle`, `matplotlib`, `ghost.worlds`, or `ghost.viz` (and do not add new `.py` files inside `src/ghost/probe/`).
  - Stage 2 analysis scripts: zero `torch`/`transformers`/`scipy`/`sklearn`/`pickle` imports and zero bare `assert`s.
- **Privacy & Artifact Boundary**:
  Never stage, commit, or push `private/`, `公開/`, or `artifacts/` (`git status --short` must stay clean of them). Never mutate frozen `.safetensors` shards.

## 3. Mandatory Automated Gates

- **Statistical Audit Gate**: Use `src/ghost/eval/stats_audit.py` (`ghost-statistical-rigor` skill) for AUROC CIs/p-values, paired diff CIs, LOO/LOSO sensitivity, permutation floors (`n_permutations >= 2000` + Holm/BH-FDR), `TRUE_PUSH`, and $O(k)$ DOF support audits.
- **Zenn Pre-Publish Gate**: Run `.agents/skills/ghost-zenn-writing/scripts/lint_zenn.py --paths <files> --strict` before publishing any Zenn article.
