---
name: ghost-release-docs
description: >-
  Project Ghost public documentation, modular README maintenance, CHANGELOG,
  and CITATION.cff / Zenodo release sync workflow. Use when adding new
  experiment results to public docs, updating README.md, preparing a versioned
  release, or updating Zenodo/paper citation metadata.
---

# Project Ghost — Public Docs & Release Sync Protocol

Maintain `README.md` as a concise GitHub landing page while preserving complete,
scientifically honest milestone records in `docs/results/`, release history in
`CHANGELOG.md`, and machine-readable citation metadata in `CITATION.cff`.

## 1. Modular Documentation Boundaries

- **`README.md` (Landing Page — keep ~120–200 lines, 1–2 embedded figures max)**:
  - **NEVER** append full multi-figure experiment write-ups directly into `README.md`.
  - Keep only:
    1. Title, badges (`release`, `license`, `python`, `CITATION.cff`, `runtime`, top Colab links), and concise 2-paragraph overview.
    2. **Latest Updates** (top 3–5 bullet highlights; older entries live in `CHANGELOG.md`).
    3. **Featured Result** (strictly **1 flagship milestone**, **1–2 key figures** max, linking to its full `docs/results/` report).
    4. **Verified Milestone Overview** (compact table linking every phase/experiment to `docs/results/`).
    5. **Quickstart** (CPU / Colab GPU install, memory-safe 3-tier pytest, CLI examples, Colab notebook links).
    6. **Repository Architecture & Documentation Map**, **日本語ガイド**, and **Citation & License**.
- **`docs/results/` (Full Milestone Archive)**:
  - Every major experiment/milestone gets its full narrative, all curated `docs/assets/*` figures, causal control tables, and **Honest Scope Caveats / Gate FAIL details** in `docs/results/expXX_<slug>.md` (or an existing grouped milestone file).
  - Use relative links from `docs/results/`: `../assets/<fig>.png`, `../../experiments/<script>.py`, `../../src/ghost/...`, and `../../README.md`.
  - Register every new experiment/milestone in `docs/results/README.md` (both the Milestone Reports table and Full Phase Progression table).
- **`CHANGELOG.md` (Keep a Changelog format)**:
  - Record user-facing code, experiment, dataset, and docs changes under `## [Unreleased]` during development; promote to `## [X.Y.Z] - YYYY-MM-DD` on release.
- **Privacy Boundary**: Never link to or reference `private/`, `公開/`, or untracked `artifacts/` binaries as committed repo links.

## 2. Adding a New Experiment / Milestone to Public Docs

1. **Create or update the detailed report**:
   - Add `docs/results/expXX_<slug>.md` with verified numbers directly from `summary.json` (never estimates), all curated figures from `docs/assets/`, and explicit honest caveats for any failing or partial gates.
2. **Update the results index**:
   - Add the new entry to `docs/results/README.md`.
3. **Update `CHANGELOG.md`**:
   - Add concise verified bullet points under `## [Unreleased]` (or the target release heading).
4. **Update `README.md` without bloating it**:
   - Prepend 1 bullet to **Latest Updates** (roll older bullets off into `CHANGELOG.md` once >5 entries).
   - Add 1 row to **Verified Milestone Overview** linking to `docs/results/expXX_<slug>.md`.
   - If the new milestone replaces the flagship result, **swap** the **Featured Result** section (keep 1 slot, 1–2 figures) rather than stacking a second highlight block.
   - Update **Quickstart**, **1-Click Google Colab Notebooks**, and **Repository Architecture** only if new packages/notebooks/CLI commands were added.

## 3. Release & Zenodo / `CITATION.cff` Synchronization

When cutting a release (`vX.Y.Z`) or publishing a Zenodo archive / preprint:

1. **Version lockstep** across all 4 locations:
   - `pyproject.toml` (`version = "X.Y.Z"`)
   - `CITATION.cff` (`version: "X.Y.Z"`, `date-released: "YYYY-MM-DD"`)
   - `README.md` release badge (`Release: vX.Y.Z`) and Japanese Guide version tag
   - `CHANGELOG.md` (`## [X.Y.Z] - YYYY-MM-DD`)
2. **Zenodo / Paper metadata (`CITATION.cff`, CFF 1.2.0) — exact DOI minting sequence**:
   - Confirm `authors` (personal name / ORCID or handle) **before** publishing an immutable Zenodo DOI (Zenodo DOIs cannot be reserved prior to GitHub Release creation).
   - Execute in strict order:
     1. Enable Zenodo × GitHub integration for the repository.
     2. Publish the GitHub Release (`vX.Y.Z`) to mint the Zenodo **Version DOI** (for paper/reproducibility citations) and **Concept DOI** (for `README.md` / grants).
     3. Commit the minted `doi: "10.5281/zenodo.XXXXXXX"` into `CITATION.cff` and `README.md` immediately post-release.
   - Once a paper/preprint DOI exists, add a `preferred-citation:` block so GitHub's **"Cite this repository"** button prioritizes the paper citation.

## 4. Mandatory Verification Before Commit

Run these checks after any public docs or release metadata update:

1. **Local link, image, and anchor check** across `README.md`, `CHANGELOG.md`, and `docs/results/*.md`:
   - Confirm zero missing relative files, zero broken `docs/assets/` image links, and zero broken `#section` anchors.
2. **Unreferenced asset check**:
   - Confirm every curated figure in `docs/assets/` is referenced by at least one file in `README.md` or `docs/results/*.md`.
3. **`CITATION.cff` YAML & schema check**:
   - Parse `CITATION.cff` via `wsl -e python3 -c "import yaml, pathlib; d = yaml.safe_load(pathlib.Path('/mnt/c/dev/Ghost/CITATION.cff').read_text(encoding='utf-8')); assert d['cff-version']=='1.2.0'; print(d['version'], d['date-released'], d['authors'])"` and confirm `version` matches `pyproject.toml`.
4. **`README.md` size check**:
   - Verify `README.md` remains concise (~120–200 lines, `<= 2` embedded figures).
5. **Cross-document Single-Source-of-Truth check**:
   - Verify zero falsified or confounded claims remain across `README.md`, `CHANGELOG.md`, `docs/results/*.md`, and private strategy/grant pitches (e.g., never cite `exp17b u->v AUROC = 1.000` as independent proof or state an undecomposed `"79% readout bottleneck"` without separating the 50% commutative internal-computation limit from the 29% non-commutative readout-bottleneck candidate). Every number must match the latest verified `summary.json`.
