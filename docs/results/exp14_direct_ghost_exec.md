# `Track G Phase G-0.5 (exp14)` Direct-on-Ghost Execution Substrate (`v0.7.0`, `PASS 4/4`)

[← Back to Results Index](README.md) · [Main README](../../README.md)

In [`experiments/exp14_g0_direct_ghost_exec.py`](../../experiments/exp14_g0_direct_ghost_exec.py), we test whether an `ActionTypedGhostSheaf` + `SheafHopfieldSubstrate` ([`src/ghost/substrate/`](../../src/ghost/substrate/)) can **execute tasks directly on the Ghost** without backprop through the substrate.

## Curated Figures

![Phase G-0.5 Mode 1 Pure 0-Backprop Direct-on-Ghost Execution](../assets/exp14_mode1_causal_breakthrough.png)

![Phase G-0.5 Mode 2 Frozen Substrate vs Vanilla Transformer and OFAT Audits](../assets/exp14_mode2_causal_and_tf.png)

![Phase G-0.5 Batched CPU Latency Gate and Thin Boundary Parameter Footprint](../assets/exp14_latency_and_params.png)

## Verified Results Across 5 Universes (`PASS 4/4`)

| World (Metric) | Mode 1 (0-Backprop) | Mode 1 Controls (`raw` / `rw_deg` / `swap`) | Mode 2 (Frozen Substrate) | Vanilla Transformer | CPU Latency (`Ghost / TF`) | Boundary Params |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pendulum** (`r2`) | **`0.8999`** (3/3) | `0.8412` / `0.0644` / `-0.5892` | **`0.8896`** (3/3) | `0.8385` | `1.39×` (`1.25 / 0.90 ms`) | `2.4%` (`1,085 / 45,248`) |
| **Lorenz** (`r2`) | **`0.8262`** (3/3) | `0.5613` / `-0.8265` / `-0.8377` | **`0.8647`** (3/3) | `0.7980` | `1.45×` (`1.24 / 0.86 ms`) | `2.4%` (`1,085 / 45,248`) |
| **Maze** (`r2`) | **`0.7348`** (3/3) | `0.3009` / `-0.1392` / `-0.0772` | **`0.8217`** (3/3) | `0.6184` | `1.87×` (`1.27 / 0.68 ms`) | `2.1%` (`1,133 / 54,464`) |
| **Modular $\mathbb{Z}_{59}$** (`acc`) | **`1.0000`** (3/3) | `0.0000` / `0.0300` / `0.0180` | **`0.7420`** (3/3) | `0.1840` | **`0.73×`** (`0.72 / 0.99 ms`) | `17.6%` (`12,827 / 72,928`) |
| **Dyck-2** (`exact_match`) | **`0.8111`** (3/3) | `0.2422` / `0.0022` / `0.0089` | **`0.6000`** (3/3) | `0.4489` | `1.17×` (`2.07 / 1.77 ms`) | `91.2%` (`66,560 / 72,960`) |
| **Summary** | **15/15 causal wins** | Scalar diff `+0.982` (Mod), `+0.804` (Dyck) | **15/15 causal, 5/5 > TF** | — | **`0.73×–1.87×`** (mean `1.32×`) | `safetensors` diff `0.0` |

## OFAT Audits

- Geometric attachment boundaries (`GeometricAttachmentBoundary`) suppress input bypass vs legacy MLP boundaries across all 3 continuous/graph worlds.
- Frozen Hopfield associative readout lifts Mode 2 direct scores by **`+0.128`** on Modular (`0.614 → 0.742`) and **`+0.398`** on Dyck (`0.202 → 0.600`).
