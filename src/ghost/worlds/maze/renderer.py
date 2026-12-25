"""Three non-leaking observation modality renderers for ``MazeWorld``.

Strictly uses ONLY Python standard library and ``numpy`` (no ``torch``, ``scipy``, ``pickle``).
Shortest-path distances and landmark targets are NEVER accessed here.
"""

from __future__ import annotations

import numpy as np

from ghost.worlds.maze.topology import (
    DIR_DELTAS,
    OPPOSITE_DIR,
    MazeTopology,
)

_IMAGE_GAUSSIAN_SIGMA: float = 1.5
_MASK64: int = (1 << 64) - 1


def _splitmix64(x: int) -> int:
    """Fast, platform-independent 64-bit deterministic hash."""
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return (z ^ (z >> 31)) & _MASK64


def _deterministic_choice_index(maze_seed: int, cell_id: int, step: int, n_choices: int) -> int:
    h = _splitmix64((maze_seed * 0x517CC1B727220A95) ^ (cell_id * 0x9E3779B97F4A7C15) ^ step)
    return int(h % n_choices)


def render_symbolic_view(topology: MazeTopology, anchor_ids: np.ndarray) -> np.ndarray:
    """Render ``symbolic`` view: Fourier coords (4 * n_fourier_freqs) + 3x3 local walls (36).

    Output shape: ``(N, 4 * n_fourier_freqs + 36)``, dtype ``float32``.
    """
    g = topology.params.grid_size
    n_freqs = topology.params.n_fourier_freqs
    passable = topology.passable
    ids = np.asarray(anchor_ids, dtype=np.int64)
    n = int(ids.shape[0])

    rows = ids // g
    cols = ids % g
    denom = float(max(g - 1, 1))
    rn = rows.astype(np.float64) / denom
    cn = cols.astype(np.float64) / denom

    # Multi-frequency sin/cos Fourier positional encoding (4 * n_freqs dims).
    freqs = (2.0 ** np.arange(n_freqs, dtype=np.float64)) * np.pi
    r_phase = rn[:, None] * freqs[None, :]
    c_phase = cn[:, None] * freqs[None, :]
    fourier = np.concatenate(
        [np.sin(r_phase), np.cos(r_phase), np.sin(c_phase), np.cos(c_phase)],
        axis=1,
    )

    # Local 3x3 neighborhood 4-direction passability bits (9 * 4 = 36 dims; OOB = 0.0).
    local_walls = np.zeros((n, 36), dtype=np.float64)
    col_offset = 0
    for dr in (-1, 0, 1):
        nr = rows + dr
        valid_r = (nr >= 0) & (nr < g)
        for dc in (-1, 0, 1):
            nc = cols + dc
            valid = valid_r & (nc >= 0) & (nc < g)
            if bool(np.any(valid)):
                local_walls[valid, col_offset : col_offset + 4] = passable[
                    nr[valid], nc[valid], :
                ].astype(np.float64)
            col_offset += 4

    out = np.concatenate([fourier, local_walls], axis=1).astype(np.float32)
    return out


def render_image_view(topology: MazeTopology, anchor_ids: np.ndarray) -> np.ndarray:
    """Render ``image`` view: 4 maze-wide passability masks + 1 Gaussian cell marker.

    Output shape: ``(N, 5, G, G)``, dtype ``float32``.
    """
    g = topology.params.grid_size
    ids = np.asarray(anchor_ids, dtype=np.int64)
    n = int(ids.shape[0])

    rows = (ids // g).astype(np.float64)
    cols = (ids % g).astype(np.float64)

    # Ch 0..3: maze-wide passability masks (4, G, G) in [N, S, E, W] order.
    wall_masks = np.transpose(topology.passable.astype(np.float32), (2, 0, 1))  # (4, G, G)

    # Ch 4: normalized 2D Gaussian marker centered at (r, c), sigma = 1.5, peak = 1.0.
    grid_r = np.arange(g, dtype=np.float64)[None, :, None]
    grid_c = np.arange(g, dtype=np.float64)[None, None, :]
    dr2 = (grid_r - rows[:, None, None]) ** 2
    dc2 = (grid_c - cols[:, None, None]) ** 2
    inv_two_sigma2 = 1.0 / (2.0 * (_IMAGE_GAUSSIAN_SIGMA ** 2))
    marker = np.exp(-(dr2 + dc2) * inv_two_sigma2).astype(np.float32)  # (N, G, G)

    out = np.empty((n, 5, g, g), dtype=np.float32)
    out[:, :4, :, :] = wall_masks[None, :, :, :]
    out[:, 4, :, :] = marker
    return out


def render_sequence_view(topology: MazeTopology, anchor_ids: np.ndarray) -> np.ndarray:
    """Render ``sequence`` view: wall-respecting deterministic non-backtracking local walk.

    Per-step features (10 dims):
        ``[r_t/(G-1), c_t/(G-1), pass_N, pass_S, pass_E, pass_W, move_N, move_S, move_E, move_W]``
    At ``t = 0``, ``move_*`` are all ``0.0``.
    Output shape: ``(N, walk_length, 10)``, dtype ``float32``.
    """
    g = topology.params.grid_size
    walk_len = topology.params.walk_length
    maze_seed = topology.params.maze_seed
    passable = topology.passable
    ids = np.asarray(anchor_ids, dtype=np.int64)
    n = int(ids.shape[0])
    inv_g_minus_1 = 1.0 / float(max(g - 1, 1))

    out = np.zeros((n, walk_len, 10), dtype=np.float32)

    for idx in range(n):
        start_cell = int(ids[idx])
        r, c = divmod(start_cell, g)
        prev_dir: int | None = None

        # t = 0
        out[idx, 0, 0] = r * inv_g_minus_1
        out[idx, 0, 1] = c * inv_g_minus_1
        out[idx, 0, 2:6] = passable[r, c, :].astype(np.float32)

        for step in range(1, walk_len):
            open_dirs = [d for d in range(4) if bool(passable[r, c, d])]
            if not open_dirs:
                # Defensive fallback (unreachable in connected maze).
                out[idx, step, 0] = r * inv_g_minus_1
                out[idx, step, 1] = c * inv_g_minus_1
                continue

            if prev_dir is not None:
                opp = OPPOSITE_DIR[prev_dir]
                non_back = [d for d in open_dirs if d != opp]
                candidates = non_back if non_back else open_dirs
            else:
                candidates = open_dirs

            if len(candidates) == 1:
                chosen_dir = candidates[0]
            else:
                pick_idx = _deterministic_choice_index(maze_seed, start_cell, step, len(candidates))
                chosen_dir = candidates[pick_idx]

            dr, dc = DIR_DELTAS[chosen_dir]
            r += dr
            c += dc
            prev_dir = chosen_dir

            out[idx, step, 0] = r * inv_g_minus_1
            out[idx, step, 1] = c * inv_g_minus_1
            out[idx, step, 2:6] = passable[r, c, :].astype(np.float32)
            out[idx, step, 6 + chosen_dir] = 1.0

    return out
