"""Contract, AST isolation, E2E build/verify, YAML Dataset Card, and checksum tests for ghost.atlas.builder & cli."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

import ghost.atlas as ghost_atlas
from ghost.atlas.builder import (
    EXPECTED_HF_DATA_FILES,
    HF_DATASET_REPO_ID,
    build_ghost_atlas_v1,
    validate_hf_dataset_card_yaml,
    verify_ghost_atlas_v1,
)
from ghost.atlas.cli import build_parser, main as cli_main
from ghost.atlas.schema import MAX_ATLAS_PACKAGE_BYTES, WORLD_FAMILIES
from ghost.atlas.tracks import (
    load_and_validate_track3_inverse_pairs,
    load_and_validate_track4_ood,
    load_body_registry_parquet,
    load_ghost_graphs_parquet,
    load_worlds_parquet,
    validate_and_load_track2_bundle,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
BUILDER_PATH = REPO_ROOT / "src" / "ghost" / "atlas" / "builder.py"
CLI_PATH = REPO_ROOT / "src" / "ghost" / "atlas" / "cli.py"


def test_builder_and_cli_ast_isolation_and_zero_bare_assert() -> None:
    for py_file in (BUILDER_PATH, CLI_PATH):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))

        bare_asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        assert bare_asserts == [], f"Bare assert found in {py_file.name}: {len(bare_asserts)}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    assert root != "pickle", f"Forbidden pickle import in {py_file.name}"
                    assert not (
                        alias.name == "ghost.viz" or alias.name.startswith("ghost.viz.")
                    ), f"Forbidden ghost.viz import in {py_file.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                root = node.module.split(".")[0]
                assert root != "pickle", f"Forbidden pickle import in {py_file.name}"
                assert not (
                    node.module == "ghost.viz" or node.module.startswith("ghost.viz.")
                ), f"Forbidden ghost.viz import in {py_file.name}"
            elif isinstance(node, ast.Attribute) and node.attr in ("save", "load"):
                if isinstance(node.value, ast.Name) and node.value.id == "torch":
                    raise AssertionError(f"Forbidden torch.{node.attr} in {py_file.name}")


def test_atlas_public_exports_and_cli_parser() -> None:
    expected = (
        "build_ghost_atlas_v1",
        "verify_ghost_atlas_v1",
        "build_hf_dataset_card",
        "validate_hf_dataset_card_yaml",
        "atlas_cli_main",
        "build_atlas_cli_parser",
    )
    for name in expected:
        assert hasattr(ghost_atlas, name), f"Missing export {name!r} in ghost.atlas"
        assert name in ghost_atlas.__all__, f"Missing {name!r} in ghost.atlas.__all__"

    parser = build_parser()
    ns_build = parser.parse_args(["build", "--output-dir", "/tmp/out_atlas"])
    assert ns_build.command == "build"
    assert ns_build.output_dir == Path("/tmp/out_atlas")

    ns_verify = parser.parse_args(["verify", "--atlas-dir", "/tmp/out_atlas", "--no-datasets-check"])
    assert ns_verify.command == "verify"
    assert ns_verify.atlas_dir == Path("/tmp/out_atlas")
    assert ns_verify.no_datasets_check is True


def test_validate_hf_dataset_card_yaml_rejects_mismatch(tmp_path: Path) -> None:
    for rel in EXPECTED_HF_DATA_FILES.values():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"PAR1")

    valid_readme = f"""---
license: mit
configs:
- config_name: worlds
  data_files:
  - split: train
    path: worlds.parquet
- config_name: ghost_graphs
  data_files:
  - split: train
    path: ghost_graphs.parquet
- config_name: body_registry
  data_files:
  - split: train
    path: body_registry.parquet
- config_name: track3_inverse_pairs
  data_files:
  - split: train
    path: track3_inverse_pairs.parquet
- config_name: fault_closure_cases
  data_files:
  - split: train
    path: track4_ood/fault_closure_cases.parquet
---

```python
ds = load_dataset("{HF_DATASET_REPO_ID}", "worlds")
```
"""
    (tmp_path / "README.md").write_text(valid_readme, encoding="utf-8")
    parsed = validate_hf_dataset_card_yaml(tmp_path)
    assert parsed["valid"] is True
    assert set(parsed["configs"].keys()) == set(EXPECTED_HF_DATA_FILES.keys())

    # Mismatch in load_dataset config name must fail
    bad_readme = valid_readme.replace('"worlds")', '"nonexistent_cfg")')
    (tmp_path / "README.md").write_text(bad_readme, encoding="utf-8")
    with pytest.raises(ValueError, match="not declared in YAML configs"):
        validate_hf_dataset_card_yaml(tmp_path)

    # Missing Parquet file must fail
    (tmp_path / "README.md").write_text(valid_readme, encoding="utf-8")
    (tmp_path / "worlds.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="missing Parquet file"):
        validate_hf_dataset_card_yaml(tmp_path)


@pytest.mark.slow
def test_e2e_build_and_verify_ghost_atlas_v1_roundtrip_and_tamper(tmp_path: Path) -> None:
    atlas_dir = tmp_path / "ghost-atlas-v1"
    res = build_ghost_atlas_v1(atlas_dir, repo_root=REPO_ROOT)

    assert res["verified"] is True
    assert 0 < res["total_bytes"] < MAX_ATLAS_PACKAGE_BYTES
    assert set(res["hf_configs_verified"]) == set(EXPECTED_HF_DATA_FILES.keys())
    assert res["datasets_check"] in ("passed", "skipped_not_installed")

    # Track 1 roundtrip
    worlds_rows = load_worlds_parquet(atlas_dir / "worlds.parquet")
    assert {r["world_family"] for r in worlds_rows} == set(WORLD_FAMILIES)
    assert all("\n" not in r["description_1line"] for r in worlds_rows)

    graph_rows, graphs_by_id = load_ghost_graphs_parquet(atlas_dir / "ghost_graphs.parquet")
    assert {r["world_family"] for r in graph_rows} == set(WORLD_FAMILIES)

    body_entries = load_body_registry_parquet(atlas_dir / "body_registry.parquet")
    assert len(body_entries) >= 1

    # Track 2 roundtrip
    probe_g = next(iter(graphs_by_id.values()))
    t2 = validate_and_load_track2_bundle(
        atlas_dir / "track2_lora_wd", sample_probe_graph=probe_g
    )
    assert len(t2["trunks"]) >= 6
    assert "wd_teacher_6world" in t2["models"]
    assert "wd_student_reflow_6world" in t2["models"]
    assert t2["manifest"]["provenance_mode"] in (
        "full_weights",
        "pilot_or_smoke_weights",
        "metadata_with_available_weights",
    )

    # Track 3 roundtrip
    t3_rows, t3_weights = load_and_validate_track3_inverse_pairs(
        atlas_dir / "track3_inverse_pairs.parquet",
        atlas_dir / "track3_weights.safetensors",
        known_graph_ids=set(graphs_by_id.keys()),
    )
    assert len(t3_rows) == len(t3_weights) >= 6

    # Track 4 roundtrip
    t4 = load_and_validate_track4_ood(atlas_dir / "track4_ood")
    assert set(t4["detector"].per_cluster_thresholds.keys()) == set(WORLD_FAMILIES)
    assert len(t4["fault_closure_cases"]) >= 1
    assert "s5_transformer_collapse" in t4["open_challenges"]
    assert "shallow_layer_trap" in t4["open_challenges"]

    # CLI verify subcommand succeeds
    assert cli_main(["verify", "--atlas-dir", str(atlas_dir)]) == 0

    # Tamper detection via SHA-256 checksums
    manifest_p = atlas_dir / "manifest.json"
    orig_manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    orig_manifest["tampered"] = True
    manifest_p.write_text(json.dumps(orig_manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_ghost_atlas_v1(atlas_dir)
