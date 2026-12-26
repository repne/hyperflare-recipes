# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for Qwen4-35B-A3B IsoIndex planning, state layout, contracts, and sidecars."""

from __future__ import annotations

import gzip
import hashlib
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, ParameterScope, VisionParameters
from ignition.preparation import contract as ignition_contract, rebuild_manifest
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.contract import CodecEncoding, history_region
from ignition.preparation.execution import GraphSignature
from ignition.registry import ResolvedModel

from hyperflare_recipes.components.tether_geometry import TetherConfig
from hyperflare_recipes.fixtures.qsa import QSABenchmarkInputs
from hyperflare_recipes.recipes.qwen38 import contract as qwen38_contract, qsa_sharded
from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata, QSAState
from hyperflare_recipes.recipes.qwen38.export import disposable_ranges
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY as G
from hyperflare_recipes.recipes.qwen38.isoindex import (
    ISOINDEX_PAGE_TOKENS,
    ISOINDEX_SIDECAR_KEYS,
    IsoIndexParameters,
    IsoIndexQSAState,
    IsoIndexSidecar,
    isoindex_sentinels,
    isoindex_state_row_delta,
    isoindex_target_layer_page_bytes,
    isoindex_total_page_bytes,
    pack_isoindex_sidecar,
    qsa_state_tensors,
    resolve_qsa_binding_kwargs,
    unpack_isoindex_binding_kwargs,
)
from hyperflare_recipes.recipes.qwen38.isoindex_calibration import (
    BUNDLED_CALIBRATION_CORPUS,
    BUNDLED_CALIBRATION_LICENSES,
    CALIBRATION_VERSION,
    DEFAULT_DOMAIN_WEIGHTS,
    _MmapPLEStager,
    apply_index_query_norm_rope,
    calibration_cache_key,
    calibration_cache_path,
    calibration_corpus_sha256,
    ensure_calibrated_gauges,
    fit_multidomain_gauges_from_doc_moments,
    load_calibration_mix,
    select_strided_query_indices,
)
from hyperflare_recipes.recipes.qwen38.recipe import (
    QWEN4_35B_RECIPE as RECIPE,
    RECIPE as QWEN38_RECIPE,
)
from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout, HybridStatePool


def _require_b12x_isoindex():
    return pytest.importorskip("b12x.attention.isoindex")


def _require_module(module_name: str):
    try:
        __import__(module_name)
    except (ImportError, ModuleNotFoundError) as exc:
        pytest.skip(f"requires {module_name} ({exc})")
    import sys

    return sys.modules[module_name]


def _tether_config():
    raw = dict(
        model_type="qwen4_tether",
        tether_version=4,
        hidden_size=2048,
        hc_count=4,
        vocab_size=248320,
        d_draft=2048,
        intermediate_size=4096,
        num_draft_layers=5,
        self_num_heads=16,
        self_head_dim=128,
        use_gdn_state_readout=True,
        target_kv_layer_ids=[11, 19, 27, 35, 39],
        target_gdn_layer_ids=[10, 18, 26, 34, 38],
        use_trilinear_selector=True,
        use_dynamic_conv=True,
        use_ple_ngram=True,
    )
    return TetherConfig.from_dict(
        raw,
        target_hidden=G.hidden_size,
        target_vocabulary=G.vocab_size,
        target_hc_count=G.hc_count,
        target_qsa_layers=G.qsa_layers,
        target_gdn_layers=G.gdn_layers,
        target_kv_heads=G.num_key_value_heads,
        target_head_dim=G.head_dim,
        target_gdn_k_heads=G.linear_num_key_heads,
        target_gdn_v_heads=G.linear_num_value_heads,
    )


def _gpu(capability: tuple[int, int]):
    return SimpleNamespace(capability=capability)


def _fake_isoindex_qsa_state(
    *, pages: int = 4, slots: int = 5, lsb_bits: int = 4, position_axes: int = 1, kv_heads: int = 2
) -> IsoIndexQSAState:
    """Construct an IsoIndexQSAState directly on CPU without requiring b12x.attention.isoindex."""
    lsb_cols = 64 if lsb_bits == 4 else 32
    return IsoIndexQSAState(
        main_k_cache=torch.zeros((pages, 128, kv_heads, 256), dtype=torch.float8_e4m3fn),
        main_v_cache=torch.zeros((pages, 128, kv_heads, 256), dtype=torch.float8_e4m3fn),
        isoindex_msb=torch.zeros((pages, 32, 32), dtype=torch.uint8),
        isoindex_lsb=torch.zeros((pages, 32, lsb_cols), dtype=torch.uint8),
        isoindex_scale=torch.zeros((pages, 32), dtype=torch.float16),
        raw_k_ring=torch.zeros((slots, 4, 128), dtype=torch.bfloat16),
        raw_logical_positions=torch.full((slots, 4), -1, dtype=torch.int64),
        raw_rope_positions=torch.full((slots, 4, position_axes), -1, dtype=torch.int64),
        raw_interval_start_positions=torch.full((slots,), -1, dtype=torch.int64),
        lsb_bits=lsb_bits,
    )


def test_isoindex_cli_validation_and_calibration_dataset(tmp_path):
    custom_dataset = tmp_path / "custom_cal.jsonl"
    custom_dataset.write_text('{"text": "sample calibration text"}\n', encoding="utf-8")
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0], None)
    qwen_recipes = (RECIPE, QWEN38_RECIPE)

    args = parse_args(
        [
            "export",
            "qwen4-35b-a3b",
            "--language-model-only",
            "--isoindex",
            "--isoindex-calibration-dataset",
            str(custom_dataset),
            "--isoindex-z",
            "1.15",
        ],
        recipes=qwen_recipes,
    )
    params = preparation.resolve_parameters(model, args)
    assert params.isoindex.enabled
    assert params.isoindex.precision == "int6"
    assert params.isoindex.mode == "2+4b"
    assert params.isoindex.lsb_bits == 4
    assert params.isoindex.calibration_dataset == str(custom_dataset)
    assert params.isoindex.z_param == pytest.approx(1.15)

    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=model.checkpoint,
        root=params,
        defaults=RECIPE.parameters,
        gpus=(_gpu((12, 0)),),
        world_size=1,
        explicit_flags=frozenset({"--isoindex", "--isoindex-calibration-dataset", "--isoindex-z"}),
    )
    params.validate(ctx)
    assert params.adjust_page_tokens(64, ctx) == 128
    assert params.isoindex.status_parts(ctx) == ["IsoIndex int6 (2+4b)"]
    assert params.isoindex.reproduction_args(ctx) == [
        "--isoindex",
        "--isoindex-calibration-dataset",
        str(custom_dataset),
        "--isoindex-z",
        "1.15",
    ]
    serialized_on = params.to_dict(ctx)
    assert serialized_on["isoindex"] == {
        "enabled": True,
        "precision": "int6",
        "mode": "2+4b",
        "calibration_dataset": str(custom_dataset),
        "z_param": pytest.approx(1.15),
    }
    for bare_key in ("enabled", "precision", "calibration_dataset", "z_param"):
        assert bare_key not in serialized_on

    # Default export-time calibration works with bare --isoindex (defaults to int6 / 2+4b).
    auto_args = parse_args(
        ["export", "qwen4-35b-a3b", "--language-model-only", "--isoindex"],
        recipes=qwen_recipes,
    )
    auto_params = preparation.resolve_parameters(model, auto_args)
    assert auto_params.isoindex.enabled
    assert auto_params.isoindex.precision == "int6"
    assert auto_params.isoindex.mode == "2+4b"
    assert auto_params.isoindex.calibration_dataset is None
    auto_ctx = replace(ctx, root=auto_params, explicit_flags=frozenset({"--isoindex"}))
    auto_params.validate(auto_ctx)
    assert auto_params.isoindex.reproduction_args(auto_ctx) == ["--isoindex"]

    # Optional --isoindex-precision int4 selects 2+2b and works on SM121.
    int4_args = parse_args(
        [
            "export",
            "qwen4-35b-a3b",
            "--language-model-only",
            "--isoindex",
            "--isoindex-precision",
            "int4",
        ],
        recipes=qwen_recipes,
    )
    int4_params = preparation.resolve_parameters(model, int4_args)
    assert int4_params.isoindex.enabled
    assert int4_params.isoindex.precision == "int4"
    assert int4_params.isoindex.mode == "2+2b"
    assert int4_params.isoindex.lsb_bits == 2
    int4_ctx = replace(
        ctx,
        root=int4_params,
        gpus=(_gpu((12, 1)),),
        explicit_flags=frozenset({"--isoindex", "--isoindex-precision"}),
    )
    int4_params.validate(int4_ctx)
    assert int4_params.isoindex.status_parts(int4_ctx) == ["IsoIndex int4 (2+2b)"]
    assert int4_params.isoindex.reproduction_args(int4_ctx) == [
        "--isoindex",
        "--isoindex-precision",
        "int4",
    ]

    # Disabled status_parts, reproduction_args, to_dict, and page size remain unchanged.
    off_params = replace(params, isoindex=IsoIndexParameters())
    off_ctx = replace(ctx, root=off_params, explicit_flags=frozenset())
    assert off_params.adjust_page_tokens(64, off_ctx) == 64
    assert off_params.isoindex.status_parts(off_ctx) == []
    assert off_params.isoindex.reproduction_args(off_ctx) == []
    assert off_params.isoindex.to_dict(off_ctx) == {}
    serialized_off = off_params.to_dict(off_ctx)
    assert "isoindex" not in serialized_off
    for bare_key in ("enabled", "precision", "calibration_dataset", "z_param"):
        assert bare_key not in serialized_off

    # Non-Qwen4 recipe (qwen3.8-flash) does not expose IsoIndexParameters.
    assert not hasattr(QWEN38_RECIPE.parameters, "isoindex")
    with pytest.raises(SystemExit):
        parse_args(["export", "qwen3.8-flash", "--isoindex"], recipes=(QWEN38_RECIPE,))

    # Non-existent calibration dataset path fails.
    bad_path = replace(
        params,
        isoindex=IsoIndexParameters(enabled=True, calibration_dataset=str(tmp_path / "missing.jsonl")),
    )
    with pytest.raises(UsageError, match="does not exist"):
        bad_path.validate(replace(ctx, root=bad_path))

    # Sub-flags without --isoindex must fail both via CLI explicit_flags and via config/programmatic overrides.
    for bad_iso, flags in (
        (IsoIndexParameters(enabled=False, precision="int4"), frozenset({"--isoindex-precision"})),
        (IsoIndexParameters(enabled=False, precision="int4"), frozenset()),
        (IsoIndexParameters(enabled=False, precision="int6"), frozenset({"--isoindex-precision"})),
        (
            IsoIndexParameters(enabled=False, calibration_dataset=str(custom_dataset)),
            frozenset({"--isoindex-calibration-dataset"}),
        ),
        (IsoIndexParameters(enabled=False, calibration_dataset=str(custom_dataset)), frozenset()),
        (IsoIndexParameters(enabled=False, z_param=1.5), frozenset({"--isoindex-z"})),
        (IsoIndexParameters(enabled=False, z_param=1.5), frozenset()),
        (IsoIndexParameters(enabled=False, z_param=float("nan")), frozenset()),
        (IsoIndexParameters(enabled=False, z_param=True), frozenset()),
    ):
        bad_root = replace(params, isoindex=bad_iso)
        with pytest.raises(UsageError, match="requires --isoindex"):
            bad_root.validate(replace(ctx, root=bad_root, explicit_flags=flags))

    # Non-positive, non-finite, or boolean z fails when enabled.
    for bad_z in (0.0, -0.5, float("nan"), float("inf"), True):
        bad_root = replace(
            params,
            isoindex=IsoIndexParameters(enabled=True, z_param=bad_z),
        )
        with pytest.raises(UsageError, match="--isoindex-z"):
            bad_root.validate(replace(ctx, root=bad_root))

    # Non-SM120/121 GPU fails.
    with pytest.raises(UsageError, match="SM120/SM121"):
        params.validate(replace(ctx, gpus=(_gpu((10, 3)),)))

    # Non-128-aligned checkpoint context or prefill chunk fails.
    bad_checkpoint = replace(model.checkpoint, context=4096 + 64)
    with pytest.raises(UsageError, match="divisible by 128"):
        params.validate(replace(ctx, checkpoint=bad_checkpoint))
    bad_chunk_root = replace(params, prefill_chunk=64)
    with pytest.raises(UsageError, match="--prefill-chunk-size divisible by 128"):
        bad_chunk_root.validate(replace(ctx, root=bad_chunk_root))


def test_isoindex_validate_rejects_missing_b12x_isoindex_module(monkeypatch):
    import importlib.util

    params = replace(
        RECIPE.parameters,
        isoindex=IsoIndexParameters(enabled=True, precision="int6", z_param=1.0),
    )
    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=params,
        defaults=RECIPE.parameters,
        gpus=(_gpu((12, 0)),),
        world_size=1,
    )

    real_find_spec = importlib.util.find_spec

    def _missing_isoindex(name, *args, **kwargs):
        if name == "b12x.attention.isoindex":
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", _missing_isoindex)
    with pytest.raises(UsageError, match="b12x.attention.isoindex"):
        params.validate(ctx)

    def _missing_parent(name, *args, **kwargs):
        if name == "b12x.attention.isoindex":
            raise ModuleNotFoundError("No module named 'b12x'")
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", _missing_parent)
    with pytest.raises(UsageError, match="b12x.attention.isoindex"):
        params.validate(ctx)


def test_isoindex_manifest_parameters_scopes_and_weights_bytes(tmp_path):
    custom_dataset = tmp_path / "custom_cal.jsonl"
    custom_dataset.write_text('{"text": "custom calibration payload"}\n', encoding="utf-8")
    copied_dataset = tmp_path / "relocated" / "copied_cal.jsonl"
    copied_dataset.parent.mkdir()
    copied_dataset.write_text('{"text": "custom calibration payload"}\n', encoding="utf-8")

    # Disabled: zero IsoIndex or bare parameter keys leak into manifest_parameters.
    off_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=RECIPE.parameters,
        defaults=RECIPE.parameters,
        world_size=1,
    )
    assert RECIPE.parameters.isoindex.manifest_parameters(off_ctx) == []
    off_keys = {name for name, _, _ in RECIPE.parameters.manifest_parameters(off_ctx)}
    assert off_keys.isdisjoint(
        {
            "enabled",
            "precision",
            "calibration_dataset",
            "z_param",
            "isoindex.enabled",
            "isoindex.precision",
            "isoindex.calibration_dataset",
            "isoindex.z_param",
            "qwen4.isoindex_mode",
            "qwen4.isoindex_z",
            "qwen4.isoindex_calibration_spec",
        }
    )

    # Enabled: exact keys and scopes; precision/mode and calibration spec are TARGET_WEIGHT, z is DEPLOYMENT,
    # and the raw host filesystem path never enters TARGET_WEIGHT.
    params = replace(
        RECIPE.parameters,
        isoindex=IsoIndexParameters(
            enabled=True,
            precision="int6",
            calibration_dataset=str(custom_dataset),
            z_param=1.25,
        ),
    )
    ctx = replace(off_ctx, root=params)
    iso_entries = params.isoindex.manifest_parameters(ctx)
    expected_digest = f"calibrated:v{CALIBRATION_VERSION}:{calibration_corpus_sha256(custom_dataset)}"
    assert iso_entries == [
        ("qwen4.isoindex_mode", ParameterScope.TARGET_WEIGHT, "2+4b"),
        ("qwen4.isoindex_z", ParameterScope.DEPLOYMENT, 1.25),
        ("qwen4.isoindex_calibration_spec", ParameterScope.TARGET_WEIGHT, expected_digest),
    ]
    all_entries = params.manifest_parameters(ctx)
    all_keys = [name for name, _, _ in all_entries]
    assert len(all_keys) == len(set(all_keys)), "manifest_parameters must not emit duplicate keys"
    for bare in ("enabled", "precision", "calibration_dataset", "z_param"):
        assert bare not in all_keys
    target_weight_entries = {
        name: value for name, scope, value in all_entries if scope is ParameterScope.TARGET_WEIGHT
    }
    assert target_weight_entries["qwen4.isoindex_mode"] == "2+4b"
    assert target_weight_entries["qwen4.isoindex_calibration_spec"] == expected_digest
    assert "qwen4.isoindex_z" not in target_weight_entries
    assert str(custom_dataset) not in target_weight_entries.values()

    # Identical dataset at a different path preserves TARGET_WEIGHT entries for --reuse-weights.
    relocated = replace(
        params,
        isoindex=replace(params.isoindex, calibration_dataset=str(copied_dataset), z_param=1.5),
    )
    relocated_tw = {
        name: value
        for name, scope, value in relocated.manifest_parameters(replace(ctx, root=relocated))
        if scope is ParameterScope.TARGET_WEIGHT
    }
    assert relocated_tw == target_weight_entries

    # Changing precision (int6 -> int4) changes TARGET_WEIGHT because codec LUT shape changes (64 -> 16).
    int4_params = replace(
        params,
        isoindex=IsoIndexParameters(enabled=True, precision="int4", calibration_dataset=None, z_param=1.0),
    )
    int4_tw = {
        name: value
        for name, scope, value in int4_params.manifest_parameters(replace(ctx, root=int4_params))
        if scope is ParameterScope.TARGET_WEIGHT
    }
    assert int4_tw["qwen4.isoindex_mode"] == "2+2b"
    assert int4_tw["qwen4.isoindex_calibration_spec"] == (
        f"calibrated:v{CALIBRATION_VERSION}:{calibration_corpus_sha256()}"
    )
    assert int4_tw["qwen4.isoindex_mode"] != target_weight_entries["qwen4.isoindex_mode"]
    assert int4_tw["qwen4.isoindex_calibration_spec"] != target_weight_entries["qwen4.isoindex_calibration_spec"]

    # rebuild_manifest.from_plan accepts both disabled and enabled plans with no duplicate keys.
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0], None)
    for test_params in (RECIPE.parameters, params):
        plan = SimpleNamespace(
            recipe=RECIPE,
            checkpoint=RECIPE.checkpoints[0],
            parameters=test_params,
            gpus=(_gpu((12, 0)),),
            world_size=1,
        )
        manifest = rebuild_manifest.from_plan(model, plan)
        by_key = {item["key"]: item for item in manifest["parameters"]}
        if test_params.isoindex.enabled:
            assert by_key["qwen4.isoindex_mode"]["scope"] == ParameterScope.TARGET_WEIGHT.value
            assert by_key["qwen4.isoindex_z"]["scope"] == ParameterScope.DEPLOYMENT.value
            assert by_key["qwen4.isoindex_calibration_spec"]["scope"] == ParameterScope.TARGET_WEIGHT.value
        else:
            assert "qwen4.isoindex_mode" not in by_key
            assert "enabled" not in by_key

    base_weights = RECIPE.weights_bytes(RECIPE.checkpoints[0], 1, RECIPE.parameters)
    iso_weights = RECIPE.weights_bytes(RECIPE.checkpoints[0], 1, params)
    assert iso_weights > base_weights

    # Contexts below the 16,384-token calibration truncation cap carry distinct TARGET_WEIGHT
    # calibration specs so --reuse-weights does not mix truncated and full-length calibrated gauges.
    ctx_8k = replace(ctx, checkpoint=replace(RECIPE.checkpoints[0], context=8192))
    ctx_4k = replace(ctx, checkpoint=replace(RECIPE.checkpoints[0], context=4096))
    ctx_16k = replace(ctx, checkpoint=replace(RECIPE.checkpoints[0], context=16384))
    digest_8k = dict((k, v) for k, _, v in params.isoindex.manifest_parameters(ctx_8k))[
        "qwen4.isoindex_calibration_spec"
    ]
    digest_4k = dict((k, v) for k, _, v in params.isoindex.manifest_parameters(ctx_4k))[
        "qwen4.isoindex_calibration_spec"
    ]
    digest_16k = dict((k, v) for k, _, v in params.isoindex.manifest_parameters(ctx_16k))[
        "qwen4.isoindex_calibration_spec"
    ]
    assert digest_8k == f"{expected_digest}:max8192"
    assert digest_4k == f"{expected_digest}:max4096"
    assert digest_16k == expected_digest
    assert len({digest_4k, digest_8k, digest_16k}) == 3


@pytest.mark.parametrize("precision,lsb_bits,expected_idx_page_bytes", [
    ("int6", 4, 3136),
    ("int4", 2, 2112),
])
@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("lmo", [True, False])
def test_isoindex_rank_cost_and_page_accounting(precision, lsb_bits, expected_idx_page_bytes, world_size, lmo):
    _require_b12x_isoindex()
    local_kv_heads = max(1, G.num_key_value_heads // world_size)
    expected_layer_bytes = 2 * (128 * local_kv_heads * 256) + expected_idx_page_bytes
    assert isoindex_target_layer_page_bytes(world_size=world_size, lsb_bits=lsb_bits) == expected_layer_bytes

    pos_axes = 1 if lmo else 3
    vision = VisionParameters(image_concurrency=0 if lmo else 1, separable_encoder=True)

    # Plain (no speculation)
    plain_params = replace(
        RECIPE.parameters,
        speculation=None,
        vision=vision,
        isoindex=IsoIndexParameters(enabled=True, precision=precision),
    )
    plain_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=plain_params,
        defaults=RECIPE.parameters,
        world_size=world_size,
    )
    adjusted_plain = plain_params.adjust_rank_costs(RECIPE.plain_ranks[world_size], plain_ctx)
    expected_plain_layout = HybridStateLayout.build(
        speculative_tokens=0,
        world_size=world_size,
        geometry=G,
        page_size=128,
        position_axes=pos_axes,
        isoindex_lsb_bits=lsb_bits,
    )
    assert adjusted_plain.page_bytes == 10 * expected_layer_bytes
    assert adjusted_plain.state_row_bytes == expected_plain_layout.row_bytes
    assert adjusted_plain.page_bytes == isoindex_total_page_bytes(
        world_size=world_size, lsb_bits=lsb_bits, include_classic_mtp_draft=False
    )

    # vision=None must also map to language-model-only position_axes=1.
    if lmo:
        no_vision_params = replace(plain_params, vision=None)
        no_vision_ctx = replace(plain_ctx, root=no_vision_params)
        adjusted_no_vision = no_vision_params.adjust_rank_costs(RECIPE.plain_ranks[world_size], no_vision_ctx)
        assert adjusted_no_vision == adjusted_plain

    # Classic MTP (draft layer 40 stays QSA at 128 tok/page)
    mtp_params = replace(
        RECIPE.parameters,
        speculation=replace(RECIPE.parameters.speculation, method="mtp", draft_tokens=7),
        vision=vision,
        isoindex=IsoIndexParameters(enabled=True, precision=precision),
    )
    mtp_ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=mtp_params,
        defaults=RECIPE.parameters,
        world_size=world_size,
    )
    adjusted_mtp = mtp_params.adjust_rank_costs(RECIPE.ranks[world_size], mtp_ctx)
    expected_mtp_layout = HybridStateLayout.build(
        speculative_tokens=7,
        world_size=world_size,
        geometry=G,
        page_size=128,
        position_axes=pos_axes,
        isoindex_lsb_bits=lsb_bits,
    )
    assert adjusted_mtp.state_row_bytes == expected_mtp_layout.row_bytes
    assert adjusted_mtp.page_bytes == isoindex_total_page_bytes(
        world_size=world_size, lsb_bits=lsb_bits, include_classic_mtp_draft=True
    )

    # Classic MTP with --mtp-draft-tokens 0 still retains draft state and draft KV pages.
    mtp0_params = replace(
        RECIPE.parameters,
        speculation=replace(
            RECIPE.parameters.speculation,
            method="mtp",
            draft_tokens=0,
            mtp_only=False,
            graph_budget=None,
        ),
        vision=vision,
        isoindex=IsoIndexParameters(enabled=True, precision=precision),
    )
    adjusted_mtp0 = mtp0_params.adjust_rank_costs(
        RECIPE.ranks[world_size], replace(mtp_ctx, root=mtp0_params)
    )
    assert adjusted_mtp0 == adjusted_mtp

    # DFlash2 (draft KV rings unchanged; target QSA delta matches isoindex_state_row_delta)
    if "dflash2" in RECIPE.speculative_methods and world_size in RECIPE.speculative_methods["dflash2"].ranks:
        dflash_params = replace(
            RECIPE.parameters,
            speculation=replace(RECIPE.parameters.speculation, method="dflash2", draft_tokens=7),
            vision=vision,
            isoindex=IsoIndexParameters(enabled=True, precision=precision),
        )
        dflash_ctx = ParameterContext(
            recipe=RECIPE,
            checkpoint=RECIPE.checkpoints[0],
            root=dflash_params,
            defaults=RECIPE.parameters,
            world_size=world_size,
        )
        base_dflash_rank = RECIPE.speculative_methods["dflash2"].ranks[world_size]
        adjusted_dflash = dflash_params.adjust_rank_costs(base_dflash_rank, dflash_ctx)
        expected_delta = isoindex_state_row_delta(
            world_size=world_size,
            lsb_bits=lsb_bits,
            speculative_tokens=7,
            position_axes=pos_axes,
            include_classic_mtp_draft=False,
            geometry=G,
        )
        assert adjusted_dflash.state_row_bytes == base_dflash_rank.state_row_bytes + expected_delta
        assert adjusted_dflash.page_bytes == 10 * expected_layer_bytes

    # Tether (zero draft KV ring, 10 target IsoIndex layers)
    if world_size == 1:
        tether_params = replace(
            RECIPE.parameters,
            speculation=replace(RECIPE.parameters.speculation, method="tether", draft_tokens=7),
            vision=vision,
            isoindex=IsoIndexParameters(enabled=True, precision=precision),
        )
        tether_ctx = ParameterContext(
            recipe=RECIPE,
            checkpoint=RECIPE.checkpoints[0],
            root=tether_params,
            defaults=RECIPE.parameters,
            world_size=1,
        )
        adjusted_tether = tether_params.adjust_rank_costs(
            RECIPE.speculative_methods["tether"].ranks[1], tether_ctx
        )
        expected_tether_layout = HybridStateLayout.build(
            speculative_tokens=7,
            world_size=1,
            draft_config=_tether_config(),
            geometry=G,
            page_size=128,
            position_axes=pos_axes,
            isoindex_lsb_bits=lsb_bits,
        )
        assert adjusted_tether.state_row_bytes == expected_tether_layout.row_bytes
        assert adjusted_tether.page_bytes == 10 * expected_layer_bytes


@pytest.mark.parametrize("lsb_bits,lsb_cols", [(4, 64), (2, 32)])
@pytest.mark.parametrize("position_axes", [1, 3])
def test_isoindex_hybrid_state_layout_and_pool_cpu(lsb_bits, lsb_cols, position_axes):
    _require_b12x_isoindex()
    layout = HybridStateLayout.build(
        speculative_tokens=7,
        world_size=1,
        geometry=G,
        page_size=128,
        position_axes=position_axes,
        isoindex_lsb_bits=lsb_bits,
    )
    assert layout.page_size == 128
    assert layout.position_axes == position_axes
    assert layout.isoindex_lsb_bits == lsb_bits
    assert layout.row_bytes % 256 == 0
    for layer in G.qsa_layers:
        assert layout.region(f"qsa.{layer}.boundary_key").shape == (128, 2, 256)
        assert layout.region(f"qsa.{layer}.boundary_value").shape == (128, 2, 256)
        assert layout.region(f"qsa.{layer}.boundary_msb").shape == (32, 32)
        assert layout.region(f"qsa.{layer}.boundary_msb").dtype == torch.uint8
        assert layout.region(f"qsa.{layer}.boundary_lsb").shape == (32, lsb_cols)
        assert layout.region(f"qsa.{layer}.boundary_lsb").dtype == torch.uint8
        assert layout.region(f"qsa.{layer}.boundary_scale").shape == (32,)
        assert layout.region(f"qsa.{layer}.boundary_scale").dtype == torch.float16
        ring_cap = layout.region(f"qsa.{layer}.raw_keys").shape[0]
        assert layout.region(f"qsa.{layer}.raw_rope").shape == (ring_cap, position_axes)
        with pytest.raises(KeyError):
            layout.region(f"qsa.{layer}.boundary_selector")

    # Classic MTP draft layer keeps BF16 selector boundary at 128 tokens/page (32 groups).
    assert layout.region("draft_boundary_selector").shape == (32, 128)
    assert layout.region("draft_boundary_key").shape == (128, 2, 256)

    pool = HybridStatePool.allocate(
        2,
        "cpu",
        speculative_tokens=7,
        world_size=1,
        geometry=G,
        page_size=128,
        position_axes=position_axes,
        isoindex_lsb_bits=lsb_bits,
    )
    assert pool.backing.shape == (2, layout.row_bytes)
    msb = pool.region("qsa.3.boundary_msb")
    assert msb.shape == (2, 32, 32)
    assert msb.untyped_storage().data_ptr() == pool.backing.data_ptr()
    assert msb.data_ptr() - pool.backing.data_ptr() == layout.region("qsa.3.boundary_msb").offset

    # Non-IsoIndex hybrid state must reject position_axes=1 because native QSA stores 3-axis MRoPE.
    with pytest.raises(ValueError, match="non-IsoIndex hybrid state requires position_axes=3"):
        HybridStateLayout.build(
            speculative_tokens=0,
            world_size=1,
            geometry=G,
            page_size=64,
            position_axes=1,
            isoindex_lsb_bits=None,
        )


@pytest.mark.parametrize("lsb_bits,expected_idx_bytes", [(4, 3136), (2, 2112)])
def test_isoindex_qsa_state_contract_and_disposable_ranges(lsb_bits, expected_idx_bytes):
    _require_b12x_isoindex()
    state = IsoIndexQSAState.allocate(
        pages=4,
        slots=5,
        device="cpu",
        lsb_bits=lsb_bits,
        page_size=128,
        position_axes=1,
        draft_tokens=0,
        kv_heads=2,
    )
    assert not hasattr(state, "compressed_k_cache")
    assert state.selector_cache_anchor is state.isoindex_msb
    assert state.main_k_cache.shape == (4, 128, 2, 256)
    assert state.main_v_cache.shape == (4, 128, 2, 256)
    assert state.isoindex_msb.shape == (4, 32, 32)
    assert state.isoindex_lsb.shape == (4, 32, 64 if lsb_bits == 4 else 32)
    assert state.isoindex_scale.shape == (4, 32)
    assert state.raw_rope_positions.shape == (5, 4, 1)

    idx_bytes_per_page = (
        state.isoindex_msb.nbytes + state.isoindex_lsb.nbytes + state.isoindex_scale.nbytes
    ) // 4
    assert idx_bytes_per_page == expected_idx_bytes

    resized = state.resize_pages_for_preparation(8)
    assert resized.main_k_cache.shape[0] == 8
    assert resized.isoindex_msb.shape[0] == 8
    assert resized.raw_k_ring.data_ptr() == state.raw_k_ring.data_ptr()

    ranges = disposable_ranges(cache={3: state})
    assert len(ranges) == 6
    assert sum(length for _, length in ranges) == sum(
        getattr(state, f).nbytes for f in (*IsoIndexQSAState.PAGE_FIELDS, "raw_k_ring")
    )

    pool = HybridStatePool.allocate(
        2,
        "cpu",
        speculative_tokens=0,
        world_size=1,
        geometry=G,
        page_size=128,
        position_axes=1,
        isoindex_lsb_bits=lsb_bits,
    )
    buffers = {
        "state_pool": pool.backing,
        "request_pending_token": torch.zeros((4,), dtype=torch.int64),
        "page_tables": torch.zeros((4, 32), dtype=torch.int32),
        "request_state_rows": torch.zeros((4, 8), dtype=torch.int64),
        "row_slot_ids": torch.zeros((4,), dtype=torch.int32),
        "row_generations": torch.zeros((4,), dtype=torch.int64),
        "live_rows": torch.zeros((1,), dtype=torch.int32),
        "query_lengths": torch.zeros((4,), dtype=torch.int32),
        "sample_enabled": torch.zeros((4,), dtype=torch.bool),
        "sampling_grammar_mask": torch.zeros((4, 1), dtype=torch.uint32),
        "completion_records": torch.zeros((2, 4, 8), dtype=torch.int64),
        "frame_index": torch.zeros((1,), dtype=torch.int32),
        "submission_sequence": torch.zeros((1,), dtype=torch.int64),
    }
    regions = [
        history_region(
            buffers,
            f"cache.3.{name}",
            getattr(state, name),
            contract_proto.PAGED_KEY_VALUE,
            tokens_per_record=4 if name in ("isoindex_msb", "isoindex_lsb", "isoindex_scale") else 1,
        )
        for name in IsoIndexQSAState.PAGE_FIELDS
    ]
    codec = ignition_contract.codec_layout(
        pool, regions, buffers, field_encoding=qwen38_contract.checkpoint_encoding
    )
    assert codec["fields"]
    signatures = {
        "decode1": GraphSignature(
            "decode",
            1,
            1,
            (
                "request_state_rows",
                "row_slot_ids",
                "row_generations",
                "live_rows",
                "page_tables",
                "query_lengths",
                "sample_enabled",
                "sampling_grammar_mask",
            ),
            speculation_enabled=False,
        )
    }
    prepared_contract = qwen38_contract.prepare(
        signatures, buffers, pool, image_slots=0, page_tokens=128, draft_lag=None, regions=regions
    )
    assert prepared_contract["cache"]["page_tokens"] == 128
    assert len(prepared_contract["cache"]["regions"]) == 6
    assert prepared_contract["cache"]["codec_layout"]["fields"]


def test_isoindex_export_disposable_ranges_and_contract_encodings_cpu():
    iso_state = _fake_isoindex_qsa_state(pages=3, slots=4, lsb_bits=4)
    draft_state = QSAState.allocate(pages=3, slots=4, device=torch.device("cpu"), page_size=128)
    assert iso_state.selector_cache_anchor is iso_state.isoindex_msb
    assert draft_state.selector_cache_anchor is draft_state.compressed_k_cache

    resized = iso_state.resize_pages_for_preparation(6)
    assert resized.main_k_cache.shape == (6, 128, 2, 256)
    assert resized.isoindex_msb.shape == (6, 32, 32)
    assert resized.isoindex_lsb.shape == (6, 32, 64)
    assert resized.isoindex_scale.shape == (6, 32)
    assert resized.raw_k_ring.data_ptr() == iso_state.raw_k_ring.data_ptr()

    # Mixed target IsoIndex layer + classic MTP native QSA draft layer.
    ranges = disposable_ranges(cache={3: iso_state, 40: draft_state})
    assert len(ranges) == 10
    expected_bytes = sum(
        getattr(iso_state, name).nbytes for name in (*IsoIndexQSAState.PAGE_FIELDS, "raw_k_ring")
    ) + sum(
        getattr(draft_state, name).nbytes for name in (*QSAState.PAGE_FIELDS, "raw_k_ring")
    )
    assert sum(length for _, length in ranges) == expected_bytes

    # Checkpoint encodings classify 512-byte-per-token pages (kv_heads=2) as FP8_PAGE_512 and
    # 256-byte-per-token TP2/TP4 pages (kv_heads=1) and bit-plane caches as BYTES.
    assert (
        qwen38_contract.checkpoint_encoding("cache.3.main_k_cache", torch.float8_e4m3fn, (128, 2, 256))
        == CodecEncoding.FP8_PAGE_512
    )
    assert (
        qwen38_contract.checkpoint_encoding("cache.3.main_v_cache", torch.float8_e4m3fn, (128, 1, 256))
        == CodecEncoding.BYTES
    )
    assert (
        qwen38_contract.checkpoint_encoding("cache.3.main_v_cache", torch.float8_e4m3fn, (64, 1, 256))
        == CodecEncoding.BYTES
    )
    assert (
        qwen38_contract.checkpoint_encoding("cache.3.isoindex_msb", torch.uint8, (32, 32))
        == CodecEncoding.BYTES
    )
    assert (
        qwen38_contract.checkpoint_encoding("cache.3.isoindex_scale", torch.float16, (32,))
        == CodecEncoding.BYTES
    )


def test_isoindex_sidecar_load_gauges_cpu(tmp_path):
    b12x_isoindex = _require_b12x_isoindex()
    synthetic_gauges = {layer: b12x_isoindex.build_identity_gauge("cpu") for layer in G.qsa_layers}
    st_path = tmp_path / "synthetic.safetensors"
    b12x_isoindex.save_gauges(synthetic_gauges, st_path)

    loaded = IsoIndexSidecar.load(
        lsb_bits=2,
        z_param=1.1,
        device="cpu",
        qsa_layers=G.qsa_layers,
        gauges_path=st_path,
    )
    assert loaded.sha256 == b12x_isoindex.gauge_file_sha256(st_path)
    assert tuple(loaded.layers.keys()) == G.qsa_layers
    assert loaded.tables.lsb_bits == 2
    assert loaded.allocated_bytes > 0
    assert loaded.layers[3].GQ_nope.shape == (64, 64)
    assert loaded.tables.lut.shape == (16,)
    unpacked = unpack_isoindex_binding_kwargs(
        pack_isoindex_sidecar(loaded.layers[3], loaded.tables), lsb_bits=2
    )
    assert unpacked["gauge"].GQ_nope.shape == (64, 64)
    assert unpacked["tables"].lut.shape == (16,)


def test_isoindex_pack_unpack_and_state_tensor_helpers_cpu(monkeypatch):
    import hyperflare_recipes.recipes.qwen38.isoindex as iso_mod

    gauge = SimpleNamespace(
        mu_k_nope=torch.zeros(64),
        gq_rope=torch.ones(64),
        gk_rope=torch.ones(64),
        GQ_nope=torch.eye(64),
        GK_nope=torch.eye(64),
        rad128=torch.ones(128),
    )
    tables = SimpleNamespace(
        lut=torch.zeros(64),
        sub_thresh=torch.zeros(16),
    )
    packed = pack_isoindex_sidecar(gauge, tables)
    assert tuple(packed.keys()) == ISOINDEX_SIDECAR_KEYS

    fake_mod = SimpleNamespace(
        IsoIndexGauge=SimpleNamespace(from_validated=lambda **kw: SimpleNamespace(kind="gauge", **kw)),
        IsoIndexTables=lambda **kw: SimpleNamespace(kind="tables", **kw),
    )
    monkeypatch.setattr(iso_mod, "b12x_isoindex_module", lambda: fake_mod)

    flat = {"main_k_cache": torch.zeros(1), **packed}
    # resolve_qsa_binding_kwargs is a passthrough when lsb_bits is None and unpacks otherwise.
    assert resolve_qsa_binding_kwargs(flat, None) is flat
    unpacked = resolve_qsa_binding_kwargs(flat, 4)
    # Caller's dict is not mutated.
    assert "gauge_mu_k_nope" in flat
    assert set(unpacked.keys()) == {"main_k_cache", "gauge", "tables"}
    assert unpacked["gauge"].kind == "gauge"
    assert unpacked["gauge"].GQ_nope is gauge.GQ_nope
    assert unpacked["tables"].kind == "tables"
    assert unpacked["tables"].lsb_bits == 4
    assert unpacked["tables"].lut is tables.lut

    # qsa_state_tensors extracts only tensor fields and excludes scalar metadata like lsb_bits.
    iso_state = _fake_isoindex_qsa_state(pages=2, slots=3, lsb_bits=4)
    tensors = qsa_state_tensors(iso_state)
    assert "lsb_bits" not in tensors
    assert set(tensors) == {
        *IsoIndexQSAState.PAGE_FIELDS,
        "raw_k_ring",
        "raw_logical_positions",
        "raw_rope_positions",
        "raw_interval_start_positions",
    }


def test_isoindex_sentinels_and_mixed_state_cpu():
    rows = 4
    valid = torch.tensor([True, True, False, True, False])
    row_ids = torch.tensor([0, 2, -1, 4, 1], dtype=torch.int64)
    positions = torch.tensor([10, 129, -1, 55, 7], dtype=torch.int64)
    seq_lens = torch.tensor([11, 0, 130, 0], dtype=torch.int32)
    raw_slots = torch.tensor([1, -1, 3, -1], dtype=torch.int64)

    iso_req, iso_pos, iso_seq, iso_raw = isoindex_sentinels(
        valid, row_ids, positions, seq_lens, raw_slots, rows
    )
    # Row index 4 is out of bounds (>= rows), so it maps to the sentinel row as well.
    assert iso_req.tolist() == [0, 2, 4, 4, 4]
    assert iso_pos.tolist() == [10, 129, 0, 0, 0]
    assert iso_seq.tolist() == [11, 0, 130, 0, 0]
    assert iso_raw.tolist() == [1, -1, 3, -1, -1]

    # PreparedMixedState picks up page_size=128 and builds exact IsoIndex sentinels in combine_runtime.
    from hyperflare_recipes.components.recurrent import DeltaMetadata
    from hyperflare_recipes.recipes.qwen38.decoder_state import DecoderInputs
    from hyperflare_recipes.recipes.qwen38.mixed_state import MixedPacking, PreparedMixedState, role_inputs
    from hyperflare_recipes.recipes.qwen38.ple import PLEMetadata, PLEScratch

    device = torch.device("cpu")
    batch, width, prefill_cap = 2, 1, 4
    total_tokens = prefill_cap + (batch - 1) * width
    inputs = DecoderInputs.allocate(device, context=512, tokens=total_tokens, capacity=4, vision=False, page_size=128)
    inputs.row_slot_ids[:2].copy_(torch.tensor([0, 2], dtype=torch.int32))
    inputs.live_rows.fill_(2)
    inputs.prefill_row.fill_(1)
    inputs.query_lengths[:2].copy_(torch.tensor([1, 2], dtype=torch.int32))

    pool = SimpleNamespace(layout=SimpleNamespace(page_size=128, isoindex_lsb_bits=4))
    p_inputs = role_inputs(inputs, prefill_cap)
    d_inputs = role_inputs(inputs, batch * width)
    packing = MixedPacking(inputs, p_inputs, d_inputs, batch, width, prefill_cap)
    packing.upload_roles()
    prompt_stub = SimpleNamespace(requests=SimpleNamespace(), pool=pool, tokens=prefill_cap, gdn=object(), ple=object())
    decode_stub = SimpleNamespace(tokens=batch * width, gdn=object(), ple=object())
    scratch = SimpleNamespace(
        prompt_gdn=SimpleNamespace(rows=lambda n: n),
        decode_gdn=SimpleNamespace(rows=lambda n: n),
        prompt_ple=PLEScratch.allocate(prefill_cap, device, hidden_size=4),
        decode_ple=PLEScratch.allocate(batch * width, device, hidden_size=4),
        prompt_hidden=torch.zeros((prefill_cap, 4)),
        decode_hidden=torch.zeros((batch * width, 4)),
    )
    mixed = PreparedMixedState(
        packing, prompt_stub, decode_stub, scratch, prompt_residual=None, decode_residual=None
    )
    assert mixed.page_size == 128
    assert mixed.has_isoindex is True
    assert mixed.qsa.main_block_table.shape == (batch, 4)
    assert mixed.qsa.iso_request_ids.shape == (total_tokens,)
    assert mixed.qsa.iso_sequence_lengths.shape == (batch + 1,)
    assert mixed.qsa.iso_raw_state_slot_ids.shape == (batch + 1,)
    assert (mixed.qsa.iso_request_ids == batch).all()
    assert (mixed.qsa.iso_sequence_lengths == 0).all()
    assert (mixed.qsa.iso_raw_state_slot_ids == -1).all()

    # Exercise combine_runtime with 1 decode token on row 0 (pos 127) and 2 prefill tokens on row 1 (pos 128, 129).
    p_gdn = DeltaMetadata.allocate(1, device)
    p_gdn.query_start_loc.copy_(torch.tensor([0, 2], dtype=torch.int32))
    p_gdn.num_tokens.fill_(2)
    p_qsa = QSAMetadata.allocate(tokens=prefill_cap, batch=1, context=512, device=device, page_size=128, isoindex=True)
    p_qsa.request_ids[:2].fill_(0)
    p_qsa.query_positions[:2].copy_(torch.tensor([128, 129], dtype=torch.int64))
    p_qsa.sequence_lengths.fill_(130)
    p_qsa.raw_state_slot_ids.fill_(3)
    p_qsa.slot_mapping[:2].copy_(torch.tensor([384, 385], dtype=torch.int64))
    p_ple = PLEMetadata(torch.tensor([10, 11, 0, 0]), p_gdn.query_start_loc, torch.zeros((1, 2), dtype=torch.int64),
                        p_gdn.convolution_slots, p_gdn.fresh, p_gdn.accepted_tokens, p_gdn.num_seqs, p_gdn.num_tokens)
    p_rt = SimpleNamespace(gdn=p_gdn, qsa=p_qsa, ple=p_ple, values={"active": torch.tensor([1], dtype=torch.int32)})

    d_gdn = DeltaMetadata.allocate(batch, device)
    d_gdn.query_start_loc.copy_(torch.tensor([0, 1, 1], dtype=torch.int32))
    d_gdn.num_tokens.fill_(1)
    d_qsa = QSAMetadata.allocate(tokens=batch * width, batch=batch, context=512, device=device, page_size=128, isoindex=True)
    d_qsa.request_ids[0] = 0
    d_qsa.query_positions[0] = 127
    d_qsa.sequence_lengths.copy_(torch.tensor([128, 0], dtype=torch.int32))
    d_qsa.raw_state_slot_ids.copy_(torch.tensor([1, -1], dtype=torch.int64))
    d_qsa.slot_mapping[0] = 127
    d_ple = PLEMetadata(torch.tensor([20, 0]), d_gdn.query_start_loc, torch.zeros((batch, 2), dtype=torch.int64),
                        d_gdn.convolution_slots, d_gdn.fresh, d_gdn.accepted_tokens, d_gdn.num_seqs, d_gdn.num_tokens)
    d_rt = SimpleNamespace(gdn=d_gdn, qsa=d_qsa, ple=d_ple, values={"active": torch.tensor([1, 0], dtype=torch.int32)})

    combined = mixed.combine_runtime(packing, p_rt, d_rt)
    # 3 live tokens [decode row 0, prompt row 1, prompt row 1], 2 inactive tail tokens mapped to sentinel row 2.
    assert combined.qsa.request_ids.tolist() == [0, 1, 1, -1, -1]
    assert combined.qsa.iso_request_ids.tolist() == [0, 1, 1, 2, 2]
    assert combined.qsa.iso_query_positions.tolist() == [127, 128, 129, 0, 0]
    assert combined.qsa.iso_sequence_lengths.tolist() == [128, 130, 0]
    assert combined.qsa.iso_raw_state_slot_ids.tolist() == [1, 3, -1]


@pytest.mark.parametrize("is_isoindex", [False, True])
def test_qsa_benchmark_inputs_native_and_isoindex_cpu(is_isoindex):
    page_size = 128 if is_isoindex else 64
    batch, rows, pages, context = 2, 4, 8, 8 * page_size
    caps = SimpleNamespace(
        max_batch=batch,
        main_page_size=page_size,
        max_seq_len=context,
        num_main_cache_pages=pages,
        num_compressed_cache_pages=pages,
        max_speculative_tokens=0,
        raw_ring_capacity=4,
    )
    shared_gauge = object()
    shared_tables = object()
    binding = {
        "main_k_cache": torch.zeros((1, page_size, 2, 256), dtype=torch.float8_e4m3fn),
        "main_v_cache": torch.zeros((1, page_size, 2, 256), dtype=torch.float8_e4m3fn),
        "raw_k_ring": torch.zeros((batch, 4, 128), dtype=torch.bfloat16),
        "raw_logical_positions": torch.full((batch, 4), -1, dtype=torch.int64),
        "raw_rope_positions": torch.full((batch, 4, 1 if is_isoindex else 3), -1, dtype=torch.int64),
        "raw_interval_start_positions": torch.full((batch,), -1, dtype=torch.int64),
        "main_block_table": torch.full((batch, 8), -1, dtype=torch.int32),
        "compressed_block_table": torch.full((batch, 8), -1, dtype=torch.int32),
        "raw_state_slot_ids": torch.full((batch,), -1, dtype=torch.int64),
        "index_q_norm_weight": torch.zeros((128,), dtype=torch.float32),
        "index_k_norm_weight": torch.zeros((128,), dtype=torch.float32),
        "rope_cos": torch.ones((context, 32), dtype=torch.float32),
        "rope_sin": torch.zeros((context, 32), dtype=torch.float32),
        "k_descale": torch.ones((1,), dtype=torch.float32),
        "v_descale": torch.ones((1,), dtype=torch.float32),
    }
    if is_isoindex:
        binding.update(
            isoindex_msb=torch.zeros((1, 32, 32), dtype=torch.uint8),
            isoindex_lsb=torch.zeros((1, 32, 64), dtype=torch.uint8),
            isoindex_scale=torch.zeros((1, 32), dtype=torch.float16),
            gauge=shared_gauge,
            tables=shared_tables,
        )
    else:
        binding["compressed_k_cache"] = torch.zeros((1, 16, 128), dtype=torch.bfloat16)

    dynamic = {
        "query": torch.zeros((rows, 16, 256), dtype=torch.bfloat16),
        "index_query": torch.zeros((rows, 4, 128), dtype=torch.bfloat16),
        "raw_index_key": torch.zeros((rows, 128), dtype=torch.bfloat16),
        "request_ids": torch.full((rows,), -1, dtype=torch.int64),
        "query_positions": torch.full((rows,), -1, dtype=torch.int64),
        "rope_positions": torch.full((rows, 1 if is_isoindex else 3), -1, dtype=torch.int64),
        "query_start_loc": torch.zeros((batch + 1,), dtype=torch.int32),
        "sequence_lengths": torch.zeros((batch,), dtype=torch.int32),
        "num_accepted_tokens": torch.zeros((batch,), dtype=torch.int32),
        "is_prefilling": torch.zeros((batch,), dtype=torch.bool),
    }
    if is_isoindex:
        dynamic.update(
            iso_request_ids=torch.full((rows,), batch, dtype=torch.int64),
            iso_query_positions=torch.zeros((rows,), dtype=torch.int64),
            iso_sequence_lengths=torch.zeros((batch + 1,), dtype=torch.int32),
            iso_raw_state_slot_ids=torch.full((batch + 1,), -1, dtype=torch.int64),
        )

    fixture = QSABenchmarkInputs(caps, binding, dynamic)
    assert fixture.nbytes > 0
    if is_isoindex:
        assert fixture.binding["gauge"] is shared_gauge
        assert fixture.binding["tables"] is shared_tables
        assert fixture.binding["isoindex_msb"].shape[0] == pages
        assert fixture.binding["isoindex_scale"].eq(1.0).all()
        assert fixture.dynamic["iso_sequence_lengths"][batch].item() == 0
        assert fixture.dynamic["iso_raw_state_slot_ids"][batch].item() == -1
        before_msb = fixture.binding["isoindex_msb"].clone()
        fixture.binding["isoindex_msb"].zero_()
        fixture.produce()
        assert torch.equal(fixture.binding["isoindex_msb"], before_msb)
    else:
        assert fixture.binding["compressed_k_cache"].shape[0] == pages
        before_comp = fixture.binding["compressed_k_cache"].clone()
        fixture.binding["compressed_k_cache"].zero_()
        fixture.produce()
        assert torch.equal(fixture.binding["compressed_k_cache"], before_comp)


def test_isoindex_sharded_qsa_workspace_and_decode_eligibility_cpu():
    assert qsa_sharded.sharded_decode_max_rows(context=1048576, max_rows=256, world_size=2, page_size=128) == 128
    assert qsa_sharded.sharded_decode_max_rows(context=1048576, max_rows=64, world_size=4, page_size=128) == 64
    assert qsa_sharded.sharded_decode_max_rows(context=128, max_rows=32, world_size=2, page_size=128) == 0
    assert qsa_sharded.sharded_decode_max_rows(context=256, max_rows=32, world_size=4, page_size=128) == 0

    assert qsa_sharded.isoindex_prefill_score_workspace_bytes(64, 1048576) is None
    assert qsa_sharded.isoindex_prefill_score_workspace_bytes(128, 1048576) is None
    assert qsa_sharded.isoindex_prefill_score_workspace_bytes(512, 8192) is None
    assert (
        qsa_sharded.isoindex_prefill_score_workspace_bytes(1024, 1048576)
        == qsa_sharded.SM120_PREFILL_SCORE_WORKSPACE_BYTES
    )
    assert (
        qsa_sharded.isoindex_prefill_score_workspace_bytes(4096, 1048576)
        == qsa_sharded.SM120_PREFILL_SCORE_WORKSPACE_BYTES
    )

    attention = SimpleNamespace(
        tokens=64,
        q_heads=12,
        kv_heads=1,
        cache_page_capacity=4,
        sparse=None,
        isoindex_enabled=True,
        isoindex_lsb_bits=4,
        isoindex_position_axes=1,
        isoindex_z=1.0,
        module=SimpleNamespace(config=SimpleNamespace(rms_norm_eps=1e-6)),
        plan=SimpleNamespace(query=SimpleNamespace(max_speculative_tokens=0)),
        scratch=SimpleNamespace(query=torch.zeros((64, 12, 256), dtype=torch.bfloat16)),
        state=_fake_isoindex_qsa_state(pages=4, slots=2, lsb_bits=4, kv_heads=1),
        metadata=SimpleNamespace(main_block_table=torch.full((1, 4), -1, dtype=torch.int32)),
        dynamic=lambda: {},
    )
    with pytest.raises(ValueError, match="unsupported QSA shard mode"):
        qsa_sharded.PreparedShardedQSA(
            attention,
            mode="invalid",
            rank=0,
            world_size=2,
            gather_runtime=SimpleNamespace(),
            coordinator=None,
            session=None,
            name="iso_invalid",
            workspace=None,
        )
    for bad_tokens in (0, qsa_sharded.DECODE_MAX_ROWS + 1):
        bad_attention = SimpleNamespace(**{**attention.__dict__, "tokens": bad_tokens})
        with pytest.raises(ValueError, match=f"tokens <= {qsa_sharded.DECODE_MAX_ROWS}"):
            qsa_sharded.PreparedShardedQSA(
                bad_attention,
                mode="group",
                rank=0,
                world_size=2,
                gather_runtime=SimpleNamespace(),
                coordinator=None,
                session=None,
                name="iso_group_too_wide",
                workspace=None,
            )


def test_isoindex_preparation_config_and_identity():
    _require_b12x_isoindex()
    bootstrap_mod = _require_module("hyperflare_recipes.recipes.qwen38.bootstrap")
    PreparationConfig = bootstrap_mod.PreparationConfig
    _identity = bootstrap_mod._identity

    manifest = SimpleNamespace(
        geometry=G,
        headers_sha256="headers",
        metadata_sha256={"config.json": "cfg"},
    )
    lmo_params = replace(
        RECIPE.parameters,
        speculation=None,
        vision=VisionParameters(image_concurrency=0, separable_encoder=True),
        isoindex=IsoIndexParameters(enabled=True, precision="int6", z_param=1.0),
    )
    cfg = PreparationConfig(
        parameters=lmo_params,
        geometry=G,
        context=8192,
        snapshot_budget_bytes=256 << 20,
    )
    assert cfg.isoindex_enabled
    assert cfg.isoindex_calibration_dataset is None
    assert cfg.page_tokens == ISOINDEX_PAGE_TOKENS == 128
    assert cfg.isoindex_position_axes == 1
    assert cfg.preparation_pages == cfg.prefill_chunk_size // 128 + 2 * cfg.request_capacity

    vision_params = replace(
        lmo_params, vision=VisionParameters(image_concurrency=1, separable_encoder=True)
    )
    cfg_vision = replace(cfg, parameters=vision_params)
    assert cfg_vision.isoindex_position_axes == 3

    base_id = _identity(manifest, config=cfg, isoindex_sha256="aaa")
    assert base_id == _identity(manifest, config=cfg, isoindex_sha256="aaa")
    assert base_id != _identity(manifest, config=cfg, isoindex_sha256="bbb")
    assert base_id != _identity(manifest, config=cfg_vision, isoindex_sha256="aaa")
    cfg_2b = replace(
        cfg,
        parameters=replace(
            lmo_params, isoindex=IsoIndexParameters(enabled=True, precision="int4", z_param=1.0)
        ),
    )
    assert base_id != _identity(manifest, config=cfg_2b, isoindex_sha256="aaa")
    cfg_z = replace(
        cfg,
        parameters=replace(
            lmo_params, isoindex=IsoIndexParameters(enabled=True, precision="int6", z_param=1.25)
        ),
    )
    assert base_id != _identity(manifest, config=cfg_z, isoindex_sha256="aaa")

    custom_cfg = PreparationConfig(
        parameters=replace(
            lmo_params,
            isoindex=IsoIndexParameters(
                enabled=True, precision="int6", calibration_dataset="/tmp/custom.jsonl", z_param=1.0
            ),
        ),
        geometry=G,
        context=8192,
        snapshot_budget_bytes=256 << 20,
    )
    assert custom_cfg.isoindex_enabled
    assert custom_cfg.isoindex_calibration_dataset == "/tmp/custom.jsonl"

    with pytest.raises(ValueError, match="128-aligned"):
        PreparationConfig(
            parameters=lmo_params,
            geometry=G,
            context=4096 + 64,
            snapshot_budget_bytes=256 << 20,
        )


def test_isoindex_collective_runtimes_enable_decode_and_prefill_gather(monkeypatch):
    _require_b12x_isoindex()
    bootstrap_mod = _require_module("hyperflare_recipes.recipes.qwen38.bootstrap")
    PreparationConfig = bootstrap_mod.PreparationConfig

    lmo_params = replace(
        RECIPE.parameters,
        speculation=None,
        max_concurrency=4,
        prefill_chunk=4096,
        vision=VisionParameters(image_concurrency=0, separable_encoder=True),
        isoindex=IsoIndexParameters(enabled=True, precision="int6", z_param=1.0),
    )
    cfg_pcie = PreparationConfig(
        parameters=lmo_params,
        geometry=G,
        context=8192,
        devices=(0, 1),
        snapshot_budget_bytes=256 << 20,
    )
    cfg_pcie_unaligned = PreparationConfig(
        parameters=lmo_params,
        geometry=G,
        context=4096 + 128,
        devices=(0, 1),
        snapshot_budget_bytes=256 << 20,
    )
    cfg_roce = PreparationConfig(
        parameters=lmo_params,
        geometry=G,
        context=8192,
        devices=(0, 0),
        hosts=("h0", "h1"),
        snapshot_budget_bytes=256 << 20,
    )

    gather_calls = []
    monkeypatch.setattr(
        bootstrap_mod,
        "create_all_gather_runtime",
        lambda group, device, **kw: gather_calls.append(kw) or SimpleNamespace(kind="gather", **kw),
    )
    for name in (
        "create_all_reduce_runtime",
        "create_prefill_dma_all_reduce_runtime",
        "create_result_broadcast_runtime",
    ):
        monkeypatch.setattr(bootstrap_mod, name, lambda *a, **kw: SimpleNamespace(kind=name))
    rt_pcie = bootstrap_mod._collective_runtimes(
        cfg_pcie, None, None, coordinator=SimpleNamespace(spans_hosts=False), core_storage=None, geometry=G
    )
    assert rt_pcie.qsa_decode_gather is not None
    assert rt_pcie.qsa_decode_gather.max_rows == 4
    assert rt_pcie.qsa_decode_gather.columns == 4096
    assert rt_pcie.qsa_prefill_gather is not None

    rt_pcie_unaligned = bootstrap_mod._collective_runtimes(
        cfg_pcie_unaligned, None, None, coordinator=SimpleNamespace(spans_hosts=False), core_storage=None, geometry=G
    )
    assert rt_pcie_unaligned.qsa_decode_gather is None
    assert rt_pcie_unaligned.qsa_prefill_gather is not None

    fake_roce = SimpleNamespace(kind="roce")
    monkeypatch.setattr(bootstrap_mod, "create_roce_runtime", lambda *a, **kw: fake_roce)
    rt_roce = bootstrap_mod._collective_runtimes(
        cfg_roce, None, None, coordinator=SimpleNamespace(spans_hosts=True), core_storage=None, geometry=G
    )
    assert rt_roce.qsa_decode_gather is fake_roce
    assert rt_roce.qsa_prefill_gather is fake_roce


def test_bundled_isoindex_calibration_assets_and_licenses():
    assert BUNDLED_CALIBRATION_CORPUS.is_file()
    assert BUNDLED_CALIBRATION_LICENSES.is_file()
    docs = load_calibration_mix()
    assert len(docs) >= 32
    assert {str(d["domain"]) for d in docs} == set(DEFAULT_DOMAIN_WEIGHTS.keys())
    assert {str(d["license"]) for d in docs} <= {"Apache-2.0", "MIT"}
    assert all(isinstance(d.get("text"), str) and len(d["text"]) > 100 for d in docs)

    pyproject = Path(__file__).parents[2] / "pyproject.toml"
    pyproject_text = pyproject.read_text(encoding="utf-8")
    assert "hyperflare_recipes/recipes/qwen38/assets/ISOINDEX_CALIBRATION_LICENSES.md" in pyproject_text


def test_isoindex_calibration_input_validation_cache_path_and_domain_pooling_cpu(tmp_path, monkeypatch):
    import hyperflare_recipes.recipes.qwen38.isoindex as iso_mod

    # 1. load_calibration_mix rejects malformed JSONL, non-object entries, missing/non-string text, bad domain.
    for filename, body, pattern in (
        ("empty.jsonl", "\n   \n", "empty"),
        ("bad_json.jsonl", '{"text": "ok"}\nnot-json\n', "line 2.*invalid JSON"),
        ("non_obj.jsonl", '["not", "an", "object"]\n', "line 1.*JSON object"),
        ("no_text.jsonl", '{"domain": "prose"}\n', "line 1.*text"),
        ("int_text.jsonl", '{"text": 12345}\n', "line 1.*text"),
        ("bad_domain.jsonl", '{"text": "hello", "domain": 99}\n', "line 1.*domain"),
    ):
        bad_file = tmp_path / filename
        bad_file.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError, match=pattern):
            load_calibration_mix(bad_file)

    # Valid .jsonl.gz with omitted and null domain loads cleanly.
    gz_file = tmp_path / "valid.jsonl.gz"
    with gzip.open(gz_file, "wt", encoding="utf-8") as fh:
        fh.write('{"text": "doc one"}\n\n{"text": "doc two", "domain": null}\n{"text": "doc three", "domain": "legal"}\n')
    loaded_docs = load_calibration_mix(gz_file)
    assert len(loaded_docs) == 3

    # 2. Default temp cache path uses a per-user directory when kernel_cache is None.
    tmp_cache = calibration_cache_path(kernel_cache=None, model_tag=G.name, cache_key="a" * 64)
    if hasattr(os, "geteuid"):
        assert f"hyperflare-isoindex-{os.geteuid()}" in tmp_cache.parent.name

    # 3. Partial standard domain tags restrict weights to present domains; mixed standard +
    # custom tags fall back to sample-count pooling (nope_weights=None).
    recorded_weights: list[dict] = []

    def _fake_merge(mlist, *, weights=None):
        del weights
        return mlist[0]

    def _fake_blend(dom_merged, *, nope_weights=None, rope_weights=None):
        recorded_weights.append({"domains": set(dom_merged.keys()), "nope": nope_weights, "rope": rope_weights})
        return {"merged": dom_merged}

    def _fake_fit(blended, *, reg_frac, seed, device):
        del reg_frac, seed, device
        return blended

    fake_mod = SimpleNamespace(
        merge_gauge_moments=_fake_merge,
        blend_domain_moments=_fake_blend,
        fit_centered_bures_gauge_from_moments=_fake_fit,
    )
    with monkeypatch.context() as mp:
        mp.setattr(iso_mod, "b12x_isoindex_module", lambda: fake_mod)

        # Subset of standard domains -> weights restricted to present domains.
        fit_multidomain_gauges_from_doc_moments(
            {3: {"prose": ["m1"], "code": ["m2"]}},
            qsa_layers=(3,),
        )
        assert recorded_weights[-1]["nope"] == {
            "prose": DEFAULT_DOMAIN_WEIGHTS["prose"],
            "code": DEFAULT_DOMAIN_WEIGHTS["code"],
        }

        # Mixed standard + custom domains -> pooled (nope_weights=None) so "legal" is not dropped.
        fit_multidomain_gauges_from_doc_moments(
            {3: {"prose": ["m1"], "legal": ["m2"]}},
            qsa_layers=(3,),
        )
        assert recorded_weights[-1]["domains"] == {"prose", "legal"}
        assert recorded_weights[-1]["nope"] is None

    # 4. Real b12x.attention.isoindex.blend_domain_moments succeeds on partial standard domain
    # subsets (single domain, two domains, match_nope) as well as mixed/custom corpora.
    b12x_isoindex = _require_b12x_isoindex()
    gen = torch.Generator(device="cpu").manual_seed(77)
    m_prose = b12x_isoindex.compute_gauge_moments(
        torch.randn((16, 4, 128), generator=gen), torch.randn((32, 128), generator=gen)
    )
    m_code = b12x_isoindex.compute_gauge_moments(
        torch.randn((16, 4, 128), generator=gen), torch.randn((32, 128), generator=gen)
    )
    for dom_docs, rope_mode in (
        ({"prose": [m_prose], "code": [m_code]}, "pool"),
        ({"prose": [m_prose], "code": [m_code]}, "match_nope"),
        ({"code": [m_code]}, "pool"),
        ({"prose": [m_prose], "legal": [m_code]}, "pool"),
    ):
        gauges, _ = fit_multidomain_gauges_from_doc_moments(
            {3: dom_docs}, qsa_layers=(3,), rope_mode=rope_mode, device="cpu"
        )
        assert gauges[3].GQ_nope.shape == (64, 64)

    # 5. _tokenize_calibration_docs maps null/omitted domain fields consistently to "default".
    tokenizers_mod = pytest.importorskip("tokenizers")
    tok = tokenizers_mod.Tokenizer(tokenizers_mod.models.WordLevel(vocab={"<unk>": 0, "a": 1}, unk_token="<unk>"))
    tok.pre_tokenizer = tokenizers_mod.pre_tokenizers.Whitespace()
    tok_dir = tmp_path / "tok_snap"
    tok_dir.mkdir()
    tok.save(str(tok_dir / "tokenizer.json"))
    from hyperflare_recipes.recipes.qwen38.isoindex_calibration import _tokenize_calibration_docs

    sample_text = " ".join(["a"] * 24)
    tokenized = _tokenize_calibration_docs(
        tok_dir,
        [
            {"text": sample_text},
            {"text": sample_text, "domain": None},
            {"text": sample_text, "domain": "code"},
        ],
        max_doc_tokens=64,
    )
    assert [dom for _, dom, _ in tokenized] == ["default", "default", "code"]


def test_isoindex_calibration_multirank_atomic_and_corrupt_repair_cpu(tmp_path, monkeypatch):
    import hyperflare_recipes.recipes.qwen38.isoindex as iso_mod
    import hyperflare_recipes.recipes.qwen38.isoindex_calibration as cal_mod

    expected_payload = b"VALID_GAUGE_SAFETENSORS_PAYLOAD_V1"
    saved_paths: list[Path] = []

    def _fake_save(gauges, path, *, metadata=None):
        del gauges, metadata
        p = Path(path)
        saved_paths.append(p)
        assert p.suffix == ".safetensors"
        p.write_bytes(expected_payload)

    def _fake_load(path, *, expected_layers, device="cpu"):
        del expected_layers, device
        data = Path(path).read_bytes()
        if data != expected_payload:
            raise ValueError("corrupt gauge file")
        return {li: object() for li in G.qsa_layers}

    fake_mod = SimpleNamespace(
        save_gauges=_fake_save,
        load_gauges=_fake_load,
        merge_gauge_moments=lambda mlist, weights=None: mlist[0],
        blend_domain_moments=lambda dom_merged, nope_weights=None, rope_weights=None: dom_merged,
        fit_centered_bures_gauge_from_moments=lambda blended, **kw: blended,
    )
    monkeypatch.setattr(iso_mod, "b12x_isoindex_module", lambda: fake_mod)
    monkeypatch.setattr(cal_mod, "_tokenize_calibration_docs", lambda *_a, **_kw: [("doc_0", "prose", [1, 2, 3, 4] * 16)])
    monkeypatch.setattr(
        cal_mod,
        "_run_export_time_calibration",
        lambda **_kw: ({li: {"prose": ["m"]} for li in G.qsa_layers}, {"prose": 64}, {"prose": 1}),
    )

    manifest = SimpleNamespace(
        geometry=G,
        snapshot=tmp_path,
        headers_sha256="hdr-multi",
        metadata_sha256={"config.json": "cfg-multi"},
    )
    cfg_r0 = SimpleNamespace(context=8192, kernel_cache=tmp_path / "rank0_cache")
    cfg_r1 = SimpleNamespace(context=8192, kernel_cache=tmp_path / "rank1_cache")

    # Tiered offload cache-miss error names the real CLI flags (--enable-offload / --offload-only).
    with pytest.raises(RuntimeError, match="--enable-offload"):
        ensure_calibrated_gauges(
            manifest=manifest,
            config=cfg_r0,
            weights=None,
            table=None,
            rotary=None,
            device="cpu",
            shard=SimpleNamespace(rank=0, world_size=2),
            collectives={},
            collective=None,
            prefill_collective=None,
            coordinator=None,
            group=None,
            core_storage=None,
            tiered_enabled=True,
        )

    # Rank 0 writes atomically via sibling temp path (preserving .safetensors suffix) and cleans up temp files.
    broadcast_box: dict[str, object] = {"payload": None}

    def _fake_broadcast(payload, *, rank, group):
        del group
        if rank == 0:
            broadcast_box["payload"] = payload
        return broadcast_box["payload"]

    monkeypatch.setattr(cal_mod, "_broadcast_object_from_rank0", _fake_broadcast)

    path_r0, cached_r0 = ensure_calibrated_gauges(
        manifest=manifest,
        config=cfg_r0,
        weights=None,
        table=None,
        rotary=None,
        device="cpu",
        shard=SimpleNamespace(rank=0, world_size=2),
        collectives={},
        collective=None,
        prefill_collective=None,
        coordinator=None,
        group="fake-group",
        core_storage=None,
        tiered_enabled=False,
    )
    assert not cached_r0
    assert path_r0.read_bytes() == expected_payload
    # save_gauges wrote to a sibling temp path, not directly to path_r0, and no temp files remain.
    assert saved_paths[0] != path_r0
    assert saved_paths[0].parent == path_r0.parent
    assert list(path_r0.parent.glob(".*.tmp*")) == []

    # Pre-seed rank 1 with corrupt bytes at the exact same cache filename; rank 1 must overwrite it on cache hit.
    path_r1_target = cfg_r1.kernel_cache / "isoindex" / path_r0.name
    path_r1_target.parent.mkdir(parents=True, exist_ok=True)
    path_r1_target.write_bytes(b"CORRUPT_STALE_LOCAL_BYTES")
    assert hashlib.sha256(path_r1_target.read_bytes()).digest() != hashlib.sha256(expected_payload).digest()

    # Simulate rank 0 cache hit broadcasting valid bytes to rank 1.
    _, cached_r0_hit = ensure_calibrated_gauges(
        manifest=manifest,
        config=cfg_r0,
        weights=None,
        table=None,
        rotary=None,
        device="cpu",
        shard=SimpleNamespace(rank=0, world_size=2),
        collectives={},
        collective=None,
        prefill_collective=None,
        coordinator=None,
        group="fake-group",
        core_storage=None,
        tiered_enabled=True,
    )
    assert cached_r0_hit
    path_r1, cached_r1_hit = ensure_calibrated_gauges(
        manifest=manifest,
        config=cfg_r1,
        weights=None,
        table=None,
        rotary=None,
        device="cpu",
        shard=SimpleNamespace(rank=1, world_size=2),
        collectives={},
        collective=None,
        prefill_collective=None,
        coordinator=None,
        group="fake-group",
        core_storage=None,
        tiered_enabled=True,
    )
    assert cached_r1_hit
    assert path_r1 == path_r1_target
    assert path_r1.read_bytes() == expected_payload

    # Rank-0 error inside fit/save propagates through the broadcast envelope so rank 1 exits cleanly.
    cfg_r0_err = SimpleNamespace(context=8192, kernel_cache=tmp_path / "rank0_err")
    cfg_r1_err = SimpleNamespace(context=8192, kernel_cache=tmp_path / "rank1_err")
    monkeypatch.setattr(
        cal_mod,
        "fit_multidomain_gauges_from_doc_moments",
        lambda *_a, **_kw: (_ for _ in ()).throw(ValueError("simulated fit failure")),
    )
    broadcast_log: list[object] = []

    def _recording_broadcast(payload, *, rank, group):
        del group
        if rank == 0:
            broadcast_log.append(payload)
            return payload
        return broadcast_log.pop(0)

    monkeypatch.setattr(cal_mod, "_broadcast_object_from_rank0", _recording_broadcast)
    with pytest.raises(RuntimeError, match="IsoIndex calibration failed on rank 0: ValueError: simulated fit failure"):
        ensure_calibrated_gauges(
            manifest=manifest,
            config=cfg_r0_err,
            weights=None,
            table=None,
            rotary=None,
            device="cpu",
            shard=SimpleNamespace(rank=0, world_size=2),
            collectives={},
            collective=None,
            prefill_collective=None,
            coordinator=None,
            group="fake-group",
            core_storage=None,
            tiered_enabled=False,
        )
    # Rank 1 replays the recorded broadcasts (cache miss then error envelope) and raises without hanging.
    with pytest.raises(RuntimeError, match="IsoIndex calibration failed on rank 0: ValueError: simulated fit failure"):
        ensure_calibrated_gauges(
            manifest=manifest,
            config=cfg_r1_err,
            weights=None,
            table=None,
            rotary=None,
            device="cpu",
            shard=SimpleNamespace(rank=1, world_size=2),
            collectives={},
            collective=None,
            prefill_collective=None,
            coordinator=None,
            group="fake-group",
            core_storage=None,
            tiered_enabled=False,
        )
    assert broadcast_log == []


def test_isoindex_calibration_helpers_and_ple_stager_cpu(tmp_path):
    # 1. Global stride grid across chunk boundaries matches exact range(q_min_pos, L, q_stride).
    full_selected = []
    for s0 in range(0, 10000, 4096):
        chunk_len = min(4096, 10000 - s0)
        rel = select_strided_query_indices(s0, chunk_len, q_min_pos=2048, q_stride=16)
        full_selected.extend(s0 + i for i in rel)
    assert full_selected == list(range(2048, 10000, 16))
    # Short doc fallback (q_min_pos=0)
    assert select_strided_query_indices(0, 64, q_min_pos=0, q_stride=16) == [0, 16, 32, 48]

    # 2. apply_index_query_norm_rope numerical parity vs Gemma (1+w) RMSNorm + partial RoPE
    gen = torch.Generator(device="cpu").manual_seed(123)
    iq_raw = torch.randn((5, 4, 128), generator=gen, dtype=torch.bfloat16)
    q_norm_w = torch.randn((128,), generator=gen, dtype=torch.float32) * 0.1
    inv_freq = 1.0 / (10_000_000.0 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64.0))
    freqs = torch.arange(64, dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos_tbl, sin_tbl = freqs.cos().contiguous(), freqs.sin().contiguous()
    positions = torch.tensor([0, 7, 16, 31, 63], dtype=torch.long)
    out = apply_index_query_norm_rope(
        iq_raw, positions, q_norm_w, cos_tbl, sin_tbl, rms_norm_eps=1e-6
    )
    assert out.shape == (5, 4, 128) and out.dtype == torch.bfloat16
    xf = iq_raw.float()
    normed = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * (1.0 + q_norm_w)).to(torch.bfloat16)
    c = cos_tbl[positions][:, None, :]
    s = sin_tbl[positions][:, None, :]
    r1 = (normed[..., :32].float() * c - normed[..., 32:64].float() * s).to(torch.bfloat16)
    r2 = (normed[..., 32:64].float() * c + normed[..., :32].float() * s).to(torch.bfloat16)
    ref = torch.cat((r1, r2, normed[..., 64:]), dim=-1)
    assert torch.equal(out, ref)

    # 3. _MmapPLEStager gathers exact rows across multiple planes for both FP8 (1-plane) and NVFP4 (2-plane).
    rows_per_plane = 8
    w_cols, s_cols = 16, 4
    shard_a = tmp_path / "shard_a.bin"
    shard_b = tmp_path / "shard_b.bin"
    w_plane0 = torch.arange(rows_per_plane * w_cols, dtype=torch.uint8).view(rows_per_plane, w_cols)
    w_plane1 = (w_plane0 + 100).to(torch.uint8)
    s_plane0 = torch.arange(rows_per_plane * s_cols, dtype=torch.uint8).view(rows_per_plane, s_cols)
    s_plane1 = (s_plane0 + 50).to(torch.uint8)
    header_pad = b"\x00" * 64
    shard_a.write_bytes(header_pad + bytes(w_plane0.numpy().tobytes()) + bytes(s_plane0.numpy().tobytes()))
    shard_b.write_bytes(header_pad + bytes(w_plane1.numpy().tobytes()) + bytes(s_plane1.numpy().tobytes()))

    src_w0 = SimpleNamespace(path=shard_a, offset=64, nbytes=rows_per_plane * w_cols)
    src_w1 = SimpleNamespace(path=shard_b, offset=64, nbytes=rows_per_plane * w_cols)
    src_s0 = SimpleNamespace(path=shard_a, offset=64 + rows_per_plane * w_cols, nbytes=rows_per_plane * s_cols)
    src_s1 = SimpleNamespace(path=shard_b, offset=64 + rows_per_plane * w_cols, nbytes=rows_per_plane * s_cols)

    query_ids = torch.tensor([11, -1, 2, 15, 0, 999, 8], dtype=torch.int64)
    with _MmapPLEStager(((src_w0, src_w1),), weight_cols=w_cols, scale_cols=None) as fp8_stager:
        got_w, got_s = fp8_stager.gather_rows(query_ids)
        assert got_s is None
        assert torch.equal(got_w[0], w_plane1[3])
        assert torch.equal(got_w[1], torch.zeros(w_cols, dtype=torch.uint8))
        assert torch.equal(got_w[2], w_plane0[2])
        assert torch.equal(got_w[3], w_plane1[7])
        assert torch.equal(got_w[4], w_plane0[0])
        assert torch.equal(got_w[5], torch.zeros(w_cols, dtype=torch.uint8))
        assert torch.equal(got_w[6], w_plane1[0])

    with _MmapPLEStager(
        ((src_w0, src_w1), (src_s0, src_s1)), weight_cols=w_cols, scale_cols=s_cols
    ) as nvfp4_stager:
        got_w, got_s = nvfp4_stager.gather_rows(query_ids)
        assert got_s is not None
        assert torch.equal(got_w[0], w_plane1[3])
        assert torch.equal(got_s[0], s_plane1[3])
        assert torch.equal(got_s[1], torch.zeros(s_cols, dtype=torch.uint8))
        assert torch.equal(got_s[2], s_plane0[2])
        assert torch.equal(got_s[3], s_plane1[7])


def test_export_time_calibration_fit_cache_and_sidecar_roundtrip_cpu(tmp_path, monkeypatch):
    b12x_isoindex = _require_b12x_isoindex()
    import hyperflare_recipes.recipes.qwen38.isoindex_calibration as cal_mod

    gen = torch.Generator(device="cpu").manual_seed(2026)
    per_layer_dom_docs = {}
    for li in G.qsa_layers:
        per_layer_dom_docs[li] = {}
        for dom in DEFAULT_DOMAIN_WEIGHTS:
            q = torch.randn((32, 4, 128), generator=gen)
            k = torch.randn((64, 128), generator=gen) * 1.1 + 0.25
            per_layer_dom_docs[li][dom] = [b12x_isoindex.compute_gauge_moments(q, k)]

    gauges, moments = fit_multidomain_gauges_from_doc_moments(
        per_layer_dom_docs, qsa_layers=G.qsa_layers, device="cpu"
    )
    assert tuple(gauges.keys()) == G.qsa_layers
    assert tuple(moments.keys()) == G.qsa_layers

    # Save as .safetensors and load through IsoIndexSidecar
    st_path = tmp_path / "calibrated.safetensors"
    b12x_isoindex.save_gauges(gauges, st_path, metadata={"calibration_version": "1"})
    sidecar = IsoIndexSidecar.load(
        lsb_bits=4, z_param=1.0, device="cpu", qsa_layers=G.qsa_layers, gauges_path=st_path
    )
    assert tuple(sidecar.layers.keys()) == G.qsa_layers
    assert sidecar.sha256 == b12x_isoindex.gauge_file_sha256(st_path)

    # Cache key determinism & sensitivity (including tokenizer digest)
    k0 = calibration_cache_key(
        headers_sha256="h1", config_sha256="c1", corpus_sha256="d1", tokenizer_sha256="t1"
    )
    assert k0 == calibration_cache_key(
        headers_sha256="h1", config_sha256="c1", corpus_sha256="d1", tokenizer_sha256="t1"
    )
    assert k0 != calibration_cache_key(
        headers_sha256="h2", config_sha256="c1", corpus_sha256="d1", tokenizer_sha256="t1"
    )
    assert k0 != calibration_cache_key(
        headers_sha256="h1", config_sha256="c1", corpus_sha256="d2", tokenizer_sha256="t1"
    )
    assert k0 != calibration_cache_key(
        headers_sha256="h1", config_sha256="c1", corpus_sha256="d1", tokenizer_sha256="t2"
    )
    p0 = calibration_cache_path(kernel_cache=tmp_path, model_tag=G.name, cache_key=k0)
    assert p0.suffix == ".safetensors"
    assert p0.parent == tmp_path / "isoindex"

    calls = {"count": 0}

    def _fake_tokenize(_snapshot, _docs, *, max_doc_tokens):
        del max_doc_tokens
        return [("doc_0", "prose", [1, 2, 3, 4] * 16)]

    def _fake_run(**_kwargs):
        calls["count"] += 1
        return per_layer_dom_docs, {"prose": 64}, {"prose": 1}

    monkeypatch.setattr(cal_mod, "_tokenize_calibration_docs", _fake_tokenize)
    monkeypatch.setattr(cal_mod, "_run_export_time_calibration", _fake_run)

    manifest = SimpleNamespace(
        geometry=G,
        snapshot=tmp_path,
        headers_sha256="hdr-abc",
        metadata_sha256={"config.json": "cfg-def", "tokenizer.json": "tok-111"},
    )
    cfg = SimpleNamespace(context=8192, kernel_cache=tmp_path / "kcache")
    shard = SimpleNamespace(rank=0, world_size=1)

    with pytest.raises(RuntimeError, match="--enable-offload"):
        ensure_calibrated_gauges(
            manifest=manifest,
            config=cfg,
            weights=None,
            table=None,
            rotary=None,
            device="cpu",
            shard=shard,
            collectives={},
            collective=None,
            prefill_collective=None,
            coordinator=None,
            group=None,
            core_storage=None,
            tiered_enabled=True,
        )
    assert calls["count"] == 0

    path1, from_cache1 = ensure_calibrated_gauges(
        manifest=manifest,
        config=cfg,
        weights=None,
        table=None,
        rotary=None,
        device="cpu",
        shard=shard,
        collectives={},
        collective=None,
        prefill_collective=None,
        coordinator=None,
        group=None,
        core_storage=None,
        tiered_enabled=False,
    )
    assert not from_cache1
    assert calls["count"] == 1
    assert path1.is_file() and path1.suffix == ".safetensors"

    safetensors = pytest.importorskip("safetensors")
    with safetensors.safe_open(str(path1), framework="pt", device="cpu") as fh:
        meta = fh.metadata() or {}
        assert meta["format"] == "isoindex_gauge_v1"
        assert meta["calibration_source"] == BUNDLED_CALIBRATION_CORPUS.name
        assert meta["corpus_sha256"] == calibration_corpus_sha256()
        assert meta["checkpoint_headers_sha256"] == "hdr-abc"
        assert meta["checkpoint_tokenizer_sha256"] == "tok-111"

    # Changing tokenizer.json invalidates the calibration cache key.
    manifest_tok2 = SimpleNamespace(
        geometry=G,
        snapshot=tmp_path,
        headers_sha256="hdr-abc",
        metadata_sha256={"config.json": "cfg-def", "tokenizer.json": "tok-222"},
    )
    path_tok2, from_cache_tok2 = ensure_calibrated_gauges(
        manifest=manifest_tok2,
        config=cfg,
        weights=None,
        table=None,
        rotary=None,
        device="cpu",
        shard=shard,
        collectives={},
        collective=None,
        prefill_collective=None,
        coordinator=None,
        group=None,
        core_storage=None,
        tiered_enabled=False,
    )
    assert not from_cache_tok2
    assert path_tok2 != path1
    assert calls["count"] == 2
    calls["count"] = 1

    path2, from_cache2 = ensure_calibrated_gauges(
        manifest=manifest,
        config=cfg,
        weights=None,
        table=None,
        rotary=None,
        device="cpu",
        shard=shard,
        collectives={},
        collective=None,
        prefill_collective=None,
        coordinator=None,
        group=None,
        core_storage=None,
        tiered_enabled=True,
    )
    assert from_cache2
    assert path2 == path1
    assert calls["count"] == 1

    custom_corpus = tmp_path / "custom_no_domain.jsonl"
    custom_corpus.write_text('{"text": "custom calibration document without domain tag"}\n', encoding="utf-8")
    custom_dom_docs = {
        li: {"default": [per_layer_dom_docs[li]["prose"][0]]} for li in G.qsa_layers
    }
    custom_gauges, _ = fit_multidomain_gauges_from_doc_moments(
        custom_dom_docs, qsa_layers=G.qsa_layers, device="cpu"
    )
    assert tuple(custom_gauges.keys()) == G.qsa_layers

    monkeypatch.setattr(
        cal_mod,
        "_run_export_time_calibration",
        lambda **_kw: (
            calls.__setitem__("count", calls["count"] + 1) or custom_dom_docs,
            {"default": 64},
            {"default": 1},
        ),
    )
    path3, from_cache3 = ensure_calibrated_gauges(
        manifest=manifest,
        config=cfg,
        weights=None,
        table=None,
        rotary=None,
        device="cpu",
        shard=shard,
        collectives={},
        collective=None,
        prefill_collective=None,
        coordinator=None,
        group=None,
        core_storage=None,
        tiered_enabled=False,
        corpus_path=custom_corpus,
    )
    assert not from_cache3
    assert path3 != path1
    assert calls["count"] == 2
    with safetensors.safe_open(str(path3), framework="pt", device="cpu") as fh:
        meta3 = fh.metadata() or {}
        assert meta3["calibration_source"] == custom_corpus.name
        assert meta3["corpus_sha256"] == calibration_corpus_sha256(custom_corpus)


def test_staged_qsa_flatten_rebuild_signatures_and_split_prefill_metadata_cpu():
    staged_mod = _require_module("hyperflare_recipes.recipes.qwen38.staged")
    decoder_mod = _require_module("hyperflare_recipes.recipes.qwen38.decoder")

    qsa_plain = QSAMetadata.allocate(tokens=8, batch=2, context=512, device="cpu", page_size=64, isoindex=False)
    flat_plain = staged_mod._flatten_qsa(qsa_plain)
    assert len(flat_plain) == 8
    gdn_shared = (qsa_plain.query_start_loc, qsa_plain.num_accepted_tokens, torch.tensor([8], dtype=torch.int32))
    rebuilt_plain = staged_mod._rebuild_qsa(gdn_shared, flat_plain)
    assert rebuilt_plain.iso_request_ids is None

    qsa_iso = QSAMetadata.allocate(tokens=8, batch=1, context=512, device="cpu", page_size=128, isoindex=True)
    flat_iso = staged_mod._flatten_qsa(qsa_iso)
    assert len(flat_iso) == 12
    gdn_shared_iso = (qsa_iso.query_start_loc, qsa_iso.num_accepted_tokens, torch.tensor([8], dtype=torch.int32))
    rebuilt_iso = staged_mod._rebuild_qsa(gdn_shared_iso, flat_iso)
    assert rebuilt_iso.iso_request_ids is qsa_iso.iso_request_ids
    assert rebuilt_iso.iso_sequence_lengths is qsa_iso.iso_sequence_lengths
    assert rebuilt_iso.iso_raw_state_slot_ids is qsa_iso.iso_raw_state_slot_ids

    # Structural tags distinguish enabled, lsb_bits, position_axes, z_param, and single_token.
    def _attn_stub(*, enabled, lsb_bits, axes, z, single_token=False):
        return SimpleNamespace(
            cache_only=False,
            concurrent=None,
            sparse=None,
            sharded=None,
            parallel_projections=None,
            isoindex_enabled=enabled,
            isoindex_lsb_bits=lsb_bits,
            isoindex_position_axes=axes,
            isoindex_z=z,
            isoindex_single_token=single_token,
        )

    tag_plain = staged_mod._attn_structural_tag(_attn_stub(enabled=False, lsb_bits=None, axes=3, z=1.0), is_qsa=True)
    tag_int6 = staged_mod._attn_structural_tag(_attn_stub(enabled=True, lsb_bits=4, axes=1, z=1.0), is_qsa=True)
    tag_int6_st = staged_mod._attn_structural_tag(
        _attn_stub(enabled=True, lsb_bits=4, axes=1, z=1.0, single_token=True), is_qsa=True
    )
    tag_int4 = staged_mod._attn_structural_tag(_attn_stub(enabled=True, lsb_bits=2, axes=1, z=1.0), is_qsa=True)
    tag_axes3 = staged_mod._attn_structural_tag(_attn_stub(enabled=True, lsb_bits=4, axes=3, z=1.0), is_qsa=True)
    tag_z15 = staged_mod._attn_structural_tag(_attn_stub(enabled=True, lsb_bits=4, axes=1, z=1.5), is_qsa=True)
    assert len({tag_plain, tag_int6, tag_int6_st, tag_int4, tag_axes3, tag_z15}) == 6

    from hyperflare_recipes.components.recurrent import DeltaMetadata

    gdn = DeltaMetadata.allocate(1, "cpu")
    gdn.num_tokens.fill_(6)
    gdn.num_seqs.fill_(1)
    qsa_iso.sequence_lengths.fill_(10)
    qsa_iso.raw_state_slot_ids.fill_(1)
    qsa_iso.iso_request_ids[:6].fill_(0)
    qsa_iso.iso_request_ids[6:].fill_(1)
    qsa_iso.iso_query_positions[:6].copy_(torch.arange(4, 10))
    qsa_iso.iso_query_positions[6:].fill_(0)
    _, _, qsa_a, qsa_b = decoder_mod._split_prefill_metadata(gdn, qsa_iso, half=4)
    assert qsa_a.iso_request_ids.shape == (4,)
    assert qsa_b.iso_request_ids.shape == (4,)
    assert qsa_a.iso_sequence_lengths.tolist() == [8, 0]
    assert qsa_b.iso_sequence_lengths.tolist() == [10, 0]
    assert qsa_a.iso_raw_state_slot_ids.tolist() == [1, -1]
    assert qsa_b.iso_raw_state_slot_ids.tolist() == [1, -1]

    # Edge cases: total <= half (inactive second half) and total == 0 (both halves empty).
    gdn.num_tokens.fill_(3)
    qsa_iso.sequence_lengths.fill_(7)
    _, _, qsa_a_short, qsa_b_short = decoder_mod._split_prefill_metadata(gdn, qsa_iso, half=4)
    assert qsa_a_short.iso_sequence_lengths.tolist() == [7, 0]
    assert qsa_a_short.iso_raw_state_slot_ids.tolist() == [1, -1]
    assert qsa_b_short.iso_sequence_lengths.tolist() == [0, 0]
    assert qsa_b_short.iso_raw_state_slot_ids.tolist() == [-1, -1]

    gdn.num_tokens.fill_(0)
    qsa_iso.sequence_lengths.fill_(0)
    _, _, qsa_a_empty, qsa_b_empty = decoder_mod._split_prefill_metadata(gdn, qsa_iso, half=4)
    assert qsa_a_empty.iso_sequence_lengths.tolist() == [0, 0]
    assert qsa_a_empty.iso_raw_state_slot_ids.tolist() == [-1, -1]
    assert qsa_b_empty.iso_sequence_lengths.tolist() == [0, 0]
    assert qsa_b_empty.iso_raw_state_slot_ids.tolist() == [-1, -1]


def test_calibration_transient_context_suspends_persistent_storage_and_restores_cpu():
    """_calibration_transient_context clears persistent, numeric, and device-constant scopes."""
    from contextlib import contextmanager
    from ignition.preparation.persistent import _ACTIVE_STORAGE, active_core_storage
    from ignition.preparation.tensor_metadata import NumericStorage, _NUMERIC_STORAGE
    from hyperflare_recipes.recipes.qwen38.isoindex_calibration import _calibration_transient_context

    transient_events: list[str] = []

    class _FakeCoreStorage:
        @contextmanager
        def transient(self):
            transient_events.append("enter")
            try:
                yield
            finally:
                transient_events.append("exit")

    fake_storage = _FakeCoreStorage()
    numeric = NumericStorage()
    try:
        from b12x._lib import device_constants as dc
    except ImportError:
        dc = None

    outer_const_scope = dc.DeviceConstantScope() if dc is not None else None
    outer_const_cm = (
        dc.persistent_constant_allocator(None, scope=outer_const_scope)
        if dc is not None
        else None
    )

    active_tok = _ACTIVE_STORAGE.set(fake_storage)
    try:
        with numeric:
            if outer_const_cm is not None:
                outer_const_cm.__enter__()
            try:
                with _calibration_transient_context(fake_storage, "cpu"):
                    assert active_core_storage() is None
                    assert _NUMERIC_STORAGE.get() is None
                    if dc is not None:
                        inner_scope = dc.active_scope()
                        assert inner_scope is not outer_const_scope
                        assert inner_scope.allocator is None
                        dc.get_device_constant(
                            "isoindex_cal_probe",
                            "cpu",
                            lambda dev, alloc: alloc((4,), dtype=torch.float32),
                        )
                        assert len(inner_scope) == 1
                        assert len(outer_const_scope) == 0

                # Outer contexts are fully restored and the calibration constant scope was cleared.
                assert active_core_storage() is fake_storage
                assert _NUMERIC_STORAGE.get() is numeric
                assert transient_events == ["enter", "exit"]
                if dc is not None:
                    assert dc.active_scope() is outer_const_scope
                    assert len(inner_scope) == 0
                    assert len(outer_const_scope) == 0

                # Exception path also restores all scopes and clears transient constants.
                with pytest.raises(RuntimeError, match="boom"):
                    with _calibration_transient_context(fake_storage, "cpu"):
                        assert active_core_storage() is None
                        if dc is not None:
                            err_scope = dc.active_scope()
                            dc.get_device_constant(
                                "isoindex_cal_err_probe",
                                "cpu",
                                lambda dev, alloc: alloc((2,), dtype=torch.float32),
                            )
                        raise RuntimeError("boom")
                assert active_core_storage() is fake_storage
                assert _NUMERIC_STORAGE.get() is numeric
                if dc is not None:
                    assert dc.active_scope() is outer_const_scope
                    assert len(err_scope) == 0
            finally:
                if outer_const_cm is not None:
                    outer_const_cm.__exit__(None, None, None)
    finally:
        _ACTIVE_STORAGE.reset(active_tok)


def test_prepared_decoder_allow_last_layer_cache_only_flag_cpu(monkeypatch):
    """PreparedDecoder(..., sample=False, allow_last_layer_cache_only=False) keeps terminal QSA non-cache-only."""
    import hyperflare_recipes.components.embedding as emb_mod
    import hyperflare_recipes.components.gated_delta as gdn_mod
    import hyperflare_recipes.components.tiered_moe_offload as tiered_mod
    import hyperflare_recipes.recipes.qwen38.attention as attn_mod
    import hyperflare_recipes.recipes.qwen38.decoder as dec_mod
    import hyperflare_recipes.recipes.qwen38.hyperconnection as hc_mod
    import hyperflare_recipes.recipes.qwen38.moe as moe_mod
    import hyperflare_recipes.recipes.qwen38.ple as ple_mod

    qsa_cache_only_flags: list[tuple[str, bool]] = []

    class _DummyEmbedding:
        def __init__(self, *_a, **_kw):
            pass

    class _DummyGDN:
        all_inputs_encoded = False
        accepts_input_encoded = False

        def __init__(self, *_a, **_kw):
            pass

    class _DummyAttention:
        all_inputs_encoded = False
        accepts_input_encoded = False

        def __init__(self, *_a, name="", cache_only=False, **_kw):
            self.cache_only = bool(cache_only)
            qsa_cache_only_flags.append((name, self.cache_only))

    class _DummyHC:
        gate = SimpleNamespace(outputs_mxfp8=False)
        norm_gain = None
        eps = 1e-6

        def __init__(self, *_a, **_kw):
            self.plans = {}

        def prepare_embed_init(self):
            return False

        def prepare_combine_norm(self, *_a, **_kw):
            pass

        def prepare_combine_only_mlp(self):
            pass

    class _DummyMoE:
        experts = SimpleNamespace(reduces_into_shared=False)

        def __init__(self, *_a, **_kw):
            pass

    class _DummyPLE:
        def __init__(self, *_a, **_kw):
            pass

        def prepare_residual_down_mix(self, *_a, **_kw):
            return False

        def prepare_residual_norm(self, *_a, **_kw):
            pass

    monkeypatch.setattr(emb_mod, "PreparedEmbedding", _DummyEmbedding)
    monkeypatch.setattr(gdn_mod, "PreparedGDN", _DummyGDN)
    monkeypatch.setattr(attn_mod, "PreparedAttention", _DummyAttention)
    monkeypatch.setattr(hc_mod, "PreparedHyperconnection", _DummyHC)
    monkeypatch.setattr(moe_mod, "PreparedQwenMoe", _DummyMoE)
    import ignition.components.sampling as sampling_mod

    monkeypatch.setattr(ple_mod, "PreparedPLE", _DummyPLE)
    monkeypatch.setattr(
        sampling_mod,
        "PreparedCompletion",
        lambda *_a, **_kw: SimpleNamespace(prepare=lambda: None),
    )
    monkeypatch.setattr(tiered_mod.TieredMoeRuntime, "from_weights", classmethod(lambda cls, _w: None))

    tokens, hidden = 64, G.hidden_size
    layers = [
        SimpleNamespace(
            attn_hyper_connection=SimpleNamespace(
                input_mix_weight_down=SimpleNamespace(weight=torch.empty((G.hc_lowrank, 1)))
            ),
            mlp_hyper_connection=SimpleNamespace(),
            linear_attn=SimpleNamespace(),
            self_attn=SimpleNamespace(),
            mlp=SimpleNamespace(),
            ple=SimpleNamespace(
                key_proj=SimpleNamespace(weight=None),
                value_proj=SimpleNamespace(weight=None),
            ),
        )
        for _ in range(4)
    ]
    layer_weights = [
        SimpleNamespace(attention={}, moe=SimpleNamespace())
        for _ in range(4)
    ]
    weights = SimpleNamespace(
        geometry=replace(G, num_hidden_layers=4),
        shard=SimpleNamespace(rank=0, world_size=1),
        dense_activation_mode="auto",
        tree=SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(
                    embed_tokens=SimpleNamespace(weight=torch.empty((16, hidden))),
                    layers=layers,
                    hyper_connection_mixer=SimpleNamespace(),
                )
            ),
            lm_head=SimpleNamespace(weight=torch.empty((16, hidden))),
        ),
        layers=layer_weights,
    )
    scratch = SimpleNamespace(
        embedding=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        hidden=torch.zeros((tokens, hidden), dtype=torch.bfloat16),
        residual=torch.zeros((tokens, G.residual_width), dtype=torch.bfloat16),
        sample_hidden=torch.zeros((1, hidden), dtype=torch.bfloat16),
        logits=torch.zeros((1, 16), dtype=torch.bfloat16),
        gdn=SimpleNamespace(),
        qsa=SimpleNamespace(),
        moe=SimpleNamespace(),
        ple=SimpleNamespace(),
        hyperconnection=SimpleNamespace(block_input=torch.zeros((tokens, hidden), dtype=torch.bfloat16)),
    )
    state = SimpleNamespace(
        mode="prefill",
        tokens=tokens,
        rows=1,
        maintain_draft_state=False,
        ple=SimpleNamespace(
            token_ids=torch.zeros((tokens,), dtype=torch.int32),
            query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        ),
        gdn=SimpleNamespace(num_tokens=torch.tensor([tokens], dtype=torch.int32)),
        qsa=SimpleNamespace(),
        pool=SimpleNamespace(
            gdn=[None] * 4,
            ple_convolution=None,
            layout=SimpleNamespace(speculative_tokens=0),
        ),
        requests=None,
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros((1,), dtype=torch.int32),
            row_generations=torch.zeros((1,), dtype=torch.int32),
            live_rows=torch.ones((1,), dtype=torch.int32),
            sample_enabled=torch.zeros((1,), dtype=torch.int32),
        ),
        prepare_rope_delta=lambda: None,
        prepare_residual=lambda *_a, **_kw: None,
    )

    dec_default = dec_mod.PreparedDecoder(
        weights, scratch, state, [None] * 4, None, None, SimpleNamespace(overlap=False),
        None, None, None, session=None, name="default_cal", sample=False,
    )
    assert dec_default.last_layer_cache_only is True
    assert dec_default.layers[3][1].cache_only is True
    assert dec_default.layers[3][2] is None

    dec_cal = dec_mod.PreparedDecoder(
        weights, scratch, state, [None] * 4, None, None, SimpleNamespace(overlap=False),
        None, None, None, session=None, name="iso_cal", sample=False,
        allow_last_layer_cache_only=False,
    )
    assert dec_cal.last_layer_cache_only is False
    assert dec_cal.layers[3][1].cache_only is False
    assert dec_cal.layers[3][2] is not None
    assert ("default_cal.layer3.qsa", True) in qsa_cache_only_flags
    assert ("iso_cal.layer3.qsa", False) in qsa_cache_only_flags


@pytest.mark.parametrize("bad_alignment", [0, -16, True, 1.5])
def test_qwen_weight_loader_nvfp4_group_rejects_invalid_row_alignment(tmp_path, bad_alignment):
    from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader

    loader = object.__new__(QwenWeightLoader)
    loader.quantization = {"head": {"quant_algo": "NVFP4", "storage": "compressed_tensors"}}
    with pytest.raises(ValueError, match="row_alignment must be a positive integer"):
        loader._load_nvfp4_group(("head",), row_ranges=(None,), row_alignment=bad_alignment)


def test_qwen_weight_loader_nvfp4_group_row_alignment_compressed_tensors_and_modelopt(monkeypatch):
    from dataclasses import dataclass
    from b12x import quantization
    from b12x.gemm import blockscaled
    from ignition.preparation import provenance
    from hyperflare_recipes.components.weights import DirectWeightLoader
    from hyperflare_recipes.recipes.qwen38.weights import QwenWeightLoader

    @dataclass(frozen=True)
    class FakePacked:
        values: torch.Tensor
        scales: torch.Tensor
        kwargs: dict
        in_features: int = 0

    # 1. compressed-tensors path pads total_rows to row_alignment.
    loader = object.__new__(QwenWeightLoader)
    loader.device = "cpu"
    loader.quantization = {
        "head": {"quant_algo": "W4A16_NVFP4", "group_size": 16, "storage": "compressed_tensors"}
    }
    loader._session = SimpleNamespace(flush=lambda: None)
    loader._sources = {
        "head.weight_packed": torch.ones((10, 64), dtype=torch.uint8),
        "head.weight_scale": torch.ones((10, 8), dtype=torch.float8_e4m3fn),
        "head.weight_global_scale": torch.tensor(2.0, dtype=torch.float32),
    }
    monkeypatch.setattr(loader, "_copy", lambda destination, source: destination.copy_(source))
    monkeypatch.setattr(quantization, "swizzle_block_scale", lambda scales, **kwargs: scales)
    monkeypatch.setattr(blockscaled, "pack_weight", lambda values, scales, **kwargs: FakePacked(values, scales, kwargs))
    monkeypatch.setattr(provenance, "record_sources", lambda *args, **kwargs: None)

    packed = loader._load_nvfp4_group(("head",), row_ranges=((0, 10),), row_alignment=16, temporary=True)
    assert packed.values.shape == (16, 64)
    assert packed.scales.shape == (16, 8)
    assert packed.in_features == 128
    assert torch.equal(packed.values[:10], torch.ones((10, 64), dtype=torch.uint8))
    assert torch.equal(packed.values[10:], torch.zeros((6, 64), dtype=torch.uint8))

    # 2. ModelOpt (storage=None) forwards row_alignment to DirectWeightLoader._load_nvfp4_group.
    forwarded: dict[str, object] = {}

    def _fake_super(self, prefixes, *, row_ranges, columns=None, temporary=False, row_alignment=1):
        forwarded["row_alignment"] = row_alignment
        forwarded["prefixes"] = prefixes
        return "modelopt-packed"

    monkeypatch.setattr(DirectWeightLoader, "_load_nvfp4_group", _fake_super)
    loader_mo = object.__new__(QwenWeightLoader)
    loader_mo.quantization = {"head": {"quant_algo": "W4A16_NVFP4"}}
    assert loader_mo._load_nvfp4_group(("head",), row_ranges=(None,), row_alignment=32, temporary=True) == "modelopt-packed"
    assert forwarded == {"row_alignment": 32, "prefixes": ("head",)}


def test_staged_attn_structural_tag_handles_none_and_split_prefill_guards_batch_cpu():
    staged_mod = _require_module("hyperflare_recipes.recipes.qwen38.staged")
    decoder_mod = _require_module("hyperflare_recipes.recipes.qwen38.decoder")
    from hyperflare_recipes.components.recurrent import DeltaMetadata

    assert staged_mod._attn_structural_tag(None, is_qsa=False) == ("none",)
    assert staged_mod._attn_structural_tag(None, is_qsa=True) == ("none",)

    gdn = DeltaMetadata.allocate(2, "cpu")
    qsa_two = QSAMetadata.allocate(tokens=8, batch=2, context=512, device="cpu", page_size=128, isoindex=True)
    with pytest.raises(ValueError, match="single-sequence prefill"):
        decoder_mod._split_prefill_metadata(gdn, qsa_two, half=4)


def test_isoindex_page_bytes_respects_custom_geometry_and_config_validates_z_cpu():
    custom_geometry = replace(G, num_key_value_heads=4, head_dim=128, num_hidden_layers=16)
    layer_bytes = isoindex_target_layer_page_bytes(world_size=1, lsb_bits=4, geometry=custom_geometry)
    expected_main = 2 * 128 * 4 * 128
    expected_idx = 32 * (32 + 64 + 2)
    assert layer_bytes == expected_main + expected_idx
    assert isoindex_total_page_bytes(
        world_size=1, lsb_bits=4, include_classic_mtp_draft=False, geometry=custom_geometry
    ) == len(custom_geometry.qsa_layers) * layer_bytes

    bootstrap_mod = _require_module("hyperflare_recipes.recipes.qwen38.bootstrap")
    PreparationConfig = bootstrap_mod.PreparationConfig
    for bad_z in (0.0, -1.0, float("nan"), float("inf"), True):
        bad_params = replace(
            RECIPE.parameters,
            speculation=None,
            vision=VisionParameters(image_concurrency=0, separable_encoder=True),
            isoindex=IsoIndexParameters(enabled=True, precision="int6", z_param=bad_z),
        )
        with pytest.raises(ValueError, match="--isoindex-z must be a finite positive float"):
            PreparationConfig(
                parameters=bad_params,
                geometry=G,
                context=8192,
                snapshot_budget_bytes=256 << 20,
            )


def test_isoindex_prefill_score_workspace_bytes_z_param_and_strided_benchmark_inputs_cpu():
    # For z <= 3.0, b12x caps candidates at 32,768/row (1.44 MiB/row at 1M context):
    # 192 rows * 1.44 MiB = 264 MiB > 256 MiB -> 264 MiB; 160 rows * 1.44 MiB = 220 MiB <= 256 MiB -> None.
    assert qsa_sharded.isoindex_prefill_score_workspace_bytes(160, 1048576, z_param=1.0) is None
    assert qsa_sharded.isoindex_prefill_score_workspace_bytes(160, 1048576, z_param=3.0) is None
    # For z > 3.0, b12x uncaps candidates to max_groups = 262,144 (4 MiB/row at 1M context):
    # 160 rows * 4 MiB = 640 MiB -> clamped to SM120_PREFILL_SCORE_WORKSPACE_BYTES (520 MiB).
    assert (
        qsa_sharded.isoindex_prefill_score_workspace_bytes(160, 1048576, z_param=3.5)
        == qsa_sharded.SM120_PREFILL_SCORE_WORKSPACE_BYTES
    )
    assert (
        qsa_sharded.isoindex_prefill_score_workspace_bytes(256, 1048576, z_param=4.0)
        == qsa_sharded.SM120_PREFILL_SCORE_WORKSPACE_BYTES
    )
    assert (
        qsa_sharded.isoindex_prefill_score_workspace_bytes(256, 1048576, z_param=1.0)
        < qsa_sharded.SM120_PREFILL_SCORE_WORKSPACE_BYTES
    )

    # QSABenchmarkInputs preserves strided projected_index and 1-axis rope_positions views.
    page_size, batch, rows, pages = 128, 2, 4, 8
    context = pages * page_size
    caps = SimpleNamespace(
        max_batch=batch,
        main_page_size=page_size,
        max_seq_len=context,
        num_main_cache_pages=pages,
        num_compressed_cache_pages=pages,
        max_speculative_tokens=0,
        raw_ring_capacity=4,
    )
    projected_index = torch.zeros((rows, 640), dtype=torch.bfloat16)
    rope_3 = torch.full((rows, 3), -1, dtype=torch.int64)
    binding = {
        "main_k_cache": torch.zeros((1, page_size, 2, 256), dtype=torch.float8_e4m3fn),
        "main_v_cache": torch.zeros((1, page_size, 2, 256), dtype=torch.float8_e4m3fn),
        "isoindex_msb": torch.zeros((1, 32, 32), dtype=torch.uint8),
        "isoindex_lsb": torch.zeros((1, 32, 64), dtype=torch.uint8),
        "isoindex_scale": torch.zeros((1, 32), dtype=torch.float16),
        "raw_k_ring": torch.zeros((batch, 4, 128), dtype=torch.bfloat16),
        "raw_logical_positions": torch.full((batch, 4), -1, dtype=torch.int64),
        "raw_rope_positions": torch.full((batch, 4, 1), -1, dtype=torch.int64),
        "raw_interval_start_positions": torch.full((batch,), -1, dtype=torch.int64),
        "main_block_table": torch.full((batch, pages), -1, dtype=torch.int32),
        "compressed_block_table": torch.full((batch, pages), -1, dtype=torch.int32),
        "raw_state_slot_ids": torch.full((batch,), -1, dtype=torch.int64),
        "index_q_norm_weight": torch.zeros((128,), dtype=torch.float32),
        "index_k_norm_weight": torch.zeros((128,), dtype=torch.float32),
        "rope_cos": torch.ones((context, 32), dtype=torch.float32),
        "rope_sin": torch.zeros((context, 32), dtype=torch.float32),
        "k_descale": torch.ones((1,), dtype=torch.float32),
        "v_descale": torch.ones((1,), dtype=torch.float32),
        "gauge": object(),
        "tables": object(),
    }
    dynamic = {
        "query": torch.zeros((rows, 16, 256), dtype=torch.bfloat16),
        "index_query": projected_index[:, :512].view(rows, 4, 128),
        "raw_index_key": projected_index[:, 512:],
        "request_ids": torch.full((rows,), -1, dtype=torch.int64),
        "query_positions": torch.full((rows,), -1, dtype=torch.int64),
        "rope_positions": rope_3[:, :1],
        "query_start_loc": torch.zeros((batch + 1,), dtype=torch.int32),
        "sequence_lengths": torch.zeros((batch,), dtype=torch.int32),
        "num_accepted_tokens": torch.zeros((batch,), dtype=torch.int32),
        "is_prefilling": torch.zeros((batch,), dtype=torch.bool),
    }
    fixture = QSABenchmarkInputs(caps, binding, dynamic)
    assert fixture.dynamic["index_query"].stride() == (640, 128, 1)
    assert fixture.dynamic["raw_index_key"].stride() == (640, 1)
    assert fixture.dynamic["rope_positions"].stride() == (3, 1)


def test_prepared_attention_isoindex_cache_only_and_sharded_contracts_cpu(monkeypatch):
    import hyperflare_recipes.recipes.qwen38.attention as attn_mod
    import hyperflare_recipes.recipes.qwen38.isoindex as iso_mod

    recorded_plans: list[dict] = []
    recorded_requests: list[dict] = []
    recorded_prep_runs: list[dict] = []

    class _FakePlan:
        def __init__(self, caps, invocation, override):
            self.caps = caps
            self.invocation = invocation
            self.override = override
            self.query = SimpleNamespace(max_speculative_tokens=caps["max_speculative_tokens"])

        def request(self, **kwargs):
            recorded_requests.append(kwargs)
            return kwargs

    fake_iso = SimpleNamespace(
        Caps=lambda **kw: kw,
        IsoIndexConfig=lambda **kw: SimpleNamespace(**kw),
        IsoIndexGauge=SimpleNamespace(from_validated=lambda **kw: SimpleNamespace(**kw)),
        IsoIndexTables=lambda **kw: SimpleNamespace(**kw),
        invocation_from_tensors=lambda caps, **ops: ops,
        plan=lambda caps, invocation, override=None: (
            recorded_plans.append({"caps": caps, "override": override})
            or _FakePlan(caps, invocation, override)
        ),
    )

    class _FakeWriterPlan:
        def request(self, **kwargs):
            return kwargs

    class _FakeProjection:
        def __init__(self, *_a, **_kw):
            pass

    class _FakeSharded:
        overlap = False

        def __init__(self, *_a, **_kw):
            pass

    monkeypatch.setattr(attn_mod, "b12x_isoindex_module", lambda: fake_iso)
    monkeypatch.setattr(iso_mod, "b12x_isoindex_module", lambda: fake_iso)
    monkeypatch.setattr(attn_mod, "UnquantizedProjection", _FakeProjection)
    monkeypatch.setattr(attn_mod, "PreparedShardedQSA", _FakeSharded)
    monkeypatch.setattr(attn_mod, "declare", lambda *_a, **_kw: None)
    monkeypatch.setattr(attn_mod, "register_finalizer", lambda *_a, **_kw: None)
    monkeypatch.setattr(attn_mod, "persistent_copy", lambda t: t)
    monkeypatch.setattr(attn_mod, "planned_scratch", lambda *_a, **_kw: torch.empty(1, dtype=torch.uint8))
    monkeypatch.setattr(attn_mod, "prime_owners", lambda *args: args)
    monkeypatch.setattr(attn_mod.paged_kv_write, "Caps", lambda **kw: kw)
    monkeypatch.setattr(attn_mod.paged_kv_write, "plan", lambda *_a, **_kw: _FakeWriterPlan())
    monkeypatch.setattr(attn_mod.ParallelProjections, "supports", staticmethod(lambda *_a: False))

    def _build_attention(*, tokens, batch, context, cache_only, use_sharded, single_token_per_request, z_param=1.0):
        recorded_plans.clear()
        recorded_requests.clear()
        recorded_prep_runs.clear()
        q_heads, kv_heads, hidden = 8, 2, 128
        state = _fake_isoindex_qsa_state(pages=context // 128, slots=batch + 1, lsb_bits=4, position_axes=1, kv_heads=kv_heads)
        metadata = QSAMetadata.allocate(tokens=tokens, batch=batch, context=context, device="cpu", page_size=128, isoindex=True)
        scratch = attn_mod.QSAScratch.allocate(tokens, torch.device("cpu"), q_heads=q_heads, kv_heads=kv_heads, hidden_size=hidden)
        source = torch.zeros((tokens, hidden), dtype=torch.bfloat16)
        module = SimpleNamespace(
            config=SimpleNamespace(rms_norm_eps=1e-6),
            q_norm=torch.nn.RMSNorm(256, eps=1e-6),
            k_norm=torch.nn.RMSNorm(256, eps=1e-6),
            indexer=SimpleNamespace(
                q_layernorm=SimpleNamespace(weight=torch.zeros(128)),
                k_layernorm=SimpleNamespace(weight=torch.zeros(128)),
            ),
        )
        rotary = SimpleNamespace(cos=torch.ones((context, 32)), sin=torch.zeros((context, 32)))
        weights = {
            "qkv_proj": torch.zeros((q_heads * 512 + 2 * kv_heads * 256, hidden), dtype=torch.bfloat16),
            "indexer.index_qk_proj": torch.zeros((640, hidden), dtype=torch.bfloat16),
            "o_proj": torch.zeros((hidden, q_heads * 256), dtype=torch.bfloat16),
        }
        gauge = SimpleNamespace(
            mu_k_nope=torch.zeros(64),
            gq_rope=torch.ones(64),
            gk_rope=torch.ones(64),
            GQ_nope=torch.eye(64),
            GK_nope=torch.eye(64),
            rad128=torch.ones(128),
        )
        tables = SimpleNamespace(lut=torch.zeros(64), sub_thresh=torch.zeros(16))
        attn = attn_mod.PreparedAttention(
            module,
            weights,
            source,
            scratch,
            state,
            metadata,
            rotary,
            session=SimpleNamespace(),
            name="test_attn",
            cache_only=cache_only,
            shard=SimpleNamespace(rank=0, world_size=2 if use_sharded else 1),
            qsa_gather_runtime=SimpleNamespace() if use_sharded else None,
            qsa_shard_mode="group" if use_sharded else None,
            isoindex_gauge=gauge,
            isoindex_tables=tables,
            isoindex_z=z_param,
            single_token_per_request=single_token_per_request,
        )
        return attn

    # 1. cache_only IsoIndex uses score_workspace_bytes=1, pinned override, no benchmark_call,
    #    and prepare() invokes run_for_preparation(..., cache_only=True).
    attn_cache = _build_attention(
        tokens=512, batch=1, context=1024, cache_only=True, use_sharded=False, single_token_per_request=False
    )
    assert attn_cache.isoindex_single_token is False
    assert recorded_plans[0]["caps"]["score_workspace_bytes"] == 1
    assert recorded_plans[0]["override"].backend == "cutedsl"
    assert recorded_plans[0]["override"].sparse_gqa_direct_kv_warps == 2
    assert "benchmark_call" not in recorded_requests[0]

    fake_mat = SimpleNamespace(
        scratch_specs=lambda: (),
        bind_for_preparation=lambda **kw: kw,
        run_for_preparation=lambda binding, **dyn: recorded_prep_runs.append(dyn),
    )
    prepared_call = recorded_requests[0]["prepare_call"](fake_mat)
    prepared_call.run()
    assert recorded_prep_runs[0]["cache_only"] is True

    # 2. Sharded decode forces single_token_per_request=False on self.plan (avoiding dead commit_prep).
    attn_sharded = _build_attention(
        tokens=4, batch=4, context=1024, cache_only=False, use_sharded=True, single_token_per_request=True
    )
    assert attn_sharded.isoindex_single_token is False
    assert recorded_plans[0]["caps"]["single_token_per_request"] is False
    assert recorded_plans[0]["override"] is None
    assert "benchmark_call" in recorded_requests[0]

    # 3. Unsharded decode keeps single_token_per_request=True.
    attn_unsharded = _build_attention(
        tokens=4, batch=4, context=1024, cache_only=False, use_sharded=False, single_token_per_request=True
    )
    assert attn_unsharded.isoindex_single_token is True
    assert recorded_plans[0]["caps"]["single_token_per_request"] is True

    # 4. Unsharded prefill forwards z_param > 3.0 to isoindex_prefill_score_workspace_bytes.
    _build_attention(
        tokens=256, batch=1, context=1048576, cache_only=False, use_sharded=False,
        single_token_per_request=False, z_param=4.0,
    )
    assert recorded_plans[0]["caps"]["score_workspace_bytes"] == qsa_sharded.SM120_PREFILL_SCORE_WORKSPACE_BYTES


def test_prepared_sharded_qsa_isoindex_runtime_contracts_cpu(monkeypatch):
    import hyperflare_recipes.recipes.qwen38.qsa_sharded as sharded_mod

    # 1. run_select forwards return_scores and sentinel tensors in both row and group modes.
    select_calls: list[dict] = []
    fake_runner = SimpleNamespace(
        select_groups=lambda binding, **kw: (
            select_calls.append(kw)
            or SimpleNamespace(
                group_ids=torch.arange(kw["index_query"].shape[0] * 512, dtype=torch.int32).view(-1, 512),
                scores=torch.ones((kw["index_query"].shape[0], 512), dtype=torch.float32),
            )
        )
    )
    monkeypatch.setattr(sharded_mod, "b12x_isoindex_module", lambda: fake_runner)
    monkeypatch.setattr(sharded_mod, "bind_qsa_plan", lambda plan, **kw: SimpleNamespace(plan=plan, **kw))

    def _make_sharded_stub(mode: str, *, tokens: int, local_rows: int, world_size: int = 2):
        obj = object.__new__(sharded_mod.PreparedShardedQSA)
        obj.mode = mode
        obj.tokens = tokens
        obj.local_rows = local_rows
        obj.world_size = world_size
        obj.q_heads = 8
        obj.batch = 2
        obj.table_width = 8
        obj.page_groups = 32
        obj.is_isoindex = True
        obj.isoindex_lsb_bits = 4
        obj.isoindex_position_axes = 1
        obj.has_iso_sentinels = True
        obj.common_constant_names = sharded_mod._ISOINDEX_COMMON_CONSTANT_NAMES
        obj.cache_mutable_fields = sharded_mod._ISOINDEX_CACHE_MUTABLE_FIELDS
        obj.cache_read_names = ("main_block_table",)
        obj.dynamic_fields = sharded_mod._FULL_DYNAMIC_FIELDS + (
            "iso_request_ids", "iso_query_positions", "iso_sequence_lengths", "iso_raw_state_slot_ids"
        )
        obj.select_plan = SimpleNamespace()
        obj.inactive_raw_slots = torch.full((2,), -1, dtype=torch.int64)
        obj.rank_tensor = torch.tensor([0], dtype=torch.int64)
        obj.select_workspace_bytes = 64
        obj.send_shape = (local_rows, sharded_mod.PREFILL_GATHER_COLUMNS if mode == "row" else sharded_mod.DECODE_GATHER_COLUMNS)
        obj.handle = 999
        obj.stream_handle = 0
        obj.row_indices = torch.tensor([0, 2], dtype=torch.int64) if mode == "row" else None
        return obj

    common = [torch.zeros(1) for _ in sharded_mod._ISOINDEX_COMMON_CONSTANT_NAMES]
    iso_req = torch.tensor([0, 2], dtype=torch.int64)
    iso_pos = torch.tensor([10, 0], dtype=torch.int64)
    iso_seq = torch.tensor([12, 0, 0], dtype=torch.int32)
    tail = [
        torch.zeros((2, 4), dtype=torch.int32),
        torch.zeros((2, 4), dtype=torch.int32),
        torch.zeros((2, 8, 256), dtype=torch.bfloat16),
        torch.zeros((2, 2051), dtype=torch.int32),
        torch.zeros((2, 4, 128), dtype=torch.bfloat16),
        torch.tensor([0, -1], dtype=torch.int64),
        torch.tensor([10, -1], dtype=torch.int64),
        torch.zeros((2, 1), dtype=torch.int64),
        torch.tensor([12, 0], dtype=torch.int32),
        iso_req,
        iso_pos,
        iso_seq,
    ]

    row_obj = _make_sharded_stub("row", tokens=4, local_rows=2)
    send_row = torch.zeros(row_obj.send_shape, dtype=torch.bfloat16)
    row_obj.run_select(common + tail, send_row, torch.zeros(64, dtype=torch.uint8))
    assert select_calls[-1]["return_scores"] is False
    assert select_calls[-1]["out_group_ids"].data_ptr() == send_row.data_ptr()
    assert select_calls[-1]["iso_request_ids"] is iso_req
    assert select_calls[-1]["iso_query_positions"] is iso_pos
    assert select_calls[-1]["iso_sequence_lengths"] is iso_seq

    # group mode fuses packing into select_groups (forwarding packed_out/shard_rank) and skips _pack_group_candidates_kernel.
    pack_called = []
    monkeypatch.setattr(
        sharded_mod,
        "_pack_group_candidates_kernel",
        { (2,): lambda *a, **kw: pack_called.append((a, kw)) },
    )
    grp_obj = _make_sharded_stub("group", tokens=2, local_rows=2)
    send_grp = torch.zeros(grp_obj.send_shape, dtype=torch.bfloat16)
    grp_obj.run_select(common + tail, send_grp, torch.zeros(64, dtype=torch.uint8))
    assert select_calls[-1]["return_scores"] is True
    assert select_calls[-1]["iso_request_ids"] is iso_req
    assert select_calls[-1]["packed_out"].data_ptr() == send_grp.data_ptr()
    assert select_calls[-1]["shard_rank"] is grp_obj.rank_tensor
    assert select_calls[-1]["shard_page_groups"] == 32
    assert select_calls[-1]["shard_world_size"] == 2
    assert len(pack_called) == 0

    # 2. start_group_selection allocates IsoIndex sentinel aux_buffers, slices 1-axis rope, and retains keepalive.
    async_calls: list[tuple] = []
    monkeypatch.setattr(
        sharded_mod,
        "_qsa_group_select_async_op",
        lambda *args: async_calls.append(args),
    )
    metadata = QSAMetadata.allocate(tokens=2, batch=2, context=1024, device="cpu", page_size=128, isoindex=True)
    constants = {name: torch.zeros(1) for name in sharded_mod._ISOINDEX_COMMON_CONSTANT_NAMES}
    source = torch.zeros((2, 128), dtype=torch.bfloat16)
    projected_index = torch.zeros((2, 640), dtype=torch.bfloat16)
    proj_qkv, pending = grp_obj.start_group_selection(source, projected_index, metadata, constants, 128)
    assert proj_qkv is None
    assert len(async_calls) == 1
    _, _, cache_reads, _, select_reads, aux_ws, aux_buffers, *_ = async_calls[0]
    assert aux_ws.numel() == 128
    # 6 base buffers + 3 IsoIndex sentinel buffers (TP2 fuses merge+expand so no merged_ids buffer).
    assert len(aux_buffers) == 9
    assert tuple(aux_buffers[6].shape) == (2,)
    assert tuple(aux_buffers[7].shape) == (2,)
    assert tuple(aux_buffers[8].shape) == (3,)
    # 1-axis rope_positions in select_reads (index n_common + 4).
    assert tuple(select_reads[len(sharded_mod._ISOINDEX_COMMON_CONSTANT_NAMES) + 4].shape) == (2, 1)
    # iso_cache_tail is forwarded in cache_reads and pinned in keepalive.
    assert metadata.iso_raw_state_slot_ids is cache_reads[-1]
    keepalive = pending[4]
    assert any(t is metadata.iso_raw_state_slot_ids for t in keepalive)

    # 3. select_row_runtime forwards local row-indexed IsoIndex sentinels into _qsa_select_sharded_op.
    row_select_calls: list[list[torch.Tensor]] = []
    monkeypatch.setattr(sharded_mod, "_qsa_cache_only_op", lambda *args: None)
    monkeypatch.setattr(sharded_mod, "_qsa_select_sharded_op", lambda reads, send, ws, handle: row_select_calls.append(reads))
    meta_row = QSAMetadata.allocate(tokens=4, batch=2, context=1024, device="cpu", page_size=128, isoindex=True)
    meta_row.iso_request_ids.copy_(torch.tensor([0, 1, 2, 0], dtype=torch.int64))
    meta_row.iso_query_positions.copy_(torch.tensor([10, 20, 30, 40], dtype=torch.int64))
    bindings = {
        **constants,
        "main_block_table": meta_row.main_block_table,
        "compressed_block_table": meta_row.compressed_block_table,
        "raw_state_slot_ids": meta_row.raw_state_slot_ids,
        "output": torch.zeros((4, 8, 256), dtype=torch.bfloat16),
        "selected_positions": torch.zeros((4, 2051), dtype=torch.int32),
    }
    dynamic = {
        "query": torch.zeros((4, 8, 256), dtype=torch.bfloat16),
        "index_query": torch.zeros((4, 4, 128), dtype=torch.bfloat16),
        "raw_index_key": torch.zeros((4, 128), dtype=torch.bfloat16),
        "request_ids": meta_row.request_ids,
        "query_positions": meta_row.query_positions,
        "rope_positions": meta_row.rope_positions[:, :1],
        "sequence_lengths": meta_row.sequence_lengths,
        "query_start_loc": meta_row.query_start_loc,
        "num_accepted_tokens": meta_row.num_accepted_tokens,
        "is_prefilling": meta_row.is_prefilling,
        "iso_request_ids": meta_row.iso_request_ids,
        "iso_query_positions": meta_row.iso_query_positions,
        "iso_sequence_lengths": meta_row.iso_sequence_lengths,
        "iso_raw_state_slot_ids": meta_row.iso_raw_state_slot_ids,
    }
    row_obj.select_row_runtime(torch.zeros((4, 128), dtype=torch.bfloat16), bindings, dynamic, 128)
    assert len(row_select_calls) == 1
    sel_reads = row_select_calls[0]
    assert sel_reads[-3].tolist() == [0, 2]
    assert sel_reads[-2].tolist() == [10, 30]
    assert sel_reads[-1] is meta_row.iso_sequence_lengths


@pytest.mark.parametrize("capability", [120, 121])
def test_isoindex_triton_kernels_compile_offline_sm120_and_sm121(capability):
    triton_compiler = pytest.importorskip("triton.compiler")
    backends = pytest.importorskip("triton.backends.compiler")
    from hyperflare_recipes.recipes.qwen38 import decoder_state, speculative_state, state as state_mod

    target = backends.GPUTarget("cuda", capability, 32)
    options = {"num_warps": 4}

    # 1. _prepare_group_inputs_kernel across sentinel modes, batch=1/64, rows=1/128, TP2/TP4.
    for emit_sentinels, rows, batch, world in (
        (True, 1, 1, 2),
        (True, 128, 64, 4),
        (False, 64, 64, 2),
    ):
        sig = {
            "FullTable": "*i32", "HalfTable": "*i32", "RequestIds": "*i64",
            "QueryPositions": "*i64", "SeqLengths": "*i32", "Rank": "*i64",
            "LocalPositions": "*i64", "LocalSeqLengths": "*i32", "GlobalEligible": "*i32",
            "IsoReq": "*i64", "IsoPos": "*i64", "IsoSeqLengths": "*i32",
            "full_stride": "i32", "half_stride": "i32",
        }
        consts = {
            "HALF_WIDTH": 4096 // world, "TILES": 4096 // (world * 256),
            "BATCH": batch, "ROWS": rows, "BLOCK_T": 256,
            "BLOCK_R": rows, "BLOCK_B": batch, "PAGE_GROUPS": 32,
            "WORLD": world, "EMIT_ISO_SENTINELS": emit_sentinels,
        }
        compiled = triton_compiler.compile(
            triton_compiler.ASTSource(fn=qsa_sharded._prepare_group_inputs_kernel, signature=sig, constexprs=consts),
            target=target,
            options=options,
        )
        assert compiled.asm["ptx"]

    # 1b. _gather_row_split_inputs_kernel and _expand_row_split_groups_kernel across TP2/TP4 and axes=1/3.
    gather_sig = {
        "IndexQ": "*bf16", "Req": "*i64", "Pos": "*i64", "Rope": "*i64",
        "IsoReq": "*i64", "IsoPos": "*i64", "Rank": "*i64",
        "OutIndexQ": "*bf16", "OutReq": "*i64", "OutPos": "*i64", "OutRope": "*i64",
        "OutIsoReq": "*i64", "OutIsoPos": "*i64",
        "iq_stride0": "i32", "rope_stride0": "i32", "rope_stride1": "i32",
    }
    for world, axes, has_iso in ((2, 1, True), (4, 3, False)):
        assert triton_compiler.compile(
            triton_compiler.ASTSource(
                fn=qsa_sharded._gather_row_split_inputs_kernel,
                signature=gather_sig,
                constexprs={
                    "ROW_BLOCK": 32, "WORLD": world,
                    "AXES": axes, "HAS_ISO_SENTINELS": has_iso,
                },
            ),
            target=target,
            options=options,
        ).asm["ptx"]
    expand_sig = {
        "GatheredIds": "*i32", "RequestIds": "*i64", "QueryPositions": "*i64",
        "SeqLengths": "*i32", "SelectedPositions": "*i32",
        "gathered_stride": "i32", "selected_stride": "i32",
    }
    assert triton_compiler.compile(
        triton_compiler.ASTSource(
            fn=qsa_sharded._expand_row_split_groups_kernel,
            signature=expand_sig,
            constexprs={
                "BATCH": 2, "WORLD": 2, "ROW_BLOCK": 32, "GROUP_BUDGET": 512,
                "COMPRESS_RATIO": 4, "SELECTION_WIDTH": 2051,
            },
        ),
        target=target,
        options={"num_warps": 8},
    ).asm["ptx"]

    # 2. decoder_state._metadata with PAGE_SIZE=128 and HAS_ISOINDEX=True.
    meta_sig = {
        "Slots": "*i32", "Live": "*i32", "Lengths": "*i32", "Pending": "*i64",
        "Positions": "*i64", "Active": "*i1", "Delta": "*i64", "Tokens": "*i64",
        "InputRope": "*i64", "Cu": "*i32", "ConvSlots": "*i64", "Fresh": "*i1",
        "StateIndices": "*i64", "Initial": "*i64", "Final": "*i64",
        "Checkpoint": "*i64", "Offset": "*i32", "NumSeqs": "*i32", "NumTokens": "*i32",
        "RequestIds": "*i64", "QueryPositions": "*i64", "Rope": "*i64",
        "SequenceLengths": "*i32", "SlotMapping": "*i64", "PhysicalPages": "*i32",
        "PackedPages": "*i32", "IsPrefilling": "*i1", "StateRows": "*i64",
        "RawSlots": "*i64", "IsoRequestIds": "*i64", "IsoQueryPositions": "*i64",
        "IsoSequenceLengths": "*i32", "IsoRawSlots": "*i64",
    }
    meta_consts = {
        "ROWS": 4, "TOKENS": 4, "PAGES": 64, "DELTA_STRIDE": 1, "PREFILL": False,
        "BLOCK": 128, "SLOTS": 4, "HAS_INPUT_ROPE": False, "PAGE_SIZE": 128, "HAS_ISOINDEX": True,
    }
    assert triton_compiler.compile(
        triton_compiler.ASTSource(fn=decoder_state._metadata, signature=meta_sig, constexprs=meta_consts),
        target=target,
        options=options,
    ).asm["ptx"]

    # 3. speculative_state._verification_metadata with PAGE_SIZE=128 and HAS_ISOINDEX=True.
    ver_sig = {
        "Slots": "*i32", "Live": "*i32", "Active": "*i1", "Positions": "*i64",
        "Pending": "*i64", "Candidates": "*i64", "PreviousAccepted": "*i32",
        "Delta": "*i64", "Tokens": "*i64", "Cu": "*i32", "ConvSlots": "*i64",
        "Fresh": "*i1", "StateIndices": "*i64", "Accepted": "*i32",
        "NumSeqs": "*i32", "NumTokens": "*i32", "RequestIds": "*i64",
        "QueryPositions": "*i64", "Rope": "*i64", "SequenceLengths": "*i32",
        "SlotMapping": "*i64", "PhysicalPages": "*i32", "PackedPages": "*i32",
        "Limits": "*i32", "StateRows": "*i64", "RawSlots": "*i64",
        "IsoRequestIds": "*i64", "IsoQueryPositions": "*i64",
        "IsoSequenceLengths": "*i32", "IsoRawSlots": "*i64",
    }
    ver_consts = {
        "LIMITED": True, "ROWS": 4, "ROWS_P2": 4, "WIDTH": 6, "TOKENS": 24,
        "CANDIDATE_STRIDE": 8, "PAGES": 64, "DELTA_STRIDE": 1, "BLOCK": 128,
        "SLOTS": 4, "PAGE_SIZE": 128, "HAS_ISOINDEX": True,
    }
    assert triton_compiler.compile(
        triton_compiler.ASTSource(fn=speculative_state._verification_metadata, signature=ver_sig, constexprs=ver_consts),
        target=target,
        options=options,
    ).asm["ptx"]

    # 4. state._checkpoint_raw (AXES=1 and 3) and state._checkpoint_pages (PAGE_SIZE=128).
    raw_sig = {
        "Pointers": "*i64", "Backing": "*u8", "Sources": "*i64", "Destinations": "*i64",
        "Operations": "*i32", "Expected": "*i64", "Count": "*i32", "Errors": "*i32",
        "Requests": "*i64", "RawSlots": "*i64",
    }
    for axes in (1, 3):
        raw_consts = {
            "ROW_BYTES": 65536, "ELEMENTS": 4 * axes, "RING": 4, "FIELD": 2,
            "DRAFT": False, "BLOCK": 16, "LIVE": 4, "AXES": axes,
        }
        assert triton_compiler.compile(
            triton_compiler.ASTSource(fn=state_mod._checkpoint_raw, signature=raw_sig, constexprs=raw_consts),
            target=target,
            options=options,
        ).asm["ptx"]

    page_sig = {
        "Pointers": "*i64", "Backing": "*u8", "Tables": "*i32", "Sources": "*i64",
        "Destinations": "*i64", "Operations": "*i32", "Expected": "*i64",
        "Count": "*i32", "Errors": "*i32", "Requests": "*i64", "RawSlots": "*i64",
    }
    page_consts = {
        "ROW_BYTES": 65536, "ELEMENTS": 1024, "TABLE_WIDTH": 64, "DRAFT_PART": -1,
        "BLOCK": 1024, "LIVE": 4, "PAGE_SIZE": 128,
    }
    assert triton_compiler.compile(
        triton_compiler.ASTSource(fn=state_mod._checkpoint_pages, signature=page_sig, constexprs=page_consts),
        target=target,
        options=options,
    ).asm["ptx"]


def test_qsa_state_dataclass_fields_exclude_class_metadata_cpu():
    """PAGE_FIELD_SPECS and PAGE_FIELDS stay plain class attributes absent from __dataclass_fields__."""
    assert tuple(QSAState.__dataclass_fields__) == (
        "main_k_cache",
        "main_v_cache",
        "compressed_k_cache",
        "raw_k_ring",
        "raw_logical_positions",
        "raw_rope_positions",
        "raw_interval_start_positions",
    )
    assert tuple(IsoIndexQSAState.__dataclass_fields__) == (
        "main_k_cache",
        "main_v_cache",
        "isoindex_msb",
        "isoindex_lsb",
        "isoindex_scale",
        "raw_k_ring",
        "raw_logical_positions",
        "raw_rope_positions",
        "raw_interval_start_positions",
        "lsb_bits",
    )
    assert "PAGE_FIELD_SPECS" not in QSAState.__dataclass_fields__
    assert "PAGE_FIELDS" not in QSAState.__dataclass_fields__
    assert "PAGE_FIELD_SPECS" not in IsoIndexQSAState.__dataclass_fields__
    assert "PAGE_FIELDS" not in IsoIndexQSAState.__dataclass_fields__


def test_staged_attn_structural_tag_distinguishes_sharded_isoindex_modes_cpu():
    """Sharded QSA tags separate decode single-token, multi-token verify, and unfused paths."""
    staged_mod = _require_module("hyperflare_recipes.recipes.qwen38.staged")

    def _sharded_attn(*, single_token, native_strided, group_fused, overlap=False):
        return SimpleNamespace(
            cache_only=False,
            concurrent=None,
            async_isoindex=None,
            sparse=None,
            sharded=SimpleNamespace(
                mode="group",
                overlap=overlap,
                single_token_per_request=single_token,
                native_strided_shard=native_strided,
                group_fused_commit=group_fused,
            ),
            parallel_projections=None,
            isoindex_enabled=True,
            isoindex_lsb_bits=4,
            isoindex_position_axes=1,
            isoindex_z=1.0,
            isoindex_single_token=False,
        )

    tags = {
        staged_mod._attn_structural_tag(
            _sharded_attn(single_token=True, native_strided=True, group_fused=True),
            is_qsa=True,
        ),
        staged_mod._attn_structural_tag(
            _sharded_attn(single_token=False, native_strided=True, group_fused=True),
            is_qsa=True,
        ),
        staged_mod._attn_structural_tag(
            _sharded_attn(single_token=False, native_strided=True, group_fused=False),
            is_qsa=True,
        ),
        staged_mod._attn_structural_tag(
            _sharded_attn(single_token=True, native_strided=False, group_fused=True),
            is_qsa=True,
        ),
        staged_mod._attn_structural_tag(
            _sharded_attn(single_token=True, native_strided=True, group_fused=True, overlap=True),
            is_qsa=True,
        ),
    }
    assert len(tags) == 5


def test_isoindex_group_fused_commit_single_slice_capacity_guard_cpu():
    """Group fused commit accepts 1M TP2/TP4 decode and verify and rejects multi-slice shapes."""
    # Standard 1M Qwen4 context fits in one slice for both decode and multi-token verify at TP2/TP4.
    for world_size in (2, 4):
        for tokens in (1, 16, 64, 128):
            assert qsa_sharded.isoindex_group_fused_commit_supported(
                tokens=tokens, context=1048576, world_size=world_size,
                single_token_per_request=True, z_param=1.0,
            )
            assert qsa_sharded.isoindex_group_fused_commit_supported(
                tokens=tokens, context=1048576, world_size=world_size,
                single_token_per_request=False, z_param=1.0,
            )
            assert qsa_sharded.isoindex_group_fused_commit_supported(
                tokens=tokens, context=1048576, world_size=world_size,
                single_token_per_request=False, z_param=4.0,
            )
    # Rows above DECODE_MAX_ROWS or multi-verify exceeding single-slice scratch cap fall back.
    assert not qsa_sharded.isoindex_group_fused_commit_supported(
        tokens=129, context=1048576, world_size=2, single_token_per_request=True, z_param=1.0
    )
    assert not qsa_sharded.isoindex_group_fused_commit_supported(
        tokens=64, context=2097152, world_size=2, single_token_per_request=False, z_param=4.0
    )
    assert qsa_sharded.isoindex_group_fused_commit_supported(
        tokens=64, context=2097152, world_size=2, single_token_per_request=True, z_param=4.0
    )
