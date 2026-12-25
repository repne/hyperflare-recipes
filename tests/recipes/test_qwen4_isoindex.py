# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests for Qwen4-35B-A3B IsoIndex planning, state layout, contracts, and sidecars."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from b12x.attention import isoindex as b12x_isoindex
from ignition.cli import parse_args, preparation
from ignition.errors import UsageError
from ignition.parameters import ParameterContext, VisionParameters
from ignition.preparation import contract as ignition_contract
from ignition.preparation import runtime_core_pb2 as contract_proto
from ignition.preparation.contract import CodecEncoding, history_region
from ignition.preparation.execution import GraphSignature
from ignition.registry import ResolvedModel

from hyperflare_recipes.components.tether_geometry import TetherConfig
from hyperflare_recipes.recipes import recipes
from hyperflare_recipes.recipes.qwen38 import contract as qwen38_contract
from hyperflare_recipes.recipes.qwen38.attention import QSAMetadata
from hyperflare_recipes.recipes.qwen38.bootstrap import PreparationConfig, _identity
from hyperflare_recipes.recipes.qwen38.decoder import _split_prefill_metadata
from hyperflare_recipes.recipes.qwen38.export import disposable_ranges
from hyperflare_recipes.recipes.qwen38.geometry import QWEN4_35B_GEOMETRY as G
from hyperflare_recipes.recipes.qwen38.isoindex import (
    ISOINDEX_PAGE_TOKENS,
    IsoIndexParameters,
    IsoIndexQSAState,
    IsoIndexSidecar,
    isoindex_target_layer_page_bytes,
    isoindex_total_page_bytes,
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
from hyperflare_recipes.recipes.qwen38.recipe import QWEN4_35B_RECIPE as RECIPE
from hyperflare_recipes.recipes.qwen38.staged import _flatten_qsa, _rebuild_qsa
from hyperflare_recipes.recipes.qwen38.state import HybridStateLayout, HybridStatePool

REAL_GAUGE_PATH = Path("/home/repne/tony-attention/results/qwen4_35b_a3b_isoindex_gauges.pt")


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


def test_isoindex_cli_validation_and_calibration_dataset(tmp_path):
    custom_dataset = tmp_path / "custom_cal.jsonl"
    custom_dataset.write_text('{"text": "sample calibration text"}\n', encoding="utf-8")
    model = ResolvedModel(RECIPE, RECIPE.checkpoints[0], None)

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
        recipes=recipes(),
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

    # Default export-time calibration works with bare --isoindex (defaults to int6 / 2+4b).
    auto_args = parse_args(
        ["export", "qwen4-35b-a3b", "--language-model-only", "--isoindex"],
        recipes=recipes(),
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
        recipes=recipes(),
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

    # Disabled status_parts and reproduction_args are empty.
    off_params = replace(params, isoindex=IsoIndexParameters())
    off_ctx = replace(ctx, root=off_params, explicit_flags=frozenset())
    assert off_params.isoindex.status_parts(off_ctx) == []
    assert off_params.isoindex.reproduction_args(off_ctx) == []

    # Non-existent calibration dataset path fails.
    bad_path = replace(
        params,
        isoindex=IsoIndexParameters(enabled=True, calibration_dataset=str(tmp_path / "missing.jsonl")),
    )
    with pytest.raises(UsageError, match="does not exist"):
        bad_path.validate(replace(ctx, root=bad_path))

    # Sub-flags without --isoindex must fail.
    for bad_iso, flags in (
        (IsoIndexParameters(enabled=False, precision="int4"), frozenset({"--isoindex-precision"})),
        (IsoIndexParameters(enabled=False, precision="int6"), frozenset({"--isoindex-precision"})),
        (
            IsoIndexParameters(enabled=False, calibration_dataset=str(custom_dataset)),
            frozenset({"--isoindex-calibration-dataset"}),
        ),
        (IsoIndexParameters(enabled=False, z_param=1.5), frozenset({"--isoindex-z"})),
    ):
        bad_root = replace(params, isoindex=bad_iso)
        with pytest.raises(UsageError, match="requires --isoindex"):
            bad_root.validate(replace(ctx, root=bad_root, explicit_flags=flags))

    # Non-positive or non-finite z fails.
    for bad_z in (0.0, -0.5, float("nan"), float("inf")):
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
    with pytest.raises(UsageError, match="divisible by 128"):
        bad_chunk_root.validate(replace(ctx, root=bad_chunk_root))


@pytest.mark.parametrize("precision,lsb_bits,expected_idx_page_bytes", [
    ("int6", 4, 3136),
    ("int4", 2, 2112),
])
@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("lmo", [True, False])
def test_isoindex_rank_cost_and_page_accounting(precision, lsb_bits, expected_idx_page_bytes, world_size, lmo):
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


def test_isoindex_manifest_parameters_and_weights_bytes(tmp_path):
    custom_dataset = tmp_path / "custom_cal.jsonl"
    custom_dataset.write_text('{"text": "custom calibration payload"}\n', encoding="utf-8")

    params = replace(
        RECIPE.parameters,
        isoindex=IsoIndexParameters(
            enabled=True,
            precision="int6",
            calibration_dataset=str(custom_dataset),
            z_param=1.25,
        ),
    )
    ctx = ParameterContext(
        recipe=RECIPE,
        checkpoint=RECIPE.checkpoints[0],
        root=params,
        defaults=RECIPE.parameters,
        world_size=1,
    )
    entries = {name: value for name, _, value in params.manifest_parameters(ctx)}
    assert entries["qwen4.isoindex_mode"] == "2+4b"
    assert entries["qwen4.isoindex_z"] == pytest.approx(1.25)
    assert entries["qwen4.isoindex_gauges_sha256"] == (
        f"calibrated:v{CALIBRATION_VERSION}:{calibration_corpus_sha256(custom_dataset)}"
    )

    base_weights = RECIPE.weights_bytes(RECIPE.checkpoints[0], 1, RECIPE.parameters)
    iso_weights = RECIPE.weights_bytes(RECIPE.checkpoints[0], 1, params)
    assert iso_weights > base_weights

    auto_params = replace(
        RECIPE.parameters,
        isoindex=IsoIndexParameters(enabled=True, precision="int4", calibration_dataset=None, z_param=1.0),
    )
    auto_entries = {
        name: value for name, _, value in auto_params.manifest_parameters(replace(ctx, root=auto_params))
    }
    assert auto_entries["qwen4.isoindex_mode"] == "2+2b"
    assert auto_entries["qwen4.isoindex_gauges_sha256"] == (
        f"calibrated:v{CALIBRATION_VERSION}:{calibration_corpus_sha256()}"
    )
    assert auto_entries["qwen4.isoindex_gauges_sha256"] != entries["qwen4.isoindex_gauges_sha256"]


@pytest.mark.parametrize("lsb_bits,lsb_cols", [(4, 64), (2, 32)])
@pytest.mark.parametrize("position_axes", [1, 3])
def test_isoindex_hybrid_state_layout_and_pool_cpu(lsb_bits, lsb_cols, position_axes):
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


@pytest.mark.parametrize("lsb_bits,expected_idx_bytes", [(4, 3136), (2, 2112)])
def test_isoindex_qsa_state_contract_and_disposable_ranges(lsb_bits, expected_idx_bytes):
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

    # Checkpoint encodings and Ignition codec_layout / contract.prepare at page_tokens=128.
    assert (
        qwen38_contract.checkpoint_encoding("cache.3.main_k_cache", torch.float8_e4m3fn, (128, 2, 256))
        == CodecEncoding.FP8_PAGE_512
    )
    assert (
        qwen38_contract.checkpoint_encoding("cache.3.main_v_cache", torch.float8_e4m3fn, (128, 1, 256))
        == CodecEncoding.FP8_PAGE_512
    )
    assert (
        qwen38_contract.checkpoint_encoding("cache.3.isoindex_msb", torch.uint8, (32, 32))
        == CodecEncoding.BYTES
    )
    assert (
        qwen38_contract.checkpoint_encoding("cache.3.isoindex_scale", torch.float16, (32,))
        == CodecEncoding.BYTES
    )

    pool = HybridStatePool.allocate(
        2, "cpu", speculative_tokens=0, world_size=1, geometry=G,
        page_size=128, position_axes=1, isoindex_lsb_bits=lsb_bits,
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
            ("request_state_rows", "row_slot_ids", "row_generations", "live_rows",
             "page_tables", "query_lengths", "sample_enabled", "sampling_grammar_mask"),
            speculation_enabled=False,
        )
    }
    prepared_contract = qwen38_contract.prepare(
        signatures, buffers, pool, image_slots=0, page_tokens=128, draft_lag=None, regions=regions
    )
    assert prepared_contract["cache"]["page_tokens"] == 128
    assert len(prepared_contract["cache"]["regions"]) == 6
    assert prepared_contract["cache"]["codec_layout"]["fields"]


def test_isoindex_sidecar_load_gauges_cpu(tmp_path):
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
    assert loaded.layers[3].as_b12x_gauge().GQ_nope.shape == (64, 64)
    assert loaded.tables.as_b12x_tables().lut.shape == (16,)

    if REAL_GAUGE_PATH.is_file():
        real = IsoIndexSidecar.load(
            lsb_bits=4,
            z_param=1.0,
            device="cpu",
            qsa_layers=G.qsa_layers,
            gauges_path=REAL_GAUGE_PATH,
        )
        assert tuple(real.layers.keys()) == G.qsa_layers
        assert real.sha256 == b12x_isoindex.gauge_file_sha256(REAL_GAUGE_PATH)
        assert real.tables.as_b12x_tables().lut.shape == (64,)
        for layer in G.qsa_layers:
            g = real.layers[layer].as_b12x_gauge()
            assert torch.isfinite(g.GQ_nope).all()
            assert torch.isfinite(g.GK_nope).all()


def test_isoindex_preparation_config_and_identity():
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
    # Reference manual check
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
    # FP8 single-plane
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

    # NVFP4 dual-plane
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

    # Cache key determinism & sensitivity
    k0 = calibration_cache_key(headers_sha256="h1", config_sha256="c1", corpus_sha256="d1")
    assert k0 == calibration_cache_key(headers_sha256="h1", config_sha256="c1", corpus_sha256="d1")
    assert k0 != calibration_cache_key(headers_sha256="h2", config_sha256="c1", corpus_sha256="d1")
    assert k0 != calibration_cache_key(headers_sha256="h1", config_sha256="c1", corpus_sha256="d2")
    p0 = calibration_cache_path(kernel_cache=tmp_path, model_tag=G.name, cache_key=k0)
    assert p0.suffix == ".safetensors"
    assert p0.parent == tmp_path / "isoindex"

    # End-to-end ensure_calibrated_gauges cache miss -> .safetensors generation -> cache hit -> tiered hit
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
        metadata_sha256={"config.json": "cfg-def"},
    )
    cfg = SimpleNamespace(context=8192, kernel_cache=tmp_path / "kcache")
    shard = SimpleNamespace(rank=0, world_size=1)

    # Tiered offload on cache miss fails clearly.
    with pytest.raises(RuntimeError, match="tiered-moe-offload"):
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

    # Cache miss generates the validated .safetensors artifact.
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

    # Verify safetensors metadata and loadability
    safetensors = pytest.importorskip("safetensors")
    with safetensors.safe_open(str(path1), framework="pt", device="cpu") as fh:
        meta = fh.metadata() or {}
        assert meta["format"] == "isoindex_gauge_v1"
        assert meta["calibration_source"] == BUNDLED_CALIBRATION_CORPUS.name
        assert meta["corpus_sha256"] == calibration_corpus_sha256()
        assert meta["checkpoint_headers_sha256"] == "hdr-abc"

    # Second call hits cache (even with tiered_enabled=True) and does not re-run calibration!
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

    # Custom --isoindex-calibration-dataset without standard domain labels falls back to natural pooling
    # and writes to a distinct cache key.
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


def test_staged_qsa_flatten_rebuild_and_split_prefill_metadata_cpu():
    qsa_plain = QSAMetadata.allocate(tokens=8, batch=2, context=512, device="cpu", page_size=64, isoindex=False)
    flat_plain = _flatten_qsa(qsa_plain)
    assert len(flat_plain) == 8
    gdn_shared = (qsa_plain.query_start_loc, qsa_plain.num_accepted_tokens, torch.tensor([8], dtype=torch.int32))
    rebuilt_plain = _rebuild_qsa(gdn_shared, flat_plain)
    assert rebuilt_plain.iso_request_ids is None

    qsa_iso = QSAMetadata.allocate(tokens=8, batch=1, context=512, device="cpu", page_size=128, isoindex=True)
    flat_iso = _flatten_qsa(qsa_iso)
    assert len(flat_iso) == 12
    gdn_shared_iso = (qsa_iso.query_start_loc, qsa_iso.num_accepted_tokens, torch.tensor([8], dtype=torch.int32))
    rebuilt_iso = _rebuild_qsa(gdn_shared_iso, flat_iso)
    assert rebuilt_iso.iso_request_ids is qsa_iso.iso_request_ids
    assert rebuilt_iso.iso_sequence_lengths is qsa_iso.iso_sequence_lengths
    assert rebuilt_iso.iso_raw_state_slot_ids is qsa_iso.iso_raw_state_slot_ids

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
    _, _, qsa_a, qsa_b = _split_prefill_metadata(gdn, qsa_iso, half=4)
    assert qsa_a.iso_request_ids.shape == (4,)
    assert qsa_b.iso_request_ids.shape == (4,)
    assert qsa_a.iso_sequence_lengths.tolist() == [8, 0]
    assert qsa_b.iso_sequence_lengths.tolist() == [10, 0]
    assert qsa_a.iso_raw_state_slot_ids.tolist() == [1, -1]
    assert qsa_b.iso_raw_state_slot_ids.tolist() == [1, -1]
