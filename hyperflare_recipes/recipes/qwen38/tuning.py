# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preparation policy for the Qwen 3.8 operator catalog."""

from ignition.preparation.tuning import RecordedPreparationSession


def base_session_namespace(*, manifest, config, world_size: int, steering_sha256: str | None = None) -> dict:
    """Shared projection/checkpoint identity fields for Qwen3.8/Qwen4 tuning sessions."""
    expert_scale_compression = getattr(config, "expert_scale_compression", None)
    online_mxfp8 = bool(getattr(config, "online_mxfp8", False))
    online_mxfp8_scope = getattr(config, "online_mxfp8_scope", "all")
    target_head_quantization = getattr(config, "target_head_quantization", None)
    return {
        "config": manifest.metadata_sha256["config.json"],
        "headers": manifest.headers_sha256,
        "world_size": world_size,
        "shard_hyperconnections": config.shard_hyperconnections,
        "force_moe_decode_a16": config.force_moe_decode_a16,
        **(
            {"moe_prefill_activation": config.moe_prefill_activation}
            if config.moe_prefill_activation is not None
            else {}
        ),
        **({"force_dense_a16": True} if config.force_dense_a16 else {}),
        **(
            {"online_mxfp8_scope": online_mxfp8_scope}
            if online_mxfp8 and online_mxfp8_scope != "all"
            else {}
        ),
        **(
            {"expert_scale_compression": expert_scale_compression}
            if expert_scale_compression is not None
            else {}
        ),
        **({"steering_sidecar_sha256": steering_sha256} if steering_sha256 is not None else {}),
        **(
            {"target_head_quantization": target_head_quantization}
            if target_head_quantization is not None
            else {}
        ),
    }


def preparation_session(*, device, checkpoint, namespace=None, forward_namespace=None, coordinator=None,
                        headroom_bytes=0, benchmark_storage=None, compile_workers=None, tuning_replica=None,
                        autotune_effort="default", native_dense_activations=False, force_dense_a16=False,
                        moe_prefill_activation=None, lock_gpu_clocks=False):
    dense_policy = "dense-mxfp8-a16" if force_dense_a16 else "dense-mxfp8-auto"
    if moe_prefill_activation == "a4-2term":
        moe_policy = "moe-a16-prefill-a4-2term"
    elif moe_prefill_activation == "a16":
        moe_policy = "moe-a16"
    else:
        moe_policy = "moe-a4"
    return RecordedPreparationSession(
        device=device, checkpoint=checkpoint, compile_workers=compile_workers, tuning_replica=tuning_replica,
        autotune_effort=autotune_effort, lock_gpu_clocks=lock_gpu_clocks, native_dense_activations=native_dense_activations,
        namespace=namespace, forward_namespace=forward_namespace, coordinator=coordinator,
        headroom_bytes=headroom_bytes, benchmark_storage=benchmark_storage,
        workload_schema="qwen38-active-operators-v1",
        numerical_policy=f"qsa16-gdn-sequential-k1-{dense_policy}-vision-nvfp4-a16-{moe_policy}-route-fp32",
        search_limits={
            "bf16_projection": "all eligible b12x backends and rows_per_tile configurations",
            "mxfp8_projection": "BF16 or quantized activations with eligible b12x projection configurations",
            "qsa": "library default partition policy (attention_splits=0); eligible direct-KV warp configurations",
            "gdn_prefill": "sequential k_split=1; v_split, stages, and window_tiles remain tunable",
            "operator_scratch": "one arena sized to the complete candidate envelope",
        },
    )
