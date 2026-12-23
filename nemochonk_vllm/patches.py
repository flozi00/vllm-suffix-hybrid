"""Runtime patches that make a stock vLLM build understand NemoChonk.

The patches target the vLLM base commit of PR #75326
(254f5daec0b76f223d4e2af103099841103c4380). Every patch checks the source
anchor it replaces and raises on drift instead of silently falling back.
"""

from __future__ import annotations

import inspect
import os
import sys
import types
from typing import Any

import torch

VALIDATED_VLLM_BASE = "254f5daec0b76f223d4e2af103099841103c4380"


def _anchor(obj: Any, needle: str) -> None:
    try:
        src = inspect.getsource(obj)
    except (OSError, TypeError) as exc:
        raise RuntimeError(
            f"NEMOCHONK_VLLM: cannot inspect {obj!r} for anchor {needle!r}"
        ) from exc
    if needle not in src:
        raise RuntimeError(
            f"NEMOCHONK_VLLM: anchor drifted in {getattr(obj, '__qualname__', obj)!r}: "
            f"{needle!r} not found"
        )


def _patch_attr_everywhere(name: str, old: Any, new: Any) -> None:
    """Replace already-imported references to a patched module attribute."""
    for mod in list(sys.modules.values()):
        if mod is None:
            continue
        try:
            if getattr(mod, name, None) is old:
                setattr(mod, name, new)
        except Exception:
            continue


def _ensure_mistral_common_compat() -> None:
    """Bridge mistral_common's old ``multimodal`` module to the new ``image`` one.

    vLLM's base Pixtral processor imports
    ``mistral_common.tokens.tokenizers.multimodal.ImageEncoder``. Newer
    mistral_common releases moved it to ``...tokenizers.image``. The plugin
    installs a tiny alias module before vLLM imports the processor.
    """
    try:
        from mistral_common.tokens.tokenizers.multimodal import ImageEncoder  # noqa: F401
        return
    except Exception:
        pass
    try:
        from mistral_common.tokens.tokenizers.image import ImageEncoder
    except Exception:
        return
    mod = types.ModuleType("mistral_common.tokens.tokenizers.multimodal")
    mod.ImageEncoder = ImageEncoder
    try:
        from mistral_common.tokens.tokenizers.audio import AudioEncoder

        mod.AudioEncoder = AudioEncoder
    except Exception:
        pass
    sys.modules["mistral_common.tokens.tokenizers.multimodal"] = mod


def patch_mistral_config() -> None:
    import vllm.transformers_utils.config as config_mod
    import vllm.transformers_utils.configs.mistral as mistral_mod

    from nemochonk_vllm.mistral_config import (
        MistralLarge5Config,
        MistralLarge5MTPConfig,
        adapt_config_dict,
        get_mistral_large_5_mtp_config,
    )

    _anchor(mistral_mod.adapt_config_dict, "is_mistral_large_3")
    mistral_mod.adapt_config_dict = adapt_config_dict
    mistral_mod.MistralLarge5Config = MistralLarge5Config
    mistral_mod.MistralLarge5MTPConfig = MistralLarge5MTPConfig
    mistral_mod.get_mistral_large_5_mtp_config = get_mistral_large_5_mtp_config

    config_mod._CONFIG_REGISTRY["mistral_large5"] = MistralLarge5Config
    config_mod._CONFIG_REGISTRY["mistral_large5_mtp"] = MistralLarge5MTPConfig


def patch_model_registry() -> None:
    from vllm.model_executor.models import ModelRegistry

    ModelRegistry.register_model(
        "MistralLarge5ForCausalLM",
        "nemochonk_vllm.model:MistralLarge5ForCausalLM",
    )
    ModelRegistry.register_model(
        "MistralLarge5ForConditionalGeneration",
        "nemochonk_vllm.model:MistralLarge5ForConditionalGeneration",
    )
    ModelRegistry.register_model(
        "MistralLarge5MTP",
        "nemochonk_vllm.model:MistralLarge5MTP",
    )


def patch_quantization() -> None:
    from vllm.model_executor.layers.quantization import register_quantization_config

    from nemochonk_vllm.quant_config import MistralLarge5QuantConfig

    register_quantization_config("mistral_large5")(MistralLarge5QuantConfig)


def patch_model_config() -> None:
    from vllm.model_executor.models.config import (
        HybridAttentionMambaModelConfig,
        VerifyAndUpdateConfig,
        _set_deepseek_indexer_logits_dtype,
        register_model_config,
    )

    class MistralLarge5ForCausalLMConfig(VerifyAndUpdateConfig):
        @staticmethod
        def verify_and_update_config(vllm_config: Any) -> None:
            HybridAttentionMambaModelConfig.verify_and_update_config(vllm_config)

            kernel_config = getattr(vllm_config, "kernel_config", None)
            if (
                kernel_config is not None
                and os.getenv("NEMOCHONK_DISABLE_FLASHINFER_AUTOTUNE") == "1"
            ):
                try:
                    from vllm.config import utils as config_utils

                    if config_utils.is_runtime_default(
                        kernel_config.enable_flashinfer_autotune
                    ):
                        kernel_config.enable_flashinfer_autotune = False
                except Exception:
                    pass

            model_config = getattr(vllm_config, "model_config", None)
            if model_config is None:
                return
            text_config = model_config.hf_text_config
            cache_config = vllm_config.cache_config
            if getattr(text_config, "index_topk", None):
                _set_deepseek_indexer_logits_dtype(vllm_config)
                if cache_config.cache_dtype == "auto":
                    cache_config.cache_dtype = "fp8_ds_mla"
                if not getattr(cache_config, "user_specified_block_size", False):
                    cache_config.block_size = 64

            from vllm.platforms import current_platform

            if (
                current_platform.is_cuda()
                and (
                    current_platform.is_device_capability_family(100)
                    or current_platform.is_device_capability_family(120)
                )
                and (mm_config := model_config.multimodal_config) is not None
                and mm_config.mm_encoder_attn_backend is None
            ):
                from vllm.v1.attention.backends.registry import AttentionBackendEnum

                mm_config.mm_encoder_attn_backend = AttentionBackendEnum.TORCH_SDPA

    register_model_config("MistralLarge5ForCausalLM", MistralLarge5ForCausalLMConfig)
    register_model_config(
        "MistralLarge5ForConditionalGeneration", MistralLarge5ForCausalLMConfig
    )


def patch_breakable_cudagraphs() -> None:
    import vllm.config.vllm as vllm_config_mod
    from vllm.config.compilation import CompilationConfig

    archs = {
        "MistralLarge5ForCausalLM",
        "MistralLarge5ForConditionalGeneration",
        "MistralLarge5MTP",
    }
    vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES = (
        frozenset(vllm_config_mod.DEFAULT_BREAKABLE_CUDAGRAPH_ARCHITECTURES) | archs
    )
    if hasattr(vllm_config_mod, "default_breakable_cudagraph_architectures"):
        vllm_config_mod.default_breakable_cudagraph_architectures.cache_clear()

    op = "vllm::mistral_large5_gdp_attention"
    if op not in CompilationConfig._attention_ops:
        CompilationConfig._attention_ops.append(op)


_ORIG_HF_CONFIG_OVERRIDE: Any = None


def _nemochonk_hf_config_override(
    hf_config: Any, transformers_mtp_overrides: dict[str, Any] | None = None
) -> Any:
    """Module-level wrapper so the draft ``hf_overrides`` partial is picklable.

    vLLM stores ``functools.partial(SpeculativeConfig.hf_config_override, ...)``
    in ``draft_model_config.hf_overrides`` and pickles it when spawning the
    engine process. A closure defined inside ``patch_speculative`` cannot be
    pickled; a module-level function can.
    """
    if transformers_mtp_overrides is None:
        text_config = getattr(hf_config, "text_config", hf_config)
        if getattr(text_config, "model_type", None) == "mistral_large5" and getattr(
            text_config, "mtp_config", None
        ):
            from nemochonk_vllm.mistral_config import get_mistral_large_5_mtp_config

            return get_mistral_large_5_mtp_config(text_config)
    return _ORIG_HF_CONFIG_OVERRIDE(hf_config, transformers_mtp_overrides)


def patch_speculative() -> None:
    from typing import Literal, get_args

    import vllm.config.speculative as spec_mod

    old_mtp = spec_mod.MTPModelTypes
    spec_mod.MTPModelTypes = Literal[(*get_args(old_mtp), "mistral_large5_mtp")]
    old_spec = spec_mod.SpeculativeMethod
    spec_mod.SpeculativeMethod = Literal[
        (*get_args(old_spec), "mistral_large5_mtp")
    ]

    global _ORIG_HF_CONFIG_OVERRIDE
    orig_override = spec_mod.SpeculativeConfig.hf_config_override
    _anchor(orig_override, 'if getattr(text_config, "model_type", None) == "mistral_large_4"')
    _ORIG_HF_CONFIG_OVERRIDE = orig_override
    spec_mod.SpeculativeConfig.hf_config_override = staticmethod(
        _nemochonk_hf_config_override
    )


def patch_moe_activation() -> None:
    import vllm.model_executor.layers.fused_moe.activation as act_mod
    import vllm.model_executor.layers.fused_moe.layer as layer_mod

    enum_cls = act_mod.MoEActivation
    if not hasattr(enum_cls, "CLAMPED_RELU2_NO_MUL"):
        member = object.__new__(enum_cls)
        member._name_ = "CLAMPED_RELU2_NO_MUL"
        member._value_ = "clamped_relu2_no_mul"
        type.__setattr__(enum_cls, "CLAMPED_RELU2_NO_MUL", member)
        enum_cls._member_map_["CLAMPED_RELU2_NO_MUL"] = member
        enum_cls._value2member_map_["clamped_relu2_no_mul"] = member
        enum_cls._member_names_.append("CLAMPED_RELU2_NO_MUL")
    member = enum_cls.CLAMPED_RELU2_NO_MUL

    act_mod._CUSTOM_OP_NAMES[member] = "relu2"
    act_mod._APPLY_MOE_ACTIVATIONS = frozenset(
        set(act_mod._APPLY_MOE_ACTIVATIONS) | {member}
    )

    orig_apply = act_mod.apply_moe_activation

    def apply_moe_activation(
        activation: Any,
        output: torch.Tensor,
        input: torch.Tensor,
        *,
        activation_config: Any = None,
        topk_ids: torch.Tensor | None = None,
        expert_map: torch.Tensor | None = None,
        valid_token_counts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if activation == member:
            if valid_token_counts is not None:
                raise NotImplementedError(
                    "CLAMPED_RELU2_NO_MUL masked activation is not supported"
                )
            config = (
                act_mod._DEFAULT_APPLY_MOE_ACTIVATION_CONFIG
                if activation_config is None
                else activation_config
            )
            limit = config.clamp_limit
            if limit is None:
                raise ValueError(
                    "CLAMPED_RELU2_NO_MUL requires clamp_limit from FusedMoEConfig"
                )
            act_mod._validate_moe_activation_shapes(
                activation, output, input, expected_dim=2
            )
            from nemochonk_vllm.activation import clamped_relu2_no_mul

            return clamped_relu2_no_mul(output, input, limit)
        return orig_apply(
            activation,
            output,
            input,
            activation_config=activation_config,
            topk_ids=topk_ids,
            expert_map=expert_map,
            valid_token_counts=valid_token_counts,
        )

    act_mod.apply_moe_activation = apply_moe_activation
    _patch_attr_everywhere("apply_moe_activation", orig_apply, apply_moe_activation)

    orig_factory = layer_mod.FusedMoEFactory

    def FusedMoEFactory(*args: Any, activation_clamped_relu2_limit: float | None = None, **kwargs: Any) -> Any:
        if activation_clamped_relu2_limit is not None:
            if kwargs.get("swiglu_limit") is None:
                kwargs["swiglu_limit"] = activation_clamped_relu2_limit
        return orig_factory(*args, **kwargs)

    layer_mod.FusedMoEFactory = FusedMoEFactory
    _patch_attr_everywhere("FusedMoEFactory", orig_factory, FusedMoEFactory)

    # FlashInfer activation mapping (used by SM100 CuTe-DSL kernels).
    try:
        import vllm.model_executor.layers.quantization.utils.flashinfer_utils as fi_utils

        orig_fi = fi_utils.activation_to_flashinfer_type

        def activation_to_flashinfer_type(activation: Any) -> Any:
            if activation == member:
                from flashinfer.fused_moe.core import ActivationType

                clamped = getattr(ActivationType, "ClampedRelu2", None)
                if clamped is None:
                    raise ValueError(
                        "The installed FlashInfer does not support ClampedRelu2"
                    )
                return clamped
            return orig_fi(activation)

        fi_utils.activation_to_flashinfer_type = activation_to_flashinfer_type
        _patch_attr_everywhere(
            "activation_to_flashinfer_type", orig_fi, activation_to_flashinfer_type
        )
    except Exception:
        pass

    # Humming activation expression (used by the Humming MoE backend).
    try:
        import vllm.model_executor.layers.quantization.utils.humming.activation as hum_act

        orig_hum = hum_act.get_humming_activation

        def get_humming_activation(activation: Any, config: Any = None) -> dict[str, str]:
            if activation == member:
                config = config or hum_act.ApplyMoEActivationConfig()
                limit = config.clamp_limit
                if limit is None:
                    raise ValueError(
                        "CLAMPED_RELU2_NO_MUL requires clamp_limit from FusedMoEConfig"
                    )
                lim = f"({float(limit)}f)"
                return {
                    "activation_type": "unary",
                    "activation_impl": (
                        "[](float a) { "
                        "const float clamped = __bfloat162float("
                        f"__float2bfloat16_rn({lim} * tanhf(a / {lim}))); "
                        "return fmaxf(clamped, 0.f) * fmaxf(clamped, 0.f); "
                        "}(a)"
                    ),
                }
            return orig_hum(activation, config)

        hum_act.get_humming_activation = get_humming_activation
        _patch_attr_everywhere("get_humming_activation", orig_hum, get_humming_activation)
    except Exception:
        pass


def patch_pixtral_compat() -> None:
    _ensure_mistral_common_compat()
    import vllm.model_executor.models.pixtral as pixtral_mod

    def get_image_processor(self: Any) -> Any:
        tokenizer = self.get_tokenizer()
        instruct = tokenizer.instruct
        encoder = getattr(instruct, "image_encoder", None)
        if encoder is None:
            encoder = instruct.mm_encoder
        return pixtral_mod.MistralCommonImageProcessor(encoder)

    def get_image_size_with_most_features(self: Any) -> Any:
        image_processor = self.get_image_processor()
        encoder = image_processor.mm_encoder
        config = getattr(encoder, "image_config", None)
        if config is None:
            config = encoder.mm_config
        max_image_size = config.max_image_size
        return pixtral_mod.ImageSize(width=max_image_size, height=max_image_size)

    pixtral_mod.PixtralProcessingInfo.get_image_processor = get_image_processor
    pixtral_mod.PixtralProcessingInfo.get_image_size_with_most_features = (
        get_image_size_with_most_features
    )


def _patch_hisparse_binding() -> None:
    """Apply the #75372 HiSparse binding changes to a pre-#75372 vLLM.

    The nightly has the older `resolve_hisparse_specs`, which selects one
    block size across sparse attention *and* indexer backends and only accepts
    indexer kernel pages that are multiples of the scheduler block size. The
    NemoChonk sparse MQA backend supports `MultipleOf(64)` while the indexer
    uses 64-token pages, so the host attention block size must be chosen from
    the host layers alone and the indexer page may divide it.
    """
    import vllm.v1.hisparse.binding as binding_mod

    old_resolve = binding_mod.resolve_hisparse_specs
    src = inspect.getsource(old_resolve)
    if "host_layers = {" not in src:
        _anchor(
            old_resolve,
            "backends = [attn_layers[name].get_attn_backend() for name in sparse_layers]",
        )
        _anchor(old_resolve, "attention and indexer backend")

        def resolve_hisparse_specs(
            vllm_config: Any,
            layer_configs: dict[str, Any],
            attn_layers: Any,
        ) -> dict[str, Any]:
            sparse_layers = binding_mod.get_hisparse_layers(layer_configs)
            if not sparse_layers:
                return layer_configs
            block_sizes = {lc.spec.block_size for lc in sparse_layers.values()}
            if len(block_sizes) != 1:
                raise ValueError("HiSparse requires one scheduler block size.")
            indexer_specs = {
                name: lc.spec
                for name, lc in sparse_layers.items()
                if isinstance(lc.spec, binding_mod.MLAAttentionSpec)
                and lc.spec.cache_role is binding_mod.SparseCacheRole.INDEXER
            }
            host_layers = {
                name: lc
                for name, lc in sparse_layers.items()
                if name not in indexer_specs
            }
            try:
                block_size = binding_mod.select_common_block_size(
                    block_sizes.pop(),
                    [attn_layers[name].get_attn_backend() for name in host_layers],
                    [lc.spec for lc in host_layers.values()],
                )
            except ValueError as error:
                raise ValueError(
                    "HiSparse requires a GPU block size supported by every sparse "
                    f"attention backend: {error}"
                ) from error
            indexer_block_size = binding_mod._largest_exact_kernel_block_size(
                block_size,
                [attn_layers[name].get_attn_backend() for name in indexer_specs],
                list(indexer_specs.values()),
            )
            sparse_layers = {
                name: binding_mod.replace(
                    lc,
                    spec=lc.spec.copy_with_new_block_size(
                        indexer_block_size if name in indexer_specs else block_size
                    ),
                )
                for name, lc in sparse_layers.items()
            }
            page_layer_configs = binding_mod.get_hisparse_page_layer_configs(
                vllm_config, sparse_layers
            )
            return binding_mod.fit_mamba_blocks_to_attention(
                vllm_config,
                layer_configs | sparse_layers | page_layer_configs,
                attn_layers,
            )

        binding_mod.resolve_hisparse_specs = resolve_hisparse_specs
        _patch_attr_everywhere(
            "resolve_hisparse_specs", old_resolve, resolve_hisparse_specs
        )

    old_largest = binding_mod._largest_exact_kernel_block_size
    src = inspect.getsource(old_largest)
    if "or block_size % size == 0" not in src:
        _anchor(old_largest, "if size % block_size == 0")

        def _largest_exact_kernel_block_size(
            block_size: int,
            backends: list[Any],
            specs: list[Any],
        ) -> int:
            sizes: set[int] | None = None
            for backend, spec in zip(backends, specs, strict=True):
                exact = {
                    size
                    for size in backend.get_supported_kernel_block_sizes(spec)
                    if isinstance(size, int)
                }
                sizes = exact if sizes is None else sizes & exact
            return max(
                (
                    size
                    for size in sizes or ()
                    if size % block_size == 0 or block_size % size == 0
                ),
                default=block_size,
            )

        binding_mod._largest_exact_kernel_block_size = (
            _largest_exact_kernel_block_size
        )
        _patch_attr_everywhere(
            "_largest_exact_kernel_block_size",
            old_largest,
            _largest_exact_kernel_block_size,
        )


def _patch_hisparse_layout() -> None:
    """Apply the #75372 HiSparse layout changes to a pre-#75372 vLLM.

    The nightly sizes the host pool from GQA host specs only and lays out the
    indexer pages as a multiple of the scheduler block. #75372 also accounts
    for TP-sharded host specs (NemoChonk's single-KV-head sparse MQA is
    replicated across TP ranks), lets the host page set the block size when it
    is larger than the regular page, and keeps indexer blocks holding whole
    host blocks.
    """
    import vllm.v1.hisparse.layout as layout_mod

    if not hasattr(layout_mod, "_request_pool_bytes"):

        def _request_pool_bytes(vllm_config: Any, groups: list[Any]) -> int:
            from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block

            return _pool_bytes_per_block(vllm_config, groups) * sum(
                group.max_allocated_blocks_per_request(vllm_config)
                for group in groups
                if not group.host_resident
            )

        layout_mod._request_pool_bytes = _request_pool_bytes

    old_get_groups = layout_mod.get_hisparse_kv_cache_groups
    src = inspect.getsource(old_get_groups)
    if "packed_groups" not in src:
        _anchor(
            old_get_groups,
            "return _lay_out_hisparse_groups(vllm_config, sparse_layers, regular_groups)",
        )

        def get_hisparse_kv_cache_groups(
            vllm_config: Any, layer_configs: dict[str, Any]
        ) -> list[Any] | None:
            attention_config = getattr(vllm_config, "attention_config", None)
            if attention_config is None or attention_config.hisparse_config is None:
                return None

            sparse_layers = layout_mod.get_hisparse_layers(layer_configs)
            other_specs = {
                name: lc
                for name, lc in layer_configs.items()
                if name not in sparse_layers
                and not isinstance(lc.spec, layout_mod.HiSparsePageSpec)
            }
            if not sparse_layers:
                return None

            from vllm.v1.core.kv_cache_planning import get_kv_cache_groups

            regular_groups = (
                get_kv_cache_groups(vllm_config, other_specs) if other_specs else []
            )
            groups = layout_mod._lay_out_hisparse_groups(
                vllm_config, sparse_layers, regular_groups
            )
            if not other_specs or vllm_config.cache_config.kv_cache_layout is None:
                return groups
            # Grouped with the sparse layers as without HiSparse, the other
            # layers split to fit the attention blocks instead of setting the
            # block alone.
            dense_layers = {
                name: layout_mod.replace(
                    lc, spec=layout_mod.replace(lc.spec, cache_role=None)
                )
                for name, lc in sparse_layers.items()
            }
            packed_groups = [
                group
                for group in get_kv_cache_groups(
                    vllm_config, other_specs | dense_layers
                )
                if sparse_layers.keys().isdisjoint(group.layer_names)
            ]
            if sum(len(group.layer_names) for group in packed_groups) != len(
                other_specs
            ):
                return groups
            return min(
                groups,
                layout_mod._lay_out_hisparse_groups(
                    vllm_config, sparse_layers, packed_groups
                ),
                key=lambda groups: layout_mod._request_pool_bytes(
                    vllm_config, groups
                ),
            )

        layout_mod.get_hisparse_kv_cache_groups = get_hisparse_kv_cache_groups
        _patch_attr_everywhere(
            "get_hisparse_kv_cache_groups",
            old_get_groups,
            get_hisparse_kv_cache_groups,
        )

    old_lay_out = layout_mod._lay_out_hisparse_groups
    src = inspect.getsource(old_lay_out)
    if "host_page_bytes" not in src:
        _anchor(
            old_lay_out,
            "if _pool_bytes_per_block(vllm_config, groups) == block_bytes:",
        )

        def _lay_out_hisparse_groups(
            vllm_config: Any,
            sparse_layers: dict[str, Any],
            regular_groups: list[Any],
        ) -> list[Any]:
            from vllm.v1.core.kv_cache_planning import _pool_bytes_per_block

            block_bytes = max((g.page_size_bytes for g in regular_groups), default=0)
            groups = layout_mod._fill_hisparse_groups(
                vllm_config, sparse_layers, regular_groups, block_bytes
            )
            if not block_bytes or vllm_config.cache_config.kv_cache_layout is None:
                return groups
            candidates = [groups]
            host_specs, _ = layout_mod._partition_hisparse_specs(
                {name: lc.spec for name, lc in sparse_layers.items()}
            )
            host_page_bytes = sum(
                spec.page_size_bytes for spec in host_specs.values()
            )
            if host_page_bytes > block_bytes:
                candidates.append(
                    layout_mod._fill_hisparse_groups(
                        vllm_config, sparse_layers, regular_groups, host_page_bytes
                    )
                )
            if _pool_bytes_per_block(vllm_config, groups) != block_bytes:
                other_groups = [
                    group
                    for group in groups
                    if group.role is not layout_mod.KVCacheGroupRole.HISPARSE_INDEXER
                ]
                candidates.append(
                    layout_mod._fill_hisparse_groups(
                        vllm_config,
                        sparse_layers,
                        regular_groups,
                        _pool_bytes_per_block(vllm_config, other_groups),
                        spread_indexer_pages=True,
                    )
                )
            return min(
                candidates,
                key=lambda groups: layout_mod._request_pool_bytes(
                    vllm_config, groups
                ),
            )

        layout_mod._lay_out_hisparse_groups = _lay_out_hisparse_groups
        _patch_attr_everywhere(
            "_lay_out_hisparse_groups", old_lay_out, _lay_out_hisparse_groups
        )

    old_fill = layout_mod._fill_hisparse_groups
    src = inspect.getsource(old_fill)
    if "pages_per_host_block" not in src:
        _anchor(
            old_fill,
            "pages_per_block = max(block_bytes // indexer_page_bytes, 1)",
        )

        def _fill_hisparse_groups(
            vllm_config: Any,
            sparse_layers: dict[str, Any],
            regular_groups: list[Any],
            block_bytes: int,
            spread_indexer_pages: bool = False,
        ) -> list[Any]:
            host_specs, indexer_specs = layout_mod._partition_hisparse_specs(
                {name: lc.spec for name, lc in sparse_layers.items()}
            )
            page_layer_configs = layout_mod.get_hisparse_page_layer_configs(
                vllm_config, sparse_layers
            )
            if len({spec.block_size for spec in indexer_specs.values()}) != 1:
                raise ValueError("HiSparse requires one indexer block size.")
            indexer_page_bytes = sum(
                spec.page_size_bytes for spec in indexer_specs.values()
            )
            page_stride = None
            if spread_indexer_pages:
                page_bytes = indexer_page_bytes // len(indexer_specs)
                page_stride = block_bytes // next(
                    pages
                    for pages in range(block_bytes // page_bytes, 0, -1)
                    if block_bytes % (pages * layout_mod._INDEXER_PAGE_ALIGNMENT) == 0
                )
                indexer_page_bytes = page_stride * len(indexer_specs)
            # An indexer block holds whole host blocks.
            (host_block_size,) = {spec.block_size for spec in host_specs.values()}
            indexer_block_size = next(iter(indexer_specs.values())).block_size
            pages_per_host_block = max(host_block_size // indexer_block_size, 1)
            pages_per_block = pages_per_host_block * max(
                block_bytes // (indexer_page_bytes * pages_per_host_block), 1
            )
            indexer_group = layout_mod.KVCacheGroup.from_layers(
                {
                    name: layout_mod.replace(
                        sparse_layers[name],
                        spec=layout_mod.replace(
                            spec.copy_with_new_block_size(
                                spec.block_size * pages_per_block
                            ),
                            page_size_padded=page_stride
                            and page_stride * pages_per_block,
                            block_stride_alignment=page_stride
                            or spec.block_stride_alignment,
                        ),
                    )
                    for name, spec in indexer_specs.items()
                },
                enable_kv_transfer=True,
                role=layout_mod.KVCacheGroupRole.HISPARSE_INDEXER,
            )

            hot_group_page_limit = max(block_bytes, indexer_group.page_size_bytes)
            hot_units: list[list[tuple[str, Any]]] = []
            for layer_name, layer_spec in host_specs.items():
                if layer_spec.is_index_group_leader or not hot_units:
                    hot_units.append([])
                hot_units[-1].append((layer_name, layer_spec))

            device_groups: list[Any] = []
            hot_groups: list[Any] = []

            def append_hot_group(layers: list[tuple[str, Any]]) -> None:
                page_sizes = {spec.page_size_bytes for _, spec in layers}
                if len(page_sizes) != 1:
                    raise ValueError(
                        "HiSparse hot-cache groups require one page size, got "
                        f"{sorted(page_sizes)}."
                    )
                alignments = {spec.block_stride_alignment for _, spec in layers}
                if len(alignments) != 1:
                    raise ValueError(
                        "HiSparse hot-cache groups require one block stride "
                        f"alignment, got {alignments}."
                    )
                for suffix, groups in (
                    (layout_mod.HISPARSE_DEVICE_SUFFIX, device_groups),
                    (layout_mod.HISPARSE_HOT_SUFFIX, hot_groups),
                ):
                    groups.append(
                        layout_mod.KVCacheGroup.from_layers(
                            {
                                f"{name}{suffix}": page_layer_configs[
                                    f"{name}{suffix}"
                                ]
                                for name, _ in layers
                            },
                            enable_kv_transfer=False,
                        )
                    )

            current: list[tuple[str, Any]] = []
            current_page = 0
            for unit in hot_units:
                unit_page = sum(spec.page_size_bytes for _, spec in unit)
                if current and current_page + unit_page > hot_group_page_limit:
                    append_hot_group(current)
                    current = []
                    current_page = 0
                current.extend(unit)
                current_page += unit_page
            if current:
                append_hot_group(current)

            host_group = layout_mod.KVCacheGroup.from_layers(
                {
                    name: layout_mod.replace(
                        sparse_layers[name],
                        manager_config=layout_mod.ManagerConfig(
                            layout_mod.HiSparseHostManager,
                            sparse_layers[name].manager_config.params,
                        ),
                    )
                    for name in host_specs
                },
                host_resident=True,
                enable_kv_transfer=True,
            )
            return [
                host_group,
                indexer_group,
                *device_groups,
                *hot_groups,
                *regular_groups,
            ]

        layout_mod._fill_hisparse_groups = _fill_hisparse_groups
        _patch_attr_everywhere(
            "_fill_hisparse_groups", old_fill, _fill_hisparse_groups
        )

    old_create = layout_mod.create_hisparse_layout
    src = inspect.getsource(old_create)
    if "sharded_host_specs" not in src:
        _anchor(old_create, "gqa_host_specs = [")
        _anchor(old_create, "if gqa_host_specs:")

        def create_hisparse_layout(
            vllm_config: Any,
            groups: list[Any],
            host_budget: int,
        ) -> Any:
            """Size the host pool for groups laid out by
            `get_hisparse_kv_cache_groups`."""
            (host_group,) = [group for group in groups if group.host_resident]
            from vllm.v1.core.kv_cache_planning import layer_tp_replicas

            parallel = vllm_config.parallel_config
            tp_size = parallel.tensor_parallel_size
            sharded_host_specs = [
                spec
                for spec in host_group.kv_cache_specs.values()
                if not isinstance(spec, layout_mod.MLAAttentionSpec)
                and layer_tp_replicas(
                    spec, tp_size, parallel.decode_context_parallel_size
                )
                < tp_size
            ]
            shared_host_pool = (
                not sharded_host_specs
                and layout_mod.use_shared_hisparse_host_pool(vllm_config)
            )
            host_block_stride = layout_mod.get_hisparse_host_block_stride(
                host_group.page_size_bytes,
                use_shared_host_pool=shared_host_pool,
            )
            logical_block_bytes = host_block_stride
            if sharded_host_specs:
                total_num_kv_heads = (
                    vllm_config.model_config.get_total_num_kv_heads()
                )
                logical_block_bytes = sum(
                    spec.num_states
                    * total_num_kv_heads
                    * spec.state_content_size_bytes
                    for spec in sharded_host_specs
                )
            gpu_block_size = host_group.block_size
            # A vLLM-managed indexer offload tier holds the same tokens as the
            # host pool, so the budget is split in proportion to their
            # per-token sizes, counting each copy the tier keeps per copy of
            # the host pool.
            indexer_chunk_bytes = indexer_block_size = 0
            indexer_copies = host_pool_copies = 1
            hisparse_config = vllm_config.attention_config.hisparse_config
            assert hisparse_config is not None
            if (
                hisparse_config.auto_total_host_mem_gib is not None
                and vllm_config.kv_transfer_config is not None
                and vllm_config.kv_transfer_config.has_connector(
                    "OffloadingConnector"
                )
            ):
                from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
                    use_replicated_offload_layout,
                )
                from vllm.v1.core.kv_cache_planning import kv_cache_groups_tp_replicas

                (indexer_group,) = [
                    group
                    for group in groups
                    if group.role is layout_mod.KVCacheGroupRole.HISPARSE_INDEXER
                ]
                indexer_block_size = indexer_group.block_size
                indexer_chunk_bytes = layout_mod.round_up(
                    indexer_group.page_size_bytes,
                    layout_mod.SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT,
                )
                num_hosts = parallel.world_size // parallel.local_world_size
                indexer_replicated = (
                    layout_mod.get_device_runtime().capabilities.shared_region
                    and use_replicated_offload_layout(
                        vllm_config,
                        kv_cache_groups_tp_replicas(
                            [indexer_group],
                            parallel.tensor_parallel_size,
                            parallel.decode_context_parallel_size,
                        ),
                    )
                )
                indexer_copies = (
                    num_hosts if indexer_replicated else parallel.world_size
                )
                if not sharded_host_specs:
                    host_pool_copies = (
                        num_hosts if shared_host_pool else parallel.world_size
                    )
                logical_block_bytes += layout_mod.cdiv(
                    indexer_chunk_bytes * gpu_block_size * indexer_copies,
                    indexer_block_size * host_pool_copies,
                )
            host_num_blocks = host_budget // logical_block_bytes
            indexer_offload_bytes = (
                layout_mod.cdiv(host_num_blocks * gpu_block_size, indexer_block_size)
                * indexer_chunk_bytes
                * indexer_copies
                // host_pool_copies
                if indexer_block_size
                else 0
            )
            if host_num_blocks <= 0:
                raise ValueError("HiSparse has no allocatable host blocks.")
            # Every computed page needs a host block, so one request at
            # max_model_len must fit alongside the pool's null block and a
            # copy-on-write tail.
            min_host_blocks = (
                layout_mod.cdiv(vllm_config.model_config.max_model_len, gpu_block_size)
                + 2
            )
            if host_num_blocks < min_host_blocks:
                raise ValueError(
                    f"HiSparse host pool holds {host_num_blocks * gpu_block_size} "
                    f"tokens but max_model_len needs "
                    f"{min_host_blocks * gpu_block_size}; increase host_pool_gib "
                    f"to at least "
                    f"{layout_mod.cdiv(min_host_blocks * logical_block_bytes * 100, layout_mod.GiB_bytes) / 100:.2f}."
                )
            layout_mod.logger.info_once(
                "HiSparse host pool: %.2f GiB per replica holds %d tokens; pinning "
                "%.2f GiB %s%s.",
                host_budget / layout_mod.GiB_bytes,
                host_num_blocks * gpu_block_size,
                host_num_blocks * host_block_stride / layout_mod.GiB_bytes,
                "per replica, shared by its TP ranks"
                if shared_host_pool
                else "per rank",
                f" and {indexer_offload_bytes / layout_mod.GiB_bytes:.2f} GiB for the indexer offload tier"
                if indexer_offload_bytes
                else "",
            )

            return layout_mod.HiSparseLayout(
                host_group=host_group,
                device_pool_groups=[
                    group for group in groups if not group.host_resident
                ],
                host_num_blocks=host_num_blocks,
                host_block_stride=host_block_stride,
                shared_host_pool=shared_host_pool,
            )

        layout_mod.create_hisparse_layout = create_hisparse_layout
        _patch_attr_everywhere(
            "create_hisparse_layout", old_create, create_hisparse_layout
        )


def _patch_hisparse_speculator_config() -> None:
    """Apply the #75372 draft max_model_len sizing to a pre-#75372 vLLM.

    Draft layers (e.g. the sparse indexer's logits and top-k buffers) must be
    sized for every position max_model_len lets the draft take. The nightly
    passes the draft's own `max_model_len` before the target-position override;
    #75372 asks the speculator config for the positions the draft can actually
    take (e.g. the yarn cache positions) and logs when it grows.
    """
    import vllm.v1.worker.gpu.spec_decode.speculator_config as spec_mod

    if not hasattr(spec_mod, "logger"):
        from vllm.logger import init_logger

        spec_mod.logger = init_logger(spec_mod.__name__)

    old_configure = spec_mod.DraftModelSpeculatorConfig.configure
    src = inspect.getsource(old_configure)
    if "prev_draft_max_model_len" in src:
        return
    _anchor(old_configure, "spec.draft_model_config.max_model_len = (")
    _anchor(old_configure, "spec.draft_model_config.max_model_len,")
    _anchor(old_configure, "SpeculativeConfig._maybe_override_draft_max_model_len(")

    def configure(cls: Any, spec: Any) -> None:
        from vllm.config import ModelConfig, SpeculativeConfig

        spec.prompt_lookup_max = 0
        spec.prompt_lookup_min = 0
        if spec.model is None:
            return

        target = spec.target_model_config
        draft_hf_overrides = cls.draft_hf_overrides(spec)
        spec.draft_model_config = ModelConfig(
            model=spec.model,
            runner="draft",
            tokenizer=target.tokenizer,
            tokenizer_mode=target.tokenizer_mode,
            trust_remote_code=target.trust_remote_code,
            allowed_local_media_path=target.allowed_local_media_path,
            allowed_media_domains=target.allowed_media_domains,
            dtype=target.dtype,
            seed=target.seed,
            revision=spec.revision,
            code_revision=spec.code_revision,
            tokenizer_revision=target.tokenizer_revision,
            max_model_len=spec.max_model_len,  # type: ignore[arg-type]
            spec_target_max_model_len=target.max_model_len,
            quantization=spec.quantization,
            quantization_config=cls.draft_quantization_config(spec),
            enforce_eager=target.enforce_eager,
            max_logprobs=target.max_logprobs,
            hf_overrides=draft_hf_overrides,
            config_format=target.config_format,
        )

        config_cls = spec_mod._resolve_checkpoint_config_class(spec, cls)
        if spec.method is None:
            spec.method = config_cls.base_method  # type: ignore[assignment]

        if config_cls.shares_target_positions:
            SpeculativeConfig._maybe_override_draft_max_position_embeddings(
                spec.draft_model_config.hf_text_config, target.max_model_len
            )
        config_cls.adapt_draft_model_config(spec)
        config_cls.resolve_num_speculative_tokens(spec)
        if spec.num_speculative_tokens is None:
            raise ValueError(
                "A speculative model was provided, but "
                "`num_speculative_tokens` was not provided"
            )

        spec.draft_tensor_parallel_size = SpeculativeConfig._verify_and_get_draft_tp(
            spec.target_parallel_config, spec.draft_tensor_parallel_size
        )
        if spec.draft_decode_context_parallel_size is None:
            spec.draft_decode_context_parallel_size = (
                config_cls.default_draft_decode_context_parallel_size(spec)
            )
        spec.draft_decode_context_parallel_size = (
            SpeculativeConfig._verify_and_get_draft_dcp(
                spec.target_parallel_config, spec.draft_decode_context_parallel_size
            )
        )
        prev_draft_max_model_len = spec.draft_model_config.max_model_len
        draft_max_model_len = prev_draft_max_model_len
        # Size draft layers (e.g. the sparse indexer's logits and top-k
        # buffers) for every position max_model_len lets the draft take.
        if config_cls.shares_target_positions:
            draft_max_model_len = (
                config_cls(spec).max_model_len or target.max_model_len
            )
        spec.draft_model_config.max_model_len = (
            SpeculativeConfig._maybe_override_draft_max_model_len(
                spec.max_model_len,
                draft_max_model_len,
                target.max_model_len,
            )
        )
        if (
            spec.max_model_len is None
            and spec.draft_model_config.max_model_len > prev_draft_max_model_len
        ):
            spec_mod.logger.info(
                "Overriding draft model max model len from %d to %d",
                prev_draft_max_model_len,
                spec.draft_model_config.max_model_len,
            )
        # From the final draft config, so EP agrees with its expert count.
        spec.draft_parallel_config = SpeculativeConfig.create_draft_parallel_config(
            spec.target_parallel_config,
            spec.draft_tensor_parallel_size,
            draft_model_config=spec.draft_model_config,
        )

    spec_mod.DraftModelSpeculatorConfig.configure = classmethod(configure)


def patch_hisparse() -> None:
    """Patch the pre-#75372 HiSparse core for NemoChonk sparse MQA."""
    _patch_hisparse_binding()
    _patch_hisparse_layout()
    _patch_hisparse_speculator_config()


def patch_all() -> None:
    _ensure_mistral_common_compat()
    patch_mistral_config()
    patch_model_registry()
    patch_quantization()
    patch_model_config()
    patch_breakable_cudagraphs()
    patch_speculative()
    patch_moe_activation()
    patch_pixtral_compat()
    patch_hisparse()
