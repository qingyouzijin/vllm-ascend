import vllm
from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import QwenGatedDeltaNetAttention
from vllm.model_executor.models.qwen3_dflash import DFlashQwen3Model
from vllm.v1.attention.backends.gdn_attn import GDNAttentionBackend

import vllm_ascend.ops.gdn as gdn_ops
from vllm_ascend._310p.ops.fla.gdn_310 import (
    AscendGatedDeltaNetAttention310,
    update_conv1d_graph_params_310p,
)
from vllm_ascend._310p.ops.fla.idex import (
    prepare_chunk_indices_310,
    prepare_chunk_offsets_310,
)
from vllm_ascend._310p.ops.gdn_attn_builder_310 import GDNAttentionMetadataBuilder310
from vllm_ascend._310p.spec_decode.dflash_model_310 import (
    patch_dflash_read_mask_embedding_310,
    precompute_and_store_context_kv_310,
)
from vllm_ascend._310p.spec_decode.dflash_proposer_310 import (
    AscendDflashProposer310,
    wrap_dummy_run_with_draft_flag,
)
from vllm_ascend._310p.spec_decode.llm_base_proposer_310 import AscendSpecDecodeBaseProposer310
from vllm_ascend.spec_decode.dflash_proposer import AscendDflashProposer
from vllm_ascend.spec_decode.llm_base_proposer import AscendSpecDecodeBaseProposer

vllm.model_executor.layers.fla.ops.index.prepare_chunk_indices = prepare_chunk_indices_310

vllm.model_executor.layers.fla.ops.index.prepare_chunk_offsets = prepare_chunk_offsets_310

# 310P GDN causal conv1d uses buffer_replay; keep shared gdn.py unchanged.
gdn_ops.update_conv1d_graph_params = update_conv1d_graph_params_310p

# 310P: skip NPU index_fill_ when there are no discarded requests.
AscendSpecDecodeBaseProposer.prepare_next_token_ids_padded = (  # type: ignore[method-assign]
    AscendSpecDecodeBaseProposer310.prepare_next_token_ids_padded
)

# Keep draft-local RoPE enabled for the complete real drafting forward.
AscendSpecDecodeBaseProposer._run_merged_draft = (  # type: ignore[method-assign]
    AscendSpecDecodeBaseProposer310._run_merged_draft
)

# 310P has no Triton, so DFlash builds its inputs through the AscendC op.
AscendDflashProposer.set_inputs_first_pass = (  # type: ignore[method-assign]
    AscendDflashProposer310.set_inputs_first_pass
)
AscendDflashProposer.build_model_inputs_first_pass = (  # type: ignore[method-assign]
    AscendDflashProposer310.build_model_inputs_first_pass
)
AscendDflashProposer._build_first_pass_per_layer_attn_metadata = (  # type: ignore[method-assign]
    AscendDflashProposer310._build_first_pass_per_layer_attn_metadata
)

# The profiling path invokes the drafter directly; enable draft-local RoPE.
AscendDflashProposer.dummy_run = wrap_dummy_run_with_draft_flag(  # type: ignore[method-assign]
    AscendDflashProposer.dummy_run
)

# Force PyTorch fallbacks for runtime paths gated only by HAS_TRITON.
import vllm_ascend.sample.rejection_sampler as _rejection_sampler_mod  # noqa: E402
import vllm_ascend.sample.sampler as _sampler_mod  # noqa: E402
import vllm_ascend.spec_decode.llm_base_proposer as _llm_base_proposer_mod  # noqa: E402

for _mod in (_rejection_sampler_mod, _sampler_mod, _llm_base_proposer_mod):
    if getattr(_mod, "HAS_TRITON", False):
        _mod.HAS_TRITON = False

# Generic Qwen DFlash patching is excluded on 310P.
DFlashQwen3Model.precompute_and_store_context_kv = (  # type: ignore[method-assign]
    precompute_and_store_context_kv_310
)
patch_dflash_read_mask_embedding_310()

# Patch _warmup_prefill_kernels to no-op on 310P: triton.next_power_of_2 does
# not exist in the triton version used on 310P CI, and NPU does not use these
# CUDA warmup kernel anyway.
QwenGatedDeltaNetAttention._warmup_prefill_kernels = lambda self, qkv_or_qkvz, v_dim: None  # type: ignore[method-assign]
QwenGatedDeltaNetAttention._forward_core = AscendGatedDeltaNetAttention310._forward_core
QwenGatedDeltaNetAttention.get_state_dtype = AscendGatedDeltaNetAttention310.get_state_dtype

# Qwen3.5 on this 310P release line still routes GDN layers through the
# upstream backend. Use the branch's 310P builder so DFlash parallel drafting
# gets the same decode threshold and 310P metadata handling as full attention.
GDNAttentionBackend.get_builder_cls = staticmethod(  # type: ignore[method-assign]
    lambda: GDNAttentionMetadataBuilder310
)
