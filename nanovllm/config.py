import os
from dataclasses import dataclass
from transformers import AutoConfig


@dataclass(slots=True)
class Config:
    model: str
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    fp8_decode_backend: str = "triton"
    # "fp8" (E4M3 + scales) or "bf16" (true two-byte cache, no scales).
    kv_cache_dtype: str = "fp8"
    hf_config: AutoConfig | None = None
    eos: int = -1
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1
    # Experiment-only knob: clamp the memory-derived block count so two
    # backends can be compared at the same *token capacity*. 0 means "use all
    # the blocks the allocator can find".
    kvcache_block_cap: int = 0

    def __post_init__(self):
        if self.fp8_decode_backend not in ("triton", "flash", "flash_async"):
            raise ValueError("fp8_decode_backend must be triton, flash or flash_async")
        if self.kv_cache_dtype not in ("fp8", "bf16"):
            raise ValueError("kv_cache_dtype must be fp8 or bf16")
        assert os.path.isdir(self.model)
        assert self.kvcache_block_size % 256 == 0
        assert 1 <= self.tensor_parallel_size <= 8
        self.hf_config = AutoConfig.from_pretrained(self.model)
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
