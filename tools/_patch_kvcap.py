"""Apply the capacity-experiment edits to the nano-llm tree (idempotent)."""
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else '/home/ll/projects/nano-vllm')


def edit(rel, old, new, count=1):
    path = ROOT / rel
    text = path.read_text()
    if new in text and old not in text:
        print(f'  = {rel} already applied')
        return
    assert text.count(old) == count, f'{rel}: expected {count} match, got {text.count(old)}'
    path.write_text(text.replace(old, new))
    print(f'  * {rel}')


# --- config: cache dtype switch -------------------------------------------
edit('nanovllm/config.py',
     '    fp8_decode_backend: str = "triton"\n',
     '    fp8_decode_backend: str = "triton"\n'
     '    # "fp8" (E4M3 + scales) or "bf16" (true two-byte cache, no scales).\n'
     '    kv_cache_dtype: str = "fp8"\n')
edit('nanovllm/config.py',
     '        assert os.path.isdir(self.model)\n',
     '        if self.kv_cache_dtype not in ("fp8", "bf16"):\n'
     '            raise ValueError("kv_cache_dtype must be fp8 or bf16")\n'
     '        assert os.path.isdir(self.model)\n')

# --- block manager: expose capacity --------------------------------------
edit('nanovllm/engine/block_manager.py',
     '        self.block_size = block_size\n        self.blocks',
     '        self.total = num_blocks\n        self.block_size = block_size\n        self.blocks')

# --- model runner: per-dtype budget + wiring ------------------------------
edit('nanovllm/engine/model_runner.py',
     '            layer.self_attn.attn.decode_backend = config.fp8_decode_backend\n',
     '            layer.self_attn.attn.decode_backend = config.fp8_decode_backend\n'
     '            layer.self_attn.attn.kv_dtype = config.kv_cache_dtype\n')

edit('nanovllm/engine/model_runner.py',
     '''        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * 1 # 量化为fp8
        block_bytes += hf_config.num_hidden_layers * self.block_size * num_kv_heads* 4 # V的scale进行存储
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim,dtype=torch.float8_e4m3fn)
        # V的scale进行存储
        self.v_scale = torch.empty(hf_config.num_hidden_layers,config.num_kvcache_blocks, self.block_size, num_kv_heads, dtype=torch.float32)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                module.v_scale = self.v_scale[layer_id]
                layer_id += 1
''',
     '''        if config.kv_cache_dtype == "bf16":
            # Two bytes per element, no per-slot scale. The block budget has to
            # follow the real cache layout; reusing the FP8 arithmetic here
            # would hand BF16 half the memory it needs and silently halve its
            # capacity, which is exactly the comparison the experiment makes.
            cache_dtype = hf_config.dtype
            element_bytes = torch.empty(0, dtype=cache_dtype).element_size()
            block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * element_bytes
        else:
            cache_dtype = torch.float8_e4m3fn
            block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * 1 # 量化为fp8
            block_bytes += hf_config.num_hidden_layers * self.block_size * num_kv_heads* 4 # V的scale进行存储
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        assert config.num_kvcache_blocks > 0
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim,dtype=cache_dtype)
        self.v_scale = torch.tensor([])
        if config.kv_cache_dtype != "bf16":
            # V的scale进行存储
            self.v_scale = torch.empty(hf_config.num_hidden_layers,config.num_kvcache_blocks, self.block_size, num_kv_heads, dtype=torch.float32)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                if config.kv_cache_dtype != "bf16":
                    module.v_scale = self.v_scale[layer_id]
                layer_id += 1

    def kv_cache_report(self):
        """Capacity bookkeeping required by the experiment protocol."""
        config, hf_config = self.config, self.config.hf_config
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        cache_bytes = self.kv_cache.numel() * self.kv_cache.element_size()
        scale_bytes = self.v_scale.numel() * self.v_scale.element_size()
        free, total = torch.cuda.mem_get_info()
        return dict(
            kv_cache_dtype=config.kv_cache_dtype, model_dtype=str(hf_config.dtype),
            decode_backend=config.fp8_decode_backend,
            num_kvcache_blocks=config.num_kvcache_blocks,
            block_size=self.block_size,
            block_bytes=cache_bytes // max(config.num_kvcache_blocks, 1),
            cacheable_tokens=config.num_kvcache_blocks * self.block_size,
            kv_cache_bytes=cache_bytes, scale_bytes=scale_bytes,
            num_kv_heads=num_kv_heads, head_dim=head_dim,
            gpu_memory_utilization=config.gpu_memory_utilization,
            allocated_mib=torch.cuda.memory_stats()["allocated_bytes.all.current"] / 2**20,
            reserved_mib=torch.cuda.memory_reserved() / 2**20,
            free_mib=free / 2**20, total_mib=total / 2**20,
            max_num_batched_tokens=config.max_num_batched_tokens,
            max_num_seqs=config.max_num_seqs, max_model_len=config.max_model_len,
            enforce_eager=config.enforce_eager)
''')

# --- scheduler: absolute event time so the worker can normalise -----------
edit('nanovllm/engine/scheduler.py',
     '                t=perf_counter() - self.t0, seq_id=seq.seq_id, reason=reason,',
     '                t=perf_counter(), seq_id=seq.seq_id, reason=reason,')

print('patched', ROOT)
