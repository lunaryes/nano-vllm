from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    num_decode: int = 0 # 混合批里的decode条数。
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    need_logits: torch.Tensor | None = None
    total_seqlen_k: int = 0
    mixed_attention: dict | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(is_prefill,num_decode=0, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None, need_logits=None, total_seqlen_k=0, mixed_attention=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill,num_decode, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables, need_logits, total_seqlen_k, mixed_attention)

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
