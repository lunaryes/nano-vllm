"""Host-side attention routing; preserves the scheduler's sequence/token order."""
def plan_mixed_attention(query_lengths, key_lengths, decode_flags):
    if not (len(query_lengths) == len(key_lengths) == len(decode_flags)):
        raise ValueError('attention metadata lengths differ')
    decode_tokens, decode_seqs = [], []
    prefill_tokens, prefill_seqs = [], []
    cu_q, cu_k = [0], [0]
    offset = 0
    for seq, (nq, nk, decode) in enumerate(zip(query_lengths, key_lengths, decode_flags)):
        if nq <= 0 or nk < nq:
            raise ValueError('invalid attention lengths')
        if decode:
            if nq != 1:
                raise ValueError('decode must schedule exactly one token')
            decode_tokens.append(offset)
            decode_seqs.append(seq)
        else:
            prefill_tokens.extend(range(offset, offset + nq))
            prefill_seqs.append(seq)
            cu_q.append(cu_q[-1] + nq)
            cu_k.append(cu_k[-1] + nk)
        offset += nq
    return dict(decode_tokens=decode_tokens, decode_seqs=decode_seqs,
                prefill_tokens=prefill_tokens, prefill_seqs=prefill_seqs,
                cu_q=cu_q, cu_k=cu_k,
                max_q=max((query_lengths[i] for i in prefill_seqs), default=0),
                max_k=max((key_lengths[i] for i in prefill_seqs), default=0),
                total_k=cu_k[-1],
                needs_cache=any(key_lengths[i] > query_lengths[i] for i in prefill_seqs))
