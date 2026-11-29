from collections import deque
from time import perf_counter

from nanovllm.config import Config
from nanovllm.engine.sequence import Sequence, SequenceStatus
from nanovllm.engine.block_manager import BlockManager


class Scheduler:

    def __init__(self, config: Config):
        self.max_num_seqs = config.max_num_seqs
        self.max_num_batched_tokens = config.max_num_batched_tokens
        self.eos = config.eos
        self.block_size = config.kvcache_block_size
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        self.reset_stats()

    def reset_stats(self):
        """Counters for the capacity experiment. Cheap enough to leave on."""
        self.t0 = None
        self.stats = dict(preemptions=0, preempted_seqs=set(), recomputed_tokens=0,
                          peak_running=0, peak_waiting=0, peak_submitted=0,
                          min_free_blocks=self.block_manager.total, steps=0,
                          prefill_tokens=0, decode_tokens=0,
                          preempt_by_reason={})
        self.events = []

    def snapshot_stats(self):
        stats = dict(self.stats)
        stats['preempted_seqs'] = len(stats['preempted_seqs'])
        stats['total_blocks'] = self.block_manager.total
        stats['free_blocks_now'] = len(self.block_manager.free_block_ids)
        return stats

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        if self.t0 is None:
            self.t0 = perf_counter()
        self.waiting.append(seq)

    def schedule(self) -> list[Sequence]:
        try:
            return self._schedule()
        finally:
            self._sample_stats()

    def _sample_stats(self):
        free = len(self.block_manager.free_block_ids)
        self.stats['steps'] += 1
        self.stats['peak_running'] = max(self.stats['peak_running'], len(self.running))
        self.stats['peak_waiting'] = max(self.stats['peak_waiting'], len(self.waiting))
        self.stats['peak_submitted'] = max(self.stats['peak_submitted'],
                                           len(self.running) + len(self.waiting))
        self.stats['min_free_blocks'] = min(self.stats['min_free_blocks'], free)

    def _schedule(self) -> list[Sequence]:
        scheduled_seqs = []
        token_budget = self.max_num_batched_tokens

        # running
        req_idx=0
        while self.running and req_idx<len(self.running) and len(scheduled_seqs) < self.max_num_seqs and token_budget > 0:
            seq = self.running[req_idx]
            assert seq.block_table
            if(seq.num_cached_tokens >= seq.num_tokens-1):
                # decode
                while not self.block_manager.can_append(seq):
                    if(req_idx==len(self.running)-1):
                        self.running.pop()
                        self.preempt(seq)
                        break
                    else:
                        self.preempt(self.running.pop(), reason="victim")
                else:
                    seq.num_scheduled_tokens = 1
                    seq.is_prefill = False
                    self.block_manager.may_append(seq)
                    token_budget= token_budget - seq.num_scheduled_tokens
                    req_idx=req_idx+1
                    scheduled_seqs.append(seq)
            else:
                # chunked prefill
                num_tokens = seq.num_tokens - seq.num_cached_tokens
                seq.num_scheduled_tokens = min(num_tokens, token_budget)
                token_budget= token_budget - seq.num_scheduled_tokens
                req_idx=req_idx+1
                scheduled_seqs.append(seq)

        if scheduled_seqs and token_budget == 0:
            return scheduled_seqs

        # waiting
        while self.waiting and len(scheduled_seqs) < self.max_num_seqs and token_budget > 0:
            seq = self.waiting[0]
            assert not seq.block_table
            num_cached_blocks = self.block_manager.can_allocate(seq)
            if num_cached_blocks == -1:
                break
            self.waiting.popleft()
            num_tokens = seq.num_tokens - num_cached_blocks * self.block_size
            self.block_manager.allocate(seq, num_cached_blocks)
            seq.num_scheduled_tokens = min(num_tokens, token_budget)
            token_budget= token_budget - seq.num_scheduled_tokens
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            scheduled_seqs.append(seq)

        assert scheduled_seqs
        return scheduled_seqs

    def preempt(self, seq: Sequence, reason: str = "self"):
        # Every preemption drops the whole block table, so the tokens it had
        # cached are processed again from scratch. That count is the recompute
        # cost the experiment reports; it excludes the first prefill because
        # only tokens already in the cache at preemption time are counted.
        discarded = seq.num_cached_tokens
        self.stats['preemptions'] += 1
        self.stats['preempted_seqs'].add(seq.seq_id)
        self.stats['recomputed_tokens'] += discarded
        self.stats['preempt_by_reason'][reason] = self.stats['preempt_by_reason'].get(reason, 0) + 1
        if self.t0 is not None:
            self.events.append(dict(
                t=perf_counter(), seq_id=seq.seq_id, reason=reason,
                cached_tokens=discarded, num_tokens=seq.num_tokens,
                running=len(self.running), waiting=len(self.waiting),
                free_blocks=len(self.block_manager.free_block_ids)))
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], need_logits: list[bool]):
        token_idx = 0
        for seq, need in zip(seqs, need_logits):
            self.block_manager.hash_blocks(seq)
            if seq.is_prefill:
                self.stats['prefill_tokens'] += seq.num_scheduled_tokens
            else:
                self.stats['decode_tokens'] += seq.num_scheduled_tokens
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if not need:
                continue
            seq.append_token(seq.forced_next(token_ids[token_idx]))
            if (not seq.ignore_eos and token_ids[token_idx] == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
            token_idx += 1
