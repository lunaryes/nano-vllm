from collections import deque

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
        self._prefill_budget: tuple[int, int] | None = None
        if self.max_num_batched_tokens <= 0 or self.max_num_seqs <= 0:
            raise ValueError("Token and sequence budgets must be positive")

    def is_finished(self):
        return not self.waiting and not self.running

    def add(self, seq: Sequence):
        self.waiting.append(seq)

    def schedule(self) -> list[Sequence]:
        """Return one homogeneous forward, with a return boundary after decode.

        A scheduling round consists of decode followed by prefill using the
        remaining token and sequence budgets. Call postprocess before scheduling
        again so prefill can reuse blocks released by completed decodes.
        """
        if self._prefill_budget is not None:
            token_budget, seq_budget = self._prefill_budget
            self._prefill_budget = None
            seqs = self._schedule_prefill(token_budget, seq_budget)
            if seqs:
                return seqs

        seqs = self._schedule_decode()
        if seqs:
            self._prefill_budget = (
                self.max_num_batched_tokens - len(seqs),
                self.max_num_seqs - len(seqs),
            )
            return seqs

        seqs = self._schedule_prefill(self.max_num_batched_tokens, self.max_num_seqs)
        if not seqs and not self.is_finished():
            raise RuntimeError("No request can fit in the KV cache")
        return seqs

    def _schedule_decode(self) -> list[Sequence]:
        scheduled_seqs = []
        limit = min(self.max_num_seqs, self.max_num_batched_tokens)
        # Use a snapshot: preemption can remove requests anywhere in the queue.
        for seq in list(self.running):
            if len(scheduled_seqs) == limit:
                break
            if seq.status != SequenceStatus.RUNNING or seq.is_prefill:
                continue
            assert seq.block_table
            assert seq.num_cached_tokens == seq.num_tokens - 1
            while not self.block_manager.can_append(seq):
                # Never evict a request whose forward is already scheduled.
                candidates = [candidate for candidate in reversed(self.running)
                              if candidate is not seq and candidate not in scheduled_seqs]
                victim = next((candidate for candidate in candidates if candidate.is_prefill),
                              candidates[0] if candidates else seq)
                self.running.remove(victim)
                self.preempt(victim)
                if victim is seq:
                    break
            else:
                seq.num_scheduled_tokens = 1
                self.block_manager.may_append(seq)
                scheduled_seqs.append(seq)
        return scheduled_seqs

    def _schedule_prefill(self, token_budget: int, seq_budget: int) -> list[Sequence]:
        scheduled_seqs = []
        for seq in self.running:
            if len(scheduled_seqs) >= seq_budget or token_budget <= 0:
                break
            if not seq.is_prefill:
                continue
            seq.num_scheduled_tokens = min(seq.num_tokens - seq.num_cached_tokens, token_budget)
            token_budget -= seq.num_scheduled_tokens
            scheduled_seqs.append(seq)

        # waiting
        while self.waiting and len(scheduled_seqs) < seq_budget and token_budget > 0:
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

        return scheduled_seqs

    def preempt(self, seq: Sequence):
        seq.status = SequenceStatus.WAITING
        seq.is_prefill = True
        seq.num_scheduled_tokens = 0
        self.block_manager.deallocate(seq)
        self.waiting.appendleft(seq)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int], need_logits: list[bool]):
        token_idx = 0
        for seq, need in zip(seqs, need_logits):
            self.block_manager.hash_blocks(seq)
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            if not need:
                continue
            seq.is_prefill = False
            seq.append_token(token_ids[token_idx])
            if (not seq.ignore_eos and token_ids[token_idx] == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                seq.status = SequenceStatus.FINISHED
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
            token_idx += 1
