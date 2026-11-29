import atexit
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.multiprocessing as mp

from nanovllm.config import Config
from nanovllm.sampling_params import SamplingParams
from nanovllm.engine.sequence import Sequence
from nanovllm.engine.scheduler import Scheduler
from nanovllm.engine.model_runner import ModelRunner


class LLMEngine:

    def __init__(self, model, **kwargs):
        config_fields = {field.name for field in fields(Config)}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        config = Config(model, **config_kwargs)
        Sequence.block_size = config.kvcache_block_size
        self.ps = []
        self.events = []
        ctx = mp.get_context("spawn")
        for i in range(1, config.tensor_parallel_size):
            event = ctx.Event()
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            process.start()
            self.ps.append(process)
            self.events.append(event)
        self.model_runner = ModelRunner(config, 0, self.events)
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        config.eos = self.tokenizer.eos_token_id
        self.scheduler = Scheduler(config)
        self.trace = {}
        self.last_outputs = {}
        atexit.register(self.exit)

    def exit(self):
        self.model_runner.call("exit")
        del self.model_runner
        for p in self.ps:
            p.join()

    def reset_trace(self):
        """Drop per-request timing and scheduler counters between waves."""
        self.trace = {}
        self.scheduler.reset_stats()

    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams,
                    forced_tokens: list[int] | None = None, meta: dict | None = None):
        if isinstance(prompt, str):
            prompt = self.tokenizer.encode(prompt)
        seq = Sequence(prompt, sampling_params)
        if forced_tokens is not None:
            seq.forced_tokens = list(forced_tokens)
        self.scheduler.add(seq)
        self.trace[seq.seq_id] = dict(
            seq_id=seq.seq_id, prompt_tokens=len(prompt), meta=meta or {},
            submit=perf_counter(), first=None, last=None,
            output_tokens=0, finished=False, preempted=0)
        return seq.seq_id

    def step(self):
        seqs = self.scheduler.schedule()
        is_uniform = all(seq.is_prefill==0 for seq in seqs)
        num_tokens_prefill = sum(seq.num_scheduled_tokens for seq in seqs if seq.is_prefill)
        num_tokens_decode = sum(seq.num_scheduled_tokens for seq in seqs if not seq.is_prefill)
        # Synchronous: the sampler's .tolist() drains the step, so the
        # timestamps below describe tokens that are actually readable, not the
        # moment the CUDA call was queued. Both arms pay the same sync.
        token_ids,need_logits = self.model_runner.call("run", seqs, is_uniform)
        self.scheduler.postprocess(seqs, token_ids, need_logits)
        now = perf_counter()
        for seq in seqs:
            entry = self.trace.get(seq.seq_id)
            if entry is None:
                continue
            entry['output_tokens'] = seq.num_completion_tokens
            if seq.num_completion_tokens and entry['first'] is None:
                entry['first'] = now
            if seq.is_finished and not entry['finished']:
                entry['last'] = now
                entry['finished'] = True
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens_prefill,num_tokens_decode

    def is_finished(self):
        return self.scheduler.is_finished()

    def run_wave(self, requests: list[dict], use_tqdm: bool = False) -> float:
        """Submit every request up front, then step until the wave drains.

        Returns the wall time of the whole wave. All requests enter the queue
        before the first schedule() call, so concurrency means one submitted
        wave, not a rate.
        """
        pbar = tqdm(total=len(requests), desc="Generating", dynamic_ncols=True,
                    disable=not use_tqdm)
        start = perf_counter()
        for request in requests:
            self.add_request(request['prompt'], request['sampling'],
                             request.get('forced'), request.get('meta'))
        collected = {}
        while not self.is_finished():
            output, _, _ = self.step()
            for seq_id, token_ids in output:
                collected[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        self.last_outputs = collected
        return perf_counter() - start

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
    ) -> list[str]:
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        for prompt, sp in zip(prompts, sampling_params):
            self.add_request(prompt, sp)
        outputs = {}
        total_throughput = 0.
        while not self.is_finished():
            t = perf_counter()
            output, num_tokens_prefill, num_tokens_decode = self.step() # TODO
            dt= perf_counter() - t
            total_throughput = (num_tokens_prefill + num_tokens_decode) / dt
            pbar.set_postfix({
                "Total_Throughput": f"{int(total_throughput)}tok/s",
                "P": f"{int(num_tokens_prefill)}",
                "D": f"{int(num_tokens_decode)}",
            })
            for seq_id, token_ids in output:
                outputs[seq_id] = token_ids
                pbar.update(1)
        pbar.close()
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        return outputs
