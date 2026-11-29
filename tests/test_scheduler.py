"""CPU regressions: python -m pytest tests/test_scheduler.py (numpy, xxhash).

Load the scheduling modules without nanovllm's GPU-dependent public entry point.
Only model execution is replaced; KV allocation and prefix hashing are real.
"""
import ast
import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_method(filename, class_name, method_name, **globals_):
    """Execute a production method without importing CUDA/FlashAttention."""
    tree = ast.parse((ROOT / filename).read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == class_name)
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == method_name)
    method.decorator_list = []
    namespace = dict(globals_)
    source = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), method], type_ignores=[])
    exec(compile(ast.fix_missing_locations(source), filename, "exec"), namespace)
    return namespace[method_name]


@pytest.fixture
def api(monkeypatch):
    for name, directory in [("nanovllm", ROOT / "nanovllm"), ("nanovllm.engine", ROOT / "nanovllm/engine")]:
        package = ModuleType(name)
        package.__path__ = [str(directory)]
        monkeypatch.setitem(sys.modules, name, package)
    config_module = ModuleType("nanovllm.config")
    config_module.Config = SimpleNamespace
    monkeypatch.setitem(sys.modules, "nanovllm.config", config_module)
    names = ["nanovllm.sampling_params", "nanovllm.engine.sequence", "nanovllm.engine.block_manager", "nanovllm.engine.scheduler"]
    modules = []
    for name in names:
        spec = importlib.util.spec_from_file_location(name, ROOT / (name.replace(".", "/") + ".py"))
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        modules.append(module)
    sampling, sequence, _, scheduler = modules
    monkeypatch.setattr(sequence.Sequence, "block_size", 4)

    def make_scheduler(tokens=8, seqs=8, blocks=32):
        return scheduler.Scheduler(SimpleNamespace(
            max_num_batched_tokens=tokens, max_num_seqs=seqs,
            eos=99, kvcache_block_size=4, num_kvcache_blocks=blocks,
        ))

    def make_seq(ids, max_tokens=10):
        return sequence.Sequence(ids, sampling.SamplingParams(max_tokens=max_tokens))

    def running(sched, seq, cached=0, decode=False):
        sched.block_manager.allocate(seq, 0)
        seq.status = sequence.SequenceStatus.RUNNING
        seq.num_cached_tokens = cached
        seq.is_prefill = not decode
        sched.running.append(seq)
        return seq

    def finish(sched, batch, token=42):
        needs = [seq.num_cached_tokens + seq.num_scheduled_tokens == len(seq) for seq in batch]
        sched.postprocess(batch, [token] * sum(needs), needs)

    return SimpleNamespace(scheduler=make_scheduler, seq=make_seq, running=running,
                           finish=finish, status=sequence.SequenceStatus)


def test_decode_precedes_earlier_chunked_prefill(api):
    sched = api.scheduler(tokens=3)
    prefill = api.running(sched, api.seq(list(range(8))))
    decode = api.running(sched, api.seq([10, 11]), cached=1, decode=True)
    batch = sched.schedule()
    assert batch == [decode]
    api.finish(sched, batch)
    batch = sched.schedule()
    assert batch == [prefill]
    assert prefill.num_scheduled_tokens == 2
    api.finish(sched, batch)
    assert sched.schedule() == [decode]


def test_sequence_budget_is_shared_between_phases(api):
    sched = api.scheduler(tokens=10, seqs=2)
    decode = api.running(sched, api.seq([1, 2]), cached=1, decode=True)
    first, second = api.seq([3, 4]), api.seq([5, 6])
    sched.add(first)
    sched.add(second)
    api.finish(sched, sched.schedule())
    assert sched.schedule() == [first]
    assert list(sched.waiting) == [second]


def test_exhausted_budget_skips_empty_prefill_phase(api):
    sched = api.scheduler(tokens=1)
    decode = api.running(sched, api.seq([1, 2]), cached=1, decode=True)
    prefill = api.seq([3, 4])
    sched.add(prefill)
    for _ in range(3):
        assert (batch := sched.schedule()) == [decode]
        api.finish(sched, batch)
        assert list(sched.waiting) == [prefill]


def test_one_token_prefill_tail_stays_prefill(api):
    sched = api.scheduler(tokens=4)
    seq = api.seq([1, 2, 3, 4, 5])
    sched.add(seq)
    api.finish(sched, sched.schedule())
    assert seq.is_prefill and seq.num_cached_tokens == 4
    batch = sched.schedule()
    assert batch == [seq] and seq.is_prefill and seq.num_scheduled_tokens == 1
    api.finish(sched, batch)
    assert not seq.is_prefill
    batch = sched.schedule()
    assert batch == [seq] and not seq.is_prefill


def test_preempt_prefill_before_earlier_decode_without_evicting_selected(api):
    sched = api.scheduler(tokens=4, blocks=3)
    prefill = api.running(sched, api.seq([8, 9]))
    first = api.running(sched, api.seq([1, 2, 3, 4]), cached=3, decode=True)
    second = api.running(sched, api.seq([5, 6, 7, 8]), cached=3, decode=True)
    # Both decoders now need one new block, with no free blocks available.
    for seq in [first, second]:
        seq.append_token(12)
        seq.num_cached_tokens = 4
    batch = sched.schedule()
    assert batch == [first]
    assert first.status == api.status.RUNNING
    assert second.status == prefill.status == api.status.WAITING
    assert second.is_prefill and second.num_cached_tokens == 0
    api.finish(sched, batch)
    assert all(sched.block_manager.blocks[i].ref_count > 0 for i in first.block_table)


def test_decode_self_preemption_reports_impossible_capacity(api):
    sched = api.scheduler(blocks=1)
    seq = api.running(sched, api.seq([1, 2, 3, 4]), cached=3, decode=True)
    seq.append_token(5)
    seq.num_cached_tokens = 4
    with pytest.raises(RuntimeError, match="KV cache"):
        sched.schedule()
    assert list(sched.waiting) == [seq]
    assert not seq.block_table and seq.is_prefill


def test_decode_completion_frees_cache_before_prefill_admission(api):
    sched = api.scheduler(blocks=1)
    decode = api.running(sched, api.seq([1], max_tokens=1), cached=0, decode=True)
    prefill = api.seq([3, 4])
    sched.add(prefill)
    api.finish(sched, sched.schedule())
    assert decode.is_finished
    assert sched.schedule() == [prefill]
    assert prefill.block_table


def test_prefix_cache_reuse_after_phase_completion(api):
    sched = api.scheduler()
    seq = api.seq([1, 2, 3, 4, 5], max_tokens=1)
    sched.add(seq)
    api.finish(sched, sched.schedule())
    assert seq.is_finished
    reused = api.seq([1, 2, 3, 4, 6])
    sched.add(reused)
    assert sched.schedule() == [reused]
    assert reused.num_cached_tokens == 4
    assert reused.num_scheduled_tokens == 1 and reused.is_prefill


def test_step_returns_decode_without_executing_prefill(api):
    sched = api.scheduler()
    decode = api.running(sched, api.seq([1], max_tokens=1), cached=0, decode=True)
    prefill = api.seq([2, 3, 4])
    sched.add(prefill)
    calls = []

    def call(method, batch, uniform):
        calls.append((method, list(batch), uniform))
        needs = [seq.num_cached_tokens + seq.num_scheduled_tokens == len(seq) for seq in batch]
        return [42] * sum(needs), needs

    engine = SimpleNamespace(scheduler=sched, model_runner=SimpleNamespace(call=call))
    step = load_method("nanovllm/engine/llm_engine.py", "LLMEngine", "step")
    outputs, p, d = step(engine)
    assert outputs == [(decode.seq_id, [42])] and (p, d) == (0, 1)
    assert calls == [("run", [decode], True)]
    assert prefill.status == api.status.WAITING
    assert step(engine)[1:] == (3, 0)
    assert calls[-1] == ("run", [prefill], False)


def test_idle_step_does_not_invoke_model(api):
    engine = SimpleNamespace(scheduler=api.scheduler(), model_runner=None)
    step = load_method("nanovllm/engine/llm_engine.py", "LLMEngine", "step")
    assert step(engine) == ([], 0, 0)


@pytest.mark.parametrize("tokens,seqs", [(0, 1), (1, 0), (-1, 2)])
def test_invalid_budgets_fail_early(api, tokens, seqs):
    with pytest.raises(ValueError, match="positive"):
        api.scheduler(tokens=tokens, seqs=seqs)


def test_blocked_waiting_request_has_clear_error(api):
    sched = api.scheduler(blocks=1)
    sched.add(api.seq(list(range(9))))
    with pytest.raises(RuntimeError, match="KV cache"):
        sched.schedule()


def test_prepare_prefill_does_not_misclassify_one_token_tail(api):
    class Tensor(list):
        def cuda(self, **kwargs):
            return self

    fake_torch = SimpleNamespace(tensor=lambda values, **kwargs: Tensor(values),
                                 int64=None, int32=None, bool=None)
    contexts = []
    prepare = load_method("nanovllm/engine/model_runner.py", "ModelRunner", "prepare_prefill",
                          torch=fake_torch, set_context=lambda *args: contexts.append(args))
    seq = api.seq([1, 2, 3, 4, 5])
    seq.num_cached_tokens = 4
    seq.num_scheduled_tokens = 1
    seq.block_table = [0, 1]
    runner = SimpleNamespace(block_size=4, prepare_block_tables=lambda seqs: [[0, 1]])
    ids, positions, needs = prepare(runner, [seq])
    assert (ids, positions, needs) == ([5], [4], [True])
    assert contexts[0][:2] == (True, 0)


@pytest.mark.parametrize("max_bs", [1, 3, 7, 10, 17, 31, 512, 513])
def test_graph_capture_covers_configured_batch_sizes(max_bs):
    from contextlib import nullcontext

    class Buffer:
        def __init__(self, n):
            self.n = n

        def __getitem__(self, key):
            return self

        def __setitem__(self, key, value):
            pass

        def size(self, dim):
            return self.n

        def fill_(self, value):
            pass

        def zero_(self):
            pass

    replayed = []

    class Graph:
        def pool(self):
            return object()

        def replay(self):
            replayed.append(self)

    fake_torch = SimpleNamespace(
        zeros=lambda n, *args, **kwargs: Buffer(n), int64=None, int32=None,
        cuda=SimpleNamespace(CUDAGraph=Graph, graph=lambda *args: nullcontext(), synchronize=lambda: None),
    )

    class Model:
        def __call__(self, ids, positions):
            return "eager"

        def compute_logits(self, hidden):
            return hidden

    runner = SimpleNamespace(config=SimpleNamespace(
        hf_config=SimpleNamespace(hidden_size=8), max_model_len=32, max_num_seqs=max_bs,
    ), block_size=4, model=Model(), enforce_eager=False)
    capture = load_method("nanovllm/engine/model_runner.py", "ModelRunner", "capture_cudagraph",
                          torch=fake_torch, set_context=lambda *args, **kwargs: None,
                          reset_context=lambda: None)
    capture(runner)
    assert max(runner.graph_bs) == min(max_bs, 512)
    assert min(runner.graph_bs) == 1
    assert all(bs <= min(max_bs, 512) for bs in runner.graphs)
    context = SimpleNamespace(slot_mapping=Buffer(1), context_lens=Buffer(1), block_tables=Buffer(1))
    run = load_method("nanovllm/engine/model_runner.py", "ModelRunner", "run_model",
                      get_context=lambda: context)
    for bs in range(1, min(max_bs, 512) + 1):
        run(runner, Buffer(bs), Buffer(bs), True)
    assert len(replayed) == min(max_bs, 512)
    assert run(runner, Buffer(max_bs), Buffer(max_bs), False) == "eager"
    runner.enforce_eager = True
    assert run(runner, Buffer(1), Buffer(1), True) == "eager"
    runner.enforce_eager = False
    assert run(runner, Buffer(513), Buffer(513), True) == "eager"


@pytest.mark.parametrize("seed", range(10))
def test_mixed_workload_completes_under_cache_pressure(api, seed):
    import random

    rng = random.Random(seed)
    sched = api.scheduler(tokens=5, seqs=3, blocks=7)
    seqs = [api.seq([rng.randrange(20) for _ in range(rng.randint(1, 10))],
                    max_tokens=rng.randint(1, 6)) for _ in range(20)]
    for seq in seqs:
        sched.add(seq)
    saw_decode = saw_prefill = False
    for _ in range(1000):
        if sched.is_finished():
            break
        batch = sched.schedule()
        assert batch
        assert len({seq.is_prefill for seq in batch}) == 1
        assert 0 < sum(seq.num_scheduled_tokens for seq in batch) <= 5
        assert len(batch) <= 3
        saw_prefill |= batch[0].is_prefill
        saw_decode |= not batch[0].is_prefill
        api.finish(sched, batch)
        manager = sched.block_manager
        references = [block for seq in sched.running for block in seq.block_table]
        for block in manager.blocks:
            assert block.ref_count == references.count(block.block_id)
        assert len(manager.free_block_ids) + len(manager.used_block_ids) == 7
    assert sched.is_finished()
    assert saw_decode and saw_prefill
    assert all(seq.num_completion_tokens == seq.max_tokens for seq in seqs)
    assert len(sched.block_manager.free_block_ids) == 7
