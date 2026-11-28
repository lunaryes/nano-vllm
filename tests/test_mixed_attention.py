"""CPU-only regression tests for mixed scheduling and operator dispatch."""
import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]

def load_file(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

planner = load_file('attention_partition', 'nanovllm/utils/attention_partition.py')


class Tensor:
    def __init__(self, values):
        self.values = list(values)
        self.dtype = 'bf16'
    def numel(self):
        return len(self.values)
    def index_select(self, dim, indices):
        return Tensor([self.values[i] for i in indices.values])
    def index_copy_(self, dim, indices, source):
        for i, value in zip(indices.values, source.values):
            self.values[i] = value


class Module:
    def register_buffer(self, name, value, **kwargs):
        setattr(self, name, value)


class MixedAttentionTests(unittest.TestCase):
    def test_interleaved_plan(self):
        part = planner.plan_mixed_attention([3, 1, 2, 1], [3, 100, 7, 25], [False, True, False, True])
        self.assertEqual(part['decode_tokens'], [3, 6])
        self.assertEqual(part['decode_seqs'], [1, 3])
        self.assertEqual(part['prefill_tokens'], [0, 1, 2, 4, 5])
        self.assertEqual(part['prefill_seqs'], [0, 2])
        self.assertEqual(part['cu_q'], [0, 3, 5])
        self.assertEqual(part['cu_k'], [0, 3, 10])
        self.assertEqual(part['total_k'], 10)
        self.assertEqual(part['max_k'], 7)  # exclude long decode contexts
        self.assertTrue(part['needs_cache'])

    def test_bad_decode_length(self):
        with self.assertRaises(ValueError):
            planner.plan_mixed_attention([2], [10], [True])

    def test_dispatch_and_output_order(self):
        for prefix in [False, True]:
            with self.subTest(prefix=prefix):
                part = planner.plan_mixed_attention([2, 1, 3, 1],
                    [5 if prefix else 2, 100, 3, 25], [False, True, False, True])
                for key in ['decode_tokens', 'decode_seqs', 'prefill_tokens', 'prefill_seqs', 'cu_q', 'cu_k']:
                    part[key] = Tensor(part[key])
                context = types.SimpleNamespace(
                    is_prefill=True, mixed_attention=part, slot_mapping=Tensor(range(7)),
                    block_tables=Tensor(['p0', 'd0', 'p1', 'd1']),
                    context_lens=Tensor([5 if prefix else 2, 100, 3, 25]))
                fake_torch = types.ModuleType('torch')
                fake_torch.Tensor = Tensor
                fake_torch.tensor = Tensor
                fake_torch.float32 = 'fp32'
                fake_torch.ones = lambda n, **kw: Tensor([1] * n)
                fake_torch.empty_like = lambda t: Tensor([None] * t.numel())
                fake_torch.nn = types.SimpleNamespace(Module=Module)
                flash = Mock(side_effect=lambda q, *a, **kw: Tensor([x + 100 for x in q.values]))
                decode = Mock(side_effect=lambda q, *a: Tensor([x + 200 for x in q.values]))
                gather = Mock(return_value=(Tensor(['gathered_k']), Tensor(['gathered_v'])))
                store = Mock()
                stubs = {
                    'torch': fake_torch,
                    'flash_attn': types.SimpleNamespace(flash_attn_varlen_func=flash),
                    'nanovllm.layers.fp8_kvcache': types.SimpleNamespace(
                        store_kvcache=store, paged_decode=decode, gather_kvcache=gather),
                    'nanovllm.utils.context': types.SimpleNamespace(get_context=lambda: context),
                }
                with patch.dict(sys.modules, stubs):
                    module = load_file('attention_dispatch', 'nanovllm/layers/attention.py')
                    attn = module.Attention(4, 64, .125, 2)
                    attn.k_cache = attn.v_cache = Tensor([1])
                    result = attn.forward(Tensor(range(7)), Tensor(range(10, 17)), Tensor(range(20, 27)))
                self.assertEqual(result.values, [100, 101, 202, 103, 104, 105, 206])
                store.assert_called_once()
                decode.assert_called_once()
                self.assertEqual(decode.call_args.args[5].values, ['d0', 'd1'])
                self.assertEqual(decode.call_args.args[6].values, [100, 25])
                flash.assert_called_once()
                self.assertEqual(flash.call_args.kwargs['cu_seqlens_q'].values, [0, 2, 5])
                if prefix:
                    gather.assert_called_once()
                    self.assertEqual(gather.call_args.args[4].values, ['p0', 'p1'])
                    self.assertEqual(gather.call_args.args[7], 8)
                else:
                    gather.assert_not_called()
                    self.assertEqual(flash.call_args.args[1].values, [10, 11, 13, 14, 15])


if __name__ == '__main__':
    unittest.main()
