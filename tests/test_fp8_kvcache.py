"""Run on a CUDA machine: python -m unittest discover -s tests -v."""
import importlib.util
import os
from pathlib import Path
import unittest

try:
    import torch
    import triton
    AVAILABLE = torch.cuda.is_available()
except ImportError:
    AVAILABLE = False

if AVAILABLE:
    spec = importlib.util.spec_from_file_location(
        'fp8_kvcache', Path(__file__).resolve().parents[1] / 'nanovllm/layers/fp8_kvcache.py')
    kernels = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernels)
    if os.environ.get('NANOVLLM_TEST_FLASH_FP8') == '1':
        flash_spec = importlib.util.spec_from_file_location(
            'flash_fp8', Path(__file__).resolve().parents[1] / 'nanovllm/layers/flash_fp8.py')
        flash_backend = importlib.util.module_from_spec(flash_spec)
        flash_spec.loader.exec_module(flash_backend)
        kernels.paged_decode = flash_backend.flash_paged_decode


@unittest.skipUnless(AVAILABLE, 'requires PyTorch, Triton and CUDA')
class FP8CacheTests(unittest.TestCase):
    def make_cache(self, group=2, d=64):
        torch.manual_seed(42)
        device = 'cuda'
        h, page = 2, 256
        lengths = torch.tensor([1, 33, 257, 0], device=device, dtype=torch.int32)
        tables = torch.tensor([[3, -1], [0, -1], [2, 1], [-1, -1]], device=device, dtype=torch.int32)
        slots = torch.cat([tables[i, t // page] * page + t % page
                           for i, n in enumerate([1, 33, 257])
                           for t in [torch.arange(n, device=device)]])
        # Include a padded token: -1 must leave the cache untouched.
        slots = torch.cat([slots, slots.new_tensor([-1])]).int()
        k = torch.randn(slots.numel(), h, d, device=device, dtype=torch.bfloat16)
        v = torch.randn_like(k) * 3
        kc = torch.zeros(4, page, h, d, device=device).to(torch.float8_e4m3fn)
        vc = torch.zeros_like(kc)
        vs = torch.zeros(4, page, h, device=device)
        ks = torch.linspace(.01, .05, d, device=device)
        kernels.store_kvcache(k, v, kc, vc, vs, ks, slots)
        q = torch.randn(4, h * group, d, device=device, dtype=torch.bfloat16)
        return q, k, v, kc, vc, vs, ks, tables, lengths, slots

    def reference(self, q, kc, vc, vs, ks, tables, lengths):
        out = torch.zeros_like(q)
        h, d = kc.shape[2:]
        group = q.shape[1] // h
        for b, n in enumerate(lengths.tolist()):
            if not n:
                continue
            t = torch.arange(n, device=q.device)
            slot = tables[b, t // kc.shape[1]] * kc.shape[1] + t % kc.shape[1]
            k = kc.float().view(-1, h, d)[slot] * ks
            v = vc.float().view(-1, h, d)[slot] * vs.view(-1, h)[slot, :, None]
            k = k.repeat_interleave(group, dim=1)
            v = v.repeat_interleave(group, dim=1)
            scores = torch.einsum('hd,thd->ht', q[b].float(), k) * d ** -.5
            out[b] = torch.einsum('ht,thd->hd', scores.softmax(-1), v).to(q.dtype)
        return out

    def test_decode_and_gather(self):
        for group in [1, 2, 3, 4]:
            for d in [64, 128]:
                with self.subTest(group=group, d=d):
                    q, k, v, kc, vc, vs, ks, tables, lengths, slots = self.make_cache(group, d)
                    actual = kernels.paged_decode(q, kc, vc, vs, ks, tables, lengths, d ** -.5)
                    expected = self.reference(q, kc, vc, vs, ks, tables, lengths)
                    torch.testing.assert_close(actual, expected, atol=.02, rtol=.02)
                    cu = torch.tensor([0, 1, 34, 291, 291], device='cuda', dtype=torch.int32)
                    gk, gv = kernels.gather_kvcache(kc, vc, vs, ks, tables, cu, 257, 291, q.dtype)
                    physical = slots[:-1].long()
                    torch.testing.assert_close(gk, (kc.float().view(-1, 2, d)[physical] * ks).to(q.dtype))
                    torch.testing.assert_close(gv, (vc.float().view(-1, 2, d)[physical] * vs.view(-1, 2)[physical, :, None]).to(q.dtype))
                    # Independent check against the original tensors catches bad scale writes.
                    torch.testing.assert_close(gk.float(), k[:-1].float(), atol=.15, rtol=.08)
                    torch.testing.assert_close(gv.float(), v[:-1].float(), atol=.3, rtol=.08)
                    self.assertEqual(kc.float()[3, 255].abs().sum().item(), 0)

    @unittest.skipUnless(os.environ.get('NANOVLLM_TEST_FLASH_FP8') == '1', 'select CUDA backend to test explicit splits')
    def test_flash_explicit_splits(self):
        q, _, _, kc, vc, vs, ks, tables, lengths, _ = self.make_cache(group=4)
        expected = self.reference(q, kc, vc, vs, ks, tables, lengths)
        for splits in [1, 2, 0]:
            with self.subTest(splits=splits):
                actual = flash_backend.flash_paged_decode(
                    q, kc, vc, vs, ks, tables, lengths, q.shape[-1] ** -.5, splits)
                torch.testing.assert_close(actual, expected, atol=.02, rtol=.02)

    def test_graph_dynamic_context(self):
        q, _, _, kc, vc, vs, ks, tables, lengths, _ = self.make_cache()
        def run():
            return kernels.paged_decode(q, kc, vc, vs, ks, tables, lengths, q.shape[-1] ** -.5)
        run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = run()
        # Same captured graph must read new lengths AND new physical pages.
        for lens, rows in [([0, 1, 33, 0], [[-1, -1], [3, -1], [0, -1], [-1, -1]]),
                           ([257, 33, 1, 0], [[2, 1], [0, -1], [3, -1], [-1, -1]])]:
            lengths.copy_(torch.tensor(lens, device='cuda', dtype=torch.int32))
            tables.copy_(torch.tensor(rows, device='cuda', dtype=torch.int32))
            graph.replay()
            torch.testing.assert_close(actual, self.reference(q, kc, vc, vs, ks, tables, lengths), atol=.02, rtol=.02)


if __name__ == '__main__':
    unittest.main()
