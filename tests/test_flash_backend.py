import importlib.util
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import Mock, patch

spec = importlib.util.spec_from_file_location('flash_fp8', Path(__file__).resolve().parents[1] / 'nanovllm/layers/flash_fp8.py')
backend = importlib.util.module_from_spec(spec)
spec.loader.exec_module(backend)

class FlashBackendTests(unittest.TestCase):
    def test_extension_argument_order(self):
        q, out = Mock(), Mock()
        call = Mock(return_value=(out, None))
        with patch.dict(sys.modules, {'flash_attn_2_cuda': types.SimpleNamespace(fwd_kvcache_fp8=call)}):
            result = backend.flash_paged_decode(q, 'kc', 'vc', 'vs', 'ks', 'tables', 'lengths', .125, 2)
        args = call.call_args.args
        self.assertEqual(args[1:6], ('kc', 'vc', None, None, 'lengths'))
        self.assertEqual(args[10], 'tables')
        self.assertEqual(args[13:], (.125, False, -1, -1, 0., True, 2, 'ks', 'vs'))
        q.unsqueeze.assert_called_once_with(1)
        out.squeeze.assert_called_once_with(1)
        self.assertIs(result, out.squeeze.return_value)

    def test_unpatched_extension_fails_explicitly(self):
        with patch.dict(sys.modules, {'flash_attn_2_cuda': types.SimpleNamespace()}):
            with self.assertRaisesRegex(RuntimeError, 'lacks fwd_kvcache_fp8'):
                backend.flash_paged_decode(None, None, None, None, None, None, None, 1.)


class AsyncFlashBackendTests(unittest.TestCase):
    def test_async_entry_argument_order(self):
        q, out = Mock(), Mock()
        call = Mock(return_value=(out, None))
        with patch.dict(sys.modules, {'flash_attn_2_cuda': types.SimpleNamespace(fwd_kvcache_fp8_async=call)}):
            result = backend.flash_async_paged_decode(q, 'kc', 'vc', 'vs', 'ks', 'tables', 'lengths', .125, 2)
        args = call.call_args.args
        self.assertEqual(args[1:6], ('kc', 'vc', None, None, 'lengths'))
        self.assertEqual(args[10], 'tables')
        self.assertEqual(args[13:], (.125, False, -1, -1, 0., True, 2, 'ks', 'vs'))
        self.assertIs(result, out.squeeze.return_value)

    def test_async_does_not_fallback_to_scalar(self):
        old = Mock()
        with patch.dict(sys.modules, {'flash_attn_2_cuda': types.SimpleNamespace(fwd_kvcache_fp8=old)}):
            with self.assertRaisesRegex(RuntimeError, 'lacks fwd_kvcache_fp8_async'):
                backend.flash_async_paged_decode(None, None, None, None, None, None, None, 1.)
        old.assert_not_called()
