"""Unit tests for in-place CUDA graph replay metadata fill in DSA multi-step backend."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.attention import dsa_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeStepBackend:
    """Minimal draft-step DSA backend recording replay dispatch paths."""

    draft_decode_len = 0
    dsa_index_kpool = 1
    experimental_kpool_metadata_fusion = False
    requires_eager_metadata = False

    def __init__(self, model_runner, speculative_step_id, **kwargs):
        self.speculative_step_id = speculative_step_id
        self.decode_cuda_graph_metadata = {}
        self.forward_metadata = None
        self.calls = []
        self.prefill_impl_calls = []

    def init_forward_metadata_out_graph(self, fb, in_capture=False):
        self.calls.append(("capture", fb.batch_size))
        metadata = SimpleNamespace(tag=f"meta_bs_{fb.batch_size}")
        self.decode_cuda_graph_metadata[fb.batch_size] = metadata
        self.forward_metadata = metadata

    def _apply_cuda_graph_metadata(
        self,
        bs,
        req_pool_indices,
        seq_lens,
        seq_lens_cpu,
        forward_mode,
        spec_info,
    ):
        self.calls.append(
            (
                "inplace",
                bs,
                req_pool_indices,
                seq_lens,
                seq_lens_cpu,
                forward_mode,
                spec_info,
            )
        )
        self.set_dsa_prefill_impl(forward_batch=None)
        self.forward_metadata = self.decode_cuda_graph_metadata[bs]

    def _precompute_replay_metadata(
        self,
        bs,
        req_pool_indices,
        seq_lens,
        seq_lens_cpu,
        forward_mode,
    ):
        self.calls.append(("precompute", bs, forward_mode))
        _ = self.decode_cuda_graph_metadata[bs]
        return SimpleNamespace(tag=f"precomputed_{bs}")

    def init_forward_metadata_replay_cuda_graph_from_precomputed(
        self, *, bs, precomputed, forward_mode
    ):
        self.calls.append(("from_precomputed", bs, precomputed.tag, forward_mode))
        self.forward_metadata = self.decode_cuda_graph_metadata[bs]

    def _copy_replay_metadata_from_sibling(
        self, *, src_backend, bs, precomputed, forward_mode
    ):
        self.calls.append(("copy_sibling", bs, precomputed.tag, forward_mode))
        self.forward_metadata = self.decode_cuda_graph_metadata[bs]

    def set_dsa_prefill_impl(self, forward_batch):
        self.prefill_impl_calls.append(forward_batch)


def _make_batch(bs=4):
    return SimpleNamespace(
        batch_size=bs,
        req_pool_indices="req_pool",
        seq_lens="seq_lens",
        seq_lens_cpu="seq_lens_cpu",
    )


def _make_multistep_backend(
    speculative_num_steps=2,
    *,
    draft_decode_len=0,
    dsa_index_kpool=1,
    experimental_kpool_metadata_fusion=False,
    requires_eager_metadata=False,
    step_eager_flags=None,
    captured_bs=(4,),
):
    class _ConfiguredStep(_FakeStepBackend):
        pass

    _ConfiguredStep.draft_decode_len = draft_decode_len
    _ConfiguredStep.dsa_index_kpool = dsa_index_kpool
    _ConfiguredStep.experimental_kpool_metadata_fusion = (
        experimental_kpool_metadata_fusion
    )
    _ConfiguredStep.requires_eager_metadata = requires_eager_metadata

    orig_init = _ConfiguredStep.__init__

    def _init_with_flags(self, model_runner, speculative_step_id, **kwargs):
        orig_init(self, model_runner, speculative_step_id, **kwargs)
        if step_eager_flags is not None:
            self.requires_eager_metadata = step_eager_flags[speculative_step_id]

    _ConfiguredStep.__init__ = _init_with_flags

    with patch.object(dsa_backend, "DeepseekSparseAttnBackend", _ConfiguredStep):
        backend = dsa_backend.DeepseekSparseAttnMultiStepBackend(
            SimpleNamespace(runner_ids=None),
            topk=1,
            speculative_num_steps=speculative_num_steps,
        )

    for bs in captured_bs:
        first_meta = SimpleNamespace(tag=f"meta_bs_{bs}")
        backend.attn_backends[0].decode_cuda_graph_metadata[bs] = first_meta
        if backend._shares_step_metadata:
            for sibling in backend.attn_backends[1:]:
                sibling.decode_cuda_graph_metadata[bs] = first_meta
        else:
            for i, sibling in enumerate(backend.attn_backends[1:], start=1):
                sibling.decode_cuda_graph_metadata[bs] = SimpleNamespace(
                    tag=f"meta_step{i}_bs_{bs}"
                )
    return backend


class TestDSAMultiStepInplaceReplayMeta(unittest.TestCase):
    def test_single_step_cuda_uses_inplace_replay_without_precompute(self):
        backend = _make_multistep_backend(speculative_num_steps=2, captured_bs=(4,))
        batch = _make_batch(bs=4)

        with (
            patch.object(dsa_backend, "is_cuda", return_value=True),
            patch.object(dsa_backend, "is_sail", return_value=False),
        ):
            backend._init_forward_metadata_replay(batch)

        step0 = backend.attn_backends[0]
        self.assertEqual(
            step0.calls,
            [
                (
                    "inplace",
                    4,
                    "req_pool",
                    "seq_lens",
                    "seq_lens_cpu",
                    ForwardMode.DECODE,
                    None,
                )
            ],
        )
        self.assertIs(step0.forward_metadata, step0.decode_cuda_graph_metadata[4])

    def test_shared_multistep_cuda_uses_inplace_and_shares_metadata(self):
        backend = _make_multistep_backend(speculative_num_steps=4, captured_bs=(4,))
        self.assertTrue(backend._shares_step_metadata)
        batch = _make_batch(bs=4)

        with (
            patch.object(dsa_backend, "is_cuda", return_value=True),
            patch.object(dsa_backend, "is_sail", return_value=False),
        ):
            backend._init_forward_metadata_replay(batch)

        steps = backend.attn_backends
        shared_meta = steps[0].decode_cuda_graph_metadata[4]
        self.assertEqual(
            steps[0].calls,
            [
                (
                    "inplace",
                    4,
                    "req_pool",
                    "seq_lens",
                    "seq_lens_cpu",
                    ForwardMode.DECODE,
                    None,
                )
            ],
        )
        for sibling in steps[1:]:
            self.assertEqual(sibling.calls, [])
            self.assertEqual(sibling.prefill_impl_calls, [None])
            self.assertIs(sibling.decode_cuda_graph_metadata[4], shared_meta)
            self.assertIs(sibling.forward_metadata, shared_meta)

    def test_non_cuda_falls_back_to_precompute(self):
        backend = _make_multistep_backend(speculative_num_steps=2, captured_bs=(4,))
        batch = _make_batch(bs=4)

        with (
            patch.object(dsa_backend, "is_cuda", return_value=False),
            patch.object(dsa_backend, "is_sail", return_value=False),
        ):
            backend._init_forward_metadata_replay(batch)

        self.assertEqual(
            backend.attn_backends[0].calls,
            [
                ("precompute", 4, ForwardMode.DECODE),
                ("from_precomputed", 4, "precomputed_4", ForwardMode.DECODE),
            ],
        )

    def test_sail_falls_back_to_precompute(self):
        backend = _make_multistep_backend(speculative_num_steps=2, captured_bs=(4,))
        batch = _make_batch(bs=4)

        with (
            patch.object(dsa_backend, "is_cuda", return_value=True),
            patch.object(dsa_backend, "is_sail", return_value=True),
        ):
            backend._init_forward_metadata_replay(batch)

        self.assertEqual(
            backend.attn_backends[0].calls,
            [
                ("precompute", 4, ForwardMode.DECODE),
                ("from_precomputed", 4, "precomputed_4", ForwardMode.DECODE),
            ],
        )

    def test_missing_captured_bs_falls_back_to_precompute(self):
        backend = _make_multistep_backend(speculative_num_steps=2, captured_bs=(2,))
        batch = _make_batch(bs=4)

        with (
            patch.object(dsa_backend, "is_cuda", return_value=True),
            patch.object(dsa_backend, "is_sail", return_value=False),
        ):
            with self.assertRaises(KeyError):
                backend._init_forward_metadata_replay(batch)

        self.assertEqual(
            backend.attn_backends[0].calls,
            [("precompute", 4, ForwardMode.DECODE)],
        )

    def test_kpool_gt1_falls_back_to_precompute(self):
        backend = _make_multistep_backend(
            speculative_num_steps=2, dsa_index_kpool=4, captured_bs=(4,)
        )
        batch = _make_batch(bs=4)

        with (
            patch.object(dsa_backend, "is_cuda", return_value=True),
            patch.object(dsa_backend, "is_sail", return_value=False),
        ):
            backend._init_forward_metadata_replay(batch)

        self.assertEqual(
            backend.attn_backends[0].calls,
            [
                ("precompute", 4, ForwardMode.DECODE),
                ("from_precomputed", 4, "precomputed_4", ForwardMode.DECODE),
            ],
        )

    def test_eager_metadata_falls_back_to_precompute(self):
        backend = _make_multistep_backend(
            speculative_num_steps=2, requires_eager_metadata=True, captured_bs=(4,)
        )
        batch = _make_batch(bs=4)

        with (
            patch.object(dsa_backend, "is_cuda", return_value=True),
            patch.object(dsa_backend, "is_sail", return_value=False),
        ):
            backend._init_forward_metadata_replay(batch)

        self.assertEqual(
            backend.attn_backends[0].calls,
            [
                ("precompute", 4, ForwardMode.DECODE),
                ("from_precomputed", 4, "precomputed_4", ForwardMode.DECODE),
            ],
        )

    def test_chain_draft_keeps_per_step_precompute(self):
        backend = _make_multistep_backend(
            speculative_num_steps=3, draft_decode_len=2, captured_bs=(4,)
        )
        self.assertFalse(backend._shares_step_metadata)
        batch = _make_batch(bs=4)

        with (
            patch.object(dsa_backend, "is_cuda", return_value=True),
            patch.object(dsa_backend, "is_sail", return_value=False),
        ):
            backend._init_forward_metadata_replay(batch)

        for step in backend.attn_backends:
            self.assertEqual(
                step.calls,
                [
                    ("precompute", 4, ForwardMode.DECODE),
                    ("from_precomputed", 4, "precomputed_4", ForwardMode.DECODE),
                ],
            )

    def test_unshared_multistep_due_to_eager_sibling_keeps_precompute(self):
        backend = _make_multistep_backend(
            speculative_num_steps=3,
            step_eager_flags=[False, True],
            captured_bs=(4,),
        )
        self.assertFalse(backend._shares_step_metadata)
        batch = _make_batch(bs=4)

        with (
            patch.object(dsa_backend, "is_cuda", return_value=True),
            patch.object(dsa_backend, "is_sail", return_value=False),
        ):
            backend._init_forward_metadata_replay(batch)

        self.assertEqual(
            backend.attn_backends[0].calls,
            [
                ("precompute", 4, ForwardMode.DECODE),
                ("from_precomputed", 4, "precomputed_4", ForwardMode.DECODE),
            ],
        )
        self.assertEqual(
            backend.attn_backends[1].calls,
            [("from_precomputed", 4, "precomputed_4", ForwardMode.DECODE)],
        )

    def test_kpool_metadata_fusion_keeps_precompute_and_sibling_copy(self):
        backend = _make_multistep_backend(
            speculative_num_steps=3,
            dsa_index_kpool=1,
            experimental_kpool_metadata_fusion=True,
            captured_bs=(4,),
        )
        self.assertFalse(backend._shares_step_metadata)
        batch = _make_batch(bs=4)

        with (
            patch.object(dsa_backend, "is_cuda", return_value=True),
            patch.object(dsa_backend, "is_sail", return_value=False),
        ):
            backend._init_forward_metadata_replay(batch)

        self.assertEqual(
            backend.attn_backends[0].calls,
            [
                ("precompute", 4, ForwardMode.DECODE),
                ("from_precomputed", 4, "precomputed_4", ForwardMode.DECODE),
            ],
        )
        self.assertEqual(
            backend.attn_backends[1].calls,
            [("copy_sibling", 4, "precomputed_4", ForwardMode.DECODE)],
        )


if __name__ == "__main__":
    unittest.main()
