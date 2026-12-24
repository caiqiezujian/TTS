"""CPU contract tests; no claims about GPU inference quality or throughput."""
import asyncio
import importlib.util
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tts_pipeline.backend import TTSBackend, _speaker_input, decode_audio_output, talker_truncated


class BackendContractTests(unittest.TestCase):
    def test_speaker_peak_overshoot_is_attenuated_without_changing_source(self):
        for sign in (1, -1):
            source = np.array([-1.0049, -0.25, 0, 0.8, 1.0451], dtype=np.float32) * sign
            original = source.copy()
            result, scaled = _speaker_input(source)
            self.assertTrue(scaled)
            self.assertEqual(result.dtype, np.float32)
            self.assertAlmostEqual(float(np.max(np.abs(result))), 0.99, places=6)
            np.testing.assert_allclose(result, original * (0.99 / 1.0451), rtol=1e-6)
            np.testing.assert_array_equal(source, original)

    def test_speaker_in_range_is_unchanged_and_invalid_input_is_rejected(self):
        for peak in (0.0, 0.01, 1.0):
            source = np.array([-peak, 0, peak], dtype=np.float32)
            result, scaled = _speaker_input(source)
            self.assertFalse(scaled)
            self.assertIs(result, source)
        for invalid in (np.inf, np.nan):
            with self.assertRaises(ValueError):
                _speaker_input(np.array([invalid], dtype=np.float32))

    def test_audio_shapes_and_finite_values(self):
        output = SimpleNamespace(multimodal_output={"model_outputs": [np.zeros((1, 1, 80))], "sr": [24000]})
        audio, sr = decode_audio_output(output)
        self.assertEqual(audio.shape, (80,))
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(sr, 24000)
        for bad in (np.zeros((2, 80)), np.array([np.nan, 0.0]), np.empty(0)):
            output.multimodal_output["model_outputs"] = bad
            with self.assertRaises(RuntimeError):
                decode_audio_output(output)

    def test_truncation_needs_explicit_talker_termination(self):
        output = SimpleNamespace(outputs=[SimpleNamespace(finish_reason="length", stop_reason=None, token_ids=[1])])
        self.assertTrue(talker_truncated(output, 2150))
        output.outputs[0] = SimpleNamespace(finish_reason="stop", stop_reason=2150, token_ids=[1])
        self.assertFalse(talker_truncated(output, 2150))
        output.outputs[0].stop_reason = 42
        with self.assertRaises(RuntimeError):
            talker_truncated(output, 2150)
        output.outputs[0].finish_reason = None
        self.assertIsNone(talker_truncated(output, 2150))

    def test_context_budget_reserves_exact_reference_codec_frames(self):
        backend = TTSBackend.__new__(TTSBackend)
        backend._voices = {"v": {"id": "v", "mode": "icl", "text": "Reference."}}
        backend._prompts = {"v": {"ref_code": np.zeros((100, 16)), "ref_spk_embedding": [0.0], "icl_mode": True,
                                  "ref_audio": [{"__ndarray__": True, "data": bytes(4096), "dtype": "float32",
                                                 "shape": [1024]}, 24000]}}
        backend.model_config = SimpleNamespace(talker_config=SimpleNamespace(codec_language_id={}, num_code_groups=16))
        backend.tokenizer = lambda *args, **kwargs: {"input_ids": [1]}
        backend._estimate = lambda *args, **kwargs: 120
        backend._max_model_len = 4096
        backend._code2wav_max_len = 32768
        backend._max_new_tokens = 2048
        prompt = backend._prompt({"voice_id": "v", "text": "Hello.", "language": "en"})
        self.assertEqual(len(prompt["prompt_token_ids"]), 120)
        info = prompt["additional_information"]
        self.assertEqual(info["language"], ["English"])
        self.assertEqual(info["max_new_tokens"], [1948])
        self.assertEqual(info["non_streaming_mode"], [False])
        self.assertNotIn("ref_code", info["voice_clone_prompt"][0])
        self.assertEqual(info["voice_clone_prompt"][0]["ref_spk_embedding"], [0.0])
        self.assertEqual(info["ref_audio"][0][1], 24000)

    def test_out_of_order_completion_preserves_job_mapping_and_concurrency(self):
        backend = TTSBackend.__new__(TTSBackend)
        backend._closed = False
        backend._loop = asyncio.new_event_loop()
        started = []

        async def generate_one(job, request_id):
            started.append(job["job_id"])
            await asyncio.sleep(0.01 if job["job_id"] == "first" else 0)
            self.assertEqual(len(started), 2)
            return {"job_id": job["job_id"], "request_id": request_id}

        backend._generate_one = generate_one
        try:
            result = backend.generate([{"job_id": "first"}, {"job_id": "second"}])
            self.assertEqual([item["job_id"] for item in result], ["first", "second"])
            self.assertNotEqual(result[0]["request_id"], result[1]["request_id"])
            with self.assertRaises(ValueError):
                backend.generate([{"job_id": "same"}, {"job_id": "same"}])
        finally:
            backend._loop.close()

    def test_each_request_keeps_own_seed_and_closes_generator(self):
        captured = []
        closed = []
        default = SimpleNamespace(seed=42, max_tokens=2048)

        class FakeOmni:
            default_sampling_params_list = [default, SimpleNamespace()]

            async def generate(self, **kwargs):
                rid = kwargs["request_id"]
                captured.append(kwargs)
                try:
                    await asyncio.sleep(0)
                    yield SimpleNamespace(request_id=rid, stage_id=0, outputs=[SimpleNamespace(
                        finish_reason="stop", stop_reason=2150, token_ids=[3, 2150])])
                    yield SimpleNamespace(request_id=rid, stage_id=1, multimodal_output={
                        "audio": [np.ones(10)], "sr": [24000]})
                finally:
                    closed.append(rid)

        backend = TTSBackend.__new__(TTSBackend)
        backend._omni = FakeOmni()
        backend._eos = 2150
        backend._generation = {"temperature": 0.9}
        backend._prompt = lambda job: {"additional_information": {"max_new_tokens": [1948]}}
        mock_modules = {"vllm": SimpleNamespace(), "vllm.sampling_params": SimpleNamespace(
            RequestOutputKind=SimpleNamespace(FINAL_ONLY="final"))}

        async def run():
            return await backend._generate_batch([{"job_id": "a", "seed": 11}, {"job_id": "b", "seed": 22}])

        with patch.dict(sys.modules, mock_modules):
            results = asyncio.run(run())
        self.assertEqual([call["sampling_params_list"][0].seed for call in captured], [11, 22])
        self.assertEqual([call["sampling_params_list"][0].max_tokens for call in captured], [1948, 1948])
        self.assertEqual(default.seed, 42)
        self.assertEqual(len(closed), 2)
        self.assertEqual([result["job_id"] for result in results], ["a", "b"])

    @unittest.skipUnless(importlib.util.find_spec("vllm_omni") is not None,
                         "Real IPC integration test runs in the pinned Linux environment")
    def test_real_upstream_reference_waveform_ipc_roundtrip(self):
        # Uses actual installed serializer/schema/Msgpack classes, no GPU model
        # loading. The nested payload contains only primitives, never Tensor.
        from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
        from vllm_omni.engine import AdditionalInformationPayload
        from vllm_omni.engine.serialization import serialize_additional_information, deserialize_additional_information
        from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration
        wave = np.linspace(-0.5, 0.5, 2400, dtype=np.float32)
        raw = {"voice_clone_prompt": [{"ref_spk_embedding": [0.1, 0.2], "icl_mode": True}],
               "ref_audio": [[{"__ndarray__": True, "data": wave.tobytes(), "dtype": "float32",
                                "shape": [2400]}, 24000]]}
        serialized = serialize_additional_information(raw)
        restored = MsgpackDecoder(AdditionalInformationPayload).decode(MsgpackEncoder().encode(serialized))
        info = deserialize_additional_information(restored)
        actual, sr = Qwen3TTSTalkerForConditionalGeneration._normalize_ref_audio(None, info["ref_audio"][0])
        np.testing.assert_array_equal(actual, wave)
        self.assertEqual(sr, 24000)
        self.assertEqual(info["voice_clone_prompt"][0]["ref_spk_embedding"], [0.1, 0.2])
        self.assertNotIn("ref_code", info["voice_clone_prompt"][0])


if __name__ == "__main__":
    unittest.main()
