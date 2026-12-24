"""Pinned vLLM-Omni 0.18.0 Qwen3-TTS Base inference adapter.

Only import this module after setting CUDA_VISIBLE_DEVICES in a spawned worker.
Imports of torch/vLLM are deliberately delayed until construction. The public
generate method is synchronous; requests inside one call run concurrently on
one persistent AsyncOmni engine, giving its scheduler real batching and a
separate request ID / sampling seed for every utterance.

Upstream contracts checked against tag v0.18.0:
  examples/offline_inference/qwen3_tts/end2end.py
  vllm_omni/entrypoints/async_omni.py
  vllm_omni/model_executor/models/qwen3_tts/qwen3_tts_talker.py
  vllm_omni/model_executor/stage_configs/qwen3_tts_no_async_chunk.yaml
"""
from __future__ import annotations

import asyncio
import copy
from contextlib import asynccontextmanager
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import time
import uuid

import numpy as np


@asynccontextmanager
async def _closing_async_generator(generator):
    """Equivalent to contextlib.aclosing, also importable in CPU Python 3.9 tests."""
    try:
        yield generator
    finally:
        await generator.aclose()


def _array(value):
    """Convert CPU/GPU tensors and singleton wrappers without flattening channels."""
    while isinstance(value, (tuple, list)) and len(value) == 1:
        value = value[0]
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.asarray(value)


def _speaker_input(samples):
    """Limit peaks after resampling, without clipping or boosting quiet references."""
    peak = float(np.max(np.abs(samples)))
    if not np.isfinite(peak):
        raise ValueError("Non-finite speaker waveform after resampling")
    if peak <= 1.0:
        return samples, False
    return samples * np.float32(0.99 / peak), True


def decode_audio_output(output):
    """Read the audio / model_outputs contract used by Omni 0.18.0."""
    mm = output.multimodal_output or {}
    audio = mm.get("audio")
    if audio is None:
        audio = mm.get("model_outputs")
    if audio is None or mm.get("sr") is None:
        raise RuntimeError("Code2Wav output is missing audio or sample rate")
    audio = _array(audio).squeeze()
    rate_array = _array(mm["sr"]).reshape(-1)
    if rate_array.size != 1 or audio.ndim != 1 or audio.size == 0:
        raise RuntimeError("Code2Wav must return one nonempty mono waveform and one sample rate")
    sample_rate = int(rate_array[0])
    if sample_rate <= 0 or not np.isfinite(audio).all():
        raise RuntimeError("Invalid sample rate or non-finite generated audio")
    return np.ascontiguousarray(audio, dtype=np.float32), sample_rate


def talker_truncated(output, eos_token_id):
    """Require positive evidence of codec EOS; unknown completion is an error."""
    completions = getattr(output, "outputs", None)
    if not completions or len(completions) != 1:
        raise RuntimeError("Missing or ambiguous Talker completion metadata")
    completion = completions[0]
    reason = getattr(completion, "finish_reason", None)
    stop_reason = getattr(completion, "stop_reason", None)
    ids = getattr(completion, "token_ids", None)
    if reason == "length":
        return True
    if reason == "stop" and (stop_reason == eos_token_id or (ids and ids[-1] == eos_token_id)):
        return False
    if reason is None:
        return None  # An intermediate response, not a finished Talker request.
    raise RuntimeError(f"Unexpected Talker termination: finish_reason={reason!r}, stop_reason={stop_reason!r}")


class TTSBackend:
    def __init__(self, config: dict, voices: list[dict]):
        self.config = config
        self._omni = None
        self._loop = None
        self._temp_stage_path = None
        self._closed = False
        for package in ("vllm", "vllm-omni"):
            actual = importlib.metadata.version(package)
            if actual.split("+")[0] != "0.18.0":
                raise RuntimeError(f"This adapter requires {package}==0.18.0; installed {actual}")
        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        import torch
        import yaml
        from huggingface_hub import snapshot_download
        from transformers import AutoTokenizer
        from vllm_omni.model_executor.models.qwen3_tts.configuration_qwen3_tts import Qwen3TTSConfig
        from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import (
            Qwen3TTSTalkerForConditionalGeneration,
        )

        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Each TTS worker must see exactly one CUDA GPU")
        self._torch = torch
        model = config["model"]
        source = str(model["path"])
        self.model_path = str(Path(source).resolve()) if Path(source).is_dir() else snapshot_download(
            repo_id=source, revision=model.get("revision") or None,
        )
        self.model_config = Qwen3TTSConfig.from_pretrained(self.model_path)
        if getattr(self.model_config, "tts_model_type", None) != "base":
            raise ValueError("Reference voice generation requires a Qwen3-TTS Base checkpoint")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path, padding_side="left")
        self._estimate = Qwen3TTSTalkerForConditionalGeneration.estimate_prompt_len_from_additional_information
        self._eos = int(self.model_config.talker_config.codec_eos_token_id)
        self._voices = {v["id"]: v for v in voices}
        if len(self._voices) != len(voices):
            raise ValueError("Voice IDs must be unique")
        self._prompts = self._prepare_voices(voices)
        # Release the preprocessing models before vLLM reserves GPU memory.
        gc.collect()
        torch.cuda.empty_cache()

        engine = config.get("engine", {})
        with open(engine["stage_config"], encoding="utf-8") as stream:
            stages = yaml.safe_load(stream)
        if stages.get("async_chunk"):
            raise ValueError("This offline adapter requires async_chunk: false")
        stage_args = stages["stage_args"]
        if [stage["stage_id"] for stage in stage_args] != [0, 1]:
            raise ValueError("Expected exactly Talker stage 0 and Code2Wav stage 1")
        stage_args[0]["final_output"] = True
        stage_args[0]["final_output_type"] = "latent"
        stage_args[0]["engine_args"]["max_num_seqs"] = int(engine.get("batch_size", 16))
        stage_args[0]["engine_args"]["dtype"] = engine.get("dtype", "bfloat16")
        stage_args[0]["engine_args"]["enforce_eager"] = bool(engine.get("enforce_eager", False))
        self._max_model_len = int(stage_args[0]["engine_args"]["max_model_len"])
        self._code2wav_max_len = int(stage_args[1]["engine_args"]["max_model_len"])
        self._generation = config.get("generation", {})
        self._max_new_tokens = int(self._generation.get("max_new_tokens", 2048))
        if self._max_new_tokens <= 0:
            raise ValueError("generation.max_new_tokens must be positive")
        # Per-process YAML avoids mutating the user's reviewed deploy settings.
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", prefix="qwen-tts-", delete=False,
                                         encoding="utf-8") as stream:
            yaml.safe_dump(stages, stream, sort_keys=False)
            self._temp_stage_path = stream.name
        from vllm_omni import AsyncOmni
        self._loop = asyncio.new_event_loop()
        try:
            async def initialize():
                return AsyncOmni(
                    model=self.model_path, stage_configs_path=self._temp_stage_path,
                    async_chunk=False, output_modalities=["latent", "audio"],
                    init_timeout=int(engine.get("init_timeout", 600)),
                    stage_init_timeout=int(engine.get("init_timeout", 600)),
                    log_stats=False,
                )
            self._omni = self._loop.run_until_complete(initialize())
        except BaseException:
            self.close()
            raise

    def _prepare_voices(self, voices):
        """Cache speaker embeddings, reference waveform and exact codec lengths.

        Only speaker encoder weights are read from the main safetensors. Speech
        tokenizer is loaded only when an uncached ICL voice needs codec frames.
        This avoids loading another complete Talker just to prepare references.
        Omni 0.18.0 cannot round-trip nested codec tensors through its IPC, so
        reference codec frames are used locally for exact prompt sizing only.
        ICL generation sends the cached waveform and re-encodes its codec in the
        Talker worker; speaker embeddings are reused without re-extraction.
        """
        from filelock import FileLock
        import soundfile as sf
        from safetensors import safe_open
        from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import (
            Qwen3TTSSpeakerEncoder, mel_spectrogram,
        )
        from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_tokenizer import Qwen3TTSTokenizer
        import librosa

        torch = self._torch
        cache_dir = Path(self.config["voices"]["cache_dir"])
        cache_dir.mkdir(parents=True, exist_ok=True)
        model_root = Path(self.model_path)
        weights = sorted(model_root.glob("*.safetensors"))
        if not weights:
            raise ValueError("Model directory has no safetensors weights")
        identity = [(p.name, p.stat().st_size, p.stat().st_mtime_ns) for p in weights]
        identity += [("speech_tokenizer/" + p.name, p.stat().st_size, p.stat().st_mtime_ns)
                     for p in sorted((model_root / "speech_tokenizer").glob("*.safetensors"))]
        model_key = json.dumps([self.model_path, identity, self.model_config.to_dict()], sort_keys=True)
        speaker_encoder = None
        codec = None
        prompts = {}
        gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "?")
        interval = self.config.get("runtime", {}).get("progress_seconds", 10)
        last_report = time.monotonic()
        created = attenuated = 0
        print(f"[voice-cache] GPU={gpu} preparing={len(voices)}", flush=True)
        try:
            # Distribute first-time cache construction across workers. All workers
            # still load all selected embeddings for dynamic batch dispatch.
            offset = int(os.environ.get("TTS_VOICE_OFFSET", 0))
            for voice in voices[offset:] + voices[:offset]:
                mode = voice["mode"]
                if mode not in {"icl", "x_vector_only"}:
                    raise ValueError(f"Voice {voice['id']}: unsupported resolved mode {mode!r}")
                if mode == "icl" and not str(voice.get("text", "")).strip():
                    raise ValueError(f"Voice {voice['id']}: ICL requires reference transcript")
                digest = hashlib.sha256()
                digest.update(("qwen-tts-omni-0.18.0-cache-v2" + model_key + mode).encode())
                digest.update(str(voice.get("text", "")).encode())
                if "clip_frames" in voice:
                    digest.update(("clip:" + voice["audio_sha256"]).encode())
                else:
                    with open(voice["audio"], "rb") as stream:
                        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                            digest.update(chunk)
                cache_path = cache_dir / (digest.hexdigest() + ".npz")
                with FileLock(str(cache_path) + ".lock", timeout=1800):
                    if not cache_path.exists():
                        if speaker_encoder is None:
                            speaker_encoder = Qwen3TTSSpeakerEncoder(self.model_config.speaker_encoder_config)
                            state = {}
                            for weight in weights:
                                with safe_open(str(weight), framework="pt", device="cpu") as archive:
                                    for name in archive.keys():
                                        if name.startswith("speaker_encoder."):
                                            state[name[len("speaker_encoder."):]] = archive.get_tensor(name)
                            speaker_encoder.load_state_dict(state, strict=True)
                            speaker_encoder.to(device="cuda:0", dtype=torch.bfloat16).eval()
                            del state
                        wav, sr = sf.read(voice["audio"], dtype="float32", always_2d=True,
                                          start=voice.get("start_frame", 0), frames=voice.get("clip_frames", -1))
                        wav = wav.mean(axis=1)
                        if "clip_frames" in voice:
                            actual = hashlib.sha256(str(sr).encode())
                            actual.update(wav.tobytes())
                            if actual.hexdigest() != voice["audio_sha256"]:
                                raise ValueError(f"Reference changed after planning: {voice['id']}")
                        if wav.size < 1024 or not np.isfinite(wav).all():
                            raise ValueError(f"Voice {voice['id']}: invalid or too short reference waveform")
                        spk_wav = wav if sr == 24000 else librosa.resample(wav, orig_sr=sr, target_sr=24000)
                        # Resampling can overshoot even when source PCM is in range.
                        # Keep the original waveform intact for ICL and source verification.
                        spk_wav, scaled = _speaker_input(spk_wav)
                        attenuated += int(scaled)
                        with torch.inference_mode():
                            mels = mel_spectrogram(
                                torch.from_numpy(spk_wav).unsqueeze(0), n_fft=1024, num_mels=128,
                                sampling_rate=24000, hop_size=256, win_size=1024, fmin=0, fmax=12000,
                            ).transpose(1, 2)
                            embedding = speaker_encoder(mels.to("cuda:0", dtype=torch.bfloat16))[0]
                            embedding = embedding.float().cpu().numpy()
                            codes = np.empty((0, int(self.model_config.talker_config.num_code_groups)), dtype=np.int64)
                            if mode == "icl":
                                if codec is None:
                                    codec = Qwen3TTSTokenizer.from_pretrained(
                                        str(model_root / "speech_tokenizer"), torch_dtype=torch.bfloat16,
                                    )
                                    codec.model.to("cuda:0")
                                    codec.model.eval()
                                    codec.device = torch.device("cuda:0")
                                codes_tensor = codec.encode(wav, sr=int(sr), return_dict=True).audio_codes
                                if isinstance(codes_tensor, list):
                                    codes_tensor = codes_tensor[0]
                                if codes_tensor.ndim == 3:
                                    codes_tensor = codes_tensor[0]
                                codes = codes_tensor.detach().long().cpu().numpy()
                        temporary = cache_path.with_name(cache_path.name + f".{os.getpid()}.tmp")
                        try:
                            with open(temporary, "wb") as stream:
                                np.savez_compressed(stream, embedding=embedding, codes=codes,
                                                    waveform=wav if mode == "icl" else np.empty(0, dtype=np.float32),
                                                    sample_rate=np.asarray(sr, dtype=np.int64))
                            os.replace(temporary, cache_path)
                            created += 1
                        finally:
                            temporary.unlink(missing_ok=True)
                    with np.load(cache_path, allow_pickle=False) as archive:
                        embedding = np.asarray(archive["embedding"], dtype=np.float32)
                        codes = np.asarray(archive["codes"], dtype=np.int64)
                        wav = np.asarray(archive["waveform"], dtype=np.float32)
                        sr = int(archive["sample_rate"].item())
                    if embedding.ndim != 1 or not np.isfinite(embedding).all():
                        raise ValueError(f"Invalid voice cache: {cache_path}")
                    if mode == "icl" and (codes.ndim != 2 or codes.shape[0] == 0):
                        raise ValueError(f"Invalid reference codec cache: {cache_path}")
                    prompts[voice["id"]] = {
                        "ref_spk_embedding": embedding.tolist(),
                        "ref_code": codes.copy() if mode == "icl" else None,
                        "icl_mode": mode == "icl",
                    }
                    if mode == "icl":
                        # Pure primitives survive AdditionalInformationEntry.list_data
                        # IPC, and upstream _normalize_ref_audio reads this marker.
                        prompts[voice["id"]]["ref_audio"] = [
                            {"__ndarray__": True, "data": wav.tobytes(), "dtype": "float32", "shape": list(wav.shape)}, sr,
                        ]
                now = time.monotonic()
                done = len(prompts)
                if done == len(voices) or now - last_report >= interval:
                    print(f"[voice-cache] GPU={gpu} loaded={done}/{len(voices)} "
                          f"created={created} reused={done-created} attenuated={attenuated}", flush=True)
                    last_report = now
        finally:
            del speaker_encoder, codec
        return prompts

    def _prompt(self, job):
        voice = self._voices[job["voice_id"]]
        clone = self._prompts[job["voice_id"]]
        language = {"zh": "Chinese", "en": "English", "chinese": "Chinese", "english": "English"}.get(
            str(job["language"]).lower(), str(job["language"]),
        )
        if language not in {"Chinese", "English"}:
            raise ValueError(f"Unsupported language {job['language']!r}")
        if not str(job["text"]).strip():
            raise ValueError("Cannot synthesize empty text")
        info = {
            "task_type": ["Base"], "text": [job["text"]], "language": [language],
            "ref_text": [voice.get("text", "")],
            "voice_clone_prompt": [{"ref_spk_embedding": clone["ref_spk_embedding"],
                                    "icl_mode": clone["icl_mode"]}],
            "x_vector_only_mode": [voice["mode"] == "x_vector_only"],
            "max_new_tokens": [self._max_new_tokens],
            # Preserve Qwen Base's trained dual-track text conditioning. This is
            # independent of pipeline async_chunk=False (whole-waveform output).
            "non_streaming_mode": [False],
        }
        ref_frames = int(clone["ref_code"].shape[0]) if clone["ref_code"] is not None else 0
        if voice["mode"] == "icl":
            info["ref_audio"] = [clone["ref_audio"]]
        cfg = self.model_config.talker_config
        length = self._estimate(
            info, task_type="Base", tokenize_prompt=lambda text: self.tokenizer(text, padding=False)["input_ids"],
            codec_language_id=cfg.codec_language_id, spk_is_dialect=getattr(cfg, "spk_is_dialect", None),
            estimate_ref_code_len=lambda unused: ref_frames,
        )
        # max_new_tokens is an upper bound. Reference codec frames also occupy
        # Code2Wav's context; reserve their exact length without requesting a
        # larger context than the pinned upstream model config supports.
        budget = min(self._max_new_tokens, self._max_model_len - length,
                     self._code2wav_max_len // int(cfg.num_code_groups) - ref_frames)
        if budget < 1:
            raise ValueError("Reference prompt exhausts the model context; shorten the reference clip")
        info["max_new_tokens"] = [budget]
        return {"prompt_token_ids": [0] * length, "additional_information": info}

    async def _generate_one(self, job, request_id):
        from vllm.sampling_params import RequestOutputKind
        params = copy.deepcopy(self._omni.default_sampling_params_list)
        talker = params[0]
        for key in ("temperature", "top_p", "top_k", "repetition_penalty"):
            if key in self._generation:
                setattr(talker, key, self._generation[key])
        talker.seed = int(job["seed"])
        prompt = self._prompt(job)
        talker.max_tokens = prompt["additional_information"]["max_new_tokens"][0]
        talker.stop_token_ids = [self._eos]
        talker.detokenize = False
        for param in params:
            param.output_kind = RequestOutputKind.FINAL_ONLY
        audio_result = None
        truncated = None
        stream = self._omni.generate(
            prompt=prompt, request_id=request_id, sampling_params_list=params,
            output_modalities=["latent", "audio"],
        )
        # AsyncOmni aborts on GeneratorExit/CancelledError. Explicitly closing
        # the generator also covers client-side validation failures in the body.
        async with _closing_async_generator(stream):
            async for output in stream:
                if output.request_id != request_id:
                    raise RuntimeError("Engine returned another job's request ID")
                if output.stage_id == 0:
                    state = talker_truncated(output, self._eos)
                    if state is not None:
                        truncated = state
                elif output.stage_id == 1:
                    if audio_result is not None:
                        raise RuntimeError("Duplicate final audio in non-streaming mode")
                    audio_result = decode_audio_output(output)
        if truncated is None:
            raise RuntimeError("Engine did not expose Talker termination; cannot certify complete audio")
        if audio_result is None:
            raise RuntimeError("Engine returned no audio")
        audio, rate = audio_result
        return {"job_id": job["job_id"], "audio": audio, "sample_rate": rate, "truncated": truncated}

    async def _generate_batch(self, jobs):
        prefix = uuid.uuid4().hex
        tasks = [asyncio.create_task(self._generate_one(job, f"{prefix}-{i}")) for i, job in enumerate(jobs)]
        try:
            return await asyncio.gather(*tasks)
        except BaseException:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise

    def generate(self, jobs: list[dict]) -> list[dict]:
        if self._closed:
            raise RuntimeError("TTS backend has been closed")
        if len({job["job_id"] for job in jobs}) != len(jobs):
            raise ValueError("Batch contains duplicate job IDs")
        if not jobs:
            return []
        return self._loop.run_until_complete(self._generate_batch(jobs))

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._omni is not None:
                self._omni.close()
            if self._loop is not None and not self._loop.is_closed():
                pending = asyncio.all_tasks(self._loop)
                for task in pending:
                    task.cancel()
                if pending:
                    self._loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
                self._loop.close()
        finally:
            if self._temp_stage_path:
                Path(self._temp_stage_path).unlink(missing_ok=True)
