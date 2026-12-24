"""Real CLI dry-run checks against the shipped YAML, without GPU packages."""
from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import yaml

from tts_pipeline.config import load_config
from tts_pipeline.data import prepare_jobs


PROJECT = Path(__file__).resolve().parents[1]


class CLITests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.workdir = self.root / "unrelated-working-directory"
        self.workdir.mkdir()
        self.config_path = self.root / "config.yaml"
        self.config = yaml.safe_load((PROJECT / "config.yaml").read_text(encoding="utf-8-sig"))
        self.config["input"]["path"] = "./data/input.jsonl"
        self.config["voices"]["root"] = "./voices"
        self.config["voices"]["manifest"] = None
        self.config["voices"]["cache_dir"] = "./cache/voices"
        self.config["engine"]["stage_config"] = str(PROJECT / "configs" / "deploy.yaml")
        self.config["output"]["dir"] = "./outputs/run-cli"
        self.config["text"] = {"max_chars_zh": 45, "max_chars_en": 100}
        self.rows = [
            {"id": "中文/一", "text": "这是一段较长的中文测试。数字一二三，标点也应保留！" * 20, "language": "Chinese"},
            {"id": "en:one", "text": "This long paragraph must retain every word. Are all of its sentences intact? " * 20, "language": "English"},
        ]
        input_path = self.root / "data" / "input.jsonl"
        input_path.parent.mkdir()
        input_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in self.rows), encoding="utf-8")
        for language in ("zh", "en"):
            path = self.root / "voices" / language / "reference.wav"
            path.parent.mkdir(parents=True)
            with wave.open(str(path), "wb") as handle:
                handle.setnchannels(1)
                handle.setsampwidth(2)
                handle.setframerate(24000)
                samples = [int(1000 * math.sin(2 * math.pi * 440 * i / 24000)) for i in range(2400)]
                handle.writeframes(struct.pack("<" + "h" * len(samples), *samples))
        (self.root / "voices" / "zh" / "reference.txt").write_text("参考录音的文字。", encoding="utf-8")
        self.write_config()
        self.import_probe = self.root / "import-probe"
        self.import_probe.mkdir()
        # A real interpreter startup hook makes a model import fail immediately,
        # and records the attempted import even if the CLI catches that failure.
        (self.import_probe / "sitecustomize.py").write_text(
            "import builtins, os\n"
            "_original_import = builtins.__import__\n"
            "def guarded_import(name, *args, **kwargs):\n"
            "    if name.split('.')[0] in {'torch', 'vllm', 'vllm_omni'}:\n"
            "        with open(os.environ['TTS_IMPORT_SENTINEL'], 'a') as h:\n"
            "            h.write(name + '\\n')\n"
            "        raise RuntimeError('Forbidden GPU dependency import: ' + name)\n"
            "    return _original_import(name, *args, **kwargs)\n"
            "builtins.__import__ = guarded_import\n",
            encoding="utf-8",
        )
        self.sentinel = self.root / "gpu-imports.txt"

    def tearDown(self):
        self.temp.cleanup()

    def write_config(self):
        self.config_path.write_text(yaml.safe_dump(self.config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    def run_cli(self, *args):
        environment = os.environ.copy()
        environment["PYTHONPATH"] = str(self.import_probe) + os.pathsep + environment.get("PYTHONPATH", "")
        environment["TTS_IMPORT_SENTINEL"] = str(self.sentinel)
        environment["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run([sys.executable, str(PROJECT / "run.py"), "--config", str(self.config_path), *args],
                              cwd=str(self.workdir), env=environment,
                              text=True, encoding="utf-8", capture_output=True, timeout=30)

    def assert_no_model_or_output_side_effects(self):
        self.assertFalse(self.sentinel.exists(), self.sentinel.read_text() if self.sentinel.exists() else "")
        self.assertFalse((self.root / "outputs").exists())
        self.assertFalse((self.root / "cache").exists())

    def test_shipped_config_dry_run_from_other_working_directory(self):
        process = self.run_cli("--dry-run")
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        result = json.loads(process.stdout)
        self.assertEqual(result["records"], 2)
        self.assertGreater(result["segments"], 2)
        self.assertEqual(result["voices"], 2)
        self.assertEqual(result["gpus"], list(range(8)))
        self.assertEqual(Path(result["output"]), self.root / "outputs" / "run-cli")
        self.assert_no_model_or_output_side_effects()

    def test_missing_input_has_actionable_error_and_no_output(self):
        (self.root / "data" / "input.jsonl").unlink()
        process = self.run_cli("--dry-run")
        self.assertEqual(process.returncode, 1, process.stdout + process.stderr)
        self.assertIn("Input path does not exist:", process.stderr)
        self.assertIn("input.jsonl", process.stderr)
        self.assertNotIn("Traceback", process.stderr)
        self.assert_no_model_or_output_side_effects()

    def test_loaded_config_preserves_long_text_and_local_paths(self):
        config = load_config(self.config_path)
        self.assertEqual(Path(config["input"]["path"]), self.root / "data" / "input.jsonl")
        self.assertEqual(Path(config["voices"]["root"]), self.root / "voices")
        self.assertEqual(config["model"]["path"], self.config["model"]["path"])
        plan = prepare_jobs(config)
        original = {row["id"]: row["text"].strip() for row in self.rows}
        by_job = {job["job_id"]: job for job in plan["jobs"]}
        for record in plan["records"]:
            chunks = [by_job[job_id]["text"] for job_id in record["job_ids"]]
            self.assertEqual("".join(chunks), original[record["source_id"]])
            self.assertEqual({by_job[job_id]["voice_id"] for job_id in record["job_ids"]}, {record["voice_id"]})
        self.assert_no_model_or_output_side_effects()

    def test_cli_performance_overrides_do_not_change_fingerprint(self):
        baseline = self.run_cli("--dry-run")
        modified = self.run_cli("--dry-run", "--gpus", "1,3", "--batch-size", "4")
        self.assertEqual(baseline.returncode, 0, baseline.stderr)
        self.assertEqual(modified.returncode, 0, modified.stderr)
        before, after = json.loads(baseline.stdout), json.loads(modified.stdout)
        self.assertEqual(after["gpus"], [1, 3])
        self.assertEqual(after["batch_size_per_gpu"], 4)
        self.assertEqual(before["fingerprint"], after["fingerprint"])
        self.assert_no_model_or_output_side_effects()

    def test_eight_gpu_override_without_merge_threads(self):
        self.config["runtime"]["gpus"] = [0, 1, 2, 3]
        del self.config["runtime"]["merge_threads"]
        self.write_config()
        process = self.run_cli("--dry-run", "--gpus", "0,1,2,3,4,5,6,7", "--batch-size", "16")
        self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(process.stdout)
        self.assertEqual(report["gpus"], list(range(8)))
        self.assertEqual(report["batch_size_per_gpu"], 16)
        self.assertEqual(load_config(self.config_path)["runtime"]["merge_threads"], 4)
        self.assert_no_model_or_output_side_effects()

    def test_explicit_merge_threads_is_preserved_and_validated(self):
        self.config["runtime"]["merge_threads"] = 8
        self.write_config()
        self.assertEqual(load_config(self.config_path)["runtime"]["merge_threads"], 8)
        self.config["runtime"]["merge_threads"] = 0
        self.write_config()
        with self.assertRaisesRegex(ValueError, "runtime.merge_threads must be a positive integer"):
            load_config(self.config_path)

    def test_duplicate_gpu_ids_fail_before_output(self):
        process = self.run_cli("--dry-run", "--gpus", "0,0")
        self.assertEqual(process.returncode, 1, process.stdout + process.stderr)
        self.assertIn("distinct GPU IDs", process.stderr)
        self.assert_no_model_or_output_side_effects()

    def test_translated_sentences_preview_named_outputs_without_gpu(self):
        source = "/remote/de/5kXrj4PuriE_237.51_266.46.wav"
        row = {"audio": source, "translation_lang": "zh", "sentences": [
            {"text": "German source.", "languages": ["de"], "text_translated": "这是一句中文译文。"},
            {"text": "More German.", "languages": ["de"], "text_translated": "这是第二句中文译文。"},
        ]}
        (self.root / "data/input.jsonl").write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        self.config["output"].update({"naming": "auto", "audio_subdir": ""})
        self.write_config()
        process = self.run_cli("--dry-run")
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        report = json.loads(process.stdout)
        self.assertEqual((report["records"], report["segments"]), (2, 2))
        self.assertEqual([Path(x["audio"]).name for x in report["output_examples"]], [
            "5kXrj4PuriE_237.51_266.46_text1.wav", "5kXrj4PuriE_237.51_266.46_text2.wav"])
        for index, item in enumerate(report["output_examples"], 1):
            self.assertEqual(item["source_audio"], source)
            self.assertEqual(item["sentence_index"], index)
            self.assertEqual(item["language"], "Chinese")
            self.assertTrue(item["voice_id"].startswith("zh/"))
            self.assertEqual(Path(item["audio"]).parent, self.root / "outputs/run-cli")
        self.assert_no_model_or_output_side_effects()


if __name__ == "__main__":
    unittest.main()
