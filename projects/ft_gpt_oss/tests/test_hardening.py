"""CPU unit tests for ft-gpt-oss hardening: bwrap/subprocess isolation, --eval-data, and container handoff."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from projects.ft_gpt_oss import run_unified_eval, verifier  # noqa: E402

DATA_DIR = ROOT / "projects" / "ft_gpt_oss" / "data"
PIPELINE_SH = ROOT / "projects" / "ft_gpt_oss" / "run_iterative_pipeline.sh"
SUBMISSION_YAML = ROOT / "competition" / "submission.yaml"


def _parse_manifest_sections(path: Path) -> dict[str, dict[str, str]]:
    """Minimal stdlib YAML reader for flat string/int fields inside top-level sections."""
    sections: dict[str, dict[str, str]] = {}
    current_section: str | None = None
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip() or raw_line.lstrip().startswith("#"):
            continue
        if not raw_line.startswith(" "):
            key, sep, _ = raw_line.partition(":")
            if sep:
                current_section = key.strip()
                sections.setdefault(current_section, {})
            continue
        if current_section is None or raw_line.startswith("    "):
            continue
        stripped = raw_line.strip()
        if stripped.startswith("-"):
            continue
        key, sep, val = stripped.partition(":")
        if not sep:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        sections[current_section][key.strip()] = val
    return sections


class TestVerifierIsolation(unittest.TestCase):
    def setUp(self) -> None:
        verifier.reset_isolation_cache()

    def tearDown(self) -> None:
        verifier.reset_isolation_cache()

    def test_subprocess_strips_secrets_and_sets_safe_python_env(self) -> None:
        secret_val = "sk-test-super-secret-value-987654"
        task = {
            "id": "unit_py_secret_check",
            "domain": "py_algo",
            "verifier_data": {
                "test_script": (
                    "env_info = inspect_env()\n"
                    "assert env_info['secret'] is None, f'Leaked secret: {env_info}'\n"
                    "assert env_info['nousersite'] == '1'\n"
                    "assert env_info['nobc'] == '1'\n"
                )
            },
        }
        cand_clean = (
            "```python\n"
            "import os\n"
            "def inspect_env():\n"
            "    return {\n"
            "        'secret': os.environ.get('SECRET_TEST_KEY'),\n"
            "        'nousersite': os.environ.get('PYTHONNOUSERSITE'),\n"
            "        'nobc': os.environ.get('PYTHONDONTWRITEBYTECODE'),\n"
            "    }\n"
            "```"
        )
        cand_expecting_secret = (
            "```python\n"
            "import os\n"
            "def inspect_env():\n"
            f"    assert os.environ.get('SECRET_TEST_KEY') == {secret_val!r}\n"
            "    return {'secret': None, 'nousersite': '1', 'nobc': '1'}\n"
            "```"
        )
        with mock.patch.dict(
            os.environ,
            {"SECRET_TEST_KEY": secret_val, "FT_GPT_OSS_ISOLATION": "subprocess"},
            clear=False,
        ):
            res_ok = verifier.verify_completion(task, cand_clean)
            self.assertTrue(res_ok.passed, f"Expected pass with stripped env, got: {res_ok}")
            self.assertEqual(res_ok.reason, "ok")

            res_leak = verifier.verify_completion(task, cand_expecting_secret)
            self.assertFalse(res_leak.passed, "Candidate must NOT be able to observe host SECRET_TEST_KEY")

    def test_build_bwrap_command_flags_mounts_and_clean_env(self) -> None:
        workdir = Path("/tmp/ft_gpt_oss_unit_work")
        cmd = verifier.build_bwrap_command(
            workdir,
            ["/srv/venv/bin/python", "-I", "/work/_sandbox_runner.py", "/work/test_sol.py"],
            bwrap_bin="/usr/bin/bwrap",
            python_executable="/srv/venv/bin/python",
            python_prefix="/srv/venv",
            python_base_prefix="/usr/local",
        )
        self.assertEqual(cmd[0], "/usr/bin/bwrap")
        for required_flag in (
            "--unshare-net",
            "--unshare-pid",
            "--unshare-ipc",
            "--unshare-uts",
            "--die-with-parent",
            "--new-session",
            "--clearenv",
        ):
            self.assertIn(required_flag, cmd)

        # Verify required RO system mounts and custom venv bind, without duplicating /usr/local.
        ro_pairs: list[tuple[str, str]] = []
        rw_pairs: list[tuple[str, str]] = []
        env_pairs: dict[str, str] = {}
        i = 0
        while i < len(cmd):
            tok = cmd[i]
            if tok in ("--ro-bind", "--ro-bind-try"):
                ro_pairs.append((cmd[i + 1], cmd[i + 2]))
                i += 3
            elif tok == "--bind":
                rw_pairs.append((cmd[i + 1], cmd[i + 2]))
                i += 3
            elif tok == "--setenv":
                env_pairs[cmd[i + 1]] = cmd[i + 2]
                i += 3
            else:
                i += 1

        for sys_dir in ("/usr", "/bin", "/lib", "/lib64", "/opt", "/etc/alternatives"):
            self.assertIn((sys_dir, sys_dir), ro_pairs)
        self.assertIn(("/srv/venv", "/srv/venv"), ro_pairs)
        self.assertNotIn(("/usr/local", "/usr/local"), ro_pairs)

        # ONLY the temp workdir is RW-mounted at /work.
        self.assertEqual(rw_pairs, [(str(workdir), "/work")])
        self.assertIn("--proc", cmd)
        self.assertIn("--dev", cmd)
        self.assertIn("--tmpfs", cmd)
        self.assertEqual(env_pairs["PYTHONNOUSERSITE"], "1")
        self.assertEqual(env_pairs["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertIn("PATH", env_pairs)
        self.assertNotIn("SECRET_TEST_KEY", env_pairs)

    def test_isolation_mode_resolution_auto_strict_and_invalid(self) -> None:
        with mock.patch("projects.ft_gpt_oss.verifier.shutil.which", return_value=None):
            with mock.patch.dict(os.environ, {"FT_GPT_OSS_ISOLATION": "auto"}, clear=False):
                self.assertEqual(verifier.resolve_isolation_backend(), "subprocess")
            with mock.patch.dict(os.environ, {"FT_GPT_OSS_ISOLATION": "subprocess"}, clear=False):
                self.assertEqual(verifier.resolve_isolation_backend(), "subprocess")
            with mock.patch.dict(os.environ, {"FT_GPT_OSS_ISOLATION": "bwrap"}, clear=False):
                with self.assertRaises(RuntimeError):
                    verifier.resolve_isolation_backend()
                task = {
                    "id": "unit_fail_closed",
                    "domain": "py_algo",
                    "verifier_data": {"test_script": "assert f() == 1"},
                }
                with self.assertRaises(RuntimeError):
                    verifier.verify_completion(task, "```python\ndef f(): return 1\n```")
            with mock.patch.dict(os.environ, {"FT_GPT_OSS_ISOLATION": "invalid_mode"}, clear=False):
                with self.assertRaises(ValueError):
                    verifier.resolve_isolation_backend()

    def test_bwrap_cached_probe_and_dispatch(self) -> None:
        calls: list[tuple[list[str], dict[str, str]]] = []

        def fake_run(cmd, **kwargs):
            calls.append((list(cmd), dict(kwargs.get("env") or {})))
            if "-c" in cmd:
                return subprocess.CompletedProcess(cmd, 0, stdout="FT_GPT_OSS_BWRAP_OK\n", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="__PASS__\n", stderr="")

        with (
            mock.patch("projects.ft_gpt_oss.verifier.shutil.which", return_value="/usr/bin/bwrap"),
            mock.patch("projects.ft_gpt_oss.verifier.subprocess.run", side_effect=fake_run),
            mock.patch.dict(
                os.environ,
                {"SECRET_TEST_KEY": "must-not-appear", "FT_GPT_OSS_ISOLATION": "bwrap"},
                clear=False,
            ),
        ):
            self.assertTrue(verifier.probe_bwrap_available())
            # Second probe must hit cache (no extra subprocess.run call).
            self.assertTrue(verifier.probe_bwrap_available())
            self.assertEqual(len(calls), 1)
            self.assertEqual(verifier.resolve_isolation_backend(), "bwrap")

            task = {
                "id": "unit_bwrap_dispatch",
                "domain": "py_algo",
                "verifier_data": {"test_script": "assert add(2, 3) == 5"},
            }
            res = verifier.verify_completion(task, "```python\ndef add(a, b): return a + b\n```")
            self.assertTrue(res.passed)
            self.assertEqual(len(calls), 2)
            exec_cmd, exec_env = calls[1]
            self.assertEqual(exec_cmd[0], "/usr/bin/bwrap")
            self.assertIn("--unshare-net", exec_cmd)
            self.assertIn("/work/_sandbox_runner.py", exec_cmd)
            self.assertIn("/work/test_sol.py", exec_cmd)
            self.assertNotIn("SECRET_TEST_KEY", exec_env)

    def test_future_annotations_and_disallowed_api_and_timeout(self) -> None:
        task = {
            "id": "unit_future",
            "domain": "py_algo",
            "verifier_data": {"test_script": "assert inc(41) == 42"},
        }
        cand_future = (
            "```python\n"
            "from __future__ import annotations\n"
            "def inc(x: int) -> int:\n"
            "    return x + 1\n"
            "```"
        )
        with mock.patch.dict(os.environ, {"FT_GPT_OSS_ISOLATION": "subprocess"}, clear=False):
            self.assertTrue(verifier.verify_completion(task, cand_future).passed)

            res_bad = verifier.verify_completion(task, "```python\nimport subprocess\ndef inc(x): return x + 1\n```")
            self.assertFalse(res_bad.passed)
            self.assertEqual(res_bad.reason, "disallowed_python_api")

            with mock.patch.object(verifier, "PY_ALGO_TIMEOUT_SECONDS", 0.3):
                res_to = verifier.verify_completion(
                    task,
                    "```python\nimport time\ndef inc(x):\n    time.sleep(5)\n    return x + 1\n```",
                )
            self.assertFalse(res_to.passed)
            self.assertEqual(res_to.reason, "python_timeout")


class TestUnifiedEvalCustomData(unittest.TestCase):
    def _sample_tasks_from_bundled(self) -> list[dict]:
        """Pull one real task per domain from bundled splits."""
        sampled: list[dict] = []
        seen_domains: set[str] = set()
        for fname in ("dev.jsonl", "ood_retention.jsonl"):
            for line in (DATA_DIR / fname).read_text().splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj["domain"] not in seen_domains:
                    seen_domains.add(obj["domain"])
                    sampled.append(obj)
        assert len(sampled) == 5
        return sampled

    def test_default_cli_is_backwards_compatible(self) -> None:
        ap = run_unified_eval.build_arg_parser()
        args = ap.parse_args(["--model", "demo/model", "--tag", "demo", "--out-dir", "/tmp/out"])
        self.assertIsNone(args.eval_data)
        self.assertIsNone(args.splits)
        sources = run_unified_eval.resolve_eval_sources(args.splits, args.eval_data)
        self.assertEqual([name for name, _ in sources], ["dev", "fresh_unseen", "ood_retention"])

    def test_eval_data_replaces_splits_and_supports_repeatable_and_comma(self) -> None:
        tasks = self._sample_tasks_from_bundled()
        with tempfile.TemporaryDirectory(prefix="ft_gpt_oss_evaldata_") as td:
            root = Path(td)
            p1 = root / "judge_fresh.jsonl"
            p2 = root / "extra_suite.jsonl"
            sub = root / "nested"
            sub.mkdir()
            p3 = sub / "judge_fresh.jsonl"  # intentional stem collision test

            p1.write_text("\n".join(json.dumps(t) for t in tasks) + "\n")
            p2.write_text(json.dumps(tasks[0]) + "\n")
            p3.write_text(json.dumps(tasks[1]) + "\n")

            ap = run_unified_eval.build_arg_parser()
            # Single --eval-data replaces bundled splits
            args1 = ap.parse_args(
                ["--model", "m", "--tag", "t", "--out-dir", str(root / "o"), "--eval-data", str(p1)]
            )
            src1 = run_unified_eval.resolve_eval_sources(args1.splits, args1.eval_data)
            self.assertEqual(src1, [("judge_fresh", p1)])
            names1, loaded1 = run_unified_eval.load_eval_tasks(src1)
            self.assertEqual(names1, ["judge_fresh"])
            self.assertEqual(len(loaded1), 5)

            # Repeatable + comma-separated + stem collision disambiguation
            args2 = ap.parse_args(
                [
                    "--model",
                    "m",
                    "--tag",
                    "t",
                    "--out-dir",
                    str(root / "o"),
                    "--eval-data",
                    f"{p1},{p2}",
                    "--eval-data",
                    str(p3),
                ]
            )
            src2 = run_unified_eval.resolve_eval_sources(args2.splits, args2.eval_data)
            self.assertEqual([n for n, _ in src2], ["judge_fresh", "extra_suite", "judge_fresh_2"])

            # Alongside explicit --splits
            args3 = ap.parse_args(
                [
                    "--model",
                    "m",
                    "--tag",
                    "t",
                    "--out-dir",
                    str(root / "o"),
                    "--splits",
                    "dev",
                    "--eval-data",
                    str(p1),
                ]
            )
            src3 = run_unified_eval.resolve_eval_sources(args3.splits, args3.eval_data)
            self.assertEqual([n for n, _ in src3], ["dev", "judge_fresh"])

            # Missing file & invalid schema checks
            with self.assertRaises(FileNotFoundError):
                run_unified_eval.resolve_eval_sources(None, [str(root / "missing.jsonl")])
            bad = root / "bad.jsonl"
            bad.write_text(json.dumps({"id": "x", "domain": "sql_analytics"}) + "\n")
            with self.assertRaises(ValueError):
                run_unified_eval.load_eval_tasks([("bad", bad)])

    def test_end_to_end_main_writes_records_and_summary_for_custom_eval_data(self) -> None:
        tasks = self._sample_tasks_from_bundled()
        with tempfile.TemporaryDirectory(prefix="ft_gpt_oss_e2e_eval_") as td:
            root = Path(td)
            custom_path = root / "judge_fresh.jsonl"
            custom_path.write_text("\n".join(json.dumps(t) for t in tasks) + "\n")
            out_dir = root / "eval_out"
            tmpl_path = root / "dummy.jinja"
            tmpl_path.write_text("dummy")

            class FakeTokenizer:
                @classmethod
                def from_pretrained(cls, *args, **kwargs):
                    return cls()

                def apply_chat_template(self, msgs, **kwargs):
                    return msgs[-1]["content"]

                def encode(self, text, add_special_tokens=False):
                    return text.split()

            class FakeOutput:
                def __init__(self, text: str) -> None:
                    self.text = text
                    self.token_ids = list(range(max(1, len(text.split()))))
                    self.finish_reason = "stop"

            class FakeReqOut:
                def __init__(self, text: str) -> None:
                    self.outputs = [FakeOutput(text)]

            class FakeLLM:
                def __init__(self, *args, **kwargs) -> None:
                    pass

                def generate(self, prompts, sp):
                    outs = []
                    for t in tasks:
                        harmony = (
                            "<|channel|>analysis<|message|>Concise check.<|end|>"
                            f"<|start|>assistant<|channel|>final<|message|>{t['reference_answer']}<|return|>"
                        )
                        outs.append(FakeReqOut(harmony))
                    return outs

            class FakeSamplingParams:
                def __init__(self, **kwargs) -> None:
                    self.kwargs = kwargs

            fake_tf = types.ModuleType("transformers")
            fake_tf.AutoTokenizer = FakeTokenizer  # type: ignore[attr-defined]
            fake_vllm = types.ModuleType("vllm")
            fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]
            fake_vllm.SamplingParams = FakeSamplingParams  # type: ignore[attr-defined]

            argv = [
                "run_unified_eval.py",
                "--model",
                "fake/model",
                "--tag",
                "judge_check",
                "--eval-data",
                str(custom_path),
                "--efforts",
                "medium",
                "--seeds",
                "42",
                "--template",
                str(tmpl_path),
                "--out-dir",
                str(out_dir),
            ]
            with (
                mock.patch.dict(sys.modules, {"transformers": fake_tf, "vllm": fake_vllm}),
                mock.patch.object(sys, "argv", argv),
                mock.patch.dict(os.environ, {"FT_GPT_OSS_ISOLATION": "subprocess"}, clear=False),
            ):
                run_unified_eval.main()

            rec_file = out_dir / "judge_check__medium.jsonl"
            sum_file = out_dir / "judge_check__summary.json"
            self.assertTrue(rec_file.is_file())
            self.assertTrue(sum_file.is_file())

            recs = [json.loads(line) for line in rec_file.read_text().splitlines() if line.strip()]
            self.assertEqual(len(recs), 5)
            self.assertTrue(all(r["split"] == "judge_fresh" and r["passed"] for r in recs))

            summary = json.loads(sum_file.read_text())
            self.assertEqual(summary["splits"], ["judge_fresh"])
            self.assertIn("judge_fresh", summary["runs"]["medium"]["splits"])
            self.assertNotIn("combined200", summary["runs"]["medium"]["splits"])
            self.assertEqual(summary["runs"]["medium"]["splits"]["judge_fresh"]["accuracy"], 1.0)
            self.assertEqual(summary["runs"]["medium"]["splits"]["judge_fresh"]["passed"], 5)


class TestIterativePipelineShell(unittest.TestCase):
    def test_bash_syntax_help_and_round_config_handoff(self) -> None:
        syn = subprocess.run(["bash", "-n", str(PIPELINE_SH)], capture_output=True, text=True, check=False)
        self.assertEqual(syn.returncode, 0, syn.stderr)

        hlp = subprocess.run(["bash", str(PIPELINE_SH), "--help"], capture_output=True, text=True, check=False)
        self.assertEqual(hlp.returncode, 0, hlp.stderr)
        for expected in (
            "vllm-0.32.0",
            "blackwell-1.3.0",
            "VLLM_IMAGE_EXEC",
            "TRAIN_IMAGE_EXEC",
            "FT_GPT_OSS_ISOLATION",
            "OUT_ROOT",
            "ROLL_ROOT",
            "--round",
            "--phase",
            "Modal",
        ):
            self.assertIn(expected, hlp.stdout)

        # Verify Round 2 train config generation writes portable YAML onto shared OUT_ROOT without sed -i.
        with tempfile.TemporaryDirectory(prefix="ft_gpt_oss_pipe_") as td:
            vol = Path(td)
            ckpt_r1 = vol / "checkpoints" / "arm_b_r1" / "checkpoint-20"
            ckpt_r1.mkdir(parents=True)
            roll_r2 = vol / "rollouts" / "round2_arm_b" / "offline_grpo_arm_b.jsonl"
            roll_r2.parent.mkdir(parents=True)
            roll_r2.write_text("{}\n")

            env = os.environ.copy()
            env.update(
                {
                    "OUT_ROOT": str(vol / "checkpoints"),
                    "ROLL_ROOT": str(vol / "rollouts"),
                    "TRAIN_IMAGE_EXEC": "echo FAKE_TRAIN_CONTAINER",
                }
            )
            proc = subprocess.run(
                ["bash", str(PIPELINE_SH), "--round", "2", "--phase", "train"],
                cwd=ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            cfg_path = vol / "checkpoints" / "configs" / "arm_b_r2.yaml"
            self.assertTrue(cfg_path.is_file())
            cfg_text = cfg_path.read_text()
            self.assertIn(f"model_name_or_path: {ckpt_r1}", cfg_text)
            self.assertIn("learning_rate: 1.0e-5", cfg_text)
            self.assertIn("kl_beta: 0.03", cfg_text)
            self.assertIn(f"  - {roll_r2}", cfg_text)
            self.assertIn(f"output_dir: {vol / 'checkpoints' / 'arm_b_r2'}", cfg_text)
            self.assertIn("FAKE_TRAIN_CONTAINER torchrun --nproc_per_node=1 scripts/training/grpo/offline.py", proc.stdout)

    def test_submission_yaml_two_container_dry_run_and_faq_alignment(self) -> None:
        manifest = _parse_manifest_sections(SUBMISSION_YAML)
        run_sec = manifest["run"]
        ft_sec = manifest["finetune"]

        # Dec 5/6 FAQ: run.command must be the fine-tuning run (matching finetune.command), not eval.
        self.assertEqual(run_sec["command"], ft_sec["command"])
        self.assertEqual(run_sec["minutes"], "45")
        self.assertIn("run_iterative_pipeline.sh", run_sec["command"])
        self.assertNotIn("run_unified_eval.py", run_sec["command"])

        # Eval command must enforce bwrap isolation and expose --model and --seeds overrides.
        eval_cmd = ft_sec["eval_command"]
        self.assertIn("FT_GPT_OSS_ISOLATION=bwrap", eval_cmd)
        self.assertIn("projects/ft_gpt_oss/run_unified_eval.py", eval_cmd)
        self.assertIn("--model ", eval_cmd)
        self.assertIn("--seeds ", eval_cmd)

        # Execute the exact manifest command shape with --dry-run and verify container + bwrap wrapping.
        proc = subprocess.run(
            ["bash", "-c", f"{run_sec['command']} --dry-run"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertNotIn("VLLM_IMAGE_EXEC & TRAIN_IMAGE_EXEC unset", proc.stdout)

        dry_lines = [line for line in proc.stdout.splitlines() if line.startswith("[DRY-RUN]")]
        data_lines = [line for line in dry_lines if "projects/ft_gpt_oss/build_dataset.py" in line]
        rollout_lines = [line for line in dry_lines if "projects/ft_gpt_oss/rollout_and_eval.py" in line]
        train_lines = [line for line in dry_lines if "scripts/training/grpo/offline.py" in line]

        self.assertEqual(len(data_lines), 1, f"Expected 1 data dry-run line, got: {data_lines}")
        self.assertIn("public.ecr.aws/whitecircle/halo:vllm-0.32.0", data_lines[0])
        self.assertIn("-e FT_GPT_OSS_ISOLATION=bwrap", data_lines[0])
        self.assertIn("env FT_GPT_OSS_ISOLATION=bwrap python3 projects/ft_gpt_oss/build_dataset.py", data_lines[0])

        self.assertEqual(len(rollout_lines), 3, f"Expected 3 rollout dry-run lines, got: {rollout_lines}")
        for line, expected_seed in zip(rollout_lines, ("101", "202", "303")):
            vllm_idx = line.find("public.ecr.aws/whitecircle/halo:vllm-0.32.0")
            rollout_idx = line.find("projects/ft_gpt_oss/rollout_and_eval.py")
            self.assertGreater(vllm_idx, 0, f"Missing vLLM image wrapper in: {line}")
            self.assertLess(vllm_idx, rollout_idx, f"vLLM image must wrap rollout_and_eval.py in: {line}")
            self.assertIn("docker run --rm --gpus all", line)
            self.assertIn("-e FT_GPT_OSS_ISOLATION=bwrap", line)
            self.assertIn("env FT_GPT_OSS_ISOLATION=bwrap python3 projects/ft_gpt_oss/rollout_and_eval.py", line)
            self.assertIn(f"--seeds {expected_seed}", line)

        self.assertEqual(len(train_lines), 3, f"Expected 3 train dry-run lines, got: {train_lines}")
        for round_idx, line in enumerate(train_lines, start=1):
            train_img_idx = line.find("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
            offline_idx = line.find("scripts/training/grpo/offline.py")
            self.assertGreater(train_img_idx, 0, f"Missing Blackwell training image wrapper in: {line}")
            self.assertLess(train_img_idx, offline_idx, f"Train image must wrap offline.py in: {line}")
            self.assertIn("docker run --rm --gpus all --ipc=host", line)
            self.assertIn(
                f"torchrun --nproc_per_node=1 scripts/training/grpo/offline.py checkpoints/ft-gpt-oss/configs/arm_b_r{round_idx}.yaml",
                line,
            )

    def test_rollout_defaults_and_respects_isolation_env(self) -> None:
        base_env = {k: v for k, v in os.environ.items() if k != "FT_GPT_OSS_ISOLATION"}
        base_env["VLLM_IMAGE_EXEC"] = "docker run --rm public.ecr.aws/whitecircle/halo:vllm-0.32.0"

        proc_default = subprocess.run(
            ["bash", str(PIPELINE_SH), "--round", "1", "--phase", "rollout", "--dry-run"],
            cwd=ROOT,
            env=base_env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_default.returncode, 0, proc_default.stderr)
        self.assertIn(
            "public.ecr.aws/whitecircle/halo:vllm-0.32.0 env FT_GPT_OSS_ISOLATION=bwrap python3 projects/ft_gpt_oss/rollout_and_eval.py",
            proc_default.stdout,
        )

        env_override = dict(base_env)
        env_override["FT_GPT_OSS_ISOLATION"] = "subprocess"
        proc_override = subprocess.run(
            ["bash", str(PIPELINE_SH), "--round", "1", "--phase", "rollout", "--dry-run"],
            cwd=ROOT,
            env=env_override,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc_override.returncode, 0, proc_override.stderr)
        self.assertIn(
            "public.ecr.aws/whitecircle/halo:vllm-0.32.0 env FT_GPT_OSS_ISOLATION=subprocess python3 projects/ft_gpt_oss/rollout_and_eval.py",
            proc_override.stdout,
        )


class TestModalOrchestratorAndArtifacts(unittest.TestCase):
    def test_modal_orchestrator_compiles_clean_and_has_no_local_paths(self) -> None:
        orch_path = ROOT / "projects" / "ft_gpt_oss" / "modal_orchestrator.py"
        self.assertTrue(orch_path.is_file())
        comp = subprocess.run(
            [sys.executable, "-m", "py_compile", str(orch_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(comp.returncode, 0, comp.stderr)

        src = orch_path.read_text(encoding="utf-8")
        self.assertNotIn("/Users/", src)
        self.assertNotIn("halo-private/.env", src)
        self.assertNotIn("EXPECTED_WORKSPACE", src)
        self.assertIn("public.ecr.aws/whitecircle/halo:vllm-0.32.0", src)
        self.assertIn("public.ecr.aws/whitecircle/halo:blackwell-1.3.0", src)
        self.assertIn("halo-ft-gpt-oss-vol", src)

    def test_modal_orchestrator_helpers_secrets_bundle_and_dry_run(self) -> None:
        import tarfile

        from projects.ft_gpt_oss import modal_orchestrator as mo

        # Verify bundle packs project files + Harmony Jinja template without __pycache__
        bundle_bytes = mo.pack_project_bundle(ROOT)
        self.assertGreater(len(bundle_bytes), 1024)
        import io

        with tarfile.open(fileobj=io.BytesIO(bundle_bytes), mode="r:gz") as tf:
            names = tf.getnames()
        self.assertIn("projects/ft_gpt_oss/modal_orchestrator.py", names)
        self.assertIn("projects/ft_gpt_oss/run_iterative_pipeline.sh", names)
        self.assertIn("jinja-templates/gpt-oss/gpt-oss-harmony.jinja", names)
        self.assertTrue(all("__pycache__" not in n for n in names))

        # Verify secret resolution with a mocked modal module
        class FakeSecret:
            @staticmethod
            def from_name(name: str) -> tuple[str, str]:
                return ("from_name", name)

            @staticmethod
            def from_dict(d: dict[str, str]) -> tuple[str, dict[str, str]]:
                return ("from_dict", dict(d))

        fake_modal = types.SimpleNamespace(Secret=FakeSecret, is_local=lambda: True)
        with mock.patch.dict(os.environ, {"MODAL_HF_SECRET_NAME": "hf-secret", "HF_TOKEN": "tok"}, clear=False):
            self.assertEqual(mo.resolve_hf_secret(fake_modal), ("from_name", "hf-secret"))
        env_no_name = {k: v for k, v in os.environ.items() if k not in ("MODAL_HF_SECRET_NAME", "HF_TOKEN")}
        with mock.patch.dict(os.environ, {**env_no_name, "HF_TOKEN": "tok-abc"}, clear=True):
            self.assertEqual(mo.resolve_hf_secret(fake_modal), ("from_dict", {"HF_TOKEN": "tok-abc"}))
        with mock.patch.dict(os.environ, env_no_name, clear=True):
            self.assertEqual(mo.resolve_hf_secret(fake_modal), ("from_dict", {}))

        # Verify pipeline plan alternates vllm-0.32.0 Sandbox (bwrap) and blackwell-1.3.0 Function
        steps = mo.build_pipeline_plan(mode="pipeline")
        self.assertEqual(len(steps), 7)
        self.assertEqual(steps[0]["stage"], "data")
        self.assertEqual(steps[0]["backend"], "modal.Sandbox")
        for r in (1, 2, 3):
            ro_step = steps[2 * r - 1]
            tr_step = steps[2 * r]
            self.assertEqual(ro_step["backend"], "modal.Sandbox")
            self.assertEqual(ro_step["image"], "public.ecr.aws/whitecircle/halo:vllm-0.32.0")
            self.assertIn("FT_GPT_OSS_ISOLATION=bwrap", ro_step["command"])
            self.assertEqual(tr_step["backend"], "modal.Function")
            self.assertEqual(tr_step["image"], "public.ecr.aws/whitecircle/halo:blackwell-1.3.0")

        # Verify CLI --dry-run runs cleanly on CPU without modal installed
        proc = subprocess.run(
            [sys.executable, str(ROOT / "projects" / "ft_gpt_oss" / "modal_orchestrator.py"), "--mode", "pipeline", "--dry-run"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("volume=halo-ft-gpt-oss-vol", proc.stdout)
        self.assertIn("public.ecr.aws/whitecircle/halo:vllm-0.32.0", proc.stdout)
        self.assertIn("public.ecr.aws/whitecircle/halo:blackwell-1.3.0", proc.stdout)

    def test_side_by_side_examples_channel_parity_and_manifest_yaml(self) -> None:
        sbs_path = ROOT / "competition" / "artifacts" / "side_by_side_examples.json"
        examples = json.loads(sbs_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(examples), 6)
        for ex in examples:
            for col in ("base_medium", "arm_a_r2_medium", "arm_b_r3_medium"):
                self.assertIn(col, ex)
                tp = ex[col].get("thinking_preview", "")
                self.assertIsInstance(tp, str)
                self.assertGreater(len(tp.strip()), 20, f"Missing thinking_preview in {ex['id']}.{col}")

        import yaml

        manifest = yaml.safe_load(SUBMISSION_YAML.read_text(encoding="utf-8"))
        self.assertFalse(manifest["final_review"])
        self.assertEqual(manifest["run"]["command"], manifest["finetune"]["command"])
        self.assertEqual(
            manifest["partner"]["url"],
            "https://github.com/awesome-pro/halo/blob/ft-gpt-oss/projects/ft_gpt_oss/modal_orchestrator.py",
        )


if __name__ == "__main__":
    unittest.main()
