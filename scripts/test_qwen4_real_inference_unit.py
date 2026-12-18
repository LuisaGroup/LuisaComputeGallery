#!/usr/bin/env python3
"""Stdlib unit tests for test_qwen4_real_inference.py; no GPU, model or binary.

Run like the other script tests:
    python scripts/test_qwen4_real_inference_unit.py
    python -m unittest discover -s scripts -p "test_*.py" -v

Everything here is a PARSER/PLANNER/COMPARISON test over synthetic logs shaped
like example_qwen4's real output. No test claims that a real inference ran, and
the fake logs are never treated as evidence of numerical correctness: they only
exercise the fail-closed checks around them.

The Q8 and BF16 references are independent llama.cpp goldens recorded at
different weight formats; their built-in constants are checked against the
parsed reference JSON and the BF16 runner log when those files are present. The
captured cuda/q8 stdout under .kimix_cache/qwen4_real is read-only fixture data.
"""
from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import test_qwen4_real_inference as drv


GOLDEN_TOKENS = list(drv.GOLDEN_Q8_TOKENS)
MODEL_PATH = r"D:\models\Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf"
MTP_PATH = r"D:\models\mtp-Qwen4-35B-A3B-Q8_0.gguf"
TEXT = 'Thinking Process:\n\n1.  **Analyze the Input:**\n *"'


def escape_cli_text(text: str) -> str:
    """Mirror of example_qwen4's escape_text()."""
    out = []
    for c in text:
        if c == "\n":
            out.append("\\n")
        elif c == "\r":
            out.append("\\r")
        elif c == "\t":
            out.append("\\t")
        elif c == "\\":
            out.append("\\\\")
        elif c == '"':
            out.append('\\"')
        elif ord(c) < 0x20:
            out.append("\\x%02x" % ord(c))
        else:
            out.append(c)
    return "".join(out)


def fake_log(*, backend="dx", weights="q8_0", ple="q8_0", kernel="dsl",
             ngram="host_fiber", effort="high", prompt="Hello Qwen4!",
             prompt_tokens=20, max_context=2048, tokens=None, text=TEXT,
             mtp=False, mtp_state=0.0, mtp_source="bundled",
             mtp_weights=1, vocab=248320, layers=41, experts=128,
             rounds=6, drafted=18, accepted=9, emitted=15,
             accept_rate=50.0, tokens_per_round=2.5, full_accept=1,
             rollback_rounds=5, include_mtp_line=None, include_mtp_timing=True,
             generated_tokens=None, generated_ms=1000.0, tok_s=None,
             startup_ms=1234.5, jit_ms=42.0, drop=(),
             include_memory_host=True, offload_retained=512.0,
             offload_logical_pool=43520.0):
    """One synthetic log in the exact shape the real CLI prints."""
    tokens = GOLDEN_TOKENS if tokens is None else list(tokens)
    n = len(tokens) if generated_tokens is None else generated_tokens
    if tok_s is None:
        tok_s = 1000.0 * n / generated_ms if generated_ms > 0.0 else 0.0
    parts = [
        f"checkpoint: {MODEL_PATH} (layers={layers} experts={experts}x{layers} "
        f"vocab={vocab} mtp_weights={mtp_weights})",
        f"mtp weights: {'external --mtp-file' if mtp_source == 'external' else 'bundled'}",
        f"backend: {backend} (kernel={kernel} ngram={ngram} weights={weights} ple={ple})",
        f"engine: startup={startup_ms:.1f} ms jit={jit_ms:.1f} ms "
        f"max_context={max_context} chunk=64 wave_experts=4 mtp={1 if mtp else 0}",
        f'prompt: "{escape_cli_text(prompt)}" (effort={effort}, '
        f"{prompt_tokens} tokens)",
        "TOKENS: " + ",".join(str(t) for t in tokens),
        f'TEXT: "{escape_cli_text(text)}"',
        f"generated {n} tokens in {generated_ms:.1f} ms ({tok_s:.1f} tok/s)",
    ]
    show_mtp = mtp if include_mtp_line is None else include_mtp_line
    if show_mtp:
        parts += [
            f"MTP: rounds={rounds} drafted={drafted} accepted={accepted} "
            f"emitted={emitted} accept_rate={accept_rate:.1f}% "
            f"tokens/round={tokens_per_round:.2f} full_accept={full_accept} "
            f"rollback={rollback_rounds}",
        ]
        if include_mtp_timing:
            parts.append("MTP timing: draft=10.00 ms verify=20.00 ms "
                         "rollback=5.00 ms")
    parts.append(
        f"memory: vram_total=1250.0 MiB (persistent=900.0 offload_resident=200.0 "
        f"qsa_kv=10.0 gdn=5.0 ple=7.5 act=100.0 mtp_state={mtp_state:.1f}) "
        f"host_table=50.0 MiB")
    if include_memory_host:
        parts.append(
            f"memory_host: offload_retained={offload_retained:.1f} MiB "
            f"offload_logical_pool={offload_logical_pool:.1f} MiB")
    kept = [line for line in parts
            if not any(marker in line for marker in drop)]
    return "\n".join(kept) + "\n"


def expectation(*, backend="dx", weights="q8_0", ple="q8_0", mode="baseline",
                prompt="Hello Qwen4!", effort="high", prompt_tokens=20,
                max_tokens=16, max_context=2048, draft_depth=3,
                mtp_file_source=None, kernel="dsl", ngram="host_fiber"):
    return drv.CaseExpectation(
        backend=backend, weight_format=weights, ple_format=ple, mode=mode,
        kernel_mode=kernel, ngram_mode=ngram, prompt=prompt,
        reasoning_effort=effort, prompt_tokens=prompt_tokens,
        max_tokens=max_tokens, max_context=max_context,
        draft_depth=draft_depth, mtp_file_source=mtp_file_source)


def validate(log, exp=None, *, returncode=0, timed_out=False):
    parsed = drv.parse_case_stdout(log)
    exp = exp or expectation()
    checks = drv.validate_case(exp, parsed, returncode=returncode,
                               timed_out=timed_out)
    return parsed, checks, {c["name"]: c for c in checks}


class PlanTests(unittest.TestCase):
    def test_fixed_matrix_order_and_ids(self):
        plan = drv.plan_cases(drv.BACKENDS, drv.FORMATS, drv.MODES)
        self.assertEqual(len(plan), 12)
        self.assertEqual([c.case_id for c in plan], [
            "dx-bf16-baseline", "dx-bf16-mtp",
            "dx-q8-baseline", "dx-q8-mtp",
            "vk-bf16-baseline", "vk-bf16-mtp",
            "vk-q8-baseline", "vk-q8-mtp",
            "cuda-bf16-baseline", "cuda-bf16-mtp",
            "cuda-q8-baseline", "cuda-q8-mtp",
        ])
        self.assertEqual([c.index for c in plan], list(range(1, 13)))

    def test_subsets_keep_the_plan_order(self):
        plan = drv.plan_cases(["cuda", "dx"], ["q8", "bf16"], ["mtp", "baseline"])
        self.assertEqual([c.case_id for c in plan], [
            "cuda-q8-mtp", "cuda-q8-baseline",
            "cuda-bf16-mtp", "cuda-bf16-baseline",
            "dx-q8-mtp", "dx-q8-baseline",
            "dx-bf16-mtp", "dx-bf16-baseline",
        ])

    def test_unknown_axis_is_refused(self):
        with self.assertRaises(drv.DriverError):
            drv.plan_cases(["metal"], ["q8"], ["baseline"])

    def test_default_model_files_and_formats(self):
        bf16 = drv.VARIANTS["bf16"]
        q8 = drv.VARIANTS["q8"]
        self.assertEqual(bf16.model_filename,
                         "Qwen4-35B-A3B-BF16-00001-of-00003.gguf")
        self.assertEqual((bf16.weight_format, bf16.ple_format), ("bf16", "bf16"))
        self.assertIsNone(bf16.mtp_filename)
        self.assertEqual(q8.model_filename,
                         "Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf")
        self.assertEqual((q8.weight_format, q8.ple_format), ("q8_0", "q8_0"))
        self.assertEqual(q8.mtp_filename, "mtp-Qwen4-35B-A3B-Q8_0.gguf")

    def test_baseline_argv_is_explicit(self):
        gen = drv.GenerationConfig()
        plan = drv.plan_cases(["dx"], ["q8"], ["baseline"])
        argv = drv.build_case_argv(Path("exe.exe"), Path("models"), plan[0],
                                   drv.VARIANTS["q8"], gen)
        self.assertEqual(argv[0], "exe.exe")
        self.assertIn("--no-mtp", argv)
        self.assertNotIn("--mtp", argv)
        self.assertNotIn("--mtp-file", argv)
        expected = {
            "--backend": "dx",
            "--weight-format": "q8_0",
            "--ple-format": "q8_0",
            "--kernel-mode": "dsl",
            "--ngram-mode": "host_fiber",
            "--max-context": "2048",
            "--reasoning-effort": "high",
            "--prompt": "Hello Qwen4!",
            "--max-tokens": "16",
            "--temperature": "0",
            "--seed": "42",
        }
        for flag, value in expected.items():
            index = argv.index(flag)
            self.assertEqual(argv[index + 1], value, flag)
        self.assertIn(str(Path("models") / drv.MODEL_FILES["q8"]), argv)

    def test_mtp_argv_draft_depth_and_external_file_only_for_q8(self):
        gen = drv.GenerationConfig()
        q8 = drv.plan_cases(["cuda"], ["q8"], ["mtp"])[0]
        q8_argv = drv.build_case_argv(Path("exe.exe"), Path("models"), q8,
                                      drv.VARIANTS["q8"], gen)
        self.assertIn("--mtp", q8_argv)
        self.assertEqual(q8_argv[q8_argv.index("--draft-depth") + 1], "3")
        self.assertEqual(q8_argv[q8_argv.index("--mtp-file") + 1],
                         str(Path("models") / drv.Q8_MTP_FILE))
        bf16 = drv.plan_cases(["cuda"], ["bf16"], ["mtp"])[0]
        bf16_argv = drv.build_case_argv(Path("exe.exe"), Path("models"), bf16,
                                        drv.VARIANTS["bf16"], gen)
        self.assertIn("--mtp", bf16_argv)
        self.assertNotIn("--mtp-file", bf16_argv)

    def test_every_backend_is_passed_explicitly(self):
        gen = drv.GenerationConfig()
        for case in drv.plan_cases(drv.BACKENDS, ["q8"], ["baseline"]):
            argv = drv.build_case_argv(Path("exe.exe"), Path("m"), case,
                                       drv.VARIANTS["q8"], gen)
            self.assertEqual(argv[argv.index("--backend") + 1], case.backend)

    def test_generation_defaults_match_the_golden_configuration(self):
        gen = drv.GenerationConfig()
        self.assertEqual(gen.prompt, "Hello Qwen4!")
        self.assertEqual(gen.reasoning_effort, "high")
        self.assertEqual(gen.temperature, 0.0)
        self.assertEqual(gen.seed, 42)
        self.assertEqual(gen.max_tokens, 16)
        self.assertEqual(gen.draft_depth, 3)
        self.assertEqual(gen.max_context, 2048)

    def test_wrapper_prompt_text_matches_the_tokenizer_source(self):
        text = drv.wrapper_prompt_text("Hello Qwen4!", "high")
        self.assertTrue(text.endswith("<think>\n"))
        self.assertIn(" /reasoning:high", text)
        off = drv.wrapper_prompt_text("Hello Qwen4!", "off")
        self.assertTrue(off.endswith("<think>\n\n</think>\n\n"))
        self.assertNotIn("/reasoning:", off)
        with self.assertRaises(drv.DriverError):
            drv.wrapper_prompt_text("x", "bogus")

    def test_expectation_for_uses_the_golden_prompt_metadata(self):
        spec = drv.plan_cases(["dx"], ["q8"], ["baseline"])[0]
        gen = drv.GenerationConfig()
        golden = {"user_prompt": "Hello Qwen4!", "reasoning_effort": "high",
                  "prompt_ids": [0] * 20}
        exp = drv.expectation_for(spec, drv.VARIANTS["q8"], gen, golden)
        self.assertEqual(exp.prompt_tokens, 20)
        other = drv.expectation_for(spec, drv.VARIANTS["q8"],
                                    drv.GenerationConfig(prompt="other"), golden)
        self.assertIsNone(other.prompt_tokens)
        mtp_spec = drv.plan_cases(["dx"], ["q8"], ["mtp"])[0]
        mtp_exp = drv.expectation_for(mtp_spec, drv.VARIANTS["q8"], gen, golden)
        self.assertEqual(mtp_exp.mtp_file_source, "external")
        bf16_exp = drv.expectation_for(
            drv.plan_cases(["dx"], ["bf16"], ["mtp"])[0],
            drv.VARIANTS["bf16"], gen, golden)
        self.assertEqual(bf16_exp.mtp_file_source, "bundled")

    def test_list_mode_needs_no_gpu_or_model_load(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = drv.main(["--list", "--backend", "dx", "--format", "q8"])
        self.assertEqual(code, 0)
        out = stdout.getvalue()
        self.assertIn("dx-q8-baseline", out)
        self.assertIn("--no-mtp", out)
        self.assertIn("strictly sequential", out)
        self.assertIn("dx-q8-mtp", out)
        self.assertIn("mtp-Qwen4-35B-A3B-Q8_0.gguf", out)

    def test_list_mode_rejects_an_empty_subset(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(drv.main(["--list", "--only", "nope"]), 2)


class ParseTests(unittest.TestCase):
    def test_full_baseline_log_parses_without_problems(self):
        parsed = drv.parse_case_stdout(fake_log())
        self.assertEqual(parsed["problems"], [])
        self.assertEqual(parsed["backend"]["backend"], "dx")
        self.assertEqual(parsed["backend"]["weights"], "q8_0")
        self.assertEqual(parsed["engine"]["max_context"], 2048)
        self.assertEqual(parsed["prompt"]["text"], "Hello Qwen4!")
        self.assertEqual(parsed["prompt"]["tokens"], 20)
        self.assertEqual(parsed["tokens"], GOLDEN_TOKENS)
        self.assertEqual(parsed["text"], TEXT)
        self.assertEqual(parsed["generated"]["tokens"], 16)
        self.assertAlmostEqual(parsed["memory"]["mtp_state"], 0.0)
        self.assertNotIn("mtp", parsed)
        self.assertNotIn("mtp_timing", parsed)

    def test_mtp_lines_parse(self):
        parsed = drv.parse_case_stdout(fake_log(mtp=True, mtp_state=12.0,
                                                mtp_source="external"))
        self.assertEqual(parsed["problems"], [])
        self.assertEqual(parsed["mtp"]["rounds"], 6)
        self.assertEqual(parsed["mtp"]["drafted"], 18)
        self.assertEqual(parsed["mtp"]["emitted"], 15)
        self.assertAlmostEqual(parsed["mtp"]["accept_rate"], 50.0)
        self.assertAlmostEqual(parsed["mtp_timing"]["verify_ms"], 20.0)
        self.assertEqual(parsed["mtp_weights_source"], "external")

    def test_escaped_prompt_and_text_round_trip(self):
        prompt = 'say "hi"\tthen\\stop'
        text = "line1\nline2\t\\\"quote\"\x01"
        parsed = drv.parse_case_stdout(fake_log(prompt=prompt, text=text))
        self.assertEqual(parsed["problems"], [])
        self.assertEqual(parsed["prompt"]["text"], prompt)
        self.assertEqual(parsed["text"], text)

    def test_unescape_rejects_bad_escapes(self):
        with self.assertRaises(drv.DriverError):
            drv.unescape_cli_text("bad\\q")
        with self.assertRaises(drv.DriverError):
            drv.unescape_cli_text("bad\\x4")
        with self.assertRaises(drv.DriverError):
            drv.unescape_cli_text("trailing\\")

    def test_duplicate_token_line_is_a_problem(self):
        log = fake_log() + "TOKENS: 1,2,3\n"
        parsed = drv.parse_case_stdout(log)
        self.assertTrue(any("TOKENS" in p for p in parsed["problems"]))

    def test_missing_backend_line_is_a_problem(self):
        parsed = drv.parse_case_stdout(fake_log(drop=("backend:",)))
        self.assertTrue(any("backend" in p for p in parsed["problems"]))
        self.assertNotIn("backend", parsed)

    def test_duplicate_mtp_line_is_a_problem_only_when_repeated(self):
        log = fake_log(mtp=True, mtp_state=12.0) + \
            "MTP: rounds=1 drafted=3 accepted=0 emitted=1 accept_rate=0.0% " \
            "tokens/round=1.00 full_accept=0 rollback=1\n"
        parsed = drv.parse_case_stdout(log)
        self.assertTrue(any("MTP" in p for p in parsed["problems"]))

    def test_decode_failure_line_is_recorded(self):
        log = fake_log(drop=("TEXT:",)) + "TEXT: <decode failed: boom>\n"
        parsed = drv.parse_case_stdout(log)
        self.assertEqual(parsed["text_failure"], "boom")
        self.assertNotIn("text", parsed)


class BaselineValidationTests(unittest.TestCase):
    def test_a_well_formed_baseline_passes_every_check(self):
        parsed, checks, by_name = validate(fake_log())
        self.assertTrue(drv.checks_passed(checks))
        self.assertIn("tokens=20", by_name["prompt_config"]["detail"])
        self.assertTrue(by_name["token_ids"]["ok"])
        self.assertTrue(by_name["mtp_isolation"]["ok"])

    def test_nonzero_exit_fails(self):
        _, checks, by_name = validate(fake_log(), returncode=1)
        self.assertFalse(by_name["exit_status"]["ok"])
        self.assertFalse(drv.checks_passed(checks))

    def test_timeout_fails(self):
        _, _, by_name = validate(fake_log(), returncode=None, timed_out=True)
        self.assertFalse(by_name["exit_status"]["ok"])

    def test_wrong_backend_is_refused(self):
        _, _, by_name = validate(fake_log(backend="vk"))
        self.assertFalse(by_name["backend_config"]["ok"])
        self.assertIn("backend", by_name["backend_config"]["detail"])

    def test_wrong_weight_or_ple_format_is_refused(self):
        _, _, by_name = validate(fake_log(weights="bf16", ple="bf16"))
        self.assertFalse(by_name["backend_config"]["ok"])
        _, _, by_name = validate(fake_log(ple="bf16"))
        self.assertFalse(by_name["backend_config"]["ok"])

    def test_wrong_kernel_or_ngram_mode_is_refused(self):
        _, _, by_name = validate(fake_log(ngram="device_shader"))
        self.assertFalse(by_name["backend_config"]["ok"])

    def test_wrong_engine_context_or_mtp_flag_is_refused(self):
        _, _, by_name = validate(fake_log(max_context=4096))
        self.assertFalse(by_name["engine_config"]["ok"])
        _, _, by_name = validate(fake_log(mtp=True, mtp_state=12.0))
        # baseline expectation, but the engine reports mtp=1
        self.assertFalse(by_name["engine_config"]["ok"])

    def test_wrong_prompt_effort_or_token_count_is_refused(self):
        _, _, by_name = validate(fake_log(effort="low"))
        self.assertFalse(by_name["prompt_config"]["ok"])
        _, _, by_name = validate(fake_log(prompt_tokens=19))
        self.assertFalse(by_name["prompt_config"]["ok"])
        _, _, by_name = validate(fake_log(prompt="Hello Qwen3!"))
        self.assertFalse(by_name["prompt_config"]["ok"])

    def test_prompt_count_is_not_invented_without_a_golden(self):
        exp = expectation(prompt_tokens=None)
        _, checks, by_name = validate(fake_log(prompt_tokens=7), exp)
        self.assertTrue(by_name["prompt_config"]["ok"])

    def test_empty_tokens_fail(self):
        log = fake_log(tokens=[])
        parsed, checks, by_name = validate(log)
        self.assertEqual(parsed["tokens"], [])
        self.assertFalse(by_name["tokens"]["ok"])
        self.assertFalse(by_name["token_budget"]["ok"])
        self.assertFalse(by_name["token_ids"]["ok"])

    def test_missing_tokens_line_fails(self):
        _, checks, by_name = validate(fake_log(drop=("TOKENS:",)))
        self.assertFalse(by_name["tokens"]["ok"])
        self.assertFalse(by_name["cli_output"]["ok"])

    def test_generated_count_must_match_the_token_list(self):
        _, _, by_name = validate(fake_log(generated_tokens=15))
        self.assertFalse(by_name["generated_stats"]["ok"])
        self.assertIn("15", by_name["generated_stats"]["detail"])

    def test_nonfinite_or_inconsistent_throughput_fails(self):
        _, _, by_name = validate(fake_log(tok_s=float("nan")))
        self.assertFalse(by_name["generated_stats"]["ok"])
        _, _, by_name = validate(fake_log(tok_s=999.0))
        self.assertFalse(by_name["generated_stats"]["ok"])
        _, _, by_name = validate(fake_log(generated_ms=0.0))
        self.assertFalse(by_name["generated_stats"]["ok"])

    def test_memory_must_be_finite_nonnegative_and_consistent(self):
        _, _, by_name = validate(
            fake_log().replace("persistent=900.0", "persistent=9999.0"))
        self.assertFalse(by_name["memory_stats"]["ok"])
        _, _, by_name = validate(
            fake_log().replace("vram_total=1250.0", "vram_total=-1.0"))
        self.assertFalse(by_name["memory_stats"]["ok"])
        _, _, by_name = validate(
            fake_log().replace("vram_total=1250.0", "vram_total=nan"))
        self.assertFalse(by_name["memory_stats"]["ok"])

    def test_memory_host_line_must_be_finite_and_nonnegative(self):
        _, _, by_name = validate(fake_log())
        self.assertTrue(by_name["memory_stats"]["ok"], by_name["memory_stats"]["detail"])
        # Absent line (older captures) stays accepted.
        _, _, by_name = validate(fake_log(include_memory_host=False))
        self.assertTrue(by_name["memory_stats"]["ok"], by_name["memory_stats"]["detail"])
        _, _, by_name = validate(
            fake_log().replace("offload_retained=512.0", "offload_retained=-1.0"))
        self.assertFalse(by_name["memory_stats"]["ok"])
        _, _, by_name = validate(
            fake_log().replace("offload_logical_pool=43520.0",
                               "offload_logical_pool=nan"))
        self.assertFalse(by_name["memory_stats"]["ok"])
        # A host-retained value larger than the virtual pool is suspicious only
        # if negative/non-finite; the gauge is independent of the pool size, so
        # no cross-field ordering is enforced here.

    def test_baseline_with_mtp_state_fails_rule3_isolation(self):
        _, _, by_name = validate(fake_log(mtp_state=12.0))
        self.assertFalse(by_name["memory_stats"]["ok"])
        self.assertIn("Rule 3", by_name["memory_stats"]["detail"])

    def test_baseline_with_mtp_statistics_fails(self):
        _, _, by_name = validate(fake_log(mtp=True, mtp_state=12.0))
        self.assertFalse(by_name["mtp_isolation"]["ok"])

    def test_token_ids_outside_the_vocabulary_fail(self):
        bad = list(GOLDEN_TOKENS)
        bad[0] = 999999
        _, _, by_name = validate(fake_log(tokens=bad))
        self.assertFalse(by_name["token_ids"]["ok"])

    def test_missing_generated_or_memory_line_fails(self):
        _, _, by_name = validate(fake_log(drop=("generated ",)))
        self.assertFalse(by_name["generated_stats"]["ok"])
        _, _, by_name = validate(fake_log(drop=("memory:",)))
        self.assertFalse(by_name["memory_stats"]["ok"])


class MtpValidationTests(unittest.TestCase):
    def _validate_mtp(self, **kwargs):
        log = fake_log(mtp=True, mtp_state=12.0, **kwargs)
        return validate(log, expectation(mode="mtp", mtp_file_source="bundled"))

    def test_a_well_formed_mtp_run_passes(self):
        _, checks, by_name = self._validate_mtp()
        self.assertTrue(drv.checks_passed(checks))
        self.assertTrue(by_name["mtp_stats"]["ok"])
        self.assertEqual(len(json.loads(json.dumps(checks))), len(checks))

    def test_missing_mtp_line_fails(self):
        _, _, by_name = validate(
            fake_log(mtp_state=12.0),
            expectation(mode="mtp", mtp_file_source="bundled"))
        self.assertFalse(by_name["mtp_stats"]["ok"])
        self.assertIn("missing 'MTP:'", by_name["mtp_stats"]["detail"])

    def test_emitted_must_equal_accepted_plus_rounds(self):
        _, _, by_name = self._validate_mtp(emitted=14)
        self.assertFalse(by_name["mtp_stats"]["ok"])

    def test_drafted_must_be_draft_depth_times_rounds(self):
        _, _, by_name = self._validate_mtp(drafted=17, emitted=15)
        self.assertFalse(by_name["mtp_stats"]["ok"])
        # The configured budget guarantees room, so K==0 (degraded) is refused.
        _, _, by_name = self._validate_mtp(drafted=0, accepted=0, emitted=6,
                                           accept_rate=0.0, tokens_per_round=1.0,
                                           full_accept=0, rollback_rounds=0)
        self.assertFalse(by_name["mtp_stats"]["ok"])

    def test_near_context_exhaustion_allows_a_shallower_draft(self):
        # prompt + max_tokens + K > max_context: K = min(K, room) and the
        # degraded single-step path are legitimate, so no full-depth assertion.
        exp = expectation(mode="mtp", mtp_file_source="bundled",
                          prompt_tokens=2040, max_tokens=8, max_context=2048)
        log = fake_log(mtp=True, mtp_state=12.0, prompt_tokens=2040,
                       tokens=GOLDEN_TOKENS[:7], drafted=0, accepted=0,
                       emitted=6, accept_rate=0.0, tokens_per_round=1.0,
                       full_accept=0, rollback_rounds=0)
        _, checks, by_name = validate(log, exp)
        self.assertTrue(by_name["mtp_stats"]["ok"], by_name["mtp_stats"]["detail"])
        self.assertTrue(drv.checks_passed(checks))

    def test_full_and_rollback_must_cover_every_round(self):
        _, _, by_name = self._validate_mtp(full_accept=1, rollback_rounds=4)
        self.assertFalse(by_name["mtp_stats"]["ok"])

    def test_accept_rate_and_tokens_per_round_are_cross_checked(self):
        _, _, by_name = self._validate_mtp(accept_rate=80.0)
        self.assertFalse(by_name["mtp_stats"]["ok"])
        _, _, by_name = self._validate_mtp(tokens_per_round=4.0)
        self.assertFalse(by_name["mtp_stats"]["ok"])

    def test_missing_mtp_timing_fails(self):
        _, _, by_name = self._validate_mtp(include_mtp_timing=False)
        self.assertFalse(by_name["mtp_stats"]["ok"])

    def test_external_draft_source_is_required_for_q8(self):
        log = fake_log(mtp=True, mtp_state=12.0, mtp_source="bundled")
        _, _, by_name = validate(
            log, expectation(mode="mtp", mtp_file_source="external"))
        self.assertFalse(by_name["mtp_stats"]["ok"])
        self.assertIn("external", by_name["mtp_stats"]["detail"])

    def test_bf16_mtp_requires_the_bundled_source(self):
        log = fake_log(mtp=True, mtp_state=12.0, mtp_source="external")
        _, _, by_name = validate(
            log, expectation(mode="mtp", mtp_file_source="bundled"))
        self.assertFalse(by_name["mtp_stats"]["ok"])

    def test_engine_mtp_flag_must_be_set(self):
        log = fake_log(mtp=False, mtp_state=12.0, include_mtp_line=True)
        _, _, by_name = validate(
            log, expectation(mode="mtp", mtp_file_source="bundled"))
        self.assertFalse(by_name["engine_config"]["ok"])

    def test_mtp_without_mtp_vram_fails(self):
        log = fake_log(mtp=True, mtp_state=0.0)
        _, _, by_name = validate(
            log, expectation(mode="mtp", mtp_file_source="bundled"))
        self.assertFalse(by_name["memory_stats"]["ok"])


class ComparisonTests(unittest.TestCase):
    def test_exact_sequence(self):
        comparison = drv.compare_sequences("x", "external_golden",
                                           [1, 2, 3], [1, 2, 3])
        self.assertTrue(comparison["ok"])

    def test_mismatch_reports_the_first_index(self):
        comparison = drv.compare_sequences("x", "external_golden",
                                           [1, 2, 3], [1, 9, 3])
        self.assertFalse(comparison["ok"])
        self.assertIn("index 1", comparison["detail"])

    def test_length_mismatch_is_reported(self):
        comparison = drv.compare_sequences("x", "external_golden",
                                           [1, 2, 3], [1, 2])
        self.assertFalse(comparison["ok"])
        self.assertIn("length mismatch", comparison["detail"])

    def test_mtp_equals_baseline(self):
        comparison = drv.compare_mtp_to_baseline(
            "x", GOLDEN_TOKENS, GOLDEN_TOKENS, max_tokens=16)
        self.assertTrue(comparison["ok"])
        self.assertFalse(comparison["truncated"])

    def test_mtp_shorter_than_baseline_is_a_real_failure(self):
        comparison = drv.compare_mtp_to_baseline(
            "x", GOLDEN_TOKENS, GOLDEN_TOKENS[:-1], max_tokens=16)
        self.assertFalse(comparison["ok"])
        self.assertIn("shorter", comparison["detail"])

    def test_mtp_mismatch_is_a_real_failure(self):
        changed = list(GOLDEN_TOKENS)
        changed[5] = 999
        comparison = drv.compare_mtp_to_baseline(
            "x", GOLDEN_TOKENS, changed, max_tokens=16)
        self.assertFalse(comparison["ok"])
        self.assertIn("index 5", comparison["detail"])

    def test_cli_overshoot_beyond_the_budget_is_truncated(self):
        overshoot = GOLDEN_TOKENS + [256, 328]
        comparison = drv.compare_mtp_to_baseline(
            "x", GOLDEN_TOKENS, overshoot, max_tokens=16)
        self.assertTrue(comparison["ok"])
        self.assertTrue(comparison["truncated"])
        self.assertEqual(comparison["effective_actual"], GOLDEN_TOKENS)

    def test_longer_without_budget_overshoot_is_not_hidden(self):
        longer = GOLDEN_TOKENS + [256, 328]
        comparison = drv.compare_mtp_to_baseline(
            "x", GOLDEN_TOKENS, longer, max_tokens=24)
        self.assertFalse(comparison["ok"])

    def test_overshoot_with_a_bad_prefix_is_not_truncated(self):
        bad = list(GOLDEN_TOKENS)
        bad[0] = 1
        comparison = drv.compare_mtp_to_baseline(
            "x", GOLDEN_TOKENS, bad + [256, 328], max_tokens=16)
        self.assertFalse(comparison["ok"])

    def test_cross_backend_identity(self):
        runs = {"dx": [1, 2, 3], "vk": [1, 2, 3], "cuda": [1, 2, 3]}
        comparison = drv.compare_across_backends("x", runs)
        self.assertTrue(comparison["ok"])
        runs["vk"] = [1, 9, 3]
        comparison = drv.compare_across_backends("x", runs)
        self.assertFalse(comparison["ok"])
        self.assertIn("vk", comparison["detail"])

    def test_cross_backend_needs_two_backends(self):
        self.assertIsNone(drv.compare_across_backends("x", {"dx": [1, 2, 3]}))

    def test_text_equality(self):
        self.assertTrue(drv.compare_texts("x", "abc", "abc")["ok"])
        self.assertFalse(drv.compare_texts("x", "abc", "abd")["ok"])


class GoldenTests(unittest.TestCase):
    def _golden_document(self):
        prompt = {
            "reasoning_effort": "high",
            "user_prompt": "Hello Qwen4!",
            "text": drv.wrapper_prompt_text("Hello Qwen4!", "high"),
            "prompt_ids": [7, 8, 9] + list(drv.GOLDEN_Q8_PROMPT_TAIL),
        }
        prompt["text_len"] = len(prompt["text"])
        return {
            "prompt": prompt,
            "generation": {"n_predict": len(GOLDEN_TOKENS)},
            "golden": {"tokens": list(GOLDEN_TOKENS)},
        }

    @unittest.skipUnless((drv.REPO_ROOT / drv.GOLDEN_RELATIVE).is_file(),
                         "the checked-in .kimix_cache golden is not present")
    def test_the_checked_in_golden_is_accepted(self):
        golden = drv.load_golden(drv.REPO_ROOT / drv.GOLDEN_RELATIVE)
        self.assertEqual(golden["tokens"], list(GOLDEN_TOKENS))
        self.assertEqual(len(golden["prompt_ids"]), 20)

    @unittest.skipUnless((drv.REPO_ROOT / drv.GOLDEN_RELATIVE).is_file(),
                         "the checked-in .kimix_cache golden is not present")
    def test_builtin_record_equals_the_checked_in_corrected_golden(self):
        file_golden = drv.load_golden(drv.REPO_ROOT / drv.GOLDEN_RELATIVE)
        builtin = drv.builtin_golden()
        self.assertEqual(builtin["source"], "built-in")
        self.assertEqual(builtin["path"], "<built-in>")
        for key in ("tokens", "prompt_ids", "prompt_text", "user_prompt",
                    "reasoning_effort"):
            self.assertEqual(builtin[key], file_golden[key], key)
        self.assertEqual(len(builtin["tokens"]), 16)
        self.assertEqual(len(builtin["prompt_ids"]), 20)
        self.assertEqual(builtin["prompt_ids"],
                         list(drv.GOLDEN_Q8_PROMPT_IDS))

    def test_missing_external_golden_falls_back_to_the_builtin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "absent-golden.json"
            resolution = drv.resolve_golden(path)
            self.assertFalse(path.exists())
        self.assertEqual(resolution.source, "built-in")
        self.assertIsNone(resolution.error)
        self.assertIn("not found", resolution.note)
        record = resolution.golden
        self.assertIsNotNone(record)
        self.assertEqual(record["source"], "built-in")
        self.assertEqual(record["path"], "<built-in>")
        self.assertEqual(record["tokens"], list(GOLDEN_TOKENS))
        self.assertEqual(record["prompt_ids"],
                         list(drv.GOLDEN_Q8_PROMPT_IDS))
        self.assertEqual(record["prompt_tail"],
                         list(drv.GOLDEN_Q8_PROMPT_TAIL))
        self.assertEqual(record["prompt_text"],
                         drv.wrapper_prompt_text("Hello Qwen4!", "high"))

    def test_a_corrupt_external_golden_is_not_replaced_by_the_builtin(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text("{ this is not json", encoding="utf-8")
            resolution = drv.resolve_golden(path)
            self.assertEqual(resolution.source, "invalid")
            self.assertIsNone(resolution.golden)
            self.assertIn("not valid JSON", resolution.error)
            with self.assertRaises(drv.DriverError):
                drv.load_golden(path)

    def test_a_stale_external_golden_is_not_replaced_by_the_builtin(self):
        document = self._golden_document()
        document["prompt"]["text"] = "stale wrapper"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            resolution = drv.resolve_golden(path)
            self.assertEqual(resolution.source, "invalid")
            self.assertIsNone(resolution.golden)
            self.assertIn("stale", resolution.error)
            with self.assertRaises(drv.DriverError):
                drv.load_golden(path)

    def test_a_corrupt_token_list_is_not_replaced_by_the_builtin(self):
        document = self._golden_document()
        document["golden"]["tokens"] = list(GOLDEN_TOKENS[:-1]) + [1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            resolution = drv.resolve_golden(path)
            self.assertEqual(resolution.source, "invalid")
            self.assertIsNone(resolution.golden)
            self.assertIn("corrected 16-id sequence", resolution.error)

    def test_a_synthetic_well_formed_golden_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps(self._golden_document()), encoding="utf-8")
            golden = drv.load_golden(path)
            self.assertEqual(golden["tokens"], list(GOLDEN_TOKENS))

    def test_stale_prompt_text_is_refused(self):
        document = self._golden_document()
        document["prompt"]["text"] = "stale wrapper"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(drv.DriverError):
                drv.load_golden(path)

    def test_wrong_prompt_tail_is_refused(self):
        document = self._golden_document()
        document["prompt"]["prompt_ids"] = [7, 8, 9, 10, 11]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(drv.DriverError):
                drv.load_golden(path)

    def test_wrong_tokens_are_refused(self):
        document = self._golden_document()
        document["golden"]["tokens"] = list(GOLDEN_TOKENS[:-1]) + [1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "golden.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaises(drv.DriverError):
                drv.load_golden(path)

    def test_missing_file_is_refused(self):
        with self.assertRaises(drv.DriverError):
            drv.load_golden(Path("does-not-exist.json"))

    def test_external_expected_token_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, payload in (
                    ("a.json", [1, 2, 3]),
                    ("b.json", {"tokens": [1, 2, 3]}),
                    ("c.json", {"golden": {"tokens": [1, 2, 3]}})):
                path = Path(tmp) / name
                path.write_text(json.dumps(payload), encoding="utf-8")
                self.assertEqual(drv.load_external_expected_tokens(path), [1, 2, 3])
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"other": 1}), encoding="utf-8")
            with self.assertRaises(drv.DriverError):
                drv.load_external_expected_tokens(bad)


BF16_REFERENCE_JSON = (drv.REPO_ROOT / ".kimix_cache" / "qwen4_golden" /
                       "bf16_golden.json")
BF16_RUNNER_LOG = (drv.REPO_ROOT / ".kimix_cache" / "qwen4_golden" /
                   "run_bf16_golden_n16.log")


class Bf16GoldenTests(unittest.TestCase):
    """The BF16 reference is a real independent llama.cpp run with the same
    20-id wrapper prompt; its built-in copy must stay tied to that provenance."""

    def test_builtin_sequence_and_provenance(self):
        self.assertEqual(len(drv.GOLDEN_BF16_TOKENS), 16)
        self.assertEqual(tuple(drv.GOLDEN_BF16_TOKENS),
                         tuple(drv.GOLDEN_Q8_TOKENS))
        provenance = drv.GOLDEN_BF16_PROVENANCE
        self.assertEqual(provenance["llama_cpp_commit"],
                         "5f44d5c8e3d3fb5ab9b20ca8cdfa7c8d78875686")
        self.assertEqual(provenance["llama_cpp_ref"], "origin/master")
        self.assertEqual(provenance["runner_log"], "run_bf16_golden_n16.log")
        self.assertEqual(provenance["prompt_file"], "prompt_high.txt")
        self.assertIn("BF16", provenance["source"])
        self.assertIn("same 20-id", provenance["prompt"])

    def test_no_override_resolves_to_the_builtin(self):
        resolution = drv.resolve_bf16_golden(None)
        self.assertEqual(resolution.source, "built-in")
        self.assertIsNone(resolution.path)
        self.assertIsNone(resolution.error)
        self.assertEqual(resolution.tokens, list(drv.GOLDEN_BF16_TOKENS))
        self.assertIn("built-in llama.cpp BF16 golden", resolution.note)

    def test_override_must_equal_the_builtin(self):
        with tempfile.TemporaryDirectory() as tmp:
            good = Path(tmp) / "good.json"
            good.write_text(json.dumps(
                {"tokens": list(drv.GOLDEN_BF16_TOKENS)}), encoding="utf-8")
            resolution = drv.resolve_bf16_golden(good)
            self.assertEqual(resolution.source, "file")
            self.assertEqual(resolution.tokens, list(drv.GOLDEN_BF16_TOKENS))
            self.assertIn("validated", resolution.note)
            self.assertIsNone(resolution.error)

            wrong = list(drv.GOLDEN_BF16_TOKENS)
            wrong[-1] = 1
            bad = Path(tmp) / "bad.json"
            bad.write_text(json.dumps({"tokens": wrong}), encoding="utf-8")
            resolution = drv.resolve_bf16_golden(bad)
            self.assertEqual(resolution.source, "invalid")
            self.assertIsNone(resolution.tokens)
            self.assertIn("differ", resolution.error)
            self.assertIn("GOLDEN_BF16_TOKENS", resolution.error)

            corrupt = Path(tmp) / "corrupt.json"
            corrupt.write_text("{ not json", encoding="utf-8")
            resolution = drv.resolve_bf16_golden(corrupt)
            self.assertEqual(resolution.source, "invalid")
            self.assertIsNone(resolution.tokens)
            self.assertIn("not valid JSON", resolution.error)

            # An explicitly supplied but missing override is an invalid
            # invocation, not "no override": it must not silently fall back.
            missing = Path(tmp) / "missing.json"
            resolution = drv.resolve_bf16_golden(missing)
            self.assertEqual(resolution.source, "invalid")
            self.assertIsNone(resolution.tokens)
            self.assertIn("cannot read", resolution.error)

    @unittest.skipUnless(BF16_REFERENCE_JSON.is_file(),
                         "the parsed BF16 reference json is not present")
    def test_the_parsed_bf16_reference_matches_the_builtin(self):
        resolution = drv.resolve_bf16_golden(BF16_REFERENCE_JSON)
        self.assertEqual(resolution.source, "file")
        self.assertEqual(resolution.tokens, list(drv.GOLDEN_BF16_TOKENS))
        data = json.loads(BF16_REFERENCE_JSON.read_text(encoding="utf-8"))
        self.assertEqual(data["tokens"], list(drv.GOLDEN_BF16_TOKENS))
        self.assertEqual(data["llama_cpp_commit"],
                         drv.GOLDEN_BF16_PROVENANCE["llama_cpp_commit"])
        self.assertEqual(data["runner_log"],
                         drv.GOLDEN_BF16_PROVENANCE["runner_log"])
        self.assertEqual(data["prompt_file"],
                         drv.GOLDEN_BF16_PROVENANCE["prompt_file"])

    @unittest.skipUnless(BF16_RUNNER_LOG.is_file(),
                         "the BF16 llama.cpp runner log is not present")
    def test_the_bf16_runner_log_matches_the_constants(self):
        lines = BF16_RUNNER_LOG.read_text(encoding="utf-8",
                                          errors="replace").splitlines()

        def one(prefix):
            found = [line for line in lines if line.startswith(prefix)]
            self.assertEqual(len(found), 1, prefix)
            return found[0][len(prefix):].strip()

        tokens = [int(value) for value in one("TOKENS:").split(",")]
        self.assertEqual(tokens, list(drv.GOLDEN_BF16_TOKENS))
        prompt_ids = [int(value) for value in one("PROMPT_IDS:").split(",")]
        self.assertEqual(prompt_ids, list(drv.GOLDEN_Q8_PROMPT_IDS))
        prompt_text = one("PROMPT_TEXT:")
        self.assertTrue(prompt_text.startswith('"') and prompt_text.endswith('"'))
        prompt_text = drv.unescape_cli_text(prompt_text[1:-1])
        self.assertEqual(prompt_text,
                         drv.wrapper_prompt_text("Hello Qwen4!", "high"))
        self.assertEqual(len(prompt_text), 86)
        command = one("COMMAND:")
        self.assertIn(drv.MODEL_FILES["bf16"], command)
        self.assertIn("prompt_high.txt", command)


class ComparisonMatrixTests(unittest.TestCase):
    def _records(self, plan, tokens_by_format=None, **kwargs):
        results = []
        for spec in plan:
            tokens = list(GOLDEN_TOKENS)
            if tokens_by_format and spec.variant in tokens_by_format:
                tokens = list(tokens_by_format[spec.variant])
            parsed = drv.parse_case_stdout(fake_log(
                backend=spec.backend, weights=drv.VARIANTS[spec.variant].weight_format,
                ple=drv.VARIANTS[spec.variant].ple_format, tokens=tokens,
                mtp=spec.mode == "mtp", mtp_state=12.0 if spec.mode == "mtp" else 0.0,
                **kwargs))
            results.append({"id": spec.case_id, "backend": spec.backend,
                            "format": spec.variant, "mode": spec.mode,
                            "tokens": parsed.get("tokens"),
                            "text": parsed.get("text"),
                            "passed": True})
        return results

    def test_full_matrix_comparisons_include_golden_mtp_and_cross_backend(self):
        plan = drv.plan_cases(drv.BACKENDS, drv.FORMATS, drv.MODES)
        golden = {"tokens": list(GOLDEN_TOKENS)}
        comparisons, _ = drv.build_comparisons(
            plan, self._records(plan), golden=golden,
            bf16_tokens=list(drv.GOLDEN_BF16_TOKENS), max_tokens=16)
        names = [c["name"] for c in comparisons]
        for backend in drv.BACKENDS:
            self.assertIn(f"golden.q8.{backend}.baseline", names)
            self.assertIn(f"golden.bf16.{backend}.baseline", names)
            self.assertIn(f"mtp_vs_baseline.{backend}.q8", names)
            self.assertIn(f"text.{backend}.q8", names)
        for fmt in drv.FORMATS:
            for mode in drv.MODES:
                self.assertIn(f"cross_backend.{fmt}.{mode}", names)
        self.assertTrue(all(c["ok"] for c in comparisons))
        bf16 = [c for c in comparisons
                if c["name"] == "golden.bf16.dx.baseline"][0]
        self.assertEqual(bf16["kind"], "builtin_golden")

    def test_a_wrong_q8_baseline_fails_the_external_gate(self):
        plan = drv.plan_cases(["dx"], ["q8"], ["baseline"])
        wrong = list(GOLDEN_TOKENS)
        wrong[0] = 123
        comparisons, _ = drv.build_comparisons(
            plan, self._records(plan, {"q8": wrong}),
            golden={"tokens": list(GOLDEN_TOKENS)}, bf16_tokens=None,
            max_tokens=16)
        self.assertEqual(len(comparisons), 1)
        self.assertFalse(comparisons[0]["ok"])

    def test_mtp_divergence_fails(self):
        plan = drv.plan_cases(["dx"], ["q8"], ["baseline", "mtp"])
        results = self._records(plan)
        results[1]["tokens"] = list(GOLDEN_TOKENS[:-1]) + [1]
        comparisons, _ = drv.build_comparisons(
            plan, results, golden={"tokens": list(GOLDEN_TOKENS)},
            bf16_tokens=None, max_tokens=16)
        mtp = [c for c in comparisons if c["kind"] == "mtp_equivalence"]
        self.assertEqual(len(mtp), 1)
        self.assertFalse(mtp[0]["ok"])

    def test_bf16_baseline_uses_the_builtin_golden_by_default(self):
        plan = drv.plan_cases(["dx"], ["bf16"], ["baseline"])
        comparisons, _ = drv.build_comparisons(
            plan, self._records(plan), golden=None,
            bf16_tokens=list(drv.GOLDEN_BF16_TOKENS), max_tokens=16)
        bf16 = [c for c in comparisons if c["name"].startswith("golden.bf16")]
        self.assertEqual(len(bf16), 1)
        self.assertTrue(bf16[0]["ok"])
        self.assertEqual(bf16[0]["kind"], "builtin_golden")
        self.assertEqual(bf16[0]["expected"], list(drv.GOLDEN_BF16_TOKENS))

    def test_a_bf16_override_is_labelled_external_only_after_validation(self):
        plan = drv.plan_cases(["dx"], ["bf16"], ["baseline"])
        comparisons, _ = drv.build_comparisons(
            plan, self._records(plan), golden=None,
            bf16_tokens=list(drv.GOLDEN_BF16_TOKENS), max_tokens=16,
            bf16_source="file")
        bf16 = [c for c in comparisons if c["name"].startswith("golden.bf16")]
        self.assertEqual(len(bf16), 1)
        self.assertTrue(bf16[0]["ok"])
        self.assertEqual(bf16[0]["kind"], "external_golden")

    def test_an_invalid_bf16_reference_fails_the_gate(self):
        plan = drv.plan_cases(["dx"], ["bf16"], ["baseline"])
        comparisons, _ = drv.build_comparisons(
            plan, self._records(plan), golden=None, bf16_tokens=None,
            max_tokens=16, bf16_source="invalid",
            bf16_error="mismatched override")
        bf16 = [c for c in comparisons if c["name"].startswith("golden.bf16")]
        self.assertEqual(len(bf16), 1)
        self.assertFalse(bf16[0]["ok"])
        self.assertIn("mismatched override", bf16[0]["detail"])

    def test_single_backend_still_has_the_bf16_golden_gate(self):
        plan = drv.plan_cases(["dx"], ["bf16"], ["baseline"])
        comparisons, notes = drv.build_comparisons(
            plan, self._records(plan), golden=None,
            bf16_tokens=list(drv.GOLDEN_BF16_TOKENS), max_tokens=16)
        self.assertEqual(len(comparisons), 1)
        self.assertTrue(comparisons[0]["ok"])
        names = [n["name"] for n in notes]
        self.assertIn("cross_backend.bf16.baseline", names)
        self.assertNotIn("comparisons", names)

    def test_a_cli_overshoot_is_surfaced_not_hidden_in_the_cross_backend_gate(self):
        plan = drv.plan_cases(["dx", "vk"], ["q8"], ["baseline", "mtp"])
        results = self._records(plan)
        overshoot = list(GOLDEN_TOKENS) + [256, 328]
        for record in results:
            if record["id"] == "vk-q8-mtp":
                record["tokens"] = overshoot
        comparisons, _ = drv.build_comparisons(
            plan, results, golden={"tokens": list(GOLDEN_TOKENS)},
            bf16_tokens=None, max_tokens=16)
        mtp = [c for c in comparisons
               if c["name"] == "mtp_vs_baseline.vk.q8"][0]
        self.assertTrue(mtp["ok"])
        self.assertTrue(mtp["truncated"])
        cross = [c for c in comparisons
                 if c["name"] == "cross_backend.q8.mtp"][0]
        self.assertTrue(cross["ok"])
        self.assertTrue(cross["truncated"])
        self.assertIn("raw lengths", cross["detail"])

    def test_missing_case_tokens_fail_the_comparison(self):
        plan = drv.plan_cases(["dx", "vk"], ["q8"], ["baseline"])
        results = self._records(plan)
        del results[1]["tokens"]
        comparisons, _ = drv.build_comparisons(
            plan, results, golden={"tokens": list(GOLDEN_TOKENS)},
            bf16_tokens=None, max_tokens=16)
        self.assertFalse(any(c["name"] == "cross_backend.q8.baseline" and c["ok"]
                             for c in comparisons))


class SummaryTests(unittest.TestCase):
    def _summary(self, *, interrupted=False, preflight=None, comparisons=None):
        plan = drv.plan_cases(["dx"], ["q8"], ["baseline"])
        record = {"id": "dx-q8-baseline", "passed": True, "tokens": GOLDEN_TOKENS,
                  "checks": [], "duration_s": 1.0, "returncode": 0}
        args = {"repo": "repo", "bf16_golden": None, "generation": {}}
        return drv.assemble_summary(
            arguments=args, cases=plan, results=[record],
            comparisons=comparisons if comparisons is not None else [],
            notes=[], preflight=preflight or [], golden=None, build=None,
            out_dir=Path("out"),
            summary_path=Path("out/summary.json"),
            started_iso="2026-01-01T00:00:00+00:00", duration_s=1.0,
            interrupted=interrupted)

    def test_a_clean_run_passes(self):
        summary = self._summary()
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["totals"]["cases_passed"], 1)

    def test_a_failed_comparison_fails_the_suite(self):
        summary = self._summary(comparisons=[{"name": "x", "ok": False}])
        self.assertFalse(summary["passed"])

    def test_a_required_preflight_failure_fails_the_suite(self):
        summary = self._summary(preflight=[{"name": "exe", "ok": False,
                                            "detail": "missing",
                                            "required": True}])
        self.assertFalse(summary["passed"])

    def test_an_interrupted_run_never_passes(self):
        summary = self._summary(interrupted=True)
        self.assertFalse(summary["passed"])

    def test_bf16_gate_label_defaults_to_the_builtin_golden(self):
        labels = drv.gate_labels(["bf16"], ["baseline", "mtp"], None)
        self.assertIn("built-in llama.cpp BF16 golden", labels["bf16.baseline"])
        self.assertIn("built-in llama.cpp BF16 golden", labels["bf16.mtp"])
        self.assertNotIn("cross_backend_mtp_consistency",
                         labels["bf16.baseline"])

    def test_bf16_gate_label_marks_a_validated_override_and_an_invalid_one(self):
        labels = drv.gate_labels(["bf16"], ["baseline", "mtp"],
                                 Path("bf16_golden.json"), bf16_source="file")
        self.assertIn("external_golden", labels["bf16.baseline"])
        self.assertIn("bf16_golden.json", labels["bf16.baseline"])
        self.assertIn("validated", labels["bf16.baseline"])
        labels = drv.gate_labels(["bf16"], ["baseline", "mtp"],
                                 Path("bf16_golden.json"), bf16_source="invalid")
        self.assertIn("UNAVAILABLE", labels["bf16.baseline"])
        self.assertIn("failing closed", labels["bf16.baseline"])

    def test_only_selected_modes_are_labelled(self):
        labels = drv.gate_labels(["q8"], ["baseline"], None)
        self.assertIn("q8.baseline", labels)
        self.assertNotIn("q8.mtp", labels)




class ProcessTests(unittest.TestCase):
    """The execution/artifact layer, exercised with a real child process that
    prints synthetic lines. No GPU and no inference: this only proves that the
    driver preserves stdout/stderr and enforces its timeout."""

    def test_stdout_stderr_and_combined_log_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp) / "case"
            code = ("import sys; print('TOKENS: 1,2,3'); "
                    "print('boom', file=sys.stderr)")
            run = drv.run_process([sys.executable, "-c", code], Path(tmp),
                                  case_dir, 30.0)
            self.assertEqual(run["returncode"], 0)
            self.assertFalse(run["timed_out"])
            self.assertIsNone(run["launch_error"])
            self.assertIn("TOKENS: 1,2,3", run["stdout_text"])
            self.assertIn("boom", run["stderr_text"])
            for key in ("stdout", "stderr", "case_log"):
                self.assertTrue(Path(run["artifacts"][key]).is_file(), key)
            combined = Path(run["artifacts"]["case_log"]).read_text(
                encoding="utf-8")
            self.assertIn("===== stdout =====", combined)
            self.assertIn("===== stderr =====", combined)
            self.assertIn("TOKENS: 1,2,3", combined)
            self.assertIn("boom", combined)

    def test_timeout_kills_only_its_own_child(self):
        with tempfile.TemporaryDirectory() as tmp:
            case_dir = Path(tmp) / "case"
            run = drv.run_process(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                Path(tmp), case_dir, 0.5)
            self.assertTrue(run["timed_out"])
            self.assertIsNone(run["returncode"])
            self.assertLess(run["duration_s"], 30.0)

    def test_missing_executable_is_reported_not_raised(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = drv.run_process([str(Path(tmp) / "no-such.exe")], Path(tmp),
                                  Path(tmp) / "case", 1.0)
            self.assertIsNotNone(run["launch_error"])
            self.assertIsNone(run["returncode"])


class DriverPipelineTests(unittest.TestCase):
    """End-to-end planner -> runner -> parser -> comparisons -> summary wiring
    with a stubbed child process (fake logs only; never evidence of inference)."""

    def _repo(self, tmp: Path, *, tokens=None):
        repo = tmp / "repo"
        models = repo / "data" / "models"
        models.mkdir(parents=True)
        exe = repo / "example_qwen4.exe"
        exe.write_bytes(b"stub")
        for name in (drv.MODEL_FILES["bf16"], drv.MODEL_FILES["q8"],
                     drv.Q8_MTP_FILE):
            (models / name).write_bytes(b"stub")
        golden = repo / "golden.json"
        prompt_text = drv.wrapper_prompt_text("Hello Qwen4!", "high")
        document = {
            "prompt": {"reasoning_effort": "high",
                       "user_prompt": "Hello Qwen4!",
                       "text": prompt_text,
                       "text_len": len(prompt_text),
                       "prompt_ids": list(range(18)) +
                                      list(drv.GOLDEN_Q8_PROMPT_TAIL)},
            "generation": {"n_predict": len(GOLDEN_TOKENS)},
            "golden": {"tokens": list(tokens or GOLDEN_TOKENS)},
        }
        golden.write_text(json.dumps(document), encoding="utf-8")
        return repo, models, exe, golden

    def _run(self, argv):
        stdout = io.StringIO()
        stderr = io.StringIO()
        with contextlib.redirect_stdout(stdout), \
                contextlib.redirect_stderr(stderr):
            code = drv.main(argv)
        return code, stdout.getvalue(), stderr.getvalue()

    def _patched_run_process(self, tokens=None):
        def fake(argv, cwd, case_dir, timeout):
            case_dir.mkdir(parents=True, exist_ok=True)
            argv = [str(a) for a in argv]
            backend = argv[argv.index("--backend") + 1]
            weights = argv[argv.index("--weight-format") + 1]
            ple = argv[argv.index("--ple-format") + 1]
            mtp = "--mtp" in argv
            mtp_source = ("external" if mtp and weights == "q8_0"
                          else "bundled")
            log_text = fake_log(
                backend=backend, weights=weights, ple=ple,
                tokens=tokens or GOLDEN_TOKENS, mtp=mtp,
                mtp_state=12.0 if mtp else 0.0, mtp_source=mtp_source)
            (case_dir / "stdout.log").write_text(log_text, encoding="utf-8")
            (case_dir / "stderr.log").write_text("", encoding="utf-8")
            (case_dir / "case.log").write_text(log_text, encoding="utf-8")
            return {
                "returncode": 0, "timed_out": False, "launch_error": None,
                "duration_s": 1.5, "stdout_text": log_text, "stderr_text": "",
                "artifacts": {"dir": str(case_dir),
                              "stdout": str(case_dir / "stdout.log"),
                              "stderr": str(case_dir / "stderr.log"),
                              "case_log": str(case_dir / "case.log"),
                              "meta": str(case_dir / "meta.json")},
            }
        return fake

    def test_a_passing_run_writes_the_summary_and_exits_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo, models, exe, golden = self._repo(tmp)
            out = tmp / "out"
            argv = ["--repo", str(repo), "--exe", str(exe),
                    "--model-dir", str(models), "--golden", str(golden),
                    "--backend", "dx", "--format", "q8",
                    "--mode", "baseline", "--mode", "mtp",
                    "--out-dir", str(out)]
            with mock.patch.object(drv, "run_process",
                                   self._patched_run_process()):
                code, stdout, _ = self._run(argv)
            self.assertEqual(code, 0, stdout)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["totals"]["cases_passed"], 2)
            self.assertEqual(summary["totals"]["comparisons_passed"],
                             summary["totals"]["comparisons"])
            self.assertEqual(len(summary["cases"]), 2)
            first = summary["cases"][0]
            self.assertEqual(first["command"], drv.argv_to_string(first["argv"]))
            self.assertIn("--no-mtp", first["argv"])
            self.assertTrue(Path(first["artifacts"]["case_log"]).is_file())
            self.assertTrue((out / "cases" / "01_dx_q8_baseline" /
                             "meta.json").is_file())
            self.assertIn("result: PASS", stdout)

    def test_a_token_mismatch_makes_the_run_exit_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo, models, exe, golden = self._repo(tmp)
            out = tmp / "out"
            wrong = list(GOLDEN_TOKENS)
            wrong[0] = 1
            argv = ["--repo", str(repo), "--exe", str(exe),
                    "--model-dir", str(models), "--golden", str(golden),
                    "--backend", "dx", "--format", "q8", "--mode", "baseline",
                    "--out-dir", str(out)]
            with mock.patch.object(drv, "run_process",
                                   self._patched_run_process(tokens=wrong)):
                code, stdout, _ = self._run(argv)
            self.assertEqual(code, 1, stdout)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["passed"])
            self.assertFalse(summary["comparisons"][0]["ok"])
            self.assertIn("result: FAIL", stdout)

    def test_a_missing_executable_blocks_every_case_and_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo, models, _exe, golden = self._repo(tmp)
            out = tmp / "out"
            argv = ["--repo", str(repo), "--exe", str(tmp / "missing.exe"),
                    "--model-dir", str(models), "--golden", str(golden),
                    "--backend", "dx", "--format", "q8", "--mode", "baseline",
                    "--out-dir", str(out)]
            code, stdout, _ = self._run(argv)
            self.assertEqual(code, 1, stdout)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["passed"])
            self.assertFalse(summary["cases"][0]["launched"])
            self.assertIn("preflight", summary["cases"][0]["checks"][0]["name"])

    def test_build_runs_before_the_executable_preflight(self):
        # A clean tree has no executable until --build produced it; preflight must
        # describe the post-build tree, not block every case.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo, models, exe, golden = self._repo(tmp)
            exe.unlink()

            def fake_build(xmake, target, jobs, timeout, out_dir, build_repo):
                exe.write_bytes(b"built")
                return {"argv": [xmake, "build", target],
                        "command": f"{xmake} build {target}",
                        "cwd": str(build_repo),
                        "returncode": 0, "timed_out": False, "error": None,
                        "duration_s": 1.0, "log": str(out_dir / "build.log")}

            out = tmp / "out"
            argv = ["--repo", str(repo), "--exe", str(exe),
                    "--model-dir", str(models), "--golden", str(golden),
                    "--backend", "dx", "--format", "q8", "--mode", "baseline",
                    "--build", "--out-dir", str(out)]
            with mock.patch.object(drv, "run_build", fake_build), \
                    mock.patch.object(drv, "run_process",
                                      self._patched_run_process()):
                code, stdout, _ = self._run(argv)
            self.assertEqual(code, 0, stdout)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["passed"])
            self.assertIsNotNone(summary["build"])
            self.assertEqual(summary["build"]["returncode"], 0)

    def test_a_stale_golden_is_refused_and_fails_the_q8_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo, models, exe, golden = self._repo(tmp)
            document = json.loads(golden.read_text(encoding="utf-8"))
            document["prompt"]["text"] = "stale wrapper"
            golden.write_text(json.dumps(document), encoding="utf-8")
            out = tmp / "out"
            argv = ["--repo", str(repo), "--exe", str(exe),
                    "--model-dir", str(models), "--golden", str(golden),
                    "--backend", "dx", "--format", "q8", "--mode", "baseline",
                    "--out-dir", str(out)]
            with mock.patch.object(drv, "run_process",
                                   self._patched_run_process()):
                code, stdout, _ = self._run(argv)
            self.assertEqual(code, 1, stdout)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["passed"])
            self.assertTrue(any(not c["ok"] and c["name"] == "golden:q8"
                                for c in summary["preflight"]))
            self.assertIsNone(summary["golden"])
            check = [c for c in summary["preflight"]
                     if c["name"] == "golden:q8"][0]
            self.assertFalse(check["ok"])
            self.assertEqual(check["source"], "invalid")
            self.assertIn("stale", check["detail"])
            self.assertFalse(summary["comparisons"][0]["ok"])

    def test_a_missing_golden_file_uses_the_builtin_and_can_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo, models, exe, _unused = self._repo(tmp)
            missing = tmp / "absent-golden.json"
            out = tmp / "out"
            argv = ["--repo", str(repo), "--exe", str(exe),
                    "--model-dir", str(models), "--golden", str(missing),
                    "--backend", "dx", "--format", "q8", "--mode", "baseline",
                    "--out-dir", str(out)]
            with mock.patch.object(drv, "run_process",
                                   self._patched_run_process()):
                code, stdout, _ = self._run(argv)
            self.assertEqual(code, 0, stdout)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["passed"])
            self.assertFalse(missing.exists())
            self.assertEqual(summary["golden"]["source"], "built-in")
            self.assertEqual(summary["golden"]["path"], "<built-in>")
            self.assertEqual(summary["golden"]["external_path"], str(missing))
            self.assertIn("not found", summary["golden"]["note"])
            self.assertEqual(summary["paths"]["golden"], str(missing))
            self.assertEqual(summary["paths"]["golden_record"], "<built-in>")
            self.assertEqual(summary["arguments"]["golden_source"], "built-in")
            check = [c for c in summary["preflight"]
                     if c["name"] == "golden:q8"][0]
            self.assertTrue(check["ok"])
            self.assertEqual(check["source"], "built-in")
            self.assertIn("BUILT-IN", check["detail"])
            self.assertIn("BUILT-IN", summary["gate_labels"]["q8.baseline"])
            self.assertTrue(any(n["name"] == "golden.q8" and
                                "built-in" in n["reason"].lower()
                                for n in summary["notes"]))
            self.assertTrue(summary["comparisons"][0]["ok"])

    def test_a_corrupt_golden_file_fails_closed_without_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo, models, exe, _unused = self._repo(tmp)
            corrupt = tmp / "corrupt-golden.json"
            corrupt.write_text("{ definitely not json", encoding="utf-8")
            out = tmp / "out"
            argv = ["--repo", str(repo), "--exe", str(exe),
                    "--model-dir", str(models), "--golden", str(corrupt),
                    "--backend", "dx", "--format", "q8", "--mode", "baseline",
                    "--out-dir", str(out)]
            with mock.patch.object(drv, "run_process",
                                   self._patched_run_process()):
                code, stdout, _ = self._run(argv)
            self.assertEqual(code, 1, stdout)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["passed"])
            self.assertIsNone(summary["golden"])
            self.assertEqual(summary["arguments"]["golden_source"], "invalid")
            check = [c for c in summary["preflight"]
                     if c["name"] == "golden:q8"][0]
            self.assertFalse(check["ok"])
            self.assertEqual(check["source"], "invalid")
            self.assertIn("not valid JSON", check["detail"])
            self.assertFalse(summary["comparisons"][0]["ok"])
            self.assertTrue(any(n["name"] == "golden.q8" and
                                "failing closed" in n["reason"]
                                for n in summary["notes"]))

    def test_bf16_baseline_uses_the_builtin_golden_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo, models, exe, _unused = self._repo(tmp)
            out = tmp / "out"
            argv = ["--repo", str(repo), "--exe", str(exe),
                    "--model-dir", str(models),
                    "--backend", "dx", "--format", "bf16",
                    "--mode", "baseline", "--out-dir", str(out)]
            with mock.patch.object(drv, "run_process",
                                   self._patched_run_process()):
                code, stdout, _ = self._run(argv)
            self.assertEqual(code, 0, stdout)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["bf16_golden"]["source"], "built-in")
            self.assertEqual(summary["bf16_golden"]["path"], "<built-in>")
            self.assertIsNone(summary["bf16_golden"]["external_path"])
            self.assertEqual(summary["bf16_golden"]["tokens"],
                             list(drv.GOLDEN_BF16_TOKENS))
            self.assertEqual(
                summary["bf16_golden"]["provenance"]["llama_cpp_commit"],
                drv.GOLDEN_BF16_PROVENANCE["llama_cpp_commit"])
            self.assertEqual(summary["arguments"]["bf16_golden_source"],
                             "built-in")
            check = [c for c in summary["preflight"]
                     if c["name"] == "golden:bf16"][0]
            self.assertTrue(check["ok"])
            self.assertEqual(check["source"], "built-in")
            self.assertIn("built-in llama.cpp BF16 golden", check["detail"])
            self.assertIn("built-in llama.cpp BF16 golden",
                          summary["gate_labels"]["bf16.baseline"])
            comparison = [c for c in summary["comparisons"]
                          if c["name"] == "golden.bf16.dx.baseline"][0]
            self.assertTrue(comparison["ok"])
            self.assertEqual(comparison["kind"], "builtin_golden")
            self.assertEqual(comparison["expected"],
                             list(drv.GOLDEN_BF16_TOKENS))
            self.assertTrue(any(n["name"] == "golden.bf16" and
                                "built-in llama.cpp BF16 golden" in n["reason"]
                                for n in summary["notes"]))

    def test_bf16_override_equal_to_the_builtin_is_external(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo, models, exe, _unused = self._repo(tmp)
            override = tmp / "bf16_override.json"
            override.write_text(json.dumps(
                {"tokens": list(drv.GOLDEN_BF16_TOKENS)}), encoding="utf-8")
            out = tmp / "out"
            argv = ["--repo", str(repo), "--exe", str(exe),
                    "--model-dir", str(models), "--bf16-golden", str(override),
                    "--backend", "dx", "--format", "bf16",
                    "--mode", "baseline", "--out-dir", str(out)]
            with mock.patch.object(drv, "run_process",
                                   self._patched_run_process()):
                code, stdout, _ = self._run(argv)
            self.assertEqual(code, 0, stdout)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["passed"])
            self.assertEqual(summary["bf16_golden"]["source"], "file")
            self.assertEqual(summary["bf16_golden"]["path"], str(override))
            self.assertEqual(summary["bf16_golden"]["external_path"],
                             str(override))
            self.assertEqual(summary["arguments"]["bf16_golden_source"], "file")
            check = [c for c in summary["preflight"]
                     if c["name"] == "golden:bf16"][0]
            self.assertTrue(check["ok"])
            self.assertEqual(check["source"], "file")
            self.assertIn(str(override), check["detail"])
            self.assertIn("validated", check["detail"])
            self.assertIn("external_golden",
                          summary["gate_labels"]["bf16.baseline"])
            self.assertIn(str(override),
                          summary["gate_labels"]["bf16.baseline"])
            comparison = [c for c in summary["comparisons"]
                          if c["name"] == "golden.bf16.dx.baseline"][0]
            self.assertTrue(comparison["ok"])
            self.assertEqual(comparison["kind"], "external_golden")

    def test_bf16_mismatched_override_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo, models, exe, _unused = self._repo(tmp)
            wrong = list(drv.GOLDEN_BF16_TOKENS)
            wrong[-1] = 1
            override = tmp / "bf16_wrong.json"
            override.write_text(json.dumps({"tokens": wrong}), encoding="utf-8")
            out = tmp / "out"
            argv = ["--repo", str(repo), "--exe", str(exe),
                    "--model-dir", str(models), "--bf16-golden", str(override),
                    "--backend", "dx", "--format", "bf16",
                    "--mode", "baseline", "--out-dir", str(out)]
            with mock.patch.object(drv, "run_process",
                                   self._patched_run_process()):
                code, stdout, _ = self._run(argv)
            self.assertEqual(code, 1, stdout)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["passed"])
            self.assertEqual(summary["bf16_golden"]["source"], "invalid")
            self.assertIsNone(summary["bf16_golden"]["tokens"])
            self.assertEqual(summary["bf16_golden"]["path"], str(override))
            self.assertIn("differ", summary["bf16_golden"]["error"])
            self.assertIn("GOLDEN_BF16_TOKENS",
                          summary["bf16_golden"]["error"])
            self.assertEqual(summary["arguments"]["bf16_golden_source"],
                             "invalid")
            check = [c for c in summary["preflight"]
                     if c["name"] == "golden:bf16"][0]
            self.assertFalse(check["ok"])
            self.assertEqual(check["source"], "invalid")
            self.assertIn("differ", check["detail"])
            self.assertIn("UNAVAILABLE",
                          summary["gate_labels"]["bf16.baseline"])
            comparison = [c for c in summary["comparisons"]
                          if c["name"] == "golden.bf16.dx.baseline"][0]
            self.assertFalse(comparison["ok"])
            self.assertIn("no valid BF16 golden", comparison["detail"])
            self.assertTrue(any(n["name"] == "golden.bf16" and
                                "failing closed" in n["reason"]
                                for n in summary["notes"]))

    def test_bf16_corrupt_override_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            repo, models, exe, _unused = self._repo(tmp)
            override = tmp / "bf16_corrupt.json"
            override.write_text("{ not json", encoding="utf-8")
            out = tmp / "out"
            argv = ["--repo", str(repo), "--exe", str(exe),
                    "--model-dir", str(models), "--bf16-golden", str(override),
                    "--backend", "dx", "--format", "bf16",
                    "--mode", "baseline", "--out-dir", str(out)]
            with mock.patch.object(drv, "run_process",
                                   self._patched_run_process()):
                code, stdout, _ = self._run(argv)
            self.assertEqual(code, 1, stdout)
            summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
            self.assertFalse(summary["passed"])
            self.assertEqual(summary["bf16_golden"]["source"], "invalid")
            self.assertIsNone(summary["bf16_golden"]["tokens"])
            self.assertIn("not valid JSON", summary["bf16_golden"]["error"])
            check = [c for c in summary["preflight"]
                     if c["name"] == "golden:bf16"][0]
            self.assertFalse(check["ok"])
            self.assertEqual(check["source"], "invalid")
            comparison = [c for c in summary["comparisons"]
                          if c["name"] == "golden.bf16.dx.baseline"][0]
            self.assertFalse(comparison["ok"])

    def test_bf16_list_mode_shows_the_builtin_golden(self):
        stdout = io.StringIO()
        with contextlib.redirect_stdout(stdout):
            code = drv.main(["--list", "--format", "bf16", "--mode", "baseline"])
        self.assertEqual(code, 0)
        out = stdout.getvalue()
        self.assertIn("bf16 gold: <built-in>", out)
        self.assertIn("built-in llama.cpp BF16 golden", out)
        self.assertIn("strictly sequential", out)
        for backend in drv.BACKENDS:
            self.assertIn(f"[0{drv.BACKENDS.index(backend) + 1}] "
                          f"{backend}-bf16-baseline", out)


# ---------------------------------------------------------------------------
# Real captured stdout (read-only fixtures)
#
# `.kimix_cache/qwen4_real/` holds the supervisor's GPU smoke runs. The tests
# below read those files when present; the embedded strings are EXACT copies of
# the captured app-stdout lines (console preface included) so the real formats
# are still exercised in a fresh clone without .kimix_cache. No inference runs.
# ---------------------------------------------------------------------------

REAL_DIR = drv.REPO_ROOT / ".kimix_cache" / "qwen4_real"
REAL_Q8_SMOKE_LOG = REAL_DIR / "cuda_q8_smoke.log"
REAL_Q8_SUITE_CASES = REAL_DIR / "cuda_q8_suite" / "cases"
REAL_Q8_BASELINE_LOG = REAL_Q8_SUITE_CASES / "01_cuda_q8_baseline" / "stdout.log"
REAL_Q8_MTP_LOG = REAL_Q8_SUITE_CASES / "02_cuda_q8_mtp" / "stdout.log"

# Exact copy of the relevant lines of `.kimix_cache/qwen4_real/cuda_q8_smoke.log`
# (a real cuda/q8 run with --max-tokens 1).
REAL_Q8_SMOKE_FIXTURE = r"""[2026-12-09 23:05:55.254] [console] [info] Created context for program 'example_qwen4.exe'.
[2026-12-09 23:05:55.278] [console] [info] Created CUDA device at index 0: NVIDIA GeForce RTX 4080 SUPER (driver = 13050, capability = 8.9, uuid = ab5f8efa-fd39-7211-e97d-cdf44ee9ba8c).
checkpoint: D:\LuisaComputeGallery\data\models\Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf (layers=40 experts=256x40 vocab=248320 mtp_weights=0)
mtp weights: bundled
backend: cuda (kernel=dsl ngram=host_fiber weights=q8_0 ple=q8_0)
engine: startup=154232.0 ms jit=0.0 ms max_context=2048 chunk=64 wave_experts=256 mtp=0
prompt: "Hello Qwen4!" (effort=high, 20 tokens)
TOKENS: 90700
TEXT: "Thinking"
generated 1 tokens in 7422.7 ms (0.1 tok/s)
memory: vram_total=8314.7 MiB (persistent=3036.0 offload_resident=5156.0 qsa_kv=40.0 gdn=62.8 ple=0.6 act=16.8 mtp_state=0.0) host_table=20752.4 MiB
"""

# NOTE: the TEXT payloads below are copied byte-for-byte from the real CLI
# stdout. Its detokenizer emits four spaces before the final '*' (the llama.cpp
# golden records one); TEXT is recorded for consistency checks but is never
# compared against the golden text, so this difference cannot affect the gate.

# Exact copy of the relevant lines of
# `.kimix_cache/qwen4_real/cuda_q8_suite/cases/01_cuda_q8_baseline/stdout.log`.
REAL_Q8_BASELINE_FIXTURE = r"""[2026-12-09 23:22:04.240] [console] [info] Created context for program 'example_qwen4.exe'.
[2026-12-09 23:22:04.263] [console] [info] Created CUDA device at index 0: NVIDIA GeForce RTX 4080 SUPER (driver = 13050, capability = 8.9, uuid = ab5f8efa-fd39-7211-e97d-cdf44ee9ba8c).
checkpoint: D:\LuisaComputeGallery\data\models\Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf (layers=40 experts=256x40 vocab=248320 mtp_weights=0)
mtp weights: bundled
backend: cuda (kernel=dsl ngram=host_fiber weights=q8_0 ple=q8_0)
engine: startup=137308.9 ms jit=0.0 ms max_context=2048 chunk=64 wave_experts=256 mtp=0
prompt: "Hello Qwen4!" (effort=high, 20 tokens)
TOKENS: 90700,8340,25,271,16,13,220,2972,2014,53983,279,5396,64700,198,262,348
TEXT: "Thinking Process:\n\n1.  **Analyze the Input:**\n    *"
generated 16 tokens in 11348.2 ms (1.4 tok/s)
memory: vram_total=8314.7 MiB (persistent=3036.0 offload_resident=5156.0 qsa_kv=40.0 gdn=62.8 ple=0.6 act=16.8 mtp_state=0.0) host_table=20752.4 MiB
"""

# Exact copy of the relevant lines of
# `.kimix_cache/qwen4_real/cuda_q8_suite/cases/02_cuda_q8_mtp/stdout.log`.
REAL_Q8_MTP_FIXTURE = r"""[2026-12-09 23:27:14.195] [console] [info] Qwen KV cache (sparse): 1 layers, 2048 tokens/layer, 512 values/token (2 kv heads x 256 dim), dtype f32, layout position_major, 1 code(s)/word, tile 2097152 B, page 2097152 B (2048 positions/head at this geometry), 1 tiles/page, 2 pages/region, 4 heaps, 1048576 words/region (4194304 B payload, 4194304 B with block padding), stride 1048576 words, 2 regions, 4 tiles virtual (8.00 MiB); first-token residency 1 page(s)/region = 2.00 MiB
checkpoint: D:\LuisaComputeGallery\data\models\Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf (layers=40 experts=256x40 vocab=248320 mtp_weights=1)
mtp weights: external --mtp-file
backend: cuda (kernel=dsl ngram=host_fiber weights=q8_0 ple=q8_0)
engine: startup=154814.2 ms jit=0.0 ms max_context=2048 chunk=64 wave_experts=256 mtp=1
prompt: "Hello Qwen4!" (effort=high, 20 tokens)
TOKENS: 90700,8340,25,271,16,13,220,2972,2014,53983,279,5396,64700,198,262,348
TEXT: "Thinking Process:\n\n1.  **Analyze the Input:**\n    *"
generated 16 tokens in 9694.5 ms (1.7 tok/s)
MTP: rounds=6 drafted=18 accepted=10 emitted=16 accept_rate=55.6% tokens/round=2.67 full_accept=1 rollback=5
MTP timing: draft=148.50 ms verify=3468.29 ms rollback=585.05 ms
memory: vram_total=8381.8 MiB (persistent=3093.3 offload_resident=5096.0 qsa_kv=40.0 gdn=62.8 ple=0.6 act=19.7 mtp_state=66.9) host_table=20752.4 MiB
"""


class RealCapturedLogTests(unittest.TestCase):
    """The real cuda/q8 stdout formats (captured GPU smoke logs) must parse and
    pass every per-case check. These fixtures are read-only data; no GPU here."""

    def _assert_parsed_and_valid(self, text, *, mode, max_tokens,
                                 mtp_source=None):
        parsed = drv.parse_case_stdout(text)
        self.assertEqual(parsed["problems"], [], parsed["problems"])
        self.assertEqual(parsed["backend"]["backend"], "cuda")
        self.assertEqual(parsed["backend"]["kernel"], "dsl")
        self.assertEqual(parsed["backend"]["ngram"], "host_fiber")
        self.assertEqual(parsed["backend"]["weights"], "q8_0")
        self.assertEqual(parsed["backend"]["ple"], "q8_0")
        self.assertEqual(parsed["prompt"]["text"], "Hello Qwen4!")
        self.assertEqual(parsed["prompt"]["effort"], "high")
        self.assertEqual(parsed["prompt"]["tokens"], 20)
        exp = expectation(backend="cuda", weights="q8_0", ple="q8_0",
                          mode=mode, prompt_tokens=20, max_tokens=max_tokens,
                          mtp_file_source=mtp_source)
        checks = drv.validate_case(exp, parsed, returncode=0, timed_out=False)
        failed = [c for c in checks if not c["ok"]]
        self.assertEqual(failed, [], failed)
        return parsed

    def test_embedded_real_smoke_stdout(self):
        parsed = self._assert_parsed_and_valid(
            REAL_Q8_SMOKE_FIXTURE, mode="baseline", max_tokens=1)
        self.assertEqual(parsed["tokens"], [90700])
        self.assertEqual(parsed["checkpoint"]["mtp_weights"], 0)
        self.assertEqual(parsed["generated"]["tokens"], 1)
        self.assertEqual(parsed["memory"]["mtp_state"], 0.0)
        self.assertNotIn("mtp", parsed)

    def test_embedded_real_baseline_stdout(self):
        parsed = self._assert_parsed_and_valid(
            REAL_Q8_BASELINE_FIXTURE, mode="baseline", max_tokens=16)
        self.assertEqual(parsed["tokens"], list(GOLDEN_TOKENS))
        self.assertEqual(parsed["generated"]["tokens"], 16)
        self.assertEqual(parsed["checkpoint"]["mtp_weights"], 0)
        self.assertNotIn("mtp", parsed)

    def test_embedded_real_mtp_stdout(self):
        parsed = self._assert_parsed_and_valid(
            REAL_Q8_MTP_FIXTURE, mode="mtp", max_tokens=16,
            mtp_source="external")
        self.assertEqual(parsed["tokens"], list(GOLDEN_TOKENS))
        self.assertEqual(parsed["checkpoint"]["mtp_weights"], 1)
        self.assertEqual(parsed["mtp_weights_source"], "external")
        self.assertEqual(parsed["mtp"], {
            "rounds": 6, "drafted": 18, "accepted": 10, "emitted": 16,
            "full_accept": 1, "rollback_rounds": 5,
            "accept_rate": 55.6, "tokens_per_round": 2.67})
        self.assertEqual(parsed["mtp_timing"], {
            "draft_ms": 148.5, "verify_ms": 3468.29, "rollback_ms": 585.05})
        self.assertGreater(parsed["memory"]["mtp_state"], 0.0)

    @unittest.skipUnless(
        REAL_Q8_SMOKE_LOG.is_file() and REAL_Q8_BASELINE_LOG.is_file()
        and REAL_Q8_MTP_LOG.is_file(),
        "the captured cuda/q8 stdout logs are not all present")
    def test_embedded_fixtures_are_verbatim_copies(self):
        for fixture, path in (
                (REAL_Q8_SMOKE_FIXTURE, REAL_Q8_SMOKE_LOG),
                (REAL_Q8_BASELINE_FIXTURE, REAL_Q8_BASELINE_LOG),
                (REAL_Q8_MTP_FIXTURE, REAL_Q8_MTP_LOG)):
            real_lines = path.read_text(encoding="utf-8",
                                        errors="replace").splitlines()
            missing = [line for line in fixture.splitlines()
                       if line not in real_lines]
            self.assertEqual(missing, [], f"{path}: {missing[:3]}")

    @unittest.skipUnless(REAL_Q8_SMOKE_LOG.is_file(),
                         "captured cuda_q8_smoke.log is not present")
    def test_captured_cuda_q8_smoke_log(self):
        parsed = self._assert_parsed_and_valid(
            REAL_Q8_SMOKE_LOG.read_text(encoding="utf-8", errors="replace"),
            mode="baseline", max_tokens=1)
        self.assertEqual(parsed["tokens"], [90700])

    @unittest.skipUnless(REAL_Q8_BASELINE_LOG.is_file(),
                         "captured cuda q8 baseline stdout is not present")
    def test_captured_cuda_q8_baseline_stdout(self):
        parsed = self._assert_parsed_and_valid(
            REAL_Q8_BASELINE_LOG.read_text(encoding="utf-8", errors="replace"),
            mode="baseline", max_tokens=16)
        self.assertEqual(parsed["tokens"], list(GOLDEN_TOKENS))

    @unittest.skipUnless(REAL_Q8_MTP_LOG.is_file(),
                         "captured cuda q8 MTP stdout is not present")
    def test_captured_cuda_q8_mtp_stdout(self):
        parsed = self._assert_parsed_and_valid(
            REAL_Q8_MTP_LOG.read_text(encoding="utf-8", errors="replace"),
            mode="mtp", max_tokens=16, mtp_source="external")
        self.assertEqual(parsed["tokens"], list(GOLDEN_TOKENS))
        self.assertEqual(parsed["mtp"]["emitted"], 16)
        self.assertEqual(parsed["mtp"]["drafted"], 18)
        self.assertEqual(parsed["mtp_weights_source"], "external")


if __name__ == "__main__":
    unittest.main(verbosity=2)