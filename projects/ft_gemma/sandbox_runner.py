"""Isolated pure-stdlib subprocess test executor with secret stripping, strict timeouts, and WSGI test client."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from projects.ft_gemma.task_schema import ExecutionResult

RESULT_SENTINEL = "__FT_GEMMA_TEST_JSON__:"

# Pure-stdlib PEP 3333 WSGI test client written into every sandbox workdir as `wsgi_client.py`.
WSGI_CLIENT_SOURCE = '''"""Minimal PEP 3333 in-process WSGI test client (stdlib-only)."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit


@dataclass(frozen=True)
class WSGIResponse:
    status_code: int
    status: str
    headers: dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)


class WSGIClient:
    """Invoke a PEP 3333 WSGI callable without opening sockets."""

    def __init__(self, app):
        self.app = app

    def request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        body: bytes | str | None = None,
        headers: dict[str, str] | None = None,
    ) -> WSGIResponse:
        parsed = urlsplit(path)
        raw_headers = dict(headers or {})
        if json_body is not None:
            payload = json.dumps(json_body).encode("utf-8")
            raw_headers.setdefault("Content-Type", "application/json")
        elif isinstance(body, str):
            payload = body.encode("utf-8")
        elif body is not None:
            payload = bytes(body)
        else:
            payload = b""

        environ: dict[str, Any] = {
            "REQUEST_METHOD": method.upper(),
            "SCRIPT_NAME": "",
            "PATH_INFO": parsed.path or "/",
            "QUERY_STRING": parsed.query,
            "SERVER_NAME": "localhost",
            "SERVER_PORT": "8000",
            "SERVER_PROTOCOL": "HTTP/1.1",
            "wsgi.version": (1, 0),
            "wsgi.url_scheme": "http",
            "wsgi.input": io.BytesIO(payload),
            "wsgi.errors": io.StringIO(),
            "wsgi.multithread": False,
            "wsgi.multiprocess": False,
            "wsgi.run_once": False,
            "CONTENT_LENGTH": str(len(payload)),
        }
        for key, value in raw_headers.items():
            upper = key.upper().replace("-", "_")
            if upper == "CONTENT_TYPE":
                environ["CONTENT_TYPE"] = value
            elif upper == "CONTENT_LENGTH":
                environ["CONTENT_LENGTH"] = value
            else:
                environ[f"HTTP_{upper}"] = value

        captured_status = "500 Internal Server Error"
        captured_headers: dict[str, str] = {}

        def start_response(status, response_headers, exc_info=None):
            nonlocal captured_status, captured_headers
            captured_status = status
            captured_headers = {k.lower(): v for k, v in response_headers}

        chunks = self.app(environ, start_response)
        try:
            data = b"".join(chunks)
        finally:
            close = getattr(chunks, "close", None)
            if callable(close):
                close()
        code = int(captured_status.split(" ", 1)[0])
        return WSGIResponse(status_code=code, status=captured_status, headers=captured_headers, body=data)

    def get(self, path: str, **kwargs) -> WSGIResponse:
        return self.request("GET", path, **kwargs)

    def post(self, path: str, **kwargs) -> WSGIResponse:
        return self.request("POST", path, **kwargs)

    def put(self, path: str, **kwargs) -> WSGIResponse:
        return self.request("PUT", path, **kwargs)

    def delete(self, path: str, **kwargs) -> WSGIResponse:
        return self.request("DELETE", path, **kwargs)
'''

# Zero-dependency stdlib test driver compatible with local subprocesses and Modal/Baseten sandboxes.
STDLIB_TEST_DRIVER = '''"""Execute every `test_*` function in a suite module with fresh `tmp_path` and print JSON summary."""

from __future__ import annotations

import importlib.util
import inspect
import json
import pathlib
import shutil
import sys
import tempfile
import traceback

SENTINEL = "__FT_GEMMA_TEST_JSON__:"


def main() -> int:
    suite_path = pathlib.Path(sys.argv[1]).resolve()
    workdir_str = str(suite_path.parent)
    if workdir_str not in sys.path:
        sys.path.insert(0, workdir_str)
    spec = importlib.util.spec_from_file_location("ft_gemma_suite", suite_path)
    if spec is None or spec.loader is None:
        sys.stdout.write(SENTINEL + json.dumps({"error": "failed_to_load_suite", "per_test": {}}) + "\\n")
        return 1

    try:
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except BaseException as exc:  # noqa: BLE001
        sys.stdout.write(
            SENTINEL
            + json.dumps({"error": f"import_error:{type(exc).__name__}: {exc}", "per_test": {}})
            + "\\n"
        )
        return 1

    tests = [
        (name, obj)
        for name, obj in inspect.getmembers(module, inspect.isfunction)
        if name.startswith("test_") and obj.__module__ == module.__name__
    ]
    per_test: dict[str, bool] = {}
    errors: list[str] = []

    for name, fn in tests:
        tmp_dir = pathlib.Path(tempfile.mkdtemp(prefix="ft_gemma_case_"))
        try:
            sig = inspect.signature(fn)
            if "tmp_path" in sig.parameters:
                fn(tmp_path=tmp_dir)
            else:
                fn()
            per_test[name] = True
        except BaseException as exc:  # noqa: BLE001
            per_test[name] = False
            tb = traceback.format_exception_only(type(exc), exc)
            errors.append(f"{name}: {''.join(tb).strip()}")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    payload = {
        "error": "; ".join(errors[:3]) if errors else None,
        "per_test": per_test,
    }
    sys.stdout.write(SENTINEL + json.dumps(payload) + "\\n")
    return 0 if per_test and all(per_test.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
'''


def parse_driver_output(stdout: str, stderr: str) -> tuple[dict[str, bool], str | None]:
    """Extract per-test results and error string emitted by `STDLIB_TEST_DRIVER`."""
    for line in reversed(stdout.splitlines()):
        if line.startswith(RESULT_SENTINEL):
            raw = json.loads(line[len(RESULT_SENTINEL) :])
            per_test = {str(k): bool(v) for k, v in raw.get("per_test", {}).items()}
            return per_test, raw.get("error")
    excerpt = (stderr or stdout or "no test output").strip().splitlines()[-1:] or ["no test output"]
    return {}, f"runner_error:{excerpt[0][:240]}"


def build_sanitized_env(workdir: Path) -> dict[str, str]:
    """Minimal child environment stripped of all host credentials, API keys, and user site-packages."""
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "TMPDIR": str(workdir),
        "TEMP": str(workdir),
        "TMP": str(workdir),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "PYTHONHASHSEED": "0",
        "PYTHONPATH": str(workdir),
    }


def build_sandbox_bundle(
    candidate_code: str, test_source: str, *, suite_filename: str = "test_suite.py"
) -> dict[str, str]:
    """Build the self-contained file mapping usable in local subprocesses or Halo's Modal/Baseten SandboxExecutor."""
    return {
        "solution.py": candidate_code,
        "app.py": candidate_code,
        "wsgi_client.py": WSGI_CLIENT_SOURCE,
        suite_filename: test_source,
        "_ft_gemma_driver.py": STDLIB_TEST_DRIVER,
    }


def execute_suite_subprocess(
    candidate_code: str,
    test_source: str,
    *,
    timeout_seconds: float = 12.0,
    suite_filename: str = "test_suite.py",
) -> ExecutionResult:
    """Execute `candidate_code` against `test_source` in a fresh, secret-free isolated subprocess."""
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="ft_gemma_exec_") as tmp:
        workdir = Path(tmp)
        bundle = build_sandbox_bundle(candidate_code, test_source, suite_filename=suite_filename)
        for filename, content in bundle.items():
            (workdir / filename).write_text(content, encoding="utf-8")

        try:
            completed = subprocess.run(
                [sys.executable, "-I", str(workdir / "_ft_gemma_driver.py"), str(workdir / suite_filename)],
                cwd=workdir,
                env=build_sanitized_env(workdir),
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                passed=False,
                passed_count=0,
                total_count=0,
                timed_out=True,
                error=f"timeout_after_{timeout_seconds:g}s",
                duration_seconds=time.monotonic() - start,
            )

    per_test, error = parse_driver_output(completed.stdout, completed.stderr)
    passed_count = sum(1 for ok in per_test.values() if ok)
    total_count = len(per_test)
    passed = total_count > 0 and passed_count == total_count and error is None
    return ExecutionResult(
        passed=passed,
        passed_count=passed_count,
        total_count=total_count,
        timed_out=False,
        error=error,
        per_test=per_test,
        duration_seconds=time.monotonic() - start,
    )
