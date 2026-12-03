"""Isolated pure-stdlib test executor with OS-level `bwrap` sandboxing, secret stripping, and WSGI test client."""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

from projects.ft_gemma.task_schema import ExecutionResult

logger = logging.getLogger(__name__)

RESULT_SENTINEL = "__FT_GEMMA_TEST_JSON__:"
VALID_ISOLATION_MODES = ("auto", "bwrap", "subprocess")

_BASE_BWRAP_RO_MOUNTS = ("/usr", "/bin", "/lib", "/lib64", "/etc/alternatives", "/opt")
_BWRAP_PROBE_LOCK = threading.Lock()
_BWRAP_PROBE_CACHE: dict[str, bool] = {}
_FALLBACK_WARNED = False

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

# Zero-dependency stdlib test driver compatible with local subprocesses, bwrap, and Modal/Baseten sandboxes.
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


def _is_under_mount(path: Path, mount: str) -> bool:
    try:
        path.relative_to(Path(mount))
        return True
    except ValueError:
        return False


def _extra_python_ro_binds(
    *,
    executable: str | None = None,
    prefix: str | None = None,
    base_prefix: str | None = None,
) -> list[str]:
    """Return deduplicated read-only bind paths for venv/uv/conda Python installations outside `/usr`."""
    exe_path = Path(executable or sys.executable)
    candidates: list[Path] = []
    for raw in (prefix or sys.prefix, base_prefix or sys.base_prefix):
        if raw:
            p = Path(raw)
            candidates.append(p)
            if p.exists():
                candidates.append(p.resolve())
    for p in (exe_path.parent, exe_path.resolve().parent if exe_path.exists() else exe_path.parent):
        candidates.append(p)

    filtered: list[Path] = []
    for path in candidates:
        s = str(path)
        if not s or s == "/":
            continue
        if any(_is_under_mount(path, base) for base in _BASE_BWRAP_RO_MOUNTS):
            continue
        if path not in filtered:
            filtered.append(path)

    # Sort shallowest first so parent dirs cover nested subdirs without redundant mounts.
    filtered.sort(key=lambda p: (len(p.parts), str(p)))
    deduped: list[Path] = []
    for path in filtered:
        if any(_is_under_mount(path, str(existing)) for existing in deduped):
            continue
        deduped.append(path)
    return [str(p) for p in deduped]


def build_bwrap_command(
    workdir: Path,
    inner_cmd: list[str],
    *,
    bwrap_bin: str = "bwrap",
    python_executable: str | None = None,
    python_prefix: str | None = None,
    python_base_prefix: str | None = None,
) -> list[str]:
    """Build an OS-isolated `bwrap` argv command with unshared network/IPC/PID namespaces and minimal mounts."""
    cmd: list[str] = [
        bwrap_bin,
        "--unshare-net",
        "--unshare-ipc",
        "--unshare-pid",
        "--die-with-parent",
        "--ro-bind",
        "/usr",
        "/usr",
        "--ro-bind",
        "/bin",
        "/bin",
        "--ro-bind",
        "/lib",
        "/lib",
        "--ro-bind-try",
        "/lib64",
        "/lib64",
        "--ro-bind-try",
        "/etc/alternatives",
        "/etc/alternatives",
        "--ro-bind-try",
        "/opt",
        "/opt",
    ]
    for extra in _extra_python_ro_binds(
        executable=python_executable,
        prefix=python_prefix,
        base_prefix=python_base_prefix,
    ):
        cmd.extend(["--ro-bind-try", extra, extra])

    cmd.extend(
        [
            "--proc",
            "/proc",
            "--dev",
            "/dev",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(workdir),
            "/work",
            "--chdir",
            "/work",
            "--clearenv",
            "--setenv",
            "PATH",
            "/usr/local/bin:/usr/bin:/bin",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "TMPDIR",
            "/tmp",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "PYTHONNOUSERSITE",
            "1",
            "--setenv",
            "PYTHONHASHSEED",
            "0",
            "--setenv",
            "PYTHONPATH",
            "/work",
            "--",
            *inner_cmd,
        ]
    )
    return cmd


def reset_isolation_cache() -> None:
    """Clear cached `bwrap` self-probe state (primarily for unit tests)."""
    global _FALLBACK_WARNED  # noqa: PLW0603
    with _BWRAP_PROBE_LOCK:
        _BWRAP_PROBE_CACHE.clear()
        _FALLBACK_WARNED = False


def probe_bwrap_available(*, bwrap_bin: str | None = None, timeout_seconds: float = 5.0) -> bool:
    """Verify `bwrap` exists and can execute the active Python interpreter in an unshared namespace."""
    resolved = bwrap_bin or shutil.which("bwrap")
    if not resolved:
        return False
    cache_key = f"{resolved}::{sys.executable}"
    with _BWRAP_PROBE_LOCK:
        if cache_key in _BWRAP_PROBE_CACHE:
            return _BWRAP_PROBE_CACHE[cache_key]

    ok = False
    try:
        with tempfile.TemporaryDirectory(prefix="ft_gemma_bwrap_probe_") as tmp:
            cmd = build_bwrap_command(
                Path(tmp),
                [sys.executable, "-I", "-c", "print('FT_GEMMA_BWRAP_OK')"],
                bwrap_bin=resolved,
            )
            res = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                check=False,
            )
            ok = res.returncode == 0 and "FT_GEMMA_BWRAP_OK" in res.stdout
    except (OSError, subprocess.SubprocessError):
        ok = False

    with _BWRAP_PROBE_LOCK:
        _BWRAP_PROBE_CACHE[cache_key] = ok
    return ok


def resolve_isolation_backend(mode: str | None = None) -> str:
    """Resolve effective sandbox backend (`bwrap` or `subprocess`) from `FT_GEMMA_ISOLATION`."""
    global _FALLBACK_WARNED  # noqa: PLW0603
    eff_mode = (mode if mode is not None else os.environ.get("FT_GEMMA_ISOLATION", "auto")).strip().lower()
    if eff_mode not in VALID_ISOLATION_MODES:
        raise ValueError(f"FT_GEMMA_ISOLATION must be one of {VALID_ISOLATION_MODES}, got {eff_mode!r}")

    if eff_mode == "subprocess":
        return "subprocess"

    bwrap_bin = shutil.which("bwrap")
    if bwrap_bin and probe_bwrap_available(bwrap_bin=bwrap_bin):
        return "bwrap"

    if eff_mode == "bwrap":
        raise RuntimeError(
            "FT_GEMMA_ISOLATION=bwrap requested, but `bwrap` is unavailable or failed its namespace self-probe."
        )

    if not _FALLBACK_WARNED:
        _FALLBACK_WARNED = True
        reason = "binary not found on PATH" if not bwrap_bin else "namespace self-probe failed"
        logger.warning(
            "OS-level `bwrap` isolation unavailable (%s); falling back to secret-stripped `subprocess` isolation "
            "(expected on macOS/restricted containers; set FT_GEMMA_ISOLATION=bwrap to require bwrap).",
            reason,
        )
    return "subprocess"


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
    """Build the self-contained file mapping usable in local subprocesses, bwrap, or Halo's SandboxExecutor."""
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
    isolation_mode: str | None = None,
) -> ExecutionResult:
    """Execute `candidate_code` against `test_source` using OS-level `bwrap` (when available) or sanitized subprocess."""
    start = time.monotonic()
    backend = resolve_isolation_backend(isolation_mode)
    with tempfile.TemporaryDirectory(prefix="ft_gemma_exec_") as tmp:
        workdir = Path(tmp)
        bundle = build_sandbox_bundle(candidate_code, test_source, suite_filename=suite_filename)
        for filename, content in bundle.items():
            (workdir / filename).write_text(content, encoding="utf-8")

        if backend == "bwrap":
            bwrap_bin = shutil.which("bwrap") or "bwrap"
            cmd = build_bwrap_command(
                workdir,
                [sys.executable, "-I", "/work/_ft_gemma_driver.py", f"/work/{suite_filename}"],
                bwrap_bin=bwrap_bin,
            )
            run_kwargs: dict[str, object] = {
                "capture_output": True,
                "text": True,
                "timeout": timeout_seconds,
                "check": False,
            }
        else:
            cmd = [sys.executable, "-I", str(workdir / "_ft_gemma_driver.py"), str(workdir / suite_filename)]
            run_kwargs = {
                "cwd": workdir,
                "env": build_sanitized_env(workdir),
                "capture_output": True,
                "text": True,
                "timeout": timeout_seconds,
                "check": False,
            }

        try:
            completed = subprocess.run(cmd, **run_kwargs)  # type: ignore[arg-type]
        except subprocess.TimeoutExpired:
            return ExecutionResult(
                passed=False,
                passed_count=0,
                total_count=0,
                timed_out=True,
                error=f"timeout_after_{timeout_seconds:g}s",
                duration_seconds=time.monotonic() - start,
                isolation_backend=backend,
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
        isolation_backend=backend,
    )
