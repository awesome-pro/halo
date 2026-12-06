"""Hard deterministic systems, scientific computing, and SQL analytics benchmark targeting
Nemotron-3.5-Lightning's documented weaknesses (Terminal-Bench 2.1: 24.58%, SciCode: 32.60%).

24 tasks across 3 families (8 each):
  1. protocol_systems   — RFC-strict wire parsers, binary WAL, DST cron, SemVer DAG, LSM compaction, diff, DNS, rate limiter
  2. scicode_numeric    — Pure-stdlib numerical algorithms (Sherman-Morrison, DOPRI5, radix-2 FFT, Brent, Kalman+RTS, Householder QR, log-HMM, Johnson MCMF)
  3. sql_analytics_hard — Pure SQLite 3 analytical queries (recursive BOM, session funnel, AS-OF FX, contained-interval coalescing, cohort reactivation, org rollup, FIFO lot PnL, DAG critical path)

100% deterministic execution verifier with optional bubblewrap (`bwrap`) isolation and strict CPU/wall limits.
"""

from __future__ import annotations

import json
import os
import re
import resource
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import Any

_PY_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n([\s\S]*?)```", re.IGNORECASE)
_SQL_FENCE_RE = re.compile(r"```(?:sql|sqlite)?\s*\n([\s\S]*?)```", re.IGNORECASE)


def extract_code_block(text: str, lang: str = "python") -> str | None:
    """Extract the last fenced code block for python or sql."""
    if not text:
        return None
    pat = _SQL_FENCE_RE if lang == "sql" else _PY_FENCE_RE
    matches = pat.findall(text)
    if matches:
        # Prefer the last non-empty block
        for cand in reversed(matches):
            if cand.strip():
                return cand.strip()
    if lang == "sql":
        # Fallback: look for WITH ... or SELECT ...
        m = re.search(r"((?:WITH|SELECT)\b[\s\S]+)", text, re.IGNORECASE)
        if m:
            return m.group(1).strip().rstrip(";") + ";"
    return None


# ===========================================================================
# Execution harness (supports bwrap isolation + clean rlimit fallback)
# ===========================================================================

def _bwrap_available() -> bool:
    if shutil.which("bwrap") is None:
        return False
    try:
        r = subprocess.run(
            ["bwrap", "--ro-bind", "/", "/", "--unshare-net", "--die-with-parent", "--", sys.executable, "-c", "print(1)"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return r.returncode == 0 and r.stdout.strip() == "1"
    except Exception:
        return False


_BWRAP_OK_CACHE: bool | None = None


def check_bwrap_available() -> bool:
    global _BWRAP_OK_CACHE
    if _BWRAP_OK_CACHE is None:
        _BWRAP_OK_CACHE = _bwrap_available()
    return _BWRAP_OK_CACHE


def _run_python_verifier(
    solution_code: str,
    test_code: str,
    timeout_s: float = 8.0,
    isolation: str = "auto",
) -> dict[str, Any]:
    """Execute candidate Python solution against hidden test harness in an isolated subprocess."""
    if not solution_code or not solution_code.strip():
        return {"strict_pass": False, "reward": 0.0, "passed": 0, "total": 1, "error": "empty_code"}

    driver = textwrap.dedent(
        """\
        import json, sys, traceback
        sys.path.insert(0, ".")
        try:
            import solution
        except Exception as e:
            print(json.dumps({"ok": False, "passed": 0, "total": 1, "error": f"import_error: {type(e).__name__}: {e}"}))
            sys.exit(0)
        import hidden_tests
        try:
            res = hidden_tests.run_tests(solution)
            print(json.dumps(res))
        except Exception as e:
            print(json.dumps({"ok": False, "passed": 0, "total": 1, "error": f"harness_error: {type(e).__name__}: {e}"}))
        """
    )

    use_bwrap = False
    if isolation == "bwrap":
        if not check_bwrap_available():
            raise RuntimeError("FT_NEMOTRON_ISOLATION=bwrap requested, but bwrap is unavailable in this environment.")
        use_bwrap = True
    elif isolation == "auto":
        use_bwrap = check_bwrap_available()

    with tempfile.TemporaryDirectory(prefix="ft_nem_py_") as td:
        td_path = Path(td)
        (td_path / "solution.py").write_text(solution_code, encoding="utf-8")
        (td_path / "hidden_tests.py").write_text(test_code, encoding="utf-8")
        (td_path / "driver.py").write_text(driver, encoding="utf-8")

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
            "LC_ALL": "C.UTF-8",
            "LANG": "C.UTF-8",
        }

        if use_bwrap:
            cmd = [
                "bwrap",
                "--ro-bind", "/", "/",
                "--bind", td, "/work",
                "--tmpfs", "/tmp",
                "--unshare-net",
                "--unshare-pid",
                "--die-with-parent",
                "--chdir", "/work",
                "--",
                sys.executable,
                "-I",
                "/work/driver.py",
            ]
            cwd = None
        else:
            cmd = [sys.executable, "-I", str(td_path / "driver.py")]
            cwd = td

        def _preexec() -> None:
            try:
                resource.setrlimit(resource.RLIMIT_CPU, (int(timeout_s) + 2, int(timeout_s) + 2))
            except Exception:
                pass

        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=None if use_bwrap else _preexec,
            )
        except subprocess.TimeoutExpired:
            return {"strict_pass": False, "reward": 0.0, "passed": 0, "total": 1, "error": "timeout"}
        except Exception as e:
            return {"strict_pass": False, "reward": 0.0, "passed": 0, "total": 1, "error": f"exec_error:{e}"}

        out_lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not out_lines:
            err = (proc.stderr or "").strip()[-300:]
            return {"strict_pass": False, "reward": 0.0, "passed": 0, "total": 1, "error": f"no_output:rc={proc.returncode}:{err}"}
        try:
            res = json.loads(out_lines[-1])
        except Exception:
            return {"strict_pass": False, "reward": 0.0, "passed": 0, "total": 1, "error": f"bad_json:{out_lines[-1][:200]}"}

        passed = int(res.get("passed", 0))
        total = max(1, int(res.get("total", 1)))
        strict = bool(res.get("ok", False)) and passed == total
        reward = 1.0 if strict else round(0.4 * (passed / total), 4)
        return {
            "strict_pass": strict,
            "reward": reward,
            "passed": passed,
            "total": total,
            "error": res.get("error", ""),
            "bwrap": use_bwrap,
        }


def _run_sql_verifier(
    sql_query: str,
    setup_sql: str,
    oracle_sql: str,
    float_tol: float = 1e-4,
    timeout_s: float = 5.0,
    isolation: str = "auto",
) -> dict[str, Any]:
    """Execute candidate read-only SQL query inside isolated subprocess against hidden SQLite fixture."""
    if not sql_query or not sql_query.strip():
        return {"strict_pass": False, "reward": 0.0, "passed": 0, "total": 1, "error": "empty_sql"}

    # Strip trailing semicolon and check single statement
    q_clean = sql_query.strip()
    if q_clean.endswith(";"):
        q_clean = q_clean[:-1].strip()
    # Reject write/DDL keywords outside string literals quickly, and enforce read-only authorizer in SQLite
    harness = textwrap.dedent(
        f"""\
        import json, math, sqlite3

        SETUP_SQL = {setup_sql!r}
        ORACLE_SQL = {oracle_sql!r}
        CAND_SQL = {q_clean!r}
        FLOAT_TOL = {float_tol!r}

        def run_readonly(conn, sql):
            def auth(action, arg1, arg2, db_name, trig_name):
                if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
                    return sqlite3.SQLITE_OK
                return sqlite3.SQLITE_DENY
            conn.set_authorizer(auth)
            try:
                cur = conn.execute(sql)
                cols = [d[0].lower() for d in (cur.description or [])]
                rows = cur.fetchall()
                return cols, rows
            finally:
                conn.set_authorizer(None)

        def cell_eq(a, b):
            if a is None and b is None:
                return True
            if a is None or b is None:
                return False
            if isinstance(a, (int, float)) and isinstance(b, (int, float)):
                return abs(float(a) - float(b)) <= FLOAT_TOL
            return str(a).strip() == str(b).strip()

        def main():
            conn = sqlite3.connect(":memory:")
            conn.executescript(SETUP_SQL)
            exp_cols, exp_rows = run_readonly(conn, ORACLE_SQL)
            try:
                got_cols, got_rows = run_readonly(conn, CAND_SQL)
            except Exception as e:
                print(json.dumps({{"ok": False, "passed": 0, "total": 3, "error": f"sql_error: {{type(e).__name__}}: {{e}}"}}))
                return

            passed = 0
            errs = []
            if got_cols == exp_cols:
                passed += 1
            else:
                errs.append(f"cols_mismatch: got={{got_cols}} exp={{exp_cols}}")
            if len(got_rows) == len(exp_rows):
                passed += 1
            else:
                errs.append(f"row_count: got={{len(got_rows)}} exp={{len(exp_rows)}}")
            rows_ok = (len(got_rows) == len(exp_rows)) and all(
                len(gr) == len(er) and all(cell_eq(g, e) for g, e in zip(gr, er))
                for gr, er in zip(got_rows, exp_rows)
            )
            if rows_ok:
                passed += 1
            else:
                errs.append(f"row_values_mismatch: got_head={{got_rows[:3]}} exp_head={{exp_rows[:3]}}")
            print(json.dumps({{"ok": passed == 3, "passed": passed, "total": 3, "error": "; ".join(errs)}}))

        main()
        """
    )

    use_bwrap = False
    if isolation == "bwrap":
        if not check_bwrap_available():
            raise RuntimeError("FT_NEMOTRON_ISOLATION=bwrap requested, but bwrap is unavailable.")
        use_bwrap = True
    elif isolation == "auto":
        use_bwrap = check_bwrap_available()

    with tempfile.TemporaryDirectory(prefix="ft_nem_sql_") as td:
        p = Path(td) / "check_sql.py"
        p.write_text(harness, encoding="utf-8")
        cmd = (
            [
                "bwrap", "--ro-bind", "/", "/", "--bind", td, "/work", "--tmpfs", "/tmp",
                "--unshare-net", "--unshare-pid", "--die-with-parent", "--chdir", "/work",
                "--", sys.executable, "-I", "/work/check_sql.py",
            ]
            if use_bwrap
            else [sys.executable, "-I", str(p)]
        )
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return {"strict_pass": False, "reward": 0.0, "passed": 0, "total": 3, "error": "timeout"}
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        if not lines:
            return {"strict_pass": False, "reward": 0.0, "passed": 0, "total": 3, "error": f"no_output:{proc.stderr[-200:]}"}
        res = json.loads(lines[-1])
        passed = int(res.get("passed", 0))
        total = max(1, int(res.get("total", 3)))
        strict = bool(res.get("ok", False))
        reward = 1.0 if strict else round(0.4 * (passed / total), 4)
        return {"strict_pass": strict, "reward": reward, "passed": passed, "total": total, "error": res.get("error", ""), "bwrap": use_bwrap}


def _py_prompt(spec: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a principal systems and scientific computing engineer. "
                "Write clean, bug-free Python 3.12 using ONLY the Python standard library. "
                "Output your complete solution inside a single ```python ... ``` code block."
            ),
        },
        {"role": "user", "content": spec.strip()},
    ]


def _sql_prompt(spec: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "You are a staff analytics & database engineer. "
                "Write a SINGLE read-only SQLite 3 query (WITH / SELECT) that returns the exact requested columns and ordering. "
                "Output your query inside a single ```sql ... ``` code block."
            ),
        },
        {"role": "user", "content": spec.strip()},
    ]


# ===========================================================================
# Family 1: protocol_systems (8 tasks)
# ===========================================================================

def _build_protocol_systems_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. HTTP/1.1 strict chunked decoder
    tasks.append({
        "task_id": "sys_http_chunked",
        "track": "systems_code",
        "family": "protocol_systems",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `decode_chunked_body(raw: bytes) -> tuple[bytes, dict[str, str]]` strictly following RFC 9112 chunked transfer coding with HTTP request-smuggling rejection.

Specification:
1. Each chunk begins with `<chunk-size>[;<chunk-ext>]\\r\\n` where `<chunk-size>` is one or more ASCII hex digits (`0-9`, `a-f`, `A-F`). Leading/trailing whitespace around `<chunk-size>`, signs (`+`/`-`), or empty size MUST raise `ValueError`.
2. Line delimiters MUST be exact `\\r\\n` (bare `\\n` or bare `\\r` MUST raise `ValueError`).
3. If `chunk_size > 0`, read exactly `chunk_size` payload bytes followed strictly by `\\r\\n`. Truncated payload or missing `\\r\\n` raises `ValueError`.
4. A chunk with `chunk_size == 0` (including `000` or `0;ext=1`) terminates the payload and is followed by zero or more trailer header lines `Field-Name: value\\r\\n`, terminated by a final empty line `\\r\\n`.
5. Trailer header rules:
   - Field-Name must be a valid HTTP token (non-empty ASCII chars from `!#$%&'*+-.^_`|~0-9A-Za-z`), with NO whitespace before `:`. Lowercase the field name.
   - Strip leading/trailing ASCII spaces and tabs (` ` and `\\t`) from the value. Reject values containing `\\r` or `\\n` or obs-fold lines starting with space/tab (`ValueError`).
   - Duplicate trailer names are combined with `", "` in order of appearance.
   - Forbidden trailer names (`transfer-encoding`, `content-length`, `host`) MUST raise `ValueError`.
6. Any trailing bytes remaining after the terminating `\\r\\n` (smuggling attempt) MUST raise `ValueError`.
7. Return `(decoded_body_bytes, trailers_dict)`.
"""),
        "oracle_output": """```python
import re

_HEX_RE = re.compile(rb"^[0-9a-fA-F]+$")
_TCHAR_RE = re.compile(rb"^[!#$%&'*+\\-.^_`|~0-9A-Za-z]+$")
_FORBIDDEN = {"transfer-encoding", "content-length", "host"}


def decode_chunked_body(raw: bytes) -> tuple[bytes, dict[str, str]]:
    if not isinstance(raw, (bytes, bytearray)):
        raise ValueError("raw must be bytes")
    data = bytes(raw)
    n = len(data)
    pos = 0
    out = bytearray()

    while True:
        crlf = data.find(b"\\r\\n", pos)
        if crlf == -1:
            raise ValueError("missing CRLF in chunk size line")
        line = data[pos:crlf]
        if b"\\r" in line or b"\\n" in line:
            raise ValueError("bare CR or LF in chunk size line")
        pos = crlf + 2

        semi = line.find(b";")
        size_part = line if semi == -1 else line[:semi]
        if not _HEX_RE.match(size_part):
            raise ValueError(f"invalid chunk size: {size_part!r}")
        chunk_size = int(size_part, 16)

        if chunk_size == 0:
            break

        end_data = pos + chunk_size
        if end_data + 2 > n:
            raise ValueError("truncated chunk data")
        out.extend(data[pos:end_data])
        if data[end_data : end_data + 2] != b"\\r\\n":
            raise ValueError("missing CRLF after chunk payload")
        pos = end_data + 2

    trailers: dict[str, str] = {}
    while True:
        crlf = data.find(b"\\r\\n", pos)
        if crlf == -1:
            raise ValueError("unterminated trailer section")
        line = data[pos:crlf]
        if b"\\r" in line or b"\\n" in line:
            raise ValueError("bare CR or LF in trailer")
        pos = crlf + 2
        if line == b"":
            break
        if line[:1] in (b" ", b"\\t"):
            raise ValueError("obs-fold in trailer")
        colon = line.find(b":")
        if colon <= 0:
            raise ValueError("invalid trailer line")
        name_b = line[:colon]
        if not _TCHAR_RE.match(name_b):
            raise ValueError("invalid trailer field name")
        name = name_b.decode("ascii").lower()
        if name in _FORBIDDEN:
            raise ValueError(f"forbidden trailer: {name}")
        val = line[colon + 1 :].strip(b" \\t").decode("latin-1")
        if name in trailers:
            trailers[name] = trailers[name] + ", " + val
        else:
            trailers[name] = val

    if pos != n:
        raise ValueError("trailing smuggled bytes after final CRLF")
    return bytes(out), trailers
```""",
        "test_code": textwrap.dedent("""\
            def run_tests(sol):
                fn = sol.decode_chunked_body
                passed, total = 0, 10
                errs = []
                def chk(cond, msg):
                    nonlocal passed
                    if cond: passed += 1
                    else: errs.append(msg)
                def chk_err(inp, msg):
                    nonlocal passed
                    try:
                        fn(inp)
                        errs.append(msg + ": did not raise")
                    except ValueError:
                        passed += 1
                    except Exception as e:
                        errs.append(f"{msg}: wrong exc {type(e).__name__}")

                # 1. Basic multi-chunk + extensions + leading zeros
                raw1 = b"5;ext=1\\r\\nHello\\r\\n7;foo=bar\\r\\n, world\\r\\n000;last=yes\\r\\n\\r\\n"
                chk(fn(raw1) == (b"Hello, world", {}), "t1")
                # 2. Binary payload containing \\r\\n inside chunk data
                payload = b"ab\\r\\ncd\\x00\\xff"
                raw2 = f"{len(payload):x}\\r\\n".encode() + payload + b"\\r\\n0\\r\\n\\r\\n"
                chk(fn(raw2) == (payload, {}), "t2")
                # 3. Multiple trailers + duplicates + trimming
                raw3 = b"2\\r\\nOK\\r\\n0\\r\\nX-Digest:  abc  \\r\\nx-digest: def\\t\\r\\nX-Sig: 123\\r\\n\\r\\n"
                chk(fn(raw3) == (b"OK", {"x-digest": "abc, def", "x-sig": "123"}), "t3")
                # 4. Empty body
                chk(fn(b"0\\r\\n\\r\\n") == (b"", {}), "t4")
                # 5. Smuggling trailing bytes
                chk_err(b"1\\r\\na\\r\\n0\\r\\n\\r\\nGET /admin HTTP/1.1\\r\\n\\r\\n", "t5_smuggle")
                # 6. Bare LF rejection
                chk_err(b"4\\nWiki\\r\\n0\\r\\n\\r\\n", "t6_bare_lf")
                # 7. Whitespace before semicolon / signed hex
                chk_err(b"4 ;x=1\\r\\nWiki\\r\\n0\\r\\n\\r\\n", "t7_ws_size")
                chk_err(b"+4\\r\\nWiki\\r\\n0\\r\\n\\r\\n", "t8_plus_size")
                # 9. Forbidden trailer
                chk_err(b"0\\r\\nContent-Length: 5\\r\\n\\r\\n", "t9_forbidden_trailer")
                # 10. Obs-fold / space before colon in trailer
                chk_err(b"0\\r\\nX-Foo : bar\\r\\n\\r\\n", "t10_space_colon")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 2. Binary WAL replay with CRC32 & torn-tail recovery
    tasks.append({
        "task_id": "sys_wal_replay",
        "track": "systems_code",
        "family": "protocol_systems",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `replay_wal(raw: bytes) -> dict[str, bytes]` to recover committed key-value state from a binary Write-Ahead Log (WAL).

Binary Record Format (all integers big-endian):
- `magic` (2 bytes): must be `b"WL"`
- `version` (1 byte, uint8): must be `1`
- `rtype` (1 byte, uint8): `1=BEGIN`, `2=PUT`, `3=DEL`, `4=COMMIT`, `5=ABORT`
- `tx_id` (4 bytes, uint32)
- `key_len` (2 bytes, uint16)
- `val_len` (4 bytes, uint32)
- `key` (`key_len` bytes, UTF-8 decoded string)
- `val` (`val_len` bytes, raw `bytes`)
- `crc32` (4 bytes, uint32): `zlib.crc32(record_bytes_without_crc) & 0xFFFFFFFF`

Semantics:
1. Scan sequentially starting at offset 0.
2. Torn-tail / corruption handling: If the remaining bytes cannot hold a header (14 bytes), or `magic != b"WL"`, or `version != 1`, or `rtype not in (1,2,3,4,5)`, or remaining bytes < `14 + key_len + val_len + 4`, or CRC32 mismatches, or `key` is invalid UTF-8 -> STOP replay immediately (treat as torn tail) and return all previously committed state.
3. Transactions may interleave freely across distinct `tx_id`s:
   - `BEGIN(tx_id)`: opens a new empty write buffer for `tx_id` (resetting any prior uncommitted buffer for that `tx_id`).
   - `PUT(tx_id, key, val)`: if `tx_id` is open, append `("PUT", key, val)` to its buffer; if not open, ignore.
   - `DEL(tx_id, key)`: if `tx_id` is open, append `("DEL", key)` to its buffer; if not open, ignore.
   - `COMMIT(tx_id)`: if `tx_id` is open, apply all buffered ops in order to the committed dict (`PUT` sets `store[key] = val`; `DEL` removes `key` if present) and close `tx_id`; if not open, ignore.
   - `ABORT(tx_id)`: discard `tx_id`'s buffer and close `tx_id`.
4. Any transaction still uncommitted when EOF or a torn tail is reached is discarded.
"""),
        "oracle_output": """```python
import struct
import zlib

_HDR = struct.Struct(">2sBBIHI")


def replay_wal(raw: bytes) -> dict[str, bytes]:
    data = bytes(raw)
    n = len(data)
    pos = 0
    store: dict[str, bytes] = {}
    pending: dict[int, list[tuple]] = {}

    while pos < n:
        if pos + 14 > n:
            break
        magic, ver, rtype, tx_id, klen, vlen = _HDR.unpack_from(data, pos)
        if magic != b"WL" or ver != 1 or rtype not in (1, 2, 3, 4, 5):
            break
        rec_end = pos + 14 + klen + vlen
        if rec_end + 4 > n:
            break
        expected_crc = struct.unpack_from(">I", data, rec_end)[0]
        actual_crc = zlib.crc32(data[pos:rec_end]) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            break
        key_bytes = data[pos + 14 : pos + 14 + klen]
        val_bytes = data[pos + 14 + klen : rec_end]
        try:
            key = key_bytes.decode("utf-8")
        except UnicodeDecodeError:
            break
        pos = rec_end + 4

        if rtype == 1:  # BEGIN
            pending[tx_id] = []
        elif rtype == 2:  # PUT
            if tx_id in pending:
                pending[tx_id].append(("PUT", key, val_bytes))
        elif rtype == 3:  # DEL
            if tx_id in pending:
                pending[tx_id].append(("DEL", key))
        elif rtype == 4:  # COMMIT
            ops = pending.pop(tx_id, None)
            if ops is not None:
                for op in ops:
                    if op[0] == "PUT":
                        store[op[1]] = op[2]
                    else:
                        store.pop(op[1], None)
        elif rtype == 5:  # ABORT
            pending.pop(tx_id, None)

    return store
```""",
        "test_code": textwrap.dedent("""\
            import struct, zlib
            _HDR = struct.Struct(">2sBBIHI")
            def rec(rtype, tx_id, key="", val=b""):
                kb = key.encode("utf-8")
                body = _HDR.pack(b"WL", 1, rtype, tx_id, len(kb), len(val)) + kb + val
                return body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)

            def run_tests(sol):
                fn = sol.replay_wal
                passed, total = 0, 6
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Interleaved commit order (tx2 commits after tx1 even though tx2 wrote earlier)
                wal1 = b"".join([
                    rec(1, 1), rec(1, 2),
                    rec(2, 2, "x", b"from_tx2"),
                    rec(2, 1, "x", b"from_tx1"),
                    rec(2, 1, "y", b"1"),
                    rec(4, 1),
                    rec(4, 2),
                ])
                chk(fn(wal1) == {"x": b"from_tx2", "y": b"1"}, "t1_interleave")

                # 2. Abort + delete + uncommitted tx at EOF
                wal2 = b"".join([
                    rec(1, 10), rec(2, 10, "a", b"1"), rec(2, 10, "b", b"2"), rec(4, 10),
                    rec(1, 11), rec(3, 11, "a"), rec(2, 11, "c", b"3"), rec(5, 11),
                    rec(1, 12), rec(3, 12, "b"), rec(4, 12),
                    rec(1, 13), rec(2, 13, "a", b"uncommitted"),
                ])
                chk(fn(wal2) == {"a": b"1"}, "t2_abort_del")

                # 3. Torn tail (truncated record) stops replay, preserving earlier commits
                good = rec(1, 1) + rec(2, 1, "k", b"ok") + rec(4, 1)
                torn = rec(1, 2) + rec(2, 2, "k", b"bad") + rec(4, 2)
                chk(fn(good + torn[:-3]) == {"k": b"ok"}, "t3_torn_tail")

                # 4. Corrupted CRC stops replay immediately (does NOT skip to later records!)
                bad = bytearray(rec(1, 2) + rec(2, 2, "z", b"bad"))
                bad[-1] ^= 0xFF
                after = rec(1, 3) + rec(2, 3, "later", b"should_not_apply") + rec(4, 3)
                chk(fn(good + bytes(bad) + after) == {"k": b"ok"}, "t4_crc_stop")

                # 5. Ops outside BEGIN ignored; double BEGIN resets buffer
                wal5 = b"".join([
                    rec(2, 99, "orphan", b"no"), rec(4, 99),
                    rec(1, 5), rec(2, 5, "old", b"drop"),
                    rec(1, 5), rec(2, 5, "new", b"keep"), rec(4, 5),
                ])
                chk(fn(wal5) == {"new": b"keep"}, "t5_orphan_reset")

                # 6. Empty WAL
                chk(fn(b"") == {}, "t6_empty")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 3. Vixie Cron with DST gaps & folds
    tasks.append({
        "task_id": "sys_cron_dst",
        "track": "systems_code",
        "family": "protocol_systems",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `next_cron_runs(expr: str, start_iso: str, tz_name: str, count: int) -> list[str]` evaluating a standard 5-field Vixie cron expression (`minute hour dom month dow`) in IANA timezone `tz_name` (using `zoneinfo.ZoneInfo`).

Specification:
1. Return the next `count` firing instants strictly AFTER `start_iso` (ISO-8601 datetime string with UTC offset), formatted as `dt.isoformat()` in timezone `tz_name` (always `:00` seconds).
2. Field syntax (comma-separated items; each item is `*`, `*/s`, `a`, `a-b`, or `a-b/s`):
   - `minute`: `0..59`
   - `hour`: `0..23`
   - `dom` (day of month): `1..31`
   - `month`: `1..12`
   - `dow` (day of week): `0..7`, where BOTH `0` and `7` mean Sunday (`1`=Monday .. `6`=Saturday). Note Python's `date.weekday()` has Monday=0..Sunday=6!
3. Standard Vixie DOM/DOW rule:
   - Let `dom_star = (dom_raw == "*")` and `dow_star = (dow_raw == "*")`.
   - If BOTH `dom_star` is False AND `dow_star` is False, a date matches if EITHER its day-of-month matches `dom` OR its day-of-week matches `dow`.
   - Otherwise, BOTH `dom` and `dow` must match.
4. Standard DST rules in `tz_name`:
   - **Spring-forward gap** (nonexistent local wall time, e.g. 02:30 on 2026-03-08 in `America/New_York`): DO NOT fire; skip nonexistent wall times completely.
   - **Fall-back fold** (ambiguous local wall time occurring twice, e.g. 01:30 on 2026-11-01 in `America/New_York`): fire ONLY ONCE, at the first occurrence (`fold=0`). Note: if `start_iso` is already after the `fold=0` occurrence (for example during `fold=1` at `01:15-05:00`), then `01:30` on that date has already fired at `01:30-04:00` (`fold=0`), so it must NOT fire again at `01:30-05:00`!
5. Handle leap years (e.g. Feb 29) and invalid calendar days (e.g. Feb 30 skipped).
"""),
        "oracle_output": """```python
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo


def _parse_field(raw: str, lo: int, hi: int, is_dow: bool = False) -> set[int]:
    out: set[int] = set()
    for part in raw.split(","):
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError("step must be > 0")
        else:
            base, step = part, 1

        if base == "*":
            a, b = lo, hi
        elif "-" in base:
            a_s, b_s = base.split("-", 1)
            a, b = int(a_s), int(b_s)
        else:
            a = int(base)
            b = hi if "/" in part else a

        if a < lo or b > hi or a > b:
            raise ValueError(f"out of range: {part}")
        for v in range(a, b + 1, step):
            out.add(0 if (is_dow and v == 7) else v)
    return out


def _local_exists_first(year: int, month: int, day: int, hour: int, minute: int, tz: ZoneInfo) -> datetime | None:
    cand = datetime(year, month, day, hour, minute, 0, tzinfo=tz, fold=0)
    # Round-trip through UTC to verify wall time actually exists (not in spring-forward gap)
    rt = cand.astimezone(timezone.utc).astimezone(tz)
    if (rt.year, rt.month, rt.day, rt.hour, rt.minute) != (year, month, day, hour, minute):
        return None
    if rt.fold != 0:
        return None
    return rt


def next_cron_runs(expr: str, start_iso: str, tz_name: str, count: int) -> list[str]:
    fields = expr.strip().split()
    if len(fields) != 5:
        raise ValueError("expected 5 cron fields")
    mins = sorted(_parse_field(fields[0], 0, 59))
    hours = sorted(_parse_field(fields[1], 0, 23))
    doms = _parse_field(fields[2], 1, 31)
    months = _parse_field(fields[3], 1, 12)
    dows = _parse_field(fields[4], 0, 7, is_dow=True)
    dom_star = fields[2] == "*"
    dow_star = fields[4] == "*"

    tz = ZoneInfo(tz_name)
    start_dt = datetime.fromisoformat(start_iso)
    start_utc = start_dt.astimezone(timezone.utc)
    # Start scanning from start_dt's local date minus 1 day (safe across any UTC offset / DST fold)
    cur_date = start_dt.astimezone(tz).date() - timedelta(days=1)

    results: list[str] = []
    # Cap scan at 20 years to handle Feb 29 schedules
    for _ in range(366 * 20):
        if cur_date.month in months:
            cron_dow = (cur_date.weekday() + 1) % 7  # Sun=0, Mon=1..Sat=6
            dom_ok = cur_date.day in doms
            dow_ok = cron_dow in dows
            day_ok = (dom_ok or dow_ok) if (not dom_star and not dow_star) else (dom_ok and dow_ok)
            if day_ok:
                for h in hours:
                    for m in mins:
                        dt = _local_exists_first(cur_date.year, cur_date.month, cur_date.day, h, m, tz)
                        if dt is not None and dt.astimezone(timezone.utc) > start_utc:
                            results.append(dt.isoformat())
                            if len(results) >= count:
                                return results
        cur_date += timedelta(days=1)
    return results
```""",
        "test_code": textwrap.dedent("""\
            def run_tests(sol):
                fn = sol.next_cron_runs
                passed, total = 0, 5
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Spring forward gap in America/New_York: 2026-03-08 02:00 jumps to 03:00
                r1 = fn("30 2 * * *", "2026-03-07T02:30:00-05:00", "America/New_York", 2)
                chk(r1 == ["2026-03-09T02:30:00-04:00", "2026-03-10T02:30:00-04:00"], f"t1_spring:{r1}")

                # 2. Fall back fold: 2026-11-01 01:30 occurs twice; fire ONLY at fold=0 (-04:00)
                r2 = fn("30 1 * * *", "2026-11-01T00:45:00-04:00", "America/New_York", 2)
                chk(r2 == ["2026-11-01T01:30:00-04:00", "2026-11-02T01:30:00-05:00"], f"t2_fall_before:{r2}")

                # 3. Starting inside fold=1 (01:15-05:00) must NOT re-fire 01:30 on 2026-11-01
                r3 = fn("30 1 * * *", "2026-11-01T01:15:00-05:00", "America/New_York", 2)
                chk(r3 == ["2026-11-02T01:30:00-05:00", "2026-11-03T01:30:00-05:00"], f"t3_fall_inside:{r3}")

                # 4. Vixie DOM/DOW OR semantics + dow=7 Sunday
                # Jan 2026: Jan 15 is Thu; Sundays are Jan 4, 11, 18, 25
                r4 = fn("0 9 15 1 7", "2026-01-10T00:00:00+00:00", "UTC", 3)
                chk(r4 == ["2026-01-11T09:00:00+00:00", "2026-01-15T09:00:00+00:00", "2026-01-18T09:00:00+00:00"], f"t4_vixie_or:{r4}")

                # 5. Leap year Feb 29 (2028 is leap, 2026/2027 are not)
                r5 = fn("15 12 29 2 *", "2026-01-01T00:00:00+00:00", "UTC", 2)
                chk(r5 == ["2028-02-29T12:15:00+00:00", "2032-02-29T12:15:00+00:00"], f"t5_leap:{r5}")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 4. Backtracking SemVer DAG resolver
    tasks.append({
        "task_id": "sys_semver_dag",
        "track": "systems_code",
        "family": "protocol_systems",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `resolve_dependencies(packages: dict[str, dict[str, dict[str, str]]], roots: dict[str, str]) -> dict[str, str]`.

Specification:
- `packages[name][ver_str]` maps each available version `"MAJOR.MINOR.PATCH"` to its dependency map `{dep_name: constraint_str}`.
- `roots` maps root package names to constraint strings.
- Constraint syntax: comma-separated clauses (logical AND), whitespace around clauses allowed. Each clause is one of:
  - `=X.Y.Z`, `>=X.Y.Z`, `<=X.Y.Z`, `>X.Y.Z`, `<X.Y.Z`
  - `^X.Y.Z` (caret): if `X > 0`: `[X.Y.Z, (X+1).0.0)`; if `X == 0 and Y > 0`: `[0.Y.Z, 0.(Y+1).0)`; if `X == 0 and Y == 0`: `[0.0.Z, 0.0.(Z+1))`.
  - `~X.Y.Z` (tilde): `[X.Y.Z, X.(Y+1).0)`.
- Every transitively required package must be assigned exactly one version satisfying ALL constraints imposed on it (by `roots` and by the selected versions of all other selected packages).
- Returned dict must contain ONLY packages transitively reachable from `roots`.
- Dependency cycles (e.g. A -> B -> A) are VALID if compatible versions exist.
- Deterministic tie-breaking: resolve unresolved needed packages in alphabetical order of package name, trying candidate versions from highest SemVer to lowest, backtracking cleanly whenever a conflict arises.
- If no valid assignment exists (including missing package names), raise `ValueError`.
"""),
        "oracle_output": """```python
def _parse_ver(v: str) -> tuple[int, int, int]:
    parts = v.strip().split(".")
    if len(parts) != 3:
        raise ValueError(f"invalid semver: {v}")
    return (int(parts[0]), int(parts[1]), int(parts[2]))


def _satisfies(ver: tuple[int, int, int], constraint: str) -> bool:
    for raw_clause in constraint.split(","):
        c = raw_clause.strip()
        if not c:
            continue
        if c.startswith(">="):
            if not (ver >= _parse_ver(c[2:])):
                return False
        elif c.startswith("<="):
            if not (ver <= _parse_ver(c[2:])):
                return False
        elif c.startswith(">"):
            if not (ver > _parse_ver(c[1:])):
                return False
        elif c.startswith("<"):
            if not (ver < _parse_ver(c[1:])):
                return False
        elif c.startswith("="):
            if not (ver == _parse_ver(c[1:])):
                return False
        elif c.startswith("^"):
            base = _parse_ver(c[1:])
            if base[0] > 0:
                hi = (base[0] + 1, 0, 0)
            elif base[1] > 0:
                hi = (0, base[1] + 1, 0)
            else:
                hi = (0, 0, base[2] + 1)
            if not (base <= ver < hi):
                return False
        elif c.startswith("~"):
            base = _parse_ver(c[1:])
            hi = (base[0], base[1] + 1, 0)
            if not (base <= ver < hi):
                return False
        else:
            if ver != _parse_ver(c):
                return False
    return True


def resolve_dependencies(
    packages: dict[str, dict[str, dict[str, str]]],
    roots: dict[str, str],
) -> dict[str, str]:
    sorted_vers: dict[str, list[tuple[tuple[int, int, int], str]]] = {}
    for name, vmap in packages.items():
        sorted_vers[name] = sorted(((_parse_ver(vs), vs) for vs in vmap), reverse=True)

    def backtrack(assigned: dict[str, tuple[tuple[int, int, int], str]], constraints: dict[str, list[str]]) -> dict[str, str] | None:
        unresolved = sorted(p for p in constraints if p not in assigned)
        if not unresolved:
            return {k: v[1] for k, v in assigned.items()}
        pkg = unresolved[0]
        if pkg not in sorted_vers:
            return None
        req_list = constraints[pkg]
        for v_tup, v_str in sorted_vers[pkg]:
            if not all(_satisfies(v_tup, c) for c in req_list):
                continue
            deps = packages[pkg][v_str]
            # Check compatibility against already-assigned dependencies
            ok = True
            for d_name, d_con in deps.items():
                if d_name in assigned and not _satisfies(assigned[d_name][0], d_con):
                    ok = False
                    break
            if not ok:
                continue
            new_assigned = dict(assigned)
            new_assigned[pkg] = (v_tup, v_str)
            new_constraints = {k: list(v) for k, v in constraints.items()}
            for d_name, d_con in deps.items():
                new_constraints.setdefault(d_name, []).append(d_con)
            res = backtrack(new_assigned, new_constraints)
            if res is not None:
                return res
        return None

    init_constraints = {k: [v] for k, v in roots.items()}
    ans = backtrack({}, init_constraints)
    if ans is None:
        raise ValueError("unsatisfiable dependency constraints")
    return ans
```""",
        "test_code": textwrap.dedent("""\
            def run_tests(sol):
                fn = sol.resolve_dependencies
                passed, total = 0, 5
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Backtracking diamond conflict (highest A=2.0.0 forces C>=2.0.0 which clashes with B)
                pkgs1 = {
                    "a": {"2.0.0": {"c": "^2.0.0"}, "1.5.0": {"c": "^1.0.0"}},
                    "b": {"1.0.0": {"c": "~1.2.0"}},
                    "c": {"2.1.0": {}, "1.2.4": {}, "1.3.0": {}},
                    "unused": {"9.9.9": {}},
                }
                chk(fn(pkgs1, {"a": ">=1.0.0", "b": "^1.0.0"}) == {"a": "1.5.0", "b": "1.0.0", "c": "1.2.4"}, "t1_backtrack")

                # 2. Valid cycle A <-> B
                pkgs2 = {
                    "a": {"1.1.0": {"b": "^0.2.0"}, "1.0.0": {"b": "^0.1.0"}},
                    "b": {"0.2.5": {"a": ">=1.2.0"}, "0.2.1": {"a": "^1.0.0"}, "0.1.9": {"a": "^1.0.0"}},
                }
                chk(fn(pkgs2, {"a": "^1.0.0"}) == {"a": "1.1.0", "b": "0.2.1"}, "t2_cycle")

                # 3. Caret 0.0.x strict rule
                pkgs3 = {"z": {"0.0.3": {}, "0.0.4": {}, "0.1.0": {}}}
                chk(fn(pkgs3, {"z": "^0.0.3"}) == {"z": "0.0.3"}, "t3_caret_00x")

                # 4. Compound comma constraints
                pkgs4 = {"x": {"1.2.0": {}, "1.5.0": {}, "2.0.0": {}}}
                chk(fn(pkgs4, {"x": ">=1.2.0, <2.0.0, <=1.5.0"}) == {"x": "1.5.0"}, "t4_compound")

                # 5. Unsatisfiable raises ValueError
                try:
                    fn(pkgs1, {"a": "=2.0.0", "b": "=1.0.0"})
                    errs.append("t5_unsat: did not raise")
                except ValueError:
                    passed += 1
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 5. Multi-level LSM compaction with range tombstones
    tasks.append({
        "task_id": "sys_lsm_compact",
        "track": "systems_code",
        "family": "protocol_systems",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `compact_lsm(levels: list[list[tuple]], is_bottommost: bool) -> list[tuple]` performing LSM-tree compaction with sequence numbers, point puts, point tombstones, and half-open range tombstones `[start_key, end_key)`.

Input:
- `levels`: list of runs; each run is a list of tuples of three possible forms:
  - `("PUT", key: str, seq: int, value: str)`
  - `("DEL", key: str, seq: int)`
  - `("RANGE_DEL", start_key: str, end_key: str, seq: int)` with `start_key < end_key`
- Sequence numbers `seq` are strictly unique positive integers across all records (larger `seq` = newer write).

Compaction Rules:
1. A point record (`PUT` or `DEL`) at `key` with sequence `s` is deleted/shadowed if there exists ANY `RANGE_DEL(a, b, sr)` such that `a <= key < b` AND `sr > s`.
2. Among surviving point records for the same `key`, keep ONLY the single record with the maximum `seq`. (Note: a `PUT` with `seq > sr` survives a `RANGE_DEL(a, b, sr)`!)
3. If `is_bottommost` is `True`:
   - Drop ALL `DEL` and ALL `RANGE_DEL` records. Return only surviving `PUT` records sorted by `key` ascending.
4. If `is_bottommost` is `False`:
   - Keep surviving point `PUT` and `DEL` records (sorted by `key` ascending).
   - Fragment and coalesce all `RANGE_DEL` intervals into minimal disjoint non-empty intervals `[x, y)` where each interval carries the MAXIMUM `seq` of all `RANGE_DEL`s covering `[x, y)`, and merge adjacent fragments `[x, y, s]` and `[y, z, s]` that share the exact same `seq`.
   - Return `[all surviving point records sorted by key asc] + [all coalesced RANGE_DEL fragments sorted by (start_key, end_key) asc]`.
"""),
        "oracle_output": """```python
def compact_lsm(levels: list[list[tuple]], is_bottommost: bool) -> list[tuple]:
    points: dict[str, tuple] = {}
    rtombs: list[tuple[str, str, int]] = []

    for run in levels:
        for rec in run:
            kind = rec[0]
            if kind in ("PUT", "DEL"):
                key, seq = rec[1], rec[2]
                prev = points.get(key)
                if prev is None or seq > prev[2]:
                    points[key] = rec
            elif kind == "RANGE_DEL":
                a, b, seq = rec[1], rec[2], rec[3]
                if a < b:
                    rtombs.append((a, b, seq))

    # Filter points shadowed by a strictly newer range tombstone
    surviving_points: list[tuple] = []
    for key in sorted(points):
        rec = points[key]
        seq = rec[2]
        shadowed = any(a <= key < b and sr > seq for a, b, sr in rtombs)
        if shadowed:
            continue
        if is_bottommost and rec[0] == "DEL":
            continue
        surviving_points.append(rec)

    if is_bottommost or not rtombs:
        return surviving_points

    # Fragment & coalesce range tombstones via coordinate compression over endpoints
    endpoints = sorted({x for a, b, _ in rtombs for x in (a, b)})
    frags: list[tuple[str, str, str, int]] = []
    for i in range(len(endpoints) - 1):
        x, y = endpoints[i], endpoints[i + 1]
        max_seq = -1
        for a, b, sr in rtombs:
            if a <= x and y <= b and sr > max_seq:
                max_seq = sr
        if max_seq >= 0:
            if frags and frags[-1][2] == x and frags[-1][3] == max_seq:
                prev = frags[-1]
                frags[-1] = ("RANGE_DEL", prev[1], y, max_seq)
            else:
                frags.append(("RANGE_DEL", x, y, max_seq))

    return surviving_points + frags
```""",
        "test_code": textwrap.dedent("""\
            def run_tests(sol):
                fn = sol.compact_lsm
                passed, total = 0, 5
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                levels = [
                    [("PUT", "b", 10, "v10"), ("RANGE_DEL", "a", "d", 8), ("PUT", "e", 12, "ve")],
                    [("PUT", "a", 5, "va"), ("PUT", "c", 6, "vc"), ("DEL", "d", 9), ("RANGE_DEL", "b", "f", 4)],
                ]
                # 1. Bottommost: a(5) shadowed by [a,d,8]; b(10) > 8 survives; c(6) shadowed; d(DEL) dropped; e(12)>4 survives
                r1 = fn(levels, True)
                chk(r1 == [("PUT", "b", 10, "v10"), ("PUT", "e", 12, "ve")], f"t1_bottom:{r1}")

                # 2. Non-bottommost: keeps DEL(d,9) (half-open [a,d) excludes d, and 9>4) + coalesced fragments [a,d,8] and [d,f,4]
                r2 = fn(levels, False)
                exp2 = [
                    ("PUT", "b", 10, "v10"),
                    ("DEL", "d", 9),
                    ("PUT", "e", 12, "ve"),
                    ("RANGE_DEL", "a", "d", 8),
                    ("RANGE_DEL", "d", "f", 4),
                ]
                chk(r2 == exp2, f"t2_nonbottom:{r2}")

                # 3. Adjacent equal-seq range tombstones merge; higher seq splits middle
                levels3 = [
                    [("RANGE_DEL", "a", "z", 5)],
                    [("RANGE_DEL", "d", "m", 9), ("RANGE_DEL", "m", "p", 5)],
                ]
                r3 = fn(levels3, False)
                chk(r3 == [("RANGE_DEL", "a", "d", 5), ("RANGE_DEL", "d", "m", 9), ("RANGE_DEL", "m", "z", 5)], f"t3_split:{r3}")

                # 4. Point DEL shadowed by newer RANGE_DEL must be dropped even when is_bottommost=False
                levels4 = [[("DEL", "k", 3), ("RANGE_DEL", "j", "m", 7)]]
                chk(fn(levels4, False) == [("RANGE_DEL", "j", "m", 7)], "t4_del_shadowed")

                # 5. Half-open boundary: end_key is NOT deleted
                levels5 = [[("PUT", "d", 2, "keep"), ("RANGE_DEL", "a", "d", 10)]]
                chk(fn(levels5, True) == [("PUT", "d", 2, "keep")], "t5_half_open")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 6. Strict Unified Diff Applier
    tasks.append({
        "task_id": "sys_unified_diff",
        "track": "systems_code",
        "family": "protocol_systems",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `apply_unified_diff(original: str, patch_text: str) -> str` to apply a unified diff strictly (LF `\\n` line endings).

Specification:
1. Ignore optional header lines (`--- ...`, `+++ ...`) before the first `@@` hunk header.
2. Parse hunk headers of the form `@@ -old_start[,old_count] +new_start[,new_count] @@[ optional text]`. If `,count` is omitted, count defaults to `1`.
3. Inside a hunk, lines start with:
   - `' '` (context line: must match the next line of `original`)
   - `'-'` (deleted line: must match the next line of `original`)
   - `'+'` (added line)
   - `'\\ No newline at end of file'` (applies to the immediately preceding `' '`, `'-'`, or `'+'` line, indicating that line does NOT have a trailing `'\\n'`).
4. Special case for zero-line hunks: when `old_count == 0` (pure insertion), `old_start` is the 1-based line AFTER which to insert (`old_start == 0` means insert at the very beginning of the file).
5. Strict validation (raise `ValueError` on ANY failure):
   - Context or deleted line content (or its trailing newline presence) does not exactly match `original` at the specified line position.
   - Number of old lines (`' '` + `'-'`) != `old_count`, or number of new lines (`' '` + `'+'`) != `new_count`.
   - Overlapping or out-of-order hunks, or hunk starts beyond the end of `original`, or no hunks present.
6. Preserve exact trailing-newline semantics of both untouched lines and patched lines!
"""),
        "oracle_output": """```python
import re

_HUNK_RE = re.compile(r"^@@ -(\\d+)(?:,(\\d+))? \\+(\\d+)(?:,(\\d+))? @@")


def apply_unified_diff(original: str, patch_text: str) -> str:
    orig_lines = original.splitlines(keepends=True)
    patch_lines = patch_text.splitlines()

    # Parse hunks
    i = 0
    n = len(patch_lines)
    while i < n and not patch_lines[i].startswith("@@"):
        i += 1
    if i >= n:
        raise ValueError("no hunks found in patch")

    hunks = []
    while i < n:
        m = _HUNK_RE.match(patch_lines[i])
        if not m:
            raise ValueError(f"invalid hunk header: {patch_lines[i]!r}")
        old_start = int(m.group(1))
        old_count = int(m.group(2)) if m.group(2) is not None else 1
        new_start = int(m.group(3))
        new_count = int(m.group(4)) if m.group(4) is not None else 1
        i += 1

        ops: list[list] = []  # [tag, text_with_nl]
        while i < n and not patch_lines[i].startswith("@@"):
            ln = patch_lines[i]
            if ln.startswith("\\ No newline at end of file"):
                if not ops:
                    raise ValueError("stray no-newline marker")
                if ops[-1][1].endswith("\\n"):
                    ops[-1][1] = ops[-1][1][:-1]
                i += 1
                continue
            if not ln:
                raise ValueError("malformed empty line inside hunk")
            tag = ln[0]
            if tag not in (" ", "-", "+"):
                raise ValueError(f"invalid hunk line prefix: {tag!r}")
            ops.append([tag, ln[1:] + "\\n"])
            i += 1

        got_old = sum(1 for t, _ in ops if t in (" ", "-"))
        got_new = sum(1 for t, _ in ops if t in (" ", "+"))
        if got_old != old_count or got_new != new_count:
            raise ValueError(f"hunk line count mismatch: old {got_old}/{old_count}, new {got_new}/{new_count}")
        hunks.append((old_start, old_count, new_start, new_count, ops))

    out: list[str] = []
    cursor = 0  # 0-based index in orig_lines
    for old_start, old_count, _ns, _nc, ops in hunks:
        target_idx = old_start if old_count == 0 else (old_start - 1)
        if target_idx < cursor or target_idx > len(orig_lines):
            raise ValueError(f"invalid hunk position {target_idx} vs cursor {cursor}, len {len(orig_lines)}")
        out.extend(orig_lines[cursor:target_idx])
        cursor = target_idx
        for tag, line_val in ops:
            if tag == " ":
                if cursor >= len(orig_lines) or orig_lines[cursor] != line_val:
                    raise ValueError(f"context mismatch at line {cursor + 1}")
                out.append(line_val)
                cursor += 1
            elif tag == "-":
                if cursor >= len(orig_lines) or orig_lines[cursor] != line_val:
                    raise ValueError(f"delete mismatch at line {cursor + 1}")
                cursor += 1
            elif tag == "+":
                out.append(line_val)

    out.extend(orig_lines[cursor:])
    return "".join(out)
```""",
        "test_code": textwrap.dedent("""\
            def run_tests(sol):
                fn = sol.apply_unified_diff
                passed, total = 0, 6
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Multi-hunk edit
                orig1 = "a\\nb\\nc\\nd\\ne\\nf\\n"
                p1 = "--- a\\n+++ b\\n@@ -1,3 +1,3 @@\\n a\\n-b\\n+B\\n c\\n@@ -5,2 +5,3 @@\\n e\\n f\\n+g\\n"
                chk(fn(orig1, p1) == "a\\nB\\nc\\nd\\ne\\nf\\ng\\n", "t1_multi")

                # 2. Remove trailing newline using marker
                orig2 = "line1\\nline2\\n"
                p2 = "@@ -1,2 +1,2 @@\\n line1\\n-line2\\n+line2\\n\\\\ No newline at end of file\\n"
                chk(fn(orig2, p2) == "line1\\nline2", "t2_drop_nl")

                # 3. Add trailing newline when original lacked one
                orig3 = "line1\\nline2"
                p3 = "@@ -1,2 +1,2 @@\\n line1\\n-line2\\n\\\\ No newline at end of file\\n+line2\\n"
                chk(fn(orig3, p3) == "line1\\nline2\\n", "t3_add_nl")

                # 4. Zero-context pure insertion at start of empty file
                p4 = "@@ -0,0 +1,2 @@\\n+hello\\n+world\\n"
                chk(fn("", p4) == "hello\\nworld\\n", "t4_empty_insert")

                # 5. Zero-context insertion after line 2
                p5 = "@@ -2,0 +3,1 @@\\n+inserted\\n"
                chk(fn("x\\ny\\nz\\n", p5) == "x\\ny\\ninserted\\nz\\n", "t5_mid_insert")

                # 6. Context mismatch raises ValueError
                try:
                    fn("a\\nb\\n", "@@ -1,2 +1,2 @@\\n a\\n-WRONG\\n+B\\n")
                    errs.append("t6_mismatch: did not raise")
                except ValueError:
                    passed += 1
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 7. RFC 1035 Binary DNS Packet Decoder
    tasks.append({
        "task_id": "sys_dns_packet",
        "track": "systems_code",
        "family": "protocol_systems",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `parse_dns_packet(raw: bytes) -> dict` strictly decoding an RFC 1035 binary DNS message with pointer decompression and loop/bounds protection.

Specification:
1. Header (12 bytes, big-endian `>HHHHHH`):
   Return `"header"` dict with keys:
   - `id` (int), `qr` (bool, bit 15 of flags), `opcode` (int, bits 14..11), `aa` (bool, bit 10), `tc` (bool, bit 9), `rd` (bool, bit 8), `ra` (bool, bit 7), `rcode` (int, bits 3..0), `qdcount`, `ancount`, `nscount`, `arcount` (ints).
2. Domain Name Decoding:
   - Sequence of labels; length byte `0` ends the name.
   - If top 2 bits are `11` (`b & 0xC0 == 0xC0`), it's a 2-byte compression pointer: `offset = ((b & 0x3F) << 8) | next_byte`. Follow pointers arbitrarily (chained pointers allowed), advancing the main packet cursor ONLY past the first pointer (2 bytes).
   - If top 2 bits are `01` or `10` -> raise `ValueError`.
   - Reject out-of-bounds offsets, self-pointers, ANY pointer loop (`offset` already visited while decoding this name), or truncated labels (`ValueError`).
   - Reject total uncompressed wire length > 255 bytes (`ValueError`).
   - Decode ASCII labels lowercased, joined by `"."` (root domain = `""`).
3. Questions (`qdcount` entries): list of `{"name": str, "qtype": int, "qclass": int}`.
4. Resource Records (`answers`, `authorities`, `additionals` matching `ancount`, `nscount`, `arcount`):
   Each RR has `name`, `rtype` (uint16), `rclass` (uint16), `ttl` (uint32), `rdlength` (uint16), and `rdlength` bytes of `rdata` (must fit within packet and match exact parsed length where applicable!).
   Decode `rdata` by `rtype`:
   - `1` (A): 4 bytes -> IPv4 dotted string (`str(ipaddress.IPv4Address(...))`), else `ValueError`
   - `2` (NS) or `5` (CNAME): decompressed domain name string (must consume exact `rdlength` bytes)
   - `15` (MX): uint16 `preference` + decompressed `exchange` name -> `{"preference": int, "exchange": str}` (must consume exact `rdlength` bytes)
   - `16` (TXT): sequence of 1-byte length-prefixed character strings covering exact `rdlength` bytes -> `list[str]` (decoded UTF-8 / latin-1)
   - `28` (AAAA): 16 bytes -> canonical RFC 5952 IPv6 string (`str(ipaddress.IPv6Address(...))`), else `ValueError`
   - Any other `rtype`: lowercase hex string (`rdata_bytes.hex()`).
5. Return `{"header": ..., "questions": [...], "answers": [...], "authorities": [...], "additionals": [...]}`.
"""),
        "oracle_output": """```python
import ipaddress
import struct


def _decode_name(data: bytes, offset: int) -> tuple[str, int]:
    n = len(data)
    labels: list[str] = []
    visited: set[int] = set()
    cur = offset
    next_offset: int | None = None
    wire_len = 0

    while True:
        if cur >= n:
            raise ValueError("truncated domain name")
        if cur in visited:
            raise ValueError("DNS compression pointer loop")
        visited.add(cur)
        length = data[cur]
        tag = length & 0xC0
        if length == 0:
            wire_len += 1
            if wire_len > 255:
                raise ValueError("domain name exceeds 255 wire bytes")
            if next_offset is None:
                next_offset = cur + 1
            break
        elif tag == 0xC0:
            if cur + 1 >= n:
                raise ValueError("truncated compression pointer")
            ptr = ((length & 0x3F) << 8) | data[cur + 1]
            if ptr >= n:
                raise ValueError("out-of-bounds compression pointer")
            if next_offset is None:
                next_offset = cur + 2
            cur = ptr
        elif tag == 0x00:
            end = cur + 1 + length
            if end > n:
                raise ValueError("truncated label")
            wire_len += 1 + length
            if wire_len > 255:
                raise ValueError("domain name exceeds 255 wire bytes")
            labels.append(data[cur + 1 : end].decode("ascii").lower())
            cur = end
        else:
            raise ValueError(f"invalid label flag bits: {length:#x}")

    return ".".join(labels), next_offset


def _parse_rrs(data: bytes, pos: int, count: int) -> tuple[list[dict], int]:
    n = len(data)
    rrs: list[dict] = []
    for _ in range(count):
        name, pos = _decode_name(data, pos)
        if pos + 10 > n:
            raise ValueError("truncated RR header")
        rtype, rclass, ttl, rdlen = struct.unpack_from(">HHIH", data, pos)
        pos += 10
        rd_end = pos + rdlen
        if rd_end > n:
            raise ValueError("truncated RR rdata")
        if rtype == 1:
            if rdlen != 4:
                raise ValueError("A record must be 4 bytes")
            rdata = str(ipaddress.IPv4Address(data[pos:rd_end]))
        elif rtype in (2, 5):
            rdata, consumed_end = _decode_name(data, pos)
            if consumed_end != rd_end:
                raise ValueError("NS/CNAME rdata length mismatch")
        elif rtype == 15:
            if rdlen < 3:
                raise ValueError("MX rdata too short")
            pref = struct.unpack_from(">H", data, pos)[0]
            exch, consumed_end = _decode_name(data, pos + 2)
            if consumed_end != rd_end:
                raise ValueError("MX rdata length mismatch")
            rdata = {"preference": pref, "exchange": exch}
        elif rtype == 16:
            p = pos
            strs: list[str] = []
            while p < rd_end:
                slen = data[p]
                p += 1
                if p + slen > rd_end:
                    raise ValueError("truncated TXT string")
                strs.append(data[p : p + slen].decode("latin-1"))
                p += slen
            rdata = strs
        elif rtype == 28:
            if rdlen != 16:
                raise ValueError("AAAA record must be 16 bytes")
            rdata = str(ipaddress.IPv6Address(data[pos:rd_end]))
        else:
            rdata = data[pos:rd_end].hex()
        rrs.append({"name": name, "rtype": rtype, "rclass": rclass, "ttl": ttl, "rdata": rdata})
        pos = rd_end
    return rrs, pos


def parse_dns_packet(raw: bytes) -> dict:
    data = bytes(raw)
    if len(data) < 12:
        raise ValueError("packet shorter than 12-byte DNS header")
    txid, flags, qd, an, ns, ar = struct.unpack_from(">HHHHHH", data, 0)
    header = {
        "id": txid,
        "qr": bool((flags >> 15) & 1),
        "opcode": (flags >> 11) & 0xF,
        "aa": bool((flags >> 10) & 1),
        "tc": bool((flags >> 9) & 1),
        "rd": bool((flags >> 8) & 1),
        "ra": bool((flags >> 7) & 1),
        "rcode": flags & 0xF,
        "qdcount": qd,
        "ancount": an,
        "nscount": ns,
        "arcount": ar,
    }
    pos = 12
    questions = []
    for _ in range(qd):
        name, pos = _decode_name(data, pos)
        if pos + 4 > len(data):
            raise ValueError("truncated question")
        qtype, qclass = struct.unpack_from(">HH", data, pos)
        pos += 4
        questions.append({"name": name, "qtype": qtype, "qclass": qclass})

    answers, pos = _parse_rrs(data, pos, an)
    authorities, pos = _parse_rrs(data, pos, ns)
    additionals, pos = _parse_rrs(data, pos, ar)
    return {
        "header": header,
        "questions": questions,
        "answers": answers,
        "authorities": authorities,
        "additionals": additionals,
    }
```""",
        "test_code": textwrap.dedent("""\
            import ipaddress, struct

            def run_tests(sol):
                fn = sol.parse_dns_packet
                passed, total = 0, 5
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # Build realistic response with chained compression pointers, A, CNAME, MX, TXT, AAAA
                # Header: id=0x1234, qr=1, rd=1, ra=1 -> flags=0x8180, qd=1, an=5, ns=0, ar=0
                pkt = bytearray(struct.pack(">HHHHHH", 0x1234, 0x8180, 1, 5, 0, 0))
                # QNAME at offset 12: www.Example.COM
                q_off = len(pkt)
                pkt += b"\\x03www\\x07Example\\x03COM\\x00" + struct.pack(">HH", 1, 1)
                # Offset of "Example.COM" is q_off + 4 = 16
                ex_off = q_off + 4
                # Answer 1: CNAME www.example.com (ptr to 12) -> app.example.com (ptr to 16)
                cname_rdata = b"\\x03app" + struct.pack(">H", 0xC000 | ex_off)
                cname_target_off = len(pkt) + 2 + 10  # inside rdata
                pkt += struct.pack(">HHHIH", 0xC000 | q_off, 5, 1, 300, len(cname_rdata)) + cname_rdata
                # Answer 2: A for app.example.com (chained ptr to cname_target_off!) -> 93.184.216.34
                pkt += struct.pack(">HHHIH", 0xC000 | cname_target_off, 1, 1, 60, 4) + bytes([93, 184, 216, 34])
                # Answer 3: MX for example.com -> pref=10, mail.example.com
                mx_rdata = struct.pack(">H", 10) + b"\\x04mail" + struct.pack(">H", 0xC000 | ex_off)
                pkt += struct.pack(">HHHIH", 0xC000 | ex_off, 15, 1, 120, len(mx_rdata)) + mx_rdata
                # Answer 4: TXT with two strings
                txt_rdata = b"\\x05v=spf\\x041234"
                pkt += struct.pack(">HHHIH", 0xC000 | ex_off, 16, 1, 120, len(txt_rdata)) + txt_rdata
                # Answer 5: AAAA
                v6 = ipaddress.IPv6Address("2001:db8::1").packed
                pkt += struct.pack(">HHHIH", 0xC000 | cname_target_off, 28, 1, 60, 16) + v6

                res = fn(bytes(pkt))
                chk(res["header"]["id"] == 0x1234 and res["header"]["qr"] is True and res["header"]["rd"] is True, "t1_hdr")
                chk(res["questions"] == [{"name": "www.example.com", "qtype": 1, "qclass": 1}], "t2_q")
                ans = res["answers"]
                chk(
                    ans[0]["rdata"] == "app.example.com"
                    and ans[1]["name"] == "app.example.com" and ans[1]["rdata"] == "93.184.216.34"
                    and ans[2]["rdata"] == {"preference": 10, "exchange": "mail.example.com"}
                    and ans[3]["rdata"] == ["v=spf", "1234"]
                    and ans[4]["rdata"] == "2001:db8::1",
                    f"t3_ans:{ans}",
                )

                # 4. Self-pointer loop rejection
                loop_pkt = struct.pack(">HHHHHH", 1, 0, 1, 0, 0, 0) + struct.pack(">H", 0xC00C) + struct.pack(">HH", 1, 1)
                try:
                    fn(loop_pkt)
                    errs.append("t4_loop: did not raise")
                except ValueError:
                    passed += 1

                # 5. Mutual 2-node pointer cycle rejection
                cyc_pkt = struct.pack(">HHHHHH", 1, 0, 1, 0, 0, 0) + struct.pack(">HH", 0xC00E, 0xC00C) + struct.pack(">HH", 1, 1)
                try:
                    fn(cyc_pkt)
                    errs.append("t5_cycle: did not raise")
                except ValueError:
                    passed += 1
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 8. Dual-layer exact rational atomic rate limiter
    tasks.append({
        "task_id": "sys_rate_limiter",
        "track": "systems_code",
        "family": "protocol_systems",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `simulate_rate_limiter(events: list[dict], config: dict) -> list[dict]` combining a per-tenant Token Bucket and a global Sliding Window Log with exact integer/rational arithmetic (ZERO floating-point error!) and atomic all-or-nothing admission.

Configuration (`config` dict, all positive ints):
- `bucket_cap`: per-tenant maximum token capacity (every tenant starts FULL at `bucket_cap` at `t_ms = 0`).
- `refill_num`, `refill_den`: per-tenant exact continuous refill rate `Fraction(refill_num, refill_den)` tokens per millisecond.
- `window_ms`: global sliding window duration in milliseconds.
- `global_max_cost`: maximum total admitted cost across ALL tenants inside `(t_ms - window_ms, t_ms]`.

Input `events`: list of `{"id": str, "t_ms": int, "tenant": str, "cost": int}` sorted in non-decreasing `t_ms` order (`t_ms >= 0`, `cost >= 1`).

Rules for each event at `t_ms`:
1. Tenant bucket refill: update tenant's tokens to `min(Fraction(bucket_cap), prev_tokens + Fraction(refill_num, refill_den) * (t_ms - prev_t_ms))`.
2. Global sliding window eviction: remove all previously admitted log entries with `entry_t_ms <= t_ms - window_ms`. Let `global_used` be the sum of costs of remaining active entries.
3. **Atomic Admission**:
   - Event is ALLOWED iff `tenant_tokens >= cost` AND `global_used + cost <= global_max_cost`.
   - If ALLOWED: deduct `cost` from tenant's bucket, record `(t_ms, cost)` in global log, and emit `{"id": id, "allowed": True, "retry_after_ms": 0}`.
   - If REJECTED: mutate NEITHER the tenant's token count (beyond advancing refill time) NOR the global log! Compute exact `retry_after_ms: int`:
     - If `cost > bucket_cap` or `cost > global_max_cost`: `retry_after_ms = -1`.
     - Otherwise, `retry_after_ms` is the smallest integer `delta >= 1` such that at `t_future = t_ms + delta` (assuming no other requests arrive):
       (a) `tenant_tokens + Fraction(refill_num, refill_den) * delta >= cost` AND
       (b) the sum of active global log entries with `entry_t_ms > t_future - window_ms` plus `cost <= global_max_cost`.
     - Emit `{"id": id, "allowed": False, "retry_after_ms": retry_after_ms}`.
"""),
        "oracle_output": """```python
from collections import deque
from fractions import Fraction
import math


def simulate_rate_limiter(events: list[dict], config: dict) -> list[dict]:
    cap = Fraction(int(config["bucket_cap"]))
    rate = Fraction(int(config["refill_num"]), int(config["refill_den"]))
    window_ms = int(config["window_ms"])
    gmax = int(config["global_max_cost"])

    # tenant -> (tokens: Fraction, last_t_ms: int)
    buckets: dict[str, tuple[Fraction, int]] = {}
    glog: deque[tuple[int, int]] = deque()
    gused = 0
    out: list[dict] = []

    for ev in events:
        eid = ev["id"]
        t = int(ev["t_ms"])
        ten = ev["tenant"]
        cost = int(ev["cost"])

        # Refill tenant bucket
        if ten not in buckets:
            tokens = cap
        else:
            prev_tok, prev_t = buckets[ten]
            tokens = min(cap, prev_tok + rate * (t - prev_t))
        buckets[ten] = (tokens, t)

        # Evict expired global entries (<= t - window_ms)
        cutoff = t - window_ms
        while glog and glog[0][0] <= cutoff:
            _, old_c = glog.popleft()
            gused -= old_c

        if tokens >= cost and gused + cost <= gmax:
            buckets[ten] = (tokens - cost, t)
            glog.append((t, cost))
            gused += cost
            out.append({"id": eid, "allowed": True, "retry_after_ms": 0})
        else:
            if cost > int(cap) or cost > gmax:
                retry = -1
            else:
                # Bucket wait time
                if tokens >= cost:
                    d_bucket = 0
                else:
                    deficit = cost - tokens
                    # ceil(deficit / rate)
                    need = deficit / rate
                    d_bucket = math.ceil(need)

                # Global window wait time: find earliest expiration freeing enough capacity
                if gused + cost <= gmax:
                    d_global = 0
                else:
                    need_free = (gused + cost) - gmax
                    freed = 0
                    d_global = 0
                    for entry_t, entry_c in glog:
                        freed += entry_c
                        if freed >= need_free:
                            # Entry expires at t_future when entry_t <= t_future - window_ms -> t_future >= entry_t + window_ms
                            d_global = max(1, (entry_t + window_ms) - t)
                            break
                retry = max(1, d_bucket, d_global)
            out.append({"id": eid, "allowed": False, "retry_after_ms": int(retry)})

    return out
```""",
        "test_code": textwrap.dedent("""\
            def run_tests(sol):
                fn = sol.simulate_rate_limiter
                passed, total = 0, 5
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                cfg = {"bucket_cap": 10, "refill_num": 1, "refill_den": 3, "window_ms": 100, "global_max_cost": 12}
                # 1. Atomic rejection when global blocks (tenant bucket MUST NOT be deducted!)
                evs1 = [
                    {"id": "e1", "t_ms": 0, "tenant": "A", "cost": 8},   # allowed; A=2, gused=8
                    {"id": "e2", "t_ms": 10, "tenant": "B", "cost": 6},  # B=10>=6, gused=8+6=14>12 -> REJECT! need free 2 -> e1 expires at 100 -> delta=90; B stays 10!
                    {"id": "e3", "t_ms": 10, "tenant": "B", "cost": 4},  # allowed because e2 didn't deduct B or add to glog! B=6, gused=12
                ]
                r1 = fn(evs1, cfg)
                chk(
                    r1 == [
                        {"id": "e1", "allowed": True, "retry_after_ms": 0},
                        {"id": "e2", "allowed": False, "retry_after_ms": 90},
                        {"id": "e3", "allowed": True, "retry_after_ms": 0},
                    ],
                    f"t1_atomic:{r1}",
                )

                # 2. Exact rational refill ceiling (1/3 tok/ms): A has 2 tok at t=0, asks for 5 at t=1 -> has 2+1/3=7/3, deficit 8/3 -> ceil((8/3)/(1/3))=8 ms
                evs2 = [
                    {"id": "a1", "t_ms": 0, "tenant": "A", "cost": 8},
                    {"id": "a2", "t_ms": 1, "tenant": "A", "cost": 5}, # bucket needs 8ms; global needs e1@0 to expire (99ms)! max(8,99)=99
                ]
                r2 = fn(evs2, cfg)
                chk(r2[1] == {"id": "a2", "allowed": False, "retry_after_ms": 99}, f"t2_coupled:{r2}")

                # 3. Bucket-only rejection exact rational ceil
                cfg3 = {"bucket_cap": 10, "refill_num": 1, "refill_den": 3, "window_ms": 100, "global_max_cost": 100}
                evs3 = [
                    {"id": "x1", "t_ms": 0, "tenant": "A", "cost": 10}, # A=0
                    {"id": "x2", "t_ms": 2, "tenant": "A", "cost": 2},  # A=2/3, deficit=4/3 -> need 4ms
                    {"id": "x3", "t_ms": 6, "tenant": "A", "cost": 2},  # A=6/3=2 -> allowed!
                ]
                r3 = fn(evs3, cfg3)
                chk(r3[1]["retry_after_ms"] == 4 and r3[2]["allowed"] is True, f"t3_rat:{r3}")

                # 4. Exact half-open window boundary: entry at t=0 expires at t=100 (0 <= 100-100)
                evs4 = [
                    {"id": "w1", "t_ms": 0, "tenant": "A", "cost": 10},
                    {"id": "w2", "t_ms": 100, "tenant": "B", "cost": 10},
                ]
                r4 = fn(evs4, {"bucket_cap": 10, "refill_num": 1, "refill_den": 1, "window_ms": 100, "global_max_cost": 10})
                chk(r4[1]["allowed"] is True, f"t4_boundary:{r4}")

                # 5. Impossible cost > cap or > global_max_cost returns -1
                r5 = fn([{"id": "big", "t_ms": 0, "tenant": "A", "cost": 11}], cfg)
                chk(r5 == [{"id": "big", "allowed": False, "retry_after_ms": -1}], f"t5_impossible:{r5}")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    return tasks


# ===========================================================================
# Family 2: scicode_numeric (8 tasks)
# ===========================================================================

def _build_scicode_numeric_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 9. Cyclic tridiagonal Sherman-Morrison O(n) solver
    tasks.append({
        "task_id": "sci_cyclic_tridiag",
        "track": "systems_code",
        "family": "scicode_numeric",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `solve_cyclic_tridiagonal(a: list[float], b: list[float], c: list[float], alpha: float, beta: float, rhs: list[float]) -> list[float]` solving an `n x n` (`n >= 3`) cyclic tridiagonal system `A x = rhs` in **O(n)** time using the Sherman-Morrison formula and the Thomas algorithm.

Matrix definition `A`:
- Diagonal: `A[i][i] = b[i]` for `0 <= i < n`
- Superdiagonal: `A[i][i+1] = c[i]` for `0 <= i < n-1` (`c` has length `n-1`)
- Subdiagonal: `A[i][i-1] = a[i-1]` for `1 <= i < n` (`a` has length `n-1`, so `a[0]` is `A[1][0]`, ..., `a[n-2]` is `A[n-1][n-2]`)
- Top-right corner: `A[0][n-1] = beta`
- Bottom-left corner: `A[n-1][0] = alpha`

Requirements:
- Must run in `O(n)` time (will be tested up to `n = 5000` with strict timeout!).
- Must achieve residual `max_i |(A x - rhs)_i| < 1e-9` on diagonally dominant / well-conditioned systems (including negative diagonals and non-symmetric `alpha != beta`).
- Choose Sherman-Morrison shift `gamma = -b[0]` (or `1.0` if `b[0] == 0.0`) to avoid subtracting equal pivots.
"""),
        "oracle_output": """```python
def _thomas(a: list[float], b: list[float], c: list[float], d: list[float]) -> list[float]:
    n = len(b)
    cp = [0.0] * (n - 1)
    dp = [0.0] * n
    denom = b[0]
    cp[0] = c[0] / denom
    dp[0] = d[0] / denom
    for i in range(1, n):
        ai = a[i - 1]
        denom = b[i] - ai * cp[i - 1]
        if i < n - 1:
            cp[i] = c[i] / denom
        dp[i] = (d[i] - ai * dp[i - 1]) / denom
    x = [0.0] * n
    x[n - 1] = dp[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def solve_cyclic_tridiagonal(
    a: list[float],
    b: list[float],
    c: list[float],
    alpha: float,
    beta: float,
    rhs: list[float],
) -> list[float]:
    n = len(b)
    gamma = -b[0] if b[0] != 0.0 else 1.0
    bb = list(b)
    bb[0] -= gamma
    bb[n - 1] -= (alpha * beta) / gamma

    y = _thomas(a, bb, c, rhs)
    u = [0.0] * n
    u[0] = gamma
    u[n - 1] = alpha
    z = _thomas(a, bb, c, u)

    v_dot_y = y[0] + (beta / gamma) * y[n - 1]
    v_dot_z = z[0] + (beta / gamma) * z[n - 1]
    fact = v_dot_y / (1.0 + v_dot_z)
    return [y[i] - fact * z[i] for i in range(n)]
```""",
        "test_code": textwrap.dedent("""\
            import random, time
            def matvec(a, b, c, alpha, beta, x):
                n = len(b)
                out = [0.0] * n
                for i in range(n):
                    s = b[i] * x[i]
                    if i > 0: s += a[i - 1] * x[i - 1]
                    if i < n - 1: s += c[i] * x[i + 1]
                    out[i] = s
                out[0] += beta * x[n - 1]
                out[n - 1] += alpha * x[0]
                return out

            def run_tests(sol):
                fn = sol.solve_cyclic_tridiagonal
                passed, total = 0, 4
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Small non-symmetric with negative diagonal
                a = [1.0, -0.5, 0.7]
                b = [-4.0, -5.0, -4.5, -6.0]
                c = [0.8, 1.2, -0.3]
                alpha, beta = 1.5, -0.9
                x_true = [1.2, -0.7, 3.4, 2.1]
                rhs = matvec(a, b, c, alpha, beta, x_true)
                x = fn(a, b, c, alpha, beta, rhs)
                chk(max(abs(u - v) for u, v in zip(x, x_true)) < 1e-10, "t1_small")

                # 2. Periodic 1D Poisson-like SPD n=50
                n = 50
                a2 = [-1.0] * (n - 1)
                c2 = [-1.0] * (n - 1)
                b2 = [2.05] * n
                x2_true = [((i * 17) % 11) - 5.0 for i in range(n)]
                rhs2 = matvec(a2, b2, c2, -1.0, -1.0, x2_true)
                x2 = fn(a2, b2, c2, -1.0, -1.0, rhs2)
                chk(max(abs(u - v) for u, v in zip(x2, x2_true)) < 1e-9, "t2_n50")

                # 3. Large n=5000 speed + accuracy check (O(n) must finish < 0.5s)
                rng = random.Random(42)
                n3 = 5000
                a3 = [rng.uniform(-1.0, 1.0) for _ in range(n3 - 1)]
                c3 = [rng.uniform(-1.0, 1.0) for _ in range(n3 - 1)]
                b3 = [rng.uniform(4.0, 6.0) * (1 if i % 2 == 0 else -1) for i in range(n3)]
                al3, be3 = 0.8, -0.6
                x3_true = [rng.uniform(-2.0, 2.0) for _ in range(n3)]
                rhs3 = matvec(a3, b3, c3, al3, be3, x3_true)
                t0 = time.monotonic()
                x3 = fn(a3, b3, c3, al3, be3, rhs3)
                dt = time.monotonic() - t0
                res3 = max(abs(u - v) for u, v in zip(matvec(a3, b3, c3, al3, be3, x3), rhs3))
                chk(res3 < 1e-9 and dt < 0.8, f"t3_n5000:res={res3},dt={dt:.3f}")

                # 4. Zero corners degenerates cleanly to tridiagonal
                x4 = fn(a, b, c, 0.0, 0.0, matvec(a, b, c, 0.0, 0.0, x_true))
                chk(max(abs(u - v) for u, v in zip(x4, x_true)) < 1e-10, "t4_zero_corners")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 10. Adaptive Dormand-Prince RK4(5) ODE Integrator
    tasks.append({
        "task_id": "sci_dopri5_ode",
        "track": "systems_code",
        "family": "scicode_numeric",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `integrate_dopri5(f, y0: list[float], t0: float, t1: float, rtol: float = 1e-8, atol: float = 1e-10) -> tuple[list[float], int]` implementing an adaptive **Dormand-Prince RK4(5) (DOPRI5)** ODE solver with FSAL (First Same As Last) reuse.

Specification:
- `f(t: float, y: list[float]) -> list[float]` returns `dy/dt` of the same length as `y0`.
- Integrate from `t0` to `t1` (MUST support both forward `t1 > t0` and backward `t1 < t0`, plus trivial `t1 == t0`).
- Use the standard 7-stage Dormand-Prince 5(4) Butcher tableau with 5th-order propagation (`y_new`) and 4th-order embedded error estimate (`e = y_new - y_4th`).
- Reuse `k7` as the next step's `k1` (FSAL) whenever a step is accepted!
- Scale error norm: `sc_i = atol + rtol * max(|y_i|, |y_new_i|)`, `err = sqrt(mean((e_i / sc_i)^2))`. Accept step when `err <= 1.0`, reject and shrink step otherwise. Never overshoot `t1`.
- Return `(y_final, n_evals)` where `n_evals` is the exact number of calls made to `f`.
- Must solve eccentric Kepler 2-body orbits and nonlinear Van der Pol (`mu=3`) to `< 1e-7` accuracy within an efficient adaptive `n_evals` budget!
"""),
        "oracle_output": """```python
import math


def integrate_dopri5(
    f,
    y0: list[float],
    t0: float,
    t1: float,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> tuple[list[float], int]:
    y = [float(v) for v in y0]
    n = len(y)
    if t0 == t1:
        return y, 0

    direction = 1.0 if t1 > t0 else -1.0
    span = abs(t1 - t0)
    n_evals = 0

    def eval_f(tt: float, yy: list[float]) -> list[float]:
        nonlocal n_evals
        n_evals += 1
        return f(tt, yy)

    # Dormand-Prince 5(4) coefficients
    c2, c3, c4, c5 = 1 / 5, 3 / 10, 4 / 5, 8 / 9
    a21 = 1 / 5
    a31, a32 = 3 / 40, 9 / 40
    a41, a42, a43 = 44 / 45, -56 / 15, 32 / 9
    a51, a52, a53, a54 = 19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729
    a61, a62, a63, a64, a65 = 9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656
    a71, a73, a74, a75, a76 = 35 / 384, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84
    # Error coeffs e_i = b_i - b*_i
    e1, e3, e4, e5, e6, e7 = (
        71 / 57600,
        -71 / 16695,
        71 / 1920,
        -17253 / 339200,
        22 / 525,
        -1 / 40,
    )

    t = float(t0)
    k1 = eval_f(t, y)
    # Initial step heuristic
    d0 = math.sqrt(sum((y[i] / (atol + rtol * abs(y[i]))) ** 2 for i in range(n)) / n)
    d1 = math.sqrt(sum((k1[i] / (atol + rtol * abs(y[i]))) ** 2 for i in range(n)) / n)
    h = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * (d0 / d1)
    h = min(h, span) * direction

    while direction * (t1 - t) > 0.0:
        if direction * (t + h - t1) > 0.0:
            h = t1 - t
        if abs(h) == 0.0:
            break

        y2 = [y[i] + h * a21 * k1[i] for i in range(n)]
        k2 = eval_f(t + c2 * h, y2)

        y3 = [y[i] + h * (a31 * k1[i] + a32 * k2[i]) for i in range(n)]
        k3 = eval_f(t + c3 * h, y3)

        y4 = [y[i] + h * (a41 * k1[i] + a42 * k2[i] + a43 * k3[i]) for i in range(n)]
        k4 = eval_f(t + c4 * h, y4)

        y5 = [y[i] + h * (a51 * k1[i] + a52 * k2[i] + a53 * k3[i] + a54 * k4[i]) for i in range(n)]
        k5 = eval_f(t + c5 * h, y5)

        y6 = [y[i] + h * (a61 * k1[i] + a62 * k2[i] + a63 * k3[i] + a64 * k4[i] + a65 * k5[i]) for i in range(n)]
        k6 = eval_f(t + h, y6)

        y_new = [y[i] + h * (a71 * k1[i] + a73 * k3[i] + a74 * k4[i] + a75 * k5[i] + a76 * k6[i]) for i in range(n)]
        k7 = eval_f(t + h, y_new)

        err_sq = 0.0
        for i in range(n):
            ei = h * (e1 * k1[i] + e3 * k3[i] + e4 * k4[i] + e5 * k5[i] + e6 * k6[i] + e7 * k7[i])
            sc = atol + rtol * max(abs(y[i]), abs(y_new[i]))
            err_sq += (ei / sc) ** 2
        err = math.sqrt(err_sq / n)

        if err <= 1.0:
            t += h
            y = y_new
            k1 = k7  # FSAL reuse!
            if abs(t1 - t) <= 1e-15 * max(1.0, abs(t1)):
                break
            fac = 5.0 if err == 0.0 else min(5.0, max(0.2, 0.9 * (err ** -0.2)))
            h *= fac
        else:
            fac = max(0.1, min(0.5, 0.9 * (err ** -0.2)))
            h *= fac

    return y, n_evals
```""",
        "test_code": textwrap.dedent("""\
            import math
            def run_tests(sol):
                fn = sol.integrate_dopri5
                passed, total = 0, 4
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Eccentric Kepler orbit (e=0.6) over 2 full periods (T = 2*pi): returns to initial state!
                e = 0.6
                y0 = [1.0 - e, 0.0, 0.0, math.sqrt((1.0 + e) / (1.0 - e))]
                def kepler(t, y):
                    r3 = (y[0]*y[0] + y[1]*y[1]) ** 1.5
                    return [y[2], y[3], -y[0]/r3, -y[1]/r3]
                y_end, ne1 = fn(kepler, y0, 0.0, 4.0 * math.pi, rtol=1e-9, atol=1e-11)
                err1 = max(abs(a - b) for a, b in zip(y_end, y0))
                chk(err1 < 1e-6 and ne1 < 2200, f"t1_kepler:err={err1:.2e},ne={ne1}")

                # 2. Backward integration returns to y0!
                y_back, ne2 = fn(kepler, y_end, 4.0 * math.pi, 0.0, rtol=1e-9, atol=1e-11)
                err2 = max(abs(a - b) for a, b in zip(y_back, y0))
                chk(err2 < 1e-6 and ne2 < 2200, f"t2_backward:err={err2:.2e},ne={ne2}")

                # 3. Linear exponential matrix ODE with exact solution
                def lin(t, y):
                    return [-0.5*y[0] + 2.0*y[1], -2.0*y[0] - 0.5*y[1]]
                y3, ne3 = fn(lin, [1.0, 0.0], 0.0, 5.0, rtol=1e-9, atol=1e-11)
                ex3 = [math.exp(-2.5)*math.cos(10.0), -math.exp(-2.5)*math.sin(10.0)]
                err3 = max(abs(a - b) for a, b in zip(y3, ex3))
                chk(err3 < 1e-8 and ne3 < 1600, f"t3_linear:err={err3:.2e},ne={ne3}")

                # 4. Van der Pol (mu=3) nonlinear limit cycle verified against high-precision reference
                def vdp(t, y):
                    return [y[1], 3.0 * (1.0 - y[0]*y[0]) * y[1] - y[0]]
                yv, nev = fn(vdp, [2.0, 0.0], 0.0, 10.0, rtol=1e-8, atol=1e-10)
                ex4 = [1.7508147160413516, -0.2709944394525469]
                err4 = max(abs(a - b) for a, b in zip(yv, ex4))
                chk(err4 < 1e-6 and nev < 3000, f"t4_vdp:err={err4:.2e},ne={nev}")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 11. Iterative Radix-2 FFT exact integer polynomial multiplication
    tasks.append({
        "task_id": "sci_fft_poly_mul",
        "track": "systems_code",
        "family": "scicode_numeric",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `exact_poly_mul_fft(p: list[int], q: list[int]) -> list[int]` multiplying two integer polynomials in **O(n log n)** time using an iterative radix-2 Cooley-Tukey FFT (pure Python stdlib only — `math`/`cmath`).

Specification:
- `p[i]` is the coefficient of `x^i`. Coefficients may be positive, negative, or zero (magnitude up to `10^4`).
- Return exact integer coefficients of `p(x) * q(x)` with trailing zeros trimmed; if the product is identically zero, return `[0]`.
- Must finish in `< 0.8s` for degree `4096 x 4096` (naive `O(n^2)` convolution will fail the timeout!).
"""),
        "oracle_output": """```python
import cmath
import math


def _fft(a: list[complex], invert: bool) -> None:
    n = len(a)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]

    length = 2
    while length <= n:
        ang = 2.0 * math.pi / length * (-1.0 if invert else 1.0)
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = a[i + k]
                v = a[i + k + half] * w
                a[i + k] = u + v
                a[i + k + half] = u - v
                w *= wlen
        length <<= 1

    if invert:
        inv_n = 1.0 / n
        for i in range(n):
            a[i] *= inv_n


def exact_poly_mul_fft(p: list[int], q: list[int]) -> list[int]:
    if not p or not q:
        return [0]
    need = len(p) + len(q) - 1
    size = 1
    while size < need:
        size <<= 1
    fa = [complex(x, 0.0) for x in p] + [0j] * (size - len(p))
    fb = [complex(x, 0.0) for x in q] + [0j] * (size - len(q))
    _fft(fa, False)
    _fft(fb, False)
    for i in range(size):
        fa[i] *= fb[i]
    _fft(fa, True)
    res = [int(round(fa[i].real)) for i in range(need)]
    while len(res) > 1 and res[-1] == 0:
        res.pop()
    return res
```""",
        "test_code": textwrap.dedent("""\
            import random, time
            def naive(p, q):
                r = [0] * (len(p) + len(q) - 1)
                for i, a in enumerate(p):
                    for j, b in enumerate(q):
                        r[i + j] += a * b
                while len(r) > 1 and r[-1] == 0: r.pop()
                return r

            def run_tests(sol):
                fn = sol.exact_poly_mul_fft
                passed, total = 0, 4
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Small with negatives & cancellations
                p1, q1 = [1, -2, 3, -4, 5], [-5, 4, -3, 2, -1]
                chk(fn(p1, q1) == naive(p1, q1), "t1_small")

                # 2. Zero polynomial handling
                chk(fn([0, 0, 0], [1, 2, 3]) == [0] and fn([3, -2], [0]) == [0], "t2_zero")

                # 3. Medium random exact match
                rng = random.Random(99)
                p2 = [rng.randint(-500, 500) for _ in range(137)]
                q2 = [rng.randint(-500, 500) for _ in range(211)]
                chk(fn(p2, q2) == naive(p2, q2), "t3_med")

                # 4. Large 4096 x 4096 speed + polynomial evaluation spot-check mod big prime
                p3 = [rng.randint(-100, 100) for _ in range(4096)]
                q3 = [rng.randint(-100, 100) for _ in range(4096)]
                t0 = time.monotonic()
                r3 = fn(p3, q3)
                dt = time.monotonic() - t0
                MOD = 10**9 + 7
                def eval_mod(poly, x):
                    acc = 0
                    for c in reversed(poly): acc = (acc * x + c) % MOD
                    return acc
                ok_mod = all(eval_mod(r3, x) == (eval_mod(p3, x) * eval_mod(q3, x)) % MOD for x in (2, 7, 13, 12345))
                chk(ok_mod and dt < 0.8 and len(r3) == 8191, f"t4_large:ok={ok_mod},dt={dt:.3f}")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 12. Brent-Dekker Root Finder
    tasks.append({
        "task_id": "sci_brent_root",
        "track": "systems_code",
        "family": "scicode_numeric",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `brent_root(f, a: float, b: float, tol: float = 1e-12, max_iter: int = 100) -> tuple[float, int]` implementing the full **Brent-Dekker root-finding algorithm** (combining inverse quadratic interpolation, secant, and bisection safeguards).

Specification:
- Given scalar continuous `f` with `f(a) * f(b) <= 0` (if `f(a) * f(b) > 0`, raise `ValueError`).
- Return `(root, n_evals)` where `n_evals` is the exact count of evaluations of `f`.
- Must achieve `|root - exact_root| <= 1e-11` (or `|f(root)| <= 1e-12`) on smooth and steep nonlinear functions while using **superlinear convergence** (tested with strict `n_evals <= 26` budget on smooth functions where pure bisection takes ~42 evaluations!).
"""),
        "oracle_output": """```python
def brent_root(f, a: float, b: float, tol: float = 1e-12, max_iter: int = 100) -> tuple[float, int]:
    evals = 0

    def ef(x: float) -> float:
        nonlocal evals
        evals += 1
        return float(f(x))

    fa = ef(a)
    if fa == 0.0:
        return float(a), evals
    fb = ef(b)
    if fb == 0.0:
        return float(b), evals
    if fa * fb > 0.0:
        raise ValueError("root is not bracketed")

    if abs(fa) < abs(fb):
        a, b = b, a
        fa, fb = fb, fa

    c, fc = a, fa
    d = b - a
    mflag = True
    eps = 2.220446049250313e-16

    for _ in range(max_iter):
        if fb == 0.0 or abs(b - a) <= tol:
            return float(b), evals
        if fa != fc and fb != fc:
            # Inverse quadratic interpolation
            s = (
                a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
            )
        else:
            # Secant
            s = b - fb * (b - a) / (fb - fa)

        lo, hi = ((3.0 * a + b) / 4.0, b) if (3.0 * a + b) / 4.0 < b else (b, (3.0 * a + b) / 4.0)
        delta = max(tol, 2.0 * eps * abs(b))
        cond1 = not (lo < s < hi)
        cond2 = mflag and abs(s - b) >= abs(b - c) / 2.0
        cond3 = (not mflag) and abs(s - b) >= abs(c - d) / 2.0
        cond4 = mflag and abs(b - c) < delta
        cond5 = (not mflag) and abs(c - d) < delta

        if cond1 or cond2 or cond3 or cond4 or cond5:
            s = 0.5 * (a + b)
            mflag = True
        else:
            mflag = False

        fs = ef(s)
        d, c, fc = c, b, fb
        if fa * fs < 0.0:
            b, fb = s, fs
        else:
            a, fa = s, fs
        if abs(fa) < abs(fb):
            a, b = b, a
            fa, fb = fb, fa
        if abs(b - a) <= max(tol, 2.0 * eps * abs(b)):
            return float(b), evals

    return float(b), evals
```""",
        "test_code": textwrap.dedent("""\
            import math
            def run_tests(sol):
                fn = sol.brent_root
                passed, total = 0, 5
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Smooth transcendental: cos(x) - x = 0 (Dottie number ~ 0.7390851332151607)
                r1, n1 = fn(lambda x: math.cos(x) - x, 0.0, 2.0, tol=1e-12)
                chk(abs(r1 - 0.7390851332151607) < 1e-11 and n1 <= 14, f"t1_dottie:r={r1},n={n1}")

                # 2. High-degree polynomial x^19 - 0.5 = 0 on [0, 1.5]
                r2, n2 = fn(lambda x: x**19 - 0.5, 0.0, 1.5, tol=1e-12)
                ex2 = 0.5 ** (1.0 / 19.0)
                chk(abs(r2 - ex2) < 1e-11 and n2 <= 32, f"t2_pow19:r={r2},n={n2}")

                # 3. Steep tanh cliff (traps pure secant/Newton without bisection safeguard!)
                r3, n3 = fn(lambda x: math.tanh(40.0 * (x - 0.73)) - 0.1, 0.0, 2.0, tol=1e-12)
                ex3 = 0.73 + math.atanh(0.1) / 40.0
                chk(abs(r3 - ex3) < 1e-11 and n3 <= 30, f"t3_cliff:r={r3},n={n3}")

                # 4. Exact endpoint root
                r4, n4 = fn(lambda x: x - 1.5, 1.5, 3.0)
                chk(r4 == 1.5 and n4 <= 2, f"t4_end:r={r4},n={n4}")

                # 5. Unbracketed raises ValueError
                try:
                    fn(lambda x: x*x + 1.0, -1.0, 1.0)
                    errs.append("t5_unbracketed: did not raise")
                except ValueError:
                    passed += 1
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 13. 4-State 2D Joseph-form Kalman Filter + RTS Smoother with missing observations
    tasks.append({
        "task_id": "sci_kalman_rts",
        "track": "systems_code",
        "family": "scicode_numeric",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `kalman_rts_smooth(obs: list[list[float] | None], dt: float, q: float, r: float, x0: list[float], p0_diag: list[float]) -> list[list[float]]` for a 4-state 2D constant-velocity linear Gaussian model (`x = [px, py, vx, vy]`), using the **Kalman Filter** (with Joseph-form covariance update) followed by the **Rauch-Tung-Striebel (RTS) backward smoother**.

Model definition:
- Transition `x_{t} = F x_{t-1} + w_t`, `w_t ~ N(0, Q)`:
  - `F = [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]]`
  - `Q = q * [[dt^4/4, 0, dt^3/2, 0], [0, dt^4/4, 0, dt^3/2], [dt^3/2, 0, dt^2, 0], [0, dt^3/2, 0, dt^2]]`
- Observation `z_t = H x_t + v_t`, `v_t ~ N(0, R)`:
  - `H = [[1, 0, 0, 0], [0, 1, 0, 0]]`, `R = [[r, 0], [0, r]]`
- Indexing convention (IMPORTANT!):
  - At `t = 0`: prior before observing `obs[0]` is `x_pred[0] = x0`, `P_pred[0] = diag(p0_diag)`.
  - For each `t = 0 .. T-1`:
    - If `t > 0`: predict `x_pred[t] = F x_filt[t-1]`, `P_pred[t] = F P_filt[t-1] F^T + Q`.
    - If `obs[t]` is `None` (missing observation): `x_filt[t] = x_pred[t]`, `P_filt[t] = P_pred[t]`.
    - Else (`obs[t] = [zx, zy]`): perform standard Kalman measurement update using Joseph form `P_filt = (I - K H) P_pred (I - K H)^T + K R K^T`.
  - Backward RTS smoothing pass from `t = T - 2` down to `0`:
    - `G_t = P_filt[t] F^T (P_pred[t+1])^{-1}`
    - `x_smooth[t] = x_filt[t] + G_t (x_smooth[t+1] - x_pred[t+1])`
    - `P_smooth[t] = P_filt[t] + G_t (P_smooth[t+1] - P_pred[t+1]) G_t^T`
- Return `x_smooth` as a list of `T` 4-element float lists `[[px, py, vx, vy], ...]`. Pure Python stdlib only!
"""),
        "oracle_output": """```python
def _mat_mul(A, B):
    m, k, n = len(A), len(B), len(B[0])
    return [[sum(A[i][p] * B[p][j] for p in range(k)) for j in range(n)] for i in range(m)]

def _mat_T(A):
    return [[A[i][j] for i in range(len(A))] for j in range(len(A[0]))]

def _mat_add(A, B):
    return [[A[i][j] + B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def _mat_sub(A, B):
    return [[A[i][j] - B[i][j] for j in range(len(A[0]))] for i in range(len(A))]

def _mat_vec(A, v):
    return [sum(A[i][j] * v[j] for j in range(len(v))) for i in range(len(A))]

def _inv_2x2(M):
    det = M[0][0] * M[1][1] - M[0][1] * M[1][0]
    return [[M[1][1] / det, -M[0][1] / det], [-M[1][0] / det, M[0][0] / det]]

def _inv_nxn(M):
    n = len(M)
    aug = [list(M[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        aug[col] = [x / d for x in aug[col]]
        for r in range(n):
            if r != col:
                f = aug[r][col]
                if f != 0.0:
                    aug[r] = [aug[r][c] - f * aug[col][c] for c in range(2 * n)]
    return [row[n:] for row in aug]


def kalman_rts_smooth(
    obs: list[list[float] | None],
    dt: float,
    q: float,
    r: float,
    x0: list[float],
    p0_diag: list[float],
) -> list[list[float]]:
    T = len(obs)
    if T == 0:
        return []
    F = [
        [1.0, 0.0, dt, 0.0],
        [0.0, 1.0, 0.0, dt],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
    FT = _mat_T(F)
    dt2 = dt * dt
    dt3 = dt2 * dt
    dt4 = dt2 * dt2
    Q = [
        [q * dt4 / 4.0, 0.0, q * dt3 / 2.0, 0.0],
        [0.0, q * dt4 / 4.0, 0.0, q * dt3 / 2.0],
        [q * dt3 / 2.0, 0.0, q * dt2, 0.0],
        [0.0, q * dt3 / 2.0, 0.0, q * dt2],
    ]
    H = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]
    HT = _mat_T(H)
    R = [[r, 0.0], [0.0, r]]
    I4 = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]

    x_pred, P_pred = [], []
    x_filt, P_filt = [], []

    for t in range(T):
        if t == 0:
            xp = [float(v) for v in x0]
            Pp = [[float(p0_diag[i]) if i == j else 0.0 for j in range(4)] for i in range(4)]
        else:
            xp = _mat_vec(F, x_filt[t - 1])
            Pp = _mat_add(_mat_mul(_mat_mul(F, P_filt[t - 1]), FT), Q)
        x_pred.append(xp)
        P_pred.append(Pp)

        z = obs[t]
        if z is None:
            x_filt.append(xp)
            P_filt.append(Pp)
        else:
            S = _mat_add(_mat_mul(_mat_mul(H, Pp), HT), R)
            K = _mat_mul(_mat_mul(Pp, HT), _inv_2x2(S))
            innov = [z[0] - xp[0], z[1] - xp[1]]
            dx = _mat_vec(K, innov)
            xf = [xp[i] + dx[i] for i in range(4)]
            IKH = _mat_sub(I4, _mat_mul(K, H))
            Pf = _mat_add(
                _mat_mul(_mat_mul(IKH, Pp), _mat_T(IKH)),
                _mat_mul(_mat_mul(K, R), _mat_T(K)),
            )
            x_filt.append(xf)
            P_filt.append(Pf)

    x_smooth = [None] * T
    P_smooth = [None] * T
    x_smooth[T - 1] = x_filt[T - 1]
    P_smooth[T - 1] = P_filt[T - 1]

    for t in range(T - 2, -1, -1):
        G = _mat_mul(_mat_mul(P_filt[t], FT), _inv_nxn(P_pred[t + 1]))
        diff = [x_smooth[t + 1][i] - x_pred[t + 1][i] for i in range(4)]
        gx = _mat_vec(G, diff)
        x_smooth[t] = [x_filt[t][i] + gx[i] for i in range(4)]
        P_smooth[t] = _mat_add(
            P_filt[t],
            _mat_mul(_mat_mul(G, _mat_sub(P_smooth[t + 1], P_pred[t + 1])), _mat_T(G)),
        )
    return x_smooth
```""",
        "test_code": textwrap.dedent("""\
            import math, random
            def run_tests(sol):
                fn = sol.kalman_rts_smooth
                passed, total = 0, 4
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Noiseless constant velocity with huge middle dropout: RTS must recover exact initial velocity and gap!
                dt = 0.5
                obs1 = [[2.0 * t * dt, -1.0 * t * dt] if (t < 5 or t >= 15) else None for t in range(20)]
                sm1 = fn(obs1, dt=dt, q=1e-6, r=1e-6, x0=[0.0, 0.0, 0.0, 0.0], p0_diag=[100.0]*4)
                # At t=10 (middle of dropout), px should be 10.0, py=-5.0, vx=2.0, vy=-1.0
                chk(
                    abs(sm1[10][0] - 10.0) < 1e-3 and abs(sm1[10][1] + 5.0) < 1e-3
                    and abs(sm1[0][2] - 2.0) < 1e-3 and abs(sm1[0][3] + 1.0) < 1e-3,
                    f"t1_dropout:t10={sm1[10]},t0={sm1[0]}",
                )

                # 2. Exact analytical 2-step verification against hand-solved linear Gaussian posterior
                # T=2, dt=1, q=1, r=1, x0=[0,0,0,0], p0=[1,1,1,1], obs=[[1,0],[3,0]]
                # Independent block solver (px,vx decouples from py,vy)
                sm2 = fn([[1.0, 0.0], [3.0, 0.0]], dt=1.0, q=1.0, r=1.0, x0=[0.0]*4, p0_diag=[1.0]*4)
                # Compute exact reference for 1D [p, v] with 2x2 matrices
                # t=0: xp=[0,0], Pp=I, S=2, K=[0.5,0], xf0=[0.5,0], Pf0=[[0.5,0],[0,1]]
                # t=1: xp1=[0.5,0], Pp1=[[1.5,1],[1,1]]+[[0.25,0.5],[0.5,1]]=[[1.75,1.5],[1.5,2.0]]
                # S1=2.75, K1=[1.75/2.75, 1.5/2.75], innov=2.5 -> xf1=[0.5+4.375/2.75, 3.75/2.75]=[2.09090909, 1.36363636]
                # G0 = Pf0 F^T inv(Pp1): Pf0 F^T = [[0.5,0],[1,1]]; det(Pp1)=3.5-2.25=1.25; inv=[[1.6,-1.2],[-1.2,1.4]]
                # G0 = [[0.8,-0.6],[0.4,0.2]]; diff = [1.59090909, 1.36363636]
                # xs0 = [0.5 + 0.8*1.59090909 - 0.6*1.36363636, 0 + 0.4*1.59090909 + 0.2*1.36363636]
                exp_p0 = 0.5 + 0.8 * (4.375 / 2.75) - 0.6 * (3.75 / 2.75)
                exp_v0 = 0.4 * (4.375 / 2.75) + 0.2 * (3.75 / 2.75)
                exp_p1 = 0.5 + 4.375 / 2.75
                exp_v1 = 3.75 / 2.75
                chk(
                    abs(sm2[0][0] - exp_p0) < 1e-9 and abs(sm2[0][2] - exp_v0) < 1e-9
                    and abs(sm2[1][0] - exp_p1) < 1e-9 and abs(sm2[1][2] - exp_v1) < 1e-9
                    and abs(sm2[0][1]) < 1e-12 and abs(sm2[1][3]) < 1e-12,
                    f"t2_exact:sm2={sm2},exp=({exp_p0},{exp_v0},{exp_p1},{exp_v1})",
                )

                # 3. RTS smoother strictly beats filter RMSE on noisy curved trajectory with missing obs
                rng = random.Random(7)
                T = 60
                truth = [[math.sin(0.15 * t) * 5.0, math.cos(0.15 * t) * 5.0] for t in range(T)]
                obs3 = [
                    None if (t % 7 == 3) else [truth[t][0] + rng.gauss(0, 0.5), truth[t][1] + rng.gauss(0, 0.5)]
                    for t in range(T)
                ]
                sm3 = fn(obs3, dt=0.2, q=2.0, r=0.25, x0=[0.0, 5.0, 0.75, 0.0], p0_diag=[1.0]*4)
                rmse = math.sqrt(sum((sm3[t][0]-truth[t][0])**2 + (sm3[t][1]-truth[t][1])**2 for t in range(T)) / T)
                chk(rmse < 0.45, f"t3_rmse:{rmse:.4f}")

                # 4. All-missing obs returns pure open-loop constant-velocity rollout
                sm4 = fn([None, None, None], dt=0.5, q=0.1, r=1.0, x0=[1.0, 2.0, 4.0, -2.0], p0_diag=[1.0]*4)
                chk(abs(sm4[2][0] - 5.0) < 1e-10 and abs(sm4[2][1] - 0.0) < 1e-10, f"t4_openloop:{sm4}")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 14. Householder QR Ridge Least-Squares (defeating Normal Equations on Läuchli matrix!)
    tasks.append({
        "task_id": "sci_householder_qr",
        "track": "systems_code",
        "family": "scicode_numeric",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `ridge_qr_solve(A: list[list[float]], b: list[float], lam: float) -> list[float]` solving the regularized least-squares problem:
`min_x ||A x - b||_2^2 + lam * ||x||_2^2` (`lam >= 0.0`)
using **Householder QR factorization** on the augmented matrix `[A; sqrt(lam) * I_n]` (or `A` directly when `lam == 0.0`).

Requirements:
- Pure Python stdlib only (`math`).
- Do NOT use normal equations `A^T A + lam I`! Normal equations square the condition number and catastrophically lose precision on ill-conditioned matrices like the **Läuchli matrix** (`eps = 1e-7`, `lam = 0.0`), which IS in the hidden test suite!
- Use the stable Householder sign choice `alpha = -copysign(||x||_2, x[0])` to avoid cancellation.
- Solve `R x = (Q^T b_aug)[:n]` via back-substitution and return `x: list[float]` of length `n`.
"""),
        "oracle_output": """```python
import math


def ridge_qr_solve(A: list[list[float]], b: list[float], lam: float) -> list[float]:
    m = len(A)
    n = len(A[0])
    # Build augmented system [A; sqrt(lam) * I] and [b; 0]
    R = [list(map(float, row)) for row in A]
    rhs = [float(v) for v in b]
    if lam > 0.0:
        s = math.sqrt(float(lam))
        for j in range(n):
            row = [0.0] * n
            row[j] = s
            R.append(row)
            rhs.append(0.0)

    rows = len(R)
    for k in range(n):
        norm_sq = sum(R[i][k] * R[i][k] for i in range(k, rows))
        norm = math.sqrt(norm_sq)
        if norm == 0.0:
            continue
        x0 = R[k][k]
        alpha = -norm if x0 >= 0.0 else norm
        v0 = x0 - alpha
        # Householder vector v of length (rows - k)
        v = [v0] + [R[i][k] for i in range(k + 1, rows)]
        v_norm_sq = v0 * v0 + (norm_sq - x0 * x0)
        if v_norm_sq == 0.0:
            continue
        beta = 2.0 / v_norm_sq

        # Apply reflector to columns k..n-1
        R[k][k] = alpha
        for i in range(k + 1, rows):
            R[i][k] = 0.0
        for j in range(k + 1, n):
            dot = sum(v[i - k] * R[i][j] for i in range(k, rows))
            scale = beta * dot
            for i in range(k, rows):
                R[i][j] -= scale * v[i - k]

        # Apply reflector to rhs
        dot_b = sum(v[i - k] * rhs[i] for i in range(k, rows))
        scale_b = beta * dot_b
        for i in range(k, rows):
            rhs[i] -= scale_b * v[i - k]

    # Back-substitution on upper triangular R[:n, :n]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = rhs[i] - sum(R[i][j] * x[j] for j in range(i + 1, n))
        x[i] = s / R[i][i]
    return x
```""",
        "test_code": textwrap.dedent("""\
            def run_tests(sol):
                fn = sol.ridge_qr_solve
                passed, total = 0, 4
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Classic Lauchli matrix (eps=1e-7) — normal equations fails completely (1 + 1e-14 loses precision)!
                eps = 1e-7
                A1 = [
                    [1.0, 1.0, 1.0],
                    [eps, 0.0, 0.0],
                    [0.0, eps, 0.0],
                    [0.0, 0.0, eps],
                ]
                x_true1 = [1.0, -2.0, 3.0]
                b1 = [sum(row[j]*x_true1[j] for j in range(3)) for row in A1]
                x1 = fn(A1, b1, 0.0)
                err1 = max(abs(a - b) for a, b in zip(x1, x_true1))
                chk(err1 < 1e-7, f"t1_lauchli:err={err1:.2e},x={x1}")

                # 2. Overdetermined least squares (check normal equation orthogonality A^T (Ax - b) == 0)
                A2 = [[1.0, 1.0], [1.0, 2.0], [1.0, 3.0], [1.0, 4.0], [1.0, 5.0]]
                b2 = [2.1, 3.9, 6.2, 8.0, 9.8]
                x2 = fn(A2, b2, 0.0)
                res2 = [sum(A2[i][j]*x2[j] for j in range(2)) - b2[i] for i in range(5)]
                grad2 = [sum(A2[i][k]*res2[i] for i in range(5)) for k in range(2)]
                chk(max(abs(g) for g in grad2) < 1e-11, f"t2_ols:grad={grad2}")

                # 3. Ridge regression lam > 0 (check optimality A^T (Ax - b) + lam * x == 0)
                lam = 2.5
                x3 = fn(A2, b2, lam)
                res3 = [sum(A2[i][j]*x3[j] for j in range(2)) - b2[i] for i in range(5)]
                grad3 = [sum(A2[i][k]*res3[i] for i in range(5)) + lam * x3[k] for k in range(2)]
                chk(max(abs(g) for g in grad3) < 1e-11, f"t3_ridge:grad={grad3}")

                # 4. Underdetermined (m < n) with lam > 0 (unique minimum-norm ridge solution!)
                A4 = [[1.0, 2.0, -1.0], [0.0, 1.0, 3.0]]
                b4 = [4.0, -2.0]
                lam4 = 0.5
                x4 = fn(A4, b4, lam4)
                res4 = [sum(A4[i][j]*x4[j] for j in range(3)) - b4[i] for i in range(2)]
                grad4 = [sum(A4[i][k]*res4[i] for i in range(2)) + lam4 * x4[k] for k in range(3)]
                chk(max(abs(g) for g in grad4) < 1e-11, f"t4_underdet:grad={grad4}")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 15. Log-space Viterbi + Forward-Backward HMM (T=600)
    tasks.append({
        "task_id": "sci_hmm_logspace",
        "track": "systems_code",
        "family": "scicode_numeric",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `hmm_infer(log_pi: list[float], log_A: list[list[float]], log_B: list[list[float]], obs: list[int]) -> dict` performing numerically stable **log-space Viterbi decoding AND Forward-Backward inference** on a discrete HMM.

Inputs:
- `log_pi`: length `K` initial state log-probabilities (`log P(z_0 = k)`).
- `log_A`: `K x K` transition log-probabilities (`log_A[i][j] = log P(z_t = j | z_{t-1} = i)`).
- `log_B`: `K x V` emission log-probabilities (`log_B[k][v] = log P(x_t = v | z_t = k)`).
- `obs`: length `T >= 1` integer observation indices in `0..V-1` (tested up to `T = 600` where linear-space probabilities underflow to `0.0`!).

Return a dict with exact keys:
- `"viterbi_path"`: `list[int]` of length `T` (argmax path; break ties by smaller state index).
- `"viterbi_log_prob"`: `float`, exact log joint probability `log P(obs, viterbi_path)`.
- `"total_log_likelihood"`: `float`, exact `log P(obs)` via log-space Forward algorithm (`logsumexp`).
- `"posteriors"`: `T x K` nested `list[list[float]]` where `posteriors[t][k] = P(z_t = k | obs)` computed via log-space Forward-Backward (`exp(alpha[t][k] + beta[t][k] - total_log_likelihood)`).
"""),
        "oracle_output": """```python
import math


def _lse(vals: list[float]) -> float:
    m = max(vals)
    if math.isinf(m) and m < 0:
        return -math.inf
    return m + math.log(sum(math.exp(v - m) for v in vals))


def hmm_infer(
    log_pi: list[float],
    log_A: list[list[float]],
    log_B: list[list[float]],
    obs: list[int],
) -> dict:
    K = len(log_pi)
    T = len(obs)

    # 1. Viterbi in log-space
    dp = [[0.0] * K for _ in range(T)]
    ptr = [[0] * K for _ in range(T)]
    o0 = obs[0]
    for k in range(K):
        dp[0][k] = log_pi[k] + log_B[k][o0]
    for t in range(1, T):
        ot = obs[t]
        for j in range(K):
            best_i = 0
            best_v = dp[t - 1][0] + log_A[0][j]
            for i in range(1, K):
                v = dp[t - 1][i] + log_A[i][j]
                if v > best_v:
                    best_v = v
                    best_i = i
            dp[t][j] = best_v + log_B[j][ot]
            ptr[t][j] = best_i

    last_best = max(range(K), key=lambda k: (dp[T - 1][k], -k))
    v_logp = dp[T - 1][last_best]
    v_path = [0] * T
    v_path[T - 1] = last_best
    for t in range(T - 2, -1, -1):
        v_path[t] = ptr[t + 1][v_path[t + 1]]

    # 2. Forward in log-space
    alpha = [[0.0] * K for _ in range(T)]
    for k in range(K):
        alpha[0][k] = log_pi[k] + log_B[k][o0]
    for t in range(1, T):
        ot = obs[t]
        for j in range(K):
            alpha[t][j] = _lse([alpha[t - 1][i] + log_A[i][j] for i in range(K)]) + log_B[j][ot]

    total_ll = _lse(alpha[T - 1])

    # 3. Backward in log-space
    beta = [[0.0] * K for _ in range(T)]
    for t in range(T - 2, -1, -1):
        ot1 = obs[t + 1]
        for i in range(K):
            beta[t][i] = _lse([log_A[i][j] + log_B[j][ot1] + beta[t + 1][j] for j in range(K)])

    posteriors = [
        [math.exp(alpha[t][k] + beta[t][k] - total_ll) for k in range(K)]
        for t in range(T)
    ]
    return {
        "viterbi_path": v_path,
        "viterbi_log_prob": float(v_logp),
        "total_log_likelihood": float(total_ll),
        "posteriors": posteriors,
    }
```""",
        "test_code": textwrap.dedent("""\
            import math, random
            def run_tests(sol):
                fn = sol.hmm_infer
                passed, total = 0, 4
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Small exact brute-force check (K=2, T=5 -> 32 paths)
                pi = [0.6, 0.4]
                A = [[0.7, 0.3], [0.4, 0.6]]
                B = [[0.5, 0.4, 0.1], [0.1, 0.3, 0.6]]
                obs1 = [0, 1, 2, 2, 0]
                lpi = [math.log(x) for x in pi]
                lA = [[math.log(x) for x in r] for r in A]
                lB = [[math.log(x) for x in r] for r in B]
                res1 = fn(lpi, lA, lB, obs1)

                # Brute force all 2^5 paths
                best_p, best_path = -1.0, None
                tot_p = 0.0
                post = [[0.0, 0.0] for _ in range(5)]
                for mask in range(32):
                    path = [(mask >> t) & 1 for t in range(5)]
                    p = pi[path[0]] * B[path[0]][obs1[0]]
                    for t in range(1, 5):
                        p *= A[path[t-1]][path[t]] * B[path[t]][obs1[t]]
                    tot_p += p
                    for t in range(5): post[t][path[t]] += p
                    if p > best_p: best_p, best_path = p, path
                for t in range(5):
                    for k in range(2): post[t][k] /= tot_p

                chk(res1["viterbi_path"] == best_path and abs(res1["viterbi_log_prob"] - math.log(best_p)) < 1e-10, "t1_viterbi")
                chk(abs(res1["total_log_likelihood"] - math.log(tot_p)) < 1e-10, "t2_ll")
                max_pe = max(abs(res1["posteriors"][t][k] - post[t][k]) for t in range(5) for k in range(2))
                chk(max_pe < 1e-10, f"t3_post:{max_pe}")

                # 2. Long sequence T=600 (linear space underflows to 0.0!)
                rng = random.Random(123)
                obs2 = [0 if (t // 50) % 2 == 0 else 2 for t in range(600)]
                res2 = fn(lpi, lA, lB, obs2)
                finite_ok = math.isfinite(res2["total_log_likelihood"]) and res2["total_log_likelihood"] < -500.0
                sum_ok = all(abs(sum(row) - 1.0) < 1e-9 for row in res2["posteriors"])
                # Viterbi log prob must be strictly <= total_log_likelihood
                order_ok = res2["viterbi_log_prob"] <= res2["total_log_likelihood"] + 1e-9
                # Dominant state should track regimes
                acc = sum(1 for t, z in enumerate(res2["viterbi_path"]) if z == ((t // 50) % 2)) / 600.0
                chk(finite_ok and sum_ok and order_ok and acc > 0.90, f"t4_long:ll={res2['total_log_likelihood']:.1f},acc={acc:.2f}")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    # 16. Min-Cost Max-Flow with Negative Edge Costs (Johnson Potentials + Dijkstra)
    tasks.append({
        "task_id": "sci_mcmf_johnson",
        "track": "systems_code",
        "family": "scicode_numeric",
        "lang": "python",
        "prompt": _py_prompt("""
Implement `min_cost_max_flow(n: int, edges: list[tuple[int, int, int, int]], s: int, t: int) -> tuple[int, int]` computing the exact Minimum-Cost Maximum-Flow on a directed network with integer capacities and integer costs (which MAY BE NEGATIVE, with no negative-cost cycles reachable from `s`).

Inputs:
- `n`: number of vertices `0 .. n-1`.
- `edges`: list of `(u, v, cap, cost)` directed edges (`cap >= 0`, `cost` may be negative, parallel edges between the same `(u, v)` are allowed!).
- `s`, `t`: source and sink vertex indices (`s != t`).

Requirements:
- Return `(max_flow, min_cost)` as a pair of Python `int`s.
- Use Bellman-Ford (or SPFA) to initialize Johnson node potentials for negative edge costs, then run successive shortest augmenting paths with Dijkstra (`heapq`) on non-negative reduced costs (updating potentials each iteration!).
- Must handle negative costs, parallel edges, disconnected graphs (`(0, 0)`), residual reverse-edge cancellation, and networks with `n = 80` efficiently.
"""),
        "oracle_output": """```python
import heapq


def min_cost_max_flow(
    n: int,
    edges: list[tuple[int, int, int, int]],
    s: int,
    t: int,
) -> tuple[int, int]:
    INF = 10**18
    # adj[u] stores [v, rev_idx, cap, cost]
    adj: list[list[list[int]]] = [[] for _ in range(n)]

    for u, v, cap, cost in edges:
        if cap <= 0:
            continue
        fwd = [v, len(adj[v]), int(cap), int(cost)]
        bwd = [u, len(adj[u]), 0, -int(cost)]
        adj[u].append(fwd)
        adj[v].append(bwd)

    # Initial Johnson potentials via Bellman-Ford from s
    pot = [INF] * n
    pot[s] = 0
    for _ in range(n - 1):
        changed = False
        for u in range(n):
            if pot[u] == INF:
                continue
            for v, _rev, cap, cost in adj[u]:
                if cap > 0 and pot[u] + cost < pot[v]:
                    pot[v] = pot[u] + cost
                    changed = True
        if not changed:
            break
    pot = [0 if p == INF else p for p in pot]

    total_flow = 0
    total_cost = 0

    while True:
        dist = [INF] * n
        parent_v = [-1] * n
        parent_e = [-1] * n
        dist[s] = 0
        pq: list[tuple[int, int]] = [(0, s)]

        while pq:
            d, u = heapq.heappop(pq)
            if d != dist[u]:
                continue
            for ei, (v, _rev, cap, cost) in enumerate(adj[u]):
                if cap <= 0:
                    continue
                rc = cost + pot[u] - pot[v]
                nd = d + rc
                if nd < dist[v]:
                    dist[v] = nd
                    parent_v[v] = u
                    parent_e[v] = ei
                    heapq.heappush(pq, (nd, v))

        if dist[t] == INF:
            break

        for i in range(n):
            if dist[i] < INF:
                pot[i] += dist[i]

        # Push bottleneck flow along shortest path
        push = INF
        cur = t
        while cur != s:
            u = parent_v[cur]
            ei = parent_e[cur]
            push = min(push, adj[u][ei][2])
            cur = u

        cur = t
        while cur != s:
            u = parent_v[cur]
            ei = parent_e[cur]
            e = adj[u][ei]
            e[2] -= push
            adj[cur][e[1]][2] += push
            cur = u

        total_flow += push
        total_cost += push * pot[t]

    return total_flow, total_cost
```""",
        "test_code": textwrap.dedent("""\
            def run_tests(sol):
                fn = sol.min_cost_max_flow
                passed, total = 0, 5
                errs = []
                def chk(c, m):
                    nonlocal passed
                    if c: passed += 1
                    else: errs.append(m)

                # 1. Classic reverse-edge cancellation diamond (greedy fails without residual back-edge!)
                e1 = [(0,1,2,1), (1,2,1,0), (2,3,2,1), (0,2,2,5), (1,3,2,5)]
                # Max flow = 4: push 1 on 0-1-2-3 (cost 2), then push 1 on 0-1-3 (6), 1 on 0-2-3 (6), 1 on 0-2-1-3 (canceling 1->2! cost 5+0+5=10) -> wait:
                # Better: max flow 4: (0->1:2, 0->2:2), (1->3:2, 2->3:2) -> 2*(1+5)+2*(5+1) = 24? Let's verify:
                # 0->1 cap2 cost1, 1->3 cap2 cost5 -> 2 flow = 12
                # 0->2 cap2 cost5, 2->3 cap2 cost1 -> 2 flow = 12 -> total 24!
                # Wait: path 0-1-2-3 sends 1 at cost 2; then 0-1-3 sends 1 at cost 6; 0-2-3 sends 1 at cost 6; now 0->2(1 left), 1->3(1 left), 2->1 residual(1, cost 0)! Sends 1 at cost 5+0+5=10 -> total = 2+6+6+10 = 24!
                chk(fn(4, e1, 0, 3) == (4, 24), f"t1_cancel:{fn(4, e1, 0, 3)}")

                # 2. Negative edge costs (bipartite assignment profit maximization)
                # Source 0 -> workers 1,2,3 (cap1,cost0); jobs 4,5,6 -> sink 7 (cap1,cost0)
                # Costs: w1->j4:-10, w1->j5:-5; w2->j4:-9, w2->j6:-8; w3->j5:-7, w3->j6:-6
                # Optimal matching: w1->j4(-10), w2->j6(-8), w3->j5(-7) => flow=3, cost=-25
                e2 = [
                    (0,1,1,0),(0,2,1,0),(0,3,1,0),
                    (1,4,1,-10),(1,5,1,-5),
                    (2,4,1,-9),(2,6,1,-8),
                    (3,5,1,-7),(3,6,1,-6),
                    (4,7,1,0),(5,7,1,0),(6,7,1,0),
                ]
                chk(fn(8, e2, 0, 7) == (3, -25), f"t2_neg:{fn(8, e2, 0, 7)}")

                # 3. Parallel edges with distinct costs (piecewise convex cost)
                e3 = [(0,1,2,1), (0,1,3,4), (0,1,2,-2), (1,2,5,3)]
                # Flow 5: take cap2@-2 (-4), cap2@1 (+2), cap1@4 (+4), plus 5*3=15 => cost 17
                chk(fn(3, e3, 0, 2) == (5, 17), f"t3_parallel:{fn(3, e3, 0, 2)}")

                # 4. Disconnected sink
                chk(fn(4, [(0,1,5,-3), (2,3,5,1)], 0, 3) == (0, 0), "t4_disc")

                # 5. Multi-stage supply chain with negative subsidies & bypass
                e5 = [
                    (0,1,10,0),(0,2,10,0),
                    (1,3,6,-5),(1,4,8,2),
                    (2,3,7,1),(2,4,9,-4),
                    (3,5,8,3),(4,5,10,1),
                    (3,4,5,-2),
                ]
                # Exact check: max flow = 18 (cap into sink=18, out of source=20, 1->3:6, 2->3:7, 1->4:8, 2->4:9)
                # Verify against pure Bellman-Ford MCMF reference
                f5, c5 = fn(6, e5, 0, 5)
                chk((f5, c5) == (18, -22), f"t5_chain:{(f5, c5)}")
                return {"ok": passed == total, "passed": passed, "total": total, "error": "; ".join(errs)}
        """),
    })

    return tasks


# ===========================================================================
# Family 3: sql_analytics_hard (8 tasks)
# ===========================================================================

def _build_sql_analytics_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 17. Recursive BOM Effective-Dated Cost Rollup with Scrap Markup
    tasks.append({
        "task_id": "sql_bom_rollup",
        "track": "systems_code",
        "family": "sql_analytics_hard",
        "lang": "sql",
        "prompt": _sql_prompt("""
Write a single SQLite 3 query computing the exact effective-dated Bill-of-Materials (BOM) manufacturing cost of every active top-level finished product as of `'2026-04-01'`.

Schema:
```sql
CREATE TABLE parts (
    part_id TEXT PRIMARY KEY,
    part_type TEXT NOT NULL,   -- 'FINISHED', 'SUBASSEMBLY', or 'RAW'
    is_active INTEGER NOT NULL -- 1=active, 0=discontinued
);
CREATE TABLE bom_edges (
    parent_id TEXT NOT NULL,
    child_id TEXT NOT NULL,
    qty REAL NOT NULL,         -- required child units per 1 parent unit
    scrap_rate REAL NOT NULL   -- e.g. 0.10 means multiply child requirement by (1 + 0.10)
);
CREATE TABLE raw_costs (
    part_id TEXT NOT NULL,
    effective_from TEXT NOT NULL, -- YYYY-MM-DD
    unit_cost REAL NOT NULL
);
```

Rules:
1. Only include `parts` with `part_type = 'FINISHED'` AND `is_active = 1`.
2. Traverse `bom_edges` recursively down to leaf `RAW` parts. Each edge multiplies cumulative quantity by `qty * (1.0 + scrap_rate)`.
3. For each `RAW` part, use its latest `raw_costs.unit_cost` whose `effective_from <= '2026-04-01'` (ignore future prices after `'2026-04-01'`).
4. Return exact columns: `finished_part_id`, `total_cost` (rounded to 2 decimal places with `ROUND(..., 2)`), ordered by `finished_part_id ASC`.
"""),
        "setup_sql": """
CREATE TABLE parts (part_id TEXT PRIMARY KEY, part_type TEXT NOT NULL, is_active INTEGER NOT NULL);
CREATE TABLE bom_edges (parent_id TEXT NOT NULL, child_id TEXT NOT NULL, qty REAL NOT NULL, scrap_rate REAL NOT NULL);
CREATE TABLE raw_costs (part_id TEXT NOT NULL, effective_from TEXT NOT NULL, unit_cost REAL NOT NULL);
INSERT INTO parts VALUES
  ('P1','FINISHED',1), ('P2','FINISHED',1), ('P3','FINISHED',0),
  ('S1','SUBASSEMBLY',1), ('S2','SUBASSEMBLY',1),
  ('R1','RAW',1), ('R2','RAW',1), ('R3','RAW',1);
INSERT INTO bom_edges VALUES
  ('P1','S1',2.0,0.0), ('P1','R3',3.0,0.10),
  ('S1','S2',1.5,0.10), ('S1','R1',4.0,0.05),
  ('S2','R1',2.0,0.0), ('S2','R2',5.0,0.20),
  ('P2','S2',3.0,0.0), ('P2','R2',2.0,0.0),
  ('P3','R1',10.0,0.0);
INSERT INTO raw_costs VALUES
  ('R1','2026-01-01',10.0), ('R1','2026-03-15',12.0), ('R1','2026-05-01',99.0),
  ('R2','2026-02-01',4.5),  ('R2','2026-04-01',5.0),
  ('R3','2026-01-10',8.0);
""",
        "oracle_sql": """
WITH RECURSIVE tree(finished_part_id, part_id, eff_qty) AS (
    SELECT part_id, part_id, 1.0
    FROM parts
    WHERE part_type = 'FINISHED' AND is_active = 1
    UNION ALL
    SELECT t.finished_part_id, e.child_id, t.eff_qty * e.qty * (1.0 + e.scrap_rate)
    FROM tree t
    JOIN bom_edges e ON e.parent_id = t.part_id
),
latest_raw AS (
    SELECT part_id, unit_cost
    FROM (
        SELECT part_id, unit_cost,
               ROW_NUMBER() OVER (PARTITION BY part_id ORDER BY effective_from DESC) AS rn
        FROM raw_costs
        WHERE effective_from <= '2026-04-01'
    )
    WHERE rn = 1
)
SELECT t.finished_part_id,
       ROUND(SUM(t.eff_qty * r.unit_cost), 2) AS total_cost
FROM tree t
JOIN parts p ON p.part_id = t.part_id AND p.part_type = 'RAW'
JOIN latest_raw r ON r.part_id = t.part_id
GROUP BY t.finished_part_id
ORDER BY t.finished_part_id ASC
""",
        "oracle_output": """```sql
WITH RECURSIVE tree(finished_part_id, part_id, eff_qty) AS (
    SELECT part_id, part_id, 1.0
    FROM parts
    WHERE part_type = 'FINISHED' AND is_active = 1
    UNION ALL
    SELECT t.finished_part_id, e.child_id, t.eff_qty * e.qty * (1.0 + e.scrap_rate)
    FROM tree t
    JOIN bom_edges e ON e.parent_id = t.part_id
),
latest_raw AS (
    SELECT part_id, unit_cost
    FROM (
        SELECT part_id, unit_cost,
               ROW_NUMBER() OVER (PARTITION BY part_id ORDER BY effective_from DESC) AS rn
        FROM raw_costs
        WHERE effective_from <= '2026-04-01'
    )
    WHERE rn = 1
)
SELECT t.finished_part_id,
       ROUND(SUM(t.eff_qty * r.unit_cost), 2) AS total_cost
FROM tree t
JOIN parts p ON p.part_id = t.part_id AND p.part_type = 'RAW'
JOIN latest_raw r ON r.part_id = t.part_id
GROUP BY t.finished_part_id
ORDER BY t.finished_part_id ASC;
```""",
    })

    # 18. 30-Minute Inactivity Sessionization & Bot/Refund-Adjusted Funnel
    tasks.append({
        "task_id": "sql_session_funnel",
        "track": "systems_code",
        "family": "sql_analytics_hard",
        "lang": "sql",
        "prompt": _sql_prompt("""
Write a single SQLite 3 query computing a 30-minute inactivity-sessionized conversion funnel per acquisition `channel`.

Schema:
```sql
CREATE TABLE users (
    user_id INTEGER PRIMARY KEY,
    channel TEXT NOT NULL,
    is_bot INTEGER NOT NULL -- 1=bot (exclude completely!), 0=human
);
CREATE TABLE events (
    event_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    event_type TEXT NOT NULL, -- 'view', 'cart', 'purchase', 'refund'
    ts_min INTEGER NOT NULL   -- integer epoch minutes
);
```

Rules:
1. Exclude all events from users where `is_bot = 1`.
2. Sessionize ONLY non-refund events (`event_type IN ('view', 'cart', 'purchase')`) per `user_id` ordered by `(ts_min, event_id)`: a new session starts whenever there is no prior event for that user OR `ts_min - prev_ts_min > 30` (strictly greater than 30 minutes).
3. A session is a `purchase_session` if it contains at least one `'purchase'` event.
4. A purchase session is **refunded** if the SAME `user_id` has ANY `'refund'` event whose `ts_min` falls within `[purchase_ts_min, purchase_ts_min + 1440]` (24 hours = 1440 minutes) of ANY `'purchase'` event in that session.
5. A `net_purchase_session` is a purchase session that is NOT refunded.
6. Return exact columns per `channel` (only channels with at least 1 human session):
   - `channel`
   - `total_sessions`
   - `cart_sessions` (sessions containing >=1 `'cart'` event)
   - `net_purchase_sessions`
   - `net_conversion_pct`: `ROUND(100.0 * net_purchase_sessions / total_sessions, 2)`
   Ordered by `channel ASC`.
"""),
        "setup_sql": """
CREATE TABLE users (user_id INTEGER PRIMARY KEY, channel TEXT NOT NULL, is_bot INTEGER NOT NULL);
CREATE TABLE events (event_id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, event_type TEXT NOT NULL, ts_min INTEGER NOT NULL);
INSERT INTO users VALUES (1,'organic',0),(2,'organic',0),(3,'organic',1),(4,'paid',0),(5,'paid',0);
INSERT INTO events VALUES
  -- user 1 (organic): sess1 [10,25,40] view,cart,purchase (refunded at 500 <= 40+1440!); sess2 [200,220] view,cart; sess3 [300,310,330] view,cart,purchase (clean!)
  (1,1,'view',10),(2,1,'cart',25),(3,1,'purchase',40),(4,1,'refund',500),
  (5,1,'view',200),(6,1,'cart',220),
  (7,1,'view',300),(8,1,'cart',310),(9,1,'purchase',330),
  -- user 2 (organic): sess1 [100,130] diff=30 SAME session! view,purchase (refund at 2000 > 130+1440 -> NOT refunded!)
  (10,2,'view',100),(11,2,'purchase',130),(12,2,'refund',2000),
  -- user 3 (bot): must ignore!
  (13,3,'view',10),(14,3,'cart',15),(15,3,'purchase',20),
  -- user 4 (paid): sess1 [50,60,70] view,cart,purchase (clean); sess2 [101] diff=31 NEW session! view
  (16,4,'view',50),(17,4,'cart',60),(18,4,'purchase',70),(19,4,'view',101),
  -- user 5 (paid): sess1 [10,15] view,cart
  (20,5,'view',10),(21,5,'cart',15);
""",
        "oracle_sql": """
WITH base AS (
    SELECT e.event_id, e.user_id, u.channel, e.event_type, e.ts_min,
           CASE
             WHEN LAG(e.ts_min) OVER (PARTITION BY e.user_id ORDER BY e.ts_min, e.event_id) IS NULL
               OR e.ts_min - LAG(e.ts_min) OVER (PARTITION BY e.user_id ORDER BY e.ts_min, e.event_id) > 30
             THEN 1 ELSE 0
           END AS is_new
    FROM events e
    JOIN users u ON u.user_id = e.user_id
    WHERE u.is_bot = 0 AND e.event_type IN ('view', 'cart', 'purchase')
),
sess_ev AS (
    SELECT *, SUM(is_new) OVER (PARTITION BY user_id ORDER BY ts_min, event_id) AS sess_num
    FROM base
),
sess_agg AS (
    SELECT s.user_id, s.channel, s.sess_num,
           MAX(CASE WHEN s.event_type = 'cart' THEN 1 ELSE 0 END) AS has_cart,
           MAX(CASE WHEN s.event_type = 'purchase' THEN 1 ELSE 0 END) AS has_purchase,
           MAX(CASE
                 WHEN s.event_type = 'purchase' AND EXISTS (
                   SELECT 1 FROM events r
                   WHERE r.user_id = s.user_id
                     AND r.event_type = 'refund'
                     AND r.ts_min BETWEEN s.ts_min AND s.ts_min + 1440
                 ) THEN 1 ELSE 0
               END) AS has_refund
    FROM sess_ev s
    GROUP BY s.user_id, s.channel, s.sess_num
)
SELECT channel,
       COUNT(*) AS total_sessions,
       SUM(has_cart) AS cart_sessions,
       SUM(CASE WHEN has_purchase = 1 AND has_refund = 0 THEN 1 ELSE 0 END) AS net_purchase_sessions,
       ROUND(100.0 * SUM(CASE WHEN has_purchase = 1 AND has_refund = 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS net_conversion_pct
FROM sess_agg
GROUP BY channel
ORDER BY channel ASC
""",
        "oracle_output": """```sql
WITH base AS (
    SELECT e.event_id, e.user_id, u.channel, e.event_type, e.ts_min,
           CASE
             WHEN LAG(e.ts_min) OVER (PARTITION BY e.user_id ORDER BY e.ts_min, e.event_id) IS NULL
               OR e.ts_min - LAG(e.ts_min) OVER (PARTITION BY e.user_id ORDER BY e.ts_min, e.event_id) > 30
             THEN 1 ELSE 0
           END AS is_new
    FROM events e
    JOIN users u ON u.user_id = e.user_id
    WHERE u.is_bot = 0 AND e.event_type IN ('view', 'cart', 'purchase')
),
sess_ev AS (
    SELECT *, SUM(is_new) OVER (PARTITION BY user_id ORDER BY ts_min, event_id) AS sess_num
    FROM base
),
sess_agg AS (
    SELECT s.user_id, s.channel, s.sess_num,
           MAX(CASE WHEN s.event_type = 'cart' THEN 1 ELSE 0 END) AS has_cart,
           MAX(CASE WHEN s.event_type = 'purchase' THEN 1 ELSE 0 END) AS has_purchase,
           MAX(CASE
                 WHEN s.event_type = 'purchase' AND EXISTS (
                   SELECT 1 FROM events r
                   WHERE r.user_id = s.user_id
                     AND r.event_type = 'refund'
                     AND r.ts_min BETWEEN s.ts_min AND s.ts_min + 1440
                 ) THEN 1 ELSE 0
               END) AS has_refund
    FROM sess_ev s
    GROUP BY s.user_id, s.channel, s.sess_num
)
SELECT channel,
       COUNT(*) AS total_sessions,
       SUM(has_cart) AS cart_sessions,
       SUM(CASE WHEN has_purchase = 1 AND has_refund = 0 THEN 1 ELSE 0 END) AS net_purchase_sessions,
       ROUND(100.0 * SUM(CASE WHEN has_purchase = 1 AND has_refund = 0 THEN 1 ELSE 0 END) / COUNT(*), 2) AS net_conversion_pct
FROM sess_agg
GROUP BY channel
ORDER BY channel ASC;
```""",
    })

    # 19. Multi-currency Ledger with Point-in-Time AS-OF FX Join & Running Balance
    tasks.append({
        "task_id": "sql_fx_ledger",
        "track": "systems_code",
        "family": "sql_analytics_hard",
        "lang": "sql",
        "prompt": _sql_prompt("""
Write a single SQLite 3 query converting non-voided multi-currency ledger entries into USD using a point-in-time AS-OF FX lookup and computing per-account running USD balance.

Schema:
```sql
CREATE TABLE ledger (
    txn_id INTEGER PRIMARY KEY,
    account_id TEXT NOT NULL,
    txn_date TEXT NOT NULL,   -- YYYY-MM-DD
    currency TEXT NOT NULL,   -- 'USD', 'EUR', 'GBP', etc.
    amount REAL NOT NULL,     -- signed (+ credit, - debit)
    is_void INTEGER NOT NULL  -- 1=voided (exclude!), 0=valid
);
CREATE TABLE fx_rates (
    currency TEXT NOT NULL,
    rate_date TEXT NOT NULL,  -- YYYY-MM-DD (published on business days only!)
    usd_per_unit REAL NOT NULL
);
```

Rules:
1. Exclude rows where `is_void = 1`.
2. For `currency = 'USD'`, the FX rate is `1.0` (USD may NOT appear in `fx_rates`).
3. For any non-USD currency, join against the `fx_rates` row for that currency with the LATEST `rate_date <= ledger.txn_date` (weekends/holidays fall back to the prior available rate!).
4. Compute `usd_amount = ROUND(amount * fx_rate, 2)` for each transaction, and `running_usd_balance = ROUND(SUM(ROUND(amount * fx_rate, 2)) OVER (PARTITION BY account_id ORDER BY txn_date, txn_id), 2)`.
5. Return exact columns: `account_id`, `txn_id`, `txn_date`, `usd_amount`, `running_usd_balance`, ordered by `account_id ASC, txn_date ASC, txn_id ASC`.
"""),
        "setup_sql": """
CREATE TABLE ledger (txn_id INTEGER PRIMARY KEY, account_id TEXT NOT NULL, txn_date TEXT NOT NULL, currency TEXT NOT NULL, amount REAL NOT NULL, is_void INTEGER NOT NULL);
CREATE TABLE fx_rates (currency TEXT NOT NULL, rate_date TEXT NOT NULL, usd_per_unit REAL NOT NULL);
INSERT INTO fx_rates VALUES
  ('EUR','2026-01-02',1.10), ('EUR','2026-01-05',1.12), ('EUR','2026-01-08',1.08),
  ('GBP','2026-01-02',1.25), ('GBP','2026-01-06',1.30);
INSERT INTO ledger VALUES
  (1,'A1','2026-01-03','EUR',100.0,0),   -- Saturday! uses 2026-01-02 rate 1.10 -> 110.00
  (2,'A1','2026-01-04','USD',50.0,0),    -- USD -> 50.00 (run 160.00)
  (3,'A1','2026-01-05','EUR',-25.0,0),   -- uses 1.12 -> -28.00 (run 132.00)
  (4,'A1','2026-01-06','GBP',200.0,1),   -- VOID! exclude
  (5,'A1','2026-01-07','GBP',40.0,0),    -- uses 2026-01-06 rate 1.30 -> 52.00 (run 184.00)
  (6,'A2','2026-01-04','GBP',80.0,0),    -- uses 1.25 -> 100.00
  (7,'A2','2026-01-09','EUR',-50.0,0);   -- uses 2026-01-08 rate 1.08 -> -54.00 (run 46.00)
""",
        "oracle_sql": """
WITH priced AS (
    SELECT l.account_id, l.txn_id, l.txn_date,
           ROUND(
             l.amount * CASE
               WHEN l.currency = 'USD' THEN 1.0
               ELSE (
                 SELECT f.usd_per_unit
                 FROM fx_rates f
                 WHERE f.currency = l.currency AND f.rate_date <= l.txn_date
                 ORDER BY f.rate_date DESC
                 LIMIT 1
               )
             END, 2
           ) AS usd_amount
    FROM ledger l
    WHERE l.is_void = 0
)
SELECT account_id, txn_id, txn_date, usd_amount,
       ROUND(SUM(usd_amount) OVER (PARTITION BY account_id ORDER BY txn_date, txn_id), 2) AS running_usd_balance
FROM priced
ORDER BY account_id ASC, txn_date ASC, txn_id ASC
""",
        "oracle_output": """```sql
WITH priced AS (
    SELECT l.account_id, l.txn_id, l.txn_date,
           ROUND(
             l.amount * CASE
               WHEN l.currency = 'USD' THEN 1.0
               ELSE (
                 SELECT f.usd_per_unit
                 FROM fx_rates f
                 WHERE f.currency = l.currency AND f.rate_date <= l.txn_date
                 ORDER BY f.rate_date DESC
                 LIMIT 1
               )
             END, 2
           ) AS usd_amount
    FROM ledger l
    WHERE l.is_void = 0
)
SELECT account_id, txn_id, txn_date, usd_amount,
       ROUND(SUM(usd_amount) OVER (PARTITION BY account_id ORDER BY txn_date, txn_id), 2) AS running_usd_balance
FROM priced
ORDER BY account_id ASC, txn_date ASC, txn_id ASC;
```""",
    })

    # 20. Pure-SQL Temporal Interval Coalescing (Contained Intervals + Window Clamping!)
    tasks.append({
        "task_id": "sql_interval_coalesce",
        "track": "systems_code",
        "family": "sql_analytics_hard",
        "lang": "sql",
        "prompt": _sql_prompt("""
Write a single SQLite 3 query coalescing overlapping, adjacent, and **nested/completely contained** outage intervals per `service_id`, clamped to the SLA reporting window `[0, 10080]` (1 week = 10,080 minutes).

Schema:
```sql
CREATE TABLE outages (
    outage_id INTEGER PRIMARY KEY,
    service_id TEXT NOT NULL,
    start_min INTEGER NOT NULL,
    end_min INTEGER NOT NULL -- always end_min > start_min
);
```

Rules:
1. Clamp every interval to `[0, 10080]`: `c_start = MAX(0, start_min)`, `c_end = MIN(10080, end_min)`. Discard any interval with `c_start >= c_end` (completely outside the SLA window).
2. Merge overlapping OR touching (`next_start <= running_max_end`) intervals per `service_id`. Note: intervals may be completely contained inside an earlier wider interval (e.g. `[10, 100]` followed by `[20, 30]` followed by `[50, 120]` must all merge into ONE interval `[10, 120]` — a naive `LAG(end_min)` check fails!).
3. For each `service_id` that has at least 1 clamped outage minute, return exact columns:
   - `service_id`
   - `merged_count` (number of disjoint merged intervals)
   - `total_downtime_min` (sum of `merged_end - merged_start`)
   - `uptime_pct`: `ROUND(100.0 * (10080 - total_downtime_min) / 10080.0, 4)`
   Ordered by `service_id ASC`.
"""),
        "setup_sql": """
CREATE TABLE outages (outage_id INTEGER PRIMARY KEY, service_id TEXT NOT NULL, start_min INTEGER NOT NULL, end_min INTEGER NOT NULL);
INSERT INTO outages VALUES
  -- svcA: [10,100], contained [20,30], overlapping [50,120] -> ONE interval [10,120] (110m); touching [120,150] -> [10,150] (140m); separate [500,560] (60m) -> total 200m, 2 intervals
  (1,'svcA',10,100), (2,'svcA',20,30), (3,'svcA',50,120), (4,'svcA',120,150), (5,'svcA',500,560),
  -- svcB: clamped at both ends [-50, 40] -> [0,40]; [10050, 10200] -> [10050,10080]; outside [10080,10100] discarded -> total 70m, 2 intervals
  (6,'svcB',-50,40), (7,'svcB',10050,10200), (8,'svcB',10080,10100),
  -- svcC: completely outside window [-20, 0] -> must NOT appear!
  (9,'svcC',-20,0);
""",
        "oracle_sql": """
WITH clamped AS (
    SELECT service_id,
           MAX(0, start_min) AS s,
           MIN(10080, end_min) AS e
    FROM outages
    WHERE MAX(0, start_min) < MIN(10080, end_min)
),
marked AS (
    SELECT service_id, s, e,
           MAX(e) OVER (
             PARTITION BY service_id
             ORDER BY s, e
             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
           ) AS prev_max_e
    FROM clamped
),
islands AS (
    SELECT service_id, s, e,
           SUM(CASE WHEN prev_max_e IS NULL OR s > prev_max_e THEN 1 ELSE 0 END)
             OVER (PARTITION BY service_id ORDER BY s, e ROWS UNBOUNDED PRECEDING) AS grp
    FROM marked
),
merged AS (
    SELECT service_id, grp, MIN(s) AS ms, MAX(e) AS me
    FROM islands
    GROUP BY service_id, grp
)
SELECT service_id,
       COUNT(*) AS merged_count,
       SUM(me - ms) AS total_downtime_min,
       ROUND(100.0 * (10080 - SUM(me - ms)) / 10080.0, 4) AS uptime_pct
FROM merged
GROUP BY service_id
ORDER BY service_id ASC
""",
        "oracle_output": """```sql
WITH clamped AS (
    SELECT service_id,
           MAX(0, start_min) AS s,
           MIN(10080, end_min) AS e
    FROM outages
    WHERE MAX(0, start_min) < MIN(10080, end_min)
),
marked AS (
    SELECT service_id, s, e,
           MAX(e) OVER (
             PARTITION BY service_id
             ORDER BY s, e
             ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
           ) AS prev_max_e
    FROM clamped
),
islands AS (
    SELECT service_id, s, e,
           SUM(CASE WHEN prev_max_e IS NULL OR s > prev_max_e THEN 1 ELSE 0 END)
             OVER (PARTITION BY service_id ORDER BY s, e ROWS UNBOUNDED PRECEDING) AS grp
    FROM marked
),
merged AS (
    SELECT service_id, grp, MIN(s) AS ms, MAX(e) AS me
    FROM islands
    GROUP BY service_id, grp
)
SELECT service_id,
       COUNT(*) AS merged_count,
       SUM(me - ms) AS total_downtime_min,
       ROUND(100.0 * (10080 - SUM(me - ms)) / 10080.0, 4) AS uptime_pct
FROM merged
GROUP BY service_id
ORDER BY service_id ASC;
```""",
    })

    # 21. Monthly Subscription Cohort Retention vs Reactivation
    tasks.append({
        "task_id": "sql_cohort_reactivation",
        "track": "systems_code",
        "family": "sql_analytics_hard",
        "lang": "sql",
        "prompt": _sql_prompt("""
Write a single SQLite 3 query computing monthly subscription cohort metrics separating **retained** users from **reactivated** users.

Schema:
```sql
CREATE TABLE invoices (
    invoice_id INTEGER PRIMARY KEY,
    user_id INTEGER NOT NULL,
    month_idx INTEGER NOT NULL, -- sequential integer month (e.g. 1=Jan, 2=Feb, 3=Mar, 4=Apr)
    status TEXT NOT NULL        -- 'paid', 'trial', 'refunded'
);
```

Rules:
1. A user is **active** in `month_idx` iff they have at least one invoice with `status = 'paid'` in that month (ignore `'trial'` and `'refunded'`; deduplicate multiple paid invoices for the same `(user_id, month_idx)`).
2. A user's `cohort_month` is their earliest active `month_idx`.
3. For each active `(user_id, month_idx)` where `month_idx > cohort_month` (post-signup months only!):
   - Classify the user as **retained** in `month_idx` iff they were ALSO active in `month_idx - 1`.
   - Classify the user as **reactivated** in `month_idx` iff they were NOT active in `month_idx - 1` (they churned for >=1 month and returned!).
4. Return exact columns for every `(cohort_month, month_idx)` pair that has at least 1 active post-signup user:
   - `cohort_month`
   - `month_idx`
   - `months_since_cohort` (`month_idx - cohort_month`)
   - `cohort_size` (total distinct users belonging to `cohort_month`)
   - `retained_users`
   - `reactivated_users`
   Ordered by `cohort_month ASC, month_idx ASC`.
"""),
        "setup_sql": """
CREATE TABLE invoices (invoice_id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, month_idx INTEGER NOT NULL, status TEXT NOT NULL);
INSERT INTO invoices VALUES
  -- u1: cohort 1; active 1,2,4 (m2 retained, m4 reactivated!)
  (1,1,1,'paid'),(2,1,1,'paid'),(3,1,2,'paid'),(4,1,3,'refunded'),(5,1,4,'paid'),
  -- u2: cohort 1; active 1,2,3,4 (all retained)
  (6,2,1,'paid'),(7,2,2,'paid'),(8,2,3,'paid'),(9,2,4,'paid'),
  -- u3: trial in m1, first paid in m2 -> cohort 2! active 2,4 (m4 reactivated)
  (10,3,1,'trial'),(11,3,2,'paid'),(12,3,4,'paid'),
  -- u4: cohort 1; active only m1 (churned)
  (13,4,1,'paid'),
  -- u5: cohort 2; active 2,3 (m3 retained)
  (14,5,2,'paid'),(15,5,3,'paid');
""",
        "oracle_sql": """
WITH active AS (
    SELECT DISTINCT user_id, month_idx
    FROM invoices
    WHERE status = 'paid'
),
cohorts AS (
    SELECT user_id, MIN(month_idx) AS cohort_month
    FROM active
    GROUP BY user_id
),
cohort_sizes AS (
    SELECT cohort_month, COUNT(*) AS cohort_size
    FROM cohorts
    GROUP BY cohort_month
),
classified AS (
    SELECT c.cohort_month, a.month_idx, a.user_id,
           CASE WHEN prev.user_id IS NOT NULL THEN 1 ELSE 0 END AS is_retained,
           CASE WHEN prev.user_id IS NULL THEN 1 ELSE 0 END AS is_reactivated
    FROM active a
    JOIN cohorts c ON c.user_id = a.user_id
    LEFT JOIN active prev ON prev.user_id = a.user_id AND prev.month_idx = a.month_idx - 1
    WHERE a.month_idx > c.cohort_month
)
SELECT cl.cohort_month,
       cl.month_idx,
       cl.month_idx - cl.cohort_month AS months_since_cohort,
       cs.cohort_size,
       SUM(cl.is_retained) AS retained_users,
       SUM(cl.is_reactivated) AS reactivated_users
FROM classified cl
JOIN cohort_sizes cs ON cs.cohort_month = cl.cohort_month
GROUP BY cl.cohort_month, cl.month_idx, cs.cohort_size
ORDER BY cl.cohort_month ASC, cl.month_idx ASC
""",
        "oracle_output": """```sql
WITH active AS (
    SELECT DISTINCT user_id, month_idx
    FROM invoices
    WHERE status = 'paid'
),
cohorts AS (
    SELECT user_id, MIN(month_idx) AS cohort_month
    FROM active
    GROUP BY user_id
),
cohort_sizes AS (
    SELECT cohort_month, COUNT(*) AS cohort_size
    FROM cohorts
    GROUP BY cohort_month
),
classified AS (
    SELECT c.cohort_month, a.month_idx, a.user_id,
           CASE WHEN prev.user_id IS NOT NULL THEN 1 ELSE 0 END AS is_retained,
           CASE WHEN prev.user_id IS NULL THEN 1 ELSE 0 END AS is_reactivated
    FROM active a
    JOIN cohorts c ON c.user_id = a.user_id
    LEFT JOIN active prev ON prev.user_id = a.user_id AND prev.month_idx = a.month_idx - 1
    WHERE a.month_idx > c.cohort_month
)
SELECT cl.cohort_month,
       cl.month_idx,
       cl.month_idx - cl.cohort_month AS months_since_cohort,
       cs.cohort_size,
       SUM(cl.is_retained) AS retained_users,
       SUM(cl.is_reactivated) AS reactivated_users
FROM classified cl
JOIN cohort_sizes cs ON cs.cohort_month = cl.cohort_month
GROUP BY cl.cohort_month, cl.month_idx, cs.cohort_size
ORDER BY cl.cohort_month ASC, cl.month_idx ASC;
```""",
    })

    # 22. Hierarchical Org Budget Rollup & Subtree Cap Overrun
    tasks.append({
        "task_id": "sql_org_budget_rollup",
        "track": "systems_code",
        "family": "sql_analytics_hard",
        "lang": "sql",
        "prompt": _sql_prompt("""
Write a single SQLite 3 query rolling up direct and hierarchical subtree spend across an organization tree and computing budget cap overruns.

Schema:
```sql
CREATE TABLE departments (
    dept_id INTEGER PRIMARY KEY,
    dept_name TEXT NOT NULL,
    parent_dept_id INTEGER,   -- NULL for root department(s)
    budget_cap REAL NOT NULL
);
CREATE TABLE expenses (
    expense_id INTEGER PRIMARY KEY,
    dept_id INTEGER NOT NULL,
    amount REAL NOT NULL,
    approved INTEGER NOT NULL -- 1=approved (include), 0=rejected (exclude!)
);
```

Rules:
1. Only include `expenses` with `approved = 1`. Departments with no expenses have `direct_spend = 0.0`.
2. `depth` is `0` for root departments (`parent_dept_id IS NULL`), `1` for their children, etc.
3. `subtree_spend` for department `D` is the sum of `direct_spend` of `D` PLUS all its descendants at any depth.
4. `over_cap_amount` is `ROUND(MAX(0.0, subtree_spend - budget_cap), 2)`.
5. Return exact columns for ALL departments:
   - `dept_id`, `dept_name`, `depth`, `direct_spend` (rounded to 2 dec), `subtree_spend` (rounded to 2 dec), `over_cap_amount`
   Ordered by `dept_id ASC`.
"""),
        "setup_sql": """
CREATE TABLE departments (dept_id INTEGER PRIMARY KEY, dept_name TEXT NOT NULL, parent_dept_id INTEGER, budget_cap REAL NOT NULL);
CREATE TABLE expenses (expense_id INTEGER PRIMARY KEY, dept_id INTEGER NOT NULL, amount REAL NOT NULL, approved INTEGER NOT NULL);
INSERT INTO departments VALUES
  (1,'HQ',NULL,1000.0), (2,'Eng',1,600.0), (3,'Sales',1,350.0),
  (4,'Infra',2,250.0), (5,'ML',2,400.0), (6,'GPU',5,150.0);
INSERT INTO expenses VALUES
  (1,1,100.0,1), (2,1,500.0,0),
  (3,2,50.0,1),
  (4,4,280.0,1),
  (5,5,120.0,1), (6,6,200.0,1), (7,6,30.0,0),
  (8,3,300.0,1);
""",
        "oracle_sql": """
WITH RECURSIVE dept_depth(dept_id, depth) AS (
    SELECT dept_id, 0 FROM departments WHERE parent_dept_id IS NULL
    UNION ALL
    SELECT d.dept_id, dd.depth + 1
    FROM departments d
    JOIN dept_depth dd ON dd.dept_id = d.parent_dept_id
),
closure(ancestor_id, descendant_id) AS (
    SELECT dept_id, dept_id FROM departments
    UNION ALL
    SELECT c.ancestor_id, d.dept_id
    FROM closure c
    JOIN departments d ON d.parent_dept_id = c.descendant_id
),
direct AS (
    SELECT d.dept_id, COALESCE(SUM(CASE WHEN e.approved = 1 THEN e.amount ELSE 0.0 END), 0.0) AS direct_spend
    FROM departments d
    LEFT JOIN expenses e ON e.dept_id = d.dept_id
    GROUP BY d.dept_id
),
subtree AS (
    SELECT c.ancestor_id AS dept_id, SUM(dr.direct_spend) AS subtree_spend
    FROM closure c
    JOIN direct dr ON dr.dept_id = c.descendant_id
    GROUP BY c.ancestor_id
)
SELECT d.dept_id,
       d.dept_name,
       dd.depth,
       ROUND(dr.direct_spend, 2) AS direct_spend,
       ROUND(st.subtree_spend, 2) AS subtree_spend,
       ROUND(MAX(0.0, st.subtree_spend - d.budget_cap), 2) AS over_cap_amount
FROM departments d
JOIN dept_depth dd ON dd.dept_id = d.dept_id
JOIN direct dr ON dr.dept_id = d.dept_id
JOIN subtree st ON st.dept_id = d.dept_id
ORDER BY d.dept_id ASC
""",
        "oracle_output": """```sql
WITH RECURSIVE dept_depth(dept_id, depth) AS (
    SELECT dept_id, 0 FROM departments WHERE parent_dept_id IS NULL
    UNION ALL
    SELECT d.dept_id, dd.depth + 1
    FROM departments d
    JOIN dept_depth dd ON dd.dept_id = d.parent_dept_id
),
closure(ancestor_id, descendant_id) AS (
    SELECT dept_id, dept_id FROM departments
    UNION ALL
    SELECT c.ancestor_id, d.dept_id
    FROM closure c
    JOIN departments d ON d.parent_dept_id = c.descendant_id
),
direct AS (
    SELECT d.dept_id, COALESCE(SUM(CASE WHEN e.approved = 1 THEN e.amount ELSE 0.0 END), 0.0) AS direct_spend
    FROM departments d
    LEFT JOIN expenses e ON e.dept_id = d.dept_id
    GROUP BY d.dept_id
),
subtree AS (
    SELECT c.ancestor_id AS dept_id, SUM(dr.direct_spend) AS subtree_spend
    FROM closure c
    JOIN direct dr ON dr.dept_id = c.descendant_id
    GROUP BY c.ancestor_id
)
SELECT d.dept_id,
       d.dept_name,
       dd.depth,
       ROUND(dr.direct_spend, 2) AS direct_spend,
       ROUND(st.subtree_spend, 2) AS subtree_spend,
       ROUND(MAX(0.0, st.subtree_spend - d.budget_cap), 2) AS over_cap_amount
FROM departments d
JOIN dept_depth dd ON dd.dept_id = d.dept_id
JOIN direct dr ON dr.dept_id = d.dept_id
JOIN subtree st ON st.dept_id = d.dept_id
ORDER BY d.dept_id ASC;
```""",
    })

    # 23. Pure-SQL FIFO Lot Matching & Realized PnL
    tasks.append({
        "task_id": "sql_fifo_lot_pnl",
        "track": "systems_code",
        "family": "sql_analytics_hard",
        "lang": "sql",
        "prompt": _sql_prompt("""
Write a single SQLite 3 query performing exact **FIFO (First-In, First-Out) lot matching** on stock trades to compute realized PnL and remaining inventory cost basis per `symbol`.

Schema:
```sql
CREATE TABLE trades (
    trade_id INTEGER PRIMARY KEY,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,    -- 'BUY' or 'SELL'
    qty INTEGER NOT NULL,  -- positive integer shares
    price REAL NOT NULL,   -- execution price per share
    trade_ts INTEGER NOT NULL
);
```

Rules:
1. Process `BUY` and `SELL` trades per `symbol` in FIFO order `(trade_ts ASC, trade_id ASC)`. Assume sells never exceed prior cumulative buys (no shorting).
2. Each `SELL` consumes the earliest remaining unconsumed `BUY` shares (potentially spanning multiple `BUY` lots; conversely, one `BUY` lot may be partially consumed by multiple `SELL`s).
3. For every `symbol` present in `trades`, return exact columns:
   - `symbol`
   - `total_sold_qty` (0 if no sells)
   - `realized_pnl`: `ROUND(SUM(matched_qty * (sell_price - buy_price)), 2)` (`0.0` if no sells)
   - `remaining_qty`: total bought qty minus total sold qty
   - `remaining_cost_basis`: `ROUND(sum of unconsumed buy_qty * buy_price, 2)` (`0.0` if fully sold)
   Ordered by `symbol ASC`.
"""),
        "setup_sql": """
CREATE TABLE trades (trade_id INTEGER PRIMARY KEY, symbol TEXT NOT NULL, side TEXT NOT NULL, qty INTEGER NOT NULL, price REAL NOT NULL, trade_ts INTEGER NOT NULL);
INSERT INTO trades VALUES
  -- AAPL: Buy 10@100, Buy 20@120, Sell 15@130 (10@100->+300, 5@120->+50), Buy 10@110, Sell 20@125 (15@120->+75, 5@110->+75)
  -- Realized PnL = 300+50+75+75 = 500.0; sold=35; rem=5@110 = 550.0
  (1,'AAPL','BUY',10,100.0,1),
  (2,'AAPL','BUY',20,120.0,2),
  (3,'AAPL','SELL',15,130.0,3),
  (4,'AAPL','BUY',10,110.0,4),
  (5,'AAPL','SELL',20,125.0,5),
  -- MSFT: Buy 8@200, Sell 8@190 -> PnL=-80.0, sold=8, rem=0, basis=0.0
  (6,'MSFT','BUY',8,200.0,1),
  (7,'MSFT','SELL',8,190.0,2),
  -- NVDA: Buy 5@500, Buy 5@520, no sells -> PnL=0.0, sold=0, rem=10, basis=5100.0
  (8,'NVDA','BUY',5,500.0,1),
  (9,'NVDA','BUY',5,520.0,2);
""",
        "oracle_sql": """
WITH buys AS (
    SELECT symbol, trade_id, qty, price,
           SUM(qty) OVER (PARTITION BY symbol ORDER BY trade_ts, trade_id) - qty AS b_lo,
           SUM(qty) OVER (PARTITION BY symbol ORDER BY trade_ts, trade_id) AS b_hi
    FROM trades
    WHERE side = 'BUY'
),
sells AS (
    SELECT symbol, trade_id, qty, price,
           SUM(qty) OVER (PARTITION BY symbol ORDER BY trade_ts, trade_id) - qty AS s_lo,
           SUM(qty) OVER (PARTITION BY symbol ORDER BY trade_ts, trade_id) AS s_hi
    FROM trades
    WHERE side = 'SELL'
),
matched AS (
    SELECT b.symbol,
           MIN(b.b_hi, s.s_hi) - MAX(b.b_lo, s.s_lo) AS m_qty,
           b.price AS b_price,
           s.price AS s_price
    FROM buys b
    JOIN sells s
      ON b.symbol = s.symbol
     AND b.b_lo < s.s_hi
     AND s.s_lo < b.b_hi
),
sym_totals AS (
    SELECT symbol,
           SUM(CASE WHEN side = 'BUY' THEN qty ELSE 0 END) AS total_buy_qty,
           SUM(CASE WHEN side = 'SELL' THEN qty ELSE 0 END) AS total_sold_qty,
           SUM(CASE WHEN side = 'BUY' THEN qty * price ELSE 0.0 END) AS total_buy_cost
    FROM trades
    GROUP BY symbol
),
pnl_agg AS (
    SELECT symbol,
           SUM(m_qty * (s_price - b_price)) AS realized_pnl,
           SUM(m_qty * b_price) AS consumed_cost
    FROM matched
    GROUP BY symbol
)
SELECT st.symbol,
       st.total_sold_qty,
       ROUND(COALESCE(p.realized_pnl, 0.0), 2) AS realized_pnl,
       st.total_buy_qty - st.total_sold_qty AS remaining_qty,
       ROUND(st.total_buy_cost - COALESCE(p.consumed_cost, 0.0), 2) AS remaining_cost_basis
FROM sym_totals st
LEFT JOIN pnl_agg p ON p.symbol = st.symbol
ORDER BY st.symbol ASC
""",
        "oracle_output": """```sql
WITH buys AS (
    SELECT symbol, trade_id, qty, price,
           SUM(qty) OVER (PARTITION BY symbol ORDER BY trade_ts, trade_id) - qty AS b_lo,
           SUM(qty) OVER (PARTITION BY symbol ORDER BY trade_ts, trade_id) AS b_hi
    FROM trades
    WHERE side = 'BUY'
),
sells AS (
    SELECT symbol, trade_id, qty, price,
           SUM(qty) OVER (PARTITION BY symbol ORDER BY trade_ts, trade_id) - qty AS s_lo,
           SUM(qty) OVER (PARTITION BY symbol ORDER BY trade_ts, trade_id) AS s_hi
    FROM trades
    WHERE side = 'SELL'
),
matched AS (
    SELECT b.symbol,
           MIN(b.b_hi, s.s_hi) - MAX(b.b_lo, s.s_lo) AS m_qty,
           b.price AS b_price,
           s.price AS s_price
    FROM buys b
    JOIN sells s
      ON b.symbol = s.symbol
     AND b.b_lo < s.s_hi
     AND s.s_lo < b.b_hi
),
sym_totals AS (
    SELECT symbol,
           SUM(CASE WHEN side = 'BUY' THEN qty ELSE 0 END) AS total_buy_qty,
           SUM(CASE WHEN side = 'SELL' THEN qty ELSE 0 END) AS total_sold_qty,
           SUM(CASE WHEN side = 'BUY' THEN qty * price ELSE 0.0 END) AS total_buy_cost
    FROM trades
    GROUP BY symbol
),
pnl_agg AS (
    SELECT symbol,
           SUM(m_qty * (s_price - b_price)) AS realized_pnl,
           SUM(m_qty * b_price) AS consumed_cost
    FROM matched
    GROUP BY symbol
)
SELECT st.symbol,
       st.total_sold_qty,
       ROUND(COALESCE(p.realized_pnl, 0.0), 2) AS realized_pnl,
       st.total_buy_qty - st.total_sold_qty AS remaining_qty,
       ROUND(st.total_buy_cost - COALESCE(p.consumed_cost, 0.0), 2) AS remaining_cost_basis
FROM sym_totals st
LEFT JOIN pnl_agg p ON p.symbol = st.symbol
ORDER BY st.symbol ASC;
```""",
    })

    # 24. Pure-SQL Project DAG Critical Path (Earliest Start/Finish, Slack & Critical Flag!)
    tasks.append({
        "task_id": "sql_dag_critical_path",
        "track": "systems_code",
        "family": "sql_analytics_hard",
        "lang": "sql",
        "prompt": _sql_prompt("""
Write a single SQLite 3 query performing Critical Path Method (CPM) scheduling on a project task DAG (`tasks` + `deps`).

Schema:
```sql
CREATE TABLE tasks (
    task_id TEXT PRIMARY KEY,
    duration INTEGER NOT NULL -- positive integer days
);
CREATE TABLE deps (
    task_id TEXT NOT NULL,    -- task that depends on prereq_id
    prereq_id TEXT NOT NULL   -- must finish before task_id starts
);
```

Rules (standard CPM on an acyclic DAG):
1. `earliest_start` (ES): `0` if a task has no prerequisites; otherwise `MAX(earliest_finish)` over all its prerequisites.
2. `earliest_finish` (EF): `earliest_start + duration`.
3. `project_makespan`: `MAX(earliest_finish)` across ALL tasks in the project.
4. `latest_finish` (LF): `project_makespan` if no task depends on this task; otherwise `MIN(latest_start)` over all tasks that depend on it.
5. `latest_start` (LS): `latest_finish - duration`.
6. `slack`: `latest_start - earliest_start` (`0` iff the task lies on a critical path!).
7. Return exact columns for every task:
   - `task_id`, `earliest_start`, `earliest_finish`, `latest_start`, `latest_finish`, `slack`
   Ordered by `task_id ASC`.
"""),
        "setup_sql": """
CREATE TABLE tasks (task_id TEXT PRIMARY KEY, duration INTEGER NOT NULL);
CREATE TABLE deps (task_id TEXT NOT NULL, prereq_id TEXT NOT NULL);
INSERT INTO tasks VALUES
  ('T1',3), ('T2',5), ('T3',2), ('T4',6), ('T5',4), ('T6',3), ('T7',5);
INSERT INTO deps VALUES
  ('T2','T1'), ('T3','T1'),
  ('T4','T2'), ('T4','T3'),
  ('T5','T3'),
  ('T6','T4'), ('T6','T5');
-- T7 is an independent parallel task (dur 5) -> ES=0, EF=5, LF=17, LS=12, slack=12!
-- Critical path: T1(0..3) -> T2(3..8) -> T4(8..14) -> T6(14..17), makespan=17!
-- T3: ES=3, EF=5; T4 needs at 8, T5 needs at 10 -> LF=8, LS=6, slack=3
-- T5: ES=5, EF=9; T6 needs at 14 -> LF=14, LS=10, slack=5
""",
        "oracle_sql": """
WITH RECURSIVE fwd(task_id, ef) AS (
    SELECT t.task_id, t.duration
    FROM tasks t
    WHERE NOT EXISTS (SELECT 1 FROM deps d WHERE d.task_id = t.task_id)
    UNION ALL
    SELECT t.task_id, f.ef + t.duration
    FROM fwd f
    JOIN deps d ON d.prereq_id = f.task_id
    JOIN tasks t ON t.task_id = d.task_id
),
es_ef AS (
    SELECT t.task_id,
           MAX(f.ef) - t.duration AS earliest_start,
           MAX(f.ef) AS earliest_finish
    FROM fwd f
    JOIN tasks t ON t.task_id = f.task_id
    GROUP BY t.task_id, t.duration
),
makespan AS (
    SELECT MAX(earliest_finish) AS ms FROM es_ef
),
bwd(task_id, dist_to_end) AS (
    SELECT t.task_id, t.duration
    FROM tasks t
    WHERE NOT EXISTS (SELECT 1 FROM deps d WHERE d.prereq_id = t.task_id)
    UNION ALL
    SELECT t.task_id, b.dist_to_end + t.duration
    FROM bwd b
    JOIN deps d ON d.task_id = b.task_id
    JOIN tasks t ON t.task_id = d.prereq_id
),
ls_lf AS (
    SELECT t.task_id,
           (SELECT ms FROM makespan) - MAX(b.dist_to_end) AS latest_start,
           (SELECT ms FROM makespan) - MAX(b.dist_to_end) + t.duration AS latest_finish
    FROM bwd b
    JOIN tasks t ON t.task_id = b.task_id
    GROUP BY t.task_id, t.duration
)
SELECT e.task_id,
       e.earliest_start,
       e.earliest_finish,
       l.latest_start,
       l.latest_finish,
       l.latest_start - e.earliest_start AS slack
FROM es_ef e
JOIN ls_lf l ON l.task_id = e.task_id
ORDER BY e.task_id ASC
""",
        "oracle_output": """```sql
WITH RECURSIVE fwd(task_id, ef) AS (
    SELECT t.task_id, t.duration
    FROM tasks t
    WHERE NOT EXISTS (SELECT 1 FROM deps d WHERE d.task_id = t.task_id)
    UNION ALL
    SELECT t.task_id, f.ef + t.duration
    FROM fwd f
    JOIN deps d ON d.prereq_id = f.task_id
    JOIN tasks t ON t.task_id = d.task_id
),
es_ef AS (
    SELECT t.task_id,
           MAX(f.ef) - t.duration AS earliest_start,
           MAX(f.ef) AS earliest_finish
    FROM fwd f
    JOIN tasks t ON t.task_id = f.task_id
    GROUP BY t.task_id, t.duration
),
makespan AS (
    SELECT MAX(earliest_finish) AS ms FROM es_ef
),
bwd(task_id, dist_to_end) AS (
    SELECT t.task_id, t.duration
    FROM tasks t
    WHERE NOT EXISTS (SELECT 1 FROM deps d WHERE d.prereq_id = t.task_id)
    UNION ALL
    SELECT t.task_id, b.dist_to_end + t.duration
    FROM bwd b
    JOIN deps d ON d.task_id = b.task_id
    JOIN tasks t ON t.task_id = d.prereq_id
),
ls_lf AS (
    SELECT t.task_id,
           (SELECT ms FROM makespan) - MAX(b.dist_to_end) AS latest_start,
           (SELECT ms FROM makespan) - MAX(b.dist_to_end) + t.duration AS latest_finish
    FROM bwd b
    JOIN tasks t ON t.task_id = b.task_id
    GROUP BY t.task_id, t.duration
)
SELECT e.task_id,
       e.earliest_start,
       e.earliest_finish,
       l.latest_start,
       l.latest_finish,
       l.latest_start - e.earliest_start AS slack
FROM es_ef e
JOIN ls_lf l ON l.task_id = e.task_id
ORDER BY e.task_id ASC;
```""",
    })

    return tasks


def build_systems_code_pilot_24() -> list[dict[str, Any]]:
    return (
        _build_protocol_systems_tasks()
        + _build_scicode_numeric_tasks()
        + _build_sql_analytics_tasks()
    )


def verify_systems_code(
    task: dict[str, Any],
    final_text: str,
    isolation: str | None = None,
) -> dict[str, Any]:
    """Verify a systems_code task (Python or SQLite) deterministically."""
    iso = isolation or os.environ.get("FT_NEMOTRON_ISOLATION", "auto")
    lang = task["lang"]
    code = extract_code_block(final_text, lang=lang)
    if code is None:
        return {"strict_pass": False, "reward": 0.0, "passed": 0, "total": 1, "error": f"no_{lang}_code_block"}
    if lang == "python":
        return _run_python_verifier(code, task["test_code"], timeout_s=8.0, isolation=iso)
    if lang == "sql":
        return _run_sql_verifier(code, task["setup_sql"], task["oracle_sql"], timeout_s=5.0, isolation=iso)
    raise ValueError(f"unknown lang: {lang}")
