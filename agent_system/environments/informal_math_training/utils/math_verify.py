"""
Math answer verification using HuggingFace math-verify.
Drop-in replacement for qwen_math.compute_score / extract_answer_segment.
"""
import atexit
import os
import multiprocessing as mp
import threading
from typing import Any, Optional

from math_verify import parse, verify

from .qwen_math import compute_score as compute_score_qwen_math


def _timeout_from_env(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


_PARSING_TIMEOUT_SECONDS = _timeout_from_env("MATH_VERIFY_PARSING_TIMEOUT_SECONDS", 5.0)
_VERIFY_TIMEOUT_SECONDS = _timeout_from_env("MATH_VERIFY_VERIFY_TIMEOUT_SECONDS", 5.0)
_PROCESS_TIMEOUT_SECONDS = _timeout_from_env(
    "MATH_VERIFY_PROCESS_TIMEOUT_SECONDS",
    2 * _PARSING_TIMEOUT_SECONDS + _VERIFY_TIMEOUT_SECONDS + 2.0,
)
_LOG_LIMIT = int(_timeout_from_env("MATH_VERIFY_FALLBACK_LOG_LIMIT", 5))
_log_lock = threading.Lock()
_log_counts: dict[str, int] = {}


def _should_log(key: str) -> bool:
    with _log_lock:
        count = _log_counts.get(key, 0) + 1
        _log_counts[key] = count
        return count <= _LOG_LIMIT


def _log_fallback_once_or_limited(kind: str, message: str, solution_str: str, ground_truth: Any) -> None:
    if not _should_log(kind):
        return
    print(message)
    print(f"  solution_str_head: {solution_str[:200]}...")
    print(f"  solution_str_tail: {solution_str[-500:]}...")
    print(f"  ground_truth: {ground_truth}")


def _compute_score_direct(solution_str: str, ground_truth: Any) -> float:
    gt_str = str(ground_truth)
    pred_str = solution_str[-500:]

    try:
        gold = parse(f"${gt_str}$", parsing_timeout=_PARSING_TIMEOUT_SECONDS)
        pred = parse(pred_str, parsing_timeout=_PARSING_TIMEOUT_SECONDS)
        if gold and pred:
            return 1.0 if verify(gold, pred, timeout_seconds=_VERIFY_TIMEOUT_SECONDS) else 0.0
    except Exception as e:
        _log_fallback_once_or_limited(
            "direct_exception",
            f"Math-Verify fallback to qwen_math after direct evaluation error: {e}",
            solution_str,
            ground_truth,
        )

    return compute_score_qwen_math(solution_str=solution_str, ground_truth=ground_truth)


def _verifier_loop(conn: Any) -> None:
    """Long-lived child process: receive (solution_str, ground_truth), reply with score."""
    while True:
        try:
            msg = conn.recv()
        except (EOFError, KeyboardInterrupt):
            return
        if msg is None:
            return
        solution_str, ground_truth = msg
        try:
            score = _compute_score_direct(solution_str=solution_str, ground_truth=ground_truth)
            payload = (True, float(score))
        except BaseException as e:  # noqa: BLE001 - surface everything to parent
            payload = (False, repr(e))
        try:
            conn.send(payload)
        except Exception:
            return


_worker_lock = threading.Lock()
_worker_proc: Optional[Any] = None
_worker_conn: Optional[Any] = None
_worker_owner_pid: Optional[int] = None


def _spawn_worker() -> None:
    global _worker_proc, _worker_conn, _worker_owner_pid
    ctx = mp.get_context("spawn")
    parent_conn, child_conn = ctx.Pipe(duplex=True)
    proc = ctx.Process(target=_verifier_loop, args=(child_conn,), daemon=True)
    proc.start()
    child_conn.close()
    _worker_proc = proc
    _worker_conn = parent_conn
    _worker_owner_pid = os.getpid()


def _kill_worker() -> None:
    global _worker_proc, _worker_conn, _worker_owner_pid
    proc = _worker_proc
    conn = _worker_conn
    _worker_proc = None
    _worker_conn = None
    _worker_owner_pid = None
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    if proc is not None:
        try:
            if proc.is_alive():
                proc.kill()
        except Exception:
            pass
        try:
            proc.join(timeout=0.5)
        except Exception:
            pass


def _ensure_worker() -> None:
    if (
        _worker_proc is None
        or _worker_owner_pid != os.getpid()
        or not _worker_proc.is_alive()
    ):
        _kill_worker()
        _spawn_worker()


atexit.register(_kill_worker)


def _compute_score_in_subprocess(solution_str: str, ground_truth: Any) -> float:
    with _worker_lock:
        _ensure_worker()
        conn = _worker_conn
        try:
            conn.send((solution_str, ground_truth))
        except Exception as e:
            _kill_worker()
            raise RuntimeError(f"Math-Verify worker send failed: {e!r}") from e

        if not conn.poll(_PROCESS_TIMEOUT_SECONDS):
            _kill_worker()
            raise TimeoutError(
                f"Math-Verify worker timed out after {_PROCESS_TIMEOUT_SECONDS} seconds."
            )

        try:
            success, payload = conn.recv()
        except Exception as e:
            _kill_worker()
            raise RuntimeError(f"Math-Verify worker recv failed: {e!r}") from e

        if success:
            return float(payload)
        raise RuntimeError(f"Math-Verify worker evaluation failed: {payload}")


def compute_score(solution_str: str, ground_truth: Any) -> float:
    """
    Compute score using math-verify.

    Args:
        solution_str: The model's full response (will extract answer automatically)
        ground_truth: The ground truth answer string

    Returns:
        1.0 if correct, 0.0 if incorrect
    """
    if threading.current_thread() is threading.main_thread():
        return _compute_score_direct(solution_str=solution_str, ground_truth=ground_truth)

    try:
        return _compute_score_in_subprocess(solution_str=solution_str, ground_truth=ground_truth)
    except TimeoutError as e:
        _log_fallback_once_or_limited(
            "thread_timeout",
            f"Math-Verify worker timed out; scoring 0.0: {e}",
            solution_str,
            ground_truth,
        )
        return 0.0
    except Exception as e:
        _log_fallback_once_or_limited(
            "thread_exception",
            f"Math-Verify worker errored; scoring 0.0: {e}",
            solution_str,
            ground_truth,
        )
        return 0.0
