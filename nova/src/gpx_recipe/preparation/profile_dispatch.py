"""Filter Python profiler events before expensive observer dispatch.

This small building block does not perform native calculations or validate
their results. Targets must be supplied after any scoped wrappers have been
installed. Existing native-return observers keep their own capture, ownership,
and acceptance checks. No application or generator installs this automatically.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import sys
from types import CodeType, FrameType
from typing import Any, Callable, Iterable

MAX_TARGETS = 64
_OTHER_CODE_KINDS = inspect.CO_GENERATOR | inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR


@dataclass(frozen=True, slots=True, init=False)
class TargetProfileDispatcher:
    """Forward only exact target-code call/return events, without copying frames.

    Callback results and exceptions propagate unchanged. CPython disables a
    profiling callback that raises; this dispatcher does not swallow errors.
    Targets and their identities are captured once at construction, not on
    every profile event. Only ordinary Python functions/code objects are
    supported, with at most 64 supplied targets.
    """

    callback: Callable[[FrameType, str, Any], Any]
    codes: tuple[CodeType, ...]
    _code_ids: frozenset[int]

    def __init__(self, callback: Callable, targets: Iterable[Any]):
        if not callable(callback):
            raise TypeError("A callable profile observer is required")
        codes: list[CodeType] = []
        seen: set[int] = set()
        for count, target in enumerate(targets, 1):
            if count > MAX_TARGETS:
                raise ValueError("Profile target limit exceeded")
            code = target if isinstance(target, CodeType) else getattr(target, "__code__", None)
            if not isinstance(code, CodeType) or code.co_flags & _OTHER_CODE_KINDS:
                raise TypeError("Targets must be ordinary Python function code")
            if id(code) not in seen:
                codes.append(code)
                seen.add(id(code))
        if not codes:
            raise ValueError("At least one profile target is required")
        object.__setattr__(self, "callback", callback)
        object.__setattr__(self, "codes", tuple(codes))
        object.__setattr__(self, "_code_ids", frozenset(seen))

    def __call__(self, frame: FrameType, event: str, arg: Any) -> Any:
        if event not in ("call", "return") or id(frame.f_code) not in self._code_ids:
            return None
        return self.callback(frame, event, arg)


class FilteredProfile:
    """Own a single, bounded ``sys.setprofile`` interval.

    An existing profiler is rejected before installation. Normal exit and
    callback failure remove only this context's profiler; a profiler installed
    by someone else is preserved and reported as an ownership error. This is
    a single-use context and does not change threading profile defaults.
    """

    def __init__(self, callback: Callable, targets: Iterable[Any]):
        self.dispatcher = TargetProfileDispatcher(callback, targets)
        self._used = False

    def __enter__(self) -> TargetProfileDispatcher:
        if self._used:
            raise RuntimeError("Filtered profile contexts are single-use")
        if sys.getprofile() is not None:
            raise RuntimeError("Another profiler owns the current thread")
        self._used = True
        sys.setprofile(self.dispatcher)
        return self.dispatcher

    def __exit__(self, *exception: Any) -> bool:
        current = sys.getprofile()
        if current is self.dispatcher:
            sys.setprofile(None)
        elif current is not None:
            raise RuntimeError("Profile ownership changed; replacement preserved")
        return False
