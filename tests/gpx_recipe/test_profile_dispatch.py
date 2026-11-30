from dataclasses import FrozenInstanceError
import itertools
import sys
from types import FunctionType, SimpleNamespace

import pytest

from gpx_recipe.preparation.profile_dispatch import (
    MAX_TARGETS,
    FilteredProfile,
    TargetProfileDispatcher,
)


def target(value=None):
    local = value
    return local


def test_only_target_calls_and_returns_are_forwarded():
    seen = []
    dispatcher = TargetProfileDispatcher(lambda *args: seen.append(args), [target])
    frame = SimpleNamespace(f_code=target.__code__)
    arg = object()
    for event in ("call", "return", "c_call", "c_return", "c_exception", "exception", "line", "opcode"):
        dispatcher(frame, event, arg)
    dispatcher(SimpleNamespace(f_code=test_only_target_calls_and_returns_are_forwarded.__code__), "call", arg)
    assert seen == [(frame, "call", arg), (frame, "return", arg)]


def test_exact_code_identity_not_structural_equality():
    clone = target.__code__.replace()
    assert clone == target.__code__ and clone is not target.__code__
    seen = []
    dispatcher = TargetProfileDispatcher(lambda *args: seen.append(args), [target])
    dispatcher(SimpleNamespace(f_code=clone), "call", None)
    assert seen == []


def test_deduplicate_codes_and_freeze_configuration():
    dispatcher = TargetProfileDispatcher(lambda *args: None, [target, target.__code__])
    assert dispatcher.codes == (target.__code__,)
    with pytest.raises(FrozenInstanceError):
        dispatcher.callback = None


def test_frame_locals_arg_and_callback_result_preserved():
    sentinel = object()
    frame = SimpleNamespace(f_code=target.__code__, f_locals={"sentinel": sentinel})
    def observer(received, event, arg):
        assert received is frame and received.f_locals["sentinel"] is sentinel
        assert event == "return" and arg is sentinel
        return sentinel
    assert TargetProfileDispatcher(observer, [target])(frame, "return", sentinel) is sentinel


def test_callback_error_is_not_swallowed():
    error = LookupError("sentinel")
    def observer(*args):
        raise error
    with pytest.raises(LookupError) as caught:
        TargetProfileDispatcher(observer, [target])(SimpleNamespace(f_code=target.__code__), "return", None)
    assert caught.value is error


@pytest.mark.parametrize("bad", [None, len, 4, object()])
def test_non_python_target_rejected(bad):
    with pytest.raises(TypeError):
        TargetProfileDispatcher(lambda *args: None, [bad])


def test_empty_targets_and_noncallback_rejected():
    with pytest.raises(ValueError):
        TargetProfileDispatcher(lambda *args: None, [])
    with pytest.raises(TypeError):
        TargetProfileDispatcher(None, [target])


def test_infinite_target_iterable_is_bounded():
    with pytest.raises(ValueError, match="limit"):
        TargetProfileDispatcher(lambda *args: None, itertools.repeat(target))
    assert MAX_TARGETS == 64


@pytest.mark.parametrize("kind", ["generator", "coroutine", "async_generator"])
def test_nonordinary_code_rejected(kind):
    def generator():
        yield 1
    async def coroutine():
        return 1
    async def async_generator():
        yield 1
    with pytest.raises(TypeError):
        TargetProfileDispatcher(lambda *args: None, [locals()[kind]])


def test_capture_targets_after_scoped_wrapper_is_installed():
    slot = [target]
    def replacement():
        return 8
    slot[0] = replacement
    seen = []
    with FilteredProfile(lambda f, e, a: seen.append((e, a)), [slot[0]]):
        assert replacement() == 8
        assert target(9) == 9
    assert seen == [("call", None), ("return", 8)]


def test_real_call_return_and_nested_exception_fidelity():
    sentinel = object()
    def inner(value):
        retained = value
        raise ValueError("handled")
    def outer(value):
        try:
            inner(value)
        except ValueError:
            pass
        return value
    records = []
    with FilteredProfile(lambda f, e, a: records.append((f.f_code.co_name, e, a, f.f_locals.get("value"))), [inner, outer]):
        assert outer(sentinel) is sentinel
    assert records == [("outer", "call", None, sentinel), ("inner", "call", None, sentinel),
                       ("inner", "return", None, sentinel), ("outer", "return", sentinel, sentinel)]
    assert sys.getprofile() is None


def test_existing_profiler_is_preserved():
    prior = lambda *args: None
    try:
        sys.setprofile(prior)
        with pytest.raises(RuntimeError, match="Another profiler"):
            with FilteredProfile(lambda *args: None, [target]):
                pass
        assert sys.getprofile() is prior
    finally:
        sys.setprofile(None)


def test_callback_failure_cleans_current_profiler():
    def observer(*args):
        raise ArithmeticError("callback")
    with pytest.raises(ArithmeticError, match="callback"):
        with FilteredProfile(observer, [target]):
            target()
    assert sys.getprofile() is None


def test_replacement_profiler_is_not_erased():
    replacement = lambda *args: None
    try:
        with pytest.raises(RuntimeError, match="replacement preserved"):
            with FilteredProfile(lambda *args: None, [target]):
                sys.setprofile(replacement)
        assert sys.getprofile() is replacement
    finally:
        sys.setprofile(None)


def test_context_is_single_use():
    context = FilteredProfile(lambda *args: None, [target])
    with context:
        pass
    with pytest.raises(RuntimeError, match="single-use"):
        with context:
            pass
