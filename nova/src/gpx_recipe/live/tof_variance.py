"""Reject invalid *total* TOF Gaussian variance in an owned native call.

This does not interpret instrument coefficients or trim a fitted interval.
GSAS-II has already added the sample and optional tabulated contributions
when it passes ``sig`` to getWidthsTOF. Positive inputs are forwarded without
conversion; no peak shape, parameter or returned value is changed.
"""
from contextlib import contextmanager
import os
import math
import sys
import threading

import numpy as np

_LOCK = threading.Lock()


class InvalidTOFVariance(ValueError):
    """A physical-domain rejection, not an accepted truncated profile."""
    def __init__(self, diagnostic):
        self.diagnostic = diagnostic
        super().__init__(
            'Invalid total TOF Gaussian variance: sig=' + diagnostic['variance']
            + ' at ' + diagnostic['position_kind'] + '=' + diagnostic['position']
            + '; total variance must be finite and positive. '
            'Review the profile/sample settings or explicitly selected fit range.')


def require_positive_total_variance(variance, position, *, context, position_kind='TOF'):
    """Check only actual evaluated peak totals; return no replacement values."""
    # The native PNT loop supplies Python/NumPy float64 scalars. Avoid making
    # broadcast arrays for every visited reflection; other inputs retain the
    # existing numeric-array validation and broadcasting behavior below.
    if type(variance) in (float, np.float64) and type(position) in (float, np.float64):
        sig = float(variance)
        if math.isfinite(sig) and sig > 0:
            return
        raise InvalidTOFVariance(dict(context=str(context), flat_index=0,
            variance=repr(sig), position=repr(float(position)),
            position_kind=position_kind, invalid_count=1, evaluated_count=1,
            quantity='total Gaussian variance after sample/table broadening',
            action='rejected; no clipping or peak omission'))
    sig = np.asarray(variance)
    pos = np.asarray(position)
    if sig.dtype.kind not in 'fiu' or pos.dtype.kind not in 'fiu':
        raise ValueError('Real numeric TOF variance and position required')
    sig, pos = np.broadcast_arrays(sig, pos)
    bad = ~np.isfinite(sig) | (sig <= 0)
    if np.any(bad):
        index = int(np.flatnonzero(bad)[0])
        diagnostic = dict(context=str(context), flat_index=index,
            variance=repr(float(sig.flat[index])), position=repr(float(pos.flat[index])),
            position_kind=position_kind,
            invalid_count=int(np.count_nonzero(bad)), evaluated_count=int(sig.size),
            quantity='total Gaussian variance after sample/table broadening',
            action='rejected; no clipping or peak omission')
        raise InvalidTOFVariance(diagnostic)


@contextmanager
def native_tof_variance_guard(native_math, *, context, owner_check=None, enabled=True, driver=None):
    """Temporarily guard current-process width calls; always restore exactly.

    Use only around one owned native evaluation/refinement. Simultaneous or
    nested scopes fail closed. No multiprocessing setting is changed. For the
    reviewed PNT driver, peak widths are evaluated in the parent before worker
    dispatch; this wrapper is not claimed to be installed in spawned workers.
    """
    if type(enabled) is not bool:
        raise TypeError('Explicit TOF guard selection required')
    if not enabled:
        yield dict(context=context, enabled=False, calls=0, rejected=False)
        return
    powder = native_math.G2pwd
    driver = getattr(native_math, 'getPowderProfile', None) if driver is None else driver
    if (not callable(driver) or not hasattr(driver, '__code__')
            or getattr(driver, '__globals__', None) is not vars(native_math)):
        raise RuntimeError('An original owned native profile driver is required')
    driver_code = driver.__code__
    original = getattr(powder, 'getWidthsTOF', None)
    if not callable(original) or not isinstance(context, str) or not context:
        raise ValueError('Owned native width function and context required')
    if owner_check is not None and not callable(owner_check):
        raise TypeError('Native owner check must be callable')
    if not _LOCK.acquire(blocking=False):
        raise RuntimeError('Another total-variance guard owns this native process')
    owner = os.getpid(), threading.get_ident()
    report = dict(context=context, enabled=True, calls=0, evaluated_variances=0, rejected=False,
                  scope='actual getWidthsTOF inputs from the owned profile driver',
                  multiprocessing_setting_changed=False)

    def checked(pos, alp, bet, sig, gam):
        frame = sys._getframe(1)
        try:
            profile_call = frame.f_code is driver_code
        finally:
            del frame
        if not profile_call:
            return original(pos, alp, bet, sig, gam)
        if (os.getpid(), threading.get_ident()) != owner:
            raise RuntimeError('Total-variance guard called outside its owned thread/process')
        report['calls'] += 1
        report['evaluated_variances'] += int(np.size(sig))
        try:
            require_positive_total_variance(sig, pos, context=context)
        except InvalidTOFVariance as error:
            report['rejected'] = True
            report['diagnostic'] = error.diagnostic
            raise
        return original(pos, alp, bet, sig, gam)

    try:
        if owner_check is not None:
            owner_check()
        powder.getWidthsTOF = checked
        yield report
    finally:
        active_error = sys.exc_info()[1]
        powder.getWidthsTOF = original
        try:
            if owner_check is not None:
                try:
                    owner_check()
                except Exception as error:
                    if active_error is None:
                        raise
                    note = 'Native owner check on exit: ' + str(error)
                    add_note = getattr(active_error, 'add_note', None)
                    if callable(add_note):
                        add_note(note)
                    else:
                        # Python 3.10 is supported by the UI image but has no
                        # BaseException.add_note. Retain the secondary failure
                        # as metadata without replacing the physical rejection.
                        active_error.__notes__ = [
                            *getattr(active_error, '__notes__', ()), note]
        finally:
            _LOCK.release()
