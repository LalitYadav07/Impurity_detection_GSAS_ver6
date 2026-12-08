"""Bounded readback of one user-selected NeXus DASlog channel.

This helper does not discover channels or bind them to other runs. The caller
must already own a selected run and provide its identity, source signature,
acquisition interval, and explicit role/device review state.
"""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from .facility_metadata import context, parse_nexus_timestamp
from .scan_conditions import Source, _read_h5py, _read_native, sources, summarize_log

_QUANTITIES = {"temperature", "magnetic_field", "voltage", "pressure", "gas_flow"}
_INSTRUMENTS = {"PG3", "NOM"}
_CHANNEL = re.compile(r"^[A-Za-z0-9_.:-]{1,255}$")


def _identity(value, name):
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        raise ValueError(f"A nonempty {name} is required for this selected run")
    return value.strip()


def _window(value):
    if not isinstance(value, dict) or set(value) != {"start", "end"}:
        raise ValueError("Supply the selected run's exact acquisition window (start and end)")
    try:
        start, end = (parse_nexus_timestamp(value[key]) for key in ("start", "end"))
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError("The selected run's acquisition window has invalid timestamps") from exc
    if start.tzinfo is None or end.tzinfo is None or end <= start:
        raise ValueError("The selected run's acquisition window must be timezone-aware and increasing")
    return {"start": str(value["start"]), "end": str(value["end"])}


def _signature(value):
    if not isinstance(value, dict) or set(value) != {"bytes", "mtime_ns"}:
        raise ValueError("Supply the selected NeXus source signature (bytes and mtime_ns)")
    if any(type(value[key]) is not int or value[key] < 0 for key in ("bytes", "mtime_ns")):
        raise ValueError("The selected NeXus source signature is invalid")
    return {"bytes": value["bytes"], "mtime_ns": value["mtime_ns"]}


def _stat_signature(path):
    try:
        stat = path.stat()
    except OSError as exc:
        raise ValueError("Selected NeXus source is unavailable; refresh the run selection") from exc
    if not path.is_file():
        raise ValueError("Selected NeXus source is not a regular file; refresh the run selection")
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def _registry_role(instrument, quantity, channel):
    """Return source-backed role evidence, without interpreting channel spelling."""
    for spec in sources(instrument):
        if spec.channel == channel:
            if spec.quantity != quantity:
                raise ValueError(
                    f"Registered channel {channel!r} is recorded as {spec.quantity}, not {quantity}"
                )
            return spec.role
    return None


def read_custom_condition_readback(
    nexus_path,
    *,
    quantity,
    channel,
    role,
    instrument,
    ipts,
    run_id,
    sample_id,
    acquisition_window,
    expected_source_stat,
    role_reviewed=False,
    specimen_device_reviewed=False,
    backend="auto",
):
    """Read and summarize one exact channel for one already-selected run.

    `channel` is the single component under `/entry/DASlogs`; callers must not
    pass a dataset path. `role` is explicitly `measured` or `requested`. The
    file's unit attribute is authoritative; there is no unit override. A
    measured observation is eligible only after both review flags are true,
    its units/time/coverage qualify, and the channel is not registry-known as
    requested. The immutable receipt is scoped to the supplied run and source
    signature and is never persisted or registered by this helper.
    """
    try:
        instrument, ipts = context(instrument, ipts)
    except ValueError as exc:
        raise ValueError("Custom condition readbacks require a supported beamline and valid IPTS") from exc
    if instrument not in _INSTRUMENTS:
        raise ValueError("Custom condition readbacks support only PG3 and NOM NeXus runs")
    if not isinstance(quantity, str) or quantity not in _QUANTITIES:
        raise ValueError("Choose a supported experimental-condition quantity")
    if not isinstance(role, str) or role not in {"measured", "requested"}:
        raise ValueError("Explicitly classify this selected channel as measured or requested")
    if not isinstance(channel, str) or not _CHANNEL.fullmatch(channel) or channel in {".", ".."}:
        raise ValueError("Channel must be one exact simple name below /entry/DASlogs (no slash or traversal)")
    if backend not in {"auto", "h5py", "h5dump"}:
        raise ValueError("Choose auto, h5py or h5dump for the bounded NeXus reader")

    identity = {
        "instrument": instrument,
        "ipts": ipts,
        "run_id": _identity(run_id, "run identifier"),
        "sample_id": _identity(sample_id, "sample identifier"),
    }
    window = _window(acquisition_window)
    expected = _signature(expected_source_stat)
    path = Path(nexus_path)
    if _stat_signature(path) != expected:
        raise ValueError("Selected NeXus source changed since run selection; refresh the run metadata")

    known_role = _registry_role(instrument, quantity, channel)
    if known_role == "requested" and role != "requested":
        raise ValueError("This registered channel is a request/setpoint and cannot be reviewed as measured")

    prefix = f"/entry/DASlogs/{channel}/"
    datasets = ["/entry/start_time", "/entry/end_time", prefix + "value", prefix + "time"]
    from .powgen_metadata import _h5py_available

    use_native = backend == "h5dump" or (backend == "auto" and not _h5py_available())
    try:
        data = (_read_native if use_native else _read_h5py)(path, datasets)
    except (OSError, ImportError, ValueError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"Could not read the selected bounded NeXus channel: {exc}") from exc
    if _stat_signature(path) != expected:
        raise ValueError("Selected NeXus source changed while reading; refresh the run metadata")
    if prefix + "value" not in data:
        raise ValueError(f"Selected NeXus channel {channel!r} is absent; verify the selected run and channel")

    start = (data.get("/entry/start_time") or {}).get("text")
    end = (data.get("/entry/end_time") or {}).get("text")
    if not start or not end:
        raise ValueError("Selected NeXus source lacks recorded run timestamps; refresh or verify the run")
    try:
        raw_start = parse_nexus_timestamp(start)
        raw_end = parse_nexus_timestamp(end)
        selected_start = parse_nexus_timestamp(window["start"])
        selected_end = parse_nexus_timestamp(window["end"])
    except (TypeError, ValueError) as exc:
        raise ValueError("Selected and recorded acquisition windows could not be compared") from exc
    # A selected product may declare a narrower interval, but it must fit the
    # raw run's recorded time bounds.
    if (raw_start.tzinfo is None or raw_end.tzinfo is None or raw_end <= raw_start
            or selected_start < raw_start or selected_end > raw_end):
        raise ValueError("Selected acquisition window lies outside the recorded NeXus run")

    source = Source(quantity, channel, role=role, needs_binding=(role == "measured"))
    confirmed = role == "measured" and role_reviewed is True and specimen_device_reviewed is True
    binding = {"verified": True, "channel": channel} if confirmed else None
    observation = summarize_log(
        source,
        data[prefix + "value"],
        data.get(prefix + "time"),
        window,
        binding=binding,
    )
    observation["quantity"] = quantity
    observation["channel"] = channel
    observation["source"] = prefix + "value"
    observation["unit_provenance"] = (
        "NeXus channel unit attribute" if observation.get("source_unit")
        else "missing NeXus channel unit attribute"
    )
    observation["reviewed_role"] = role_reviewed is True
    observation["reviewed_specimen_device_binding"] = specimen_device_reviewed is True
    observation["eligible"] = bool(
        confirmed
        and role == "measured"
        and observation.get("status") == "recorded"
        and (observation.get("coverage_fraction") or 0) >= 0.95
    )
    if role == "measured" and not role_reviewed:
        observation["notices"].append("Review that this exact channel is a measured readback")
    if role == "measured" and not specimen_device_reviewed:
        observation["notices"].append("Review that this device measured the selected specimen")

    receipt = {
        "schema": "radar-pd-custom-condition-readback/v1",
        "identity": identity,
        "source_path": str(path),
        "source_stat": expected,
        "channel": channel,
        "quantity": quantity,
        "role": role,
        "registry_role": known_role,
        "acquisition_window": window,
        "observation": observation,
    }
    receipt["receipt_sha256"] = sha256(
        json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return receipt
