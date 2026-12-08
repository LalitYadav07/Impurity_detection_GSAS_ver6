"""Per-run validation and plotting projection for reviewed custom conditions."""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path

_QUANTITIES = {"temperature", "magnetic_field", "voltage", "pressure", "gas_flow"}


def seal_receipt(receipt):
    value = {key: item for key, item in receipt.items() if key != "receipt_sha256"}
    value["receipt_sha256"] = sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return value


def attach_embedded_identity(receipt, identity):
    """Attach independently read source identifiers, then reseal the receipt."""
    value = dict(receipt)
    value["embedded_identity"] = {
        "run_number": str(identity.get("embedded_run_number") or ""),
        "ipts": str(identity.get("embedded_ipts") or "").upper(),
        "instrument": str(identity.get("embedded_instrument") or "").upper(),
        "sample_id": str(identity.get("sample_id") or ""),
        "identity_status": str(identity.get("identity_status") or ""),
    }
    return seal_receipt(value)


def _valid_hash(receipt):
    if not isinstance(receipt, dict):
        return False
    claimed = receipt.get("receipt_sha256")
    if not isinstance(claimed, str) or len(claimed) != 64:
        return False
    try:
        return seal_receipt(receipt)["receipt_sha256"] == claimed
    except (TypeError, ValueError, OverflowError, RecursionError, UnicodeError):
        return False


def project_readbacks(scan, *, existing_conditions=None):
    """Return eligible per-run readbacks and a short rejection notice.

    This function never uses sample-wide bindings. Every receipt must match the
    exact scan identity, canonical source path, recorded source signature and
    acquisition window before it is visible to plots.
    """
    metadata = scan.get("metadata") or {}
    if not isinstance(metadata, dict):
        return {}, "Custom condition metadata is malformed and was not plotted."
    receipts = metadata.get("custom_condition_readbacks") or {}
    if not isinstance(receipts, dict):
        return {}, "Custom condition receipt is malformed and was not plotted."
    if not receipts:
        return {}, ""
    if scan.get("instrument") not in {"PG3", "NOM"}:
        return {}, "Custom NeXus readback applies only to a selected POWGEN or NOMAD run."
    if metadata.get("product_kind") == "sum":
        return {}, "Custom readback is unavailable for a summed NOMAD product."
    if metadata.get("source_revision_warning"):
        return {}, "Custom readback is hidden because the selected source revision needs review."
    if metadata.get("product_metadata_error"):
        return {}, "Custom readback is hidden because the selected product window is unavailable."
    if scan.get("instrument") == "NOM" and (
            metadata.get("product_kind") == "slice"
            or str(metadata.get("product_id") or scan.get("product_id") or "").startswith("SLICE_")):
        return {}, "Custom readbacks are unavailable for NOMAD slices until their processed-source revision and window can be verified."
    sample_id = metadata.get("sample_id")
    if metadata.get("identity_status") != "resolved" or not sample_id:
        return {}, "Custom readback is hidden because this scan's sample identity is unresolved."

    packet = metadata.get("conditions") or {}
    if not isinstance(packet, dict):
        return {}, "Custom condition source metadata is malformed and was not plotted."
    source_path = metadata.get("nexus_path")
    packet_source_path = packet.get("source_path")
    if not source_path or not packet_source_path:
        return {}, "Custom readback is hidden because its recorded NeXus source is unavailable."
    try:
        if scan.get("instrument") == "PG3":
            from .powgen_metadata import powgen_nexus_path
            resolver_source = powgen_nexus_path(scan.get("ipts"), int(scan.get("run_number")))
        else:
            from .nomad_metadata import nomad_nexus_path
            resolver_source = nomad_nexus_path(scan.get("ipts"), int(scan.get("run_number")))
        canonical_source = Path(resolver_source).resolve(strict=True)
        metadata_source = Path(source_path).resolve(strict=True)
        packet_source = Path(packet_source_path).resolve(strict=True)
        if canonical_source != metadata_source or canonical_source != packet_source:
            return {}, "Custom readback is hidden because its recorded source paths identify different files."
        stat = canonical_source.stat()
        current_signature = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    except (OSError, TypeError, ValueError):
        return {}, "Custom readback source is unavailable; reread the selected run."
    packet_signature = packet.get("source_stat")
    packet_window = packet.get("acquisition_window")
    if current_signature != packet_signature:
        return {}, "Custom readback is stale because the NeXus source changed; reread the selected run."
    if not isinstance(packet_window, dict) or set(packet_window) != {"start", "end"}:
        return {}, "Custom readback is hidden because the recorded acquisition window is unavailable."

    identity = {
        "instrument": scan.get("instrument"),
        "ipts": scan.get("ipts"),
        "run_id": scan.get("run_id"),
        "sample_id": sample_id,
    }
    output, notices = {}, []
    for quantity, receipt in receipts.items():
        if not isinstance(receipt, dict) or not _valid_hash(receipt):
            notices.append("A custom condition receipt failed its integrity check and was not plotted.")
            continue
        observation = receipt.get("observation")
        embedded = receipt.get("embedded_identity")
        if not isinstance(observation, dict) or not isinstance(embedded, dict):
            notices.append("A custom condition receipt has malformed observation or identity data and was not plotted.")
            continue
        coverage = observation.get("coverage_fraction")
        if isinstance(coverage, bool) or not isinstance(coverage, (int, float)) or not math.isfinite(coverage):
            notices.append("A custom condition receipt has invalid coverage metadata and was not plotted.")
            continue
        if (quantity not in _QUANTITIES or receipt.get("quantity") != quantity
                or observation.get("quantity") != quantity
                or observation.get("channel") != receipt.get("channel")
                or receipt.get("schema") != "radar-pd-custom-condition-readback/v1"):
            notices.append("A custom condition receipt has inconsistent quantity or channel metadata and was not plotted.")
            continue
        from .scan_conditions import _unit
        from .custom_condition_readback import _registry_role
        channel = receipt.get("channel")
        conversion = _unit(quantity, observation.get("source_unit", ""))
        try:
            registered_role = _registry_role(scan.get("instrument"), quantity, channel)
        except ValueError:
            registered_role = "conflict"
        if (not isinstance(channel, str) or not channel or "/" in channel
                or observation.get("source") != f"/entry/DASlogs/{channel}/value"
                or not conversion or observation.get("unit") != conversion[0]
                or observation.get("statistic") != "time_weighted_step_hold"
                or coverage > 1.000001
                or (receipt.get("role") == "measured" and registered_role in {"requested", "conflict"})):
            notices.append("A custom condition receipt has incompatible channel, units, time coverage or role and was not plotted.")
            continue
        try:
            receipt_source = Path(receipt.get("source_path") or "").resolve(strict=True)
        except (OSError, TypeError, ValueError):
            receipt_source = None
        if (receipt.get("identity") != identity or receipt_source != canonical_source
                or receipt.get("source_stat") != current_signature
                or receipt.get("acquisition_window") != packet_window
                or metadata.get("start_time") != packet_window.get("start")
                or metadata.get("end_time") != packet_window.get("end")):
            notices.append("A custom condition receipt no longer matches this run, source, or acquisition window.")
            continue
        if (embedded.get("run_number") != str(scan.get("run_number"))
                or embedded.get("ipts") != str(scan.get("ipts")).upper()
                or embedded.get("sample_id") != sample_id
                or embedded.get("identity_status") != "resolved"
                or embedded.get("instrument") not in {"POWGEN", "PG3", "NOMAD", "NOM"}
                or (scan.get("instrument") == "PG3" and embedded.get("instrument") not in {"POWGEN", "PG3"})
                or (scan.get("instrument") == "NOM" and embedded.get("instrument") not in {"NOMAD", "NOM"})):
            notices.append("A custom condition receipt lacks matching embedded NeXus run/sample identity.")
            continue
        if (receipt.get("role") != "measured" or observation.get("role") != "measured"
                or observation.get("status") != "recorded" or observation.get("eligible") is not True
                or observation.get("reviewed_role") is not True
                or observation.get("reviewed_specimen_device_binding") is not True
                or observation.get("binding_verified") is not True
                or coverage < 0.95
                or not observation.get("unit")
                or isinstance(observation.get("value"), bool)
                or not isinstance(observation.get("value"), (int, float))
                or not math.isfinite(observation["value"])):
            # Requested channels and unreviewed/incomplete observations remain
            # in provenance but cannot become plotted measured conditions.
            if receipt.get("role") == "requested" or observation.get("role") == "requested":
                notices.append(f"{receipt.get('channel', 'A custom channel')} was recorded as requested/setpoint and was not plotted as measured.")
            continue
        if quantity in (existing_conditions or {}):
            notices.append(f"Custom {quantity.replace('_', ' ')} was retained but not plotted because a qualified channel already exists.")
            continue
        output[quantity] = {
            **observation,
            "status": "reviewed_mapping",
            "custom_condition_readback": True,
            "source": receipt["channel"],
        }
    return output, " ".join(dict.fromkeys(notices))
