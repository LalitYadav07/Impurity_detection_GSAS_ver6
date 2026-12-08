"""Selected-run custom condition UI integration and receipt ownership tests."""

import asyncio
import copy
import h5py
import pytest
from types import SimpleNamespace

from radar_pd_nova.app import RadarPdNovaApp
from radar_pd_nova.powgen_watch import WatchState, WatchedRun
from radar_pd_nova.transition_tracking_ui import _conditions

START = "2026-01-01T00:00:00Z"
END = "2026-01-01T00:01:40Z"
WINDOW = {"start": START, "end": END}


def make_raw(path, *, run=1, ipts="IPTS-1", sample="123", instrument="NOMAD", unit="mT"):
    with h5py.File(path, "w") as handle:
        handle.create_dataset("entry/start_time", data=[START.encode()])
        handle.create_dataset("entry/end_time", data=[END.encode()])
        handle.create_dataset("entry/run_number", data=[run])
        handle.create_dataset("entry/experiment_identifier", data=[ipts.encode()])
        handle.create_dataset("entry/instrument/name", data=[instrument.encode()])
        handle.create_dataset("entry/sample/id", data=[sample.encode()])
        value = handle.create_dataset("entry/DASlogs/MysteryField/value", data=[500.0, 1500.0])
        value.attrs["units"] = unit
        times = handle.create_dataset("entry/DASlogs/MysteryField/time", data=[0.0, 50.0])
        times.attrs["units"] = "s"
        times.attrs["start"] = START
    return path


def owner(tmp_path, monkeypatch, *, run=1, ipts="IPTS-1", sample="123", product_id=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    raw = make_raw(tmp_path / f"NOM_{run}.nxs", run=run, ipts=ipts, sample=sample)
    reduced = tmp_path / f"NOM_{run}.gsa"
    reduced.write_text("synthetic reduced source")
    stat = raw.stat()
    source_stat = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    packet = {"source_path": str(raw), "source_stat": source_stat,
        "acquisition_window": dict(WINDOW), "metadata_sha256": "condition-metadata-signature"}
    metadata = {"nexus_path": str(raw), "sample_id": sample, "identity_status": "resolved",
        "start_time": START, "end_time": END, "conditions": packet}
    run_record = WatchedRun(run_number=run, source_path=str(reduced), fingerprint=f"fp-{run}",
        instrument="NOM", product_id=product_id, scan_metadata=copy.deepcopy(metadata))
    watch = WatchState(history_id="custom-condition-test", instrument="NOM")
    watch.discovered[run_record.run_id] = run_record
    controller = SimpleNamespace(settings=SimpleNamespace(ipts=ipts), state=watch, persisted=0)
    def persist():
        controller.persisted += 1
        return "synthetic-checkpoint"
    controller.persist_state = persist
    monkeypatch.setattr("radar_pd_nova.nomad_metadata.nomad_nexus_path", lambda proposal, number: raw)
    row = {"run_id": run_record.run_id, "run_number": run, "instrument": "NOM", "ipts": ipts,
        "source_path": str(reduced), "product_id": product_id, "metadata": copy.deepcopy(metadata)}
    app = RadarPdNovaApp()
    app._powgen_controller = controller
    app._post_analysis_scope = "watch:custom-condition-test"
    app._transition_scans = {run_record.run_id: row}
    app.server.state.transition_selected = run_record.run_id
    app.server.state.transition_custom_channel = "MysteryField"
    app.server.state.transition_custom_quantity = "magnetic_field"
    app.server.state.transition_custom_role = "measured"
    app.server.state.transition_custom_role_confirmed = True
    app.server.state.transition_custom_device_confirmed = True
    app._checkpoint_transition_tracking = lambda **_: None
    app._refresh_transition_tracking = lambda *_args, **_kwargs: None
    return app, raw, row, controller


def test_selected_run_receipt_is_projected_and_survives_watch_serialization(tmp_path, monkeypatch):
    app, raw, row, controller = owner(tmp_path, monkeypatch)
    asyncio.run(app.read_custom_transition_condition())
    run_id = row["run_id"]
    run = controller.state.discovered[run_id]
    receipt = run.scan_metadata["custom_condition_readbacks"]["magnetic_field"]
    assert receipt["identity"]["run_id"] == run_id
    assert receipt["embedded_identity"]["run_number"] == "1"
    assert receipt["observation"]["source_unit"] == "mT"
    assert receipt["observation"]["value"] == pytest.approx(1.0)
    assert receipt["observation"]["eligible"]
    assert controller.persisted == 1
    plotted = _conditions(app._transition_scans[run_id])
    assert plotted["magnetic_field"]["value"] == pytest.approx(1.0)
    assert "coverage 1" in app.server.state.transition_custom_notice

    restored = WatchState.from_json(controller.state.to_json())
    restored_run = restored.discovered[run_id]
    restored_scan = {**row, "metadata": dict(restored_run.scan_metadata)}
    assert _conditions(restored_scan)["magnetic_field"]["value"] == pytest.approx(1.0)


@pytest.mark.parametrize("mutation", ["run", "ipts", "sample", "window", "embedded_run"])
def test_wrong_run_identity_or_window_never_projects_a_custom_value(tmp_path, monkeypatch, mutation):
    app, raw, row, controller = owner(tmp_path, monkeypatch)
    asyncio.run(app.read_custom_transition_condition())
    scan = copy.deepcopy(app._transition_scans[row["run_id"]])
    if mutation == "run":
        scan["run_number"] = 2
    elif mutation == "ipts":
        scan["ipts"] = "IPTS-2"
    elif mutation == "sample":
        scan["metadata"]["sample_id"] = "456"
    elif mutation == "window":
        scan["metadata"]["end_time"] = "2026-01-01T00:02:00Z"
    else:
        from radar_pd_nova.custom_condition_projection import seal_receipt
        receipt = scan["metadata"]["custom_condition_readbacks"]["magnetic_field"]
        receipt["embedded_identity"]["run_number"] = "2"
        scan["metadata"]["custom_condition_readbacks"]["magnetic_field"] = seal_receipt(receipt)
    assert "magnetic_field" not in _conditions(scan)


def test_receipt_cannot_leak_to_a_sibling_run(tmp_path, monkeypatch):
    app, _, row, _ = owner(tmp_path, monkeypatch)
    asyncio.run(app.read_custom_transition_condition())
    sibling = copy.deepcopy(app._transition_scans[row["run_id"]])
    sibling.update(run_id="NOM_2", run_number=2)
    assert "magnetic_field" not in _conditions(sibling)


def test_source_change_hides_readback_until_explicit_reread(tmp_path, monkeypatch):
    app, raw, row, controller = owner(tmp_path, monkeypatch)
    asyncio.run(app.read_custom_transition_condition())
    with raw.open("ab") as handle:
        handle.write(b"changed")
    assert "magnetic_field" not in _conditions(app._transition_scans[row["run_id"]])


def test_stale_selected_run_after_async_read_is_rejected(tmp_path, monkeypatch):
    app, raw, row, controller = owner(tmp_path, monkeypatch)
    original = asyncio.to_thread
    async def switch_selection_after_read(fn, *args, **kwargs):
        result = await original(fn, *args, **kwargs)
        app.server.state.transition_selected = "NOM_2"
        return result
    monkeypatch.setattr(asyncio, "to_thread", switch_selection_after_read)
    asyncio.run(app.read_custom_transition_condition())
    assert "changed during read" in app.server.state.notice
    assert "changed during read" not in app.server.state.transition_custom_notice
    assert "custom_condition_readbacks" not in controller.state.discovered[row["run_id"]].scan_metadata


@pytest.mark.parametrize("review", ["requested", "unconfirmed"])
def test_requested_or_unreviewed_value_is_never_projected(tmp_path, monkeypatch, review):
    app, raw, row, controller = owner(tmp_path, monkeypatch)
    if review == "requested":
        app.server.state.transition_custom_role = "requested"
        app.server.state.transition_custom_role_confirmed = False
        app.server.state.transition_custom_device_confirmed = False
    else:
        app.server.state.transition_custom_role_confirmed = False
    asyncio.run(app.read_custom_transition_condition())
    assert "magnetic_field" not in _conditions(app._transition_scans[row["run_id"]])
    if review == "requested":
        receipt = controller.state.discovered[row["run_id"]].scan_metadata["custom_condition_readbacks"]["magnetic_field"]
        assert receipt["role"] == "requested"
        assert receipt["observation"]["status"] == "requested"


def test_sum_and_missing_embedded_identity_are_blocked(tmp_path, monkeypatch):
    app, raw, row, _ = owner(tmp_path, monkeypatch, product_id="SUM_A1B2C3D4E5F6")
    with pytest.raises(ValueError, match="summed NOMAD"):
        app._custom_condition_context(app._transition_scans[row["run_id"]])

    app, raw, row, controller = owner(tmp_path / "other", monkeypatch)
    with h5py.File(raw, "a") as handle:
        del handle["entry/experiment_identifier"]
    stat = raw.stat()
    row["metadata"]["conditions"]["source_stat"] = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    controller.state.discovered[row["run_id"]].scan_metadata["conditions"]["source_stat"] = dict(row["metadata"]["conditions"]["source_stat"])
    asyncio.run(app.read_custom_transition_condition())
    assert "Raw NeXus identity is missing" in app.server.state.transition_custom_notice
    assert "custom_condition_readbacks" not in controller.state.discovered[row["run_id"]].scan_metadata


def test_nomad_slice_custom_readback_is_blocked_until_companion_revision_is_verified(tmp_path, monkeypatch):
    app, _, row, _ = owner(tmp_path, monkeypatch, product_id="SLICE_7")
    with pytest.raises(ValueError, match="unavailable for NOMAD slices"):
        app._custom_condition_context(app._transition_scans[row["run_id"]])


def test_existing_qualified_condition_is_not_overwritten(tmp_path, monkeypatch):
    app, _, row, controller = owner(tmp_path, monkeypatch)
    existing = {"quantity": "magnetic_field", "channel": "registered", "role": "measured",
        "status": "recorded", "value": 0.0, "unit": "T", "coverage_fraction": 1.0}
    for metadata in (row["metadata"], controller.state.discovered[row["run_id"]].scan_metadata):
        metadata["conditions"]["channels"] = [dict(existing)]
    asyncio.run(app.read_custom_transition_condition())
    assert "custom_condition_readbacks" not in controller.state.discovered[row["run_id"]].scan_metadata
    assert "qualified magnetic field channel already exists" in app.server.state.transition_custom_notice


def test_requested_inspection_cannot_replace_existing_measured_receipt(tmp_path, monkeypatch):
    app, _, row, controller = owner(tmp_path, monkeypatch)
    asyncio.run(app.read_custom_transition_condition())
    original = copy.deepcopy(controller.state.discovered[row["run_id"]].scan_metadata[
        "custom_condition_readbacks"]["magnetic_field"])
    app.server.state.transition_custom_role = "requested"
    app.server.state.transition_custom_role_confirmed = False
    app.server.state.transition_custom_device_confirmed = False
    asyncio.run(app.read_custom_transition_condition())
    stored = controller.state.discovered[row["run_id"]].scan_metadata[
        "custom_condition_readbacks"]["magnetic_field"]
    assert stored == original
    assert "was not allowed to replace it" in app.server.state.transition_custom_notice


def test_run_moved_during_read_updates_fresh_phase_record(tmp_path, monkeypatch):
    app, _, row, controller = owner(tmp_path, monkeypatch)
    original = asyncio.to_thread

    async def move_and_update(fn, *args, **kwargs):
        result = await original(fn, *args, **kwargs)
        run_id = row["run_id"]
        latest = controller.state.discovered.pop(run_id)
        latest = __import__("dataclasses").replace(latest, galaxy_job_id="newer-job")
        controller.state.submitted[run_id] = latest
        return result

    monkeypatch.setattr(asyncio, "to_thread", move_and_update)
    asyncio.run(app.read_custom_transition_condition())
    assert row["run_id"] not in controller.state.discovered
    saved = controller.state.submitted[row["run_id"]]
    assert saved.galaxy_job_id == "newer-job"
    assert "magnetic_field" in saved.scan_metadata["custom_condition_readbacks"]


@pytest.mark.parametrize("corruption", ["wrong_key", "wrong_quantity", "wrong_channel", "nan", "bool_coverage", "string_coverage", "nan_coverage", "excess_coverage", "wrong_unit", "wrong_source", "observation_list", "packet_list", "packet_nonempty_list"])
def test_corrupt_persisted_receipts_are_hidden_without_crashing(tmp_path, monkeypatch, corruption):
    app, _, row, controller = owner(tmp_path, monkeypatch)
    asyncio.run(app.read_custom_transition_condition())
    scan = copy.deepcopy(app._transition_scans[row["run_id"]])
    metadata = scan["metadata"]
    receipts = metadata["custom_condition_readbacks"]
    receipt = receipts.pop("magnetic_field")
    if corruption == "wrong_key":
        receipts["voltage"] = receipt
    elif corruption == "wrong_quantity":
        receipt["quantity"] = "voltage"
        from radar_pd_nova.custom_condition_projection import seal_receipt
        receipts["magnetic_field"] = seal_receipt(receipt)
    elif corruption == "wrong_channel":
        receipt["observation"]["channel"] = "different"
        from radar_pd_nova.custom_condition_projection import seal_receipt
        receipts["magnetic_field"] = seal_receipt(receipt)
    elif corruption == "nan":
        receipt["extra_corrupt_value"] = float("nan")
        receipts["magnetic_field"] = receipt
    elif corruption in {"bool_coverage", "string_coverage", "nan_coverage"}:
        receipt["observation"]["coverage_fraction"] = {
            "bool_coverage": True, "string_coverage": "1.0", "nan_coverage": float("nan")
        }[corruption]
        from radar_pd_nova.custom_condition_projection import seal_receipt
        receipts["magnetic_field"] = seal_receipt(receipt) if corruption != "nan_coverage" else receipt
    elif corruption in {"excess_coverage", "wrong_unit", "wrong_source"}:
        field, value = {
            "excess_coverage": ("coverage_fraction", 2.0),
            "wrong_unit": ("unit", "V"),
            "wrong_source": ("source", "/entry/DASlogs/other/value"),
        }[corruption]
        receipt["observation"][field] = value
        from radar_pd_nova.custom_condition_projection import seal_receipt
        receipts["magnetic_field"] = seal_receipt(receipt)
    elif corruption == "observation_list":
        receipt["observation"] = []
        from radar_pd_nova.custom_condition_projection import seal_receipt
        receipts["magnetic_field"] = seal_receipt(receipt)
    else:
        metadata["conditions"] = ["invalid"] if corruption == "packet_nonempty_list" else []
        from radar_pd_nova.custom_condition_projection import seal_receipt
        receipts["magnetic_field"] = seal_receipt(receipt)
    assert "magnetic_field" not in _conditions(scan)


def test_symlink_aliases_to_canonical_source_project(tmp_path, monkeypatch):
    app, raw, row, controller = owner(tmp_path, monkeypatch)
    asyncio.run(app.read_custom_transition_condition())
    alias = tmp_path / "NOM_alias.nxs"
    alias.symlink_to(raw)
    scan = copy.deepcopy(app._transition_scans[row["run_id"]])
    scan["metadata"]["nexus_path"] = str(alias)
    scan["metadata"]["conditions"]["source_path"] = str(alias)
    assert _conditions(scan)["magnetic_field"]["value"] == pytest.approx(1.0)


def test_source_revision_warning_and_slice_product_cannot_project(tmp_path, monkeypatch):
    app, _, row, _ = owner(tmp_path, monkeypatch)
    asyncio.run(app.read_custom_transition_condition())
    scan = copy.deepcopy(app._transition_scans[row["run_id"]])
    scan["metadata"]["source_revision_warning"] = "source revised"
    assert "magnetic_field" not in _conditions(scan)
    from radar_pd_nova.custom_condition_projection import project_readbacks
    scan["metadata"].pop("source_revision_warning")
    scan["metadata"]["product_kind"] = "slice"
    scan["product_id"] = "SLICE_4"
    projected, notice = project_readbacks(scan)
    assert not projected
    assert "unavailable for NOMAD slices" in notice


def test_product_metadata_failure_blocks_read_before_receipt_is_saved(tmp_path, monkeypatch):
    app, _, row, controller = owner(tmp_path, monkeypatch)
    controller.state.discovered[row["run_id"]].scan_metadata["product_metadata_error"] = "metadata unavailable"
    asyncio.run(app.read_custom_transition_condition())
    assert "acquisition metadata is unavailable" in app.server.state.transition_custom_notice
    assert "custom_condition_readbacks" not in controller.state.discovered[row["run_id"]].scan_metadata
