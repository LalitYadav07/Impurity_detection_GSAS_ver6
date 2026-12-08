"""Focused synthetic regression cases for custom-condition UI review gaps."""

import asyncio
import copy
import threading

from radar_pd_nova.powgen_watch import WatchedRun
from radar_pd_nova.scan_interpretation import InterpretationSettings, condition_scope
from radar_pd_nova.transition_tracking_ui import _conditions

from test_custom_condition_ui import END, START, WINDOW, make_raw, owner


def _add_sibling(app, row, controller, tmp_path, monkeypatch):
    raw = make_raw(tmp_path / "NOM_2.nxs", run=2)
    reduced = tmp_path / "NOM_2.gsa"
    reduced.write_text("synthetic reduced source 2")
    stat = raw.stat()
    metadata = copy.deepcopy(row["metadata"])
    metadata.update(nexus_path=str(raw), start_time=START, end_time=END)
    metadata["conditions"].update(
        source_path=str(raw),
        source_stat={"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns},
        acquisition_window=dict(WINDOW),
    )
    run = WatchedRun(
        run_number=2,
        source_path=str(reduced),
        fingerprint="fp-2",
        instrument="NOM",
        scan_metadata=copy.deepcopy(metadata),
    )
    controller.state.discovered[run.run_id] = run
    sibling = {
        **row,
        "run_id": run.run_id,
        "run_number": 2,
        "source_path": str(reduced),
        "metadata": metadata,
    }
    app._transition_scans[run.run_id] = sibling
    original_resolver = __import__("radar_pd_nova.nomad_metadata", fromlist=["nomad_nexus_path"]).nomad_nexus_path
    monkeypatch.setattr(
        "radar_pd_nova.nomad_metadata.nomad_nexus_path",
        lambda proposal, number: raw if int(number) == 2 else original_resolver(proposal, number),
    )
    app._transition_report = {"records": [
        {"run_id": row["run_id"], "group": "synthetic"},
        {"run_id": run.run_id, "group": "synthetic"},
    ]}
    app.server.state.transition_series = "synthetic"
    # Selection still runs its generation and scope-refresh logic, without
    # building unrelated scientific transition plots in this UI unit test.
    app._render_transition_tracking = lambda: app._refresh_custom_condition_controls(
        app._transition_scans[str(app.server.state.transition_selected)]
    )
    return sibling


def test_bound_needs_mapping_condition_precedes_custom_read(tmp_path, monkeypatch):
    app, _, row, controller = owner(tmp_path, monkeypatch)
    channel = {
        "quantity": "magnetic_field",
        "channel": "MysteryField",
        "role": "measured",
        "status": "needs_mapping",
        "statistic": "time_weighted_step_hold",
        "coverage_fraction": 1.0,
        "value": 1.0,
        "unit": "T",
    }
    for metadata in (row["metadata"], controller.state.discovered[row["run_id"]].scan_metadata):
        metadata["conditions"]["channels"] = [dict(channel)]
    settings = InterpretationSettings(
        condition_bindings={condition_scope(row): {"magnetic_field": "MysteryField"}}
    )
    app.server.state.scan_interpretation = settings.model_dump(mode="json")
    assert _conditions(row, settings)["magnetic_field"]["status"] == "recorded"

    asyncio.run(app.read_custom_transition_condition())

    assert controller.persisted == 0
    assert "custom_condition_readbacks" not in controller.state.discovered[row["run_id"]].scan_metadata
    notice = app.server.state.transition_custom_notice
    assert "qualified magnetic field channel already exists" in notice
    assert "custom value was not applied" in notice
    assert "Saved magnetic field" not in notice


def test_selection_change_during_checkpoint_does_not_show_old_local_notice(tmp_path, monkeypatch):
    app, _, row, controller = owner(tmp_path, monkeypatch)
    sibling = _add_sibling(app, row, controller, tmp_path, monkeypatch)
    started = threading.Event()
    release = threading.Event()

    def persist():
        started.set()
        if not release.wait(5):
            raise TimeoutError("synthetic checkpoint gate timed out")
        controller.persisted += 1

    controller.persist_state = persist

    async def scenario():
        task = asyncio.create_task(app.read_custom_transition_condition())
        try:
            assert await asyncio.to_thread(started.wait, 3), "checkpoint persistence did not start"
            app.select_transition_scan(sibling["run_id"])
        finally:
            release.set()
        await task

    asyncio.run(scenario())

    assert app.server.state.transition_selected == sibling["run_id"]
    assert app.server.state.transition_custom_notice == ""
    assert row["run_id"] not in app.server.state.transition_custom_notice
    assert "Saved magnetic field" not in app.server.state.transition_custom_notice


def test_repeated_click_while_read_is_busy_does_not_start_second_reader(tmp_path, monkeypatch):
    app, _, _, _ = owner(tmp_path, monkeypatch)
    original_to_thread = asyncio.to_thread
    entered = threading.Event()
    release = threading.Event()
    readers = []

    async def gated_to_thread(fn, *args, **kwargs):
        if getattr(fn, "__name__", "") == "read":
            readers.append(fn)
            entered.set()
            await original_to_thread(release.wait, 5)
        return await original_to_thread(fn, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", gated_to_thread)

    async def scenario():
        first = asyncio.create_task(app.read_custom_transition_condition())
        try:
            assert await original_to_thread(entered.wait, 3), "first reader did not start"
            assert app.server.state.transition_custom_busy
            await app.read_custom_transition_condition()
            assert len(readers) == 1
        finally:
            release.set()
        await first

    asyncio.run(scenario())
    assert len(readers) == 1
