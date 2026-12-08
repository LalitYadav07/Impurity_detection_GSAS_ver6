"""A wrong IPTS is named as such; the setup guide shows folders before moving on."""
import asyncio

import pytest

from radar_pd_nova.experiment_lookup import ExperimentNotFound, require_experiment
from radar_pd_nova.facility import FacilityBrowser, FacilityPathError
from test_live_assistant import assistant  # noqa: F401  (fixture)

FOLDERS = [{"title": "A", "value": "shared/autoreduce"}, {"title": "B", "value": "shared/other"}]


@pytest.mark.parametrize("code,name", [("PG3", "POWGEN"), ("NOM", "NOMAD"), ("SNAP", "SNAP"), ("HB2A", "HB-2A")])
def test_missing_experiment_is_named_with_its_beamline(tmp_path, code, name):
    with pytest.raises(ExperimentNotFound, match=f"IPTS-5 was not found on {name}"):
        require_experiment(tmp_path / "IPTS-5", code)


def test_missing_archive_mount_is_not_called_a_wrong_ipts(tmp_path):
    require_experiment(tmp_path / "unmounted" / "IPTS-5", "PG3")


@pytest.mark.parametrize("module,function,instrument", [
    ("powgen_controller", "discover_powgen_samples", "POWGEN"),
    ("nomad_controller", "discover_nomad_samples", "NOMAD"),
    ("snap_controller", "discover_snap_samples", "SNAP"),
    ("hb2a_controller", "discover_hb2a_samples", "HB-2A"),
])
def test_every_beamline_discovery_checks_the_experiment(monkeypatch, module, function, instrument):
    import importlib
    target = importlib.import_module(f"radar_pd_nova.{module}")

    def missing(path, code):
        raise ExperimentNotFound(f"not found on {code}")

    monkeypatch.setattr(target, "require_experiment", missing)
    with pytest.raises(ExperimentNotFound):
        getattr(target, function)("IPTS-999999999", None)


def test_folder_browser_names_a_missing_experiment(tmp_path):
    (tmp_path / "NOM").mkdir()
    with pytest.raises(FacilityPathError, match="IPTS-7 was not found on NOMAD"):
        FacilityBrowser.for_root(tmp_path).resolve_directory("NOM", "IPTS-7")


def test_guide_lists_folders_when_the_ipts_is_entered(assistant, monkeypatch):  # noqa: F811
    monkeypatch.setattr("radar_pd_nova.app.list_source_folders", lambda beamline, ipts: FOLDERS)
    asyncio.run(assistant.list_setup_folders())
    state = assistant.server.state
    assert [o["value"] for o in state.powgen_source_options] == ["shared/autoreduce", "shared/other"]
    assert "2 reduction folder(s)" in state.live_assistant_folder_note
    assert state.live_assistant_step == "experiment"


def test_guide_reports_a_wrong_ipts(assistant, monkeypatch):  # noqa: F811
    def missing(beamline, ipts):
        raise ExperimentNotFound(f"{ipts} was not found on POWGEN. Check the IPTS number and the beamline.")

    monkeypatch.setattr("radar_pd_nova.app.list_source_folders", missing)
    asyncio.run(assistant.list_setup_folders())
    assert "IPTS-123 was not found on POWGEN" in assistant.server.state.live_assistant_error


def test_entering_an_ipts_schedules_one_listing(assistant, monkeypatch):  # noqa: F811
    calls = []
    monkeypatch.setattr("radar_pd_nova.app.list_source_folders", lambda *scope: calls.append(scope) or FOLDERS)

    async def run():
        for value in ("IPTS-1", "IPTS-12", "IPTS-124"):
            assistant.server.state.powgen_ipts = value
            assistant._queue_setup_folder_listing()
        await assistant._setup_folder_task

    asyncio.run(run())
    assert calls == [("PG3", "IPTS-124")]


def _discovery_with_folders(assistant):  # noqa: F811
    original = assistant.refresh_powgen_samples

    async def discovery(ipts=None):
        await original(ipts)
        return {"source_options": FOLDERS}

    assistant.refresh_powgen_samples = discovery


def test_guide_does_not_skip_an_unseen_folder_choice(assistant):  # noqa: F811
    _discovery_with_folders(assistant)
    asyncio.run(assistant.live_assistant_continue())
    state = assistant.server.state
    assert state.live_assistant_step == "experiment"
    assert "2 reduction folders" in state.live_assistant_messages[-1]["text"]
    asyncio.run(assistant.live_assistant_continue())
    assert state.live_assistant_step == "selection"
    assert not assistant.service.jobs


def test_guide_continues_at_once_when_folders_were_already_shown(assistant, monkeypatch):  # noqa: F811
    monkeypatch.setattr("radar_pd_nova.app.list_source_folders", lambda *scope: FOLDERS)
    _discovery_with_folders(assistant)
    asyncio.run(assistant.list_setup_folders())
    asyncio.run(assistant.live_assistant_continue())
    assert assistant.server.state.live_assistant_step == "selection"


def test_hand_typed_sns_input_names_a_missing_experiment(tmp_path):
    from radar_pd_nova.experiment_lookup import require_manual_experiment
    (tmp_path / "NOM" / "IPTS-5").mkdir(parents=True)
    require_manual_experiment("nomad", "5", tmp_path)
    require_manual_experiment("NOM", "", tmp_path)
    with pytest.raises(ExperimentNotFound, match="IPTS-6 was not found on NOMAD"):
        require_manual_experiment("NOM", "ipts-6", tmp_path)


def test_folder_listing_keeps_an_unrelated_error(assistant, monkeypatch):  # noqa: F811
    monkeypatch.setattr("radar_pd_nova.app.list_source_folders", lambda *scope: FOLDERS)
    assistant.server.state.live_assistant_error = "Something else"
    asyncio.run(assistant.list_setup_folders())
    assert assistant.server.state.live_assistant_error == "Something else"
