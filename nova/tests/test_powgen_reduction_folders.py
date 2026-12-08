from pathlib import Path

import pytest

from radar_pd_nova import powgen_controller as controller


def make(root, relative, *names):
    folder = root / relative
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        (folder / name).write_text("x")
    return folder


def options(root, **kwargs):
    found, truncated = controller.powgen_source_options(root, **kwargs)
    return {option["value"]: option for option in found}, truncated


def test_every_pattern_format_is_found_without_autoreduce(tmp_path):
    make(tmp_path, "shared/manual", "PG3_100.gsa")
    make(tmp_path, "shared/exports", "sample_a.xye", "sample_b.xye", "old.fxye", "x.dat", "y.gss")
    make(tmp_path, "data/mine", "pattern.xy")
    make(tmp_path, "shared/notes", "readme.md", "profile.instprm")
    make(tmp_path, "nexus", "PG3_100.nxs.h5")
    found, truncated = options(tmp_path)
    assert list(found) == ["shared/manual", "data/mine", "shared/exports"]
    assert "2 .xye" in found["shared/exports"]["title"]
    assert "no files Live can read" in found["shared/exports"]["title"]
    assert "Live can read 1" in found["shared/manual"]["title"]
    assert not truncated


def test_autoreduce_and_cycles_come_first_even_when_empty(tmp_path):
    make(tmp_path, "shared/autoreduce/2019_A")
    make(tmp_path, "shared/other", "PG3_3.gsa")
    assert list(options(tmp_path)[0]) == ["shared/autoreduce", "shared/autoreduce/2019_A", "shared/other"]


def test_links_and_hidden_folders_are_not_followed(tmp_path):
    outside = make(tmp_path / "elsewhere", "d", "PG3_4.gsa")
    experiment = tmp_path / "experiment"
    make(experiment, "shared/.hidden", "PG3_5.gsa")
    (experiment / "shared/link").symlink_to(outside, target_is_directory=True)
    assert options(experiment)[0] == {}


def test_limits_are_reported(tmp_path):
    for number in range(5):
        make(tmp_path, f"shared/f{number}", "PG3_7.gsa")
    assert options(tmp_path, option_limit=2)[1]


@pytest.fixture
def facility(tmp_path, monkeypatch):
    def redirected(*parts):
        path = Path(*parts)
        return tmp_path / str(path).lstrip("/") if str(path).startswith("/SNS") else path
    monkeypatch.setattr(controller, "Path", redirected)
    return tmp_path / "SNS/PG3/IPTS-23815"


def test_missing_autoreduce_offers_the_other_folders(facility):
    make(facility, "shared/manual", "PG3_100.gsa")
    result = controller.discover_powgen_samples("IPTS-23815", sample_index=None)
    assert result["source_unavailable"] and "does not exist" in result["source_message"]
    assert [option["value"] for option in result["source_options"]] == ["shared/manual"]


def test_folder_in_another_format_says_what_to_do(facility):
    make(facility, "shared/exports", "a.xye")
    result = controller.discover_powgen_samples("IPTS-23815", None, "shared/exports")
    assert result["source_unavailable"] and "upload that file under Single pattern" in result["source_message"]


def test_nothing_to_offer_still_names_the_missing_folder(facility):
    with pytest.raises(FileNotFoundError, match="shared/autoreduce"):
        controller.discover_powgen_samples("IPTS-23815", sample_index=None)


def test_raw_run_trees_of_older_experiments_are_skipped(tmp_path):
    make(tmp_path, "0/5241", "PG3_5241.meta.xml")
    make(tmp_path, "0/5241/preNeXus", "PG3_5241_neutron_event.dat")
    make(tmp_path, "shared", "PG3_5437.gsa", "PG3_5437-2.dat")
    make(tmp_path, "shared/a_logs", "run.xml")
    make(tmp_path, "shared/b_exports", "x.xye")
    assert list(options(tmp_path)[0]) == ["shared", "shared/b_exports", "shared/a_logs"]


def test_unknown_experiment_is_not_reported_as_a_missing_folder(facility):
    make(facility.parent, "IPTS-1/shared", "PG3_1.gsa")
    with pytest.raises(FileNotFoundError, match="IPTS-23815 was not found on POWGEN"):
        controller.discover_powgen_samples("IPTS-23815", sample_index=None)
