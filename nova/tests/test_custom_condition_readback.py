"""Synthetic coverage for exact, user-reviewed NeXus readbacks."""

import os

import h5py
import pytest

from radar_pd_nova import custom_condition_readback as custom

WINDOW = {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T00:01:40Z"}


def write_nexus(path, *, channel="UserField", unit="T", values=(2.0, 4.0),
                times=(0.0, 50.0), include_time=True, time_unit="s", include_run_times=True):
    with h5py.File(path, "w") as handle:
        if include_run_times:
            handle.create_dataset("entry/start_time", data=[WINDOW["start"].encode()])
            handle.create_dataset("entry/end_time", data=[WINDOW["end"].encode()])
        value = handle.create_dataset(f"entry/DASlogs/{channel}/value", data=values)
        if unit is not None:
            value.attrs["units"] = unit
        if include_time:
            time = handle.create_dataset(f"entry/DASlogs/{channel}/time", data=times)
            time.attrs["units"] = time_unit
            time.attrs["start"] = WINDOW["start"]
    return path


def signature(path):
    stat = path.stat()
    return {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def call(path, *, channel="UserField", quantity="magnetic_field", role="measured",
         window=None, **kwargs):
    role_reviewed = kwargs.pop("role_reviewed", True)
    specimen_device_reviewed = kwargs.pop("specimen_device_reviewed", True)
    return custom.read_custom_condition_readback(
        path,
        quantity=quantity,
        channel=channel,
        role=role,
        instrument="NOM",
        ipts="IPTS-123",
        run_id="NOM-456",
        sample_id="sample-A",
        acquisition_window=window or WINDOW,
        expected_source_stat=signature(path),
        role_reviewed=role_reviewed,
        specimen_device_reviewed=specimen_device_reviewed,
        backend="h5py",
        **kwargs,
    )


@pytest.mark.parametrize(
    "unit,values,expected", [
        ("T", (2.0, 4.0), 3.0), ("mT", (2000.0, 4000.0), 3.0),
        ("gauss", (20000.0, 40000.0), 3.0), ("kG", (20.0, 40.0), 3.0),
        ("µT", (2_000_000.0, 4_000_000.0), 3.0),
    ]
)
def test_field_units_are_read_from_file_and_canonicalized_to_tesla(tmp_path, unit, values, expected):
    path = write_nexus(tmp_path / "run.nxs", unit=unit, values=values)
    receipt = call(path)
    assert receipt["observation"]["unit"] == "T"
    assert receipt["observation"]["source_unit"] == unit
    assert receipt["observation"]["value"] == pytest.approx(expected)
    assert receipt["observation"]["eligible"]
    assert receipt["observation"]["source"] == "/entry/DASlogs/UserField/value"
    assert len(receipt["receipt_sha256"]) == 64


def test_measured_role_and_specimen_device_binding_both_need_review(tmp_path):
    path = write_nexus(tmp_path / "run.nxs")
    role_unreviewed = call(path, role_reviewed=False)
    assert role_unreviewed["observation"]["role"] == "measured"
    assert role_unreviewed["observation"]["status"] == "needs_mapping"
    assert not role_unreviewed["observation"]["eligible"]

    binding_unreviewed = call(path, specimen_device_reviewed=False)
    assert binding_unreviewed["observation"]["status"] == "needs_mapping"
    assert not binding_unreviewed["observation"]["eligible"]


def test_unregistered_setpoint_like_name_is_not_reclassified_without_evidence(tmp_path):
    path = write_nexus(tmp_path / "run.nxs", channel="MagnetSetpoint")
    receipt = call(path, channel="MagnetSetpoint")
    assert receipt["observation"]["role"] == "measured"
    assert receipt["observation"]["status"] == "recorded"
    assert receipt["observation"]["eligible"]
    requested = call(path, channel="MagnetSetpoint", role="requested")
    assert requested["observation"]["role"] == "requested"
    assert requested["observation"]["status"] == "requested"
    assert not requested["observation"]["eligible"]


def test_registry_known_requested_field_setpoint_cannot_be_called_measured(tmp_path):
    path = write_nexus(tmp_path / "run.nxs", channel="BL11A:SE:MAG08:GetFieldSet")
    with pytest.raises(ValueError, match="request/setpoint"):
        custom.read_custom_condition_readback(
            path, quantity="magnetic_field", channel="BL11A:SE:MAG08:GetFieldSet",
            role="measured", instrument="PG3", ipts="IPTS-123", run_id="PG3-1",
            sample_id="sample-A", acquisition_window=WINDOW, expected_source_stat=signature(path),
            backend="h5py")
    receipt = custom.read_custom_condition_readback(
        path, quantity="magnetic_field", channel="BL11A:SE:MAG08:GetFieldSet",
        role="requested", instrument="PG3", ipts="IPTS-123", run_id="PG3-1",
        sample_id="sample-A", acquisition_window=WINDOW, expected_source_stat=signature(path),
        backend="h5py")
    assert receipt["observation"]["role"] == "requested"
    assert receipt["observation"]["status"] == "requested"
    assert not receipt["observation"]["eligible"]


def test_registry_channel_cannot_be_relabelled_as_another_quantity(tmp_path):
    path = write_nexus(tmp_path / "run.nxs", channel="BL11A:SE:MAG08:GetFieldSet")
    with pytest.raises(ValueError, match="recorded as magnetic_field"):
        custom.read_custom_condition_readback(
            path, quantity="voltage", channel="BL11A:SE:MAG08:GetFieldSet",
            role="requested", instrument="PG3", ipts="IPTS-123", run_id="PG3-1",
            sample_id="sample-A", acquisition_window=WINDOW,
            expected_source_stat=signature(path), backend="h5py")


@pytest.mark.parametrize("unit", [None, "A", "Oe"])
def test_missing_or_unsupported_units_are_not_qualified(tmp_path, unit):
    path = write_nexus(tmp_path / "run.nxs", unit=unit)
    observation = call(path)["observation"]
    assert observation["status"] == "unqualified_units"
    assert "value" not in observation and not observation["eligible"]


def test_missing_time_is_not_summarized_as_a_measured_value(tmp_path):
    path = write_nexus(tmp_path / "run.nxs", include_time=False)
    observation = call(path)["observation"]
    assert observation["status"] == "needs_time_alignment"
    assert "value" not in observation and not observation["eligible"]


def test_unsupported_time_units_need_alignment_review(tmp_path):
    path = write_nexus(tmp_path / "run.nxs", time_unit="ms")
    observation = call(path)["observation"]
    assert observation["status"] == "needs_time_alignment"
    assert "value" not in observation and not observation["eligible"]


def test_incomplete_acquisition_coverage_cannot_become_eligible(tmp_path):
    path = write_nexus(tmp_path / "run.nxs", values=(2.0,), times=(50.0,))
    observation = call(path)["observation"]
    assert observation["coverage_fraction"] == pytest.approx(0.5)
    assert observation["status"] == "incomplete_coverage"
    assert not observation["eligible"]


@pytest.mark.parametrize("channel", ["", "../value", "a/b", "/entry/DASlogs/a", ".."])
def test_channel_must_be_one_exact_simple_component(tmp_path, channel):
    path = write_nexus(tmp_path / "run.nxs")
    with pytest.raises(ValueError, match="simple name"):
        call(path, channel=channel)


def test_source_signature_is_checked_before_and_after_read(tmp_path, monkeypatch):
    path = write_nexus(tmp_path / "run.nxs")
    expected = signature(path)
    with pytest.raises(ValueError, match="changed since run selection"):
        custom.read_custom_condition_readback(
            path, quantity="magnetic_field", channel="UserField", role="measured",
            instrument="NOM", ipts="IPTS-123", run_id="NOM-456", sample_id="sample-A",
            acquisition_window=WINDOW, expected_source_stat={**expected, "bytes": expected["bytes"] + 1},
            backend="h5py")

    original = custom._read_h5py

    def mutate_after_read(source, datasets):
        result = original(source, datasets)
        stat = source.stat()
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
        return result

    monkeypatch.setattr(custom, "_read_h5py", mutate_after_read)
    with pytest.raises(ValueError, match="changed while reading"):
        custom.read_custom_condition_readback(
            path, quantity="magnetic_field", channel="UserField", role="measured",
            instrument="NOM", ipts="IPTS-123", run_id="NOM-456", sample_id="sample-A",
            acquisition_window=WINDOW, expected_source_stat=expected, backend="h5py")


def test_receipts_are_separate_and_deterministic_per_run(tmp_path):
    path = write_nexus(tmp_path / "run.nxs")
    first = call(path)
    assert first["receipt_sha256"] == call(path)["receipt_sha256"]
    second = custom.read_custom_condition_readback(
        path, quantity="magnetic_field", channel="UserField", role="measured",
        instrument="NOM", ipts="IPTS-123", run_id="NOM-457", sample_id="sample-A",
        acquisition_window=WINDOW, expected_source_stat=signature(path),
        role_reviewed=True, specimen_device_reviewed=True, backend="h5py")
    assert second["identity"]["run_id"] == "NOM-457"
    assert second["receipt_sha256"] != first["receipt_sha256"]


def test_selected_window_must_fit_recorded_neutron_run(tmp_path):
    path = write_nexus(tmp_path / "run.nxs")
    outside = {"start": "2025-12-31T23:59:00Z", "end": WINDOW["end"]}
    with pytest.raises(ValueError, match="lies outside"):
        call(path, window=outside)


def test_selected_subwindow_is_preserved_and_used_in_summary(tmp_path):
    path = write_nexus(tmp_path / "run.nxs")
    selected = {"start": "2026-01-01T00:00:25Z", "end": "2026-01-01T00:01:15Z"}
    receipt = call(path, window=selected)
    observation = receipt["observation"]
    assert receipt["acquisition_window"] == selected
    assert observation["acquisition_window"] == selected
    assert observation["value"] == pytest.approx(3.0)
    assert observation["coverage_fraction"] == pytest.approx(1.0)


def test_recorded_run_timestamps_are_required_for_window_validation(tmp_path):
    path = write_nexus(tmp_path / "run.nxs", include_run_times=False)
    with pytest.raises(ValueError, match="lacks recorded run timestamps"):
        call(path)


def test_missing_source_reports_refresh_action(tmp_path):
    with pytest.raises(ValueError, match="unavailable.*refresh"):
        custom.read_custom_condition_readback(
            tmp_path / "missing.nxs", quantity="magnetic_field", channel="UserField",
            role="measured", instrument="NOM", ipts="IPTS-123", run_id="NOM-456",
            sample_id="sample-A", acquisition_window=WINDOW,
            expected_source_stat={"bytes": 10, "mtime_ns": 1}, backend="h5py")
