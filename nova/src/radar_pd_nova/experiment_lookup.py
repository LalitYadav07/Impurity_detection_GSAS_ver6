"""One wording and one check for an IPTS that a beamline does not have."""
from pathlib import Path
import re

BEAMLINE_NAMES = {"PG3": "POWGEN", "NOM": "NOMAD", "SNAP": "SNAP", "HB2A": "HB-2A", "VULCAN": "VULCAN"}


class ExperimentNotFound(FileNotFoundError):
    """The beamline archive is readable but has no such experiment."""


def not_found_message(ipts: str, instrument: str) -> str:
    name = BEAMLINE_NAMES.get(str(instrument).upper(), str(instrument))
    return f"{ipts} was not found on {name}. Check the IPTS number and the beamline."


def require_experiment(experiment: str | Path, instrument: str) -> None:
    """Raise only when the instrument archive itself is present.

    A missing archive mount is a different problem and keeps its own message.
    """
    experiment = Path(experiment)
    if experiment.parent.is_dir() and not experiment.is_dir():
        raise ExperimentNotFound(not_found_message(experiment.name, instrument))


def require_manual_experiment(instrument: str, ipts: str, facility_root: str | Path = "/SNS") -> None:
    """Check hand-typed SNS values; incomplete or unusual text is left to the resolver."""
    code = str(instrument or "").strip().upper()
    number = re.fullmatch(r"(?:IPTS[-_]?)?(\d+)", str(ipts or "").strip().upper())
    code = {"POWGEN": "PG3", "NOMAD": "NOM"}.get(code, code)
    if number and re.fullmatch(r"[A-Z0-9-]+", code):
        require_experiment(Path(facility_root) / code / f"IPTS-{number[1]}", code)
