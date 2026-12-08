"""List the reduction folders of one experiment without reading any scans."""
from pathlib import Path

from .experiment_lookup import require_experiment


def list_source_folders(instrument: str, ipts: str) -> list[dict]:
    if instrument == "PG3":
        from .powgen_controller import powgen_source_options
        experiment = Path("/SNS/PG3") / ipts
        require_experiment(experiment, instrument)
        return powgen_source_options(experiment)[0]
    if instrument == "NOM":
        from . import nomad
        from .source_folder_preview import describe_folders
        require_experiment(Path("/SNS/NOM") / ipts, instrument)
        return describe_folders(nomad.source_options(ipts), lambda folder: nomad.source_directory(ipts, folder))
    if instrument == "SNAP":
        from . import snap
        require_experiment(Path("/SNS/SNAP") / ipts, instrument)
        return snap.source_options(ipts)
    if instrument == "HB2A":
        from . import hb2a
        root = hb2a.proposal_root(ipts)
        require_experiment(root, instrument)
        if not (root / hb2a.FOLDER).is_dir():
            return []
        return [{"title": "Individual HB-2A Bragg reductions", "value": hb2a.FOLDER}]
    raise ValueError("Choose a supported Live beamline")
