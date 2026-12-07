"""Small, explicit pipeline failures safe to carry into Galaxy results."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

# The pipeline is used both as a script and as the scripts package. Ensure
# typed failures have one identity across both supported import styles.
sys.modules.setdefault('ndip_diagnostics', sys.modules[__name__])
sys.modules.setdefault('scripts.ndip_diagnostics', sys.modules[__name__])


class PipelineDiagnosticError(RuntimeError):
    def __init__(self, *, code: str, stage: str, message: str, action: str):
        self.diagnostic = dict(schema='radar-pd-pipeline-diagnostic/v1', code=code,
                               stage=stage, message=message, action=action)
        super().__init__(message)


def pipeline_failure_text(error: Exception) -> str:
    if isinstance(error, PipelineDiagnosticError):
        return error.diagnostic['message'] + ' ' + error.diagnostic['action']
    return str(error)


def publish_pipeline_diagnostic(error: Exception) -> None:
    """Publish only typed diagnostics to the unique path supplied by the adapter."""
    target = os.environ.get('RADAR_PD_FAILURE_DIAGNOSTIC')
    if not target or not isinstance(error, PipelineDiagnosticError):
        return
    path = Path(target)
    try:
        with path.open('x', encoding='utf-8') as handle:
            json.dump(error.diagnostic, handle, allow_nan=False)
            handle.write('\n')
    except OSError as exc:
        print(f'[WARN] Could not publish the pipeline failure diagnostic ({type(exc).__name__}).')
