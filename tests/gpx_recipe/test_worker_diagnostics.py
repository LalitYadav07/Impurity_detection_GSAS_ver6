"""Worker failure receipts retain the stage that needs user review."""
import json

from gpx_recipe import worker


def test_preview_failure_keeps_stage_reason_and_diagnostic(tmp_path, monkeypatch):
    source = tmp_path / 'source.gpx'
    source.write_bytes(b'unchanged source')
    def fail(_source, output, _plan, *, preview):
        assert preview
        output.with_suffix('.execution.json').write_text(json.dumps({
            'status': 'failed', 'stages': [{'id': 'background',
                'title': 'Background', 'status': 'failed',
                'reason': 'Histogram h0 has no background coefficients'}]}))
        raise ValueError('Native preflight failed')
    def baseline(_source, path):
        path.write_text('{}')
        return {}
    monkeypatch.setattr(worker, 'run_plan', fail)
    monkeypatch.setattr(worker, 'write_project_view', baseline)
    result = worker.work('preview', source, tmp_path / 'attempt', plan={})
    assert result['status'] == 'failed'
    assert result['stage_outcomes'][0]['reason'] == 'Histogram h0 has no background coefficients'
    assert result['diagnostic']['stage_id'] == 'background'
    assert result['diagnostic']['outcome'] == 'failed'
    assert result['execution'] in result['files']
    assert source.read_bytes() == b'unchanged source'


def test_missing_source_still_writes_an_actionable_failure_receipt(tmp_path):
    result=worker.work('inspect',tmp_path/'missing.gpx',tmp_path/'attempt')
    assert result['status']=='failed' and result['source_sha256'] is None
    assert 'could not be read' in result['error'] and 'refresh' in result['error']
    assert json.loads((tmp_path/'attempt'/'response.json').read_text())['status']=='failed'
