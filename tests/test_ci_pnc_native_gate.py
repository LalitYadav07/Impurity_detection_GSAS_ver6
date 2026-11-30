"""The PNC release gate exercises installed workers with bounded public inputs."""
from pathlib import Path
import json
import re

import pytest

ROOT = Path(__file__).resolve().parents[1]


def step(text, name):
    matches = re.findall(r'^      - name: ' + re.escape(name) +
                         r'\n(.*?)(?=^      - |\Z)', text, flags=re.M | re.S)
    assert len(matches) == 1, name
    return matches[0]


@pytest.mark.parametrize('workflow,installed', [
    ('publish-models-to-ghcr.yaml', '/opt/radar-symmetry/gpx_recipe'),
    ('publish-ndip-to-ghcr.yaml', '/opt/radar-pd/nova/src/gpx_recipe'),
])
def test_pnc_gate_has_installed_source_and_complete_readonly_support(workflow, installed):
    text = (ROOT / '.github/workflows' / workflow).read_text()
    gate = step(text, 'Verify installed PNC bulk preparation and fallbacks')
    assert 'PNC_INSTALLED_PACKAGE=' + installed in gate
    assert 'Path(gpx_recipe.__file__).resolve().parent' in gate
    assert 'cd /tmp' in gate and '/qualification/tests' in gate
    assert '$PWD/nova/src' not in gate and '$PWD:/qualification' not in gate
    manifest = json.loads((ROOT / 'tests/gpx_recipe/controls/pnc-production-source-manifest.json').read_text())
    support = {name for name in manifest['files'] if name.startswith('tests/gpx_recipe/')}
    support.add('tests/gpx_recipe/controls/pnc-production-source-manifest.json')
    mounts = dict(re.findall(r'-v "\$PWD/(tests/gpx_recipe/[^:]+):(/qualification/tests/[^:]+):ro"', gate))
    assert set(mounts) == support
    for name, target in mounts.items():
        assert target == '/qualification/tests/' + name.removeprefix('tests/gpx_recipe/')
        assert (ROOT / name).is_file()
    assert gate.count('/qualification/tests/pnc_production_native.py &&') == 1
    assert all(value in gate for value in ('len(cases)==1', 'skipped', 'failure', 'error'))


@pytest.mark.parametrize('workflow', ['publish-models-to-ghcr.yaml', 'publish-ndip-to-ghcr.yaml'])
def test_pnc_gate_preserves_isolation_ownership_and_native_stack(workflow):
    text = (ROOT / '.github/workflows' / workflow).read_text()
    setup = step(text, 'Prepare isolated PNC test dependencies')
    assert 'pytest==8.4.2' in setup and '--constraint /tmp/pnc-freeze.txt' in setup
    assert setup.count('native_stack()') == 2 and 'assert native_stack()==' in setup
    assert 'docker push' not in setup
    gate = step(text, 'Verify installed PNC bulk preparation and fallbacks')
    for value in ('--user "$(id -u):$(id -g)"', '--runtime=runc', '--network=none',
                  '--read-only', '--cpus=1', '--memory=8g', '--memory-swap=8g',
                  '--pids-limit=256', '--cap-drop=ALL', '--security-opt=no-new-privileges',
                  '--tmpfs /tmp:rw,nosuid,size=256m', '-e CUDA_VISIBLE_DEVICES=',
                  '-e NVIDIA_VISIBLE_DEVICES=void', 'PNC_EXPECTED_UID="$(id -u)"',
                  'PNC_EXPECTED_GID="$(id -g)"', 'pnc_output_preflight.py',
                  'timeout --signal=TERM --kill-after=15s 210s', 'trap '):
        assert value in gate
    assert '--gpus' not in gate
    assert text.index('Verify installed PXC powder') < text.index('Verify installed PNC bulk')
    assert text.index('Verify installed PNC bulk') < text.index('Verify installed fixed-cell preparation helpers')


@pytest.mark.parametrize('workflow', ['publish-models-to-ghcr.yaml', 'publish-ndip-to-ghcr.yaml'])
def test_pnc_failure_receipts_are_bounded_and_uploaded_separately(workflow):
    text = (ROOT / '.github/workflows' / workflow).read_text()
    bound = step(text, 'Bound PNC native regression receipts')
    upload = step(text, 'Retain PNC native regression receipts')
    assert 'if: always()' in bound and 'id: pnc_bounded' in bound
    assert 'len(files)<=512' in bound and '<=32*1024**2' in bound
    assert 'not p.is_symlink()' in bound and 'p.is_file() or p.is_dir()' in bound
    assert "always() && steps.pnc_bounded.outcome == 'success'" in upload
    assert 'path: ci-pnc-native/' in upload and 'if-no-files-found: error' in upload
    assert '-pnc-native-${{ github.sha }}' in upload
    assert 'path: ci-pxc-native/' in text and 'steps.pxc_bounded.outcome' in text


def test_nova_runs_the_static_gate_but_not_native_PNC():
    text = (ROOT / '.github/workflows/publish-nova-to-ghcr.yaml').read_text()
    assert '/validation/tests/test_ci_pnc_native_gate.py' in text
    assert 'pnc_production_native.py' not in text
