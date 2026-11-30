"""The new native check runs once per scientific worker image, never the UI."""
from pathlib import Path
import re
import pytest

ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('workflow,installed',[
    ('publish-models-to-ghcr.yaml','/opt/radar-symmetry/gpx_recipe'),
    ('publish-ndip-to-ghcr.yaml','/opt/radar-pd/nova/src/gpx_recipe')])
def test_pxc_worker_gate_keeps_installed_source_and_exact_non_skipped_case(workflow,installed):
    text=(ROOT/'.github/workflows'/workflow).read_text()
    pattern=r'^      - name: Verify installed PXC powder and triclinic derivatives\n(.*?)(?=^      - |\Z)'
    blocks=re.findall(pattern,text,flags=re.M|re.S);assert len(blocks)==1
    b=blocks[0]
    assert 'PXC_INSTALLED_PACKAGE='+installed in b
    assert '"$PWD/nova/src'not in b and b.count('test_pxc_powder_control_native.py:ro')==1
    assert 'len(cases)==1'in b and 'skipped'in b and 'failure'in b and 'error'in b
    assert 'require_nuclear_runtime'in b and 'radar-gsas-powder-geometry/4'in b
    assert '--cpus=1'in b and '--memory=8g'in b and 'trap 'in b and '180s'in b
    assert "steps.pxc_bounded.outcome == 'success'"in text
    assert 'path: ci-pxc-native/'in text


def test_pxc_native_gate_is_not_added_to_nova_orchestration_image():
    text=(ROOT/'.github/workflows/publish-nova-to-ghcr.yaml').read_text()
    assert 'test_pxc_powder_control_native.py'not in text


def test_inherited_scientific_images_apply_strict_build_time_migration():
    for relative in ('Dockerfile.preparation-cuda','nova/dockerfiles/Dockerfile.planner-local'):
        text=(ROOT/relative).read_text()
        assert text.count('python -m gpx_recipe.symmetry.kernel_patch --apply')==1
