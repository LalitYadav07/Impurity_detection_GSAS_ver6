"""Release receipts and native handoff checks must match the checkout."""
from pathlib import Path, PurePosixPath
import re
import shlex

import pytest


ROOT = Path(__file__).resolve().parents[1]
CASES = [
    ('publish-nova-to-ghcr.yaml',
     'Verify packaged experiment preparation and structural Live controls',
     'Retain installed UI provenance and test receipts'),
    ('publish-ndip-to-ghcr.yaml',
     'Verify installed fixed-cell preparation helpers',
     'Retain installed NDIP helper receipts'),
    *[(name, 'Inspect native CW capability with bounded parity check',
       'Retain native CW capability evidence') for name in (
           'publish-nova-to-ghcr.yaml', 'publish-models-to-ghcr.yaml',
           'publish-ndip-to-ghcr.yaml')],
]


def step(text, name):
    matches = re.findall(
        r'^      - name: ' + re.escape(name) + r'\n(.*?)(?=^      - |\Z)',
        text, flags=re.M | re.S)
    assert len(matches) == 1, name
    return matches[0]


@pytest.mark.parametrize('workflow,producer_name,uploader_name', CASES)
def test_required_receipt_directory_is_visible_and_matches_producer(
        workflow, producer_name, uploader_name):
    text = (ROOT / '.github/workflows' / workflow).read_text()
    producer = step(text, producer_name)
    uploader = step(text, uploader_name)
    matches = re.findall(r'^          path: (.+)$', uploader, flags=re.M)
    assert len(matches) == 1
    directory = matches[0].strip().rstrip('/')
    path = PurePosixPath(directory)
    assert path.parts and not path.is_absolute()
    assert all(not part.startswith('.') for part in path.parts)
    assert str(path) == directory
    assert 'mkdir -p ' + directory in producer
    assert '"$PWD/' + directory + ':/receipts"' in producer
    assert 'if: always()' in uploader
    assert 'uses: actions/upload-artifact@v4' in uploader
    assert 'if-no-files-found: error' in uploader
    assert 'include-hidden-files: true' not in uploader


def test_native_handoff_builds_its_worker_from_this_checkout():
    text = (ROOT / '.github/workflows/publish-nova-to-ghcr.yaml').read_text()
    producer = step(text, 'Verify four-CPU Live handoff with the native worker runtime')
    assert '7922c6a5de3ddcd86b00497be3128441ecc2a9e94ab00b1cc12e1414408a97ea' not in text
    assert 'NATIVE_HANDOFF_IMAGE="${IMAGE_NAME}:nova-native-handoff-${GITHUB_SHA}"' in producer
    builds = re.findall(r'^          (docker buildx build .+)$', producer, flags=re.M)
    assert len(builds) == 1
    assert shlex.split(builds[0]) == [
        'docker', 'buildx', 'build', '--load', '--file', 'Dockerfile.symmetry', '--tag', '$NATIVE_HANDOFF_IMAGE', '.']
    assert '"$NATIVE_HANDOFF_IMAGE" -c ' in producer
    assert 'docker push' not in producer
    assert 'package_signature()==digest(source_inventory(' in producer
    assert '/validation/nova/src/gpx_recipe' in producer


def test_native_handoff_preserves_allocation_and_native_acceptance_guards():
    text = (ROOT / '.github/workflows/publish-nova-to-ghcr.yaml').read_text()
    producer = step(text, 'Verify four-CPU Live handoff with the native worker runtime')
    assert 'docker run --rm --cpus=4 --memory=8g --entrypoint sh' in producer
    assert '"$PWD:/validation:ro"' in producer
    assert 'GALAXY_SLOTS=4' in producer and 'GALAXY_MEMORY_MB=8192' in producer
    assert '/validation/tests/gpx_recipe/test_structural_parallel_snapshot_native.py' in producer
    assert '/validation/tests/gpx_recipe/test_model_project_publication_native.py' in producer
    assert 'len(cases)==2' in producer
    assert all('c.find(\\"'+kind+'\\") is None' in producer for kind in ('skipped','failure','error'))
    worker = (ROOT / 'Dockerfile.symmetry').read_text()
    assert 'python -m gpx_recipe.symmetry.kernel_patch --apply' in worker
    assert "require_runtime(r,r['magnetic_function_sha256'])" in worker


def test_native_handoff_regression_runs_before_the_native_step():
    text = (ROOT / '.github/workflows/publish-nova-to-ghcr.yaml').read_text()
    early = step(text, 'Verify installed fixed-cell preparation helpers')
    assert '/validation/tests/test_ci_visible_receipts.py' in early
    assert '"$PWD/.github/workflows:/validation/.github/workflows:ro"' in early
    assert '"$PWD/Dockerfile.symmetry:/validation/Dockerfile.symmetry:ro"' in early
    assert text.index('Verify installed fixed-cell preparation helpers') < text.index(
        'Verify four-CPU Live handoff with the native worker runtime')


@pytest.mark.parametrize('omit_worker_dockerfile', [False, True])
def test_early_static_readonly_mounts_cover_test_dependencies(
        tmp_path, monkeypatch, omit_worker_dockerfile):
    source = ROOT
    text = (source / '.github/workflows/publish-nova-to-ghcr.yaml').read_text()
    early = step(text, 'Verify installed fixed-cell preparation helpers')
    mounts = re.findall(r'-v "\$PWD(/[^":]*):(/validation[^":]*):ro"', early)
    if omit_worker_dockerfile:
        mounts = [(host, target) for host, target in mounts if target != '/validation/Dockerfile.symmetry']
    required = {'.github/workflows/' + workflow for workflow, _, _ in CASES}
    required.add('Dockerfile.symmetry')
    exposed = tmp_path / 'validation'
    for name in required:
        target = PurePosixPath('/validation') / name
        for host, mounted in mounts:
            mount = PurePosixPath(mounted)
            if target == mount or mount in target.parents:
                original = source / host.lstrip('/') / target.relative_to(mount)
                destination = exposed / name
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(original.read_bytes())
                break
    monkeypatch.setitem(globals(), 'ROOT', exposed)
    if omit_worker_dockerfile:
        with pytest.raises(FileNotFoundError) as error:
            test_native_handoff_preserves_allocation_and_native_acceptance_guards()
        assert Path(error.value.filename).name == 'Dockerfile.symmetry'
    else:
        for workflow, producer, uploader in CASES:
            test_required_receipt_directory_is_visible_and_matches_producer(workflow, producer, uploader)
        test_native_handoff_builds_its_worker_from_this_checkout()
        test_native_handoff_preserves_allocation_and_native_acceptance_guards()
        test_native_handoff_regression_runs_before_the_native_step()
