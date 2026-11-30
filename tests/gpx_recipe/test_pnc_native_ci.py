"""Static checks of the manual-only, unpublished PNC qualification workflow."""
from pathlib import Path
import os
import subprocess
import sys

import pytest

import yaml


ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT/'.github/workflows/pxc-native-control.yaml'


def document():
    return yaml.safe_load(WORKFLOW.read_text())


def test_only_explicit_dispatch_and_no_publish_permission():
    d = document()
    assert not (ROOT/'.github/workflows/qualify-pnc-native.yml').exists()
    trigger=d.get('on',d.get(True))
    assert set(trigger)=={'workflow_dispatch'}
    assert trigger['workflow_dispatch']['inputs']['case_type']==dict(
        description='Bounded native case',type='choice',default='diagnostic',options=['diagnostic','full','raw','timing'])
    assert d['permissions'] == {'contents': 'read'}
    assert 'push:' not in WORKFLOW.read_text() and 'docker push' not in WORKFLOW.read_text()


def test_exact_existing_dockerfile_and_test_only_pytest_layer():
    step = document()['jobs']['public-pnc']['steps'][1]['run']
    assert 'docker build --file Dockerfile.symmetry' in step
    assert 'pytest==8.4.2' in step and '--constraint /tmp/pnc-freeze.txt' in step
    assert 'assert native_stack()==' in step and '--push' not in step


def test_real_test_container_bounds_and_installed_source_scope():
    step = document()['jobs']['public-pnc']['steps'][2]
    text = step['run']
    for option in ('--runtime=runc', '--network=none', '--read-only', '--cpus=1', '--memory=8g',
                   '--memory-swap=8g', '210s docker', 'body_seconds=180', 'body_seconds=90', 'pnc_native_preflight.py'):
        assert option in text
    assert 'audit/' not in text and '--gpus' not in text
    assert step['timeout-minutes'] == 4


def test_output_identity_probe_precedes_science_and_uses_host_user():
    step = document()['jobs']['public-pnc']['steps'][2]['run']
    assert '--user "$(id -u):$(id -g)"' in step and '-e HOME=/tmp' in step
    assert 'PNC_EXPECTED_UID="$(id -u)"' in step and 'PNC_EXPECTED_GID="$(id -g)"' in step
    assert step.index('pnc_output_preflight.py') < step.index('pnc_native_preflight.py')
    assert 'chmod' not in step
    build = document()['jobs']['public-pnc']['steps'][1]['run']
    assert '{{json .Config.User}}' in build


def test_partial_artifacts_are_visible_required_and_expire():
    step = document()['jobs']['public-pnc']['steps'][-1]
    assert step['if'] == "${{ always() && steps.pnc_bounded.outcome == 'success' }}"
    assert step['with'] == dict(name='pnc-native-qualification', path='pnc-native-receipts/',
                               **{'if-no-files-found': 'error', 'retention-days': 7})


def test_exact_run_attempt_name_is_cleaned_on_exit():
    step = document()['jobs']['public-pnc']['steps'][2]
    assert step['shell'] == 'bash'
    assert 'set -euo pipefail' in step['run']
    assert 'name="pnc-native-${GITHUB_RUN_ID}-${GITHUB_RUN_ATTEMPT}"' in step['run']
    assert '''trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT''' in step['run']
    assert '--name "$name"' in step['run']
    assert 'docker rm -f' not in step['run'].replace('''trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT''', '')


@pytest.mark.parametrize('exit_code', [0, 124])
def test_exit_trap_targets_only_this_run_with_stubbed_docker(tmp_path, exit_code):
    step = document()['jobs']['public-pnc']['steps'][2]
    lines = [line for line in step['run'].splitlines()
             if line.startswith('name=') or line.startswith('trap ')]
    assert len(lines) == 2
    # This function is the only docker in the test shell; it logs arguments
    # and performs no container or filesystem action beyond this tmp file.
    script = "docker() { printf '%s\\n' \"$*\" > \"$CLEANUP_LOG\"; };\n"
    script += '\n'.join(lines) + '\nexit ' + str(exit_code) + '\n'
    env = dict(os.environ, GITHUB_RUN_ID='12345', GITHUB_RUN_ATTEMPT='3',
               CLEANUP_LOG=str(tmp_path/'cleanup.log'))
    result = subprocess.run(['bash', '-c', script], env=env, capture_output=True)
    assert result.returncode == exit_code
    assert (tmp_path/'cleanup.log').read_text() == 'rm -f pnc-native-12345-3\n'


@pytest.mark.parametrize('case', ['bounded', 'symlink', 'root_symlink', 'too_many', 'too_large'])
def test_actual_retention_gate_rejects_unbounded_or_linked_payloads(tmp_path, case):
    step = document()['jobs']['public-pnc']['steps'][-2]
    assert step['id'] == 'pnc_bounded' and step['if'] == 'always()'
    code = step['run'].split("<<'PY_LIMIT'\n", 1)[1].rsplit('\nPY_LIMIT', 1)[0]
    root = tmp_path/'pnc-native-receipts'
    if case == 'root_symlink':
        target = tmp_path/'target'; target.mkdir(); root.symlink_to(target, target_is_directory=True)
    else:
        root.mkdir(); (root/'receipt.json').write_text('{}')
        if case == 'symlink': (root/'linked').symlink_to(tmp_path/'outside')
        if case == 'too_many':
            for n in range(512): (root/str(n)).touch()
        if case == 'too_large':
            with (root/'oversize').open('wb') as stream: stream.truncate(32*1024**2+1)
    result = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, capture_output=True,
                            env=dict(os.environ,PNC_TEST_CASE='full'))
    assert (result.returncode == 0) == (case == 'bounded')


@pytest.mark.parametrize('case,expected',[('diagnostic','pnc_capture_diagnostic.py 90'),
                                         ('full','pnc_native_qualification.py 180'),('raw','pnc_raw_window_qualification.py 180'),('other',None)])
def test_case_selector_is_fixed_and_rejects_unknown(case,expected):
    text=document()['jobs']['public-pnc']['steps'][2]['run']
    selector='case "$PNC_TEST_CASE" in'+text.split('case "$PNC_TEST_CASE" in',1)[1].split('esac',1)[0]+'esac'
    script=selector+'\nprintf "%s %s" "$test_file" "$body_seconds"\n'
    value=subprocess.run(['bash','-c',script],env=dict(os.environ,PNC_TEST_CASE=case),capture_output=True,text=True)
    if expected is None:assert value.returncode==2
    else:assert value.returncode==0 and value.stdout==expected


def test_diagnostic_retention_uses_the_smaller_bound(tmp_path):
    step=document()['jobs']['public-pnc']['steps'][-2]
    code=step['run'].split("<<'PY_LIMIT'\n",1)[1].rsplit('\nPY_LIMIT',1)[0]
    root=tmp_path/'pnc-native-receipts';root.mkdir()
    for n in range(65):(root/str(n)).touch()
    result=subprocess.run([sys.executable,'-c',code],cwd=tmp_path,capture_output=True,
                          env=dict(os.environ,PNC_TEST_CASE='diagnostic'))
    assert result.returncode!=0


def test_all_proposed_shell_blocks_parse_without_execution():
    for step in document()['jobs']['public-pnc']['steps']:
        if 'run' in step:
            subprocess.run(['bash', '-n'], input=step['run'], text=True, check=True,
                           capture_output=True)
