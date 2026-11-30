import pytest
import copy
import json
import shlex
from pathlib import Path
from gpx_recipe.symmetry.worker import require_runtime,TrialDisposition,VALIDATED_MAGNETIC_FUNCTIONS
from gpx_recipe.symmetry.runtime import VALIDATED_STACKS
from gpx_recipe.symmetry.contracts import digest
from gpx_recipe.symmetry.kernel_patch import PREVIOUS_PRODUCTION_SHA256,CORRECTED_PRODUCTION_SHA256


def test_matching_an_unvalidated_runtime_hash_does_not_approve_that_runtime():
    old='42e5cad268a08efa8bee0a9dc0f99dcf8a2d0765b22a70e2146ac5ec50a688d0'
    with pytest.raises(TrialDisposition) as e:require_runtime({'magnetic_function_sha256':old},old)
    assert e.value.status=='runtime_incompatible'


def test_validated_runtime_must_also_match_the_approved_protocol():
    actual=next(iter(VALIDATED_MAGNETIC_FUNCTIONS))
    require_runtime({'magnetic_function_sha256':actual,'native_stack_sha256':next(iter(VALIDATED_STACKS))},actual)
    with pytest.raises(TrialDisposition):require_runtime({'magnetic_function_sha256':actual},'a'*64)


def test_one_matching_function_does_not_approve_a_modified_native_stack():
    actual=next(iter(VALIDATED_MAGNETIC_FUNCTIONS))
    with pytest.raises(TrialDisposition):require_runtime({'magnetic_function_sha256':actual,'native_stack_sha256':'f'*64},actual)


@pytest.fixture
def measured_stack():
    return json.loads((Path(__file__).parent/'data/native-stack-pxc-v4.json').read_text())


def test_v4_identity_changes_exactly_the_corrected_nuclear_module(measured_stack):
    observed=measured_stack
    before=observed['old_stack']
    assert digest(before)==observed['old_digest']
    assert before['files'][observed['module']]==PREVIOUS_PRODUCTION_SHA256
    after=copy.deepcopy(before)
    after['files'][observed['module']]=CORRECTED_PRODUCTION_SHA256
    assert CORRECTED_PRODUCTION_SHA256==observed['new_module_sha256']
    assert digest(after)==observed['new_digest']
    assert VALIDATED_STACKS=={digest(after)}


def test_corrected_stack_preserves_the_exact_magnetic_contract(measured_stack):
    magnetic=measured_stack['magnetic_function_sha256']
    assert VALIDATED_MAGNETIC_FUNCTIONS=={magnetic}
    require_runtime({'magnetic_function_sha256':magnetic,
                     'native_stack_sha256':measured_stack['new_digest']},magnetic)


@pytest.mark.parametrize('change',['old_stack','other_library','missing_stack'])
def test_v4_worker_rejects_legacy_or_unmeasured_stacks(measured_stack,change):
    magnetic=measured_stack['magnetic_function_sha256']
    candidate={'magnetic_function_sha256':magnetic}
    if change=='old_stack':candidate['native_stack_sha256']=measured_stack['old_digest']
    elif change=='other_library':
        altered=copy.deepcopy(measured_stack['old_stack'])
        altered['files'][measured_stack['module']]=measured_stack['new_module_sha256']
        altered['numpy']='unqualified-update'
        candidate['native_stack_sha256']=digest(altered)
    with pytest.raises(TrialDisposition) as error:require_runtime(candidate,magnetic)
    assert error.value.status=='runtime_incompatible'


def test_v4_stack_cannot_approve_an_unknown_magnetic_function(measured_stack):
    unknown='0'*64
    with pytest.raises(TrialDisposition) as error:
        require_runtime({'magnetic_function_sha256':unknown,
                         'native_stack_sha256':measured_stack['new_digest']},unknown)
    assert error.value.status=='runtime_incompatible'


@pytest.mark.parametrize('accepted',[True,False])
def test_docker_build_probe_still_enforces_the_exact_stack(measured_stack,monkeypatch,capsys,accepted):
    from gpx_recipe.symmetry import worker
    runtime={'magnetic_function_sha256':measured_stack['magnetic_function_sha256'],
             'native_stack_sha256':measured_stack['new_digest'] if accepted else measured_stack['old_digest']}
    monkeypatch.setattr(worker,'runtime_identity',lambda:runtime)
    dockerfile=Path(__file__).resolve().parents[2]/'Dockerfile.symmetry'
    probes=[line for line in dockerfile.read_text().splitlines()
            if 'runtime_identity,require_runtime' in line]
    assert len(probes)==1
    arguments=shlex.split(probes[0].split('&& python -c ',1)[1])
    assert len(arguments)==1
    code=compile(arguments[0],'<native-build-probe>','exec')
    if accepted:exec(code,{})
    else:
        with pytest.raises(TrialDisposition) as error:exec(code,{})
        assert error.value.status=='runtime_incompatible'
    diagnostic=capsys.readouterr().out
    assert runtime['native_stack_sha256'] in diagnostic
    assert runtime['magnetic_function_sha256'] in diagnostic
