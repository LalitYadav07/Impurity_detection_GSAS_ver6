import hashlib,io,json,sys,zipfile,os
import numpy as np
import pytest
from gpx_recipe.preparation import completed_native_case as C,native_case_replay as R
from benchmarks.structural_campaign.benchmark_native_case_replay import synthetic_values


def archive(**values):
    raw=io.BytesIO();np.savez(raw,**values);return raw.getvalue()


def test_public_import_does_not_load_native():
    assert not any(x.startswith('GSASII')for x in sys.modules)
    assert R.sf.NATIVE_FUNCTION_SHA256


def test_independent_scalar_synthetic_replay(tmp_path,monkeypatch):
    values=synthetic_values(tmp_path);case=C.validate_case(**values);calls=[];original=R.sf.evaluate
    def call(*args,**kwargs):calls.append(1);return original(*args,**kwargs)
    monkeypatch.setattr(R.sf,'evaluate',call);result=R.replay(case,tmp_path/'result')
    assert result['passed']and result['native_calls']==0 and calls==[1]
    assert set(result['timings'])=={'fast_context_preparation_seconds','fast_F2_seconds','F2_persistence_seconds','bank_open_integrity_seconds','bank_assembly_and_integrity_seconds','profile_persistence_seconds','total_seconds'}
    assert (tmp_path/'result/F2.npz').is_file()and(tmp_path/'result/profiles.npz').is_file()
    assert result['profile']['difference']['relative_L2']<1e-12


@pytest.mark.parametrize('change',['metric','layout','valid','ADP','occupancy_shape','state_count','nonfinite'])
def test_invalid_case_rejected(tmp_path,change):
    v=synthetic_values(tmp_path)
    if change=='metric':v['metric_arrays']['expected_native_metric'][0,1]=.01
    if change=='layout':v['positions']=np.zeros((2,3,3))
    if change=='valid':v['valid'][0]=False
    if change=='ADP':v['fields']['uij'][0,0]=.01
    if change=='occupancy_shape':v['fields']['occupancies']=np.ones(3)
    if change=='state_count':v['native_f2']=v['native_f2'][:1]
    if change=='nonfinite':v['fields']['uiso']=np.array([np.nan,0.])
    with pytest.raises(ValueError):C.validate_case(**v)


def test_case_copies_inputs_then_rejects_mutation(tmp_path):
    v=synthetic_values(tmp_path);case=C.validate_case(**v);v['positions'][0,0,0]=.7;case.check()
    with pytest.raises(ValueError):case.arrays['positions'][0,0,0]=.9
    case.metadata=b'{}'
    with pytest.raises(ValueError,match='changed'):case.check()


def test_owner_recheck_prevents_replay(tmp_path):
    v=synthetic_values(tmp_path);ok=[True]
    def check():
        if not ok[0]:raise ValueError('owner changed')
    v['owner_check']=check;case=C.validate_case(**v);ok[0]=False
    with pytest.raises(ValueError,match='owner'):R.replay(case,tmp_path/'result')
    assert not(tmp_path/'result').exists()


def test_partial_output_retained_before_gate_error(tmp_path,monkeypatch):
    case=C.validate_case(**synthetic_values(tmp_path))
    def fail(*args,**kwargs):raise ValueError('gate fault')
    monkeypatch.setattr(R,'parity',fail)
    with pytest.raises(ValueError,match='gate fault'):R.replay(case,tmp_path/'result')
    assert (tmp_path/'result/F2.npz').is_file()


def test_unresolved_difference_not_success():
    x=np.ones((2,4));answer=R.parity(x,x);assert not answer['passed']and answer['difference']is None


def test_large_zero_cannot_hide_difference_error():
    native=np.array([[1e8,1e8],[1e8+1.,1e8-1.]]);other=native.copy();other[1]+=[.1,-.1]
    answer=R.parity(other,native);assert answer['current']['relative_L2']<1e-8 and not answer['passed']


@pytest.mark.parametrize('kind',['object','nonfinite','duplicate','extra'])
def test_archive_boundary(kind):
    raw=archive(x=np.ones(2))
    if kind=='object':raw=archive(x=np.array([object()],object))
    if kind=='nonfinite':raw=archive(x=np.array([np.inf]))
    if kind=='extra':raw=archive(x=np.ones(2),other=np.ones(2))
    if kind=='duplicate':
        stream=io.BytesIO()
        with zipfile.ZipFile(io.BytesIO(raw))as z,zipfile.ZipFile(stream,'w')as out:
            out.writestr('x.npy',z.read('x.npy'));out.writestr('x.npy',z.read('x.npy'))
        raw=stream.getvalue()
    with pytest.raises(ValueError):C.numeric_archive(raw,{'x'})


def test_archive_immutable():assert not C.numeric_archive(archive(x=np.ones(2)),{'x'})['x'].flags.writeable


def test_policy_requires_exact_roster_and_owner():
    owner={'one':'two'};refs={'a':'b'};proof=dict(schema='radar-exact-owner-roster-proof/v1',owner_sha256=C.digest(owner),references_sha256=C.digest(refs))
    C._policy(lambda *_:proof,owner,refs)
    for wrong in [None,True,dict(proof,references_sha256='0'*64),dict(proof,owner_sha256='0'*64)]:
        with pytest.raises(ValueError):C._policy(lambda *_:wrong,owner,refs)


def test_failed_owner_not_bypassed_by_callback(tmp_path):
    def put(name,value):
        p=tmp_path/name;p.write_text(json.dumps(value));return dict(path=name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    owner={'plan':put('plan.json',{}),'intent':put('intent.json',{}),'completion':put('completion.json',{'execution_status':'failed'}),'result':put('result.json',{})}
    with pytest.raises(ValueError,match='successful'):C.successful_owner(tmp_path,owner,{},lambda *_:True)


@pytest.mark.parametrize('path',['../a','/a','a//b','a/./b','a\\b'])
def test_confined_paths(path):
    with pytest.raises(ValueError):C.reference(dict(path=path,bytes=1,sha256='a'*64))


def owned_case(root):
    v=synthetic_values(root);refs={};outputs={}
    def save(name,value,arrays=False):
        path=root/name
        if arrays:
            with path.open('wb')as f:np.savez(f,**value)
        else:path.write_text(json.dumps(value,sort_keys=True))
        r=dict(path=name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest());outputs[name]=r;return r
    prep=save('preparation.json',{'purpose':'synthetic'})
    # Bind the already written synthetic bank to this owned preparation.
    complete_path=root/'bank/COMPLETE.json';complete=json.loads(complete_path.read_bytes());complete['binding']['preparation']=prep;complete['binding_sha256']=C.digest(complete['binding'])
    os.chmod(complete_path,0o600);complete_path.write_text(json.dumps(complete))
    refs['bank_complete']=dict(path='bank/COMPLETE.json',bytes=complete_path.stat().st_size,sha256=hashlib.sha256(complete_path.read_bytes()).hexdigest());outputs['bank/COMPLETE.json']=refs['bank_complete']
    refs['metric']=save('metric.json',v['metric_proof']);refs['metric_arrays']=save('metric.npz',v['metric_arrays'],True)
    field_map={};states=[]
    for i in (0,1):
        field_values={k:v['fields'][k]for k in C.FIELD_KEYS}
        refs['arrays'+str(i)]=save(f'arrays{i}.npz',field_values,True)
        state=dict(positions=v['positions'][i],native_a=v['native_a'],occupancy=v['fields']['occupancies'],uiso=v['fields']['uiso'])
        refs['state'+str(i)]=save(f'state{i}.npz',state,True);states.append(dict(canonical_array_sha256={k:C.signature(a)['sha256']for k,a in state.items()}))
        refs['return'+str(i)]=save(f'return{i}.npz',dict(native_f2=v['native_f2'][i],native_phase=np.zeros(2),native_positions=v['positions'][i]),True)
        curve=dict(x=v['x'],q=v['q'],valid=v['valid'],background=v['background'],calculated=v['native_profiles'][i],intensity=np.zeros(5),weight=np.ones(5))
        curve.update({k+'_mask':np.zeros(5,bool)for k in ('x','intensity','weight','calculated','background')})
        refs['curve'+str(i)]=save(f'curve{i}.npz',curve,True)
        scalar={k:v['fields'][k]for k in ('bab_a','bab_u','species','contract')}
        refs['fields'+str(i)]=save(f'fields{i}.json',dict(schema='radar-native-PXC-context-fields/v1',native_effective_fields_verified=True,array_reference=refs['arrays'+str(i)],raw_return_reference=refs['return'+str(i)],array_signatures={k:C.signature(a)for k,a in field_values.items()},scalar_fields=scalar,metric_roundtrip=v['metric_proof']))
        field_map[('zero','current')[i]]=refs['fields'+str(i)]
    refs['case_record']=save('case.json',dict(native_exports_verified=True,bank_complete=refs['bank_complete'],preparation=prep,fields=field_map,states=states,active_window=v['window']))
    plan=save('plan.json',{'purpose':'synthetic'});outputs.pop('plan.json')
    result=save('result.json',dict(scientific_success=True,plan_sha256=plan['sha256'],outputs=dict(outputs)));outputs.pop('result.json')
    spec=dict(command=['python','--plan','/synthetic/plan.json','--plan-sha256',plan['sha256']])
    intent=save('intent.json',dict(task_id='synthetic',token='a'*32,spec=spec,spec_sha256=C.digest(spec)))
    completion=save('completion.json',dict(execution_status='succeeded',scientific_success=True,exit_code=0,interrupted=False,lingering_processes=[],error=None,result_error=None,task_id='synthetic',token='a'*32,spec_sha256=C.digest(spec),scientific_result=result))
    owner=dict(plan=plan,result=result,intent=intent,completion=completion)
    policy=lambda o,r:dict(schema='radar-exact-owner-roster-proof/v1',owner_sha256=C.digest(o),references_sha256=C.digest(r))
    return owner,refs,policy


def test_successful_owned_reader_and_replay(tmp_path):
    owner,refs,policy=owned_case(tmp_path);case=C.read_completed_case(tmp_path,owner,refs,policy)
    assert R.replay(case,tmp_path/'owned-replay')['passed']


def test_owned_reader_rejects_wrong_roster_proof(tmp_path):
    owner,refs,_=owned_case(tmp_path)
    with pytest.raises(ValueError,match='policy'):C.read_completed_case(tmp_path,owner,refs,lambda *_:True)


def test_owned_reader_rejects_modified_payload(tmp_path):
    owner,refs,policy=owned_case(tmp_path);(tmp_path/refs['arrays0']['path']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='changed'):C.read_completed_case(tmp_path,owner,refs,policy)


def test_total_case_payload_cap(tmp_path,monkeypatch):
    values=synthetic_values(tmp_path);monkeypatch.setattr(C,'MAX_BYTES',16)
    with pytest.raises(ValueError,match='byte cap'):C.validate_case(**values)


def test_wrong_case_state_proof_is_rejected(tmp_path):
    owner,refs,policy=owned_case(tmp_path)
    path=tmp_path/'case.json';record=json.loads(path.read_bytes());record['states'][0]['canonical_array_sha256']['positions']='0'*64
    path.write_text(json.dumps(record));new=dict(refs['case_record'],bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest());refs['case_record']=new
    # Re-sign a fully consistent successful fixture owner, so rejection must
    # come from the case-to-state identity check, not the file hash guard.
    result=json.loads((tmp_path/'result.json').read_bytes());result['outputs']['case.json']=new
    (tmp_path/'result.json').write_text(json.dumps(result));owner['result']=dict(owner['result'],bytes=(tmp_path/'result.json').stat().st_size,sha256=hashlib.sha256((tmp_path/'result.json').read_bytes()).hexdigest())
    completion=json.loads((tmp_path/'completion.json').read_bytes());completion['scientific_result']=owner['result'];(tmp_path/'completion.json').write_text(json.dumps(completion));owner['completion']=dict(owner['completion'],bytes=(tmp_path/'completion.json').stat().st_size,sha256=hashlib.sha256((tmp_path/'completion.json').read_bytes()).hexdigest())
    with pytest.raises(ValueError,match='completed-case proof'):C.read_completed_case(tmp_path,owner,refs,policy)


def test_synthetic_benchmark_main_entry(tmp_path,monkeypatch,capsys):
    from benchmarks.structural_campaign import benchmark_native_case_replay as B
    monkeypatch.setattr(sys,'argv',['benchmark_native_case_replay','--output',str(tmp_path/'benchmark')])
    assert B.main()==0
    result=json.loads(capsys.readouterr().out)
    assert result['synthetic']is True and result['native_calls']==0 and result['real_inputs']==0
    assert (tmp_path/'benchmark/replay/comparison.json').is_file()
