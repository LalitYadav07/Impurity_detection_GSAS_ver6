import copy
import hashlib
import io
import json
from types import SimpleNamespace
import numpy as np
import pytest
from benchmarks.structural_campaign import fresh_coarse_postprocess as P

H='a'*64

def spec():
 return dict(catalogue={'path':'cat.json','bytes':1,'sha256':H},numeric_owner={},compatibility_owner={},pair_features={'path':'pairs.npz','bytes':1,'sha256':H},feature_owner={},context_key=[H]*3)

def plan():
 return dict(schema=P.SCHEMA,execution_authorized=True,fixed_updates=6000,case_names=list(P.CASES),training_contexts_modified=False,Ru_enabled=False,
  arms={arm:dict(owner={'plan':{'sha256':H}},expected_plan_sha256=H,expected_arm=arm,expected_pair_id='fixed-pair')for arm in P.ARMS},
  reported_targets=[dict(case=P.CASES[0],space_group=12),dict(case=P.CASES[1],space_group=166)])

@pytest.mark.parametrize('change',['missing_owner','wrong_checkpoint','case_order','Ru','pair_mismatch','wrong_target','unreleased'])
def test_plan_rejects_unready_or_changed_scope(change):
 p=plan()
 if change=='missing_owner':p['arms'][P.ARMS[0]]['owner']=None
 elif change=='wrong_checkpoint':p['fixed_updates']=1000
 elif change=='case_order':p['case_names'].reverse()
 elif change=='Ru':p['Ru_enabled']=True
 elif change=='pair_mismatch':p['arms'][P.ARMS[0]]['expected_pair_id']='other'
 elif change=='unreleased':p['execution_authorized']=False
 else:p['reported_targets'][0]['space_group']=1
 with pytest.raises(ValueError):P.ready(p)

def test_fixed_ready_plan():assert P.ready(plan())

def pairs(bad=False):
 valid=np.zeros((2,4096),bool);valid[:,:2956]=True;features=np.zeros((2,3,4096),np.float32);features[0,:,0]=[1.,2.,1.];features[1,:2,0]=1.
 if bad:features[1,2,0]=.1
 arrays=dict(features=features,valid=valid,q_edges=np.linspace(.5,12.,4097),coverage=valid.astype(np.float32),pair_scales=np.ones(2),shared_q=np.arange(17105,dtype=np.float64));b=io.BytesIO();np.savez(b,**arrays)
 headers={name:dict(dtype=a.dtype.str,shape=list(a.shape))for name,a in arrays.items()}
 return b.getvalue(),headers

def test_prepared_pairs_keep_original_mask_and_zero_control():
 x,m,q=P.read_pairs(*pairs());assert x.shape==(2,3,4096)and m.sum(axis=1).tolist()==[2956,2956]and not x.flags.writeable
 with pytest.raises(ValueError):P.read_pairs(*pairs(True))

def test_wrong_archive_header_rejected_before_np_load(monkeypatch):
 raw,h=pairs();h['features']['shape'][0]=3
 monkeypatch.setattr(np,'load',lambda *a,**k:(_ for _ in()).throw(AssertionError('must reject header first')))
 with pytest.raises(ValueError):P.read_pairs(raw,h)

def test_return_is_saved_before_postprocessing_and_not_recomputed(tmp_path,monkeypatch):
 calls=[];context=(H,)*3
 class Predictor:
  _model=SimpleNamespace(input_contract=SimpleNamespace(identity=H))
  def predict(self,*args,**kwargs):
   calls.append(kwargs);return dict(action_logits=np.ones((2,1)),probabilities=np.ones((2,1)),groups=[(12,1,1)],action_keys=[context],context_key=context)
 predictor=Predictor();raw,headers=pairs();x,m,_=P.read_pairs(raw,headers)
 out=tmp_path/'pred';P.save_prediction(predictor,x,m,context,out)
 assert len(calls)==1 and 'targets'not in calls[0]and(out/'raw-scores.npz').is_file()
 with pytest.raises(FileExistsError):P.save_prediction(predictor,x,m,context,out)
 assert len(calls)==1
 out2=tmp_path/'failure';monkeypatch.setattr(P.B,'_blob',lambda *a:(_ for _ in()).throw(ValueError('postprocessing failure')))
 with pytest.raises(ValueError):P.save_prediction(predictor,x,m,context,out2)
 assert(out2/'raw-scores.npz').is_file()

def test_extension_is_separate_from_training_contexts():
 value=P.extension_record(H,{'path':'training-bundle/model/model.npz','bytes':42,'sha256':'b'*64},spec())
 assert value['training_contexts_modified']is False and value['training_manifest_sha256']==H
 assert value['context_key']==[H]*3 and 'reported_targets'not in value

def test_summed_SG_tie_interval_and_unknown_target():
 value=dict(groups=[(12,1,1),(12,2,1),(166,1,1)],probabilities=np.array([[.25,.25,.5],[.1,.1,.8]]))
 targets=[dict(case=P.CASES[0],space_group=12),dict(case=P.CASES[1],space_group=166)]
 out=P.summarize_targets(value,targets);assert out['cases'][0]['target_rank_interval']==[1,2]and out['cases'][1]['target_rank_interval']==[1,1]
 assert out['calibrated']is False

def test_raw_catalogue_bytes_are_not_reserialized(monkeypatch):
 raw=b'{ "schema": "example", "metadata": {"probe": {}}, "identity": "x", "context_key": ["p","f","q"], "actions": [1] }\n'
 class Reader:
  def read(self,ref):return raw
 monkeypatch.setattr(P.B,'_catalogue',lambda value,desc:'validated')
 cat,desc,preserved=P.catalogue(Reader(),dict(path='catalogue.json',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
 assert preserved==raw and desc['sha256']==hashlib.sha256(raw).hexdigest()


def test_Q_header_bound_before_allocation():
 b=io.BytesIO();np.save(b,np.linspace(.5,12.,4097),allow_pickle=False);assert P.read_q(b.getvalue()).shape==(4097,)
 bad=io.BytesIO();np.save(bad,np.ones(4097,dtype=np.float32),allow_pickle=False)
 with pytest.raises(ValueError):P.read_q(bad.getvalue())
 with pytest.raises(ValueError):P.read_q(b.getvalue()+b'extra')


@pytest.mark.parametrize('nested',[False,True])
def test_runtime_staging_preserves_training_source_and_initializers(tmp_path,nested):
 root=tmp_path/'original';root.mkdir();out=tmp_path/'out';out.mkdir();files={}
 controller=root/'uploads/run/controller'if nested else root;controller.mkdir(parents=True,exist_ok=True)
 for name,content in {'source/benchmarks/__init__.py':b'','source/benchmarks/structural_campaign/__init__.py':b'', 'source/nova/src/gpx_recipe/__init__.py':b'', 'source/benchmarks/structural_campaign/coarse_action_features.py':b'ORIGINAL_F=1\n'}.items():
  path=controller/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(content);files[name]=dict(bytes=len(content),sha256=hashlib.sha256(content).hexdigest())
 raw=json.dumps(dict(schema='radar-fresh-joint-three-parent/v1',files=files)).encode();(controller/'plan.json').write_bytes(raw);planref=dict(path=str((controller/'plan.json').relative_to(root)),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 overlays={}
 for name in('coarse_inference_bundle.py','fresh_coarse_inference_bundle.py','fresh_coarse_postprocess.py'):
  f=tmp_path/name;f.write_text('# explicit exporter\n');b=f.read_bytes();overlays['source/benchmarks/structural_campaign/'+name]=dict(file=str(f),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())
 m=P.stage_runtime(root,planref,overlays,out)
 assert(out/'source/benchmarks/structural_campaign/coarse_action_features.py').read_bytes()==b'ORIGINAL_F=1\n'
 assert(out/'source/benchmarks/__init__.py').exists()and len(m['files'])==7


def test_runtime_staging_rejects_wrong_source_or_extra_overlay(tmp_path):
 root=tmp_path/'original';root.mkdir();out=tmp_path/'out';out.mkdir()
 raw=json.dumps(dict(schema='radar-fresh-joint-three-parent/v1',files={})).encode();(root/'plan.json').write_bytes(raw);ref=dict(path='plan.json',bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
 with pytest.raises(ValueError):P.stage_runtime(root,ref,{'source/benchmarks/structural_campaign/coarse_action_features.py':{}},out)
 assert not list(out.iterdir())


def test_swapped_report_target_is_rejected_before_ready():
 p=plan();p['reported_targets'].reverse()
 with pytest.raises(ValueError):P.ready(p)


def test_changed_original_training_weights_are_rejected(tmp_path):
 path=tmp_path/'model.npz';path.write_bytes(b'weights');ref=dict(bytes=7,sha256=hashlib.sha256(b'weights').hexdigest())
 assert P.unchanged_weight(path,ref)
 path.write_bytes(b'changed')
 with pytest.raises(ValueError):P.unchanged_weight(path,ref)


def test_changed_outer_manifest_is_rejected(tmp_path):
 directory=tmp_path/'bundle';(directory/'model').mkdir(parents=True);(directory/'model/model.npz').write_bytes(b'weights');(directory/'manifest.json').write_bytes(b'{}')
 weights=dict(bytes=7,sha256=hashlib.sha256(b'weights').hexdigest());digest=hashlib.sha256(b'{}').hexdigest()
 assert P.unchanged_bundle(directory,digest,weights)
 (directory/'manifest.json').write_bytes(b'{ }')
 with pytest.raises(ValueError):P.unchanged_bundle(directory,digest,weights)
