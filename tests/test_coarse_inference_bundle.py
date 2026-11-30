import copy
import io
import json
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from torch import nn

from benchmarks.structural_campaign import coarse_inference_bundle as B
from benchmarks.structural_campaign import cached_training_checkpoint as K


H='1'*64


def raw_json(value):return json.dumps(value,sort_keys=True,separators=(',',':')).encode()
def ref(raw):return dict(bytes=len(raw),sha256=B._sha(raw))
def archive(arrays):
    out=io.BytesIO();np.savez(out,**arrays);return out.getvalue()


def fixture(age=1001):
    arrays=dict(weight=np.arange(4,dtype=np.float32).reshape(2,2),step=np.array(age,dtype=np.float32),
        mean=np.zeros((2,2),np.float32),square=np.ones((2,2),np.float32),rng=np.arange(8,dtype=np.uint8))
    state=dict(model={'weight':dict(tensor='weight'),'_extra_state':dict(metadata=K._atom({'kind':'fixture'}))},
        optimizer={'weight':{k:dict(tensor=v)for k,v in [('step','step'),('exp_avg','mean'),('exp_avg_sq','square')]}},
        groups=[dict(names=['weight'],settings=K._atom(dict(lr=.001)))],torch_rng=dict(tensor='rng'),
        numpy_rng={},python_rng=K._atom(()),tensors={k:K._signature(v)for k,v in arrays.items()})
    data=archive(arrays);contract={'arm':'fixture'}
    header=dict(schema=K.STEP_OFFSET_SCHEMA,complete=True,completed_updates=1,contract=K._atom(contract),
        state=state,state_sha256=K.digest(state),arrays=dict(path='arrays.npz',**ref(data)),optimizer_step_offsets={'weight':age-1})
    return header,data,contract


def extract(header=None,data=None,**change):
    h,a,c=fixture()
    if header is not None:h=header
    if data is not None:a=data
    raw=raw_json(h)
    args=dict(state_reference=ref(raw),archive_reference=ref(a),expected_contract=c,
              expected_model_keys=['weight','_extra_state'],expected_updates=1,expected_ages={'weight':1001})
    args.update(change)
    return B.extract_model(raw,a,**args)


def descriptor(data):
    from benchmarks.structural_campaign import typed_intermediate_features as I
    source=dict(path='source.json',bytes=1,sha256='2'*64)
    record=dict(schema='radar-source-bound-probe-context/v1',parent_frame=dict(path='frame.json',bytes=1,sha256=H),
        source_context=source,histogram_type='PXC',type_path=['instrument','type'],parent_path=['parent_frame'],
        scattering_convention='nuclear_xray',scattering_path=['scattering'])
    reference=dict(path='probe.json',bytes=1,sha256='4'*64)
    probe=dict(record=record,reference=reference,source_reference=source)
    identity=K.digest(dict(record=record,record_reference=reference,source_reference=source))
    return dict(file='catalogue-0.json',**ref(data),identity=H,context_key=[H,'2'*64,identity],parent_id=H,probe=probe,actions=1,catalogue_schema=I.SCHEMA)


def fixture_catalogue_bytes():
    from benchmarks.structural_campaign import typed_intermediate_features as I
    return raw_json(dict(schema=I.SCHEMA))


def public_kwargs():
    from benchmarks.structural_campaign import coarse_action_ranker as S,ragged_candidate_ranker as R
    c=R.input_contract(np.linspace(.5,12.,65),transform_identity=H)
    return dict(input_contract=dict(identity=c.identity,q_edges=c.q_edges.tolist(),transform_identity=H),
        architecture=dict(name=S.ARCHITECTURE,head_kind='bilinear'),source_hashes=B.runtime_sources(),
        runtime=dict(torch=str(torch.__version__),numpy=str(np.__version__)))


def public_payload(kwargs=None):
    kwargs=public_kwargs()if kwargs is None else kwargs;p=extract()
    return B.ModelPayload(p.arrays,{'_extra_state':B.semantic_state(kwargs['input_contract']['identity'])},
                          p.source_checkpoint_sha256,p.source_contract_sha256)


def bundle(directory):
    kwargs=public_kwargs();payload=public_payload(kwargs);data=fixture_catalogue_bytes()
    digest=B.write_bundle(directory,payload,**kwargs,
        catalogues=[(descriptor(data),data)],provenance={'source_owner_sha256':H})
    return digest


def owned():
    task='synthetic_export';token='a'*32;prefix=f'runs/attempts/{task}/{token}/'
    plan=raw_json({'task_id':task});ph=B._sha(plan)
    spec={'command':['python','worker','--plan','/audit/uploads/plan.json','--plan-sha256',ph]}
    intent=raw_json(dict(task_id=task,token=token,spec=spec,spec_sha256=K.digest(spec)))
    state,data,_=fixture();files={'state.json':raw_json(state),'arrays.npz':data}
    result=raw_json(dict(scientific_success=True,completed_updates=1,plan_sha256=ph,
        outputs={'checkpoint-0001/'+k:ref(v)for k,v in files.items()}))
    done=raw_json(dict(task_id=task,token=token,spec_sha256=K.digest(spec),execution_status='succeeded',
        lingering_processes=[],exit_code=0,interrupted=False,scientific_success=True,error=None,result_error=None,scientific_result=ref(result)))
    docs=dict(plan=plan,intent=intent,completion=done,result=result)
    owner={k:dict(path='uploads/plan.json'if k=='plan'else prefix+k+'.json',**ref(v))for k,v in docs.items()}
    return owner,docs,files,dict(expected_task_id=task,expected_plan_sha256=ph,expected_updates=1)


class Tiny(nn.Module):
    def __init__(self):
        super().__init__();random.random();np.random.random();self.weight=nn.Parameter(torch.randn(2,2))
    def get_extra_state(self):return {'kind':'fixture'}
    def set_extra_state(self,state):
        if state!=self.get_extra_state():raise ValueError('extra state')


class TestNumericArchive(unittest.TestCase):
    def test_roundtrip_readonly(self):
        a={'x':np.arange(10,dtype=np.float32)};out=B.read_numeric_archive(archive(a),{k:K._signature(v)for k,v in a.items()})
        np.testing.assert_array_equal(out['x'],a['x']);self.assertFalse(out['x'].flags.writeable)
    def test_object_rejected(self):
        with self.assertRaises(ValueError):B.read_numeric_archive(b'x',{'x':dict(dtype='|O',shape=[1],sha256=H)})
    def test_shape_cap_before_decode(self):
        with self.assertRaises(ValueError):B.read_numeric_archive(b'x',{'x':dict(dtype='<f8',shape=[2**24],sha256=H)})
    def test_total_cap(self):
        sig=dict(dtype='<f8',shape=[B.MAX_TENSOR_BYTES//8],sha256=H)
        with self.assertRaises(ValueError):B.read_numeric_archive(b'x',{str(i):sig for i in range(3)})
    def test_unknown_file(self):
        with self.assertRaises(ValueError):B.read_numeric_archive(archive({'x':np.zeros(1)}),{'y':K._signature(np.zeros(1))})
    def test_payload_hash(self):
        a=np.zeros(1);sig=K._signature(a);sig['sha256']=H
        with self.assertRaises(ValueError):B.read_numeric_archive(archive({'x':a}),{'x':sig})
    def test_header_shape(self):
        a=np.zeros(2);sig=K._signature(a);sig['shape']=[1]
        with self.assertRaises(ValueError):B.read_numeric_archive(archive({'x':a}),{'x':sig})
    def test_duplicate_zip_member(self):
        a=np.zeros(1);memory=io.BytesIO();npy=io.BytesIO();np.save(npy,a)
        with zipfile.ZipFile(memory,'w')as z:
            z.writestr('x.npy',npy.getvalue());z.writestr('x.npy',npy.getvalue())
        with self.assertRaises(ValueError):B.read_numeric_archive(memory.getvalue(),{'x':K._signature(a)})
    def test_nonfinite(self):
        a=np.array([np.inf]);sig=dict(dtype=a.dtype.str,shape=[1],sha256=B._sha(a.tobytes()))
        with self.assertRaises(ValueError):B.read_numeric_archive(archive({'x':a}),{'x':sig})
    def test_json_duplicates(self):
        with self.assertRaises(ValueError):B._json(b'{"a":1,"a":2}')


class TestExtraction(unittest.TestCase):
    def test_only_model(self):
        p=extract();self.assertEqual(set(p.arrays),{'weight'});self.assertEqual(dict(p.metadata),{'_extra_state':{'kind':'fixture'}})
    def test_wrong_final_step(self):
        h,a,_=fixture();h['completed_updates']=0
        with self.assertRaises(ValueError):extract(h,a)


class TestOwner(unittest.TestCase):
    def test_closed_owner(self):
        owner,docs,files,kw=owned();result,refs=B.admit_owned_checkpoint(owner,docs,files,**kw)
        self.assertTrue(result['scientific_success']);self.assertEqual(set(refs),set(files))
    def test_result_substitution(self):
        owner,docs,files,kw=owned();value=json.loads(docs['result']);value['completed_updates']=0
        docs['result']=raw_json(value);owner['result'].update(ref(docs['result']))
        with self.assertRaises(ValueError):B.admit_owned_checkpoint(owner,docs,files,**kw)
    def test_stale_plan_command(self):
        owner,docs,files,kw=owned();value=json.loads(docs['intent']);value['spec']['command'][-1]=H;value['spec_sha256']=K.digest(value['spec'])
        docs['intent']=raw_json(value);owner['intent'].update(ref(docs['intent']))
        done=json.loads(docs['completion']);done['spec_sha256']=value['spec_sha256'];docs['completion']=raw_json(done);owner['completion'].update(ref(docs['completion']))
        with self.assertRaises(ValueError):B.admit_owned_checkpoint(owner,docs,files,**kw)
    def test_missing_lingering_proof(self):
        owner,docs,files,kw=owned();done=json.loads(docs['completion']);done.pop('lingering_processes');docs['completion']=raw_json(done);owner['completion'].update(ref(docs['completion']))
        with self.assertRaises(ValueError):B.admit_owned_checkpoint(owner,docs,files,**kw)
    def test_wrong_checkpoint_file(self):
        owner,docs,files,kw=owned();files['arrays.npz']+=b'bad'
        with self.assertRaises(ValueError):B.admit_owned_checkpoint(owner,docs,files,**kw)
    def test_incomplete(self):
        h,a,_=fixture();h['complete']=False
        with self.assertRaises(ValueError):extract(h,a)
    def test_contract(self):
        with self.assertRaises(ValueError):extract(expected_contract={'arm':'different'})
    def test_model_keys(self):
        with self.assertRaises(ValueError):extract(expected_model_keys=['weight'])
    def test_age(self):
        with self.assertRaises(ValueError):extract(expected_ages={'weight':1002})
    def test_no_undeclared_optimizer(self):
        with self.assertRaises(ValueError):extract(expected_ages={})
    def test_state_hash(self):
        h,a,_=fixture();h['state']['python_rng']=K._atom((1,))
        with self.assertRaises(ValueError):extract(h,a)


class TestBundle(unittest.TestCase):
    def test_scalar_model_tensor_keeps_shape(self):
        with tempfile.TemporaryDirectory()as d:
            data=fixture_catalogue_bytes();kwargs=public_kwargs()
            payload=B.ModelPayload({'scale':np.array(.5,np.float32)},public_payload(kwargs).metadata,H,H)
            digest=B.write_bundle(d,payload,**kwargs,
                catalogues=[(descriptor(data),data)],provenance={'source_owner_sha256':H})
            _,got=B.read_bundle(d,digest)
            self.assertEqual(got.arrays['scale'].shape,());self.assertEqual(got.arrays['scale'].dtype,np.float32)
    def test_numeric_metadata_roundtrip(self):
        with tempfile.TemporaryDirectory()as d:
            digest=bundle(d);r,p=B.read_bundle(d,digest)
            np.testing.assert_array_equal(p.arrays['weight'],extract().arrays['weight'])
            self.assertEqual(dict(p.metadata),dict(public_payload().metadata))
            self.assertEqual(set(r['provenance']),{'source_owner_sha256','source_checkpoint_sha256','source_contract_sha256'})
    def test_extra_file(self):
        with tempfile.TemporaryDirectory()as d:
            digest=bundle(d);Path(d,'optimizer.npz').write_bytes(b'x')
            with self.assertRaises(ValueError):B.read_bundle(d,digest)
    def test_nonempty_output(self):
        with tempfile.TemporaryDirectory()as d:
            bundle(d)
            with self.assertRaises(ValueError):bundle(d)
    def test_changed_manifest(self):
        with tempfile.TemporaryDirectory()as d:
            bundle(d)
            with self.assertRaises(ValueError):B.read_bundle(d,H)
    def test_changed_catalogue(self):
        with tempfile.TemporaryDirectory()as d:
            digest=bundle(d);Path(d,'catalogue-0.json').write_bytes(b'bad')
            with self.assertRaises(ValueError):B.read_bundle(d,digest)
    def test_symlink(self):
        with tempfile.TemporaryDirectory()as d:
            digest=bundle(d);p=Path(d,'catalogue-0.json');p.unlink();p.symlink_to('manifest.json')
            with self.assertRaises(ValueError):B.read_bundle(d,digest)
    def test_three_component_context(self):
        d=descriptor(b'x');d['context_key']=d['context_key'][:2]
        with self.assertRaises(ValueError):B._catalogue_descriptor(d)
    def test_training_metadata_rejected(self):
        with self.assertRaises(ValueError):B._inference_metadata({'nested':{'optimizer':{}}})
    def test_header_cap(self):
        data=io.BytesIO()
        with zipfile.ZipFile(data,'w')as z:z.writestr('x.npy',b'x'*(B.MAX_HEADER_BYTES+1))
        with self.assertRaises(ValueError):B.read_numeric_archive(data.getvalue(),{'x':dict(dtype='<f4',shape=[0],sha256=B._sha(b''))})

    def test_public_mapping_extras_rejected_before_write(self):
        for field in ('input_contract','architecture','source_hashes','runtime'):
            with tempfile.TemporaryDirectory()as d:
                kwargs=public_kwargs();payload=public_payload(kwargs);kwargs[field]['optimizer']={'nested':'state'}
                with self.assertRaises(ValueError):B.write_bundle(d,payload,**kwargs,
                    catalogues=[(descriptor(b'{}'),b'{}')],provenance={'source_owner_sha256':H})
                self.assertEqual(list(Path(d).iterdir()),[])

    def test_nested_or_wrong_typed_fields_rejected(self):
        changes=[('input_contract','q_edges',[False]*65),('architecture','head_kind',{'value':'bilinear'}),
            ('runtime','torch',{'version':'2.5.1'}),('source_hashes',B.__name__,{'sha256':H})]
        for field,key,value in changes:
            with tempfile.TemporaryDirectory()as d:
                kwargs=public_kwargs();payload=public_payload(kwargs);kwargs[field][key]=value
                with self.assertRaises(ValueError):B.write_bundle(d,payload,**kwargs,
                    catalogues=[(descriptor(b'{}'),b'{}')],provenance={'source_owner_sha256':H})
                self.assertEqual(list(Path(d).iterdir()),[])

    def test_semantic_extra_state_exact_fields_and_types(self):
        for key,value in [('surprise',{}),('max_actions',True),('head_kind',{'value':'bilinear'})]:
            with tempfile.TemporaryDirectory()as d:
                kwargs=public_kwargs();payload=public_payload(kwargs);metadata=copy.deepcopy(dict(payload.metadata))
                metadata['_extra_state'][key]=value;payload=B.ModelPayload(payload.arrays,metadata,H,H)
                with self.assertRaises(ValueError):B.write_bundle(d,payload,**kwargs,
                    catalogues=[(descriptor(b'{}'),b'{}')],provenance={'source_owner_sha256':H})
                self.assertEqual(list(Path(d).iterdir()),[])

    def test_read_revalidates_all_public_mappings(self):
        for field in ('input_contract','architecture','source_hashes','runtime','extra_state'):
            with tempfile.TemporaryDirectory()as d:
                bundle(d);p=Path(d,'manifest.json');record=json.loads(p.read_bytes())
                if field=='extra_state':
                    metadata=K._unatom(record['model']['_extra_state']['metadata']);metadata['surprise']={}
                    record['model']['_extra_state']['metadata']=K._atom(metadata)
                else:record[field]['extra']={'nested':'value'}
                raw=raw_json(record);p.write_bytes(raw)
                with self.assertRaises(ValueError):B.read_bundle(d,B._sha(raw))

    def test_cumulative_catalogue_cap_before_write(self):
        with tempfile.TemporaryDirectory()as d:
            data=fixture_catalogue_bytes();kwargs=public_kwargs();payload=public_payload(kwargs);a=descriptor(data);b=copy.deepcopy(a);b['context_key'][1]='5'*64
            with patch.object(B,'MAX_CATALOGUE_TOTAL_BYTES',len(data)*2-1):
                with self.assertRaisesRegex(ValueError,'Cumulative'):B.write_bundle(d,payload,**kwargs,
                    catalogues=[(a,data),(b,data)],provenance={'source_owner_sha256':H})
            self.assertEqual(list(Path(d).iterdir()),[])

    def test_cumulative_catalogue_cap_on_read(self):
        with tempfile.TemporaryDirectory()as d:
            digest=bundle(d)
            with patch.object(B,'MAX_CATALOGUE_TOTAL_BYTES',1):
                with self.assertRaisesRegex(ValueError,'Cumulative'):B.read_bundle(d,digest)

    def test_duplicate_model_reference_rejected(self):
        with tempfile.TemporaryDirectory()as d:
            bundle(d);p=Path(d,'manifest.json');record=json.loads(p.read_bytes());record['model']['second_weight']=record['model']['weight']
            raw=raw_json(record);p.write_bytes(raw)
            with self.assertRaisesRegex(ValueError,'Unique'):B.read_bundle(d,B._sha(raw))

    def test_probe_nested_extra_rejected(self):
        value=descriptor(b'{}');value['probe']['record']['parent_frame']['optimizer']={}
        with self.assertRaises(ValueError):B._catalogue_descriptor(value)

    def test_total_bundle_cap_before_write(self):
        with tempfile.TemporaryDirectory()as d:
            with patch.object(B,'MAX_BUNDLE_BYTES',1):
                with self.assertRaisesRegex(ValueError,'Cumulative'):bundle(d)
            self.assertEqual(list(Path(d).iterdir()),[])


class TestRuntime(unittest.TestCase):
    def setUp(self):torch.set_num_threads(1)
    def snapshot(self):return random.getstate(),np.random.get_state(),torch.random.get_rng_state().clone()
    def unchanged(self,state):
        self.assertEqual(random.getstate(),state[0]);self.assertEqual(np.random.get_state()[0],state[1][0])
        np.testing.assert_array_equal(np.random.get_state()[1],state[1][1]);self.assertEqual(np.random.get_state()[2:],state[1][2:])
        self.assertTrue(torch.equal(torch.random.get_rng_state(),state[2]))
    def test_restore_and_rng(self):
        s=self.snapshot();model=B.restore_model(extract(),Tiny);self.unchanged(s)
        np.testing.assert_array_equal(model.weight.detach().numpy(),extract().arrays['weight'])
        self.assertFalse(model.training);self.assertFalse(model.weight.requires_grad)
    def test_failure_preserves_rng(self):
        s=self.snapshot()
        def bad():Tiny();raise ValueError('failure')
        with self.assertRaises(ValueError):B.restore_model(extract(),bad)
        self.unchanged(s)
    def test_extra_state_mismatch(self):
        p=extract();q=B.ModelPayload(p.arrays,{'_extra_state':{'kind':'wrong'}},H,H);s=self.snapshot()
        with self.assertRaises(ValueError):B.restore_model(q,Tiny)
        self.unchanged(s)
    def test_bundle_failure_preserves_rng(self):
        s=self.snapshot()
        with tempfile.TemporaryDirectory()as d:
            digest=bundle(d)
            with self.assertRaises(ValueError):B.load_predictor(d,digest,expected_contexts=[])
        self.unchanged(s)
    def test_affine_mask_once(self):
        x=np.ones((1,3,64),np.float32);mask=np.ones((1,64),bool);mask[:,0]=False;x[:,:,0]=np.nan
        mean=np.ones((3,1),np.float32)*.5;scale=np.ones((3,1),np.float32)*2
        y=B.affine_input(x,mask,mean,scale);self.assertTrue((y[:,:,0]==0).all());self.assertTrue((y[:,:,1:]==.25).all())
    def test_affine_all_masked_rejected(self):
        with self.assertRaises(ValueError):B.affine_input(np.ones((1,3,64),np.float32),np.zeros((1,64),bool),np.zeros((3,1),np.float32),np.ones((3,1),np.float32))
    def test_unscored_dispositions_returned_unchanged(self):
        context=(H,'2'*64,'3'*64);unscored=({'artifact_identity':'4'*64,'reason':'unsupported static descriptor'},)
        cat=SimpleNamespace(unscored=unscored,metadata={'probe':{'record':{'histogram_type':'PXC'}}},
            actions=(SimpleNamespace(group=(1,1,1),key=(H,'5'*64)),))
        model=SimpleNamespace(input_contract=SimpleNamespace(identity=H,q_edges=np.linspace(.5,12.,65)),
            frozen_A_mean=torch.zeros((3,1)),frozen_A_scale=torch.ones((3,1)),
            encoder=SimpleNamespace(embedding=lambda values,valid:torch.zeros((len(values),128))),
            _score_context=lambda embedding,catalogue,chunk:torch.zeros((len(embedding),1)))
        predictor=B.CoarsePredictor(model,{}, {context:cat})
        result=predictor.predict(np.ones((1,3,64),np.float32),np.ones((1,64),bool),context_key=context,
            probe_identity=context[2],histogram_type='PXC',input_contract_identity=H)
        self.assertIs(result['unscored'],unscored)
        self.assertEqual(result['score_semantics'],B.SCORE_SEMANTICS)
        self.assertIn('not physical absence',result['score_semantics'])
    def test_pinned_dependency_inventory(self):
        names=B.runtime_sources()
        for name in ('benchmarks.structural_campaign.invariant_displacement_contract','gpx_recipe.structural_live.optimization.physical_prior_geometry','gpx_recipe.preparation.structural_attention_pool'):
            self.assertIn(name,names)
    def test_current_architecture_state_roundtrip(self):
        from benchmarks.structural_campaign import coarse_action_ranker as S,ragged_candidate_ranker as R
        contract=R.input_contract(np.linspace(.5,12.,65),transform_identity=H)
        def factory():
            model=S.network(contract,head_kind='bilinear')
            model.register_buffer('frozen_A_mean',torch.zeros((3,1)));model.register_buffer('frozen_A_scale',torch.ones((3,1)))
            return model
        model=factory();self.assertEqual(len(list(model.named_parameters())),88)
        state=model.state_dict();arrays={k:v.detach().numpy().copy()for k,v in state.items()if isinstance(v,torch.Tensor)}
        metadata={k:v for k,v in state.items()if not isinstance(v,torch.Tensor)}
        loaded=B.restore_model(B.ModelPayload(arrays,metadata,H,H),factory)
        for k,v in loaded.state_dict().items():
            if isinstance(v,torch.Tensor):self.assertTrue(torch.equal(v,state[k]))
            else:self.assertEqual(v,state[k])
    def test_synthetic_catalogue_predictor_roundtrip(self):
        from benchmarks.structural_campaign import (coarse_action_ranker as S,ragged_candidate_ranker as R,
            coarse_action_features as F,typed_intermediate_features as I,parent_candidate_contract as C)
        from test_coarse_action_features import inputs
        from test_typed_intermediate_features import inventory
        cat=I.augment_features(F.compile_features(**inputs()),inventories=[inventory(period=2)])
        self._catalogue_predictor_roundtrip(cat)
    def test_synthetic_F_catalogue_predictor_roundtrip(self):
        from benchmarks.structural_campaign import coarse_action_features as F
        from test_coarse_action_features import inputs
        self._catalogue_predictor_roundtrip(F.compile_features(**inputs(probe='PXC')))
    def _catalogue_predictor_roundtrip(self,cat):
        from benchmarks.structural_campaign import (coarse_action_ranker as S,ragged_candidate_ranker as R,
            parent_candidate_contract as C)
        value=dict(schema=cat.schema,context_key=list(cat.context_key),identity=cat.identity,
            parent_features=cat.parent_features.tolist(),metadata=C.plain(cat.metadata),unscored=C.plain(cat.unscored),
            actions=[dict(key=list(a.key),group=list(a.group),values=a.values.tolist(),operations=a.operations.tolist(),aliases=list(a.aliases))for a in cat.actions])
        data=raw_json(value)
        desc=dict(file='catalogue-0.json',**ref(data),identity=cat.identity,context_key=list(cat.context_key),
            parent_id=cat.context_key[0],probe=C.plain(cat.metadata['probe']),actions=len(cat.actions),catalogue_schema=cat.schema)
        contract=R.input_contract(np.linspace(.5,12.,65),transform_identity=H)
        model=S.network(contract,head_kind='bilinear').eval()
        model.register_buffer('frozen_A_mean',torch.zeros((3,1)));model.register_buffer('frozen_A_scale',torch.ones((3,1)))
        state=model.state_dict();payload=B.ModelPayload({k:v.detach().numpy().copy()for k,v in state.items()if isinstance(v,torch.Tensor)},
            {k:v for k,v in state.items()if not isinstance(v,torch.Tensor)},H,H)
        with tempfile.TemporaryDirectory()as d:
            digest=B.write_bundle(d,payload,input_contract=dict(q_edges=contract.q_edges.tolist(),transform_identity=H,identity=contract.identity),
                architecture=dict(name=S.ARCHITECTURE,head_kind='bilinear'),source_hashes=B.runtime_sources(),
                runtime=dict(torch=str(torch.__version__),numpy=str(np.__version__)),catalogues=[(desc,data)],provenance={'source_owner_sha256':H})
            predictor=B.load_predictor(d,digest,expected_contexts=[cat.context_key])
            self.assertIs(type(predictor._catalogues[cat.context_key]),type(cat))
            x=np.linspace(0,1,192,dtype=np.float32).reshape(1,3,64);mask=np.ones((1,64),bool)
            output=predictor.predict(x,mask,context_key=cat.context_key,probe_identity=cat.context_key[2],
                histogram_type=cat.metadata['probe']['record']['histogram_type'],input_contract_identity=contract.identity)
            with torch.no_grad():
                expected=model._score_context(model.encoder.embedding(torch.from_numpy(x),torch.from_numpy(mask)),cat,S.CHUNK_ACTIONS).numpy()
            np.testing.assert_array_equal(output['action_logits'],expected)
            np.testing.assert_allclose(output['probabilities'].sum(axis=1),1.,rtol=0,atol=1e-14)
            with self.assertRaises(ValueError):predictor.predict(x,mask,context_key=cat.context_key,probe_identity=H,
                histogram_type='PXC',input_contract_identity=contract.identity)


if __name__=='__main__':unittest.main()
