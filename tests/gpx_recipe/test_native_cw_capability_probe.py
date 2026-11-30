"""Synthetic-only capability reporting; no installed/native kernel is invoked."""
import ast
import inspect
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import native_cw_capability_probe as P


def toy(pos, sig, gam, shl, x):
    return np.asarray((x-pos)*.01 + sig*.02 + gam*.03 - shl, np.float32)


def eligible(monkeypatch, tmp_path, *, mutate_batch=False, fail_batch=False, batch_mutator=None, native_double_product=False):
    calls=[]
    def wrapper(pos,sig,gam,shl,x):
        calls.append((pos,len(x)))
        return toy(pos,sig,gam,shl,x),1.
    driver=lambda:None
    powder=SimpleNamespace(getFCJVoigt3=wrapper,pyd=SimpleNamespace(__file__=str(tmp_path/'native')))
    math=SimpleNamespace(G2pwd=powder,getPowderProfile=driver)
    monkeypatch.setattr(P.CW,'_hash_function',lambda fn:P.CW.WRAPPER_SHA256 if fn is wrapper else P.CW.DRIVER_SHA256)
    monkeypatch.setattr(P,'_file_sha',lambda path:P.CW.BINARY_SHA256)
    monkeypatch.setattr(P,'_generic_metadata',lambda:dict(expected_abi=P.GENERIC.ABI,receipt={'synthetic':True}))
    class Batch:
        receipt={'synthetic':True}
        rows=0
        def __init__(self, received):assert received is math
        def render(self,records,x,*,scope,initial):
            assert scope is P.CW.SCOPE
            if fail_batch:raise P.CW.BatchUnavailable('synthetic render failure')
            out=initial.copy()
            for args,height,(lo,hi) in zip(records.parameters[:,1:],records.heights,records.bounds):
                fp=toy(*args,x[lo:hi])
                out[lo:hi]+=height*(fp.astype(np.float64)if native_double_product else fp)
            self.rows=len(records.heights)
            if mutate_batch:out[0]=np.nextafter(out[0],np.inf)
            if batch_mutator is not None:out=batch_mutator(out)
            return out
    monkeypatch.setattr(P.CW,'NativeCWPeakBatch',Batch)
    return math,calls


def test_eligible_tiny_parity_and_six_kernel_bound(monkeypatch,tmp_path):
    math,calls=eligible(monkeypatch,tmp_path)
    result=P.probe(tmp_path/'out',math=math)
    assert result['status']=='passed' and result['eligible'] and result['parity_passed']
    assert len(calls)==3 and result['confirmed_peak_kernels']==6
    assert result['counts']['batch_render_entered']==result['counts']['batch_render_returned']==1
    assert result['counts']['maximum_peak_kernels']==6
    assert not result['production_enabled']
    assert (tmp_path/'out/scalar.npz').is_file() and (tmp_path/'out/batch.npz').is_file()
    with np.load(tmp_path/'out/scalar.npz') as a,np.load(tmp_path/'out/batch.npz')as b:
        assert a['signal'].tobytes()==b['signal'].tobytes()
    assert json.loads((tmp_path/'out/RESULT.json').read_text())['status']=='passed'


def test_mismatched_pin_never_constructs_or_runs(monkeypatch,tmp_path):
    math,calls=eligible(monkeypatch,tmp_path)
    monkeypatch.setattr(P.CW,'_hash_function',lambda fn:'unreviewed')
    monkeypatch.setattr(P.CW,'NativeCWPeakBatch',lambda _:pytest.fail('constructor entered'))
    result=P.probe(tmp_path/'out',math=math)
    assert result['status']=='unavailable' and not result['eligible'] and calls==[]
    assert result['counts']['scalar_wrapper_entered']==0
    assert not (tmp_path/'out/inputs.npz').exists()


def test_missing_gsas_reports_unavailable(monkeypatch,tmp_path):
    def missing(name):raise ModuleNotFoundError('synthetic missing runtime',name=name)
    monkeypatch.setattr(P.importlib,'import_module',missing)
    result=P.probe(tmp_path/'out')
    assert result['status']=='unavailable' and result['observed']=={}
    assert result['counts']['batch_kernel_upper_bound']==0


@pytest.mark.parametrize('reason',['Installed native peak helper is unavailable','Unsupported native batch ABI','CW native symbol differs from wrapper capsule'])
def test_strict_constructor_failure_never_runs_kernels(monkeypatch,tmp_path,reason):
    math,calls=eligible(monkeypatch,tmp_path)
    def reject(_):raise P.CW.BatchUnavailable(reason)
    monkeypatch.setattr(P.CW,'NativeCWPeakBatch',reject)
    result=P.probe(tmp_path/'out',math=math)
    assert result['status']=='unavailable' and result['reason']==reason and not calls


def test_mismatch_preserves_both_returns(monkeypatch,tmp_path):
    math,_=eligible(monkeypatch,tmp_path,mutate_batch=True)
    result=P.probe(tmp_path/'out',math=math)
    assert result['status']=='parity_failed' and not result['parity_passed']
    assert result['maximum_absolute_error']>0
    assert {'scalar.npz','batch.npz'}<=set(result['outputs'])


def test_scalar_failure_stops_before_batch(monkeypatch,tmp_path):
    math,calls=eligible(monkeypatch,tmp_path)
    def wrong(*args):return np.zeros(len(args[-1]),np.float64),1.
    math.G2pwd.getFCJVoigt3=wrong
    monkeypatch.setattr(P.CW,'_hash_function',lambda fn:P.CW.DRIVER_SHA256 if fn is math.getPowderProfile else P.CW.WRAPPER_SHA256)
    result=P.probe(tmp_path/'out',math=math)
    assert result['status']=='failed'
    assert result['counts']['scalar_wrapper_entered']==result['counts']['scalar_wrapper_returned']==1
    assert result['counts']['batch_render_entered']==0
    with np.load(tmp_path/'out/scalar-return-1.npz')as saved:
        assert saved['returned'].dtype==np.float64
    assert json.loads((tmp_path/'out/scalar-return-1.json').read_text())['retained']


def test_failed_batch_has_honest_upper_bound(monkeypatch,tmp_path):
    math,calls=eligible(monkeypatch,tmp_path,fail_batch=True)
    result=P.probe(tmp_path/'out',math=math)
    assert result['status']=='failed' and len(calls)==3
    assert result['counts']['batch_render_entered']==1 and result['counts']['batch_render_returned']==0
    assert result['counts']['batch_kernel_upper_bound']==3
    assert result['counts']['batch_confirmed_logical_peaks']==0
    assert (tmp_path/'out/scalar.npz').is_file()


def test_original_numpy_promotion_expression_is_kept():
    tree=ast.parse(inspect.getsource(P.probe))
    adds=[n for n in ast.walk(tree)if isinstance(n,ast.AugAssign)]
    assert any(isinstance(n.target,ast.Subscript)and isinstance(n.target.value,ast.Name)
               and n.target.value.id=='scalar' and ast.dump(n.value)==ast.dump(ast.parse('height * fp',mode='eval').body)
               for n in adds)


def test_output_is_bounded_and_never_overwritten(tmp_path):
    output=P._Output(tmp_path/'out')
    with pytest.raises(ValueError):output.put('oversize',b'x'*(P.MAX_OUTPUT_BYTES+1))
    output.json('kept.json',{'ok':True})
    with pytest.raises(FileExistsError):P._Output(tmp_path/'out')
    with pytest.raises(ValueError):output.json('kept.json',{'ok':False})


def test_no_runtime_builder_is_called(monkeypatch,tmp_path):
    math,_=eligible(monkeypatch,tmp_path)
    monkeypatch.setattr(P.GENERIC,'build',lambda *a,**k:pytest.fail('runtime build entered'))
    assert P.probe(tmp_path/'out',math=math)['status']=='passed'


def test_existing_pins_and_numpy_policy_are_not_changed(monkeypatch,tmp_path):
    before=(P.CW.WRAPPER_SHA256,P.CW.DRIVER_SHA256,P.CW.BINARY_SHA256,P.GENERIC.ABI)
    policy=np.geterr().copy();math,_=eligible(monkeypatch,tmp_path)
    P.probe(tmp_path/'out',math=math)
    assert before==(P.CW.WRAPPER_SHA256,P.CW.DRIVER_SHA256,P.CW.BINARY_SHA256,P.GENERIC.ABI)
    assert np.geterr()==policy


@pytest.mark.parametrize('kind',['nan','inf','dtype','shape'])
def test_invalid_batch_return_kept_with_final_json(monkeypatch,tmp_path,kind):
    def mutate(out):
        if kind=='dtype':return out.astype(np.float32)
        if kind=='shape':return out[:-1]
        out[0]=np.nan if kind=='nan'else np.inf
        return out
    math,_=eligible(monkeypatch,tmp_path,batch_mutator=mutate)
    result=P.probe(tmp_path/'out',math=math)
    assert result['status']=='failed' and not result['parity_passed']
    assert 'maximum_absolute_error'not in result
    assert (tmp_path/'out/batch-return.npz').is_file()
    assert json.loads((tmp_path/'out/RESULT.json').read_text())['status']=='failed'
    assert result['counts']['batch_render_returned']==1


def test_oversized_scalar_gets_safe_descriptor(monkeypatch,tmp_path):
    math,_=eligible(monkeypatch,tmp_path)
    math.G2pwd.getFCJVoigt3=lambda *a:(np.zeros(P.MAX_RETURN_BYTES//4+1,np.float32),1.)
    monkeypatch.setattr(P.CW,'_hash_function',lambda fn:P.CW.DRIVER_SHA256 if fn is math.getPowderProfile else P.CW.WRAPPER_SHA256)
    result=P.probe(tmp_path/'out',math=math)
    descriptor=json.loads((tmp_path/'out/scalar-return-1.json').read_text())
    assert result['status']=='failed' and not descriptor['retained']
    assert descriptor['bytes']>P.MAX_RETURN_BYTES
    assert not (tmp_path/'out/scalar-return-1.npz').exists()
    assert result['counts']['batch_render_entered']==0


def test_unexpected_metadata_error_is_failed(monkeypatch,tmp_path):
    math,_=eligible(monkeypatch,tmp_path)
    def bad():raise RuntimeError('synthetic internal programming error')
    monkeypatch.setattr(P,'_generic_metadata',bad)
    result=P.probe(tmp_path/'out',math=math)
    assert result['status']=='failed' and result['error_type']=='RuntimeError'
    assert result['counts']['scalar_wrapper_entered']==0


def test_package_namespace_preferred(monkeypatch):
    marker=object();calls=[]
    def load(name):calls.append(name);return marker
    monkeypatch.setattr(P.importlib,'import_module',load)
    assert P._load_math()is marker
    assert calls==['GSASII.GSASIIstrMath']


def test_legacy_namespace_only_if_package_missing(monkeypatch):
    marker=object();calls=[]
    def load(name):
        calls.append(name)
        if name.startswith('GSASII.'):raise ModuleNotFoundError('missing package',name='GSASII')
        return marker
    monkeypatch.setattr(P.importlib,'import_module',load)
    assert P._load_math()is marker
    assert calls==['GSASII.GSASIIstrMath','GSASIIstrMath']


def test_transitive_missing_dependency_is_failed_without_fallback(monkeypatch,tmp_path):
    calls=[]
    def load(name):
        calls.append(name);raise ModuleNotFoundError('dependency is broken',name='synthetic_dependency')
    monkeypatch.setattr(P.importlib,'import_module',load)
    result=P.probe(tmp_path/'out')
    assert result['status']=='failed' and calls==['GSASII.GSASIIstrMath']


def test_nonfinite_generic_receipt_cannot_poison_result_json(monkeypatch,tmp_path):
    source=tmp_path/'source';binary=tmp_path/'binary';receipt=tmp_path/'receipt'
    source.write_bytes(b'synthetic');binary.write_bytes(b'synthetic')
    receipt.write_text('{"schema": NaN}')
    monkeypatch.setattr(P.GENERIC,'_files',lambda:(source,binary,receipt))
    metadata=P._generic_metadata()
    assert metadata['receipt']is None and metadata['receipt_unreadable']
    json.dumps(metadata,allow_nan=False)


def test_C_double_product_exposes_legacy_numpy_promotion(monkeypatch,tmp_path):
    math,_=eligible(monkeypatch,tmp_path,native_double_product=True)
    result=P.probe(tmp_path/'out',math=math)
    # Native C always multiplies converted float32 values by the double height.
    # This test runs on either NumPy family without changing its promotion rule.
    legacy=(np.float64(2.3)*np.asarray([.1],np.float32)).dtype==np.dtype('float32')
    assert result['status']==('parity_failed'if legacy else'passed')
    assert result['parity_passed']is(not legacy)
