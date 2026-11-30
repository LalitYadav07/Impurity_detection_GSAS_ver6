import pytest

from gpx_recipe.symmetry.kernel_patch import corrected_source,function_source,replace_once,corrected_nuclear_derivative


@pytest.mark.parametrize('source',['','def MagStructureFactor2():\n    pass\n',
    'print("an unreviewed upstream update")\n'])
def test_unknown_source_fails_closed_without_executing_it(source):
    with pytest.raises(ValueError,match='Unreviewed GSAS-II source'):
        corrected_source(source)


def test_source_replacement_requires_exactly_one_expression():
    assert replace_once('before target after','target','reviewed')=='before reviewed after'
    for source in ['no match','target target']:
        with pytest.raises(ValueError,match='source review required'):
            replace_once(source,'target','reviewed')


@pytest.mark.parametrize('source', ['', 'def StructureFactorDerv2():\n    pass\n',
                                   'raise RuntimeError("unreviewed code must not run")\n'])
def test_nuclear_derivative_requires_the_independently_reviewed_source(source):
    with pytest.raises(ValueError, match='pinned nuclear powder derivative changed'):
        corrected_nuclear_derivative(source)


def test_function_capture_preserves_exact_whitespace_and_ignores_neighbor_code():
    source='''# module header
def first():
    """Preserve this docstring."""
    return 1

def second():
    return 2
'''
    assert function_source(source,'first')=='def first():\n    """Preserve this docstring."""\n    return 1\n'
    with pytest.raises(ValueError,match='unique pinned'):
        function_source(source,'absent')
    with pytest.raises(ValueError,match='unique pinned'):
        function_source(source+'\ndef first():\n    return 3\n','first')


@pytest.mark.parametrize('kind',['PNC','PNT','PXC','SXC'])
def test_nuclear_powder_branch_preserves_single_crystal(kind,monkeypatch):
    import numpy as np
    from gpx_recipe.symmetry import kernel_patch as k
    source="""def StructureFactor2(refl,fas,fbs,hType,np):
    refl.T[9] = np.sum(fas[:,:],axis=0)**2+np.sum(fbs[:,:],axis=0)**2
"""
    monkeypatch.setattr(k,'NUCLEAR_FUNCTION_SHA256',k.sha256(source))
    namespace={};exec(k.corrected_nuclear_function(source),namespace)
    fas=np.array([[2.,3.],[5.,7.]]);fbs=np.array([[11.,13.],[17.,19.]])
    out=np.zeros((2,10));namespace['StructureFactor2'](out,fas,fbs,kind,np)
    expected=np.sum(fas**2+fbs**2,axis=0)if kind in('PNC','PNT','PXC')else fas.sum(0)**2+fbs.sum(0)**2
    np.testing.assert_array_equal(out[:,9],expected)


@pytest.mark.parametrize('kind,factor',[('PNC',2.),('PNT',2.),('PXC',2.),('SXC',1.)])
def test_nuclear_uij_branch_factor_is_scoped(kind,factor,monkeypatch):
    import numpy as np
    from gpx_recipe.symmetry import kernel_patch as k
    source="""def StructureFactorDerv2(hType,dFdua):
    Tdata=[0];pfx='0::';dFdvDict={}
    for i in range(len(Tdata)):         #loop over atoms
        dFdvDict[pfx+'AU12:'+str(i)] = dFdua.T[3][i]
        dFdvDict[pfx+'AU13:'+str(i)] = dFdua.T[4][i]
        dFdvDict[pfx+'AU23:'+str(i)] = dFdua.T[5][i]
    return dFdvDict
"""
    monkeypatch.setattr(k,'NUCLEAR_DERIVATIVE_SHA256',k.sha256(source))
    namespace={};exec(k.corrected_nuclear_derivative(source),namespace)
    assert namespace['StructureFactorDerv2'](kind,np.arange(1.,7.)[None])=={
        '0::AU12:0':4*factor,'0::AU13:0':5*factor,'0::AU23:0':6*factor}


def test_build_only_migration_is_exact_and_not_reapplied(monkeypatch):
    from gpx_recipe.symmetry import kernel_patch as k
    old="""def StructureFactor2():
    return "if hType in ('PNC','PNT') else np.sum(fas[:,:],axis=0)**2+np.sum(fbs[:,:],axis=0)**2"

def StructureFactorDerv2():
    nuclear_offdiag_factor = 2.0 if hType in ('PNC','PNT') else 1.0
"""
    new=old.replace("('PNC','PNT')","('PNC','PNT','PXC')")
    names=['StructureFactor2','StructureFactorDerv2']
    monkeypatch.setattr(k,'PREVIOUS_PRODUCTION_SHA256',k.sha256(old))
    monkeypatch.setattr(k,'CORRECTED_PRODUCTION_SHA256',k.sha256(new))
    monkeypatch.setattr(k,'PREVIOUS_NUCLEAR_FUNCTIONS',{n:k.sha256(k.function_source(old,n))for n in names})
    monkeypatch.setattr(k,'CORRECTED_NUCLEAR_FUNCTIONS',{n:k.sha256(k.function_source(new,n))for n in names})
    actual,record=k.corrected_source(old)
    assert actual==new and record['version']=='radar-gsas-powder-geometry/4'
    with pytest.raises(ValueError,match='Unreviewed'):k.corrected_source(new)


def test_old_production_runtime_is_not_a_new_identity(tmp_path,monkeypatch):
    from types import SimpleNamespace
    from gpx_recipe.live import validated_backend as backend
    from gpx_recipe.symmetry import kernel_patch as k
    p=tmp_path/'old.py';p.write_bytes(b'synthetic previous native source')
    monkeypatch.setattr(backend,'PREVIOUS_PRODUCTION_SHA256',k.sha256(p.read_bytes()))
    monkeypatch.setenv('RADAR_PD_LOCAL_EXPERIMENTAL_BACKEND','1')
    with pytest.raises(RuntimeError,match='not aliases'):backend.build_functions(SimpleNamespace(__file__=str(p)))
