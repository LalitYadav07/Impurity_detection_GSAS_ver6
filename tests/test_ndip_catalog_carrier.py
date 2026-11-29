"""The registry recovery changes catalog transport, not data or runtime."""
import ast
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
CARRIER='ghcr.io/lalityadav07/impurity_detection_gsas_ver6@sha256:0d446f1f7b62040c69146973ada34f0bd30be84d3e82dbd288b758dcf99d8e40'
ORIGIN='savannah.ornl.gov/radar-pd/radar-pd@sha256:eeb2c0c6f2892f22b655ed39cf70ef9ddd508dab012deb2c771d7e8091ba121a'
RUNTIME='ghcr.io/lalityadav07/impurity_detection_gsas_ver6:ndip-ac3bf6ff93d163c7a58d07322fcb1d5e44961215@sha256:6c19f717e9a644252553a008babc2b86e7258bd9a45992d4d28504f2bfada8d4'

def contract():
    path=ROOT/'tests/check_packaged_catalog.py';tree=ast.parse(path.read_text())
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='require_pinned_catalog'
           or isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='EXPECTED_CATALOG'for t in n.targets)]
    assert len(nodes)==2
    namespace={};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),namespace)
    return namespace,tree

def test_only_data_carrier_changes_and_runtime_stays_pinned():
    text=(ROOT/'Dockerfile.ndip').read_text()
    assert [line for line in text.splitlines()if line.startswith('FROM ')]==['FROM '+CARRIER+' AS builtin_catalog','FROM '+RUNTIME]
    assert 'COPY --from=builtin_catalog --chown=radar:radar /opt/radar-pd/catalog/ /opt/radar-pd/catalog/'in text
    assert 'gov.ornl.radar-pd.catalog.source="'+ORIGIN+'"'in text
    assert 'gov.ornl.radar-pd.catalog.carrier="'+CARRIER+'"'in text

def test_exact_verified_manifest_is_required_by_packaged_gate():
    namespace,tree=contract();receipt=namespace['EXPECTED_CATALOG'].copy()
    assert receipt['manifest_sha256']=='cb8656fd0b16ac3209d82567d172d386b663e30e33aaaaa448597b6728af1196'
    assert receipt['files']==15 and receipt['content_hashes_verified']is True
    namespace['require_pinned_catalog'](receipt)
    main=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='main')
    assert any(isinstance(n,ast.Call)and isinstance(n.func,ast.Name)and n.func.id=='require_pinned_catalog'for n in ast.walk(main))

@pytest.mark.parametrize('key,value',[('manifest_sha256','0'*64),('files',14),('files',15.),('content_hashes_verified',False),('content_hashes_verified',1),('version','different'),('schema','different')])
def test_changed_or_unverified_catalog_is_rejected(key,value):
    namespace,_=contract();receipt=namespace['EXPECTED_CATALOG'].copy();receipt[key]=value
    with pytest.raises(ValueError,match='immutable bundle'):namespace['require_pinned_catalog'](receipt)
