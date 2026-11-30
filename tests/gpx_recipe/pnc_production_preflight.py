"""Installed-source, ABI and resource checks; no state/profile/SF calls."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys

STACK='351a749258b3cb9921107b2ffc4c67ce33be73816876447050311bbf5bcb6b39'


def verify_sources(manifest,test_root,package_root):
    for name,expected in manifest['files'].items():
        if '..' in Path(name).parts:raise ValueError('Source path escapes root')
        if name.startswith('nova/src/gpx_recipe/'):
            root=Path(package_root);p=root/name.removeprefix('nova/src/gpx_recipe/')
        elif name.startswith('tests/gpx_recipe/'):
            root=Path(test_root);p=root/name.removeprefix('tests/gpx_recipe/')
        else:raise ValueError('Unknown source root')
        if p.is_symlink() or not p.resolve().is_relative_to(root.resolve()):
            raise ValueError('Ordinary confined source required')
        raw=p.read_bytes()
        if len(raw)!=expected['bytes'] or hashlib.sha256(raw).hexdigest()!=expected['sha256']:
            raise ValueError('Installed source differs: '+name)
    return len(manifest['files'])


def main(manifest_path,test_root,output):
    import gpx_recipe
    from gpx_recipe.symmetry.runtime import native_stack
    from gpx_recipe.symmetry.compiler import package_signature,require_adapters
    from gpx_recipe.structural_live.optimization import native_pnc_forward as pnc
    from gpx_recipe.live import native_cw_peak_batch as cw
    from GSASII import GSASIIstrMath as math
    manifest=json.loads(Path(manifest_path).read_text())
    root=Path(gpx_recipe.__file__).resolve().parent
    if str(root) not in {'/opt/radar-symmetry/gpx_recipe','/opt/radar-pd/nova/src/gpx_recipe','/src/src/gpx_recipe'}:
        raise ValueError('Explicit installed package root required')
    checked=verify_sources(manifest,test_root,root)
    if package_signature()!=manifest['scientific_signature']:raise ValueError('Scientific signature differs')
    require_adapters();runtime=native_stack()
    if runtime['native_stack_sha256']!=STACK:raise ValueError('Qualified native stack differs')
    functions={name:hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() for name,fn in
        dict(StructureFactor2=math.StructureFactor2,getPowderProfile=math.getPowderProfile,
             getFCJVoigt3=math.G2pwd.getFCJVoigt3).items()}
    if functions!=manifest['native_functions']:raise ValueError('Native function source differs')
    batch=cw.NativeCWPeakBatch(math)
    if batch.calls or batch.rows or batch.points or pnc.MINIMUM_AUTOMATIC_CELL_REPEATS!=32:
        raise ValueError('Unexpected preflight calls or automatic policy')
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('No GPU visibility allowed')
    if int(Path('/sys/fs/cgroup/memory.max').read_text())!=8*1024**3:
        raise ValueError('Hard8GiB container required')
    q,p=Path('/sys/fs/cgroup/cpu.max').read_text().split()
    if q=='max' or int(q)!=int(p):raise ValueError('OneCPU container required')
    result=dict(schema='radar-installed-PNC-preflight/v1',passed=True,source_root=str(root),
        checked_files=checked,scientific_signature=manifest['scientific_signature'],
        runtime=runtime,functions=functions,automatic_minimum=32,python=sys.version,
        profile_calls=0,SF_calls=0,peak_calls=0,helper_ABI_metadata_calls=1)
    Path(output).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    return result


if __name__=='__main__':
    if len(sys.argv)!=4:raise SystemExit('Use MANIFEST TEST_ROOT OUTPUT')
    main(*sys.argv[1:])
