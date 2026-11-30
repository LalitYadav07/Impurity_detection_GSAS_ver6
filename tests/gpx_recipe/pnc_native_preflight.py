"""Held installed-image source/import/ABI preflight. No GPX/state/profile work."""
import hashlib
import inspect
import json
from pathlib import Path
import sys


def main(manifest_path, test_root, output):
    import gpx_recipe
    import pytest
    from gpx_recipe.symmetry.runtime import native_stack
    from gpx_recipe.symmetry.compiler import require_adapters
    from gpx_recipe.structural_live.optimization import native_pnc_forward as pnc
    from gpx_recipe.live import native_cw_peak_batch as cw
    from GSASII import GSASIIstrMath as math
    root = Path(gpx_recipe.__file__).resolve().parent
    assert root == Path('/opt/radar-symmetry/gpx_recipe')
    manifest = json.loads(Path(manifest_path).read_text())
    checked = 0
    for name, expected in manifest['files'].items():
        if name.startswith('nova/src/gpx_recipe/'):
            path = root / name.removeprefix('nova/src/gpx_recipe/')
        else:
            path = Path(test_root) / name.removeprefix('tests/gpx_recipe/')
        raw = path.read_bytes()
        assert len(raw) == expected['bytes']
        assert hashlib.sha256(raw).hexdigest() == expected['sha256'], name
        checked += 1
    require_adapters()
    runtime = native_stack()
    assert runtime['native_stack_sha256'] == '351a749258b3cb9921107b2ffc4c67ce33be73816876447050311bbf5bcb6b39'
    functions = {name: hashlib.sha256(inspect.getsource(fn).encode()).hexdigest()
                 for name, fn in dict(getPowderProfile=math.getPowderProfile,
                     StructureFactor2=math.StructureFactor2,
                     getFCJVoigt3=math.G2pwd.getFCJVoigt3).items()}
    assert functions == dict(getPowderProfile=cw.DRIVER_SHA256,
        StructureFactor2='3bb98a0432d6c55e3f5fb7675ec0ad27d977c63b2f0640829e9ece2a6cd32854',
        getFCJVoigt3=cw.WRAPPER_SHA256)
    # Constructor checks source, binary, capsule address, current promotion
    # policy and installed C-helper receipt; it runs no scientific kernel.
    batch = cw.NativeCWPeakBatch(math)
    assert batch.calls == batch.rows == batch.points == 0
    assert Path(pnc.__file__).resolve().is_relative_to(root)
    result = dict(schema='radar-public-PNC-metadata-preflight/v1', passed=True,
        checked_files=checked, runtime=runtime, pytest_version=pytest.__version__,
        native_profile_calls=0, native_SF_calls=0, native_peak_kernel_calls=0,
        GPX_loads=0, state_constructions=0, helper_ABI_metadata_calls=1,
        functions=functions,
        source_root=str(root), abi_eligible=True)
    Path(output).write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')


if __name__ == '__main__':
    if len(sys.argv) != 4:
        raise SystemExit('PREFLIGHT.py SOURCE-MANIFEST.json TEST-ROOT OUTPUT.json')
    main(*sys.argv[1:])
