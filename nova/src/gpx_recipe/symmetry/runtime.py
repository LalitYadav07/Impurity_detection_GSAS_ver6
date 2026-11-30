"""Location-independent identity of the validated native numerical stack."""
import hashlib
import importlib
from pathlib import Path
import sys
from .contracts import digest

# GSAS-II 5843 Linux stack with the exact PXC v4 nuclear-powder correction.
# This expected identity is derived from the measured v3 stack by replacing
# only GSASIIstrMath with its independently checked v4 bytes. Image acceptance
# still measures every native file; no runtime alias or dynamic hash is used.
# Legacy immutable workers keep their original identity and protocol.
VALIDATED_STACKS={'351a749258b3cb9921107b2ffc4c67ce33be73816876447050311bbf5bcb6b39'}


def native_stack():
    import numpy,scipy
    from ..snapshot import gsas
    G=gsas();prefix=G.__package__+'.' if G.__package__ else '';files={}
    for name in ['GSASIIscriptable','GSASIIspc','GSASIIlattice','GSASIIElem','GSASIImath','GSASIIstrMain','GSASIIstrMath','GSASIIstrIO','GSASIImapvars','pypowder','pyspg']:
        module=importlib.import_module(prefix+name);files[name]=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    magnetic=importlib.import_module('pymatgen.symmetry.maggroups')
    files['pymatgen.symmetry.maggroups']=hashlib.sha256(Path(magnetic.__file__).read_bytes()).hexdigest()
    files['BNS_database']=hashlib.sha256(Path(magnetic.MAGSYMM_DATA).read_bytes()).hexdigest()
    stack=dict(platform=sys.platform,files=files,numpy=numpy.__version__,scipy=scipy.__version__)
    return dict(native_stack_sha256=digest(stack),native_stack=stack)
