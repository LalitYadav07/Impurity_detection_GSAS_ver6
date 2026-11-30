"""Build-only exact PXC powder correction; never patches a loaded module."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path

OLD_FILE = "6fea6023fa33a2585d091b04a479194c37f6efac4336ee29c7bef7af31e930af"
NEW_FILE = "2921902f1bb5c55b74fa0f07f3c0ebe0cdb35d372a932d1f7e5b0d03e63dfc31"
OLD_FUNCTIONS = {"StructureFactor2": "adac1ed638a4a062ff606676b2aeb4e43522b7ffa4b44bb388333f49c3672309",
                 "StructureFactorDerv2": "ad383d99b7e2ab6adc160e9f9d1daf6e91f1eb74a86ebc3b2cadacc33068cd6a"}
NEW_FUNCTIONS = {"StructureFactor2": "3bb98a0432d6c55e3f5fb7675ec0ad27d977c63b2f0640829e9ece2a6cd32854",
                 "StructureFactorDerv2": "0ba3d4ed301bd5d1165beb97985bb3320575e064aaf011d62c7bc524281dc140"}
CHANGES = (("if hType in ('PNC','PNT') else np.sum(fas[:,:],axis=0)**2+np.sum(fbs[:,:],axis=0)**2",
            "if hType in ('PNC','PNT','PXC') else np.sum(fas[:,:],axis=0)**2+np.sum(fbs[:,:],axis=0)**2"),
           ("nuclear_offdiag_factor = 2.0 if hType in ('PNC','PNT') else 1.0",
            "nuclear_offdiag_factor = 2.0 if hType in ('PNC','PNT','PXC') else 1.0"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def functions(data):
    text = data.decode(); tree = ast.parse(text); lines = text.splitlines(keepends=True)
    return {name: sha("".join(lines[n.lineno-1:n.end_lineno]).encode()) for name in OLD_FUNCTIONS
            for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name}


def corrected(data):
    if sha(data) != OLD_FILE or functions(data) != OLD_FUNCTIONS:
        raise ValueError("Only exact reviewed native v3 source can be corrected")
    text = data.decode()
    for old, new in CHANGES:
        if text.count(old) != 1:
            raise ValueError("Exact PXC correction site changed")
        text = text.replace(old, new)
    result = text.encode()
    if sha(result) != NEW_FILE or functions(result) != NEW_FUNCTIONS:
        raise ValueError("PXC correction does not produce the reviewed exact v4 bytes")
    return result


def install(path, receipt):
    path = Path(path); receipt = Path(receipt)
    if path.is_symlink() or not path.is_file() or receipt.exists():
        raise ValueError("Regular native source and fresh receipt required")
    data = path.read_bytes(); result = corrected(data); mode = path.stat().st_mode & 0o777
    temporary = path.with_name(path.name + ".pxc-partial")
    with temporary.open("xb") as stream:
        stream.write(result); stream.flush(); os.fsync(stream.fileno())
    temporary.chmod(mode); os.replace(temporary, path)
    if path.read_bytes() != result:
        raise ValueError("Installed candidate source differs")
    record = dict(schema="public-PXC-native-patch/v1", old_file=OLD_FILE, new_file=NEW_FILE,
                  old_functions=OLD_FUNCTIONS, new_functions=NEW_FUNCTIONS,
                  changed_conditions=2, implementation="build-only; no loaded function mutation",
                  source_path=str(path), source_mode=mode, patch_sha256=sha(Path(__file__).read_bytes()))
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(record, sort_keys=True, indent=2) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipt", required=True)
    args = parser.parse_args()
    spec = importlib.util.find_spec("GSASII.GSASIIstrMath")
    if not spec or not spec.origin:
        raise ValueError("Installed native source unavailable")
    install(spec.origin, args.receipt)


if __name__ == "__main__":
    main()
