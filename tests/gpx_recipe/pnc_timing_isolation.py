"""Test-only isolation for a matched PNC timing proposal; no native calls."""
from __future__ import annotations

import ast
import copy
import hashlib
import importlib.util
import inspect
from pathlib import Path
import sys

RECORDS_SHA256 = '84d3b389397218b68a7f9896f52de7f56c78afad735280b36ec715f918ea43e5'
RECORDS_ALIAS = 'gpx_recipe.structural_live.optimization._timing_records_7c27'
IMPORT_MODULE = 'structural_live.optimization.native_pnc_forward'
RENDERER_SHA256 = 'db5c41a1ceae953a31ab31aa8843e6088d91461eaa73fc562751726aaf53ff58'


def file_record(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError('Ordinary source file required')
    raw = path.read_bytes()
    return dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def verify_tree(package_root, files):
    root = Path(package_root).resolve()
    actual={p.relative_to(root).as_posix() for p in root.rglob('*')
            if p.is_file() and '__pycache__' not in p.parts}
    if actual!=set(files):
        raise ValueError('Scientific dependency inventory changed')
    for relative, expected in files.items():
        name = Path(relative)
        if name.is_absolute() or '..' in name.parts:
            raise ValueError('Relative source identity required')
        path = root/name
        if not path.resolve().is_relative_to(root) or file_record(path) != expected:
            raise ValueError('Scientific dependency changed: '+str(relative))
    return len(files)


def load_records(path, expected=RECORDS_SHA256):
    """Load the exact historical adapter under a different package name.

    Relative imports resolve the current, separately byte-verified unchanged
    dependencies. The installed native_pnc_forward module is never replaced.
    """
    path = Path(path).resolve()
    if file_record(path)['sha256'] != expected:
        raise ValueError('Historical records control source differs')
    existing = sys.modules.get(RECORDS_ALIAS)
    if existing is not None:
        if Path(existing.__file__).resolve() != path:
            raise ValueError('Records alias is already owned by another source')
        return existing
    spec = importlib.util.spec_from_file_location(RECORDS_ALIAS, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[RECORDS_ALIAS] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        if sys.modules.get(RECORDS_ALIAS) is module:
            del sys.modules[RECORDS_ALIAS]
        raise
    return module


def isolated_renderer(module, factory):
    """Clone only render_native's factory import; retain its whole body.

    The caller owns a private globals dict and factory. No module attribute,
    native callable, or installed default factory changes across cases.
    """
    if not callable(factory):
        raise TypeError('Explicit timing-only factory required')
    original = module.render_native
    text=inspect.getsource(original)
    if hashlib.sha256(text.encode()).hexdigest()!=RENDERER_SHA256:
        raise ValueError('Original renderer source changed')
    tree = ast.parse(text)
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise ValueError('Single original render_native definition required')
    function = tree.body[0]
    matches = [node for node in ast.walk(function) if isinstance(node, ast.ImportFrom)
        and node.level == 2 and node.module == IMPORT_MODULE]
    if len(matches) != 1 or [(a.name, a.asname) for a in matches[0].names] != [('for_source', 'pnc_for_source')]:
        raise ValueError('Original explicit PNC factory import changed')
    old = matches[0]
    replacement = ast.copy_location(ast.Assign(
        targets=[ast.Name(id='pnc_for_source', ctx=ast.Store())],
        value=ast.Name(id='_timing_pnc_factory', ctx=ast.Load())), old)
    count = 0
    class Replace(ast.NodeTransformer):
        def visit_ImportFrom(self, node):
            nonlocal count
            if node is old:
                count += 1
                return replacement
            return node
    before = ast.dump(tree, include_attributes=False)
    transformed = Replace().visit(tree)
    if count != 1:
        raise ValueError('Only one factory import may change')
    # Reversing the one substitution must recover the complete original AST.
    restored = copy.deepcopy(transformed)
    class Restore(ast.NodeTransformer):
        def visit_Assign(self, node):
            if ast.dump(node, include_attributes=False) == ast.dump(replacement, include_attributes=False):
                return copy.deepcopy(old)
            return self.generic_visit(node)
    if ast.dump(Restore().visit(restored), include_attributes=False) != before:
        raise ValueError('Renderer changes escaped the factory binding')
    namespace = module.__dict__.copy()
    namespace['_timing_pnc_factory'] = factory
    exec(compile(ast.fix_missing_locations(transformed), original.__code__.co_filename,
                 'exec'), namespace)
    result = namespace['render_native']
    if inspect.signature(result) != inspect.signature(original):
        raise ValueError('Renderer call contract changed')
    return result


def native_factory(source, points):
    return None
