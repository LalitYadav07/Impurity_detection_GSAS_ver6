"""Exact coarse chart actions, with every fine-chart record retained.

This pure compiler accepts hash-bound JSON bytes and rechecks the complete
Seitz/translation certificate against the supplied parent frame. The caller
must obtain the file references from an authenticated owner; hashes alone do
not establish that external authority. There is no filesystem, model, native
diffraction, feature vector or training path here.

An action alias means identical parent, child lattice, embedding and Seitz
action. It does NOT mean equal displacement spaces, mode amplitudes, energies,
or maximal symmetry of any observed structure. SG labels remain declarations.
"""
from dataclasses import dataclass
import hashlib
import json
from . import parent_candidate_contract as C

SCHEMA = 'radar-exact-coarse-candidate-actions/v1'
MAX_RECORDS = C.MAX_SOURCES + 3
MAX_CATALOGUE_BYTES = 32 * 1024 ** 2
MAX_FRAME_BYTES = 2 * 1024 ** 2


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


def _read(blob, reference, limit):
    ref = C._ref(reference)
    if type(blob) is not bytes or not 1 <= len(blob) <= limit:
        raise ValueError('Bounded explicit JSON bytes required')
    if len(blob) != ref['bytes'] or hashlib.sha256(blob).hexdigest() != ref['sha256']:
        raise ValueError('Source bytes differ from reference')
    def invalid(value):
        raise ValueError('Nonfinite JSON value: ' + value)
    try:
        value = json.loads(blob, object_pairs_hook=_pairs, parse_constant=invalid)
    except (UnicodeError, RecursionError) as error:
        raise ValueError('Invalid bounded JSON') from error
    if not isinstance(value, dict):
        raise ValueError('JSON object required')
    return value, ref


def _metadata(row, parent_ref):
    if set(row) != {'identity', 'metadata', 'index_certificate', 'coarse_group', 'static_descriptor_identity'}:
        raise ValueError('Exact fine-chart record fields required')
    metadata = row['metadata']
    keys = {'parent_frame', 'model', 'model_semantic_sha256', 'chart', 'SG_authority',
            'mode_identity', 'fine_chart_truth', 'numeric_features_admitted'}
    if not isinstance(metadata, dict) or set(metadata) != keys:
        raise ValueError('Source candidate metadata contract differs')
    if (C.digest(metadata) != C._sha(row['identity']) or metadata['parent_frame'] != parent_ref
            or metadata['fine_chart_truth'] != 'unknown' or metadata['numeric_features_admitted'] is not False
            or metadata['SG_authority'] != 'declared_source_subgroup'):
        raise ValueError('Fine-chart identity/frame/authority differs')
    C._ref(metadata['model']); C._sha(metadata['model_semantic_sha256'])
    if row['static_descriptor_identity'] is not None:
        C._sha(row['static_descriptor_identity'])
    chart = metadata['chart']
    if set(chart) != {'parent_primitive_basis', 'parent_record_sha256', 'source_child_sha256',
                      'source_parent_sha256', 'subgroup', 'subgroup_record_sha256'}:
        raise ValueError('Static chart field whitelist differs')
    for key in ('parent_record_sha256', 'source_child_sha256', 'source_parent_sha256', 'subgroup_record_sha256'):
        C._sha(chart[key])
    allowed = {'schema', 'number', 'symbol', 'source_sha256', 'parent_sha256', 'basis_rows',
               'origin', 'operations', 'group_index', 'primitive_translation_index'}
    if not isinstance(chart['subgroup'], dict) or not set(chart['subgroup']) <= allowed:
        raise ValueError('Unknown/dynamic subgroup field')
    mode = metadata['mode_identity']
    if (not isinstance(mode, dict) or set(mode) != {'keys', 'status', 'units'}
            or not isinstance(mode['keys'], list) or len(mode['keys']) > 4096):
        raise ValueError('Explicit parent-local fine-mode metadata required')
    local = []
    for key in mode['keys']:
        if (not isinstance(key, list) or len(key) != 2 or key[0] != parent_ref['sha256']
                or not isinstance(key[1], str) or not 1 <= len(key[1]) <= 1024):
            raise ValueError('Fine-mode namespace differs')
        local.append(key[1])
    if len(set(local)) != len(local):
        raise ValueError('Repeated fine-mode identity')
    if mode['status'] != ('namespaced' if local else 'not_admitted'):
        raise ValueError('Empty fine-mode keys mean not admitted, never zero modes')
    return metadata, chart


def _prime_operations(values, operation_cache, canonical_cache):
    """Prove each canonical Seitz set once, retaining original certificate IDs."""
    try:
        if (not isinstance(values, (list, tuple)) or not 1 <= len(values) <= C.MAX_OPS
                or any(not isinstance(v, dict) or set(v) != {'rotation', 'translation'} for v in values)):
            return
        canonical = C.wire(sorted((C.mat(v['rotation']), C.mod(C.vec(v['translation']))) for v in values))
        key = C.digest(canonical)
        if key not in canonical_cache:
            canonical_cache[key] = C.operations(canonical)
        operation_cache[C.digest(values)] = canonical_cache[key]
    except (ValueError, TypeError, KeyError, ZeroDivisionError):
        # The authoritative certificate function produces the unresolved
        # reason for malformed/nonclosed input. Do not invent a partial group.
        pass


def _certificate(row, chart, frame, parent_id, operation_cache, canonical_cache):
    supplied = row['index_certificate']
    if not isinstance(supplied, dict):
        raise ValueError('Explicit primitive certificate required')
    content = dict(supplied)
    identity = content.pop('identity', None)
    if C.digest(content) != identity:
        raise ValueError('Primitive certificate digest differs')
    parent_ops = [dict(rotation=r, translation=t) for r, t in zip(frame['rotations'], frame['translations'])]
    _prime_operations(parent_ops, operation_cache, canonical_cache)
    _prime_operations(chart['subgroup'].get('operations'), operation_cache, canonical_cache)
    checked = C.certify_primitive_index(chart, frame, parent_frame_sha256=parent_id, _operation_cache=operation_cache)
    if C.plain(checked) != supplied:
        raise ValueError('Primitive/containment certificate does not replay exactly')
    return checked


def _definition(chart, frame, parent_ref, certificate, operation_cache):
    sub = chart['subgroup']
    ops, centres = C.operations(sub['operations'], operation_cache)
    basis = C.mat(sub['basis_rows'])
    parent_basis = C.mat(chart['parent_primitive_basis'])
    lattice = C.mm(C.inv(parent_basis), C.transpose(basis))
    if (C.plain(lattice) != C.plain(certificate['child_lattice_in_parent_primitive'])
            or len(centres) != certificate['child_centering_count']):
        raise ValueError('Child lattice/centering disagrees with certificate')
    return dict(parent_frame_sha256=parent_ref['sha256'], parent_frame_content_sha256=C.digest(frame),
        parent_primitive_basis=C.plain(parent_basis), child_basis_rows=C.plain(basis),
        # Even a parent integer translation can select another non-Gamma
        # domain. No origin transport/gauge equivalence is assumed here.
        child_origin=C.plain(C.vec(sub['origin'])), child_operations=C.wire(ops),
        child_centerings=C.plain(sorted(centres)), child_lattice_in_parent_primitive=C.plain(lattice))


@dataclass(frozen=True)
class Action:
    identity: str
    definition: object
    artifact_identities: tuple
    declared_groups: tuple

    @property
    def label_conflict(self):
        return len(self.declared_groups) != 1


@dataclass(frozen=True)
class ActionInventory:
    parent_id: str
    source_references: object
    source_catalogue: object
    actions: tuple
    unresolved: tuple
    certificate_checks: int
    distinct_seitz_sets_checked: int

    def layout(self):
        """Canonical coarse metadata only; conflicting actions stay unscored.

        Every fine record is retained in source_catalogue. Alias counts do not
        become prior weights. SG/index assignments are target/display metadata,
        never an emitted numeric feature or independent SG classification.
        """
        usable = [a for a in self.actions if not a.label_conflict]
        return C.freeze(dict(action_keys=[[self.parent_id, a.identity] for a in usable],
            declared_groups=[list(a.declared_groups[0]) for a in usable],
            artifact_aliases=[list(a.artifact_identities) for a in usable],
            conflicting_actions=[a.identity for a in self.actions if a.label_conflict],
            unresolved_artifacts=[u['artifact_identity'] for u in self.unresolved],
            prior='one exact action, never source/fine-chart multiplicity',
            fine_chart_truth='unknown', sg_classification='declared_source_only',
            numeric_features_created=False, training_admitted=False))

    def record(self):
        return C.freeze(dict(schema=SCHEMA, parent_id=self.parent_id, source_references=self.source_references,
            source_catalogue=self.source_catalogue, actions=[dict(identity=a.identity, definition=a.definition,
                artifact_identities=a.artifact_identities, declared_groups=a.declared_groups,
                label_conflict=a.label_conflict) for a in self.actions], unresolved=self.unresolved,
            certificate_checks=self.certificate_checks, distinct_seitz_sets_checked=self.distinct_seitz_sets_checked,
            layout=self.layout(), physical_field_admissibility_proved=False,
            numeric_features_created=False, training_admitted=False, native_qualified=False))


def compile_actions(*, catalogue_bytes, catalogue_reference, parent_frame_bytes, parent_frame_reference):
    """Validate bytes and replay exact algebra; do not trust an Inventory object.

    References must be authenticated by the caller's owner protocol. This
    function additionally verifies bytes, metadata, full finite groups,
    centering/lattice containment, and every supplied primitive certificate.
    It preserves unresolved rows and declaration conflicts rather than
    fabricating a group label, dropping a candidate, or assigning a zero.
    """
    source, source_ref = _read(catalogue_bytes, catalogue_reference, MAX_CATALOGUE_BYTES)
    frame, parent_ref = _read(parent_frame_bytes, parent_frame_reference, MAX_FRAME_BYTES)
    if (source.get('schema') != C.SCHEMA or source.get('scope') != 'sampled_candidate_inventory'
            or source.get('training_admitted') is not False or source.get('parent_id') != parent_ref['sha256']
            or not isinstance(source.get('candidates'), list) or not 1 <= len(source['candidates']) <= MAX_RECORDS):
        raise ValueError('Bounded source catalogue/frame contract differs')
    if 'source_provenance' not in source or not isinstance(source.get('groups'), list):
        raise ValueError('Original source provenance and group index required')
    return _compile_validated_source(source,source_ref,frame,parent_ref)


def _compile_validated_source(source,source_ref,frame,parent_ref):
    """Shared algebra core; public entries validate their own source schemas."""
    grouped = {}; unresolved = []; operation_cache = {}; canonical_cache = {}; source_groups = {}
    for i, row in enumerate(source['candidates']):
        metadata, chart = _metadata(row, parent_ref)
        cert = _certificate(row, chart, frame, parent_ref['sha256'], operation_cache, canonical_cache)
        if row['coarse_group'] is not None:
            group = C.group_key(row['coarse_group'])
            source_groups.setdefault(group, []).append(i)
        if cert['status'] != 'certified':
            unresolved.append(C.freeze(dict(record_index=i, artifact_identity=row['identity'],
                declared_group=row['coarse_group'], reason=cert['reason'])))
            continue
        group = C.group_key(row['coarse_group'])
        expected = C.group_key((chart['subgroup']['number'], *cert['index']))
        if group != expected:
            raise ValueError('Declared SG/index differs from independent primitive certificate')
        declared = chart['subgroup'].get('primitive_translation_index')
        if declared is not None and (type(declared) is not int or declared != cert['index'][0]):
            raise ValueError('Declared primitive index differs from certificate')
        definition = _definition(chart, frame, parent_ref, cert, operation_cache)
        identity = C.digest(definition)
        action = grouped.setdefault(identity, dict(definition=definition, artifacts=set(), groups=set()))
        if action['definition'] != definition:
            raise ValueError('Action digest collision')
        action['artifacts'].add(row['identity']); action['groups'].add(group)
    rebuilt = [dict(key=list(k), candidate_indices=v) for k, v in sorted(source_groups.items())]
    for group in source['groups']:
        if (not isinstance(group, dict) or set(group) != {'key', 'candidate_indices'}
                or not isinstance(group['candidate_indices'], list)
                or any(type(i) is not int for i in group['candidate_indices'])):
            raise ValueError('Typed source group indices required')
        C.group_key(group['key'])
    if rebuilt != source['groups']:
        raise ValueError('Source group index does not match every retained row')
    actions = tuple(Action(key, C.freeze(value['definition']), tuple(sorted(value['artifacts'])),
                           tuple(sorted(value['groups']))) for key, value in sorted(grouped.items()))
    return ActionInventory(parent_ref['sha256'], C.freeze(dict(catalogue=source_ref, parent_frame=parent_ref)),
        C.freeze(source), actions, tuple(unresolved), len(source['candidates']), len(canonical_cache))


def compile_retained_actions(*, index_bytes,index_reference,parent_frame_bytes,parent_frame_reference,models,source_metric):
    """Authenticate retained source-model bytes without inventing sampled rows."""
    from .retained_source_catalogue import materialize
    source,source_ref,frame,parent_ref=materialize(index_bytes=index_bytes,index_reference=index_reference,
        parent_frame_bytes=parent_frame_bytes,parent_frame_reference=parent_frame_reference,
        models=models,source_metric=source_metric)
    return _compile_validated_source(source,source_ref,frame,parent_ref)
