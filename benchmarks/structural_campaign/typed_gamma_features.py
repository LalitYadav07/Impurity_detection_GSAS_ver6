"""Add owned, independently typed Gamma actions without inventing fine modes.

The caller authenticates the enumeration and prior naming audit owners. This
module checks their exact bytes, parent/action links and finite Seitz algebra.
It never names a group, evaluates a pattern, or treats a subgroup as observed.
"""
from dataclasses import dataclass
from . import parent_candidate_contract as C
from . import coarse_action_features as F
from . import coarse_candidate_action_contract as A
from . import coarse_action_type as T

SCHEMA = 'radar-coarse-action-numeric-features/v3-typed-gamma-provenance'
PROVENANCE_SCHEMA = 'radar-typed-gamma-coarse-provenance/v1'


def _require(value, message):
    if not value:
        raise ValueError(message)


@dataclass(frozen=True)
class TypedGammaCatalogue(F.FeatureCatalogue):
    @property
    def schema(self):
        return SCHEMA

    def check(self):
        super().check()
        provenance = check_gamma_provenance(self)
        _require(all(a.aliases or a.key[1] in provenance for a in self.actions),
            'Coarse-only action has no typed provenance')


def check_gamma_provenance(self):
    """Validate unchanged Gamma provenance for a possibly extended carrier."""
    source = self.metadata.get('typed_gamma_provenance')
    _require(source is not None and set(source) == {'schema', 'parent_frame', 'enumeration',
        'enumeration_identity', 'type_audit', 'rows', 'owner_authentication', 'sg_classification'}, 'Typed Gamma provenance required')
    _require(source['schema'] == PROVENANCE_SCHEMA
        and source['parent_frame'] == self.metadata['parent_frame_reference']
        and source['sg_classification'] == 'independent_operator_type'
        and source['owner_authentication'] == 'caller_required', 'Typed Gamma parent/provenance differs')
    for name in ('parent_frame', 'enumeration', 'type_audit'):
        C._ref(source[name])
    C._sha(source['enumeration_identity'])
    rows = source['rows']
    _require(1 <= len(rows) <= F.MAX_ACTIONS, 'Bounded typed action provenance required')
    provenance = {}
    for row in rows:
        _require(set(row) == {'action_identity', 'group', 'naming_identity'}, 'Typed action provenance fields differ')
        identity = C._sha(row['action_identity']); C._sha(row['naming_identity'])
        _require(identity not in provenance, 'Duplicate typed action provenance')
        provenance[identity] = C.group_key(row['group'])
    actions = {a.key[1]: a for a in self.actions}
    _require(set(provenance) <= set(actions), 'Typed action lost from numeric catalogue')
    for identity, group in provenance.items():
        _require(actions[identity].group == group, 'Typed group disagrees with numeric action')
    return set(provenance)


def _naming(naming, definition, identity, frame_bytes, frame_ref):
    fields = {'schema', 'action_identity', 'status', 'group_type', 'reason', 'naming_results',
        'naming_tolerances', 'spglib_version', 'primitive_translation_index', 'operations_sha256',
        'normalized_operations_sha256', 'naming_metric', 'parent_frame', 'parent_frame_orientation',
        'source_child_frame_orientation', 'source_to_right_handed_fractional_transform',
        'invariant_metric_used_for_naming_only', 'physical_cell_replaced', 'classification_scope',
        'source_SG_labels_used', 'atomic_positions_used', 'maximal_observed_symmetry_established',
        'experimental_structure_established', 'training_target_admitted', 'model_calls',
        'diffraction_calls', 'spglib_type_calls'}
    _require(set(naming) == fields and naming['schema'] == T.SCHEMA, 'Independent type record required')
    _require(naming['action_identity'] == identity and naming['parent_frame'] == frame_ref,
        'Type audit action/parent differs')
    _require(naming['status'] == 'identified' and naming['reason'] is None
        and naming['naming_tolerances'] == list(T.TOLERANCES)
        and naming['spglib_version'] == T.EXPECTED_SPGLIB and naming['spglib_type_calls'] == 2,
        'Complete prior two-tolerance naming audit required')
    group = naming['group_type']
    _require(isinstance(group, dict) and set(group) == {'number', 'international_short', 'hall_number', 'hall_symbol', 'choice'}
        and type(group['number']) is int and 1 <= group['number'] <= 230
        and type(group['hall_number']) is int and 1 <= group['hall_number'] <= 530,
        'Typed space group required')
    _require(naming['naming_results'] == [group, group], 'Prior naming results disagree')
    operations, metric, index = T.checked_action(definition, identity)
    parent_sign, _ = T._parent_orientation(frame_bytes, frame_ref, definition)
    child_sign = parent_sign * (1 if C.det(C.mat(definition['child_basis_rows'])) > 0 else -1)
    transform = C.E if child_sign > 0 else C.mat([[-1, 0, 0], [0, 1, 0], [0, 0, 1]])
    normalized = operations
    if child_sign < 0:
        normalized, _ = C.operations(C.wire([(C.mm(C.mm(transform, r), transform),
            C.mod(C.mv(transform, t))) for r, t in operations]))
        metric = C.mm(C.mm(C.transpose(transform), metric), transform)
    _require(naming['primitive_translation_index'] == [index.numerator, index.denominator]
        and naming['operations_sha256'] == C.digest(C.wire(operations))
        and naming['normalized_operations_sha256'] == C.digest(C.wire(normalized))
        and C.mat(naming['naming_metric']) == metric
        and naming['parent_frame_orientation'] == parent_sign
        and naming['source_child_frame_orientation'] == child_sign
        and C.mat(naming['source_to_right_handed_fractional_transform']) == transform,
        'Prior type audit operator/index/metric proof differs')
    _require(naming['invariant_metric_used_for_naming_only'] is True
        and naming['classification_scope'] == 'international type of the supplied exact action'
        and all(naming[k] is False for k in ('physical_cell_replaced', 'source_SG_labels_used',
            'atomic_positions_used', 'maximal_observed_symmetry_established',
            'experimental_structure_established', 'training_target_admitted'))
        and naming['model_calls'] == naming['diffraction_calls'] == 0, 'Prior type audit scope differs')
    return C.group_key((group['number'], index.numerator, index.denominator))


def admit_typed_gamma(*, parent_frame_bytes, parent_frame_reference,
                      gamma_bytes, gamma_reference, type_audit_bytes, type_audit_reference):
    """Check owned metadata without creating numeric candidate features."""
    frame, frame_ref = A._read(parent_frame_bytes, parent_frame_reference, A.MAX_FRAME_BYTES)
    inventory, gamma_ref = A._read(gamma_bytes, gamma_reference, A.MAX_CATALOGUE_BYTES)
    inventory = dict(inventory); identity = inventory.pop('identity', None)
    _require(identity == C.digest(inventory) and inventory.get('schema') == 'radar-parent-gamma-subgroup-candidates/v1'
        and inventory.get('parent_frame') == frame_ref and inventory.get('parent_frame_content_sha256') == C.digest(frame),
        'Exact parent-bound Gamma enumeration required')
    candidates = inventory.get('candidates')
    _require(isinstance(candidates, list) and 1 <= len(candidates) <= F.MAX_ACTIONS
        and inventory.get('discovered_groups') == len(candidates) and inventory.get('complete') is True
        and inventory.get('source_labels_used') is False and inventory.get('training_admitted') is False,
        'Complete bounded Gamma enumeration required')
    audit, audit_ref = A._read(type_audit_bytes, type_audit_reference, A.MAX_CATALOGUE_BYTES)
    _require(audit.get('complete') is True and audit.get('training_admitted') is False
        and audit.get('native_calls') == audit.get('model_calls') == audit.get('observation_rows_read') == 0,
        'Completed independent type audit required')
    parents = audit.get('parents')
    _require(isinstance(parents, list) and 1 <= len(parents) <= F.MAX_ACTIONS, 'Bounded type audit parents required')
    _require(audit.get('type_calls') == 2 * sum(len(p['rows']) for p in parents), 'Prior type audit call count differs')
    selected = [p for p in parents if p['enumeration_identity'] == identity]
    _require(len(selected) == 1, 'Exactly one matching type-audit enumeration required')
    typed = {}
    for row in selected[0]['rows']:
        _require(set(row) == {'action_identity', 'naming'} and row['action_identity'] not in typed,
            'Duplicate or malformed type-audit action')
        typed[C._sha(row['action_identity'])] = row['naming']
    _require(len(typed) == len(candidates), 'Type audit must retain every Gamma action')
    parent_ops, centers = C.operations([dict(rotation=r, translation=t)
        for r, t in zip(frame['rotations'], frame['translations'])])
    _require(len(frame['rotations']) == len(frame['translations']), 'Complete parent Seitz list required')
    rows = []; seen = set()
    for candidate in candidates:
        action_id = C._sha(candidate['action_identity']); definition = candidate['definition']
        _require(action_id not in seen and action_id in typed, 'Duplicate or untyped Gamma action')
        seen.add(action_id)
        _require(definition['parent_frame_sha256'] == frame_ref['sha256']
            and definition['parent_frame_content_sha256'] == C.digest(frame)
            and C.mat(definition['child_basis_rows']) == C.E and C.vec(definition['child_origin']) == C.Z,
            'Gamma action frame/embedding differs')
        operations, child_centers = C.operations(definition['child_operations'])
        primitive = C.mat(definition['parent_primitive_basis']); inverse = C.inv(primitive)
        _require(C.integral(inverse) and abs(C.det(inverse)) == len(centers)
            and all(all(v.denominator == 1 for v in C.mv(inverse, t)) for t in centers)
            and C.mat(definition['child_lattice_in_parent_primitive']) == inverse
            and set(operations) <= set(parent_ops) and child_centers == centers,
            'Gamma action must retain the complete parent translations')
        group = _naming(typed[action_id], definition, action_id, parent_frame_bytes, frame_ref)
        _require(group[1:] == (1, 1), 'Only full-translation Gamma actions are admitted')
        rows.append(dict(action_identity=action_id, definition=definition, group=group,
            naming_identity=C.digest(typed[action_id])))
    _require(seen == set(typed), 'Typed/Gamma action sets differ')
    return C.freeze(dict(parent_frame=frame_ref, enumeration=gamma_ref, enumeration_identity=identity,
        type_audit=audit_ref, rows=sorted(rows, key=lambda r:r['action_identity']), numeric_features_created=False))


def augment_features(base, **source):
    """Preserve a v2 catalogue and append all missing typed Gamma actions.

    Byte references must come from authenticated completed owners. The naming
    output is consumed, never rerun. Fine aliases stay fine aliases; new actions
    have an empty alias tuple and separately bound coarse-only provenance.
    """
    _require(type(base) is F.FeatureCatalogue, 'Exactly one original v2 catalogue required')
    base.check()
    _require('typed_gamma_provenance' not in base.metadata, 'Repeated typed Gamma source is not allowed')
    admitted = admit_typed_gamma(**source)
    frame_ref = admitted['parent_frame']
    _require(frame_ref == base.metadata['parent_frame_reference'] and base.context_key[0] == frame_ref['sha256'],
        'Original numeric catalogue parent differs')
    existing = {a.key[1]: a for a in base.actions}
    _require(len(set(existing) | {r['action_identity'] for r in admitted['rows']}) <= F.MAX_ACTIONS,
        'Complete4099 bound exceeded')
    _require(base.parent_features is not None, 'Numeric parent required for typed Gamma augmentation')
    additions = []
    for row in admitted['rows']:
        action_id = row['action_identity'];group = C.group_key(row['group'])
        if action_id in existing:
            _require(existing[action_id].group == group, 'Typed Gamma conflicts with original declared group')
        else:
            values, operations = F._action_values(row['definition'])
            additions.append(F.ActionFeatures((frame_ref['sha256'], action_id), group, values, operations, ()))
    metadata = C.plain(base.metadata)
    metadata['typed_gamma_provenance'] = dict(schema=PROVENANCE_SCHEMA, parent_frame=frame_ref,
        enumeration=admitted['enumeration'], enumeration_identity=admitted['enumeration_identity'],
        type_audit=admitted['type_audit'], rows=[{k:v for k,v in r.items() if k != 'definition'}
            for r in admitted['rows']], owner_authentication='caller_required',
        sg_classification='independent_operator_type')
    actions = tuple(sorted(base.actions + tuple(additions), key=lambda a:a.key))
    provisional = TypedGammaCatalogue(base.context_key, base.parent_features, actions, base.unscored, C.freeze(metadata), '')
    result = TypedGammaCatalogue(provisional.context_key, provisional.parent_features, provisional.actions,
        provisional.unscored, provisional.metadata, C.digest(F._record(provisional)))
    result.check()
    return result
