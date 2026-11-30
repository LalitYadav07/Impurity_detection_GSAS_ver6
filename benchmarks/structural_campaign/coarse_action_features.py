"""Source-bound coarse-action features; no observations, labels or model calls.

The parent representation retains the existing small-cell ionic convention.
Candidate features use complete actions rather than atomic-mode projectors.
Reference hashes and all fine identities remain metadata, never tensors.
"""
from dataclasses import dataclass
import hashlib
import math
import numpy as np
from . import parent_candidate_contract as C
from . import coarse_candidate_action_contract as A
from . import static_candidate_descriptors as D
from . import invariant_displacement_contract as I
from .source_rational import parse as _source_q

SCHEMA = 'radar-coarse-action-numeric-features/v2-128-parent-sites'
PARENT_FEATURE_SCHEMA = 'radar-coarse-parent-fields/v2-128-sites'
PROBE_SCHEMA = 'radar-source-bound-probe-context/v1'
PARENT_SCHEMA = 'radar-source-bound-parent-reference/v1'
MAX_ACTIONS = A.MAX_RECORDS
MAX_OPERATIONS = C.MAX_OPS
ACTION_WIDTH = 32
OPERATION_WIDTH = 15
MAX_PARENT_SITES = 128
PARENT_PREFIX_WIDTH = 128
SITE_COUNT_SCALE = 8
PARENT_WIDTH = PARENT_PREFIX_WIDTH + D.SITE_WIDTH * MAX_PARENT_SITES + 3
PROBES = ('PXC', 'PNT', 'PNC')


def _array(value, shape):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all() or np.max(np.abs(a), initial=0) > 1e6:
        raise D.UnsupportedDescriptor('Numeric feature exceeds the bounded finite representation')
    return np.frombuffer(a.tobytes(), dtype=np.float64).reshape(shape)


def _array_id(a):
    return dict(shape=list(a.shape), dtype=a.dtype.str, sha256=hashlib.sha256(a.tobytes()).hexdigest())


def _path(value, path):
    if not isinstance(path, list) or not 1 <= len(path) <= 8:
        raise ValueError('Explicit bounded source key path required')
    for key in path:
        if type(key) is int and 0 <= key < 1000 and isinstance(value, list):
            value = value[key]
        elif isinstance(key, str) and 1 <= len(key) <= 100 and isinstance(value, dict):
            value = value[key]
        else:
            raise ValueError('Source key path differs')
    return value


def probe_context(probe_bytes, probe_reference, source_bytes, source_reference, parent_reference):
    """Validate declared probe against its actual source value and parent link.

    The caller authenticates both references via a preparation owner. This
    function never derives a probe from a material/parent name. Source paths
    identify literal fields in that owned JSON, not a query to another service.
    """
    p, pref = A._read(probe_bytes, probe_reference, 64 * 1024)
    source, sref = A._read(source_bytes, source_reference, 4 * 1024 ** 2)
    if set(p) != {'schema', 'parent_frame', 'source_context', 'histogram_type', 'type_path',
                  'parent_path', 'scattering_convention', 'scattering_path'} or p['schema'] != PROBE_SCHEMA:
        raise ValueError('Typed source-bound probe record required')
    if p['parent_frame'] != parent_reference or p['source_context'] != sref:
        raise ValueError('Probe reference/parent binding differs')
    source_parent = _path(source, p['parent_path'])
    if source_parent not in (parent_reference, parent_reference['sha256']):
        raise ValueError('Probe source belongs to a different parent frame')
    kind = p['histogram_type']
    conventions = dict(PXC='nuclear_xray', PNT='nuclear_neutron_natural', PNC='nuclear_neutron_natural')
    if (kind not in PROBES or _path(source, p['type_path']) != kind or p['scattering_convention'] != conventions[kind]
            or _path(source, p['scattering_path']) != p['scattering_convention']):
        raise ValueError('Probe type/scattering convention differs from explicit source')
    identity = C.digest(dict(record=p, record_reference=pref, source_reference=sref))
    return kind, identity, C.freeze(dict(record=p, reference=pref, source_reference=sref))


def _source_point(value):
    """Keep literal site precision separate from bounded symmetry coefficients."""
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError('Exact three-component source position required')
    return tuple(_source_q(x) % 1 for x in value)


def _parent_vector(frame, record, parent_reference, *, source_metric=None):
    points = [_source_point(x) for x in frame['positions']]
    n = len(points)
    if not 1 <= n <= MAX_PARENT_SITES or len(set(points)) != n:
        raise D.UnsupportedDescriptor('Only up to128 distinct-site parents are currently represented')
    if (set(record) != {'schema', 'parent_frame', 'source_parent_sha256', 'fields', 'units'}
            or record['schema'] != PARENT_SCHEMA or record['parent_frame'] != parent_reference
            or record['source_parent_sha256'] != frame['source_sha256']
            or record['units'] != dict(positions='parent_fractional', lattice='angstrom',
                                        occupancy='fraction', uiso='angstrom_squared')):
        raise ValueError('Source-bound parent-reference record required')
    fields = record['fields']
    if set(fields) != {'species', 'occupancy', 'uiso'}:
        raise D.UnsupportedDescriptor('Only explicit isotropic parent fields are implemented')
    if any(type(fields[name]) is not list for name in ('species', 'occupancy', 'uiso')):
        raise ValueError('Parent species/occupancy/Uiso must be explicit JSON lists')
    species = fields['species']; occ = [I._ratio(v) for v in fields['occupancy']]
    uiso = [I._ratio(v) for v in fields['uiso']]
    if any(len(v) != n for v in (species, occ, uiso)) or any(not 0 < x <= 1 for x in occ) or any(x < 0 for x in uiso):
        raise ValueError('Complete positive occupancy and nonnegative Uiso required')
    parsed = [D.species_fields(s) for s in species]
    pops, _ = C.operations([dict(rotation=r, translation=t) for r, t in zip(frame['rotations'], frame['translations'])])
    if len(frame['rotations']) != len(frame['translations']):
        raise ValueError('Complete parent operation list required')
    labels = [C.digest([s, o, u]) for s, o, u in zip(species, occ, uiso)]
    I._permutations(points, labels, pops)
    if source_metric is None:
        lattice = I._literal_lattice(frame['lattice'], pops)
        gram = lattice @ lattice.T
        normalized_gram = [float(gram[i, j] / np.trace(gram)) for i, j in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))]
        volume = np.linalg.det(lattice)
    else:
        from .source_hex_metric import SourceHexMetric
        if type(source_metric) is not SourceHexMetric:
            raise ValueError('Verified typed source metric required')
        gram,volume,_ = source_metric.for_frame(frame,parent_reference)
        trace = sum(gram[i][i] for i in range(3))
        normalized_gram = [float(gram[i][j] / trace) for i,j in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))]
    total = sum(occ)
    composition = [float(sum(o for (s, _), o in zip(parsed, occ) if s == element) / total) for element in D.ELEMENTS]
    values = composition + normalized_gram
    values += [math.log(volume), math.log(float(total)),
               math.log1p(float(sum(o * u for o, u in zip(occ, uiso)) / total)), n / SITE_COUNT_SCALE]
    order = sorted(range(n), key=lambda i: (points[i], species[i], occ[i], uiso[i]))
    for i in order:
        element, charge = parsed[i]
        values += [(D.ELEMENTS.index(element) + 1) / len(D.ELEMENTS), charge / len(D.ELEMENTS),
                   float(occ[i]), math.log1p(float(uiso[i]))]
        values += [f(2 * math.pi * float(x)) for x in points[i] for f in (math.sin, math.cos)]
    values += [0.] * (D.SITE_WIDTH * (MAX_PARENT_SITES - n))
    return _array(values, (PARENT_WIDTH - 3,))


def _action_values(definition):
    basis = C.mat(definition['child_basis_rows'])
    lattice = C.mat(definition['child_lattice_in_parent_primitive'])
    origin = C.vec(definition['child_origin'])
    child_origin = C.mod(C.mv(C.inv(C.transpose(basis)), origin))
    ops = [(C.mat(v['rotation']), C.mod(C.vec(v['translation']))) for v in definition['child_operations']]
    centres = [C.vec(v) for v in definition['child_centerings']]
    if not 1 <= len(ops) <= MAX_OPERATIONS or not centres:
        raise ValueError('Complete bounded action/centering tokens required')
    phase = lambda v: [f(2 * math.pi * float(x)) for x in v for f in (math.sin, math.cos)]
    values = [float(x) for row in basis for x in row] + [float(x) for row in lattice for x in row]
    values += phase(child_origin)
    values += [math.fsum(phase(c)[j] for c in centres) / len(centres) for j in range(6)]
    values += [math.log1p(len(ops)), math.log1p(len(centres))]
    tokens = [[float(x) for row in r for x in row] + phase(t) for r, t in ops]
    return _array(values, (ACTION_WIDTH,)), _array(tokens, (len(ops), OPERATION_WIDTH))


@dataclass(frozen=True)
class ActionFeatures:
    key: tuple
    group: tuple
    values: np.ndarray
    operations: np.ndarray
    aliases: tuple


@dataclass(frozen=True)
class FeatureCatalogue:
    """Internal immutable packet; external data enters through compile_features."""
    context_key: tuple
    parent_features: object
    actions: tuple
    unscored: tuple
    metadata: object
    identity: str

    @property
    def schema(self):
        return SCHEMA

    def check(self):
        if len(self.context_key) != 3 or any(C._sha(v) != v for v in self.context_key):
            raise ValueError('Parent/field/probe context key required')
        arrays = [] if self.parent_features is None else [self.parent_features]
        if self.parent_features is not None and self.parent_features.shape != (PARENT_WIDTH,):
            raise ValueError('Parent representation shape differs')
        keys = []
        if len(self.actions) > MAX_ACTIONS or len(self.metadata['fine_record_ids']) > MAX_ACTIONS:
            raise ValueError('Complete4099 bound exceeded')
        for action in self.actions:
            if type(self) is FeatureCatalogue and not action.aliases:
                raise ValueError('Coarse-only actions require the validated typed carrier')
            if action.key[0] != self.context_key[0] or len(action.key) != 2:
                raise ValueError('Action belongs to different parent')
            C._sha(action.key[1]); C.group_key(action.group); keys.append(action.key)
            if action.values.shape != (ACTION_WIDTH,) or action.operations.ndim != 2 or action.operations.shape[1] != OPERATION_WIDTH or not 1 <= len(action.operations) <= MAX_OPERATIONS:
                raise ValueError('Action feature shape differs')
            arrays += [action.values, action.operations]
        if keys != sorted(set(keys)) or (self.actions and self.parent_features is None):
            raise ValueError('Canonical unique supported actions required')
        fine = set(self.metadata['fine_record_ids'])
        modes = self.metadata['fine_mode_identities']
        retained = self.metadata.get('retained_source_provenance')
        if retained is not None:
            if {r['candidate_identity'] for r in retained['records']} != fine:
                raise ValueError('Retained source identities were lost')
            if any(r['mode_identity']['keys'] or r['mode_identity']['status'] != 'not_admitted' for r in modes):
                raise ValueError('Retained coarse source does not admit fine coordinates')
        if {m['artifact_identity'] for m in modes} != fine:
            raise ValueError('Every fine record must retain its parent-local mode metadata')
        declared = {m['artifact_identity']: None if m['declared_group'] is None else C.group_key(m['declared_group']) for m in modes}
        for record in modes:
            if any(key[0] != self.context_key[0] for key in record['mode_identity']['keys']):
                raise ValueError('Fine-mode parent namespace differs')
        for action in self.actions:
            if any(declared.get(alias) != action.group for alias in action.aliases):
                raise ValueError('Scored action differs from original declared groups')
        for record in self.unscored:
            group = None if record['declared_group'] is None else C.group_key(record['declared_group'])
            if group != declared.get(record['artifact_identity']):
                raise ValueError('Unscored original declaration differs')
        represented = {v for a in self.actions for v in a.aliases} | {v['artifact_identity'] for v in self.unscored}
        if represented != fine:
            raise ValueError('Every fine record must remain scored or explicitly unscored')
        if any(a.dtype != np.float64 or a.flags.writeable or not np.isfinite(a).all() for a in arrays):
            raise ValueError('Immutable finite float64 features required')
        if sum(a.nbytes for a in arrays) > 256 * 1024 ** 2:
            raise ValueError('Static numeric feature byte cap exceeded')
        if C.digest(_record(self)) != self.identity:
            raise ValueError('Feature catalogue changed')


def _record(p):
    return dict(schema=p.schema, context_key=p.context_key, metadata=p.metadata, unscored=p.unscored,
        parent=None if p.parent_features is None else _array_id(p.parent_features),
        actions=[dict(key=a.key, group=a.group, values=_array_id(a.values), operations=_array_id(a.operations), aliases=a.aliases) for a in p.actions])


def compile_features(*, catalogue_bytes, catalogue_reference, parent_frame_bytes, parent_frame_reference,
                     parent_fields_bytes, parent_fields_reference, probe_bytes, probe_reference,
                     probe_source_bytes, probe_source_reference, source_metric=None):
    """Compile only source-static data; byte references are owner-authenticated upstream."""
    inventory = A.compile_actions(catalogue_bytes=catalogue_bytes, catalogue_reference=catalogue_reference,
        parent_frame_bytes=parent_frame_bytes, parent_frame_reference=parent_frame_reference)
    frame, _ = A._read(parent_frame_bytes, parent_frame_reference, A.MAX_FRAME_BYTES)
    return _compile_inventory_features(inventory,frame,catalogue_reference,parent_frame_reference,
        parent_fields_bytes,parent_fields_reference,probe_bytes,probe_reference,
        probe_source_bytes,probe_source_reference,source_metric)


def _compile_inventory_features(inventory,frame,catalogue_reference,parent_frame_reference,
        parent_fields_bytes,parent_fields_reference,probe_bytes,probe_reference,
        probe_source_bytes,probe_source_reference,source_metric):
    fields, field_ref = A._read(parent_fields_bytes, parent_fields_reference, A.MAX_CATALOGUE_BYTES)
    probe, probe_id, probe_meta = probe_context(probe_bytes, probe_reference, probe_source_bytes,
                                              probe_source_reference, parent_frame_reference)
    parent_binding = dict(frame=parent_frame_reference, fields=field_ref)
    metric_metadata = None
    if source_metric is not None:
        from .source_hex_metric import SourceHexMetric
        if type(source_metric) is not SourceHexMetric:
            raise ValueError('Verified typed source metric required')
        _,_,metric_metadata = source_metric.for_frame(frame,parent_frame_reference)
        parent_binding['source_metric'] = metric_metadata
    parent_context = C.digest(parent_binding)
    key = (inventory.parent_id, parent_context, probe_id)
    declarations = {r['identity']: r['coarse_group'] for r in inventory.source_catalogue['candidates']}
    def unsupported(identity, reason):
        return dict(artifact_identity=identity, declared_group=declarations[identity], reason=reason)
    actions, unscored = [], [unsupported(u['artifact_identity'], u['reason']) for u in inventory.unresolved]
    try:
        parent = _array(list(_parent_vector(frame, fields, parent_frame_reference, source_metric=source_metric)) + [float(probe == p) for p in PROBES], (PARENT_WIDTH,))
    except D.UnsupportedDescriptor as error:
        parent = None
        unscored = [unsupported(r['identity'], str(error)) for r in inventory.source_catalogue['candidates']]
    if parent is not None:
        for action in inventory.actions:
            if action.label_conflict:
                unscored += [unsupported(a, 'Conflicting declared group for exact action') for a in action.artifact_identities]
                continue
            try:
                values, operations = _action_values(action.definition)
            except D.UnsupportedDescriptor as error:
                unscored += [unsupported(a, str(error)) for a in action.artifact_identities]
                continue
            actions.append(ActionFeatures((inventory.parent_id, action.identity), action.declared_groups[0],
                                          values, operations, action.artifact_identities))
    meta = dict(catalogue_reference=catalogue_reference, parent_frame_reference=parent_frame_reference,
        parent_fields_reference=field_ref, parent_feature_schema=PARENT_FEATURE_SCHEMA,
        max_parent_sites=MAX_PARENT_SITES, site_count_scale=SITE_COUNT_SCALE, probe=probe_meta,
        fine_record_ids=[r['identity'] for r in inventory.source_catalogue['candidates']],
        fine_mode_identities=[dict(artifact_identity=r['identity'], static_identity=r['static_descriptor_identity'], declared_group=r['coarse_group'],
            mode_identity=r['metadata']['mode_identity']) for r in inventory.source_catalogue['candidates']],
        fine_chart_truth='unknown', sg_classification='declared_source_only',
        trained=False, feature_complete_identity=False)
    if metric_metadata is not None:
        meta['source_metric'] = metric_metadata
    if inventory.source_catalogue.get('schema') == 'radar-retained-source-action-catalogue/v1':
        meta['retained_source_provenance'] = inventory.source_catalogue['source_provenance']
    meta = C.freeze(meta)
    provisional = FeatureCatalogue(key, parent, tuple(actions), tuple(unscored), meta, '')
    result = FeatureCatalogue(key, parent, provisional.actions, provisional.unscored, meta, C.digest(_record(provisional)))
    result.check()
    return result


def compile_retained_features(*, index_bytes,index_reference,parent_frame_bytes,parent_frame_reference,
        models,source_metric,parent_fields_bytes,parent_fields_reference,
        probe_bytes,probe_reference,probe_source_bytes,probe_source_reference):
    """Use the same numeric core for the separately validated retained schema."""
    inventory=A.compile_retained_actions(index_bytes=index_bytes,index_reference=index_reference,
        parent_frame_bytes=parent_frame_bytes,parent_frame_reference=parent_frame_reference,
        models=models,source_metric=source_metric)
    frame,_=A._read(parent_frame_bytes,parent_frame_reference,A.MAX_FRAME_BYTES)
    return _compile_inventory_features(inventory,frame,index_reference,parent_frame_reference,
        parent_fields_bytes,parent_fields_reference,probe_bytes,probe_reference,
        probe_source_bytes,probe_source_reference,source_metric)
