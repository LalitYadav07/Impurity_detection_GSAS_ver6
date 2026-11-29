"""Source-bound exact hexagonal metric, separate from a rounded frame lattice.

Only x_source == x_frame (P=I, origin=0) is admitted. Nonidentity transport
requires a future complete lattice/Seitz witness. References are authenticated
by the caller; this module verifies their bytes and mathematical consistency.
No candidate, feature, model, diffraction, or observed-state path is provided.
"""
from dataclasses import dataclass
from fractions import Fraction as F
import hashlib
import inspect
import json
import math
import re
import struct
import numpy as np
from . import source_metric_geometry as a

SCHEMA = 'radar-source-exact-hex-metric/v1'
MAP_SCHEMA = 'radar-source-hex-frame-map/v1'
PRODUCER = 'atomic_builder.lattice/v1'
PRODUCER_SHA256 = '7e8311b950f555c4d2f85dd80ea54270c26df9a80f6e0d16a7ad99651f5bfbde'
MAX_BITS = 2048


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _reference(value):
    if (not isinstance(value, dict) or set(value) != {'path', 'bytes', 'sha256'}
            or not isinstance(value['path'], str) or not 1 <= len(value['path']) <= 4096
            or type(value['bytes']) is not int or value['bytes'] <= 0
            or not isinstance(value['sha256'], str)
            or re.fullmatch('[0-9a-f]{64}', value['sha256']) is None):
        raise ValueError('Explicit source reference required')
    return dict(value)


def _bytes(raw, reference, limit):
    ref = _reference(reference)
    if (type(raw) is not bytes or not 0 < len(raw) <= limit or len(raw) != ref['bytes']
            or hashlib.sha256(raw).hexdigest() != ref['sha256']):
        raise ValueError('Source bytes differ from reference')
    return ref


def _json(raw):
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out: raise ValueError('Duplicate JSON field')
            out[key] = value
        return out
    def invalid(_): raise ValueError('Nonfinite JSON value')
    value = json.loads(raw, object_pairs_hook=pairs, parse_constant=invalid)
    if type(value) is not dict: raise ValueError('JSON object required')
    return value


def _bits(value):
    if max(abs(value.numerator).bit_length(), value.denominator.bit_length()) > MAX_BITS:
        raise ValueError('Exact metric exceeds rational bit bound')
    return value


def _wire(matrix): return [[str(x) for x in row] for row in matrix]
def _float_matrix(matrix): return tuple(tuple(float(x) for x in row) for row in matrix)


def _cell(raw):
    text = a.read_cif(raw)
    lengths = [a.scalars(text, ('_cell_length_'+v,)) for v in 'abc']
    angles = [a.scalars(text, ('_cell_angle_'+v,)) for v in ('alpha', 'beta', 'gamma')]
    exact = [a.source_q(v) for v in lengths]
    if exact[0] != exact[1] or any(v <= 0 for v in exact) or [a.source_q(v) for v in angles] != [90, 90, 120]:
        raise ValueError('Exact source hexagonal a=b,90/90/120 cell required')
    aa, _, cc = exact
    metric = ((aa*aa, -aa*aa/2, F(0)), (-aa*aa/2, aa*aa, F(0)), (F(0), F(0), cc*cc))
    metric = tuple(tuple(_bits(x) for x in row) for row in metric)
    if metric[0][0] <= 0 or metric[0][0]*metric[1][1]-metric[0][1]**2 <= 0 or a.determinant(metric) <= 0:
        raise ValueError('Source metric must be positive definite')
    return lengths, angles, exact, metric


def _round_interval(low, high):
    """Prove one correctly rounded binary64 value for the entire interval."""
    if low > high: raise ValueError('Reversed exact interval')
    value = float(low)
    if not math.isfinite(value) or value != float(high):
        raise ValueError('Interval does not determine one finite binary64 value')
    center = F.from_float(value)
    before = math.nextafter(value, -math.inf); after = math.nextafter(value, math.inf)
    if not math.isfinite(before) or not math.isfinite(after): raise ValueError('Rounding boundary is not finite')
    lo_mid = (F.from_float(before)+center)/2; hi_mid = (center+F.from_float(after))/2
    even = int.from_bytes(struct.pack('>d', value), 'big') % 2 == 0
    inside = lo_mid <= low <= high <= hi_mid if even else lo_mid < low <= high < hi_mid
    if not inside:
        raise ValueError('Interval crosses the ties-to-even rounding cell')
    return dict(value=value, hex=value.hex(), low=str(low), high=str(high),
                absolute_error_bound=str(max(abs(center-low), abs(center-high))))


def _rational_round(value): return _round_interval(value, value)


def _sqrt_round(value):
    if value < 0: raise ValueError('Negative square-root argument')
    if not value: return _rational_round(F(0))
    for precision in (128, 256, 512, 1024, 2048):
        scale = 1 << precision
        root = math.isqrt((value.numerator*scale*scale)//value.denominator)
        low = F(root, scale)
        high = low if low*low == value else F(root+1, scale)
        if not low*low <= value <= high*high: raise ValueError('Invalid rational square-root enclosure')
        try:
            rounded = _round_interval(low, high)
            rounded.update(radicand=str(value), precision_bits=precision)
            return rounded
        except ValueError:
            pass
    raise ValueError('Square root has no bounded unique binary64 rounding proof')


def _reconstruction(lengths, metric):
    aa, _, cc = lengths
    cert = [[_rational_round(F(0)) for _ in range(3)] for _ in range(3)]
    cert[0][0] = _rational_round(aa)
    cert[1][0] = _rational_round(-aa/2)
    cert[1][1] = _sqrt_round(3*aa*aa/4)
    cert[2][2] = _rational_round(cc)
    rounded = tuple(tuple(F.from_float(x['value']) for x in row) for row in cert)
    actual_gram = a.multiply(rounded, a.transpose(rounded))
    errors = [[F(0) for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            for k in range(3):
                ri, rj = cert[i][k], cert[j][k]
                mi = max(abs(F(ri['low'])), abs(F(ri['high'])))
                mj = max(abs(F(rj['low'])), abs(F(rj['high'])))
                ei, ej = F(ri['absolute_error_bound']), F(rj['absolute_error_bound'])
                errors[i][j] += mi*ej + mj*ei + ei*ej
            if abs(actual_gram[i][j]-metric[i][j]) > errors[i][j]:
                raise ValueError('Rounded Cartesian Gram exceeds certified enclosure')
    return dict(cartesian_entries=cert, rounded_cartesian=_float_matrix(rounded),
                exact_gram_of_binary64_entries=_wire(actual_gram), gram_error_bounds=_wire(errors),
                rounded_metric=[[_rational_round(v) for v in row] for row in metric],
                rounded_volume=_sqrt_round(a.determinant(metric)))


def _derive(source, source_ref, frame_raw, frame_ref, map_raw, map_ref):
    refs = dict(source=_bytes(source, source_ref, 256*1024),
                frame=_bytes(frame_raw, frame_ref, 2*1024**2),
                frame_map=_bytes(map_raw, map_ref, 64*1024))
    frame, mapping = _json(frame_raw), _json(map_raw)
    if (set(mapping) != {'schema', 'source', 'frame', 'basis_columns', 'origin', 'lattice_producer'}
            or mapping['schema'] != MAP_SCHEMA or mapping['source'] != refs['source']
            or mapping['frame'] != refs['frame']
            or mapping['lattice_producer'] != dict(name=PRODUCER, function_sha256=PRODUCER_SHA256)):
        raise ValueError('Exact source/frame/producer binding required')
    identity = ((F(1),F(0),F(0)), (F(0),F(1),F(0)), (F(0),F(0),F(1)))
    rows = mapping['basis_columns']
    if (not isinstance(rows,list) or len(rows)!=3 or any(not isinstance(row,list) or len(row)!=3 for row in rows)):
        raise ValueError('Exact3x3 source basis required')
    basis = tuple(tuple(a.q(v) for v in row) for row in rows)
    origin = mapping['origin']
    if not isinstance(origin,list) or len(origin)!=3:
        raise ValueError('Explicit three-entry source origin required')
    if basis != identity or tuple(a.q(v) for v in origin) != (0,0,0):
        raise ValueError('Nonidentity basis/origin transport requires a complete separate witness')
    if frame.get('source_sha256') != refs['source']['sha256']:
        raise ValueError('Frame belongs to a different source')
    if hashlib.sha256(inspect.getsource(a.lattice).encode()).hexdigest() != PRODUCER_SHA256:
        raise ValueError('Pinned lattice producer changed')
    tokens, angle_tokens, lengths, metric = _cell(source)
    parent = a.parent(source, refs['source']['sha256'])
    source_ops = a.inv._operations(parent['operations'])
    if len(frame['rotations']) != len(frame['translations']): raise ValueError('Incomplete frame operations')
    frame_ops = a.inv._operations([dict(rotation=r, translation=t) for r,t in zip(frame['rotations'],frame['translations'])])
    if set(frame_ops) != set(source_ops): raise ValueError('Full source/frame Seitz sets differ')
    for r,_ in source_ops:
        if a.multiply(a.transpose(r), a.multiply(metric,r)) != metric:
            raise ValueError('Source rotations are not exact metric isometries')
    values = frame['lattice']
    if (not isinstance(values,list) or len(values)!=3 or any(not isinstance(row,list) or len(row)!=3 for row in values)
            or any(type(v) not in (int,float) or not math.isfinite(v) for row in values for v in row)):
        raise ValueError('Finite original frame lattice required')
    stored = np.asarray(values,dtype=np.float64)
    expected = np.asarray(a.lattice(parent['cell']),dtype=np.float64)
    if stored.tobytes() != expected.tobytes():
        raise ValueError('Original frame differs from exact pinned producer replay; no snapping permitted')
    literal = tuple(tuple(F.from_float(float(v)) for v in row) for row in stored)
    rounded_gram = a.multiply(literal,a.transpose(literal))
    original_error = tuple(tuple(rounded_gram[i][j]-metric[i][j] for j in range(3)) for i in range(3))
    return dict(schema=SCHEMA,references=refs,source_length_tokens=tokens,source_angle_tokens=angle_tokens,
                direct_metric=_wire(metric),determinant=str(a.determinant(metric)),basis_columns=mapping['basis_columns'],
                origin=mapping['origin'],source_parent_record_sha256=a.digest(parent),
                frame_content_sha256=hashlib.sha256(_canonical(frame)).hexdigest(),
                complete_Seitz_isometry_exact=True,operation_count=len(source_ops),
                source_lattice_producer=mapping['lattice_producer'],original_frame_bytes_unchanged=True,
                original_frame_literal_gram_error=_wire(original_error),
                reconstruction=_reconstruction(lengths,metric),feature_encoding_qualified=False,
                native_qualified=False,training_admitted=False)


@dataclass(frozen=True)
class SourceHexMetric:
    _source: bytes
    _frame: bytes
    _map: bytes
    _document: bytes

    def to_dict(self): return _json(self._document)

    @property
    def sha256(self): return hashlib.sha256(self._document).hexdigest()

    def validate(self, source, source_reference, frame, frame_reference, frame_map, frame_map_reference):
        checked = _derive(source,source_reference,frame,frame_reference,frame_map,frame_map_reference)
        if (source,frame,frame_map) != (self._source,self._frame,self._map) or _canonical(checked) != self._document:
            raise ValueError('Metric witness content or authenticated inputs changed')
        return tuple(tuple(F(v) for v in row) for row in checked['direct_metric'])

    def for_frame(self, frame, reference):
        """Recheck the certificate and bind a caller-authenticated frame copy.

        An owned artifact may have a new path after transport. Its exact bytes,
        original reference and caller reference are all retained; no coordinate
        transform or parent reconstruction is performed here.
        """
        ref = _reference(reference)
        doc = self.to_dict()
        if (_json(self._frame) != frame or ref['bytes'] != len(self._frame)
                or ref['sha256'] != hashlib.sha256(self._frame).hexdigest()):
            raise ValueError('Certified metric belongs to different frame bytes')
        g = self.validate(self._source,doc['references']['source'],self._frame,
                          doc['references']['frame'],self._map,doc['references']['frame_map'])
        volume = doc['reconstruction']['rounded_volume']['value']
        if not math.isfinite(volume) or volume <= 0:
            raise ValueError('Certified volume must be finite and positive')
        metadata = dict(schema=SCHEMA, witness_identity=self.sha256,
            source=doc['references']['source'], original_frame=doc['references']['frame'],
            frame=ref, frame_map=doc['references']['frame_map'],
            metric_convention='exact_source_direct_gram_over_trace',
            volume_convention='correctly_rounded_sqrt_exact_determinant')
        return g,volume,metadata


def create(source_bytes,source_reference,frame_bytes,frame_reference,frame_map_bytes,frame_map_reference):
    """Compute the explicit exact witness; references still need owner authority."""
    doc = _derive(source_bytes,source_reference,frame_bytes,frame_reference,frame_map_bytes,frame_map_reference)
    return SourceHexMetric(source_bytes,frame_bytes,frame_map_bytes,_canonical(doc))


def load(witness_bytes,witness_reference,source_bytes,source_reference,
         frame_bytes,frame_reference,frame_map_bytes,frame_map_reference):
    """Verify an owner-authenticated saved certificate; no trust in numeric fields.

    The caller must authenticate all references through the publishing owners,
    just as for candidate/parent fields. Hash equality alone is not ownership.
    """
    _bytes(witness_bytes,witness_reference,128*1024)
    result=SourceHexMetric(source_bytes,frame_bytes,frame_map_bytes,
                          _canonical(_json(witness_bytes)))
    result.validate(source_bytes,source_reference,frame_bytes,frame_reference,
                    frame_map_bytes,frame_map_reference)
    return result
