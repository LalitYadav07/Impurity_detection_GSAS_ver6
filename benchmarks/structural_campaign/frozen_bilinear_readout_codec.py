"""Bounded data-only persistence for an already prepared bilinear readout.

The format contains canonical JSON and uncompressed little-endian float32
bytes. It never opens files, constructs a model, or uses pickle. Integrity and
the caller's selected identities do not qualify a model scientifically or
establish numerical portability across arbitrary Torch/BLAS runtimes. The
existing scoring path and its runtime qualification remain unchanged.
"""
import json
import math
import struct
import sys

import numpy as np

from . import frozen_bilinear_readout as B
from . import parent_candidate_contract as C


SCHEMA = 'frozen-bilinear-readout-bytes/v1'
MAGIC = b'FRBRD001'
HEADER = struct.Struct('<8sII')
MAX_METADATA_BYTES = 4 * 1024**2
MAX_BYTES = 8 * 1024**2
_FIELDS = {'schema', 'artifact_schema', 'numeric_codec', 'artifact_identity',
    'model_identity', 'catalogue_identity', 'context_key', 'input_contract_identity',
    'action_keys', 'declared_groups', 'unscored', 'observation', 'chunks'}


def _runtime():
    if sys.byteorder != 'little' or not np.little_endian:
        raise ValueError('Only little-endian float32 readout bytes are supported')


def _json_tree(value):
    """Bound metadata complexity independently of its encoded byte cap."""
    pending = [(value, 0)]; nodes = 0
    while pending:
        item, depth = pending.pop(); nodes += 1
        if depth > 32 or nodes > 100000:
            raise ValueError('Readout metadata complexity bound exceeded')
        if type(item) is dict:
            if len(item) > 32 or any(type(k) is not str for k in item):
                raise ValueError('Bounded string metadata fields required')
            pending.extend((v, depth + 1) for v in item.values())
        elif type(item) is list:
            if len(item) > B.MAX_ACTIONS:
                raise ValueError('Readout metadata list bound exceeded')
            pending.extend((v, depth + 1) for v in item)
        elif type(item) is str:
            if len(item) > MAX_METADATA_BYTES:
                raise ValueError('Readout metadata string bound exceeded')
        elif type(item) is int:
            if not -(2**63) <= item < 2**63:
                raise ValueError('Bounded metadata integer required')
        elif type(item) is float:
            if not math.isfinite(item):
                raise ValueError('Finite metadata number required')
        elif item is not None and type(item) is not bool:
            raise ValueError('JSON-only readout metadata required')


def _canonical(value):
    _json_tree(value)
    parts = []; size = 0
    encoder = json.JSONEncoder(sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
    for text in encoder.iterencode(value):
        part = text.encode('utf-8'); size += len(part)
        if size > MAX_METADATA_BYTES:
            raise ValueError('Readout metadata byte cap exceeded')
        parts.append(part)
    if size == 0:
        raise ValueError('Readout metadata byte cap exceeded')
    return b''.join(parts)


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate readout metadata field')
        result[key] = value
    return result


def _integer(text):
    if len(text) > 20:
        raise ValueError('Bounded metadata integer required')
    return int(text)


def _number(text):
    if len(text) > 64 or not math.isfinite(float(text)):
        raise ValueError('Finite bounded metadata number required')
    return float(text)


def _constant(unused):
    raise ValueError('Nonfinite metadata constant is forbidden')


def _fields(value, expected):
    if type(value) is not dict or set(value) != expected:
        raise ValueError('Exact readout metadata fields required')


def _selected(meta, *, expected_model_identity, expected_artifact_identity,
              expected_context_key, expected_input_contract_identity):
    if (type(expected_model_identity) is not str or meta['model_identity'] != expected_model_identity
            or type(expected_artifact_identity) is not str or meta['artifact_identity'] != expected_artifact_identity
            or type(expected_context_key) is not tuple or len(expected_context_key) != 3
            or meta['context_key'] != list(expected_context_key)
            or type(expected_input_contract_identity) is not str
            or meta['input_contract_identity'] != expected_input_contract_identity):
        raise ValueError('Readout differs from external expected identities')


def to_bytes(artifact):
    """Serialize one immutable artifact deterministically, with no model call."""
    _runtime()
    if type(artifact) is not B.FrozenBilinearReadout:
        raise ValueError('Prepared immutable bilinear readout required')
    # Validate the existing seal once at export, including every finite byte
    # array. No live source model or catalogue is retained or consulted.
    if type(artifact.chunks) is not tuple or any(type(c) is not B.ProjectedChunk for c in artifact.chunks):
        raise ValueError('Exact immutable projected chunks required')
    chunks = tuple(B.ProjectedChunk(c.rows, c.candidates, c.bias) for c in artifact.chunks)
    checked = B.FrozenBilinearReadout(artifact.model_identity, artifact.catalogue_identity,
        artifact.context_key, artifact.input_contract_identity, artifact.action_keys,
        artifact.declared_groups, artifact.unscored, artifact.observation_weight, chunks)
    if checked.artifact_identity != artifact.artifact_identity:
        raise ValueError('Readout artifact seal changed')
    parts = []; offset = 0
    def segment(raw):
        nonlocal offset
        result = dict(offset=offset, bytes=len(raw), sha256=B._sha_bytes(raw))
        parts.append(raw); offset += len(raw)
        return result
    meta = dict(schema=SCHEMA, artifact_schema=B.SCHEMA, numeric_codec='<f4/C',
        artifact_identity=checked.artifact_identity, model_identity=checked.model_identity,
        catalogue_identity=checked.catalogue_identity, context_key=list(checked.context_key),
        input_contract_identity=checked.input_contract_identity,
        action_keys=C.plain(checked.action_keys), declared_groups=C.plain(checked.declared_groups),
        unscored=C.plain(checked.unscored), observation=segment(checked.observation_weight),
        chunks=[dict(rows=c.rows, candidates=segment(c.candidates), bias=segment(c.bias)) for c in checked.chunks])
    encoded = _canonical(meta)
    if offset > B.MAX_CACHE_BYTES or HEADER.size + len(encoded) + offset > MAX_BYTES:
        raise ValueError('Readout container byte cap exceeded')
    return HEADER.pack(MAGIC, len(encoded), offset) + encoded + b''.join(parts)


def from_bytes(blob, *, expected_model_identity, expected_artifact_identity,
               expected_context_key, expected_input_contract_identity):
    """Load bytes for an explicitly selected version, without any model call.

    Expected identities must come from the caller's selection or trusted
    receipt, rather than from the untrusted container being loaded.
    """
    _runtime()
    if type(blob) is not bytes or not HEADER.size <= len(blob) <= MAX_BYTES:
        raise ValueError('Bounded immutable readout container bytes required')
    magic, metadata_bytes, payload_bytes = HEADER.unpack_from(blob)
    if (magic != MAGIC or not 1 <= metadata_bytes <= MAX_METADATA_BYTES
            or not B.OBSERVATION_BYTES <= payload_bytes <= B.MAX_CACHE_BYTES
            or HEADER.size + metadata_bytes + payload_bytes != len(blob)):
        raise ValueError('Readout header, length or byte cap differs')
    encoded = blob[HEADER.size:HEADER.size + metadata_bytes]
    try:
        meta = json.loads(encoded.decode('utf-8'), object_pairs_hook=_pairs,
                          parse_int=_integer, parse_float=_number, parse_constant=_constant)
    except (UnicodeError, json.JSONDecodeError, RecursionError, OverflowError) as error:
        raise ValueError('Malformed readout metadata') from error
    _fields(meta, _FIELDS)
    if _canonical(meta) != encoded:
        raise ValueError('Canonical readout metadata encoding required')
    if meta['schema'] != SCHEMA or meta['artifact_schema'] != B.SCHEMA or meta['numeric_codec'] != '<f4/C':
        raise ValueError('Unsupported readout schema or numeric codec')
    _selected(meta, expected_model_identity=expected_model_identity,
        expected_artifact_identity=expected_artifact_identity, expected_context_key=expected_context_key,
        expected_input_contract_identity=expected_input_contract_identity)
    keys = meta['action_keys']; groups = meta['declared_groups']; chunks = meta['chunks']
    if (type(keys) is not list or len(keys) > B.MAX_ACTIONS
            or any(type(k) is not list or len(k) != 2 for k in keys)
            or type(groups) is not list or len(groups) != len(keys)
            or any(type(g) is not list or len(g) != 3 for g in groups)
            or type(meta['unscored']) is not list or len(meta['unscored']) > B.MAX_ACTIONS
            or type(chunks) is not list):
        raise ValueError('Bounded readout action metadata required')
    rows = [min(B.CHUNK_ACTIONS, len(keys) - start) for start in range(0, len(keys), B.CHUNK_ACTIONS)]
    if len(chunks) != len(rows):
        raise ValueError('Complete original chunk32 layout required')
    payload = blob[HEADER.size + metadata_bytes:]; offset = 0
    def segment(value, length):
        nonlocal offset
        _fields(value, {'offset', 'bytes', 'sha256'})
        if (type(value['offset']) is not int or value['offset'] != offset
                or type(value['bytes']) is not int or value['bytes'] != length
                or offset + length > len(payload)):
            raise ValueError('Contiguous exact readout segment layout required')
        C._sha(value['sha256'])
        raw = payload[offset:offset + length]; offset += length
        if B._sha_bytes(raw) != value['sha256']:
            raise ValueError('Readout segment hash differs')
        return raw
    observation = segment(meta['observation'], B.OBSERVATION_BYTES)
    projected = []
    for value, count in zip(chunks, rows):
        _fields(value, {'rows', 'candidates', 'bias'})
        if type(value['rows']) is not int or value['rows'] != count:
            raise ValueError('Complete original chunk32 layout required')
        projected.append(B.ProjectedChunk(count, segment(value['candidates'], count * B.EMBEDDING_WIDTH * 4),
                                           segment(value['bias'], count * 4)))
    if offset != len(payload):
        raise ValueError('Trailing readout payload bytes forbidden')
    artifact = B.FrozenBilinearReadout(meta['model_identity'], meta['catalogue_identity'],
        tuple(meta['context_key']), meta['input_contract_identity'], tuple(tuple(k) for k in keys),
        tuple(tuple(g) for g in groups), tuple(meta['unscored']), observation, tuple(projected))
    if artifact.artifact_identity != expected_artifact_identity:
        raise ValueError('Reconstructed readout artifact identity differs')
    return artifact
