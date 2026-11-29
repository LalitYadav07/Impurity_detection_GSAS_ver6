"""Synthetic codec qualification; no saved data or real-model calls."""
from dataclasses import replace
import json
import random
import struct

import numpy as np
import pytest

torch = pytest.importorskip('torch')
from benchmarks.structural_campaign import coarse_action_ranker as S
from benchmarks.structural_campaign import frozen_bilinear_readout as B
from benchmarks.structural_campaign import frozen_bilinear_readout_codec as K
from benchmarks.structural_campaign import hierarchical_pair_encoder as H
from benchmarks.structural_campaign.candidate_weak_set_loss import group_balanced_nll
from test_coarse_action_ranker import expanded, one_thread
from test_frozen_bilinear_readout import frozen_model, embeddings, bindings


@pytest.fixture
def artifact():
    return B.prepare(frozen_model(), expanded(35, (1, 3, 17)))


def split(blob):
    _, length, _ = K.HEADER.unpack_from(blob)
    return json.loads(blob[K.HEADER.size:K.HEADER.size + length]), bytearray(blob[K.HEADER.size + length:])


def pack(meta, payload):
    raw = json.dumps(meta, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    return K.HEADER.pack(K.MAGIC, len(raw), len(payload)) + raw + payload


def change(blob, edit):
    meta, payload = split(blob)
    edit(meta, payload)
    return pack(meta, payload)


def raw_metadata(blob, edit):
    _, length, _ = K.HEADER.unpack_from(blob)
    raw = edit(blob[K.HEADER.size:K.HEADER.size + length])
    payload = blob[K.HEADER.size + length:]
    return K.HEADER.pack(K.MAGIC, len(raw), len(payload)) + raw + payload


@pytest.mark.parametrize('count', [0, 1, 32, 33, 67])
@pytest.mark.parametrize('rows', [1, 32])
def test_deterministic_roundtrip_exact_logits_loss_and_ranks(count, rows):
    model = frozen_model(); cat = expanded(count, (1, 3, 17)); h = embeddings(rows)
    artifact = B.prepare(model, cat); expected = bindings(artifact)
    blob = K.to_bytes(artifact)
    assert blob == K.to_bytes(artifact)
    loaded = K.from_bytes(blob, **expected)
    assert loaded.artifact_identity == artifact.artifact_identity
    assert loaded.observation_weight == artifact.observation_weight and loaded.chunks == artifact.chunks
    assert K.to_bytes(loaded) == blob
    with torch.no_grad():
        baseline = model._score_context(h, cat, 32)
    actual = loaded.score(h, **expected)
    assert torch.equal(actual, baseline) and torch.equal(actual, artifact.score(h, **expected))
    if count:
        kwargs = dict(candidate_ids=artifact.action_keys, candidate_groups=artifact.declared_groups,
            targets=[[cat.actions[i % count].group] for i in range(rows)],
            row_parent_ids=[cat.context_key[0]] * rows, coverage_all=[True] * rows)
        a = group_balanced_nll(baseline, **kwargs); b = group_balanced_nll(actual, **kwargs)
        for key in ('group_scores', 'loss_per_row', 'weighted_mean'):
            assert torch.equal(a[key], b[key])
        assert torch.equal(torch.argsort(a['group_scores'], descending=True, stable=True),
                           torch.argsort(b['group_scores'], descending=True, stable=True))


def test_codec_has_no_model_calls_or_rng_changes(artifact, monkeypatch):
    def forbidden(*args, **kwargs): raise AssertionError('Codec entered a model path')
    for module, name in [(S, 'network'), (H, 'network'), (B, 'prepare'), (B, '_model_snapshot')]:
        monkeypatch.setattr(module, name, forbidden)
    before = torch.random.get_rng_state().clone(), np.random.get_state(), random.getstate()
    blob = K.to_bytes(artifact); loaded = K.from_bytes(blob, **bindings(artifact))
    assert loaded.artifact_identity == artifact.artifact_identity
    assert torch.equal(torch.random.get_rng_state(), before[0])
    now = np.random.get_state()
    assert now[0] == before[1][0] and np.array_equal(now[1], before[1][1]) and now[2:] == before[1][2:]
    assert random.getstate() == before[2]


@pytest.mark.parametrize('field', ['expected_model_identity', 'expected_artifact_identity',
                                 'expected_context_key', 'expected_input_contract_identity'])
def test_four_external_bindings_are_required(artifact, field):
    blob = K.to_bytes(artifact); expected = bindings(artifact)
    expected[field] = ('f' * 64,) * 3 if field == 'expected_context_key' else 'f' * 64
    with pytest.raises(ValueError, match='external expected'):
        K.from_bytes(blob, **expected)
    del expected[field]
    with pytest.raises(TypeError): K.from_bytes(blob, **expected)


@pytest.mark.parametrize('kind', ['empty', 'short', 'mutable', 'magic', 'truncated', 'trailing',
                                 'oversize', 'metadata_oversize', 'payload_oversize'])
def test_invalid_container_bounds(artifact, kind):
    blob = K.to_bytes(artifact)
    if kind == 'empty': blob = b''
    elif kind == 'short': blob = blob[:K.HEADER.size - 1]
    elif kind == 'mutable': blob = bytearray(blob)
    elif kind == 'magic': blob = b'BADMAGIC' + blob[8:]
    elif kind == 'truncated': blob = blob[:-1]
    elif kind == 'trailing': blob += b'x'
    elif kind == 'oversize': blob = b'x' * (K.MAX_BYTES + 1)
    elif kind == 'metadata_oversize':
        raw = b' ' * (K.MAX_METADATA_BYTES + 1); payload = b'x' * B.OBSERVATION_BYTES
        blob = K.HEADER.pack(K.MAGIC, len(raw), len(payload)) + raw + payload
    else:
        blob = K.HEADER.pack(K.MAGIC, 1, B.MAX_CACHE_BYTES + 1) + b'0' + b'x' * (B.MAX_CACHE_BYTES + 1)
    with pytest.raises(ValueError): K.from_bytes(blob, **bindings(artifact))


@pytest.mark.parametrize('field,value', [('schema', 'other/v1'), ('artifact_schema', 'other/v1'),
                                      ('numeric_codec', '>f4/C'), ('numeric_codec', '<f8/C'),
                                      ('numeric_codec', 'pickle')])
def test_unsupported_format_or_numeric_codec(artifact, field, value):
    blob = change(K.to_bytes(artifact), lambda meta, payload: meta.__setitem__(field, value))
    with pytest.raises(ValueError, match='Unsupported'):
        K.from_bytes(blob, **bindings(artifact))


def test_big_endian_host_is_explicitly_rejected(artifact, monkeypatch):
    blob = K.to_bytes(artifact)
    monkeypatch.setattr(K.sys, 'byteorder', 'big')
    with pytest.raises(ValueError, match='little-endian'): K.to_bytes(artifact)
    with pytest.raises(ValueError, match='little-endian'): K.from_bytes(blob, **bindings(artifact))


@pytest.mark.parametrize('kind', ['root_duplicate', 'nested_duplicate', 'unknown', 'missing',
                                 'whitespace', 'invalid_utf8', 'nan', 'infinity', 'huge_integer'])
def test_strict_json_metadata(artifact, kind):
    blob = K.to_bytes(artifact)
    if kind == 'root_duplicate':
        blob = raw_metadata(blob, lambda raw: b'{"schema":"duplicate",' + raw[1:])
    elif kind == 'nested_duplicate':
        blob = raw_metadata(blob, lambda raw: raw.replace(b'"offset":0', b'"offset":0,"offset":0', 1))
    elif kind == 'unknown': blob = change(blob, lambda m, p: m.__setitem__('unexpected', 1))
    elif kind == 'missing': blob = change(blob, lambda m, p: m.pop('observation'))
    elif kind == 'whitespace': blob = raw_metadata(blob, lambda raw: b' ' + raw)
    elif kind == 'invalid_utf8': blob = raw_metadata(blob, lambda raw: b'\xff' + raw[1:])
    elif kind == 'nan': blob = raw_metadata(blob, lambda raw: raw.replace(b'"rows":32', b'"rows":NaN', 1))
    elif kind == 'infinity': blob = raw_metadata(blob, lambda raw: raw.replace(b'"rows":32', b'"rows":1e999', 1))
    else: blob = raw_metadata(blob, lambda raw: raw.replace(b'"rows":32', b'"rows":' + b'9' * 100, 1))
    with pytest.raises(ValueError): K.from_bytes(blob, **bindings(artifact))


@pytest.mark.parametrize('kind', ['overlap', 'gap', 'length', 'duplicate_chunk', 'reverse_chunks',
                                 'bool_offset', 'bool_rows', 'extra_segment_field', 'extra_chunk_field', 'extra_payload'])
def test_exact_segment_layout(artifact, kind):
    def edit(meta, payload):
        if kind == 'overlap': meta['chunks'][0]['candidates']['offset'] = 0
        elif kind == 'gap': meta['observation']['offset'] = 4
        elif kind == 'length': meta['chunks'][0]['bias']['bytes'] -= 4
        elif kind == 'duplicate_chunk': meta['chunks'][1] = meta['chunks'][0]
        elif kind == 'reverse_chunks': meta['chunks'].reverse()
        elif kind == 'bool_offset': meta['observation']['offset'] = False
        elif kind == 'bool_rows': meta['chunks'][0]['rows'] = True
        elif kind == 'extra_segment_field': meta['observation']['shape'] = [128, 128]
        elif kind == 'extra_chunk_field': meta['chunks'][0]['unexpected'] = 0
        else: payload.extend(b'\0\0\0\0')
    with pytest.raises(ValueError): K.from_bytes(change(K.to_bytes(artifact), edit), **bindings(artifact))


@pytest.mark.parametrize('part', ['observation', 'candidates', 'bias'])
@pytest.mark.parametrize('rehash_nan', [False, True])
def test_corrupt_and_nonfinite_segments(artifact, part, rehash_nan):
    def edit(meta, payload):
        segment = meta['observation'] if part == 'observation' else meta['chunks'][0][part]
        start = segment['offset']; stop = start + segment['bytes']
        if rehash_nan:
            payload[start:start + 4] = struct.pack('<f', float('nan'))
            segment['sha256'] = B._sha_bytes(bytes(payload[start:stop]))
        else: payload[start] ^= 1
    blob = change(K.to_bytes(artifact), edit)
    with pytest.raises(ValueError, match='(?i)finite|hash'):
        K.from_bytes(blob, **bindings(artifact))


def test_metadata_rewrite_cannot_keep_the_original_artifact_identity(artifact):
    blob = change(K.to_bytes(artifact), lambda m, p: m['declared_groups'][0].__setitem__(0, 3))
    with pytest.raises(ValueError, match='artifact identity'):
        K.from_bytes(blob, **bindings(artifact))


def test_export_metadata_cap_and_seal_check(artifact):
    huge = replace(artifact, unscored=({'reason': 'x' * (K.MAX_METADATA_BYTES // 2)},) * 3)
    with pytest.raises(ValueError, match='metadata byte cap'): K.to_bytes(huge)
    object.__setattr__(artifact, 'catalogue_identity', 'f' * 64)
    with pytest.raises(ValueError, match='seal changed'): K.to_bytes(artifact)


def test_export_revalidates_finite_chunks_even_if_a_caller_bypasses_freezing(artifact):
    chunk = artifact.chunks[0]
    damaged = struct.pack('<f', float('nan')) + chunk.candidates[4:]
    object.__setattr__(chunk, 'candidates', damaged)
    with pytest.raises(ValueError, match='Finite'): K.to_bytes(artifact)


def test_readable_unscored_metadata_roundtrips_without_aliases(artifact):
    original = replace(artifact, unscored=({'artifact_identity': 'a' * 64,
        'declared_group': None, 'reason': 'unsupported: \u03b3'},))
    loaded = K.from_bytes(K.to_bytes(original), **bindings(original))
    assert loaded.unscored == original.unscored
    with pytest.raises(TypeError): loaded.unscored[0]['reason'] = 'changed'


def test_maximum_numeric_payload_is_within_container_cap():
    count = B.MAX_ACTIONS; parent = 'a' * 64; context = (parent, 'b' * 64, 'c' * 64)
    chunks = tuple(B.ProjectedChunk(min(32, count - start), b'\0' * (min(32, count - start) * 128 * 4),
        b'\0' * (min(32, count - start) * 4)) for start in range(0, count, 32))
    artifact = B.FrozenBilinearReadout('d' * 64, 'e' * 64, context, 'f' * 64,
        tuple((parent, f'{i:064x}') for i in range(count)), ((1, 3, 1),) * count,
        (), b'\0' * B.OBSERVATION_BYTES, chunks)
    assert artifact.byte_count == B.MAX_CACHE_BYTES
    blob = K.to_bytes(artifact)
    assert len(blob) <= K.MAX_BYTES
    assert K.from_bytes(blob, **bindings(artifact)).artifact_identity == artifact.artifact_identity
