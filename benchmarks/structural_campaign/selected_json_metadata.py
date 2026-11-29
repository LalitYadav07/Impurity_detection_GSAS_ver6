"""Bounded selection of scalar leaves from a source-authenticated JSON row array.

Unselected rows and non-whitelisted values are lexically skipped. They are not
passed to a JSON decoder, materialized as objects, or returned. This module has
no path-opening API; a caller supplies the exact binary stream and hash/size
and remains responsible for owner, row-selection and field-semantics evidence.
"""
import hashlib
import json
import math
import re

SCHEMA = 'radar-selected-json-scalars/v1'
MAX_SOURCE_BYTES = 128 * 1024**2
MAX_RECORDS = 200000
MAX_SELECTED = 100000
MAX_FIELDS = 64
MAX_DEPTH = 128
MAX_SCALAR_BYTES = 4096
MAX_SELECTED_RECORD_BYTES = 2 * 1024**2
CHUNK_BYTES = 1024**2
BLOCKED_SEGMENTS = frozenset(('original_source_rows', 'matched_control_origins',
    'original_witnesses', 'source_comparisons', 'control_contributor_refs'))
_NUMBER = re.compile(rb'-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\Z')
_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_]*\Z')
_LEAF = object()


class _Bytes:
    def __init__(self, stream, expected_bytes, chunk_bytes):
        self.stream=stream;self.expected=expected_bytes;self.chunk=chunk_bytes
        self.buffer=b'';self.pos=0;self.read_bytes=0;self.hasher=hashlib.sha256();self.eof=False
    @property
    def offset(self):return self.read_bytes-len(self.buffer)+self.pos
    def peek(self):
        if self.pos==len(self.buffer):
            if self.eof:return None
            value=self.stream.read(self.chunk)
            if type(value)is not bytes:raise ValueError('Binary bytes stream required')
            if not value:self.eof=True;return None
            self.read_bytes+=len(value)
            if self.read_bytes>self.expected:raise ValueError('Source exceeds declared byte count')
            self.hasher.update(value);self.buffer=value;self.pos=0
        return self.buffer[self.pos]
    def take(self):
        value=self.peek()
        if value is None:raise ValueError('Truncated JSON source')
        self.pos+=1;return value
    def expect(self, value):
        if self.take()!=value:raise ValueError('Malformed JSON delimiter')
    def whitespace(self):
        while self.peek()in(32,9,10,13):self.pos+=1


def _utf8(raw):
    """Validate raw UTF-8 without constructing a decoded text value."""
    i=0
    while i<len(raw):
        a=raw[i]
        if a<128:i+=1;continue
        if 194<=a<=223:n=2;low=128;high=191
        elif 224<=a<=239:n=3;low=160 if a==224 else 128;high=159 if a==237 else 191
        elif 240<=a<=244:n=4;low=144 if a==240 else 128;high=143 if a==244 else 191
        else:raise ValueError('Invalid UTF-8 in JSON string')
        if i+n>len(raw)or not low<=raw[i+1]<=high or any(not 128<=x<=191 for x in raw[i+2:i+n]):
            raise ValueError('Invalid UTF-8 in JSON string')
        i+=n


class _Parser:
    def __init__(self, source, trie, max_depth, max_scalar, max_record):
        self.b=source;self.trie=trie;self.max_depth=max_depth;self.max_scalar=max_scalar;self.max_record=max_record
        self.decoded_scalar_leaves=0;self.decoded_selected_keys=0
    def string(self, capture=False):
        self.b.expect(34);raw=bytearray(b'"')if capture else None;size=1;utf=bytearray()
        while True:
            c=self.b.take();size+=1
            if size>self.max_scalar:raise ValueError('JSON scalar byte bound exceeded')
            if capture:raw.append(c)
            if c==34:
                if utf:_utf8(utf)
                return bytes(raw)if capture else None
            if c<32:raise ValueError('Control byte in JSON string')
            if c==92:
                if utf:_utf8(utf);utf.clear()
                d=self.b.take();size+=1
                if capture:raw.append(d)
                if d==117:
                    for _ in range(4):
                        d=self.b.take();size+=1
                        if d not in b'0123456789abcdefABCDEF':raise ValueError('Invalid JSON Unicode escape')
                        if capture:raw.append(d)
                elif d not in b'"\\/bfnrt':raise ValueError('Invalid JSON escape')
                if size>self.max_scalar:raise ValueError('JSON scalar byte bound exceeded')
            elif c>=128:utf.append(c)
            elif utf:_utf8(utf);utf.clear()
    def scalar(self, decode=False):
        start=self.b.offset;c=self.b.peek()
        if c==34:raw=self.string(capture=decode)
        else:
            raw=bytearray()
            while self.b.peek()is not None and self.b.peek()not in b' \t\r\n,]}':
                raw.append(self.b.take())
                if len(raw)>self.max_scalar:raise ValueError('JSON scalar byte bound exceeded')
            raw=bytes(raw)
            if raw not in(b'true',b'false',b'null')and not _NUMBER.fullmatch(raw):raise ValueError('Invalid JSON scalar')
        if not decode:return None
        value=json.loads(raw)
        if type(value)not in(str,int,float,bool,type(None))or(type(value)is float and not math.isfinite(value)):
            raise ValueError('Only finite scalar leaves may be decoded')
        self.decoded_scalar_leaves+=1
        return value,[start,self.b.offset]
    def skip(self, depth):
        if depth>self.max_depth:raise ValueError('JSON nesting bound exceeded')
        self.b.whitespace();c=self.b.peek()
        if c==123:
            self.b.take();self.b.whitespace()
            if self.b.peek()==125:self.b.take();return
            while True:
                self.string(False);self.b.whitespace();self.b.expect(58);self.skip(depth+1);self.b.whitespace();c=self.b.take()
                if c==125:return
                if c!=44:raise ValueError('Malformed JSON object')
                self.b.whitespace()
        elif c==91:
            self.b.take();self.b.whitespace()
            if self.b.peek()==93:self.b.take();return
            while True:
                self.skip(depth+1);self.b.whitespace();c=self.b.take()
                if c==93:return
                if c!=44:raise ValueError('Malformed JSON array')
                self.b.whitespace()
        else:self.scalar(False)
    def selected_object(self, node, prefix, fields, spans, depth):
        if depth>self.max_depth:raise ValueError('JSON nesting bound exceeded')
        self.b.whitespace();self.b.expect(123);self.b.whitespace();seen=set()
        if self.b.peek()==125:self.b.take();return
        while True:
            name=json.loads(self.string(True));self.decoded_selected_keys+=1
            if name in seen:raise ValueError('Duplicate key in selected JSON object')
            seen.add(name)
            if len(seen)>10000:raise ValueError('Selected object key count exceeded')
            self.b.whitespace();self.b.expect(58);self.b.whitespace();path=prefix+(name,)
            if name not in node:self.skip(depth+1)
            elif _LEAF in node[name]:
                if self.b.peek()in(123,91):raise ValueError('Whitelisted leaves must be scalar')
                value,span=self.scalar(True);key='/'.join(path);fields[key]=value;spans[key]=span
            elif self.b.peek()==110:  # A null optional ancestor has no scalar descendants.
                self.scalar(False)
            else:self.selected_object(node[name],path,fields,spans,depth+1)
            self.b.whitespace();c=self.b.take()
            if c==125:return
            if c!=44:raise ValueError('Malformed selected JSON object')
            self.b.whitespace()


def _trie(paths):
    if not isinstance(paths,(list,tuple))or not 1<=len(paths)<=MAX_FIELDS:raise ValueError('Bounded explicit field paths required')
    trie={};keys=[]
    for path in paths:
        if(not isinstance(path,(list,tuple))or not 1<=len(path)<=16 or any(not isinstance(x,str)or len(x)>128 or not _NAME.fullmatch(x)for x in path)
            or set(path)&BLOCKED_SEGMENTS):raise ValueError('Explicit scalar path outside nested contributor records required')
        node=trie
        for part in path:
            if _LEAF in node:raise ValueError('Conflicting scalar/container paths')
            node=node.setdefault(part,{})
        if node or _LEAF in node:raise ValueError('Duplicate or conflicting field path')
        node[_LEAF]=True;keys.append('/'.join(path))
    return trie,keys


def select_scalars(stream, *, indices, field_paths, expected_bytes, expected_sha256,
                   chunk_bytes=CHUNK_BYTES, max_depth=MAX_DEPTH,
                   max_scalar_bytes=MAX_SCALAR_BYTES, max_selected_record_bytes=MAX_SELECTED_RECORD_BYTES):
    """Read a whole authenticated byte stream, decoding only selected scalar leaves.

    The source must be a top-level array of row objects. Returned half-open
    byte offsets refer to the exact source bytes. A hash/size mismatch raises
    before any result is returned. There is no implicit root-object fallback.
    """
    if(not isinstance(indices,(list,tuple))or not 1<=len(indices)<=MAX_SELECTED or any(type(i)is not int or not 0<=i<MAX_RECORDS for i in indices)
        or tuple(indices)!=tuple(sorted(set(indices)))):raise ValueError('Sorted distinct bounded row indices required')
    if(type(expected_bytes)is not int or not 1<=expected_bytes<=MAX_SOURCE_BYTES or not isinstance(expected_sha256,str)
        or not re.fullmatch('[0-9a-f]{64}',expected_sha256)):raise ValueError('Exact bounded source hash/byte count required')
    for value,maximum in((chunk_bytes,CHUNK_BYTES),(max_depth,MAX_DEPTH),(max_scalar_bytes,MAX_SCALAR_BYTES),(max_selected_record_bytes,MAX_SELECTED_RECORD_BYTES)):
        if type(value)is not int or not 1<=value<=maximum:raise ValueError('Parser limits may only narrow reviewed bounds')
    trie,keys=_trie(field_paths);source=_Bytes(stream,expected_bytes,chunk_bytes)
    parser=_Parser(source,trie,max_depth,max_scalar_bytes,max_selected_record_bytes);wanted=set(indices);rows=[];number=0
    source.whitespace();source.expect(91);source.whitespace()
    if source.peek()!=93:
        while True:
            if number>=MAX_RECORDS:raise ValueError('Source row count bound exceeded')
            source.whitespace();start=source.offset
            if source.peek()!=123:raise ValueError('Source rows must be JSON objects')
            if number in wanted:
                fields={};spans={};parser.selected_object(trie,(),fields,spans,1)
                if source.offset-start>max_selected_record_bytes:raise ValueError('Selected record byte bound exceeded')
                rows.append(dict(row=number,byte_span=[start,source.offset],fields=fields,field_spans=spans,missing_fields=[k for k in keys if k not in fields]))
            else:parser.skip(1)
            number+=1;source.whitespace();c=source.take()
            if c==93:break
            if c!=44:raise ValueError('Malformed source array')
            source.whitespace()
    else:source.take()
    source.whitespace()
    if source.peek()is not None:raise ValueError('Trailing JSON bytes')
    if source.read_bytes!=expected_bytes or source.hasher.hexdigest()!=expected_sha256:raise ValueError('Authenticated source bytes differ')
    if [r['row']for r in rows]!=list(indices):raise ValueError('Requested row absent from source')
    return dict(schema=SCHEMA,source_bytes=source.read_bytes,source_sha256=expected_sha256,source_rows=number,
        selected_rows=rows,skipped_rows=number-len(rows),decoded_scalar_leaves=parser.decoded_scalar_leaves,
        decoded_selected_keys=parser.decoded_selected_keys,unselected_values_decoded=0,nested_contributor_values_decoded=0)


def validate_identity(selected, expected, rules):
    """Check caller-proved field aliases without guessing semantic equivalence.

    rules map slash-separated field paths to {expected: key, required: bool,
    numeric: bool}. Numeric mode admits exactly equal finite int/float values
    but never bool, for recorded weights. Index/fold aliases use exact types.
    The caller must prove the mapping against the original writer.
    """
    if (type(selected.get('row'))is not int or type(expected.get('table_row'))is not int
            or selected['row']!=expected['table_row']):raise ValueError('Source array position differs from admitted row locator')
    fields=selected['fields']
    if not isinstance(rules,dict)or not 1<=len(rules)<=MAX_FIELDS:raise ValueError('Bounded identity rule map required')
    for path,rule in rules.items():
        if set(rule)!= {'expected','required','numeric'}or type(rule['required'])is not bool or type(rule['numeric'])is not bool:
            raise ValueError('Explicit typed identity rule required')
        if path not in fields:
            if rule['required']:raise ValueError('Required identity field is absent: '+path)
            continue
        a,b=fields[path],expected[rule['expected']]
        if rule['numeric']:
            try:equal=type(a)in(int,float)and type(b)in(int,float)and math.isfinite(a)and math.isfinite(b)and a==b
            except OverflowError:equal=False
            if not equal:
                raise ValueError('Recorded numeric identity differs: '+path)
        elif type(a)is not type(b)or a!=b:raise ValueError('Recorded identity differs: '+path)
    return True
