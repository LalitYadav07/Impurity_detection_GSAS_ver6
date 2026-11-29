"""Portable native-state identity for the isolated research adapter.

Compatibility copy of the existing state_digest wire algorithm; this keeps
research foundations independent of unshipped Seitz reconstruction code.
"""
import hashlib
import struct
import numpy as np

def state_digest(value):
    """Exact data identity, including masks/dtypes, without pickle aliases."""
    h=hashlib.sha256();active=set()
    def put(tag,data=b''):h.update(tag);h.update(struct.pack('>Q',len(data)));h.update(data)
    def visit(x,depth=0):
        if depth>64:raise ValueError('Native state exceeds depth bound')
        if isinstance(x,np.generic):return visit(x.item(),depth+1)
        if x is None:put(b'N');return
        if isinstance(x,bool):put(b'B',bytes([x]));return
        if isinstance(x,int):put(b'I',str(x).encode());return
        if isinstance(x,float):put(b'F',struct.pack('>d',x));return
        if isinstance(x,str):put(b'S',x.encode());return
        if isinstance(x,bytes):put(b'Y',x);return
        ident=id(x)
        if ident in active:raise ValueError('Cyclic native state')
        active.add(ident)
        try:
            if isinstance(x,np.ndarray):
                a=np.asarray(np.ma.getdata(x))
                if a.dtype.hasobject or a.dtype.fields:raise ValueError('Unsupported native array dtype')
                put(b'A');visit(a.dtype.str,depth+1);visit(a.shape,depth+1)
                put(b'V',np.ascontiguousarray(a).tobytes());put(b'M',np.ascontiguousarray(np.ma.getmaskarray(x),dtype=bool).tobytes())
            elif isinstance(x,dict):
                put(b'D');visit(len(x),depth+1)
                # G2VarObj hashes depend on GSAS-II's current global index
                # tables. A saved dictionary can still own those keys after
                # another project replaces the tables, while x[key] fails.
                # Iterate stored entries without hashing a key again.
                for key,item in sorted(x.items(),key=lambda pair:state_digest(pair[0])):
                    visit(key,depth+1);visit(item,depth+1)
            elif isinstance(x,(list,tuple)):
                put(b'L');visit(len(x),depth+1)
                for item in x:visit(item,depth+1)
            elif type(x).__name__=='G2VarObj'and type(x).__module__.split('.')[-1]=='GSASIIobj':
                put(b'G2VarObj');visit(vars(x),depth+1)
            else:raise ValueError('Unsupported native state type: '+type(x).__name__)
        finally:active.remove(ident)
    visit(value);return h.hexdigest()
