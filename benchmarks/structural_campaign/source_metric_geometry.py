"""Minimal exact source/metric parsing closure extracted from research base7d6.

No model builder, native API, feature pipeline or filesystem reader is imported.
The accompanying manifest records every original function and the sole symbol
rename used to distinguish operation dictionaries from CIF expressions.
"""
from fractions import Fraction
from fractions import Fraction as F
from functools import lru_cache
from types import SimpleNamespace
import hashlib,json,math,re,shlex
import numpy as np
from .source_rational import parse as _bounded_q
MAX_SITES=64

def rational(value):
    """Recover bounded rational values from legacy JSON floating matrices."""
    if isinstance(value, bool):
        raise ValueError("Boolean is not a crystallographic number")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Nonfinite crystallographic number")
        recovered = Fraction(value).limit_denominator(96)
        if abs(float(recovered) - value) > 1e-12:
            raise ValueError("Float is not within 1e-12 of a rational denominator <=96")
        return recovered
    try:
        return Fraction(value)
    except (ValueError, TypeError, ZeroDivisionError) as exc:
        raise ValueError("Invalid crystallographic rational") from exc

def matrix(values):
    if len(values) != 3 or any(len(row) != 3 for row in values):
        raise ValueError("Expected a 3x3 matrix")
    return tuple(tuple(rational(v) for v in row) for row in values)

def vector(values):
    if len(values) != 3:
        raise ValueError("Expected a three-component vector")
    return tuple(rational(v) for v in values)

def determinant(values):
    a = matrix(values)
    return (a[0][0] * (a[1][1]*a[2][2] - a[1][2]*a[2][1])
            - a[0][1] * (a[1][0]*a[2][2] - a[1][2]*a[2][0])
            + a[0][2] * (a[1][0]*a[2][1] - a[1][1]*a[2][0]))

def transpose(values):
    a = matrix(values)
    return tuple(tuple(a[j][i] for j in range(3)) for i in range(3))

def multiply(left, right):
    a, b = matrix(left), matrix(right)
    return tuple(tuple(sum(a[i][k]*b[k][j] for k in range(3))
                       for j in range(3)) for i in range(3))

def matvec(values, coordinates):
    a, x = matrix(values), vector(coordinates)
    return tuple(sum(a[i][j]*x[j] for j in range(3)) for i in range(3))

def _q(value):
    if isinstance(value, bool) or not isinstance(value, (int, str, Fraction)):
        raise ValueError("Exact integer/rational strings required; do not round floating native maps")
    try:
        result = Fraction(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("Invalid exact rational") from exc
    if result.denominator > 10**9 or abs(result.numerator) > 10**15:
        raise ValueError("Exact coefficient exceeds the bounded rational representation")
    return result

def _matrix(value, rows=3, columns=3):
    if not isinstance(value, (tuple, list)) or len(value) != rows:
        raise ValueError("Exact matrix has the wrong row count")
    if any(not isinstance(row, (tuple, list)) or len(row) != columns for row in value):
        raise ValueError("Exact matrix has the wrong column count")
    return tuple(tuple(_q(x) for x in row) for row in value)

def _transpose(a):
    return tuple(tuple(row[i] for row in a) for i in range(len(a[0])))

def _multiply(a, b):
    return tuple(tuple(sum((a[i][k] * b[k][j] for k in range(len(b))), Fraction(0))
                       for j in range(len(b[0]))) for i in range(len(a)))

def _det(a):
    return (a[0][0] * (a[1][1]*a[2][2] - a[1][2]*a[2][1])
            - a[0][1] * (a[1][0]*a[2][2] - a[1][2]*a[2][0])
            + a[0][2] * (a[1][0]*a[2][1] - a[1][1]*a[2][0]))

def _group_operation(value):
    if not isinstance(value, dict) or set(value) != {"rotation", "translation"}:
        raise ValueError("An exact operation contains only rotation and translation")
    r = _matrix(value["rotation"])
    if any(x.denominator != 1 for row in r for x in row) or abs(_det(r)) != 1:
        raise ValueError("An input-cell crystallographic rotation must be integral and unimodular")
    t = _matrix([value["translation"]], 1, 3)[0]
    return r, tuple(x % 1 for x in t)

def _operations(values):
    if not isinstance(values, (tuple, list)) or not 1 <= len(values) <= 192:
        raise ValueError("Supply a bounded complete captured subgroup operation list")
    ops = tuple(_group_operation(x) for x in values)
    return _closed_operations(ops)

@lru_cache(maxsize=64)
def _closed_operations(ops):
    """Reuse closure for the exact immutable tuple, retaining caller order.

    Parsing and operation-count limits run before cache lookup. Distinct
    orders have distinct entries, and an invalid inventory never populates
    the cache. No site mapping, matrix rank or numeric field is cached here.
    """
    if len(set(ops)) != len(ops):
        raise ValueError("Duplicate input-cell operation")
    identity = _matrix([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    if (identity, (Fraction(0),)*3) not in ops:
        raise ValueError("Captured operation group has no identity")
    inventory = set(ops)
    reached = {(identity, (Fraction(0),)*3)}
    generators = []
    # Integral rotations act on translations modulo the input-cell lattice.
    # Closure under right multiplication by generators therefore proves full
    # closure: every element is a generator word. Add an unreached operation
    # until the complete supplied inventory has been generated. This checks
    # exactly the same group law as all pairs, without N-squared products.
    for generator in ops:
        if generator in reached:
            continue
        generators.append(generator)
        queue = list(reached)
        for r, t in queue:
            for s, u in generators:
                ru = tuple(sum((r[i][j]*u[j] for j in range(3)), Fraction(0)) for i in range(3))
                composed = _multiply(r, s), tuple((ru[i]+t[i]) % 1 for i in range(3))
                if composed not in inventory:
                    raise ValueError("Captured operation inventory is not closed in this input cell")
                if composed not in reached:
                    reached.add(composed)
                    queue.append(composed)
    if reached != inventory:
        raise ValueError("Captured operation generators did not reach the complete inventory")
    return ops

def _operation(text):
    # Both cases occur in retained CIFs (including the Ru R-3m starter).
    # Normalize only coordinate-variable spelling, never rewrite source bytes.
    text=text.translate(str.maketrans({'X':'x','Y':'y','Z':'z'}))
    rows=[];shift=[]
    for component in text.replace(' ','').split(','):
        terms=re.findall(r'[+-]?(?:[xyz]|\d+(?:/\d+)?)',component)
        if ''.join(terms)!=component:raise ValueError('Unsupported exact source operation')
        row=[F(0)]*3;t=F(0)
        for term in terms:
            sign=-1 if term.startswith('-') else 1;term=term.lstrip('+-')
            if term in 'xyz' and len(term)==1:row['xyz'.index(term)]+=sign
            else:t+=sign*F(term)
        rows.append(row);shift.append(t)
    if len(rows)!=3:raise ValueError('Source operation needs three coordinates')
    return tuple(map(tuple,rows)),tuple(shift)

def loop(text,first):
    lines=text.splitlines();indices=[i for i,s in enumerate(lines)if s.strip()==first]
    if len(indices)!=1:raise ValueError('Unique known-source loop required: '+first)
    i=indices[0];tags=[]
    while i<len(lines)and lines[i].strip().startswith('_'):
        tag=lines[i].strip()
        if len(tag.split())!=1:raise ValueError('Unexpected loop declaration')
        tags.append(tag);i+=1
    data=[]
    for s in lines[i:]:
        if s.strip().startswith(('_','loop_','data_')):break
        if s.lstrip().startswith(';'):raise ValueError('Multiline values outside known-source scope')
        data.extend(shlex.split(s,comments=True,posix=True))
    if not data or len(data)%len(tags):raise ValueError('Incomplete known-source loop')
    return [dict(zip(tags,data[j:j+len(tags)]))for j in range(0,len(data),len(tags))]

def scalar(text,tag):
    values=[shlex.split(s,comments=True,posix=True)for s in text.splitlines()if s.startswith(tag+' ')]
    if len(values)!=1 or len(values[0])!=2:raise ValueError('One known-source scalar required')
    return values[0][1]

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def strings(v):return [strings(x)for x in v]if isinstance(v,(tuple,list))else str(v)

def mod(v):return tuple(x%1 for x in v)

def q(v):
    """Retain the bounded rational contract for symmetry and transforms."""
    return _bounded_q(v,10**10,None)

def source_q(v):
    """Preserve full-precision source scalars without rounding or snapping.

    Decimal coordinates exported from GPX commonly exceed ten denominator
    digits. Their exact source representation has a separate finite bit budget;
    this does not relax the symmetry/propagation-vector rational contract.
    """
    return _bounded_q(v,10**24,128)

def read_cif(raw):
    if not isinstance(raw,bytes)or not 0<len(raw)<=256*1024:raise ValueError('Bounded CIF bytes required')
    s=raw.decode('utf-8')
    if len(re.findall(r'^data_',s,re.M))!=1:raise ValueError('Exactly one CIF block required')
    return s

def scalars(s,names,required=True):
    values=[]
    for n in names:
        if re.search(r'^'+re.escape(n)+r'\s',s,re.M):values.append(text.scalar(s,n))
    if not values:
        if required:raise ValueError('Missing explicit CIF field: '+names[0])
        return None
    if len(set(values))!=1:raise ValueError('Conflicting CIF aliases')
    return values[0]

def operations(s):
    inventories=[]
    for name in ('_space_group_symop_operation_xyz','_symmetry_equiv_pos_as_xyz'):
        if not re.search(r'^\s*'+name+r'\s*$',s,re.M):continue
        # Preserve the first loop header, which may be an operation ID.
        lines=s.splitlines();i=next(i for i,l in enumerate(lines)if l.strip()==name)
        while i>0 and lines[i-1].strip().startswith('_'):i-=1
        inventories.append(tuple(_operation(r[name])for r in text.loop(s,lines[i].strip())))
    if not inventories or any(set(v)!=set(inventories[0])for v in inventories):raise ValueError('Complete consistent source operation loop required')
    result=[{'rotation':strings(r),'translation':strings(t)}for r,t in inventories[0]]
    inv._operations(result)
    return result

def parent(raw,expected_sha256):
    if hashlib.sha256(raw).hexdigest()!=expected_sha256:raise ValueError('Parent bytes changed')
    s=read_cif(raw);ops=operations(s);atoms=text.loop(s,'_atom_site_label');sites=[]
    labels=set()
    for row in atoms:
        label=row['_atom_site_label'];symbol=row['_atom_site_type_symbol']
        if (label in labels or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,63}',label)
                or not re.fullmatch(r'[A-Z][a-z]?(?:[0-9]+[+-]|[+-][0-9]+)?',symbol)):
            raise ValueError('Unique literal source atom labels/species required')
        labels.add(label);x=tuple(source_q(row['_atom_site_fract_'+a])for a in 'xyz');occ=source_q(row['_atom_site_occupancy'])
        if not 0<occ<=1:raise ValueError('Positive source occupancy required')
        thermal=[(k,row[k])for k in ('_atom_site_U_iso_or_equiv','_atom_site_B_iso_or_equiv')if k in row]
        if not thermal or row.get('_atom_site_adp_type','Uiso')not in ('Uiso','Biso'):raise ValueError('Explicit isotropic ADP only')
        u=[float(source_q(v))/(8*math.pi**2 if '_B_'in k else 1.)for k,v in thermal]
        if any(not math.isfinite(v)or v<0 for v in u)or any(not math.isclose(v,u[0],rel_tol=1e-10,abs_tol=1e-12)for v in u):raise ValueError('Consistent nonnegative isotropic ADP required')
        mult=[q(row[k])for k in ('_atom_site_symmetry_multiplicity','_atom_site_site_symmetry_multiplicity')if k in row]
        orbit={mod(tuple(a+b for a,b in zip(matvec(r,x),t)))for r,t in inv._operations(ops)}
        if any(v!=len(orbit)for v in mult):raise ValueError('Parent site orbit differs from printed multiplicity')
        sites.append({'label':label,'species':symbol,'position':strings(x),'occupancy':str(occ),'uiso':u[0],
            'thermal_source':dict(thermal),'multiplicity':len(orbit)})
    if not sites or sum(x['multiplicity']for x in sites)>MAX_SITES:raise ValueError('Parent atom bound exceeded')
    cell=[float(source_q(scalars(s,('_cell_length_'+a,))))for a in 'abc']+[float(source_q(scalars(s,('_cell_angle_'+a,))))for a in ('alpha','beta','gamma')]
    return {'sha256':expected_sha256,'operations':ops,'sites':sites,'cell':cell}

def lattice(cell):
    a,b,c,alpha,beta,gamma=map(float,cell)
    if any(not math.isfinite(v)for v in cell)or min(a,b,c)<=0 or not all(0<x<180 for x in (alpha,beta,gamma)):raise ValueError('Finite positive source cell required')
    ca,cb,cg=[0. if x==90 else math.cos(math.radians(x))for x in (alpha,beta,gamma)]
    sg=math.sqrt(1-cg*cg);z=1-cb*cb-((ca-cb*cg)/sg)**2
    if z<=0:raise ValueError('Positive definite source metric required')
    return np.array([[a,0.,0.],[b*cg,b*sg,0.],[c*cb,c*(ca-cb*cg)/sg,c*math.sqrt(z)]])

# Match the two narrow namespaces used by the original parser functions.
inv=SimpleNamespace(_operations=_operations)
text=SimpleNamespace(loop=loop,scalar=scalar)
