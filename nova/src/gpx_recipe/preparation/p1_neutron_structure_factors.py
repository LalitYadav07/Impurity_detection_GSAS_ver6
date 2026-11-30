"""Research-only fixed-cell P1 nuclear PNC/PNT structure factors.

The native BLtable base length and BlenResCW/BlenResTOF real and imaginary
terms must be captured separately, with their isotope/wavelength provenance.
No term is inferred, interpolated, converted from fm, or omitted here. In
particular the pinned getBLvalues key-dependent rule is not reinterpreted.
This module preserves StructureFactor2's *four* powder squares; it is not a
single complex-amplitude modulus. It neither computes magnetic scattering nor
profiles, and it is not enabled by production dispatch. Finite negative
Uiso/Uij inputs follow the native exponential clamp; these consistency guards
do not certify physical ADP validity.

A context fixes cell, reflection order, isotope table, wavelength(s), all
scattering terms, occupancy and Uiso/Uij. Only fractional positions may vary.
Passing synthetic inputs verifies the algebra, not native fidelity. Actual
capture ownership and native/profile comparisons remain separate admissions.
"""
from dataclasses import dataclass
import json
import numpy as np

from .p1_batched_structure_factors import _array, _scalar, _digest

SCHEMA = 'radar-P1-neutron-structure-factors/research-v1'
NATIVE_FUNCTION_SHA256 = '3bb98a0432d6c55e3f5fb7675ec0ad27d977c63b2f0640829e9ece2a6cd32854'
GET_BLVALUES_SHA256 = '77979846fbb83e78b9374c6a44afdd6cb7c942440af81918a63e5b539c0315d3'
RESONANCE_SHA256 = {
    'PNC': 'a078982bb429e592675b1327ff2171651b32208469a5d0b6427473092f5e8f9d',
    'PNT': '65d53679ed6577f0411901177685532802abceffe54e0fae589425318da9ba81',
}
UNITS = dict(position='fractional', dspacing='angstrom', wavelength='angstrom',
    reciprocal_metric='angstrom^-2', uiso='angstrom^2', uij='angstrom^2',
    scattering_length='GSAS-II-BLtable-native')
OPERATIONS = [dict(rotation=[[1,0,0],[0,1,0],[0,0,1]], translation=[0,0,0])]
WORKSPACE_BYTES = 256*1024**2
OUTPUT_BYTES = 256*1024**2


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and not set(value)-set('0123456789abcdef')


def scattering_identity(*, histogram_type, isotope_table_sha256, wavelengths,
        coherent_lengths, real_corrections, imaginary_lengths):
    """Bind an externally captured scattering packet; this is not a capture."""
    metadata = dict(histogram_type=histogram_type, isotope_table_sha256=isotope_table_sha256,
                    units=UNITS['scattering_length'])
    arrays = [('wavelengths', wavelengths), ('coherent_lengths', coherent_lengths),
              ('real_corrections', real_corrections), ('imaginary_lengths', imaginary_lengths)]
    for _, a in arrays:
        if (not isinstance(a, np.ndarray) or np.ma.isMaskedArray(a)
                or a.dtype != np.float64 or not np.isfinite(a).all()):
            raise ValueError('Explicit finite float64 captured scattering arrays required')
    if histogram_type not in RESONANCE_SHA256 or not _sha(isotope_table_sha256):
        raise ValueError('Explicit neutron probe and isotope-table identity required')
    return _digest(arrays, metadata)


@dataclass(frozen=True)
class Context:
    hkl: np.ndarray
    sq: np.ndarray
    metric: np.ndarray
    site_elements: np.ndarray
    weights: np.ndarray
    uiso: np.ndarray
    bij: np.ndarray
    wavelengths: np.ndarray
    coherent_lengths: np.ndarray
    real_corrections: np.ndarray
    imaginary_lengths: np.ndarray
    bab_a: float
    bab_u: float
    identity: str
    metadata_json: bytes


_ARRAYS = ('hkl','sq','metric','site_elements','weights','uiso','bij','wavelengths',
           'coherent_lengths','real_corrections','imaginary_lengths')


def _contract(contract):
    required = {'histogram_type','space_group','operations','inversion',
        'spherical_harmonics_empty','magnetic','native_function_sha256',
        'get_blvalues_sha256','resonance_function_sha256','source_binding_sha256',
        'isotope_table_sha256','scattering_capture_sha256','scattering_inputs_sha256',
        'units','thermal_model'}
    if not isinstance(contract, dict) or set(contract) != required:
        raise ValueError('Complete explicit neutron capture contract required')
    kind = contract['histogram_type']
    if (kind not in RESONANCE_SHA256 or contract['space_group'] != 'P 1'
            or contract['operations'] != OPERATIONS or contract['inversion'] is not False
            or contract['spherical_harmonics_empty'] is not True or contract['magnetic'] is not False
            or contract['native_function_sha256'] != NATIVE_FUNCTION_SHA256
            or contract['get_blvalues_sha256'] != GET_BLVALUES_SHA256
            or contract['resonance_function_sha256'] != RESONANCE_SHA256[kind]
            or contract['units'] != UNITS
            or contract['thermal_model'] != 'GSAS-II-Uiso-plus-Uij'
            or any(not _sha(contract[k]) for k in ('source_binding_sha256','isotope_table_sha256',
                'scattering_capture_sha256','scattering_inputs_sha256'))):
        raise ValueError('Pinned fixed-cell P1 nuclear PNC/PNT contract required')
    return kind


def prepare(*, hkl, dspacing, reciprocal_metric, site_elements, multiplicities,
        occupancies, uiso, uij, wavelengths, coherent_lengths, real_corrections,
        imaginary_lengths, bab_a, bab_u, contract):
    """Freeze a complete native-derived packet, never filling missing terms.

    PNC: wavelength shape(1), correction/imaginary shape(elements,).
    PNT: wavelength shape(reflections), correction/imaginary shape(reflections,elements).
    Base coherent length always has shape(elements,). Values remain in native
    BLtable units. Resonance arrays must include native zero terms explicitly.
    """
    kind = _contract(contract)
    hs, es, bs = np.shape(hkl), np.shape(site_elements), np.shape(coherent_lengths)
    if len(hs) != 2 or hs[1] != 3 or len(es) != 1 or len(bs) != 1:
        raise ValueError('Explicit reflection/site/element dimensions required')
    nr, na, ne = hs[0], es[0], bs[0]
    if not 1 <= nr <= 2_000_000 or not 1 <= na <= 4096 or not 1 <= ne <= 128:
        raise ValueError('Neutron context dimensions exceed bounds')
    if nr*ne*16 > WORKSPACE_BYTES:
        raise ValueError('Captured scattering terms exceed context byte bound')
    h = _array(hkl,(nr,3),'HKL');d = _array(dspacing,(nr,),'d spacing')
    g = _array(reciprocal_metric,(3,3),'reciprocal metric')
    ix = _array(site_elements,(na,),'site-element indices',integer=True)
    mult = _array(multiplicities,(na,),'multiplicities')
    occ = _array(occupancies,(na,),'occupancies')
    ui = _array(uiso,(na,),'Uiso');uj = _array(uij,(na,6),'Uij')
    wave = _array(wavelengths,(1,) if kind == 'PNC' else (nr,),'wavelengths')
    base = _array(coherent_lengths,(ne,),'native base coherent lengths')
    shape = (ne,) if kind == 'PNC' else (nr,ne)
    fp = _array(real_corrections,shape,'native real corrections')
    fpp = _array(imaginary_lengths,shape,'native imaginary lengths')
    a,b = _scalar(bab_a,'BabA'),_scalar(bab_u,'BabU')
    if (not np.array_equal(g,g.T) or np.linalg.eigvalsh(g).min() <= 0
            or np.any(d <= 0) or np.any(wave <= 0) or np.any(ix < 0) or np.any(ix >= ne)
            or np.any(mult != 1.) or np.any(occ < 0) or np.any(occ > 1) or b < 0
            or np.any(h != np.rint(h)) or np.any(np.all(h == 0,axis=1))):
        raise ValueError('Invalid fixed-cell P1 neutron fields')
    if not np.allclose(1/d**2,np.einsum('hi,ij,hj->h',h,g,h),rtol=2e-12,atol=1e-14):
        raise ValueError('Reflection d spacings do not match fixed metric')
    captured = scattering_identity(histogram_type=kind,
        isotope_table_sha256=contract['isotope_table_sha256'], wavelengths=wave,
        coherent_lengths=base, real_corrections=fp, imaginary_lengths=fpp)
    if captured != contract['scattering_inputs_sha256']:
        raise ValueError('Captured wavelength/isotope/scattering packet changed')
    sq = _array(1/(2*d)**2,(nr,),'SQ')
    weights = _array(mult*np.where(occ,occ,1e-8),(na,),'native occupancy weights')
    tensor = np.empty((na,3,3),np.float64)
    tensor[:,0,0],tensor[:,1,1],tensor[:,2,2] = uj[:,0],uj[:,1],uj[:,2]
    tensor[:,0,1]=tensor[:,1,0]=uj[:,3]
    tensor[:,0,2]=tensor[:,2,0]=uj[:,4]
    tensor[:,1,2]=tensor[:,2,1]=uj[:,5]
    ast = np.sqrt(np.diag(g))
    bij = _array(2*np.pi**2*np.multiply.outer(ast,ast)*tensor,(na,3,3),'anisotropic exponent tensor')
    arrays = dict(hkl=h,sq=sq,metric=g,site_elements=ix,weights=weights,uiso=ui,bij=bij,
        wavelengths=wave,coherent_lengths=base,real_corrections=fp,imaginary_lengths=fpp)
    meta = dict(schema=SCHEMA,contract=contract,bab_a=a,bab_u=b)
    identity = _digest(list(arrays.items()),meta)
    return Context(**arrays,bab_a=a,bab_u=b,identity=identity,
        metadata_json=json.dumps(meta,sort_keys=True,separators=(',',':'),allow_nan=False).encode())


def _check(context):
    if type(context) is not Context or not isinstance(context.metadata_json,bytes) or len(context.metadata_json)>65536:
        raise ValueError('Immutable bounded neutron context required')
    meta = json.loads(context.metadata_json)
    if set(meta) != {'schema','contract','bab_a','bab_u'} or meta['schema'] != SCHEMA:
        raise ValueError('Neutron context metadata changed')
    kind = _contract(meta['contract'])
    arrays = [(name,getattr(context,name)) for name in _ARRAYS]
    for name,v in arrays:
        if (not isinstance(v,np.ndarray) or np.ma.isMaskedArray(v) or v.flags.writeable
                or v.dtype != (np.int64 if name == 'site_elements' else np.float64)):
            raise ValueError('Immutable exact neutron arrays required')
    if (meta['bab_a'] != context.bab_a or meta['bab_u'] != context.bab_u
            or _digest(arrays,meta) != context.identity):
        raise ValueError('Neutron numeric/source identity changed')
    return kind


def evaluate(context, positions, *, chunk_size=1024, workspace_bytes=WORKSPACE_BYTES):
    """Compute only nuclear F²/phase; no native/profile/absorption evaluation."""
    kind = _check(context)
    na,nr = len(context.site_elements),len(context.hkl)
    if np.ma.isMaskedArray(positions):
        raise ValueError('Unmasked fractional position batch required')
    xyz = np.asarray(positions)
    if (xyz.dtype != np.float64 or xyz.ndim != 3 or xyz.shape[1:] != (na,3)
            or not 1 <= len(xyz) <= 32 or not np.isfinite(xyz).all()
            or type(chunk_size) is not int or not 1 <= chunk_size <= 65536
            or type(workspace_bytes) is not int or not 1 <= workspace_bytes <= 2*1024**3):
        raise ValueError('Bounded float64 fractional position batch required')
    ns = len(xyz)
    if ns*nr*16 > OUTPUT_BYTES:
        raise ValueError('Neutron output byte bound exceeded')
    block = min(chunk_size,nr,workspace_bytes//(20*8*na*(ns+1)))
    if block < 1:
        raise ValueError('Workspace is too small for one reflection')
    f2 = np.empty((ns,nr),np.float64);angle = np.empty_like(f2)
    ix = context.site_elements
    for start in range(0,nr,block):
        stop = min(start+block,nr);h = context.hkl[start:stop]
        factor = 4*context.sq[start:stop]*(2*np.pi**2)
        iso = -factor[:,None]*context.uiso[None,:]
        ani = -np.einsum('hi,aij,hj->ha',h,context.bij,h,optimize=False)
        thermal = np.exp(np.where(iso<1.,iso,0.))*np.exp(np.where(ani<1.,ani,0.))
        thermal *= context.weights[None,:]
        if kind == 'PNC':
            fp = context.real_corrections[None,ix]
            fpp = context.imaginary_lengths[None,ix]
        else:
            fp = context.real_corrections[start:stop][:,ix]
            fpp = context.imaginary_lengths[start:stop][:,ix]
        bab = context.bab_a*np.exp(-context.bab_u*factor)
        real = (context.coherent_lengths[None,ix]+fp-bab[:,None])*thermal
        imag = fpp*thermal
        phase = 2*np.pi*np.einsum('hi,sai->sha',h,xyz,optimize=False)
        cosine,sine = np.cos(phase),np.sin(phase)
        ac = (real[None,:,:]*cosine).sum(-1)
        ai = -(imag[None,:,:]*sine).sum(-1)
        bc = (real[None,:,:]*sine).sum(-1)
        bi = (imag[None,:,:]*cosine).sum(-1)
        f2[:,start:stop] = (ac**2+ai**2)+(bc**2+bi**2)
        angle[:,start:stop] = np.rad2deg(np.arctan2(bc,ac))
    if not np.isfinite(f2).all() or not np.isfinite(angle).all():
        raise ValueError('Nonfinite neutron result')
    _check(context)
    return dict(schema=SCHEMA,histogram_type=kind,f2=f2,phase_degrees=angle,
        context_identity=context.identity,states=ns,reflections=nr,chunk_size=block,
        native_calls=0,native_equivalence_qualified=False,
        scope='Fixed-cell nuclear P1 F2 only; captured native units/terms; no production dispatch')
