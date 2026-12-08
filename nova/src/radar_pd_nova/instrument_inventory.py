"""User-facing inventory of inspected GSAS-II profile keys.

The inventory reports what is recorded and what RADAR-PD can release; it does
not enable a native refinement or establish a calibrated instrument profile.
"""
import math

from gpx_recipe.tof_profile import capability_records

_CW={'U':('Gaussian variance coefficient for tan²θ','centidegree²'),
     'V':('Gaussian variance coefficient for tanθ','centidegree²'),
     'W':('Constant Gaussian variance coefficient','centidegree²'),
     'X':('Lorentzian width coefficient for 1/cosθ','centidegree'),
     'Y':('Lorentzian width coefficient for tanθ','centidegree'),
     'Z':('Constant Lorentzian width coefficient','centidegree'),
     'SH/L':('Axial-divergence profile parameter','dimensionless')}
_PINK=('alpha-0','alpha-1','beta-0','beta-1')
_HELD=('difC','difA','difB','Zero','alpha','beta-0','beta-1','beta-q',
       'U','V','W','SH/L','alpha-0','alpha-1')


def profile_inventory(histogram):
    """Describe exact keys from one inspected histogram, never aliases."""
    inst=histogram.get('instrument') or {}
    if not isinstance(inst,dict):inst={}
    kind=inst.get('Type')
    if isinstance(kind,str) and kind in {'PNC','PXC','PNA','PXA','PNB','PXB'}:
        rows=[]
        for key,(meaning,unit) in _CW.items():
            if key=='SH/L' and kind.endswith('B'):continue
            value=inst.get(key);present=key in inst
            valid=type(value) in (int,float) and math.isfinite(value)
            status=('Not present' if not present else 'Present but nonnumeric or nonfinite' if not valid
                    else f'Present; {kind} profile refinement is not yet supported by this recipe')
            rows.append(dict(native_key=key,value=str(value) if valid else 'Not present' if not present else 'Invalid',
                status=status,meaning=f'{meaning} ({unit}, native GSAS-II units).'))
        if kind.endswith(('A','B')):
            for key in _PINK:
                value=inst.get(key);present=key in inst
                valid=type(value) in (int,float) and math.isfinite(value)
                status=('Not present' if not present else 'Present but nonnumeric or nonfinite' if not valid
                        else f'Present; {kind} profile refinement is not yet supported by this recipe')
                rows.append(dict(native_key=key,value=str(value) if valid else 'Not present' if not present else 'Invalid',
                    status=status,meaning='Pink-beam asymmetry coefficient (native GSAS-II units).'))
        for key in ('Lam','Lam1','Lam2','I(L2)/I(L1)','Zero','Polariz.','Azimuth'):
            if key in inst:
                rows.append(dict(native_key=key,value=str(inst[key]),
                    status='Present; release not supported in this recipe',meaning=''))
        return rows
    rows=[]
    for record in capability_records(histogram):
        rows.append(dict(native_key=record['native_key'],value=str(record['value']) if record['present'] else 'Not present',
            status=('Available for recipe review' if record['can_refine'] else
                    'Present; release not available for this profile' if record['present'] else 'Not present'),meaning=''))
    for key in _HELD:
        if key in inst:
            rows.append(dict(native_key=key,value=str(inst[key]),status='Present; release not supported in this recipe',meaning=''))
    return rows
