"""Direct GSAS-II reduced-profile evaluator; no observation likelihood here.
Adapted from the independently checked local native objective. It retains the
native constraint maps and separates TOF profiles from count statistics.
"""
import io
import hashlib
import pickle
import numpy as np
from .native_peak_memo import MAXIMUM_ENTRIES as DENSE_TOF_REFLECTIONS
_active=None


def dense_tof_inventory(histograms, controls):
    """Select an observed computational workload, never a scientific model.

    Large TOF inventories can reuse many exact compiled peak arguments within
    a single changing-cell profile. Smaller changing-geometry portfolios were
    slower with memo bookkeeping. Inspect the actual native reflection lists,
    rather than a compound name, mode count, visible host CPUs or uploaded flag.
    Mixed/unsupported contexts keep the original changing-geometry policy.
    The memo's existing per-driver cost probe remains active after selection.
    """
    if not isinstance(histograms,dict) or not isinstance(controls,dict):
        return False
    dense=False;found=False
    for name,histogram in histograms.items():
        if not isinstance(name,str) or not name.startswith('PWDR'):continue
        found=True
        if (not isinstance(histogram,dict) or 'hId' not in histogram
                or controls.get(f":{histogram['hId']}:histType")!='PNT'):
            return False
        reflections=histogram.get('Reflection Lists')
        if not isinstance(reflections,dict):return False
        count=0
        for row in reflections.values():
            values=row.get('RefList') if isinstance(row,dict) else None
            if not isinstance(values,np.ndarray) or values.ndim!=2:return False
            count+=len(values)
        dense |= count>=DENSE_TOF_REFLECTIONS
    return found and dense


def constraint_state_signature(maps):
    """Detect both reset containers and in-place edits of native global maps.

    These are trusted in-process objects, serialized only for hashing, never
    unpickled. Native Dict2Map reads these structures without changing them.
    A separate direct GSAS-II calculation can reset them without constructing
    another NativeReducedProfile, so adapter identity alone is insufficient.
    """
    names=('dependentParmList','indParmList','arrayList','invarrayList',
           'offsetDict','holdParmList','holdParmType')
    state=tuple((name,id(getattr(maps,name,None)),getattr(maps,name,None)) for name in names)
    return hashlib.sha256(pickle.dumps(state,protocol=5)).digest()


class NativeReducedProfile:
    def __init__(self, filename, *, refresh_cell_reflections=False, peak_memo_bytes=None,
                 complete_background_derivatives=False):
        numerical_cell=False
        global _active
        from GSASII import GSASIIstrMain as main, GSASIIstrIO as stio
        from GSASII import GSASIIstrMath as math, GSASIImapvars as maps
        from GSASII import GSASIImpsubs as mp, GSASIIlattice as lattice
        from .gpx_index import install_fresh_gpx_index
        install_fresh_gpx_index()
        self.math, self.maps, self.lattice = math, maps, lattice
        self._profile_driver = math.getPowderProfile
        self.stio = stio
        self.refresh_cell_reflections = bool(refresh_cell_reflections)
        self.complete_background_derivatives=bool(complete_background_derivatives)
        self.filename = str(filename)
        _active = self
        mp.InitMP(); main.ptx.pyqlmninit(); maps.InitVars()
        log = io.StringIO()
        controls = stio.GetControls(str(filename)); controls['newLeBail'] = False
        self.controls = dict(controls)
        histograms, phases = stio.GetUsedHistogramsAndPhases(str(filename))
        # Resolve GPX random IDs before interpreting user constraints. A GUI or
        # G2Project normally does this first; a fresh direct worker does not.
        constraints, fixed = stio.ReadConstraints(str(filename))
        restraints = stio.GetRestraints(str(filename))
        rigid = stio.GetRigidBodies(str(filename))
        rbids = rigid.get('RBIds', {'Vector': [], 'Residue': []})
        rbvary, rbparm = stio.GetRigidBodyModels(rigid, pFile=log)
        phase_data = stio.GetPhaseData(phases, restraints, rbids, pFile=log)
        natoms, indices, pvary, pparm, self.pawley, ff, ef, orb, bl, mf, maxwave = phase_data
        self.controls.update(atomIndx=indices, Natoms=natoms, FFtables=ff,
                             EFtables=ef, ORBtables=orb, BLtables=bl,
                             MFtables=mf, maxSSwave=maxwave)
        hvary, hparm, extra = stio.GetHistogramPhaseData(phases, histograms,
                                                       Controls=self.controls, pFile=log)
        tc, tf = stio.makeTwinFrConstr(phases, histograms, hvary)
        constraints += tc; fixed += tf; self.controls.update(extra)
        dvary, dparm, self.histdict, extra = stio.GetHistogramData(histograms, pFile=log)
        self.controls.update(extra)
        self.vary = rbvary + pvary + hvary + dvary
        self.parms = dict(rbparm, **pparm); self.parms.update(hparm); self.parms.update(dparm)
        stio.GetFprime(self.controls, histograms)
        message = maps.EvaluateMultipliers(constraints, self.parms)
        if message: raise ValueError(message)
        error, warning, _, _ = maps.GenerateConstraints(self.vary, constraints, fixed, self.parms)
        if error: raise ValueError(error)
        maps.normParms(self.parms); maps.Map2Dict(self.parms, self.vary); maps.Dict2Map(self.parms)
        self.histo_phases = [histograms, phases, restraints, rigid]
        self._reflection_cell_keys = [f"{p['pId']}::A{i}" for p in phases.values() for i in range(6)]
        self._reflection_cell_signature = tuple(self.parms[k] for k in self._reflection_cell_keys)
        self.x0 = np.array([self.parms[k] for k in self.vary], float)
        self.numerical_cell = numerical_cell
        self.cell_indices = []
        cell_keys = [f"{p['pId']}::A{i}" for p in phases.values() for i in range(6)]
        base_cell = np.array([self.parms[k] for k in cell_keys])
        for j in range(len(self.vary)):
            trial = self.x0.copy(); trial[j] += 1e-5
            self.parms.update(zip(self.vary, trial)); maps.Dict2Map(self.parms)
            if np.max(abs(np.array([self.parms[k] for k in cell_keys])-base_cell))>1e-12:
                self.cell_indices.append(j)
        self.parms.update(zip(self.vary, self.x0)); maps.Dict2Map(self.parms)
        from .native_peak_memo import NativePeakMemo, MAXIMUM_BYTES, shared_native_peak_memo
        # A complete ordinary changing-cell portfolio measured slower with
        # memo bookkeeping, while a dense TOF portfolio measured faster with
        # all native controls retained. Select by actual native work, without
        # freezing any cell/profile freedom or changing the peak calculation.
        changing_profile=any(len(parts)==3 and parts[1]
            and parts[2]!='Scale' and not parts[2].startswith('Back;')
            for parts in (name.split(':',2) for name in self.vary))
        changing_geometry=bool(self.cell_indices or changing_profile)
        dense_tof=changing_geometry and peak_memo_bytes is None and dense_tof_inventory(histograms,self.controls)
        memo_bytes=(MAXIMUM_BYTES if not changing_geometry or dense_tof else 0) if peak_memo_bytes is None else peak_memo_bytes
        self.peak_memo_workload=('explicit native control' if peak_memo_bytes is not None else
            'fixed geometry' if not changing_geometry else
            'dense native TOF inventory' if dense_tof else 'ordinary variable cell/profile')
        self.peak_memo=(shared_native_peak_memo() if not changing_geometry and peak_memo_bytes is None
            else NativePeakMemo(memo_bytes,disabled_reason=(
            'variable-cell/profile workload uses original native rendering'
            if changing_geometry and peak_memo_bytes is None else 'disabled native reference')))
        from .native_axis_view import NativeUnmaskedAxisView
        # An unmasked axis can avoid the native loop's masked temporaries.
        # The peak memo supplies that view itself when it owns the driver.
        # Explicit zero-byte controls keep the untouched reference path.
        self.axis_view=NativeUnmaskedAxisView(changing_geometry and peak_memo_bytes is None)
        from .native_reflection_memo import NativeReflectionMemo
        self.reflection_memo=NativeReflectionMemo(enabled=bool(refresh_cell_reflections and peak_memo_bytes is None))
        self.numerical_indices = self.cell_indices.copy() if numerical_cell else []
        self.derivative_validation = None
        self.parts=[]; self.original_weights={}
        for name in sorted(histograms):
            if not name.startswith('PWDR'):raise ValueError('Powder histograms required')
            hist=histograms[name];hid=hist['hId'];prefix=f':{hid}:'
            if self.controls[prefix+'histType'][1:2]!='N':raise ValueError('Neutron profile required')
            x,y,w,*_=hist['Data'];self.original_weights[name]=np.asarray(np.ma.filled(w,0.),float).copy()
            self.original_weights[name][np.ma.getmaskarray(x)]=0.
            for lo,hi in self.controls.get(prefix+'Exclude',[]):
                self.original_weights[name][(np.asarray(x)>=lo)&(np.asarray(x)<=hi)]=0.
            limits=self.controls[prefix+'Limits'];sl=slice(np.searchsorted(x,limits[0]),np.searchsorted(x,limits[1])+1)
            w[:]=1.;self.controls[prefix+'wtFactor']=1.;self.parts.append((name,sl))
        self.counts=np.concatenate([histograms[n]['Data'][1][sl] for n,sl in self.parts])
        self.factor=np.ones(np.shape(self.counts), dtype=float)
        self._constraint_signature=constraint_state_signature(self.maps)
    def _check(self):
        if _active is not self:
            raise RuntimeError('Native global constraint state was replaced by another adapter')
        if constraint_state_signature(self.maps)!=self._constraint_signature:
            raise RuntimeError('Native global constraint maps changed outside this adapter; reconstruct it in an isolated worker')

    def _prepare_values(self, values):
        """Bind owned parameters and regenerate the native reflection inventory.

        Shared by full rendering and scalar-only proposal collection. This
        performs no likelihood, rendering, weight or observation update.
        """
        self._check(); values = np.asarray(values, float)
        if values.shape!=(len(self.vary),) or not np.isfinite(values).all():
            raise ValueError('A complete finite native parameter vector is required')
        # GSAS getPowderProfile evaluates structure factors before GetReflPos
        # updates the cached d spacings. When the cell changes, one-pass calls
        # otherwise use the preceding cell's d values for form factors/ADPs.
        # Synchronize the commensurate reflection cache before any intensity
        # calculation. Do not modify installed GSAS code.
        self.parms.update(zip(self.vary, values)); self.maps.Dict2Map(self.parms)
        histograms, phases = self.histo_phases[:2]
        signature = tuple(self.parms[k] for k in self._reflection_cell_keys)
        if self.refresh_cell_reflections and signature != self._reflection_cell_signature:
            for phase in phases.values():
                if phase['General'].get('Modulated') or phase['General'].get('doPawley'):
                    raise ValueError('Reflection refresh requires commensurate structural phases')
                if any(h.get('LeBail') for h in phase['Histograms'].values()):
                    raise ValueError('Reflection refresh does not support Le Bail intensities')
                a=[self.parms[f"{phase['pId']}::A{i}"] for i in range(6)]
                phase['General']['Cell'][1:]=list(self.lattice.A2cell(a))+[float(self.lattice.calc_V(a))]
            # Use the native generator, including its exact range/extinction
            # rules. A fixed list loses/adds edge reflections as the cell moves.
            with self.reflection_memo.evaluation(self.lattice,phases):
                self.stio.GetHistogramPhaseData(phases,histograms,Controls=self.controls,
                                                Print=False,pFile=io.StringIO(),resetRefList=True)
            self._reflection_cell_signature=signature
        # errRefine adds scalar summary entries to the histogram dictionary.
        for histogram_name, _ in self.parts:
            hist = histograms[histogram_name]
            for name, reflections in hist['Reflection Lists'].items():
                phase = phases[name]
                if phase['General'].get('Modulated', False):
                    raise ValueError('Modulated reflection synchronization is not implemented')
                prefix = f"{phase['pId']}::"; phfx = f"{phase['pId']}:{hist['hId']}:"
                correction = self.math.GetDij(phfx, phase['General']['SGData'], self.parms)
                a = [self.parms[prefix+f'A{i}']+correction[i] for i in range(6)]
                reciprocal, _ = self.lattice.A2Gmat(a)
                hkl = reflections['RefList'][:,:3]
                reciprocal_d_squared = np.einsum('ni,ij,nj->n',hkl,reciprocal,hkl)
                if np.any(reciprocal_d_squared<=0): raise ValueError('Nonpositive reflection metric')
                reflections['RefList'][:,4] = 1/np.sqrt(reciprocal_d_squared)
        return values

    def profile(self, values, jacobian=False):
        values = self._prepare_values(values)
        histograms = self.histo_phases[0]
        args = (self.histo_phases, self.parms, self.histdict, self.vary, self.controls, self.pawley, None)
        # errRefine treats all-zero observations as a request to synthesize
        # random dummy data and replace weights. This adapter requests only a
        # forward profile. Prevent that side effect, preserving real zero data.
        zero_observations=[]
        for name,_ in self.parts:
            data=histograms[name]['Data']
            data[2][:]=1.
            if not np.any(data[1]):
                zero_observations.append((data,data[1].copy()))
                data[1]=np.ones_like(data[1])
        try:
            from .tof_variance import native_tof_variance_guard
            tof = any(self.controls.get(':'+str(histograms[n]['hId'])+':histType')=='PNT' for n,_ in self.parts)
            with native_tof_variance_guard(self.math, context='native reduced profile', owner_check=self._check,
                    enabled=tof, driver=self._profile_driver), \
                    self.peak_memo.evaluation(self.math), self.axis_view.evaluation(self.math):
                residual = self.math.errRefine(values, *args)
        finally:
            for data,observed in zero_observations:data[1]=observed
        if len(residual) != len(self.counts):
            raise ValueError('Additional native penalties require a separate observation model')
        histograms = self.histo_phases[0]
        profile = np.concatenate([np.asarray(histograms[n]['Data'][3][sl], float) for n, sl in self.parts])
        mean = profile * self.factor
        if not jacobian: return mean
        from .background_derivatives import profile_derivative
        derivative = np.asarray(profile_derivative(self.math.dervRefine,values,args,
            allow_projection=self.complete_background_derivatives,
            dependent=self.maps.GetDependentVars()),float)
        if derivative.shape != (len(values), len(mean)): raise ValueError('Unexpected native Jacobian shape')
        derivative = derivative * self.factor[None, :]
        # errRefine's saved calculated array is zero in the native excluded
        # region, but dervRefine retains underlying values beneath its mask.
        # Return the derivative of this adapter's profile, including those
        # zeroed bins, rather than exposing masked residual storage as data.
        excluded = np.concatenate([np.ma.getmaskarray(histograms[n]['Data'][0])[sl]
                                   for n, sl in self.parts])
        derivative[:, excluded] = 0.
        if self.numerical_indices:
            for j in self.numerical_indices:
                h = self._difference_step(values, j, 1e-4)
                plus = values.copy(); minus = values.copy(); plus[j] += h; minus[j] -= h
                derivative[j] = (self.profile(plus)-self.profile(minus))/(2*h)
            self.profile(values)
        return mean, derivative

    def _difference_step(self, values, j, relative):
        key = self.vary[j]
        return relative * max(abs(values[j]), .1 if ':dA' in key or ':AUiso:' in key else .001)
