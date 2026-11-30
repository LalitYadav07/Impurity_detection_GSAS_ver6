"""Data-only limits and counters for the held installed PNC native test."""
import numpy as np
from contextlib import contextmanager
import signal
from pathlib import Path
import stat

from pnc_qualification_support import Calls

MAXIMA=dict(profile=64,structure_factor=96,scalar_peak=8192,batch=0,
    batch_kernel_rows=0,raw_sum=40,raw_sum_rows=4096,raw_sum_points=2_000_000)
STAGES={
    'fresh_public_fixture':dict(profile=2,structure_factor=2,raw_sum=0,batch=0),
    'bulk32_raw_and_checks':dict(profile=3,structure_factor=34,raw_sum=32,batch=0),
    'independent_bulk32_reference':dict(profile=32,structure_factor=32,raw_sum=0,batch=0),
    'below31_two_fallback_and_reference':dict(profile=4,structure_factor=4,raw_sum=0,batch=0),
    'masked32_two_fallback_and_reference':dict(profile=4,structure_factor=4,raw_sum=0,batch=0),
    'changed_profile_fallback_and_reference':dict(profile=2,structure_factor=2,raw_sum=0,batch=0),
}


def bound_output(root):
    root=Path(root)
    if not stat.S_ISDIR(root.lstat().st_mode):raise ValueError('Ordinary native output directory required')
    count=size=0
    for path in root.rglob('*'):
        value=path.lstat()
        if stat.S_ISLNK(value.st_mode):raise ValueError('Native output symlinks are forbidden')
        if stat.S_ISREG(value.st_mode):count+=1;size+=value.st_size
        elif not stat.S_ISDIR(value.st_mode):raise ValueError('Unsupported native output file')
        if count>512 or size>32*1024**2:raise ValueError('Complete native output exceeds retention cap')
    return dict(files=count,bytes=size)


@contextmanager
def native_time_budget(seconds=180):
    if type(seconds)is not int or not 0<seconds<=180:
        raise ValueError('At most180s native body required')
    if signal.getitimer(signal.ITIMER_REAL)[0]:
        raise RuntimeError('Another owner already has the process timer')
    old=signal.getsignal(signal.SIGALRM)
    def expired(*args):raise TimeoutError('Installed PNC native body exceeded180s')
    signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,seconds)
    try:yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old)


def points(source):
    if source.mode_dimensions!=2 or source.cell_dimensions!=3 or len(source.radii)!=5:
        raise ValueError('Exact public fixture coordinate layout required')
    rows=np.zeros((32,5),np.float64)
    rows[:,0]=np.arange(32,dtype=np.float64)*(np.float64(.03)/np.float64(31))
    for row in rows:source.check(row)
    return rows


def check_stage(calls,before,name):
    expected=STAGES[name]
    after=calls.snapshot()
    for key,value in expected.items():
        if after['entered'][key]-before['entered'][key]!=value or after['returned'][key]-before['returned'][key]!=value:
            raise AssertionError('Native stage count differs: '+name+'/'+key)


def retained_native(source,evidence):
    """Save each completed native return without another native evaluation."""
    original=source.native;count=[0]
    def call(point):
        value=original(point);count[0]+=1
        evidence.arrays('native_return_'+str(count[0]).zfill(3),
            point=np.asarray(point,np.float64),signal=np.asarray(value))
        return value
    return original,call,count


class ProfileReturns:
    """Retain both raw profile components, including the2 setup returns."""
    def __init__(self,evidence):self.evidence=evidence;self.count=0
    def __call__(self,name,frame,value):
        if name!='profile':return
        if self.count>=64:raise ValueError('Profile return snapshot cap exceeded')
        if not isinstance(value,tuple)or len(value)!=2:
            raise ValueError('Native profile did not return its two components')
        self.count+=1
        self.evidence.arrays('native_profile_return_'+str(self.count).zfill(3),
            calculated=np.array(np.ma.getdata(value[0]),copy=True),
            calculated_mask=np.array(np.ma.getmaskarray(value[0]),copy=True),
            background=np.array(np.ma.getdata(value[1]),copy=True),
            background_mask=np.array(np.ma.getmaskarray(value[1]),copy=True))


class ProductionCalls(Calls):
    def __init__(self,root,targets):
        super().__init__(root,targets,maxima=MAXIMA)
        self.raw_rows_entered=self.raw_rows_completed=0
        self.raw_points_entered=self.raw_points_completed=0

    def event(self,frame,event,value):
        if self.targets[frame.f_code]=='raw_sum':
            obj=frame.f_locals['self'];rows=len(obj._ordinals);size=len(obj._raw)
            if event=='call':
                self.raw_rows_entered+=rows;self.raw_points_entered+=size
                if self.raw_rows_entered>MAXIMA['raw_sum_rows'] or self.raw_points_entered>MAXIMA['raw_sum_points']:
                    raise RuntimeError('Raw sum work cap exceeded')
            elif event=='return' and type(value)is np.ndarray:
                self.raw_rows_completed+=rows;self.raw_points_completed+=size
        super().event(frame,event,value)

    def snapshot(self):
        value=super().snapshot()
        value.update(raw_rows_entered=self.raw_rows_entered,raw_rows_completed=self.raw_rows_completed,
            raw_points_entered=self.raw_points_entered,raw_points_completed=self.raw_points_completed,
            completed_fortran_peak_calls=self.scalar_returns['completed_long_window']+self.batch_kernel_rows,
            scalar_short_noops=self.scalar_returns['literal_short_noop'],
            unknown_scalar_returns=self.scalar_returns['unknown_or_failed'])
        return value
