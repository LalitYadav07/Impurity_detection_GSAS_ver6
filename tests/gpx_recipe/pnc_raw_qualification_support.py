"""Extra counters for the explicit raw-window native qualification only."""
import numpy as np

from pnc_qualification_support import Calls

RAW_MAXIMA = dict(profile=64,structure_factor=96,scalar_peak=8192,batch=0,
    batch_kernel_rows=0,raw_sum=16,raw_sum_rows=2048,raw_sum_points=2_000_000)


class RawCalls(Calls):
    def __init__(self,root,targets):
        super().__init__(root,targets,maxima=RAW_MAXIMA)
        self.raw_sum_rows_entered=self.raw_sum_rows_completed=0
        self.raw_sum_points_entered=self.raw_sum_points_completed=0

    def event(self,frame,event,value):
        name=self.targets[frame.f_code]
        if name=='raw_sum':
            window=frame.f_locals['self']
            rows=len(window._ordinals);points=len(window._raw)
            if event=='call':
                self.raw_sum_rows_entered+=rows;self.raw_sum_points_entered+=points
                if (self.raw_sum_rows_entered>self.maxima['raw_sum_rows']
                        or self.raw_sum_points_entered>self.maxima['raw_sum_points']):
                    raise RuntimeError('Raw sum work exceeds its fixed qualification cap')
            elif event=='return' and type(value)is np.ndarray:
                self.raw_sum_rows_completed+=rows;self.raw_sum_points_completed+=points
        super().event(frame,event,value)

    def snapshot(self):
        out=super().snapshot()
        out.update(raw_sum_rows_entered=self.raw_sum_rows_entered,
            raw_sum_rows_completed=self.raw_sum_rows_completed,
            raw_sum_points_entered=self.raw_sum_points_entered,
            raw_sum_points_completed=self.raw_sum_points_completed,
            completed_fortran_peak_calls=self.scalar_returns['completed_long_window']+self.batch_kernel_rows,
            scalar_short_noops=self.scalar_returns['literal_short_noop'],
            unknown_or_failed_scalar_returns=self.scalar_returns['unknown_or_failed'])
        return out
