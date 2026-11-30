"""Exact public pinned GSAS-II wrapper; tests replace only its Fortran backend."""
import numpy as np

def getFCJVoigt3(pos,sig,gam,shl,xdata):
    '''Compute the Finger-Cox-Jepcoat modified Pseudo-Voigt function for a
    CW powder peak in external Fortran routine

    param pos: peak position in degrees
    param sig: Gaussian variance in centideg^2
    param gam: Lorentzian width in centideg
    param shl: axial divergence parameter (S+H)/L
    param xdata: array; profile points for peak to be calculated; bounded by 20FWHM to 50FWHM (or vv)

    returns: array: calculated peak function at each xdata
    returns: integral of peak; nominally = 1.0
    '''
    if len(xdata)>1:
        cw = np.diff(xdata)
        cw = np.append(cw,cw[-1])
        Df = pyd.pypsvfcjo(len(xdata),xdata-pos,pos,sig,gam,shl)
        return Df,np.sum(100.*Df*cw)
    else:
        return 0.,1.
