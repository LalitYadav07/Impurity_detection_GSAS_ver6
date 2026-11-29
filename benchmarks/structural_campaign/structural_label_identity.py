"""Reduced-rational structural label identity; no model or readout factory.

Exact _label compatibility function from structural_label_head.py at research
commit 7d6a9fc5faae0acdc1d0117c3f30f5fbac79429e. Source-file SHA256:
a90af236067221a087a835f02bda342f06dc909e24866a0513001239a75eaa4d
"""
from fractions import Fraction


def _label(value):
    if not isinstance(value,(tuple,list))or len(value)!=3 or any(type(v)is not int for v in value):
        raise ValueError('A structural label is an integer SG type and rational cell index')
    group,numerator,denominator=value
    if not 1<=group<=230 or not 1<=numerator<=4096 or not 1<=denominator<=4096:
        raise ValueError('Structural label is outside the finite vocabulary bound')
    ratio=Fraction(numerator,denominator)
    if (ratio.numerator,ratio.denominator)!=(numerator,denominator):
        raise ValueError('Primitive-cell indices must be reduced positive rationals')
    return tuple(value)
