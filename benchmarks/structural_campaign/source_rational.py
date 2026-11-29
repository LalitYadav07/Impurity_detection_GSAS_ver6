"""Bounded exact source numbers, separate from symmetry coefficients."""
from fractions import Fraction
import re


def parse(value, maximum_denominator=10**24, maximum_bits=128):
    if isinstance(value, bool) or not isinstance(value, (str, int, Fraction)):
        raise ValueError('Exact rational tokens required')
    if isinstance(value, str):
        if len(value) > 128:
            raise ValueError('Rational token exceeds byte bound')
        value = re.sub(r'\(\d+\)(?=[eE]|$)', '', value.strip())
        exponent = re.search(r'[eE]([+-]?\d+)$', value)
        if exponent and (len(exponent[1]) > 3 or abs(int(exponent[1])) > 20):
            raise ValueError('Rational exponent exceeds bound')
    result = Fraction(value)
    if (result.denominator > maximum_denominator or abs(result) > 10**6
            or (maximum_bits is not None and
                max(abs(result.numerator).bit_length(), result.denominator.bit_length()) > maximum_bits)):
        raise ValueError('Rational input exceeds model bound')
    return result
