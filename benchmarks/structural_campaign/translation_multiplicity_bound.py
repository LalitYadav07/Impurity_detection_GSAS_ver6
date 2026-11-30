"""Exact necessary bound on additional translations of an ordered motif.

For a supplied, verified translation lattice T, an additional translation
group T'/T acts freely on atom positions modulo T. Its order therefore divides
every species count per T-primitive cell. A gcd of one proves that T cannot be
enlarged. A larger gcd is only a necessary bound; it never proves that another
translation exists. No space-group number, numerical symmetry tolerance,
diffraction curve, or learned model enters this check.

This deliberately supports distinct, fully occupied sites and canonical
chemical element labels only (never atom names or charge-state spellings). The caller
must supply the actual complete motif and the translations known to preserve
it. A certificate for one motif is not automatically a certificate for a
distortion family: the family's preservation of T must be established too.
"""
from collections import Counter
from fractions import Fraction
from functools import reduce
from hashlib import sha256
import json
import re
from math import gcd, isqrt

SCHEMA = "radar-ordered-translation-multiplicity/v1"
MAX_SITES = 4096
MAX_TRANSLATIONS = 512
TOKEN = re.compile(r"[+-]?(?:\d+(?:/\d+)?|\d+\.\d*)\Z")
ELEMENTS = frozenset((
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce "
    "Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn "
    "Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og"
).split())


def _number(value):
    if type(value) is int:
        result = Fraction(value)
    elif type(value) in (str, Fraction):
        if type(value) is str and (len(value) > 128 or TOKEN.fullmatch(value) is None):
            raise ValueError("A bounded exact coordinate token is required")
        try:
            result = Fraction(value)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("An exact rational coordinate is required") from exc
    else:
        raise ValueError("Floats and booleans are not exact source coordinates")
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 128:
        raise ValueError("Coordinate integer size exceeds the source bound")
    return result


def _point(value):
    if type(value) not in (list, tuple) or len(value) != 3:
        raise ValueError("Exactly three fractional coordinates are required")
    return tuple(_number(x) % 1 for x in value)


def _add(a, b):
    return tuple((x + y) % 1 for x, y in zip(a, b))


def ordered_translation_bound(positions, species, occupancies, translations):
    """Return a source-bound certificate, or an explicit non-decisive bound.

    Coordinates/translations are exact fractional values in the same supplied
    cell. Translations list the *whole* finite subgroup T/Z^3, including zero.
    Completeness of the atomic motif is a caller precondition; preservation by
    every supplied translation is independently checked here.
    """
    if any(type(x) not in (list, tuple) for x in (positions, species, occupancies, translations)):
        raise ValueError("Explicit bounded source sequences are required")
    n = len(positions)
    if not 1 <= n <= MAX_SITES or len(species) != n or len(occupancies) != n:
        raise ValueError("Complete bounded site fields are required")
    if not 1 <= len(translations) <= MAX_TRANSLATIONS:
        raise ValueError("Bounded complete translation subgroup is required")
    points = tuple(_point(p) for p in positions)
    if len(set(points)) != n:
        raise ValueError("Coincident or duplicated sites are outside this ordered-motif check")
    if any(type(s) is not str or s not in ELEMENTS for s in species):
        raise ValueError("Canonical element symbols are required, not site names, charge states, or isotope labels")
    # Occupancy is checked before modular coordinate normalization: one is
    # not congruent to zero in this field.
    for value in occupancies:
        unit = _number(value)
        if unit != 1:
            raise ValueError("Partial, zero, or multiple occupancies are outside this check")
    group = tuple(_point(t) for t in translations)
    members = set(group)
    if len(members) != len(group) or (Fraction(0),) * 3 not in members:
        raise ValueError("Unique translations including the identity are required")
    if any(_add(a, b) not in members for a in group for b in group):
        raise ValueError("Supplied translations are not a complete finite subgroup")
    motif = dict(zip(points, species))
    if any(motif.get(_add(p, t)) != label for p, label in motif.items() for t in group):
        raise ValueError("A supplied translation does not preserve the labelled motif")
    counts = Counter(species)
    order = len(group)
    if any(count % order for count in counts.values()):
        raise ValueError("Species counts are not integral per known primitive cell")
    primitive = {s: counts[s] // order for s in sorted(counts)}
    common = reduce(gcd, primitive.values())
    divisors = set()
    for k in range(1, isqrt(common) + 1):
        if common % k == 0:
            divisors.update((k, common // k))
    canonical = dict(
        sites=sorted(([str(x) for x in p], label) for p, label in motif.items()),
        translations=sorted([str(x) for x in t] for t in group),
        occupancy="1",
    )
    digest = sha256(json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(
        schema=SCHEMA,
        motif_sha256=digest,
        sites=n,
        known_translation_order=order,
        species_per_known_primitive_cell=primitive,
        count_gcd=common,
        possible_extra_translation_indices=sorted(divisors),
        maximal_translation_lattice_proved=(common == 1),
        additional_translations_established=False,
        diffraction_identifiability_established=False,
        requires_complete_source_motif=True,
        species_policy="Canonical chemical elements; source atom-to-element identity must be authenticated by the caller",
        numerical_symmetry_calls=0,
        scope="Complete supplied ordered motif only; higher gcd is a necessary bound, not existence",
    )
