"""Opt-in real PNC test. Not collected by default; no native import on import.

Execute this file explicitly with pytest only in the reviewed pinned image.
All structure/instrument inputs are public and invented here. This is a
forward-parity test, not a material benchmark or a measured-data test.
"""
from pathlib import Path
import hashlib

import numpy as np


STACK = '351a749258b3cb9921107b2ffc4c67ce33be73816876447050311bbf5bcb6b39'
PARENT = '''data_public_pnc_ersi
_cell_length_a 4.195
_cell_length_b 10.353
_cell_length_c 3.779
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_space_group_name_H-M_alt 'C m c m'
_space_group_IT_number 63
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
_atom_site_occupancy
Si1 Si 0 .413 .25 .005 1
Er1 Er 0 .142 .25 .005 1
'''
INSTRUMENT = '''#GSAS-II instrument parameter file
Type:PNC
Bank:1
Lam:1.54
Zero:0
U:.12
V:0
W:.08
X:0
Y:0
Z:0
SH/L:.002
Polariz.:0
Azimuth:0
'''


def fixture(root):
    from GSASII import GSASIIscriptable as G
    from gpx_recipe.preparation.reference import create_reference
    from gpx_recipe.structural_live.native import prepare
    from gpx_recipe.structural_live.service import make_source, SearchSettings
    root.mkdir()
    cif = root/'public-parent.cif'; cif.write_text(PARENT)
    inst = root/'public-profile.instprm'; inst.write_text(INSTRUMENT)
    child = Path(__file__).with_name('data')/'synthetic-ersi-cmcm-isodistort.cif'
    original = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (cif, inst, child)}
    ref = create_reference(cif, inst, root/'reference', kind='PNC', lower=12., upper=125., bins=701)
    project = G.G2Project(gpxfile=ref['path']); hist = project.histogram(0)
    # Deliberately nonzero fixed background tests ordering/addition, not a fit.
    hist.data['Background'][0][2] = 3
    hist.data['Background'][0][3:] = [3., .2, .1]
    project.save()
    prepare(ref['path'], child, [[-1.,0,0],[0,-1.,0],[0,0,1.]], [0,0,0], root/'prepared')
    source = make_source(root/'prepared', root/'context', SearchSettings())
    n = source.fast.native
    # Qualified original control: this changing-cell fixture must not hide
    # peak kernels behind a pre-existing exact-value memo.
    assert n.peak_memo.maximum_bytes == 0
    assert {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (cif, inst, child)} == original
    assert not np.any(source.fast.slow.hist.data['data'][1][1])
    assert np.all(source.fast.slow.hist.data['data'][1][2] == 1.)
    return source, original

