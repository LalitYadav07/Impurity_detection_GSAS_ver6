from copy import deepcopy
from fractions import Fraction as Q
from itertools import product
import pytest
from benchmarks.structural_campaign.translation_multiplicity_bound import ordered_translation_bound as bound


def cubic():
    return dict(positions=[[0, 0, 0], ["1/2", "1/2", "1/2"], ["1/2", "1/2", 0], ["1/2", 0, "1/2"], [0, "1/2", "1/2"]],
                species=["Ba", "Ti", "O", "O", "O"], occupancies=[1] * 5, translations=[[0, 0, 0]])


def test_unit_formula_excludes_extra_translations_without_sg_name():
    r = bound(**cubic())
    assert r["species_per_known_primitive_cell"] == {"Ba": 1, "O": 3, "Ti": 1}
    assert r["maximal_translation_lattice_proved"]
    assert r["possible_extra_translation_indices"] == [1]
    assert r["numerical_symmetry_calls"] == 0


def test_two_primitive_cells_are_normalized_by_the_known_translation_group():
    d = cubic(); points = []; species = []
    for dx in (Q(0), Q(1, 2)):
        for p, s in zip(d["positions"], d["species"]):
            points.append([(Q(p[0]) / 2 + dx) % 1, Q(p[1]), Q(p[2])]); species.append(s)
    r = bound(points, species, [1] * 10, [[0, 0, 0], ["1/2", 0, 0]])
    assert r["known_translation_order"] == 2 and r["sites"] == 10
    assert r["species_per_known_primitive_cell"] == {"Ba": 1, "O": 3, "Ti": 1}


def test_coprime_species_counts_need_no_single_atom_marker():
    r = bound([[str(Q(i, 5)), 0, 0] for i in range(5)], ["He"] * 2 + ["Ne"] * 3, [1] * 5, [[0, 0, 0]])
    assert r["count_gcd"] == 1 and r["maximal_translation_lattice_proved"]


def test_higher_gcd_does_not_claim_an_extra_translation_exists():
    r = bound([[0, 0, 0], ["1/7", 0, 0]], ["He", "He"], [1, 1], [[0, 0, 0]])
    assert r["possible_extra_translation_indices"] == [1, 2]
    assert not r["maximal_translation_lattice_proved"] and not r["additional_translations_established"]


def test_origin_shift_does_not_change_the_count_bound():
    d = cubic(); before = bound(**d)
    d["positions"] = [[(Q(x) + Q(1, 7)) % 1 for x in p] for p in d["positions"]]
    after = bound(**d)
    assert before["count_gcd"] == after["count_gcd"]
    assert before["motif_sha256"] != after["motif_sha256"]


@pytest.mark.parametrize("occupancy", [0, "1/2", 2, .999999999, True])
def test_non_unit_or_inexact_occupancies_rejected(occupancy):
    d = cubic(); d["occupancies"][0] = occupancy
    with pytest.raises(ValueError): bound(**d)


@pytest.mark.parametrize("coordinate", [.5, True, "nan", "1/0", "1e999999999"])
def test_no_rounding_of_source_coordinates(coordinate):
    d = cubic(); d["positions"][0][0] = coordinate
    with pytest.raises(ValueError): bound(**d)


@pytest.mark.parametrize("translations", [[], [["1/2", 0, 0]], [[0, 0, 0], [0, 0, 0]], [[0, 0, 0], ["1/3", 0, 0]], [[0, 0, 0], ["1/2", 0, 0]]])
def test_missing_non_group_or_unpreserved_translations_rejected(translations):
    d = cubic(); d["translations"] = translations
    with pytest.raises(ValueError): bound(**d)


def test_duplicate_site_does_not_inflate_a_count():
    d = cubic(); d["positions"][1] = deepcopy(d["positions"][0])
    with pytest.raises(ValueError): bound(**d)


@pytest.mark.parametrize("label", ["Fe1", "Fe2+", "Fe+2", "D", "ca"])
def test_site_charge_isotope_and_noncanonical_labels_cannot_fake_distinct_species(label):
    d = cubic(); d["species"][0] = label
    with pytest.raises(ValueError): bound(**d)


def test_all_small_binary_rings_respect_the_count_bound():
    # Independently enumerate actual shift symmetries, rather than using the
    # implementation's group or gcd calculation to derive expected shifts.
    for n in range(1, 9):
        positions = [[str(Q(i, n)), 0, 0] for i in range(n)]
        for word in product(("He", "Ne"), repeat=n):
            r = bound(positions, list(word), [1] * n, [[0, 0, 0]])
            actual_order = sum(all(word[i] == word[(i + shift) % n] for i in range(n)) for shift in range(n))
            assert actual_order in r["possible_extra_translation_indices"]
            if r["maximal_translation_lattice_proved"]:
                assert actual_order == 1
