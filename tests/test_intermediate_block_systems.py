import itertools
import pytest
from benchmarks.structural_campaign.intermediate_block_systems import enumerate_blocks


def regular(elements, multiply, generators):
    lookup = {g:i for i,g in enumerate(elements)}
    return tuple(tuple(lookup[multiply(g,h)] for h in elements) for g in generators)


def brute_subgroups(elements, multiply):
    identity = elements[0]
    results = set()
    for mask in range(1 << (len(elements)-1)):
        group = {identity} | {g for i,g in enumerate(elements[1:]) if mask & (1<<i)}
        if all(multiply(a,b) in group for a in group for b in group):
            results.add(tuple(i for i,g in enumerate(elements) if g in group))
    return results


@pytest.mark.parametrize('kind', ['S3','D4','C8','V4'])
def test_regular_matches_exhaustive_subgroup_oracle(kind):
    if kind == 'S3':
        elements = list(itertools.permutations(range(3)))
        multiply = lambda a,b: tuple(a[b[i]] for i in range(3))
        generators = [(1,0,2),(1,2,0)]
    elif kind == 'D4':
        elements = list(itertools.product(range(4),range(2)))
        multiply = lambda a,b: ((a[0]+(-1)**a[1]*b[0])%4,a[1]^b[1])
        generators = [(1,0),(0,1)]
    elif kind == 'C8':
        elements = list(range(8));multiply=lambda a,b:(a+b)%8;generators=[1]
    else:
        elements = list(range(4));multiply=lambda a,b:a^b;generators=[1,2]
    result = enumerate_blocks(regular(elements,multiply,generators))
    assert result.complete and not result.unexpanded_base_blocks
    assert {x.base_block for x in result.systems} == brute_subgroups(elements,multiply)
    for block in result.systems:
        assert block.number_of_blocks * len(block.base_block) == len(elements)


def test_primitive_natural_s4_has_no_nontrivial_block():
    result=enumerate_blocks([(1,0,2,3),(1,2,3,0)])
    assert [x.base_block for x in result.systems]==[(0,),(0,1,2,3)]


def test_square_natural_action_has_opposite_vertex_blocks():
    result=enumerate_blocks([(1,2,3,0),(0,3,2,1)])
    assert [x.base_block for x in result.systems]==[(0,),(0,2),(0,1,2,3)]


def test_bound_is_explicit_and_retains_discovered_systems():
    result=enumerate_blocks([(1,2,3,0),(0,3,2,1)],maximum_systems=2)
    assert not result.complete and result.unexpanded_base_blocks
    assert len(result.systems)==2 and result.systems[0].base_block==(0,)


def test_generator_order_and_repetition_do_not_change_result():
    a=(1,2,3,0);b=(0,3,2,1)
    assert enumerate_blocks([a,b])==enumerate_blocks([b,a,b])


def test_trivial_action():
    result=enumerate_blocks([(0,)])
    assert result.complete and result.systems[0].base_block==(0,)


@pytest.mark.parametrize('value',[[],[1],[(0,1)],[(0,0)],[(True,0)],[(1,0),(0,)],'bad'])
def test_bad_or_nontransitive_action_rejected(value):
    with pytest.raises(ValueError):enumerate_blocks(value)


@pytest.mark.parametrize('cap',[0,False,4100,2.0])
def test_invalid_cap_rejected(cap):
    with pytest.raises(ValueError):enumerate_blocks([(0,)],maximum_systems=cap)


def test_three_thirds_translation_directions_have_all_subspaces():
    # C3^3 has one zero subgroup,13 lines,13 planes and the complete group.
    values=list(itertools.product(range(3),repeat=3))
    multiply=lambda a,b:tuple((x+y)%3 for x,y in zip(a,b))
    result=enumerate_blocks(regular(values,multiply,[(1,0,0),(0,1,0),(0,0,1)]))
    assert result.complete
    counts={size:sum(len(x.base_block)==size for x in result.systems) for size in [1,3,9,27]}
    assert counts=={1:1,3:13,9:13,27:1}
