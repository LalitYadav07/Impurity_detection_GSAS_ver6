"""Bounded exact intermediate-group enumeration from a coset action.

For a *separately certified* transitive action of G on G/H, invariant block
systems correspond to intermediate groups H <= K <= G. This module only
enumerates those finite partitions. It does not construct crystallographic
cosets, label space groups, inspect patterns, or certify a supplied action.
"""
from collections import deque
from dataclasses import dataclass

MAX_DEGREE = 2048
MAX_GENERATORS = 64
MAX_SYSTEMS = 4099


@dataclass(frozen=True)
class BlockSystem:
    partition: tuple
    base_block: tuple
    number_of_blocks: int


@dataclass(frozen=True)
class Enumeration:
    degree: int
    generators: tuple
    systems: tuple
    complete: bool
    unexpanded_base_blocks: tuple
    attempted_joins: int
    successful_unions: int


def _generators(values):
    if not isinstance(values, (tuple, list)) or not 1 <= len(values) <= MAX_GENERATORS:
        raise ValueError('A bounded explicit permutation generator list is required')
    if not isinstance(values[0], (tuple, list)):
        raise ValueError('Every generator must be an exact permutation')
    n = len(values[0])
    if not 1 <= n <= MAX_DEGREE:
        raise ValueError('Coset degree exceeds the explicit finite bound')
    result = []
    for value in values:
        if (not isinstance(value, (tuple, list)) or len(value) != n
                or any(type(x) is not int for x in value)
                or sorted(value) != list(range(n))):
            raise ValueError('Every generator must be an exact permutation')
        result.append(tuple(value))
    result = tuple(sorted(set(result)))
    seen, todo = {0}, deque([0])
    while todo:
        i = todo.popleft()
        for permutation in result:
            if permutation[i] not in seen:
                seen.add(permutation[i]); todo.append(permutation[i])
    if len(seen) != n:
        raise ValueError('A transitive coset action is required')
    return n, result


def _validate(partition, generators):
    blocks = {}
    for i, key in enumerate(partition):
        blocks.setdefault(key, []).append(i)
    if (any(key != min(members) for key, members in blocks.items())
            or len({len(members) for members in blocks.values()}) != 1):
        raise AssertionError('Noncanonical or unequal transitive blocks')
    for permutation in generators:
        image = {}
        for i, block in enumerate(partition):
            target = partition[permutation[i]]
            if image.setdefault(block, target) != target:
                raise AssertionError('Partition is not invariant under a generator')
        if len(set(image.values())) != len(blocks):
            raise AssertionError('Generator does not permute the blocks')
    return BlockSystem(partition, tuple(i for i, k in enumerate(partition) if k == 0), len(blocks))


def _join(partition, point, generators):
    """Close one new relation 0~point under every generator, exactly."""
    n = len(partition)
    parent = list(partition)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    pending, unions = deque([(0, point)]), 0
    while pending:
        a, b = pending.popleft()
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        parent[max(ra, rb)] = min(ra, rb)
        unions += 1
        # Existing partition relations are already invariant. Closing every
        # newly added edge also closes all transitive consequences of it.
        pending.extend((g[a], g[b]) for g in generators)
    result = tuple(find(i) for i in range(n))
    return _validate(result, generators), unions


def enumerate_blocks(generators, *, maximum_systems=MAX_SYSTEMS):
    """Enumerate every block system, or return an explicit incomplete prefix.

    Point zero is the base coset H. A block describes K/H; its size is [K:H],
    while number_of_blocks is [G:K]. No space-group/index interpretation is
    made without the caller's independent crystallographic coset witness.
    """
    if type(maximum_systems) is not int or not 1 <= maximum_systems <= MAX_SYSTEMS:
        raise ValueError('A bounded positive system cap is required')
    n, generators = _generators(generators)
    first = _validate(tuple(range(n)), generators)
    known, queue = {first.base_block: first}, deque([first])
    attempts = unions = 0
    while queue:
        current = queue.popleft()
        # One point per current block suffices: gK and gkK generate the same
        # intermediate group after adjoining K. Keep canonical point order.
        representatives = sorted(set(current.partition) - {0})
        for point in representatives:
            joined, count = _join(current.partition, point, generators)
            attempts += 1; unions += count
            previous = known.get(joined.base_block)
            if previous is not None:
                if previous != joined:
                    raise AssertionError('The same base block has two invariant partitions')
                continue
            if len(known) == maximum_systems:
                unfinished = (current.base_block,) + tuple(x.base_block for x in queue)
                return Enumeration(n, generators,
                    tuple(sorted(known.values(), key=lambda x: (len(x.base_block), x.base_block))),
                    False, unfinished, attempts, unions)
            known[joined.base_block] = joined; queue.append(joined)
    return Enumeration(n, generators,
        tuple(sorted(known.values(), key=lambda x: (len(x.base_block), x.base_block))),
        True, (), attempts, unions)
