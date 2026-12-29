"""Compare all typed compositions on two-sided pedigrees with the one-sided generator."""
from collections import defaultdict
import random

from ergt.nt3 import generator as g, kinship as k

REJECT = {
    ("un", "inv-un"): "sibling",
    ("un", "inv-grand"): "inv-child",
    ("grand", "inv-grand"): "SO",
    ("grand", "inv-un"): "child",
}
# Neither can be the first use of that rule in a simple forward reduction:
# a stated path to an in-law ends at a spouse edge and the next spouse
# edge immediately returns to its source (or the reverse of this path).
CANCEL = {("in-law", "SO"), ("SO", "inv-in-law")}


def pedigree(depth=3):
    """Start with two married parents. Give EACH a birth family recursively."""
    people = []

    def person(gender):
        people.append(g.Person(len(people), gender))
        return people[-1]

    def couple():
        a, b = person("male"), person("female")
        a.spouse, b.spouse = b, a
        return [a, b]

    def attach(parents, children):
        for c in children:
            c.parents = parents.copy()
        for p in parents:
            p.children = children.copy()

    def ancestors(p, n):
        if not n:
            return
        pair = couple()
        attach(pair, [p, person("female"), person("male")])
        for q in pair:
            ancestors(q, n-1)

    pair = couple()
    attach(pair, [person("female"), person("male")])
    for p in pair:
        ancestors(p, depth)
    return people


def triples(people):
    edges = {(a,b):k.LEXICON[w][0] for a in people for b in people
             if (w := g.relation(a,b))}
    for (a,b), x in edges.items():
        for c in people:
            if a is not c and (b,c) in edges:
                yield (x,edges[b,c]), edges.get((a,c)), (a.id,b.id,c.id)


def derive(seed=42000):
    rng = random.Random(seed)
    one = defaultdict(set)
    for _ in range(12):
        for pair, result, _ in triples(g.build_family(rng)):
            one[pair].add(result)
    initial = {pair:next(iter(out)) for pair,out in one.items()
               if len(out)==1 and None not in out and pair not in CANCEL}
    if len(initial)!=30 or not REJECT.items() <= initial.items():
        raise ValueError("Unexpected candidate set")
    both = defaultdict(set)
    for pair, result, _ in triples(pedigree()):
        both[pair].add(result)
    bad = {pair:value for pair,value in initial.items() if both[pair] != {value}}
    if bad != REJECT or any(None not in both[pair] for pair in bad):
        raise ValueError(("Two-sided counterexamples changed",bad))
    return {pair:value for pair,value in sorted(initial.items()) if pair not in bad}
