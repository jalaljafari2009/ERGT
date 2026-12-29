"""Deterministic standalone T42 data builder. No external language input."""
import ast
import hashlib
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from ergt.nt3 import data, generator as g, kinship as k, templates as t

import logic
from language import pools, read, require as check, validate_pools

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "config.json").read_bytes())
NAMES = json.loads((HERE / "names.json").read_bytes())
DEST = g.NT3_DATA


def derive():
    return logic.derive(CFG["family_seed"])


def proof(words, rules, genders, reverse=False):
    # Contiguous chart, deterministic first valid binary decomposition.
    chart = {(i,i+1):(w,[]) for i,w in enumerate(words)}
    for size in range(2,len(words)+1):
        for i in range(len(words)-size+1):
            j = i+size
            for b in (range(j-1,i,-1) if reverse else range(i+1,j)):
                if (i,b) not in chart or (b,j) not in chart:
                    continue
                x,l = chart[i,b]
                y,r = chart[b,j]
                z = k.compose(x,y,rules)
                if z:
                    chart[i,j] = z, l+r+[{(i,z,j):[(i,x,b),(b,y,j)]}]
                    break
    answer, steps = chart.get((0,len(words)),(None,[]))
    types = [k.LEXICON[w][0] for w in words]
    if answer and types == ["child","inv-child","child","SO"]:
        # Two children (1,3) of parents (0,2), with 4 married to 3.
        # Prove 0 -> 2 via their child's spouse. Every premise is a
        # stated edge, its inverse, or a previously justified fact.
        def step(i,x,b,y,j):
            z = k.compose(x,y,rules)
            return {(i,z,j):[(i,x,b),(b,y,j)]}, z
        a,b,c,d = words
        s1, wx = step(1,b,2,c,3)
        s2, px = step(0,a,1,wx,3)
        s3, py = step(0,px,3,d,4)
        s4, yq = step(4,k.inverse_word(d,genders[3]),3,k.inverse_word(c,genders[2]),2)
        s5, pq = step(0,py,4,yq,2)
        s6, qy = step(2,c,3,d,4)
        s7, final = step(0,pq,2,qy,4)
        check(final==answer,"alternate derivation")
        # Record the non-circular auxiliary proof and finish with the direct query proof.
        steps = [s1,s2,s3,s4,s5,s6,s7]
    return answer, steps


class Witness(g.Generator):
    def __init__(self,*args):
        super().__init__(*args)
        self.deck = defaultdict(list)
        self.used = defaultdict(int)
        self.bilateral = logic.pedigree()
        self.graph = g.stated_graph(self.bilateral)
        self.two_sided = False

    def sentence(self, word, a_name, a_gender, b_name, b_gender):
        inv = k.inverse_word(word,a_gender)
        options = [(word+"|"+a_gender,a_name,b_name),(inv+"|"+b_gender,b_name,a_name)]
        self.rng.shuffle(options)
        key,a,b = min(options,key=lambda item:self.used[item[0]])
        self.used[key] += 1
        if not self.deck[key]:
            self.deck[key] = self.pool[key].copy()
            self.rng.shuffle(self.deck[key])
        return self.deck[key].pop().format(A="["+a+"]",B="["+b+"]")

    def chain(self, length, tries=None):
        if not self.two_sided:
            self.last = super().chain(length, tries)
            return self.last
        # Sample simple paths on the independent two-sided pedigree.
        people = self.bilateral
        for _ in range(tries or 500):
            start, end = self.rng.sample(people,2)
            answer = g.relation(start,end)
            if answer is None:
                continue
            path = g.find_path(self.graph,start.id,end.id,length,self.rng)
            if not path:
                continue
            words = [g.relation(people[i],people[j]) for i,j in zip(path,path[1:])]
            genders = [people[i].gender for i in path]
            solved,_ = proof(words,self.rules,genders)
            if solved==answer:
                self.last = (people,path,words,answer)
                return self.last
        return None


def validate(row, pool, rules):
    parsed = data.parse_row(row)
    n = parsed.hops
    names = parsed.names
    check(n in (2,3,4) and n == int(row["sentences"]) == len(parsed.templates)
          and parsed.query == (0,n) and parsed.answerable and parsed.kind == "plain", row["id"])
    check(len(set(names)) == len(names) == n+1 and
          all(s in NAMES[gender] for s,gender in zip(names,parsed.genders)), "names")
    words = ast.literal_eval(row["edge_types"])
    check(len(words)==n and ast.literal_eval(row["story_edges"]) ==
          [(i,i+1) for i in range(n)], "chain")
    for i, sentence in enumerate(t.SENTENCE_SPLIT.split(row["story"])):
        found = re.findall(r"\[([^\]]+)\]",sentence)
        check(len(found)==2 and set(found)==set(names[i:i+2]), "wrong entities")
        gm = dict(zip(names,parsed.genders))
        a,b,w,_ = read(sentence,gm)
        label = w if a==names[i] else k.inverse_word(w,gm[a])
        check(label==words[i], "direction")
        frame = sentence.replace("["+a+"]","{A}").replace("["+b+"]","{B}")
        check(frame in pool[w+"|"+gm[a]], "template outside split")
    result, steps = proof(words,rules,parsed.genders,int(row["id"].split("-")[-1])%2)
    check(result == parsed.target and len(steps)>=n-1 and
          ast.literal_eval(row["proof_state"]) == steps, "proof mismatch")
    check(t.solve_target(row,rules)["answer"] == result, "solver mismatch")


def generate(split, pool, rules):
    spec = CFG[split]
    engine = Witness(pool, NAMES, rules, random.Random(spec["seed"]))
    rows, seen = [], set()
    for index in range(spec["per_length"]):
        engine.two_sided = index % CFG["two_sided_stride"]==0
        for n in CFG["lengths"]:
            for _ in range(150):
                row = engine.story(n,split,index)
                if not row or row["story"] in seen:
                    continue
                people,path,words,target = engine.last
                record = data.parse_row(row)
                check(record.genders==tuple(people[i].gender for i in path),"tree genders")
                check(g.relation(people[path[0]],people[path[-1]])==record.target,"tree query")
                check(len(set(path))==n+1 and len(words)==n,"tree path")
                result,steps = proof(words,rules,[people[i].gender for i in path],index%2)
                if result != target:
                    continue
                for step in steps:
                    for (a,w,b),body in step.items():
                        for i,label,j in [(a,w,b),*body]:
                            check(g.relation(people[path[i]],people[path[j]])==label,"tree mismatch")
                row["proof_state"] = repr(steps)
                validate(row,pool,rules)
                rows.append(row)
                seen.add(row["story"])
                break
            else:
                raise RuntimeError((split,n,index))
        if index%100==0:
            print(split,len(rows),flush=True)
    return rows


def write(path, value):
    path.write_bytes((json.dumps(value,indent=2,sort_keys=True)+"\n").encode())


def pattern_stats(rows, pool):
    from collections import Counter
    frequency = defaultdict(Counter)
    for row in rows:
        genders = dict(pair.split(":") for pair in row["genders"].split(","))
        for text in t.SENTENCE_SPLIT.split(row["story"]):
            a,b,w,_ = read(text,genders)
            key = w+"|"+genders[a]
            frame = text.replace("["+a+"]","{A}").replace("["+b+"]","{B}")
            frequency[key][frame] += 1
    return {key:{**{split:len(table[key]) for split,table in pool.items()},
                 "train_distinct_observed":len(frequency[key]),
                 "train_instances":sum(frequency[key].values())} for key in sorted(pool["train"])}


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    check(not any(DEST.iterdir()), "Use a fresh ERGT_HOME")
    pool = pools()
    rules = derive()
    train = generate("train", pool["train"], rules)
    actual = k.derive_type_rules(r["proof_state"] for r in train)
    print("missing", sorted(set(rules)-set(actual)))
    check(actual == rules, "all 26 rules must be witnessed")
    validation = generate("validation", pool["validation"], actual)
    # The unchanged Tiny evaluation takes every 15th row. Group by length
    # so its stride covers all three lengths instead of aliasing the cycle.
    validation.sort(key=lambda row: int(row["k"]))
    for split,rows in [("train",train),("validation",validation)]:
        t.write_csv(DEST/(split+".csv"), rows)
    write(DEST/"template_pools.json",{"train":pool["train"],"test":pool["test_b"],
                                     "test_a":pool["test_a"],"test_b":pool["test_b"]})
    write(DEST/"names.json",NAMES)
    write(DEST.parent/"patterns.json",pattern_stats(train,pool))
    print("Learned rules",len(actual), "of",len(rules), sorted(set(rules)-set(actual)))
    for path in sorted(DEST.iterdir()):
        print(hashlib.sha256(path.read_bytes()).hexdigest(),path.name)


if __name__ == "__main__":
    main()
