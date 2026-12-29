"""Materialize paired A and B after all four full runs. Never invoked in development."""
import random
from pathlib import Path

from ergt.nt3 import data, generator as g, templates, protocol
from ergt.nt3.evaluate import FINAL
from language import require
from logic import derive
from seed import load, sha


def ready():
    require(not protocol.TINY and tuple(protocol.SEEDS)==(21101,22307,23509,24733),"full only")
    for seed in protocol.SEEDS:
        folder = FINAL/"ergt_identity"/f"seed_{seed}"
        require((folder/"DONE").is_file(), f"waiting for seed {seed}")
        meta = load(folder/"run.json")
        require(meta["eligible"] and not meta["smoke"] and meta["status"]=="complete"
                and meta["model"]=="ergt_identity" and meta["seed"]==seed
                and meta["recipe"]["steps"]==16000 and meta["data_sha256"]==data.download()
                and sha(folder/"checkpoint.pt")==meta["checkpoint_sha256"],"invalid run")


def materialize():
    ready()
    pools,names,rules = g.load_resources()
    require(rules==derive(),"rules")
    spec = g.PANELS["t1"]
    options = load(Path(__file__).with_name("config.json"))["panels"]
    output = g.NT3_DATA/"paired"
    require(not output.exists(),"never overwrite an existing panel")
    rows = {"A":[],"B":[]}
    engines = {side:g.Generator(pools[cfg["pool"]],names,rules,random.Random(cfg["seed"]))
               for side,cfg in options.items()}
    for n in spec["lengths"]:
        target = int(spec["per_length"]*g.PER_LENGTH.get(n,1))
        index = 0
        for attempt in range(3*target):
            a,b = [engines[s].story(n,"t1",index) for s in ("A","B")]
            require((a is None)==(b is None),"paired sampling diverged")
            if a is None:
                continue
            require(all(a[key]==b[key] for key in a if key!="story"),"different graph")
            require(a["story"]!=b["story"],"duplicate text")
            for side,row in (("A",a),("B",b)):
                data.parse_row(row)
                rows[side].append(row)
            index += 1
            if index==target:
                break
        require(index==target,"panel incomplete")
    for side,records in rows.items():
        path = output/f"t1_{side}.csv"
        templates.write_csv(path,records)
        print(side,len(records),sha(path))


if __name__=="__main__":
    materialize()
