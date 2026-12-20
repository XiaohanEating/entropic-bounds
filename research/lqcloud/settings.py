"""Offline two-probe settings for LQCloud. No provider, network or job submission."""
from itertools import product


def settings():
    for x,z in product((0,1), repeat=2):
        for probe,bases in (("T",("X","Y","Z")), ("Bell",("".join(b) for b in product("XYZ",repeat=2)))):
            for basis in bases:
                ops = [("h",0),("t",0)] if probe=="T" else [("h",1),("cx",1,0)]
                ops.append(("barrier",))
                if z:
                    ops.append(("z",0))
                if x:
                    ops.append(("x",0))
                ops.append(("barrier",))
                for i,axis in enumerate(basis):
                    if axis=="Y":
                        ops.append(("sdg",i))
                    if axis!="Z":
                        ops.append(("h",i))
                ops += [("measure",i,i) for i in range(len(basis))]
                yield {"probe":probe,"basis":basis,"x":x,"z":z,"ops":ops}


def build(spec, circuit_type):
    """Pass lqcloud.QuantumCircuit as circuit_type in the experiment environment."""
    n = len(spec["basis"])
    c = circuit_type(n,n)
    for name,*args in spec["ops"]:
        getattr(c,name)(*args)
    return c


def mixture_weights(x,z):
    if not (0 <= x <= 1 and 0 <= z <= 1):
        raise ValueError("Both probabilities must lie in the unit interval.")
    return {(i,j): (x if i else 1-x)*(z if j else 1-z)
            for i,j in product((0,1), repeat=2)}


if __name__=="__main__":
    import json
    from pathlib import Path
    records = list(settings())
    assert len({(s["probe"],s["basis"],s["x"],s["z"]) for s in records})==len(records)==48
    Path(__file__).with_name("settings.json").write_text(json.dumps(records,indent=2),encoding="utf-8")
