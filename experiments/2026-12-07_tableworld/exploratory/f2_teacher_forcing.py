"""Minimal brute force for the chain family (F2) under teacher forcing.

World: the item sits in one of 4 containers (uniform); mech is a permutation of 4 mechanisms over the containers.
Memories: stow-demo (reveals the item's container), right open-demo (reveals the mechanism of the item's container).
Loss: sum over target tokens of -log P(token | context, earlier target tokens)  (teacher forcing / chain rule).
Gain of a memory set = loss(no memories) - loss(that set). Analysis written after the registered run; exploratory.
"""
import itertools, math

C = range(4)
WORLDS = [(loc, mech) for loc in C for mech in itertools.permutations(C)]  # uniform prior, 96 worlds


def loss(target, known, true):
    loc_t, mech_t = true
    live = [w for w in WORLDS
            if ("stow" not in known or w[0] == loc_t)
            and ("open" not in known or w[1][loc_t] == mech_t[loc_t])]   # open-demo: mechanism of container loc_t
    total = 0.0
    for tok in target:
        val = {"REACH": lambda w: w[0], "OPEN": lambda w: w[1][w[0]]}[tok]
        hit = [w for w in live if val(w) == val(true)]
        total += -math.log(len(hit) / len(live))
        live = hit                                                        # teacher forcing: condition on the token
    return total


def gains(target):
    out = {}
    for name, known in (("stow alone", {"stow"}), ("open alone", {"open"}), ("both", {"stow", "open"})):
        g = [loss(target, set(), w) - loss(target, known, w) for w in WORLDS]
        out[name] = sum(g) / len(g)
    return out


for label, target in (("as registered:  REACH c ; OPEN m", ["REACH", "OPEN"]),
                      ("REACH dropped:  OPEN m", ["OPEN"]),
                      ("order swapped:  OPEN m ; REACH c", ["OPEN", "REACH"])):
    g = gains(target)
    kind = "complement (each alone 0)" if g["stow alone"] < 1e-12 and g["open alone"] < 1e-12 else \
           ("additive" if abs(g["stow alone"] + g["open alone"] - g["both"]) < 1e-9 else "mixed")
    print(f"{label:36s} stow alone {g['stow alone']:.4f}  open alone {g['open alone']:.4f}  both {g['both']:.4f}  -> {kind}")
print("log 4 =", round(math.log(4), 4))
