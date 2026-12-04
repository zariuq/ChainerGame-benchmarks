"""lib_pln (trueagi-io/PLN 4405956): its induction and abduction rules pass the node probabilities of the middle term
and of the predicate in each other's places.

Induction: (|- ((C -> A) T1) ((C -> B) T2)) concludes A -> B with (Truth_Induction (STV A) (STV B) (STV C) T1 T2).
Truth_Induction's own argument names, (sA sB sC sBA sBC), read B as the middle term; the rule's middle term is C.
Abduction: (|- ((A -> C) T1) ((B -> C) T2)) concludes A -> B with (Truth_Abduction (STV A) (STV B) (STV C) T1 T2),
again with the middle term C in the function's predicate place.

The check: random joint distributions over A, B, C with A and B independent given C and given not C (the
independence condition of both rules), the exact P(B | A), and each function called as the rule calls it and with
the middle term's and predicate's probabilities exchanged.
"""
import random


def induction_fn(sA, sB, sC, sBA, sBC):  # Truth_Induction's strength, verbatim
    return sBA * sBC * sB / sA + (1 - sBA * sB / sA) * (sC - sB * sBC) / (1 - sB)


def abduction_fn(sA, sB, sC, sAB, sCB):  # Truth_Abduction's strength, verbatim
    return sAB * sCB * sC / sB + sC * (1 - sAB) * (1 - sCB) / (1 - sB)


rng = random.Random(7)
worst = dict.fromkeys(["induction as called", "induction exchanged", "abduction as called", "abduction exchanged"], 0.0)
for _ in range(2000):
    pc = rng.uniform(0.05, 0.95)
    a1, a0, b1, b0 = (rng.uniform(0.05, 0.95) for _ in range(4))  # P(A|C), P(A|~C), P(B|C), P(B|~C)
    pA, pB = a1 * pc + a0 * (1 - pc), b1 * pc + b0 * (1 - pc)
    exact = (a1 * b1 * pc + a0 * b0 * (1 - pc)) / pA
    cA, cB = a1 * pc / pA, b1 * pc / pB  # P(C|A), P(C|B)
    for name, value in (("induction as called", induction_fn(pA, pB, pc, a1, b1)), ("induction exchanged", induction_fn(pA, pc, pB, a1, b1)),
                        ("abduction as called", abduction_fn(pA, pB, pc, cA, cB)), ("abduction exchanged", abduction_fn(pA, pc, pB, cA, cB))):
        worst[name] = max(worst[name], abs(value - exact))
for name, value in worst.items():
    print(f"{name:22} largest error {value:.3g}")
