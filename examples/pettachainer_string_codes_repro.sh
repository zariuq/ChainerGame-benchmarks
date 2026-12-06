#!/bin/bash
# PeTTaChainer master (33cca343, pettachainer/metta/prolog/runtime_state.pl) packs a set's evidence ids into a string, one character per id
# (ev_intern: string_codes(Order, Ids)), and its comment says at most 1,114,111 entries can be interned. From 10.1.8
# on, SWI-Prolog rejects the surrogate codes 0xD800-0xDFFF as characters on every platform, so the first set holding
# evidence entry 55,296 raises a type error: a run stops once it has interned 55,295 evidence entries. Earlier
# releases, the stable 10.0.2 included, reject the surrogates only on Windows and elsewhere first reject 1,114,112.
# The same packing, alone:
#
#   pettachainer_string_codes_repro.sh [swipl]
SWIPL=${1:-swipl}
"$SWIPL" -q -g '
    Pack = [Ids]>>(string_codes(S, Ids), string_codes(S, Back), Back == Ids),
    forall(member(Id, [1, 55295, 55296, 57343, 57344, 1114111, 1114112]),
           ( catch((call(Pack, [Id]) -> R = packs ; R = differs), error(E, _), R = E),
             format("id ~w: ~w~n", [Id, R]) )),
    % the first id a run of fresh entries cannot pack
    ( between(1, 1114112, N), \+ catch(call(Pack, [N]), _, fail) -> format("first id that fails: ~w~n", [N]) ; true )' -t halt
