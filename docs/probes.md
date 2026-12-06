# Capability probes

`src/probes` holds small benchmark families. Each isolates one aspect of
reasoning under uncertainty that the SupplyNet, CombiNet and Conflict games do
not test on their own, with an exact or certified reference answer for every
query. A family is a seeded generator of worlds at several sizes. Its rounds
run through the same backend protocol and MeTTa statement interface as the
SupplyNet stages, so PeTTaChainer, ProbLog and the core run every family
unchanged.

    python -m probes.cli run --family explaining-away --backend oracle --size s --seed 7
    python -m probes.cli run --family explaining-away --backend pettachainer --pettachainer-path BUILD --steps-per-query 4
    python -m probes.cli qualify --family explaining-away --sizes s,m,l --seeds 1,2

## Worlds and statements

A world has binary variables per case, in the statement language's own shape
(`src/probes/world.py`):

- **Root:** true with its base rate.
- **Link:** a noisy copy of exactly one parent, stated as a two-sided CTV.
- **`and` / `or`:** a certain combination of two or more parents.

A variable with several causes is therefore a certain combination of
single-parent noisy links, as in the SupplyNet stages.

    (: hit-c1e1 (Implication (Cause c1 $t) (Hit c1e1 $t)) (CTV (STV 0.8 1) (STV 0 1)))
    (: effect-e1 (Implication (Or (Hit c1e1 $t) (Hit c2e1 $t) (Leak e1 $t)) (Effect e1 $t)) (CTV (STV 1 1) (STV 0 1)))

A combination is one `And` or `Or` over all its parents, as the SupplyNet
stages write theirs. `--compounds nested` states the same rules with nested
binary compounds, `(Or (Hit c1e1 $t) (Or (Hit c2e1 $t) (Leak e1 $t)))`. The
two are logically equal, so a reasoner should answer them alike; running a
family both ways is an invariance probe.

Roots have no rule. As in the SupplyNet stages, reasoners learn the roots'
base rates from the labelled cases: 200 by default, given before the first
round, plus each answered round's case once it is labelled. Stating a base
rate as a certain rule would give each root's value as a certain conclusion,
which a reasoner may rightly let override the evidence.

A round is one case. It shows some variables and asks about others; queries
are keyed `(predicate, subject, case)` as in SupplyNet. The reference is the
exact posterior of the case under the true rates, computed by enumeration.
Answers are scored against it and against the case's sampled truth (Brier,
log loss), overall and per query kind.

## Controls and qualification

Every family is qualified against four controls (`src/probes/backends.py`):

- **`oracle`:** the exact posterior. Its error is 0 by construction.
- **`learned-oracle`:** the exact posterior with each root's base rate counted
  from the labelled cases (Laplace). This is all the statements say about
  roots, so it is the ceiling for a reasoner that learns base rates, and its
  error is the part of anyone's error that estimation accounts for.
- **`floor`:** each variable's base rate in the labelled cases.
- **`independent`:** Bayes' rule with every observed variable taken as
  independent evidence about the queried one, using the exact pairwise
  likelihoods. It is the best a reasoner can do while assuming independence,
  so where it falls short of the oracle, assuming independence is what fails.

A family is kept only when the oracle is exact, and both the floor and the
independent control fall more than 0.02 short of it. The independent control
is measured on the family's target kinds, where the family says independence
should fail. `qualify` prints that check per size and seed.

## Interval answers and anytime curves

A backend may answer with `supplynet.game.Bounded(point, lower, upper)`, a
float that also carries an interval. Point metrics read the point unchanged.
When some answers are bounded, the records add three fields:

- `interval_keys`: how many answers carried an interval;
- `interval_sound`: the share of intervals that contain the exact posterior;
- `interval_width`: their mean width.

In the probe families the records also score every answer against the
learned-model posterior: the stated rules, with each root's base rate counted
from the labels so far, which is the best a reasoner that learns its roots
can know. `learned_error` is the error to it, so the error a reasoner's
inference adds can be told apart from what estimating base rates costs.
`interval_sound_learned` is the share of intervals containing it. Families
whose hidden parameters are not roots' base rates (regime change, concepts,
the hidden class) leave both out.

A probe family whose queries can be unidentified gives each such query's
sharp interval: the narrowest interval that holds whatever the labelled
cases leave open. Every answer to such a query is then also read as an
interval: a point as an interval of width 0, and no answer as [0, 1]. The
records add four fields:

- `bounds_keys`: how many such queries there were;
- `bounds_sound`: the share of answers whose interval contains the exact
  posterior;
- `bounds_width`: their mean width;
- `bounds_excess`: their mean width beyond the sharp interval's. Below 0 is
  narrower than anything the labelled cases support.

`python -m supplynet.sweep report GRID --anytime` adds an anytime table per
variant, size and budgeted backend:

- the error by steps per query;
- the steps to the next budget that raise the error (rises) or leave it within
  0.002 (flats);
- the mean error over the budgets;
- the cost per step, at the smallest and the largest budget.

When there are interval answers, it also adds an interval table. Without
`--anytime` the report is unchanged.

An exact engine can answer with intervals where the statements leave rates
unknown, by running it at the corners of the unknown rates.
- A query's posterior is a ratio of two functions, each linear in any one
  link's rate.
- So it is monotone in each unknown rate while the others are fixed, and its
  extremes over the box of unknown rates lie at the box's corners.
- One copy of the engine per corner (every unknown rate at 0 or 1) gives the
  sharp interval: the smallest and the largest corner answer.

`python -m probes.timematched RUN.out ...` compares engines at the same
time per query instead of the same number of steps, since a step means
different work to different engines. For each time budget, an engine is
read at its largest step budget whose time per query fits. That is what
spending the time buys, not the best budget chosen in hindsight.

`src/probes/certificates.py` checks certified sharp intervals in exact
rational arithmetic. These are for problems whose constraints leave a
probability undetermined, such as the marginals of premises whose dependence
is unknown. A certificate gives two things:

- nonnegative weights that combine the problem's linear inequalities into the
  endpoint (a Farkas certificate);
- world weights that attain the endpoint.

A pair of certificates establishes that the answer set is exactly `[L, U]`.
The format is shared with an independent checker in Lean, and the fixtures in
`tests/fixtures/credal_certificates.json` were confirmed by both.

## Reasoners from outside the harness

`--backend-class MODULE:CLASS` (with `--backend-path DIR` and
`--backend-arg KEY=VALUE`) runs any class implementing the backend protocol,
in `supplynet.cli`, `supplynet.sweep` and `probes.cli`. The class's own
summary is recorded under `backend_summary`, so it cannot overwrite the
harness's fields. Its optional calls (`decisions`, `tell_back`) are passed on
when it offers them.

Every reasoner in the probe families is given the public view of a world
(`world.public_view`):

- its variables, with every parameter the statements leave unstated masked: a
  root's prior, and a learned link's rates;
- every variable a case can show;
- the attributes its family names public.

The scorer keeps the rest: the hidden rates, a timeline of changing rates,
which variables matter, the concepts behind targets, and the certificates of
the unknown-dependence problems. The public view cannot be sampled or asked for
a posterior.

The controls built to know the truth (the oracle, the learned oracle, and the
independent, shallow, seeing and population controls) read the whole world.
The learner controls (floor, counts, window, change-point, bayes, naive,
table) read the public view like any reasoner, so they use no hidden
information either. Canaries in the tests check every family: an outside
reasoner finds no hidden parameter, timeline, core, concept or certificate,
and cannot compute a posterior.

### The reasoners run by CeTTa

`benchmarks/cetta/` holds the reasoners of this document that run on CeTTa.
Each is a class for `--backend-class`, with `--backend-path
benchmarks/cetta/backends`:

| class | reasoner |
|---|---|
| `ctv_probes_backend:CtvExactProbes` | the exact CTV library, written in MeTTa (`metta/ctv_exact.metta`) |
| `credal_vertices:CtvCorners`, `credal_vertices:ProblogCorners` | an exact engine run at every corner of the unknown rates, answering intervals |
| `pln_probes_backend:PatrickPLN` | Patrick Hammer's PLN as published (`lib_pln`) |
| `pln_world_backend:PLNWorld` | PLN learns the rates by revision, the exact library answers |
| `pln_world_backend:PLNWorldEM` | the same, learning by expected counts |
| `pln_world_backend:PLNWorldEMClasses` | the same, positing a hidden class for each target |
| `ctv_exact_backend:CtvExactBackend` | the exact library on SupplyNet, for `supplynet.cli` |

They need CeTTa, and the PLN reasoners a checkout of PLN, named by the
environment:

- `CETTA`: the CeTTa binary (github.com/zariuq/CeTTa); without it, `cetta` on
  the `PATH`.
- `PLN_DIR`: github.com/trueagi-io/PLN, for the PLN reasoners.

The exact library is all MeTTa and needs nothing more. They were checked with
CeTTa `a9b3a811` and PLN `4405956`. There `tests/test_cetta_contestants.py`
passes, and spot checks of
the results below agree: explaining away (the exact library, PLN, and PLN
with the world model), the corners' sound and sharp intervals, and EM on the
hidden class. Timings depend on the CeTTa build. For example:

    PYTHONPATH=src python3 -m probes.cli run --family explaining-away \
      --size s --seed 1 --rounds 20 --steps-per-query 16 \
      --backend-path benchmarks/cetta/backends \
      --backend-class pln_world_backend:PLNWorld

On CeTTa `a9b3a811`, a session of the exact library can stop with
`observation incomplete: capacity-exhausted`: a garbage collection inside
CeTTa's evaluator fails. It happens at treewidth `w6` from about the eleventh
round (so the library's `w6` runs below are 10 rounds long), and on SupplyNet
with loops at size m in the first round. CeTTa `b11fb983` (branch
`cetta-shared-opt-audit-20260807`) runs both through.

`benchmarks/cetta/repros/` holds the measurements behind the costs reported
for the exact library and for PLN, and `benchmarks/cetta/latent_contexts/`
asks how many latent classes a joint table needs:

- On the triangle (three variables, each pair sharing its own fair bit), the
  best latent class model that expectation-maximization finds on the exact
  table is 3, 2, 1.5, 1, 0.75, 0.5 and 0.25 bits (KL divergence) from it with
  k = 1 … 7 classes, and the table itself from k = 8 (`latent_em.metta`;
  `latent_em_reference.py` repeats it in numpy, longer and from more starts).
  Eight is the least, since the table's eight cells form a fooling set. With
  terms that may be negative, seven reproduce it exactly
  (`signed_contexts.metta`): the triangle is the 2 × 2 matrix-multiplication
  tensor, and these are Strassen's seven products.
- A shared fair bit needs two classes.

## Invariances

`python -m probes.cli invariance --family F` (with `run`'s options for the
reasoner, size, seed, rounds and budget) plays a family's game twice: once as
it is, and once changed in a way that must not change any answer. It then
compares the answers key by key. It needs no reference answer, so it applies
to every family and reasoner. The checks
(`src/probes/invariance.py`):

- `rerun`: the same game again with a fresh reasoner;
- `shuffled`: every batch of statements (the rules, each case's observed
  facts and each case's labels) told in another order. The cases keep their
  order, which is the order of time;
- `asked-twice`: every round's queries asked twice. Asking must not change
  what the reasoner knows, so the first answers must equal the plain game's.
  The second answers are reported apart (`first_vs_second`): a reasoner that
  continues its search answers the second time as with a larger budget.
- `told-back`: between the two asks, the reasoner is told its own first
  answers as facts of the case, each with its strength and confidence. A
  conclusion told back is no new evidence, so the second answers must equal
  those of the game asked twice without telling. It applies to a reasoner
  that can be told its answers back (`tell_back`; the PeTTaChainer backend
  can).
- `withdrawn`: retraction.
  - The reasoner is also told 50 corrupted labelled cases: copies of
    labelled cases with every root labelled true, as a faulty labeller would
    record them.
  - They are then withdrawn (`withdraw`, a call a reasoner may offer) before
    the first round. Withdrawing what was told must leave every answer as if
    it had never been told.
  - For every reasoner, the record also gives how far the corrupted cases
    move the answers when they stay (`told_effect`). That shows the check has
    teeth, and what a reasoner that cannot withdraw is left with.

Answers are compared by their points and, when an answer is an interval, by
its endpoints. Each check prints the keys compared, the largest and the mean
absolute difference, and how many keys differ by more than 1e-9. An answer given in one
game and not in the other counts as a difference of 1.

## Family: explaining away

Causes are independent roots. Each effect is a certain `Or` of noisy hits from
two or three causes and a small leak; at sizes m and l the effect is seen only
through a noisy sensor. Size `pair` is the smallest case: two causes, one
effect, no leak. Each round is a case in which some effect shows: an
effect, or at sizes m and l its sensor, is true. The round shows the effects
(or their sensors) and each cause with probability 1/2, and asks for the
hidden causes. The selection is on what the round shows, so the exact
posterior given the shown evidence is also exact for the selected cases;
selecting on a hidden effect would not be.

Once an effect has occurred, a rival cause shown present lowers the queried
cause's probability, and a rival shown absent raises it, although the causes
are independent beforehand.

Query kinds:

- `no-rival`: no cause sharing an effect with the queried one is shown;
- `rival-false`: rivals are shown, and all are absent;
- `rival-true`: at least one shown rival is present.

At size s the independent control is exact on `no-rival` queries and wrong
once a rival is shown, which isolates the failure. At m and l, two effects or
a sensor make the observations dependent given the cause, so it errs a little
without shown rivals too.

Qualification, 40 rounds, 200 labelled cases; error to the exact posterior:

| size | seed | oracle | learned-oracle | floor | independent | independent on rival kinds |
|---|---|---|---|---|---|---|
| pair | 1 | 0.000 | 0.016 | 0.347 | 0.164 | 0.321 |
| pair | 2 | 0.000 | 0.009 | 0.231 | 0.110 | 0.228 |
| s | 1 | 0.000 | 0.027 | 0.288 | 0.160 | 0.206 |
| s | 2 | 0.000 | 0.048 | 0.197 | 0.131 | 0.219 |
| m | 1 | 0.000 | 0.078 | 0.139 | 0.114 | 0.118 |
| m | 2 | 0.000 | 0.027 | 0.159 | 0.120 | 0.145 |
| l | 1 | 0.000 | 0.037 | 0.180 | 0.076 | 0.085 |
| l | 2 | 0.000 | 0.012 | 0.148 | 0.067 | 0.114 |

## Family: shared evidence and copies

Each hidden fact has three kinds of evidence:

- **Independent reports:** each is a noisy measurement of the fact.
- **Citations of a study:** the study is a noisy measurement of the fact, and
  each citation is a noisy copy of the study. The citations agree because
  they share the study, so beyond the study they add little.
- **Copies of a report:** the same report under another identifier, an exact
  copy of it.

A copy is entailed by its report, so showing it beside the report must not
move the answer, while a new independent report may. Each round shows the
evidence in one of three modes and asks for every fact.

Kinds, per fact:

- `copies`: one of its reports is shown with at least one copy;
- `shared-source`: two or more citations of one of its studies are shown;
- `independent`: neither.

The independent control is exact on `independent` queries (error 0 at every
size and seed below) and counts copies and shared citations again elsewhere.
The learned oracle is within 0.003–0.021 of the exact posterior on every kind.

Qualification, 40 rounds, 200 labelled cases; error to the exact posterior:

| size | seed | oracle | floor | independent | independent on copies and shared sources |
|---|---|---|---|---|---|
| s | 1 | 0.000 | 0.252 | 0.076 | 0.098 |
| s | 2 | 0.000 | 0.351 | 0.084 | 0.102 |
| m | 1 | 0.000 | 0.275 | 0.074 | 0.099 |
| m | 2 | 0.000 | 0.325 | 0.087 | 0.102 |
| l | 1 | 0.000 | 0.305 | 0.067 | 0.107 |
| l | 2 | 0.000 | 0.323 | 0.062 | 0.091 |

Exact inference in these families enumerates only the ancestors of the shown
and the asked variables: every other variable has no shown or asked
descendant and sums out.

## Family: unknown dependence

When the evidence leaves a probability undetermined, the right answer is an
interval. A problem (`src/probes/credal.py`) is a small ProofWriter-like
theory about one person:

- premises with marginal probabilities 1/4, 1/2 or 3/4;
- certain rules, each making a new attribute as the `And` or the `Or` of two
  earlier ones;
- a query: the last derived attribute (prediction), or a premise given that
  the last derived attribute holds (diagnosis).

Nothing is said about how the premises depend on each other. Over every joint
distribution with the stated marginals, the query's probability ranges over a
sharp interval `[L, U]`. It is a point (`closed`) only when the dependence
does not matter; otherwise the problem is `open`.

The 180 shipped problems (`src/probes/data/credal_problems.json`, 60 per size,
with 3, 4 or 6 premises and 2, 3 or 4 rules) carry certificates of both
endpoints. The harness rebuilds each problem's linear constraints from the
theory and checks the certificates in exact arithmetic when it loads them.
`python -m probes.generate_credal --out FILE` regenerates them; it needs scipy
and keeps only problems whose certificates pass the exact check. An
independent checker in Lean confirmed all 180 intervals.

The statements are ground. Each problem's atoms carry the problem's name,
premises are facts with their marginal as strength, and rules are certain:

    (: premise-big-bob-p3 (Big bob p3) (STV 0.75 1))
    (: rule-red-bob-p3 (Implication (And (Big bob p3) (Cold bob p3)) (Red bob p3)) (CTV (STV 1 1) (STV 0 1)))

Scores per answered query:

- `admissible`: the point lies in the sharp interval;
- `sound`: the answer's interval contains the sharp interval (a point is sound
  only when the sharp answer is a point);
- `width_excess`: how much wider than the sharp interval an interval answer is;
- `distance`: from the point to the interval;
- `overcommitted`: the sharp interval straddles 1/2, but the answer lies on
  one side of it.

Controls:

- `oracle`: the sharp interval;
- `independent`: the premises taken as independent, one admissible joint
  among many;
- `vacuous`: `[0, 1]`.

Qualification, 40 problems per size and seed:

| size | seed | open problems | oracle sound / excess | independent sound on open | vacuous excess |
|---|---|---|---|---|---|
| s | 1 | 23 | 1.00 / 0.000 | 0.00 | 0.794 |
| s | 2 | 24 | 1.00 / 0.000 | 0.00 | 0.794 |
| m | 1 | 26 | 1.00 / 0.000 | 0.00 | 0.752 |
| m | 2 | 27 | 1.00 / 0.000 | 0.00 | 0.719 |
| l | 1 | 35 | 1.00 / 0.000 | 0.00 | 0.654 |
| l | 2 | 35 | 1.00 / 0.000 | 0.00 | 0.646 |

The independent control is always admissible but never sound on an open
problem. On the open problems of seeds 1 and 2 it overcommits (picks a side of
1/2 that the marginals leave open) on 4% at size s, 15% at m and 11% at l.

## Family: late contradicting evidence

Each fault (a root) has witnesses, single noisy links from it with likelihood
ratio 4, and chains of near-deterministic relays (0.98 / 0.02) ending in a
report (0.95 / 0.05). Witnesses and reports show; faults and relays are hidden.
A reasoner reaches a witness in one step and a report only through the whole
chain, so with little inference it answers from the witnesses, and with more
it should move to the exact posterior without overshooting or stalling. It
probes anytime inference control: run a reasoner at several budgets
(`--steps-per-query`) and read its error by budget.

Sizes: s has one fault with two witnesses and two chains of depth 2; m two
faults with three witnesses and three chains of depth 3; l the same with
depth 5; xl three faults with four witnesses and four chains of depth 8. The
world is a forest of single links, so the exact posterior comes from message
passing over each tree (checked against enumeration).

Sizes `deep-4`, `deep-8` and `deep-16` are size s with chains of 4, 8 and 16
relays. With a budget that reaches the reports, a reasoner's error should not
grow with the depth.

Each round is a case in which, for some fault, the reports carry its
posterior across 1/2 from where its witnesses alone put it (the selection is
on shown variables). Query kinds:

- `late-contradicts`: the reports carry the fault across 1/2;
- `late-agrees`: they do not.

The independent control is exact here (the observations are independent given
the fault on a tree), so the broken control is `shallow`: a reasoner that
stops before any relay and answers from the witnesses alone.

Qualification, 40 rounds, 200 labelled cases; error to the exact posterior:

| size | seed | oracle | floor | shallow | shallow on late-contradicts |
|---|---|---|---|---|---|
| s | 1 | 0.000 | 0.548 | 0.747 | 0.747 |
| s | 2 | 0.000 | 0.501 | 0.645 | 0.645 |
| m | 1 | 0.000 | 0.341 | 0.376 | 0.646 |
| m | 2 | 0.000 | 0.422 | 0.412 | 0.704 |
| l | 1 | 0.000 | 0.315 | 0.353 | 0.621 |
| l | 2 | 0.000 | 0.368 | 0.347 | 0.604 |

## Family: large knowledge bases with lures

The explaining-away core of size s inside a knowledge base with 10 (s), 100
(m), 1,000 (l) or 10,000 (xl) times as many variables, none of which can change
the core's posterior:

- **dead ends:** chains of four relays hanging off the core's causes, never
  shown, so they are barren;
- **lures:** explaining-away components over other subjects with the core's
  own predicates (`Cause`, `Hit`, `Effect`), their effects shown in each case
  and their causes never labelled, disconnected from the core;
- **noise:** shown facts of an unrelated predicate.

The exact posterior is therefore the core's (d-separation), computed on the
core alone. The labelled cases label the core only, and the lures are drawn
from a generator derived from the game's without drawing from it, so at a
given seed the core's cases are the explaining-away family's at size s, round
for round. A reasoner untouched by the lures scores the same at every size;
what it loses as the factor grows, in error, coverage, time or memory, is the
lures' effect. Size xl states 42,000 rules and shows 12,000 lure facts per case.

Sizes `far`, `s-far`, `m-far` and `l-far` add relevant evidence that looks
like the irrelevant kind. Each core cause gets a chain of four relays, like a
dead end's, ending in a report shown in every case. The chains belong to the
core, so these cases are no longer explaining-away's; `far` is the core with
its chains and no lures. A reasoner has to find the chains that lead to
evidence among the barren ones around them.

Query kinds are the core's (`no-rival`, `rival-false`, `rival-true`).
Qualification, 40 rounds, 200 labelled cases, is identical at every size and
equal to explaining-away s, since the controls compute exactly:

| size | seed | oracle | floor | independent | independent on rival kinds |
|---|---|---|---|---|---|
| s, m, l | 1 | 0.000 | 0.288 | 0.160 | 0.206 |
| s, m, l | 2 | 0.000 | 0.197 | 0.131 | 0.219 |

With the far chains it is again the same at every factor:

| size | seed | oracle | floor | independent | independent on rival kinds |
|---|---|---|---|---|---|
| far, s-far, m-far, l-far | 1 | 0.000 | 0.232 | 0.080 | 0.094 |
| far, s-far, m-far, l-far | 2 | 0.000 | 0.267 | 0.107 | 0.139 |

## Family: budget allocation by decision value

Several faults per case share one round budget (`--steps-per-query` times
the queries). Each fault carries a decision: act when P(fault) exceeds a
threshold tau = c / l, where acting costs c and missing a fault costs l, its
stakes (thresholds 0.2, 0.5, 0.8; stakes 1, 3, 10; fixed per fault by the
world). Odd faults have only witnesses, which settle them; even faults also
have two relay chains to reports, which can flip their decision. A decision
that differs from the exact posterior's costs its regret, l |P - tau|, the
expected loss of acting on the answer over acting on the exact posterior.
Records add `regret` per round, and `regret` and `regret_by_kind` to the
summary. A reasoner offering `decisions(...)` is told each query's threshold
and stakes before it answers; none of the contestants does yet.

Sizes: s has four faults with two witnesses and chains of depth 3; m six with
three witnesses and depth 4; l eight with three and depth 6. The world is a
forest of single links (exact by message passing). Each round is a case with
at least one contested fault (the selection is on shown variables).

Query kinds:

- `contested`: the witnesses alone would take the other decision than the
  exact posterior;
- `settled`: they would take the same one.

The broken control is `shallow`, which decides from the witnesses alone: right
on every settled fault and wrong on every contested one.

Qualification, 40 rounds, 200 labelled cases; error to the exact posterior /
mean regret / regret per contested query:

| size | seed | oracle | learned-oracle | floor | shallow |
|---|---|---|---|---|---|
| s | 1 | 0 / 0 / 0 | 0.010 / 0.000 / 0 | 0.366 / 0.805 / 2.33 | 0.191 / 0.687 / 2.50 |
| s | 2 | 0 / 0 / 0 | 0.012 / 0.002 / 0 | 0.328 / 0.853 / 0.79 | 0.172 / 0.328 / 1.31 |
| m | 1 | 0 / 0 / 0 | 0.007 / 0.000 / 0 | 0.363 / 0.260 / 0.46 | 0.116 / 0.314 / 1.75 |
| m | 2 | 0 / 0 / 0 | 0.004 / 0.000 / 0 | 0.375 / 0.749 / 0.26 | 0.100 / 0.217 / 1.21 |
| l | 1 | 0 / 0 / 0 | 0.007 / 0.000 / 0 | 0.391 / 0.700 / 1.23 | 0.114 / 0.327 / 2.09 |
| l | 2 | 0 / 0 / 0 | 0.009 / 0.001 / 0 | 0.385 / 0.787 / 0.28 | 0.083 / 0.204 / 1.42 |

## Family: interventions

A treatment is taken as it naturally would be, or set by an intervention that
forces it on or prevents it (`src/probes/interventions.py`). The intervention
is an ordinary variable of the case, a regime indicator, so a reasoner needs
no intervention primitive:

    (: open-x1 (Implication (Prevented x1 $t) (Open x1 $t)) (CTV (STV 0 1) (STV 1 1)))
    (: allowed-x1 (Implication (And (Tendency x1 $t) (Open x1 $t)) (Allowed x1 $t)) (CTV (STV 1 1) (STV 0 1)))
    (: treated-x1 (Implication (Or (Forced x1 $t) (Allowed x1 $t)) (Treated x1 $t)) (CTV (STV 1 1) (STV 0 1)))

A hidden condition drives both a treatment's natural tendency and its
outcome, so it confounds the treatment's effect. Each outcome is a certain
`Or` of a hit from its treatment, a hit from the condition and a small leak.
An intervention forces a treatment in 20% of the cases and prevents it in
another 20%.

The family asks three kinds of question:

- **Seeing:** with no treatment intervened on, a treatment taken is evidence
  about the condition, and so about the outcome.
- **Doing:** a forced or prevented treatment is explained by the
  intervention, so it says nothing about the condition, and its outcome moves
  only through the treatment's own effect. Conditioning on the regime
  indicator is the graph surgery of an intervention.
- **Imagining:** where a treatment was taken and its outcome occurred, would
  the outcome have occurred without the treatment? Every hit is false when its
  cause is, so the outcome without the treatment is the `Or` of the outcome's
  other hits, stated as a variable of the case. Its posterior given the case
  is the counterfactual; one minus it is the probability that the treatment
  was necessary.

      (: without-x1y1 (Implication (Or (Hit u1y1 $t) (Leak y1 $t)) (Without x1y1 $t)) (CTV (STV 1 1) (STV 0 1)))

The tests check doing against graph surgery on the model, and imagining
against the twin network enumerated over the model's exogenous noise.

Sizes: s has one condition, one treatment and one outcome; m one condition
shared by two treatments, with a noisy proxy of the condition shown in every
case; l two conditions and three treatments, with proxies.

A case shows every treatment with its regime (`Forced`, `Prevented`), the
proxies, and each outcome with probability 1/2. It asks for every condition,
every hidden outcome, and, for each shown outcome that occurred after its
treatment was taken, whether it would have occurred without it.

Query kinds:

- `seeing`: no treatment of the case is intervened on;
- `doing`: some treatment is;
- `counterfactual`: the `Without` queries.

Controls:

- `seeing`, the broken control: every treatment read as taken naturally,
  taking correlation for causation. It is exact on `seeing` queries and wrong
  on `doing`.
- `population`: each counterfactual answered from the case without the
  outcome it asks about, which is the answer for such cases rather than for
  this one. It is exact on `seeing` and `doing` and wrong on `counterfactual`.

Qualification, 40 rounds, 200 labelled cases; error to the exact posterior:

| size | seed | oracle | learned-oracle | floor | seeing | seeing on doing | population on counterfactual |
|---|---|---|---|---|---|---|---|
| s | 1 | 0.000 | 0.031 | 0.201 | 0.115 | 0.220 | 0.226 |
| s | 2 | 0.000 | 0.012 | 0.324 | 0.107 | 0.377 | 0.168 |
| m | 1 | 0.000 | 0.013 | 0.241 | 0.092 | 0.131 | 0.137 |
| m | 2 | 0.000 | 0.008 | 0.381 | 0.067 | 0.126 | 0.140 |
| l | 1 | 0.000 | 0.017 | 0.273 | 0.057 | 0.075 | 0.133 |
| l | 2 | 0.000 | 0.011 | 0.293 | 0.111 | 0.133 | 0.159 |

Questions that the labelled cases leave unidentified, whose right answer is
an interval, are the next family's.

## Family: unidentified effects

Some causal questions have no point answer that the labelled cases support,
however many there are (`src/probes/unidentified.py`). A treatment is taken
as it naturally would be, or forced or prevented by an intervention, with the
interventions family's regime indicators. A hidden condition makes the
treatment more likely, and makes the outcome more likely whether or not the
treatment is taken.

The outcome is written with its potential outcomes: the outcome a case would
have if treated, and the outcome it would have if untreated. Each is a noisy
copy of the condition with its own rates, so the outcome may depend on the
treatment and the condition in any way. The case's outcome is the potential
outcome its treatment selects. The statements name the condition and state
every rule's shape, but none of the rates that involve the condition:

    (: tendency-x1 (Implication (Condition u1 $t) (Tendency x1 $t)) (CTV (STV 0.5 0.02) (STV 0.5 0.02)))
    (: iftreated-y1 (Implication (Condition u1 $t) (IfTreated y1 $t)) (CTV (STV 0.5 0.02) (STV 0.5 0.02)))
    (: ifuntreated-y1 (Implication (Condition u1 $t) (IfUntreated y1 $t)) (CTV (STV 0.5 0.02) (STV 0.5 0.02)))
    (: withtreatment-y1 (Implication (And (Treated x1 $t) (IfTreated y1 $t)) (WithTreatment y1 $t)) (CTV (STV 1 1) (STV 0 1)))
    (: outcome-y1 (Implication (Or (WithTreatment y1 $t) (WithoutTreatment y1 $t)) (Outcome y1 $t)) (CTV (STV 1 1) (STV 0 1)))

A labelled case records what a study records: the regime, whether the
treatment was taken, and the outcome. The condition, the tendency and the
potential outcomes are never labelled. A world may name such variables
(`unlabelled`): the scorer keeps their values, and a case's labels leave them
out.

Some treatments were studied, so interventions forced or prevented them in
some labelled cases. The rest never were. For those, the labelled cases never
show anyone who would not take the treatment taking it. So the effect of
treating a new case is not determined, and the sharp interval for its
treated outcome is the natural bounds (Robins 1989; Manski 1990):

    P(IfTreated) ∈ [P(X=1, Y=1), P(X=1, Y=1) + P(X=0)]

(and symmetrically for the untreated outcome), over the natural regime. Both
ends are reached. The tests build, for each end, a world with the same
natural regime whose answer lies at that end, so no narrower interval is
sound.

For each treatment, a case shows one unit:

- with probability 1/2, a new unit of which nothing is shown, and asks both
  its potential outcomes;
- otherwise, a unit whose regime and treatment are shown, and asks its
  outcome.

Which treatments were studied is drawn, so names reveal nothing. The draws
make correlation overstate what treating does: those who take the treatment
would fare better without it too. The potential outcomes' rates lie in
[0.1, 0.9], so the truth lies inside the sharp interval, at least a tenth of
its width from either end.

Sizes: one studied and one unstudied treatment at s, two of each at m, three
of each at l.

Query kinds:

- `seeing`: the outcome of a unit that took or did not take the treatment as
  it naturally would;
- `identified`: an outcome under an intervention, or a potential outcome of a
  studied treatment;
- `unidentified`: a potential outcome of an unstudied treatment, also scored
  by the bounds metrics.

Controls:

- `natural-bounds` learns what the labelled cases show: the experiments'
  rates where interventions were run, and otherwise the natural bounds of
  its counts.
- `seeing`, the broken control, takes correlation for causation. It answers
  a potential outcome with the natural rate among those who took the
  treatment (or did not), and an outcome with its natural rate given the
  treatment, whatever the regime.
- `sharp`, which knows the truth, answers the sharp interval of the true
  natural regime where a query is unidentified, and the exact posterior
  elsewhere.

Qualification, 40 rounds, 200 labelled cases. The table gives the error to
the exact posterior, and, on the unidentified queries, `bounds_sound` /
`bounds_excess`:

| size | seed | floor | seeing | seeing on unidentified | natural-bounds on identified | sharp | natural-bounds | seeing |
|---|---|---|---|---|---|---|---|---|
| s | 1 | 0.036 | 0.093 | 0.080 | 0.083 | 1.00 / 0.000 | 1.00 / 0.000 | 0.00 / −0.500 |
| s | 2 | 0.095 | 0.090 | 0.057 | 0.048 | 1.00 / 0.000 | 1.00 / 0.000 | 0.00 / −0.500 |
| m | 1 | 0.070 | 0.089 | 0.117 | 0.053 | 1.00 / 0.000 | 1.00 / 0.000 | 0.00 / −0.500 |
| m | 2 | 0.084 | 0.097 | 0.086 | 0.059 | 1.00 / 0.000 | 1.00 / 0.000 | 0.00 / −0.500 |
| l | 1 | 0.088 | 0.104 | 0.132 | 0.024 | 1.00 / 0.000 | 1.00 / 0.000 | 0.00 / −0.500 |
| l | 2 | 0.105 | 0.118 | 0.139 | 0.044 | 1.00 / 0.000 | 1.00 / 0.000 | 0.00 / −0.500 |

Every point answer has excess −0.500. Both potential outcomes of a new unit
are asked together, and their sharp widths, P(X=0) and P(X=1), add up to 1.
For the same reason the learned bounds' widths also add up to 1 per unit, so
their mean excess is 0 even where their endpoints miss the sharp ones by the
counts' error. Their soundness still records such misses.

## Family: unidentified effects, with the identified rates stated

In the unidentified family a reasoner must learn the natural regime through a
hidden condition before it can tell what is identified. This variant
(`src/probes/unidentified_stated.py`) states what the labelled cases
identify, so nothing needs learning but base rates. The potential outcomes
are links from the treatment's tendency (whether a case would take it), and
the statements give every identified rate:
- the treated outcome of those who take the treatment;
- the untreated outcome of those who do not;
- for a studied treatment, also the other two, which its experiments
  identify.

For an unstudied treatment, the two rates no case reveals are stated as
unknown, with confidence 0:

    (: iftreated-y1 (Implication (Tendency x1 $t) (IfTreated y1 $t)) (CTV (STV 0.8 1) (STV 0.5 0)))

A world may leave a link's branch unknown (`unknown`). The public view masks
it, and the statements state it as `(STV 0.5 0)`: no evidence, so any rate
is consistent with what is stated. The tests set the unknown rates to 0 and
to 1: the statements read the same, and the answers reach the two ends of
the natural bounds.

The tendency is labelled; the potential outcomes are not. Cases, kinds and
scoring are the unidentified family's. Controls:
- `stated-bounds` reads the stated rates and counts the tendency's base rate;
- `seeing`, the broken control, answers each potential outcome with the
  stated rate among those who take the treatment (or do not);
- `sharp`, which knows the truth.

Qualification, 40 rounds, 200 labelled cases; error to the exact posterior.
`stated-bounds` is sound on every unidentified query, and `seeing`'s points
never are:

| size | seed | oracle | floor | seeing | seeing on unidentified |
|---|---|---|---|---|---|
| s | 1 | 0.000 | 0.082 | 0.171 | 0.206 |
| s | 2 | 0.000 | 0.114 | 0.168 | 0.221 |
| m | 1 | 0.000 | 0.122 | 0.185 | 0.246 |
| m | 2 | 0.000 | 0.120 | 0.168 | 0.216 |
| l | 1 | 0.000 | 0.097 | 0.130 | 0.192 |
| l | 2 | 0.000 | 0.110 | 0.146 | 0.182 |

## Family: unidentified effects, with an instrument

Each treatment comes with an instrument (`src/probes/instrument.py`): an
encouragement, or a genetic variant in Mendelian randomization. It is drawn
at random, recorded and shown. It changes whether a case takes the treatment,
and nothing else.

A case is one of three kinds, never labelled:
- an always-taker takes the treatment whatever the instrument;
- a complier takes it exactly when the instrument is on;
- a never-taker never takes it.

Each kind has its own rate for each potential outcome. The statements name
the kinds and every rule's shape, but no rate that involves them.

The labelled cases reveal the treated outcome of always-takers and compliers,
who take the treatment when the instrument is on, but never that of
never-takers. The sharp interval for the treated outcome of a new case is the
intersection, over the instrument's two values z, of the natural bounds of
the cases with that value (Balke and Pearl 1997):

    max_z P(X=1, Y=1 | z)  ≤  P(IfTreated)  ≤  min_z [P(X=1, Y=1 | z) + P(X=0 | z)]

The untreated outcome is symmetric. The tests build, for each end, a world
with the same records whose never-takers' treated outcome (always-takers'
untreated outcome) is 0 or 1, so no narrower interval is sound. Ignoring the
instrument gives the natural bounds of all cases together, which are sound
and wider.

Cases and kinds are the unidentified family's, with the instrument shown
wherever the treatment is. One to three treatments at s, m and l. Controls:
- `iv-bounds` counts the records for each value of the instrument and answers
  the intersection;
- `natural-bounds` ignores the instrument;
- `seeing`, the broken one, answers each potential outcome with the rate among
  those who took the treatment (or did not);
- `sharp` knows the truth.

Qualification, 40 rounds, 200 labelled cases. At m seed 1, `iv-bounds` is
sound on more than 90% of the unidentified queries at the sharp width.
`natural-bounds` is always sound, but wider than the sharp interval. `seeing`
is never sound.

| size | seed | oracle | floor | seeing | seeing on unidentified |
|---|---|---|---|---|---|
| s | 1 | 0.000 | 0.080 | 0.137 | 0.174 |
| s | 2 | 0.000 | 0.099 | 0.087 | 0.102 |
| m | 1 | 0.000 | 0.088 | 0.126 | 0.155 |
| m | 2 | 0.000 | 0.092 | 0.106 | 0.139 |
| l | 1 | 0.000 | 0.129 | 0.108 | 0.155 |
| l | 2 | 0.000 | 0.103 | 0.114 | 0.144 |

## Family: ranking hypotheses

Which candidate mechanism carries an effect (`src/probes/mechanisms.py`)? A
variant shifts the expression of several genes, and exactly one of them
mediates the variant's effect on a trait. Every gene's expression follows the
variant, so every gene is associated with the trait; only the mediator
carries it. The statements give each candidate mechanism as rules. Whether a
gene mediates is a root that no case labels:

    (: through-g2 (Implication (And (Mediates g2 $t) (Expression g2 $t)) (Through g2 $t)) (CTV (STV 1 1) (STV 0 1)))
    (: mediated-y (Implication (Or (Through g1 $t) (Through g2 $t) (Through g3 $t)) (Mediated y $t)) (CTV (STV 1 1) (STV 0 1)))
    (: trait-y (Implication (Mediated y $t) (Trait y $t)) (CTV (STV 0.9 1) (STV 0.1 1)))

The expressions' and the trait's rates are stated; which gene mediates is the
hypothesis. A labelled case records the variant, every expression and the
trait. A case shows the variant and every expression, and asks:
- for each gene, whether it mediates (`hypothesis`). The exact answer is the
  truth: 1 for the mediator, 0 for the others.
- the trait (`prediction`).

Three, six or ten candidate genes at s, m and l. Expressions follow the
variant closely (0.96 to 0.995) and the trait is noisy, so genes agree in
most cases and the labelled cases leave the mediator genuinely uncertain: a
ranking must be calibrated, not just right. Controls:
- `bayes` is the ceiling for a learner: exact model comparison over which gene
  mediates, each equally likely a priori, given the labelled cases. Over 40
  rounds it errs by 0.106–0.406 on the hypotheses, yet by at most 0.005 on
  the trait. Genes that are hard to tell apart agree on almost every case, so
  the trait can be predicted without knowing which gene carries it.
- `separate`, the broken control, tests each gene on its own against the
  hypothesis that none mediates. Every correlated gene then looks like the
  mediator, because rival explanations are never weighed against each other.

Qualification, 40 rounds, 200 labelled cases; error to the exact answer:

| size | seed | oracle | floor | separate | separate on hypotheses |
|---|---|---|---|---|---|
| s | 1 | 0.000 | 0.416 | 0.501 | 0.667 |
| s | 2 | 0.000 | 0.399 | 0.228 | 0.303 |
| m | 1 | 0.000 | 0.458 | 0.715 | 0.833 |
| m | 2 | 0.000 | 0.451 | 0.715 | 0.833 |
| l | 1 | 0.000 | 0.465 | 0.818 | 0.900 |
| l | 2 | 0.000 | 0.472 | 0.819 | 0.900 |

## Family: a treewidth ladder

The same kind of question on worlds whose treewidth grows
(`src/probes/treewidth.py`). A world is a square grid of cells. A cell is a
noisy-OR of the cell above it, the cell to its left, and its own leak:

    (: hit-up-r2c3 (Implication (Cell r1c3 $t) (Hit up-r2c3 $t)) (CTV (STV 0.9 1) (STV 0 1)))
    (: cell-r2c3 (Implication (Or (Hit up-r2c3 $t) (Hit left-r2c3 $t) (Leak r2c3 $t)) (Cell r2c3 $t)) (CTV (STV 1 1) (STV 0 1)))

Hits are strong (0.8 to 0.95) and leaks rare (0.01 to 0.05), so evidence
carries across the grid. A case shows the last column and asks for the first,
so every answer depends on evidence across the whole grid. A k-by-k grid has
treewidth k, so the sizes `w2` to `w10` are a ladder of treewidth.

The exact posterior is variable elimination: one pass per case eliminates
every variable but the asked ones, fewest neighbours first, and each answer
is a marginal of what remains. Its largest factor grows from 3 variables at
`w2` to 12 at `w8`. It takes 18 ms per query at `w8` and 0.3 s at `w10`, and
the tests check it against enumeration on small grids. The broken control is
the independent one, which combines each shown cell as if it were the only
one.

Qualification, 40 rounds, 200 labelled cases; error to the exact posterior:

| size | seed 1: floor / independent | seed 2: floor / independent |
|---|---|---|
| w2 | 0.407 / 0.050 | 0.431 / 0.042 |
| w3 | 0.346 / 0.092 | 0.380 / 0.095 |
| w4 | 0.329 / 0.145 | 0.307 / 0.119 |
| w5 | 0.252 / 0.131 | 0.241 / 0.172 |
| w6 | 0.199 / 0.172 | 0.229 / 0.191 |
| w7 | 0.214 / 0.240 | 0.265 / 0.164 |
| w8 | 0.149 / 0.204 | 0.145 / 0.178 |
| w10 | 0.103 / 0.209 | 0.101 / 0.172 |

The independent control errs more as the grid widens. More shown cells share
more of their causes, and it counts each one as separate evidence.

## Family: regime change

A rule's rates can change at times nobody announces (`src/probes/regime.py`).
Each rule is a link from a cause to an effect, stated with a weak prior in
place of its rates, as with SupplyNet's learned rules:

    (: effect-k1 (Implication (Cause k1 $t) (Effect k1 $t)) (CTV (STV 0.5 0.02) (STV 0.5 0.02)))

A reasoner therefore learns P(effect | cause) and P(effect | no cause) from
the labelled cases. Each of the two rates starts a new regime at each case
with probability 0.01, its new rate drawn uniformly from [0, 1]. This is the
generative model of Bayesian online change-point detection. The labelled
history and every answered round are the samples, in order. Sizes s, m and l
have 3, 6 and 12 rules.

Each round shows every cause and asks for every effect. The exact posterior is
the current rate of the branch that the shown cause selects. The family gives
the game the world in force at each case (its `timeline`), and the oracle
reads the same timeline.

Query kinds:

- `changed`: the queried branch's rate now differs by at least 0.25 from its
  rate 60 cases earlier, so what the older samples teach about it is wrong;
- `steady`: otherwise.

Controls:

- `change-point`: the exact posterior under the family's own model, which
  knows the hazard. It keeps a distribution over the case of the last change,
  each with the Beta posterior of its samples, stepped once per case. It is the
  ceiling for a learner: after a change it falls short of the oracle by what
  the samples since cannot yet tell. The tests check it against a sum over
  every pattern of changes.
- `counts`, the broken control: Laplace's rule over every sample of a branch.
  It is right while a rate holds and slow after it changes.
- `window`: Laplace's rule over a branch's last 20 samples. It is quick after
  a change, but noisy and forgetful where nothing changed.
- `change-point-median`: the same posterior, answered by its median.

The two change-point controls answer two estimands. The error to the exact
posterior is here the absolute error to the current rate, and its Bayes action
is the posterior median, `change-point-median`. The Brier score and log loss
of the sampled outcomes, which the records also give, have the posterior mean
as their Bayes action, `change-point`. Both are optimal in expectation under
the declared model. On 40 rounds they differ little, and finite samples blur
the order:

| size | seed | mean: error / Brier | median: error / Brier |
|---|---|---|---|
| s | 1 | 0.085 / 0.1821 | 0.082 / 0.1800 |
| s | 2 | 0.134 / 0.2163 | 0.135 / 0.2177 |
| m | 1 | 0.085 / 0.1895 | 0.076 / 0.1906 |
| m | 2 | 0.124 / 0.1992 | 0.119 / 0.2014 |
| l | 1 | 0.084 / 0.1454 | 0.083 / 0.1456 |
| l | 2 | 0.112 / 0.1677 | 0.106 / 0.1699 |

A reasoner's hazard set against the generator's (`--rule-change-hazard`) is a
study of its prior's sensitivity, not a second generator.

Qualification, 40 rounds, 200 labelled cases; error to the exact posterior,
with the errors on `changed` / `steady` queries in brackets:

| size | seed | oracle | floor | change-point | window | counts |
|---|---|---|---|---|---|---|
| s | 1 | 0.000 | 0.211 | 0.085 (0.091 / 0.084) | 0.109 (0.151 / 0.101) | 0.204 (0.267 / 0.193) |
| s | 2 | 0.000 | 0.235 | 0.134 (0.252 / 0.055) | 0.141 (0.259 / 0.062) | 0.154 (0.272 / 0.075) |
| m | 1 | 0.000 | 0.258 | 0.085 (0.154 / 0.072) | 0.117 (0.267 / 0.088) | 0.221 (0.443 / 0.178) |
| m | 2 | 0.000 | 0.271 | 0.124 (0.186 / 0.096) | 0.157 (0.238 / 0.119) | 0.272 (0.440 / 0.194) |
| l | 1 | 0.000 | 0.250 | 0.084 (0.117 / 0.072) | 0.097 (0.143 / 0.080) | 0.221 (0.411 / 0.151) |
| l | 2 | 0.000 | 0.300 | 0.112 (0.196 / 0.072) | 0.129 (0.263 / 0.066) | 0.268 (0.406 / 0.203) |

The family's cases are stages in time. Its statements say so through
`argument_sorts`: each predicate's subject is an object and its case a stage.
A reasoner that tracks how a rule's rate changes needs this to tell which
rules range over time. The PeTTaChainer backend declares these sorts, reads
the family's rules as learned (rule refinement), and takes
`--rule-change-hazard` as its prior that a sample starts a new regime.

Not yet probed: facts withdrawn after they were stated, and naming which rule
changed.

## Family: concept invention

Each case shows k binary features, each true with probability 1/2, and asks
for every target (`src/probes/concepts.py`). A target is a function of the
features, its concept, of one of five kinds:

- `single`: one feature, or its negation;
- `and`, `or`: of two features;
- `xor`: of two features, true when exactly one holds;
- `parity`: of three features, true when an odd number hold.

Each label is flipped with probability 0.1. No rule names a concept: the
statements state no rule for the targets, so a reasoner has to find each
concept in the labelled cases. On `xor` and `parity`, every feature alone
leaves the target at 1/2; the tests check this exactly. A reasoner that
proposes its own rules is told that features come before targets
(`predicate_times`). The PeTTaChainer backend mines hypotheses for this
family, up to 16 new per fact and 64 live per consequent.

Sizes: s has 4 features and 6 targets; m has 6 and 10; l has 8 and 15. Each
target's kind is drawn on its own, each kind equally likely, and its concept
is uniform within the kind. A world therefore has its own mix of kinds, and a
target's name says nothing of its kind. A query's kind is its target's
concept kind.

Controls:

- `bayes`: the exact posterior predictive under the generator's prior, given
  the labelled cases so far. Each kind is equally likely, concepts are uniform
  within a kind, and labels are flipped with 0.1. It is the ceiling for a
  learner, and reads only what a reasoner reads. The tests check it against a
  plain sum over every concept.
- `naive`, the broken control: each feature as independent evidence about the
  target (naive Bayes with counted rates).
- `table`: each combination of features counted on its own, which needs
  samples of every combination.

Qualification, 40 rounds, 200 labelled cases; error to the exact posterior:

| size | seed | oracle | floor | bayes | table | naive | naive on xor and parity |
|---|---|---|---|---|---|---|---|
| s | 1 | 0.000 | 0.385 | 0.000 | 0.062 | 0.174 | 0.411 |
| s | 2 | 0.000 | 0.376 | 0.000 | 0.071 | 0.299 | 0.405 |
| m | 1 | 0.000 | 0.359 | 0.000 | 0.184 | 0.149 | 0.399 |
| m | 2 | 0.000 | 0.355 | 0.000 | 0.164 | 0.253 | 0.397 |
| l | 1 | 0.000 | 0.363 | 0.000 | 0.313 | 0.190 | 0.407 |
| l | 2 | 0.000 | 0.351 | 0.000 | 0.298 | 0.239 | 0.395 |

With 200 labelled cases the exact learner equals the oracle to three decimals:
every competing concept disagrees with the labels on enough cases to be ruled
out. The family therefore asks whether a reasoner can find and represent a
concept, not how fast it learns one. Fewer labelled cases (`--history`) ask
the second question.

## Family: concept invention on held-out generator families

The concept family's kinds (single features, `and`, `or`, `xor`, `parity`)
are the ones reasoners are developed and tuned on. This family
(`src/probes/concepts_held_out.py`) draws targets only from kinds held out
from them:
- `implies` (not a, or b) and `nor` (neither a nor b), which need a negated
  feature;
- `xnor` (a and b agree), which, like `xor`, no weighting of single features
  separates;
- `majority` (at least two of three).

It scores whether a reasoner's learning carries over to concepts it was not
shaped around. Everything else is the concept family's: each target's kind
is drawn on its own, labels are flipped with probability 0.1, and no rule is
stated.

Controls:
- `bayes`, the exact posterior predictive under this generator's prior;
- `bayes-trained`, the broken control: the same learner with the concept
  family's prior, which held-out concepts lie outside;
- `naive` and `table`, as in the concept family.

Qualification, 40 rounds, 200 labelled cases; error to the exact posterior:

| size | seed | floor | bayes | bayes-trained | naive | table |
|---|---|---|---|---|---|---|
| s | 1 | 0.335 | 0.000 | 0.174 | 0.142 | 0.062 |
| s | 2 | 0.340 | 0.000 | 0.166 | 0.207 | 0.078 |
| m | 1 | 0.381 | 0.000 | 0.190 | 0.200 | 0.166 |
| m | 2 | 0.334 | 0.000 | 0.173 | 0.209 | 0.165 |

At l, `bayes-trained` errs by 0.186 / 0.203. A learner exact under the wrong
prior does worse than counting each combination of features on its own at
s.

## Family: active probing

A fault sits at one of four locations, coded by two hidden bits, its side and
its level (`src/probes/probing.py`). Each case asks what to do:

- replace a location, worth 10 if the fault is there and a loss of 40 if not;
- or escalate, a sure fix at a cost of 6.

Before acting, a policy may run up to two probes, at 1.5 each. A probe reads
one bit. The two sharp probes are right 95% of the time; sizes m and l add two
and four weak ones, right 65% of the time. Replacing pays only when a location
is more likely than 0.68, which one probe never reaches and two sharp probes
do. So no single probe pays by itself, while the pair does: a myopic policy
never probes, and the best policy probes twice.

The reasoners answer beliefs, and a fixed planner acts on them. For each case
it asks the reasoner about the case, and about every outcome of the probes it
may run, each as a case of its own with those readings shown. It then chooses
by expectimax over the reasoner's beliefs. Regret is the expected utility of
the best policy minus that of the policy the reasoner's beliefs choose, both
under the exact probabilities. A missing belief is read as uniform: 1/4 for a
location, 1/2 for a reading. `--planner myopic` runs the myopic planner
instead. The tests check expectimax against every policy of at most two
probes.

Qualification (`qualify`), 40 rounds: the policy the exact beliefs choose has
no regret. The myopic planner on exact beliefs, and the expectimax planner on
the floor's base rates, never probe and lose 8.125 at every size and seed.
The best policy is worth 2.125, and escalating costs 6.

## Family: a hidden class

Each class is hidden (`src/probes/latent.py`): never shown, never labelled,
and never named to a reasoner. It drives several indicators and one target,
each a noisy copy of it. An indicator agrees with the class with probability
`a`, the target with probability `b`, both drawn for each class from 0.6,
0.7, 0.8 and 0.9.

A case shows every indicator and asks for every target. The statements state
no rule. In the public view the class is absent, and its indicators and
target are bare variables, the target named after its class's indicators
(`x{j}{i}`, `y{j}`). Labelled cases label indicators and targets only.

The indicators are independent given the class, not given the target. A
reasoner that takes them as independent evidence about the target counts what
they share several times and is overconfident: with five indicators of
accuracy 0.8 all on, the target's probability is about 0.8, not 0.98. A
reasoner that posits the class does not.

Sizes: s has 2 classes of 4 indicators; m has 3 of 5; l has 4 of 6.

Controls:

- `bayes`: the exact posterior predictive under the generator's prior given
  the labelled cases so far: for each class, every pair (a, b) equally likely.
  It is the ceiling for a learner, reads only what a reasoner reads, and the
  tests check it against a plain sum over the pairs.
- `naive`, the broken control: each indicator as independent evidence about
  the target (naive Bayes with counted rates).
- `table`: each combination of indicators counted on its own.

Qualification, 40 rounds, 200 labelled cases; error to the exact posterior:

| size | seed | oracle | floor | bayes | table | naive |
|---|---|---|---|---|---|---|
| s | 1 | 0.000 | 0.072 | 0.030 | 0.089 | 0.110 |
| s | 2 | 0.000 | 0.066 | 0.008 | 0.099 | 0.071 |
| m | 1 | 0.000 | 0.180 | 0.015 | 0.105 | 0.098 |
| m | 2 | 0.000 | 0.113 | 0.009 | 0.106 | 0.065 |
| l | 1 | 0.000 | 0.239 | 0.019 | 0.113 | 0.114 |
| l | 2 | 0.000 | 0.137 | 0.019 | 0.116 | 0.084 |

At size s the floor is close to the oracle because the drawn accuracies are
low: three of its four classes have a target accuracy of 0.6, and indicator
accuracies are 0.6–0.8, so the targets are barely predictable from anything.

## Results

PeTTaChainer master (rTreutlein/PeTTaChainer `33cca343`, on rTreutlein/PeTTa
`pr/compact-datatypes` `3681b9b`, the branch its pyproject names), through
`--backend pettachainer` at 4 and 16 steps per query unless stated otherwise;
20 rounds per run at seeds 1 and 2 (written seed 1 / seed 2). Errors are to the
exact posterior, with an unanswered query read as 0.5.

Where its answers come from: PeTTaChainer master answers exactly when it
admits a query's event graph, enumerating the joint states of the events the
query depends on (`pettachainer/metta/prolog/event_graph.pl`). It admits the
graph only when at most 12 of those events vary (4,096 joint states) and the
search that collects it visits fewer than 256 statements. Otherwise it answers
by chaining rules (inversion and revision) or from a population prior.
Counting which path gave each answer at 16 steps per query:

| run | event graph | rule chains | population prior or `unfounded` | unanswered | error |
| --- | ---: | ---: | ---: | ---: | ---: |
| explaining away, s, seed 1 | 22 | 0 | 0 | 0 | 0.026 |
| explaining away, l, seed 2 | 0 | 18 | 6 | 12 | 0.067 |
| treewidth, w3, seed 1 | 0 | 42 | 18 | 0 | 0.238 |

In these runs its exact answers come from the event graph and its errors from
the other paths.

### Explaining away

- PeTTaChainer equals the learned oracle at sizes pair and s: 0.024 / 0.010
  and 0.026 / 0.046 at both budgets.
- At m it errs by 0.139 / 0.163 at 4 steps and 0.095 / 0.041 at 16, where the
  learned oracle errs by 0.069 / 0.034. At l it errs by 0.168 / 0.159 and
  0.105 / 0.067, against 0.040 / 0.010, and at seed 2 it leaves two thirds of
  the `no-rival` queries unanswered at both budgets (12 of the 18; a third of
  all 36 queries).
- With nested compounds (seed 1, 16 steps) its error is 0.239 at s and 0.134
  at m, against 0.026 and 0.095 flat. It completes only a compound's top-level
  parts: with two causes and a leak stated as `(Or a (Or b c))`, the inner
  cause keeps its prior in every case.

### Shared evidence

- PeTTaChainer errs by 0.004 / 0.014 at s and 0.004 / 0.018 at m, the same at
  both budgets and on every kind (0.002–0.022).

### Unknown dependence

- PeTTaChainer answers with points, at 16 and at 64 steps, and every point lies
  in the sharp interval (admissible on every answered problem, distance 0). It
  leaves one of 20 problems unanswered at m seed 1, and at l seed 1 with 16
  steps. On 5–16% of its answers the sharp interval straddles 1/2 while its
  point picks a side.

### Late contradicting evidence

PeTTaChainer's error by steps per query:

| size | seed | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| s | 1 | 0.014 | 0.014 | 0.014 | 0.014 | 0.014 | 0.014 |
| s | 2 | 0.004 | 0.004 | 0.004 | 0.004 | 0.004 | 0.004 |
| m | 1 | 0.354 | 0.354 | 0.283 | 0.000 | 0.000 | 0.000 |
| m | 2 | 0.386 | 0.386 | 0.150 | 0.001 | 0.001 | 0.001 |
| l | 1 | 0.366 | 0.366 | 0.366 | 0.366 | 0.366 | 0.004 |
| l | 2 | 0.348 | 0.348 | 0.348 | 0.348 | 0.348 | 0.001 |

- Until its budget reaches the reports, it answers from the witnesses. Every
  query is answered, and the `late-contradicts` error is 0.61–0.68, close to
  the shallow control's.
- Its error never rises with the budget. Converged, it equals the learned
  oracle (s 0.014 / 0.004, m 0.000 / 0.001, l 0.004 / 0.001).
- An interval reasoner: the Lean path-bounds engine contracts one link of a
  report path per step, in round robin, and answers each fault's interval.
  At every size, seed and budget its intervals contain the learned-model
  posterior (`interval_sound_learned` 1.00). Their width stays at 0.93–1.00
  until the paths complete, then falls to 0: at 8 steps per query at s, 16 at
  m and 32 at l. Completed, they are points on the learned model
  (`learned_error` 0). Against the true rates those points miss
  (`interval_sound` 0), by the base rates' estimation error. A certificate is
  sound for the model the reasoner can know, which is why the records score
  intervals against both.
- Deeper chains (seed 1, with 8 and with 16 steps per query for each link of
  a chain): its error is 0.014, 0.010, 0.022 and 0.055 at depths 2, 4, 8 and
  16, the same at both budgets. The learned oracle's is 0.014, 0.010, 0.020
  and 0.057. Its error grows only as the learned base rates matter more, when
  deeper chains carry less information; it does not compound along the chain.

### Large knowledge bases with lures

16 steps per query; at each seed the core's cases are those of explaining
away at size s, round for round. PeTTaChainer:

| factor | error | ms per query | peak memory |
|---|---|---|---|
| none (explaining away, s) | 0.026 / 0.046 | 124 / 80 | 607 MB |
| 10× | 0.026 / 0.046 | 209 / 141 | 607 MB |
| 100× | 0.026 / 0.046 | 233 / 204 | 608 / 607 MB |
| 1,000× | 0.071 / 0.092 | 600 / 548 | 781 / 785 MB |
| 10,000× (seed 1) | fails while loading | | |

- At 1,000× it no longer answers through its exact event-graph inference. At
  seed 1, all 22 answers come through it without lures and at 100×, and none
  at 1,000×: 18 come from inversion chains, and 4 are the causes' population
  priors, which ignore the case's evidence.
- With the far chains it finds the relevant chains among the dead ends at 10×
  and 100×: its error stays at 0.007 / 0.005 with 16 steps per query, as with
  no lures. At 1,000× loading fails with the same error as below: the chains'
  evidence entries take it past 55,295.
- At 10,000× loading the statements fails with `string_codes/2: Type error:
  character_code expected, found 55296`. Its evidence store packs entry ids
  into strings as character codes. From 10.1.8 on, SWI-Prolog refuses the
  UTF-16 surrogates 0xD800–0xDFFF as character codes on every platform, so
  with these runs' 10.1.9 the 55,296th evidence entry is the first it cannot
  pack. Earlier releases, the stable 10.0.2 included, refuse the surrogates
  only on Windows; elsewhere the first code they refuse is 1,114,112, past the
  last Unicode code point. `examples/pettachainer_string_codes_repro.sh` runs
  that packing alone on a given `swipl`.

### Budget allocation by decision value

PeTTaChainer's error / mean regret / regret per contested query, by steps per
query:

| size | seed | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|
| s | 1 | 0.011 / 0.000 / 0 | 0.011 / 0.000 / 0 | 0.011 / 0.000 / 0 | | 0.011 / 0.000 / 0 | |
| s | 2 | 0.009 / 0.001 / 0 | 0.009 / 0.001 / 0 | 0.009 / 0.001 / 0 | | 0.009 / 0.001 / 0 | |
| m | 1 | 0.052 / 0.042 / 0.23 | 0.007 / 0.000 / 0 | 0.007 / 0.000 / 0 | | 0.007 / 0.000 / 0 | |
| m | 2 | 0.055 / 0.079 / 0.43 | 0.005 / 0.000 / 0 | 0.005 / 0.000 / 0 | | 0.005 / 0.000 / 0 | |
| l | 1 | | | 0.120 / 0.299 / 1.84 | 0.120 / 0.299 / 1.84 | 0.008 / 0.000 / 0 | 0.008 / 0.000 / 0 |
| l | 2 | | | 0.089 / 0.140 / 0.94 | 0.089 / 0.140 / 0.94 | 0.010 / 0.000 / 0 | 0.010 / 0.000 / 0 |

- Once its budget reaches the reports, it decides as the exact posterior does.
  Below that it decides from the witnesses. At l with 4 and 8 steps it loses
  what the shallow control loses on the same rounds at seed 1 (0.299,
  contested 1.84), and a little less at seed 2 (0.140 against 0.155).
- No contestant uses the thresholds and stakes, so the regret shows where each
  one's budget runs out, not an allocation by value.
- At l with 4 and 8 steps it completes no fault's chains, in any round: a
  round's 32 or 64 steps are spread over all eight faults until none reaches
  its reports. Each fault's chains have an exact value of information, the
  expected regret its witnesses alone leave. Reading the most valuable fault's
  chains first would cut that loss from 0.918 to 0.306 (seed 1; 0.796 to 0.224
  at seed 2), and the three most valuable to 0.022 (0.013).

### Interventions

- PeTTaChainer equals the learned oracle at size s on every kind: 0.029 /
  0.011 at both budgets.
- At m it errs by 0.138 / 0.149 at 4 steps and 0.073 / 0.069 at 16, with
  coverage 0.90 / 0.92; the learned oracle errs by 0.009 / 0.006. At 4 steps it
  leaves the counterfactuals unanswered at seed 1, and answers 10% of them at
  seed 2.
- At l it errs by 0.063 / 0.091 at 4 steps and 0.045 / 0.045 at 16, with
  coverage 0.97 / 0.96; the learned oracle errs by 0.020 / 0.012.
- Size m, seed 1, 16 steps: in the four cases where one treatment was
  prevented and the other taken naturally, it answered the prevented
  treatment's outcome with 0.150–0.152. That is the outcome's probability with
  the shared condition at its base rate. The exact posteriors were
  0.053–0.322, because the treatment taken naturally and the proxy carry
  evidence about the condition.
- In the same run, of the doing answers where seeing and doing differ, 5 of 13
  lie closer to the seeing control's answer than to the exact posterior.

### Unidentified effects

20 rounds, 16 steps per query, seeds 1 / 2 at s and m: 18–22 unidentified
queries per run at s, 38–44 at m. The natural-bounds control's errors on the
same rounds are 0.019–0.028 on seeing and 0.053–0.085 on identified queries,
and its intervals are all sound.

- **The Lean engine and our MeTTa library refuse.** The statements leave the
  condition's rates to learning, which neither does.
- **PeTTaChainer answers every query with about 0.5;** its errors match those
  of answering 0.5 everywhere, to three decimals.
  - It counts a rule's rate from the cases that label both its ends. Here no
    rule has both ends labelled, since every path to an outcome passes
    through the condition or a potential outcome.
  - So it is uninformed even where the labelled cases do settle the answer:
    0.089–0.179 on seeing and 0.012–0.108 on identified queries.
  - Its points on the unidentified queries claim more than can be known
    (`bounds_sound` 0, `bounds_excess` −0.500).
  - It takes 1.3–1.5 s per query and 1.0–1.2 GB.
- **PLN answers nothing.**
  - From a treatment shown taken it infers that the case was allowed, but no
    derivation reaches an outcome. The potential outcomes follow from the
    condition, of which it has no belief, and the published library does not
    use a term's prior as a premise.
  - Its silence counts as sound on the unidentified queries (`bounds_sound`
    1, `bounds_excess` +0.500) and leaves the other queries unanswered.

- **ProbLog** counts the learned links' rates from the labels; a link from
  the never-labelled condition keeps the uniform prior's 0.5. Its points are
  those of an uninformed model: errors 0.039–0.105, `bounds_sound` 0.

So none of these contestants learns the natural regime through the hidden
condition, and none answers an unidentified effect with an interval. PLN
learning by expected counts does learn the regime: 0.026–0.027 on seeing
queries, the natural-bounds control's level. Its unidentified answers are
still points ("PLN learning by expected counts", below).

### Unidentified effects, with the identified rates stated

20 rounds, 16 steps per query, seeds 1 / 2 at s and m.

- **Exact engines run at the corners** (ProbLog, and the MeTTa library on
  CeTTa, each through an outside adapter that runs one copy per corner of
  the unknown rates):
  - every interval is sound, at the sharp width;
  - the seeing queries are exact, and the identified ones err only by the
    counted base rate (0.003–0.028);
  - 23–83 ms per query for ProbLog and 36–113 ms for the library (4 corners
    at s, 16 at m).
- **Plain ProbLog, the MeTTa library and the Lean engine refuse:** each needs
  every rate.
- **PeTTaChainer** is exact on the seeing queries.
  - It answers 22–59% of the identified queries.
  - On the unidentified ones it is silent in some worlds and answers points
    in others. At m seed 2 it answers 73% of them, none soundly
    (`bounds_sound` 0.27, which is its silence).
  - It takes 0.2–0.4 s per query.
- **PLN answers nothing.** A shown treatment leads it to the case being
  allowed, but never to the tendency, so no derivation reaches an outcome.

Told exactly what can be known, then, the chainers still answer no
unidentified effect with an interval. An exact engine does once it is run
at the corners of what is unknown.

### Unidentified effects, with an instrument

20 rounds, 16 steps per query, seeds 1 / 2 at s and m.

- **The exact engines give points**, so none of their answers to an
  unidentified query is sound. ProbLog, the MeTTa library, the Lean factor
  engine, and PLN learning with the library answering all count the
  never-labelled kinds' rates at their uniform prior. Their mean excess is
  −0.27 to −0.35, the whole sharp width.
- **PeTTaChainer and PLN answer nothing.** That counts as sound but vacuous,
  with excess +0.65 to +0.73.

### Ranking hypotheses

20 rounds, 16 steps per query, seeds 1 / 2 at s, m and l. On the same rounds,
the exact model comparison errs by 0.438 / 0.190, 0.249 / 0.180 and 0.179 /
0.106 on the hypotheses, and the broken control by 0.307–0.900.

- **Only PLN learning by expected counts ranks the hypotheses:** 0.329 /
  0.260, 0.428 / 0.282 and 0.428 / 0.130, against the exact comparison's
  0.438 / 0.190, 0.249 / 0.180 and 0.179 / 0.106 ("PLN learning by expected
  counts", below).
  - ProbLog, the MeTTa library, the Lean engine and PLN learning by counting,
    with the library answering, all give every gene 0.5, error 0.500. Nothing
    labels whether a gene mediates, so counting leaves each at the uniform
    prior.
  - PeTTaChainer and PLN answer none.
- **The exact engines still predict the trait well** (0.004–0.027): genes
  mostly agree with each other, so half-weighting them all predicts the
  trait.
- **PeTTaChainer predicts it at s** (0.019–0.027) and less well at m and l
  (0.109–0.197). PLN predicts it at 0.109–0.206.

### A treewidth ladder

Seeds 1 / 2: 20 rounds up to `w6` where a run finished in time, 10 rounds
above (and the MeTTa library's at `w6`, see the reasoners run by CeTTa). Each
run had a 30-minute limit; above the width where a run ran out, the engine was
not run. Error to the exact posterior, and milliseconds per query:

| width | ProbLog | MeTTa library | Lean factor engine | PeTTaChainer |
|---|---|---|---|---|
| 2 | 0.007 / 0.013, 10–14 | 0.007 / 0.013, 3 | 0.007 / 0.013, 135–139 | 0.007 / 0.013, 152–165 |
| 3 | 0.022 / 0.004, 11 | same, 6–7 | same, 96–99 | 0.238 / 0.207, 250–263 |
| 4 | 0.019 / 0.005, 18 | same, 9 | 0.019 / 0.008, 108–118 | 0.188 / 0.171, 156–192 |
| 5 | 0.010 / 0.021, 62–83 | same, 12 | same, 140–188 | 0.222 / 0.201, 95–107 |
| 6 | 0.014 / 0.024, 555–1,116 | 0.017 / 0.024, 18–23 | 0.017 / 0.024, 467–656 | 0.215 / 0.292, 95–105 |
| 8 | none answered | 0.020 / 0.010, 45–54 | 0.020 / 0.010, 8,198–8,903 | 0.150 / 0.195, 115–125 |
| 10 | none answered | 0.027 / 0.036, 196–199 | out of time | crashes |

- **The exact engines are exact while they answer.**
  - The MeTTa library, by bucket elimination, is the fastest at every width
    and the only one to answer `w10`. Its time per query grows about 1.7
    times a rung, from 3 ms at `w2` to 0.2 s at `w10`. Its largest bucket
    holds 7 variables at `w6`, 10 at `w8` and 14 at `w10` (the width plus one
    is the least possible), and the passes' cost grows as two to that size.
    Its earlier BDD route took 16 s per query at `w6` and answered no case
    within 30 minutes at `w8`.
  - ProbLog's cost grows about tenfold every two rungs. From `w8` its
    knowledge compilation takes longer than its 60 s per case, and it answers
    nothing.
  - The Lean factor engine is exact at `w8` in 8–9 s per query, and out of
    time at `w10`.
- **PeTTaChainer's time stays flat (0.1–0.26 s per query), because it is not
  exact.** It is exact at `w2`, and from `w3` it errs by 0.15–0.29. At `w10`
  it crashes with the `string_codes` error it shows on lures with far chains
  at 1,000× (on SWI-Prolog 10.1.8 and later; see the lures results).
- **PLN answers 65% of the queries at `w2` for seed 1 and none for seed 2.**
  From `w3` to `w6` it answers nothing, while spending 12–20 s per query.
  - At `w3`, the first 16 steps of a round take 0.13 s. Each cell is
    derivable along two paths, so revision and induction keep adding
    sentences: up to 55 for a single term.
  - After 23 steps the belief queue is full, at 2,000 sentences. From then
    on, each step trims the queue one sentence at a time, and every trim
    rescans the whole queue: step 24 takes 12.5 s, and the round's remaining
    work 46 s.
- **PLN learning with the MeTTa library answering** follows the library. It
  stays within 0.002–0.012 of the learned oracle at every width, in 3 ms per
  query at `w2`, 21–26 ms at `w6` and 0.23–0.27 s at `w10`.

### Regime change

PeTTaChainer with learned rules, 40 rounds, 16 steps per query; error overall,
with `changed` / `steady` in brackets. Without the stage declaration its runs
at both hazards are identical:

| size | seed | change-point | counts | without stages | stages, hazard 0.0001 (default) | stages, hazard 0.02 |
|---|---|---|---|---|---|---|
| s | 1 | 0.085 (0.091 / 0.084) | 0.204 (0.267 / 0.193) | 0.204 (0.271 / 0.192) | 0.113 (0.193 / 0.099) | 0.088 (0.051 / 0.095) |
| s | 2 | 0.134 (0.252 / 0.055) | 0.154 (0.272 / 0.075) | 0.153 (0.272 / 0.073) | 0.171 (0.314 / 0.076) | 0.137 (0.239 / 0.068) |
| m | 1 | 0.085 (0.154 / 0.072) | 0.221 (0.443 / 0.178) | 0.221 (0.447 / 0.178) | 0.122 (0.281 / 0.091) | 0.113 (0.194 / 0.098) |
| m | 2 | 0.124 (0.186 / 0.096) | 0.272 (0.440 / 0.194) | 0.273 (0.442 / 0.194) | 0.219 (0.444 / 0.115) | 0.185 (0.369 / 0.099) |
| l | 1 | 0.084 (0.117 / 0.072) | 0.221 (0.411 / 0.151) | 0.222 (0.412 / 0.151) | 0.140 (0.249 / 0.100) | 0.126 (0.209 / 0.095) |
| l | 2 | 0.112 (0.196 / 0.072) | 0.268 (0.406 / 0.203) | 0.268 (0.408 / 0.202) | 0.185 (0.355 / 0.106) | 0.144 (0.268 / 0.086) |

- Without stages it keeps one regime per rule, and its answers match the
  counts control's to within 0.004 on every row.
- With stages its regimes engage. At hazard 0.02, about the family's 0.01 per
  case counted per sample of a branch, it errs within 0.003–0.061 of the
  change-point learner overall.
- At its default hazard it adapts less, and at s seed 2 it errs more than
  without stages (0.171 against 0.153).

### Concept invention

PeTTaChainer with hypothesis mining (up to 16 new and 64 live hypotheses), 16
steps per query, 20 rounds; seeds 1 / 2 at s and m. Kinds are drawn per
target, so each world has its own mix. The naive control's errors on the same
rounds are in brackets; the exact learner's are 0.

- **Overall:** 0.101 / 0.283 at s (0.175 / 0.301), and 0.107 / 0.222 at m
  (0.147 / 0.251).
- **Single features and conjunctions:** it finds single-feature concepts
  (0.022–0.050) and conjunctions. On `and` it errs by 0.044–0.087, where
  naive errs by 0.118–0.157.
- **xor:** it learns the one conjunction that helps, "both true, so false",
  erring by 0.242–0.254 against naive's 0.380–0.418.
- **parity:** it stays at 0.40 and is mostly unanswered (coverage 0–0.26).
- **or:** at m it does worse than naive, 0.144–0.161 against 0.116–0.131.
- **Cost:** memory peaks at 2.2 GB at s and 8.1–8.2 GB at m, at 0.7–0.8 s and
  2.1–2.9 s per query. Under the earlier generator, with one target of each
  kind in turn, size l (8 features, 15 targets) reached 20.7 GB; it was not
  rerun.

### Concept invention on held-out generator families

20 rounds, 16 steps per query, seeds 1 / 2. The controls' errors on the same
worlds at 40 rounds are in the family's section; the exact learner errs by
0.000.

- **PeTTaChainer** (mining as in the concept family):
  - 0.126 / 0.208 at s and 0.183 / 0.177 at m. That is about the level of
    the exact learner held to the trained prior (0.174 / 0.166 and 0.190 /
    0.173), and of the naive control.
  - Its miner proposes no negated feature, yet `implies` and `nor` cost it
    no more than the others (0.123–0.205). A two-sided rule learns its
    otherwise-rate, which carries the negation.
  - `xnor`, like `xor` in the concept family, is its hardest kind
    (0.249–0.267).
  - `majority` is its easiest (0.110–0.216).
  - 0.8–0.9 s per query and 2.2 GB at s; 2.3–2.7 s and 7.7–8.1 GB at m.
- **ProbLog** answers each target's base rate, the floor: no rule is stated.
- **PLN** (one candidate rule per feature and target, learned by revision;
  at s only, since a run takes 1.5 h):
  - 0.320 / 0.347 at coverage 0.49 / 0.90, the floor's level (0.335 /
    0.340), at 24–35 s per query.
  - Its best kind is `implies` (0.172–0.212). A true consequent fires the
    one informative positive branch there.
  - On `nor`, `xnor` and `majority` it errs by 0.30–0.40, or is silent.

### A hidden class

PeTTaChainer with hypothesis mining (16 new, 64 live), and PLN learning one
candidate rule per indicator and target (non-evicting queues). 16 steps per
query, 20 rounds, seeds 1 / 2. Error to the exact posterior, with the
controls on the same rounds:

| size | seed | PeTTaChainer | PLN (coverage) | bayes | table | naive | floor |
|---|---|---|---|---|---|---|---|
| s | 1 | 0.040 | 0.046 (0.95) | 0.031 | 0.090 | 0.114 | 0.075 |
| s | 2 | 0.122 | 0.065 (0.95) | 0.008 | 0.112 | 0.076 | 0.057 |
| m | 1 | 0.096 | 0.180 (0.75) | 0.018 | 0.111 | 0.101 | 0.184 |
| m | 2 | 0.095 | 0.099 (0.82) | 0.010 | 0.103 | 0.055 | 0.110 |

- Neither comes near the learner that posits the class.
- PeTTaChainer is close to it at s seed 1, but worse than the floor at s seed
  2. At m it sits at the naive and table controls' level, at 15–19 s per
  query and 9.3–9.4 GB (3.2–3.3 s and 3.7 GB at s).
- PLN does well at s. At m it leaves a fifth to a quarter of the targets
  unanswered, and at seed 1 it errs as much as the floor.
- PLN learning by expected counts errs as the floor does, since no class is
  stated for it to learn through. Its variant that posits one class per
  target reaches 0.045 at s seed 1 and 0.043 at m seed 1, where the labelled
  cases recover the classes; 0.094 at s seed 2, where they mix two; and 0.060
  at m seed 2, where they mix one ("Positing the class", below).

### Active probing

16 steps per query, 20 rounds; seeds 1 / 2 at s and m, seed 1 at l.

- PeTTaChainer's beliefs lead the planner to the best policy at every size and
  seed: regret 0, two probes. At size l that takes about 600 queries per
  round.
- PLN's beliefs lead it to probe twice and then mostly escalate: regret 7.711 /
  5.502 at s and m, and 7.711 at l, against 8.125 for never probing. It holds
  beliefs about the locations only when both readings are true, and then
  overconfident ones (1.0 where the exact posterior is 0.893). After a false
  reading it has none.

### Budget curves matched by time

`python -m probes.timematched` over runs at 1–64 steps per query
(PeTTaChainer) and 1–256 (PLN), the exact engines, and the Lean path-bounds
engine at 1–32. 20 rounds, seeds 1 / 2 averaged. Error to the exact
posterior (coverage), reached within each time per query:

Explaining away, size m:

| engine | ≤ 30 ms | ≤ 100 ms | ≤ 300 ms | ≤ 1 s | ≤ 30 s |
|---|---|---|---|---|---|
| MeTTa library (exact) | 0.052 (1.00) | 0.052 (1.00) | 0.052 (1.00) | 0.052 (1.00) | 0.052 (1.00) |
| ProbLog (exact) | 0.052 (1.00) | 0.052 (1.00) | 0.052 (1.00) | 0.052 (1.00) | 0.052 (1.00) |
| Lean factor engine (exact) | — | 0.052 (1.00) | 0.052 (1.00) | 0.052 (1.00) | 0.052 (1.00) |
| PeTTaChainer | 0.151 (1.00) | 0.151 (1.00) | 0.065 (1.00) | 0.051 (1.00) | 0.051 (1.00) |
| PLN | 0.212 (0.00) | 0.344 (0.50) | 0.344 (0.50) | 0.344 (0.50) | 0.415 (0.59) |

Late evidence, size m:

| engine | ≤ 30 ms | ≤ 100 ms | ≤ 300 ms | ≤ 1 s | ≤ 30 s |
|---|---|---|---|---|---|
| MeTTa library (exact) | 0.001 (1.00) | 0.001 (1.00) | 0.001 (1.00) | 0.001 (1.00) | 0.001 (1.00) |
| ProbLog (exact) | 0.001 (1.00) | 0.001 (1.00) | 0.001 (1.00) | 0.001 (1.00) | 0.001 (1.00) |
| Lean factor engine (exact) | — | 0.001 (1.00) | 0.001 (1.00) | 0.001 (1.00) | 0.001 (1.00) |
| Lean path bounds | — | 0.001 (1.00) | 0.001 (1.00) | 0.001 (1.00) | 0.001 (1.00) |
| PeTTaChainer | 0.370 (1.00) | 0.075 (1.00) | 0.001 (1.00) | 0.001 (1.00) | 0.001 (1.00) |
| PLN | 0.460 (0.00) | 0.490 (0.33) | 0.490 (0.33) | 0.490 (0.33) | 0.547 (0.86) |

- **The exact engines** reach the learned-model reference within 30 ms
  (ProbLog and the MeTTa library) to 300 ms (the Lean engine at s).
- **PeTTaChainer** reaches it within 300 ms on late evidence and about 1 s on
  explaining away at m. At s it is there within 30 ms on both.
- **PLN's error rises with its budget.**
  - More derivation steps let it answer more queries, and its answers are
    further from the posterior than an unanswered 0.5. On explaining away at
    m: 0.212 (nothing answered), then 0.294, 0.344 and 0.415 at 16, 64 and
    256 steps.
    On late evidence at m: 0.460, rising to 0.563 at 256 steps, which take
    107 s per query.
  - Only late evidence at s improves with steps: 0.245 at 16, 0.195 at 256.
- **The times** are wall-clock on one machine. The exact engines' runs come
  from earlier sessions under a different load, so they compare within a
  small factor, not exactly.

### Invariances

PeTTaChainer, seed 1, 20 rounds, 16 steps per query, sizes s and m of every
family but unknown dependence:

- `rerun`: the same answers everywhere.
- `shuffled`: the same answers everywhere except interventions at m. There,
  19 of 38 answers differ, and some are answered in one order and not in the
  other: error 0.073 and 0.067, coverage 0.895 and 0.868.
- `asked-twice`: the first answers equal the plain game's everywhere except
  interventions at m, where asking each round's queries twice changes 17 of
  34 later first answers.
- At explaining away m its second answers differ from the first: 19 of 29, by
  up to 0.434. Key for key, they equal one ask with twice the budget: it
  continues its search.
- `told-back` (five families, sizes s and m): telling it its own answers back
  moves every answer in every family, by up to 0.18–0.43 (mean 0.02–0.10).
  The same happens when the told fact carries its own proof as its name. In
  one case, telling back 0.469 moved the answer to 0.564, where revising with
  an equal strength would have left it at 0.469: it takes its conclusion for
  a new observation.
- **Withdrawn (retraction):** explaining away, s and m, seeds 1 / 2, 10
  rounds.
  - The 50 corrupted cases move every answer when they stay, by up to
    0.13–0.21 (mean 0.10–0.15).
  - Withdrawn, they leave no trace in ProbLog, the MeTTa library or the floor
    control (every answer equal), since each keeps its labelled cases' counts.
    The same holds for PLN through its adapter. PLN's revised truth values
    cannot be un-revised, so the adapter keeps what PLN was told (a ledger)
    and rebuilds PLN's state from the rest.
  - PeTTaChainer and the Lean engine offer no withdrawal, so they keep the
    corrupted rates.
  - At m seed 1, PLN answers nothing with or without the corrupted cases, so
    that check compares no answer.

### Exact reasoners with learned roots

Two exact reasoners run through `--backend-class`, reading the public view
like any reasoner:

- **A Lean factor engine** (exact rational inference over each case, run by
  Lean; not part of this repository). Each declared head needs one two-sided
  mechanism, and roots get Laplace estimates from the labelled cases.
- **An exact CTV library written in MeTTa and run by CeTTa**
  (`ctv_probes_backend:CtvExactProbes`). It uses messages on trees and bucket
  elimination elsewhere. Its adapter states each root as a rule from the case's `Period`
  fact, at its Laplace rate.

Both learn the roots as the learned oracle does, so where they apply they
should equal it.

The Lean engine, 20 rounds, seeds 1 / 2:

- Explaining away: 0.024 at pair, 0.026 / 0.046 at s, 0.069 / 0.034 at m;
  the learned oracle's errors.
- Interventions: 0.029 / 0.011 at s and 0.009 / 0.006 at m.
- Late evidence: 0.014 / 0.004 at s and 0.000 / 0.001 at m.
- Shared evidence: 0.004 / 0.014 at s and 0.004 / 0.018 at m.
- Decisions: regret 0.000–0.001.
- Probing: regret 0.
- Lures: unaffected at 10× and 100× (0.026 / 0.046), at 0.11–0.13 and
  0.99–1.07 s per query.
- Concepts: 0.354–0.383, the floor. No rule names a concept, so every target
  is a root at its base rate.
- It refuses regime change and unidentified effects, whose rules are stated
  with a weak prior, and unknown dependence, whose premises are not hard
  facts.

The MeTTa library on CeTTa gives the same errors as the Lean engine on every
family it reads, to three decimals: explaining away, interventions, late and
shared evidence, decisions (regret 0.000–0.001), probing (regret 0), lures at
10× and 100×, and the floor on concepts.

- **Speed:** it answers in 0.4–17 ms per query, against 60–130 for the Lean
  engine. On lures it takes 8–9 ms at 10×, 56–62 ms at 100× and 0.7–0.9 s at
  1,000×, against the Lean engine's 1.0 s at 100×. It stays exact at every
  factor.
- **Costs the probes found,** all in the library, each shown by a size sweep
  (`benchmarks/cetta/repros/ctv_*.py`) and fixed with answers unchanged on
  every configuration it reads:
  - It used to build each case's whole graph, lures included, and merge every
    part into one as soon as any two joined. Now it grows the graph from the
    queries through parents and children, along an index of the rules'
    antecedents. It merges only parts that share a node, and within a part it
    conditions only on the ancestors of the queries and observed nodes.
  - It used to put a part's nodes in walk order by an insertion sort over a
    match's results, whose order is not insertion order. With 6,001 nodes at
    lures 1,000× they arrived with 1.7 million inversions, and the sort took
    46–59 s of the round. Below about 2,000 nodes the order happened to be
    insertion order, and the sort was linear. Now the nodes are sorted by
    index.
  - Lures at 1,000× went from 70 s per query to 1.3 s, at 100× from 2.0 s to
    73–78 ms, and probing from 316–340 ms to 3 ms. The rest of that time at
    1,000× goes to the dead ends: never shown, so barren, but hanging off the
    core's own causes and so in the query's part.
  - It used to compile each part that is not a tree to BDDs on ProbMeTTa,
    whose cost grew fastest on the treewidth ladder: 16 s per query at `w6`,
    and no case within 30 minutes at `w8`. Now it solves such a part by bucket
    elimination over the part's bucket tree, in MeTTa, with no other library.
    Its answers equal the BDD route's to 9e-16 on every family above. Over 20
    rounds it is 1.2–5.7 times faster (decisions at m: 2.4 s to 0.4 s; late
    evidence at m: 1.2 s to 0.3 s), also on families whose parts are all trees
    (concepts, latent), and within 15% on lures. On the instrument family it is
    0.1–0.2 s slower: each round's part there is small (20–25 variables), and
    its cost is the elimination's fixed cost per variable.
- **Same limits:** it does not learn rates from instances, and reads no soft
  premises, so regime change, unidentified effects and unknown dependence are
  outside it. Its adapter declines statements that leave a rate to learning,
  or premises whose dependence is unknown.
- **Cycles:** a part whose statements derive one another in a cycle gets no
  answer, since a table per statement does not give the least model of rules
  that derive each other. No family here has one.
- **A bug the probes found:** an `Or` antecedent contributed no edges to its
  dependency graph, so explaining away left the causes at their priors.
  Validated before only on rules without `Or`, it now takes each disjunct's
  derived literals as parents.

### ProbLog

ProbLog 2.3.0 (`--backend problog`, d-DNNF compilation) reads the same
statements. Roots have no rule, so in a probe world it counts their base
rates from the labelled cases, as it counts the rates of links stated with a
weak prior. The other rules keep their stated rates. 20 rounds, seeds 1 / 2.

- **Exact where the model is stated.** It equals the learned-model reference
  to within 1e-10 on:
  - explaining away (0.026 / 0.046 at s, 0.069 / 0.034 at m);
  - shared and late evidence;
  - lures;
  - interventions;
  - decisions (regret 0.000–0.001);
  - probing (regret 0).

  It takes 7–18 ms per query.
- **Lures.** It grounds only the part of the program its queries and evidence
  reach, so lures cost it little:
  - 25 ms per query at 10×;
  - 195 ms at 100×, against 1.0 s for the Lean engine;
  - 3.2–3.6 s at 1,000×, exact there too.

  The evidence includes the lures' shown effects, so it grounds their
  components as well. The MeTTa library grows its graph from the queries
  alone, so it reaches no lure: 56–62 ms at 100× and 0.7–0.9 s at 1,000×.
- **Regime change.** Counting over the whole history, it errs as the counts
  control does: 0.152–0.288.
- **Concepts and the hidden class.** No rule is stated, so it answers each
  target's base rate, the floor.
- **Unknown dependence.** It refuses: several rules conclude one statement
  there, and its exact translation needs one rule per head. Combining them
  would assume the dependence the family leaves unknown.

### PLN learning, a world model answering

The same published PLN, through `pln_world_backend:PLNWorld`, with the work
split in two:
- **PLN learns every rate the statements leave to learning**, by its own
  `Truth_Revision`, one unit of evidence per labelled instance: each root's
  base rate, and both branches of each link stated with a weak prior.
- **The MeTTa exact library answers each case** from PLN's current
  strengths.

Both run on CeTTa. 20 rounds, 16 steps per query, seeds 1 / 2 at s and m:
- **Explaining away:** 0.022 / 0.048 at s and 0.071 / 0.036 at m. PLN alone
  errs by 0.26–0.44.
- **Shared evidence:** 0.002 / 0.014 and 0.004 / 0.017. PLN alone answers
  half the queries at s and none at m.
- **Late evidence:** 0.013 / 0.004 and 0.001 / 0.001. PLN alone errs by
  0.21–0.49.
- **Decisions:** regret 0.000–0.001. PLN alone: 0.20–0.65.
- **Interventions:** 0.031 / 0.011 and 0.011 / 0.006.
- **Lures:** 0.022 / 0.048 at 10× and 100×, at 50–53 ms per query at 100×.

Its distance to the learned-model reference is 0.000–0.006 throughout. That
distance is the prior: PLN revises from a weak prior of (0.5, 0.02), while
the reference counts with Laplace's rule. So PLN's learning was never the
weak part. Given an exact world model to answer from, it reaches the exact
engines' accuracy.

What revision alone cannot do shows where it stops:
- **Regime change:** 0.151–0.289, the counts control's level. Revision keeps
  every case, with nothing to tell a change.
- **Unidentified effects:** uninformed points, at errors 0.039–0.105 and
  `bounds_sound` 0. No labelled instance reveals the hidden condition's
  links, so revision has nothing to count.
- **Unidentified effects with the identified rates stated:** it refuses, since
  the world model needs every rate.

### PLN learning by expected counts, a world model answering

The same split, with expected counts for the variables no case labels (EM,
`pln_world_backend:PLNWorldEM`):
- **E-step:** at PLN's current strengths, the MeTTa library answers each
  labelled case's posterior of every unlabelled variable that a learned rate
  touches. For a learned link whose two ends are both unlabelled, it also
  answers the posterior that both hold, from a deterministic node stated for
  the case.
- **M-step:** PLN forgets its truths and revises every rate with that
  fractional evidence. A share of weight w enters as one revision with
  confidence w / (w + 1), so revision adds exactly the expected counts.

One pass is one EM step, and EM never lowers the likelihood. That was checked
independently, by variable elimination: over 40 passes on three families, the
likelihood of the labelled cases never dropped. Cases with the same labels
share one posterior and enter as one revision weighted by their number. All
of a pass's cases are asked in one exact round. Before the first round, up to
200 passes run from a seeded random start; after each labelled round, up to
20 more. Rates near 0 or 1 converge slowly, and there the caps bind. 20
rounds, 16 steps per query, seeds 1 / 2:

- **Ranking hypotheses:** 0.329 / 0.260 at s, 0.428 / 0.282 at m and 0.428 /
  0.130 at l. The exact model comparison scores 0.438 / 0.190, 0.249 / 0.180
  and 0.179 / 0.106, and every other contestant answers 0.5 or nothing.
  - EM gives the most likely rates, a point, not a posterior over the
    hypotheses. At s seed 1 it commits to the mediator and comes closer to the
    truth than the calibrated posterior. Elsewhere it is farther.
  - It predicts the trait at 0.000–0.049.
- **Unidentified effects** (s): 0.027 / 0.026 on seeing queries, where the
  natural-bounds control scores 0.019–0.028 and PLN learning by counting
  0.090 / 0.179; 0.088 / 0.057 on identified ones. Its answers to unidentified
  queries are points, so none is sound.
  - At m a run has 177 label patterns, and a pass takes 20 s. These caps would
    take more than three hours per seed, so m was not run.
- **Unidentified effects, with an instrument:** 0.025 / 0.056 at s and 0.048 /
  0.046 at m on seeing queries, against 0.175–0.204 for every exact engine.
  On the unidentified queries it gives points, `bounds_sound` 0, with excess
  −0.27 to −0.35, the exact engines' level.
- **A hidden class:** 0.075 / 0.057 at s and 0.184 / 0.110 at m, the floor.
  The statements name no class, so no variable is hidden from EM, and it
  counts.

So EM learns, through variables no case labels, what the labelled cases
identify: the observational answers, and the mediator where the cases tell
the genes apart. Where they identify only a set, it answers with one point of
that set, not its bounds.

#### Positing the class

On the hidden class, a variant of this contestant
(`pln_world_backend:PLNWorldEMClasses`) makes the structural hypothesis
itself. Each target gets one hidden binary class, which is the
parent of that target and of the indicators most correlated with the class's
members over the labelled cases (the phi coefficient; three passes of
reassignment). EM then learns every rate of that model. At s seed 1 the
labelled cases recover the true grouping, and its error is 0.045 (exact
learner 0.031, floor 0.075, PeTTaChainer 0.040, PLN 0.046). At s
seed 2 they mix two classes (two of each class's four indicators), and its
error is 0.094: worse than the floor's 0.057 and the naive control's 0.076,
better than the table's 0.112 and PeTTaChainer's 0.122. A wrong structure
costs more than none. At m seed 1 the labelled cases recover all three
classes, and its error is 0.043: the exact learner scores 0.018, PeTTaChainer
0.096, the naive and table controls 0.101 and 0.111, and the floor 0.184. At
m seed 2 they recover two classes but give the third a single indicator, and
its error is 0.060: the exact learner 0.010, the naive control 0.055,
PeTTaChainer 0.095, the table 0.103, the floor 0.110.

### PLN

Patrick Hammer's PLN as published (trueagi-io/PLN `4405956`, `lib_pln`) runs
through `pln_probes_backend:PatrickPLN`, with derivation queues large enough
never to evict (`--backend-arg queues=2000`: 2000 tasks and 2000 beliefs).
With queues of twice the round's knowledge it evicted its own conclusions and
answered no decisions query at all. Its steps are derivation steps, which do
not compare with PeTTaChainer's.

Its induction and abduction rules pass the probabilities of the predicate and
the middle term in each other's argument places. Induction from (C → A) and
(C → B) concludes A → B and calls `Truth_Induction` with B's and C's
probabilities exchanged (the function names its middle term B, the rule's is
C); abduction does likewise. `benchmarks/cetta/repros/lib_pln_weak_rule_arguments.py`
compares both with the exact P(B | A) on 2,000 random joints that satisfy the
rules' independence. As called, the two functions' strengths err by up to 12.3
(induction) and 7.75 (abduction), far outside [0, 1]; with the two
probabilities exchanged, by 4e-16. The results below are for the library as
published.

Results at 16 steps per query (256 where stated), seeds 1 / 2:

- **Explaining away:**
  - at pair and s it answers every query, erring by 0.443 / 0.257 and 0.393 /
    0.320;
  - its error is largest when a rival is shown present: `rival-true` 0.761 /
    0.486 at pair and 0.752 / 0.493 at s;
  - at m it answers no query at seed 1 and 91% at seed 2 (0.363);
  - 256 steps change little: s 0.422 / 0.340.
- **Shared evidence:** at s it answers 45% / 55% (0.408 / 0.236); at m none.
- **Unknown dependence:** its points are admissible on 45–72% of its answers,
  at a mean distance of 0.06–0.20 from the sharp interval.
- **Late evidence:**
  - at s it answers every query: 0.283 / 0.208 at 16 steps, 0.249 / 0.141 at
    256;
  - at m it answers 25% / 40% (0.489 / 0.491).
- **Lures:**
  - with 16 steps it answers none at 10× or 100×;
  - at 10× with 256 steps (seed 1) it answers 73%, at 50 s per query, where it
    takes 0.27 s per query without lures.
- **Decisions:** it answers 51% / 50% at s (mean regret 0.514 / 0.403) and
  41% / 45% at m (0.202 / 0.651).
- **Interventions:** it answers 34–72% of the queries, erring by
  0.268–0.476.
- **Regime change:** the adapter has PLN learn each rule stated with a weak
  prior by PLN's own revision (`Truth_Revision`): one unit of evidence for
  each labelled case in which the rule's antecedent held. Its learned truths
  match the counted rates (0.438 against 0.439). It uses only a rule's
  positive branch, so it answers only when the cause is shown true: coverage
  0.34–0.57, error 0.214–0.297 (40 rounds), against the counts control's
  0.154–0.272 at full coverage. Its Brier scores are close to the counts
  control's (0.236–0.266 against 0.212–0.281).
- **Concepts and the hidden class:** with no rule stated, the adapter proposes
  one candidate rule from each feature (or indicator) to each target, which
  PLN learns the same way.
  - It learns the rates: on concepts at s, seed 1, the rule from the feature
    a target copies reaches 0.85 against the true 0.9, and from the feature
    it negates 0.10 against 0.1.
  - But only a rule's positive branch fires, and a query is answered with one
    conclusion, the most confident, rather than by combining the rules. Where
    the relevant feature is false, PLN answers from whichever irrelevant
    feature is true, near the target's base rate: 0.37–0.58 where the exact
    answer is 0.1 or 0.9. With every feature false, it answers nothing.
  - So on concepts it stays at the floor's level: 0.363 / 0.389 at s
    (coverage 0.93 / 0.82) and 0.337 / 0.344 at m (coverage 0.92 / 0.98),
    against the floor's 0.383 / 0.380 and 0.354 / 0.364.
  - This holds even on single-feature concepts (0.339–0.395, where the naive
    control errs by 0.023–0.029).
  - Its best kind is `or` at m (0.164–0.170). There a true member feature is
    exactly the premise whose positive branch informs.
  - It takes 38–41 s per query at s and 61–64 s at m with non-evicting
    queues. Two repros in `benchmarks/cetta/repros` show where that time
    goes:
    - `pln_derive_scaling.py`: each derivation step pairs the selected
      sentence with every belief, and with the terms' priors stated,
      induction relates every two rules that share an antecedent. One fact
      and 16 rules from it end 16 steps with 393 beliefs, and 256 steps with
      1,521.
    - `pln_queue_scaling.py`: the task and belief queues are lists. A merge
      pushes each new item after a membership scan, and a trim removes the
      lowest-priority item one at a time, with three scans each. Trimming 2n
      items to n takes 3–4 times longer with each doubling of n.
  - Its results on the hidden class are in that family's section.
