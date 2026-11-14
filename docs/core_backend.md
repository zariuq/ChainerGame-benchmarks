# Rust core backend

This worktree starts at ChainerGame `e9ed2c9`, the October 12 harness base. The backend uses the unmodified Rust `pln-core` local-model executable as a persistent subprocess with `--session --json` (as supported at `0a07179`). Set `PLN_BINARY` to choose its executable. The older r16 socket interface is no longer supported by that binary. Tells are followed by a read-only `ask True` barrier, since the session emits JSON only for queries. No inference is performed by the adapter. The binary's default depth and work limits apply (6 and 20000 at that revision); the harness does not pass its game budget. `CORE_ARTIFACTS` selects the input/answer/timing directory.

Run each harness process through `/nexus/Dev/OpenCog/bench/capped`, with `ulimit -v 16000000`, `DISPLAY` unset and stdin redirected from `/dev/null`. The Rust child inherits that admission scope and limit; its stdin/stdout pipes carry the session protocol. The scale sweep must itself be admitted with enough slots for `--jobs`; it does not separately admit its children. For example:

```sh
/nexus/Dev/OpenCog/bench/capped --slots 1 --peak-mb 15000 --label core-sweep bash -c 'ulimit -v 16000000; unset DISPLAY; PYTHONPATH=src python -m supplynet.sweep run --backend core --no-baselines --sizes s --seeds 1,2 --jobs 1 --out /tmp/core-sweep.json </dev/null'
```

The ordinary interfaces also accept `python -m supplynet.cli run --backend core` (including `--stage scale` and `--learned-rules`) and `python -m conflict.cli run --backend core`. Close the backend after use when calling its library interface.

## Encoding and information supplied

SupplyNet uses the original supplied conditional rules, directed class to feature. Fixed node identities become predicate names, so each node has its own population class. Periods remain flat explicit arguments and the original told `NextPeriod` relation binds predecessors. Stage 3 uses the timed encoding: an untimed loop has a different core meaning and was not scored as the timed task. Compound antecedents are nested binary And/Or without adding declarations, thresholds, absent-as-false facts or forward inference.

At setup, empirical class rates are told explicitly from only the supplied historical labels and observations, with confidence `n/(n+800)`. The original facts remain available for native counting. This repeats the same history as an explicit rate and countable facts; the snapshot is not independent evidence. Only the initial snapshot is installed. No hidden marginal, latent current label, oracle posterior or generator reliability is supplied.

For learned SupplyNet, the original rule structure is supplied with strength 0.5 and confidence `1/(800+1)` on each branch: one case per branch. `core_backend.LEARNED_PRIOR` derives this from `EVIDENCE_K`, which is also passed to the binary. The shared `(STV .5 .02)` placeholder remains unchanged for other backends. The core counts cases itself; the adapter does not estimate conditional rates. Certain production rules and rules-given runs are unchanged.

Conflict uses the original system rules and stated weak likelihood hypotheses `Up -> Claims(source, Up)`, with historical claims and labels. Current claims are told before querying and resolved labels afterward. Native counting can learn these stated conditional rates. The backend does not discover an unstated reliability rule or implement an external reliability estimator.

## Limits and measurements

Every round has a 120-second wall deadline including ingestion. An ask always runs to completion or the harness kills the process at the round limit. On timeout all answers from that round are discarded, matching the October failed-round convention; the original scorer uses probability .5 for missing answers and coverage zero. The process is restarted and told history replayed for the next round. Harness seconds include this replay; detailed core round seconds exclude it. Setup is measured separately. Budget fields in the original game's records are retained metadata and are ignored by the core.

`core_peak_mb` samples the Rust process's lifetime VmHWM after each completed response. It can miss memory growth in a query killed by timeout. The rerun additionally records Python ru_maxrss and labels the sum as measured process high-water marks, not a cgroup peak. Do not interpret a timed-out run's recorded memory as a bound on its actual peak.

## Expressibility boundary

No core features were added for these benchmarks. Minimal encoding attempts and strict-reference answers are in `/nexus/Dev/OpenCog/bench/results/rerun-2026-11-12-core/gaps/`.

StationOps needs a numeric fold over changing derived beliefs and computed truth-value output (`FoldAllTruth` / weighted-subset posterior routines). Time links, sensor rules and finite numeric tables fit, but the full fold does not. No surrogate score is reported.

Matching-to-sample trial/reward facts and stated reward hypotheses fit. The core lacks the action/desire policy, exploration, hypothesis generation and execution used by the October PLN agent. Adding its Python thresholds/babbling would make a hybrid system outside the requested boundary. No decision score is reported.

`onabench.core_nal` contains audited translations of the declarative files whose inputs fit. Other files have explicit gap records. Uncertain compound conclusions, unbound premise variables that have no told candidate, existential/category invention and latest-event selection are not silently replaced by stronger facts. The external NAL scorer uses the original confidence/membership criteria; these are scoring criteria, not inference thresholds.

The complete rerun scripts, raw per-seed data, provenance and comparison are in `/nexus/Dev/OpenCog/bench/results/rerun-2026-11-12-core/`. Diagnostic `pilot*` / `pre-*` runs are excluded from its final summary.
