# Results

What the project has measured, with the code that produced it. Every result is for a specified sample and software commit. None
establishes survey-wide completeness, a general false-positive rate, or the discovery of a new object. Machine-readable copy:
[`results.json`](results.json) (SHA-256 in [`results.sha256`](results.sha256)).

Three claims are kept apart throughout:

1. **Independent recovery of a catalogued asteroid**: a tracklet found blind in archival images was later matched to a known numbered asteroid.
2. **Unmatched candidate**: no known object was associated under a stated, bounded rule. This is not a finding that the object is unknown.
3. **Discovery of a previously unknown object**: requires follow-up that has not been done. No such claim is made.

The evidence files named below live in a separate, private planning repository. This page carries the numbers and the SHA-256 of each source
file, so a reader with access can verify them. A derived summary is labelled as such.

## Summary

| Experiment | Code (tag) | Outcome |
|---|---|---|
| Phase 05, blind archive search | `cc606ea` (`research/phase05-accepted`) | **Accepted.** 2 of 11 eligible known-object windows recovered: (34595), (10873). |
| Phase 06, Package 0 amended feasibility (synthetic) | `e9e6f3c` (`research/phase06-package0-hold`) | **HOLD.** Not accepted; candidate follow-up blocked. |
| Phase 07, revision 10 | `0b18272` (`research/phase07-rev10-executed`) | **FAIL in both arms** (P1 inconclusive, P2 fail, P3 inconclusive, P4 and P5 pass). 30 distinct numbered asteroids recovered. |
| Phase 07, revision 11 | `a760852` (`research/phase07-rev11-authorized`) | **Frozen and authorized. No result yet.** |
| Phase 07, revision 11A | `c756903` (branch `feat/prospective-discovery-rev11a`) | **Terminal selection shortfall before any pixel.** A sample-design/cadence outcome, not a pipeline recovery result. |

Preserving a tag for a software line does not mean its experiment passed: the Phase 06 and revision 10 tags are records of what ran.

## Phase 05: blind archive search (accepted)

* 24 frozen blind windows; 19 executed, 5 failed or were unavailable (they stay in the denominator).
* 11 eligible known-object windows (11 distinct objects, 9 fields, 9 nights); **2 recovered**, numbered asteroids (34595) and (10873).
* 4 accepted tracklets: 2 matched known objects, 1 unmatched under the frozen service contract, 1 with incomplete catalogue coverage.
* The unmatched tracklet is not a discovery claim. It means only that a bounded SkyBoT/Horizons association found nothing. A later catalogue-completion audit of the incomplete-coverage tracklet (69-object inventory, complete coverage) also found it unmatched under the same rule.
* Evidence: planning acceptance commit `32ca9ef`; sealed score file SHA-256 `2bdb6fc1cafc233f49663d1a46cc19a7941469651f118f3c16a60a3132e01f22` (canonical record `4c718204767ffa176538654aff76597881fe04cfb96eb4d87e10b2087e388332`).
* Documented caveats: a scorer catch-all can turn some missing preparation inputs into "unavailable" windows (compensated by preflight in that campaign), and a summed linker field was labelled as a peak memory value. The accepted score is unmodified.

## Phase 06: Package 0 amended multi-corridor feasibility (HOLD)

* A synthetic acceptance run (no archive data) of the follow-up search design. At the selected first qualifying night (2026-09-14) the frozen representation could not cover the complete family of allowed orbits within its local cap; a later night (2026-09-16) was complete.
* Outcome `HOLD_PACKAGE_0_FEASIBILITY`, typed reason `selected_stage1_opportunity_incomplete_physical_family_coverage`. The run itself finished normally within its resource and request limits. Follow-up on the original candidate stays blocked; no result about that candidate exists.
* Evidence: executed code `e9e6f3c6c203fd70ed79dede9a3997dbb5a94e1f`; execution receipt SHA-256 `ad8e2c8cbc7402b8241a965f7a43ca2cbeedb1687cee9591ef5ca02875c60ccd`; planning closure `c18178c`.
* The separate wrap-safe corrected-replay line is preserved as `research/phase06-wrap-safe-replay` (`b3caf94`).

## Phase 07, revision 10: two-arm prospective benchmark (FAIL)

Attempt `phase07-rev10-primary-20261207-01`, freeze `b756da7d72aea8ec3e607b822e2fa59051b986c8dd9adf4f8499ecb0e232a6c6`. Observation metadata fixed the roster; candidates and review labels were sealed before the known-object service was queried.

| | Arm A (local difference images) | Arm B (archive science-minus-reference) |
|---|---|---|
| Windows selected / executed / unavailable at acquisition | 24 / 16 / 8 | 24 / 16 / 8 |
| Tracklets matched to numbered asteroids | 26 of 26 | 26 of 26 |
| Unmatched or unresolved candidates | 0 | 0 |
| Bright eligible objects recovered | 12 of 15 | 10 of 15 |
| P1 bright recovery (needs a denominator of at least 30 and a Wilson lower bound of at least 0.50) | INCONCLUSIVE (denominator 15) | INCONCLUSIVE (denominator 15) |
| P2 stationary chains | **FAIL** (1) | **FAIL** (1) |
| P3 availability | INCONCLUSIVE (8 windows unavailable: archive HTTP 503) | INCONCLUSIVE |
| P4 resources | PASS | PASS |
| P5 truth separation | PASS | PASS |
| **Verdict** | **FAIL** | **FAIL** |

* The arms agreed on 22 numbered asteroids; 4 were found only by A and 4 only by B. **The union is 30 distinct numbered asteroids** (listed in `results.json`), including (421), (855), (23278) and (20001).
* The P2 failure in each arm is one stationary-chain finding. In Arm A it was a weak human label on a candidate truth later matched to a numbered asteroid, and the objective test did not flag it; in Arm B the objective test fired on a slow bright mover observed at closely spaced epochs. Neither finding changes the recorded verdict. Revision 11 revises the stationary diagnostic (see its plan document).
* The result demonstrates recovery on this sample. It does not establish survey-wide completeness or a false-positive rate. P1 could not be decided because the bright denominator was 15.
* P5 proves the governed pipeline made no recorded truth query before the frozen boundary; it cannot prove that nobody looked up a known object out of band.
* Evidence (private planning repository, finalization commit `98dee59`): acceptance result SHA-256 `8a238e8e3a93923ab8d7e0292ea2557514f5179c5a431f61f3acbb205ca51350`; execute receipt `abfb001103b5a47253d8a7c81fb296a990a997e0be50e1ab6a085241af9a0efa`; selection manifest `7ee8ee2ac7cd9e416422e0e181fd5c67f7d822ac79bee2025f6399f1ca308b23`; adjudication record `1601950c0e0628317594af9f77bfa121253aac03d624dcb058310dbb8b61ad7b`; audit-chain head `f725d187b00bc302f757391f92c5bef793783fca836500799ecbcc2a151f779b`.
* `results.json` is a derived summary: counts and designations are read from the per-window scorer output in the acceptance result named above.

## Phase 07, revision 11: frozen and authorized, no result

* Code `a7608528235fa84405f375ff4a7d1d9605e9ef26` (`research/phase07-rev11-authorized`); freeze SHA-256 `b8f9196ba223aa3d7438a46ab0e7bf5524fb0adc66d62d243c977071cca0ef38`; plan document SHA-256 `51ae99bba51d81571172a8397b1a1f5fa02c5d49bec3a618f71091967e668712`; authorization recorded in planning commit `2713502` for attempt `phase07-rev11-primary-20261209-01`.
* Design: 42 five-exposure windows on distinct fields and observing nights (7 / 7 / 28 across three Galactic-latitude bands), one cumulative calendar attempt with annual checkpoints.
* The first checkpoint cannot be queried before **2028-07-03** (550 days after the end of 2026) and also needs an official ZTF/IRSA release record covering the single-exposure products. Later checkpoints: 2029-07-03, 2030-07-04, 2031-07-04. Post-2026 observing is not assumed.
* **No revision-11 metadata query has been made and there is no result.** Authorization is bound to that exact commit; later documentation or packaging commits on `main` do not inherit it.

## Phase 07, revision 11A: fixed interval, terminal selection shortfall

A single-interval variant of revision 11, run on the publicly available part of 2026. The interval, `2026-01-02` through `2026-10-01`, was fixed before it was queried and was queried once. Everything else was revision 11: 42 windows, Galactic split 7 / 7 / 28, one window per field and per night, the same selector, gates and stationary diagnostic.

* **Metadata:** one complete, certified response (10 chunks) with **73,042 accepted rows** and none rejected. Exposures run from 2026-01-09 to 2026-10-01.
* **Windows:** a window needs five exposures of one field, detector quadrant and night within the frozen cadence. The pool held **zero** such groups: 70,063 groups had one exposure, 1,290 had two and 133 had three. So there were **zero qualifying five-exposure candidate windows**, and none could be selected in any Galactic band.
* **Outcome:** `SELECTION_SHORTFALL_INCONCLUSIVE`, terminal. **No pixels were opened, no candidates were generated, and no truth or catalog query was made.** The interval is consumed and is not rerun, moved or enlarged.
* **What it means:** the public 2026 survey cadence does not supply this benchmark's five-exposure windows. This is a prospective sample-design outcome. It is not a recovery result, and it says nothing for or against the pipeline.
* Identities: code `c756903f137cdfaae614eeb91c153328fa8d2997`; PlanDoc SHA-256 `ab65b44d71c13e9cc85141ba2f6b95b7e7fad8340248f69aa07e17037f0edf2b`; freeze SHA-256 `647a36d3ef980e33d26207bb2ca78027cca2cea082258f0b763164436dce4265`; selection manifest SHA-256 `a46b0ea9f1ac5d2409121fed7c053a852de9324e878506c24db72a6e44be240d`; execution receipt SHA-256 `0a57e05b0747dc18aeaf022cdcd5e9c5ac7c2d346efa27cd9068410a67855556`; attempt `phase07-rev11a-primary-20261209-01`; evidence in planning commit `4b3d6ed`. The code is on a branch, not a tag.
* The revision-11 calendar design above stays authorized and unused, but its first-checkpoint months overlap this interval and are no longer unseen.

## How the identities map to history

For completed experiments, the tags identify the code that ran. The Rev-11 tag identifies the code authorized for a future run. They are ancestors of, or archival siblings to, the maintained line. A maintained `main` may contain later documentation and packaging changes; use the tag, not `main`, to reproduce a historical result.
