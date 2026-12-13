<a name="results"></a>
<a name="summary"></a>

# Indoria Survey results

In the Rev-10 search of Zwicky Transient Facility (ZTF) images, two methods recovered **30 distinct numbered asteroids** between them. Every track matched a known object. Both methods **failed** the benchmark.

[Rev-10](#rev-10) · [Rev-11 and 11A](#rev-11) · [Earlier searches](#phase-05) · [Code and evidence](#code-and-evidence)

<a name="rev-10"></a>
<a name="phase-07-revision-10-two-arm-prospective-benchmark-fail"></a>

## Why did Rev-10 fail?

The test had a strict rule. A single track flagged as a *stationary chain* would fail a method, even if the track later matched a known asteroid. A stationary chain is a false track made by linking different stars in successive images.

- **Arm A** subtracted a reference image built from the other four exposures in the sequence. A language model proposed a stationary-chain label for one track. The label was [accepted during review](ai-methodology.md#which-judgments-counted), although the automated check didn't flag that track.
- **Arm B** used ZTF's own difference images. Here the automatic check flagged a slow asteroid. It had moved so little between exposures that its light still fell inside the circle used to measure its earlier position.

Both methods used the same software to link detections. We recorded the tracks and review decisions before asking SkyBoT which known objects crossed the images. Both flagged tracks matched numbered asteroids. The original verdict stands.

### What did the search recover?

We used observation metadata to select 24 *windows* from 2020–2021. Each window contained five exposures of one detector quadrant on one night. The archive returned HTTP 503 errors for eight windows, leaving **16** for both methods to search.

| Rev-10 measurement | Arm A | Arm B |
| --- | ---: | ---: |
| Tracks matched to numbered asteroids | 26 of 26 | 26 of 26 |
| Asteroids recovered by this arm alone | 4 | 4 |
| Unresolved tracks | 0 | 0 |
| Eligible bright objects recovered | 12 of 15 | 10 of 15 |

The two methods shared 22 recoveries, including asteroid (421). Each found four more. For example, only A found (23278) and only B found (20001). [All 30 asteroid numbers](results.json)

### Why only 15 bright targets?

The count of 30 includes asteroids of any brightness found by either method. The recovery test asks a different question. Of the bright objects the catalog predicted in the images, how many did each method find?

We counted each appearance of an eligible bright object in a window, including any the software missed. Only 15 appearances qualified in each arm. The test required at least 30.

### Benchmark verdict

| Rev-10 check | Outcome for both arms | Reason |
| --- | --- | --- |
| P1 · Bright-object recovery | Inconclusive | 15 eligible appearances out of 30 required. |
| P2 · Unresolved tracks and stationary chains | **Fail** | One stationary-chain flag per arm. |
| P3 · Image availability | Inconclusive | Eight of 24 windows unavailable after retries. |
| P4 · Resources | Pass | Both arms stayed within the limits. |
| P5 · Truth separation | Pass | The pipeline began the required catalog checks only after we sealed the review decisions. |

The results apply to this sample. They give no survey-wide estimate of completeness or the false-positive rate.

<details>
<summary>Scoring details</summary>

**P1.** A bright object (V ≤ 19) had to fall within at least four usable exposures spanning 20 minutes or more and move at 0.3–30 arcseconds per minute. The lower end of the two-sided 95% Wilson interval for recovery had to reach 50%.

**P2.** In addition to the zero-flag rule, the one-sided 95% Garwood upper bound on the unresolved count had to be at most two per executed window.

**P5.** The pipeline also verified complete catalog coverage for every window it scored. The check covers the pipeline's recorded activity. It cannot detect a lookup outside the pipeline.

See the [scoring code](https://github.com/AIndoria/indoria-survey/blob/0b18272ac9e70468cfe786fc11161298a035531b/src/indoria/discovery/scoring.py) and [pass criteria](https://github.com/AIndoria/indoria-survey/blob/0b18272ac9e70468cfe786fc11161298a035531b/src/indoria/discovery/acceptance.py) used for Rev-10.

</details>

<a name="rev-11"></a>
<a name="phase-07-revision-11-frozen-and-authorized-no-result"></a>

## Rev-11 and Rev-11A

Rev-11 checks for a stationary source only in exposures where the moving object should have cleared the measurement area. With too few such exposures, the check returns `NOT_EVALUABLE`. If the reviewer also cannot decide, the method cannot pass.

Both designs call for 42 five-exposure windows, each from a different field and a different observing night. They require 7, 7 and 28 windows across three bands of Galactic latitude.

<a name="rev-11a"></a>
<a name="phase-07-revision-11a-fixed-interval-terminal-selection-shortfall"></a>

### Rev-11A stopped before opening images

We fixed the interval (January 2 through October 1, 2026 UTC) before querying the archive. We grouped **73,042** usable metadata rows by field, CCD, quadrant and night. The largest group had **three exposures**. The search needed five.

The attempt ended with `SELECTION_SHORTFALL_INCONCLUSIVE`. It stopped before image processing, candidate generation or catalog lookup. Recovery remains unmeasured.

<details>
<summary>Exposure counts and interval limits</summary>

The query ran once in ten chunks. All responses passed the completeness checks. The first exposure was on January 9 and the last on October 1. No rows were rejected. There were 70,063 groups with one exposure, 1,290 with two and 133 with three. The interval is closed to further selection attempts under this design.

</details>

### Rev-11 calendar benchmark

**No result yet.** Rev-11 is authorized. We have made no query under that plan. Rev-11A has already exposed part of the first year's metadata.

The earliest start is **2028-07-03**. Rev-11 also requires an official release record covering the single-exposure images and metadata through the end of 2026.

<a name="phase-05"></a>
<a name="phase-05-blind-archive-search-accepted"></a>

## Phase 05 · Blind archive search

**Accepted.** The pipeline recovered **2 of 11** eligible known objects, asteroids (34595) and (10873). The 11 objects appeared across nine fields and nine nights. We processed 19 of 24 selected windows and kept the five failed or unavailable windows in the total.

Of four accepted tracks, two matched those asteroids. A search with SkyBoT and Horizons found no match for a third. The fourth had incomplete catalog coverage at scoring time. A later check of all 69 objects in its comparison list also found no match. Neither unmatched track establishes a discovery.

<details>
<summary>Two caveats about the historical score</summary>

The scorer can classify some missing inputs as unavailable windows. This run checked the inputs in advance. A linker field labeled as peak memory actually summed memory values. The original score is preserved.

</details>

<a name="phase-06"></a>
<a name="phase-06-package-0-amended-multi-corridor-feasibility-hold"></a>

## Phase 06 · Can we find the object again?

**HOLD.** We tested the follow-up procedure on a simulated object. Several orbits fit its initial positions, so the search had to cover all the places those orbits could take it.

On September 14, 2026, the first qualifying night in the simulation, the search could cover only part of that region within the allowed limits. September 16 had complete coverage, but the rules required the first qualifying night. The run finished within its request and resource budgets. Follow-up on the actual candidate remains blocked.

<a name="how-the-identities-map-to-history"></a>

## Code and evidence

The [public summary](results.json) contains the measurements, asteroid numbers and run identifiers. Check its [SHA-256](results.sha256) with `sha256sum -c results.sha256` from the `docs` directory. The underlying campaign files are in a private planning repository. The checksums below identify those files for readers with access.

| Experiment | Code | Research tag or branch |
| --- | --- | --- |
| Phase 05 | [`cc606ea`](https://github.com/AIndoria/indoria-survey/tree/cc606ea261d19453a35f1be372d53c2654eaa4bc) | `research/phase05-accepted` |
| Phase 06, Package 0 | [`e9e6f3c`](https://github.com/AIndoria/indoria-survey/tree/e9e6f3c6c203fd70ed79dede9a3997dbb5a94e1f) | `research/phase06-package0-hold` |
| Phase 06, separate geometry replay | [`b3caf94`](https://github.com/AIndoria/indoria-survey/tree/b3caf94ac91109b614bfa04c1f2776c3131b6898) | `research/phase06-wrap-safe-replay` |
| Phase 07, Rev-10 | [`0b18272`](https://github.com/AIndoria/indoria-survey/tree/0b18272ac9e70468cfe786fc11161298a035531b) | `research/phase07-rev10-executed` |
| Phase 07, Rev-11 | [`a760852`](https://github.com/AIndoria/indoria-survey/tree/a7608528235fa84405f375ff4a7d1d9605e9ef26) | `research/phase07-rev11-authorized` |
| Phase 07, Rev-11A | [`c756903`](https://github.com/AIndoria/indoria-survey/tree/c756903f137cdfaae614eeb91c153328fa8d2997) | Branch `feat/prospective-discovery-rev11a` |

For a completed run, use the linked commit and the original inputs. The Rev-11 authorization applies only to its tagged commit. Later changes on `main` fall outside that authorization.

<details>
<summary>Phase 05 · Acceptance and score</summary>

- Planning commit `32ca9ef`
- Score file `2bdb6fc1cafc233f49663d1a46cc19a7941469651f118f3c16a60a3132e01f22`
- Canonical score record `4c718204767ffa176538654aff76597881fe04cfb96eb4d87e10b2087e388332`

</details>

<details>
<summary>Phase 06 · Package 0 decision</summary>

- Planning closure `c18178c`
- Outcome `HOLD_PACKAGE_0_FEASIBILITY`
- Reason `selected_stage1_opportunity_incomplete_physical_family_coverage`
- Execution receipt `ad8e2c8cbc7402b8241a965f7a43ca2cbeedb1687cee9591ef5ca02875c60ccd`

</details>

<details>
<summary>Rev-10 · Benchmark records</summary>

- Attempt `phase07-rev10-primary-20261207-01`
- Planning commit `98dee59`
- Freeze `b756da7d72aea8ec3e607b822e2fa59051b986c8dd9adf4f8499ecb0e232a6c6`
- Selection manifest `7ee8ee2ac7cd9e416422e0e181fd5c67f7d822ac79bee2025f6399f1ca308b23`
- Execution receipt `abfb001103b5a47253d8a7c81fb296a990a997e0be50e1ab6a085241af9a0efa`
- Adjudication record `1601950c0e0628317594af9f77bfa121253aac03d624dcb058310dbb8b61ad7b`
- Audit chain head `f725d187b00bc302f757391f92c5bef793783fca836500799ecbcc2a151f779b`
- Acceptance result `8a238e8e3a93923ab8d7e0292ea2557514f5179c5a431f61f3acbb205ca51350`

</details>

<details>
<summary>Rev-11 · Calendar design</summary>

The first checkpoint covers 2026, with a 550-day release lag. If the sample is too small, the same attempt can consider a longer interval on 2029-07-03, 2030-07-04 and 2031-07-04. The schedule makes no assumption about observations after 2026.

- Attempt `phase07-rev11-primary-20261209-01`
- Planning authorization `2713502`
- Plan `51ae99bba51d81571172a8397b1a1f5fa02c5d49bec3a618f71091967e668712`
- Freeze `b8f9196ba223aa3d7438a46ab0e7bf5524fb0adc66d62d243c977071cca0ef38`

</details>

<details>
<summary>Rev-11A · Selection records</summary>

- Attempt `phase07-rev11a-primary-20261209-01`
- Planning commit `4b3d6ed`
- Plan `ab65b44d71c13e9cc85141ba2f6b95b7e7fad8340248f69aa07e17037f0edf2b`
- Freeze `647a36d3ef980e33d26207bb2ca78027cca2cea082258f0b763164436dce4265`
- Selection manifest `a46b0ea9f1ac5d2409121fed7c053a852de9324e878506c24db72a6e44be240d`
- Execution receipt `0a57e05b0747dc18aeaf022cdcd5e9c5ac7c2d346efa27cd9068410a67855556`

</details>
