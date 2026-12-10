# Indoria Survey

**Indoria independently recovered 30 distinct, previously catalogued numbered asteroids from archival ZTF images in its sealed Rev-10 benchmark. Rev-10 nevertheless failed its frozen stationary-chain acceptance gate; the failure exposed weaknesses subsequently addressed in Rev-11.** Details, limitations and gate outcomes are in the [results](docs/results.md).

Indoria Survey is a Python research pipeline for finding moving points of light in archival Zwicky Transient Facility (ZTF) images. It detects sources in repeated exposures and links positions consistent with motion into a *tracklet*. It can then compare those tracklets with published Solar System ephemerides. It has independently recovered previously catalogued asteroids in public ZTF data.

## Try it on six images

From a clone of this repository, use Python 3.12 and [uv](https://docs.astral.sh/uv/). The following example uses six synthetic science images and their masks, bundled with the source. After dependency installation it runs offline and needs no archive account or separate planning checkout.

```bash
uv sync --locked
uv run indoria --run-id demo-motion motion detect-link \
  --config configs/phase02/detect-link.toml \
  --observations data/fixtures/phase02/observation-set.json
```

The fixture produces one linked tracklet. The command prints the detection and linking counts and writes its records under `runs/phase02/demo-motion/`. Open `tracklets.json` there to inspect the fitted track and its constituent detections. Use a fresh run ID for a new run. The following commands check the linked result and replay a small real ZTF image fixture.

```bash
uv run indoria motion replay --manifest runs/phase02/demo-motion/manifest.json
uv run indoria --run-id demo-ztf replay --manifest data/fixtures/ztf-science/manifest.json
```

The real fixture is a 32 × 32 pixel crop with a recorded parent image, checksum and sky-coordinate transformation. The six-image example exercises the classical detector and linker. The later full-quadrant benchmark has its own runner and frozen inputs. See the [classical workflow](docs/phase02.md), [fixture provenance](data/fixtures/ztf-science/README.md), and [benchmark runner](tools/run_discovery_benchmark.py).

## What has it recovered?

The full table, definitions, code identities and evidence hashes are in [`docs/results.md`](docs/results.md), with a machine-readable copy in [`docs/results.json`](docs/results.json).

| Experiment | Result |
| --- | --- |
| Phase 05 blind archive search | Recovered numbered asteroids (34595) and (10873), two of 11 eligible known-object appearances in the frozen sample. Nineteen of 24 selected windows executed successfully. |
| Phase 06 follow-up feasibility | The synthetic acceptance run ended on HOLD. At the selected first qualifying night the search could not cover the complete family of allowed orbits with the approved corridors. A later night had complete geometry. Candidate follow-up remains blocked. |
| Phase 07, revision 10 | Two search methods ran on the same 16 of 24 selected windows. Each produced 26 tracklets that matched numbered asteroids. They agreed on 22, giving 30 distinct numbered asteroids across both methods, including (421), (855), (23278) and (20001). |

In the Phase 07 search, one method built local difference images using the other exposures as references. The other used the archive's science-minus-reference images. Both used a common linking procedure. Observation metadata determined the roster. Candidates and review labels were sealed before the known-object service was queried.

**Revision 10 failed the benchmark in both arms.** Each had one stationary-chain finding under the frozen rule. Every delivered tracklet received a qualifying catalog match, but the bright recovery denominator was only 15, below the required 30. Eight windows were unavailable during acquisition. These results demonstrate recovery on a specified sample; they do not establish survey-wide completeness, a general false-positive rate, or discovery of a new object.

## Current prospective work

As of 2026-12-09, Phase 07 revision 11 is frozen and authorized, awaiting its first eligible public-data checkpoint. It calls for 42 five-exposure windows on distinct fields and observing nights, spanning three Galactic-latitude bands. The first checkpoint can qualify no earlier than **2028-07-03** and also requires an official release record covering the necessary archive products. There is no revision-11 recovery result yet. A separate single-interval attempt, revision 11A, ended before any pixels were opened because the public 2026 interval contained no qualifying five-exposure windows ([details](docs/results.md)).

## Reproducibility and collaboration

Runs record the configuration, code identity, input manifests and checksums. Archive downloads and run products are stored separately from source. The small fixtures above can be inspected and replayed from a clone. A historical campaign also needs its exact run inputs, selection and scoring records. The revision-10 result was produced at code commit `0b18272`; the SHA-256 of its acceptance-result file is `8a238e8e3a93923ab8d7e0292ea2557514f5179c5a431f61f3acbb205ca51350`.

For an astronomy or Claudestronomy collaboration, the synthetic sequence is a useful common first example. When comparing methods, identify the input window, report which sources linked across epochs, and say when you consulted the catalog. A tracklet without a catalog match needs further investigation before it supports an identification.

ZTF supplied the observations through NASA/IPAC IRSA. Phase 07 used IMCCE SkyBoT for known-object comparisons. Consult the [ZTF archive and citation guidance](https://irsa.ipac.caltech.edu/Missions/ztf.html), [IRSA acknowledgments](https://irsa.ipac.caltech.edu/ack.html), and the project's [baseline asset and attribution ledger](docs/baseline-asset-rights.md).

## How we use AI

We use language models to help write and review code, challenge scientific assumptions, and investigate unexpected results. In the Rev-10 benchmark, the image-processing pipeline detected sources and linked them into candidate tracks. With those tracks already recorded, I stepped through aligned ZTF images and marked apparent motion and unusual features without candidate overlays or catalog identifications. A separate review assessed the recorded candidates before the known-object comparison.

[More about our workflow](docs/ai-methodology.md)

## License

Indoria Survey's own code is licensed under the GNU General Public License, version 3 or later ([`LICENSE`](LICENSE)). Third-party code, data and reference files keep their own terms; see [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
