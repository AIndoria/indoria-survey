# How we use AI

Indoria Survey uses language models as engineering and review tools around a conventional astronomical pipeline.

The software performs the measurements: source detection, position measurements, motion linking, scoring, and known-object comparison. Language models help with the surrounding work — writing and reviewing code, reasoning about scientific choices, looking for counterexamples, and investigating things that do not behave as expected.

Sometimes one model implements a change and another is asked to challenge it or find a case where it breaks. Their output can suggest what to test, but it is not astronomical evidence. The evidence comes from the images, measurements, reproducible code, and catalog or ephemeris data.

## I also look at the images

Human inspection is part of some experiments.

During Rev-10, the pipeline first generated its candidate tracks. Separately, before I saw candidate overlays or catalog identities, I stepped through aligned ZTF image sequences and marked things that appeared to move, streak, flash, or otherwise look unusual.

I often stepped through the frames much faster than the default animation because subtle motion was considerably easier to see that way.

Those marks were whole-field observations. They could not create a candidate, remove one, or alter what the detection and linking software had already produced.

Candidate-specific review happened later. That review could affect the benchmark verdict, so it was also completed before the known-object comparison.

Only after the required pre-truth review was sealed did the benchmark query the known-object service.

## Keeping the answer hidden until the end

For prospective runs, we freeze the important choices before looking at the protected data: things like sample selection, thresholds, code version, exclusions, and what counts as a pass.

The reason is simple. Once you know that a dot is a particular asteroid, it becomes very easy to reinterpret earlier decisions in its favor.

If a frozen run fails, we keep the failure. We can use what happened to improve the next revision, but we do not rewrite the previous result.

## Rev-10 was useful because it failed

Rev-10 recovered 30 distinct, previously catalogued numbered asteroids, but both search arms still failed the frozen stationary-chain gate.

The two failures were different.

In Arm A, the truth-blind candidate review labeled one candidate as a stationary chain even though the objective stationary check did not flag it. After the catalog comparison was opened, that candidate matched a numbered asteroid.

In Arm B, the objective stationary check itself was fooled by a real slow-moving asteroid. Several exposures were close enough together that the asteroid's own light still overlapped its earlier measurement positions, which looked like persistence at a fixed location.

We kept the Rev-10 verdict as it was.

Rev-11 changes the objective check so that it only uses comparison exposures where a mover following the fitted track should have cleared the earlier measurement aperture and seeing footprint. If there are not enough such exposures, the objective test returns `NOT_EVALUABLE` instead of forcing a yes-or-no answer. The truth-blind candidate review still has to resolve the case where possible; if both the objective test and the reviewer cannot decide, the benchmark cannot quietly treat that as a clean pass.

Rev-11 is frozen and authorized, but it has not produced a prospective result yet.

## What AI is doing here

Language models are useful because they let me move quickly between implementation, scientific reasoning, review, and debugging. They have also found real problems in proposed methods.

But a model saying “this looks like an asteroid” does not make it an asteroid.

The interesting claims still have to come back to inspectable images, measured positions and fluxes, reproducible software, and eventually an astronomical catalog or ephemeris service.

That is the basic idea behind the project: use humans, language models, and deterministic software for the things each is good at, while keeping enough of the process recorded that someone else can see what actually happened.

## More information

- [Results](results.md)
- [Third-party notices](../THIRD_PARTY_NOTICES.md)
- [Asset and attribution ledger](baseline-asset-rights.md)
