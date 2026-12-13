# How I use AI in Indoria Survey

I use language models to write code, review changes and work through unexpected results. Sometimes I give one model the implementation and ask another to find a case where it breaks.

In [Rev-10](results.md#rev-10), the Python pipeline measured the positions of sources and linked them into tracks. I also looked for motion by eye.

## What I could see

I stepped through images of the same field, aligned so the stars stayed put. I often went much faster than the default animation. That made small shifts easier to see.

I marked anything that caught my eye, including streaks and flashes that appeared in just one frame. There were no boxes around the software's detections or names from a catalog. The pipeline had already saved its tracks. My marks couldn't add or remove one.

## Which judgments counted

For the separate review of individual tracks, I used a language model to propose labels from the evidence packets. It flagged one Arm A track as a *stationary chain*, meaning the software appeared to have linked several different stars into a single moving object. The automated check didn't flag that track.

I spot-checked the proposed labels and accepted the set. We sealed those decisions before looking up known objects. The flagged track then matched asteroid (23278).

We'd decided in advance that even one stationary-chain flag would fail a search method. The later match couldn't change that verdict.

[See the results for both methods](results.md#rev-10) or read the code for the [whole-field review](https://github.com/AIndoria/indoria-survey/blob/0b18272ac9e70468cfe786fc11161298a035531b/src/indoria/discovery/review.py) and the [individual track review](https://github.com/AIndoria/indoria-survey/blob/0b18272ac9e70468cfe786fc11161298a035531b/src/indoria/discovery/adjudication.py).
