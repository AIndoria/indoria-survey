# How I use AI in Indoria Survey

I use language models to write code, review changes and work through unexpected results. Sometimes I give one model the implementation and ask another to find a case where it breaks.

In [Rev-10](results.md#rev-10), the Python pipeline measured the positions of sources and linked them into tracks. I also looked for motion by eye.

## What I could see

I stepped through images of the same field, aligned so the stars stayed put. I often went much faster than the default animation. That made small shifts easier to see.

I marked anything that caught my eye, including streaks and flashes that appeared in just one frame. There were no boxes around the software's detections or names from a catalog. The pipeline had already saved its tracks. My marks couldn't add or remove one.

## Which judgments counted

A separate review looked at the individual tracks. One question was whether the software had joined several stationary stars into what looked like a single moving object. A reviewer flagged one track for exactly that reason. It later matched a numbered asteroid.

We'd decided in advance that even one such flag would fail that search method. We recorded the review decisions before looking up known objects, so the later match couldn't change the verdict.

[See the results for both methods](results.md#rev-10) or read the code for the [whole-field review](https://github.com/AIndoria/indoria-survey/blob/0b18272ac9e70468cfe786fc11161298a035531b/src/indoria/discovery/review.py) and the [individual track review](https://github.com/AIndoria/indoria-survey/blob/0b18272ac9e70468cfe786fc11161298a035531b/src/indoria/discovery/adjudication.py).
