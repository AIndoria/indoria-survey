# Indoria Survey

Indoria Survey is a Python tool for finding moving objects in the [Zwicky Transient Facility](https://irsa.ipac.caltech.edu/Missions/ztf.html) (ZTF) archive. It links points of light across images into a short track, called a *tracklet*. Only then does it check where known objects should have been.

In the Rev-10 benchmark, Indoria independently recovered **30 known asteroids**. Both search methods failed the check for stationary chains, even though every reported track later matched a known object. [Why did Rev-10 fail?](docs/results.md#rev-10)

## Try it on six images

![Six synthetic exposures ten minutes apart. Orange ticks follow a point of light moving from right to left against fixed stars.](docs/synthetic-tracklet.png)

The orange ticks mark the positions the software measured. The simulated object moves about ten pixels to the left every ten minutes. The two bright stars near the top stay put.

You'll need Python 3.12 and [uv](https://docs.astral.sh/uv/). The six images and their masks come with the repository. Once the dependencies are installed, the example runs offline.

```bash
git clone https://github.com/AIndoria/indoria-survey.git
cd indoria-survey
uv sync --locked
uv run indoria --run-id demo-motion motion detect-link \
  --config configs/phase02/detect-link.toml \
  --observations data/fixtures/phase02/observation-set.json
```

Look for `"tracklet_count": 1` in the output. Open `runs/phase02/demo-motion/tracklets.json` to see the six sky positions and the fitted speed, about **1 arcsecond per minute**. Use a new run ID if you repeat the search.

<details>
<summary>Replay the tracklet or inspect a real ZTF image</summary>

Check the result against the saved run manifest.

```bash
uv run indoria motion replay --manifest runs/phase02/demo-motion/manifest.json
```

This second example reads a [32 × 32 pixel crop](data/fixtures/ztf-science/README.md) from a ZTF exposure and checks its file and sky coordinates. Measuring motion requires several exposures.

```bash
uv run indoria --run-id demo-ztf replay --manifest data/fixtures/ztf-science/manifest.json
```

See the [command guide](docs/phase02.md) for archive downloads and tests with simulated sources. The full ZTF benchmark has a [separate runner](tools/run_discovery_benchmark.py).

</details>

## What you can verify

The [results](docs/results.md) explain how we scored each search and link to the code that ran. The [JSON summary](docs/results.json) lists the asteroid numbers each method recovered. Full campaign records are in a private planning repository.

Two tracks from an [earlier search](docs/results.md#phase-05) remain unmatched under the bounded catalog checks used there. A missing catalog match alone is too little evidence to claim a discovery. [Follow-up is on hold](docs/results.md#phase-06).

Rev-11 has yet to run. A separate attempt, [Rev-11A](docs/results.md#rev-11a), needed five exposures per night. The available sample had at most three for any one field and detector quadrant in a night.

## Contributing

If you try another linker on the six images, share the positions you linked and the speed you measured. For archive searches, please say when you consulted a catalog. [How I use AI and review the images](docs/ai-methodology.md)

## Credits and license

NASA/IPAC IRSA serves the ZTF images. We used IMCCE SkyBoT to check tracks against known objects. See [how to cite Indoria Survey](CITATION.cff), [ZTF credits](https://irsa.ipac.caltech.edu/Missions/ztf.html) and [IRSA acknowledgments](https://irsa.ipac.caltech.edu/ack.html).

Copyright © 2026 Abhishek “Abe” Indoria.

Indoria-Survey's own code is licensed under the [GNU General Public License v3.0 or later](LICENSE). [Third-party code and data](THIRD_PARTY_NOTICES.md) retain their own terms. See also [credits for comparison methods](docs/baseline-asset-rights.md).
