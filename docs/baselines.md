# Published astronomy ML baselines

Phase 01 runs historical BRAAI and DeepStreaks inference in isolated CPU OCI images. The Python 3.12 Indoria environment does not import TensorFlow or Keras. These systems are reference baselines, not scientific authorities. No model is trained or fine-tuned here.

## Prepare frozen assets and images

The `prepare` command is the only baseline command that accesses the network. It requires `--allow-download`, checks out the revisions pinned in the Phase 01 configuration, verifies architecture/weight hashes, records local asset provenance, and builds the isolated image. Model weights and upstream examples are stored below ignored `data/raw/baselines/`.

```bash
uv run python tools/baselines.py prepare --model braai --allow-download
uv run python tools/baselines.py prepare --model deepstreaks --allow-download
```

OCI inference is run with `--network=none`, a read-only workspace mount, and a writable run directory only. Assets are not vendored or redistributed. Of the two BRAAI notebook alerts frozen in the PlanDoc, only the `714…` example is used: its ZTF `programid=1` marks a public-time alert. The `893…` example is excluded because it is `programid=2` private-time data. The public alert's `candidate.rb` field is not ground truth. DeepStreaks' checked-in synthetic controls exist only to verify preprocessing, branch execution and output wiring; their drawn shapes are not astronomical labels.

## Run and verify

```bash
uv run python tools/baselines.py run --config configs/baselines/braai.toml
uv run python tools/baselines.py run --config configs/baselines/deepstreaks.toml
uv run python tools/baselines.py verify --manifest runs/baselines/REPLACE_WITH_RUN_ID/manifest.json
```

Runs are immutable and stored under ignored `runs/baselines/`. `manifest.json` records code/source identity, approved plan digest, config/input/model hashes, upstream revision and license notes, host and isolated runtime identity, predictions, timing, commands and output hashes. Paths are workspace-relative so a copied workspace can be verified after relocation. `verify` is offline and checks every referenced input, upstream asset and output. `prepare` is never called from import or run/verify.

BRAAI uses m7's row-wise Keras normalization, science/template/difference channel order and bottom/right 63×63 padding. DeepStreaks records three separate VGG6 branches: `rb`, `sl` and `kd`. Its diagnostic decision is strictly `score > 0.5`; the upstream watcher uses `>=` in one code path, and this discrepancy is recorded rather than reconciled silently. Neither model's diagnostic scores are assumed calibrated probabilities.

## Interpreting results

The original BRAAI bulk evaluation files were unavailable at the frozen upstream URLs. A matching public labeled DeepStreaks evaluation collection was not verified. One public upstream BRAAI alert supports local inference comparison only. DeepStreaks synthetic controls support engineering and numerical preprocessing checks only. No accuracy, recall, false-positive rate or paper-level performance claim is made without suitable lawful labels. Upstream reported metrics are quoted with their original scope and are not treated as reproduced measurements.

The Tails attempt is optional and budget bounded. Its result distinguishes installability, checkpoint availability/rights, public inputs and inference. A documented deferral is not a reproduced Tails baseline.
