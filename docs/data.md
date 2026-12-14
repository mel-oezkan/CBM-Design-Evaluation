# Data

`scripts/prepare_data.py` downloads each dataset, verifies its checksum, extracts it and checks
the result. One command per dataset gives a folder that the loader accepts:

```bash
uv run python scripts/prepare_data.py cub cub-parts waterbirds --root data
uv run python scripts/prepare_data.py --check all --root data     # validate only, download nothing
```

| Target | Folder under `--root` | Source | Prepared by |
|---|---|---|---|
| `cub` | `CUB_200_2011/` (+ `attributes.txt` next to it) | [Caltech data record](https://data.caltech.edu/records/65de6-vp158) | download |
| `cub-parts` | `CUB_200_2011/part_segmentations/AnnotationMasksPerclass/` | [CUB70 masks](https://github.com/hamedbehzadi/CUB70-PartSegmentationDataset) (67 classes) | download |
| `cub-koh-split` | `CUB_processed/class_attr_data_10/` | Koh et al.'s Codalab bundle `0x5b9d528d2101418b87212db92fea6683` | manual, then check |
| `waterbirds` | `waterbirds/` | group DRO release `waterbird_complete95_forest2water2` | download |
| `metashift` | `metashift/` | [SubpopBench](https://github.com/YyzHarry/SubpopBench) cat/dog subset | manual, then convert |

The script prints each dataset's terms of use before it starts. Archives stay in `--root`, and a
later run reuses an archive while its SHA-256 matches. The script skips a folder that passes the
check. It never overwrites a folder that exists but fails the check; it prints the problems instead.
It extracts into a hidden `.partial` folder and moves the result into place at the end, so a cut-off
extraction leaves nothing that a later run refuses. A Waterbirds folder that is already extracted
under the archive's name is renamed, not downloaded again.

`--check` compares each folder with the published dataset: expected files, row counts (images,
attributes, part locations) and split sizes. Then it builds the registered loader on the folder.
Each problem comes as one line that says what is wrong, for example:

```text
cub: data/CUB_200_2011
  FAIL data/CUB_200_2011/images.txt not found; found data/CUB_200_2011/CUB_200_2011/images.txt: the folder is nested one level too deep, move its content up
  to fix: fix the problems above by hand, or move data/CUB_200_2011 away and run uv run python scripts/prepare_data.py cub --root data
```

The `to fix` line depends on the state: it names a missing dependency first (`cub` for
`cub-parts`), offers a move for a folder that exists, and gives the download command or the full
manual steps for a folder that does not. A failed download or a malformed file is reported as a
`FAIL` line, and the script goes on with the next dataset.

## Folder layouts

Point `dataset.root` at:

- **Waterbirds**: the standard folder with `metadata.csv` (`img_filename, y, split, place`), as
  released with group DRO (`waterbird_complete95_forest2water2`). The script renames it to
  `waterbirds/`, the root the anchors use.
- **CUB**: the official `CUB_200_2011` directory
  ([Caltech data record](https://data.caltech.edu/records/65de6-vp158)). Attributes are class-level majority-voted by
  default (`majority_vote: mean`: >= 50% of the class's official-train images, counting "not
  visible" as absent; 93 concepts). `majority_vote: koh` follows Koh et al.'s code (train split only,
  "not visible" negatives ignored, ties -> present; 112 concepts), and `split_dir:` takes their
  `CUB_processed/class_attr_data_10` folder (Codalab worksheet 0x362911581fcd4e048ddfd84f47203fd2)
  to use their train/val split. Each attribute is mapped to its body part's keypoint for localization.
  Concept names are the raw attribute keys (`has_bill_shape::curved_(up_or_down)`). For text
  encoders, `discovery: {name: dataset, text: readable}` passes the phrase `curved (up or down) bill
  shape` instead (`CUB.concept_text()`); the names, and so annotation matching, stay unchanged.
  Optional part segmentations for `part_iou` (CUB70, 67 classes) go to
  `<root>/part_segmentations/AnnotationMasksPerclass/` (target `cub-parts`), or set
  `dataset.part_segmentations`.
- **CIFAR-10 / CIFAR-100** (`cifar10`, `cifar100`): the extracted python version from
  [the CIFAR page](https://www.cs.toronto.edu/~kriz/cifar.html). `root` is the extracted folder itself
  (`cifar-10-batches-py/` or `cifar-100-python/`); CIFAR-100 uses its 100 fine labels. Validation is a
  seeded holdout of the official train split (`val_fraction: 0.1`, `split_seed: 0`). There are no
  concept annotations, so use label-free discovery (`llm`, `kb`) and alignment (`clip`, `dino`); `human`
  alignment, `dataset` discovery and the `concepts`, `localization`, `part_iou` and `keypoint_distance`
  evaluators refuse the dataset. Images stay in memory, so stages that read image files (`vlm`
  discovery, the `grounding_dino` scorer, segment instance sources) refuse them too.
- **MetaShift**: a folder with `metadata.csv` (`filename, y, a, split`; `filename` relative to the
  folder). SubpopBench's preprocessing writes `metashift/metadata_metashift.csv` instead, with paths
  that start at its `--data_path`. `prepare_data.py metashift` prints the SubpopBench steps and
  converts that file to `metadata.csv`. It never overwrites a `metadata.csv` that exists.
- **Synthetic**: generated in memory; no `root` needed. Pair it with the `toy` backbone for fully
  offline runs.

## Caches

Backbone features are cached under `paths.cache/features/` and keyed by dataset and backbone. All
runs sharing a dataset and backbone reuse them, so training a CBM runs only on cached tensors.
Patch-feature caches also store each concept's part mask, so their key also hashes every sample's
keypoints: a changed concept-to-part mapping gets a new cache instead of reading stale masks.
LLM, VLM, ConceptNet and Grounding DINO outputs are cached under the same directory.

VLM responses are keyed by each image's SHA-256 digest and media type in request order.
Moving images without changing their contents or media types reuses the response.
Earlier path-based VLM entries miss once, so rerunning discovery can incur API charges
and return a different concept list. Use `--force` or a new results file to rerun an
existing experiment. Text-only LLM keys are unchanged.

Two feature caches are large: augmented views (`augment: {views: V}`, about 1.6 GB for CUB train +
val at 64 views of Inception) and patch features (about 4–5 GB per backbone for CUB). Only some configs
read them, so they can be deleted when unused. Each time a run reads or writes one, a marker file
next to it (`<file>.last_used`) records the time. `cbm-eval cache prune` deletes every marked file
that no run used for 5 days (`--unused-days`; `--dry-run` only lists them). Clean features and the
LLM/VLM caches have no marker and are never deleted. Deleting a cache does not change results: the
next run that needs it extracts it again.

Every cache file is written to a temporary `<file>.<token>.partial` next to it and renamed when it is
complete. A run killed during a write (a crash, or a Modal job stopped at its time limit) leaves only
the `.partial` file, which no run reads: the next run computes the cache again. `cbm-eval cache prune`
also deletes `.partial` files older than `--unused-days`, anywhere in the cache.

| Cache | Size (CUB) | Pruned when unused |
|---|---|---|
| Clean features, one vector per image | ~35–100 MB per backbone | no |
| Augmented views | ~1.6 GB per feature set | yes |
| Patch features | ~4–5 GB per backbone | yes |
| LLM, VLM, ConceptNet, Grounding DINO | small; costly to rebuild | no |

On Modal, prune the volume's cache with a launch (`--max-hours 0.1` on the `cpu` profile costs about
$0.03 at most): `uv run python scripts/modal_ops.py launch --profile cpu --max-hours 0.1 --approve-usd 0.04
--purpose "cache prune" -- cbm-eval cache prune`. The Koh et al. 2020 launches prune once before they
run.

`llm` and `vlm` discovery call Claude (`claude-opus-5-5` by default; override with `model:`). Server-side
refusal fallback is enabled. Credentials come from `ANTHROPIC_API_KEY` or an `ant auth login` profile.
A response cut off at `max_tokens` (default 4000) raises instead of being cached; raise it with
`{name: llm, max_tokens: 8000}`.
