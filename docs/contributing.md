# Contributing

## Development setup

```bash
uv sync                                          # core + pytest, ruff, pre-commit
uv run pre-commit install                        # once per clone: ruff format on every commit
uv run pytest -q --testmon                       # while working: only the tests your change touches
uv run pytest -q                                 # full suite before a commit/PR: ~35 s, offline
uv run --group docs properdocs serve             # live docs preview at http://127.0.0.1:8000
uv run --group docs properdocs build --strict    # must build without warnings
```

The pre-commit hook runs `ruff format` (line length 88, `[tool.ruff]` in `pyproject.toml`) on
the Python files you stage. Keep `rev` in `.pre-commit-config.yaml` equal to the ruff version in
`uv.lock`. The repo-wide format commit is listed in `.git-blame-ignore-revs`; run
`git config blame.ignoreRevsFile .git-blame-ignore-revs` once so `git blame` skips it.

`--testmon` ([pytest-testmon](https://testmon.org)) records which code each test executes and
then reruns only the tests whose code changed. The first run is a full run that builds the
record in `.testmondata`. It misses two kinds of change, so run the full suite after them:

- non-Python files: a YAML under `configs/` or test data;
- module-level code: a class-level flag (`supports_bags`, `needs_patches`), a constant or a
  registered name. Python runs it at import, outside any test, so a test that only reads the
  value is not linked to the file that sets it.

The full suite must pass before a commit or PR.

The tests never touch the network or download weights, so they run anywhere. Please keep it that
way: inject stub clients and models through constructor arguments instead (examples below).

## Adding a component

```python
from cbm_eval.registry import FILTERING
from cbm_eval.stages.base import Filter


@FILTERING.register("my_filter")
class MyFilter(Filter):
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold

    def filter(self, concepts, ctx):
        ...
        return concepts.subset(keep)
```

Import the module from its package `__init__.py`. It then becomes available as `{name: my_filter, threshold: 0.3}`.

A new loss is a training subclass that overrides one hook, `_task_loss(logits, batch)` or
`_concept_loss(layer, batch, logits=None)`, registered under its own name:

```python
import torch.nn.functional as F

from cbm_eval.registry import TRAINING
from cbm_eval.stages.training import Joint


@TRAINING.register("joint_smooth")
class JointSmooth(Joint):
    def __init__(self, smoothing: float = 0.1, **kw):
        super().__init__(**kw)
        self.smoothing = smoothing

    def _task_loss(self, logits, b):
        return F.cross_entropy(logits, b.y, label_smoothing=self.smoothing)
```

The rules below are the full contract. They are also kept in `CLAUDE.md` at the repository root,
which AI coding assistants read, so both stay in sync.

--8<-- "CLAUDE.md:rules"

## Architecture review

Pull requests that change the architecture (a new stage, interface or cache, a change to how
runs are keyed) get an architecture review as a PR comment. The workflow
(`.github/workflows/architecture-review.yml`) does not run on its own. Start it by hand for one PR:

```bash
gh workflow run architecture-review.yml -f pr=<number>
```

The reviewer checks each commit against the rules above and asks whether a one-stage ablation
still measures only that stage and whether existing results still match their `run_id`. It is
advisory and does not block merging. It needs the repository secret `ANTHROPIC_API_KEY`.

To run the same review locally before pushing, ask Claude Code to use the
`architecture-reviewer` agent (`.claude/agents/architecture-reviewer.md`), or headless:

```bash
claude -p "Use the architecture-reviewer agent to review origin/main..HEAD"
```
