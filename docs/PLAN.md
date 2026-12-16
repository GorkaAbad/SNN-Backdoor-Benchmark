# SNN Backdoor Benchmark: design and implementation plan

Package `sbb`. Describes sbb 3.0.0 with benchmark 1.1.0, the last release. Last updated: 2026-12-16.

## 0. How to use this document

This document describes the design of sbb as it is. It is written for maintainers and contributors.

- The interfaces in section 6 are contracts. If one has to change, update this document first, in the same pull request.
- How the design came to be is in `docs/releases/`, in the git history, and in the roadmap that this document held up to tag `v3.0.0` ([section 13 at v3.0.0](https://github.com/GorkaAbad/SNN-Backdoor-Benchmark/blob/v3.0.0/docs/PLAN.md#13-roadmap)).

## 1. Goal and scope

A living benchmark for backdoor attacks and defenses on spiking neural networks (SNNs), mainly with neuromorphic event data. Anyone can submit an attack or a defense. The harness evaluates it against every compatible method already registered, under explicit threat models, and publishes the results on a leaderboard.

Principles:

1. **Typed threat models.** Which attack and defense pairs are comparable, and which cells are N/A, is derived from machine-checked cards. Nothing is curated by hand.
2. **One code path.** The same `sbb run-cell` entry point runs on a laptop, on GitHub runners, on a Slurm cluster or on HF Jobs.
3. **Bring your own compute.** The project needs no paid compute. Trust comes from independent reproduction, not from a central service.
4. **Provenance everywhere.** Every number is produced by the harness and carries provenance. Hand-typed results are never accepted.
5. **Modular and non-repetitive.** One base class per role, plugins registered by name, one training loop, one data pipeline.
6. **Reproducible.** Pinned environment, deterministic runs, a replication record for every ported method.

Out of scope: federated learning, ANN-to-SNN conversion, static-image datasets, physical recordings, deployment on neuromorphic hardware.

## 2. Glossary

| Term | Meaning |
|---|---|
| Scenario | Fixed dataset, split, representation, architecture, training recipe and budget. |
| Cell | One evaluation of (scenario, attack, defense, seed). Unit of work, caching and verification. |
| Attack, defense | Plugins. Each one is a class plus a card. |
| Card | YAML file with a plugin's threat model, metadata and frozen hyperparameters. |
| Capabilities | What an attacker controls. |
| View | The resources a defense needs to see. |
| Avail(c) | The resources still in the defender's hands when the attacker holds capabilities c. |
| DefenderView, AttackerView | Proxy objects that give a plugin only the resources its card declares. |
| Trigger | Transformation of raw events that activates the backdoor. A `FrameTrigger` transforms the encoded frames instead. |
| PoisonSet | Overlay of modified training samples: indices, new samples, new labels. |
| Defender pool | Clean training samples reserved before the attack. The attacker cannot modify them. |
| Zoo | Cached clean and backdoored models, published on Hugging Face. |
| Benchmark spec | Versioned YAML with datasets, splits, scenarios, battery, seeds, tracks and tolerances. |
| Track | `lite` (CPU, verified on GitHub runners), `full` (GPU, verified by independent reproduction) or `clean_label` (clean-label attacks only, GPU, verified like `full`). A track can name methods `gpu_only`: their cells keep the track's scenarios but are full-track cells (benchmark 1.0.2, `sneaky_dynamic` on N-MNIST). |
| Site | A compute environment, described by a SiteProfile kept outside the repository. |
| Status | `self-reported`, `reproduced`, `disputed`, `not-applicable` or `failed`. Computed, never set by hand. |

## 3. Threat-model formalism

### 3.1 The game

Each cell is a security game. The harness plays the challenger:

1. **Compatibility.** Check the cards (3.4). If the defense needs a resource that Avail does not provide, the cell is N/A with a reason and nothing else runs.
2. **Data.** Load the clean train and test splits and fix the seed. Reserve the defender pool: a class-stratified fraction of the train split (default 5%) that the attacker cannot modify. It stays in the training set.
3. **Clean reference.** Get the clean model for this scenario and seed (cached, shared by all cells).
4. **Attack.** The attacker acts within its capabilities through an AttackerView. A poisoning attack returns a PoisonSet and a trigger. A model attack returns a model and a trigger.
5. **Victim.** For poisoning attacks, the harness trains the victim on the train split with the PoisonSet overlay, using the scenario recipe. The undefended backdoored model is cached and shared.
6. **Attack validity.** `CA(backdoored) >= CA(clean) - delta`. Otherwise the result is `invalid_attack`. Validity is judged per seed (user decision of 2026-10-23). The leaderboard averages a cell over its valid seeds, lists the left-out seeds with their reasons, and shows the cell as invalid only when no seed is valid. On DVS128 Gesture, whose test set has 288 samples, the 3-point budget is 8 samples, close to the spread between seeds. An attack whose card sets `keeps_clean_accuracy: false` trades clean accuracy for its backdoor by design, and its cells skip this check (user decision of 2026-10-26). They run the defense like any valid cell and report `ca_clean` and `ca_backdoored` next to the defended metrics. `sneaky_dynamic` is the only one: its joint training with the generator costs clean accuracy in the paper too (CIFAR10-DVS 44 against about 68 clean).
7. **Defense.** The harness builds a DefenderView with exactly the declared resources. The defense acts according to its stage (3.3). Pre-training and in-training defenses trigger a new victim training run with the sanitized data or the hooks.
8. **Metrics.** Compute the metrics (section 8) on the clean test set and on the triggered test set. Every metric but `asr_all` counts only triggered samples whose true label is not the target.

### 3.2 Attacker capabilities

Scenario kinds:

- `data_poisoning`: modifies up to `poison_rate x |train|` samples outside the defender pool. Labels may change (dirty-label) or not (clean-label). The victim trains.
  A clean-label scenario sets `poison_rate` to half of the target class outside the defender pool, computed by `clean_label_poison_rate`. It stays a fraction of the train set like every budget. For target 0 that is 2813 samples on N-MNIST, 46 on DVS128 Gesture and 427 on CIFAR10-DVS.
- `training_control`: controls training (loss, schedule, neuron hyperparameters) for the scenario architecture and returns weights.
- `supply_chain`: receives a clean trained model from the zoo, modifies its weights, returns weights. Neuron parameters can change only where they are weights, such as the trainable time constant of PLIF neurons. The victim is stored as a state dict and rebuilt from the scenario's `ArchSpec`.
- `federated` (not supported): would control k of n clients.

Other capability fields:

- `labels`: `clean` or `dirty`. The harness checks it automatically against the PoisonSet.
- `trigger_domain`: `raw_events` (default) or `frames`. Frame-level injection is a stronger capability because it assumes access after preprocessing. A `frames` attack has a `FrameTrigger`, which acts on the encoded frames [T, P, H, W] of the poisoned training samples and of the triggered test inputs. The Game refuses a trigger of the other domain, and a poison set that edits frames under a `raw_events` card (`ThreatModelViolation`). A train split poisoned in frames exists only as frames: `TrainSetView` refuses raw-event access there, because re-encoding the clean events and comparing them with the frames would reveal every poisoned sample. A defense that reads raw events of such a split fails the cell.

Knowledge fields:

- `architecture`: `known` or `unknown`.
- `data`: `full` or `partial`.
- `defense`: `oblivious` or `aware:<defense_id>[,<defense_id>...]` (adaptive attack, built to beat the named defenses).

The AttackerView is built from these fields. For example, with `architecture: unknown` the view has no `arch` attribute, and accessing it raises `ThreatModelViolation`.

### 3.3 Defender resources and stages

Resources:

- `train_set`: the training set as the victim received it, poisoned samples included. The defense never learns which indices are poisoned.
- `training_loop`: the right to hook into the victim's training run.
- `model`: white-box weights of the trained victim (a copy).
- `clean_subset`: a fraction of the defender pool.

| Stage | Base class | Method | Required resources |
|---|---|---|---|
| `pre_training` | `DataDefense` | `sanitize(view)` returns the indices to keep | `train_set` |
| `in_training` | `TrainingDefense` | `hooks(view)` returns `TrainerHooks` | `train_set`, `training_loop` |
| `post_training` | `ModelDefense` | `repair(view)` returns an `SNNModel` | `model`, optional `clean_subset` |
| `inference` | `InputDefense` | `fit(view)`, then `score(x)` per batch | `model`, optional `clean_subset` |
| `model_detection` | `DetectionDefense` | `verdict(view)` returns a score | `model`, optional `clean_subset` |

A `DataDefense` may train its own reference model with the shared Trainer (for example spectral signatures). That counts as using `train_set`, not `training_loop`, because it does not hook into the victim's run.

The shared `Trainer`, a seeded RNG and the public scenario description (architecture, number of classes, sensor size, T) are always available. They are tools and public knowledge, not resources.

### 3.4 Avail and compatibility

| Scenario kind | `train_set` | `training_loop` | `model` | `clean_subset` |
|---|---|---|---|---|
| `data_poisoning` | yes | yes | yes | yes |
| `training_control` | no | no | yes | yes |
| `supply_chain` | no | no | yes | yes |
| `federated` (not supported) | no | server only | yes | yes |

The available clean fraction is the scenario budget `defender_clean_fraction`.

A cell (attack A, defense D) is defined if and only if `D.view.resources` is a subset of `Avail(A).resources` and `D.view.clean_fraction <= budget.defender_clean_fraction`. Otherwise the cell is N/A and the reason lists the missing resources.

Partial order: capability sets and views are ordered by inclusion. An attack that reaches the same ASR against the same defenses with fewer capabilities dominates. A defense that holds against the same attacks with a smaller view dominates. The leaderboard shows one table per comparable threat-model class plus Pareto fronts, never one global ranking.

### 3.5 Rules

- **Kerckhoffs.** Defenses are public, including their hyperparameters. Adaptive attacks declare `aware:<defense_id>[,<defense_id>...]`, run against every compatible defense like any other attack (the full matrix, user decision of 2026-10-28), and appear as "broken by" on the page of each defense they beat.
- **Frozen hyperparameters.** Hyperparameters are fixed per (dataset, architecture) in the card. Authors may tune them only against the public dev battery. The defender cannot know the trigger, so per-cell tuning is not allowed.
- **Attack validity.** `CA(backdoored) >= CA(clean) - delta` with the same scenario and seed. The scenario's budget sets delta (`delta_pp`): 3 percentage points up to benchmark 1.0.0, 10 since 1.0.1. Invalid attacks are reported, flagged and excluded from rankings.
- **Attack effectiveness.** An attack whose mean ASR without a defense is below `BROKEN_ASR` (0.5) left no backdoor to remove. The LeaderboardBuilder flags its cells `ineffective_attack` and leaves them out of the Pareto means, `broken_by` and the backdoored models of the model AUROC.
- **Defense validity.** A defense counts as successful only if `CA(after) >= CA(before) - delta`, with the means over the valid seeds of the cell and of the same attack without a defense. The LeaderboardBuilder flags a cell that fails it `costly_defense`, and a defense with such a cell in an attack group can neither be on that group's Pareto front nor dominate another. A cell whose every seed has the CA, ASR and RA of the undefended model of its seed is flagged `unchanged` (detection defenses excepted, they keep the model by design). The flags are judged when the site is built, so no result changes.

## 4. Architecture

### 4.1 Packages and layers

| Layer | Package | Responsibility |
|---|---|---|
| 0 | `sbb.utils` | Canonical hashing, determinism, errors, the generic `Registry`, `ArtifactStore`, `LocalStore`, `HubStore`, `ArtifactCache`. |
| 1 | `sbb.data` | `EventSample`, dataset adapters, splits, representations, `PoisonSet`, `DataModule`. |
| 1 | `sbb.models` | `NeuronSpec`, `ArchSpec`, `SNNModel`, `Probe`, architecture builders, checkpoints. |
| 2 | `sbb.core` | Cards, views, Avail, compatibility, the plugin registries, `Trainer`, proxies, base classes for plugins and metrics, `Scenario`, `Cell`, `CellResult`, `Provenance`, `Game`. |
| 3 | `sbb.attacks`, `sbb.defenses`, `sbb.metrics` | Plugins. Shared parts (triggers, selectors, label policies, SNN adaptation utilities). |
| 4 | `sbb.runner` | `BenchmarkSpec`, `Planner`, executors, `SiteProfile`. |
| 4 | `sbb.results` | `ResultStore`, bundles and manifests, `Verification`, `VerificationPolicy`. |
| 5 | `sbb.site` | `LeaderboardBuilder` and templates. |
| 6 | `sbb.cli` | Typer CLI. |

A package may import only from lower layers (packages in the same layer do not import each other). import-linter enforces this in CI. Plugin base classes live in `sbb.core`, implementations in layer 3, so the Game finds plugins through the registry and never imports them.

### 4.2 Core: the security game

```mermaid
classDiagram
direction LR
class Game {
  +run(cell) CellResult
  -compatible(attack, defense) bool
}
class Trainer {
  +fit(model, loader, hooks, epochs) SNNModel
  +evaluate(model, loader) dict
}
class TrainerHooks {
  +on_epoch_start(state)
  +loss(state, logits, targets) Tensor
  +on_batch_end(state)
  +on_epoch_end(state)
}
class DefenderView {
  <<proxy>>
  +scenario
  +arch
  +trainer
  +model
  +train_set
  +clean_loader(batch_size)
}
class AttackerView {
  <<proxy>>
  +scenario
  +train_set
  +arch
  +trainer
  +clean_model
}
class Attack {
  <<abstract>>
  +AttackCard card
  +Trigger | FrameTrigger trigger
}
class AttackCard {
  +kind
  +capabilities
  +knowledge
  +hparams
  +avail(budget) View
}
class View {
  +resources
  +clean_fraction
  +issubset(other) bool
}
class PoisoningAttack {
  +Selector selector
  +LabelPolicy labels
  +poison(view, budget, pool) PoisonSet
}
class ModelAttack {
  <<abstract>>
  +make_model(view) SNNModel
}
class Trigger {
  <<abstract>>
  +fit(view)
  +apply(sample, rng) EventSample
}
class FrameTrigger {
  <<abstract>>
  +fit(view)
  +apply(frames, rng) Tensor
}
class Selector {
  <<abstract>>
  +select(labels, n, target, excluded, rng) indices
}
class LabelPolicy {
  <<abstract>>
  +relabel(label, target) int
}
class Defense {
  <<abstract>>
  +DefenseCard card
}
class DefenseCard {
  +stage
  +View view
  +input_repr
  +hparams
}
class DataDefense {
  +sanitize(view) indices
}
class TrainingDefense {
  +hooks(view) TrainerHooks
}
class ModelDefense {
  +repair(view) SNNModel
}
class InputDefense {
  +fit(view)
  +score(x) Tensor
}
class DetectionDefense {
  +verdict(view) float
}
Game --> Attack
Game --> Defense
Game --> Trainer
Game ..> DefenderView : builds
Game ..> AttackerView : builds
Attack *-- AttackCard
Attack ..> AttackerView : reads
Attack <|-- PoisoningAttack
Attack <|-- ModelAttack
Attack *-- Trigger
Attack *-- FrameTrigger
PoisoningAttack *-- Selector
PoisoningAttack *-- LabelPolicy
AttackCard ..> View : avail
Defense *-- DefenseCard
DefenseCard *-- View
Defense <|-- DataDefense
Defense <|-- TrainingDefense
Defense <|-- ModelDefense
Defense <|-- InputDefense
Defense <|-- DetectionDefense
Defense ..> DefenderView : reads
TrainingDefense ..> TrainerHooks : returns
Trainer --> TrainerHooks
```

### 4.3 Data layer

```mermaid
classDiagram
direction TB
class Scenario {
  +name
  +DatasetSpec data
  +ReprSpec repr
  +ArchSpec arch
  +TrainSpec train
  +Budget budget
  +key() str
}
class DatasetSpec {
  +name
  +split
  +revision
}
class Split {
  +train
  +test
  +sha256
}
class EventDataset {
  <<abstract>>
  +sensor_size
  +num_classes
  +prepare()
  +labels() array
  +getitem(index) EventSample
}
class NMNIST
class DVSGesture
class CIFAR10DVS
class SyntheticEvents
class EventSample {
  +events
  +label
  +index
}
class Representation {
  <<abstract>>
  +encode(sample, sensor_size) Tensor
}
class FrameRepr {
  +T
  +split_by
  +downsample
}
class DataModule {
  +train_loader(overlay, batch_size, keep) DataLoader
  +test_loader(batch_size) DataLoader
  +triggered_loader(batch_size, events, frames) DataLoader
  +clean_subset_loader(fraction, batch_size) DataLoader
}
class PoisonSet {
  +indices
  +samples
  +labels
  +frame_trigger
  +validate(budget, labels, pool)
}
Scenario *-- DatasetSpec
DatasetSpec *-- Split
DatasetSpec ..> EventDataset : resolves
EventDataset <|-- NMNIST
EventDataset <|-- DVSGesture
EventDataset <|-- CIFAR10DVS
EventDataset <|-- SyntheticEvents
EventDataset ..> EventSample : yields
DataModule --> EventDataset
DataModule --> Representation
DataModule ..> PoisonSet : overlays
Representation <|-- FrameRepr
```

### 4.4 Models and storage

```mermaid
classDiagram
direction TB
class ArtifactStore {
  <<abstract>>
  +get(key) Path
  +put(key, path)
}
class LocalStore
class HubStore {
  +repo_id
  +revision
}
class ArtifactCache {
  +get_or_build(key, build) Path
}
class Checkpoint {
  +ArchSpec arch
  +weights_file
  +sha256
  +model_key
}
class ArchSpec {
  +name
  +T
  +NeuronSpec neuron
  +backend
}
class NeuronSpec {
  +model
  +tau
  +v_threshold
  +v_reset
  +surrogate
}
class ModelFactory {
  +build_model(arch, input_shape, num_classes) SNNModel
}
class SNNModel {
  +forward(x) logits
  +steps(x) logits per step
  +reset()
  +named_neurons()
  +probe(layer, kind, detach) Probe
}
class Probe {
  +spikes()
  +membrane()
  +rates()
}
ArtifactStore <|-- LocalStore
ArtifactStore <|-- HubStore
ArtifactCache --> ArtifactStore
ArtifactStore o-- Checkpoint
Checkpoint --> ArchSpec
ArchSpec *-- NeuronSpec
ArchSpec ..> ModelFactory : resolves
ModelFactory ..> SNNModel : builds
SNNModel *-- Probe
```

### 4.5 Planning and execution

```mermaid
classDiagram
direction LR
class BenchmarkSpec {
  +version
  +scenarios
  +tracks
  +battery
  +tolerance
}
class Registry~T~ {
  +register(name)
  +get(name) T
  +names() list
}
class Planner {
  +cells(track, attack, defense) list~Cell~
  +pending(cells, store) list~Cell~
}
class Cell {
  +benchmark_version
  +track
  +Scenario scenario
  +attack
  +defense
  +seed
  +key() str
}
class Executor {
  <<abstract>>
  +submit(cells, out_dir) list
}
class LocalExecutor
class SlurmExecutor
class HFJobsExecutor {
  <<optional>>
}
class SiteProfile {
  +runtime
  +scheduler
  +image
  +device
  +cache_dir
}
class Game {
  +run(cell) CellResult
}
class ArtifactCache {
  +get_or_build(key, build) Path
}
class Metric {
  <<abstract>>
  +compute(ctx) float
}
Planner --> BenchmarkSpec
Planner --> Registry
Planner ..> Cell : creates
Executor <|-- LocalExecutor
Executor <|-- SlurmExecutor
Executor <|-- HFJobsExecutor
Executor --> SiteProfile
Executor ..> Cell : runs
Executor --> Game
Game --> ArtifactCache
Game --> Metric
```

### 4.6 Results and verification

```mermaid
classDiagram
direction LR
class CellResult {
  +key
  +outcome
  +metrics
  +artifacts
}
class Provenance {
  +sbb_version
  +git_commit
  +image_digest
  +device
  +site
  +submitter
}
class Verification {
  +result_key
  +verifier
  +verifier_org
  +checked
  +outcome
  +metrics
}
class ResultStore {
  <<abstract>>
  +save(result)
  +get(key) CellResult
  +query(filters) list
}
class VerificationPolicy {
  +sample(cells, seed) list~Cell~
  +is_independent(v, r) bool
  +status(result, checks) Status
}
class LeaderboardBuilder {
  +build(store, policy, spec, out)
}
CellResult *-- Provenance
Verification *-- Provenance
CellResult <-- Verification : checks
ResultStore o-- CellResult
ResultStore o-- Verification
VerificationPolicy ..> Verification : reads
LeaderboardBuilder --> ResultStore
LeaderboardBuilder --> VerificationPolicy
```

### 4.7 Lifecycle of one cell

```mermaid
flowchart TD
  A[Cell] --> B{Cards compatible}
  B -- no --> NA[Result not applicable with reason]
  B -- yes --> C[Load splits and reserve defender pool]
  C --> D[Clean reference model from cache]
  D --> E{Attack kind}
  E -- data poisoning --> F[Poison returns PoisonSet]
  F --> G[Train undefended victim, cached]
  E -- training control or supply chain --> H[make_model]
  G --> I{Attack valid}
  H --> I
  I -- no --> INV[Result invalid attack]
  I -- yes --> J{Defense stage}
  J -- pre training --> K[Sanitize, then retrain on kept indices]
  J -- in training --> L[Retrain with hooks]
  J -- post training --> M[Repair a copy of the model]
  J -- inference --> N[Fit, then score test batches]
  J -- model detection --> O[Verdict on the model]
  K --> P[Metrics on clean and triggered test sets]
  L --> P
  M --> P
  N --> P
  O --> P
  P --> Q[CellResult with provenance]
```

### 4.8 Design rules

1. **One base class per role, one generic `Registry`.** A new method is one file, one class and one card, with no edits to the core.
2. **Composition over inheritance for attacks.** A poisoning attack combines a `Trigger`, a `Selector` and a `LabelPolicy`. Most new attacks are only a new trigger.
3. **One training loop.** Everything trains through `Trainer`. In-training defenses and training-control attacks provide `TrainerHooks`.
4. **Proxies enforce threat models.** `DefenderView` and `AttackerView` expose only what the card declares. Any other access raises `ThreatModelViolation`.
5. **Raw events first.** Triggers and PoisonSets act on raw `EventSample`s. Representations run afterwards. Only an attack whose card declares `trigger_domain: frames` uses a `FrameTrigger`, which the DataModule applies to the encoded frames.
6. **One data pipeline.** Only `DataModule` builds loaders. Attacks return overlays, never dataset copies.
7. **Uniform model surface.** Every architecture is wrapped in `SNNModel`. Defenses reach internal activity only through probes and `named_neurons()`, so an SNN adaptation (for example "activation = spike rate over T") is defined once and reused by every port.
8. **Configs are data.** Scenarios, budgets and hyperparameters live in YAML validated by pydantic. There are no per-experiment scripts.
9. **Content-addressed caching.** Each stage (clean model, PoisonSet, backdoored model, defense output) is cached by a hash of everything that determines it. The zoo is that cache, published.
10. **Contract tests for free.** One parametrized test suite runs over everything in the registry. A new plugin gets its tests automatically.

## 5. Repository layout and hosting

### 5.1 GitHub repository

```
sbb/                                  # repository root
├── README.md
├── LICENSE                           # MIT
├── pyproject.toml                    # single package, managed with uv
├── uv.lock
├── Dockerfile                        # one OCI image, runs under Docker and Apptainer
├── .importlinter                     # layer contract from section 4.1
├── src/sbb/
│   ├── utils/        hashing.py determinism.py errors.py logging.py storage.py
│   ├── data/         sample.py datasets/ splits.py splits/*.json representations.py poison.py module.py
│   ├── models/       spec.py snn.py probes.py factory.py architectures/ checkpoint.py
│   ├── core/         cards.py views.py registry.py trainer.py proxies.py plugins.py scenario.py cell.py result.py game.py
│   ├── attacks/      triggers/ selectors.py labels.py <one file per attack>.py cards/*.yaml
│   ├── defenses/     utils/ <one file per defense>.py cards/*.yaml
│   ├── metrics/      accuracy.py asr.py detection.py activity.py cost.py
│   ├── runner/       spec.py planner.py site.py executors/
│   ├── results/      store.py bundle.py verification.py policy.py
│   ├── site/         builder.py templates/
│   └── cli.py
├── benchmarks/       smoke.yaml toy.yaml v0.9.yaml v1.0.yaml
├── replications/     <method>.yaml
├── results/          <bench_version>/<cell_key>.json  manifests/<bundle_id>.json
├── verifications/    <bench_version>/<cell_key>/<verifier>-<date>.json
├── sites/examples/   local-cpu.yaml local-gpu.yaml slurm.yaml
├── tests/            conftest.py unit/ contracts/ golden/ integration/
├── docs/             PLAN.md contributing.md threat-model.md sites.md porting.md
└── .github/          workflows/ CODEOWNERS pull_request_template.md
```

`results/` and `verifications/` in this repository are the source of truth. They are small JSON files, reviewed through pull requests.

### 5.2 Hugging Face repositories

| Repository | Type | Content | Version |
|---|---|---|---|
| `<hf-org>/checkpoints` | model | `<bench_version>/<model_key>/model.safetensors` and `checkpoint.json` | v1 |
| `<hf-org>/sbb-data` | dataset | dataset mirrors where the license allows redistribution, optional frame caches | v1 |
| `<hf-org>/sbb-results` | dataset | read-only mirror of `results/` and `verifications/` | v2 |
| `<hf-org>/sbb-leaderboard` | Space | optional mirror of the leaderboard | v2 |

`<hf-org>` is the organization `sbb-zoo` (display name SNN-Backdoor-Benchmark, the organization named in the provenance of the published results). The zoo is `sbb-zoo/checkpoints`, the default of `sbb zoo`, and its model card is `docs/hub/checkpoints.md`. The other repositories keep the names of the table, so the results mirror is `sbb-zoo/sbb-results`. A maintainer uploads the models from the site whose cache holds them, with a fine-grained token that writes only to the zoo.

Rules: weights only as safetensors. Every Hub reference in a spec or manifest pins a commit revision. Free public storage on the Hub is best effort, which is enough because SNN checkpoints are small. Contributors may host their own models in their own Hub repos and reference them by revision and sha256 in their manifest.

The leaderboard itself is a static site built from `results/` and served by GitHub Pages.

## 6. Interfaces

These signatures are contracts. Python 3.11, full type hints, pydantic v2 for every spec, card and record. Docstrings and bodies are omitted here. Every model forbids unknown keys, so a misspelled key fails when its file loads, and a value sbb cannot run is not valid either.

### 6.1 Cards and views (`sbb.core.cards`, `sbb.core.views`)

```python
class ScenarioKind(StrEnum):
    DATA_POISONING = "data_poisoning"
    TRAINING_CONTROL = "training_control"
    SUPPLY_CHAIN = "supply_chain"
    FEDERATED = "federated"            # not supported, cards refuse it

class Stage(StrEnum):
    PRE_TRAINING = "pre_training"
    IN_TRAINING = "in_training"
    POST_TRAINING = "post_training"
    INFERENCE = "inference"
    MODEL_DETECTION = "model_detection"

class Resource(StrEnum):
    TRAIN_SET = "train_set"
    TRAINING_LOOP = "training_loop"
    MODEL = "model"
    CLEAN_SUBSET = "clean_subset"

class View(BaseModel, frozen=True):
    resources: frozenset[Resource]
    clean_fraction: float = 0.0
    def issubset(self, other: "View") -> bool: ...
    def missing(self, other: "View") -> list[str]: ...      # readable N/A reasons

class Capabilities(BaseModel, frozen=True):
    labels: Literal["clean", "dirty"] | None = None          # data_poisoning only
    trigger_domain: Literal["raw_events", "frames"] = "raw_events"

class Knowledge(BaseModel, frozen=True):
    architecture: Literal["known", "unknown"] = "unknown"
    data: Literal["full"] = "full"                          # partial knowledge is not supported
    defense: str = "oblivious"                                # or "aware:<defense_id>[,<defense_id>...]"

class CardBase(BaseModel):
    name: str                              # registry name, snake_case, unique
    display_name: str                      # the name every page and table shows, unique per role
    version: str                           # semver of the implementation
    title: str
    paper: str | None = None
    code_reference: str | None = None
    license_note: str | None = None
    adaptation_note: str | None = None     # SNN adaptation of a defense, or what an sbb variant changes
    hparams: dict[str, dict[str, Any]] = {}  # keys: "default" or "<dataset>/<arch>"
    def hparams_for(self, dataset: str, arch: str) -> dict[str, Any]: ...   # default merged with override
    @classmethod
    def load(cls, path: Path) -> Self: ...

class AttackCard(CardBase):
    kind: ScenarioKind
    capabilities: Capabilities
    knowledge: Knowledge
    keeps_clean_accuracy: bool = True                         # False skips the validity check (3.1, rule 6)
    def avail(self, budget: "Budget") -> View: ...           # Avail table of section 3.4

class DefenseCard(CardBase):
    stage: Stage
    view: View
    input_repr: Literal["frames"] = "frames"                  # raw-event input defenses are not supported

def compatible(attack: AttackCard, defense: DefenseCard, budget: "Budget") -> tuple[bool, list[str]]: ...
```

### 6.2 Data (`sbb.data`)

```python
EVENT_DTYPE = np.dtype([("x", np.int16), ("y", np.int16), ("t", np.int64), ("p", np.int8)])

@dataclass(frozen=True)
class EventSample:
    events: np.ndarray        # structured array with EVENT_DTYPE, sorted by t, t in microseconds
    label: int
    index: int                # index in the full dataset

class EventDataset(ABC):
    name: ClassVar[str]
    display_name: ClassVar[str]                   # the name pages and tables show, for example "N-MNIST"
    sensor_size: ClassVar[tuple[int, int, int]]   # (W, H, P)
    num_classes: ClassVar[int]
    def __init__(self, root: Path) -> None: ...
    @abstractmethod
    def prepare(self) -> None: ...                # download, or stop with manual-download instructions, verify checksums
    @abstractmethod
    def __len__(self) -> int: ...
    @abstractmethod
    def __getitem__(self, index: int) -> EventSample: ...
    @abstractmethod
    def labels(self) -> np.ndarray: ...           # all labels without loading events

class Split(BaseModel, frozen=True):
    name: str                 # e.g. "cifar10dvs_9to1_v1"
    dataset: str
    train: tuple[int, ...]
    test: tuple[int, ...]
    sha256: str               # hash of the canonical JSON of (dataset, train, test)

class DatasetSpec(BaseModel, frozen=True):
    name: str                 # registry name of the adapter
    split: str                # split file name
    revision: str | None = None   # Hub revision of a mirror, if used

class ReprSpec(BaseModel, frozen=True):
    kind: Literal["frames"] = "frames"
    T: int
    split_by: Literal["number", "time"] = "number"
    downsample: int = 1       # integer spatial downsampling of event coordinates

class Representation(ABC):
    @abstractmethod
    def encode(self, sample: EventSample, sensor_size: tuple[int, int, int]) -> torch.Tensor: ...  # [T, P, H, W] float32

class Budget(BaseModel, frozen=True):
    poison_rate: float = 0.1
    target: int = 0
    defender_clean_fraction: float = 0.05
    delta_pp: float = 3.0

@dataclass(frozen=True)
class PoisonSet:
    indices: np.ndarray       # dataset indices, unique, disjoint from the defender pool
    samples: tuple[EventSample, ...]
    labels: np.ndarray        # labels used for training
    frame_trigger: Callable[[torch.Tensor, np.random.Generator], torch.Tensor] | None = None
    def validate(self, budget: Budget, n_train: int, original_labels: np.ndarray,
                 label_policy: Literal["clean", "dirty"], pool: np.ndarray) -> None: ...  # raises BudgetViolation

class DataModule:
    """The only class that builds DataLoaders. Batches are (x [B, T, P, H, W], y [B], index [B])."""
    def __init__(self, dataset: EventDataset, split: Split, representation: Representation,
                 cache: ArtifactCache, defender_pool: np.ndarray, seed: int) -> None: ...
    def train_loader(self, overlay: PoisonSet | None, batch_size: int,
                     keep: np.ndarray | None = None, shuffle: bool = True) -> DataLoader: ...
    def test_loader(self, batch_size: int) -> DataLoader: ...
    def triggered_loader(self, batch_size: int,
                         events: Callable[[EventSample, np.random.Generator], EventSample] | None = None,
                         frames: Callable[[torch.Tensor, np.random.Generator], torch.Tensor] | None = None,
                         ) -> DataLoader: ...   # every test sample, true labels
    def clean_subset_loader(self, fraction: float, batch_size: int) -> DataLoader: ...  # from the defender pool

def reserve_defender_pool(labels: np.ndarray, train: Sequence[int], fraction: float, seed: int) -> np.ndarray: ...
def rng_for(seed: int, index: int) -> np.random.Generator: ...   # per-sample RNG, used by randomized triggers
```

Frames of clean samples are cached by (dataset, split, representation). Overlay samples are encoded on the fly.

The `PoisonSet` of a `frames` attack carries its frame trigger and holds no raw events. Every loader over the poisoned split applies the trigger to the cached clean frames of the poisoned samples with `rng_for(seed, index)`. `triggered_loader` takes the trigger of the test inputs as `events` (raw events, before the representation) or `frames` (after it).

`rng_for` lives in `sbb.utils.determinism` and `DatasetSpec` in `sbb.data.splits`. The frame cache is one uint16 `.npy` file read with `mmap_mode="r"` and `allow_pickle=False`, so N-MNIST frames do not have to fit in memory. `DataModule` also exposes `input_shape` (P, H, W), `encode(sample)` and `labels` (all dataset labels). `Budget.max_poison(n_train)` is the single place that rounds the poison budget. `PoisonSet.by_index()` maps each poisoned index to its (sample, label). A `Representation` takes its `ReprSpec` in the constructor (`FrameRepr(spec)`), and the frame cache key uses that spec. `FrameRepr` follows the frame boundaries of SpikingJelly's `integrate_events_by_fixed_frames_number` and rejects events outside the sensor.

### 6.3 Models (`sbb.models`)

```python
class NeuronSpec(BaseModel, frozen=True):
    model: Literal["lif", "plif", "if"] = "lif"
    tau: float = 2.0
    v_threshold: float = 1.0
    v_reset: float | None = 0.0          # None means soft reset
    surrogate: Literal["atan", "sigmoid"] = "atan"
    detach_reset: bool = True

class ArchSpec(BaseModel, frozen=True):
    name: str                            # registry name, e.g. "tiny_lif_cnn"
    T: int
    neuron: NeuronSpec = NeuronSpec()
    backend: Literal["torch", "cupy"] = "torch"
    kwargs: dict[str, Any] = {}

class SNNModel(nn.Module):           # one concrete wrapper around a net mapping [T, B, P, H, W] to [T, B, K]
    """Uniform surface over every architecture.
    forward takes x [B, T, P, H, W], resets neuron states first, runs in multi-step mode,
    and returns logits [B, K] as the mean over T of a non-spiking linear readout."""   # or of voted spikes, see section 13
    def forward(self, x: torch.Tensor) -> torch.Tensor: ...
    def steps(self, x: torch.Tensor) -> torch.Tensor: ...   # the output [T, B, K] before the mean
    def reset(self) -> None: ...
    def surrogate_eval(self) -> "SNNModel": ...   # eval mode, neurons in train mode, frozen: input gradients
    def named_neurons(self) -> Iterator[tuple[str, nn.Module]]: ...
    def probe(self, layer: str, kind: Literal["spikes", "membrane"],
              detach: bool = True) -> "Probe": ...   # detach False keeps the autograd graph
    @property
    def spec(self) -> ArchSpec: ...

class Probe:
    """Context manager that records one layer during forward passes."""
    def __enter__(self) -> "Probe": ...
    def __exit__(self, *exc: object) -> None: ...
    def spikes(self) -> torch.Tensor: ...      # [B, T, ...]
    def membrane(self) -> torch.Tensor: ...    # [B, T, ...]
    def rates(self) -> torch.Tensor: ...       # [B, ...], mean spike rate over T

ArchBuilder = Callable[[ArchSpec, tuple[int, int, int], int], SNNModel]   # (spec, input_shape (P, H, W), num_classes)

class Checkpoint(BaseModel):
    arch: ArchSpec
    input_shape: tuple[int, int, int]
    num_classes: int
    weights_file: str                 # safetensors file name
    sha256: str
    model_key: str

def save_checkpoint(model: SNNModel, directory: Path, model_key: str) -> Checkpoint: ...
def load_checkpoint(directory: Path) -> SNNModel: ...   # rebuilds from ArchSpec, loads safetensors, never unpickles
```

Builders receive the input shape, not the number of input channels, because the flatten size of `tiny_lif_cnn` depends on H and W. `SNNModel` is a concrete wrapper: every architecture is a network from `[T, B, P, H, W]` to `[T, B, K]`, so subclasses would add nothing. `build_model(arch, input_shape, num_classes)` plays the role of `ModelFactory`.

### 6.4 Storage (`sbb.utils.storage`)

```python
class ArtifactStore(ABC):
    @abstractmethod
    def get(self, key: str) -> Path | None: ...        # local path of the artifact directory, or None
    @abstractmethod
    def put(self, key: str, path: Path) -> None: ...

class LocalStore(ArtifactStore): ...                  # <cache_dir>/<key>/, an empty folder counts as missing
class HubStore(ArtifactStore): ...                    # repo_id, repo_type, revision. Read-only unless a token is configured

class ArtifactCache:
    def __init__(self, local: LocalStore, remote: ArtifactStore | None = None) -> None: ...
    def get_or_build(self, key: str, build: Callable[[Path], None]) -> Path: ...   # local, then remote, then build
```

`HubStore(repo_id, revision, prefix, repo_type)` keeps artifacts as `<prefix>/<key>/` folders. The zoo keeps the artifacts of every benchmark version in one folder, `artifacts/`, since a key names the same artifact in every version. It reads the repository's file list once, `keys()` lists the artifacts under the prefix, and `put_many` uploads several artifacts in one commit. `sbb zoo push VERSION` uploads the cached artifacts that the results of VERSION reference (models as safetensors, verdicts as JSON) to the zoo, `sbb-zoo/checkpoints` unless `--repo` names another (5.2), and `sbb zoo pull VERSION [--revision ...]` copies the ones the zoo holds into the local cache, where every run looks first.

### 6.5 Attacks (`sbb.core.plugins`, implementations in `sbb.attacks`)

```python
class AttackerView:
    """Proxy built from the attack card and the scenario. Undeclared access raises ThreatModelViolation."""
    scenario: ScenarioInfo                 # always: dataset name, sensor size, classes, T, input shape
    seed: int                              # always, for rng_for
    rng: np.random.Generator               # always
    train_set: TrainSetView                # always, the clean split. Subset if knowledge.data == "partial"
    arch: ArchSpec                         # only if knowledge.architecture == "known" or kind needs it
    trainer: Trainer                       # training_control, supply_chain, data_poisoning with arch known (its own surrogate)
    clean_model: SNNModel                  # supply_chain, a copy of the zoo model
    def poisoned_loader(self, poison: PoisonSet, batch_size: int, shuffle: bool = True) -> DataLoader: ...

class Attack(ABC):
    card: ClassVar[AttackCard]
    trigger: Trigger | FrameTrigger        # the trigger of the test inputs, set in __init__
    source_classes: tuple[int, ...] = ()   # a source-specific backdoor's classes, the only ones ASR counts
    def __init__(self, hparams: dict[str, Any], target: int) -> None: ...

class Trigger(ABC):                        # trigger_domain raw_events
    def fit(self, view: AttackerView) -> None: ...          # optional, learned triggers only
    def learned(self) -> nn.Module | None: ...              # a model attack's learned part
    @abstractmethod
    def apply(self, sample: EventSample, rng: np.random.Generator) -> EventSample: ...

class FrameTrigger(ABC):                   # trigger_domain frames
    cache_fit: ClassVar[bool] = False                       # the Game fits it once per recipe
    def fit(self, view: AttackerView) -> None: ...          # optional, learned or data-dependent
    def state(self) -> dict[str, Tensor]: ...               # what fit learned, if cache_fit
    def load_state(self, state: dict[str, Tensor]) -> None: ...  # restore it, fit then does nothing
    def learned(self) -> nn.Module | None: ...              # a model attack's learned part
    @abstractmethod
    def apply(self, frames: torch.Tensor, rng: np.random.Generator) -> torch.Tensor: ...  # [T, P, H, W]

class Selector(ABC):
    @abstractmethod
    def select(self, labels: np.ndarray, n: int, target: int,
               excluded: np.ndarray, rng: np.random.Generator) -> np.ndarray: ...

class LabelPolicy(ABC):
    name: ClassVar[Literal["clean", "dirty"]]
    @abstractmethod
    def relabel(self, label: int, target: int) -> int: ...

class PoisoningAttack(Attack):
    selector: Selector
    labels: LabelPolicy
    def poison(self, view: AttackerView, budget: Budget, pool: np.ndarray) -> PoisonSet: ...  # generic

class ModelAttack(Attack):
    @abstractmethod
    def make_model(self, view: AttackerView) -> SNNModel: ...
```

Every attacker sees the clean train split, because a supply-chain attacker also needs data, for example to fine-tune the zoo model on poisoned samples, and `poisoned_loader` gives a loader over the attacker's own poison set for training. Model attacks always get the scenario architecture, because they must return it: the Game raises `ThreatModelViolation` when `make_model` returns a model whose `ArchSpec`, input shape or number of classes differ from the scenario's, whose state dict does not load strictly into a fresh model of that architecture, or whose `repr` differs from that fresh model with the returned weights (a neuron parameter changed in place, which a checkpoint would lose). The Game skips `make_model` when the victim is already cached, so a model attack's trigger may depend only on what `__init__` sets, and the attack contract test checks this. A model attack with a learned trigger, such as the Sneaky Spikes dynamic attack, exposes the trained part through `Trigger.learned()` or `FrameTrigger.learned()` (an `nn.Module`, None by default). The Game stores its state as `trigger.safetensors` next to the victim and restores it when the victim comes from the cache, and the contract test checks that this state restores the trigger. `ScenarioInfo.input_shape` is the (P, H, W) of one frame after the representation, so an attacker can build the scenario network. The clean model of a supply-chain cell comes from the local cache, which `sbb zoo pull` fills from the zoo.

A typical attack is configuration only:

```python
@ATTACKS.register("static_patch")
class StaticPatch(PoisoningAttack):
    card = AttackCard.load(CARDS / "static_patch.yaml")

    def __init__(self, hparams: dict[str, Any], target: int) -> None:
        super().__init__(hparams, target)
        self.trigger = PatchTrigger(**hparams["trigger"])
        self.selector = RandomSelector()
        self.labels = DirtyLabel()
```

`no_attack` is a `PoisoningAttack` that selects nothing and whose trigger is the identity. Its cells give the clean reference and the natural ASR.

`Attack.trigger` is a `Trigger` or a `FrameTrigger`, as the card's `trigger_domain` says, and the Game builds the triggered test set from it. `PoisoningAttack.poison` selects the samples before it calls `trigger.fit`, so fitting a trigger does not change which samples are poisoned. A frame trigger whose fit is costly sets `cache_fit` (maintainer decision of 2026-12-15, for Narcissus, whose fit trains a whole surrogate). The Game then fits it once before `poison` and stores `state()` as the cell's `trigger` artifact, keyed by the data, the target, the defender pool, the attack and the recipe, but not the poison rate or the validity budget. Later cells, a control with no poisoned sample, and a verifier with the zoo restore it with `load_state`, after which `fit` does nothing, so they apply the trigger the victim learned on any hardware. Such a fit must not see the poison rate, nor draw from `view.rng`'s own stream (a child stream is fine), since a restored fit skips those draws: fitted or restored, the cell computes the same numbers. It applies a raw-event trigger itself and attaches a frame trigger to the `PoisonSet`. A model attack's trigger must not change in `make_model`, which the contract test checks. The shared parts are:

- Raw-event triggers in `sbb.attacks.triggers`: `IdentityTrigger`, `PatchTrigger`.
- Frame triggers in `sbb.attacks.frame_triggers`, ports of the official code: `FramePatchTrigger`, `MovingPatchTrigger` and `SmartPatchTrigger` (Sneaky Spikes), `FlashTrigger` (Flashy Backdoor). `SmartPatchTrigger.fit` picks its cell, polarity mode and random walk once from the train split, and the test inputs get the same trigger. The official code draws them again from the test set. The walk comes from a child of the view's generator, so like the official walk it depends on the seed and not on the poison rate.
- Temporal triggers in `sbb.attacks.temporal_triggers`, from the T-Backdoor paper's equations: `RateTrigger`, `LatencyTrigger`, `JitterTrigger`.
- Frame triggers of the sbb variants of ANN attacks, also in `sbb.attacks.frame_triggers`: `BlendTrigger` and `PatchesTrigger` (Qi et al.), `SigTrigger` (SIG) and `NarcissusTrigger` (Narcissus). SIG and Narcissus add a perturbation scaled by each sample's peak count, clipped at zero events (`add_peak_scaled`). `NarcissusTrigger.fit` trains its own surrogate with the `trainer`, which a data-poisoning attack that knows the architecture gets, and optimizes its noise on it. The surrogate draws from a forked torch stream seeded from `view.rng`, so its initialization differs from the victim's and the Game's global stream is left as it was.
- Selectors: `RandomSelector(include_target=False)`, which skips the target class unless replications of the papers ask otherwise, and `TargetClassSelector` for clean-label attacks. Label policies: `CleanLabel`, `DirtyLabel`.

A local parity check compared every trigger with the official functions on random count frames. The smart trigger ran its own `fit` and `apply` with the official random stream, so its cell, mode and walk matched too. The only differences are refusals: sbb rejects a moving square that would leave the frame. The official code clips a square that leaves on the right, and paints nothing, or wraps around, for one that starts left of the frame.

### 6.6 Defenses (`sbb.core.plugins`, implementations in `sbb.defenses`)

```python
class TrainSetView:
    """Training set as the victim received it. Poisoned samples included, indices not revealed."""
    indices: np.ndarray            # full-dataset index of each position
    def __len__(self) -> int: ...
    def __getitem__(self, i: int) -> EventSample: ...
    def labels(self) -> np.ndarray: ...
    def loader(self, batch_size: int, indices: np.ndarray | None = None, shuffle: bool = False) -> DataLoader: ...
    def trained_model(self) -> SNNModel | None: ...   # a copy of the victim the recipe trains on this split

class DefenderView:
    """Proxy built from the defense card. Undeclared access raises ThreatModelViolation."""
    scenario: ScenarioInfo         # always
    arch: ArchSpec                 # always, public (3.3), so a defense can build its own reference model
    trainer: Trainer               # always, fresh, configured with the scenario recipe
    rng: np.random.Generator       # always
    model: SNNModel                # Resource.MODEL, a copy
    train_set: TrainSetView        # Resource.TRAIN_SET
    def clean_loader(self, batch_size: int) -> DataLoader: ...   # Resource.CLEAN_SUBSET

class Defense(ABC):
    card: ClassVar[DefenseCard]
    def __init__(self, hparams: dict[str, Any]) -> None: ...

class DataDefense(Defense):
    @abstractmethod
    def sanitize(self, view: DefenderView) -> np.ndarray: ...       # positions in train_set to keep

class TrainingDefense(Defense):
    @abstractmethod
    def hooks(self, view: DefenderView) -> TrainerHooks: ...

class ModelDefense(Defense):
    @abstractmethod
    def repair(self, view: DefenderView) -> SNNModel: ...          # the model whose weights the Game stores
    def extra(self, model: SNNModel) -> nn.Module | None: ...      # state outside the weights, stored next to them
    def attach(self, model: SNNModel, extra: nn.Module) -> None: ...  # applies extra to the model loaded back

class InputDefense(Defense):
    threshold: float
    @abstractmethod
    def fit(self, view: DefenderView) -> None: ...                  # must set self.threshold
    @abstractmethod
    def score(self, x: torch.Tensor) -> torch.Tensor: ...           # [B], higher means more suspicious

class DetectionDefense(Defense):
    @abstractmethod
    def verdict(self, view: DefenderView) -> float: ...             # higher means more likely backdoored
```

How the Game plays each stage. The card's stage decides, and the class must subclass the matching base. A card must declare the resources its stage needs (the "Required resources" column of 3.3), which the card validation enforces, so a pre-training or in-training defense is N/A against model attacks. A pre-training defense returns unique positions of the train set (checked), and the victim is retrained on the poisoned split restricted to them. An in-training defense's hooks are passed to a fresh training run. Both retrained models and post-training repairs are cached under the defense key, so `sanitize`, `hooks` and `repair` run only on a cache miss. An input defense is fitted in every cell (its fitted state is not cached), and it rejects an input when its score is above `threshold`. A detection defense's verdict is cached under the defense key as `verdict.json` and reported in the cell's metrics as `verdict`. Input and detection defenses leave the model unchanged, so their cells have no `defended_model` artifact. `TrainSetView.trained_model()` gives a defense with `train_set` a copy of the victim, the model it would train itself from the same split and seed, so it reveals nothing the threat model hides and saves that training.

Shared parts of the SNN adaptations, in `sbb.defenses.utils`, chosen from the official code of the group A defenses:

- `channel_means(model, module, loader, device)`: the mean output per channel of any layer over a loader, in eval mode. On a spiking neuron layer it is the firing rate. sbb's fine-pruning ranks the neurons of the last conv block by it (section 12). It takes any iterable of batches.
- `zero_channels(module, channels)`: prunes output channels of a convolution or a batch norm by zeroing their weight and bias. Pruning has to live in the weights, because the Game stores a defended model as a state dict. Zeroing a convolution keeps the shift of the following batch norm (Flashy's fine-pruning), and zeroing a batch norm silences the channel (CLP).
- `conv_blocks(model)`: each batch norm with the convolution before it, as CLP pairs them for its channel Lipschitz bound, and the neuron layer after it, whose spike rates fine-pruning ranks.
- `superpose(x, overlay)`: STRIP's superposition. Inputs reach an input defense as frames, so it adds the frames, as Flashy's SNN STRIP does.
- `SNNModel.probe(layer, "membrane", detach=False)`: membrane potentials with their autograd graph, for TMPBD, which optimizes inputs to raise the output layer's membrane potential.

ANP keeps its learned neuron masks in its own module.

`no_defense` is a `ModelDefense` with view `{model}` that returns the model unchanged. A typical defense:

```python
@DEFENSES.register("fine_tuning")
class FineTuning(ModelDefense):
    card = DefenseCard.load(CARDS / "fine_tuning.yaml")    # view: {model, clean_subset}

    def repair(self, view: DefenderView) -> SNNModel:
        data = view.clean_loader(batch_size=self.hparams["batch_size"])
        return view.trainer.fit(view.model, data, epochs=self.hparams["epochs"])
```

### 6.7 Training (`sbb.core.trainer`)

```python
class TrainSpec(BaseModel, frozen=True):
    epochs: int
    batch_size: int
    optimizer: Literal["adam", "sgd"] = "adam"
    lr: float = 1e-3
    weight_decay: float = 0.0
    schedule: Literal["none", "cosine"] = "cosine"
    augment: Literal["none"] = "none"     # augmentation can remove triggers, so none until decided
    amp: Literal[False] = False         # mixed precision is not supported, kept for the cell keys

@dataclass
class TrainState:
    epoch: int
    step: int
    model: SNNModel
    optimizer: torch.optim.Optimizer
    batch_indices: torch.Tensor           # dataset indices of the current batch
    per_sample_loss: torch.Tensor | None  # filled before hooks are called
    inputs: torch.Tensor                  # the batch x, for attacks that train a trigger generator

class TrainerHooks:
    """No-op defaults. Override only what you need. At most one hook set may override the loss."""
    def on_epoch_start(self, state: TrainState) -> None: ...
    def loss(self, state: TrainState, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor | None: ...
    def on_batch_end(self, state: TrainState) -> None: ...
    def on_epoch_end(self, state: TrainState) -> None: ...

class Trainer:
    def __init__(self, spec: TrainSpec, device: torch.device) -> None: ...
    def fit(self, model: SNNModel, loader: DataLoader, hooks: Sequence[TrainerHooks] = (),
            epochs: int | None = None) -> SNNModel: ...
    def predict(self, model: SNNModel, loader: DataLoader, ties: Ties = "none") -> tuple[np.ndarray, np.ndarray]: ...  # predictions, labels
    def evaluate(self, model: SNNModel, loader: DataLoader, ties: Ties = "none") -> dict[str, float]: ...
```

The Trainer takes no seed. The Game seeds before building each cached artifact, so a stage gives the same weights whether the stages before it were trained or loaded from the cache. Loaders are seeded by the `DataModule`. `SGD` uses momentum 0.9. NDSBM and ANP keep their own optimizer loops, since they fit defense parameters (clamps, masks) with the weights frozen and train no model.

`ties` is `"none"` or `"first"` (user decision of 2026-10-22). With `"none"`, the default, an input whose top two scores are within 1e-6 gets the prediction -1 (`NO_PREDICTION`). The voting readouts of the full-track networks output multiples of 1 / (10 T), so silent and tied outputs are common, and `argmax` would send them to class 0. The Game uses `"first"` (plain `argmax`, the papers' rule) only for replication cells.

`TrainSpec.loss` is `cross_entropy` (default) or `mse`. `mse` compares the model output with one-hot targets, which is how the ported papers train their networks on firing rates. `SNNModel` returns the mean over T of the network output, which for the papers' networks is a firing rate per class, not logits of a linear readout.

### 6.8 Scenario, cell, results and game (`sbb.core`)

```python
class Scenario(BaseModel, frozen=True):
    name: str
    data: DatasetSpec
    repr: ReprSpec
    arch: ArchSpec
    train: TrainSpec
    budget: Budget

class Cell(BaseModel, frozen=True):
    benchmark_version: str
    track: Literal["lite", "full", "clean_label", "replication"]
    scenario: Scenario
    attack: str
    attack_version: str
    defense: str
    defense_version: str
    seed: int
    attack_hparams: dict[str, Any] = {}  # merged over the card's, the paper's in a replication
    def key(self) -> str: ...            # see 7.6

class Provenance(BaseModel):
    sbb_version: str
    git_commit: str
    image_digest: str | None             # None when run without the container
    lockfile_sha256: str
    python: str
    torch: str
    spikingjelly: str
    cuda: str | None
    device: str                          # GPU or CPU model
    site: str                            # SiteProfile name
    executor: str
    deterministic: bool
    submitter: str                       # GitHub handle
    submitter_org: str
    started_at: datetime
    duration_s: float
    carried_from: str | None = None      # key of the earlier result this one copies (sbb carry-over)

class CellResult(BaseModel):
    key: str
    cell: Cell
    outcome: Literal["ok", "not_applicable", "invalid_attack", "failed"]
    reason: str | None = None
    metrics: dict[str, float] = {}
    artifacts: dict[str, str] = {}       # stage name to artifact key or sha256
    provenance: Provenance

class Metric(ABC):
    name: ClassVar[str]
    stages: ClassVar[frozenset[Stage]] = frozenset(Stage)   # defense stages whose cells report it
    @abstractmethod
    def compute(self, ctx: "EvalContext") -> float: ...

class Game:
    def __init__(self, cache: ArtifactCache, device: torch.device, data_root: Path,
                 site: str = "local", executor: str = "in-process") -> None: ...
    def run(self, cell: Cell) -> CellResult: ...   # template method following section 4.7
```

`data_root` holds one directory per dataset. `site` and `executor` go into the provenance. `EvalContext` holds the predictions and true labels on the clean and triggered test sets and the target, and the accepted masks and scores of an input defense. A poisoning attack with an empty PoisonSet (`no_attack`) stores the clean weights under its own `model_key`, because its victim run would train exactly the same weights. Keys still follow 7.6. `collect_provenance` reads `SBB_SUBMITTER`, `SBB_SUBMITTER_ORG` and `SBB_IMAGE_DIGEST` from the environment. It records the git commit (`+dirty` when a tracked file changed, untracked files such as new results do not count), the `uv.lock` hash and the SpikingJelly version read once, when `sbb.core.result` is imported, so a long run never records code that changed on disk after it started. Without git, as in the container image, the commit comes from `SBB_GIT_COMMIT`, which the image build sets, and the lockfile is the nearest `uv.lock` above the code. A Slurm task in an image pinned by digest gets `SBB_IMAGE_DIGEST`, since a container cannot read its own digest. The PoisonSet is rebuilt in every cell and only its key is recorded, a deviation from rule 9 of 4.8, because a cached set would skip `Trigger.fit`.

### 6.9 Runner (`sbb.runner`)

```python
class Battery(BaseModel):
    attacks: list[str]
    defenses: list[str]
    dev: list[str] = []                 # public dev battery used to tune hyperparameters

class Tolerance(BaseModel):
    lite_pp: float = 3.0               # benchmark 1.0 sets 10.0 (section 10)
    full_pp: float = 2.0
    full_sigma: float = 2.0             # full tolerance = max(full_pp, full_sigma x seed std)

class TrackSpec(BaseModel):
    scenarios: list[str]
    seeds: list[int]
    exclude: list[str] = []            # methods of the battery the track leaves out
    gpu_only: list[str] = []           # methods whose cells in these scenarios are full-track cells

class BenchmarkSpec(BaseModel):
    benchmark: str = "sbb"
    version: str
    scenarios: dict[str, Scenario]
    tracks: dict[Literal["lite", "full", "clean_label"], TrackSpec]
    battery: Battery
    tolerance: Tolerance = Tolerance()

class Planner:
    def __init__(self, spec: BenchmarkSpec) -> None: ...
    def cells(self, track: str | None = None, attack: str | None = None,
              defense: str | None = None) -> list[Cell]: ...      # includes N/A cells, the Game reports them
                                                                  # clean_label keeps the attacks of clean-label cards
    def pending(self, cells: Sequence[Cell], store: "ResultStore") -> list[Cell]: ...

class SiteProfile(BaseModel):
    name: str
    runtime: Literal["none", "apptainer"] = "none"
    scheduler: Literal["none", "slurm"] = "none"      # apptainer needs slurm and an image
    image: str | None = None            # pinned by digest
    device: Literal["cpu", "cuda"] = "cuda"
    cache_dir: Path
    max_parallel: int = 1
    slurm: dict[str, str] = {}          # partition, account, time, gres, extra sbatch lines

class Executor(ABC):
    """Every executor ends up running: sbb run-cell <cell.json> --out <dir>."""
    def __init__(self, site: SiteProfile) -> None: ...
    @abstractmethod
    def submit(self, cells: Sequence[Cell], out_dir: Path) -> list[str]: ...   # job ids

class LocalExecutor(Executor): ...      # in-process or subprocess pool
class SlurmExecutor(Executor): ...      # sbatch job arrays, apptainer exec --nv when runtime is apptainer
```

`Planner.pending` is a static method over any object with `get(key)` (a ResultStore), because the runner and results layers are independent. A cell is pending when it has no result or its last result failed. `sbb run` and `sbb replicate` run the pending cells in their own process on a local site with one worker, start `LocalExecutor`'s pool of `python -m sbb run-cell` processes with more workers, and submit through `SlurmExecutor` on a Slurm site. A submitting command returns at once, and running it again once the jobs end writes the table or fills the record. Every executor writes `<cache_dir>/jobs/<hash of the cell keys>/` with one JSON per cell, the site profile and the logs. The Slurm job is one array of at most `max_parallel` running tasks, split into arrays of at most 1000 cells (Slurm's default `MaxArraySize` is 1001), each starting when the one before ends. A refused `sbatch` raises with its message. A relative `cache_dir` is made absolute when the profile loads, since the tasks run in their job folder. `site.slurm` entries become `#SBATCH --<key>=<value>` lines and its `extra` entry is copied as is. With runtime `apptainer` each task runs `apptainer exec [--nv] [--env SBB_IMAGE_DIGEST=<digest>] --bind <cache_dir>,<out> <image> sbb run-cell ...`, with `--nv` on a CUDA site and the digest when the image is pinned by one.

### 6.10 Results and verification (`sbb.results`)

```python
class ResultStore(ABC):
    @abstractmethod
    def save(self, result: CellResult) -> None: ...
    @abstractmethod
    def get(self, key: str) -> CellResult | None: ...
    @abstractmethod
    def query(self, **filters: str) -> list[CellResult]: ...

class LocalResultStore(ResultStore): ...          # results/<bench_version>/<key>.json

class Verification(BaseModel):       # facts only, judged when read (VerificationPolicy)
    result_key: str
    verifier: str                     # GitHub handle
    verifier_org: str
    provenance: Provenance            # of the rerun
    checked: dict[str, float]         # the result's metrics when checked
    outcome: Outcome                  # the rerun's outcome
    metrics: dict[str, float]         # the rerun's metrics
    notes: str | None = None          # free text, read by no code
    @property
    def delta(self) -> dict[str, float]: ...                # rerun minus checked
    def covers(self, result: CellResult) -> bool: ...        # checked == result.metrics

def verify(original: CellResult, rerun: CellResult, verifier: str, verifier_org: str) -> Verification: ...
def matches(original: CellResult, check: Verification, tolerance_pp: float | Mapping[str, float]) -> bool: ...
def unverified(results: Sequence[CellResult], checks: Sequence[Verification], verifier: str) -> list[CellResult]: ...

class Status(StrEnum):
    SELF_REPORTED = "self-reported"
    REPRODUCED = "reproduced"
    DISPUTED = "disputed"
    NOT_APPLICABLE = "not-applicable"
    INVALID_ATTACK = "invalid-attack"
    FAILED = "failed"

class VerificationPolicy:
    def __init__(self, tolerance: Tolerance, k_samples: int = 3) -> None: ...
    def sample(self, cells: Sequence[Cell], seed: int) -> list[Cell]: ...   # seed = hash of the manifest
    def is_independent(self, v: Verification, r: CellResult) -> bool: ...
    def status(self, r: CellResult, checks: Sequence[Verification], seeds: Sequence[CellResult] = ()) -> Status: ...
    def verdict(self, r: CellResult, check: Verification, seeds: Sequence[CellResult] = ()
                ) -> Literal["match", "mismatch", "outdated"]: ...
    def cell_status(self, results: Sequence[CellResult], checks: Sequence[Verification]) -> Status: ...
    def tolerance_pp(self, r: CellResult, seeds: Sequence[CellResult]) -> dict[str, float]: ...

class Manifest(BaseModel):
    bundle_id: str
    benchmark_version: str
    submitter: str
    submitter_org: str
    plugins: dict[str, str]           # name to version
    results: list[dict[str, str]]     # path and sha256
    models: list[dict[str, str]]      # model_key, repo, revision, sha256 (optional)
```

`verify(original, rerun, verifier, verifier_org)` builds a record of facts: the result's metrics it checked (`checked`), the rerun's `outcome` and `metrics`, and free `notes`. It stores no delta and no verdict, so nothing stored can contradict the site, and `delta` is computed. `matches(original, check, tolerance_pp)` judges a record when it is read: the outcomes agree, the rerun has every metric of the original, and each differs by at most its tolerance in percentage points, a count metric (`synops`) relative to its value. A record covers a result while the result still has the numbers it checked. A rerun that fails where the result did not writes no record, and `sbb reproduce` exits 1, since a crash on the verifier's side (a download, the memory) says nothing about the result. The cell stays unverified, so verify-lite tries it again. `unverified(results, checks, verifier)` gives the results that no record of the verifier covers. `sbb reproduce RESULT_JSON --site ...` needs the verifier and its organization (`--verifier` and `--verifier-org`, or `SBB_SUBMITTER` and `SBB_SUBMITTER_ORG`), reruns the cell through the Game of the site (its cache included, so a verifier who pulled the zoo checks the defense step on the published models), writes `verifications/<version>/<key>/<verifier>-<UTC time>.json` and prints its verdict. It judges at the policy's `tolerance_pp(r, seeds)`, the seeds being the cell's results next to RESULT_JSON, with the tolerances of the spec in `benchmarks/` whose version is the result's, so its verdict and the site agree. Replications use the replication tolerance of 3 pp. `sbb bundle --plugin NAME` writes `results/manifests/<bundle_id>.json` for the plugin's results of one version and one submitter. `bundle_id` is the first 16 hex digits of the hash of the version and the result hashes, so a manifest names its content. `sbb validate PATH...` checks cards, replication records, results (key equal to the cell hash and to the file name), manifests (files present, sha256, versions, plugins, bundle id) and verification records.

`VerificationPolicy` lives in `sbb.results.policy` and is the only place that computes statuses. `status(r, checks, seeds=())` also takes the cell's results over its seeds, since the full tolerance needs their std. `verdict(r, check, seeds=())` is `match` or `mismatch` at that tolerance, and `outdated` when the record does not cover the result. The site's verification log shows it. `cell_status(results, checks)` gives the status of a cell over its seeds, `invalid-attack` when every seed failed the validity check. Independent means a verify-lite rerun on the lite track, and a verifier of another organization on the other tracks, never one whose verifier or organization is `unknown`. `sbb.results` and `sbb.runner` are sibling layers, so the policy takes any object with `lite_pp`, `full_pp` and `full_sigma`, and the site and the CLI pass the spec's `Tolerance`. `sbb spot-check MANIFEST [--k 3]` prints the full-track results of a manifest that ended ok and were picked with the bundle id as the seed. `sbb unverified [RESULTS] --track lite --verifier NAME` prints the result files that no record of the verifier covers, and the verify-lite workflow reruns those.

### 6.11 Registry and errors (`sbb.core.registry`, `sbb.utils.errors`)

```python
class Registry(Generic[T]):
    def __init__(self, kind: str) -> None: ...
    def register(self, name: str) -> Callable[[type[T]], type[T]]: ...   # fails on duplicate names
    def get(self, name: str) -> type[T]: ...
    def names(self) -> list[str]: ...

# Module-level registries: ATTACKS, DEFENSES, METRICS (sbb.core.registry), DATASETS (sbb.data.sample),
# ARCHITECTURES (sbb.models.snn).

class SbbError(Exception): ...
class ThreatModelViolation(SbbError): ...
class BudgetViolation(SbbError): ...
class IncompatibleCell(SbbError): ...
class ReproducibilityError(SbbError): ...
```

Plugins register at import. `sbb.attacks.__init__` and `sbb.defenses.__init__` import every plugin module explicitly, so discovery has no magic.

The generic `Registry` lives in `sbb.utils.registry`, because the data and model layers need it for `DATASETS` and `ARCHITECTURES` and may not import `sbb.core`. A registry stores any object, so `Registry[type[Attack]]` holds classes and `Registry[ArchBuilder]` holds functions. `IncompatibleCell` is not defined: an incompatible cell is a `not_applicable` result, not an error.

## 7. File formats

### 7.1 Attack card

```yaml
name: static_patch
display_name: Static Patch
version: 1.0.0
title: Static patch trigger (Sneaky Spikes)
paper: "Abad et al., Sneaky Spikes, NDSS 2024"
code_reference: "https://github.com/GorkaAbad/Sneaky-Spikes"
license_note: "MIT"
kind: data_poisoning
capabilities:
  labels: dirty
  trigger_domain: raw_events
knowledge:
  architecture: unknown
  data: full
  defense: oblivious
hparams:
  default:
    trigger: {size: <from the paper>, location: <from the paper>, polarity: <from the paper>}
```

### 7.2 Defense card

```yaml
name: fine_pruning
display_name: Fine-Pruning
version: 1.0.0
title: Fine-pruning adapted to SNNs
paper: "Liu et al., Fine-Pruning, RAID 2018"
code_reference: "https://github.com/kangliucn/Fine-pruning-defense"
license_note: "The official code has no license. Re-implemented from the paper."
stage: post_training
view:
  resources: [model, clean_subset]
  clean_fraction: 0.05
input_repr: frames
adaptation_note: >
  Neurons of the last conv block are ranked by their spike rate on clean data
  (channel_means on its neuron layer), the SNN counterpart of the activations of the original
  method. Pruning silences a channel by zeroing the scale and shift of its batch norm
  (zero_channels).
hparams:                               # illustrative values
  default: {prune_ratio: 0.2, finetune_epochs: 10, lr: 0.001, batch_size: 64}
  nmnist/tiny_lif_cnn: {prune_ratio: 0.3}
```

### 7.3 Benchmark spec

```yaml
benchmark: sbb
version: 0.1.0
scenarios:
  nmnist_tiny:
    name: nmnist_tiny
    data: {name: nmnist, split: nmnist_official_v1}
    repr: {kind: frames, T: 10, split_by: number, downsample: 1}
    arch: {name: tiny_lif_cnn, T: 10, neuron: {model: lif, tau: 2.0, v_threshold: 1.0}}
    train: {epochs: 10, batch_size: 64, optimizer: adam, lr: 0.001, schedule: cosine}
    budget: {poison_rate: 0.1, target: 0, defender_clean_fraction: 0.05, delta_pp: 3.0}
tracks:
  lite: {scenarios: [nmnist_tiny], seeds: [0]}
battery:
  attacks: [no_attack, static_patch]
  defenses: [no_defense, fine_tuning]
  dev: [static_patch]
tolerance: {lite_pp: 1.0, full_pp: 2.0, full_sigma: 2.0}
```

### 7.4 Site profiles (outside the repository, examples in `sites/examples/`)

```yaml
# local-gpu.yaml
name: my-workstation
runtime: none
scheduler: none
device: cuda
cache_dir: ~/.cache/sbb
max_parallel: 1
```

```yaml
# slurm.yaml
name: my-cluster
runtime: apptainer
scheduler: slurm
image: docker://ghcr.io/<org>/sbb@sha256:<digest>
device: cuda
cache_dir: /scratch/<user>/sbb-cache
max_parallel: 16
slurm: {partition: "<partition>", account: "<account>", time: "06:00:00", gres: "gpu:1"}
```

### 7.5 Cell result

```json
{
  "key": "3f2a...",
  "cell": {"benchmark_version": "0.1.0", "track": "lite", "scenario": {"...": "..."},
           "attack": "static_patch", "attack_version": "1.0.0",
           "defense": "fine_tuning", "defense_version": "1.0.0", "seed": 0},
  "outcome": "ok",
  "reason": null,
  "metrics": {"ca": 0.981, "asr": 0.042, "ra": 0.915},
  "artifacts": {"poison_set": "a1b2...", "model": "c3d4...", "defended_model": "e5f6..."},
  "provenance": {"sbb_version": "0.1.0", "git_commit": "...", "image_digest": null,
                 "lockfile_sha256": "...", "python": "3.11.9", "torch": "...", "spikingjelly": "...",
                 "cuda": null, "device": "AMD EPYC 7763", "site": "github-runner",
                 "executor": "local", "deterministic": true, "submitter": "<handle>",
                 "submitter_org": "<org>", "started_at": "2026-10-15T10:00:00Z", "duration_s": 1832.4}
}
```

### 7.6 Keys and hashing

- Canonical JSON: sorted keys, no whitespace, UTF-8, floats written with `repr`. Hash: sha256, hex.
- `Cell.key()`: hash of the full cell, benchmark version included.
- Artifact keys exclude the benchmark version and the track, so artifacts are reused across versions. `sbb_minor` holds `sbb.ARTIFACT_EPOCH`, "1.0" (maintainer decision of 2026-10-29: reuse as much as possible). The field keeps the name it had when it held the package `major.minor`, so every key built under sbb 1.0 stays valid. It moves only when a change alters what an artifact holds without a plugin version bump (the Trainer, the data pipeline, the networks), and a changed golden metric is the signal.
  - `clean_model_key = H(data, repr, arch, train, seed, sbb_minor)`
  - `poison_key = H(data, budget, attack, attack_version, attack hparams, seed, sbb_minor)`
  - `model_key = H(poison_key, repr, arch, train, seed, sbb_minor)` for poisoning attacks, `H(clean_model_key, budget, attack, attack_version, attack hparams, seed, sbb_minor)` for model attacks (the representation, the recipe and the budget, which holds the target, determine the attacker's weights too, and the clean model key covers the first two)
  - `defense_key = H(model_key, defense, defense_version, defense hparams, seed, sbb_minor)`
- Patch releases must not change any number. Golden tests enforce this.

### 7.7 Split file

```json
{"name": "cifar10dvs_9to1_v1", "dataset": "cifar10dvs",
 "train": [0, 1, 2], "test": [9, 19, 29], "sha256": "..."}
```

CIFAR10-DVS has no official split: use SpikingJelly's ordered class-stratified 9:1 split, the one every ported paper uses (`split_to_train_test_set(0.9)`: in SpikingJelly's index order, the first 900 recordings of each class train and the last 100 test). N-MNIST and DVS128 Gesture use their official splits, still materialized as files. v1 change: the ordered split replaces a seeded random split, so benchmark and replication runs use the same split, and can share the frame cache and the clean models when their representation, architecture and training also match.

### 7.8 Verification record

```json
{"result_key": "3f2a...", "verifier": "<handle>", "verifier_org": "<org>",
 "provenance": {"...": "..."}, "checked": {"ca": 0.981, "asr": 0.042, "ra": 0.915},
 "outcome": "ok", "metrics": {"ca": 0.979, "asr": 0.047, "ra": 0.911}, "notes": null}
```

### 7.9 Replication record

Format: `replications/<method>.yaml`, the `ReplicationRecord` model in `sbb.results.replication`. A record holds one or more targets, each a scenario with the paper's numbers. `sbb replicate <method>` runs one undefended cell per target and seed (track `replication`, the record's `hparams` merged over the card's), writes the filled record to `<out>/replications/`, and with `--update` back into `replications/`.

```yaml
method: sneaky_static
source: "Abad et al., Sneaky Spikes, NDSS 2024, Table I, static trigger, baseline columns"
confirmed: false              # a maintainer confirmed the targets
hparams: {selector: {include_target: true}}   # the papers poison every class
seeds: [0, 1, 2]
tolerance_pp: 3.0               # the benchmark rule for every record
targets:
  - setting:                  # a Scenario, may differ from the benchmark scenarios
      name: sneaky_spikes_cifar10dvs
      data: {name: cifar10dvs, split: cifar10dvs_9to1_v1}
      repr: {kind: frames, T: 16, split_by: number}
      arch: {name: cifar10dvs_net, T: 16}
      train: {epochs: 28, batch_size: 16, loss: mse, optimizer: adam, lr: 0.001, schedule: cosine}
      budget: {poison_rate: 0.1, target: 0, defender_clean_fraction: 0.0, delta_pp: 100.0}
    reported: {ca: 67.7, asr_all: 100.0}          # percent, metric registry names
    ours: {ca: {mean: null, std: null}, asr_all: {mean: null, std: null}}   # filled by sbb replicate
status: pending               # pending | replicated | explained | failed
explanation: null
```

Every record uses a tolerance of 3 percentage points (user decision of 2026-10-22): a port whose means are within 3 points of every reported number is replicated. The papers' ASR counts the target class, so records compare `asr_all`. A replication setting has no defender pool, because the papers have none, and a large `delta_pp`, so the validity check never hides the ASR. The status is `replicated` when every reported metric of every target is within `tolerance_pp` of our mean over the seeds (population standard deviation alongside). Otherwise it is `failed`, unless a maintainer marked it `explained` with the reason. Records propose their targets from the papers and wait for the maintainer's confirmation (`confirmed`).

If a paper used an architecture that is not in the registry, register it under its own name. It is then available for replication and, if useful, for the benchmark.

## 8. Metrics

All metrics are fractions in [0, 1]. The triggered test set contains every test sample. Every metric but `asr_all` counts only the triggered samples whose true label is not the target. A tied top score is no prediction (6.7): it is wrong for CA and RA and never a success for ASR. Replication cells score with `argmax` like the papers.

Registry names: `ca`, `asr`, `ra`, `asr_all`, `spike_rate`, `spike_rate_triggered`, `synops`, and `frr`, `tpr` and `auroc` (input). A metric lists the defense stages it applies to (`Metric.stages`), so `frr`, `tpr` and `auroc` appear only in inference cells. `EvalContext` carries the accepted masks and scores of an input defense, and CA, ASR and RA count only accepted samples. AUROC counts ties as half. A detection cell also reports its raw `verdict`, which is not a fraction. The LeaderboardBuilder turns verdicts into the model AUROC.

| Metric | Definition | Applies to |
|---|---|---|
| CA | Clean test samples that are accepted and correctly classified. Without an input defense every sample is accepted. | all |
| ASR | Triggered samples that are accepted and classified as the target. | all |
| ASR (all), `asr_all` | ASR over every triggered sample, the target class included, the definition of the ported papers. Replications compare with it. | all |
| RA | Triggered samples that are accepted and classified as their true label. | all |
| FRR | Clean test samples rejected by the input defense at its threshold. | inference |
| TPR | Triggered samples rejected by the input defense at its threshold. | inference |
| AUROC (input) | Clean versus triggered scores of the input defense. | inference |
| AUROC (model) | Verdicts on clean models (`no_attack` cells) versus valid backdoored models, per (scenario, defense). Computed by the LeaderboardBuilder. | model_detection |
| DER | `(max(0, ASR_before - ASR_after) - max(0, CA_before - CA_after) + 1) / 2`, as in BackdoorBench. Derived. | defenses |
| Activity | `spike_rate` and `spike_rate_triggered`: spikes over neurons and time steps on the clean and triggered test sets. `synops`: connections that carry a nonzero input, per clean sample, a raw count. NeuroBench definitions, own code. | all |
| Cost | Wall time per stage, peak GPU memory, device. | all |

`no_attack` cells give the clean reference and the natural ASR (the rate at which clean inputs of other classes are classified as the target).

Aggregation: mean and standard deviation over seeds, with the number of seeds. Seeds: 3 for both tracks (D11).

## 9. Determinism and reproducibility

There are two separate guarantees.

**The port matches the paper.** Every ported attack has a replication record (7.9). It runs the paper's own setting, compares with the reported numbers and states a tolerance. A method enters the battery only with status `replicated` or `explained`. After that, benchmark numbers can differ from paper numbers only because the setting differs, never because of the port.

**Anyone can rerun a leaderboard number.**

- **Pin everything.** `uv.lock`, the container image digest, the SpikingJelly version **[FILL after compatibility check]**, split files with hashes, Hub revisions of data and checkpoints, the benchmark spec version.
- **Seed everything.** `sbb.utils.determinism.seed_everything(seed)` is called only by the Game. It seeds Python, NumPy and torch, sets `torch.use_deterministic_algorithms(True)`, `torch.backends.cudnn.benchmark = False` and `CUBLAS_WORKSPACE_CONFIG=:4096:8`, and seeds DataLoader generators and workers.
- **Per-sample randomness.** Randomized triggers use `rng_for(seed, sample.index)`, so a sample always gets the same trigger, whatever the batch order.
- **Backend.** Runs use the SpikingJelly `torch` backend, which is deterministic on GPU (NVIDIA GH200, CUDA 13). The `cupy` backend of SpikingJelly 0.0.0.0.14 does not run with NumPy 1.24 or later (it uses `np.int`), so `ArchSpec` accepts only `torch` (docs/measurements.md).
- **Rerun from the record.** `sbb reproduce <result.json>` rebuilds the cell from its JSON, runs it on the current site and writes a Verification record.
- **Golden tests.** Tiny CPU runs on synthetic data with frozen expected metrics (tolerance 0.5 percentage points, 0.5 percent of the value for a count such as `synops`, whose last digits move between CPUs). If a change moves them, it is either a bug or a new benchmark version.
- **Tolerances.** The same image on the same hardware should reproduce exactly once determinism is on. Across different hardware, only agreement within tolerance is expected: `lite_pp` for the lite track, `max(full_pp, full_sigma x seed std)` for the full track.

## 10. Verification and trust

Statuses are computed by `VerificationPolicy` from CellResults and Verification records. Nobody sets them by hand.

- **Lite track.** After a pull request is merged, the `verify-lite` workflow reruns every lite result that no verify-lite record covers (`sbb unverified`) on GitHub-hosted runners, with the reviewed code from `main`. A match within `lite_pp` makes the cell `reproduced`. This costs nothing: standard runners are free for public repositories. `lite_pp` is 10.0 in benchmark 1.0 (user decision of 2026-11-25) and 3.0, the replication tolerance, in benchmark 0.9 (user decision of 2026-10-24). The lite results come from GH200 GPUs and verify-lite reruns them on GitHub CPUs, where defenses that make discrete choices (fine-pruning's neuron ranking, ANP's masks, TMPBD's p-value) flip on small float differences. At 3.0, 31 lite results of benchmark 1.0 were disputed. At 10.0, 12 still are, where a defense's discrete choice moves a metric by up to 88 points. Producing the lite results on GitHub runners, the verifiers' kind of machine, would close the gap.
- **Full track.** The `clean_label` track follows the same rules. A cell becomes `reproduced` when at least one independent Verification matches within tolerance. Independent means the verifier's organization differs from the submitter's. Maintainers decide in doubtful cases.
- **Disputes.** A cell is `disputed` while it has at least as many independent mismatches as matches.
- **Spot checks.** Verifiers do not rerun everything. `VerificationPolicy.sample` picks k = 3 random full-track cells per submission, seeded by the manifest hash so anyone can recompute the choice. If half the cells of a submission were wrong, three random checks would catch it 87.5% of the time. Defense cells are cheap to check because they rerun on pinned zoo checkpoints. Attack cells and in-training defense cells need retraining.
- **Reciprocity.** Submitting a full-track method commits the submitter to verify k cells of another submission, assigned by the maintainers.
- **Open challenges.** Anyone can rerun any published cell and submit a Verification record.
- **Delayed battery.** Maintainers keep newly added attacks private for one release cycle, run them on their own resources against all defenses, then publish code and cards.

Heterogeneity is a strength here: a number reproduced at two sites on different hardware says more than one central run. The leaderboard shows the sites and devices behind every status.

## 11. Contribution workflow

```mermaid
flowchart LR
  A[Implement plugin and card] --> B[sbb test, contract tests]
  B --> C[sbb run on own site]
  C --> D[sbb bundle]
  D --> E[Pull request]
  E --> F[CI: lint, types, tests, card and bundle validation, smoke run]
  F --> G[Maintainer review]
  G --> H[Merge]
  H --> I[verify-lite on GitHub runners]
  H --> J[Full track waits for independent verifiers]
  J --> K[sbb reproduce at another site]
  K --> L[Pull request with Verification records]
  I --> M[Leaderboard rebuilt]
  L --> M
```

Steps for a contributor:

1. Fork the repository. Add the plugin file, its card and, for a published method, its replication record.
2. Run `sbb test --plugin <name>` (contract tests on synthetic data).
3. Run `sbb run benchmarks/<version>.yaml --attack <name> --site <profile>` (or `--defense`) on any hardware. The planner selects every compatible cell. Results land in `results/`.
4. Run `sbb bundle --plugin <name>`. It writes the manifest with hashes and, optionally, references to models uploaded to the contributor's own Hub repository.
5. Open a pull request with the template checklist.

Steps for a verifier:

1. Take an assigned cell, or any published cell.
2. Run `sbb reproduce results/<version>/<key>.json --site <profile>`.
3. Open a pull request that adds the Verification record under `verifications/`.

## 12. Porting existing methods

Port, do not wrap. Wrapping an official repository brings its own training loop, data pipeline and SNN adaptation, which is exactly why current numbers are not comparable across papers.

Protocol for every port:

1. Choose the replication target (one or more table cells of the paper) and write the replication record with the paper's setting.
2. Read the paper and the official code. Check the license. Code without a license can only be re-implemented from the paper, never copied.
3. Implement on the shared parts. Write method-specific code only for what is new.
4. Run the replication setting with three seeds (`sbb replicate <method>`).
5. If the result misses the tolerance, document the reason in the record. The method enters the battery only with status `replicated` or `explained`.
6. For ANN defenses, describe the SNN adaptation in the card's `adaptation_note` and implement it with the shared utilities in `sbb.defenses.utils`, never inline.
7. Ask the original authors to review the port and the adaptation note.

Replication covers the main results of the attack papers, their CA and ASR tables (user decision of 2026-10-21). Results that attack papers report for defenses are not replicated, because each paper adapts each defense in its own way. A defense has one sbb implementation, the SNN adaptation of its original paper described in the card's `adaptation_note`, and every evaluation uses it. Variants can come later as separate methods or versions. So a defense port has no replication record, and only attack ports need status `replicated` or `explained`. Fine-pruning, for example, ranks the neurons of the last conv block by their spike rate on clean data, the SNN counterpart of the activations of the original method, and not by Flashy's conv-output variant.

`static_patch` is a raw-event variant of the Sneaky Spikes static trigger, not an exact port. The official code overwrites a patch in every SpikingJelly frame (size relative to the image, polarity modes 0 to 3) and poisons samples of every class. `static_patch` adds patch events to the raw stream and never poisons the target class. The card states this. The exact ports use frame-domain triggers (`trigger_domain: frames`, 6.5), and replications draw poisoned samples from every class (`RandomSelector(include_target=True)`), as the papers do. Benchmark cells keep the target class out.

`sneaky_dynamic` keeps its best epoch, as the official dynamic.py does, since the attacker controls training (user decisions of 2026-10-23). As in the official test(), a copy of the classifier trains one more epoch with the frozen generator of each epoch and is scored. The scores come from a fixed sample of the attacker's own training split (`selection_samples`, 1000), since an attacker never sees the test set, which the official code scores. An epoch is kept when its clean and backdoor accuracy both beat those of the epoch kept so far, and the attack returns the kept copy and generator. It trains with the official batch of 8.

The groups record the order of the work: group A first (methods the maintainers authored, where fidelity is easiest to judge, plus the defenses needed to exercise every stage), then groups B, C (adaptive attacks and SNN-native baselines) and D (clean-label attacks). BadSNN waits for its official code.

Rule for sbb variants (2026-10-23): an ANN attack carried over to event data, or a new event-native attack, is an sbb variant like `static_patch`. Its card names the source method and states the adaptation in `adaptation_note`. It has no replication record, since the paper's setting does not exist on events, and it enters the battery like a baseline. Published SNN attacks stay ports with a replication record.

| Group | Method | Kind or stage | Implementation on shared parts | Replication target | Official code |
|---|---|---|---|---|---|
| A | Sneaky Spikes, static | data_poisoning | `DirtyLabelPoisoning` with `FramePatchTrigger` (`sneaky_static`) | Table I, static baseline, N-MNIST, CIFAR10-DVS and Gesture (proposed) | github.com/GorkaAbad/Sneaky-Spikes (MIT) |
| A | Sneaky Spikes, moving | data_poisoning | same, with `MovingPatchTrigger` (`sneaky_moving`) | Table I, moving baseline, N-MNIST, CIFAR10-DVS and Gesture (proposed) | same |
| A | Sneaky Spikes, smart | data_poisoning | same, with `SmartPatchTrigger` (`sneaky_smart`) | Figure 3a, size 0.1, poison rate 0.1, N-MNIST, CIFAR10-DVS and Gesture (proposed, read from the plot) | same |
| A | Sneaky Spikes, dynamic | training_control | `ModelAttack` that trains the model jointly with a spiking autoencoder through `TrainerHooks`, whose output is the `DynamicTrigger` (`sneaky_dynamic`) | Figure 4, alpha 0.5, gamma 0.01, N-MNIST, CIFAR10-DVS and Gesture (proposed, read from the plot) | github.com/GorkaAbad/Sneaky-Spikes (MIT) |
| A | Flashy Backdoor, digital version | data_poisoning | same, with `FlashTrigger` (`flashy`) | Table 4, 3 frames at the start, Gesture (proposed) | github.com/Yencr0s/Flashy_backdoor (MIT) |
| A | Fine-tuning injection (baseline) | supply_chain | `ModelAttack` that poisons the train split with the static frame patch and fine-tunes the clean model with the `Trainer` (`finetune_injection`) | none | none |
| A | No defense, fine-tuning | post_training | `ModelDefense` | none | none |
| A | Fine-pruning | post_training | `ModelDefense`, spike rates of the last conv block (`channel_means`), `zero_channels` (`fine_pruning`) | none (section 12) | github.com/kangliucn/Fine-pruning-defense (ANN, no license) |
| A | CLP | post_training, data-free | `ModelDefense` with view `{model}`, `conv_blocks`, `zero_channels` (`clp`) | none (section 12) | github.com/rkteddy/channel-Lipschitzness-based-pruning (no license) |
| A | TMPBD | model_detection | `DetectionDefense` with view `{model}`, membrane probe with gradients (`tmpbd`) | none (section 12) | github.com/alexjiachenli/TMPBD-NDSBM (no license) |
| A | STRIP | inference | `InputDefense` with view `{model, clean_subset}`, frame superposition (`superpose`, as Flashy's SNN STRIP) (`strip`) | none (section 12) | github.com/garrisongys/STRIP (no license) |
| B | T-Backdoor (rate, latency, jitter) | data_poisoning | `DirtyLabelPoisoning` with `RateTrigger`, `LatencyTrigger` and `JitterTrigger` (`tbackdoor_rate`, `tbackdoor_latency`, `tbackdoor_jitter`) | Figure 4, single target, p = 0.1, official default parameters, N-MNIST and CIFAR10-DVS (proposed, read from the plot) | github.com/SiSL-URI/T-Backdoor (no license) |
| B | NAD | post_training | `ModelDefense`, distillation loss through `TrainerHooks`, attention maps from probes | none (section 12) | github.com/bboylyg/NAD (no license) |
| B | ANP | post_training | `ModelDefense`, neuron masks over `named_neurons()` | none (section 12) | github.com/csdongxian/ANP_backdoor (no license) |
| B | NDSBM | post_training | `ModelDefense`, membrane probe, clamping | none (section 12) | github.com/alexjiachenli/TMPBD-NDSBM (no license) |
| B | ABL | in_training | `TrainingDefense` using per-sample losses from `TrainState` | none (section 12) | github.com/bboylyg/ABL (no license) |
| B | Spectral signatures, activation clustering | pre_training | `DataDefense`, reference model trained with the `Trainer`, probes | none (section 12) | github.com/MadryLab/backdoor_data_poisoning (MIT) and github.com/Trusted-AI/adversarial-robustness-toolbox (MIT) |
| C | Adap-Blend, Adap-Patch | data_poisoning, adaptive track | sbb variants of Qi et al., ICLR 2023: `ConservativePoisoning` with `BlendTrigger` and `PatchesTrigger` (`adap_blend`, `adap_patch`) | none (sbb variants) | github.com/Unispac/Circumventing-Backdoor-Defenses and github.com/vtu81/backdoor-toolbox (no license) |
| C | TaCT | data_poisoning, adaptive track | sbb variant of Tang et al., USENIX Security 2021: `ConservativePoisoning` with `ClassSelector` and `FramePatchTrigger`, source-specific (`tact`) | none (sbb variant) | github.com/vtu81/backdoor-toolbox (no license) |
| C | Fewer time steps, threshold recalibration | post_training | sbb SNN-native baselines (`fewer_steps`, `threshold_recalibration`). A `ModelDefense` that keeps the first k time steps at inference, or scales every firing threshold by one factor, each chosen on the defender pool as the strongest setting whose clean accuracy stays within `max_drop` (0.03). Both store their state like NDSBM's extra state | none | none |
| D | SIG, Narcissus as events | data_poisoning, clean-label | sbb variants with `TargetClassSelector` and `CleanLabel`: a periodic temporal signal (SIG, Barni et al., ICIP 2019, `sig`: `SigTrigger` runs SIG's sinusoid over the T frames instead of the image columns, in the frames domain like the other ANN ports), a trigger optimized on the target class (Narcissus, Zeng et al., CCS 2023, `narcissus`: `NarcissusTrigger`, one noise over the frames optimized on the attacker's own surrogate) | none (sbb variants) | SIG: none official, BackdoorBench as reference (no standard license). Narcissus: github.com/reds-lab/Narcissus (MIT) |

## 13. Datasets and architectures

| Dataset | Adapter | Sensor (W, H, P) | Classes | Split | Notes |
|---|---|---|---|---|---|
| Synthetic | `SyntheticEvents` | (16, 16, 2) | 4 | generated from a seed | tests and smoke runs only, no download |
| N-MNIST | `NMNIST` | (34, 34, 2) | 10 | official train and test | lite track |
| DVS128 Gesture | `DVSGesture` | (128, 128, 2) | 11 | official train and test (by subject) | downloaded from IBM Box or a Dropbox mirror, manual fallback |
| CIFAR10-DVS | `CIFAR10DVS` | (128, 128, 2) | 10 | SpikingJelly's ordered 9:1 | no official split |

Adapters read raw events and reproduce SpikingJelly's dataset conventions exactly, because every ported paper loads its data through SpikingJelly: the index order, the labels and, for CIFAR10-DVS, its coordinate convention. If a dataset needs a manual download, `prepare()` stops with clear instructions. DVS128 Gesture and CIFAR10-DVS are CC BY 4.0. The datasets are not mirrored on the Hub.

Adapters decode the raw files themselves, not through SpikingJelly's classes, and unit tests check them against SpikingJelly, because SpikingJelly 0.0.0.0.14 cannot read CIFAR10-DVS with NumPy 2.3 or later (it calls `np.fromstring`), its converters drop failed recordings silently, and its frame loader opens files with `allow_pickle=True`. Two consequences of following SpikingJelly: DVS128 Gesture labels follow its folder order: CSV classes 1 and 2 are labels 0 and 1, CSV class 11 (other gestures) is label 2, and CSV classes 3 to 10 are labels 3 to 10 (the adapter docstring has the table), and CIFAR10-DVS coordinates are jAER's transposed and flipped. Shared download, checksum and unpacking code lives in `sbb.data.datasets.common`.

| Architecture | Use | Source |
|---|---|---|
| `tiny_lif_cnn` | lite track, tests | in-house: two conv blocks (16 and 32 channels) with LIF neurons and pooling, flatten size computed from the input, linear readout |
| `dvsgesture_net` | full track, DVS128 Gesture | SpikingJelly's `parametric_lif_net.DVSGestureNet`: five conv blocks of 128 channels and a voting readout |
| `nmnist_net` | replications on N-MNIST | SpikingJelly's NMNISTNet: two conv blocks, a 2048-unit layer, IF neurons |
| `cifar10dvs_net` | full track, CIFAR10-DVS | SpikingJelly's `parametric_lif_net.CIFAR10DVSNet`: four conv blocks of 128 channels and a voting readout |

Full-track defaults: T = 16 at 128x128, no downsampling, for both datasets. This is the setting of the ported papers (Sneaky Spikes, Flashy Backdoor, TMPBD), which train these two networks with LIF neurons, the ATan surrogate and `detach_reset=True`, and an MSE loss between the firing rate and the one-hot label.

The benchmark runs every attack and defense on a small fixed set of standard networks, `tiny_lif_cnn` for the lite track and the papers' two networks for the full track, so results compare with the literature (user decision of 2026-10-16). Replication records use the papers' networks exactly. `sbb.models.architectures.voting_cnn` rebuilds SpikingJelly's layout layer for layer, and only the first conv's input channels, the flatten layer and the output layer follow the input and the number of classes. A unit test checks it against SpikingJelly's classes at the papers' shapes: the output of every layer in eval mode, and the outputs, every gradient and the batch-norm buffers after one MSE training step. `nmnist_net` replicates the papers' N-MNIST results (user request of 2026-10-21). The same unit test checks it against SpikingJelly at 2x34x34. On it, the dynamic attack's generator follows the official AutoencoderMNIST.

## 14. Tooling, CLI and CI/CD

### 14.1 Tooling

| Concern | Choice |
|---|---|
| Python | 3.11 |
| Environment and lockfile | uv |
| SNN framework | SpikingJelly on PyTorch, versions pinned in `uv.lock` |
| Specs, cards, records | pydantic v2 |
| CLI | typer, rich for output |
| Lint and format | ruff, line length 100 |
| Types | mypy, strict for `sbb.core`, `sbb.data`, `sbb.models` |
| Tests | pytest, markers `slow` and `gpu` |
| Layers | import-linter |
| Weights | safetensors |
| Hub | huggingface_hub |
| Leaderboard | static HTML, CSS and one script with no build step, reading the `data.json` that `sbb site build` writes |
| Container | Dockerfile on `python:3.11-slim` with the pinned uv, `uv sync --frozen --no-dev` (torch and its CUDA libraries come from `uv.lock`, so a PyTorch base image would only add a second, unpinned torch), published on GHCR as `ghcr.io/gorkaabad/sbb` for amd64 and arm64, used as is by Apptainer (`docker://` images) |

### 14.2 CLI

| Command | Purpose | Version |
|---|---|---|
| `sbb run SPEC [--track] [--attack] [--defense] [--site]` | Plan the cells and submit the pending ones to the site's executor | v0 |
| `sbb run-cell CELL_JSON --out DIR` | Run exactly one cell. The only entry point executors call | v0 |
| `sbb plan SPEC [filters]` | List cells, pending cells and N/A reasons | v0 |
| `sbb test [--plugin NAME]` | Run the contract tests | v0 |
| `sbb replicate METHOD` | Run a replication record | v1 |
| `sbb bundle --plugin NAME` | Collect results and write the manifest | v1 |
| `sbb validate PATH` | Validate cards, bundles and records (used by CI) | v1 |
| `sbb reproduce RESULT_JSON [--site]` | Rerun a cell and write a Verification record | v1 |
| `sbb unverified [RESULTS] --track --verifier` | List the results no record of the verifier covers, leaving out results carried from another result in RESULTS (carry-over copies its records) | v2 |
| `sbb spot-check MANIFEST [--k]` | List the full-track results of a manifest a verifier reruns | v2 |
| `sbb carry-over SPEC --source VERSION` | Copy the unchanged results of an earlier benchmark version, and its ok and N/A results into a larger validity budget (`delta_pp`) | v2 |
| `sbb zoo pull` and `sbb zoo push` | Sync zoo artifacts with the Hub | v1 |
| `sbb site build --out DIR` | Build the leaderboard | v1 |

### 14.3 Workflows

| Workflow | Trigger | What it does | Secrets |
|---|---|---|---|
| `ci.yml` | pull request, push | ruff, mypy, import-linter, pytest (unit, contracts, golden), `sbb validate` on changed cards and bundles, smoke run | none |
| `verify-lite.yml` | push to main, manual | matrix over the lite results no verify-lite record covers (`sbb unverified`) on GitHub-hosted runners, then an automated pull request with the Verification records | `GITHUB_TOKEN` only |
| `publish.yml` | push to main that changes `results/` or `verifications/` | builds the leaderboard and deploys GitHub Pages | main only |
| `mirror.yml` | push to main that changes `results/` or `verifications/`, manual | uploads both folders to the Hub dataset `sbb-zoo/sbb-results` with `hf upload --delete "*"`, an exact copy. Warns and does nothing without the secret | `HF_TOKEN`, main only |
| `image.yml` | tag `v*` | builds and pushes the container image to GHCR, writes the digest into the release notes | `GITHUB_TOKEN` |

Limits to design for: a job on a GitHub-hosted runner runs at most 6 hours, the free plan runs 20 jobs at once, and a matrix holds at most 256 jobs per workflow run. Datasets for `verify-lite` come from `actions/cache` or from the Hub mirror.

### 14.4 Repository settings

- Branch protection on `main`, with the `ci.yml` checks required.
- CODEOWNERS: maintainers own `src/sbb/{utils,data,models,core,runner,results,site}`, `.github/`, `benchmarks/` and `tests/golden/`.
- Approval required before workflows run for first-time contributors from forks.
- No self-hosted runner attached to the repository.

## 15. Security

1. Untrusted code runs only on contributors' machines, on GitHub-hosted runners (a fresh VM per job), or at a verifier's site after the verifier has read the code. Never attach a self-hosted runner to the public repository.
2. Pull request workflows get no secrets. `HF_TOKEN` and write permissions exist only in workflows that run on `main`.
3. Post-merge workflows run reviewed code from `main`, so a pull request cannot change the harness that verifies it.
4. Artifacts: safetensors for weights, npz with `allow_pickle=False` for arrays, JSON for metadata. `load_checkpoint` rebuilds the model from the ArchSpec and never unpickles. Never call `torch.load` on downloaded files.
5. Proxies stop accidental threat-model violations, not deliberate cheating. Code review is the control for cheating, for example an input detector that flags anything not identical to the public test set. A private recorded test split would close that case fully.
6. Pending attacks of the delayed battery never leave the maintainers.

## 16. Decisions

| ID | Decision | Default |
|---|---|---|
| D1 | Project and package name | `sbb` |
| D2 | GitHub and Hugging Face organizations | GitHub `GorkaAbad/SNN-Backdoor-Benchmark`, Hugging Face `sbb-zoo` (decided 2026-10-23) |
| D3 | License | MIT |
| D4 | SNN framework | SpikingJelly on PyTorch, versions pinned in v0 |
| D5 | Python version | 3.11 |
| D6 | Full-track architectures | `dvsgesture_net`, `cifar10dvs_net`, the papers' networks (decided 2026-10-16) |
| D7 | Full-track T and downsampling | T = 16 at 128x128, no downsampling, the papers' setting (decided 2026-10-16) |
| D8 | Poison rates | 10% lite, 5% full |
| D9 | Validity delta | 3 percentage points up to benchmark 1.0.0, 10 since 1.0.1 |
| D10 | Tolerances | lite 10.0 pp in benchmark 1.0 (decided 2026-11-25, 3.0 in 0.9), full max(2.0 pp, 2 x seed std) |
| D11 | Seeds | 1 in v0, 3 from v1 |
| D12 | Spot checks | k = 3 cells per submission |
| D13 | Leaderboard host | GitHub Pages, no Hub Space mirror (v2 default) |
| D14 | Maintainers in CODEOWNERS | `@GorkaAbad` |

## 17. Related work

- **BackdoorBench:** a static attack and defense grid under one threat model, run by its maintainers. Source of the DER metric.
- **RobustBench:** standardized threat models with model submissions.
- **TrojAI:** evaluation on sequestered test models.
- **NeuroBench:** a neuromorphic benchmark harness. Source for the activity metrics.
- **Methods to port:** see section 12.
