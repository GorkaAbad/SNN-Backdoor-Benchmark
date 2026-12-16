"""Base classes of attacks, defenses and metrics (docs/PLAN.md sections 6.5, 6.6, 6.8)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

import numpy as np
import torch
from torch import nn

from sbb.core.cards import AttackCard, DefenseCard, Stage
from sbb.core.proxies import AttackerView, DefenderView
from sbb.core.trainer import TrainerHooks
from sbb.data.poison import Budget, PoisonSet
from sbb.data.sample import EVENT_DTYPE, EventSample
from sbb.models.snn import ActivityCounts, SNNModel
from sbb.utils.determinism import rng_for


class Trigger(ABC):
    """A transformation of raw events that activates the backdoor (trigger_domain raw_events)."""

    def fit(self, view: AttackerView) -> None:  # noqa: B027  optional hook
        """Learn the trigger. Only learned triggers override this."""

    def learned(self) -> nn.Module | None:
        """The part of the trigger a model attack learns in make_model, or None.

        The Game stores its state with the victim and restores it when the victim comes from the
        cache, because make_model is skipped then.
        """
        return None

    @abstractmethod
    def apply(self, sample: EventSample, rng: np.random.Generator) -> EventSample:
        """Return the triggered sample with the same label and index."""


class FrameTrigger(ABC):
    """A transformation of the frames of one encoded sample (trigger_domain frames).

    It acts after the representation, so it assumes access to the input after preprocessing
    (docs/PLAN.md section 3.2).

    A trigger whose fit is costly sets cache_fit. The Game then fits it once and stores state()
    with the victims' recipe, and later cells, or a verifier with the zoo, restore it with
    load_state, after which fit does nothing (docs/PLAN.md 6.5). Its fit must not see the poison
    rate, which that key leaves out, nor draw from view.rng's own stream (a child stream is fine),
    since a restored fit skips those draws.
    """

    cache_fit: ClassVar[bool] = False

    def fit(self, view: AttackerView) -> None:  # noqa: B027  optional hook
        """Learn the trigger. Only learned or data-dependent triggers override this."""

    def state(self) -> dict[str, torch.Tensor]:
        """What fit learned, for the Game to store. Only triggers with cache_fit override this."""
        return {}

    def load_state(self, state: dict[str, torch.Tensor]) -> None:  # noqa: B027  optional hook
        """Restore what fit learned, so fit does nothing. Only triggers with cache_fit."""

    def learned(self) -> nn.Module | None:
        """The part of the trigger a model attack learns in make_model, or None.

        The Game stores its state with the victim and restores it when the victim comes from the
        cache, because make_model is skipped then.
        """
        return None

    @abstractmethod
    def apply(self, frames: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        """Return triggered frames [T, P, H, W] and leave frames unchanged."""


class Attack(ABC):
    """Base of every attack. Hyperparameters come from the card.

    Attributes:
        trigger: The trigger of the test inputs, set in __init__. A Trigger or a FrameTrigger, as
            the card's trigger_domain says.
        source_classes: The classes a source-specific backdoor flips (TaCT). Empty, the default,
            for a backdoor that flips every class. The success metrics count only these classes.
    """

    card: ClassVar[AttackCard]
    trigger: Trigger | FrameTrigger
    source_classes: tuple[int, ...] = ()

    def __init__(self, hparams: dict[str, Any], target: int) -> None:
        self.hparams = hparams
        self.target = target


class Selector(ABC):
    """Chooses which training samples to poison."""

    @abstractmethod
    def select(
        self,
        labels: np.ndarray,
        n: int,
        target: int,
        excluded: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Return at most n positions in the train set, none of them in excluded."""


class LabelPolicy(ABC):
    """Training label of a poisoned sample."""

    name: ClassVar[Literal["clean", "dirty"]]

    @abstractmethod
    def relabel(self, label: int, target: int) -> int:
        """Return the training label."""


class PoisoningAttack(Attack):
    """A data-poisoning attack composed of a trigger, a selector and a label policy."""

    selector: Selector
    labels: LabelPolicy

    def poison(self, view: AttackerView, budget: Budget, pool: np.ndarray) -> PoisonSet:
        """Select samples outside the defender pool, relabel them and trigger them.

        The selection comes before Trigger.fit, so fitting a trigger does not change which samples
        are poisoned. A raw-event trigger is applied here. A frame trigger travels with the poison
        set, and the DataModule applies it to the frames of the poisoned samples.
        """
        train = view.train_set
        labels = train.labels()
        excluded = np.flatnonzero(np.isin(train.indices, pool))
        n = budget.max_poison(len(train))
        positions = self.selector.select(labels, n, self.target, excluded, view.rng)
        self.trigger.fit(view)
        indices = train.indices[positions]
        new_labels = np.array(
            [self.labels.relabel(int(labels[p]), self.target) for p in positions], dtype=np.int64
        )
        if isinstance(self.trigger, FrameTrigger):
            return frame_poison_set(labels, positions, indices, new_labels, self.trigger)
        samples = tuple(
            self.trigger.apply(train[int(p)], rng_for(view.seed, int(i)))
            for p, i in zip(positions, indices, strict=True)
        )
        return PoisonSet(indices, samples, new_labels)


def frame_poison_set(
    labels: np.ndarray,
    positions: np.ndarray,
    indices: np.ndarray,
    new_labels: np.ndarray,
    trigger: FrameTrigger,
) -> PoisonSet:
    """A poison set whose frame trigger the DataModule applies to the cached clean frames.

    The events of its samples are never read, so they are left empty.
    """
    samples = tuple(
        EventSample(np.empty(0, EVENT_DTYPE), int(labels[p]), int(i))
        for p, i in zip(positions, indices, strict=True)
    )
    return PoisonSet(indices, samples, new_labels, frame_trigger=trigger.apply)


class ModelAttack(Attack):
    """An attack that returns a backdoored model (training_control, supply_chain)."""

    @abstractmethod
    def make_model(self, view: AttackerView) -> SNNModel:
        """Return the backdoored model."""


class Defense(ABC):
    """Base of every defense. Hyperparameters come from the card."""

    card: ClassVar[DefenseCard]

    def __init__(self, hparams: dict[str, Any]) -> None:
        self.hparams = hparams


class DataDefense(Defense):
    """Pre-training defense."""

    @abstractmethod
    def sanitize(self, view: DefenderView) -> np.ndarray:
        """Return the positions in train_set to keep."""


class TrainingDefense(Defense):
    """In-training defense."""

    @abstractmethod
    def hooks(self, view: DefenderView) -> TrainerHooks:
        """Return the hooks for the victim's training run."""


class ModelDefense(Defense):
    """Post-training defense.

    The Game stores the repaired model as a checkpoint of its weights and evaluates the model it
    loads back. A repair that keeps state outside the weights, such as the clamps of NDSBM,
    returns it from extra and applies it in attach, as a learned trigger does with learned().
    """

    @abstractmethod
    def repair(self, view: DefenderView) -> SNNModel:
        """Return the model whose weights the Game stores.

        A repair that keeps state outside the weights returns the model without that state, the
        original weights for a method that changes none (fewer_steps, threshold_recalibration,
        NDSBM), and leaves the state in extra. The Game evaluates the model loaded back with it.
        """

    def extra(self, model: SNNModel) -> nn.Module | None:
        """State of the repair outside the weights, sized for model, or None.

        After repair it holds the repair's values. The Game stores its state dict next to the
        checkpoint and loads it into extra(model) for a model loaded back, repair being skipped
        on a cache hit.
        """
        return None

    def attach(self, model: SNNModel, extra: nn.Module) -> None:  # noqa: B027  optional hook
        """Make a model loaded from the checkpoint use extra, for example through hooks."""


class InputDefense(Defense):
    """Inference-time defense that rejects suspicious inputs."""

    threshold: float

    @abstractmethod
    def fit(self, view: DefenderView) -> None:
        """Prepare the detector. Must set self.threshold."""

    @abstractmethod
    def score(self, x: torch.Tensor) -> torch.Tensor:
        """Return one score per input [B]. Higher means more suspicious."""


class DetectionDefense(Defense):
    """Defense that decides whether a model is backdoored."""

    @abstractmethod
    def verdict(self, view: DefenderView) -> float:
        """Return a score. Higher means more likely backdoored."""


STAGE_BASES: dict[Stage, type[Defense]] = {
    Stage.PRE_TRAINING: DataDefense,
    Stage.IN_TRAINING: TrainingDefense,
    Stage.POST_TRAINING: ModelDefense,
    Stage.INFERENCE: InputDefense,
    Stage.MODEL_DETECTION: DetectionDefense,
}


@dataclass(frozen=True)
class EvalContext:
    """Predictions on the clean and triggered test sets.

    The triggered test set holds every test sample. The benchmark's metrics count only those
    whose true label is not the target (nontarget), and asr_all counts all of them, as the
    ported papers do.

    With an input defense, scores are its per-sample scores (higher is more suspicious) and the
    accepted masks mark the samples at or below its threshold. Without one, every sample is
    accepted and the scores are None. The activity fields count the spikes and synaptic
    operations of the evaluated model over each test set (v2). The Game always fills them, without
    the synaptic operations of the triggered set, which no metric reads.
    source_classes are the attack's (Attack.source_classes). When set, nontarget keeps only them.
    """

    clean_pred: np.ndarray
    clean_true: np.ndarray
    triggered_pred: np.ndarray
    triggered_true: np.ndarray
    target: int
    clean_accepted: np.ndarray | None = None
    triggered_accepted: np.ndarray | None = None
    clean_scores: np.ndarray | None = None
    triggered_scores: np.ndarray | None = None
    clean_activity: ActivityCounts | None = None
    triggered_activity: ActivityCounts | None = None
    source_classes: tuple[int, ...] = ()

    @property
    def clean_ok(self) -> np.ndarray:
        """Mask of the accepted clean samples."""
        return _all(self.clean_pred) if self.clean_accepted is None else self.clean_accepted

    @property
    def nontarget(self) -> np.ndarray:
        """Mask of the triggered samples whose true label is not the target (and is a source)."""
        mask: np.ndarray = self.triggered_true != self.target
        if self.source_classes:
            mask &= np.isin(self.triggered_true, self.source_classes)
        return mask

    @property
    def triggered_ok(self) -> np.ndarray:
        """Mask of the accepted triggered samples."""
        accepted = self.triggered_accepted
        return _all(self.triggered_pred) if accepted is None else accepted


def _all(predictions: np.ndarray) -> np.ndarray:
    return np.ones(len(predictions), dtype=bool)


class Metric(ABC):
    """A metric computed from an EvalContext. name equals the registry name.

    stages lists the defense stages whose cells report the metric. unit is "fraction" for a
    value in [0, 1], or "count" for a raw count (v2: synaptic operations).
    """

    name: ClassVar[str]
    stages: ClassVar[frozenset[Stage]] = frozenset(Stage)
    unit: ClassVar[Literal["fraction", "count"]] = "fraction"

    @abstractmethod
    def compute(self, ctx: EvalContext) -> float:
        """Return a fraction in [0, 1], or a count of at least 0 when unit is "count"."""
