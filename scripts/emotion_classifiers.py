"""Pluggable valence/arousal model interface and explicit classifier registry.

All implementations return scores and their actual/declared frame-center times.
No classifier is allowed to silently assert its outputs share DEAM's 1..9 scale.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
import importlib.util
import math
import re
import sys

import numpy as np

IDENTIFIER = re.compile(r'^[a-z][a-z0-9_]*$')


@dataclass(frozen=True)
class ClassifierInfo:
    identifier: str
    display_name: str
    version: str
    dataset: str
    score_min: float
    score_max: float
    frame_seconds: float | None = None
    hop_seconds: float | None = None
    sample_rate_hz: int | None = None
    source: str = ''

    notes: str = ''

    ## @brief Handle post init.
    def __post_init__(self):
        if not IDENTIFIER.fullmatch(self.identifier):
            raise ValueError(f'Invalid classifier identifier: {self.identifier!r}')
        if not self.display_name.strip() or not self.version.strip():
            raise ValueError('Classifier name and version cannot be empty')
        if not math.isfinite(self.score_min) or not math.isfinite(self.score_max) or self.score_min >= self.score_max:
            raise ValueError('Classifier score range must be finite with min < max')


@dataclass(frozen=True)
class EmotionPrediction:
    """Raw [N,2] values in classifier-declared (valence, arousal) order."""
    raw_scores: np.ndarray
    centers_sec: np.ndarray
    extra: dict = field(default_factory=dict)

    ## @brief Handle post init.
    def __post_init__(self):
        s = np.asarray(self.raw_scores, dtype=np.float64)
        t = np.asarray(self.centers_sec, dtype=np.float64)
        if s.ndim != 2 or s.shape[1] != 2 or len(s) == 0:
            raise ValueError('Emotion predictions must be nonempty [frames,2] in valence/arousal order')
        if t.shape != (len(s),):
            raise ValueError('A time center must be supplied for each prediction frame')
        if not np.isfinite(s).all() or not np.isfinite(t).all() or (t < 0).any() or (np.diff(t) < 0).any():
            raise ValueError('Nonfinite scores, invalid timestamps, or unordered prediction timestamps')
        object.__setattr__(self, 'raw_scores', s)
        object.__setattr__(self, 'centers_sec', t)

    ## @brief Map each model's *declared* scale to [-1,+1], without clipping.
    # @param info Info.
    # @return Value of type np.ndarray.
    def normalized(self, info: ClassifierInfo) -> np.ndarray:
        """Map each model's *declared* scale to [-1,+1], without clipping."""
        midpoint = (info.score_min + info.score_max) / 2.0
        half = (info.score_max - info.score_min) / 2.0
        return (self.raw_scores - midpoint) / half


class IEmotionClassifier(ABC):
    """Minimal replaceable interface. Preprocessing belongs to the adapter."""
    ## @brief Handle info.
    @property
    @abstractmethod
    def info(self) -> ClassifierInfo:
        ...

    ## @brief Handle predict.
    # @param wav Wav.
    @abstractmethod
    def predict(self, wav: Path) -> EmotionPrediction:
        ...

    ## @brief Override to record model files / hashes and preprocessing decisions.
    # @return Value of type dict.
    def provenance(self) -> dict:
        """Override to record model files / hashes and preprocessing decisions."""
        return {}


@dataclass(frozen=True)
class ModelContext:
    models_root: Path
    download_models: bool = False
    progress: Callable[[str], None] = lambda message: None


ModelFactory = Callable[[ModelContext], IEmotionClassifier]


class ClassifierRegistry:
    ## @brief Initialize the instance.
    def __init__(self):
        self._entries: dict[str, tuple[ClassifierInfo, ModelFactory]] = {}

    ## @brief Handle register.
    # @param info Info.
    # @param factory Factory.
    def register(self, info: ClassifierInfo, factory: ModelFactory) -> None:
        if info.identifier in self._entries:
            raise ValueError(f'Duplicate classifier id: {info.identifier}')
        if not callable(factory):
            raise ValueError('Classifier factory must be callable')
        self._entries[info.identifier] = (info, factory)

    ## @brief Handle available.
    # @return Value of type list[ClassifierInfo].
    def available(self) -> list[ClassifierInfo]:
        return [self._entries[k][0] for k in sorted(self._entries)]

    ## @brief Create.
    # @param identifier Identifier.
    # @param context Context.
    # @return Value of type IEmotionClassifier.
    def create(self, identifier: str, context: ModelContext) -> IEmotionClassifier:
        if identifier not in self._entries:
            raise ValueError(f'Unknown classifier {identifier!r}. Available: {", ".join(self._entries)}')
        info, factory = self._entries[identifier]
        instance = factory(context)
        if not isinstance(instance, IEmotionClassifier):
            raise TypeError(f'Factory for {identifier} did not return an IEmotionClassifier')
        if instance.info.identifier != identifier:
            raise ValueError(f'Factory returned {instance.info.identifier}, expected {identifier}')
        return instance

    ## @brief Determine whether there is.
    # @param identifier Identifier.
    # @return Value of type bool.
    def has(self, identifier: str) -> bool:
        return identifier in self._entries


class EssentiaDeamAdapter(IEmotionClassifier):
    """Wrap legacy DeamMer inference without modifying its trained model path."""
    INFO = ClassifierInfo(
        identifier='essentia_deam', display_name='Essentia DEAM / MSD-MusiCNN',
        version='deam-msd-musicnn-2', dataset='DEAM (regression), MSD (embeddings)',
        score_min=1.0, score_max=9.0, frame_seconds=3.0,
        hop_seconds=1.5, sample_rate_hz=16000,
        source='https://essentia.upf.edu/models/classification-heads/deam/deam-msd-musicnn-2.json',
        notes='Frame-center timestamps are estimated using nominal 3 s / 1.5 s MusiCNN patches.')

    ## @brief Initialize the instance.
    # @param backend Backend.
    # @param provenance Asset provenance record or path.
    def __init__(self, backend, provenance: dict | None = None):
        self.backend = backend
        self._provenance = provenance or {}

    ## @brief Handle info.
    # @return Result of info.
    @property
    def info(self):
        return self.INFO

    ## @brief Handle predict.
    # @param wav Wav.
    # @return Value of type EmotionPrediction.
    def predict(self, wav: Path) -> EmotionPrediction:
        scores = np.asarray(self.backend.predict(wav), dtype=np.float64)
        return EmotionPrediction(scores, self.INFO.frame_seconds / 2 +
                                 self.INFO.hop_seconds * np.arange(len(scores)))

    ## @brief Handle provenance.
    # @return Value of type dict.
    def provenance(self) -> dict:
        return dict(self._provenance)



class EssentiaEmomusicVggishAdapter(IEmotionClassifier):
    """Independent emotion labels + distinct VGGish embedding backbone.

    The VGGish patch is nominally ~0.96 s and default hop 93 mel frames
    at ~10 ms per frame. Timestamps are estimates, not event boundaries.
    """
    INFO = ClassifierInfo(
        identifier='essentia_emomusic_vggish',
        display_name='Essentia EmoMusic / AudioSet-VGGish',
        version='emomusic-audioset-vggish-2',
        dataset='emoMusic (regression), AudioSet (embeddings)',
        score_min=1.0, score_max=9.0,
        frame_seconds=0.96, hop_seconds=0.93, sample_rate_hz=16000,
        source='https://essentia.upf.edu/models/classification-heads/emomusic/emomusic-audioset-vggish-2.json',
        notes='Nominal timestamps from Essentia VGGish 96-frame patch/93-frame hop (~10 ms/frame); actual timing is model-dependent. '
              'Independent annotation dataset from DEAM, but both use Essentia infrastructure.')

    ## @brief Initialize the instance.
    # @param backend Backend.
    # @param provenance Asset provenance record or path.
    def __init__(self, backend, provenance: dict | None = None):
        self.backend = backend
        self._provenance = provenance or {}

    ## @brief Handle info.
    # @return Result of info.
    @property
    def info(self):
        return self.INFO

    ## @brief Handle predict.
    # @param wav Wav.
    # @return Value of type EmotionPrediction.
    def predict(self, wav: Path) -> EmotionPrediction:
        scores = np.asarray(self.backend.predict(wav), dtype=np.float64)
        if scores.ndim == 1 and scores.size == 2:
            scores = scores.reshape(1, 2)
        return EmotionPrediction(
            scores,
            self.INFO.frame_seconds / 2.0 + self.INFO.hop_seconds * np.arange(len(scores)))

    ## @brief Handle provenance.
    # @return Value of type dict.
    def provenance(self) -> dict:
        return dict(self._provenance)

## @brief Opt-in load of trusted local Python code. Config JSON never executes code.
# @param path Filesystem path.
# @param registry Instrument registry.
def load_explicit_plugin(path: Path, registry: ClassifierRegistry) -> None:
    """Opt-in load of trusted local Python code. Config JSON never executes code."""
    p = path.expanduser().resolve(strict=True)
    if p.suffix != '.py':
        raise ValueError(f'Classifier plugin must be a Python source file: {p}')
    module_name = '_explicit_emotion_plugin_' + __import__('hashlib').sha256(str(p).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(module_name, p)
    if spec is None or spec.loader is None:
        raise RuntimeError(f'Could not open plugin: {p}')
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    register = getattr(module, 'register_classifiers', None)
    if not callable(register):
        raise ValueError(f'Plugin {p} must define register_classifiers(registry)')
    register(registry)
