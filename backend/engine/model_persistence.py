import numpy as np
import json
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class FrequencyHistogram:
    bins: int = 128
    edges: np.ndarray = None
    counts: np.ndarray = None

    def __post_init__(self):
        if self.edges is None:
            self.edges = np.logspace(np.log10(20), np.log10(16000), self.bins + 1)
        if self.counts is None:
            self.counts = np.zeros(self.bins, dtype=np.float64)

    def add(self, frequencies: np.ndarray):
        hist, _ = np.histogram(np.clip(frequencies, 20, 15999), bins=self.edges)
        self.counts += hist.astype(np.float64)

    def to_dict(self) -> dict:
        return {"bins": self.bins, "edges": self.edges.tolist(), "counts": self.counts.tolist()}

    @classmethod
    def from_dict(cls, d: dict):
        inst = cls(bins=d["bins"])
        inst.edges = np.array(d["edges"])
        inst.counts = np.array(d["counts"], dtype=np.float64)
        return inst


@dataclass
class SystemProfile:
    name: str
    freq_histogram: FrequencyHistogram = field(default_factory=FrequencyHistogram)
    amplitude_stats: Dict[str, float] = field(default_factory=lambda: {"mean": 0.0, "std": 0.0, "min": 1.0, "max": 0.0})
    harmonic_distribution: np.ndarray = field(default_factory=lambda: np.zeros(11, dtype=np.float64))
    timbre_distribution: np.ndarray = field(default_factory=lambda: np.zeros(20, dtype=np.float64))
    entropy_avg: float = 0.0
    velocity_avg: float = 0.0
    point_count: int = 0
    energy_accumulator: np.ndarray = field(default_factory=lambda: np.zeros(9, dtype=np.float64))

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "freq_histogram": self.freq_histogram.to_dict(),
            "amplitude_stats": self.amplitude_stats,
            "harmonic_distribution": self.harmonic_distribution.tolist(),
            "timbre_distribution": self.timbre_distribution.tolist(),
            "entropy_avg": self.entropy_avg,
            "velocity_avg": self.velocity_avg,
            "point_count": self.point_count,
            "energy_accumulator": self.energy_accumulator.tolist(),
        }

    @classmethod
    def from_dict(cls, d: dict):
        inst = cls(name=d["name"])
        inst.freq_histogram = FrequencyHistogram.from_dict(d["freq_histogram"])
        inst.amplitude_stats = d["amplitude_stats"]
        inst.harmonic_distribution = np.array(d["harmonic_distribution"], dtype=np.float64)
        inst.timbre_distribution = np.array(d["timbre_distribution"], dtype=np.float64)
        inst.entropy_avg = d["entropy_avg"]
        inst.velocity_avg = d["velocity_avg"]
        inst.point_count = d["point_count"]
        inst.energy_accumulator = np.array(d["energy_accumulator"], dtype=np.float64)
        return inst


@dataclass
class ScaleProfile:
    name: str
    note_usage: np.ndarray = field(default_factory=lambda: np.zeros(12, dtype=np.float64))
    freq_histogram: FrequencyHistogram = field(default_factory=FrequencyHistogram)
    amplitude_stats: Dict[str, float] = field(default_factory=lambda: {"mean": 0.0, "std": 0.0, "min": 1.0, "max": 0.0})
    point_count: int = 0

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "note_usage": self.note_usage.tolist(),
            "freq_histogram": self.freq_histogram.to_dict(),
            "amplitude_stats": self.amplitude_stats,
            "point_count": self.point_count,
        }

    @classmethod
    def from_dict(cls, d: dict):
        inst = cls(name=d["name"])
        inst.note_usage = np.array(d["note_usage"], dtype=np.float64)
        inst.freq_histogram = FrequencyHistogram.from_dict(d["freq_histogram"])
        inst.amplitude_stats = d["amplitude_stats"]
        inst.point_count = d["point_count"]
        return inst


@dataclass
class EnergyDistribution:
    pitch_voltage: np.ndarray = field(default_factory=lambda: np.zeros(100, dtype=np.float64))
    amplitude_current: np.ndarray = field(default_factory=lambda: np.zeros(100, dtype=np.float64))
    timbre_resistance: np.ndarray = field(default_factory=lambda: np.zeros(100, dtype=np.float64))
    rhythm_impulse: np.ndarray = field(default_factory=lambda: np.zeros(100, dtype=np.float64))
    entropy_flux: np.ndarray = field(default_factory=lambda: np.zeros(100, dtype=np.float64))
    harmonic_tension: np.ndarray = field(default_factory=lambda: np.zeros(100, dtype=np.float64))
    gate_power: np.ndarray = field(default_factory=lambda: np.zeros(100, dtype=np.float64))
    spatial_field: np.ndarray = field(default_factory=lambda: np.zeros(100, dtype=np.float64))
    sample_count: int = 0

    def to_dict(self) -> dict:
        return {
            "pitch_voltage": self.pitch_voltage.tolist(),
            "amplitude_current": self.amplitude_current.tolist(),
            "timbre_resistance": self.timbre_resistance.tolist(),
            "rhythm_impulse": self.rhythm_impulse.tolist(),
            "entropy_flux": self.entropy_flux.tolist(),
            "harmonic_tension": self.harmonic_tension.tolist(),
            "gate_power": self.gate_power.tolist(),
            "spatial_field": self.spatial_field.tolist(),
            "sample_count": self.sample_count,
        }

    @classmethod
    def from_dict(cls, d: dict):
        inst = cls()
        inst.pitch_voltage = np.array(d["pitch_voltage"], dtype=np.float64)
        inst.amplitude_current = np.array(d["amplitude_current"], dtype=np.float64)
        inst.timbre_resistance = np.array(d["timbre_resistance"], dtype=np.float64)
        inst.rhythm_impulse = np.array(d["rhythm_impulse"], dtype=np.float64)
        inst.entropy_flux = np.array(d["entropy_flux"], dtype=np.float64)
        inst.harmonic_tension = np.array(d["harmonic_tension"], dtype=np.float64)
        inst.gate_power = np.array(d["gate_power"], dtype=np.float64)
        inst.spatial_field = np.array(d["spatial_field"], dtype=np.float64)
        inst.sample_count = d["sample_count"]
        return inst


@dataclass
class GlobalProfile:
    total_points: int = 0
    freq_histogram: FrequencyHistogram = field(default_factory=FrequencyHistogram)
    cross_system_correlation: np.ndarray = field(default_factory=lambda: np.zeros((6, 6), dtype=np.float64))
    dominant_systems: List[str] = field(default_factory=list)
    energy_statistics: Dict[str, Dict[str, float]] = field(default_factory=dict)
    training_duration_seconds: float = 0.0

    def to_dict(self) -> dict:
        return {
            "total_points": self.total_points,
            "freq_histogram": self.freq_histogram.to_dict(),
            "cross_system_correlation": self.cross_system_correlation.tolist(),
            "dominant_systems": self.dominant_systems,
            "energy_statistics": self.energy_statistics,
            "training_duration_seconds": self.training_duration_seconds,
        }

    @classmethod
    def from_dict(cls, d: dict):
        inst = cls()
        inst.total_points = d["total_points"]
        inst.freq_histogram = FrequencyHistogram.from_dict(d["freq_histogram"])
        inst.cross_system_correlation = np.array(d["cross_system_correlation"], dtype=np.float64)
        inst.dominant_systems = d["dominant_systems"]
        inst.energy_statistics = d["energy_statistics"]
        inst.training_duration_seconds = d["training_duration_seconds"]
        return inst


@dataclass
class TrainedModel:
    version: str
    total_points: int
    system_profiles: Dict[str, SystemProfile]
    scale_profiles: Dict[str, ScaleProfile]
    global_profile: GlobalProfile
    energy_distribution: EnergyDistribution
    preset_weights: Dict[str, float]
    creation_timestamp: str
    training_summary: Dict

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "total_points": self.total_points,
            "system_profiles": {k: v.to_dict() for k, v in self.system_profiles.items()},
            "scale_profiles": {k: v.to_dict() for k, v in self.scale_profiles.items()},
            "global_profile": self.global_profile.to_dict(),
            "energy_distribution": self.energy_distribution.to_dict(),
            "preset_weights": self.preset_weights,
            "creation_timestamp": self.creation_timestamp,
            "training_summary": self.training_summary,
        }

    @classmethod
    def from_dict(cls, d: dict):
        return cls(
            version=d["version"],
            total_points=d["total_points"],
            system_profiles={k: SystemProfile.from_dict(v) for k, v in d["system_profiles"].items()},
            scale_profiles={k: ScaleProfile.from_dict(v) for k, v in d["scale_profiles"].items()},
            global_profile=GlobalProfile.from_dict(d["global_profile"]),
            energy_distribution=EnergyDistribution.from_dict(d["energy_distribution"]),
            preset_weights=d["preset_weights"],
            creation_timestamp=d["creation_timestamp"],
            training_summary=d["training_summary"],
        )

    def save(self, path: str):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str):
        with open(path, "r") as f:
            return cls.from_dict(json.load(f))

    def summary(self) -> str:
        lines = [
            f"TrainedModel v{self.version}",
            f"  Total points: {self.total_points:,}",
            f"  Systems: {list(self.system_profiles.keys())}",
            f"  Scales:  {list(self.scale_profiles.keys())}",
            f"  Created:  {self.creation_timestamp}",
            f"  Duration: {self.global_profile.training_duration_seconds:.0f}s",
            f"  Dominant systems: {self.global_profile.dominant_systems}",
        ]
        return "\n".join(lines)
