import numpy as np
import time
from typing import Dict, List, Optional, Callable
from datetime import datetime, timezone

from .sample_points import ChaosSampleEngine, ChaosSystem, FractalSource, SamplePoint
from .virtual_electricity import VirtualPowerGrid, EnergyVector
from .music_model import VirtualMusicModel, MusicModelConfig
from .model_persistence import (
    TrainedModel, SystemProfile, ScaleProfile, GlobalProfile,
    EnergyDistribution, FrequencyHistogram
)


class ModelTrainer:

    SYSTEMS = ["lorenz", "rossler", "aizawa", "chen", "halvorsen", "sprott"]
    SCALES = [
        "pentatonic", "major", "minor", "dorian", "phrygian", "lydian",
        "mixolydian", "locrian", "harmonic_minor", "melodic_minor",
        "whole_tone", "chromatic", "japanese", "indian"
    ]

    def __init__(self, sample_engine: ChaosSampleEngine = None, power_grid: VirtualPowerGrid = None):
        self.sample_engine = sample_engine or ChaosSampleEngine()
        self.power_grid = power_grid or VirtualPowerGrid()
        self.system_profiles: Dict[str, SystemProfile] = {}
        self.scale_profiles: Dict[str, ScaleProfile] = {}
        self.global_profile = GlobalProfile()
        self.energy_dist = EnergyDistribution()
        self._progress_callback: Optional[Callable] = None
        self._total_combinations = 0
        self._completed = 0

    def set_progress_callback(self, callback: Callable):
        self._progress_callback = callback

    def _init_profiles(self):
        for sys_name in self.SYSTEMS:
            self.system_profiles[sys_name] = SystemProfile(name=sys_name)
        for scale_name in self.SCALES:
            self.scale_profiles[scale_name] = ScaleProfile(name=scale_name)

    def _update_system_profile(self, sys_name: str, points: List[SamplePoint],
                                energy_vectors: List[EnergyVector], batch_size: int):
        profile = self.system_profiles.get(sys_name)
        if not profile:
            return

        n = len(points)
        profile.point_count += n

        freqs = np.array([p.frequency_hz for p in points])
        amps = np.array([p.amplitude for p in points])
        harmonics = np.array([p.harmonic_ratio for p in points])
        timbres = np.array([p.timbre_index for p in points])
        entropies = np.array([p.entropy for p in points])
        velocities = np.array([p.velocity for p in points])

        profile.freq_histogram.add(freqs)

        old_total = profile.point_count - n
        w_old = old_total / max(profile.point_count, 1)
        w_new = n / max(profile.point_count, 1)

        if old_total == 0:
            profile.amplitude_stats["mean"] = float(np.mean(amps))
            profile.amplitude_stats["std"] = float(np.std(amps))
            profile.amplitude_stats["min"] = float(np.min(amps))
            profile.amplitude_stats["max"] = float(np.max(amps))
            profile.entropy_avg = float(np.mean(entropies))
            profile.velocity_avg = float(np.mean(velocities))
        else:
            profile.amplitude_stats["mean"] = w_old * profile.amplitude_stats["mean"] + w_new * float(np.mean(amps))
            profile.amplitude_stats["std"] = w_old * profile.amplitude_stats["std"] + w_new * float(np.std(amps))
            profile.amplitude_stats["min"] = min(profile.amplitude_stats["min"], float(np.min(amps)))
            profile.amplitude_stats["max"] = max(profile.amplitude_stats["max"], float(np.max(amps)))
            profile.entropy_avg = w_old * profile.entropy_avg + w_new * float(np.mean(entropies))
            profile.velocity_avg = w_old * profile.velocity_avg + w_new * float(np.mean(velocities))

        harm_idx = np.clip((harmonics - 1) / 7 * 10, 0, 10).astype(int)
        for idx in harm_idx:
            profile.harmonic_distribution[idx] += 1

        timbre_idx = np.clip((timbres * 19).astype(int), 0, 19)
        for idx in timbre_idx:
            profile.timbre_distribution[idx] += 1

        for ev in energy_vectors:
            profile.energy_accumulator += np.array([
                ev.pitch_voltage, ev.amplitude_current, ev.timbre_resistance,
                ev.rhythm_impulse, ev.spatial_field, ev.harmonic_tension,
                ev.entropy_flux, ev.resonance_q, ev.gate_power
            ])

    def _update_scale_profile(self, scale_name: str, points: List[SamplePoint]):
        profile = self.scale_profiles.get(scale_name)
        if not profile:
            return

        n = len(points)
        profile.point_count += n

        freqs = np.array([p.frequency_hz for p in points])
        amps = np.array([p.amplitude for p in points])

        profile.freq_histogram.add(freqs)

        old_total = profile.point_count - n
        w_old = old_total / max(profile.point_count, 1)
        w_new = n / max(profile.point_count, 1)

        semitones = (12 * np.log2(np.clip(freqs, 20, 16000) / 16.35)).astype(int) % 12
        for st in semitones:
            profile.note_usage[st] += 1

        if old_total == 0:
            profile.amplitude_stats["mean"] = float(np.mean(amps))
            profile.amplitude_stats["std"] = float(np.std(amps))
            profile.amplitude_stats["min"] = float(np.min(amps))
            profile.amplitude_stats["max"] = float(np.max(amps))
        else:
            profile.amplitude_stats["mean"] = w_old * profile.amplitude_stats["mean"] + w_new * float(np.mean(amps))
            profile.amplitude_stats["std"] = w_old * profile.amplitude_stats["std"] + w_new * float(np.std(amps))
            profile.amplitude_stats["min"] = min(profile.amplitude_stats["min"], float(np.min(amps)))
            profile.amplitude_stats["max"] = max(profile.amplitude_stats["max"], float(np.max(amps)))

    def _update_energy_distribution(self, energy_vectors: List[EnergyVector]):
        for ev in energy_vectors:
            self.energy_dist.sample_count += 1
            self.energy_dist.pitch_voltage[min(int(ev.pitch_voltage * 9.9), 99)] += 1
            self.energy_dist.amplitude_current[min(int(ev.amplitude_current * 19.9), 99)] += 1
            self.energy_dist.timbre_resistance[min(int(ev.timbre_resistance * 0.99), 99)] += 1
            self.energy_dist.rhythm_impulse[min(int(ev.rhythm_impulse * 9.9), 99)] += 1
            self.energy_dist.entropy_flux[min(int(ev.entropy_flux * 19.9), 99)] += 1
            self.energy_dist.harmonic_tension[min(int(ev.harmonic_tension * 99.0), 99)] += 1
            self.energy_dist.gate_power[min(int(ev.gate_power * 19.9), 99)] += 1
            self.energy_dist.spatial_field[min(int(ev.spatial_field * 99.0), 99)] += 1

    def _update_global(self):
        self.global_profile.total_points = sum(
            p.point_count for p in self.system_profiles.values()
        )
        system_counts = {name: p.point_count for name, p in self.system_profiles.items()}
        sorted_systems = sorted(system_counts.items(), key=lambda x: -x[1])
        self.global_profile.dominant_systems = [s[0] for s in sorted_systems[:3]]

    def train_system_scale(
        self, system: str, scale: str,
        points_per_combination: int = 10_000_000,
        batch_size: int = 500_000,
        seed: int = 42
    ):
        chaos_sys = ChaosSystem(system)
        total_batches = points_per_combination // batch_size
        remaining = points_per_combination % batch_size

        for batch_idx in range(total_batches + (1 if remaining > 0 else 0)):
            current_batch_size = batch_size if batch_idx < total_batches else remaining
            if current_batch_size <= 0:
                break

            batch_seed = seed + batch_idx * 1000 + hash(system) % 10000 + hash(scale) % 20000
            points = self.sample_engine.generate_batch_vectorized(
                system=chaos_sys, count=current_batch_size, seed=batch_seed
            )

            energy_vectors = self.power_grid._points_to_energy(points, scale)

            self._update_system_profile(system, points, energy_vectors, current_batch_size)
            self._update_scale_profile(scale, points)
            self._update_energy_distribution(energy_vectors)

            if self._progress_callback:
                overall = self._completed / max(self._total_combinations, 1)
                batch_progress = (batch_idx + 1) / max(total_batches, 1)
                self._progress_callback(self._completed, self._total_combinations, overall, batch_progress)

    def train_full(
        self,
        points_per_combination: int = 10_000_000,
        batch_size: int = 500_000,
        seed: int = 42,
        systems: List[str] = None,
        scales: List[str] = None,
    ) -> TrainedModel:
        start_time = time.time()
        self._init_profiles()

        target_systems = systems or self.SYSTEMS
        target_scales = scales or self.SCALES
        self._total_combinations = len(target_systems) * len(target_scales)
        self._completed = 0

        for sys_name in target_systems:
            for scale_name in target_scales:
                self.train_system_scale(
                    system=sys_name, scale=scale_name,
                    points_per_combination=points_per_combination,
                    batch_size=batch_size, seed=seed
                )
                self._completed += 1

        self._update_global()
        self.global_profile.training_duration_seconds = time.time() - start_time

        total = self.global_profile.total_points
        preset_weights = {}
        for name, cfg in VirtualMusicModel.PRESETS.items():
            sys_profile = self.system_profiles.get(cfg["system"])
            if sys_profile and sys_profile.point_count > 0:
                preset_weights[name] = round(sys_profile.velocity_avg * cfg["intensity"], 4)
            else:
                preset_weights[name] = 0.5

        return TrainedModel(
            version="1.0.0",
            total_points=total,
            system_profiles=self.system_profiles,
            scale_profiles=self.scale_profiles,
            global_profile=self.global_profile,
            energy_distribution=self.energy_dist,
            preset_weights=preset_weights,
            creation_timestamp=datetime.now(timezone.utc).isoformat(),
            training_summary={
                "systems_trained": target_systems,
                "scales_trained": target_scales,
                "points_per_combination": points_per_combination,
                "batch_size": batch_size,
                "duration_seconds": self.global_profile.training_duration_seconds,
                "combinations_completed": self._completed,
            }
        )
