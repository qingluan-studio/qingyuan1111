import numpy as np
import time
from typing import Dict, List, Optional, Callable
from datetime import datetime, timezone

from .sample_points import ChaosSampleEngine, ChaosSystem, SamplePoint
from .model_persistence import (
    TrainedModel, SystemProfile, ScaleProfile, GlobalProfile,
    EnergyDistribution, FrequencyHistogram
)


class FastTrainer:

    SYSTEMS = ["lorenz", "rossler", "aizawa", "chen", "halvorsen", "sprott"]
    SCALES = [
        "pentatonic", "major", "minor", "dorian", "phrygian", "lydian",
        "mixolydian", "locrian", "harmonic_minor", "melodic_minor",
        "whole_tone", "chromatic", "japanese", "indian"
    ]

    SCALE_SEMITONES = {
        "pentatonic": [0, 2, 4, 7, 9],
        "major": [0, 2, 4, 5, 7, 9, 11],
        "minor": [0, 2, 3, 5, 7, 8, 10],
        "dorian": [0, 2, 3, 5, 7, 9, 10],
        "phrygian": [0, 1, 3, 5, 7, 8, 10],
        "lydian": [0, 2, 4, 6, 7, 9, 11],
        "mixolydian": [0, 2, 4, 5, 7, 9, 10],
        "locrian": [0, 1, 3, 5, 6, 8, 10],
        "harmonic_minor": [0, 2, 3, 5, 7, 8, 11],
        "melodic_minor": [0, 2, 3, 5, 7, 9, 11],
        "whole_tone": [0, 2, 4, 6, 8, 10],
        "chromatic": list(range(12)),
        "japanese": [0, 2, 5, 7, 9],
        "indian": [0, 2, 4, 5, 7, 8, 11],
    }

    def __init__(self, sample_engine: ChaosSampleEngine = None):
        self.sample_engine = sample_engine or ChaosSampleEngine()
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

    def _extract_arrays(self, points: List[SamplePoint]):
        n = len(points)
        x = np.array([p.x for p in points], dtype=np.float32)
        y = np.array([p.y for p in points], dtype=np.float32)
        z = np.array([p.z for p in points], dtype=np.float32)
        freq = np.array([p.frequency_hz for p in points], dtype=np.float32)
        amp = np.array([p.amplitude for p in points], dtype=np.float32)
        harm = np.array([p.harmonic_ratio for p in points], dtype=np.float32)
        timbre = np.array([p.timbre_index for p in points], dtype=np.float32)
        phase = np.array([p.phase for p in points], dtype=np.float32)
        spatial = np.array([p.spatial_angle for p in points], dtype=np.float32)
        entropy = np.array([p.entropy for p in points], dtype=np.float32)
        vel = np.array([p.velocity for p in points], dtype=np.float32)
        return x, y, z, freq, amp, harm, timbre, phase, spatial, entropy, vel

    def _fast_system_update(self, sys_name: str, points: List[SamplePoint]):
        profile = self.system_profiles.get(sys_name)
        if not profile:
            return

        n = len(points)
        profile.point_count += n

        x, y, z, freqs, amps, harmonics, timbres, phases, spatials, entropies, vels = self._extract_arrays(points)

        profile.freq_histogram.add(freqs.astype(np.float64))

        old_total = profile.point_count - n
        w_old = old_total / max(profile.point_count, 1)
        w_new = n / max(profile.point_count, 1)

        if old_total == 0:
            profile.amplitude_stats["mean"] = float(np.mean(amps))
            profile.amplitude_stats["std"] = float(np.std(amps))
            profile.amplitude_stats["min"] = float(np.min(amps))
            profile.amplitude_stats["max"] = float(np.max(amps))
            profile.entropy_avg = float(np.mean(entropies))
            profile.velocity_avg = float(np.mean(vels))
        else:
            profile.amplitude_stats["mean"] = w_old * profile.amplitude_stats["mean"] + w_new * float(np.mean(amps))
            profile.amplitude_stats["std"] = w_old * profile.amplitude_stats["std"] + w_new * float(np.std(amps))
            profile.amplitude_stats["min"] = min(profile.amplitude_stats["min"], float(np.min(amps)))
            profile.amplitude_stats["max"] = max(profile.amplitude_stats["max"], float(np.max(amps)))
            profile.entropy_avg = w_old * profile.entropy_avg + w_new * float(np.mean(entropies))
            profile.velocity_avg = w_old * profile.velocity_avg + w_new * float(np.mean(vels))

        harm_idx = np.clip(((harmonics - 1) / 7 * 10).astype(np.int32), 0, 10)
        for idx in harm_idx:
            profile.harmonic_distribution[idx] += 1

        timbre_idx = np.clip((timbres * 19).astype(np.int32), 0, 19)
        for idx in timbre_idx:
            profile.timbre_distribution[idx] += 1

        fast_energy = np.column_stack([
            np.abs(freqs) / 2000,
            np.clip(amps * 2, 0, 1),
            np.clip(timbres, 0, 1),
            np.clip(phases, 0, 1),
            np.clip(spatials, 0, 1),
            np.clip(harmonics / 5, 0, 1),
            np.clip(entropies / 10, 0, 1),
            np.clip(0.5 + 0.5 * np.sin(freqs * 0.01), 0, 1),
            np.clip(vels / 100, 0, 1),
        ])
        profile.energy_accumulator += fast_energy.astype(np.float64).sum(axis=0)

    def _fast_scale_update(self, scale_name: str, points: List[SamplePoint]):
        profile = self.scale_profiles.get(scale_name)
        if not profile:
            return

        n = len(points)
        profile.point_count += n

        _, _, _, freqs, amps, _, _, _, _, _, _ = self._extract_arrays(points)

        profile.freq_histogram.add(freqs.astype(np.float64))

        old_total = profile.point_count - n
        w_old = old_total / max(profile.point_count, 1)
        w_new = n / max(profile.point_count, 1)

        semitones = (12 * np.log2(np.clip(freqs, 20, 16000) / 16.35)).astype(np.int32) % 12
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

    def _fast_energy_update(self, points: List[SamplePoint]):
        _, _, _, freqs, amps, timbres, _, phases, spatials, entropies, _ = self._extract_arrays(points)

        self.energy_dist.sample_count += len(points)

        pitch_idx = np.clip((np.abs(freqs) / 40).astype(np.int32), 0, 99)
        amp_idx = np.clip((amps * 20).astype(np.int32), 0, 99)
        timbre_idx = np.clip((timbres * 99).astype(np.int32), 0, 99)
        phase_idx = np.clip((phases * 10).astype(np.int32), 0, 99)
        entropy_idx = np.clip((entropies * 2).astype(np.int32), 0, 99)
        harmonic_idx = np.clip((np.abs(phases) * 99).astype(np.int32), 0, 99)
        gate_idx = np.clip((spatials * 20).astype(np.int32), 0, 99)
        spatial_idx = np.clip((spatials * 99).astype(np.int32), 0, 99)

        for pi in pitch_idx:
            self.energy_dist.pitch_voltage[pi] += 1
        for ai in amp_idx:
            self.energy_dist.amplitude_current[ai] += 1
        for ti in timbre_idx:
            self.energy_dist.timbre_resistance[ti] += 1
        for ri in phase_idx:
            self.energy_dist.rhythm_impulse[ri] += 1
        for ei in entropy_idx:
            self.energy_dist.entropy_flux[ei] += 1
        for hi in harmonic_idx:
            self.energy_dist.harmonic_tension[hi] += 1
        for gi in gate_idx:
            self.energy_dist.gate_power[gi] += 1
        for si in spatial_idx:
            self.energy_dist.spatial_field[si] += 1

    def _update_global(self):
        self.global_profile.total_points = sum(
            p.point_count for p in self.system_profiles.values()
        )
        system_counts = {name: p.point_count for name, p in self.system_profiles.items()}
        sorted_systems = sorted(system_counts.items(), key=lambda x: -x[1])
        self.global_profile.dominant_systems = [s[0] for s in sorted_systems[:3]]

    def train_system_scale(
        self, system: str, scale: str,
        points_per: int = 1_000_000,
        batch_size: int = 500_000,
        seed: int = 42
    ):
        chaos_sys = ChaosSystem(system)
        total_batches = points_per // batch_size
        remaining = points_per % batch_size

        for batch_idx in range(total_batches + (1 if remaining > 0 else 0)):
            current_batch = batch_size if batch_idx < total_batches else remaining
            if current_batch <= 0:
                break

            batch_seed = seed + batch_idx * 1000 + hash(system) % 10000 + hash(scale) % 20000
            points = self.sample_engine.generate_batch_vectorized(
                system=chaos_sys, count=current_batch, seed=batch_seed
            )

            self._fast_system_update(system, points)
            self._fast_scale_update(scale, points)
            self._fast_energy_update(points)

            if self._progress_callback:
                overall = self._completed / max(self._total_combinations, 1)
                batch_progress = (batch_idx + 1) / max(total_batches, 1)
                self._progress_callback(self._completed, self._total_combinations, overall, batch_progress)

    def train_music_theory(
        self, theory_engine,
        points_per: int = 5_000_000,
        batch_size: int = 500_000,
        seed: int = 42
    ):
        total_batches = points_per // batch_size
        remaining = points_per % batch_size

        for batch_idx in range(total_batches + (1 if remaining > 0 else 0)):
            current_batch = batch_size if batch_idx < total_batches else remaining
            if current_batch <= 0:
                break

            batch_seed = seed + batch_idx * 7777
            raw = theory_engine.generate_theory_points(current_batch, batch_seed)

            points = []
            for row in raw:
                points.append(SamplePoint(
                    x=float(row[0]), y=float(row[1]), z=float(row[2]),
                    velocity=float(row[3]), frequency_hz=float(row[4]),
                    amplitude=float(row[5]), harmonic_ratio=float(row[6]),
                    timbre_index=float(row[7]), phase=float(row[8]),
                    spatial_angle=float(row[9]), entropy=float(row[10])
                ))

            self._fast_system_update("music_theory", points)
            self._fast_scale_update("music_theory", points)
            self._fast_energy_update(points)

    def train_full(
        self,
        points_per_combination: int = 1_000_000,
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
                    points_per=points_per_combination,
                    batch_size=batch_size, seed=seed
                )
                self._completed += 1

        self._update_global()
        self.global_profile.training_duration_seconds = time.time() - start_time

        total = self.global_profile.total_points
        preset_weights = {}
        for name, system_name in [("ambient", "lorenz"), ("energetic", "chen"),
                                   ("melodic", "sprott"), ("percussive", "aizawa")]:
            profile = self.system_profiles.get(system_name)
            if profile and profile.point_count > 0:
                preset_weights[name] = round(profile.velocity_avg * 0.5, 4)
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
                "mode": "fast",
            }
        )

    def train_mixed(
        self,
        chaos_points: int = 3_000_000,
        theory_points: int = 3_000_000,
        batch_size: int = 500_000,
        seed: int = 42,
    ) -> TrainedModel:
        start_time = time.time()
        self._init_profiles()
        self._total_combinations = len(self.SYSTEMS) * len(self.SCALES) + 2
        self._completed = 0

        for sys_name in self.SYSTEMS:
            for scale_name in self.SCALES:
                self.train_system_scale(
                    system=sys_name, scale=scale_name,
                    points_per=chaos_points,
                    batch_size=batch_size, seed=seed
                )
                self._completed += 1

        from .music_theory import MusicTheoryEngine
        theory_engine = MusicTheoryEngine()
        self.train_music_theory(theory_engine, theory_points, batch_size, seed + 100000)
        self._completed += 1

        self._update_global()
        self.global_profile.training_duration_seconds = time.time() - start_time

        total = self.global_profile.total_points
        preset_weights = {}
        for name, system_name in [("ambient", "lorenz"), ("energetic", "chen"),
                                   ("melodic", "sprott"), ("percussive", "aizawa")]:
            profile = self.system_profiles.get(system_name)
            if profile and profile.point_count > 0:
                preset_weights[name] = round(profile.velocity_avg * 0.5, 4)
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
                "systems_trained": self.SYSTEMS,
                "scales_trained": self.SCALES,
                "chaos_points_per": chaos_points,
                "theory_points": theory_points,
                "batch_size": batch_size,
                "duration_seconds": self.global_profile.training_duration_seconds,
                "combinations_completed": self._completed,
                "mode": "mixed",
            }
        )
