import numpy as np
import json
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from .virtual_electricity import VoiceEnergy, VirtualPowerGrid


@dataclass
class MusicModelConfig:
    name: str = "untitled"
    scale: str = "pentatonic"
    base_freq: float = 220.0
    bpm: float = 120.0
    intensity: float = 1.0
    voice_count: int = 4
    audio_rate: int = 44100
    master_volume: float = 0.8
    system: str = "lorenz"
    seed: int = 42


class VirtualMusicModel:

    def __init__(self, config: MusicModelConfig = None):
        self.config = config or MusicModelConfig()
        self.grid = VirtualPowerGrid()
        self._voices_state: List[Dict] = []
        self._total_points: int = 0
        self._active_preset_name: Optional[str] = None

    PRESETS = {
        "cosmic_drone": {
            "scale": "lydian", "voice_count": 8, "intensity": 0.6,
            "bpm": 60, "system": "lorenz", "base_freq": 110.0
        },
        "quantum_pulse": {
            "scale": "chromatic", "voice_count": 16, "intensity": 0.9,
            "bpm": 140, "system": "aizawa", "base_freq": 440.0
        },
        "fractal_garden": {
            "scale": "japanese", "voice_count": 6, "intensity": 0.5,
            "bpm": 90, "system": "rossler", "base_freq": 330.0
        },
        "electric_storm": {
            "scale": "phrygian", "voice_count": 12, "intensity": 1.0,
            "bpm": 160, "system": "chen", "base_freq": 220.0
        },
        "dream_field": {
            "scale": "dorian", "voice_count": 5, "intensity": 0.4,
            "bpm": 72, "system": "sprott", "base_freq": 196.0
        },
        "void_resonance": {
            "scale": "harmonic_minor", "voice_count": 10, "intensity": 0.7,
            "bpm": 100, "system": "halvorsen", "base_freq": 165.0
        },
        "neon_jungle": {
            "scale": "pentatonic", "voice_count": 6, "intensity": 0.8,
            "bpm": 128, "system": "lorenz", "base_freq": 262.0
        },
        "time_dilation": {
            "scale": "whole_tone", "voice_count": 7, "intensity": 0.3,
            "bpm": 40, "system": "rossler", "base_freq": 131.0
        },
    }

    def apply_preset(self, preset_name: str) -> MusicModelConfig:
        if preset_name not in self.PRESETS:
            raise ValueError(f"Unknown preset: {preset_name}. Available: {list(self.PRESETS.keys())}")
        preset = self.PRESETS[preset_name]
        self.config = MusicModelConfig(
            name=preset_name,
            scale=preset.get("scale", self.config.scale),
            base_freq=preset.get("base_freq", self.config.base_freq),
            bpm=preset.get("bpm", self.config.bpm),
            intensity=preset.get("intensity", self.config.intensity),
            voice_count=preset.get("voice_count", self.config.voice_count),
            system=preset.get("system", self.config.system),
            audio_rate=self.config.audio_rate,
            seed=self.config.seed
        )
        self._active_preset_name = preset_name
        return self.config

    def update_config(self, **kwargs) -> MusicModelConfig:
        for key, value in kwargs.items():
            if hasattr(self.config, key):
                setattr(self.config, key, value)
        self._active_preset_name = None
        return self.config

    def feed_points(self, voice_energies: List[VoiceEnergy]) -> List[Dict]:
        self._total_points += len(voice_energies)
        self._voices_state = []

        for i, ve in enumerate(voice_energies):
            voice_state = {
                "id": i % self.config.voice_count,
                "frequency": ve.frequency,
                "amplitude": ve.amplitude * self.config.master_volume,
                "waveform": ve.waveform,
                "filter": {
                    "type": ve.filter_type,
                    "cutoff": ve.filter_cutoff,
                    "resonance": ve.filter_resonance,
                },
                "envelope": {
                    "attack": ve.envelope_attack,
                    "decay": ve.envelope_decay,
                    "sustain": ve.envelope_sustain,
                    "release": ve.envelope_release,
                },
                "pan": ve.pan,
                "lfo": {
                    "rate": ve.lfo_rate,
                    "depth": ve.lfo_depth,
                    "target": ve.lfo_target,
                },
                "effects": {
                    "delay_time": ve.delay_time,
                    "delay_feedback": ve.delay_feedback,
                    "reverb_size": ve.reverb_size,
                    "reverb_damping": ve.reverb_damping,
                    "distortion": ve.distortion,
                    "bitcrush": ve.bitcrush,
                }
            }
            self._voices_state.append(voice_state)

        return self._voices_state

    def get_state(self) -> Dict:
        return {
            "config": {
                "name": self.config.name,
                "scale": self.config.scale,
                "base_freq": self.config.base_freq,
                "bpm": self.config.bpm,
                "intensity": self.config.intensity,
                "voice_count": self.config.voice_count,
                "system": self.config.system,
                "seed": self.config.seed,
                "master_volume": self.config.master_volume,
                "preset": self._active_preset_name,
            },
            "grid_stats": self.grid.compute_grid_stats(self._total_points),
            "voice_count_active": len(self._voices_state),
            "total_points_processed": self._total_points,
        }

    def get_presets(self) -> Dict:
        return {
            name: {
                **cfg,
                "voice_count": cfg["voice_count"],
                "system": cfg["system"],
                "scale": cfg["scale"]
            }
            for name, cfg in self.PRESETS.items()
        }

    def generate_frame_data(
        self,
        voice_energies: List[VoiceEnergy],
        frame_size: int = 4096
    ) -> Dict:
        state = self.feed_points(voice_energies)
        energy_total = sum(v["amplitude"] for v in state)

        return {
            "frame": {
                "voices": state,
                "total_energy": float(energy_total),
                "timestamp": self._total_points,
                "bpm": self.config.bpm,
            },
            "model_state": self.get_state(),
            "presets": list(self.PRESETS.keys()),
        }
