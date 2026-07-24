import numpy as np
from dataclasses import dataclass, field
from typing import List
from .sample_points import SamplePoint


@dataclass
class EnergyVector:
    pitch_voltage: float
    amplitude_current: float
    timbre_resistance: float
    rhythm_impulse: float
    spatial_field: float
    harmonic_tension: float
    entropy_flux: float
    resonance_q: float
    gate_power: float


@dataclass
class VoiceEnergy:
    frequency: float
    amplitude: float
    waveform: int
    filter_cutoff: float
    filter_resonance: float
    filter_type: str
    envelope_attack: float
    envelope_decay: float
    envelope_sustain: float
    envelope_release: float
    pan: float
    lfo_rate: float
    lfo_depth: float
    lfo_target: str
    delay_time: float
    delay_feedback: float
    reverb_size: float
    reverb_damping: float
    distortion: float
    bitcrush: int


class VirtualPowerGrid:

    AUDIO_RATE = 44100
    BUFFER_SIZE = 4096

    MUSICAL_SCALES = {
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
        "japanese": [0, 2, 5, 7, 8],
        "indian": [0, 2, 4, 7, 8],
    }

    def __init__(self):
        self._accumulator = np.zeros(16, dtype=np.float64)
        self._frame_counter = 0

    def _quantize_to_scale(self, freq_hz: float, scale_name: str = "pentatonic", base_hz: float = 220.0) -> float:
        if freq_hz <= 0:
            return base_hz
        ratio = freq_hz / base_hz
        octave = np.floor(np.log2(ratio))
        semitone_float = 12 * (np.log2(ratio) - octave)
        scale_degrees = self.MUSICAL_SCALES.get(scale_name, self.MUSICAL_SCALES["chromatic"])

        nearest = min(scale_degrees, key=lambda d: abs(d - semitone_float % 12))
        return base_hz * (2 ** (octave + nearest / 12.0))

    def _points_to_energy(
        self,
        points: List[SamplePoint],
        scale: str = "pentatonic",
        intensity: float = 1.0
    ) -> List[EnergyVector]:
        vectors = []
        for p in points:
            scale_pattern = (p.entropy * 11) % 1
            scale_idx = int(scale_pattern * len(self.MUSICAL_SCALES))
            current_scale = list(self.MUSICAL_SCALES.keys())[scale_idx % len(self.MUSICAL_SCALES)]

            freq = self._quantize_to_scale(p.frequency_hz, current_scale if scale == "auto" else scale)

            vectors.append(EnergyVector(
                pitch_voltage=np.clip(np.log2(freq / 20.0) / np.log2(16000 / 20.0) * 10.0, 0, 10) * intensity,
                amplitude_current=np.clip(p.amplitude * 5.0 * intensity, 0, 5),
                timbre_resistance=np.clip(p.timbre_index * 100.0, 1, 100),
                rhythm_impulse=np.clip(p.velocity * 0.01 * intensity, 0.001, 10.0),
                spatial_field=p.spatial_angle,
                harmonic_tension=np.clip(p.harmonic_ratio / 8.0 * intensity, 0.1, 1.0),
                entropy_flux=np.clip(p.entropy / 2.0 * intensity, 0.0, 5.0),
                resonance_q=np.clip((1 - p.timbre_index) * 15.0 + 0.5, 0.5, 15.0),
                gate_power=np.clip(p.amplitude * p.velocity * 0.1 * intensity, 0.001, 5.0)
            ))
        return vectors

    def convert_to_voice_energy(
        self,
        points: List[SamplePoint],
        voice_id: int = 0,
        scale: str = "pentatonic",
        intensity: float = 1.0,
        bpm: float = 120.0,
        voice_count: int = 4
    ) -> List[VoiceEnergy]:
        energy_vectors = self._points_to_energy(points, scale, intensity)

        voice_energies = []
        for i, ev in enumerate(energy_vectors):
            voice_idx = i % voice_count

            freq = 20.0 * (2 ** (ev.pitch_voltage / 10.0 * np.log2(16000 / 20.0)))
            freq = self._quantize_to_scale(freq, scale)

            waveform_map = ["sine", "triangle", "sawtooth", "square", "pulse", "noise"]
            waveform = int(ev.timbre_resistance * 5) % 6

            filter_map = ["lowpass", "highpass", "bandpass", "notch", "peaking", "lowshelf", "highshelf"]
            filter_type = filter_map[int(ev.harmonic_tension * 6) % len(filter_map)]

            lfo_targets = ["pitch", "amplitude", "filter", "pan"]
            lfo_target = lfo_targets[int(ev.entropy_flux * 3) % 4]

            voice_energies.append(VoiceEnergy(
                frequency=float(np.clip(freq, 20, 8000)),
                amplitude=float(np.clip(ev.amplitude_current / 5.0, 0.01, 1.0)),
                waveform=waveform,
                filter_cutoff=float(np.clip(200 + ev.timbre_resistance * 150, 20, 16000)),
                filter_resonance=float(np.clip(ev.resonance_q / 15.0, 0.1, 30.0)),
                filter_type=filter_type,
                envelope_attack=float(np.clip(0.001 + ev.rhythm_impulse * 0.05, 0.001, 2.0)),
                envelope_decay=float(np.clip(0.01 + ev.harmonic_tension * 0.5, 0.01, 3.0)),
                envelope_sustain=float(np.clip(ev.amplitude_current / 5.0, 0.1, 1.0)),
                envelope_release=float(np.clip(0.05 + ev.rhythm_impulse * 0.5, 0.01, 5.0)),
                pan=float(np.clip((ev.spatial_field - 0.5) * 2, -1, 1)),
                lfo_rate=float(np.clip(ev.rhythm_impulse * 2, 0.1, 20)),
                lfo_depth=float(np.clip(ev.entropy_flux / 10, 0, 100)),
                lfo_target=lfo_target,
                delay_time=float(np.clip(ev.rhythm_impulse * 0.15, 0.01, 1.0)),
                delay_feedback=float(np.clip(ev.harmonic_tension * 0.6, 0, 0.9)),
                reverb_size=float(np.clip(ev.spatial_field, 0.1, 1.0)),
                reverb_damping=float(np.clip(ev.timbre_resistance / 100, 0.1, 0.9)),
                distortion=float(np.clip(ev.gate_power / 5, 0, 50)),
                bitcrush=int(np.clip(ev.timbre_resistance * 16 / 100, 4, 16))
            ))

        return voice_energies

    def compute_grid_stats(self, total_points: int) -> dict:
        theoretical_max = 2 ** 48
        point_density = total_points / theoretical_max

        return {
            "total_points": total_points,
            "point_density": round(point_density * 100, 8),
            "theoretical_max_points": theoretical_max,
            "virtual_wattage": round(point_density * 10000, 2),
            "generation_capacity_mwh": round(point_density * 500, 4),
            "sample_rate_equivalent": self.AUDIO_RATE,
            "system_status": "operational" if total_points > 0 else "idle"
        }


grid = VirtualPowerGrid()
