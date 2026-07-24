import numpy as np
from typing import List
from enum import Enum


class MusicTheoryEngine:

    SCALE_INTERVALS = {
        "major":         [0, 2, 4, 5, 7, 9, 11],
        "natural_minor": [0, 2, 3, 5, 7, 8, 10],
        "harmonic_minor":[0, 2, 3, 5, 7, 8, 11],
        "melodic_minor": [0, 2, 3, 5, 7, 9, 11],
        "dorian":        [0, 2, 3, 5, 7, 9, 10],
        "phrygian":      [0, 1, 3, 5, 7, 8, 10],
        "lydian":        [0, 2, 4, 6, 7, 9, 11],
        "mixolydian":    [0, 2, 4, 5, 7, 9, 10],
        "locrian":       [0, 1, 3, 5, 6, 8, 10],
        "pentatonic":    [0, 2, 4, 7, 9],
        "blues":         [0, 3, 5, 6, 7, 10],
        "chromatic":     list(range(12)),
        "whole_tone":    [0, 2, 4, 6, 8, 10],
        "japanese":      [0, 2, 5, 7, 9],
        "indian":        [0, 2, 4, 5, 7, 8, 11],
    }

    INTERVAL_RATIOS = np.array([
        1.0, 16/15, 9/8, 6/5, 5/4, 4/3, 45/32,
        3/2, 8/5, 5/3, 16/9, 15/8, 2.0
    ])

    CHORD_SEMITONES = {
        0: [0, 4, 7],        1: [0, 3, 7],        2: [0, 3, 6],
        3: [0, 4, 8],        4: [0, 2, 7],        5: [0, 5, 7],
        6: [0, 4, 7, 10],    7: [0, 4, 7, 11],    8: [0, 3, 7, 10],
        9: [0, 3, 6, 9],     10: [0, 3, 6, 10],   11: [0, 4, 7, 11, 14],
        12: [0, 3, 7, 10, 14], 13: [0, 4, 7, 10, 14], 14: [0, 4, 7, 14],
        15: [0, 4, 7, 9],    16: [0, 3, 7, 9],
    }

    PROGRESSIONS = np.array([
        [0, 5, 3, 4], [0, 3, 4, 0], [0, 4, 5, 4],
        [0, 3, 0, 4], [0, 4, 0, 5], [0, 3, 5, 4],
        [0, 5, 0, 4], [0, 4, 5, 0], [0, 5, 3, 0],
    ])

    BASE_PITCHES = np.array([65.41, 98.00, 130.81, 174.61, 220.0, 261.63, 329.63, 392.0, 440.0, 523.25, 659.25], dtype=np.float32)

    def __init__(self):
        self.chord_arrays = {}
        for cid, semitones in self.CHORD_SEMITONES.items():
            ratios = 2.0 ** (np.array(semitones, dtype=np.float32) / 12.0)
            self.chord_arrays[cid] = ratios

    def generate_theory_points(self, total_count: int, seed: int = 42) -> np.ndarray:
        rng = np.random.RandomState(seed)
        n_interval = int(total_count * 0.25)
        n_chord = int(total_count * 0.25)
        n_scale = int(total_count * 0.30)
        n_rhythm = int(total_count * 0.20)

        pieces = []
        pieces.append(self._gen_intervals(n_interval, rng))
        pieces.append(self._gen_chords(n_chord, rng))
        pieces.append(self._gen_scale(n_scale, rng))
        pieces.append(self._gen_rhythm(n_rhythm, rng))

        result = np.vstack(pieces).astype(np.float32)
        result = result[rng.permutation(len(result))]
        return result[:total_count]

    def _gen_intervals(self, count: int, rng: np.random.RandomState) -> np.ndarray:
        out = np.zeros((count, 11), dtype=np.float32)
        roots = self.BASE_PITCHES[rng.randint(0, len(self.BASE_PITCHES), count)]
        r1_idx = rng.randint(0, 13, count)
        r2_idx = rng.randint(0, 13, count)
        r1 = self.INTERVAL_RATIOS[r1_idx]
        r2 = self.INTERVAL_RATIOS[r2_idx]
        f0 = roots
        f1 = roots * r1
        f2 = roots * r1 * r2
        out[:, 0] = f0
        out[:, 1] = f1
        out[:, 2] = f2
        out[:, 3] = np.clip(np.abs(f0 * (r1 - 1)) * 0.1, 0, 100)
        out[:, 4] = np.clip(f2, 20, 16000)
        out[:, 5] = np.clip(0.3 + 0.7 * (r1_idx / 13), 0.01, 1.0)
        out[:, 6] = np.clip(0.5 + 0.5 * (r1 % 2), 0.1, 5.0)
        out[:, 7] = rng.uniform(0.2, 0.9, count)
        out[:, 8] = (f0 / 880.0) % 1.0
        out[:, 9] = np.clip(0.5 + 0.5 * np.cos(f0 * 0.005), 0, 1)
        out[:, 10] = np.clip(np.abs(np.log2(r1 * r2 + 1e-10)) * 0.5, 0, 10)
        return out

    def _gen_chords(self, count: int, rng: np.random.RandomState) -> np.ndarray:
        out = np.zeros((count * 4, 11), dtype=np.float32)
        roots = self.BASE_PITCHES[rng.randint(0, len(self.BASE_PITCHES), count)]
        prog_idx = rng.randint(0, len(self.PROGRESSIONS), count)
        chord_ids = rng.randint(0, len(self.CHORD_SEMITONES), (count, 4))

        for bi in range(4):
            row_slice = slice(bi * count, (bi + 1) * count)
            degree = self.PROGRESSIONS[prog_idx, bi]
            base_freqs = roots * (2.0 ** (degree.astype(np.float32) / 6.0))

            for ci in range(3):
                cid_vals = chord_ids[:, bi]
                for cid, semitone_arr in self.chord_arrays.items():
                    mask = cid_vals == cid
                    if not mask.any():
                        continue
                    freq = base_freqs[mask] * np.float32(semitone_arr[ci % len(semitone_arr)])
                    if ci == 0:
                        out[row_slice, 0][mask] = freq
                    elif ci == 1:
                        out[row_slice, 1][mask] = freq
                    elif ci == 2:
                        out[row_slice, 2][mask] = freq

            n_notes = np.array([len(self.CHORD_SEMITONES.get(cid, [0, 0, 0])) for cid in chord_ids[:, bi]], dtype=np.float32)
            out[row_slice, 3] = np.clip(degree.astype(np.float32) * 12.0, 0, 100)
            out[row_slice, 4] = np.clip(base_freqs * 2, 20, 16000)
            out[row_slice, 5] = np.clip(0.3 + 0.7 * degree / 6.0, 0.01, 1.0)
            out[row_slice, 6] = 0.3 + 0.7 * (n_notes / 5.0)
            out[row_slice, 7] = rng.uniform(0.1, 0.9, count)
            out[row_slice, 8] = bi / 4.0
            out[row_slice, 9] = 0.5 + 0.5 * np.cos(degree * np.pi / 6)
            out[row_slice, 10] = np.clip(n_notes * 1.0, 0, 10)

        return out

    def _gen_scale(self, count: int, rng: np.random.RandomState) -> np.ndarray:
        scale_names = list(self.SCALE_INTERVALS.keys())
        out = np.zeros((count * 8, 11), dtype=np.float32)
        s_idx = rng.randint(0, len(scale_names), count)
        roots = self.BASE_PITCHES[rng.randint(0, len(self.BASE_PITCHES), count)]

        for i in range(count):
            scale_intervals = np.array(self.SCALE_INTERVALS[scale_names[s_idx[i]]])
            n_notes = len(scale_intervals)
            degrees = scale_intervals[rng.randint(0, n_notes, 8)]
            octaves = (2.0 ** rng.randint(0, 4, 8)).astype(np.float32)
            base = roots[i] * (2.0 ** (degrees.astype(np.float32) / 12.0))
            freqs = base * octaves

            row_start = i * 8
            out[row_start:row_start+8, 0] = freqs
            out[row_start:row_start+8, 1] = freqs * 1.5
            out[row_start:row_start+8, 2] = freqs * 2.0
            out[row_start:row_start+8, 3] = np.clip(np.abs(degrees) * 8.0, 0, 100)
            out[row_start:row_start+8, 4] = np.clip(freqs, 20, 16000)
            out[row_start:row_start+8, 5] = np.clip(0.4 + 0.6 * (np.arange(8) / 8), 0.01, 1.0)
            out[row_start:row_start+8, 6] = 0.3 + 0.7 * (n_notes / 12.0)
            out[row_start:row_start+8, 7] = rng.uniform(0.1, 0.9, 8)
            out[row_start:row_start+8, 8] = np.arange(8) / 8.0
            out[row_start:row_start+8, 9] = 0.5 + 0.5 * np.cos(degrees * np.pi / 6)
            out[row_start:row_start+8, 10] = np.clip(n_notes / 3.0, 0, 10)

        return out

    def _gen_rhythm(self, count: int, rng: np.random.RandomState) -> np.ndarray:
        patterns = [
            [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
            [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0],
            [1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],
            [1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0],
            [1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0],
            [1, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1],
        ]
        accents = [1.0, 0.6, 0.5, 0.4, 0.7, 0.5, 0.45, 0.35,
                   0.6, 0.4, 0.35, 0.3, 0.55, 0.4, 0.35, 0.3]
        accents = np.array(accents, dtype=np.float32)
        patterns_arr = np.array(patterns, dtype=np.float32)

        out = np.zeros((count * 16, 11), dtype=np.float32)
        roots = self.BASE_PITCHES[rng.randint(0, len(self.BASE_PITCHES), count)]
        p_idx = rng.randint(0, len(patterns), count)

        for i in range(count):
            vel = patterns_arr[p_idx[i]] * accents
            base = roots[i]
            row_start = i * 16

            out[row_start:row_start+16, 0] = np.where(vel > 0, base, base * 0.5)
            out[row_start:row_start+16, 1] = np.where(vel > 0, base * 2 * vel, base)
            out[row_start:row_start+16, 2] = base * 4 * vel * vel
            out[row_start:row_start+16, 3] = np.clip(vel * 50, 0, 100)
            out[row_start:row_start+16, 4] = np.clip(base * (1 + vel), 20, 16000)
            out[row_start:row_start+16, 5] = np.clip(vel * 0.8 + 0.1, 0.01, 1.0)
            out[row_start:row_start+16, 6] = 0.3 + 0.7 * vel
            out[row_start:row_start+16, 7] = 0.2 + 0.8 * vel * vel
            out[row_start:row_start+16, 8] = np.arange(16) / 16.0
            out[row_start:row_start+16, 9] = 0.5 + 0.5 * vel
            out[row_start:row_start+16, 10] = np.clip(3.0 * vel, 0, 10)

        return out
