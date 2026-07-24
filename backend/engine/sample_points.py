import numpy as np
from typing import Generator, List
from dataclasses import dataclass
from enum import Enum


class ChaosSystem(str, Enum):
    LORENZ = "lorenz"
    ROSSLER = "rossler"
    AIZAWA = "aizawa"
    CHEN = "chen"
    HALVORSEN = "halvorsen"
    SPROTT = "sprott"


class FractalSource(str, Enum):
    MANDELBROT = "mandelbrot"
    JULIA = "julia"
    BURNING_SHIP = "burning_ship"
    NEWTON = "newton"


@dataclass
class SamplePoint:
    x: float
    y: float
    z: float
    velocity: float
    frequency_hz: float
    amplitude: float
    harmonic_ratio: float
    timbre_index: float
    phase: float
    spatial_angle: float
    entropy: float


class ChaosSampleEngine:

    def __init__(self):
        self._harmonic_basis = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0])
        self._prime_table = self._make_prime_table()

    def _make_prime_table(self, size: int = 65536) -> np.ndarray:
        sieve = np.ones(size, dtype=bool)
        sieve[:2] = False
        for i in range(2, int(size ** 0.5) + 1):
            if sieve[i]:
                sieve[i * i : size : i] = False
        return np.flatnonzero(sieve).astype(np.float64)

    def _points_to_samples_batch(
        self, states: np.ndarray, prev_states: np.ndarray
    ) -> List[SamplePoint]:
        n = len(states)
        x, y, z = states[:, 0], states[:, 1], states[:, 2]
        px, py, pz = prev_states[:, 0], prev_states[:, 1], prev_states[:, 2]

        velocities = np.sqrt((x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2)
        velocities = np.clip(velocities, 0, 100)

        radial = np.sqrt(x ** 2 + y ** 2 + z ** 2)
        theta = np.arctan2(y, x)
        phi = np.arccos(np.clip(z / (radial + 1e-10), -1, 1))
        noise = np.sin(x * 127.1 + np.cos(y * 311.7)) * 0.5

        freq_octaves = np.clip((z + 40) / 10, 0, 7)
        prime_idx = (np.abs(x * 7919 + y * 6271).astype(np.int64) * 7) % len(self._prime_table)
        prime_factor = self._prime_table[prime_idx] / self._prime_table[-1]
        frequency = np.clip(55.0 * (2 ** freq_octaves) * (0.5 + 0.5 * prime_factor), 20, 16000)

        amplitude = np.clip((np.sin(radial * 0.3) * 0.5 + 0.5) * (0.1 + 0.9 * np.abs(noise)), 0.01, 1.0)
        harmonic_idx = (np.abs(y * 997).astype(np.int64) * 3) % len(self._harmonic_basis)
        harmonic_ratio = self._harmonic_basis[harmonic_idx]
        timbre = np.clip((np.cos(y * 0.7 + z * 1.1) + 1) / 2, 0.0, 1.0)
        phase_shift = (theta + np.pi) / (2 * np.pi)
        spatial = phi / np.pi
        entropy = np.clip(np.abs(z) / (radial + 1e-10) * (np.abs(noise) + 0.5), 0, 10)

        out = np.zeros(n, dtype=[
            ('x', 'f8'), ('y', 'f8'), ('z', 'f8'),
            ('velocity', 'f8'), ('frequency_hz', 'f8'), ('amplitude', 'f8'),
            ('harmonic_ratio', 'f8'), ('timbre_index', 'f8'), ('phase', 'f8'),
            ('spatial_angle', 'f8'), ('entropy', 'f8')
        ])
        out['x'] = x
        out['y'] = y
        out['z'] = z
        out['velocity'] = velocities
        out['frequency_hz'] = frequency
        out['amplitude'] = amplitude
        out['harmonic_ratio'] = harmonic_ratio
        out['timbre_index'] = timbre
        out['phase'] = phase_shift % 1.0
        out['spatial_angle'] = spatial
        out['entropy'] = entropy

        return [
            SamplePoint(
                x=row[0], y=row[1], z=row[2],
                velocity=row[3], frequency_hz=row[4], amplitude=row[5],
                harmonic_ratio=row[6], timbre_index=row[7], phase=row[8],
                spatial_angle=row[9], entropy=row[10]
            )
            for row in out
        ]

    def _lorenz_batch(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, dt: float = 0.005,
                       s: float = 10.0, r: float = 28.0, b: float = 2.667) -> tuple:
        dx = s * (y - x) * dt
        dy = (x * (r - z) - y) * dt
        dz = (x * y - b * z) * dt
        return x + dx, y + dy, z + dz

    def _rossler_batch(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, dt: float = 0.01,
                        a: float = 0.2, b: float = 0.2, c: float = 5.7) -> tuple:
        dx = (-y - z) * dt
        dy = (x + a * y) * dt
        dz = (b + z * (x - c)) * dt
        return x + dx, y + dy, z + dz

    def _aizawa_batch(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, dt: float = 0.01) -> tuple:
        a, b, c, d, e, f = 0.95, 0.7, 0.6, 3.5, 0.25, 0.1
        dx = ((z - b) * x - d * y) * dt
        dy = (d * x + (z - b) * y) * dt
        dz = (c + a * z - z ** 3 / 3 - (x ** 2 + y ** 2) * (1 + e * z) + f * z * x ** 3) * dt
        return x + dx, y + dy, z + dz

    def _chen_batch(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, dt: float = 0.002) -> tuple:
        a, b, c = 35.0, 3.0, 28.0
        dx = a * (y - x) * dt
        dy = (x * (c - a - z) + c * y) * dt
        dz = (x * y - b * z) * dt
        return x + dx, y + dy, z + dz

    def _halvorsen_batch(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, dt: float = 0.005) -> tuple:
        a = 1.4
        dx = (-a * x - 4 * y - 4 * z - y * y) * dt
        dy = (-a * y - 4 * z - 4 * x - z * z) * dt
        dz = (-a * z - 4 * x - 4 * y - x * x) * dt
        return x + dx, y + dy, z + dz

    def _sprott_batch(self, x: np.ndarray, y: np.ndarray, z: np.ndarray, dt: float = 0.01,
                       variant: int = 0) -> tuple:
        variants = [
            lambda x, y, z: (y, -x + y * z, 1 - y * y),
            lambda x, y, z: (y * z, x - y, 1 - x * y),
            lambda x, y, z: (y * z, x - y, 1 - x * x),
            lambda x, y, z: (-y, x + z, x * z + 3 * y * y),
            lambda x, y, z: (y * z, x * x - y, 1 - 4 * x),
            lambda x, y, z: (y + z, -x + 0.5 * y, x * x - z),
        ]
        v = variants[variant % len(variants)]
        dx, dy, dz = v(x, y, z)
        return x + dx * dt, y + dy * dt, z + dz * dt

    def generate_batch_vectorized(
        self, system: ChaosSystem, count: int, seed: int = 42
    ) -> List[SamplePoint]:
        np.random.seed(seed + hash(system.value) % (2 ** 31))
        x = np.random.randn(count) * 0.1
        y = np.random.randn(count) * 0.1
        z = np.random.randn(count) * 0.1

        if system == ChaosSystem.LORENZ:
            x, y, z = x + 10.0, y + 10.0, z + 27.0

        step_funcs = {
            ChaosSystem.LORENZ: self._lorenz_batch,
            ChaosSystem.ROSSLER: self._rossler_batch,
            ChaosSystem.AIZAWA: self._aizawa_batch,
            ChaosSystem.CHEN: self._chen_batch,
            ChaosSystem.HALVORSEN: self._halvorsen_batch,
            ChaosSystem.SPROTT: lambda x, y, z: self._sprott_batch(x, y, z, variant=seed % 6),
        }
        step = step_funcs[system]

        for _ in range(3):
            x, y, z = step(x, y, z)

        prev_x = x - 0.01 * (y - x)
        prev_y = y - 0.01 * x
        prev_z = z - 0.01 * (x * y - z * 2.667)
        prev = np.column_stack([prev_x, prev_y, prev_z])
        curr = np.column_stack([x, y, z])

        return self._points_to_samples_batch(curr, prev)

    def generate_chaos_stream(
        self,
        system: ChaosSystem = ChaosSystem.LORENZ,
        count: int = 1_000_000,
        seed: int = 42
    ) -> Generator[SamplePoint, None, None]:
        np.random.seed(seed + hash(system.value) % (2 ** 31))
        state = np.random.randn(3) * 0.1
        if system == ChaosSystem.LORENZ:
            state = state + np.array([10.0, 10.0, 27.0])
        prev_state = state.copy()

        step_funcs = {
            ChaosSystem.LORENZ: lambda s: self._lorenz_step(s),
            ChaosSystem.ROSSLER: lambda s: self._rossler_step(s),
            ChaosSystem.AIZAWA: lambda s: self._aizawa_step(s),
            ChaosSystem.CHEN: lambda s: self._chen_step(s),
            ChaosSystem.HALVORSEN: lambda s: self._halvorsen_step(s),
            ChaosSystem.SPROTT: lambda s: self._sprott_step(s, seed % 6),
        }
        step = step_funcs[system]

        for i in range(burn_in := 10000):
            state = step(state)
            prev_state = state.copy()

        for i in range(count):
            state = step(state)
            yield self._point_to_sample(state, prev_state, i)
            prev_state = state.copy()

    def _lorenz_step(self, state: np.ndarray, s: float = 10.0, r: float = 28.0, b: float = 2.667) -> np.ndarray:
        x, y, z = state
        dt = 0.005
        dx = s * (y - x) * dt
        dy = (x * (r - z) - y) * dt
        dz = (x * y - b * z) * dt
        return np.array([x + dx, y + dy, z + dz])

    def _rossler_step(self, state: np.ndarray, a: float = 0.2, b: float = 0.2, c: float = 5.7) -> np.ndarray:
        x, y, z = state
        dt = 0.01
        dx = (-y - z) * dt
        dy = (x + a * y) * dt
        dz = (b + z * (x - c)) * dt
        return np.array([x + dx, y + dy, z + dz])

    def _aizawa_step(self, state: np.ndarray) -> np.ndarray:
        x, y, z = state
        a, b, c, d, e, f = 0.95, 0.7, 0.6, 3.5, 0.25, 0.1
        dt = 0.01
        dx = ((z - b) * x - d * y) * dt
        dy = (d * x + (z - b) * y) * dt
        dz = (c + a * z - z ** 3 / 3 - (x ** 2 + y ** 2) * (1 + e * z) + f * z * x ** 3) * dt
        return np.array([x + dx, y + dy, z + dz])

    def _chen_step(self, state: np.ndarray) -> np.ndarray:
        x, y, z = state
        a, b, c = 35.0, 3.0, 28.0
        dt = 0.002
        dx = a * (y - x) * dt
        dy = (x * (c - a - z) + c * y) * dt
        dz = (x * y - b * z) * dt
        return np.array([x + dx, y + dy, z + dz])

    def _halvorsen_step(self, state: np.ndarray) -> np.ndarray:
        x, y, z = state
        a = 1.4
        dt = 0.005
        dx = (-a * x - 4 * y - 4 * z - y * y) * dt
        dy = (-a * y - 4 * z - 4 * x - z * z) * dt
        dz = (-a * z - 4 * x - 4 * y - x * x) * dt
        return np.array([x + dx, y + dy, z + dz])

    def _sprott_step(self, state: np.ndarray, variant: int = 0) -> np.ndarray:
        x, y, z = state
        dt = 0.01
        variants = [
            lambda x, y, z: np.array([y, -x + y * z, 1 - y * y]),
            lambda x, y, z: np.array([y * z, x - y, 1 - x * y]),
            lambda x, y, z: np.array([y * z, x - y, 1 - x * x]),
            lambda x, y, z: np.array([-y, x + z, x * z + 3 * y * y]),
            lambda x, y, z: np.array([y * z, x * x - y, 1 - 4 * x]),
            lambda x, y, z: np.array([y + z, -x + 0.5 * y, x * x - z]),
        ]
        v = variants[variant % len(variants)]
        d = v(x, y, z)
        return np.array([x + d[0] * dt, y + d[1] * dt, z + d[2] * dt])

    def _mandelbrot_point(self, cx: float, cy: float, max_iter: int = 200) -> tuple:
        x, y = 0.0, 0.0
        for n in range(max_iter):
            x2, y2 = x * x, y * y
            if x2 + y2 > 4.0:
                smooth = n + 1 - np.log2(np.log(x2 + y2) / 2)
                return smooth, np.arctan2(y, x), np.sqrt(x2 + y2)
            y = 2 * x * y + cy
            x = x2 - y2 + cx
        return float(max_iter), np.arctan2(y, x), np.sqrt(x * x + y * y)

    def _point_to_sample(self, state: np.ndarray, prev_state: np.ndarray, index: int) -> SamplePoint:
        vel = np.linalg.norm(state - prev_state)
        radial = np.linalg.norm(state)
        theta = np.arctan2(state[1], state[0])
        phi = np.arccos(state[2] / (radial + 1e-10))
        noise = np.sin(state[0] * 127.1 + np.cos(state[1] * 311.7)) * 0.5

        freq_base = 55.0
        freq_octaves = (state[2] + 40) / 10
        prime_idx = abs(int(state[0] * 7919 + state[1] * 6271)) % len(self._prime_table)
        prime_factor = float(self._prime_table[prime_idx]) / float(self._prime_table[-1])
        frequency = freq_base * (2 ** np.clip(freq_octaves, 0, 7)) * (0.5 + 0.5 * prime_factor)

        amplitude = np.clip((np.sin(radial * 0.3) * 0.5 + 0.5) * (0.1 + 0.9 * np.abs(noise)), 0.01, 1.0)
        harmonic_idx = abs(int(state[1] * 997)) % len(self._harmonic_basis)
        harmonic_ratio = self._harmonic_basis[harmonic_idx]
        timbre = np.clip((np.cos(state[1] * 0.7 + state[2] * 1.1) + 1) / 2, 0.0, 1.0)
        phase_shift = (theta + np.pi) / (2 * np.pi)
        spatial = phi / np.pi
        entropy = (np.abs(state[2]) / (radial + 1e-10)) * (np.abs(noise) + 0.5)

        return SamplePoint(
            x=float(state[0]), y=float(state[1]), z=float(state[2]),
            velocity=float(np.clip(vel, 0, 100)),
            frequency_hz=float(np.clip(frequency, 20, 16000)),
            amplitude=float(amplitude),
            harmonic_ratio=float(harmonic_ratio),
            timbre_index=float(np.clip(timbre, 0, 1)),
            phase=float(phase_shift % 1.0),
            spatial_angle=float(spatial),
            entropy=float(np.clip(entropy, 0, 10))
        )

    def generate_fractal_stream(
        self,
        source: FractalSource = FractalSource.MANDELBROT,
        count: int = 1_000_000,
        seed: int = 42
    ) -> Generator[SamplePoint, None, None]:
        np.random.seed(seed + hash(source.value) % (2 ** 31))

        if source == FractalSource.MANDELBROT:
            r_max = 2.0
        elif source == FractalSource.JULIA:
            r_max = 1.5
        elif source == FractalSource.BURNING_SHIP:
            r_max = 2.2
        else:
            r_max = 2.0

        for i in range(count):
            cx = np.random.uniform(-r_max, r_max)
            cy = np.random.uniform(-r_max, r_max)
            if source == FractalSource.JULIA:
                julia_c = complex(-0.7269, 0.1889)
            else:
                julia_c = None

            depth, angle, radius = self._mandelbrot_point(cx, cy)
            state = np.array([cx * 10, cy * 10, depth / 10.0])
            prev_state = np.array([cx * 10 + 0.01, cy * 10 + 0.01, depth / 10.0])
            yield self._point_to_sample(state, prev_state, i)

    def generate_hybrid_stream(
        self,
        count: int = 10_000_000,
        seed: int = 42
    ) -> Generator[SamplePoint, None, None]:
        systems = list(ChaosSystem)
        fractal_sources = list(FractalSource)
        np.random.seed(seed)

        chaos_generators = {}
        for sys in systems:
            chaos_generators[sys] = self.generate_chaos_stream(sys, count // len(systems), seed + hash(sys.value) % 10000)

        fractal_generators = {}
        for src in fractal_sources:
            fractal_generators[src] = self.generate_fractal_stream(src, count // len(fractal_sources), seed + hash(src.value) % 20000 + 10000)

        all_generators = list(chaos_generators.values()) + list(fractal_generators.values())
        n_generators = len(all_generators)

        for i in range(count):
            try:
                point = next(all_generators[i % n_generators])
                yield point
            except StopIteration:
                pass

    def generate_high_density_batch(
        self,
        target_count: int = 100_000_000,
        batch_size: int = 1_000_000,
        seed: int = 42
    ) -> Generator[List[SamplePoint], None, None]:
        total = 0
        cycle = 0
        while total < target_count:
            batch = []
            chaos_sys = list(ChaosSystem)[cycle % len(ChaosSystem)]
            gen = self.generate_chaos_stream(chaos_sys, batch_size, seed + cycle * 1000)
            for point in gen:
                batch.append(point)
            yield batch
            total += len(batch)
            cycle += 1


engine = ChaosSampleEngine()
