import math

from anasim.core.utils import clamp_finite


class AirwaySensor:
    """Airway pressure, flow, and volume as the ventilator display shows them.

    Two first-order lags fit the roughly 70 ms response in Dräger Primus
    recordings. They preserve area, so flow integrates to delivered volume.
    """

    def __init__(self, tau_s: float = 0.02):
        if isinstance(tau_s, bool) or not math.isfinite(tau_s) or tau_s <= 0.0:
            raise ValueError("AirwaySensor tau_s must be finite and greater than zero")
        self.tau_s = float(tau_s)
        self._last_key = (-1.0, -1.0)
        self._last_z = 0.0
        self._last_decay = 1.0
        self.seed(0.0, 0.0, 0.0)

    def seed(self, paw: float, flow: float, volume: float) -> None:
        if not (math.isfinite(paw) and math.isfinite(flow) and math.isfinite(volume)):
            return
        self._stage1 = [paw, flow, volume]
        self._stage2 = [paw, flow, volume]

    @property
    def reading(self) -> tuple[float, float, float]:
        paw, flow, volume = self._stage2
        return paw, flow, volume

    def step(self, dt: float, paw: float, volume: float, volume_change: float) -> tuple[float, float, float]:
        """Filter pressure, interval-mean flow, and a volume ramp with the same gas movement."""
        if (
            not math.isfinite(dt)
            or dt <= 0.0
            or not (math.isfinite(paw) and math.isfinite(volume) and math.isfinite(volume_change))
        ):
            return self.reading
        tau_s = self.tau_s
        key = (dt, tau_s)
        if key != self._last_key:
            self._last_key = key
            self._last_z = dt / tau_s
            self._last_decay = math.exp(-self._last_z)
        z = self._last_z
        decay = self._last_decay
        flow = 60.0 * volume_change / dt
        s1 = self._stage1
        s2 = self._stage2
        f0 = s1[0] - paw
        s1[0] = paw + f0 * decay
        s2[0] = paw + (s2[0] - paw + z * f0) * decay
        f1 = s1[1] - flow
        s1[1] = flow + f1 * decay
        s2[1] = flow + (s2[1] - flow + z * f1) * decay
        # Filter the volume ramp exactly from the interval-mean flow.
        first, second = s1[2], s2[2]
        start, slope = volume - volume_change, volume_change / dt
        ramp = slope * tau_s
        diff = first - start + ramp
        s1[2] = volume - ramp + diff * decay
        s2[2] = volume - 2.0 * ramp + (second - start + 2.0 * ramp + z * diff) * decay
        return s2[0], s2[1], s2[2]

    def step_batch(
        self,
        samples: list[tuple[float, float, float, float, float]],
        *,
        sealed: bool,
        seal_scale: float,
        kept: float,
        substeps: int,
        substep_dt: float,
    ) -> tuple[tuple[float, float, float], list[tuple[float, float, float]]]:
        """Filter a batch of ventilator samples and resample onto waveform substeps."""
        seal_scale = clamp_finite(seal_scale, 0.0, 1.0, 0.0)
        kept = clamp_finite(kept, 0.0, 1.0, 0.0)
        if not math.isfinite(substep_dt) or substep_dt <= 0.0:
            substep_dt = 1.0
        waves: list[tuple[float, float, float]] = []
        if not samples and substeps > 0:
            airway_wave = self.reading
            for _ in range(substeps):
                airway_wave = self.step(substep_dt, 0.0, 0.0, 0.0)
                waves.append(airway_wave)
            return airway_wave, waves
        _inf = math.inf
        _exp = math.exp
        tau_s = self.tau_s
        last_dt, last_tau = self._last_key
        z = self._last_z
        decay = self._last_decay
        s1_0, s1_1, s1_2 = self._stage1
        s2_0, s2_1, s2_2 = self._stage2
        elapsed = 0.0
        next_t = substep_dt - 1e-9
        max_hold = substeps - 1 if substeps > 1 else 0
        waves_append = waves.append
        for duration, change, sample_paw, _, sample_volume in samples:
            paw = sample_paw * seal_scale if sealed else 0.0
            volume = sample_volume * kept
            volume_change = change * kept
            if (
                0.0 < duration < _inf
                and -_inf < paw < _inf
                and -_inf < volume < _inf
                and -_inf < volume_change < _inf
            ):
                if duration != last_dt or tau_s != last_tau:
                    last_dt = duration
                    last_tau = tau_s
                    z = duration / tau_s
                    decay = _exp(-z)
                flow = 60.0 * volume_change / duration
                f0 = s1_0 - paw
                s1_0 = paw + f0 * decay
                s2_0 = paw + (s2_0 - paw + z * f0) * decay
                f1 = s1_1 - flow
                s1_1 = flow + f1 * decay
                s2_1 = flow + (s2_1 - flow + z * f1) * decay
                start = volume - volume_change
                ramp = (volume_change / duration) * tau_s
                diff = s1_2 - start + ramp
                s1_2 = volume - ramp + diff * decay
                s2_2 = volume - 2.0 * ramp + (s2_2 - start + 2.0 * ramp + z * diff) * decay
                elapsed += duration
                if max_hold > 0 and elapsed >= next_t:
                    emitted = (s2_0, s2_1, s2_2)
                    while len(waves) < max_hold and elapsed >= next_t:
                        waves_append(emitted)
                        next_t = (len(waves) + 1) * substep_dt - 1e-9
        self._last_key = (last_dt, last_tau)
        self._last_z = z
        self._last_decay = decay
        s1 = self._stage1
        s2 = self._stage2
        s1[0], s1[1], s1[2] = s1_0, s1_1, s1_2
        s2[0], s2[1], s2[2] = s2_0, s2_1, s2_2
        airway_wave = (s2_0, s2_1, s2_2)
        rem = substeps - len(waves)
        if rem > 0:
            waves.extend([airway_wave] * rem)
        return airway_wave, waves
