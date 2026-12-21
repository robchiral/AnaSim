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
        s1_0, s1_1, s1_2 = self._stage1
        s2_0, s2_1, s2_2 = self._stage2
        tau_s = self.tau_s
        last_dt, last_tau = self._last_key
        z = self._last_z
        decay = self._last_decay
        _exp = math.exp
        _inf = math.inf
        seal_scale = clamp_finite(seal_scale, 0.0, 1.0, 0.0)
        kept = clamp_finite(kept, 0.0, 1.0, 0.0)
        if not math.isfinite(substep_dt) or substep_dt <= 0.0:
            substep_dt = 1.0
        airway_wave = (s2_0, s2_1, s2_2)
        waves: list[tuple[float, float, float]] = []
        waves_append = waves.append
        elapsed = 0.0
        next_t = substep_dt - 1e-9
        max_hold = max(0, substeps - 1)
        if not samples and substeps > 0:
            if substep_dt != last_dt or tau_s != last_tau:
                last_dt = substep_dt
                last_tau = tau_s
                z = substep_dt / tau_s
                decay = _exp(-z)
            for _ in range(substeps):
                f0 = s1_0
                s1_0 = f0 * decay
                s2_0 = (s2_0 + z * f0) * decay
                f1 = s1_1
                s1_1 = f1 * decay
                s2_1 = (s2_1 + z * f1) * decay
                f2 = s1_2
                s1_2 = f2 * decay
                s2_2 = (s2_2 + z * f2) * decay
                airway_wave = (s2_0, s2_1, s2_2)
                waves_append(airway_wave)
            self._stage1[0], self._stage1[1], self._stage1[2] = s1_0, s1_1, s1_2
            self._stage2[0], self._stage2[1], self._stage2[2] = s2_0, s2_1, s2_2
            self._last_key = (last_dt, last_tau)
            self._last_z = z
            self._last_decay = decay
            return airway_wave, waves
        if tau_s != last_tau:
            last_tau = tau_s
            last_dt = -1.0
        inv_dur = 1.0 / last_dt if last_dt > 0.0 else 0.0
        for duration, change, sample_paw, _, sample_volume in samples:
            paw = sample_paw * seal_scale if sealed else 0.0
            volume = sample_volume * kept
            volume_change = change * kept
            if 0.0 < duration < _inf and -_inf < paw < _inf and -_inf < volume < _inf and -_inf < volume_change < _inf:
                if duration != last_dt:
                    last_dt = duration
                    inv_dur = 1.0 / duration
                    z = duration / tau_s
                    decay = _exp(-z)
                slope = volume_change * inv_dur
                flow = 60.0 * slope
                f0 = s1_0 - paw
                s1_0 = paw + f0 * decay
                s2_0 = paw + (s2_0 - paw + z * f0) * decay
                f1 = s1_1 - flow
                s1_1 = flow + f1 * decay
                s2_1 = flow + (s2_1 - flow + z * f1) * decay
                start = volume - volume_change
                ramp = slope * tau_s
                diff = s1_2 - start + ramp
                s1_2 = volume - ramp + diff * decay
                s2_2 = volume - 2.0 * ramp + (s2_2 - start + 2.0 * ramp + z * diff) * decay
                elapsed += duration
                if max_hold > 0 and elapsed >= next_t:
                    emitted = (s2_0, s2_1, s2_2)
                    while len(waves) < max_hold and elapsed >= next_t:
                        waves_append(emitted)
                        next_t = (len(waves) + 1) * substep_dt - 1e-9
        airway_wave = (s2_0, s2_1, s2_2)
        self._stage1[0], self._stage1[1], self._stage1[2] = s1_0, s1_1, s1_2
        self._stage2[0], self._stage2[1], self._stage2[2] = s2_0, s2_1, s2_2
        self._last_key = (last_dt, last_tau)
        self._last_z = z
        self._last_decay = decay
        rem = substeps - len(waves)
        if rem > 0:
            waves.extend([airway_wave] * rem)
        return airway_wave, waves
