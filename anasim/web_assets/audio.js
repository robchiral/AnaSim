// Optional monitor tones, driven by the displayed pleth and alarm flags.
import { activeAlarmSignatures, HIGH_PRIORITY_ALARMS } from "./alarms.js";
import { $, minutesSeconds, setText } from "./display.js";

const PULSE_GAP_S = 0.25;
// IEC 60601-1-8 bursts: high priority is 3 + 2 pulses twice (10 pulses), medium is 3 pulses.
const HIGH_PRIORITY_BURST = [0, 0.18, 0.36, 0.72, 0.9, 1.5, 1.68, 1.86, 2.22, 2.4];
const HIGH_PRIORITY_PULSE_S = 0.1;
const HIGH_PRIORITY_REPEAT_S = 6;
const MEDIUM_PRIORITY_BURST = [0, 0.32, 0.64];
const MEDIUM_PRIORITY_PULSE_S = 0.15;
const ALARM_REPEAT_S = 5;
// Alarm pulses carry harmonics (relative to the fundamental) so they are easier to localize.
const ALARM_HARMONICS = [0, 1, 0.6, 0.4, 0.3];
const SILENCE_MS = 120_000;
const STALE_MS = 1000;

export class MonitorAudio {
  constructor() {
    this.toggle = $("sound-toggle");
    this.silence = $("alarm-silence");
    this.countdown = $("alarm-countdown");
    this.status = $("sound-status");
    this.banner = $("alarm-banner");
    this.sliders = { pulse: $("pulse-volume"), alarm: $("alarm-volume") };
    this.outputs = { pulse: $("pulse-volume-value"), alarm: $("alarm-volume-value") };
    this.enabled = false;
    this.context = null;
    this.channels = {};
    this.notes = new Map();
    this.timer = null;
    this.silenceTimer = null;
    this.resetSession();

    this.toggle.disabled = !globalThis.AudioContext;
    if (this.toggle.disabled) this.toggle.title = "Sound is unavailable in this browser.";
    this.toggle.onclick = () => this.setEnabled(!this.enabled);
    this.silence.onclick = () => {
      if (this.silencedUntil > performance.now()) {
        this.silencedUntil = 0;
        this.silencedAlarms.clear();
      } else {
        this.silencedUntil = performance.now() + SILENCE_MS;
        this.silencedAlarms = this.alarmSignatures(this.snapshot);
      }
      this.stopNotes("alarm");
      this.nextAlarm = 0;
      this.lastAlarmHighPriority = false;
      this.refresh();
    };
    for (const [name, slider] of Object.entries(this.sliders)) {
      slider.oninput = () => {
        this.outputs[name].textContent = `${slider.value}%`;
        this.setVolume(name);
        if (Number(slider.value) === 0) this.stopNotes(name);
        this.refresh();
      };
    }
    document.addEventListener("visibilitychange", () => this.stopPlayback());
    window.addEventListener("pagehide", () => this.stopPlayback());
  }

  async setEnabled(enabled) {
    this.enabled = enabled;
    this.status.hidden = true;
    this.syncControls();
    if (!enabled) {
      clearInterval(this.timer);
      this.timer = null;
      this.stopNotes();
      this.syncSilenceTimer();
      return;
    }
    try {
      // Create and resume within the sound button's user gesture.
      if (!this.context) {
        this.context = new AudioContext();
        for (const name of Object.keys(this.sliders)) {
          this.channels[name] = this.context.createGain();
          this.channels[name].connect(this.context.destination);
          this.setVolume(name);
        }
        this.context.onstatechange = () => {
          if (this.context.state !== "running") this.stopPlayback();
        };
      }
      await this.context.resume();
      if (!this.enabled) return;
      this.clearSilenceTimer();
      this.nextAlarm = 0;
      this.lastAlarmHighPriority = false;
      this.refresh();
    } catch {
      this.enabled = false;
      clearInterval(this.timer);
      this.timer = null;
      this.stopNotes();
      this.status.textContent = "Sound could not start. Try enabling sound again.";
      this.status.hidden = false;
      this.syncControls();
      this.syncSilenceTimer();
    }
  }

  alarmSignatures(snap) {
    if (!snap) return new Map();
    return activeAlarmSignatures(snap.alarms, { controls: snap.controls, vitals: snap.vitals });
  }

  clearSilenceTimer() {
    if (this.silenceTimer !== null) {
      clearTimeout(this.silenceTimer);
      this.silenceTimer = null;
    }
  }

  syncPollingTimer(wallNow, sigs) {
    const needPoll = this.enabled && (
      this.notes.size > 0
      || wallNow < this.silencedUntil
      || (this.playing(wallNow) && sigs !== null && sigs.size > 0)
    );
    if (needPoll) {
      if (this.timer === null) this.timer = setInterval(() => this.refresh(), 100);
    } else if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }
  }

  syncSilenceTimer(wallNow = performance.now()) {
    this.clearSilenceTimer();
    if (this.timer !== null || this.silencedUntil <= wallNow) return;
    this.silenceTimer = setTimeout(() => {
      this.silenceTimer = null;
      this.refresh();
    }, Math.max(0, Math.ceil(this.silencedUntil - wallNow)));
    if (typeof this.silenceTimer?.unref === "function") this.silenceTimer.unref();
  }

  setVolume(name) {
    if (this.context) {
      this.channels[name].gain.setValueAtTime((Number(this.sliders[name].value) / 100) ** 2, this.context.currentTime);
    }
  }

  resetSession(sampleInterval) {
    this.sampleInterval = sampleInterval;
    this.silencedUntil = 0;
    this.silencedAlarms = new Map();
    this.clearSilenceTimer();
    this.stopPlayback();
  }

  stopPlayback() {
    this.snapshot = null;
    this.previous = null;
    this.peak = 0;
    this.rising = false;
    this.lastSampleTime = -Infinity;
    this.lastPulse = -Infinity;
    this.nextAlarm = 0;
    this.lastAlarmHighPriority = false;
    if (this.timer !== null) {
      clearInterval(this.timer);
      this.timer = null;
    }
    this.stopNotes();
    this.syncControls();
  }

  update(snap) {
    const previousTime = this.snapshot?.time;
    const wallNow = performance.now();
    this.snapshot = snap;
    this.receivedAt = wallNow;
    this.refresh(wallNow);
    if (!this.playing(wallNow) || snap.vitals.spo2 === null) {
      this.previous = null;
      this.peak = 0;
      this.rising = false;
      this.lastSampleTime = snap.time;
      this.stopNotes("pulse");
      return;
    }

    const values = snap.waves.pleth;
    let pulse = false;
    for (let i = 0; i < values.length; i++) {
      const time = snap.time - (values.length - 1 - i) * this.sampleInterval;
      // Replayed sweeps and delayed batches must not produce old pulse tones.
      if (previousTime === undefined || time <= this.lastSampleTime + 1e-6 ||
          time < snap.time - STALE_MS / 1000 * snap.speed) continue;
      const value = values[i];
      if (!Number.isFinite(value)) {
        this.previous = null;
        this.rising = false;
        this.lastSampleTime = time;
        continue;
      }
      if (time - this.lastSampleTime > this.sampleInterval * 1.5) this.previous = null;
      // The trough must be below the dicrotic notch before another upstroke counts.
      if (this.previous !== null && value > this.previous && !this.rising && this.previous < this.peak * 0.35) {
        pulse = true;
        this.peak = value;
      }
      this.rising = this.previous !== null && value > this.previous;
      this.peak = Math.max(this.peak, value);
      this.previous = value;
      this.lastSampleTime = time;
    }
    const now = this.context.currentTime;
    if (pulse && Number(this.sliders.pulse.value) > 0 && now - this.lastPulse >= PULSE_GAP_S) {
      const saturation = Math.min(100, Math.max(50, snap.vitals.spo2));
      this.tone("pulse", 450 * 2 ** ((saturation - 90) / 30), now, 0.12);
      this.lastPulse = now;
    }
  }

  playing(now = performance.now()) {
    return this.enabled && this.context?.state === "running" && !document.hidden &&
      this.snapshot?.running && !this.snapshot.ended && now - this.receivedAt < STALE_MS;
  }

  refresh(wallNow = performance.now()) {
    if (!this.enabled && this.silencedUntil === 0) {
      if (this.notes.size > 0) this.stopNotes();
      if (this.timer !== null) {
        clearInterval(this.timer);
        this.timer = null;
      }
      if (this.silencedAlarms.size > 0) this.silencedAlarms.clear();
      if (this.silenceTimer !== null) this.clearSilenceTimer();
      this.nextAlarm = 0;
      this.lastAlarmHighPriority = false;
      const snap = this.snapshot;
      const mayHaveAlarm = Boolean(
        snap?.running
        && !snap.ended
        && wallNow - this.receivedAt < STALE_MS
        && (snap.controls?.o2_connected === false || (snap.alarms && Object.keys(snap.alarms).length > 0)),
      );
      this.syncControls(wallNow, mayHaveAlarm ? null : new Map());
      return;
    }
    const sigs = this.snapshot ? this.alarmSignatures(this.snapshot) : null;
    if (sigs && wallNow < this.silencedUntil) {
      for (const name of HIGH_PRIORITY_ALARMS) {
        if (!sigs.has(name)) this.silencedAlarms.delete(name);
      }
      let unacknowledged = false;
      for (const [name, signature] of sigs) {
        if (this.silencedAlarms.get(name) !== signature) {
          unacknowledged = true;
          break;
        }
      }
      if (unacknowledged) {
        this.silencedUntil = 0;
        this.silencedAlarms.clear();
      }
    } else if (wallNow >= this.silencedUntil && this.silencedAlarms.size > 0) {
      this.silencedAlarms.clear();
    }
    if (!this.playing(wallNow)) {
      this.stopNotes();
      this.nextAlarm = 0;
      this.lastAlarmHighPriority = false;
      this.syncPollingTimer(wallNow, sigs);
      this.syncSilenceTimer(wallNow);
      this.syncControls(wallNow, sigs);
      return;
    }
    const alarmKeys = sigs ? [...sigs.keys()] : [];
    const alarm = alarmKeys.length > 0 &&
      Number(this.sliders.alarm.value) > 0 && wallNow >= this.silencedUntil;
    if (!alarm) {
      this.stopNotes("alarm");
      this.nextAlarm = 0;
      this.lastAlarmHighPriority = false;
      this.syncPollingTimer(wallNow, sigs);
      this.syncSilenceTimer(wallNow);
      this.syncControls(wallNow, sigs);
      return;
    }
    const highPriority = alarmKeys.some((name) => HIGH_PRIORITY_ALARMS.has(name));
    if (highPriority && !this.lastAlarmHighPriority) {
      // Interrupt lower-priority cadence immediately when a high-priority alarm starts.
      this.stopNotes("alarm");
      this.nextAlarm = 0;
    } else if (!highPriority) {
      this.lastAlarmHighPriority = false;
    }
    const now = this.context.currentTime;
    if (now >= this.nextAlarm) {
      if (highPriority) {
        for (const offset of HIGH_PRIORITY_BURST) this.tone("alarm", 960, now + offset, HIGH_PRIORITY_PULSE_S);
        this.nextAlarm = now + HIGH_PRIORITY_REPEAT_S;
      } else {
        for (const offset of MEDIUM_PRIORITY_BURST) this.tone("alarm", 780, now + offset, MEDIUM_PRIORITY_PULSE_S);
        this.nextAlarm = now + ALARM_REPEAT_S;
      }
      this.lastAlarmHighPriority = highPriority;
    }
    this.syncPollingTimer(wallNow, sigs);
    this.syncSilenceTimer(wallNow);
    this.syncControls(wallNow, sigs);
  }

  // Alarms can be acknowledged without sound; acknowledgment also stops the visual flashing.
  alarmsShowing(now = performance.now(), sigs = null) {
    const snap = this.snapshot;
    if (!snap?.running || snap.ended || now - this.receivedAt >= STALE_MS) return false;
    return (sigs ?? this.alarmSignatures(snap)).size > 0;
  }

  syncControls(now = performance.now(), sigs = null) {
    const enabledStr = String(this.enabled);
    const soundLabel = this.enabled ? "Mute sound" : "Enable sound";
    const toggleTitle = this.toggle.disabled ? "Sound is unavailable in this browser." : `${soundLabel} (M)`;
    const remaining = Math.max(0, Math.ceil((this.silencedUntil - now) / 1000));
    const silenceHidden = !this.alarmsShowing(now, sigs);
    const silencedStr = String(remaining > 0);
    const countdown = minutesSeconds(remaining);
    const countdownHidden = remaining === 0;
    const alarmLabel = remaining ? `Resume alarms (${countdown} remaining)` : "Silence alarms for 2 minutes";
    const uiKey = `${enabledStr}|${toggleTitle}|${silenceHidden}|${silencedStr}|${countdown}|${alarmLabel}`;
    if (uiKey === this._lastControlsKey) return;
    this._lastControlsKey = uiKey;
    this.toggle.setAttribute("aria-pressed", enabledStr);
    this.toggle.setAttribute("aria-label", soundLabel);
    this.toggle.title = toggleTitle;
    this.silence.hidden = silenceHidden;
    this.silence.setAttribute("aria-pressed", silencedStr);
    this.countdown.hidden = countdownHidden;
    setText(this.countdown, remaining ? countdown : "");
    this.silence.setAttribute("aria-label", alarmLabel);
    this.silence.title = `${alarmLabel} (S)`;
    if (this.banner) this.banner.dataset.silenced = silencedStr;
  }

  // Keyboard shortcut: same as pressing the silence control while it is shown.
  toggleSilence() {
    if (!this.silence.hidden) this.silence.onclick();
  }

  tone(channel, frequency, time, duration) {
    const oscillator = this.context.createOscillator();
    const envelope = this.context.createGain();
    oscillator.frequency.value = frequency;
    if (channel === "alarm" && oscillator.setPeriodicWave && this.context.createPeriodicWave) {
      this.alarmWave ??= this.context.createPeriodicWave(
        new Float32Array(ALARM_HARMONICS.length), Float32Array.from(ALARM_HARMONICS),
      );
      oscillator.setPeriodicWave(this.alarmWave);
    }
    envelope.gain.setValueAtTime(0, time);
    envelope.gain.linearRampToValueAtTime(0.18, time + 0.008);
    envelope.gain.setValueAtTime(0.18, time + duration - 0.025);
    envelope.gain.linearRampToValueAtTime(0, time + duration);
    oscillator.connect(envelope);
    envelope.connect(this.channels[channel]);
    this.notes.set(oscillator, channel);
    oscillator.onended = () => {
      oscillator.disconnect();
      envelope.disconnect();
      this.notes.delete(oscillator);
    };
    oscillator.start(time);
    oscillator.stop(time + duration);
  }

  stopNotes(channel) {
    for (const [oscillator, name] of this.notes) {
      if (channel && channel !== name) continue;
      oscillator.stop();
      // Disconnect immediately, including notes scheduled later in an alarm burst.
      oscillator.disconnect();
      this.notes.delete(oscillator);
    }
  }
}
