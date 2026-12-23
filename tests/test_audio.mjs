import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import test from "node:test";
import { activeAlarmSignatures, describeAlarms } from "../anasim/web_assets/alarms.js";
import { MonitorAudio } from "../anasim/web_assets/audio.js";
import { createIndexDocument, resolvePython } from "./dom_harness.mjs";

function setup(t) {
  let milliseconds = 0;
  const timers = new Map();
  const { elements } = createIndexDocument();
  const document = Object.assign(new EventTarget(), {
    hidden: false,
    getElementById: (id) => elements.get(id) ?? null,
  });
  const contexts = [];
  class AudioContext {
    constructor() {
      this.currentTime = milliseconds / 1000;
      this.state = "suspended";
      this.destination = {};
      this.oscillators = [];
      contexts.push(this);
    }
    async resume() { this.state = "running"; }
    createGain() {
      return {
        gain: { value: 1, setValueAtTime(value) { this.value = value; }, linearRampToValueAtTime() {} },
        connect(destination) { this.destination = destination; }, disconnect() {},
      };
    }
    createOscillator() {
      const oscillator = {
        frequency: { value: 0 }, connected: true,
        connect(envelope) { this.envelope = envelope; },
        disconnect() { this.connected = false; },
        start(time) { this.startTime = time; },
        stop(time = milliseconds / 1000) { this.stopTime = time; },
      };
      this.oscillators.push(oscillator);
      return oscillator;
    }
  }
  const saved = {};
  for (const [name, value] of Object.entries({ document, window: new EventTarget(), AudioContext })) {
    saved[name] = globalThis[name];
    globalThis[name] = value;
  }
  t.after(() => {
    for (const [name, value] of Object.entries(saved)) {
      if (value === undefined) delete globalThis[name];
      else globalThis[name] = value;
    }
  });
  t.mock.method(performance, "now", () => milliseconds);
  t.mock.method(globalThis, "setInterval", callback => { const id = Symbol(); timers.set(id, callback); return id; });
  t.mock.method(globalThis, "clearInterval", id => timers.delete(id));
  const audio = new MonitorAudio();
  audio.resetSession(0.05);
  t.after(() => audio.resetSession(0.05));
  const notes = channel => contexts.flatMap(context => context.oscillators)
    .filter(note => note.envelope.destination === audio.channels[channel]);
  function advance(ms) {
    milliseconds += ms;
    for (const context of contexts) {
      context.currentTime = milliseconds / 1000;
      for (const note of context.oscillators) {
        if (note.stopTime <= context.currentTime && !note.ended) { note.ended = true; note.onended(); }
      }
    }
    for (const callback of timers.values()) callback();
  }
  const snap = (time = milliseconds / 1000, changes = {}) => ({
    time, running: true, ended: false, speed: 1, alarms: {},
    vitals: { spo2: 98 }, waves: { pleth: [] }, ...changes,
  });
  return { audio, elements, contexts, notes, advance, snap, document, timers };
}

const audioFixtures = JSON.parse(execFileSync(resolvePython(), ["-B", "-c", `
import json
import numpy as np
from anasim.core.enums import RhythmType
from anasim.monitors.cardiac_cycle import CardiacCycle
from anasim.monitors.spo2 import SpO2Monitor
subsampled = []
for rhythm, hr, perfusion in [(RhythmType.SINUS, 70, 1), (RhythmType.AFIB, 95, .12)]:
    cycle = CardiacCycle(rng=np.random.default_rng(7))
    monitor = SpO2Monitor()
    samples, beats = [], []
    for index in range(1, 1001):
        time = index * .01
        beat = cycle.step(.01, hr, rhythm)
        value, _ = monitor.step(.01, beat, 98, perfusion=perfusion)
        if beat.beat_started:
            beats.append(time + monitor.peripheral_delay_s)
        if index % 5 == 0:
            samples.append([time, value])
    subsampled.append({"samples": samples, "beats": [time for time in beats if 1 < time < 9.5]})
full_rate = {}
for hr, seconds in [(75, 10), (50, 10)]:
    cycle = CardiacCycle(rng=np.random.default_rng(7))
    monitor = SpO2Monitor()
    full_rate[str(hr)] = [
        round(monitor.step(.01, cycle.step(.01, hr, RhythmType.SINUS), 98, perfusion=1.0)[0], 4)
        for _ in range(seconds * 100)
    ]
print(json.dumps({"subsampled": subsampled, "full_rate": full_rate}))
`], { cwd: new URL("..", import.meta.url), encoding: "utf8" }));
const pleths = audioFixtures.subsampled;

test("sound starts off and follows modeled pulses, including low-perfusion AF and the dicrotic notch", async t => {
  const { audio, contexts, notes, advance, snap } = setup(t);
  audio.update(snap());
  assert.equal(contexts.length, 0);
  assert.equal(audio.toggle.getAttribute("aria-label"), "Enable sound");
  await audio.setEnabled(true);
  assert.equal(audio.toggle.getAttribute("aria-label"), "Mute sound");
  for (const fixture of pleths) {
    audio.resetSession(0.05);
    const start = notes("pulse").length;
    const origin = performance.now() / 1000;
    audio.update(snap(0));
    for (const [time, value] of fixture.samples) {
      advance(50);
      audio.update(snap(time, { waves: { pleth: [value] } }));
    }
    const times = notes("pulse").slice(start).map(note => note.startTime - origin).filter(time => time > 1 && time < 9.5);
    assert.equal(times.length, fixture.beats.length, "one tone per pulse, including notch-bearing beats");
    times.forEach((time, index) => assert.ok(Math.abs(time - fixture.beats[index]) < 0.12));
  }
});

test("pitch falls with saturation, signal loss stops pulses, and fast playback cannot queue a burst", async t => {
  const { audio, notes, advance, snap, elements } = setup(t);
  await audio.setEnabled(true);
  audio.update(snap(0));
  function pulse(time, spo2 = 98, speed = 1) {
    advance(300);
    audio.update(snap(time, { speed, vitals: { spo2 }, waves: { pleth: [1, 0.5, 0, 0.2, 1] } }));
  }
  pulse(0.25);
  const highPitch = notes("pulse").at(-1).frequency.value;
  pulse(0.5, 85);
  assert.ok(notes("pulse").at(-1).frequency.value < highPitch);
  const active = notes("pulse").at(-1);
  audio.update(snap(0.5, { vitals: { spo2: null } }));
  assert.equal(active.connected, false);
  const count = notes("pulse").length;
  pulse(0.75, null);
  assert.equal(notes("pulse").length, count);
  for (let index = 1; index <= 30; index++) {
    advance(50);
    audio.update(snap(0.75 + index * 2.5, {
      speed: 50, waves: { pleth: Array.from({ length: 50 }, (_, i) => [1, 0.5, 0, 0.2, 1][i % 5]) },
    }));
  }
  const fast = notes("pulse").slice(count);
  assert.ok(fast.length > 3 && fast.length <= 6);
  fast.slice(1).forEach((note, index) => assert.ok(note.startTime - fast[index].startTime >= 0.25));
  elements.get("pulse-volume").value = "0";
  elements.get("pulse-volume").oninput();
  pulse(76);
  assert.equal(notes("pulse").length, count + fast.length);
  assert.equal(elements.get("pulse-volume-value").textContent, "0%");
});

test("alarms use existing flags, clear promptly, and silence expires after two real minutes at any speed", async t => {
  const { audio, notes, advance, snap, elements } = setup(t);
  await audio.setEnabled(true);
  const alarm = () => snap(undefined, { speed: 50, alarms: { SpO2: "low", MAP: "low" } });
  audio.update(alarm());
  assert.equal(notes("alarm").length, 3, "simultaneous flags share a single alarm pattern");
  assert.equal(elements.get("alarm-silence").hidden, false);
  elements.get("alarm-silence").onclick();
  assert.ok(notes("alarm").every(note => !note.connected), "silence cancels future notes in the pattern");
  for (let second = 1; second < 120; second++) {
    advance(1000);
    audio.update(alarm());
  }
  assert.equal(notes("alarm").length, 3);
  assert.equal(elements.get("alarm-countdown").textContent, "0:01");
  advance(1000);
  audio.update(alarm());
  assert.equal(notes("alarm").length, 6);
  audio.update(snap());
  assert.ok(notes("alarm").every(note => !note.connected || note.ended));
  assert.equal(elements.get("alarm-silence").hidden, true);
  elements.get("alarm-volume").value = "0";
  elements.get("alarm-volume").oninput();
  audio.update(alarm());
  assert.equal(notes("alarm").length, 6);
  assert.ok(audio.channels.pulse.gain.value > 0, "alarm volume is independent of pulse volume");
});

test("the compact alarm control appears only for running alarms and retains silence across pause", async t => {
  const { audio, elements, notes, advance, snap } = setup(t);
  await audio.setEnabled(true);
  const alarm = () => snap(undefined, { alarms: { SpO2: "low" } });
  audio.update(alarm());
  assert.equal(audio.silence.hidden, false);
  assert.equal(audio.countdown.hidden, true);
  assert.equal(audio.silence.getAttribute("aria-label"), "Silence alarms for 2 minutes");
  audio.silence.onclick();
  assert.equal(audio.countdown.textContent, "2:00");
  audio.update({ ...alarm(), running: false });
  assert.equal(audio.silence.hidden, true);
  advance(1000);
  audio.update(alarm());
  assert.equal(audio.silence.hidden, false);
  assert.equal(audio.countdown.textContent, "1:59");
  assert.match(audio.silence.getAttribute("aria-label"), /Resume alarms/);
  audio.update(snap());
  assert.equal(audio.silence.hidden, true, "resolved flags hide the control even while silence remains");
  audio.update(alarm());
  elements.get("alarm-silence").onclick();
  assert.equal(audio.countdown.hidden, true);
  assert.equal(audio.silence.getAttribute("aria-label"), "Silence alarms for 2 minutes");

  // Silencing one alarm is broken immediately when a new unacknowledged alarm fires.
  audio.silence.onclick();
  assert.equal(audio.countdown.hidden, false);
  const silencedCount = notes("alarm").length;
  audio.update(snap(undefined, { alarms: { SpO2: "low", MV: "low" } }));
  assert.equal(audio.countdown.hidden, true);
  assert.equal(notes("alarm").length, silencedCount + 3);

  // Muting while silenced still clears an expired silence countdown instead of leaving stale UI state.
  audio.silence.onclick();
  assert.equal(audio.countdown.hidden, false);
  await audio.setEnabled(false);
  advance(125_000);
  audio.update(alarm());
  assert.equal(audio.countdown.hidden, true);
  assert.equal(audio.silencedAlarms.size, 0);
  assert.equal(audio.banner.dataset.silenced, "false");
});

test("pause, end, hidden pages, stale data, errors, and new sessions stop scheduled audio", async t => {
  const { audio, notes, advance, snap, document, timers } = setup(t);
  await audio.setEnabled(true);
  const alarm = () => snap(undefined, { alarms: { HR: "high" } });
  for (const stop of [
    () => audio.update({ ...alarm(), running: false }),
    () => audio.update({ ...alarm(), ended: true }),
    () => { document.hidden = true; document.dispatchEvent(new Event("visibilitychange")); },
    () => advance(1001),
    () => audio.resetSession(0.05),
    () => audio.stopPlayback(),
  ]) {
    document.hidden = false;
    audio.update(alarm());
    assert.ok(audio.notes.size > 0);
    stop();
    assert.equal(audio.notes.size, 0);
    const count = notes("alarm").length;
    advance(5000);
    assert.equal(notes("alarm").length, count, "stopped audio never catches up");
  }
  audio.update(alarm());
  await audio.setEnabled(false);
  assert.equal(audio.notes.size, 0);
  assert.equal(timers.size, 0);
});

test("failed audio activation leaves the simulation usable and can be retried", async t => {
  const { audio, contexts } = setup(t);
  const original = globalThis.AudioContext.prototype.resume;
  globalThis.AudioContext.prototype.resume = async () => { throw new Error("blocked"); };
  await audio.setEnabled(true);
  assert.equal(audio.enabled, false);
  assert.equal(audio.status.hidden, false);
  audio.update({ running: true, ended: false, vitals: { spo2: 98 }, alarms: {}, time: 0, waves: { pleth: [] } });
  globalThis.AudioContext.prototype.resume = original;
  await audio.setEnabled(true);
  assert.equal(audio.enabled, true);
  assert.equal(audio.status.hidden, true);
  assert.equal(contexts.length, 1);
});

test("lethal rhythm alarms break active bradycardia silence and play high-priority cadence", async t => {
  const { audio, notes, advance, snap } = setup(t);
  await audio.setEnabled(true);
  audio.update(snap(0, { alarms: { HR: "low" } }));
  assert.equal(notes("alarm").length, 3);
  audio.silence.onclick();
  assert.equal(audio.countdown.hidden, false);
  const silencedCount = notes("alarm").length;
  audio.update(snap(1, { alarms: { HR: "low", Asystole: "high" } }));
  assert.equal(audio.countdown.hidden, true, "lethal rhythm breaks active bradycardia silence");
  assert.equal(notes("alarm").length, silencedCount + 10, "high-priority alarm plays the 10-pulse IEC burst");

  // Escalating from an actively sounding routine alarm to VF plays high-priority cadence immediately.
  audio.resetSession(0.05);
  const baseCount = notes("alarm").length;
  audio.update(snap(2, { alarms: { HR: "low" } }));
  assert.equal(notes("alarm").length, baseCount + 3);
  const routineNotes = notes("alarm").slice(baseCount);
  advance(200);
  const vfTime = performance.now() / 1000;
  audio.update(snap(2.2, { alarms: { HR: "low", VFIB: "high" } }));
  assert.ok(routineNotes.every(note => !note.connected), "escalating to VF cancels remaining routine tones");
  const vfNotes = notes("alarm").slice(baseCount + 3);
  assert.equal(vfNotes.length, 10, "VF escalation plays the high-priority burst immediately");
  assert.ok(vfNotes[0].frequency.value > routineNotes[0].frequency.value);
  assert.ok(Math.abs(vfNotes[0].startTime - vfTime) < 1e-6);
  // IEC 60601-1-8: two 3 + 2 groups, with a longer gap after the third pulse of each group.
  const onsets = vfNotes.map((note) => note.startTime - vfTime);
  assert.ok(onsets[3] - onsets[2] > onsets[1] - onsets[0] + 0.1);
  assert.ok(onsets[5] - onsets[4] > onsets[3] - onsets[2]);

  // Silencing VF, achieving ROSC (alarm clears), and re-arresting into VF breaks silence immediately.
  audio.silence.onclick();
  assert.equal(audio.countdown.hidden, false);
  const afterSilence = notes("alarm").length;
  advance(500);
  audio.update(snap(2.7, { alarms: {} }));
  advance(500);
  audio.update(snap(3.2, { alarms: { VFIB: "high" } }));
  assert.equal(audio.countdown.hidden, true, "recurrent VFIB after resolution must break active silence");
  assert.equal(notes("alarm").length, afterSilence + 10, "recurrent VFIB plays the high-priority burst");

  // CPB ReservoirLow, hypoxic FiO2, severe SpO2Desat, and apnea use the high-priority burst and break silence.
  const activeAlarms = { VFIB: "high" };
  let simTime = 3.2;
  for (const key of ["ReservoirLow", "FiO2", "SpO2Desat", "Apnea"]) {
    audio.silence.onclick();
    const before = notes("alarm").length;
    advance(500);
    simTime += 0.5;
    activeAlarms[key] = key === "Apnea" ? "high" : "low";
    audio.update(snap(simTime, { alarms: { ...activeAlarms } }));
    assert.equal(audio.countdown.hidden, true, `${key} breaks active silence`);
    assert.equal(notes("alarm").length, before + 10, `${key} plays the high-priority burst`);
  }
});

test("alarm pulses carry harmonics and can be acknowledged with sound off", async t => {
  const { audio, contexts, notes, snap } = setup(t);
  audio.update(snap(0, { alarms: { MAP: "low" } }));
  assert.equal(audio.silence.hidden, false, "acknowledging stops flashing even without sound");
  audio.toggleSilence();
  assert.equal(audio.banner.dataset.silenced, "true");
  audio.toggleSilence();
  assert.equal(audio.banner.dataset.silenced, "false");

  let waves = 0;
  const proto = globalThis.AudioContext.prototype;
  const createOscillator = proto.createOscillator;
  proto.createPeriodicWave = function (real, imag) {
    waves++;
    return { real, imag };
  };
  proto.createOscillator = function () {
    const oscillator = createOscillator.call(this);
    oscillator.setPeriodicWave = (wave) => { oscillator.wave = wave; };
    return oscillator;
  };
  await audio.setEnabled(true);
  assert.equal(contexts.length, 1);
  const alarmNotes = notes("alarm");
  assert.equal(alarmNotes.length, 3, "medium priority plays three pulses");
  assert.ok(alarmNotes.every((note) => note.wave && note.wave.imag[2] > 0), "pulses include harmonics");
  assert.equal(waves, 1, "the harmonic table is built once");
});

test("semantic alarm escalations break active silence", async (t) => {
  const { audio, notes, advance, snap } = setup(t);
  await audio.setEnabled(true);

  // Silencing technical SpO2 NO SIGNAL breaks silence when physiological SpO2 LOW develops.
  audio.update(snap(0, { alarms: { SpO2: "low" }, vitals: { spo2: null } }));
  audio.silence.onclick();
  const afterNoSig = notes("alarm").length;
  advance(500);
  audio.update(snap(0.5, { alarms: { SpO2: "low" }, vitals: { spo2: 87 } }));
  assert.equal(audio.banner.dataset.silenced, "false");
  assert.equal(notes("alarm").length, afterNoSig + 3);

  // Silencing O2 SUPPLY LOW breaks silence on escalation to O2 SUPPLY DISCONNECTED.
  const o2Low = {
    o2_connected: false,
    gas_supply: { o2_available: false, o2_scale: 0.774, o2_pipeline: false },
  };
  const o2Disc = {
    o2_connected: false,
    gas_supply: { o2_available: false, o2_scale: 0.0, o2_pipeline: false },
  };
  audio.update(snap(1.0, { alarms: { O2Supply: "low", O2Pipeline: "low" }, controls: o2Low }));
  audio.silence.onclick();
  const afterO2Low = notes("alarm").length;
  advance(500);
  audio.update(snap(1.5, { alarms: { O2Supply: "low", O2Pipeline: "low" }, controls: o2Disc }));
  assert.equal(audio.banner.dataset.silenced, "false");
  assert.equal(notes("alarm").length, afterO2Low + 10);
});

test("muted paused silence clears on timer expiry", async (t) => {
  const { audio, advance, snap } = setup(t);
  const timeouts = new Map();
  let nextTimeoutId = 1;
  t.mock.method(globalThis, "setTimeout", (cb, delay) => {
    const id = nextTimeoutId++;
    timeouts.set(id, { cb, fireAt: performance.now() + delay });
    return { id, unref() {} };
  });
  t.mock.method(globalThis, "clearTimeout", (handle) => {
    if (handle && typeof handle === "object") timeouts.delete(handle.id);
    else timeouts.delete(handle);
  });

  await audio.setEnabled(false);
  audio.update(snap(2.0, { alarms: { MAP: "low" } }));
  audio.toggleSilence();
  assert.equal(audio.banner.dataset.silenced, "true");
  audio.update(snap(2.0, { running: false, alarms: { MAP: "low" } }));
  assert.equal(timeouts.size, 1);
  advance(120_000);
  for (const [id, entry] of [...timeouts.entries()]) {
    if (entry.fireAt <= performance.now()) {
      timeouts.delete(id);
      entry.cb();
    }
  }
  assert.equal(audio.banner.dataset.silenced, "false");
  assert.equal(audio.silencedAlarms.size, 0);
});

test("synthesized O2 supply disconnect sounds high priority", async (t) => {
  const { audio, notes, snap } = setup(t);
  await audio.setEnabled(true);
  const beforeSynth = notes("alarm").length;
  audio.update(snap(3.0, { alarms: {}, controls: { o2_connected: false } }));
  assert.equal(audio.alarmsShowing(), true);
  assert.equal(audio.silence.hidden, false);
  assert.equal(notes("alarm").length, beforeSynth + 10);
});

test("suppressed child alarms do not break an active 2-minute silence", async (t) => {
  const { audio, notes, advance, snap } = setup(t);
  const o2Disc = {
    o2_connected: false,
    gas_supply: { o2_available: false, o2_scale: 0.0, o2_pipeline: false },
  };
  const suppressionPairs = [
    [{ alarms: { Apnea: "high" } }, { alarms: { Apnea: "high", EtCO2: "low", RR: "low" } }],
    [{ alarms: { VFIB: "high" } }, { alarms: { VFIB: "high", HR: "low" } }],
    [
      { alarms: { O2Supply: "low" }, controls: o2Disc },
      { alarms: { O2Supply: "low", O2Pipeline: "low" }, controls: o2Disc },
    ],
  ];
  let tSup = 5.0;
  for (const [initial, withChild] of suppressionPairs) {
    audio.resetSession(0.05);
    await audio.setEnabled(true);
    audio.update(snap(tSup, initial));
    audio.silence.onclick();
    const mutedNotes = notes("alarm").length;
    advance(500);
    tSup += 0.5;
    audio.update(snap(tSup, withChild));
    assert.equal(audio.banner.dataset.silenced, "true", "suppressed child alarm must not break silence");
    assert.equal(notes("alarm").length, mutedNotes, "suppressed child alarm must not replay audio burst");
    tSup += 1.0;
  }
});

test("delayed ticks and poll stalls drop stale beats without double bursts while lagging playback adapts", async (t) => {
  const { audio, notes, advance, snap } = setup(t);
  await audio.setEnabled(true);
  const pleth75 = audioFixtures.full_rate["75"]; // RR = 0.80 s at 100 Hz

  // Queued 50 ms worker ticks draining after a 450 ms main-thread stall.
  audio.resetSession(0.01);
  const startQueued = notes("pulse").length;
  audio.update(snap(0));
  const queue = [];
  for (let tick = 0; tick < pleth75.length / 5; tick++) {
    const simTime = Number(((tick + 1) * 0.05).toFixed(4));
    queue.push(snap(simTime, { waves: { pleth: pleth75.slice(tick * 5, (tick + 1) * 5) } }));
    advance(50);
    if (simTime >= 4.0 && simTime < 4.45) continue;
    while (queue.length) audio.update(queue.shift());
  }
  const queuedTimes = notes("pulse").slice(startQueued).map((note) => note.startTime);
  const queuedGaps = queuedTimes.slice(1).map((time, idx) => time - queuedTimes[idx]);
  assert.ok(queuedTimes.length >= 10);
  assert.ok(Math.min(...queuedGaps) >= 0.68, `queued stall compressed beat spacing (${Math.min(...queuedGaps)})`);

  // Single delayed poll batch containing 450 ms of samples.
  audio.resetSession(0.01);
  const startPoll = notes("pulse").length;
  audio.update(snap(0));
  let cursor = 0;
  for (let tick = 0; tick < pleth75.length / 5; tick++) {
    advance(50);
    if (tick >= 80 && tick < 88) continue;
    const endIdx = (tick + 1) * 5;
    audio.update(snap(Number((endIdx * 0.01).toFixed(4)), { waves: { pleth: pleth75.slice(cursor, endIdx) } }));
    cursor = endIdx;
  }
  const pollTimes = notes("pulse").slice(startPoll).map((note) => note.startTime);
  const pollGaps = pollTimes.slice(1).map((time, idx) => time - pollTimes[idx]);
  assert.ok(pollTimes.length >= 10);
  assert.ok(Math.min(...pollGaps) >= 0.68, `poll stall compressed beat spacing (${Math.min(...pollGaps)})`);

  // Steadily lagging fast playback (10x requested, 2x achieved) adapts instead of silencing pulses.
  audio.resetSession(0.01);
  const startLag = notes("pulse").length;
  audio.update(snap(0, { speed: 10 }));
  for (let i = 0; i + 40 <= pleth75.length; i += 40) {
    advance(200);
    audio.update(snap(Number(((i + 40) * 0.01).toFixed(4)), {
      speed: 10, waves: { pleth: pleth75.slice(i, i + 40) },
    }));
  }
  const lagTimes = notes("pulse").slice(startLag).map((note) => note.startTime);
  assert.ok(lagTimes.length >= 9, `lagging playback dropped pulses (${lagTimes.length})`);
  lagTimes.slice(1).forEach((time, i) => assert.ok(time - lagTimes[i] >= 0.25));
});

test("sample-anchored scheduling keeps fast cadence uniform and resets peak across sample gaps", async (t) => {
  const { audio, notes, advance, snap } = setup(t);
  await audio.setEnabled(true);

  // 5x speed at HR 50 (0.240 s wall, just under 0.25 s cooldown) keeps steady 0.48 s spacing.
  const pleth50 = audioFixtures.full_rate["50"];
  audio.resetSession(0.01);
  const startFast = notes("pulse").length;
  audio.update(snap(0, { speed: 5 }));
  for (let i = 0; i + 25 <= pleth50.length; i += 25) {
    advance(50);
    audio.update(snap(Number(((i + 25) * 0.01).toFixed(4)), {
      speed: 5, waves: { pleth: pleth50.slice(i, i + 25) },
    }));
  }
  const fastTimes = notes("pulse").slice(startFast).map((note) => note.startTime);
  const fastGaps = fastTimes.slice(1).map((time, i) => time - fastTimes[i]);
  assert.ok(fastGaps.length >= 3);
  fastGaps.forEach((gap) => assert.ok(Math.abs(gap - 0.48) < 0.02, `expected steady 0.48 s cadence, got ${gap}`));

  // Sample gap + perfusion drop resuming before a smaller beat's dicrotic notch must not false-trigger.
  audio.resetSession(0.05);
  const startGap = notes("pulse").length;
  audio.update(snap(0));
  advance(250);
  audio.update(snap(0.25, { waves: { pleth: [1, 0.5, 0, 0.2, 1.0] } }));
  assert.equal(notes("pulse").length, startGap + 1);
  advance(1500);
  audio.update(snap(1.75, { waves: { pleth: [0.196, 0.204, 0.15, 0.05] } }));
  assert.equal(notes("pulse").length, startGap + 1, "post-gap dicrotic notch must not inherit pre-gap peak");
  advance(250);
  audio.update(snap(2.0, { waves: { pleth: [0.02, 0.0, 0.08, 0.3, 0.4] } }));
  assert.equal(notes("pulse").length, startGap + 2, "next real upstroke after the gap triggers normally");
});

test("ApneaBackup suppresses RR, parent de-escalation retains silence, unseen high-priority sounds, and silencedUntil resets", async (t) => {
  const { audio, notes, advance, snap } = setup(t);
  await audio.setEnabled(true);

  // 1. ApneaBackup suppresses RR low in both signatures and banner descriptions.
  const sigs = activeAlarmSignatures({ ApneaBackup: "low", RR: "low" });
  assert.equal(sigs.has("ApneaBackup"), true);
  assert.equal(sigs.has("RR"), false);
  const bannerKeys = describeAlarms({ ApneaBackup: "low", RR: "low" }).messages.map((m) => m.key);
  assert.ok(bannerKeys.includes("ApneaBackup") && !bannerKeys.includes("RR"));

  audio.update(snap(0, { alarms: { ApneaBackup: "low" } }));
  audio.silence.onclick();
  const afterBackupSilence = notes("alarm").length;
  advance(500);
  audio.update(snap(0.5, { alarms: { ApneaBackup: "low", RR: "low" } }));
  assert.equal(audio.banner.dataset.silenced, "true");
  assert.equal(notes("alarm").length, afterBackupSilence);

  // 2. Silencing MAPExtreme retains silence when suppressed MAP develops and de-escalates to MAP.
  audio.resetSession(0.05);
  audio.update(snap(1.0, { alarms: { MAPExtreme: "low" } }));
  audio.silence.onclick();
  const afterMapSilence = notes("alarm").length;
  advance(500);
  audio.update(snap(1.5, { alarms: { MAPExtreme: "low", MAP: "low" } }));
  assert.equal(audio.banner.dataset.silenced, "true");
  advance(500);
  audio.update(snap(2.0, { alarms: { MAP: "low" } }));
  assert.equal(audio.banner.dataset.silenced, "true");
  assert.equal(notes("alarm").length, afterMapSilence);

  // 3. Silencing VTACH does not suppress an unseen HIGH_PRIORITY_ALARMS alarm (HRExtreme) when VTACH clears.
  audio.resetSession(0.05);
  audio.update(snap(2.5, { alarms: { VTACH: "high" } }));
  audio.silence.onclick();
  const afterVtSilence = notes("alarm").length;
  advance(500);
  audio.update(snap(3.0, { alarms: { VTACH: "high", HRExtreme: "low", HR: "low" } }));
  assert.equal(audio.banner.dataset.silenced, "true");
  advance(500);
  audio.update(snap(3.5, { alarms: { HRExtreme: "low", HR: "low" } }));
  assert.equal(audio.banner.dataset.silenced, "false");
  assert.equal(audio.countdown.hidden, true);
  assert.equal(notes("alarm").length, afterVtSilence + 10);

  // 4. silencedUntil resets to 0 after 2-minute expiry (even after alarms clear).
  audio.resetSession(0.05);
  audio.update(snap(4.0, { alarms: { SpO2: "low" } }));
  audio.silence.onclick();
  assert.ok(audio.silencedUntil > 0);
  audio.update(snap(4.5, { alarms: {} }));
  advance(120_500);
  audio.update(snap(5.0, { alarms: {} }));
  assert.equal(audio.silencedUntil, 0);
  assert.equal(audio.silencedAlarms.size, 0);
});
