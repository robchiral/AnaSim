// Exercise SettingsEditor, NativeTransport, and number stepping without launching a browser.
import assert from "node:assert/strict";
import test from "node:test";
import { SettingsEditor } from "../anasim/web_assets/settings.js";
import { MockElement } from "./dom_harness.mjs";

function makeField({ min = "0", max, step, dataStep, value = "", required = true } = {}) {
  const field = new MockElement("input");
  field.setAttribute("type", "number");
  if (min !== undefined) field.setAttribute("min", String(min));
  if (max !== undefined) field.setAttribute("max", String(max));
  if (step !== undefined) field.setAttribute("step", String(step));
  if (dataStep !== undefined) field.dataset.step = String(dataStep);
  if (required) field.setAttribute("required", "");
  if (value !== "") field.value = String(value);
  field.key = (key) => {
    const event = new Event("keydown", { cancelable: true });
    event.key = key;
    field.dispatchEvent(event);
  };
  return field;
}

function setupDom(t) {
  const saved = globalThis.document;
  globalThis.document = {
    createElement: (tag) => new MockElement(tag),
  };
  t.after(() => {
    if (saved === undefined) delete globalThis.document;
    else globalThis.document = saved;
  });
  return new MockElement("div");
}

test("drafts survive snapshots and blur; Escape restores the latest accepted settings", async (t) => {
  const container = setupDom(t);
  const rate = makeField({ step: "25" });
  const peep = makeField();
  let commands = 0;
  const editor = new SettingsEditor(container, [rate, peep], async () => { commands++; return true; });
  assert.equal(rate.step, "any");
  assert.equal(rate.dataset.step, "25");
  editor.sync(rate, 12);
  editor.sync(peep, 5);
  rate.edit("16");
  rate.dispatchEvent(new Event("change"));
  rate.dispatchEvent(new Event("blur"));
  editor.sync(rate, 12);
  editor.sync(peep, 6);
  assert.equal(commands, 0);
  assert.equal(rate.value, "16");
  assert.equal(peep.value, "5");
  rate.key("Escape");
  assert.equal(rate.value, "12");
  assert.equal(peep.value, "6");
  assert.equal(editor.toolbar.hidden, true);
  rate.edit("");
  await editor.submit();
  assert.equal(commands, 0);
  rate.edit("18");
  rate.key("Enter");
  await Promise.resolve();
  assert.equal(commands, 1);
  assert.equal(editor.dirty, false);
  editor.destroy();
  rate.edit("20");
  rate.key("Enter");
  assert.equal(commands, 1, "replaced sessions must not retain input listeners");
});

test("pending Apply is single-flight and a rejected command retains the draft", async (t) => {
  const container = setupDom(t);
  const target = makeField();
  let resolve;
  let commands = 0;
  const editor = new SettingsEditor(container, [target], () => {
    commands++;
    return new Promise(done => { resolve = done; });
  });
  editor.sync(target, 3);
  target.edit("4");
  const pending = editor.submit();
  await editor.submit();
  editor.sync(target, 3);
  editor.cancel();
  assert.equal(commands, 1);
  assert.equal(target.value, "4");
  assert.equal(target.disabled, true);
  resolve(false);
  await pending;
  assert.equal(editor.dirty, true);
  assert.equal(target.disabled, false);
  const retry = editor.submit();
  editor.sync(target, 4);
  resolve(true);
  await retry;
  assert.equal(editor.toolbar.hidden, true);
  assert.equal(commands, 2);
  editor.destroy();
});

test("destroy during in-flight submit restores field disabled state for next session and ignores late resolve", async (t) => {
  const container = setupDom(t);
  const target = makeField();
  let resolve;
  const editor = new SettingsEditor(container, [target], () => new Promise(done => { resolve = done; }));
  editor.sync(target, 3);
  target.edit("5");
  const pending = editor.submit();
  assert.equal(target.disabled, true);
  assert.equal(target.dataset.actionBusy, "true");
  editor.destroy();
  assert.equal(target.disabled, false);
  assert.equal(target.dataset.actionBusy, undefined);
  assert.equal(editor.destroyed, true);
  // If a replacement session disables the field before the old promise resolves, late resolve must not touch it.
  target.disabled = true;
  resolve(true);
  await pending;
  assert.equal(target.disabled, true);
});

test("NativeTransport create failure emits create_error instead of generic error", async (t) => {
  const { connect } = await import("../anasim/web_assets/transport.js");
  const savedFetch = globalThis.fetch;
  const savedWindow = globalThis.window;
  globalThis.window = { addEventListener() {} };
  globalThis.fetch = async (url, opts) => {
    if (url === "runtime.json") {
      return { ok: true, json: async () => ({ backend: "native" }) };
    }
    const payload = JSON.parse(opts.body);
    if (payload.type === "init") {
      return { ok: true, json: async () => [{ type: "ready" }] };
    }
    if (payload.type === "cmd") {
      return { ok: true, json: async () => [{ type: "result", id: payload.id, value: { ok: true } }] };
    }
    return {
      ok: false,
      status: 500,
      json: async () => ({ error: "session setup failed" }),
    };
  };
  let transport;
  t.after(() => {
    clearTimeout(transport?.timer);
    globalThis.fetch = savedFetch;
    if (savedWindow === undefined) delete globalThis.window;
    else globalThis.window = savedWindow;
  });
  const received = [];
  transport = await connect((event) => received.push(event.data));
  transport.postMessage({ type: "create", params: {} });
  await Promise.resolve();
  await transport.queue;
  const createErr = received.find((msg) => msg.type === "create_error");
  assert.ok(createErr);
  assert.match(createErr.message, /session setup failed/);
  assert.equal(transport.failed, false);
  transport.postMessage({ type: "cmd", id: 7, name: "ping", args: {} });
  await transport.queue;
  clearTimeout(transport.timer);
  const cmdResult = received.find((msg) => msg.type === "result" && msg.id === 7);
  assert.ok(cmdResult && cmdResult.value.ok === true);
});

test("NativeTransport does not leak poll timer on 409 or network create failure and clears running on server error", async (t) => {
  const { connect } = await import("../anasim/web_assets/transport.js");
  const savedFetch = globalThis.fetch;
  const savedWindow = globalThis.window;
  const activeTransports = [];
  t.after(() => {
    for (const tr of activeTransports) clearTimeout(tr.timer);
    globalThis.fetch = savedFetch;
    if (savedWindow === undefined) delete globalThis.window;
    else globalThis.window = savedWindow;
  });

  async function makeTransport(apiHandler) {
    globalThis.window = { addEventListener() {} };
    globalThis.fetch = async (url, opts) => {
      if (url === "runtime.json") return { ok: true, json: async () => ({ backend: "native" }) };
      const payload = JSON.parse(opts.body);
      if (payload.type === "init") return { ok: true, json: async () => [{ type: "ready" }] };
      return apiHandler(payload);
    };
    const received = [];
    const transport = await connect((event) => received.push(event.data));
    activeTransports.push(transport);
    return { transport, received };
  }

  // 1. 409 create failure marks fatal, clears running, and leaves no poll timer.
  {
    const { transport, received } = await makeTransport(async () => ({
      ok: false, status: 409, json: async () => ({ error: "another session active" }),
    }));
    transport.postMessage({ type: "create", params: {} });
    await transport.queue;
    assert.equal(transport.failed, true);
    assert.equal(transport.running, false);
    assert.equal(transport.timer, null);
    assert.ok(received.some((m) => m.type === "create_error"));
  }

  // 2. Network error on create marks fatal, clears running, and leaves no poll timer.
  {
    const { transport, received } = await makeTransport(async () => {
      throw new TypeError("network down");
    });
    transport.postMessage({ type: "create", params: {} });
    await transport.queue;
    assert.equal(transport.failed, true);
    assert.equal(transport.running, false);
    assert.equal(transport.timer, null);
    assert.ok(received.some((m) => m.type === "create_error"));
  }

  // 3. Server error message clears this.running and stops polling.
  {
    let step = 0;
    const { transport, received } = await makeTransport(async () => {
      step += 1;
      if (step === 1) {
        return { ok: true, json: async () => [{ type: "tick", snap: { running: true, ended: false } }] };
      }
      return { ok: true, json: async () => [{ type: "error", message: "engine fault" }] };
    });
    transport.postMessage({ type: "poll" });
    await transport.queue;
    assert.equal(transport.running, true);
    clearTimeout(transport.timer);
    transport.timer = null;

    transport.postMessage({ type: "poll" });
    await transport.queue;
    assert.equal(transport.running, false);
    assert.equal(transport.timer, null);
    assert.ok(received.some((m) => m.type === "error" && m.message === "engine fault"));
  }
});

test("SettingsEditor refresh keeps Apply and Cancel disabled while caseFrozen is true", (t) => {
  const container = setupDom(t);
  const target = makeField();
  target.dataset.caseFrozen = "true";
  const editor = new SettingsEditor(container, [target], async () => true);
  editor.sync(target, 3);
  target.edit("4");
  assert.equal(editor.dirty, true);
  assert.equal(editor.applyButton.disabled, true);
  assert.equal(editor.cancelButton.disabled, true);
  editor.destroy();
});

test("arrow keys and the wheel step number fields by their own increment, snap to it, and respect limits", async () => {
  const { enableNumberStepping, nudgeNumber } = await import("../anasim/web_assets/stepping.js");
  const field = makeField({ min: "0", max: "15", dataStep: "0.5" });
  let inputs = 0;
  field.addEventListener("input", () => inputs++);
  field.value = "6.3";
  nudgeNumber(field, 1);
  assert.equal(field.value, "6.5", "model-derived values snap up to the step grid");
  nudgeNumber(field, 1, true);
  assert.equal(field.value, "11.5", "Shift moves ten steps");
  nudgeNumber(field, 1, true);
  assert.equal(field.value, "15", "steps stop at the maximum");
  nudgeNumber(field, 1);
  assert.equal(inputs, 3, "an unchanged value does not mark the field as edited");
  nudgeNumber(field, -1);
  assert.equal(field.value, "14.5");

  // A focused field takes the wheel; an unfocused one leaves page scrolling alone.
  const root = new EventTarget();
  const saved = globalThis.document;
  globalThis.document = { activeElement: null };
  try {
    enableNumberStepping(root);
    const wheel = (target, deltaY) => {
      const event = new Event("wheel", { cancelable: true });
      Object.assign(event, { deltaY, shiftKey: false });
      Object.defineProperty(event, "target", { value: target });
      root.dispatchEvent(event);
      return event;
    };
    assert.equal(wheel(field, -100).defaultPrevented, false);
    assert.equal(field.value, "14.5");
    globalThis.document.activeElement = field;
    assert.equal(wheel(field, -100).defaultPrevented, true);
    assert.equal(field.value, "15");
    const key = new Event("keydown", { cancelable: true });
    Object.assign(key, { key: "ArrowDown", shiftKey: true });
    Object.defineProperty(key, "target", { value: field });
    root.dispatchEvent(key);
    assert.equal(field.value, "10");
  } finally {
    if (saved === undefined) delete globalThis.document;
    else globalThis.document = saved;
  }
});

test("nudgeNumber preserves fractional min/max bounds and scales step=any fields safely", async () => {
  const { nudgeNumber } = await import("../anasim/web_assets/stepping.js");

  // Clamping to min=0.001 keeps full precision instead of rounding down to "0".
  const bolus = makeField({ min: "0.001", max: "1000", value: "0.05", dataStep: "0.1" });
  nudgeNumber(bolus, -1);
  assert.equal(bolus.value, "0.001");
  nudgeNumber(bolus, 1);
  assert.equal(bolus.value, "0.1");

  // step="any" micro-dose fields infer a fine fractional step instead of jumping by 1.
  const micro = makeField({ min: "0", max: "1", value: "0.03", step: "any" });
  nudgeNumber(micro, 1);
  assert.equal(micro.value, "0.035");

  // Fractional max < 1 never shrinks or overflows on ArrowUp.
  const frac = makeField({ min: "0", max: "0.4", value: "0.4", step: "any" });
  nudgeNumber(frac, 1);
  assert.equal(frac.value, "0.4");
  nudgeNumber(frac, -1);
  assert.equal(frac.value, "0.39");
});

test("connect in pyodide mode adopts an early-booted worker and replays queued messages in order", async (t) => {
  const { connect } = await import("../anasim/web_assets/transport.js");
  const savedDoc = globalThis.document;
  const savedWin = globalThis.window;
  globalThis.document = {
    querySelector: (sel) => (sel === 'meta[name="anasim-backend"]' ? { content: "pyodide" } : null),
  };
  t.after(() => {
    if (savedDoc === undefined) delete globalThis.document;
    else globalThis.document = savedDoc;
    if (savedWin === undefined) delete globalThis.window;
    else globalThis.window = savedWin;
  });

  // 1. Queued messages flush after connect() settles, and post-ready worker error becomes "error".
  const fakeWorker = { onmessage: null, onerror: null };
  globalThis.window = {
    __anasimWorker: {
      w: fakeWorker,
      q: [
        { data: { type: "load_progress", stage: 1, label: "Loading runtime" } },
        { data: { type: "ready", catalog: { version: "1.0" } } },
        { data: { type: "_worker_error" } },
      ],
    },
  };
  let assignedTransport = null;
  const seenDuringReplay = [];
  const received = [];
  assignedTransport = await connect((event) => {
    seenDuringReplay.push(assignedTransport);
    received.push(event.data);
  });
  assert.equal(assignedTransport, fakeWorker);
  assert.equal(globalThis.window.__anasimWorker, undefined);
  await Promise.resolve();
  await Promise.resolve();
  assert.deepEqual(
    received.map((m) => m.type),
    ["load_progress", "ready", "error"],
  );
  assert.ok(seenDuringReplay.every((tr) => tr === fakeWorker));

  // 2. A buffered worker error before ready maps to "load_error".
  const failedWorker = { onmessage: null, onerror: null };
  globalThis.window = {
    __anasimWorker: { w: failedWorker, q: [{ data: { type: "_worker_error" } }] },
  };
  const failedMsgs = [];
  await connect((event) => failedMsgs.push(event.data));
  await Promise.resolve();
  await Promise.resolve();
  assert.deepEqual(failedMsgs.map((m) => m.type), ["load_error"]);
});
