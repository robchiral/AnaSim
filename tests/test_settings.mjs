// Exercise the editor state machine without launching a browser.
import assert from "node:assert/strict";
import test from "node:test";
import { SettingsEditor } from "../anasim/web_assets/settings.js";

class Field extends EventTarget {
  type = "number";
  value = "";
  disabled = false;
  classList = { toggle() {} };
  reportValidity() { return this.value !== "" && Number(this.value) >= 0; }
  edit(value) {
    this.value = value;
    this.dispatchEvent(new Event("input"));
  }
  key(key) {
    const event = new Event("keydown", { cancelable: true });
    event.key = key;
    this.dispatchEvent(event);
  }
}

function setupDom(t) {
  const saved = globalThis.document;
  globalThis.document = {
    createElement: () => ({ children: [{}, {}], remove() {} }),
  };
  t.after(() => {
    if (saved === undefined) delete globalThis.document;
    else globalThis.document = saved;
  });
  return { append() {} };
}

test("drafts survive snapshots and blur; Escape restores the latest accepted settings", async (t) => {
  const container = setupDom(t);
  const rate = new Field();
  const peep = new Field();
  let commands = 0;
  const editor = new SettingsEditor(container, [rate, peep], async () => { commands++; return true; });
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
  const target = new Field();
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
  const target = new Field();
  target.dataset = {};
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
      return { ok: true, json: async () => [{ type: "result", id: payload.id, ok: true }] };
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
  transport.postMessage({ type: "create", config: {} });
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
  assert.ok(cmdResult && cmdResult.ok === true);
});

test("SettingsEditor refresh keeps Apply and Cancel disabled while caseFrozen is true", (t) => {
  const container = setupDom(t);
  const target = new Field();
  target.dataset = { caseFrozen: "true" };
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
  const field = new Field();
  Object.assign(field, { min: "0", max: "15", dataset: { step: "0.5" } });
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
    globalThis.document = saved;
  }
});

test("Settings editors keep a field's original step for keyboard stepping", (t) => {
  const container = setupDom(t);
  const field = new Field();
  Object.assign(field, { step: "25", dataset: {} });
  new SettingsEditor(container, [field], async () => true);
  assert.equal(field.step, "any");
  assert.equal(field.dataset.step, "25");
});

test("nudgeNumber preserves fractional min/max bounds and scales step=any fields safely", async () => {
  const { nudgeNumber } = await import("../anasim/web_assets/stepping.js");

  // Clamping to min=0.001 keeps full precision instead of rounding down to "0".
  const bolus = new Field();
  Object.assign(bolus, { min: "0.001", max: "1000", value: "0.05", dataset: { step: "0.1" } });
  nudgeNumber(bolus, -1);
  assert.equal(bolus.value, "0.001");
  nudgeNumber(bolus, 1);
  assert.equal(bolus.value, "0.1");

  // step="any" micro-dose fields infer a fine fractional step instead of jumping by 1.
  const micro = new Field();
  Object.assign(micro, { min: "0", max: "1", value: "0.03", dataset: {}, getAttribute: () => "any" });
  nudgeNumber(micro, 1);
  assert.equal(micro.value, "0.035");

  // Fractional max < 1 never shrinks or overflows on ArrowUp.
  const frac = new Field();
  Object.assign(frac, { min: "0", max: "0.4", value: "0.4", dataset: {}, getAttribute: () => "any" });
  nudgeNumber(frac, 1);
  assert.equal(frac.value, "0.4");
  nudgeNumber(frac, -1);
  assert.equal(frac.value, "0.39");
});
