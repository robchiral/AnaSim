// Arrow keys and the mouse wheel adjust a focused number field by its step, like
// turning a knob; Shift moves ten steps. Edits still need Apply where fields use it.

function stepOf(input) {
  const step = Number(input.dataset.step ?? input.getAttribute("step"));
  return Number.isFinite(step) && step > 0 ? step : 1;
}

function decimals(step) {
  const text = String(step);
  return text.includes(".") ? text.split(".")[1].length : 0;
}

export function nudgeNumber(input, direction, large = false) {
  const step = stepOf(input);
  const current = Number(input.value);
  const min = input.min === "" ? -Infinity : Number(input.min);
  const max = input.max === "" ? Infinity : Number(input.max);
  const start = input.value.trim() !== "" && Number.isFinite(current) ? current : Number.isFinite(min) ? min : 0;
  const raw = start + direction * step * (large ? 10 : 1);
  // Snap to the step grid so model-derived values return to round numbers.
  const snapped = direction > 0 ? Math.floor(raw / step + 1e-9) * step : Math.ceil(raw / step - 1e-9) * step;
  const next = Math.min(max, Math.max(min, snapped));
  const text = String(Number(next.toFixed(decimals(step))));
  if (text === input.value) return;
  input.value = text;
  input.dispatchEvent(new Event("input", { bubbles: true }));
  input.dispatchEvent(new Event("change", { bubbles: true }));
}

const editable = (input) => input?.type === "number" && !input.disabled && !input.readOnly;

export function enableNumberStepping(root = document) {
  root.addEventListener("keydown", (event) => {
    if ((event.key !== "ArrowUp" && event.key !== "ArrowDown") || event.altKey || event.ctrlKey || event.metaKey) return;
    if (!editable(event.target)) return;
    event.preventDefault();
    nudgeNumber(event.target, event.key === "ArrowUp" ? 1 : -1, event.shiftKey);
  });
  // Only a focused field takes the wheel, so scrolling the page never changes settings.
  root.addEventListener("wheel", (event) => {
    if (!editable(event.target) || event.target !== document.activeElement || !event.deltaY) return;
    event.preventDefault();
    nudgeNumber(event.target, event.deltaY < 0 ? 1 : -1, event.shiftKey);
  }, { passive: false });
}
