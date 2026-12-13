// Explicit edits survive snapshots and focus changes until applied or cancelled.
export class SettingsEditor {
  constructor(container, fields, apply, onChange = () => {}) {
    this.fields = fields;
    this.apply = apply;
    this.onChange = onChange;
    this.values = new Map();
    this.dirty = false;
    this.pending = false;
    this._pendingDisabled = null;
    this.destroyed = false;
    this.listeners = new AbortController();
    this.toolbar = document.createElement("div");
    this.toolbar.className = "setting-actions";
    this.toolbar.hidden = true;
    this.toolbar.innerHTML = `<button type="button" class="btn primary">Apply</button>
      <button type="button" class="btn outlined">Cancel</button>`;
    [this.applyButton, this.cancelButton] = this.toolbar.children;
    container.append(this.toolbar);
    this.applyButton.onclick = () => this.submit();
    this.cancelButton.onclick = () => this.cancel();
    for (const field of fields) {
      if (field.type === "number") {
        field.required = true;
        // Arrow-key and wheel steps keep the original increment.
        if (field.dataset && field.dataset.step === undefined && field.step && field.step !== "any") field.dataset.step = field.step;
        // Model-derived settings need not lie on the spinner's original step grid,
        // unless the field explicitly enforces integer steps.
        field.step = field.dataset?.integerStep === "true" ? "1" : "any";
      }
      field.addEventListener("input", () => {
        this.dirty = true;
        this.refresh();
      }, { signal: this.listeners.signal });
      field.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === "Escape") {
          event.preventDefault();
          if (event.key === "Enter") this.submit();
          else this.cancel();
        }
      }, { signal: this.listeners.signal });
    }
  }

  destroy() {
    this.destroyed = true;
    if (this.pending && this._pendingDisabled) {
      this.fields.forEach((field, index) => {
        if (field.dataset) delete field.dataset.actionBusy;
        if (field.dataset?.caseFrozen !== "true") field.disabled = this._pendingDisabled[index];
      });
      this._pendingDisabled = null;
    }
    this.listeners.abort();
    this.toolbar.remove();
  }

  sync(field, value) {
    const text = String(value);
    if (!this.dirty && !this.pending && this.values.get(field) === text && field.value === text) return;
    this.values.set(field, text);
    if (!this.dirty && !this.pending && field.value !== text) field.value = text;
    this.markField(field);
  }

  markField(field) {
    const value = this.values.get(field);
    const edited = this.dirty && !field.disabled && value !== undefined && field.value !== value;
    field.classList.toggle("setting-edited", edited);
    const nextTitle = edited ? `Applied value ${value}` : "";
    const nextDesc = edited ? `Unapplied edit. Applied value ${value}.` : "";
    if (field.title !== nextTitle) field.title = nextTitle;
    if (field.ariaDescription !== nextDesc) field.ariaDescription = nextDesc;
  }

  refresh() {
    const frozen =
      this.applyButton.dataset?.caseFrozen === "true"
      || this.fields.some((field) => field.dataset?.caseFrozen === "true");
    this.toolbar.hidden = !this.dirty && !this.pending;
    this.applyButton.disabled = this.pending || frozen;
    this.cancelButton.disabled = this.pending || frozen;
    this.applyButton.textContent = this.pending ? "Applying…" : "Apply";
    for (const field of this.fields) this.markField(field);
    this.onChange();
  }

  cancel() {
    if (this.pending || !this.dirty) return;
    this.dirty = false;
    for (const [field, value] of this.values) field.value = value;
    this.refresh();
  }

  async submit() {
    if (!this.dirty || this.pending || this.destroyed) return;
    for (const field of this.fields) {
      if (!field.disabled && !field.reportValidity()) return;
    }
    this.pending = true;
    const disabled = this.fields.map((field) => field.disabled);
    this._pendingDisabled = disabled;
    this.fields.forEach((field, index) => {
      if (!disabled[index] && field.dataset) field.dataset.actionBusy = "true";
      field.disabled = true;
    });
    this.refresh();
    try {
      if (await this.apply() && !this.destroyed) this.dirty = false;
    } finally {
      this.pending = false;
      this._pendingDisabled = null;
      if (!this.destroyed) {
        this.fields.forEach((field, index) => {
          if (field.dataset) delete field.dataset.actionBusy;
          if (field.dataset?.caseFrozen !== "true") field.disabled = disabled[index];
        });
        this.refresh();
      }
    }
  }
}
