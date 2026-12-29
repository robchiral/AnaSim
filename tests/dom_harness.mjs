import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";

const VOID_TAGS = new Set([
  "area", "base", "br", "col", "embed", "hr", "img", "input",
  "link", "meta", "param", "source", "track", "wbr",
]);

const toDataAttr = (prop) => `data-${prop.replace(/[A-Z]/g, (c) => `-${c.toLowerCase()}`)}`;

const HTML_ENTITIES = { "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": '"', "&#39;": "'", "&nbsp;": "\u00a0" };
const decodeEntities = (text) => text.replace(/&(amp|lt|gt|quot|#39|nbsp);/g, (m) => HTML_ENTITIES[m] ?? m);

function splitTopLevel(str, delimiter) {
  const out = [];
  let depth = 0, quote = "", start = 0;
  for (let i = 0; i < str.length; i++) {
    const ch = str[i];
    if (quote) {
      if (ch === quote) quote = "";
      continue;
    }
    if (ch === '"' || ch === "'") quote = ch;
    else if (ch === "(" || ch === "[") depth++;
    else if ((ch === ")" || ch === "]") && depth > 0) depth--;
    else if (depth === 0 && (delimiter === " " ? /\s/.test(ch) : ch === delimiter)) {
      const part = str.slice(start, i).trim();
      if (part) out.push(part);
      start = i + 1;
    }
  }
  const tail = str.slice(start).trim();
  if (tail) out.push(tail);
  return out;
}

const SELECTOR_CACHE = new Map();

function compileSimpleSelector(sel) {
  const isMatch = /^:is\((.*)\)$/i.exec(sel);
  if (isMatch) {
    return { any: splitTopLevel(isMatch[1], ",").map(compileSimpleSelector) };
  }
  const m = /^([a-z0-9-]+)?((?:#[\w-]+|\.[\w-]+|\[[\w-]+(?:=["']?[^"'\]]*["']?)?\])*)$/i.exec(sel);
  if (!m) return null;
  const tag = m[1] ? m[1].toLowerCase() : null;
  let id = null;
  const classes = [];
  const attrs = [];
  for (const part of m[2].matchAll(/#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:=["']?([^"'\]]*)["']?)?\]/g)) {
    if (part[1]) id = part[1];
    else if (part[2]) classes.push(part[2]);
    else if (part[3]) attrs.push([part[3], part[4]]);
  }
  return { tag, id, classes, attrs };
}

function matchCompiledSimple(el, spec) {
  if (!spec) return false;
  if (spec.any) return spec.any.some((sub) => matchCompiledSimple(el, sub));
  if (spec.tag && el.tag !== spec.tag) return false;
  if (spec.id && el.id !== spec.id) return false;
  for (let i = 0; i < spec.classes.length; i++) {
    if (!el.classList.contains(spec.classes[i])) return false;
  }
  for (let i = 0; i < spec.attrs.length; i++) {
    const [name, val] = spec.attrs[i];
    if (!(name in el.attrs)) return false;
    if (val !== undefined && el.attrs[name] !== val) return false;
  }
  return true;
}

function compileSelector(selector) {
  let compiled = SELECTOR_CACHE.get(selector);
  if (!compiled) {
    compiled = splitTopLevel(selector, ",").map((group) =>
      splitTopLevel(group, " ").map(compileSimpleSelector)
    );
    SELECTOR_CACHE.set(selector, compiled);
  }
  return compiled;
}

function matchesSelector(el, selector) {
  const groups = compileSelector(selector);
  for (let g = 0; g < groups.length; g++) {
    const parts = groups[g];
    if (!parts.length || !matchCompiledSimple(el, parts[parts.length - 1])) continue;
    let cur = el.parentElement;
    let matched = true;
    for (let i = parts.length - 2; i >= 0; i--) {
      while (cur && !matchCompiledSimple(cur, parts[i])) cur = cur.parentElement;
      if (!cur) {
        matched = false;
        break;
      }
      cur = cur.parentElement;
    }
    if (matched) return true;
  }
  return false;
}

export class MockElement extends EventTarget {
  constructor(tag = "div") {
    super();
    this.tag = tag.toLowerCase();
    this.id = "";
    this.className = "";
    this.attrs = {};
    this.children = [];
    this.parentElement = null;
    this.textContent = "";
    this.type = this.tag === "input" ? "text" : "";
    this.disabled = false;
    this.hidden = false;
    this.open = false;
    this.checked = false;
    this.selected = false;
    this.required = false;
    this.min = "";
    this.max = "";
    this.step = "";
    this.title = "";
    this.scope = "";
    this.tabIndex = 0;
    this._value = undefined;
    this._styles = {};
    this.style = {
      setProperty: (k, v) => { this._styles[k] = String(v); },
      getPropertyValue: (k) => this._styles[k] ?? "",
    };
    this.classList = {
      contains: (cls) => this.className.split(/\s+/).includes(cls),
      add: (cls) => {
        if (!this.classList.contains(cls)) {
          this.className = this.className ? `${this.className} ${cls}` : cls;
        }
      },
      remove: (cls) => {
        this.className = this.className.split(/\s+/).filter((c) => c && c !== cls).join(" ");
      },
      toggle: (cls, force) => {
        const shouldAdd = force ?? !this.classList.contains(cls);
        if (shouldAdd) this.classList.add(cls);
        else this.classList.remove(cls);
      },
    };
    this.dataset = new Proxy({}, {
      get: (_, prop) => (typeof prop === "string" ? this.attrs[toDataAttr(prop)] : undefined),
      set: (_, prop, val) => { this.attrs[toDataAttr(prop)] = String(val); return true; },
      deleteProperty: (_, prop) => { delete this.attrs[toDataAttr(prop)]; return true; },
      has: (_, prop) => typeof prop === "string" && toDataAttr(prop) in this.attrs,
    });
  }

  get value() {
    if (this.tag === "select") {
      if (this._value !== undefined) return this._value;
      const opts = this.options;
      const sel = opts.find((o) => o.selected) ?? opts[0];
      return sel ? sel.value : "";
    }
    if (this.tag === "option") {
      return this._value !== undefined ? this._value : this.textContent;
    }
    return this._value ?? "";
  }

  set value(v) {
    this._value = String(v);
  }

  get text() { return this.textContent; }
  set text(v) { this.textContent = String(v); }

  get options() {
    return this.children.filter((c) => c.tag === "option");
  }

  get selectedOptions() {
    if (this.tag !== "select") return [];
    const cur = this.value;
    const match = this.options.find((o) => o.value === cur) ?? this.options[0];
    return match ? [match] : [];
  }

  get tHead() {
    return this.children.find((c) => c.tag === "thead") ?? null;
  }

  get tBodies() {
    return this.children.filter((c) => c.tag === "tbody");
  }

  set innerHTML(markup) {
    this.replaceChildren(...parseFragment(markup));
  }

  getAttribute(name) {
    return name in this.attrs ? this.attrs[name] : null;
  }

  removeAttribute(name) {
    delete this.attrs[name];
    if (name === "hidden") this.hidden = false;
    else if (name === "disabled") this.disabled = false;
    else if (name === "open") this.open = false;
    else if (name === "checked") this.checked = false;
    else if (name === "selected") this.selected = false;
    else if (name === "required") this.required = false;
  }

  setAttribute(name, value) {
    const str = String(value);
    this.attrs[name] = str;
    if (name === "id") this.id = str;
    else if (name === "class") this.className = str;
    else if (name === "type") this.type = str;
    else if (name === "value") this._value = str;
    else if (name === "min") this.min = str;
    else if (name === "max") this.max = str;
    else if (name === "step") this.step = str;
    else if (name === "title") this.title = str;
    else if (name === "hidden") this.hidden = true;
    else if (name === "disabled") this.disabled = true;
    else if (name === "open") this.open = true;
    else if (name === "checked") this.checked = true;
    else if (name === "selected") this.selected = true;
    else if (name === "required") this.required = true;
  }

  append(...nodes) {
    for (const node of nodes) {
      if (node instanceof MockElement) {
        if (node.parentElement) node.remove();
        node.parentElement = this;
        this.children.push(node);
      }
    }
  }

  prepend(...nodes) {
    const els = [];
    for (const node of nodes) {
      if (node instanceof MockElement) {
        if (node.parentElement) node.remove();
        node.parentElement = this;
        els.push(node);
      }
    }
    this.children.unshift(...els);
  }

  insertBefore(node, refNode) {
    if (!(node instanceof MockElement)) return node;
    if (node.parentElement) node.remove();
    node.parentElement = this;
    const idx = refNode ? this.children.indexOf(refNode) : -1;
    if (idx < 0) this.children.push(node);
    else this.children.splice(idx, 0, node);
    return node;
  }

  replaceChildren(...nodes) {
    for (const child of this.children) child.parentElement = null;
    this.children = [];
    if (this.tag === "select") this._value = undefined;
    this.append(...nodes);
  }

  add(option) {
    this.append(option);
  }

  remove() {
    if (!this.parentElement) return;
    const idx = this.parentElement.children.indexOf(this);
    if (idx >= 0) this.parentElement.children.splice(idx, 1);
    this.parentElement = null;
  }

  contains(node) {
    let cur = node;
    while (cur) {
      if (cur === this) return true;
      cur = cur.parentElement;
    }
    return false;
  }

  closest(selector) {
    let cur = this;
    while (cur) {
      if (matchesSelector(cur, selector)) return cur;
      cur = cur.parentElement;
    }
    return null;
  }

  querySelectorAll(selector) {
    const out = [];
    const walk = (node) => {
      for (const child of node.children) {
        if (matchesSelector(child, selector)) out.push(child);
        walk(child);
      }
    };
    walk(this);
    return out;
  }

  querySelector(selector) {
    return this.querySelectorAll(selector)[0] ?? null;
  }

  focus() {
    if (globalThis.document) globalThis.document.activeElement = this;
  }

  select() {}

  reportValidity() {
    if (this.disabled) return true;
    const raw = String(this.value ?? "").trim();
    if (this.required && raw === "") return false;
    if (this.type === "number" && raw !== "") {
      const n = Number(raw);
      if (!Number.isFinite(n)) return false;
      if (this.min !== "" && this.min !== undefined && Number.isFinite(Number(this.min)) && n < Number(this.min)) {
        return false;
      }
      if (this.max !== "" && this.max !== undefined && Number.isFinite(Number(this.max)) && n > Number(this.max)) {
        return false;
      }
    }
    return true;
  }

  edit(val) {
    this.value = val;
    this.dispatchEvent(new Event("input"));
  }
}

export function parseFragment(markup) {
  const root = new MockElement("#fragment");
  const stack = [root];
  const tokenRe = /<!--[\s\S]*?-->|<!doctype[^>]*>|<\/([a-z0-9-]+)\s*>|<([a-z0-9-]+)((?:\s+[^<>]*?)?)\s*(\/?)>|([^<]+)/gi;
  for (const m of markup.matchAll(tokenRe)) {
    const [, closeTag, openTag, attrText, slash, text] = m;
    if (closeTag) {
      const target = closeTag.toLowerCase();
      for (let i = stack.length - 1; i > 0; i--) {
        if (stack[i].tag === target) {
          stack.length = i;
          break;
        }
      }
    } else if (openTag) {
      const el = new MockElement(openTag);
      if (attrText) {
        for (const a of attrText.matchAll(/([\w:-]+)(?:\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'=<>`]+)))?/g)) {
          el.setAttribute(a[1], a[2] ?? a[3] ?? a[4] ?? "");
        }
      }
      stack.at(-1).append(el);
      if (!slash && !VOID_TAGS.has(el.tag)) stack.push(el);
    } else if (text && text.trim()) {
      const cur = stack.at(-1);
      const decoded = decodeEntities(text.trim());
      cur.textContent = cur.textContent ? `${cur.textContent}${decoded}` : decoded;
    }
  }
  return [...root.children];
}

export function collectElementsById(root) {
  const map = new Map();
  const walk = (node) => {
    if (node.id) map.set(node.id, node);
    for (const child of node.children) walk(child);
  };
  walk(root);
  return map;
}

const INDEX_HTML = readFileSync(new URL("../anasim/web_assets/index.html", import.meta.url), "utf8");

export function createIndexDocument() {
  const root = new MockElement("#document");
  root.replaceChildren(...parseFragment(INDEX_HTML));
  const elements = collectElementsById(root);
  return { root, elements };
}

export function resolvePython() {
  if (process.env.PYTHON) return process.env.PYTHON;
  const venv = fileURLToPath(new URL("../.venv/bin/python", import.meta.url));
  return existsSync(venv) ? venv : "python3";
}
