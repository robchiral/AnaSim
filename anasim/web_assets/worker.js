// Runs Pyodide and one anasim.web.WebSession in a module worker.

const TICK_MS = 50;
const WAVE_CHANNELS = ["ecg", "pleth", "co2", "art", "paw", "flow", "cvp"];
const EMPTY_WAVES = { ecg: [], pleth: [], co2: [], art: [], paw: [], flow: [], cvp: [] };
// Build script inlines package/pyodide URLs here to eliminate a build.json fetch round-trip.
const INLINED_BUILD = null;

let pyodide = null;
let webModule = null;
let runtimeReady = null;
let runtimeLoaded = false;
let session = null;
let timer = null;
let lastTick = 0;
let messageQueue = Promise.resolve();

const post = (message, transfer) => self.postMessage(message, transfer);

// Keep the last line of a Python traceback, without the exception type.
function describe(error) {
  const lines = String(error && error.message ? error.message : error).trim().split("\n");
  return lines[lines.length - 1].replace(/^\w+(Error|Exception): /, "");
}

async function fetchOk(url, opts) {
  const response = await fetch(url, opts);
  if (!response.ok) {
    throw new Error(`Failed to fetch ${url} (${response.status})`);
  }
  return response;
}

function startRuntimePreload(numpyPromise = null) {
  if (runtimeLoaded) return Promise.resolve();
  if (!runtimeReady) {
    const loadNumpy = numpyPromise ?? pyodide.loadPackage(["numpy"], { messageCallback: () => {} });
    const pending = loadNumpy
      .then(() => {
        webModule = pyodide.pyimport("anasim.web");
        runtimeLoaded = true;
      })
      .catch((error) => {
        if (runtimeReady === pending) runtimeReady = null;
        throw error;
      });
    runtimeReady = pending;
  }
  return runtimeReady;
}

async function load() {
  post({ type: "load_progress", stage: 1, label: "Loading runtime" });
  const fetchOpts = { mode: "cors", credentials: "same-origin" };
  const build = INLINED_BUILD ?? await (await fetchOk("build.json", { cache: "no-cache", ...fetchOpts })).json();
  const rawBase = build.pyodide.endsWith("/") ? build.pyodide : `${build.pyodide}/`;
  const pyodideBase = new URL(rawBase, self.location.href).href;
  const archivePromise = fetchOk(build.package, { ...fetchOpts, priority: "high" }).then((response) => response.arrayBuffer());
  archivePromise.catch(() => {});

  // Start all Pyodide runtime assets immediately in parallel and hand the in-flight
  // Responses directly to loadPyodide so nothing is fetched twice.
  const origFetch = self.fetch.bind(self);
  const prefetched = new Map();
  const restoreFetch = () => {
    prefetched.clear();
    self.fetch = origFetch;
  };
  const prefetch = (url, opts) => {
    const req = origFetch(url, opts);
    req.catch(() => {});
    prefetched.set(url, req);
    return req;
  };
  self.fetch = (input, init) => {
    const key = typeof input === "string" ? input : (input instanceof URL ? input.href : input?.url);
    if (key && prefetched.has(key)) {
      const hit = prefetched.get(key);
      prefetched.delete(key);
      if (prefetched.size === 0) self.fetch = origFetch;
      return hit;
    }
    return origFetch(input, init);
  };

  try {
    const wasmUrl = new URL("pyodide.asm.wasm", pyodideBase).href;
    const stdlibUrl = new URL("python_stdlib.zip", pyodideBase).href;
    prefetch(wasmUrl, { ...fetchOpts, priority: "high" });
    prefetch(stdlibUrl, { ...fetchOpts, priority: "high" });

    const pyodideModulePromise = import(`${pyodideBase}pyodide.mjs`);
    const asmModulePromise = import(`${pyodideBase}pyodide.asm.mjs`);
    asmModulePromise.catch(() => {});
    const createPyodideModule = asmModulePromise.then((mod) => mod.default);
    createPyodideModule.catch(() => {});
    const lockPromise = origFetch(`${pyodideBase}pyodide-lock.json`, { ...fetchOpts, priority: "high" }).then((response) => {
      if (!response.ok) throw new Error(`Failed to fetch pyodide-lock.json (${response.status})`);
      return response.json();
    });
    lockPromise.catch(() => {});

    const { loadPyodide } = await pyodideModulePromise;
    pyodide = await loadPyodide({
      indexURL: pyodideBase,
      lockFileContents: lockPromise,
      packageBaseUrl: pyodideBase,
      createPyodideModule,
    });
  } finally {
    restoreFetch();
  }
  post({ type: "load_progress", stage: 2, label: "Loading libraries" });
  const numpyPromise = pyodide.loadPackage(["numpy"], { messageCallback: () => {} });
  numpyPromise.catch(() => {});
  pyodide.FS.writeFile("/home/pyodide/anasim.zip", new Uint8Array(await archivePromise));
  pyodide.runPython("import sys; sys.path.insert(0, '/home/pyodide/anasim.zip')");
  post({ type: "load_progress", stage: 3, label: "Preparing simulator" });
  const catalogModule = pyodide.pyimport("anasim.web_catalog");
  try {
    post({ type: "ready", catalog: JSON.parse(catalogModule.catalog()) });
  } finally {
    catalogModule.destroy();
  }
  // Finish loading numpy and warming the engine runtime while the user is on Setup.
  startRuntimePreload(numpyPromise).catch(() => {});
}

function closeSession() {
  clearTimeout(timer);
  timer = null;
  if (session) {
    try {
      session.close();
    } finally {
      session.destroy();
      session = null;
    }
  }
}

const DOWNLOAD_CHUNK_BYTES = 4 * 1024 * 1024;

function readStagedDownloadFile(path, fs = pyodide.FS) {
  const stat = fs.stat(path);
  const fd = fs.open(path, "r");
  const chunks = [];
  let offset = 0;
  try {
    while (offset < stat.size) {
      const len = Math.min(DOWNLOAD_CHUNK_BYTES, stat.size - offset);
      const buf = new Uint8Array(len);
      const n = fs.read(fd, buf, 0, len, offset);
      if (n <= 0) break;
      chunks.push(n === len ? buf : buf.slice(0, n));
      offset += n;
    }
  } finally {
    fs.close(fd);
  }
  if (offset !== stat.size) {
    throw new Error(`Incomplete staged CSV read (${offset} of ${stat.size} bytes)`);
  }
  try {
    fs.unlink(path);
  } catch {
    // Cleanup failure must not drop already-read CSV bytes.
  }
  return chunks;
}

export function takeDownloadPayload(meta, activeSession = session, fs = pyodide?.FS) {
  const path = typeof activeSession.take_download_path === "function" ? activeSession.take_download_path() : null;
  if (path) {
    let chunks;
    try {
      chunks = readStagedDownloadFile(path, fs);
    } catch (error) {
      let pending = true;
      if (typeof activeSession.release_staged_download === "function") {
        const res = activeSession.release_staged_download(false, describe(error), false);
        if (typeof res === "boolean") pending = res;
      }
      return { error: describe(error), pending };
    }
    if (typeof activeSession.release_staged_download === "function") {
      activeSession.release_staged_download(true);
    }
    const dl = { filename: meta.filename, chunks };
    if (meta.actions_filename && meta.actions_jsonl) {
      dl.actions_filename = meta.actions_filename;
      dl.actions_jsonl = meta.actions_jsonl;
    }
    return { dl, transfer: chunks.map((chunk) => chunk.buffer) };
  }
  const proxy = activeSession.take_download_buffer();
  if (!proxy) return null;
  let bytes;
  try {
    const view = proxy.getBuffer("u8");
    try {
      bytes = new Uint8Array(view.data);
    } finally {
      view.release();
    }
  } finally {
    proxy.destroy();
  }
  const dl = { filename: meta.filename, bytes };
  if (meta.actions_filename && meta.actions_jsonl) {
    dl.actions_filename = meta.actions_filename;
    dl.actions_jsonl = meta.actions_jsonl;
  }
  return { dl, transfer: [bytes.buffer] };
}

// Post a snapshot; only running sessions need another timer tick.
function snapshot(realDt) {
  try {
    const snap = JSON.parse(session.advance_packed(realDt));
    const transfer = [];
    if (snap.download?.binary) {
      const staged = takeDownloadPayload(snap.download);
      if (staged?.dl) {
        snap.download = staged.dl;
        transfer.push(...staged.transfer);
      } else {
        snap.download = null;
        if (staged?.error) {
          snap.pending_download = Boolean(staged.pending ?? true);
          const note = `Could not export recording: ${staged.error}. Click Retry download to recover the saved file.`;
          snap.notice = snap.notice ? `${snap.notice} ${note}` : note;
        }
      }
    }
    const waveProxy = session.take_wave_buffer();
    if (waveProxy) {
      let flat;
      let n;
      try {
        const view = waveProxy.getBuffer("f32");
        try {
          flat = new Float32Array(view.data);
          n = flat.length / WAVE_CHANNELS.length;
        } finally {
          view.release();
        }
      } finally {
        waveProxy.destroy();
      }
      const waves = {};
      for (let i = 0; i < WAVE_CHANNELS.length; i++) {
        waves[WAVE_CHANNELS[i]] = flat.subarray(i * n, (i + 1) * n);
      }
      snap.waves = waves;
      transfer.push(flat.buffer);
    } else {
      snap.waves = EMPTY_WAVES;
    }
    post({ type: "tick", snap }, transfer.length ? transfer : undefined);
    return snap.running;
  } catch (error) {
    closeSession();
    post({ type: "error", message: describe(error) });
    return false;
  }
}

function tick() {
  timer = null;
  const now = performance.now();
  const realDt = (now - lastTick) / 1000;
  lastTick = now;
  if (snapshot(realDt)) {
    const elapsed = performance.now() - now;
    timer = setTimeout(tick, Math.max(0, TICK_MS - elapsed));
  }
}

async function create(params) {
  await startRuntimePreload();
  const pyParams = pyodide.toPy(params);
  let next;
  let info;
  try {
    next = webModule.WebSession(pyParams);
    info = JSON.parse(next.info());
  } catch (error) {
    next?.destroy();
    throw error;
  } finally {
    pyParams.destroy();
  }
  closeSession();
  session = next;
  post({ type: "created", info });
  lastTick = performance.now();
  tick();
}

async function handleMessage(data) {
  if (data.type === "create") {
    try {
      await create(data.params);
    } catch (error) {
      post({ type: "create_error", message: describe(error) });
    }
  } else if (data.type === "cmd") {
    if (!session) {
      post({ type: "result", id: data.id, error: "The simulation has stopped. Start a new session to continue." });
      return;
    }
    try {
      let value = JSON.parse(session.command_packed(data.name, JSON.stringify(data.args || {})));
      if (value?.binary) {
        const staged = takeDownloadPayload(value);
        if (staged?.dl) {
          post({ type: "result", id: data.id, value: staged.dl }, staged.transfer);
        } else if (staged?.error) {
          post({
            type: "result",
            id: data.id,
            error: `Could not export recording: ${staged.error}. Retry download to recover the saved file.`,
          });
        } else {
          post({ type: "result", id: data.id, value: null });
        }
      } else {
        post({ type: "result", id: data.id, value });
      }
    } catch (error) {
      post({ type: "result", id: data.id, error: describe(error) });
      return;
    }
    const running = snapshot(0);
    if (!running) {
      clearTimeout(timer);
      timer = null;
    } else if (timer === null) {
      lastTick = performance.now();
      timer = setTimeout(tick, TICK_MS);
    }
  }
}

if (typeof self !== "undefined" && typeof self.postMessage === "function") {
  self.onmessage = ({ data }) => {
    messageQueue = messageQueue.then(() => handleMessage(data));
  };

  load().catch((error) => post({ type: "load_error", message: describe(error) }));
}
