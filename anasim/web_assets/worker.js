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
        webModule.preload_runtime();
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
  const archivePromise = fetchOk(build.package, fetchOpts).then((response) => response.arrayBuffer());
  archivePromise.catch(() => {});
  const { loadPyodide } = await import(`${build.pyodide}pyodide.mjs`);
  pyodide = await loadPyodide({ indexURL: build.pyodide });
  post({ type: "load_progress", stage: 2, label: "Loading libraries" });
  const numpyPromise = pyodide.loadPackage(["numpy"], { messageCallback: () => {} });
  numpyPromise.catch(() => {});
  await pyodide.unpackArchive(await archivePromise, "zip");
  post({ type: "load_progress", stage: 3, label: "Preparing simulator" });
  webModule = pyodide.pyimport("anasim.web");
  post({ type: "ready", catalog: JSON.parse(webModule.catalog()) });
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

// Post a snapshot; only running sessions need another timer tick.
function snapshot(realDt) {
  try {
    const snap = JSON.parse(session.advance_packed(realDt));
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
      post({ type: "tick", snap }, [flat.buffer]);
    } else {
      snap.waves = EMPTY_WAVES;
      post({ type: "tick", snap });
    }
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
      const value = JSON.parse(session.command(data.name, JSON.stringify(data.args || {})));
      post({ type: "result", id: data.id, value });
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

self.onmessage = ({ data }) => {
  messageQueue = messageQueue.then(() => handleMessage(data));
};

load().catch((error) => post({ type: "load_error", message: describe(error) }));
