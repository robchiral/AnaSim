// Both runtimes use the same command/result and snapshot messages.
export async function connect(onmessage) {
  let backend = typeof document !== "undefined"
    ? document.querySelector?.('meta[name="anasim-backend"]')?.content
    : undefined;
  if (!backend) {
    const response = await fetch("runtime.json", { cache: "no-store" });
    if (!response.ok) throw new Error("Could not load the simulation runtime.");
    ({ backend } = await response.json());
  }
  if (backend === "pyodide") {
    const boot = typeof window !== "undefined" ? window.__anasimWorker : null;
    if (boot) delete window.__anasimWorker;
    const worker = boot ? boot.w : new Worker("worker.js", { type: "module" });
    let ready = false;
    const deliver = (event) => {
      if (event.data.type === "_worker_error") {
        onmessage({ data: {
          type: ready ? "error" : "load_error", message: "The simulation worker stopped. Reload to restart.",
        } });
        return;
      }
      if (event.data.type === "ready") ready = true;
      onmessage(event);
    };
    if (boot && boot.q.length) {
      const queued = boot.q.splice(0);
      worker.onmessage = (event) => queued.push(event);
      worker.onerror = () => queued.push({ data: { type: "_worker_error" } });
      // Wait two microtasks so `transport = await connect(...)` settles before replaying,
      // while still flushing ahead of any later macrotask worker events.
      queueMicrotask(() => queueMicrotask(() => {
        worker.onmessage = deliver;
        worker.onerror = () => deliver({ data: { type: "_worker_error" } });
        for (const event of queued) deliver(event);
      }));
    } else {
      worker.onmessage = deliver;
      worker.onerror = () => deliver({ data: { type: "_worker_error" } });
    }
    return worker;
  }
  if (backend !== "native") throw new Error(`Unknown runtime: ${backend}`);
  const transport = new NativeTransport(onmessage);
  // Let the caller store the transport before delivering any recovered session.
  queueMicrotask(() => transport.postMessage({ type: "init" }));
  return transport;
}

class NativeTransport {
  constructor(onmessage) {
    this.onmessage = onmessage;
    this.client = crypto.randomUUID();
    this.queue = Promise.resolve();
    this.timer = null;
    this.running = false;
    this.failed = false;
    window.addEventListener("pagehide", () => {
      clearTimeout(this.timer);
      fetch("api", {
        method: "POST", headers: { "Content-Type": "application/json" }, keepalive: true,
        body: JSON.stringify({ type: "detach", client: this.client }),
      }).catch(() => {});
    });
    window.addEventListener("pageshow", (event) => {
      if (event.persisted) location.reload();
    });
  }

  postMessage(message) {
    // Commands and polls stay ordered, with at most one request in flight.
    this.queue = this.queue.then(() => this.request(message));
  }

  async request(message) {
    const isCreate = message.type === "create";
    const wasFailed = this.failed;
    if (isCreate) this.failed = false;
    if (this.failed) {
      if (message.type === "cmd") this.onmessage({ data: {
        type: "result", id: message.id, error: "Connection closed. Reload to reconnect.",
      } });
      return;
    }
    clearTimeout(this.timer);
    this.timer = null;
    let gotResponse = false;
    let status = 0;
    try {
      const response = await fetch("api", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...message, client: this.client }),
      });
      gotResponse = true;
      status = response.status ?? 0;
      const messages = await response.json();
      if (!response.ok) throw new Error(messages.error);
      let stopped = false;
      for (const data of messages) {
        if (data.type === "tick") this.running = Boolean(data.snap?.running && !data.snap?.ended);
        else if (data.type === "ready") this.running = false;
        else if (data.type === "error") {
          this.running = false;
          stopped = true;
        }
        this.onmessage({ data });
        if (data.type === "result") await Promise.resolve();
      }
      if (!stopped) this.timer = setTimeout(() => this.postMessage({ type: "poll" }), this.running ? 50 : 5000);
    } catch (error) {
      const fatalCreate = isCreate && (wasFailed || !gotResponse || status === 409);
      if (!isCreate || fatalCreate) {
        this.failed = true;
        this.running = false;
      }
      const text = isCreate
        ? error.message
        : `${error.message}. Reload to reconnect. Local recordings remain on disk.`;
      if (message.type === "cmd") this.onmessage({ data: { type: "result", id: message.id, error: text } });
      const errorType =
        message.type === "init" ? "load_error" : isCreate ? "create_error" : "error";
      this.onmessage({ data: { type: errorType, message: text } });
      if (isCreate && !this.failed) {
        this.timer = setTimeout(() => this.postMessage({ type: "poll" }), this.running ? 50 : 5000);
      }
    }
  }
}
