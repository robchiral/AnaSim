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
    const worker = new Worker("worker.js", { type: "module" });
    let ready = false;
    worker.onmessage = (event) => {
      if (event.data.type === "ready") ready = true;
      onmessage(event);
    };
    worker.onerror = () => onmessage({ data: {
      type: ready ? "error" : "load_error", message: "The simulation worker stopped. Reload to restart.",
    } });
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
    if (message.type === "create") this.failed = false;
    if (this.failed) {
      if (message.type === "cmd") this.onmessage({ data: {
        type: "result", id: message.id, error: "Connection closed. Reload to reconnect.",
      } });
      return;
    }
    clearTimeout(this.timer);
    try {
      const response = await fetch("api", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...message, client: this.client }),
      });
      const messages = await response.json();
      if (!response.ok) throw new Error(messages.error);
      let stopped = false;
      for (const data of messages) {
        if (data.type === "tick") this.running = Boolean(data.snap?.running && !data.snap?.ended);
        else if (data.type === "ready") this.running = false;
        this.onmessage({ data });
        if (data.type === "result") await Promise.resolve();
        if (data.type === "error") stopped = true;
      }
      if (!stopped) this.timer = setTimeout(() => this.postMessage({ type: "poll" }), this.running ? 50 : 5000);
    } catch (error) {
      const isCreate = message.type === "create";
      if (!isCreate) this.failed = true;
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
