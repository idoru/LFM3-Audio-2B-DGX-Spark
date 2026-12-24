import { BACKGROUND_CONTEXT as ctx } from "@earendil-works/chord/context";
import { createRegistry, Harness, type Conversation } from "@earendil-works/pi-durable";
import { openNodeSqliteStorage } from "@earendil-works/pi-durable/storage/sqlite/node";
import { type Fields } from "../frontend/protocol.ts";
import { modelsFor, replay, type Backend, type Turn } from "./provider.ts";
import { demoTools, edit, initial, Panel } from "./tools.ts";

export type Send = (message: Fields | Buffer) => void;

// One writer and one live cache per session. Socket attachment is deliberately independent.
export class Session {
  private harness!: Harness;
  private root!: Conversation;
  private readonly backend: Backend;
  private readonly emit: Send;
  private active: Turn | undefined;
  private done: Promise<void> | undefined;
  private count = 0;
  private speaking = false;
  private ready: Fields = {};

  private constructor(backend: Backend, emit: Send) {
    this.backend = backend;
    this.emit = emit;
  }

  static async open(file: string, backend: Backend, emit: Send) {
    const session = new Session(backend, emit);
    const registry = createRegistry();
    registry.install(demoTools(() => session.controls()));
    const models = modelsFor(
      backend,
      () => {
        if (!session.active) throw new Error("No active voice turn");
        return session.active;
      },
      emit,
    );
    const storage = await openNodeSqliteStorage(file);
    session.harness = await Harness.open(
      storage,
      { models, registry, settings: { toolExecution: "sequential", retry: { maxRetries: 0 } } },
      ctx,
    );
    try {
      session.root = await session.harness.root(ctx, {
        agent: { model: { provider: "lfm", modelId: "audio" }, maxTurns: 6, compaction: { enabled: false } },
      });
      // A lost stream cannot safely be continued from the middle. Settle pending work
      // before scheduling anything so an old call cannot speak or apply an effect twice.
      await session.root.abort(ctx);
      await session.rebuild();
      return session;
    } catch (error) {
      await session.harness.close(ctx);
      throw error;
    }
  }

  async state() {
    return (await this.harness.snapshot(Panel, ctx)) ?? initial();
  }
  async controls() {
    this.emit({ type: "controls", state: await this.state() });
  }
  async history() {
    return replay((await this.root.context(ctx)).messages);
  }

  private async rebuild() {
    this.speaking = false;
    const { history } = await this.history();
    this.ready = await this.backend.reset((await this.state()).voice, history);
  }

  async attach() {
    // Let a submitted turn finish across a reload. A half-recorded utterance was never submitted.
    await this.done;
    if (this.speaking) await this.rebuild();
    this.emit(this.ready);
    this.emit({ type: "history", items: (await this.history()).items });
    await this.controls();
  }

  private async stop() {
    if (this.active) {
      await this.root.abort(ctx);
      await this.done;
    }
  }

  private async reset(voice: boolean) {
    await this.stop();
    await this.root.reset(undefined, ctx);
    await this.root.commit(async (tx) => {
      (await tx.doc(Panel)).voice = voice;
    }, ctx);
    await this.rebuild();
    await this.attach();
  }

  private async prepare() {
    await this.stop();
    if (this.speaking) await this.rebuild();
    if (Number(this.ready.context_tokens) > Number(this.ready.max_context)) {
      await this.reset((await this.state()).voice);
      this.emit({ type: "notice", message: "Context full - starting a fresh conversation." });
    }
  }

  private async start(text: string, audio: boolean, stats: Fields = {}) {
    const turn: Turn = { id: ++this.count, audio, stats, reason: "stop", answer: "" };
    this.active = turn;
    this.emit({ type: "turn_start", turn: turn.id });
    const submission = await this.root.submit({ type: "input", content: text }, ctx);
    this.done = submission
      .wait(ctx)
      .then(async (settled) => {
        if (settled.status === "unanswered") {
          turn.reason = settled.reason === "aborted" ? "interrupted" : settled.reason;
          if (turn.reason !== "interrupted")
            this.emit({ type: "error", message: "Generation ended: " + turn.reason });
          // Drop uncommitted audio/text and incomplete tool markup after an interrupted round.
          await this.rebuild();
        } else {
          this.ready.context_tokens = turn.stats.context_tokens;
        }
        this.emit({
          type: "turn_end",
          turn: turn.id,
          text: turn.answer,
          stats: turn.stats,
          reason: turn.reason,
        });
      })
      .finally(() => {
        this.active = undefined;
      });
    this.done.catch((error: unknown) => {
      console.error(error);
      this.backend.close();
    });
  }

  async handle(m: Fields | Buffer) {
    if (Buffer.isBuffer(m)) {
      if (this.speaking && m.length % 2 === 0) this.backend.send(m);
      return;
    }
    switch (m.type) {
      case "reset":
        await this.reset(m.voice !== false);
        break;
      case "interrupt":
        await this.stop();
        break;
      case "text":
        if (typeof m.text === "string" && m.text.trim()) {
          await this.prepare();
          await this.start(m.text.trim(), false);
        }
        break;
      case "speech_start":
        await this.prepare();
        this.speaking = true;
        this.backend.send({ type: "speech_start" });
        break;
      case "speech_cancel":
        if (this.speaking) {
          await this.rebuild();
          this.emit({ type: "asr", text: "", final: true, cancelled: true });
        }
        break;
      case "speech_end":
        if (this.speaking) {
          this.speaking = false;
          const final = await this.backend.finishSpeech();
          this.emit(final);
          const text = typeof final.full === "string" && final.full ? final.full : "(unclear audio)";
          await this.start(text, true, { finalize_ms: final.finalize_ms });
        }
        break;
      case "zone":
      case "toggle":
      case "clear":
      case "volume":
        await this.root.commit(async (tx) => {
          edit(await tx.doc(Panel), m);
        }, ctx);
        if (m.type !== "zone") await this.controls();
        break;
    }
  }
  async idle() {
    await this.done;
  }
  async close() {
    try {
      await this.stop();
    } finally {
      this.backend.close();
      await this.harness.close(ctx);
    }
  }
}
