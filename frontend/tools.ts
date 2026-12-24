// Browser-side implementations of the tools the model can call (schemas: server/tools.py).
// Each receives the parsed arguments and returns a JSON-serialisable result for the model.

import { isRecord, type Fields } from "./protocol.ts";

export interface Timer {
  id: number;
  label: string;
  seconds: number;
  endsAt: number;
  fired: boolean;
  ringing: boolean;
}
export interface Todo {
  text: string;
  done: boolean;
}
export interface ToolUI {
  renderTodos(todos: readonly Todo[]): void;
  addTimer(timer: Timer): void;
  setVolume(value: number): void;
  setThemeMode(mode: "light" | "dark"): void;
  setAccent(color: string): void;
}
type Tools = Record<string, (args: Fields) => Fields | Promise<Fields>>;

async function fetchFields(url: string): Promise<Fields> {
  const response = await fetch(url);
  if (!response.ok) throw new Error("Weather service unavailable");
  const body: unknown = await response.json();
  if (!isRecord(body)) throw new Error("Invalid weather response");
  return body;
}

function isTodo(value: unknown): value is Todo {
  return isRecord(value) && typeof value.text === "string" && typeof value.done === "boolean";
}

function numeric(value: unknown): number {
  if (typeof value === "number" || (typeof value === "string" && value.trim())) return Number(value);
  return NaN;
}

const WMO: Record<number, string> = {
  0: "clear sky",
  1: "mainly clear",
  2: "partly cloudy",
  3: "overcast",
  45: "fog",
  48: "freezing fog",
  51: "light drizzle",
  53: "drizzle",
  55: "heavy drizzle",
  56: "freezing drizzle",
  57: "freezing drizzle",
  61: "light rain",
  63: "rain",
  65: "heavy rain",
  66: "freezing rain",
  67: "freezing rain",
  71: "light snow",
  73: "snow",
  75: "heavy snow",
  77: "snow grains",
  80: "light showers",
  81: "showers",
  82: "violent showers",
  85: "snow showers",
  86: "heavy snow showers",
  95: "thunderstorm",
  96: "thunderstorm with hail",
  99: "thunderstorm with heavy hail",
};

export function createTools(ui: ToolUI, storage?: Pick<Storage, "getItem" | "setItem">) {
  const todos = loadTodos();
  ui.renderTodos(todos);
  let timerSeq = 0;

  function loadTodos(): Todo[] {
    try {
      const stored: unknown = JSON.parse((storage ?? localStorage).getItem("lfm3-todos") ?? "[]");
      return Array.isArray(stored) ? stored.filter(isTodo) : [];
    } catch {
      return [];
    }
  }
  function saveTodos() {
    try {
      (storage ?? localStorage).setItem("lfm3-todos", JSON.stringify(todos));
    } catch {
      /* storage unavailable */
    }
    ui.renderTodos(todos);
  }
  const toggleTodo = (i: number) => {
    if (todos[i]) {
      todos[i].done = !todos[i].done;
      saveTodos();
    }
  };
  const clearDone = () => {
    todos.splice(0, todos.length, ...todos.filter((t) => !t.done));
    saveTodos();
  };

  const tools: Tools = {
    get_current_time() {
      const now = new Date();
      return {
        local_time: now.toLocaleString(undefined, { dateStyle: "full", timeStyle: "short" }),
        time_zone: Intl.DateTimeFormat().resolvedOptions().timeZone,
        iso: now.toISOString(),
      };
    },

    async get_weather({ city }) {
      if (typeof city !== "string" || !city.trim()) return { error: "city is required" };
      const geo = await fetchFields(
        `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=1&language=en`,
      );
      const place: unknown = Array.isArray(geo.results) ? geo.results[0] : undefined;
      if (!isRecord(place) || typeof place.latitude !== "number" || typeof place.longitude !== "number")
        return { error: `no city named ${city}` };
      const wx = await fetchFields(
        `https://api.open-meteo.com/v1/forecast?latitude=${place.latitude}&longitude=${place.longitude}` +
          "&current=temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
      );
      const c = wx.current;
      if (!isRecord(c) || typeof c.weather_code !== "number") return { error: "Invalid weather response" };
      return {
        city: place.name,
        country: place.country,
        condition: WMO[c.weather_code] ?? `code ${c.weather_code}`,
        temperature_c: c.temperature_2m,
        feels_like_c: c.apparent_temperature,
        humidity_pct: c.relative_humidity_2m,
        wind_kmh: c.wind_speed_10m,
      };
    },

    set_timer({ seconds, label }) {
      const duration = numeric(seconds);
      if (!Number.isFinite(duration)) return { error: "seconds must be a number" };
      const secs = Math.max(1, Math.min(24 * 3600, Math.round(duration)));
      const id = ++timerSeq;
      const name = typeof label === "string" && label ? label : "Timer " + String(id);
      ui.addTimer({
        id,
        label: name,
        fired: false,
        ringing: false,
        endsAt: Date.now() + secs * 1000,
        seconds: secs,
      });
      return { ok: true, timer_id: id, seconds: secs, label: name };
    },

    add_todo({ item }) {
      if (typeof item !== "string" || !item.trim()) return { error: "item is required" };
      todos.push({ text: item, done: false });
      saveTodos();
      return { ok: true, count: todos.length };
    },

    list_todos() {
      return { items: todos.map((t) => ({ item: t.text, done: t.done })) };
    },

    set_volume({ volume }) {
      const level = numeric(volume);
      if (!Number.isFinite(level)) return { error: "volume must be a number 0-100" };
      const v = Math.max(0, Math.min(100, Math.round(level)));
      ui.setVolume(v);
      return { ok: true, volume: v };
    },

    set_theme({ mode, accent }) {
      const applied: { mode?: string; accent?: string } = {};
      if (mode === "light" || mode === "dark") {
        ui.setThemeMode(mode);
        applied.mode = mode;
      }
      if (typeof accent === "string" && accent) {
        if (!CSS.supports("color", accent)) return { error: `unknown color ${accent}`, ...applied };
        ui.setAccent(accent);
        applied.accent = accent;
      }
      return { ok: true, ...applied };
    },
  };
  return { tools, toggleTodo, clearDone };
}

export async function runTool(tools: Tools, name: string, args: Fields): Promise<Fields> {
  const fn = Object.hasOwn(tools, name) ? tools[name] : undefined;
  if (!fn) return { error: `unknown tool ${name}` };
  try {
    return await fn(args);
  } catch (e) {
    return { error: e instanceof Error ? e.message : "Tool failed" };
  }
}
