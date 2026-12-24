// Browser-side implementations of the tools the model can call (schemas: server/tools.py).
// Each receives the parsed arguments and returns a JSON-serialisable result for the model.

const WMO = {
  0: "clear sky", 1: "mainly clear", 2: "partly cloudy", 3: "overcast", 45: "fog", 48: "freezing fog",
  51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
  61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "freezing rain",
  71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains", 80: "light showers", 81: "showers",
  82: "violent showers", 85: "snow showers", 86: "heavy snow showers", 95: "thunderstorm",
  96: "thunderstorm with hail", 99: "thunderstorm with heavy hail",
};

export function createTools(ui) {
  const todos = loadTodos();
  ui.renderTodos(todos);
  let timerSeq = 0;

  function loadTodos() {
    try { return JSON.parse(localStorage.getItem("lfm3-todos") || "[]"); } catch { return []; }
  }
  function saveTodos() {
    try { localStorage.setItem("lfm3-todos", JSON.stringify(todos)); } catch { /* storage unavailable */ }
    ui.renderTodos(todos);
  }
  ui.onTodoToggle = (i) => { if (todos[i]) { todos[i].done = !todos[i].done; saveTodos(); } };
  ui.onTodoClear = () => { todos.splice(0, todos.length, ...todos.filter((t) => !t.done)); saveTodos(); };

  return {
    get_current_time() {
      const now = new Date();
      return {
        local_time: now.toLocaleString(undefined, { dateStyle: "full", timeStyle: "short" }),
        time_zone: Intl.DateTimeFormat().resolvedOptions().timeZone,
        iso: now.toISOString(),
      };
    },

    async get_weather({ city }) {
      if (!city) return { error: "city is required" };
      const geo = await fetch(
        `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=1&language=en`,
      ).then((r) => r.json());
      const place = geo.results && geo.results[0];
      if (!place) return { error: `no city named ${city}` };
      const wx = await fetch(
        `https://api.open-meteo.com/v1/forecast?latitude=${place.latitude}&longitude=${place.longitude}` +
          "&current=temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
      ).then((r) => r.json());
      const c = wx.current;
      return {
        city: place.name, country: place.country,
        condition: WMO[c.weather_code] ?? `code ${c.weather_code}`,
        temperature_c: c.temperature_2m, feels_like_c: c.apparent_temperature,
        humidity_pct: c.relative_humidity_2m, wind_kmh: c.wind_speed_10m,
      };
    },

    set_timer({ seconds, label }) {
      const secs = Math.max(1, Math.min(24 * 3600, Math.round(Number(seconds) || 0)));
      const id = ++timerSeq;
      ui.addTimer({ id, label: label || `Timer ${id}`, endsAt: Date.now() + secs * 1000, seconds: secs });
      return { ok: true, timer_id: id, seconds: secs, label: label || `Timer ${id}` };
    },

    add_todo({ item }) {
      if (!item) return { error: "item is required" };
      todos.push({ text: String(item), done: false });
      saveTodos();
      return { ok: true, count: todos.length };
    },

    list_todos() {
      return { items: todos.map((t) => ({ item: t.text, done: t.done })) };
    },

    set_volume({ volume }) {
      const v = Math.max(0, Math.min(100, Math.round(Number(volume))));
      if (Number.isNaN(v)) return { error: "volume must be a number 0-100" };
      ui.setVolume(v);
      return { ok: true, volume: v };
    },

    set_theme({ mode, accent }) {
      const applied = {};
      if (mode === "light" || mode === "dark") { ui.setThemeMode(mode); applied.mode = mode; }
      if (accent) {
        if (!CSS.supports("color", accent)) return { error: `unknown color ${accent}`, ...applied };
        ui.setAccent(accent);
        applied.accent = accent;
      }
      return { ok: true, ...applied };
    },
  };
}

export async function runTool(tools, name, args) {
  const fn = tools[name];
  if (!fn) return { error: `unknown tool ${name}` };
  try {
    return await fn(args || {});
  } catch (e) {
    return { error: String(e && e.message ? e.message : e) };
  }
}
