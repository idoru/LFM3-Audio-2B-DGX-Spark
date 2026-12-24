import { isRecord, type Fields } from "../frontend/protocol.ts";
async function fetchFields(url: string, signal: AbortSignal): Promise<Fields> {
  const response = await fetch(url, { signal });
  if (!response.ok) throw new Error("Weather service unavailable");
  const body: unknown = await response.json();
  if (!isRecord(body)) throw new Error("Invalid weather response");
  return body;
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

export async function weather(city: unknown, signal: AbortSignal): Promise<Fields> {
  if (typeof city !== "string" || !city.trim()) return { error: "city is required" };
  const geo = await fetchFields(
    `https://geocoding-api.open-meteo.com/v1/search?name=${encodeURIComponent(city)}&count=1&language=en`,
    signal,
  );
  const place: unknown = Array.isArray(geo.results) ? geo.results[0] : undefined;
  if (!isRecord(place) || typeof place.latitude !== "number" || typeof place.longitude !== "number")
    return { error: `no city named ${city}` };
  const wx = await fetchFields(
    `https://api.open-meteo.com/v1/forecast?latitude=${place.latitude}&longitude=${place.longitude}` +
      "&current=temperature_2m,apparent_temperature,relative_humidity_2m,weather_code,wind_speed_10m",
    signal,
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
}
