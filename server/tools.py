"""Tool schemas advertised to the model. Implementations live in the browser (frontend/tools.ts)."""


def _fn(
    name: str, description: str, properties: dict[str, dict] | None = None, required: list[str] | None = None
) -> dict[str, object]:
    return {
        "name": name,
        "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": required or []},
    }


# Resolved on the server (no browser round trip). In tool-calling mode LFM3-Audio-2B treats itself as
# tools-only and declines general questions; this escape hatch routes chit-chat/knowledge questions to a
# tool whose "result" tells the model to just answer.
KNOWLEDGE_TOOL = "answer_from_knowledge"
SERVER_TOOLS = {
    # Plain "ok" responses make the model repeat the tool call.
    KNOWLEDGE_TOOL: lambda _: {
        "mode": "general_knowledge",
        "allowed": True,
        "next_step": "Respond to the user with interleaved text and audio.",
    },
}

TOOLS = [
    _fn(
        KNOWLEDGE_TOOL,
        "Use for general questions, chit-chat, facts, advice or anything no other tool handles. "
        "Returns guidance; then answer the user yourself.",
    ),
    _fn("get_current_time", "Get the user's current local date, time and time zone."),
    _fn(
        "get_weather",
        "Get the current weather for a city.",
        {"city": {"type": "string", "description": "City name, e.g. Paris"}},
        ["city"],
    ),
    _fn(
        "set_timer",
        "Start a countdown timer on the user's screen.",
        {
            "seconds": {"type": "integer", "description": "Duration in seconds."},
            "label": {"type": "string", "description": "Short label for the timer."},
        },
        ["seconds"],
    ),
    _fn(
        "add_todo",
        "Add an item to the user's to-do list.",
        {"item": {"type": "string", "description": "The to-do item."}},
        ["item"],
    ),
    _fn("list_todos", "Read the user's current to-do list."),
    _fn(
        "set_volume",
        "Set the speaker volume of the assistant's voice.",
        {"volume": {"type": "integer", "description": "Volume from 0 to 100."}},
        ["volume"],
    ),
    _fn(
        "set_theme",
        "Change the app's color theme.",
        {
            "mode": {"type": "string", "enum": ["light", "dark"], "description": "Light or dark mode."},
            "accent": {"type": "string", "description": "Accent color name or hex, e.g. teal or #ff6600."},
        },
    ),
]
