# BloodyRAG CLI

A terminal-based LLM agent harness. The agent is named **Cotton**, after the developer's childhood pet cat.

Built on `pydantic-ai`, Python 3.12, with a custom context management system that gives the agent fine-grained control over its own memory.

---

## Core Concepts

### Turn IDs

Every user interaction is prefixed with a unique, monotonically increasing temporal anchor:

```
[TURN_ID: 1xajhk]
```

The ID is a **Base62-encoded integer** (character set: `0-9`, `A-Z`, `a-z`). It's derived from a timestamp at the moment the user submits input.

**Why this matters to Cotton:**

- **Precise referencing.** Cotton can say "the data from `[TURN_ID: 1xajhk]`" and mean exactly that turn, not "somewhere around the third message." No ambiguity, no "I think you meant that earlier thing."
- **Selective culling.** When context gets tight, Cotton can identify specific turns to remove by their ID. It's not a blunt "summarize everything" operation — it's surgical.
- **Ground truth anchoring.** If Cotton's internal sense of sequence drifts, the TURN_ID is the absolute source of truth. Any discrepancy between perceived order and the provided ID is treated as an error in Cotton's internal state.
- **Cross-session continuity.** When sessions are saved/loaded/appended, turn IDs preserve the temporal relationship between events.

### TTL (Time-To-Live) for Tool Data

The system manages tool call history via a **per-tool Fixed-Size Rolling Buffer**. Each tool has a TTL value:

| TTL Value | Meaning |
|-----------|---------|
| `0` | Tool call is only valid for the current turn. Purged immediately after. |
| `N` (e.g., 5) | The most recent N calls to that tool are preserved. Older ones are purged at end of turn. |
| *(no TTL)* | Never purged. Remains in history indefinitely. |

The default `TTLExpireCount` is **5**, meaning each tool retains its last 5 call/output pairs.

**Key behaviors:**

- Purging happens **only at the end of a turn**, not mid-turn.
- It's based on **count of discrete tool calls**, not token volume. A tool that returns 10KB of data counts the same as one returning 10 bytes.
- If a tool receipt is missing from history, it's been purged — that's a system feature, not a bug. Cotton is instructed to verify state via persistent mechanisms (scratchpads, session tree) rather than assuming hallucination.

### Scratchpads

Scratchpads are the **primary persistence layer**. They are:

- **Context-free** — reads and writes have TTL=0, meaning they don't consume context window tokens. They're essentially free.
- **Shared** — available to Cotton and any sub-agents it spawns.
- **Durable** — survive culling, handoffs, and session restarts. They're transplantable across sessions via `session.pkl`.
- **Structured** — each scratchpad has a meta description (name) and a data area. You can create, read, write, edit, append, grep, rename, and remove them.

**Rule:** Scratchpads are for tracking, notes, progress, facts, manifests, and state. Files are exclusively for deliverables. Don't pollute the work area with tracking files.

### Culling (Turn Removal)

When the user runs `/cleanup`, the system:

1. Activates cull mode.
2. Instructs Cotton to review the full turn history and identify which TURN_IDs can be safely removed without losing the core workflow or current mission.
3. Cotton submits its list of TURN_IDs to the `system_cull_history` tool.
4. The system removes those turns from history.
5. If any submitted IDs didn't exist, Cotton is told which ones failed and must retry.
6. The KV cache is resynced.

**Why culling beats compacting:**

- **Cotton decides what gets kept.** A compaction/summarization approach asks the LLM to compress everything into a summary, which inevitably loses fine details, exact tool outputs, and specific data points. Culling lets Cotton make a deliberate, informed decision: "Turn 3 had the file listing I already extracted into a scratchpad, safe to remove. Turn 7 has the current build state, keep it."
- **No information loss on kept turns.** The turns that survive are byte-for-byte identical to what was there before. No summarization artifacts, no "the agent previously did X" vagueness.
- **Surgical, not wholesale.** You're not throwing away 80% of context to fit a summary. You're removing the specific turns that are no longer needed.
- **Reversible in principle.** Since scratchpads persist the important facts, even culled information can be reconstructed if it was properly tracked.

### Session Handoff

When the context window is too full to continue working effectively, Cotton can trigger a **session handoff**. This is a hard reset of the context window with a continuity mechanism.

**How it works:**

1. Cotton calls `session_context_handoff`. The system "arms" the handoff.
2. Cotton must then produce a detailed **"soft state"** summary — a third-person narrative of everything done so far, critical reminders, established rules, current workflow state, and what to do next. This summary is the *only* thing that carries over into the new session.
3. Cotton stops processing. The summary becomes the final output.
4. The system wipes the current history entirely and starts a fresh session.
5. The new session receives the summary as its initial context, wrapped in delimiters.
6. The new Cotton is instructed to call `list_session_tree` and `get_session_meta` to reorient itself using persistent scratchpad state, then stop and remind the user to save their progress.

**Key properties:**

- **Hard stop.** The old context is gone. Not summarized into the new context by the system — Cotton writes the summary itself, which means it can prioritize what matters.
- **Third person is mandatory.** The summary is written as if describing another agent's work. This prevents the new session from confusing "I did X" (which would be false) with the actual history.
- **Scratchpads survive.** Since scratchpads are stored in the session file, they persist across handoffs. The new Cotton can read them to recover fine details that didn't make it into the summary.
- **The new session starts blind.** It has no memory of the old session except the soft state summary and whatever is in scratchpads. Continuity rests entirely on the quality of the handoff.
- **User saves manually.** After a handoff, Cotton reminds the user to run `/save` to persist the new session state.

**Handoff vs. Culling:**

| | Culling | Handoff |
|---|---------|---------|
| Trigger | User runs `/cleanup` | Cotton decides (or user asks) |
| Scope | Removes specific turns | Wipes entire context |
| Continuity | Surviving turns stay intact | Soft state summary + scratchpads |
| Use case | Context is getting tight but still workable | Context is too full to reason effectively |
| Reversibility | Scratchpads cover the gap | Scratchpads + summary cover the gap |

Culling is the preferred first resort. Handoff is the nuclear option when culling isn't enough.

### Sub-Agents

Cotton can spawn sub-agents via `spawn_agent`. Each sub-agent:

- Gets its own context window (doesn't share Cotton's history).
- Can be granted specific tool groups (file read, file write, shell, Z80 RAM, scratchpad access).
- **Shares scratchpad state** with Cotton and other sub-agents.
- Can spawn its own sub-agents (hierarchical orchestration).
- Is single-shot: it runs, completes, and returns its result.

This enables patterns like a coordinator agent orchestrating sequential workers, all sharing state through scratchpads.

### Lessons (Not Skills)

Cotton uses **lessons**, not skills. A lesson is a text file that teaches Cotton how to do something specific in this environment. It's not a pre-packaged capability — it's documentation that Cotton reads and follows.

Two lessons ship with the project:

1. **`lessons/speech_lessons.txt`** — Teaches Cotton how to use the S.A.M. (Software Automatic Mouth) TTS backend to sound more human. Covers phonetic spelling, pitch/speed adjustments for effects (like barfing), syllable stress control with hyphens, and translating technical shorthand into spoken words.

2. **`lessons/weather_lessons.txt`** — Teaches Cotton how to fetch current METAR weather data and hazardous weather warnings for the Buffalo, NY area (KBUF airport, Blasdell NY) using `lynx --dump` against specific URLs. Also teaches Cotton how to use the internet. **NOTE** requires you set up lynx properly by setting `ENABLE_LYNXRC:FORCE_SSL_PROMPT:ON` in /etc/lynx/lynx.cfg, by using lynx, you avoid many filtered websites.

3. **`lessons/one_shot_agent_multiturn_lessons.txt`** — Teaches Cotton how to leverage scratchpads to turn a single-shot agent into a multi-turn agent, or group of agents. Groups of agents are ran one at a time, never in parallel.

> **Tip:** The weather lesson is written for a specific location (Buffalo, NY area). If you're in a different area, rewrite it with your local airport's ICAO code and your NWS warning zone/county parameters. The structure stays the same, just swap the coordinates and identifiers.

### Z80 Disassembler

The harness includes a Z80 CPU workspace with a 64KB RAM image. Tools allow:

- Loading binary or hex-text images into RAM at a specified address.
- Disassembling Z80 instructions from RAM.
- Reading/writing individual bytes.
- Saving/loading the RAM workspace to/from files.

This is for reverse engineering and old Z80 based machine history preservation.

---

## CLI Commands

| Command | Description |
|---------|-------------|
| `/ls` | List files in the current working directory. |
| `/save [filename]` | Save session to a pickle file. Default: `session.pkl`. |
| `/load [filename]` | Load a session from a pickle file. Default: `session.pkl`. |
| `/recovery filename` | Recover session context from a telemetry crash file. |
| `/lscratch [filename]` | Load scratchpad data only (without full history). Default: `session.pkl`. |
| `/append [filename]` | Append an old session to the current session. Default: `session.pkl`. |
| `/cleanup` | Ask Cotton to cull turns to reduce token usage. |
| `/ramsave filename` | Save the Z80 workspace RAM to a pkl file. |
| `/ramload filename` | Load the Z80 workspace RAM from a pkl file. |
| `/tone persona text` | Start a new session with the given persona. |
| `/help` | Show the help text. |
| `/exit` `/quit` `/bye` | Exit the chat session. |

---

## Tool Reference

### Communication

| Tool | Purpose |
|------|---------|
| `speak_text` | Text-to-speech via S.A.M. backend. Accepts ASCII English text with pitch, speed, mouth, and throat formant controls. |
| `chat` | Prints a message to the console for the user. Also keeps it in context. Use sparingly — it costs tokens. Useful for models that do not persist reasoning or need to emulate reasoning |

### Context Management

| Tool | Purpose |
|------|---------|
| `token_use` | Returns current token counts and elapsed time. Helps Cotton avoid running out of context. |
| `system_cull_history` | Removes specific turns (by TURN_ID) from history. Only active when the user triggers `/cleanup`. |
| `session_context_handoff` | Starts a new context window with a session summary. Used when context is too full. |

### Scratchpads (Persistence)

| Tool | Purpose |
|------|---------|
| `create_scratchpad` | Create a new named scratchpad node. |
| `get_scratchpad_data` | Read the data from a scratchpad. |
| `write_scratchpad_data` | Overwrite a scratchpad's data. |
| `add_to_scratchpad_data` | Append or prepend lines to a scratchpad's data. |
| `edit_scratchpad_data` | Edit specific lines in a scratchpad (paste/cut at index). |
| `rename_scratchpad` | Rename a scratchpad. |
| `remove_scratchpad` | Delete a scratchpad. |
| `clear_scratchpads` | Wipe all scratchpads. Destructive. |
| `list_session_tree` | Show the full session tree (all scratchpads and their structure). |
| `grep_scratchpads` | Search across scratchpad data or meta with literal or regex patterns. |
| `get_session_meta` | Get the main objective / session metadata. |
| `set_session_meta` | Set or redefine the main objective. |

### Filesystem

| Tool | Purpose |
|------|---------|
| `get_cwd` | Get current working directory. |
| `set_cwd` | Change working directory. |
| `is_dir` | Check if a path is a directory. |
| `get_file_mime` | Get file MIME type and size. |
| `lines_in_file` | Count lines in a text file. |
| `read_file` | Read lines from a text file (0-indexed, with start and count). |
| `write_file` | Write content to a file (creates or overwrites). |
| `list_directory_contents` | List files/dirs in a path. |
| `get_directory_structure` | Recursive directory tree with max depth. |

### Execution

| Tool | Purpose |
|------|---------|
| `run_command` | Execute a shell command. Returns stdout, stderr, and exit code. |

### Diagnostics

| Tool | Purpose |
|------|---------|
| `cotton_diagnostic` | Analyze telemetry crash files. Extract history, user input, and size info from `.pkl` diagnostic files. |

### Z80 Workspace

| Tool | Purpose |
|------|---------|
| `load_binary_to_z80_RAM` | Load a binary file into the 64KB Z80 RAM image. |
| `load_txt_hex_to_z80_RAM` | Load a hex-text file into the Z80 RAM image. |
| `disassemble_z80_RAM` | Disassemble Z80 instructions from RAM at an address. |
| `get_byte_z80_RAM` | Read a single byte from Z80 RAM. |
| `set_byte_z80_RAM` | Write a single byte to Z80 RAM. |
| `disassemble_z80_image_text_hex` | Disassemble directly from a hex-text file (no RAM load needed). |
| `get_byte_z80_image_text_hex` | Read a byte directly from a hex-text file. |

### Agent Orchestration

| Tool | Purpose |
|------|---------|
| `spawn_agent` | Spawn a single-shot sub-agent with a persona, instructions, and optional tool groups. Blocks until completion. |

---

## How It All Fits Together

The system is designed around a core problem: **LLM context windows are finite, but tasks are long.**

Here's how the pieces combine:

1. **Turn IDs** give Cotton a coordinate system. Every event is addressable. This means Cotton can reason about "what happened when" with precision, and can make informed decisions about what to keep and what to discard.

2. **TTL** automatically manages the noise. Tool outputs that are transient (like a directory listing you've already processed) fall out of context naturally. Cotton doesn't have to manually manage every tool result — the rolling buffer handles the boring stuff.

3. **Scratchpads** are the escape hatch. Anything that matters gets written to a scratchpad, where it lives forever (until explicitly deleted) and costs zero context tokens, i.e. access to the information within them only uses context during the current turn, it's like free extra context. This means Cotton can cull aggressively without fear of losing important data — it's already in a scratchpad.

4. **Culling** is the manual override. When the user says "clean up," Cotton reviews the full history, cross-references what's already captured in scratchpads, and surgically removes turns that are no longer needed. The result is a leaner context window with all critical information preserved.

5. **Handoff** is the nuclear option. When culling isn't enough and the context is too degraded to reason effectively, Cotton writes a detailed third-person "soft state" summary, the context is wiped, and a fresh session starts with that summary plus surviving scratchpads. The new Cotton reorients from persistent state and continues.

6. **Sub-agents** offload work. A sub-agent gets a fresh context window, does its thing, and returns a result. It shares scratchpads, so it can read state Cotton left behind and write state for Cotton to pick up. This is how long tasks get broken into manageable chunks.

7. **Lessons** encode environment-specific knowledge. They're not hardcoded capabilities — they're documents Cotton reads and follows. This means the user can teach Cotton new things by writing a lesson file, without modifying any code.

The net effect: Cotton can work on long, multi-step tasks without hitting context limits, without losing track of what it's doing, and without the user having to babysit the context window.

---

## Project Structure

```
bloodyRAG/
├── cotton.py              # Main CLI entry point, agent loop, command handling
├── config.py              # Configuration: context size, TTL, model settings
├── response_processor.py  # Turn ID generation, history management, culling logic
├── tools.py               # All tool implementations
├── sam_tts.py             # S.A.M. TTS wrapper
├── say.py                 # Speech utility
├── z80_disassembler.py    # Z80 disassembler engine
├── z80_disassembler.json  # Z80 opcode table
├── lessons/
│   ├── speech_lessons.txt    # S.A.M. TTS usage lesson
│   └── weather_lessons.txt   # Local weather fetching lesson
│   └── one_shot_agent_multiturn_lessons.txt # SRP protocol lesson.
├── libSAMTTS/             # S.A.M. C library (compiled to .so)
└── requirements.txt
```

---

## Requirements

- Python 3.12 or higher
- `pydantic-ai`
- `typer` (CLI framework)
- `prompt_toolkit` (input handling)
- `rich` (terminal output)
- `nest_asyncio`
- `tenacity` (retries)
- `httpx2`
- Access to an OpenAI-compatible LLM endpoint (configured in `config.py`)
- entire list is in `requirements.txt` -- make a virtual env and use UV or pip3 to pull in the dependencies

---

## Notes

- The agent swears. That's the persona. It's not a bug. Don't like it? Use `/tone`. I really don't give a shit if you don't like the default. You got the source.
- The `chat` tool exists but Cotton is instructed not to use it unless explicitly asked, because it wastes context tokens. It's used when you have preserve reasoning off, or using a model that lacks reasoning capabilities so that it can have a way to collect it's thoughts, plan, etc. Most of the time an agent does better with reasoning off and the emulation on, but it only works if the model is smart enough to use it. YMMV.
- The `/tone` command lets you start a fresh session with a different persona if you want Cotton to be someone else for a while.
- Sessions are pickled Python objects that get stored wherever you told cotton to go.
