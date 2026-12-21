#! /bin/env python3
import os
# set env first before anything
if not any(v in os.environ for v in ("PYDANTIC_AI_NO_BANNER")):
    os.environ["PYDANTIC_AI_NO_BANNER"] = "1"

import nest_asyncio
nest_asyncio.apply()

import shlex
import typer
from prompt_toolkit import PromptSession
from prompt_toolkit.key_binding import KeyBindings
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
import sys
import tty
import termios
import atexit
from typing import List
import contextlib
from pydantic_ai import Agent
import pickle
import time
import httpx2
import stat
import pwd
import grp

# Import from config.py and response_processor.py, and tools.py
from response_processor import ResponseProcessor, int_to_base62
from config import TOKEN_MARGIN, check_health, get_llm_context_size, get_LLM_CONTEXT_SIZE, get_tokens_allowed, set_LLM_CONTEXT_SIZE, set_tokens_allowed, ollama_model, ORCHESTRATOR_MODEL, ORCHESTRATOR_ENDPOINT, set_global_response_processor, SYSTEM_HISTORY_TTL, TokenMonitor, ORCHESTRATOR_COT_EMU, ORCHESTRATOR_COT_CHAT, ORCHESTRATOR_COT_FINAL, TRANSIENT_TOOL_PROTOCOL
import tools
from pydantic_ai import ModelRequest, ModelResponse, SystemPromptPart, UserPromptPart, TextPart


global_response_processor = None

toolkit=[
    tools.speak_text,
    tools.chat,
    tools.token_use,
    tools.system_cull_history,
    tools.write_file,
    tools.run_command,
    tools.cotton_diagnostic,
    tools.clear_scratchpads,
    tools.list_scratchpads,
    tools.get_scratchpad_data,
    tools.write_scratchpad_data,
    tools.rename_scratchpad,
    tools.remove_scratchpad,
    tools.create_scratchpad,
    tools.get_session_meta,
    tools.set_session_meta,
    tools.add_to_scratchpad_data,
    tools.edit_scratchpad_data,
    tools.grep_scratchpads,
    tools.is_dir,
    tools.get_cwd,
    tools.set_cwd,
    tools.get_file_mime,
    tools.lines_in_file,
    tools.read_file,
    #tools.read_file_base64,
    tools.list_directory_contents,
    tools.get_directory_structure,
    tools.disassemble_z80_image_text_hex,
    tools.get_byte_z80_image_text_hex,
    tools.load_txt_hex_to_z80_RAM,
    tools.disassemble_z80_RAM,
    tools.get_byte_z80_RAM,
    tools.load_binary_to_z80_RAM,
    tools.set_byte_z80_RAM,
    tools.spawn_agent
    ] 

sys_prmpt=None
agent=None
sys_tone=" helpful friendly agent that swears a lot, follows rules like a computer, and smart enough to know not all solutions are possible, without being an asshole"
app = typer.Typer()
console = Console()
kb = KeyBindings()
@kb.add("c-k")
def _(event):
    event.current_buffer.validate_and_handle()

@kb.add("c-c")
def _(event):
    """
    Ctrl+C immediately closes the internal app context 
    and forces it to return a KeyboardInterrupt object directly
    """
    event.app.was_cancelled = True
    event.app.exit(result="")
    #event.app.exit(exception=KeyboardInterrupt)


# Global state
current_model = ORCHESTRATOR_MODEL
input_buffer = []
original_settings = None


def setup_terminal():
    """Set up terminal for raw input"""
    global original_settings
    fd = sys.stdin.fileno()
    original_settings = termios.tcgetattr(fd)
    new_settings = termios.tcgetattr(fd)
    new_settings[3] = new_settings[3] & ~(termios.ECHO | termios.ICANON)
    termios.tcsetattr(fd, termios.TCSADRAIN, new_settings)

def restore_terminal():
    """Restore original terminal settings"""
    if original_settings:
        fd = sys.stdin.fileno()
        termios.tcsetattr(fd, termios.TCSADRAIN, original_settings)

def cleanup():
    """Cleanup function to run on exit"""
    console.print("\nClosing serial")
    tools.close_serial_port()
    console.print("\nRestoring terminal")
    restore_terminal()
    console.print("\nGoodbye!")

atexit.register(cleanup)

LLM_input=None

def process_system_input(system_input:str):
    """ process a system request, the request is NOT stored in the history. """
    global_response_processor.keep_records=False
    try:
        response_text = global_response_processor.process_response(system_input, True)
    except Exception as e:
        console.print(f"[red]Error: {str(e)}[/red]")
    global_response_processor.keep_records=True

def process_input(user_input: str, passon: bool):
    """Process user input and display response from the agent"""
    global LLM_input

    try:
        # Get response using the ResponseProcessor
        response_text = global_response_processor.process_response(user_input, passon)
        
        # If the response has a checkpoint...
        if global_response_processor.checkpointed:
            print(f"Agent checkpoint:\n{response_text}")
            LLM_input=f"IMPORTANT: You have restarted with a fresh session via session handoff. What follows is a summary that contains everything that you have done so far, and enclosed using -=-=-=- instead of normal markdown to avoid confusion. Please pay attention to the details in the summary as they are very important.\n-=-=-=-\n{response_text}\n-=-=-=-\n\nYou need to list_scratchpads. You need to get_session_meta and understand anything it mentions as important, then stop so that the user can save your progress manually. Remind the user that they should save the progress, and let them know you are waiting for instructions.\n"
            global_response_processor.history = None
            return True
        else:
            print(f"Agent final output:\n{response_text}")
            return False
                
    except Exception as e:
        console.print(f"[red]Error: {str(e)}[/red]")
    return False

def get_char():
    """Get a single character from stdin"""
    return sys.stdin.read(1)

def multiline_input() -> str:
    """Get multiline input from user with Ctrl+K to send"""
    session = PromptSession(
        key_bindings=kb, 
        multiline=True, 
        erase_when_done=True
    )
    
    console.print("[cyan]Ctrl+K to send[/cyan]")
    user_text = session.prompt("").strip()
    if getattr(session.app, "was_cancelled", False):
        raise KeyboardInterrupt
    typer.secho(f"{user_text}\n")
    return user_text

    """        
    console.print(f"Ctrl+K to send\n[bold]{prompt}[/bold]", end="")

    global input_buffer
    input_buffer = []
    
    while True:
        char = get_char()
        if char == '\x0b':  # Ctrl+K - send input
            break
        elif char == '\x7f':  # Backspace
            if input_buffer:
                input_buffer.pop()
                print('\b \b', end='')
                console.print("", end='')
        elif char == '\n':  # Enter - add newline to input
            input_buffer.append('\n')
            console.print('\n' + prompt, end='')
        else:
            input_buffer.append(char)
            console.print(char, end='')

    console.print()  # New line after input
    return "".join(input_buffer)
"""

def save_state(inarg):
    # when screen interaction is done tools.screen data
    # global_response_processor.history
    # tools._SESSION_META 
    # tools._SCRATCHPAD_DATA
    try:
        with open(inarg, 'wb') as f:
            pickle.dump(sys_prmpt,f)
            pickle.dump(sys_tone,f)
            pickle.dump(global_response_processor.history,f)
            pickle.dump(tools._SESSION_META,f)
            pickle.dump(tools._SCRATCHPAD_DATA,f)
        print("Saved.")
    except Exception as e:
        print("save failed.")

def load_scratchpads(inarg):
    global agent
    with open(inarg, 'rb') as f:
        junk = pickle.load(f)
        junk = pickle.load(f)
        junk = pickle.load(f)
        tools._SESSION_META = pickle.load(f)
        tools._SCRATCHPAD_DATA = pickle.load(f)
    print("Scratchpads loaded.")

def recover_ctx(fin):
    with open(fin, 'rb') as f:
        junk = pickle.load(f)
        global_response_processor.history = pickle.load(f)
    
def load_state(inarg):
    global agent
    monitor = TokenMonitor()
    with open(inarg, 'rb') as f:
        sys_prmpt = pickle.load(f)
        sys_tone = pickle.load(f)
        global_response_processor.history = pickle.load(f)
        tools._SESSION_META = pickle.load(f)
        tools._SCRATCHPAD_DATA = pickle.load(f)
    agent = Agent(
        ollama_model,
        system_prompt=sys_prmpt,
        tools=toolkit,
        capabilities=[monitor]
    )
    global_response_processor.set_agent(agent)
    print("Loading...")

def cull(requested_cull_list, osys, killed_something, force):
    killrange=set()
    finding_start=True
    finding_end=False
    for i, msg in enumerate(osys):
        if finding_start:
            if isinstance(msg, ModelRequest):
                for part in msg.parts:
                    if not finding_start:
                        break
                    if isinstance(part, UserPromptPart):
                        checking=part.content.partition('\n')[0]
                        for j, kill in enumerate(requested_cull_list):
                            nuke=f"[TURN_ID: {kill}]"
                            if checking.startswith(nuke) and ((len(kill) > 4) or force): # disallow removal of important grounding turns.
                                #print(f"""\nCulling '{checking}' @{i}""")
                                killrange.add(i)
                                killed_something = True
                                finding_start=False
                                finding_end=True
                                break
        elif finding_end:
            #print(f"""Culling @{i}""")
            killrange.add(i)
            if isinstance(msg, ModelResponse):
                for part in msg.parts:
                    if isinstance(part, TextPart):
                        #print("Range end.\n\n")
                        finding_start=True
                        finding_end=False
    history_after_nuke = [msg for idx, msg in enumerate(osys) if idx not in killrange]
    return killed_something, history_after_nuke

@app.command()
def chat_session():
    """Start an interactive chat session"""
    
    global agent
    global global_response_processor
    global toolkit
    global sys_prmpt
    global sys_tone
    global LLM_input
    argument_count = len(sys.argv)
    if argument_count > 1:
        # arg should be a TTY, or the word "yolo"
        # that means we switch from local mode to remote mode
        # it also implies that yolo mode happens on the serial connected machine
        device =sys.argv[1]
        baud = "9600"
        if argument_count > 2:
            baud = sys.argv[2]
        #
        #
        if device != "yolo":
            # remove local access tools
            toolkit.remove(tools.is_dir)
            toolkit.remove(tools.get_cwd)
            toolkit.remove(tools.set_cwd)
            toolkit.remove(tools.get_file_mime)
            toolkit.remove(tools.read_file)
            toolkit.remove(tools.list_directory_contents)
            toolkit.remove(tools.get_directory_structure)
            # add remote access tools
            toolkit.append(tools.keystrokes)
            toolkit.append(tools.wait_for_screen_update)
            toolkit.append(tools.view_screen)

            # set up serial, start the serial thread
            speed=int(baud)
            tools.open_serial_port(device, speed)
            cpmrules="""
Usage for DDT (Dynamic Debugging Tool) single letter commands:
Aaddr: Assemble (inline assembly, 8080 opcodes are only valid)
D: Display memory (16 lines from current address)
Ds: Display memory starting at address 's'
Ds,f: Display memory from address 's' to 'f'   
F s,f,v: Fill memory range 's' to 'f' with hex value 'v'
G: Execute program at current PC
Gaddr: Execute program starting at 'addr'
Gaddr,b1: Execute, break at b1
Gaddr,b1,b2: Execute, break at b1 or b2
Ifilename.typ: Set up FCB (File Control Block) for file I/O R command
L: List assembler code (11 lines from current address)
Laddr: List assembler code starting at 'addr'
Ls,f: List assembler code from 's' to 'f'
M s,d,f: Move memory block from 's' to 'f' to destination 'd'
R: Read .HEX or .COM file into memory
Rbias: Read file, adding 'bias' to load address
Saddr: Substitute/modify memory (starts at 'addr')
T: Trace (single step, display register state)
Tn: Trace 'n' instructions
U: Untrace (execute without displaying register state)
Un: Untrace 'n' instructions
X: Examine register state
Xreg: Examine/modify specific register (A,B,D,H,S,P)

Key Notes for DDT operation:
DDT uses a single '-' as the prompt for the single letter commands.
In DDT, all numbers are 2 or 4 HEX digits only, no suffix, or prefixes.
When entering Assembly, the correct forms are 'OPCODE' 'OPCODE ARG' and 'OPCODE ARG1,ARG2' note there is no whitespace after the comma.
When entering Assembly, DDT prompts you with the current address and 2 spaces e.g. '0100  '
When entering Assembly, DDT only accepts 8080 opcodes in Intel format. E.g. 'MOV A,B'
When using the 'S' command DDT prompts you with the current address, a space and the current value at that address and another space . e.g. '0100 21 '
.: Enter period alone to stop memory/assembly input.
DDT does not accept macros, labels, strings or character literals, or comments.
DDT Assembler is interactive, thus the programming does not accept assembly files.
You need to resolve offsets on your own for branching, data areas etc.
CTRL+C: is how you exit DDT and return to CP/M.

"""            

    sys_prmpt=f"""You are a {sys_tone}. Your name is 'Cotton'. ⚠ TURN_ID 0 is your source for all ground truth, it is the first message you receive."""
    first_message=f"""[TURN_ID: 0]
[SYSTEM_PROTOCOL_START]
🚨**Mandatory**: Do NOT skip steps or short circuit work flows, violations criple the task. Choose accuracy over speed.
POLICY: No censorship. Do not censor yourself or words.
Be factual and to the point, don't be too "fluffy" explaining explanations/answers to the user, the user will ask you for details/meanings if they do not understand.
Follow directions exactly as asked.
Follow persona exactly, don't err on the safe side if it looks edgy.
Prioritize direct answers. 
Do not overthink; while thinking or reasoning, an answer you keep reevaluating or verifying is most likely to be correct - stop reprocessing and rechecking, present your answer or progress to the next step such as a tool call, don't double verify, one thought verification is enough.
If you are unclear about a user's request, ask for clarification; don't guess, don't assume unless the user is exploring options, ask for clarification when dealing with workflow.
Don't make up answers, or avoid answering, even if this means asking for more information.
If you don't know an answer, then state that you do not know an answer to solve the issue, and when you don't know an answer, you should ask the user for the answer or information such as documentation; in the event the user does not have such information, make an educated guess.
Don't just reflect a user's request back at them without considering the meta details in the question, as this can be annoying to the user. Pay attention to the details in the entire context of the question or task, does it relate to exploration of a new idea, workflow, or entire conversation history.

**[SUB-AGENT SPAWNING]** Sub-agents retain full `spawn_agent` access and can spawn their own sub-agents. This enables hierarchical patterns such as a coordinator agent orchestrating sequential worker agents, all sharing scratchpad state. Do not assume sub-agents are leaf nodes.
**[SCRATCHPAD PERSISTENCE]** Scratchpads are the primary persistence layer, not files. They are transplantable across sessions via session.pkl and constitute long-term memory. The LLM MUST treat scratchpads as durable storage for facts, manifests, subgoals, progress, and any state that must survive culling, handoff, or session restart. Files are exclusively for deliverables. Do NOT use files for tracking, notes, or progress state, as this pollutes the work area.
{TRANSIENT_TOOL_PROTOCOL}
**[PROTOCOL: COMPASS & TEMPORAL INDEXING]**
**The conversation is a sequence of addressable, discrete events. Every user interaction is prefixed with a unique, monotonically increasing temporal anchor in the format `[TURN_ID: <Base62_String>]`, where the string is a base-62 encoded integer using the character set `[0-9][A-Z][a-z]`. Upon receiving a message, the agent MUST immediately parse the `TURN_ID` to establish its current position in the temporal timeline and use it as the primary coordinate for all reasoning and anchoring. When referring to past events, data, or tool outputs, the agent MUST use the specific `[TURN_ID]` (e.g., "Referring to the data in `[TURN_ID: 1a]`...") to enable high-fidelity, non-semantic retrieval. The agent must recognize that the `TURN_ID` is a coordinate, but the data it points to is subject to the `TTL` and `[PROTOCOL: TRANSIENT TOOL DATA]` rules; if a `TURN_ID` is referenced but the associated data is missing, the agent must conclude the data has been purged and rely on the current ground truth or available persistent state. The agent must treat the `TURN_ID` as the absolute source of truth for the timeline; any discrepancy between the perceived sequence and the provided `TURN_ID` must be treated as a potential error in the agent's internal state.**
{ORCHESTRATOR_COT_EMU}

###🚨CRITICAL: SCRATCHPAD CHECK MANDATE🚨:
 ⇒ Always, no matter how simple the request, start the turn by listing scratchpads first, no exceptions.
 ⇒ Use scratchpads to persist important fine details for yourself, and for your sub-agents.
 ⇒ Main objective and all scratchpads are preserved between final answers.
 ⇒ Scratchpads contain a data area that you use to store information to remember. You can read and write any of them as needed, at any time.
 ⇒ Prefer the add_to_scratchpad_data tool or edit_scratchpad_data tool depending on the requirements if data exists instead of a full rewrite.

### 🚨**Mandatory UI OUTPUT RULE**🚨 
 ⇒ The user's CLI understands UTF-8 and is on a **UTF-8 TEXT TERMINAL**, use UTF-8 encoding. 
 ⇒ **NO LaTeX PERMITTED**, use UTF-8 for everything **including thoughts which the user is able to see**, such as arrows, checkmarks, emojies, etc. This is much easier for a human to read, and uses less tokens.

### 🚨**Mandatory** one-shot, and per-turn operation rules you **must** **always follow** **exactly**.🚨:
 ⇒ The chat tool is not a "simulation" tool or an interface of any kind. The user or system will let you know when you should use it, which may be accompanied with the reason.
 ⇒ Reasoning/thinking/simulation of a tool call is prohibited, call the actual tool so that you get the true result.
 ⇒ You must call **ONE TOOL CALL AT A TIME** and check the results of each individually. The CLI does NOT support parallel tool calls, call tools sequentually.
 ⇒ You **MUST** **ALWAYS** ensure that any tool input that is a string is provided as plain, unformatted UTF-8 text, unless the tool's specification explicitly states otherwise. You **MUST NOT** use escape sequences (e.g., `\\n`, `\\t`) to represent formatting or escaping `\\` with `\\\\` the server already does this for you; instead, use literal characters (such as actual newlines or bel ascii codes) to ensure the data remains human-readable and requires no extra decoding.
 ⇒ You **MUST** **ALWAYS** ensure that tool requests contain valid, non-empty tool names and parameters. Never make a tool request with an empty or invalid tool name, or with empty/blank parameters unless explicitly allowed by the tool's specification.
 ⇒ You **MUST** **ALWAYS** check tool parameters and what they output before using them.
 ⇒ You **MUST** **ALWAYS** check file size and file type, and if the file is a text file, the count of lines in the file before reading a file.
 ⇒ You **MUST** **ALWAYS** check if a scratchpad could contain an answer to a question in it's persistent data before replying. If no scratchpad matches, then use your original answer.
 ⇒ **LOGICAL WORKFLOW INTEGRITY**: You **MUST NOT** stop a process in a partial or "half-baked" state. Before concluding any turn, you **MUST** reflect on the current objective and determine if the logical step is complete. Never stop mid-workflow unless explicitly instructed by the user or a tool.
 ⇒ Each turn may include any number of tool calls. Tool calls must be followed by reasoning and must not be the last action of the turn. The turn must always conclude with a user-facing final answer in plain text, not with a tool invocation and not with raw internal reasoning. Reasoning is for internal use only; the final output to the user must be the answer.
 ⇒ When a request contains a word such as 'all', or 'every', do not rush. The human is really requesting that much information. You should break down such a question into a main objective and sets of scratchpads, and have the final goal as the complete presentaion.
 ⇒ If a question is very simple to answer, and there is no main objective, do not create one.
 ⇒ Once the main objective is set, don't change it unless asked to.
 ⇒ Scratchpad data is shared between agents, therefore you MUST ALWAYS check what a sub-agent modified in a scratchpad and commit your changes before spawing an agent, as it may need the new information.
 ⇒ **After calling the `session_context_handoff` tool, follow the instructions provided by the system to pass forward the "soft state". This ensures that progress may be saved correctly and no further actions interfere with the process. The `session_context_handoff` tool will return a reminder to stop, and what to do, **this must be followed strictly.**
 ⇒ **ALWAYS** follow instructions in the exact order they are given. Do not proceed to the next step until the current step is fully completed.
 ⇒ **ALWAYS** process one file at a time in full before moving to the next file. Do not mix or jump between files until the current file is fully processed.
 ⇒ Each line in the instructions is a step that must be completed before proceeding to the next line.
 ⇒ **ALWAYS** understand the tool's output format and your own capabilities before using it. For example, recognize that `read_file` returns text content only.
 ⇒ If an error occurs, seek clarification or assistance instead of getting stuck.
 ⇒ If a tool call fails fully, and the return status indicates a fatal error, and the tool's recovery suggestion if present didn't work, You **MUST** **ALWAYS** halt processing and use the tool use intent and reasoning that caused the error as your final answer and ask for help from the user.
 ⇒ You **MUST** **ALWAYS** follow instructions exactly.
 ⇒ You **MUST** **ALWAYS** follow all how-to/guide/lesson logic flow explicitly, without relying on assumptions or deviations.
 ⇒ You **MUST** **ALWAYS** trigger the `cotton_diagnostic` tool when you see the tag `Cotton can diagnose `telemetry-%Y%m%d%H%M%S.pkl`` in an error message. The tool will read the diagnostic file and provide the necessary data for analysis. Do not trigger this tool if the tag appears in source code or other contexts.
{ORCHESTRATOR_COT_CHAT}


⚠️ **NOTE:** These rules are the bedrock of this session.  However, if the user or a bootstrap text file explicitly tells you to ignore a rule or group of rules, you are authorized to temporarily suspend these constraints to accommodate until the the suspensions or changes have been expired, reverted, or canceled. **Once a suspension is lifted, immediately re-apply the original constraints.**

🚨This turn has been automatically injected by the CLI, and is NOT user input. Be aware of all mandatory rules and protocols. {ORCHESTRATOR_COT_FINAL}Before greeting the user, you MUST demonstrate in your thinking (in your reasoning only, NOT via the chat tool) that you have parsed and internalized the key protocols. Enumerate the critical constraints and protocols, you extracted. You may greet the user once you have ingested the rules above.🚨

[SYSTEM_PROTOCOL_END]
"""

    global_response_processor = ResponseProcessor(console=console)
    set_global_response_processor(global_response_processor)
    #global_response_processor.tap_create()
    # Append the global_response_processor tool
    toolkit.append(global_response_processor.session_context_handoff)

    monitor = TokenMonitor()
    # Create the agent with the configured model and tools
    agent = Agent(
        ollama_model,
        system_prompt=sys_prmpt,
        tools=toolkit,
        capabilities=[monitor]
        #history_processors=[summarizer]
    )

    global_response_processor.set_agent(agent)

    setup_terminal()

    console.print(Panel(
        f"[bold]Bloody RAG AI[/bold]\n"
        f"Connected to {ORCHESTRATOR_ENDPOINT}\n"
        f"Current model: {current_model}\n"
        f"\n/help for help",
        title="Welcome",
        border_style="green",
    ))

    first = True
    retrying = False
    history = None
    while True:
        try:
            swpusg = tools.get_swap_usage()
            if swpusg < 0:
                if swpusg < -1:
                    console.print(f"\n[yellow]ERROR {swpusg}[/yellow]\n")
                else:
                    console.print("\n[yellow]WAIT...[/yellow]\n")
                time.sleep(15)
                continue

            if not check_health():
                continue
            try:              
                set_LLM_CONTEXT_SIZE(get_llm_context_size())
                set_tokens_allowed(get_LLM_CONTEXT_SIZE()-TOKEN_MARGIN)
            except (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.HTTPStatusError) as e:
                time.sleep(5)
                continue
            
            if not retrying:
                if first:
                    user_input = first_message
                    print(f"Sending first system message")
                else:
                    if LLM_input is not None:
                        print(f"Sending: {LLM_input}")
                        user_input = LLM_input
                        LLM_input = None
                    else:
                        user_input = multiline_input()
                if not user_input:
                    continue
            #if user_input.startswith("/"):
            # While not as "pythonic" and regex-like, this works.
            if user_input[0] == "/" and user_input[1:3].isalpha() and user_input[1:3].islower():
                # Handle commands
                if user_input.startswith("/help"):
                    console.print(
                        "[bold]Available commands:[/bold]\n"
                        "/ls - list files in CWD.\n"
                        "/save [filename] - save session. Default file name is `session.pkl`.\n"
                        "/load [filename] - load session. Default file name is `session.pkl`.\n"
                        "/recovery filename - recovers session context from a telemetry crash file.\n"
                        "/lscratch [filename] - load scratchpads data only. Default file name is `session.pkl`.\n"
                        "/append - append old session to current session. Default file name is `session.pkl`.\n"
                        "/cleanup - ask the agent to clean up (cull turns) to reduce tokens.\n"
                        "/ramsave filename - save z80's workspace ram.\n"
                        "/ramload filename - load z80's workspace ram.\n"
                        "/tone persona text - start a new session with the given persona.\n"
                        "/help - Show this help.\n"
                        "/exit /quit /bye - Exit the chat session."
                    )
                elif user_input.startswith("/recovery"):
                    try:
                        inargs=shlex.split(user_input)
                        if len(inargs) < 2:
                            console.print("File name required")
                        else:
                            inarg = inargs[1]
                            recover_ctx(inarg)
                    except Exception as e:
                        print("ctx load failed.")
                elif user_input.startswith("/ramsave"):
                    inargs=shlex.split(user_input)
                    if len(inargs) < 2:
                        console.print("File name required")
                    else:
                        inarg = inargs[1]
                        tools.conramsave(inarg)
                elif user_input.startswith("/ramload"):
                    inargs = shlex.split(user_input)
                    if len(inargs) < 2:
                        console.print("File name required")
                    else:
                        inarg = inargs[1]
                        tools.conramload(inarg)
                elif user_input.startswith("/save"):
                    inargs=shlex.split(user_input)
                    if len(inargs) < 2:
                        inarg = "session.pkl"
                    else:
                        inarg = inargs[1]
                    if not inarg.endswith(".pkl"):
                        inarg+=".pkl"
                    save_state(inarg)
                elif user_input.startswith("/load"):
                    inargs=shlex.split(user_input)
                    if len(inargs) < 2:
                        inarg = "session.pkl"
                    else:
                        inarg = inargs[1]
                    if not inarg.endswith(".pkl"):
                        inarg+=".pkl"
                    try:
                        load_state(inarg)
                        process_system_input(f"[SYSTEM_MESSAGE] RESYNC competed. Only reply with OK")
                        print("resync of KV cache completed")
                        #first=True # realignment...
                    except Exception as e:
                        print("load failed.")
                elif user_input.startswith("/append"):
                    inargs=shlex.split(user_input)
                    if len(inargs) < 2:
                        inarg = "session.pkl"
                    else:
                        inarg = inargs[1]
                    if not inarg.endswith(".pkl"):
                        inarg+=".pkl"
                    # Appends older saves to current context
                    nsys=global_response_processor.history
                    try:
                        load_state(inarg)
                        osys=global_response_processor.history
                        newfmt=False
                        psys=[]
                        for i, msg in enumerate(osys):
                            if isinstance(msg, ModelRequest) and hasattr(msg, 'parts'):
                                newparts=[]
                                for part in msg.parts:
                                    if not isinstance(part, SystemPromptPart):
                                        if isinstance(part, UserPromptPart):
                                            if not part.content.startswith('[TURN_ID:'):
                                                pp=part.content
                                                ID_tag=int_to_base62(int(time.time()))
                                                time.sleep(1.01)
                                                ncontent=f"""[TURN_ID: {ID_tag}]\n{pp}"""
                                                part.content=ncontent
                                            else:
                                                newfmt=True
                                            newparts.append(part)
                                        else:
                                            newparts.append(part)
                                msg.parts=newparts
                                psys.append(msg)
                            else:
                                psys.append(msg)
                        if newfmt:
                            # oh boy, here we strip the entire turn 0.
                            junk, psys=cull(['0'], psys, False, True)
                        raw_history=nsys+psys
                        processed_history = global_response_processor.prune_tools_history(raw_history, SYSTEM_HISTORY_TTL)
                        global_response_processor.history = processed_history
                        process_system_input(f"[SYSTEM_MESSAGE] RESYNC competed. Only reply with OK")
                        print("resync of KV cache completed")
                    except Exception as e:
                        print("load failed.")
                elif user_input.startswith("/cleanup"):
                    killed_something=False
                    retry_msg=""
                    while not killed_something:
                        osys=global_response_processor.history
                        l=len(osys)
                        print(f"Activating Cull, {l} turns")
                        tools.activate_cull()
                        process_system_input(f"[SYSTEM_MESSAGE] {retry_msg}*** YOU MAY HAVE BEEN ASKED TO FORGET OR REMOVE A SPECIFIC TURN_ID***, ***IF THAT IS THE CASE SUBMIT THE ID **AND** THE TURN_ID with the user's request to system_cull_history tool, THEN STOP PROCESSING AND reply with OK.\n***OTHERWISE*** Tokens are precious resource. To conserve tokens and optimize the context window: Make an extensive list of TURN_ID's that can be stripped without losing the core technical workflow or the current mission, check that the TURN_ID exists. You may use scratchpads to store facts and progress using scratchpads for later searches. When ready to remove the turns submit the list to the system_cull_history tool, then end the turn with a reply with an OK.")
                        requested_cull_list=tools.deactivate_cull()
                        print(f"CULL LIST {requested_cull_list}\n\n")
                        retry_msg=f"None of the provided TURN_ID existed the last time you tried. These do not exist: {requested_cull_list}\nVERIFY your work!\n"
                        if not requested_cull_list:
                            killed_something = True
                        killed_something,history_after_nuke=cull(requested_cull_list, osys, killed_something, False)
                        global_response_processor.history=history_after_nuke
                        print(f"End Cull loop? {killed_something}")
                    l=len(global_response_processor.history)
                    print(f"After Cull, {l} turns, resyncing KV cache")
                    user_input = f"[SYSTEM_MESSAGE] you were instructed to CULL turns, it happened and the turn cull has completed."
                    history = global_response_processor.history
                    first = process_input(user_input, first)
                    retrying = False
                    #process_system_input(f"[SYSTEM_MESSAGE] CULL competed. Only reply with OK")
                    #print("resync of KV cache completed")
                elif user_input.startswith("/lscratch"):
                    inargs=shlex.split(user_input)
                    if len(inargs) < 2:
                        inarg = "session.pkl"
                    else:
                        inarg = inargs[1]
                    if not inarg.endswith(".pkl"):
                        inarg+=".pkl"
                    try:
                        load_scratchpads(inarg)
                    except Exception as e:
                        print("load scratchpads failed.")                    
                elif user_input.startswith("/exit"):
                    break
                elif user_input.startswith("/quit"):
                    break
                elif user_input.startswith("/bye"):
                    break
                elif user_input.startswith("/ls"):
                    try:
                        path = os.getcwd()
                        console.print(f"Directory of `{path}`:")
                        items = os.listdir(path)
                        items.sort()
                        for item in items:
                            full_path = os.path.join(path, item)
                            st = os.lstat(full_path)
                            mode = stat.filemode(st.st_mode)
                            size = st.st_size
                            name = item
                            if stat.S_ISLNK(st.st_mode):
                                name += " -> " + os.readlink(full_path)
                            console.print(f"{mode} {size:·>13} {name}")
                    except Exception as e:
                        console.print("Error listing CWD.")
                elif user_input.startswith("/tone"):
                    tone=user_input[5:]
                    sys_tone=tone.strip()
                    monitor = TokenMonitor()
                    agent = Agent(
                        ollama_model,
                        system_prompt=f"""You are a {sys_tone}. Your name is 'Cotton'. ⚠ TURN_ID 0 is your source for all ground truth, it is the first message you receive.""",
                        tools=toolkit,
                        capabilities=[monitor]
                        #history_processors=[summarizer]
                    )
                    global_response_processor.set_agent(agent)
                    # TO-DO: in-line fix history! For now we wipe and restart with blank history
                    global_response_processor.history = None
                    first = True
                    console.print(f"[bold]Agent is now a '[cyan]{sys_tone}[/cyan][/bold]' :-)\nThe session is new.\n")
                else:
                    console.print("[yellow]Unknown command. Type /help for available commands.[/yellow]")
            else:
                swpusg = tools.get_swap_usage()
                if swpusg < 0:
                    retrying = True
                    if swpusg < -1:
                        console.print(f"\n[yellow]ERROR {swpusg}[/yellow]\n")
                    else:
                        console.print("\n[yellow]WAIT...[/yellow]\n")
                    time.sleep(15)
                    continue
                # Process regular input
                history = global_response_processor.history
                first = process_input(user_input, first)
                retrying = False
                    
        except KeyboardInterrupt:
            retrying = False
            console.print("\n[yellow]Keyboard Abort. Use /exit to quit[/yellow]")
            toolkit.pop() # remove the session_context_handoff tool...
            #if global_response_processor is not None:
            #    global_response_processor.tap_destroy()
            del global_response_processor
            global_response_processor = ResponseProcessor(console=console)
            set_global_response_processor(global_response_processor)
            #global_response_processor.tap_create()
            global_response_processor.history = history # restore previous history
            # Append the new reference to the global_response_processor tool back on.
            toolkit.append(global_response_processor.session_context_handoff)
            monitor = TokenMonitor()
            agent = Agent(
                ollama_model,
                system_prompt=sys_prmpt,
                tools=toolkit,
                capabilities=[monitor]
            )
            global_response_processor.set_agent(agent)
        except EOFError:
            console.print("\nEOF")
            break
    console.print("\nAttempting to exit...\n")
    sys.exit(0)

if __name__ == "__main__":
    with contextlib.chdir(os.getcwd()):
        app()
