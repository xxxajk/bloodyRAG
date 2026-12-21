import json
import os
import asyncio
from typing import Optional, Dict, Any, List
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
import traceback
from pydantic_ai import CancellationToken, PartStartEvent, PartEndEvent, ThinkingPart, PartDeltaEvent, ThinkingPartDelta, UsageLimits, ModelRequest, ModelResponse, ToolCallPart, ToolReturnPart, UserPromptPart, TextPart, SystemPromptPart, ModelMessage, AgentRunError, ApprovalRequired, CallDeferred, ConcurrencyLimitExceeded, CostCalculationFailedWarning, CostNotFoundWarning, FallbackExceptionGroup, IncompleteToolCall, MessageHistoryMutatedWarning, ModelAPIError, ModelHTTPError, ModelRetry, PydanticAIDeprecationWarning, RunCancelled, SkipModelRequest, SkipToolExecution, SkipToolValidation, ToolFailed, UndrainedPendingMessagesError, UnexpectedModelBehavior, UsageExtractionFailedWarning, UsageLimitExceeded, UserError
import pickle
import datetime
import time
from config import workers, get_global_injected_text, set_global_injected_text, get_global_response_processor, SYSTEM_HISTORY_TTL, ORCHESTRATOR_BASE, ORCHESTRATOR_ENDPOINT, KV_CACHE_DIR, get_global_response_text, MANAGE_CONTEXT, LLM_TRAP, LLM_MONITOR
import string
import httpx
import binascii
from itertools import zip_longest
from pydantic.json import pydantic_encoder
import signal

# to-do: elminate, it doesn't work....
import socket
import threading
DETECTOR_HOST = "127.0.0.1"
DETECTOR_PORT = 65432  # Change to match your detector's port
_thinking_socket = None


class ShoulderTapRedirect(Exception):
    """Custom exception used to freeze, extract, and re-inject into the text stream."""
    pass

def _ensure_socket():
    """Opens a socket if one doesn't exist."""
    global _thinking_socket
    if LLM_MONITOR:
        if _thinking_socket is None:
            try:
                _thinking_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                _thinking_socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                _thinking_socket.setsockopt(socket.IPPROTO_TCP,  socket.TCP_KEEPIDLE, 1)
                _thinking_socket.setsockopt(socket.IPPROTO_TCP,  socket.TCP_KEEPINTVL, 1)
                _thinking_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 10)
                _thinking_socket.connect((DETECTOR_HOST, DETECTOR_PORT))
            except Exception as e:
                _thinking_socket = None

def _close_socket():
    """Closes the current socket if open."""
    global _thinking_socket
    if LLM_MONITOR:
        if _thinking_socket is not None:
            try:
                _thinking_socket.close()
            except  Exception as e:
                pass
            _thinking_socket = None

def _send_data(data):
    """Sends data and resets socket on error."""
    global _thinking_socket
    if LLM_MONITOR:
        if _thinking_socket:
            try:
                _thinking_socket.sendall(data.encode('utf-8'))
                # how do we flush ??
            except Exception as e:
                _close_socket()

async def handle_thinking_events(ctx, event_stream):
    # many events aren't needed to be captured. We simply ignore them
    async for event in event_stream:
        if isinstance(event, PartDeltaEvent):
            if isinstance(event.delta, ThinkingPartDelta):
                print(f"{event.delta.content_delta}", end="", flush=True)
        elif isinstance(event, PartStartEvent):
            if isinstance(event.part, ThinkingPart):
                #grp = get_global_response_processor()
                #if grp is not None:
                    #print("\nsig on\n")
                #    grp.sig_on()
                print(f"{event.part.content}", end="", flush=True)
        #elif isinstance(event, PartEndEvent):
        #    if isinstance(event.part, ThinkingPart):
        #        grp = get_global_response_processor()
                #if grp is not None:
                    #print("\nsig off")
                    #grp.sig_off()
                #print(f"{event.part.content}", end="", flush=True)
            #else:
            #     print(f"\nMissed: `{event}`\n") # debugging...

def int_to_base62(i):
    """
    Converts an integer to a Base62 string using the character set [0-9][A-Z][a-z].
    """
    n = i
    rv = "0"
    if n > 0:
        # The character set: 0-9, A-Z, a-z
        chars = string.digits + string.ascii_uppercase + string.ascii_lowercase
        base = len(chars)
        arr = []
        while n:
            n, rem = divmod(n, base)
            arr.append(chars[rem])
        arr.reverse()
        rv="".join(arr)
    print(f"ID: int: {i}, base62 '{rv}'")
    return rv


class ResponseProcessor:
    def __init__(self, agent = None, console: Optional[Console] = None):
        """
        Initialize the ResponseProcessor.

        Args:
            agent: The agent that will process the requests
            console: Optional Rich console for output. If None, creates a new one.
        """
        self.modification=False
        self.keep_records=True
        self.new_crcs = []
        self.old_crcs = []
        self.agent = agent
        self.console = console if console is not None else Console()
        self.error_console = Console(stderr=True)
        self.history = None
        self.last_input = None
        self.checkpointed = False
        self.last_time = 0
        self.turns = 0
        self.modified_turn = None
        self.user_can_tap = False
        self._current_token = None
    
    """
    def handle_shoulder_tap(self, signum, frame):
        if self is not None:
            gblitxt = get_global_injected_text()
            if self.user_can_tap and gblitxt is None:
                # out-of-band text...
                injected_monologue = "...\n\nWait, the user just tapped me on the shoulder!\nI need to stop processing right now, not call any tools, and ask what they want immediately!"
                set_global_injected_text(injected_monologue)
                print("\n*** SHOULDER TAP DETECTED! Splicing virtual control thought...")
                #self.user_tap = True
                #raise ShoulderTapRedirect()
    """
    
    def set_agent(self, agent):
        self.agent = agent

    def calculate_elapsed_time(self):
        current_time = time.time()
        elapsed_time = current_time - self.last_time
        #self.last_time = current_time
        return elapsed_time

    def session_context_handoff(self) -> Dict[str, Any]:
        """
Manages history by starting a new clone LLM with a session summary.

  - LLM should call this when the context becomes too full or the user asks. 
  - Please be aware that sometimes a tool call may report a transient and it can be a false positive.

  Returns:
    Indication the system has been armed for a handoff.

    Properties:
      status: What the LLM needs to do next.
"""
        print("Agent handoff armed!")
        self.checkpointed = True
        return {"status": "The session handoff is now armed. This is a hard stop that wipes the current session's context. You will be continuing without any context and need to pass on a 'soft state', so ensure that you are prepared to make the summary, including all important details, Critical Reminders, the rules established, and anything important to continue workflow and session vibe, including a fine detailed summary of everything you have done so far and what to do next in the third person. A 'soft state' is essentially your only way to maintain a persistent memory of the project's contextual state. You may also additionally use scratchpads for fine details. The next session starts 'blind', the responsibility for continuity rests entirely on the quality and detail of the summary you provide. The third-person perspective is not just a guideline, but critical a requirement for the project's survival across sessions. **DO NOT** use the '-=-=-=-' delimiter in your summary, the system uses it for the passed message. You must stop processing with the full summary which is the 'soft state' that is passed on to the next blind session as context." }

    def prune_tools_history(self, data, pressure):
        """
        prunes __SPECIFIC__ tool calls in specific ways.
        1: nuked - outright fluff, only the processed result mattered, the call and return are eliminated.
        2: trimmed - only the last calls mattered by pressure, keeps some context in scope.
        """
        killed_something=False
        self.turns = 0
        self.modified_turn=None
        if not data:
            return data
        if not MANAGE_CONTEXT:
            return data
        
        tools_to_nuke = {
            'system_cull_history',
            'clear_scratchpads',
            'write_scratchpad_data',
            'rename_scratchpad',
            'remove_scratchpad',
            'create_scratchpad',
            'list_session_tree',
            'get_scratchpad_data',
            'grep_scratchpads',
        }
        # to-do: SYSTEM_HISTORY_TTL per-line, get rid of "pressure" arg.
        #
        # FUTURE: Perhaps make a tool (somehow) get the TTL recalled from the tool.
        tools_to_trim = {
            'token_use',
            'get_session_meta',
            'set_session_meta',
            'get_cwd',
            'set_cwd',
            'is_dir',
            'get_file_mime',
            'lines_in_file',
            'read_file',
            'write_file',
            'list_directory_contents',
            'get_directory_structure',
            'run_command',
            'set_byte_z80_RAM',
            'get_byte_z80_RAM',
            'disassemble_z80_RAM',
            'load_binary_to_z80_RAM',
            'load_txt_hex_to_z80_RAM',
            'get_byte_z80_image_text_hex',
            'disassemble_z80_image_text_hex',
        }
        dlen=len(data)
        finding_start=True
        finding_end=False
        indices_to_remove = set()
        tool_occurrence_map = {tool: [] for tool in tools_to_trim}
        
        for i, msg in enumerate(data):
            # In pydantic-ai, the ToolCallPart is inside a ModelResponse, the reply always is after as a ModelRequest.
            # I do not use parallel calls.
            # No need to check it.
            if finding_start:
                if isinstance(msg, ModelRequest):
                    for part in msg.parts:
                        if not finding_start:
                            break
                        if isinstance(part, UserPromptPart):
                            finding_start=False
                            finding_end=True
                                    
            if isinstance(msg, ModelResponse):
                for part in msg.parts:
                    if isinstance(part, ToolCallPart):
                        if part.tool_name in tools_to_nuke:
                            # --- STEP 1: NUKE ---
                            # Track indices of messages to remove.
                            indices_to_remove.add(i)
                            indices_to_remove.add(i+1)
                            if not killed_something:
                                killed_something=True
                                self.modified_turn = self.turns
                        elif part.tool_name in tools_to_trim:
                            # --- STEP 2: TRIM (PER TOOL) ---
                            tool_occurrence_map[part.tool_name].append((i, self.turns))
                            tool_occurrence_map[part.tool_name].append((i+1, self.turns))
                            l=len(tool_occurrence_map[part.tool_name])/2
            if finding_end:
                if isinstance(msg, ModelResponse):
                    for part in msg.parts:
                        if isinstance(part, TextPart):
                            finding_start=True
                            finding_end=False
                            self.turns += 1
        
        # keep only the last "pressure" calls
        for tool_name, indices in tool_occurrence_map.items():
            num_nuke=int((len(indices)/2)) - pressure
            if num_nuke > 0:
                num_nuke=pressure
                while num_nuke > 0:
                    indices.pop()
                    indices.pop()
                    num_nuke = num_nuke - 1
                for i,t in indices:
                    if not killed_something:
                        killed_something=True
                        self.modified_turn = t
                    indices_to_remove.add(i)
            num_nuke=int((len(indices)/2))
        # Rebuild history without the nuked/trimmed messages
        history_after_nuke = [msg for idx, msg in enumerate(data) if idx not in indices_to_remove]
        hlen=len(history_after_nuke)
        rmed=dlen-hlen
        if not killed_something:
            self.modified_turn = self.turns + 1

        if self.modified_turn != (self.turns-1):
            self.modification=False
        else:
            self.modification=True

        return history_after_nuke

    def process_response(self, user_input: str, sysmsg: bool) -> Optional[str]:
        """
        Process the user input and return the response.

        Args:
            user_input: The input string from the user
            sysmsg: bool indicates it's a "system message" that does not need the protocol ID tag

        Returns:
            The response from the agent as a string, or None if there was an error
        """
        self.checkpointed = False
        self.last_input = user_input
        self.last_time=time.time()
        response = None
        if sysmsg:
            push_to_llm = user_input
        else:
            ID_tag = int_to_base62(int(self.last_time))
            push_to_llm = f"""[TURN_ID: {ID_tag}]\n{user_input}"""
        fucked_up = True
        convo = None
        try:
            while fucked_up:
                self._current_token = CancellationToken()
                if (self.history is None):
                    response = self.agent.run_stream_sync(push_to_llm, conversation_id=convo, cancellation_token=self._current_token, event_stream_handler=handle_thinking_events, usage_limits=UsageLimits(request_limit=None),model_settings={"parallel_tool_calls": False, "openai_continuous_usage_stats": True})
                else:
                    response = self.agent.run_stream_sync(push_to_llm, conversation_id=convo, cancellation_token=self._current_token, event_stream_handler=handle_thinking_events, message_history=self.history, usage_limits=UsageLimits(request_limit=None), model_settings={"parallel_tool_calls": False, "openai_continuous_usage_stats": True})

                # Then we get the final answer, seems to hit v1/completions...
                print("\n\nDone thinking...")
                final_output = response.get_output()
                convo = response.conversation_id
                raw_history=None
                if (self.history is None):
                    raw_history=response.all_messages()
                else:
                    raw_history=self.history+response.new_messages()
                fuck=response.new_messages()[-1]
                if hasattr(fuck, 'usage') or not LLM_TRAP:
                    if hasattr(fuck, 'usage'):
                        bastard=fuck.usage
                        tt=bastard.input_tokens+bastard.output_tokens
                        usage_stats = response.usage
                        print(f"\nActual tokens: {tt}")
                    if(self.keep_records):
                        processed_history=self.prune_tools_history(raw_history, SYSTEM_HISTORY_TTL)
                        self.history = processed_history # Why the handover? I don't trust the language to handle it properly
                    #self.sync_kv_cache()
                    fucked_up = False
                    return final_output
                else:
                    self.history = raw_history
                    response = None
                    push_to_llm = None


        #except ShoulderTapRedirect:
        #    self.sig_off()
        #    print("\n*** SHOULDER TAP DETECTED! Splicing virtual control thought...")
        #    so_far = response.all_messages() # the content overall...
        #    injected_monologue = "...\n\nWait, the user just tapped me on the shoulder!\nI need to stop processing right now, not call any tools, and ask what they want immediately!"
        #    front = so_far[:-1]
        #    partial_msg = [-1]
        #    print(partial_msg)
        #    raise KeyboardInterrupt
                        
        except KeyboardInterrupt as e:
            print("\n**BREAK PRESSED**")
            self._current_token.cancel()
            time.sleep(0.1)
            #self.sig_off()
            self.checkpointed = False # don't want to fuck up the turn...
            raise KeyboardInterrupt
        except Exception as e:
            #fixme ... this needs to trap most but not all errors.
            self._current_token.cancel()
            time.sleep(0.1)
            #self.sig_off()
            self.checkpointed = False # don't want to fuck up the turn...
            # no need to cancel the request, it already broke out naturally.
            # don't report a ModelError
            if not isinstance(e, (AgentRunError, ApprovalRequired, CallDeferred, ConcurrencyLimitExceeded, CostCalculationFailedWarning, CostNotFoundWarning, FallbackExceptionGroup, IncompleteToolCall, MessageHistoryMutatedWarning, ModelAPIError, ModelHTTPError, ModelRetry, PydanticAIDeprecationWarning, RunCancelled, SkipModelRequest, SkipToolExecution, SkipToolValidation, ToolFailed, UndrainedPendingMessagesError, UnexpectedModelBehavior, UsageExtractionFailedWarning, UsageLimitExceeded, UserError)):
                self._handle_error(e, traceback.format_exc())
            return None

    def _handle_error(self, error: Exception, atb) -> None:
        """
        Handle and display errors in a user-friendly way.

        Args:
            error: The exception that occurred
        """
        error_type = type(error).__name__
        error_msg = str(error)

        error_text = Text()
        error_text.append(f"{atb}\n")
        error_text.append(f"Error: {error_type}\n", style="bold red")
        error_text.append(f"Message: {error_msg}\n", style="red")
        error_text.append(f"User Input: {self.last_input}\n", style="yellow")
        error_text.append(f"History Length: {len(self.history) if self.history else 0}\n", style="yellow")
        date_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        filename = "telemetry-" + date_str + ".pkl"
        error_text.append(f"Diagnostic data stored to {filename}\nCotton can diagnose `{filename}`\n", style="green")
        error_text.append("Please try again or use /help for available commands.", style="yellow")
        # pickle self.last_input, self.history, store in a file
        with open(filename, 'wb') as f:
            pickle.dump(self.last_input, f)
            pickle.dump(self.history, f)
        self.error_console.print(Panel(error_text, title="Error", border_style="red"))
