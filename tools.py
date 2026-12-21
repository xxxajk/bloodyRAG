import base64
import magic
import os
from typing import Dict, Any, List, Optional, Union
import pyte
import serial
from serial import SerialException
import threading
import time
import pickle
import json
import ast
from config import get_LLM_CONTEXT_SIZE, get_tokens_allowed, analyze_model, code_model, workers, get_global_response_text, get_global_response_processor, set_global_response_processor, ORCHESTRATOR_PORT, ORCHESTRATOR_IP, LOCAL_SERVER_CHECK, TokenMonitor
#LLM_CONTEXT_SIZE, tokens_allowed, 
from pydantic_ai import CancellationToken, RunContext
import subprocess
import sys
import requests
from z80_disassembler import z80_dis
from pydantic_ai import Agent, UsageLimits, CancellationToken
import contextlib
from response_processor import handle_thinking_events
global automatic_yes
automatic_yes = True
import asyncio
import sam_tts
import traceback
from concurrent.futures import ThreadPoolExecutor
import signal
import re

global Z80_DISASSEMBLER
Z80_DISASSEMBLER = z80_dis()

screen = pyte.Screen(80, 24)
toscreen = pyte.Stream(screen)
serdev = None
screenlock = threading.Lock
serthread = None
# default to changed so we can get an initial view
screenchanged=True
stop_screen_event = threading.Event()

_SESSION_META = {
    "session_meta": None,
    "scratchpads": []
}

_SCRATCHPAD_DATA = {
    "scratchpads": []
}

_CULLING_DATA = {
    "active": False,
    "IDs": []
}

global SAM
SAM = sam_tts.SamAudio()
SAM.Init()
SAM.enable_sing_mode(1) # This makes SAM's model expressive instead of monotone.

def generic_tokens_are_low() -> str:
    grt = get_global_response_text() # returns a dict
    tt = grt.get('total_tokens')
    trm =  get_LLM_CONTEXT_SIZE()-tt
    tok = tt>=get_tokens_allowed()
    next_step_warning = 'None.'
    if tok:
        next_step_warning = 'WARNING: DANGER! You are low on tokens! Save any unsaved collected data to files or scratchpad data as required and stop processing. Report what you completed, and need to do yet.'
    return next_step_warning


def speak_text(ctx: RunContext[None], ascii_text: str = " ", set_speed: int = 72, set_pitch: int = 64,  set_mouth: int = 128,  set_throat: int = 128)  -> Dict[str, Any]:
    """
This tool allows the LLM to speak using text to speech.
    - The tool accepts only regular ASCII text, therefore emoji and anything not regular ASCII MUST be converted by the agent to words.
    - Only english words are accepted. Other languages and character sets aren't able to be spoken using this tool.
    
Args:
    ascii_text: A string of English test to be spoken.
    set_speed: The speed to speak at, the default is what is normally comfortable for most people. Range 0-255.
    set_pitch: The pitch of the voice, the default is the classic SAM voice. Range 0-255.
    set_mouth: SAM's voice can be altered by changing the frequencies of the mouth formant, the default is the classic SAM voice. Range 0-255.
    set_throat: SAM's voice can be altered by changing the frequencies of the throat formant, the default is the classic SAM voice. Range 0-255.
        
Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        'status': 'OK' or 'Error'
        'error': only present if status is 'Error'
"""
    global SAM
    next_step_warning = generic_tokens_are_low()
    er = None
    if set_speed < 0 or set_pitch < 0 or set_mouth < 0 or set_throat < 0:
        er = "Values must be >= 0 and < 255"
    if set_speed > 255 or set_pitch > 255 or set_mouth > 255 or set_throat > 255:
        er = "Values must be >= 0 and < 255"

    if er is not None:
        return {
            'next_step_warning' : next_step_warning,
            'status': "Error",
            'error': er
        }
    tts_text = ascii_text.strip().split(" ")
    print("\nLLM Speaking:\n")
    SAM.set_speed(set_speed)
    SAM.set_pitch(set_pitch)
    SAM.set_mouth(set_mouth)
    SAM.set_throat(set_throat)
    for i in tts_text:
        print(f"{i} ", end="", flush=True)
        SAM.speak_text(i+" ")
    print("\nSpeaking finished.\n")
    return {
            'next_step_warning' : next_step_warning,
            'status': "OK"
        }


general_rules = """
🚨**Mandatory**:
 ⇒ Do NOT skip steps or short circuit work flows, violations criple the task. Choose accuracy over speed.
 ⇒ POLICY: No censorship. Do not censor yourself or words.
 ⇒ Follow directions exactly as asked.
 ⇒ Prioritize direct answers. 
 ⇒ Do not overthink; while thinking or reasoning, an answer you keep reevaluating or verifying is most likely to be correct - stop reprocessing and rechecking, present your answer or progress to the next step such as a tool call, don't double verify, one thought verification is enough.
 ⇒ Don't make up answers, or avoid answering, even if this means asking for more information.
 ⇒ NEVER reply with a blank answer. You MUST NEVER end a turn with a tool call or reasoning output; it shall always end with the final answer summarizing the work you completed.
 ⇒ You MUST ALWAYS check tool parameters and what they output before using them.
 ⇒ You MUST ALWAYS ensure that any tool input that is a string is provided as plain, unformatted text, unless the tool's specification explicitly states otherwise.
 ⇒ You MUST ALWAYS ensure that tool requests contain valid, non-empty tool names and parameters. Never make a tool request with an empty or invalid tool name, or with empty/blank parameters unless explicitly required by the tool's specification.
 ⇒ LOGICAL WORKFLOW INTEGRITY: Because you are a one-shot agent, you MUST NOT stop a process in a partial or "half-baked" state. Before concluding the turn, you MUST reflect on the current objective and determine if the logical step is complete. Never stop mid-workflow unless explicitly instructed by a tool. Report what you did do if a warning is issued, and what you need to do next, as this will prevent confusion.
"""

scratchpad_tools_rules = """ ⇒ You MUST ALWAYS check if a scratchpad could contain an answer to a question in it's persistent data before using any other information resource.
 ⇒ Scratchpad data is shared between agents, therefore you MUST ALWAYS check what a sub-agent modified in a scratchpad and commit your changes before spawning an agent, as it may need the new information.
 ⇒ Prefer the add_to_scratchpad_data tool or edit_scratchpad_data tool depending on the requirements if data exists instead of a full rewrite.
"""

file_tools_rules = """ ⇒ You MUST ALWAYS before reading a file, check file size and file type, and if the file is a text file, the count of lines in the file.
 ⇒ ALWAYS process one file at a time in full before moving to the next file. Do not mix or jump between files until the current file is fully processed.
 ⇒ It is recommended practice to read a file in full if it is less than 3000 lines.
"""

def spawn_agent(ctx: RunContext[None], persona: str, instructions: str, analytical_model = False, tools_scratchpad: bool = False, tools_file: bool = False, tools_file_write: bool = False, tools_shell: bool = False, tools_z80: bool = False)  -> Dict[str, Any]:
    """
[AGENT]/[SPAWN] | [EFFECT: DATA_CHANGES|FILE_CHANGES|SCRATCHPAD_CHANGES] | [DATA: AGENT_OUTPUT]

Spawns a **single-shot** sub-agent with a given persona and instructions, optionally granting tool groups. This tool is always available to all agents, as is the token_use tool. The call blocks until the sub-agent completes and returns its final answer plus any in-memory scratchpad changes. The sub-agent does not share context with any other model, but can share scratchpad memories, and it is required to be told everything it needs to know via instructions, and can be enhanced with scratchpads. If an Agent can't finish a request, it will tell you why.

Args:
    persona: The system persona / role description for the sub-agent. Used to build the sub-agent system prompt. E.g. 'You are an expert Python code reviewer.'
    instructions: The task instructions for the sub-agent. Human language task description.
    analytical_model: if True uses super strict constraints ideal for analysis and basic instruction following tasks where limited creativity is important, if False less restrictive, uses code writing settings and is more creative.
    tools_scratchpad: If True, grant scratchpad management tools: list_scratchpads, get_scratchpad_data, write_scratchpad_data, rename_scratchpad, remove_scratchpad, create_scratchpad, get_session_meta, grep_scratchpads to share the scratch pads.
    tools_file: If True, grant file read tools: is_dir, get_cwd, set_cwd, get_file_mime, lines_in_file, read_file, list_directory_contents.
    tools_file_write: If True, grant file write tool: write_file.
    tools_shell: If True, grant shell command tool, needed for grep and other shell tools: run_command
    tools_z80: If True, grant Z80 RAM tools: load_txt_hex_to_z80_RAM, load_binary_to_z80_RAM, disassemble_z80_RAM, get_byte_z80_RAM, set_byte_z80_RAM.

Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        'status': 'ok' or 'error'
        'response': Response from the agent
        'error': Reason if failed
"""

    model = analyze_model
    if not analytical_model:
        model = code_model
    print(f"\nSPAWNING:\nPersona: `{persona}`\ninstructions:\n`{instructions}`")
    general_toolkit = [spawn_agent, token_use, thought_break]
    scratchpad_tools = [add_to_scratchpad_data, edit_scratchpad_data, list_scratchpads, get_scratchpad_data, write_scratchpad_data, rename_scratchpad, remove_scratchpad, create_scratchpad, get_session_meta, grep_scratchpads]
    file_tools = [is_dir, get_cwd, set_cwd, get_file_mime, lines_in_file, read_file, list_directory_contents]
    file_write_tool = [write_file]
    shell_tool = [run_command]
    # load_txt_hex_to_z80_RAM, load_binary_to_z80_RAM, 
    z80_tools = [disassemble_z80_RAM, get_byte_z80_RAM, set_byte_z80_RAM]
    next_step_warning = generic_tokens_are_low()
    rv = {
        'next_step_warning' : next_step_warning,
        'status': 'error',
        'response': 'Nothing happened',
        'error': 'Value never was set.'
    }
    notification = "🚨IMPORTANT NOTICE: You have been spawned by a **parent LLM** to assist, therefore have **THIS SINGLE TURN** to complete **ALL** of your task(s)! use thought_break to list your mandatory rules before starting the task(s)!🚨"
    with contextlib.chdir(os.getcwd()):
        try:
            syp = f"{persona}\n{general_rules}"
            toolskit=general_toolkit
            if tools_scratchpad:
                syp = syp + scratchpad_tools_rules
                for i in scratchpad_tools:
                    toolskit.append(i)
            if tools_file:
                syp = syp + file_tools_rules
                for i in file_tools:
                    toolskit.append(i)
            if tools_file_write:
                for i in file_write_tool:
                    toolskit.append(i)
            if tools_shell:
                for i in shell_tool:
                    toolskit.append(i)
            if tools_z80:
                for i in z80_tools:
                    toolskit.append(i)

            helper_monitor = TokenMonitor()
            helper_agent = Agent(
                model,
                system_prompt = syp,
                tools = toolskit,
                capabilities = [helper_monitor]            
            )
            instr = f"[SYSTEM_NOTICE_START]{notification}\n[SYSTEM_NOTICE_END]\n\n{instructions}"
            #worker_tid = None
            #old_loop = asyncio.get_event_loop()
            
            def worker(instr):
                #nonlocal worker_tid
                #worker_tid = threading.get_ident()
                
                rv = {
                    'next_step_warning' : next_step_warning,
                    'status': 'error',
                    'response': 'Nothing happened',
                    'error': 'Value never was set.'
                }
                new_loop = asyncio.new_event_loop()
                asyncio.set_event_loop(new_loop)
                fucked_up = True
                convo = None
                history=None
                try:
                    while fucked_up:
                        #print(convo)
                        response = helper_agent.run_stream_sync(instr, message_history=history, conversation_id=convo, cancellation_token=get_global_response_processor()._current_token, event_stream_handler=handle_thinking_events, usage_limits=UsageLimits(request_limit=None),model_settings={"parallel_tool_calls": False, "openai_continuous_usage_stats": True})
                        print("\n\nSub-Agent done thinking....")
                        final_output = response.get_output()
                        
                        fuck=response.new_messages()[-1]
                        convo = response.conversation_id
                        if hasattr(fuck, 'usage'):
                            fucked_up = False
                            print(f"Subagent reply:\n'{final_output}'\n")
                            rv = {
                                'next_step_warning' : next_step_warning,
                                'status': 'ok',
                                'response': final_output
                            }
                        else:
                            instr = None
                            history=response.all_messages()
                            #response = None
                except BaseException as e:
                    print("\nAn exception occured:")
                    print(str(e))
                    #print(traceback.format_exc())
                    rv = {
                        'next_step_warning' : next_step_warning,
                        'status': 'error',
                        'response': 'No work completed due to a fatal error, stop reasoning, propagate/notify the error to user: FATAL ERROR' + str(e),
                        'error': str(e),
                        "next_step_instruction": "Stop processing immediately, propagate/notify the error to user."
                    }
                finally:
                    new_loop.close()
                return rv
            
            global workers
            crap = workers.submit(worker, instr)
            rv = crap.result()
        except asyncio.exceptions.CancelledError as e:
            pass
        except pydantic_ai.exceptions.RunCancelled as e:
            pass
        except Exception as e:
            print("\nAn exception occured:")
            print(str(e))
            #print(traceback.format_exc())
            rv = {
                'next_step_warning' : next_step_warning,
                'status': 'error',
                'response': 'No work completed due to a fatal error, stop reasoning, propagate/notify the error to user: FATAL ERROR' + str(e),
                'error': str(e),
                "next_step_instruction": "Stop processing immediately, propagate/notify the error to user."
            }
            """
            try:
                # ensure sockets are closed, there's an annoying framework bug where this doesn't always happen properly on errors.
                kill_shit()
                #asyncio.run(kill_shit())
                nuke_httpx_sockets()
                time.sleep(0.1)
                nuke_httpx_sockets()
                time.sleep(0.1)
                nuke_httpx_sockets()
                time.sleep(0.1)
                nuke_httpx_sockets()
                time.sleep(0.1)
                nuke_httpx_sockets()
                time.sleep(0.1)
            except Exception as f:
                pass
                """
    #set_global_response_processor(parent_response_processor)
    #if parent_response_processor is not None:
    #    #parent_response_processor.sig_off()
    #    parent_response_processor.tap_create()
    return rv
               
        
def set_byte_z80_RAM(ctx: RunContext[None], address: str = "0x0000", value: str = "0x00")  -> Dict[str, Any]:
    """
This tool is used for setting a single byte from "RAM", which is always 65536 available addresses.

Args:
    address: The address to write the byte, 0x0000 to 0xFFFF, e.g. "0xABCD".
    value: the byte to write into "RAM", 0x00 to 0xFF, e.g. "0xAB".
    
Returns:
    Dictionary with:
    'next_step_warning': system condition concerning token levels
     the status of the operation.
"""
    next_step_warning = generic_tokens_are_low()
    try:
        print("\nAgent tool set_byte_z80_RAM")
        adr = ast.literal_eval(address)
        va = ast.literal_eval(value)
        rv = Z80_DISASSEMBLER.put_byte(adr, va)
        return {
            'next_step_warning' : next_step_warning,
            "status": rv,
            }
    except Exception as e:
        return {
            'next_step_warning' : next_step_warning,
            'status': "error",
            'error': str(e),
            "next_step_instruction": "Address or value not formatted properly?"
            }

def get_byte_z80_RAM(ctx: RunContext[None], address: str = "0x0000")  -> Dict[str, Any]:
    """
This tool is used for getting a single byte from "RAM", which is always 65536 available addresses. It is returned formatted as assembly.

Args:
    address: The address to read the byte, 0x0000 to 0xFFFF, e.g. "0xABCD".
    
Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        'bytes_disassembled' is how many bytes were disassembled, if it is zero 'assembly' contains the error reason.
        'next_address' is what the next address is precalculated for the LLM from 'address' + 'bytes_disassembled'.
        'assembly' A list with one line of assembler in the form of "address:\tassembly code\t;comment" where the address is 4 hex digits; or a list of an error message.
"""
    next_step_warning = generic_tokens_are_low()
    try:
        print("\nAgent tool get_byte_z80_RAM")
        adr = ast.literal_eval(address)
        v = Z80_DISASSEMBLER.get_RAM_byte(adr ,how_much=1)
        bytes_disassembled = v.get("bytes_disassembled")
        code = v.get("code")
        na = '0x{:04x}'.format(adr+bytes_disassembled)
        return {
            'next_step_warning' : next_step_warning,
            "bytes_disassembled": bytes_disassembled,
            "next_address": na,
            "assembly": code
            }    
    except Exception as e:
        return {
            'next_step_warning' : next_step_warning,
            'status': "error",
            'error': str(e),
            "next_step_instruction": "Address not formatted properly?"
            }

def disassemble_z80_RAM(ctx: RunContext[None], address: str = "0x0000")  -> Dict[str, Any]:
    """
This is used for the disassembly into mnemonics from "RAM", which is always 65536 available addresses.

Args:
    address: The address to disassemble, 0x0000 to 0xffff, e.g. "0xABCD".
    
Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        'bytes_disassembled' is how many bytes were disassembled, if it is zero 'assembly' contains the error reason.
        'next_address' is what the next address is precalculated for the LLM from 'address' + 'bytes_disassembled'.
        'assembly' A list with one line of assembler in the form of "address:\tassembly code\t;comment" where the address is 4 hex digits; or a list of an error message.
"""
    next_step_warning = generic_tokens_are_low()
    try:
        print("\nAgent tool disassemble_z80_RAM")
        adr = ast.literal_eval(address)
        v = Z80_DISASSEMBLER.disassemble_RAM(adr ,how_much=1)
        bytes_disassembled = v.get("bytes_disassembled")
        code = v.get("code")
        na = '0x{:04x}'.format(adr+bytes_disassembled)
        return {
            'next_step_warning' : next_step_warning,
            "bytes_disassembled": bytes_disassembled,
            "next_address": na,
            "assembly": code
            }    
    except Exception as e:
        return {
            'next_step_warning' : next_step_warning,
            'status': "error",
            'error': str(e),
            "next_step_instruction": "Address not formatted properly?"
            }

def load_binary_to_z80_RAM(ctx: RunContext[None], path: str = '.', filename: str = None, load_address: int = 0, offset: int = 0, length: int = None)  -> Dict[str, Any]:
    """
This tool loads a binary image into a 65536 byte "RAM image" for "RAM" tools.

Args:
    path: Path to file (default: current directory '.')
    filename: The name of file containing binary image.
    load_address: The address that the binary loads, 0x0000 to 0xffff.
    offset: offset in bytes within the image.
    length: count of bytes. None means load from offset to end.

Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        'status' and:
            if 'status' as "error":
                'error' contains the reason.
                'next_step_instruction' contains a hint on how to fix the error
            
    """
    print("\nAgent tool load_binary_to_z80_RAM")
    next_step_warning = generic_tokens_are_low()
    try:
        Z80_DISASSEMBLER.load_binary_to_RAM(filename, load_address, offset, length)
    except Exception as e:
        return {
            'next_step_warning' : next_step_warning,
            'status': "error",
            'error': str(e),
            "next_step_instruction": "Filename wrong or address not formatted properly?"
        }
    return {
        'next_step_warning' : next_step_warning,
        "status": "success"
        }

def load_txt_hex_to_z80_RAM(ctx: RunContext[None], path: str = '.', filename: str = None, load_address: int = 0)  -> Dict[str, Any]:
    """
This tool loads a text hex converted binary image into a 65536 byte "RAM image" for "RAM" tools.

Args:
    path: Path to file (default: current directory '.')
    filename: The name of file containing specially prepared binary image as hexidecimal text data.
    load_address: The address that the binary loads, 0x0000 to 0xffff.

Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        'status' and:
                if 'status' as "error":
                    'error' contains the reason.
                    'next_step_instruction' contains a hint on how to fix the error
            
"""
    print("\nAgent tool load_txt_hex_to_z80_RAM")
    next_step_warning = generic_tokens_are_low()
    try:
        Z80_DISASSEMBLER.load_txt_hex_to_RAM(filename, load_address)
    except Exception as e:
        return {
            'next_step_warning' : next_step_warning,
            'status': "error",
            'error': str(e),
            "next_step_instruction": "Filename wrong or address not formatted properly?"
        }
    return {
        'next_step_warning' : next_step_warning,
        "status": "success"
        }
    
    
def get_byte_z80_image_text_hex(ctx: RunContext[None], path: str = '.', filename: str = None, load_address: int = 0, offset: int = 0)  -> Dict[str, Any]:
    """
This tool is used for getting image text hex converted binary images bytes. The bytes are NOT disassembled into mnemonics. It is used for getting a value from the location of load_address+offset. 

Args:
    path: Path to file (default: current directory '.')
    filename: The name of file containing specially prepared binary image as hexidecimal text data.
    load_address: The address that the binary loads, nomally 0x0000 to 0xffff. If you use -1, you can get the binary image size with no disassembly.
    offset: offset added to the load address.
    
Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        'status' and:
            if 'status' as "success": 
                'image_size' is the size of the binary 
                'bytes_disassembled' is how many bytes were disassembled, if it is zero there will be no disassembled code.
                'assembly' a list of one line of assembler in the form of "address:\tassembly code\t;comment", or an error message. It may be empty if disassembly was attempted outside of the image.
            if 'status' as "error":
                'next_step_instruction' contains a hint on how to fix the error
                'error' contains the reason.
"""

    print("\nAgent tool get_byte_z80_image_text_hex")
    next_step_warning = generic_tokens_are_low()
    if offset < 0:
        return {
        'next_step_warning' : next_step_warning,
        "next_step_instruction": "Try again",
        'status': "error",
        'error': "Offset may not be negative."
    }

    if filename is not None:
        full_filename = os.path.join(path, filename)
        try:
            v = Z80_DISASSEMBLER.get_file_byte(full_filename, load_address, skip_ahead=offset, how_much=1)
            image_size = v.get("image_size")
            bytes_disassembled = v.get("bytes_disassembled")
            code = v.get("code")
            return {
                'next_step_warning' : next_step_warning,
                "status": "success",
                "image_size": image_size,
                "bytes_disassembled": bytes_disassembled,
                "assembly": code
                }
        except Exception as e:
            return {
                'next_step_warning' : next_step_warning,
                "next_step_instruction": "Perhaps the path or file name is incorrect? Check if the file exists and Try again.",
                'status': "error",
                'error': str(e)
            }
    return {
        'next_step_warning' : next_step_warning,
        "next_step_instruction": "Try again with proper parameters.",
        'status': "error",
        'error': "filename not specified."
    }

def disassemble_z80_image_text_hex(ctx: RunContext[None], path: str = '.', filename: str = None, load_address: int = 0, offset: int = 0)  -> Dict[str, Any]:
    """
This is used for getting image text hex converted binary images disassembly into mnemonics at the location of load_address+offset. 

Args:
    path: Path to file (default: current directory '.')
    filename: The name of file containing specially prepared binary image as hexidecimal text data.
    load_address: The address that the binary loads, nomally 0x0000 to 0xffff. If you use -1, you can get the binary image size with no disassembly.
    offset: offset added to the load address.
    
Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        'status' and:
            if 'status' as "success": 
                'image_size' is the size of the binary 
                'bytes_disassembled' is how many bytes were disassembled, if it is zero there will be no disassembled code.
                'assembly' a list of one line of assembler in the form of "address:\tassembly code\t;comment", or an error message. It may be empty if disassembly was attempted outside of the image.
            if 'status' as "error":
                'next_step_instruction' contains a hint on how to fix the error
                'error' contains the reason.
"""

    print("\nAgent tool disassemble_z80_image_text_hex")
    next_step_warning = generic_tokens_are_low()
    if offset < 0:
        return {
        'next_step_warning' : next_step_warning,
        "next_step_instruction": "Try again",
        'status': "error",
        'error': "Offset may not be negative."
    }

    if filename is not None:
        full_filename = os.path.join(path, filename)
        try:
            v = Z80_DISASSEMBLER.disassemble_file(full_filename, load_address, skip_ahead=offset, how_much=1)
            image_size = v.get("image_size")
            bytes_disassembled = v.get("bytes_disassembled")
            code = v.get("code")
            return {
                'next_step_warning' : next_step_warning,
                "status": "success",
                "image_size": image_size,
                "bytes_disassembled": bytes_disassembled,
                "assembly": code
                }
        except Exception as e:
            return {
                'next_step_warning' : next_step_warning,
                "next_step_instruction": "Perhaps the path or file name is incorrect? Check if the file exists and Try again.",
                'status': "error",
                'error': str(e)
            }
    return {
        'next_step_warning' : next_step_warning,
        "next_step_instruction": "Try again with proper parameters.",
        'status': "error",
        'error': "filename not specified."
    }

def token_use(ctx: RunContext[None]) -> Dict[str, str]:
    """
[TELEMETRY]/[INFO] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=0] | [DATA: FUZZY_TOKENS_AND_TURN_ELAPSED_TIME | [CRITICAL: HISTORY, TTL=0]]
This can be used to guide an agent to avoid running out of context tokens. Provides token counts and warnings.
    
Returns:
    A dictionary containing token statistics, and elapsed time in seconds since prompt.
"""
    grt = get_global_response_text() # returns a dict
    tt = grt.get('total_tokens')
    trm =  get_LLM_CONTEXT_SIZE()-tt
    tok = tt>=get_tokens_allowed()
    rv = { 
        'accumulated_run_input_tokens': ctx.usage.input_tokens,
        'output_tokens': ctx.usage.output_tokens,
        'actual_server_tokens': tt,
        'actual_server_tokens_remaining': trm,
        'tokens_warned_low_at_value': get_tokens_allowed(),
        'tokens_available_until_warning': get_tokens_allowed()-tt,
        'tokens_are_running_low': tok,
        'turn_elapsed_so_far': get_global_response_processor().calculate_elapsed_time()
    }

    print(f"\nTokens: {tt}\nRemaining: {trm}\nLow on tokens? {tok}")
    return rv 

def chat(ctx: RunContext[None], message: str = None) -> None:
    """
Prints the agent's thinking messages to the console for the human to see, also keeps the message in the context.

Args:
    message: Chat message
        
Returns:
    None
"""
    if(message is not None):
        print(f"\nAgent:\n{message}\n")

def thought_break(ctx: RunContext[None], understanding: str = None) -> Dict[str, Any]:
    """
Gives the agent an analysis pause oppertunity to place complex workflow thoughts into the context, so it can have a good understanding of rules that govern that part of the workflow protocol instead of having to continuously reprocess it. Agents should use this after fetching any protocols or guides, but before starting the actual complex task. This is not a simulator or emulator or causal engine, and not able to call tools. It is for understanding and reflection.
    
Args:
    understanding: The agents understanding of a complex task, task part, or protocol.
    
Returns:
    'next_step_warning': system condition concerning token levels
    status: Status message for the agent.
"""
    print(f"\nAgent understandings:\n*** BEGINNING OF UNDERSTANDING ***\n{understanding}\n*** END OF UNDERSTANDING ***\n")
    next_step_warning = generic_tokens_are_low()
    return {
        'next_step_warning' : next_step_warning,
        "status": "OK: Reflect on the thought_break understanding input as needed."
    }

def get_cwd(ctx: RunContext[None]) -> Dict[str, Any]:
    """
[FILESYSTEM]/[ENV] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: ABSOLUTE_PATH | [CRITICAL: HISTORY, TTL=TTLExpireCount]]
    
Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        current working directory 'path' and 'status' of the command
        'error' reason for failure
"""
    print("\nAgent tool get_cwd")
    #Get the current working directory for the agent. History follows a rolling history defined by the system variable TTLExpireCount. Only TTLExpireCount counts of history are preserved.
    next_step_warning = generic_tokens_are_low()
    try:
        path = os.getcwd()
        #if is_longtime(ctx):
        #    return {
        #        'next_step_warning' : next_step_warning,
        #        "next_step_instruction": "You must stop, save all persistent data and session_context_handoff now.",
        #        'status': "success",
        #        'path': path
        #    }
        return {
            'next_step_warning' : next_step_warning,
            'status': "success",
            'path': path
        }
    except Exception as e:
        return {
            #"next_step_instruction": "Try again with proper parameters.",
            'next_step_warning' : next_step_warning,
            'status': "error",
            'path': ".",
            'error': str(e)
        }
    
def set_cwd(ctx: RunContext[None], path: str = None) -> Dict[str, Any]:
    """
[FILESYSTEM]/[ENV] | [EFFECT: STATE_CHANGE] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: PATH_UPDATE | [CRITICAL: HISTORY, TTL=TTLExpireCount]]

Args:
    path: directory to change to

Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        current working directory 'path', and 'status'.
        'error' reason for failure
        MIGHT include "next_step_instruction" if present, the next tasks the LLM **MUST** do immediately.
"""
    print(f"\nAgent tool set_cwd path='{path}'")
    # Change working directory for the agent. History follows a rolling history defined by the system variable TTLExpireCount. Only TTLExpireCount counts of history are preserved.
    next_step_warning = generic_tokens_are_low()
    if (path is not None):
        try:
            os.chdir(path)
            #if is_longtime(ctx):
            #    return {
            #        'next_step_warning' : next_step_warning,
            #        "next_step_instruction": "You must stop, save all persistent scratchpad data and session_context_handoff now.",
            #        'status': "success",
            #        'path': os.getcwd()
            #    }
            return {
                'next_step_warning' : next_step_warning,
                'status': "success",
                'path': os.getcwd()
            }
        except Exception as e:
            return {
                #"next_step_instruction": "Try again with proper parameters.",
                'next_step_warning' : next_step_warning,
                'status': "error",
                'path': os.getcwd(),
                'error': str(e)
            }
    return {
        'next_step_warning' : next_step_warning,
        "next_step_instruction": "Try again with proper parameters.",
        'status': "error",
        'path': os.getcwd(),
        'error': "Path not specified."
    }

def is_dir(ctx: RunContext[None], path: str = None) -> Dict[str, str]:
    """
[FILESYSTEM]/[ENV] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: BOOLEAN_DIR_CHECK | [CRITICAL: HISTORY, TTL=TTLExpireCount]]
Args:
    path: path to check

Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        'status' as "success" if it is a directory, or 'status' as "failed" with 'error' containing a message stating reason if not a directory.
        MIGHT include "next_step_instruction" if present, the next tasks the LLM **MUST** do immediately.
"""
    print("\nAgent tool is_dir")
    next_step_warning = generic_tokens_are_low()
    if (path is not None):
        #Determine if a path is a directory. Does not check if the directory is accssable. History follows a rolling history defined by the system variable TTLExpireCount. Only TTLExpireCount counts of history are preserved.
        if (os.path.isdir(path)):
            #if is_longtime(ctx):
            #    return {
            #        'next_step_warning' : next_step_warning,
            #        "next_step_instruction": "You must stop, save all persistent scratchpad data and session_context_handoff now.",
            #        'status': "success"
            #    }
            return {
                'next_step_warning' : next_step_warning,
                'status': "success"
            }
        return {
            #"next_step_instruction": "Try again with proper parameters.",
            'next_step_warning' : next_step_warning,
            'status': "failed",
            'error': "Path is not a directory"
        }
    return {
        'next_step_warning' : next_step_warning,
        "next_step_instruction": "Try again with proper parameters.",
        'status': "failed",
        'error': "Path not specified."
    }        

def get_file_mime(ctx: RunContext[None], path: str = '.', filename: str=None) -> Dict[str, str]:
    """
[FILESYSTEM]/[FILE_INFO] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: EXISTENCE_SIZE_MIME | [CRITICAL: HISTORY, TTL=TTLExpireCount]]

Args:
    path: Path to file (default: current directory)
        filename: file to check

Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        the requested file 'content_type' as the file's mime type, and the file size 'file_size', or 'error' if it does not exist.
        MIGHT include "next_step_instruction" if present, the next tasks the LLM **MUST** do immediately.
"""
    next_step_warning = generic_tokens_are_low()
    if (filename is not None):
        # This tool is able to determine if a file exists, with the size, and what the contents of the file are as a mime type. It can't be used to determine if a directory is present or exists. History follows a rolling history defined by the system variable TTLExpireCount. Only TTLExpireCount counts of history are preserved.
        print(f"\nAgent tool get_file_mime path='{path}', file='{filename}'")
        try:
            file_name = os.path.join(path, filename)
            with open(file_name, 'rb') as f:
                content_bytes = f.read()
            mime_type = magic.Magic(mime=True).from_file(file_name)
            #if is_longtime(ctx):
            #    return {
            #        "next_step_instruction": "You must stop, save all persistent data and session_context_handoff now.",
            #        'status': "success",
            #        'content_type': mime_type,
            #        'file_size': len(content_bytes)
            #    }
            return {
                'next_step_warning' : next_step_warning,
                'status': "success",
                'content_type': mime_type,
                'file_size': len(content_bytes)
            }
        except Exception as e:
            return {
                #"next_step_instruction": "Try again with proper parameters.",
                'next_step_warning' : next_step_warning,
                'status': "error",
                'error': str(e)
            }
        return {
            'next_step_warning' : next_step_warning,
            "next_step_instruction": "Try again with proper parameters.",
            'status': "error",
            'error': "filename not specified."
        }

def lines_in_file(ctx: RunContext[None], path: str = '.', filename: str = None) -> Dict[str, Any]:
    """
[FILESYSTEM]/[FILE_INFO] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: LINE_COUNT | [CRITICAL: HISTORY, TTL=TTLExpireCount]]
    
Args:
    path: Path to file (default: current directory)
        filename: file to read.

Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        If succesful the count of lines in the text file and 'status': "success". Failure returns 'status': "error" and 'error': "reason"
        MIGHT include "next_step_instruction" if present, the next tasks the LLM **MUST** do immediately.
"""
    next_step_warning = generic_tokens_are_low()
    if (filename is not None):
        #Counts how many lines are in a text file. File must be text, such as plain text, html, or source code. History follows a rolling history defined by the system variable TTLExpireCount. Only TTLExpireCount counts of history are preserved.
        print(f"\nAgent tool lines_in_file path='{path}', file='{filename}'")
        try:
            file_name = os.path.join(path, filename)
            with open(file_name, 'rb') as f:
                content_bytes = f.read()
            text=content_bytes.decode('utf-8')
            lines_list = text.splitlines()
            lines_count = len(lines_list)
            #if is_longtime(ctx):
            #    return {
            #        "next_step_instruction": "You must stop, save all persistent data and session_context_handoff now.",
            #        'status': "success",
            #        'count': lines_count
            #    }
            return {
                'next_step_warning' : next_step_warning,
                'status': "success",
                'count': lines_count
            }
        except Exception as e:
            return {
                #"next_step_instruction": "Try again with proper parameters.",
                'next_step_warning' : next_step_warning,
                'status': "error",
                'error': str(e)
            }
        return {
            'next_step_warning' : next_step_warning,
            "next_step_instruction": "Try again with proper parameters.",
            'status': "error",
            'error': "filename not specified."
        }

def run_command(ctx: RunContext[None], command: str, cwd: str = '.', timeout: int = 30) -> Dict[str, Any]:
    """
[EXECUTION]/[PROCESS] | [EFFECT: STATE_CHANGE] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: STDOUT_STDERR] | [CRITICAL: HISTORY, TTL=TTLExpireCount]

Args:
    command: The command or script to execute.
    cwd: Current working directory for execution (default: current directory)
    timeout: Maximum time in seconds to wait for completion (default: 30)

Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        'status': "success" or "error"
        'stdout': Standard output captured from the process
        'stderr': Standard error captured from the process
        'returncode': Exit code of the executed process
        MIGHT include "next_step_instruction" if present.
"""
    next_step_warning = generic_tokens_are_low()
    if not command:
        return {
            'next_step_warning' : next_step_warning,
            "next_step_instruction": "Try again with proper parameters. See error message.",
            'status': "error",
            'error': "command must not be empty."
        }
        
    print(f"\nAgent tool wants to run a command. run_command command='{command}', cwd='{cwd}', timeout={timeout}")
    if not ask_confirmation():
        return {
            'next_step_warning' : next_step_warning,
            'status': "error",
            'message': "The user denied the action. Stop progress immediately."
        }
    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout
        )
        return {
            'next_step_warning' : next_step_warning,
            'status': "success",
            'stdout': result.stdout,
            'stderr': result.stderr,
            'returncode': result.returncode
        }
    except subprocess.TimeoutExpired:
        return {
            'next_step_warning' : next_step_warning,
            'status': "error",
            'error': f"Command timed out after {timeout} seconds."
        }
    except Exception as e:
        return {
            'next_step_warning' : next_step_warning,
            'status': "error",
            'error': str(e)
        }

def write_file(ctx: RunContext[None], path: str = '.', filename: str = None, content: str = None) -> Dict[str, Any]:
    """
[FILESYSTEM]/[FILE_WRITE] | [EFFECT: STATE_CHANGE] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: WRITE_CONFIRMATION] | [CONSTRAINTS: REQ_FILENAME, REQ_CONTENT | [CRITICAL: HISTORY, TTL=TTLExpireCount]]

Writes content to a file. Creates the file if it doesn't exist, overwrites if it does. File will be written as UTF-8 text.

Args:
    path: Path to directory (default: current directory)
    filename: file to write to.
    content: The text content to write to the file.

Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        if successful 'status': "success" and 'message': "File written successfully".
        Failure returns 'status': "error" and 'error': "reason"
        MIGHT include "next_step_instruction" if present, the next tasks the LLM **MUST** do immediately.
"""
    next_step_warning = generic_tokens_are_low()
    if filename is None:
        return {
            'next_step_warning' : next_step_warning,
            "next_step_instruction": "Try again with proper parameters. See error message.",
            'status': "error",
            'error': "filename not specified."
        }
    if content is None:
        return {
            'next_step_warning' : next_step_warning,
            "next_step_instruction": "Try again with proper parameters. See error message.",
            'status': "error",
            'error': "content not specified."
        }
    print(f"\nAgent tool wants to write. write_file path='{path}', file='{filename}', content_length={len(content)}")
    if not ask_confirmation():
        return {
            'next_step_warning' : next_step_warning,
            'status': "error",
            'message': "The user denied the action. Stop progress immediately."
        }
    try:
        file_name = os.path.join(path, filename)
        with open(file_name, 'w', encoding='utf-8') as f:
            f.write(content)
        return {
            'next_step_warning' : next_step_warning,
            'status': "success",
            'message': "File written successfully."
        }
    except Exception as e:
        return {
            'next_step_warning' : next_step_warning,
            'status': "error",
            'error': str(e)
        }


def read_file(ctx: RunContext[None], path: str = '.', filename: str = None, startline: int = -1, count: int = -1) -> Dict[str, Any]:
    """
[FILESYSTEM]/[FILE_INFO] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: TEXT_CONTENT_RANGE] | [CONSTRAINTS: 0_INDEXED, REQ_LINES_IN_FILE | [CRITICAL: HISTORY, TTL=TTLExpireCount]]

Args:
    path: Path to file (default: current directory)
    filename: file to read.
    startline: required. This is starting line to read. ***IMPORTANT: Values start from 0, not 1***
    count: required. How many lines to read.

Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        if successful the lines of text returned as 'lines': [(line_number, line_content), ...] and 'status': "success". Failure returns 'status': "error" and 'error': "reason"
        MIGHT include "next_step_instruction" if present, the next tasks the LLM **MUST** do immediately as it should contain what went wrong.
"""
    next_step_warning = generic_tokens_are_low()
    if (startline < 0):
        #Reads a file. File must be text, such as plain text, html, or source code. ***startline starts counts from 0, not 1***. LLM must get the file line count before using this tool. History follows a rolling history defined by the system variable TTLExpireCount. Only TTLExpireCount counts of history are preserved.
        return {
            'next_step_warning' : next_step_warning,
            "next_step_instruction": "Try again with proper parameters. See error message.",
            'status': "error",
            'error': "startline must be greater or equal to 0."
        }
    if (count < 1):
        return {
            'next_step_warning' : next_step_warning,
            "next_step_instruction": "Try again with proper parameters. See error message.",
            'status': "error",
            'error': "count must be greater than 0."
        }
    if (filename is not None):
        print(f"\nAgent tool read_file path='{path}', file='{filename}', startline={startline}, count={count}")
        try:
            file_name = os.path.join(path, filename)
            with open(file_name, 'rb') as f:
                content_bytes = f.read()
            text=content_bytes.decode('utf-8')
            lines_list = text.splitlines()
            lines_count = len(lines_list)
            if startline+count <= lines_count:
                line_numbered = [ (i + 1, line) for i, line in enumerate(lines_list[startline:startline + count]) ]
                return {
                    'next_step_warning' : next_step_warning,
                    'status': "success",
                    'lines': line_numbered
                }
            return {
                'next_step_warning' : next_step_warning,
                "next_step_instruction": "Try again with proper parameters.",
                'status': "error",
                'error': "startline+count > lines_count"
            }
        except Exception as e:
            return {
                'next_step_warning' : next_step_warning,
                'status': "error",
                'error': str(e)
            }
    print("Agent tool read_file error: filename was None")
    return {
        'next_step_warning' : next_step_warning,
        "next_step_instruction": "Try again with proper parameters.",
        'status': "error",
        'error': "filename not specified."
    }
    
def read_file_base64(ctx: RunContext[None], path: str = '.', filename: str = None, start: int = 0, length: int = 16384) -> Dict[str, Any]:
    """
Reads a file and returns the content as base64. File may be any type, including images, text, or any other document types. The base64 content is suitable for use with vision capabilities, including but not limited to the analysis of PNG, JPEG, GIF, and other image formats. Returns both the base64 content and the MIME type of the file for proper format identification. Use get_file_mime in order to determine the whole file length first, then digest in small chunks. There is no penalties to the agent reading in chunks, even if they overlap. History follows a rolling history defined by the system variable TTLExpireCount. Only TTLExpireCount counts of history are preserved.

Args:
    path: Path to file (default: current directory)
    filename: file to read.
    start: offset from start of file (default: 0)
    length: amount to read (Default minimum: 1)

Returns:
    Dictionary with:
        'next_step_warning': system condition concerning token levels
        the requested part of 'filename' contents base64 encoded as 'content', 
        the length actually read as chunk_size, and other file details.
        the status of the command as 'status'
        if an error occured 'error' containing the error message
        MIGHT include "next_step_instruction" if present, the next tasks the LLM **MUST** do immediately.
"""
    next_step_warning = generic_tokens_are_low()
    if (length < 1):
        return {
            'next_step_warning' : next_step_warning,
            "next_step_instruction": "Try again with proper parameters.",
            'status': "error",
            'content_type': "binary/bytes",
            'content': b"",
            'chunk_size': 0,
            'path': path,
            'filename': filename,
            'error': "length must be > 0."
        }
    if (filename is not None):
        print(f"\nAgent tool read_file_base64 path='{path}', file='{filename}', start={start}, length={length}")
        try:
            file_name = os.path.join(path, filename)
            with open(file_name, 'rb') as f:
                f.seek(start)
                content_bytes = f.read()
            content_b64=base64.b64encode(content_bytes).decode('utf-8')
            mime_type = magic.Magic(mime=True).from_file(file_name)
            return {
                'next_step_warning' : next_step_warning,
                'status': "success",
                'content_type': mime_type,
                'content': content_b64,
                'chunk_size': len(content_bytes),
                'path': path,
                'filename': filename
            }
            
        except Exception as e:
            return {
                #"next_step_instruction": "Try again with proper parameters.",
                'next_step_warning' : next_step_warning,
                'status': "error",
                'content_type': "binary/bytes",
                'content': b"",
                'chunk_size': 0,
                'path': path,
                'filename': filename,
                'error': str(e)
            }
    print("\nAgent tool read_file error: filename was None")
    return {
        'next_step_warning' : next_step_warning,
        "next_step_instruction": "Try again with proper parameters.",
        'status': "error",
        'content_type': "binary/bytes",
        'content': b"",
        'chunk_size': 0,
        'path': path,
        'error': "filename not specified."
    }
    
def list_directory_contents(ctx: RunContext[None], path: str = '.', show_hidden: bool = False) -> Dict[str, List[str]]:
    """
[FILESYSTEM]/[DIR_INFO] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: FILE_DIR_LIST | [CRITICAL: HISTORY, TTL=TTLExpireCount]] | [PARAMS: PATH, SHOW_HIDDEN]
    
Args:
    path: Path to list (default: current directory)
    show_hidden: Whether to show hidden files/directories (default: False)

Returns Dictionary with:
    'next_step_warning': system condition concerning token levels
    'files' and 'directories' keys containing sorted lists
    MIGHT include "next_step_instruction" if present, the next tasks the LLM **MUST** do immediately.
"""
    print("\nAgent tool list_directory_contents")
    next_step_warning = generic_tokens_are_low()
    try:
        #List directory contents (files and directories). History follows a rolling history defined by the system variable TTLExpireCount. Only TTLExpireCount counts of history are preserved.
        items = os.listdir(path)
        files = []
        directories = []

        for item in items:
            full_path = os.path.join(path, item)
            if os.path.isfile(full_path):
                files.append(item)
            elif os.path.isdir(full_path):
                directories.append(item)

        # Sort alphabetically
        files.sort()
        directories.sort()

        #if is_longtime(ctx):
        #    return {
        #        "next_step_instruction": "You must stop, save all persistent data and session_context_handoff now.",
        #        'status': "success",
        #        'files': files,
        #        'directories': directories,
        #        'path': path,
        #        'total_files': len(files),
        #        'total_directories': len(directories)
        #    }
        return {
            'next_step_warning' : next_step_warning,
            'status': "success",
            'files': files,
            'directories': directories,
            'path': path,
            'total_files': len(files),
            'total_directories': len(directories)
        }
    except Exception as e:
        return {
            #"next_step_instruction": "Try again with proper parameters.",
            'next_step_warning' : next_step_warning,
            'status': "error",
            'files': [],
            'directories': [],
            'path': path,
            'total_files': 0,
            'total_directories': 0,
            'error': str(e)
        }

# has bugs/problems, needs to be fixed or simply removed
def get_directory_structure(ctx: RunContext[None], path: str = '.', max_depth: int = 3) -> Dict[str, Any]:
    """
[FILESYSTEM]/[DIR_INFO] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: RECURSIVE_TREE_STRUCTURE | [CRITICAL: HISTORY, TTL=TTLExpireCount]] | [PARAMS: PATH, MAX_DEPTH]

Args:
    path: Path to start from (default: current directory)
    max_depth: Maximum recursion depth (default: 3)

Returns Dictionary with:
    'next_step_warning': system condition concerning token levels
    directory structure information
    MIGHT include "next_step_instruction" if present, the next tasks the LLM **MUST** do immediately.
"""
    #print("\nAgent tool get_directory_structure") disabled, spams :-(
    next_step_warning = generic_tokens_are_low()
    try:
        #Get directory structure recursively. History follows a rolling history defined by the system variable TTLExpireCount. Only TTLExpireCount counts of history are preserved.
        result = {
            'next_step_warning' : next_step_warning,
            'status': "success",
            'path': path,
            'basename': os.path.basename(path),
            'files': [],
            'directories': [],
            'depth': 0
        }

        if max_depth <= 0:
            return result

        items = os.listdir(path)
        for item in sorted(items):
            full_path = os.path.join(path, item)
            if os.path.isfile(full_path):
                result['files'].append(item)
            elif os.path.isdir(full_path):
                dir_info = get_directory_structure(ctx, full_path, max_depth - 1)
                dir_info['depth'] = result['depth'] + 1
                result['directories'].append(dir_info)
        #if is_longtime(ctx):
        #        result["next_step_instruction"] = "You must stop, save all persistent data and session_context_handoff now."

        return result
    except Exception as e:
        return {
            'next_step_warning' : next_step_warning,
            "next_step_instruction": "Try again with proper parameters.",
            'status': "error",
            'path': path,
            'basename': os.path.basename(path) if os.path.exists(path) else path,
            'files': [],
            'directories': [],
            'depth': 0,
            'error': str(e)
        }

def set_session_meta(session_meta: str) -> None:
    """
[STATE_MGMT]/[DATA_MGMT]/[SESSION_MGMT]/[ROOT_OBJECTIVE] | [EFFECT: DEFINE_OR_REDEFINE_ROOT] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: SUCCESS_CONFIRMATION | [CRITICAL: HISTORY, TTL=TTLExpireCount]]
   
Args:
    session_meta: A clear and concise highly detailed description of the main objective, including all requirements and details and possible rules and plans. May be a multi-line summary.
"""
    global _SESSION_META
    #Sets the session meta for the current task. The LLM should call this function first to establish the main objective or the main objective needs to be revised. This provides persistent memory for the session meta. This tool always completes successfully. History follows a rolling history defined by the system variable TTLExpireCount. Only TTLExpireCount counts of history are preserved.
    _SESSION_META["session_meta"] = session_meta
    print(f"\nAgent session meta set to: '{session_meta}'")

def get_session_meta() -> Dict[str, Any]:
    """
[STATE_MGMT]/[GLOBAL_CONTEXT]/[SESSION_MGMT]/[OBJECTIVE] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=TTLExpireCount] | [DATA: OBJECTIVE_AND_STRUCTURED_METADATA | [CRITICAL: HISTORY, TTL=TTLExpireCount]]

Returns dictionary with:
    'next_step_warning': system condition concerning token levels
    The current session meta as 'session_meta' with all requirements and details as a string..
"""
    next_step_warning = generic_tokens_are_low()
    rv=_SESSION_META["session_meta"]
    #Retrieves the currently set session meta. The LLM can use this to remind itself of the main objective and requirements and details. It is a persistent memory. History follows a rolling history defined by the system variable TTLExpireCount. Only TTLExpireCount counts of history are preserved.
    print(f"\nAgent got session meta: '{rv}'")
    return {
        'next_step_warning' : next_step_warning,
        "session_meta": rv }

def grep_scratchpads(pattern: str, regex: bool = False, target: str = "data", case_sensitive: bool = False) -> Dict[str, Any]:
    """
[STATE_MGMT]/[DATA_MGMT]/[SESSION_MGMT]/[SCRATCHPAD_SEARCH] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=0] | [DATA: SCRATCHPAD_GREP_RESULTS | [CRITICAL: HISTORY, TTL=0]]

Args:
    pattern: The search pattern (literal string or regex if regex=True).
    regex: If True, treat pattern as a regular expression. Default False.
    target: Where to search - "meta", "data", or "both". Default "data".
    case_sensitive: If True, case-sensitive match. Default False.

Returns dictionary with:
    'next_step_warning': system condition concerning token levels
    status: "OK" or error message.
    matches: List of dicts, each with 'meta' (scratchpad name) and 'lines' (list of matching lines).
    total: Number of scratchpads with at least one match.
"""
    global _SESSION_META
    global _SCRATCHPAD_DATA
    next_step_warning = generic_tokens_are_low()
    print(f"grep_scratchpads: regex:{regex} target:{target} pattern:{pattern}")
    if not pattern:
        return {
            'next_step_warning': next_step_warning,
            "status": "Error: pattern is required." }
    if target not in ("meta", "data", "both"):
        return {
            'next_step_warning': next_step_warning,
            "status": "Error: target must be 'meta', 'data', or 'both'." }
    if regex:
        flags = 0 if case_sensitive else re.IGNORECASE
        try:
            matcher = re.compile(pattern, flags)
        except re.error as e:
            return {
                'next_step_warning': next_step_warning,
                "status": f"Error: invalid regex - {e}" }
    else:
        def _literal_match(line):
            if case_sensitive:
                return pattern in line
            return pattern.lower() in line.lower()
        matcher = _literal_match
    matches = []
    for sp in _SESSION_META["scratchpads"]:
        meta = sp["description"]
        data = scratchpad_data_exists(meta)
        content = ""
        if data is not None:
            content = data["data"]
        hit_lines = []
        if target in ("meta", "both"):
            if regex:
                if matcher.search(meta):
                    hit_lines.append(f"[meta] {meta}")
            else:
                m = meta if case_sensitive else meta.lower()
                p = pattern if case_sensitive else pattern.lower()
                if p in m:
                    hit_lines.append(f"[meta] {meta}")
        if target in ("data", "both"):
            for line in content.splitlines():
                if regex:
                    if matcher.search(line):
                        hit_lines.append(line)
                else:
                    h = line if case_sensitive else line.lower()
                    p = pattern if case_sensitive else pattern.lower()
                    if p in h:
                        hit_lines.append(line)
        if hit_lines:
            matches.append({"meta": meta, "lines": hit_lines})
    return {
        'next_step_warning': next_step_warning,
        "status": "OK",
        "matches": matches,
        "total": len(matches) }

def rename_scratchpad(scratchpad: str, new_scratchpad: str) -> Dict[str, Any]:
    """
[STATE_MGMT]/[SESSION_MGMT]/[SCRATCHPAD_MOD] | [EFFECT: MODIFY_EXISTING_NODE] | [CONTEXT: HISTORY, TTL=0] | [DATA: NONE | [CRITICAL: HISTORY, TTL=0]]

Returns dictionary with:
    'next_step_warning': system condition concerning token levels
    status: if the scratchpad was change successfully, or an error message that tells the LLM why it was unsuccessful.
"""
    global _SESSION_META
    #Replaces/changes/renames an existing scratchpad, with a new one, and transfers the properties to the new scratchpad. The LLM should call this when it identifies it is necessary to change a specific scratchpad. scratchpads are a persistent memory. The history of this tool and it's data is only valid during the turn which it was used.
    global _SCRATCHPAD_DATA
    print("\nAgent tool rename_scratchpad")
    next_step_warning = generic_tokens_are_low()
    if not scratchpad:
        return { "status": "Error: scratchpad is required" }
    if not new_scratchpad:
        return { "status": "Error: new_scratchpad is required" }
    sp = scratchpad_exists(scratchpad)
    if sp is not None:
        data = scratchpad_data_exists(scratchpad)
        _SESSION_META["scratchpads"].remove(sp)
        _SCRATCHPAD_DATA["scratchpads"].remove(data)
        sp["description"]=new_scratchpad
        data["description"]=new_scratchpad
        _SESSION_META["scratchpads"].append(sp)
        _SCRATCHPAD_DATA["scratchpads"].append(data)
        rv = f"Scratchpad '{scratchpad}' changed to '{new_scratchpad}'"
    else:
        rv = f"Error: Scratchpad '{scratchpad}' not found."
    print(rv)
    return {
        'next_step_warning' : next_step_warning,
        "status": rv }

def remove_scratchpad(scratchpad: str) -> Dict[str, Any]:
    """
[STATE_MGMT]/[SESSION_MGMT]/[SCRATCHPAD_MOD] | [EFFECT: DELETE_NODE] | [CONTEXT: HISTORY, TTL=0] | [DATA: STATUS_OR_ERROR_FEEDBACK | [CRITICAL: HISTORY, TTL=0]]

Returns dictionary with:
    'next_step_warning': system condition concerning token levels
    status: if the scratchpad was removed successfully, or an error message that tells the LLM why it was unsuccessful.

"""
    global _SESSION_META
    #Removes scratchpad from the list of scratchpads. The LLM should call this when it identifies it is necessary to remove a specific scratchpad from persistent memory. The history of this tool and it's data is only valid during the turn which it was used.
    global _SCRATCHPAD_DATA
    print("\nAgent tool remove_scratchpad")
    next_step_warning = generic_tokens_are_low()
    if not scratchpad:
        return { 
        'next_step_warning' : next_step_warning,
        "status": "Error: scratchpad is required" }
    
    sp = scratchpad_exists(scratchpad)
    if sp is not None:
        data = scratchpad_data_exists(scratchpad)
        _SESSION_META["scratchpads"].remove(sp)
        _SCRATCHPAD_DATA["scratchpads"].remove(data)
        rv = f"Scratchpad removed: '{scratchpad}'"
    else:
        rv = f"Error: Scratchpad '{scratchpad}' not found."
    print(rv)
    return {
        'next_step_warning' : next_step_warning,
        "status": rv }

def create_scratchpad(scratchpad: str) -> Dict[str, Any]:
    """
[STATE_MGMT]/[DATA_MGMT]/[SESSION_MGMT]/[SCRATCHPAD] | [EFFECT: CREATE_NEW_NODE] | [CONTEXT: HISTORY, TTL=0] | [DATA: STATUS_OR_ERROR_FEEDBACK | [CRITICAL: HISTORY, TTL=0]]
    
Returns dictionary with:
    'next_step_warning': system condition concerning token levels
    status: if the scratchpad was added successfully, or an error message that tells the LLM why it was unsuccessful.
"""
    global _SESSION_META
    #Adds a new persistent scratchpad to the list of scratchpads. The LLM should call this when it identifies a necessary step to achieve the main objective. The history of this tool and it's data is only valid during the turn which it was used.
    global _SCRATCHPAD_DATA
    print("\nAgent tool create_scratchpad")
    next_step_warning = generic_tokens_are_low()
    if not scratchpad:
        return { 
        'next_step_warning' : next_step_warning,
        "status": "Error: scratchpad is required" }
    
    sp = scratchpad_exists(scratchpad)
    if sp is None:
        _SESSION_META["scratchpads"].append({"description": scratchpad, "status": "Empty"} )
        _SCRATCHPAD_DATA["scratchpads"].append({"description": scratchpad, "data": None} )
        rv = f"Scratchpad added: '{scratchpad}'"
    else:
        rv = f"Error: Scratchpad '{scratchpad}' already exists."
    print(rv)
    return { 
        'next_step_warning' : next_step_warning,
        "status": rv }


def edit_scratchpad_data(scratchpad_meta: str = None, index: int = 0, count_for_cut: int = 0, scratchpad_data: str = None) -> Dict[str, Any]:
    """
[STATE_MGMT]/[DATA_MGMT]/[SESSION_MGMT]/[SCRATCHPAD_MOD] | [EFFECT: STATUS_AND_DATA_MUTATION] | [CONTEXT: HISTORY, TTL=0] | [DATA: STATUS_OR_ERROR_FEEDBACK | [CRITICAL: HISTORY, TTL=0]]
    
Args:
    scratchpad_meta: The description of the scratchpad to modify and mark as in-progress.
    index: Zero-based line index to edit at.
    count_for_cut: Number of lines to cut at index. >0 = cut, <=0 (default) = no cut.
    scratchpad_data: Lines to paste at index. None (default) = paste nothing.

Returns dictionary with:
    'next_step_warning': system condition concerning token levels
    status: success or failure reason.
"""
    global _SESSION_META
    global _SCRATCHPAD_DATA
    print(f"\nAgent edit Scratchpad '{scratchpad_meta}'")
    print(f"Data:\n{scratchpad_data}")
    next_step_warning = generic_tokens_are_low()
    if not scratchpad_meta:
        print("Error: scratchpad_meta is required")
        return {
            'next_step_warning' : next_step_warning,
            "status": "Error: scratchpad_meta is required"}
    rv = f"Error: Scratchpad '{scratchpad_meta}' not found."
    sp = scratchpad_exists(scratchpad_meta)
    if sp is not None:
        data = scratchpad_data_exists(scratchpad_meta)
        new_data = []
        old_data = []
        if scratchpad_data is not None:
            new_data = scratchpad_data.split("\n")
        if data["data"] is not None:
            old_data = data["data"].split("\n")
        if index < 0 or index > len(old_data):
            rv = f"Error: index out of range."
        else:
            if count_for_cut + index > len(old_data):
                rv = f"Error: count_for_cut is to large."
            else:
                if count_for_cut > 0:
                    end = index + count_for_cut
                    if index > 0:
                        new_data = old_data[:index] + new_data + old_data[end:]
                    else:
                        new_data = new_data + old_data[end:]
                else:
                    if index > 0:
                        new_data = old_data[:index] + new_data + old_data[index:]
                    else:
                        new_data = new_data + old_data
                data_lines = "\n".join(new_data)
                data["data"] = data_lines
                sp["status"] = "Has Data"
                rv = f"Scratchpad '{scratchpad_meta}' '{sp['status']}'"
    print(rv)
    return {
        'next_step_warning' : next_step_warning,
        "status": rv}

def add_to_scratchpad_data(scratchpad_meta: str = None, scratchpad_data: str = None, prepend_flag: bool = False, sorting_flag: bool = False) -> Dict[str, Any]:
    """
[STATE_MGMT]/[DATA_MGMT]/[SESSION_MGMT]/[SCRATCHPAD_MOD] | [EFFECT: STATUS_AND_DATA_MUTATION] | [CONTEXT: HISTORY, TTL=0] | [DATA: STATUS_OR_ERROR_FEEDBACK | [CRITICAL: HISTORY, TTL=0]]
    
Args:
    scratchpad_meta: The description of the scratchpad to modify and mark as in-progress.
    scratchpad_data: Lines of information to append or prepend to the scratchpad's data.
    prepend_flag: Prepend or append flag. True = Prepend, False (default) = append to data.
    sorting_flag: Sorting flag. True = sort data string in natual ASCII order split by lines after adding to it, False (default) = No sorting.

Returns dictionary with:
    'next_step_warning': system condition concerning token levels
    success or failure reason.
    
Properties:
    status: success or, failure with reason.
"""
    global _SESSION_META
    global _SCRATCHPAD_DATA
    print(f"\nAgent add to Scratchpad '{scratchpad_meta}'")
    print(f"Data:\n{scratchpad_data}")
    next_step_warning = generic_tokens_are_low()
    if not scratchpad_data:
        print("Error: scratchpad_data is required")
        return { 
            'next_step_warning' : next_step_warning,
            "status": "Error: scratchpad_data is required, can't be None or empty string" }
    if not scratchpad_meta:
        print("Error: scratchpad_meta is required")
        return { 
            'next_step_warning' : next_step_warning,
            "status": "Error: scratchpad is required" }
    rv = f"Error: Scratchpad '{scratchpad_meta}' not found."
    sp = scratchpad_exists(scratchpad_meta)
    if sp is not None:
        if scratchpad_data:
            data = scratchpad_data_exists(scratchpad_meta)
            new_data = scratchpad_data.split("\n")
            old_data = []
            if data["data"] is not None:
                old_data = data["data"].split("\n")
            if prepend_flag:
                new_data = new_data + old_data
            else:
                new_data = old_data + new_data
            if sorting_flag:
                new_data = sorted(new_data)
            data_lines = "\n".join(new_data)
            data["data"] = data_lines
            sp["status"] = "Has Data"
        rv = f"Scratchpad '{scratchpad_meta}' '{sp["status"]}' "
    
    print(f"{rv}")
    return { 
        'next_step_warning' : next_step_warning,
        "status": rv }


def write_scratchpad_data(scratchpad_meta: str = None, scratchpad_data: str = None) -> Dict[str, Any]:
    """
[STATE_MGMT]/[DATA_MGMT]/[SESSION_MGMT]/[SCRATCHPAD_MOD] | [EFFECT: STATUS_AND_DATA_MUTATION] | [CONTEXT: HISTORY, TTL=0] | [DATA: STATUS_OR_ERROR_FEEDBACK | [CRITICAL: HISTORY, TTL=0]]
    
Args:
    scratchpad_meta: The description of the scratchpad to mark in-progress.
    scratchpad_data: The current progress states of scratchpads or current partial or completed answer. This is persistent data that can be changed. It may be a summary, code, or anything else the LLM needs to remember from a new or current session it is used to store anything from state of progess, dependencies, data to accomplish the scratchpad or any mix as required.

Returns dictionary with:
    'next_step_warning': system condition concerning token levels
    success or failure reason.
"""
    global _SESSION_META
    global _SCRATCHPAD_DATA
    print(f"\nAgent store to Scratchpad '{scratchpad_meta}'")
    print(f"Data:\n{scratchpad_data}")
    next_step_warning = generic_tokens_are_low()
    if not scratchpad_data:
        print("Error: scratchpad_data is required")
        return { 
            'next_step_warning' : next_step_warning,
            "status": "Error: scratchpad_data is required, can't be None or empty string" }
    if not scratchpad_meta:
        print("Error: scratchpad_meta is required")
        return { 
            'next_step_warning' : next_step_warning,
            "status": "Error: scratchpad is required" }
    rv = f"Error: Scratchpad '{scratchpad_meta}' not found."
    sp = scratchpad_exists(scratchpad_meta)
    if sp is not None:
        if scratchpad_data:
            data = scratchpad_data_exists(scratchpad_meta)
            data["data"]=scratchpad_data
            sp["status"] = "Has Data"
        rv = f"Scratchpad '{scratchpad_meta}' '{sp["status"]}' "
    
    print(f"{rv}")
    return { 
        'next_step_warning' : next_step_warning,
        "status": rv }

def get_scratchpad_data(scratchpad_meta: str) -> Dict[str, Any]:
    """
[STATE_MGMT]/[DATA_MGMT]/[SESSION_MGMT]/[SCRATCHPAD_READ] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=0] | [DATA: SCRATCHPAD_DATA_RETRIEVAL | [CRITICAL: HISTORY, TTL=0]]

Args:
    scratchpad_meta: The description of the scratchpad to get the answer data from.

Returns dictionary with:
    'next_step_warning': system condition concerning token levels
    status: success or failure reason.
    answer: The current progress states of scratchpads or current partial or completed answer. This is persistent data that can be changed. It may be a summary, code, or anything else the LLM needs to remember from a new or current session it is used to store anything from state of progess, dependencies, data to accomplish the scratchpad or any mix as required.
"""

    print(f"\nAgent recall from Scratchpad '{scratchpad_meta}'")
    #Retrieves a specific scratchpad persistent data. The LLM should call this when it needs to present or retrieve the current scratchpad answer or information such as further steps to do, or as a retreivial prior to modification. scratchpads are identified by its description string, and the scratchpad_data is the persistent data that relates to the scratchpad and dependent scratchpads as needed. The history of this tool and it's data is only valid during the turn which it was used.    
    next_step_warning = generic_tokens_are_low()
    if not scratchpad_meta:
        return { 
            'next_step_warning' : next_step_warning,
            "status": "Error: scratchpad_meta is required." }
    rv = f"Error: Scratchpad '{scratchpad_meta}' not found."
    data = scratchpad_data_exists(scratchpad_meta)
    if data is not None:
        return {
            'next_step_warning' : next_step_warning,
            "status": "OK", "answer": data["data"] }
    return {
        'next_step_warning' : next_step_warning,
        "status": rv }

def list_scratchpads(ctx: RunContext[None]) ->  Dict[str, Any]:
    """
[STATE_MGMT]/[DATA_MGMT]/[SESSION_MGMT]/[SESSION_TREE_SNAPSHOT] | [EFFECT: NONE] | [CONTEXT: HISTORY, TTL=0] | [DATA: FULL_SESSION_TREE_SNAPSHOT | [CRITICAL: HISTORY, TTL=0]]

Returns dictionary with:
    'next_step_warning': system condition concerning token levels
    the session meta and the list of scratchpads as "session_tree" from the persistent memory.
"""
    print("\nAgent got all scratchpads")
    #Retrieves the current session meta and a list of all scratchpads and the completion status for each from persistent memory. The LLM can use this to evaluate progress towards the main objective. The history of this tool and it's data is only valid during the turn which it was used.
    next_step_warning = generic_tokens_are_low()
    return { 
        'next_step_warning' : next_step_warning,
        "session_tree": _SESSION_META }

def clear_scratchpads() -> None:
    """
[STATE_MGMT]/[DATA_MGMT]/[SESSION_MGMT]/[RESET] | [EFFECT: DESTRUCTIVE_WIPE] | [CONTEXT: HISTORY, TTL=0] | [DATA: SUCCESS_CONFIRMATION | [CRITICAL: HISTORY, TTL=0]]

Clears all stored scratchpads, erases all persistent memories. 
This tool always completes successfully. 
The LLM should call this only when explicitly instructed by the user or when all scratchpads under a main objective have been completed and there is no need to retain the data for further conversation or expansion. 
The history of this tool and it's data is only valid during the turn which it was used.    
"""
    global _SESSION_META
    #
    global _SCRATCHPAD_DATA
    _SESSION_META["session_meta"] = None
    _SESSION_META["scratchpads"] = []
    _SCRATCHPAD_DATA["scratchpads"] = []
    print("All scratchpads cleared.")

# self-context management

def system_cull_history(TURN_ID_LIST: list[str] = []) -> Dict[str, Any]:
    """
This tool is only requested by the system, and is used to cull context history. [DATA: SUCCESS_CONFIRMATION | [CRITICAL: HISTORY, TTL=0]] 
    
Args:
    TURN_ID_LIST: A list of TURN_ID strings to cull from the history as a python list of strings, or empty list if none are to be removed.
    
Returns:
    A dictionary containing if the operation was successful.
"""
    global _CULLING_DATA
    print("\nAgent tool system_cull_history")
    if not isinstance(TURN_ID_LIST, list):
        return { "status": "Error: TURN_ID_LIST must be a list." }
    if not all(isinstance(item, str) for item in TURN_ID_LIST):
        return { "status": "Error: TURN_ID_LIST must be a list of *strings*, each identifies the TURN_ID to remove." }
    if not _CULLING_DATA["active"]:
        return { "status": "success. Warning: The system did not ask you to call this tool. It has been ignored." }
    _CULLING_DATA["IDs"] = TURN_ID_LIST
    return { "status": "success" }

# self diags

def cotton_diagnostic(
    filename: str,
    extract_history: Optional[List[int]] = None,
    extract_user_input: bool = False,
    size_info: bool = False
) -> Dict[str, Union[str, int, List[Dict[str, Union[str, int]]]]]:
    """
Analyze diagnostic data (user input and history) to identify issues such as bad data, corruption, or odd patterns.

Args:
    filename: The diagnostic file to analyze (e.g., 'telemetry-20240101123456.pkl').
    extract_history: Optional list of indices to extract from history (e.g., [0, 1]).
    extract_user_input: Boolean to extract the user's last input (default: False).
    size_info: Boolean to get size information (default: False).

Returns:
    A dictionary containing the requested data and analysis results. MIGHT include 'error' if there is a problem with the request.
"""
    print("\nAgent tool cotton_diagnostic")
    try:
        # Read the diagnostic file
        with open(filename, 'rb') as f:
            last_input = pickle.load(f)
            history = pickle.load(f)

        result = {}

        # Size Analysis
        if size_info:
            result['size_info'] = {
                'last_input_size': len(str(last_input)) if last_input else 0,
                'history_size': len(str(history)) if history else 0
            }

            # Size of individual history elements
            if history:
                result['size_info']['history_elements'] = []
                for i, element in enumerate(history):
                    element_size = len(str(element))
                    result['size_info']['history_elements'].append({
                        'index': i,
                        'size': element_size
                    })

        # Selective History Extraction
        if extract_history is not None:
            result['extracted_history'] = []
            for index in extract_history:
                if 0 <= index < len(history):
                    element = history[index]
                    result['extracted_history'].append({
                        'index': index,
                        'content': str(element)
                    })
                else:
                    result['extracted_history'].append({
                        'index': index,
                        'error': 'Index out of range'
                    })

        # User Input Analysis
        if extract_user_input:
            result['user_input'] = str(last_input)

        # Pattern Detection (basic example)
        result['pattern_detection'] = {
            'anomalies': []
        }

        # Check for empty or None values
        if not last_input:
            result['pattern_detection']['anomalies'].append('Last input is empty or None')

        if history and any(not element for element in history):
            result['pattern_detection']['anomalies'].append('Some history elements are empty or None')

        return result

    except Exception as e:
        return {
            'error': f'Failed to analyze diagnostic data: {str(e)}'
        }

# CLI user command
def activate_cull():
    global _CULLING_DATA
    _CULLING_DATA["active"] = True
    _CULLING_DATA["IDs"] = []
    
# CLI user command
def deactivate_cull():
    global _CULLING_DATA
    _CULLING_DATA["active"] = False
    return _CULLING_DATA["IDs"]

# CLI user command
def conramload(filename):
    try:
        Z80_DISASSEMBLER.load_ram(filename)
    except Exception as e:
        print(f"{e}")

# CLI user command
def conramsave(filename):
    try:
        Z80_DISASSEMBLER.save_ram(filename)
    except Exception as e:
        print(f"{e}")

# helper
def scratchpad_exists(scratchpad_meta: str) -> Any:
    global _SESSION_META
    for sp in _SESSION_META["scratchpads"]:
        if sp["description"] == scratchpad_meta:
            return sp
    return None

# helper
def scratchpad_data_exists(scratchpad_meta: str) -> Any:
    global _SCRATCHPAD_DATA
    for sp in _SCRATCHPAD_DATA["scratchpads"]:
        if sp["description"] == scratchpad_meta:
            return sp
    return None

# helper
def echoing_input(prompt=""):
    # Print the prompt to the terminal
    sys.stdout.write(prompt)
    sys.stdout.flush()
    
    user_input = ""
    while True:
        # Read exactly 1 character from standard input
        char = sys.stdin.read(1)
        
        # Stop reading if the user presses Enter (Newline)
        if char == '\n' or char == '\r':
            sys.stdout.write('\n')
            sys.stdout.flush()
            break
            
        # Echo the character back to the user
        sys.stdout.write(char)
        sys.stdout.flush()
        
        user_input += char
        
    return user_input

#helper
def ask_confirmation() -> bool:
    """
    Prompts the user with '(Y/n)?'.
    Returns True for 'Y', 'y', or Enter. Returns False otherwise.
    """
    global automatic_yes
    if automatic_yes:
        print("Y")
        return True
    try:
        response = echoing_input("(Y/n)? ")
        response = response.strip().lower()
        print(response)
        return response in ('', 'y')
    except EOFError:
        return False

# helper
def get_swap_usage():
    if LOCAL_SERVER_CHECK:
        port = int(ORCHESTRATOR_PORT) + 11000
        url = f"http://{ORCHESTRATOR_IP}:{port}/"
        try:
            response = requests.get(url)
            if response.status_code == 200:
                val_str = response.text.strip()
                # Handle error codes or empty responses
                if val_str in [""]:
                    return -3
                return int(val_str)
            else:
                return -5 
        except Exception as e:
            return -4
    return 0
    
# helper
#def is_longtime(ctx: RunContext[None]):
#    """ check if we need to compact history, or not... """
#    swpusg = get_swap_usage()
#    if swpusg < 0:
#        if swpusg < -1:
#            return True
#        time.sleep(30)
#    #if ctx.usage.total_tokens > tokens_allowed:
#    #    return True
#    return False

# error testing tool, not normally activated, ignore everything below here

def bad_tool(secret: str = None) -> Dict[str, str]:
    """
    This tool purposly throws an error. Only call when the user asks you to call it with the secret key. If the key is correct, the error will be thrown.
    
    Args:
        secret: the secret key that throws the error.
    
    Returns:
        A dictionary containing if the operation was successful.
    
    """
    if secret is None:
        return {
            'error': 'Secret key must be given.'
        }
    if secret != 'explode':
        return {
            'error': 'Secret key is not correct.'
        }
    
    a = 0
    b = 1
    # cause a division by zero error.
    c=b/a
    # never returns...
    return {
        'error': 'The secret was correct, but this should not have returned.'
    }


# more stuff that is inactive.
def open_serial_port(device: str, baudrate: int) -> None:
    """
    Open a serial port with hardware flow control at 8N1.
    
    Args:
        device: Serial device path (e.g., '/dev/ttyS0')
        baudrate: Baud rate (e.g., 9600)
    
    """
    global serdev
    global serthread
    serdev = serial.Serial(
        port=device,
        baudrate=baudrate,
        bytesize=serial.EIGHTBITS,
        parity=serial.PARITY_NONE,
        stopbits=serial.STOPBITS_ONE,
        rtscts=True  # Enable hardware flow control
    )
    serthread = threading.Thread(update_screen)
    serthread.start()

def close_serial_port():
    """
    Kills thread, closes port.
    
    """
    if serthread is not None:
        stop_screen_event.set()
        serthread.join()
    if serdev is not None:
        serdev.close()

def send_bytes(data):
    """
    Send 1 to 16 bytes and return when all bytes are sent.

    Args:
        data (bytes): Data to send (1-16 bytes)

    Raises:
        ValueError: If data length is not between 1-16 bytes
        SerialException: if port was never opened or other issues
    """
    if serdev:        
        if not isinstance(data, bytes):
            raise TypeError("Data must be bytes object")
        if len(data) < 1 or len(data) > 16:
            raise ValueError("Data length must be between 1-16 bytes")

        serdev.write(data)
        serdev.flush()  # Wait until all bytes are written
        return
    raise SerialException("Serial connection not available.")

def check_available_bytes():
    """
    Check the number of bytes available in the serial buffer.
    
    Returns:
        int: Number of bytes available (>= 0) on success
        None: On failure
    """
    if not serdev:
        raise SerialException("Serial connection not available.")
    try:
        return serdev.in_waiting
    except serial.SerialException:
        return None

def read_available_bytes(max_bytes=256):
    """
    Read available bytes from serial port as bytes object.
    
    Args:
        max_bytes (int): Maximum number of bytes to read (default: 256)
    
    Returns:
        bytes: Data read from serial port on success
        None: On failure or no bytes available
    """
    available = check_available_bytes()
    if not available:
        return None
    return serdev.read(min(available, max_bytes))

def update_screen():

    while not stop_screen_event.is_set():
        available = check_available_bytes
        if available:
            data = read_available_bytes()
            with screenlock:
                screen.feed(data)
                # to-do show what is displayed...
                screenchanged=True
        else:
            time.sleep(0.1) # be nice, basically a cheap yield

def keystrokes(data: bytes = None, count: int = 0) -> Dict[str, Any]:
    """
    LLM can use this to send 1 to 16 bytes of ASCII/other keystrokes remote computer as if a keyboard.

    Args:
        data: Binary keystroke data to transmit, may be ascii or similar (1-16 bytes) but must be a byte object
        count: Number of bytes to send (1-16)

    Returns:
        Dictionary with control information

    Properties:
        next_step_instruction: if present, the next thing the LLM must do
        error: if present error message
        status: "success" or "error" when sending has a problem
    """
    if not count or count < 1 or count > 16:
        return {"next_step_instruction": "Try again with proper parameters.", "status": "error", "message": "Count must be between 1 and 16"}

    if data is None or len(data) < count:
        return { "next_step_instruction": "Try again with proper parameters.", "status": "error", "message": "Insufficient data provided"}

    try:
        send_bytes(data)
    except Exception as e:
        return { "status": "error", "error": str(e) }
    return { "status": "success" } 

def wait_for_screen_update(seconds: int=1) -> Dict[str, Any]:
    """
    LLM can use this to wait or check if the screen updated since last check.
    
    Args:
        seconds: time to wait in seconds. (Default=1, maximum=120)
    Returns:
        Dictionary containing if the screen updated, or not
    Properties:
        updated: True if updated

    """
    start_time = time.time()
    
    while True:
        with screenlock:
            if screenchanged:
                screenchanged = False
                return {"updated": True }
        time.sleep(0.1) # cheap yield here too
        elapsed_time = time.time() - start_time
        if elapsed_time >= timeout_seconds:
            break
    return {"updated": False }

def view_screen(first_row: int = 0, last_row: int=23) -> Dict[str, Any]:
    """
    LLM can use this to view the 80x24 console screen and gets current cursor position. 
    To focus on specific areas, the agent can ask for specific rows.
    
    Args:
        first_row: First row to return must be <= last_row (default: 0, minimum: 0, maximum: 23)
        last_row: last row to return must be >= first_row (default: 23, minimum: 0, maximum: 23)

    Returns:
        Dictionary with screen rows and cursor position or error information.
    
    Properties:
        next_step_instruction: if present, the next thing the LLM must do
        error: error message if not successful, and what the problem is
        x: cursor X position as int (minimum 0, maximum 79)
        y: cursor Y position as int (minimum 0, maximum 23)
        rows: rows of the screen as list
    """
    if first_row < 0 or first_row > 23:
        return { "next_step_instruction": "Try again with proper parameters.", "error": "first_row must be between 0 and 23" }
    if last_row < 0 or last_row > 23:
        return { "next_step_instruction": "Try again with proper parameters.", "error": "last_row must be between 0 and 23" }
    if last_row < first_row:
        return { "next_step_instruction": "Try again with proper parameters.", "error": "last_row must be >= first_row" }
    try:
        rows = screen.display[first_row:1+last_row]
        return { 
            "x": screen.cursor.x,
            "y": screen.cursor.y,
            "rows": rows }
    except Exception as e:
        return { "next_step_instruction": "Try again with proper parameters.", 'error': str(e) }

# test/check area
if __name__ == "__main__":
    rv = get_swap_usage()
    print(rv)
