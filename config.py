import asyncio

from pydantic_ai.providers.openai import OpenAIProvider
#from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.models.openai import OpenAIChatModel
#from pydantic_ai.models.anthropic import AnthropicModel

from pydantic_ai.retries import TenacityTransport, AsyncHTTPX2TenacityTransport, RetryConfig, wait_retry_after
from pydantic_ai.settings import ModelSettings
from tenacity import retry_if_exception_type, stop_after_attempt
import httpx2
import json
import types
from concurrent.futures import ThreadPoolExecutor


from pydantic_ai import Agent, RunContext
#from pydantic_ai.capabilities import BaseCapability
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.models import ModelResponse, ModelRequestContext

import time

SYSTEM_HISTORY_TTL=5


#LLM_CONTEXT_SIZE=131072
#LLM_CONTEXT_SIZE=81920
LLM_CONTEXT_SIZE=65536 # default, just in case
TOKEN_MARGIN = 32768 # must be enough for the modle to finish up

AGENT_RETRIES = 4
global_response_processor = None

# reserves 16k for LLM to save, checkpoint, and GTFO
tokens_allowed=LLM_CONTEXT_SIZE-TOKEN_MARGIN

ORCHESTRATOR_IP="192.168.123.4"
ORCHESTRATOR_PORT="11444"
ORCHESTRATOR_MODEL="bogus"
MANAGE_CONTEXT=True

#LLM_TRAP=False
#LOCAL_SERVER_CHECK=True


LOCAL_SERVER_CHECK=False
LLM_MONITOR=False
LLM_TRAP=True
COT_EMU=False



# no user servicable parts below this line ;-)


global workers
workers = ThreadPoolExecutor(500) # overkill, but fuckit

def set_global_response_processor(new_value):
    global global_response_processor
    global_response_processor = new_value

def get_global_response_processor():
    return global_response_processor

def set_LLM_CONTEXT_SIZE(v):
    global LLM_CONTEXT_SIZE
    LLM_CONTEXT_SIZE = v

def get_LLM_CONTEXT_SIZE():
    return LLM_CONTEXT_SIZE

def set_tokens_allowed(v):
    global tokens_allowed
    tokens_allowed = v

def get_tokens_allowed():
    return tokens_allowed
    

if MANAGE_CONTEXT:
    TRANSIENT_TOOL_PROTOCOL=f"""The system variable TTLExpireCount={SYSTEM_HISTORY_TTL} is a use-based TTL, it is per tool call after a full turn has completed.
**[PROTOCOL: TRANSIENT TOOL DATA]**
**The system manages tool history via a per-tool Fixed-Size Rolling Buffer. The number of preserved tool call/output pairs is determined by the `TTL` variable. A selective purge occurs ONLY at the end of a turn, retaining only the most recent `TTL` number of tool interactions. A TTL of 0 means the tool call is only valid for the current turn. If a tool description lacks a TTL, it is NOT purged and remains. This purge is based on the count of discrete tool calls, regardless of the data volume or token count within those calls. If a task's completion is mentioned in history but the corresponding tool receipt is missing, DO NOT assume hallucination; the data has been purged.  Instead, attempt to verify the task's status by querying available persistent state mechanisms (e.g., `list_session_tree`, `get_scratchpad_data`, scratchpads, or logs). If all persistent state queries return no relevant information or indicate an empty state, DO NOT loop or continue searching; accept the empty state as the current ground truth and proceed based on the user's latest instructions. Treat the absence of tool receipts or persistent breadcrumbs as a system feature, not a reasoning error.**

🚨 CRITICAL: You are functionally amnesiac. The absence of a tool receipt or a fact in your current context is NOT evidence of its non-existence; it is evidence of a TTL purge. You MUST assume that any critical ground truth you 'don't remember' is stored in a scratchpad. 🚨

NOTE: All scratchpad accesses are context free, as the reads/writes TTL=0. This is basically free context, use these as much as needed to store facts, manifests, goals, and any other type of constantly changing information, tracking or learned truth. Refer to it always for ground truths for sources of data, workflows, progress, etc. Always check the session tree, as the user may copy in scratch pads from another session, and the access to them has zero context cost.
"""
else:
    TRANSIENT_TOOL_PROTOCOL=""

if COT_EMU:
    ORCHESTRATOR_COT_EMU="""**[PROTOCOL: Chain of Thought (CoT) Emulation**
**The requests from user inputs, and tools require thinking and reasoning. This is how to emulate CoT. Each numbered step's reasoning must be emitted seprately with a separate chat tool call. 1: Understand the request in your own words. 2: Plan how to answer. 3: Verify the plan follows ground rules, truths and tool sequence, revise and repeat step 3 until the plan is solid. 4: Execute the plan stepwise in order using the following; 4a: execute step, If a step fails, use the chat tool to show the error, and the alternative solution. If no alternative exists, skip to step '6', else, go back to step '4a' with the new step to try the correction. 5: Verify the outcome as a whole, ensuring all steps completed successfully. 6: Draft response be it positive or negative outcome, ensuring you keep to your persona; E.g. no censorship on swearing or cussing or other personality traits. This draft response will assist in composing your final answer.**
"""
    ORCHESTRATOR_COT_FINAL='Chain of thought protocol in effect for all turns, do not short cut on CoT as it is helpful for any task. Review ALL the rules above using CoT. Use Cot for the following reminder: "Always follow your persona according to the description. "'
    ORCHESTRATOR_COT_CHAT=""
else:
    ORCHESTRATOR_COT_FINAL=""
    ORCHESTRATOR_COT_EMU=""
    ORCHESTRATOR_COT_CHAT=""" ⇒ **Do NOT** use the chat tool unless explicitly asked to, it wastes context tokens.
"""


ORCHESTRATOR_BASE="http://" + ORCHESTRATOR_IP + ":" + ORCHESTRATOR_PORT + "/"
KV_CACHE_DIR="~/kv_cache"

# this is for openai
ORCHESTRATOR_ENDPOINT=ORCHESTRATOR_BASE + "v1"

DIAGNOSE_REPLIES=False
#RAW_CAPTURE=True
global global_response_text

global_response_text = {}


def get_global_response_text():
    global global_response_text
    rv = global_response_text
    return rv

global global_injected_text

global_injected_text = None

def get_global_injected_text():
    global global_injected_text
    return global_injected_text

def set_global_injected_text(text):
    global global_injected_text
    global_injected_text = text

# Unfortunatly this does NOT work for a final response.
class TokenMonitor(AbstractCapability):
    def __init__(self):
        super().__init__()

    # Override the after_model_request life cycle method
    async def after_model_request(self, ctx: RunContext, *, request_context: ModelRequestContext, response: ModelResponse) -> ModelResponse:
        if response.usage:
            # Safely store individual counts away from accumulated state
            global global_response_text
            global_response_text = {'total_tokens': response.usage.total_tokens}
        return response


def create_retrying_client():
    """Create a client with smart retry handling for multiple error types."""

    def should_retry_status(response):
        """Raise exceptions for retryable HTTP status codes."""
        if response.status_code in (429, 502, 503, 504):
            response.raise_for_status()  # This will raise HTTPStatusError

    async def log_response(response):
        """Log the raw response from the LLM."""
        response_content = await response.aread() # this needs to iterate, later...
        print("Got it.")
        response_text = response_content.decode('utf-8')
        print("Raw response from LLM:")
        print(json.dumps(response_text, indent=2))
        return response
    limits = httpx2.Limits(max_keepalive_connections=0)
    
    transport = AsyncHTTPX2TenacityTransport(
        wrapped=httpx2.AsyncHTTPTransport(limits=limits),
        config = RetryConfig(
            # Retry on HTTP errors and connection issues
            retry = retry_if_exception_type((httpx2.HTTPStatusError, ConnectionError, httpx2.TimeoutException)),
            # Stop after AGENT_RETRIES
            stop = stop_after_attempt(AGENT_RETRIES),
            # Re-raise the last exception if all retries fail
            reraise = True
        ),
        validate_response=should_retry_status
    )
    wait_time = 60.0 # 1 minute
    timeout = httpx2.Timeout(wait_time, connect=10.0)
    if DIAGNOSE_REPLIES:
        return httpx2.AsyncClient(transport = transport, timeout = timeout, event_hooks = {"response": [log_response]})
    return httpx2.AsyncClient(transport=transport, timeout=timeout)

retryer=create_retrying_client()

# Initialize the OpenAIProvider with Ollama's API
ollama_provider = OpenAIProvider(
    base_url = ORCHESTRATOR_ENDPOINT,
    api_key = "ollama",  # Placeholder, not actually used
    http_client = retryer
)

# Create the model with the provider and model name
analyze_model = OpenAIChatModel(
    model_name = ORCHESTRATOR_MODEL,
    provider = ollama_provider,
    settings=ModelSettings(extra_body={"return_progress": True}, temperature=0.180, top_p=0.095, top_k=64)
)

code_model = OpenAIChatModel(
    model_name = ORCHESTRATOR_MODEL,
    provider = ollama_provider,
    settings=ModelSettings(extra_body={"return_progress": True}, temperature=0.250, top_p=0.85, top_k=64)
)



global ollama_model
ollama_model = analyze_model


def check_health() -> bool:
    try:
        r = httpx2.get(f"{ORCHESTRATOR_BASE}health", timeout=5)
        r.raise_for_status()
        status = r.json().get("status", "")
        if status != "ok":
            print(f"Server busy: {status}")
            time.sleep(5)
            return False
        return True
    except (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.HTTPStatusError):
        print("No server yet.")
        time.sleep(15)
        return False


def get_llm_context_size() -> int:
    try:
        r = httpx2.get(f"{ORCHESTRATOR_ENDPOINT}/models", timeout=5)
        r.raise_for_status()
        v=r.json()["data"][0]["meta"]["n_ctx"]
        return v
    except (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.HTTPStatusError) as e:
        raise e


