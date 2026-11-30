"""
Step 5 - Replace the rule-based brain with a Large Language Model
=================================================================

Same environment, same tools, same guardrails as before. Only the BRAIN
changes: instead of hand-written rules, an LLM reads the intent in plain
language, decides which tool to call, reads the result, and repeats.

    you ----intent----> LLM ----tool call----> guardrails --> network
                         ^                                       |
                         +------------- tool result -------------+

The loop below is the standard "tool-calling loop" inside every LLM agent
framework (LangGraph, CrewAI, ...), without the magic.

It works with any service that offers an OpenAI-compatible chat API and a
model that supports tool calling. Two examples:

  A) a free local model with Ollama (no key, no internet):
       export LLM_BASE_URL=http://localhost:11434/v1
       export LLM_API_KEY=not-needed
       export LLM_MODEL=<a tool-calling model you have pulled>
  B) a hosted service:
       export LLM_BASE_URL=<the service's URL>    (leave unset for OpenAI)
       export LLM_API_KEY=<your key>
       export LLM_MODEL=<model name>

Run:  python 05_llm_agent.py
      python 05_llm_agent.py "IoT sensors must keep packet loss under 1 %"
      python 05_llm_agent.py --ask      (you approve risky actions yourself)
"""

import json
import os
import sys

import openai

from guardrails import validate
from oran_env import SLICES, ORANNetwork, print_state
from tools import TOOL_SCHEMAS, run_tool

MAX_STEPS = 10

# The same tool menu as before, in the format the chat API expects
LLM_TOOLS = [{"type": "function",
              "function": {"name": t["name"],
                           "description": t["description"],
                           "parameters": t["input_schema"]}}
             for t in TOOL_SCHEMAS]

# The system prompt = the agent's job description and rules of behaviour
SYSTEM_PROMPT = """You are a network automation agent for an O-RAN 5G deployment
(one gNB with three slices: eMBB video users, URLLC factory robots, mMTC IoT
sensors, plus an edge-cloud continuum where each slice's application runs).

The operator gives you an intent in natural language. Your job:
1. Read the network state before acting.
2. Change one thing at a time. Before each tool call, say in one or two
   sentences what you will do and why, using the KPI numbers you observed.
3. After acting, read the state again to verify the effect.
4. Never make another slice worse. Some actions are blocked by safety
   guardrails; read the reason and find another way.
5. If the intent cannot be fully met, say so clearly and give the operator
   the options and their trade-offs. Do not pretend.
6. Finish with a short report: what you changed, the final KPIs of the
   affected slices, and whether the intent is met."""


def execute_tool(network, name, args_text, interactive):
    """GUARDRAILS + ACTION. Always returns text for the model to read."""
    try:
        args = json.loads(args_text or "{}")      # the model writes its arguments as JSON text
        if name != "get_network_state":
            allowed, reason = validate(network, name, args,
                                       protected_slices=SLICES, interactive=interactive)
            if not allowed:
                print(f"          BLOCKED: {reason}")
                return f"Action blocked by guardrail: {reason}"
        return run_tool(network, name, args)
    except (ValueError, KeyError, TypeError, AttributeError) as e:
        print(f"          BAD CALL: {e}")
        return f"Error: invalid tool call ({e})"


def run_llm_agent(intent_text, network, interactive=False):
    client = openai.OpenAI(base_url=os.environ.get("LLM_BASE_URL"),
                           api_key=os.environ["LLM_API_KEY"])

    # MEMORY: for an LLM agent, memory is simply the growing conversation
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Operator intent: {intent_text}"}]

    for step in range(1, MAX_STEPS + 1):
        # ---- REASON: ask the model what to do next -------------------------
        response = client.chat.completions.create(
            model=os.environ["LLM_MODEL"], messages=messages, tools=LLM_TOOLS)
        reply = response.choices[0].message
        messages.append(reply)

        if reply.content:
            print(f"\n[step {step}] SAYS: {reply.content.strip()}")
        if not reply.tool_calls:
            return "done"                   # no more tool calls -> final answer printed above

        # ---- ACT + OBSERVE: run every tool the model asked for --------------
        for call in reply.tool_calls:
            print(f"          ACTION : {call.function.name}({call.function.arguments})")
            result = execute_tool(network, call.function.name, call.function.arguments, interactive)
            messages.append({"role": "tool",
                             "tool_call_id": call.id,     # links the result to the request
                             "content": result})

    return "Step budget exhausted - escalate to a human operator."


if __name__ == "__main__":
    interactive = "--ask" in sys.argv
    words = [a for a in sys.argv[1:] if a != "--ask"]
    intent = " ".join(words) or (
        "Factory robots need end-to-end latency below 10 ms. "
        "Video users must keep at least 150 Mbps."
    )

    if not os.environ.get("LLM_MODEL") or not os.environ.get("LLM_API_KEY"):
        sys.exit("\nSet LLM_MODEL and LLM_API_KEY first (see the top of this file).\n"
                 "No LLM? Steps 03 and 04 show the same loop with an offline brain.")

    net = ORANNetwork()
    print("Network before:")
    print_state(net.state())
    print(f"\nINTENT: {intent}")

    try:
        outcome = run_llm_agent(intent, net, interactive)
        if outcome != "done":
            print(f"\n{outcome}")
    except openai.AuthenticationError:
        sys.exit("\nThe service rejected LLM_API_KEY.")
    except openai.APIConnectionError:
        sys.exit("\nCould not reach the LLM service - check LLM_BASE_URL and your connection.")
    except openai.APIStatusError as e:
        sys.exit(f"\nThe LLM service returned an error: {e}")

    print("\nNetwork after:")
    print_state(net.state())
