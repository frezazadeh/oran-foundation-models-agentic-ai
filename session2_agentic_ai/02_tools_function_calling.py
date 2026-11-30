"""
Step 2 - Tools and function calling
===================================

An LLM only produces text. "Function calling" means the model produces a
structured request such as

    {"name": "place_app", "input": {"app": "factory_control", "site": "edge"}}

and OUR code runs the real function and sends the result back.
This step shows both halves without any LLM involved.

Run:  python 02_tools_function_calling.py
"""

import json

from oran_env import ORANNetwork
from tools import TOOL_SCHEMAS, run_tool

net = ORANNetwork()

# --- 1. What the model sees: the tool menu ----------------------------------
print("1) The tool menu given to the model:\n")
for tool in TOOL_SCHEMAS:
    params = list(tool["input_schema"]["properties"])
    print(f"  - {tool['name']}({', '.join(params)})")
    print(f"      {tool['description']}\n")

# --- 2. A tool call as the model would write it -----------------------------
tool_call = {"name": "place_app", "input": {"app": "factory_control", "site": "edge"}}
print("2) A tool call produced by the model (JSON):")
print("  ", json.dumps(tool_call))

# --- 3. Our code executes it and returns an observation ---------------------
observation = run_tool(net, tool_call["name"], tool_call["input"])
print("\n3) Observation returned to the model:")
print("  ", observation[:200], "...")

# --- 4. Errors are observations too -----------------------------------------
bad_call = {"name": "set_prb_allocation", "input": {"eMBB": 70, "URLLC": 40, "mMTC": 20}}
print("\n4) A wrong call (shares add up to 130):")
print("  ", run_tool(net, bad_call["name"], bad_call["input"]))
print("""
   The error goes back to the model as text, so it can correct itself on
   the next step. Good agents learn from tool errors inside the loop.
""")
