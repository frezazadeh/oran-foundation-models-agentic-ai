"""
tools.py - The agent's TOOLS ("hands and eyes")
===============================================

An LLM cannot touch the network by itself. It can only *ask* for a tool to
be called. Each tool therefore has two parts:

  1. A SCHEMA (name, description, JSON parameters) - this is what the model
     reads to decide which tool to call and with what arguments.
  2. A PYTHON FUNCTION - this is what really runs when the tool is called.

The parameters are described with JSON Schema, the common standard:
OpenAI, Gemini, MCP servers, LangChain ... all use almost the same format.
"""

import json

TOOL_SCHEMAS = [
    {
        "name": "get_network_state",
        "description": "Read the current KPIs of every slice (PRB share, load, utilisation, "
                       "throughput, latency, packet loss), where each application runs "
                       "(edge or cloud) and the free CPU at the edge.",
        "input_schema": {"type": "object", "properties": {}, "required": [],
                         "additionalProperties": False},
    },
    {
        "name": "set_prb_allocation",
        "description": "Split the 100 PRBs of the gNB between the three slices (percentages). "
                       "The three values must add up to 100. Every slice must keep >= 10.",
        "input_schema": {
            "type": "object",
            "properties": {
                "eMBB": {"type": "integer", "description": "% of PRBs for video users"},
                "URLLC": {"type": "integer", "description": "% of PRBs for factory robots"},
                "mMTC": {"type": "integer", "description": "% of PRBs for IoT sensors"},
            },
            "required": ["eMBB", "URLLC", "mMTC"],
            "additionalProperties": False,
        },
    },
    {
        "name": "place_app",
        "description": "Run an application at the 'edge' (1 ms transport latency, only 8 CPU) "
                       "or in the 'cloud' (15 ms transport latency, unlimited CPU). "
                       "Apps: video_cache (eMBB, 6 CPU), factory_control (URLLC, 4 CPU), "
                       "iot_platform (mMTC, 2 CPU).",
        "input_schema": {
            "type": "object",
            "properties": {
                "app": {"type": "string", "enum": ["video_cache", "factory_control", "iot_platform"]},
                "site": {"type": "string", "enum": ["edge", "cloud"]},
            },
            "required": ["app", "site"],
            "additionalProperties": False,
        },
    },
]


def run_tool(network, name, args):
    """Execute a tool on the network. Always returns a JSON string
    (that is what goes back to the model as the 'observation')."""
    try:
        if name == "get_network_state":
            return json.dumps(network.state())
        if name == "set_prb_allocation":
            network.set_prb_allocation(args["eMBB"], args["URLLC"], args["mMTC"])
            return json.dumps({"ok": True, "new_state": network.state()["slices"]})
        if name == "place_app":
            network.place_app(args["app"], args["site"])
            return json.dumps({"ok": True, "apps": network.state()["apps"]})
        return json.dumps({"ok": False, "error": f"unknown tool '{name}'"})
    except (ValueError, KeyError) as e:
        return json.dumps({"ok": False, "error": str(e)})
