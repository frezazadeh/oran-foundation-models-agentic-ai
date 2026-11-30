"""
guardrails.py - Safety layer between the agent's decision and the network
=========================================================================

An agent that can change a live network must be constrained. Every action
the brain proposes goes through these checks BEFORE it is executed:

  1. Policy rules      - hard limits written by the operator
  2. Digital-twin test - apply the action to a COPY of the network and make
                         sure it does not break another slice ("do no harm")
  3. Human-in-the-loop - some actions need an operator's OK
"""

import json

from tools import run_tool

MIN_SHARE_PCT = 10          # every slice keeps at least 10 % of the PRBs
MAX_STEP_CHANGE_PCT = 25    # no slice changes more than 25 points at once
NEEDS_APPROVAL = {"place_app"}   # moving workloads needs an operator's OK


def check_policy(network, tool, args):
    if tool == "set_prb_allocation":
        for s, value in args.items():
            if value < MIN_SHARE_PCT:
                return False, f"{s} would get {value}% < minimum {MIN_SHARE_PCT}%"
            change = abs(value - network.prb_share[s])
            if change > MAX_STEP_CHANGE_PCT:
                return False, f"{s} would change by {change} points (> {MAX_STEP_CHANGE_PCT})"
    return True, "ok"


def check_digital_twin(network, tool, args, protected_slices):
    """Try the action on a copy. Reject it if a protected slice starts losing packets."""
    if tool == "get_network_state":
        return True, "ok"
    twin = network.copy()
    result = json.loads(run_tool(twin, tool, args))
    if not result.get("ok", True):
        return False, result["error"]
    for s in protected_slices:
        before = network.slice_kpis(s)["packet_loss_pct"]
        after = twin.slice_kpis(s)["packet_loss_pct"]
        if after > before:
            return False, f"digital twin predicts {s} packet loss {before}% -> {after}%"
    return True, "ok"


def ask_human(tool, args, interactive):
    if tool not in NEEDS_APPROVAL:
        return True
    if not interactive:
        print(f"      [operator] auto-approved {tool}({args}) for the demo")
        return True
    answer = input(f"      [operator] approve {tool}({args})? [y/n] ")
    return answer.strip().lower().startswith("y")


def validate(network, tool, args, protected_slices=(), interactive=False):
    """Run all checks. Returns (allowed: bool, reason: str)."""
    ok, reason = check_policy(network, tool, args)
    if not ok:
        return False, "policy: " + reason
    ok, reason = check_digital_twin(network, tool, args, protected_slices)
    if not ok:
        return False, reason
    if not ask_human(tool, args, interactive):
        return False, "operator rejected the action"
    return True, "ok"
