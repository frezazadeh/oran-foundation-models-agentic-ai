"""
agent.py - The components of an AI agent, in ~150 lines
=======================================================

    +-----------------------------------------------------------+
    |                          AGENT                            |
    |                                                           |
    |   goal (intent) ---> BRAIN (reason / plan) <--- MEMORY    |
    |                         |                         ^       |
    |                         v  proposed action        |       |
    |                     GUARDRAILS                    |       |
    |                         |  allowed action         |       |
    |                         v                         |       |
    |                       TOOLS ------ observation ---+       |
    +-------------------------|---------------------------------+
                              v
                    ENVIRONMENT (O-RAN network)

The loop "perceive -> reason -> act -> observe" repeats until the goal is
met or the step budget runs out. This pattern is often called ReAct
(Reason + Act).

The BRAIN here is a hand-written rule set so that everything runs offline
and every decision is explainable. In 05_llm_agent.py the brain is
replaced by a large language model - the rest of the loop stays the same.
"""

import json
import math
from dataclasses import dataclass, field

from guardrails import MAX_STEP_CHANGE_PCT, MIN_SHARE_PCT, validate
from oran_env import APPS, MBPS_PER_PRB, SLICES, print_state
from tools import run_tool

TARGET_UTILISATION = 0.8   # keep 20 % headroom so queues (latency) stay short


# =========================================================================
# MEMORY - what the agent has done and what happened
# =========================================================================
class Memory:
    def __init__(self):
        self.steps = []            # everything, kept across goals (long-term log)
        self.episode_start = 0     # where the current goal started

    def new_episode(self):
        self.episode_start = len(self.steps)

    def add(self, thought, tool, args, allowed, observation):
        self.steps.append({"thought": thought, "tool": tool, "args": args,
                           "allowed": allowed, "observation": observation})

    def blocked_count(self):
        return sum(not s["allowed"] for s in self.steps[self.episode_start:])

    def tried(self, tool, args):
        return any(s["tool"] == tool and s["args"] == args for s in self.steps)


# =========================================================================
# BRAIN - decides the next action (rule-based stand-in for an LLM)
# =========================================================================
@dataclass
class Decision:
    thought: str                 # the reasoning, in plain words
    tool: str = None             # which tool to call (None = finished)
    args: dict = field(default_factory=dict)
    done: bool = False


class RuleBasedBrain:
    """Expert rules a radio engineer might write. Same interface as an LLM brain."""

    def decide(self, intent, state, memory):
        s = intent.slice
        kpis = state["slices"][s]
        value = kpis[intent.kpi]

        # 1. Is the goal reached?
        met = value <= intent.target if intent.operator == "<=" else value >= intent.target
        if met:
            return Decision(f"{s} {intent.kpi} = {value}, target {intent.operator} {intent.target}. "
                            f"Intent is satisfied.", done=True)

        if memory.blocked_count() >= 2:
            return Decision("My last actions were blocked by the guardrails. I stop and "
                            "escalate to a human operator.", done=True)

        # 2. Latency problem and the app is far away in the cloud? -> move it to the edge
        app = next(a for a, info in APPS.items() if info["slice"] == s)
        if intent.kpi == "latency_ms" and state["apps"][app]["site"] == "cloud":
            free_cpu = state["edge_cpu"]["capacity"] - state["edge_cpu"]["used"]
            args = {"app": app, "site": "edge"}
            if free_cpu >= APPS[app]["cpu"] and not memory.tried("place_app", args):
                return Decision(f"{s} latency is {value} ms (target {intent.target}). Its app "
                                f"'{app}' runs in the cloud (+15 ms transport). Moving it to the "
                                f"edge should save ~14 ms.", "place_app", args)

        # 3. Otherwise give the slice more radio resources (PRBs)
        need = self.prbs_needed(intent, kpis)
        if need is None:
            return Decision(f"{s} only has {kpis['load_prbs']} PRBs of traffic, so "
                            f"{intent.target} Mbps is physically impossible. Reporting back "
                            f"instead of changing the network.", done=True)

        new_share = self.take_from_donors(s, need, state)
        if new_share is None:
            return Decision(f"{s} needs {need}% of PRBs but no other slice has spare capacity. "
                            f"Conflict between slices -> escalate to operator.", done=True)

        return Decision(f"{s} has {kpis['prb_share_pct']}% of PRBs at {kpis['utilisation_pct']}% "
                        f"utilisation; it needs about {need}%. Taking PRBs from slices with "
                        f"spare capacity.", "set_prb_allocation", new_share)

    @staticmethod
    def prbs_needed(intent, kpis):
        """How many % of PRBs the slice needs to reach the target."""
        if intent.kpi == "throughput_mbps":
            if intent.target > kpis["load_prbs"] * MBPS_PER_PRB[intent.slice]:
                return None                      # not enough traffic to reach the target
            return math.ceil(intent.target / MBPS_PER_PRB[intent.slice])
        return math.ceil(kpis["load_prbs"] / TARGET_UTILISATION)

    @staticmethod
    def take_from_donors(target_slice, need, state):
        share = {s: state["slices"][s]["prb_share_pct"] for s in SLICES}

        def spare(slice_name):
            """PRBs a slice can give away and still stay at <= 80 % utilisation."""
            keep = max(MIN_SHARE_PCT, math.ceil(state["slices"][slice_name]["load_prbs"] / TARGET_UTILISATION))
            return max(0, share[slice_name] - keep)

        missing = min(need - share[target_slice], MAX_STEP_CHANGE_PCT)
        donors = [s for s in SLICES if s != target_slice]
        for donor in sorted(donors, key=spare, reverse=True):   # most spare first
            give = min(spare(donor), missing)
            share[donor] -= give
            share[target_slice] += give
            missing -= give
        if share[target_slice] == state["slices"][target_slice]["prb_share_pct"]:
            return None
        return share


# =========================================================================
# AGENT - the loop that ties everything together
# =========================================================================
class Agent:
    def __init__(self, network, brain, interactive=False):
        self.network = network
        self.brain = brain
        self.memory = Memory()
        self.interactive = interactive

    def run(self, intent, max_steps=6):
        print(f"\n=== GOAL: {intent} ===")
        others = [s for s in SLICES if s != intent.slice]   # slices we must not hurt
        self.memory.new_episode()

        for step in range(1, max_steps + 1):
            # 1. PERCEIVE - read the network through a tool
            state = json.loads(run_tool(self.network, "get_network_state", {}))

            # 2. REASON - the brain picks the next action
            decision = self.brain.decide(intent, state, self.memory)
            print(f"\n[step {step}] THOUGHT: {decision.thought}")
            if decision.done:
                return decision.thought

            # 3. GUARDRAILS - is this action safe?
            print(f"          ACTION : {decision.tool}({decision.args})")
            allowed, reason = validate(self.network, decision.tool, decision.args,
                                       protected_slices=others, interactive=self.interactive)

            # 4. ACT + OBSERVE
            if allowed:
                observation = run_tool(self.network, decision.tool, decision.args)
                k = self.network.slice_kpis(intent.slice)
                print(f"          RESULT : {intent.slice} now {intent.kpi} = {k[intent.kpi]}")
            else:
                observation = json.dumps({"ok": False, "blocked": reason})
                print(f"          BLOCKED: {reason}")

            # 5. REMEMBER
            self.memory.add(decision.thought, decision.tool, decision.args, allowed, observation)

        return "Step budget exhausted - escalate to operator."


def show(network, title):
    print(f"\n--- {title} ---")
    print_state(network.state())
