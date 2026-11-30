"""
Step 3 - The agent loop: perceive -> reason -> act -> observe
=============================================================

The agent gets a goal and repeats the loop until the goal is met.
Watch the THOUGHT / ACTION / RESULT lines: this is the ReAct pattern.

Brain: rule-based (runs offline). Read agent.py side by side with the output.

Run:  python 03_simple_agent_loop.py
"""

from agent import Agent, RuleBasedBrain, show
from intents import Intent
from oran_env import ORANNetwork

net = ORANNetwork()
show(net, "network before the agent")

# A goal written directly as a structured object (step 4 parses it from text)
goal = Intent(text="URLLC latency <= 10 ms", slice="URLLC",
              kpi="latency_ms", operator="<=", target=10)

agent = Agent(net, RuleBasedBrain())
final_answer = agent.run(goal)

show(net, "network after the agent")
print(f"\nAgent's final answer: {final_answer}")

print("\nAgent memory (what it did, step by step):")
for i, m in enumerate(agent.memory.steps, 1):
    status = "done" if m["allowed"] else "BLOCKED"
    print(f"  {i}. {m['tool']}({m['args']}) -> {status}")
