"""
Step 4 - Intent-Based Networking: closed-loop intent assurance
==============================================================

The operator types WHAT they want in plain language. The agent:
  1. translates it into a measurable goal          (intent translation)
  2. changes the network until it is met           (intent fulfilment)
  3. keeps watching and re-acts when things change (intent assurance)
  4. says honestly when an intent is impossible    (intent feasibility)

Run:  python 04_intent_based_networking.py
"""

from agent import Agent, RuleBasedBrain, show
from intents import parse_intent
from oran_env import ORANNetwork

net = ORANNetwork()
agent = Agent(net, RuleBasedBrain())

# --- 1. Intent translation ---------------------------------------------------
print("1) Intent translation (natural language -> measurable goal)")
examples = [
    "Factory robots need end-to-end latency below 10 ms",
    "Video users in the stadium need at least 150 Mbps throughput",
    "IoT sensors must keep packet loss under 1 %",
]
for text in examples:
    print(f"   '{text}'\n      -> {parse_intent(text)}")

intent = parse_intent(examples[0])

# --- 2 + 3. Fulfilment and assurance over a working day ----------------------
print("\n2) Closed loop: the agent monitors the intent every hour")
for hour in range(8, 14):
    net.hour = hour
    if hour == 11:
        print("\n   !!! 11:00 a second production line starts: URLLC load 26 -> 30 PRBs")
        net.traffic_event("URLLC", 30)
    if hour == 13:
        print("\n   !!! 13:00 a third production line starts: URLLC load 30 -> 36 PRBs")
        net.traffic_event("URLLC", 36)

    if intent.is_met(net):
        k = net.slice_kpis(intent.slice)
        print(f"   {hour:02d}:00  intent OK   ({intent.kpi} = {k[intent.kpi]})")
    else:
        print(f"   {hour:02d}:00  intent VIOLATED -> agent starts")
        agent.run(intent)

show(net, "network at the end of the day")

# --- 4. An impossible intent --------------------------------------------------
print("\n4) Feasibility: an intent the network cannot meet")
agent.run(parse_intent("Video users need at least 300 Mbps throughput"))

print("""
Discussion:
  * The agent never 'invented' a result - every number came from a tool.
  * When the goal was impossible it said so instead of breaking other slices.
  * Who should be accountable for the agent's actions? (-> guardrails.py)
""")
