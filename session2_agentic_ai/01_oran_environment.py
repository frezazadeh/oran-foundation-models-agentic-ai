"""
Step 1 - Meet the environment the agent will control
====================================================

Before building an agent, operate the network BY HAND, like a human
operator would. This shows the decisions we later want to automate.

Run:  python 01_oran_environment.py
"""

from oran_env import ORANNetwork, print_state

net = ORANNetwork()

print("1) Initial network state")
print_state(net.state())
print("""
   -> URLLC (factory robots) is overloaded: utilisation > 100 %, packets lost,
      latency ~35 ms. Robots typically need < 10 ms!
""")

print("2) Manual fix #1: move the factory_control app from the cloud to the edge")
net.place_app("factory_control", "edge")
print_state(net.state())
print("   -> transport latency drops by 14 ms, but the radio is still congested\n")

print("3) Manual fix #2: give URLLC more PRBs, take them from mMTC (little traffic)")
net.set_prb_allocation(eMBB=55, URLLC=38, mMTC=7)
print_state(net.state())
print("   -> URLLC is happy ... but mMTC now has only 7 % (is that safe?)\n")

print("4) What happens if we try to put every app at the edge?")
try:
    net.place_app("video_cache", "edge")
except ValueError as e:
    print(f"   ERROR: {e}")

print("""
Questions for the class:
  * Which KPIs did you look at before each decision?
  * What could go wrong if a program made these changes without checks?
  * How would you tell a computer WHAT you want, instead of HOW to do it?
These three questions = perception, guardrails and intents -> the next steps.
""")
