"""
intents.py - From a human sentence to a machine-checkable goal
==============================================================

Intent-Based Networking (IBN): the operator says WHAT they want
("factory robots need latency under 10 ms"), not HOW to configure it.

    natural language  --parse-->  Intent(slice, kpi, operator, target)
                                         |
                                         v
                      the agent works until intent.is_met(network) is True

Here the parser is a few keyword rules so that it works offline.
In 05_llm_agent.py the LLM itself understands the sentence.
"""

import re
from dataclasses import dataclass

SLICE_KEYWORDS = {
    "URLLC": ["factory", "robot", "urllc", "industrial", "automation"],
    "eMBB": ["video", "stream", "embb", "stadium", "broadband"],
    "mMTC": ["sensor", "iot", "mmtc", "meter"],
}
KPI_KEYWORDS = {
    "latency_ms": ["latency", "delay"],
    "throughput_mbps": ["throughput", "mbps", "speed"],
    "packet_loss_pct": ["loss", "reliab"],
}


@dataclass
class Intent:
    text: str          # what the human said
    slice: str         # eMBB | URLLC | mMTC
    kpi: str           # latency_ms | throughput_mbps | packet_loss_pct
    operator: str      # "<=" or ">="
    target: float

    def is_met(self, network):
        value = network.slice_kpis(self.slice)[self.kpi]
        return value <= self.target if self.operator == "<=" else value >= self.target

    def __str__(self):
        return f"{self.slice}.{self.kpi} {self.operator} {self.target}"


def parse_intent(text):
    """Very small rule-based intent parser."""
    t = text.lower()
    slice_name = next((s for s, words in SLICE_KEYWORDS.items() if any(w in t for w in words)), None)
    kpi = next((k for k, words in KPI_KEYWORDS.items() if any(w in t for w in words)), None)
    number = re.search(r"(\d+(?:\.\d+)?)", t)
    if not (slice_name and kpi and number):
        raise ValueError(f"Sorry, I could not understand the intent: '{text}'")

    # throughput is "at least", latency and loss are "at most"
    operator = ">=" if kpi == "throughput_mbps" else "<="
    return Intent(text, slice_name, kpi, operator, float(number.group(1)))
