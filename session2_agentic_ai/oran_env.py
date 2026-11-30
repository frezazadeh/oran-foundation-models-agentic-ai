"""
oran_env.py - A tiny O-RAN network the agent can observe and control
====================================================================

This is the agent's ENVIRONMENT. In a real deployment the same role is played
by the Near-RT RIC (E2 interface: KPIs in, control actions out) and by the
edge-cloud orchestrator (where applications run).

What we simulate:

  * One gNB with 100 Physical Resource Blocks (PRBs) shared by 3 slices
        eMBB  - video users            (needs throughput)
        URLLC - factory robots         (needs low latency)
        mMTC  - IoT sensors            (needs reliability, small traffic)

  * The edge-cloud continuum: each slice's application runs either at the
    EDGE (close to the antenna, 1 ms away, little CPU) or in the CLOUD
    (big, but 15 ms away).

KPI formulas (simple on purpose, so students can reason about them):

    utilisation   = load_prbs / allocated_prbs
    throughput    = min(load, allocated) * Mbps_per_PRB
    radio latency = base_latency / (1 - utilisation)        (queueing effect)
    e2e latency   = radio latency + transport latency (edge 1 ms / cloud 15 ms)
    packet loss   = traffic that does not fit in the allocated PRBs
"""

import copy

SLICES = ["eMBB", "URLLC", "mMTC"]
TOTAL_PRBS = 100

MBPS_PER_PRB = {"eMBB": 4.0, "URLLC": 1.0, "mMTC": 0.2}
BASE_RADIO_LATENCY_MS = {"eMBB": 4.0, "URLLC": 1.0, "mMTC": 10.0}
TRANSPORT_LATENCY_MS = {"edge": 1.0, "cloud": 15.0}

# The application that serves each slice, and how much CPU it needs
APPS = {
    "video_cache":     {"slice": "eMBB",  "cpu": 6},
    "factory_control": {"slice": "URLLC", "cpu": 4},
    "iot_platform":    {"slice": "mMTC",  "cpu": 2},
}
EDGE_CPU_CAPACITY = 8   # cannot host every app at the edge -> trade-offs!


class ORANNetwork:
    def __init__(self):
        self.hour = 8
        self.prb_share = {"eMBB": 55, "URLLC": 20, "mMTC": 25}   # percent of PRBs
        self.load_prbs = {"eMBB": 40, "URLLC": 26, "mMTC": 8}    # what users want
        self.app_site = {"video_cache": "cloud", "factory_control": "cloud", "iot_platform": "cloud"}

    # ------------------------------------------------------------------ observe
    def slice_kpis(self, s):
        allocated = TOTAL_PRBS * self.prb_share[s] / 100
        load = self.load_prbs[s]
        util = load / allocated
        app = next(a for a, info in APPS.items() if info["slice"] == s)
        radio_latency = BASE_RADIO_LATENCY_MS[s] / (1 - min(util, 0.95))
        return {
            "prb_share_pct": self.prb_share[s],
            "load_prbs": load,
            "utilisation_pct": round(100 * util),
            "throughput_mbps": round(min(load, allocated) * MBPS_PER_PRB[s], 1),
            "latency_ms": round(radio_latency + TRANSPORT_LATENCY_MS[self.app_site[app]], 1),
            "packet_loss_pct": round(100 * max(0.0, load - allocated) / load, 1),
        }

    def edge_cpu_used(self):
        return sum(APPS[a]["cpu"] for a, site in self.app_site.items() if site == "edge")

    def state(self):
        """Everything the agent is allowed to see."""
        return {
            "hour": self.hour,
            "slices": {s: self.slice_kpis(s) for s in SLICES},
            "apps": {a: {"serves": APPS[a]["slice"], "site": self.app_site[a], "cpu": APPS[a]["cpu"]}
                     for a in APPS},
            "edge_cpu": {"used": self.edge_cpu_used(), "capacity": EDGE_CPU_CAPACITY},
        }

    # ------------------------------------------------------------------- act
    def set_prb_allocation(self, eMBB, URLLC, mMTC):
        if eMBB + URLLC + mMTC != 100:
            raise ValueError(f"shares must add up to 100, got {eMBB + URLLC + mMTC}")
        self.prb_share = {"eMBB": eMBB, "URLLC": URLLC, "mMTC": mMTC}

    def place_app(self, app, site):
        if app not in APPS or site not in ("edge", "cloud"):
            raise ValueError(f"unknown app '{app}' or site '{site}'")
        if site == "edge" and self.app_site[app] == "cloud":
            if self.edge_cpu_used() + APPS[app]["cpu"] > EDGE_CPU_CAPACITY:
                raise ValueError(f"edge has only {EDGE_CPU_CAPACITY - self.edge_cpu_used()} free CPU, "
                                 f"'{app}' needs {APPS[app]['cpu']}")
        self.app_site[app] = site

    # ----------------------------------------------------------- world events
    def traffic_event(self, slice_name, new_load):
        """Something happens in the real world (new production line, concert ...)."""
        self.load_prbs[slice_name] = new_load

    def copy(self):
        """A 'digital twin' copy used to test an action before applying it."""
        return copy.deepcopy(self)


def print_state(state):
    """Pretty-print the network state as a small table."""
    print(f"  hour {state['hour']:02d}:00")
    print(f"  {'slice':<6} {'PRB%':>5} {'load':>5} {'util%':>6} {'Mbps':>7} {'lat ms':>7} {'loss%':>6}")
    for s, k in state["slices"].items():
        print(f"  {s:<6} {k['prb_share_pct']:>5} {k['load_prbs']:>5} {k['utilisation_pct']:>6} "
              f"{k['throughput_mbps']:>7} {k['latency_ms']:>7} {k['packet_loss_pct']:>6}")
    apps = ", ".join(f"{a}@{v['site']}" for a, v in state["apps"].items())
    print(f"  apps: {apps}   (edge CPU {state['edge_cpu']['used']}/{state['edge_cpu']['capacity']})")
