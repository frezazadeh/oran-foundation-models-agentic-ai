# Foundation Models & Agentic AI for O-RAN — hands-on tutorial

Teaching material for **Session 3.1 "Foundation Models and Agentic AI"** of the
*1st GENOME MSCA Doctoral School: O-RAN Edge Cloud Continuum Architectures,
Intent-Based Networking, Vertical Industries and KPIs* (Barcelona, Dec 2026).

Two 90-minute parts, each a folder of small, numbered Python scripts.
Every script is short, heavily commented and runs on a laptop CPU.

| Part | Folder | You build |
|------|--------|-----------|
| 1 | [session1_foundation_model/](session1_foundation_model/) | A tiny Transformer **foundation model** pre-trained on O-RAN cell KPIs, reused for forecasting, anomaly detection and slice classification |
| 2 | [session2_agentic_ai/](session2_agentic_ai/) | An **AI agent** that fulfils network intents ("robots need < 10 ms") by observing KPIs, moving apps across the edge-cloud continuum and re-allocating PRBs, behind safety guardrails |
| — | `slides/` | Slides for both parts (PDF / PPTX export of the deck) |

## Setup (5 minutes)

```bash
git clone https://github.com/frezazadeh/oran-foundation-models-agentic-ai.git
cd oran-foundation-models-agentic-ai
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Tested on Python 3.9 and 3.14 (macOS); any version from 3.9 up should work.
No GPU needed. Also works in Google Colab: upload the folder and run the
scripts with `!python 01_explore_oran_kpis.py`.

> Intel Mac users: if you see *"A module compiled with NumPy 1.x cannot run in NumPy 2"*,
> run `pip install "numpy<2"`.

## Part 1: Foundation model (90 min)

```bash
cd session1_foundation_model
python 01_explore_oran_kpis.py          # the data: KPIs of eMBB / URLLC / mMTC cells
python 02_attention_explained.py        # self-attention computed by hand
python 03_pretrain_foundation_model.py  # self-supervised pre-training (~2 min)
python 04_task_traffic_forecasting.py   # task A: zero-shot & fine-tuned forecasting
python 05_task_anomaly_detection.py     # task B: anomaly detection without labels
python 06_task_slice_classification.py  # task C: few-shot classification
```

| Time | Content |
|------|---------|
| 0–15 | Slides: what is a foundation model, why for O-RAN |
| 15–25 | Step 1: data. Start step 3 in the background now, it takes ~2 minutes |
| 25–40 | Step 2: attention by hand |
| 40–55 | Step 3: model architecture + pre-training loop |
| 55–80 | Steps 4–6: one backbone, three tasks |
| 80–90 | Exercises, Q&A |

## Part 2: Agentic AI (90 min)

```bash
cd session2_agentic_ai
python 01_oran_environment.py           # operate the network by hand
python 02_tools_function_calling.py     # what "tools" and "function calling" are
python 03_simple_agent_loop.py          # perceive -> reason -> act -> observe
python 04_intent_based_networking.py    # natural-language intents, closed loop
python 05_llm_agent.py                  # same agent, LLM brain (needs an LLM)
```

| Time | Content |
|------|---------|
| 0–15 | Slides: what makes an AI system an *agent*; its components |
| 15–30 | Steps 1–2: environment and tools |
| 30–50 | Step 3: the agent loop, read `agent.py` together |
| 50–65 | Step 4: intent-based networking, assurance, feasibility |
| 65–80 | Step 5: live demo with an LLM brain |
| 80–90 | Discussion: safety, accountability, multi-agent systems |

Steps 01–04 run fully **offline** (rule-based brain). Step 05 needs an LLM
with tool calling behind any OpenAI-compatible API: a free local model (for example with
[Ollama](https://ollama.com)) or a hosted service. The top of the script shows the three
environment variables to set; the instructor can also run it as a live demo.

## About the data

All data is **synthetic**: the simulators are in
[session1_foundation_model/oran_data.py](session1_foundation_model/oran_data.py) and
[session2_agentic_ai/oran_env.py](session2_agentic_ai/oran_env.py).
The formulas are deliberately simple so students can check every number. Swap in real E2/O1 KPI
exports (e.g. from an O-RAN testbed or a public dataset) by replacing
`generate_network()`.

## License

[MIT](LICENSE)
