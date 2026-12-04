<div align="center">

# O R B I T L I N K

### Picking the best network for a ship at sea, every fifteen seconds

*A recommender system for multi-orbit maritime connectivity*

<br>

**Vaskar Chakma**
<br>
Department of Computer Science and Engineering, Chung-Ang University
<br>
Final report for **Business Intelligence** &nbsp;·&nbsp; Prof. Jason J. Jung &nbsp;·&nbsp; Fall 2026

<br>

![Python](https://img.shields.io/badge/Python-3.10%2B-11284B?style=flat-square)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU-2A78D6?style=flat-square)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-2A78D6?style=flat-square)
![Status](https://img.shields.io/badge/status-research%20prototype-EB6834?style=flat-square)

<br>

[The idea](#the-idea) &nbsp;·&nbsp;
[How it works](#how-it-works) &nbsp;·&nbsp;
[Results](#what-i-found) &nbsp;·&nbsp;
[Run it](#run-it-yourself) &nbsp;·&nbsp;
[Limitations](#what-this-does-not-prove-yet)

</div>

<br>

---

<br>

## The idea

A ship in the middle of the ocean used to have one way to get online: a geostationary satellite, slow but always there.
Today the same ship can see dozens of low-orbit satellites racing overhead, a geostationary satellite parked far above
the equator, and, near the coast, an ordinary 5G tower. Each of them is the best choice at some moment and a poor one
at another.

Low-orbit links are fast but move out of view within minutes. The geostationary link is steady but adds more than half
a second of delay and suffers in heavy rain. Coastal 5G is the fastest and cheapest of all, until the ship sails thirty
kilometres offshore. On top of that, every ship has its own blind spots: a funnel or a crane that blocks part of the
sky for its antenna.

Starlink already re-plans its user links every fifteen seconds, yet most shipping contracts still lock a vessel into a
single network. **OrbitLink asks a simple question: what if a recommender chose the link instead?**

> Think of it like a streaming service recommending the next film, except the *user* is a ship, the *items* are the
> networks it can see, and the *rating* is the connection quality it actually gets over the next two minutes.

<br>

<div align="center">
<img src="docs/system-model.png" width="92%" alt="System model: a vessel with a serving LEO link, candidate LEO satellites, a GEO satellite, coastal 5G, rain fade, a blocked antenna sector and the OrbitLink broker sending recommendations">
<br>
<sub><i>The world the prototype simulates: one vessel, many moving candidate links, and a broker that recommends one of them.</i></sub>
</div>

<br>

### Where it comes from

This project ties together the three areas I work on.

<table>
<tr>
<td width="33%" valign="top">

**AI-RAN**

AI that runs inside the radio access network. It provides the live telemetry the recommender learns from, and a place
close to the radio where the model can run.

</td>
<td width="33%" valign="top">

**NTN**

Non-terrestrial networks: satellites as part of 5G, now standardised through 3GPP Release 19. They create the problem:
many links, all of them moving.

</td>
<td width="33%" valign="top">

**QML**

Quantum machine learning. When a whole fleet competes for the same satellites, the assignment becomes a hard
combinatorial problem, which is where quantum optimisation might one day help.

</td>
</tr>
</table>

<br>

---

<br>

## The business behind it

OrbitLink does not own a single satellite. It buys capacity from several operators, sells fleets one contract, and
earns its margin by routing each ship to the cheapest link that still does the job. The more vessels use it, the more
quality-of-service data it collects, and the better its recommendations become.

<div align="center">
<img src="docs/business-model.png" width="92%" alt="Business model: LEO, GEO and coastal 5G operators supply capacity and telemetry to OrbitLink, whose recommender serves shipping lines, cruise and ferry operators and offshore sites under one contract">
</div>

<br>

---

<br>

## How it works

### Link selection, framed as recommendation

<div align="center">

| Recommender concept | In OrbitLink |
|:--|:--|
| **User** | A vessel, with its traffic profile and tariff |
| **Item** | A candidate link: an LEO satellite, the GEO satellite, or coastal 5G |
| **Context** | Elevation, time left in view, rain, reported load, cost |
| **Sequence** | The links this vessel used recently and the throughput it measured |
| **Rating** | Utility over the next two minutes: speed, delay, cost and the price of switching |

</div>

### One decision, every fifteen seconds

```mermaid
flowchart LR
    A["Candidate links<br/>elevation, load, rain, cost"] --> E["Context encoder<br/>(MLP)"]
    B["Noisy load reports<br/>last 8 per link"] --> F["Telemetry encoder<br/>(GRU)"]
    C["The ship's own history<br/>last 64 links and their QoS"] --> G["History encoder<br/>(Transformer)"]
    E --> H{"Cross-attention<br/>each link asks the history"}
    F --> H
    G --> H
    H --> I["Scoring MLP<br/>predicted 2-minute utility"]
    I --> J["Rule filter<br/>licence zones, latency SLA"]
    J --> K(["Best link"])
    K -. "measured throughput is fed back" .-> C
```

The key idea is the cross-attention step. Each candidate link looks back through the ship's own recent history and asks
whether links from a similar direction worked out. That lets the model discover a ship's blocked sector on its own,
without ever being told which ship it is, so it works on a brand-new vessel from its first few minutes at sea.

<div align="center">
<img src="docs/architecture.png" width="92%" alt="Model architecture in four steps: sense the sky, recall the voyage, ask the history, then score, filter and pick">
<br>
<sub><i>The same pipeline drawn as four steps. Example values are illustrative.</i></sub>
</div>

<br>

### The simulator

There is no public dataset of ships switching between satellites, so I built a simulator to test the idea honestly.

<div align="center">

| | |
|:--|:--|
| **Orbits** | One Walker shell of 720 LEO satellites at 550 km and 53 degrees, with real orbital geometry, plus one GEO satellite at 128 E |
| **Coast** | 5G coverage within 30 km of ten East Asian ports |
| **Fleet** | 132 vessels with three traffic profiles: operations, crew internet and IoT |
| **Weather** | Rain that comes and goes, with fade that worsens at low elevation |
| **Scale** | 144,000 decisions simulated; 96,000 used for training |
| **Kept hidden** | Each ship's blocked sector, the true satellite load and terminal quality |

</div>

Every policy only sees what a real broker would see. The models learn from logs of an older, rule-based policy, and are
then dropped into the simulator to make every decision themselves, so their mistakes compound just as they would at sea.

<br>

---

<br>

## What I found

I compared thirteen policies, from simple rules to classic recommenders to the full hybrid, on 64 test voyages: half
with ships the models had seen in training and half with ships they had never seen.

### 1. It ranks the right link first most of the time

<div align="center">
<img src="docs/ranking-quality.png" width="92%" alt="Hit@1 by method: the hybrid reaches 74 percent on new vessels, ahead of context-only models at about 66 percent">
</div>

On ships it had never seen, the hybrid put the truly best link at the top **74% of the time**, eight points ahead of the
best model that only looks at the current context. Classic collaborative filtering managed 42%, because a new ship has
no history for it to work with.

### 2. It beats every baseline when it runs the ship itself

<div align="center">
<img src="docs/closed-loop-results.png" width="92%" alt="Closed-loop utility for every policy on known and new vessels; the hybrid scores 0.704 on new vessels against 0.682 for the best baseline and 0.721 for the oracle">
</div>

<div align="center">

| | Known vessels | New vessels |
|:--|:--:|:--:|
| Oracle with a two-minute look-ahead | 0.718 | 0.721 |
| **Hybrid recommender** | **0.693** | **0.704** |
| Hybrid with the rule filter | 0.692 | 0.698 |
| Rule-based switching (best baseline) | 0.685 | 0.682 |
| Strongest signal (max elevation) | 0.656 | 0.658 |

<sub>Mean utility per fifteen-second decision, higher is better. Neural models are the mean of three seeds.</sub>

</div>

On new ships the hybrid closes **56% of the gap** between the best baseline and the oracle. The rule filter removes
every licence violation for almost no cost in utility.

### 3. The ship's own history is what makes the difference

<div align="center">
<img src="docs/ablation-and-outage.png" width="92%" alt="Ablation: context only 0.642, adding the telemetry sequence 0.653, adding vessel history 0.700, both 0.704 on new vessels; outage time falls from 7.3 percent for the context-only model to 3.1 percent for the hybrid">
</div>

Taking the model apart one input at a time shows where the gain comes from. Context alone scores 0.642 on new ships.
Adding the noisy telemetry helps a little. Adding the vessel's own history lifts it to 0.700. Context-only models look
good on paper but keep choosing links inside the ship's blind spot, which is why their outage time is more than twice
the hybrid's.

### 4. One voyage, side by side

<div align="center">
<img src="docs/one-voyage.png" width="92%" alt="One voyage with rain at the top and the link chosen over time by the rule-based policy, the hybrid and the oracle">
</div>

On this voyage the rule-based policy stays on low-orbit links for a long stretch, then sits on coastal 5G, while the
hybrid switches in almost the same places as the oracle.

### 5. A first look at quantum optimisation

<div align="center">
<img src="docs/qaoa-exploration.png" width="92%" alt="Share of valid fleet assignments sampled by uniform guessing and by QAOA at depths 1 to 3, for 9 and 12 qubits">
</div>

When several ships compete for the same satellites, choosing links for the whole fleet becomes a combinatorial problem.
I wrote it as a QUBO and solved it with a simulated QAOA circuit. On 9 qubits, QAOA at depth 3 samples a valid fleet
assignment 79% of the time, against 5% for random guessing. A simple classical greedy rule, though, already reaches 98%
of the optimum at this size. So this is a direction for future work, and I am not claiming any quantum advantage.

<br>

---

<br>

## Run it yourself

You need Python 3.10 or newer. Everything runs on a laptop CPU.

```bash
git clone https://github.com/VaskarChakma/orbitlink.git
cd orbitlink
pip install -r requirements.txt
```

Then run the steps in order.

```bash
python sim.py                  # build the simulated world: 240 voyages, 144,000 decisions (about 30 s)
python train_eval.py --quick   # a short smoke test: 1 seed, 3 epochs (a few minutes)
python train_eval.py           # the full experiment: 3 seeds (about 30 min on 2 CPU cores)
python qaoa.py                 # the quantum optimisation exploration
python export_for_deck.py      # collect the headline numbers into deck/data.json
```

The outputs of my own full run are already in `results/`, so you can compare your numbers with mine without running
anything.

<details>
<summary><b>What is in this repository</b></summary>

<br>

```
orbitlink/
├── sim.py               the simulator: orbits, coast, fleet, weather, load and utility labels
├── train_eval.py        every policy, training, offline ranking metrics and closed-loop tests
├── qaoa.py              fleet link assignment as a QUBO, solved with simulated QAOA
├── export_for_deck.py   gathers the headline numbers into one JSON file
├── requirements.txt
├── results/             outputs of the full run: results.json, qaoa_results.json, run_full.log
└── docs/                the figures used in this README
```

</details>

<details>
<summary><b>All thirteen policies</b></summary>

<br>

| Group | Policies |
|:--|:--|
| Simple heuristics | Random, GEO only, max elevation, utility function |
| What the industry uses | Rule-based SD-WAN with failover |
| Classic recommenders | Collaborative filtering (matrix factorisation), sequence-only GRU |
| Context-aware | Gradient boosting (LightGBM), MLP |
| Ablations | Context plus telemetry sequence, context plus vessel history |
| Mine | The hybrid, and the hybrid with a rule filter |
| Upper bound | An oracle that can see two minutes ahead |

</details>

<details>
<summary><b>How utility is measured</b></summary>

<br>

At each fifteen-second step a link earns a reward for how well its throughput meets the ship's demand, minus penalties
for latency and cost, weighted by the ship's traffic profile. Switching links costs a little, and switching between
orbits costs more. A recommendation is judged by the average reward it earns over the next two minutes.

</details>

<br>

---

<br>

## What this does not prove yet

I would rather be clear about the limits than oversell a prototype.

- **It is a simulation.** The link physics is simplified and there is only one satellite shell. The next step is to
  replay public orbit data against real ship tracks.
- **The margin over a well-tuned rule is modest.** The hybrid earns 3.2% more utility than rule-based switching on new
  ships and 1.2% on known ones, and it switches links more often (45 times an hour against 28). It was trained on logs
  from another policy, so retraining it on its own decisions is the obvious next step.
- **Real data is hard to get.** Operators keep their telemetry in separate silos, so a real broker would need
  data-sharing agreements.
- **Each ship is decided alone.** Fleet-level congestion is left to the quantum exploration above.
- **The oracle is not perfect.** It looks two minutes ahead, so it is a strong reference, not a true optimum.

<br>

---

<br>

## Background reading

The ideas here build on work in recommender systems and satellite networking, including
self-attentive sequential recommendation (Kang and McAuley, ICDM 2018),
the survey of sequential recommender systems by Wang et al. (IJCAI 2019),
Starlink measurement studies (Mohan et al., WWW 2023),
predictive handover for LEO networks (He et al., 2026),
and Preskill's view of quantum computing in the NISQ era (2018).
The full reference list is in the final report.

<br>

<div align="center">

---

Made by **Vaskar Chakma** at Chung-Ang University, December 2026
<br>
[vaskarchakma.github.io](https://vaskarchakma.github.io/)

</div>
