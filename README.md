# Orbit Wars Bot — `orbit_lite`

A pure-tensor planner for Kaggle's **Orbit Wars** competition. The bot models
orbital planet motion, projects garrison states over a rolling horizon, and
emits sparse multi-wave launches scored by competitive net-ship-delta flow.
No neural networks, no learned weights — everything is hand-engineered
PyTorch on CPU/CUDA.

> Built and iterated over the course of the competition. Pinned at **v15**
> (time-aware dynamic ROI + active end-game). The release tag corresponds to
> the final submission with the defense-priority override enabled.

---

## Highlights

- **Continuous intercept aim** — solves the orbiting-target intercept root
  analytically (fixed-point iteration, no grid scan) and verifies each shot
  with a vectorized first-contact check that reproduces the engine's
  swept-pair / sun / bounds verdict exactly.
- **Flow-diff scoring** — every candidate launch is scored by its
  *Δnet_me − Σ_opp Δnet_opp* over the projected garrison horizon, so the
  greedy selector always picks the move that most improves relative
  position.
- **Five automatic aggression mechanisms** (no hard phase boundaries):
  1. Reinforcement risk (β inflates capture floor near enemy mass)
  2. Dynamic ROI (lead/trail economic modifier)
  3. ROI time decay (gradual aggression ramp)
  4. Wave ramp (quadratic, more simultaneous pressure late)
  5. Regroup fade (shorter waits as the clock runs out)
- **Forced-wave detectors** that bypass the ROI gate:
  - `detect_killshots` — can we wipe out an entire opponent this turn?
  - `detect_critical_defense` — save high-production planets about to flip.
- **Comet handling** — arrival-time gate prevents throwing fleets at comets
  that will leave the board before impact; an evac pass pulls ships off
  comets within `comet_evac_steps` of expiring.
- **FFA anti-snowball** — bonuses for attacking the economy leader, scaled
  by the strength delta.
- **Device-stable selection** — ties broken by ascending slot index via
  stable sort, so CPU and CUDA produce bit-identical moves.
- **JIT warm-up pass** at import time — first real turn is already hot.

---

## Repository layout

```
orbit-wars-bot/
├── main.py                  # Kaggle entry point — exposes agent(obs)
├── orbit_lite/              # Self-contained planning package
│   ├── adapter.py           # obs dict  <->  tensor obs / sparse action payload
│   ├── aiming.py            # orbit-phase index helper
│   ├── constants.py         # engine physics + capacity constants
│   ├── distance_cache.py    # cross-k [K+1, P, P] distance window
│   ├── garrison_launch.py   # what-if flow projector + LaunchSet
│   ├── geometry.py          # fleet_speed (LUT + exact formula)
│   ├── intercept_aim.py     # continuous intercept root + first-contact verify
│   ├── movement.py          # rolling planet/comet position + garrison forecast
│   ├── movement_aiming.py   # launch/hit surface offsets, swept-pair hit mask
│   ├── movement_step.py     # planned-launch inference, dedupe, apply to movement
│   ├── obs.py               # ParsedObs dataclass + decoder
│   └── planner_core.py      # scoring, shortlists, greedy, kill-shot, defense
├── tests/
│   └── test_smoke.py        # runs agent() on a dummy obs, asserts valid moves
├── requirements.txt
├── LICENSE
└── README.md
```

The package has **no dependencies beyond `torch` and the standard library**.
Drop `main.py` + `orbit_lite/` into a Kaggle submission tarball and it just
runs.

---

## Install

```bash
git clone <your-fork-url> orbit-wars-bot
cd orbit-wars-bot
pip install -r requirements.txt
```

`requirements.txt` pins only `torch>=2.0` and `pytest`. The bot runs on CPU
by default; CUDA works without code changes (the per-device fleet-speed LUT
is cached so it does not sync the stream on every call).

---

## Usage

### Kaggle submission

The Kaggle environment imports `main.py` and calls `agent(obs)` once per
turn. The expected observation format (already provided by the engine):

```python
obs = {
    "planets": [[planet_id, owner, x, y, radius, ships, production], ...],
    "fleets":  [[fleet_id, owner, x, y, angle, from_id, ships], ...],
    "initial_planets": [...],   # same shape as planets, used for orbit reconstruction
    "comets": [...],            # list of {planet_ids, paths, path_index}
    "comet_planet_ids": [...],
    "player": 0,
    "step": 0,
    "angular_velocity": 0.03,
    "episode_steps": 500,
    "remainingOverageTime": 2.0,
    "next_fleet_id": 0,
}
```

`agent(obs)` returns a list of `[from_planet_id, angle_radians, ships]`
moves.

### Local smoke test

```bash
pytest -q
```

The smoke test builds a tiny 3-planet observation, calls `agent(obs)`, and
asserts that the returned move list is well-formed (integer ship counts,
valid angles, ship counts ≤ source garrison).

### Calling the bot from your own harness

```python
from main import agent

moves = agent(obs)
for from_pid, angle, ships in moves:
    print(f"launch {ships} ships from planet {from_pid} at angle {angle:.3f}")
```

The runtime keeps a single `PlanetMovement` cache across calls; reset it
between episodes by calling `_RUNTIME.reset()` (or rely on the step-0
auto-reset).

---

## Configuration

All tunables live in `ProducerLiteConfig` at the top of `main.py`. A
separate `CONFIG_4P` preset is selected automatically when the match has
four players. Key knobs:

| Field                       | Default (2P) | Purpose                                            |
|-----------------------------|--------------|----------------------------------------------------|
| `horizon`                   | 18           | Garrison forecast window (turns)                   |
| `max_waves_per_turn`        | 6            | Base wave count; ramped up quadratically late game |
| `roi_threshold`             | 1.40         | Base ROI gate; modified by dynamic ROI + time decay|
| `reinforce_size_beta`       | 2.5          | Enemy-mass inflation on capture floor              |
| `waves_time_bonus`          | 3            | Extra waves at end of game (quadratic ramp)        |
| `regroup_time_decay`        | 0.40         | Regroup wait shrinks as game progresses            |
| `regroup_disable_remaining` | 30           | Disable regroup entirely in the final 30 turns     |
| `enable_killshot`           | True         | Forced kill-shot detector                          |
| `enable_defense_priority`   | True         | Forced critical-planet reinforcement               |
| `enable_tempo_discount`     | True         | Late-game ETA-aware score discount                 |
| `size_multipliers`          | (0.5, 0.75, 1.0) | Drain fractions tried per source/target lane   |

Flip `enable_defense_priority` to `False` and the bot is bit-identical to
the kill-shot-only baseline — useful for A/B tuning.

---

## How it works (one turn)

1. **Parse** the observation dict into named `ParsedObs` fields.
2. **Build movement cache** — rolling `[H+1, P]` planet positions and a
   `[K+1, P, P]` cross-time distance window.
3. **Project garrison** — owner + ships per planet per future step, with
   in-flight fleet arrivals bucketed per owner.
4. **Build candidate launches** — for each (source, target) lane, try
   full-drain, floor-matched, and fractional (0.5 / 0.75 / 1.0) fleet
   sizes. Aim each via the continuous intercept solver.
5. **Score** every candidate by competitive flow delta, plus permanent
   neutral / production / FFA-leader bonuses.
6. **Detect forced waves** — kill-shots first, then critical defense.
7. **Greedy select** — pick the top `W` waves by score under the ROI gate
   and the post-forced-commit source budget.
8. **Regroup** leftover ships toward frontline planets under pressure.
9. **Disambiguate** duplicate launches and emit the sparse move list.
10. **Comet evac** — append last-mile evacuation moves off expiring comets.

All of this is tensor-only — no Python loops over planets — so a single
turn completes in a few milliseconds on CPU.

---

## License

MIT — see [`LICENSE`](LICENSE).
