"""Smoke test for the Orbit Wars bot.

Builds a tiny 3-planet observation, calls ``main.agent(obs)`` once, and
asserts that the returned move list is well-formed:

- Each move is a 3-element ``[from_planet_id, angle, ships]`` list.
- ``from_planet_id`` refers to a planet owned by the acting player.
- ``angle`` is a finite float (radians).
- ``ships`` is a positive integer that does not exceed the source planet's
  current garrison.

The test imports the same module the Kaggle environment imports, so it also
exercises the import-time JIT warm-up pass.
"""

from __future__ import annotations

import math
import os
import sys

import pytest

# Make sure the repo root (where main.py lives) is on sys.path even when
# pytest is invoked from a different working directory.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from main import agent  # noqa: E402  (import after sys.path tweak)


def _make_dummy_obs() -> dict:
    """A mid-game-shaped observation with two players.

    Player 0 has a fat garrison close to a weak neutral — the ROI gate
    should fire and the agent should emit at least one launch.
    """
    return {
        "planets": [
            # [planet_id, owner, x, y, radius, ships, production]
            [0, 0, 25.0, 50.0, 3.0, 200.0, 5.0],   # player 0 — big garrison
            [1, -1, 30.0, 50.0, 3.0, 5.0, 3.0],    # weak neutral nearby
            [2, 1, 75.0, 50.0, 3.0, 40.0, 4.0],    # player 1 — distant
        ],
        "initial_planets": [
            [0, 0, 25.0, 50.0, 3.0, 200.0, 5.0],
            [1, -1, 30.0, 50.0, 3.0, 5.0, 3.0],
            [2, 1, 75.0, 50.0, 3.0, 40.0, 4.0],
        ],
        "fleets": [],
        "step": 0,
        "player": 0,
        "angular_velocity": 0.03,
        "episode_steps": 500,
        "remainingOverageTime": 2.0,
        "next_fleet_id": 0,
        "comets": [],
        "comet_planet_ids": [],
    }


def test_agent_returns_well_formed_moves() -> None:
    obs = _make_dummy_obs()
    moves = agent(obs)

    # On this favorable board (200-ship garrison next to a 5-ship neutral)
    # the ROI gate should fire and the agent should emit at least one launch.
    assert isinstance(moves, list)
    assert len(moves) >= 1, (
        "expected at least one launch on a board with a fat garrison next "
        "to a weak neutral — agent returned an empty move list"
    )

    garrison_by_pid = {int(p[0]): float(p[5]) for p in obs["planets"]}
    owner_by_pid = {int(p[0]): int(p[1]) for p in obs["planets"]}
    player_id = int(obs["player"])

    for mv in moves:
        assert len(mv) == 3, f"move must be [from_pid, angle, ships], got {mv!r}"
        from_pid, angle, ships = mv

        assert isinstance(from_pid, int), f"from_pid must be int, got {type(from_pid)}"
        assert from_pid in owner_by_pid, f"unknown planet id {from_pid}"
        assert owner_by_pid[from_pid] == player_id, (
            f"agent tried to launch from planet {from_pid} which is not owned "
            f"by player {player_id}"
        )

        assert isinstance(angle, (int, float)), f"angle must be numeric, got {type(angle)}"
        assert math.isfinite(float(angle)), f"angle must be finite, got {angle}"

        # Ships may be returned as int or float (engine tolerates both); the
        # adapter enforces integer-valued floats. We accept either but check
        # the integer property and the budget.
        ships_f = float(ships)
        assert ships_f == int(ships_f), (
            f"ships must be integer-valued, got {ships_f} for planet {from_pid}"
        )
        ships_i = int(ships_f)
        assert ships_i >= 1, f"ships must be >= 1, got {ships_i}"
        assert ships_i <= garrison_by_pid[from_pid], (
            f"agent over-spent on planet {from_pid}: requested {ships_i}, "
            f"available {garrison_by_pid[from_pid]}"
        )


def test_agent_handles_empty_board() -> None:
    """A board with zero planets should return an empty move list, not crash."""
    obs = {
        "planets": [],
        "initial_planets": [],
        "fleets": [],
        "step": 0,
        "player": 0,
        "angular_velocity": 0.03,
        "episode_steps": 500,
        "remainingOverageTime": 2.0,
        "next_fleet_id": 0,
        "comets": [],
        "comet_planet_ids": [],
    }
    moves = agent(obs)
    assert isinstance(moves, list)
    # With no planets there is nothing to launch from.
    assert len(moves) == 0


if __name__ == "__main__":
    # Allow running the test directly without pytest:
    #   python tests/test_smoke.py
    test_agent_returns_well_formed_moves()
    test_agent_handles_empty_board()
    print("OK — smoke test passed")
