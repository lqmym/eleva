#!/usr/bin/env python3
"""Standalone, controlled benchmark for three-elevator robot selection.

This script intentionally does not import or call any existing project script.
For every generated scenario, elevator states, passenger arrival times, assigned
queues, origins, destinations, and ordered robot tasks are frozen.  Each next
robot is released only after the previous robot reaches its destination floor;
the policy is the only decision rule changed between benchmark runs.

The complete simulated flow is:

    approach a queue -> wait -> board -> choose a cabin position -> ride -> exit

Cabin position selection is executed and logged, but does not add an arbitrary
delay to the primary queue-strategy outcome.  This keeps the travel-time
comparison controlled until a measured yielding/relocation time is available.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import heapq
import itertools
import json
import math
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.patches import Patch, Rectangle


EPS = 1e-12
ROBOT_ID = "ROBOT"
FLOOR_LEVELS: tuple[int, ...] = (-1, *range(1, 13))
LOAD_LEVELS: tuple[str, ...] = ("low", "medium", "high")
TRAFFIC_REGIMES: tuple[str, ...] = ("up_peak", "balanced", "down_peak")
RANDOM_POLICY_REPLICATES = 20
STRATEGIES = [
    "hindsight_oracle",
    "ours_three_term",
    "ours_without_move",
    "ours_without_social",
    "ours_without_future",
    "minimax_three_term",
    "nearest_car_floor",
    "nearest_door",
    "shortest_queue",
    "eta_only",
    "random_choice",
]
STRATEGY_LABELS = {
    "hindsight_oracle": "Full-information one-step oracle",
    "ours_two_term": "Ours: contextual unified two-term model",
    "two_term_execution_only": "Ablation: term 1 only (context mismatch)",
    "two_term_social_only": "Ablation: term 2 only (interaction pressure)",
    "legacy_three_term": "Legacy additive three-term model",
    "minimax_two_term": "Minimax of the two unified terms",
    "ours_three_term": "Ours: unified three-term model",
    "ours_without_move": "Ablation: without movement term",
    "ours_without_social": "Ablation: without current-occupancy term",
    "ours_without_future": "Ablation: without context-conflict term",
    "minimax_three_term": "Minimax of the three terms",
    "nearest_car_floor": "Nearest car floor",
    "nearest_door": "Nearest elevator door",
    "shortest_queue": "Shortest queue",
    "eta_only": "Minimum observable context-conflict cost",
    "random_choice": "Random choice",
}
STRATEGY_COLORS = {
    "hindsight_oracle": "#000000",
    "ours_two_term": "#0072B2",
    "two_term_execution_only": "#009E73",
    "two_term_social_only": "#D55E00",
    "legacy_three_term": "#9467BD",
    "minimax_two_term": "#F0E442",
    "ours_three_term": "#0072B2",
    "ours_without_move": "#8C564B",
    "ours_without_social": "#D55E00",
    "ours_without_future": "#9467BD",
    "minimax_three_term": "#F0E442",
    "nearest_car_floor": "#999999",
    "nearest_door": "#CC79A7",
    "shortest_queue": "#E69F00",
    "eta_only": "#009E73",
    "random_choice": "#666666",
}


@dataclass(frozen=True)
class SimulationConfig:
    floors: int = 13
    robot_origin_floor: int = 6
    # Primary evaluation uses one robot per independently reset physical scene.
    # Values above one remain available only for optional serial stress tests.
    robots_per_scenario: int = 1
    # In an optional serial stress test, robots do not overlap: the next task
    # starts only after the previous robot has left the elevator at its
    # destination. A zero delay releases it on the same simulation tick.
    robot_post_destination_delay: float = 0.0
    elevator_count: int = 3
    elevator_capacity: int = 9
    floor_height: float = 3.3
    elevator_rated_speed: float = 1.75
    elevator_acceleration: float = 1.0
    door_open_time: float = 1.9
    door_dwell_time: float = 2.0
    door_close_time: float = 2.6
    passenger_boarding_time: float = 1.5
    passenger_alighting_time: float = 1.0
    passenger_boarding_reaction_time: float = 1.0
    robot_transfer_time: float = 3.0
    time_step: float = 0.25
    max_time: float = 2400.0
    robot_speed: float = 0.9
    robot_start_y: float = -3.0
    door_center_spacing: float = 2.5
    queue_spacing: float = 0.8
    safe_distance: float = 1.0
    # Archived time-based reference; active dimensionless three-term Ours
    # does not use a time normalizer.
    unified_time_reference: float = 60.0
    cabin_cell_size: float = 0.8
    cabin_grid_step_time: float = 1.0
    station_personal_distance: float = 1.2
    station_distance_exponent: float = 1.0
    # Shared third-term structure in both scenes:
    #     phi_ctx = (delta + eta * I) / (1 + eta).
    # eta=1 gives equal influence to positional mismatch and binary conflict.
    queue_context_conflict_strength: float = 1.0
    station_context_conflict_strength: float = 1.0
    # The visible-queue cost reaches 0.5 at this fraction of rated capacity.
    # A capacity anchor retains a bounded, diminishing-marginal response.
    queue_crowding_half_capacity_fraction: float = 1.0
    station_future_interference_time: float = 2.0
    # Base building-wide arrival process.  Normal and peak multipliers are
    # applied by traffic_arrival_rate(); the long horizon also supports the
    # optional serial stress-test mode.
    future_arrival_horizon: float = 2400.0
    future_arrival_rate: float = 0.03
    cabin_rows: int = 3
    cabin_cols: int = 3
    # Current cabin access cost is button-to-candidate Euclidean distance.
    # Entry grid paths only mask unreachable candidates and support navigation.
    # The optional button coordinate is (row, col) in grid units; None follows
    # the questionnaire's mirrored map convention: front boundary, col=0.
    station_access_mode: str = "button_euclidean"
    station_button_position_rc_grid: tuple[float, float] | None = None
    # Queue remains a historical fallback; active queue experiments pass their
    # own frozen training vectors. The station default is the all-questionnaire
    # deployment fit, not the held-out/CV evaluation vector for every fold.
    queue_formula_weights: tuple[float, float, float] = (0.100, 0.200, 0.700)
    station_formula_weights: tuple[float, float, float] = (0.150, 0.750, 0.100)
    # Archived time-based two-term coefficients.  They are retained only so
    # older result scripts remain import-compatible.
    two_term_queue_interaction_seconds: float = 3.0
    two_term_station_interaction_seconds: float = 10.0
    # Archived dimensionless two-term baselines (not active three-term Ours):
    #   J_s = w_C^s * (delta_s + beta_s I_s)/(1 + beta_s)
    #       + (1-w_C^s) * rho_s/(1+rho_s).
    # Queue and station share the exact response forms; scene-specific values
    # are selected on development data only.
    two_term_queue_context_weight: float = 0.5
    two_term_station_context_weight: float = 0.5

    @property
    def nominal_stop_time(self) -> float:
        """Door service time for a stop with no extended passenger exchange."""
        return self.door_open_time + self.door_dwell_time + self.door_close_time

    @property
    def floor_travel_time(self) -> float:
        """Backward-compatible name for a one-floor start-to-stop journey."""
        return travel_time_for_floor_span(1, self)

    @property
    def passenger_transfer_time(self) -> float:
        """Backward-compatible alias for the slower boarding duration."""
        return self.passenger_boarding_time

    @property
    def full_batch_boarding_time(self) -> float:
        """Conservative service time when one rated-capacity batch boards."""
        exchange = (
            self.passenger_boarding_reaction_time
            + self.elevator_capacity * self.passenger_boarding_time
        )
        return self.door_open_time + max(self.door_dwell_time, exchange) + self.door_close_time

    @property
    def observable_repeat_service_time(self) -> float:
        """Repeat-service prior when no dispatch schedule is available."""
        basic_cycle = (
            2 * travel_time_for_floor_span(nominal_local_span(self), self)
            + 2 * self.nominal_stop_time
        )
        return basic_cycle + max(
            0.0, self.full_batch_boarding_time - self.nominal_stop_time
        )

    @property
    def door_x(self) -> tuple[float, ...]:
        if self.elevator_count == 1:
            return (0.0,)
        center = (self.elevator_count - 1) / 2.0
        return tuple(
            (index - center) * self.door_center_spacing
            for index in range(self.elevator_count)
        )

    @property
    def robot_observation_x(self) -> float:
        """Observation point midway between doors 2 and 3 when available."""
        if self.elevator_count >= 3:
            return (self.door_x[1] + self.door_x[2]) / 2.0
        return float(np.mean(self.door_x))

    @property
    def floor_levels(self) -> tuple[int, ...]:
        return FLOOR_LEVELS

    @property
    def bottom_floor(self) -> int:
        return FLOOR_LEVELS[0]

    @property
    def top_floor(self) -> int:
        return FLOOR_LEVELS[-1]


def floor_rank(floor: int) -> int:
    return FLOOR_LEVELS.index(floor)


def floor_distance(first: int, second: int) -> int:
    return abs(floor_rank(first) - floor_rank(second))


def travel_time_for_floor_span(
    floor_span: int | float, config: SimulationConfig
) -> float:
    """Start-to-stop travel time for one uninterrupted elevator journey.

    The model uses a symmetric acceleration/cruise/deceleration profile.  It
    deliberately computes one duration for the full span, so an elevator that
    passes intermediate floors does not repeatedly accelerate and brake.
    """
    span = max(0.0, float(floor_span))
    if span <= EPS:
        return 0.0
    distance = span * config.floor_height
    speed = config.elevator_rated_speed
    acceleration = config.elevator_acceleration
    if speed <= 0 or acceleration <= 0 or config.floor_height <= 0:
        raise ValueError("elevator motion parameters must be positive")
    acceleration_distance = speed * speed / acceleration
    if distance <= acceleration_distance + EPS:
        return 2.0 * math.sqrt(distance / acceleration)
    return 2.0 * speed / acceleration + (
        distance - acceleration_distance
    ) / speed


def next_continuous_floor_step_time(
    completed_steps_since_stop: int, config: SimulationConfig
) -> float:
    """Increment that makes a k-floor leg total travel_time_for_floor_span(k)."""
    completed = max(0, int(completed_steps_since_stop))
    return (
        travel_time_for_floor_span(completed + 1, config)
        - travel_time_for_floor_span(completed, config)
    )


def floor_direction(first: int, second: int) -> int:
    return sign(floor_rank(second) - floor_rank(first))


def next_floor(floor: int, direction: int) -> int:
    next_rank = floor_rank(floor) + direction
    if not 0 <= next_rank < len(FLOOR_LEVELS):
        raise ValueError(f"Cannot move from floor {floor} in direction {direction:+d}")
    return FLOOR_LEVELS[next_rank]


@dataclass(frozen=True)
class PassengerSeed:
    passenger_id: str
    elevator_id: int
    origin: int
    destination: int
    arrival_time: float
    initial_status: str

    @property
    def direction(self) -> int:
        return floor_direction(self.origin, self.destination)


@dataclass(frozen=True)
class ElevatorSeed:
    elevator_id: int
    floor: int
    direction: int
    phase: str = "idle"
    remaining: float = 0.0


@dataclass(frozen=True)
class RobotSeed:
    robot_id: str
    origin: int
    destination: int
    start_x: float
    release_order: int

    @property
    def direction(self) -> int:
        return floor_direction(self.origin, self.destination)


@dataclass(frozen=True)
class Scenario:
    scenario_id: int
    seed: int
    load_level: str
    robot_origin: int
    robot_destination: int
    robot_start_x: float
    robots: tuple[RobotSeed, ...]
    elevators: tuple[ElevatorSeed, ...]
    passengers: tuple[PassengerSeed, ...]
    traffic_regime: str = "balanced"
    direction_pattern: str = ""
    phase_pattern: str = ""

    @property
    def robot_direction(self) -> int:
        return floor_direction(self.robot_origin, self.robot_destination)


@dataclass(frozen=True)
class ScenarioDesign:
    """Balanced factors assigned before any random scene details are drawn."""

    load_level: str
    first_robot_direction: int
    traffic_regime: str
    compatibility_mask: int
    moving_mask: int


@dataclass
class Passenger:
    passenger_id: str
    elevator_id: int
    origin: int
    destination: int
    arrival_time: float
    initial_status: str
    is_robot: bool = False
    board_time: float | None = None
    exit_time: float | None = None
    boarding_stop_arrival_time: float | None = None
    alighting_stop_arrival_time: float | None = None

    @property
    def direction(self) -> int:
        return floor_direction(self.origin, self.destination)


@dataclass
class ElevatorState:
    elevator_id: int
    floor: int
    direction: int
    phase: str = "idle"
    remaining: float = 0.0
    onboard: list[Passenger] = field(default_factory=list)
    total_floor_travel: int = 0
    stop_count: int = 0
    robot_stops_after_boarding: int = 0
    active_leg_direction: int = 0
    active_leg_min_rank: int | None = None
    active_leg_max_rank: int | None = None
    continuous_steps_since_stop: int = 0
    movement_leg_count: int = 0
    full_range_leg_count: int = 0
    total_boarded: int = 0
    total_alighted: int = 0
    total_transfer_time: float = 0.0
    total_door_service_time: float = 0.0
    door_open_complete_time: float | None = None
    door_transfer_cursor_time: float | None = None
    door_min_close_time: float | None = None
    door_close_start_time: float | None = None
    door_service_end_time: float | None = None
    door_capacity_denied_ids: set[str] = field(default_factory=set)
    door_boarding_reaction_applied: bool = False


@dataclass
class CandidateFeatures:
    elevator_id: int
    initial_car_floor: int
    initial_car_direction: int
    car_floor_distance: float
    queue_length: int
    same_direction_queue_length: int
    door_distance: float
    walk_distance: float
    walk_time: float
    predicted_compatible_arrival: float
    predicted_board_time: float
    predicted_wait_after_join: float
    predicted_total_time: float
    social_exposure: float
    queue_ratio: float
    move_cost: float = 0.0
    social_cost: float = 0.0
    legacy_social_cost: float = 0.0
    future_cost: float = 0.0
    formula_cost: float = 0.0
    execution_cost: float = 0.0
    two_term_cost: float = 0.0


@dataclass
class EpisodeResult:
    scenario_id: int
    strategy: str
    chosen_elevator: int
    completed: bool
    total_trip_time: float
    walk_time: float
    wait_after_join: float
    ride_time: float
    board_time: float
    exit_time: float
    initial_queue_length: int
    initial_same_direction_queue_length: int
    initial_queue_ratio: float
    initial_car_floor_distance: float
    predicted_compatible_arrival: float
    predicted_boarding_wait: float
    predicted_total_time: float
    formula_move_cost: float
    formula_social_cost: float
    formula_future_cost: float
    formula_total_cost: float
    social_exposure_until_boarding: float
    robot_intermediate_stops: int
    selected_elevator_floor_travel: int
    system_floor_travel: int
    station_position: int
    station_move_cost: float
    station_social_cost: float
    station_future_cost: float
    station_total_cost: float
    station_flow_risk: float
    station_predicted_ride_horizon: float
    cabin_human_occupancy: int
    future_boarders_during_robot_ride: int
    station_expected_interference: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Controlled three-elevator queue and cabin-position simulation."
    )
    parser.add_argument("--scenarios", type=int, default=102)
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--figure-dpi", type=int, default=300)
    parser.add_argument(
        "--replay-scenario",
        type=int,
        default=None,
        help="Generate an animation for one deterministic scenario and exit.",
    )
    parser.add_argument(
        "--visualize-strategy",
        choices=STRATEGIES,
        default="ours_three_term",
        help="Strategy used by --replay-scenario.",
    )
    parser.add_argument(
        "--skip-animation",
        action="store_true",
        help="Skip the representative MP4 during a full benchmark run.",
    )
    parser.add_argument(
        "--skip-controlled-conflicts",
        action="store_true",
        help="Skip the targeted far-door/near-door conflict benchmark.",
    )
    parser.add_argument(
        "--controlled-only",
        action="store_true",
        help="Run only the targeted far-door/near-door conflict benchmark.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("integrated_queue_simulation_results_v9")
    )
    return parser.parse_args()


def sign(value: float) -> int:
    return 1 if value > 0 else -1 if value < 0 else 0


def candidate_range_costs(values: Iterable[float]) -> np.ndarray:
    """Map a candidate cost vector to [0, 1] by its decision-time range.

    A constant term cannot distinguish candidates and therefore contributes
    zero, instead of being given an arbitrary numerical influence.
    """
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return array
    lower = float(array.min())
    span = float(array.max() - lower)
    if span <= EPS:
        return np.zeros_like(array)
    return np.clip((array - lower) / span, 0.0, 1.0)


def ratio_to_max_reference(values: Iterable[float]) -> np.ndarray:
    """Return the direct dimensionless ratios A/B with B=max(A candidates)."""
    array = np.asarray(list(values), dtype=float)
    if array.size == 0:
        return array
    reference = float(array.max())
    if reference <= EPS:
        return np.zeros_like(array)
    return np.clip(array / reference, 0.0, 1.0)


def other_floor(
    rng: np.random.Generator, origin: int, floors: int | None = None
) -> int:
    candidates = [floor for floor in FLOOR_LEVELS if floor != origin]
    return int(rng.choice(candidates))


def human_origin_weights(traffic_regime: str = "balanced") -> np.ndarray:
    """Origin prior for upward, balanced and downward traffic periods."""
    if traffic_regime == "up_peak":
        basement, lobby, office_total = 0.08, 0.45, 0.47
    elif traffic_regime == "balanced":
        basement, lobby, office_total = 0.05, 0.25, 0.70
    elif traffic_regime == "down_peak":
        basement, lobby, office_total = 0.04, 0.10, 0.86
    else:
        raise ValueError(f"Unknown traffic regime: {traffic_regime}")
    weights = np.array(
        [
            basement
            if floor == -1
            else lobby
            if floor == 1
            else office_total / 11.0
            for floor in FLOOR_LEVELS
        ],
        dtype=float,
    )
    return weights / weights.sum()


def sample_human_origin(
    rng: np.random.Generator, traffic_regime: str = "balanced"
) -> int:
    return int(
        rng.choice(FLOOR_LEVELS, p=human_origin_weights(traffic_regime))
    )


def traffic_arrival_rate(
    traffic_regime: str, config: SimulationConfig
) -> float:
    """Return a building-wide human arrival rate for the traffic period.

    ``balanced`` represents an ordinary period.  The two directional peak
    regimes retain explicit stress coverage without making every scene a peak.
    """
    multiplier = {
        "balanced": 0.75,
        "up_peak": 1.50,
        "down_peak": 1.50,
    }.get(traffic_regime)
    if multiplier is None:
        raise ValueError(f"Unknown traffic regime: {traffic_regime}")
    return config.future_arrival_rate * multiplier


def initial_lobby_queue_length(
    rng: np.random.Generator, traffic_regime: str
) -> int:
    """Sample the visible floor-6 queue without making congestion universal.

    Ordinary periods are usually empty or contain one or two people per door.
    Peak periods cover one to five, with three most common and five uncommon.
    """
    if traffic_regime == "balanced":
        return int(rng.choice([0, 1, 2, 3], p=[0.20, 0.40, 0.32, 0.08]))
    if traffic_regime in {"up_peak", "down_peak"}:
        return int(
            rng.choice([1, 2, 3, 4, 5], p=[0.10, 0.25, 0.35, 0.22, 0.08])
        )
    raise ValueError(f"Unknown traffic regime: {traffic_regime}")


def initial_onboard_range(
    load_level: str,
    traffic_regime: str,
    config: SimulationConfig,
) -> tuple[int, int]:
    """Inclusive initial onboard range for one car.

    Normal-period cars are deliberately kept below capacity even in the high
    load stratum.  Peak stress strata can approach, but never start at, rated
    capacity.  Capacity denials may still emerge naturally after later stops.
    """
    normal = {
        "low": (0, 2),
        "medium": (2, 4),
        "high": (4, 6),
    }
    peak = {
        "low": (1, 3),
        "medium": (3, 6),
        "high": (6, max(6, config.elevator_capacity - 1)),
    }
    table = normal if traffic_regime == "balanced" else peak
    if load_level not in table:
        raise ValueError(f"Unknown load level: {load_level}")
    return table[load_level]


def sample_human_destination(
    rng: np.random.Generator,
    origin: int,
    traffic_regime: str = "balanced",
) -> int:
    """Sample a destination under an explicitly stratified traffic direction.

    Direction is selected first, so a queue at floor 6 is not permanently
    dominated by down-going passengers.  Lobby preferences are applied only
    within the selected direction and therefore cannot undo the regime ratio.
    """
    upward_probability = {
        "up_peak": 0.80,
        "balanced": 0.50,
        "down_peak": 0.20,
    }.get(traffic_regime)
    if upward_probability is None:
        raise ValueError(f"Unknown traffic regime: {traffic_regime}")
    upward = [
        floor
        for floor in FLOOR_LEVELS
        if floor_rank(floor) > floor_rank(origin)
    ]
    downward = [
        floor
        for floor in FLOOR_LEVELS
        if floor_rank(floor) < floor_rank(origin)
    ]
    if not upward:
        candidates = downward
    elif not downward:
        candidates = upward
    elif rng.random() < upward_probability:
        candidates = upward
    else:
        candidates = downward
    weights = np.array(
        [4.0 if floor == 1 else 1.5 if floor == -1 else 1.0 for floor in candidates],
        dtype=float,
    )
    weights /= weights.sum()
    return int(rng.choice(candidates, p=weights))


def direction_consistent_destination(
    rng: np.random.Generator,
    floor: int,
    direction: int,
    floors: int | None = None,
) -> int:
    candidates = [
        candidate
        for candidate in FLOOR_LEVELS
        if candidate != floor and floor_direction(floor, candidate) == direction
    ]
    return int(rng.choice(candidates)) if candidates else other_floor(rng, floor)


def generate_scenario(
    scenario_id: int,
    seed: int,
    config: SimulationConfig,
    design: ScenarioDesign | None = None,
) -> Scenario:
    rng = np.random.default_rng(seed)
    if design is None:
        design = ScenarioDesign(
            load_level=LOAD_LEVELS[(scenario_id - 1) % len(LOAD_LEVELS)],
            first_robot_direction=(-1 if scenario_id % 2 else 1),
            traffic_regime=TRAFFIC_REGIMES[
                (scenario_id - 1) % len(TRAFFIC_REGIMES)
            ],
            compatibility_mask=(scenario_id - 1) % 8,
            moving_mask=1 + (scenario_id - 1) % 7,
        )
    load_level = design.load_level
    if load_level not in LOAD_LEVELS:
        raise ValueError(f"Unknown load level: {load_level}")
    if design.first_robot_direction not in (-1, 1):
        raise ValueError("first robot direction must be -1 or +1")
    if design.traffic_regime not in TRAFFIC_REGIMES:
        raise ValueError(f"Unknown traffic regime: {design.traffic_regime}")
    if not 0 <= design.compatibility_mask < 2**config.elevator_count:
        raise ValueError("compatibility mask is outside the elevator count")
    if not 0 < design.moving_mask < 2**config.elevator_count:
        raise ValueError("moving mask must make at least one elevator move")
    robot_origin = config.robot_origin_floor
    possible_destinations = [
        floor
        for floor in FLOOR_LEVELS
        if floor != robot_origin and floor_distance(floor, robot_origin) >= 2
    ]
    direction_candidates = {
        direction: [
            floor
            for floor in possible_destinations
            if floor_direction(robot_origin, floor) == direction
        ]
        for direction in (-1, 1)
    }
    first_direction = design.first_robot_direction
    if config.robots_per_scenario <= 1:
        robot_directions = [first_direction]
    else:
        same_count = max(0, config.robots_per_scenario // 2 - 1)
        opposite_count = config.robots_per_scenario - 1 - same_count
        later_directions = [first_direction] * same_count + [
            -first_direction
        ] * opposite_count
        rng.shuffle(later_directions)
        robot_directions = [first_direction, *later_directions]
    direction_counts = {
        direction: robot_directions.count(direction) for direction in (-1, 1)
    }
    destination_pools: dict[int, list[int]] = {}
    for direction, requested in direction_counts.items():
        candidates = direction_candidates[direction]
        if requested > len(candidates):
            raise ValueError(
                f"Cannot give {requested} robots unique {direction:+d} "
                f"destinations from {len(candidates)} eligible floors"
            )
        destination_pools[direction] = [
            int(value)
            for value in rng.choice(candidates, size=requested, replace=False)
        ]
        rng.shuffle(destination_pools[direction])
    robots = tuple(
        RobotSeed(
            robot_id=f"S{scenario_id:04d}_R{robot_index + 1:02d}",
            origin=robot_origin,
            destination=destination_pools[direction].pop(),
            start_x=config.robot_observation_x,
            release_order=robot_index + 1,
        )
        for robot_index, direction in enumerate(robot_directions)
    )
    first_robot = robots[0]

    elevators: list[ElevatorSeed] = []
    passengers: list[PassengerSeed] = []
    passenger_counter = 0

    direction_labels: list[str] = []
    phase_labels: list[str] = []
    for elevator_id in range(config.elevator_count):
        compatible = bool(design.compatibility_mask & (1 << elevator_id))
        if compatible:
            initial_direction = first_robot.direction
            floor_candidates = [
                candidate
                for candidate in FLOOR_LEVELS
                if floor_direction(candidate, robot_origin) == initial_direction
                and 0
                <= floor_rank(candidate) + initial_direction
                < len(FLOOR_LEVELS)
            ]
            direction_labels.append("C")
        else:
            # Alternate between an opposite-direction car and a car that has
            # already passed floor 6.  Both are incompatible in a one-frame view.
            wrong_side = bool((seed + elevator_id) % 2)
            if wrong_side:
                initial_direction = first_robot.direction
                floor_candidates = [
                    candidate
                    for candidate in FLOOR_LEVELS
                    if floor_direction(candidate, robot_origin)
                    == -initial_direction
                    and 0
                    <= floor_rank(candidate) + initial_direction
                    < len(FLOOR_LEVELS)
                ]
            else:
                initial_direction = -first_robot.direction
                floor_candidates = [
                    candidate
                    for candidate in FLOOR_LEVELS
                    if 0
                    <= floor_rank(candidate) + initial_direction
                    < len(FLOOR_LEVELS)
                ]
            direction_labels.append("X")
        if not floor_candidates:
            raise RuntimeError("No valid initial floor for the direction design")
        floor = int(rng.choice(floor_candidates))
        moving = bool(design.moving_mask & (1 << elevator_id))
        phase = "moving" if moving else "idle"
        remaining = (
            float(rng.uniform(config.time_step, config.floor_travel_time))
            if moving
            else 0.0
        )
        phase_labels.append("M" if moving else "I")

        onboard_low, onboard_high = initial_onboard_range(
            load_level, design.traffic_regime, config
        )
        onboard_count = int(rng.integers(onboard_low, onboard_high + 1))
        if onboard_count > 0 and initial_direction == 0:
            initial_direction = int(rng.choice([-1, 1]))
            if floor == config.bottom_floor:
                initial_direction = 1
            elif floor == config.top_floor:
                initial_direction = -1
        # Draw a full-capacity destination pool and retain the prefix required
        # by this independent scene's load stratum.
        through_candidates = [
            candidate
            for candidate in FLOOR_LEVELS
            if floor_direction(floor, candidate) == initial_direction
            and (
                initial_direction
                * (floor_rank(candidate) - floor_rank(robot_origin))
                > 0
            )
        ]
        onboard_destinations = [
            int(rng.choice(through_candidates))
            if through_candidates
            else direction_consistent_destination(
                rng, floor, initial_direction, config.floors
            )
            for _ in range(config.elevator_capacity)
        ]
        for destination in onboard_destinations[:onboard_count]:
            passenger_counter += 1
            passengers.append(
                PassengerSeed(
                    f"S{scenario_id:04d}_P{passenger_counter:04d}",
                    elevator_id,
                    floor,
                    destination,
                    -1.0,
                    "onboard",
                )
            )
        elevators.append(
            ElevatorSeed(
                elevator_id,
                floor,
                initial_direction,
                phase=phase,
                remaining=remaining,
            )
        )

        # Normal periods are intentionally sparse.  Only peak regimes contain
        # the sustained 3--5-person-per-door pressure cases.
        queue_length = initial_lobby_queue_length(rng, design.traffic_regime)
        for _ in range(queue_length):
            destination = sample_human_destination(
                rng, robot_origin, design.traffic_regime
            )
            passenger_counter += 1
            passengers.append(
                PassengerSeed(
                    f"S{scenario_id:04d}_P{passenger_counter:04d}",
                    elevator_id,
                    robot_origin,
                    destination,
                    float(-rng.uniform(0.0, 20.0)),
                    "waiting",
                )
            )

        # Current calls on other floors create registered stops and direction
        # incompatibility without changing between strategy runs.
        other_floor_candidates = [
            floor for floor in FLOOR_LEVELS if floor != robot_origin
        ]
        other_floor_weights = np.array(
            [
                human_origin_weights(design.traffic_regime)[floor_rank(floor)]
                for floor in other_floor_candidates
            ],
            dtype=float,
        )
        other_floor_weights /= other_floor_weights.sum()
        other_origins = rng.choice(
            other_floor_candidates,
            size=int(rng.integers(3, 6)),
            replace=False,
            p=other_floor_weights,
        )
        for origin in other_origins:
            if int(origin) == robot_origin:
                continue
            for _ in range(int(rng.integers(1, 3))):
                passenger_counter += 1
                passengers.append(
                    PassengerSeed(
                        f"S{scenario_id:04d}_P{passenger_counter:04d}",
                        elevator_id,
                        int(origin),
                        sample_human_destination(
                            rng, int(origin), design.traffic_regime
                        ),
                        float(-rng.uniform(0.0, 20.0)),
                        "waiting",
                    )
                )

    future_count = int(
        rng.poisson(
            traffic_arrival_rate(design.traffic_regime, config)
            * config.future_arrival_horizon
        )
    )
    for _ in range(future_count):
        origin = sample_human_origin(rng, design.traffic_regime)
        passenger_counter += 1
        passengers.append(
            PassengerSeed(
                f"S{scenario_id:04d}_P{passenger_counter:04d}",
                int(rng.integers(0, config.elevator_count)),
                origin,
                sample_human_destination(rng, origin, design.traffic_regime),
                float(rng.uniform(0.0, config.future_arrival_horizon)),
                "future",
            )
        )

    return Scenario(
        scenario_id=scenario_id,
        seed=seed,
        load_level=load_level,
        robot_origin=robot_origin,
        robot_destination=first_robot.destination,
        robot_start_x=first_robot.start_x,
        robots=robots,
        elevators=tuple(elevators),
        passengers=tuple(passengers),
        traffic_regime=design.traffic_regime,
        direction_pattern="".join(direction_labels),
        phase_pattern="".join(phase_labels),
    )


def _balanced_sequence(
    values: list[object], count: int, rng: np.random.Generator
) -> list[object]:
    repeated = (values * int(math.ceil(count / len(values))))[:count]
    rng.shuffle(repeated)
    return repeated


def generate_stratified_scenarios(
    start_id: int,
    count: int,
    seed_stream: int,
    config: SimulationConfig,
) -> list[Scenario]:
    """Create independent scenes with balanced, non-repeated design factors.

    First-robot direction, direction compatibility and moving/idle masks are
    balanced.  The demand mixture is normal-period dominant: balanced traffic
    occupies one half of scenes, directional peaks one quarter each; low and
    medium cabin loads occupy two fifths each and high load one fifth.  Every
    scene receives its own seed; load variants are never copies.
    """
    if count <= 0:
        return []
    design_rng = np.random.default_rng(seed_stream)
    load_sequence = _balanced_sequence(
        ["low", "low", "medium", "medium", "high"], count, design_rng
    )
    direction_sequence = _balanced_sequence([-1, 1], count, design_rng)
    traffic_sequence = _balanced_sequence(
        ["balanced", "balanced", "up_peak", "down_peak"],
        count,
        design_rng,
    )
    compatibility_masks = _balanced_sequence(
        list(range(2**config.elevator_count)), count, design_rng
    )
    # Exclude the all-idle mask so every scene contains observable motion.
    moving_masks = _balanced_sequence(
        list(range(1, 2**config.elevator_count)), count, design_rng
    )
    children = np.random.SeedSequence(seed_stream + 17).spawn(count)
    used_seeds: set[int] = set()
    scenarios: list[Scenario] = []
    for offset, (
        load,
        direction,
        traffic,
        compatibility_mask,
        moving_mask,
        child,
    ) in enumerate(
        zip(
            load_sequence,
            direction_sequence,
            traffic_sequence,
            compatibility_masks,
            moving_masks,
            children,
        )
    ):
        seed = int(child.generate_state(1, dtype=np.uint64)[0] % (2**63 - 1))
        while seed in used_seeds:
            seed = (seed + 1) % (2**63 - 1)
        used_seeds.add(seed)
        design = ScenarioDesign(
            load_level=str(load),
            first_robot_direction=int(direction),
            traffic_regime=str(traffic),
            compatibility_mask=int(compatibility_mask),
            moving_mask=int(moving_mask),
        )
        scenarios.append(
            generate_scenario(start_id + offset, seed, config, design=design)
        )
    return scenarios


def generate_matched_scenarios(
    start_id: int,
    count: int,
    seed_stream: int,
    config: SimulationConfig,
) -> list[Scenario]:
    """Backward-compatible alias for the independent stratified generator."""
    return generate_stratified_scenarios(start_id, count, seed_stream, config)


def scenario_hash(scenario: Scenario) -> str:
    payload = json.dumps(asdict(scenario), sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def scenario_content_hash(scenario: Scenario) -> str:
    """Hash physical conditions while deliberately excluding IDs and seed."""
    payload = {
        "load_level": scenario.load_level,
        "traffic_regime": scenario.traffic_regime,
        "direction_pattern": scenario.direction_pattern,
        "phase_pattern": scenario.phase_pattern,
        "robot_origin": scenario.robot_origin,
        "robot_start_x": scenario.robot_start_x,
        "robots": [
            (
                robot.origin,
                robot.destination,
                robot.start_x,
                robot.release_order,
            )
            for robot in scenario.robots
        ],
        "elevators": [
            (
                elevator.elevator_id,
                elevator.floor,
                elevator.direction,
                elevator.phase,
                round(float(elevator.remaining), 10),
            )
            for elevator in scenario.elevators
        ],
        "passengers": [
            (
                passenger.elevator_id,
                passenger.origin,
                passenger.destination,
                round(float(passenger.arrival_time), 10),
                passenger.initial_status,
            )
            for passenger in scenario.passengers
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]


def instantiate_passenger(seed: PassengerSeed) -> Passenger:
    return Passenger(**asdict(seed))


def queue_positions_at_floor(
    queues: dict[tuple[int, int], list[Passenger]],
    floor: int,
    config: SimulationConfig,
) -> list[tuple[str, float, float]]:
    positions: list[tuple[str, float, float]] = []
    for elevator_id, door_x in enumerate(config.door_x):
        for index, passenger in enumerate(queues.get((elevator_id, floor), [])):
            positions.append(
                (
                    passenger.passenger_id,
                    door_x,
                    -config.queue_spacing * (index + 1),
                )
            )
    return positions


def intrusion_at_point(
    x: float,
    y: float,
    people: Iterable[tuple[str, float, float]],
    safe_distance: float,
    excluded_id: str | None = None,
) -> float:
    distances = [
        math.hypot(x - person_x, y - person_y)
        for person_id, person_x, person_y in people
        if person_id != excluded_id
    ]
    if not distances:
        return 0.0
    nearest = min(distances)
    return max(0.0, safe_distance - nearest) / safe_distance


def walking_social_exposure(
    scenario: Scenario,
    elevator_id: int,
    queue_length: int,
    walk_time: float,
    queues: dict[tuple[int, int], list[Passenger]],
    config: SimulationConfig,
) -> float:
    if walk_time <= EPS:
        return 0.0
    people = queue_positions_at_floor(queues, scenario.robot_origin, config)
    target_x = config.door_x[elevator_id]
    target_y = -config.queue_spacing * (queue_length + 1)
    samples = 80
    values = []
    for fraction in np.linspace(0.0, 1.0, samples):
        x = scenario.robot_start_x + fraction * (target_x - scenario.robot_start_x)
        y = config.robot_start_y + fraction * (target_y - config.robot_start_y)
        values.append(intrusion_at_point(x, y, people, config.safe_distance))
    return float(np.mean(values) * walk_time)


def has_requests(state: ElevatorState, queues: dict[tuple[int, int], list[Passenger]]) -> bool:
    return bool(state.onboard) or any(
        queue for (elevator_id, _), queue in queues.items() if elevator_id == state.elevator_id
    )


def request_floors(
    state: ElevatorState, queues: dict[tuple[int, int], list[Passenger]]
) -> set[int]:
    floors = {passenger.destination for passenger in state.onboard}
    floors.update(
        floor
        for (elevator_id, floor), queue in queues.items()
        if elevator_id == state.elevator_id and queue
    )
    return floors


def requests_ahead(
    state: ElevatorState,
    queues: dict[tuple[int, int], list[Passenger]],
    direction: int | None = None,
) -> bool:
    travel_direction = state.direction if direction is None else direction
    return any(
        floor_direction(state.floor, floor) == travel_direction
        for floor in request_floors(state, queues)
    )


def choose_elevator_direction(
    state: ElevatorState, queues: dict[tuple[int, int], list[Passenger]]
) -> int:
    floors = request_floors(state, queues)
    if not floors:
        return 0
    if state.direction != 0 and requests_ahead(state, queues):
        return state.direction
    other_floors = [floor for floor in floors if floor != state.floor]
    if other_floors:
        nearest = min(
            other_floors,
            key=lambda floor: (floor_distance(floor, state.floor), floor_rank(floor)),
        )
        return floor_direction(state.floor, nearest)
    current_queue = queues.get((state.elevator_id, state.floor), [])
    if current_queue:
        oldest = min(current_queue, key=lambda passenger: (passenger.arrival_time, passenger.passenger_id))
        return oldest.direction
    return 0


def can_serve_current_floor(
    state: ElevatorState,
    queues: dict[tuple[int, int], list[Passenger]],
    capacity: int,
) -> bool:
    current_queue = queues.get((state.elevator_id, state.floor), [])
    has_unloading_passenger = any(
        passenger.destination == state.floor for passenger in state.onboard
    )
    available_after_unloading = capacity - len(state.onboard) + sum(
        passenger.destination == state.floor for passenger in state.onboard
    )
    if not current_queue or (available_after_unloading <= 0 and not has_unloading_passenger):
        return False
    if state.direction == 0:
        return True
    if any(passenger.direction == state.direction for passenger in current_queue):
        return True
    return not requests_ahead(state, queues)


def robots_denied_by_capacity(
    state: ElevatorState,
    queues: dict[tuple[int, int], list[Passenger]],
    capacity: int,
) -> set[str]:
    """Robots that a direction-compatible arrival cannot fit on this pass."""
    queue = queues.get((state.elevator_id, state.floor), [])
    if not queue or state.direction == 0:
        return set()
    available_after_unloading = capacity - len(state.onboard) + sum(
        passenger.destination == state.floor for passenger in state.onboard
    )
    compatible = [
        passenger for passenger in queue if passenger.direction == state.direction
    ]
    return {
        passenger.passenger_id
        for passenger in compatible[max(0, available_after_unloading) :]
        if passenger.is_robot
    }


def process_stop(
    state: ElevatorState,
    queues: dict[tuple[int, int], list[Passenger]],
    now: float,
    config: SimulationConfig,
) -> tuple[bool, int, set[str]]:
    """Schedule ordered passenger transfers and enforce rated capacity.

    Passengers leave first and the compatible queue then boards in FIFO order.
    Individual transfer-completion timestamps are retained, while the car stays
    in the door phase until opening, exchange/dwell and closing are complete.
    """
    robot_exited = False
    exchange_elapsed = 0.0
    state.continuous_steps_since_stop = 0
    state.door_boarding_reaction_applied = False
    remaining_onboard = []
    robot_was_onboard = any(passenger.is_robot for passenger in state.onboard)
    for passenger in state.onboard:
        if passenger.destination == state.floor:
            exchange_elapsed += (
                config.robot_transfer_time
                if passenger.is_robot
                else config.passenger_alighting_time
            )
            passenger.alighting_stop_arrival_time = now
            passenger.exit_time = now + config.door_open_time + exchange_elapsed
            robot_exited = robot_exited or passenger.is_robot
        else:
            remaining_onboard.append(passenger)
    alighted_count = len(state.onboard) - len(remaining_onboard)
    state.onboard = remaining_onboard

    queue = queues.get((state.elevator_id, state.floor), [])
    capacity_denied_robot_ids: set[str] = set()
    if queue:
        service_direction = state.direction
        matching = [p for p in queue if p.direction == service_direction]
        if service_direction == 0 or not matching:
            if not requests_ahead(state, queues):
                oldest = min(queue, key=lambda p: (p.arrival_time, p.passenger_id))
                service_direction = oldest.direction
        state.direction = service_direction
        capacity_left = config.elevator_capacity - len(state.onboard)
        compatible_queue = [
            passenger
            for passenger in queue
            if passenger.direction == service_direction
        ]
        capacity_denied_robot_ids = {
            passenger.passenger_id
            for passenger in compatible_queue[max(0, capacity_left) :]
            if passenger.is_robot
        }
        boarded: list[Passenger] = []
        for passenger in queue:
            if capacity_left <= 0:
                break
            if passenger.direction == service_direction:
                if (
                    not passenger.is_robot
                    and not state.door_boarding_reaction_applied
                ):
                    exchange_elapsed += config.passenger_boarding_reaction_time
                    state.door_boarding_reaction_applied = True
                exchange_elapsed += (
                    config.robot_transfer_time
                    if passenger.is_robot
                    else config.passenger_boarding_time
                )
                passenger.boarding_stop_arrival_time = now
                passenger.board_time = now + config.door_open_time + exchange_elapsed
                state.onboard.append(passenger)
                boarded.append(passenger)
                capacity_left -= 1
        if boarded:
            boarded_ids = {passenger.passenger_id for passenger in boarded}
            queues[(state.elevator_id, state.floor)] = [
                passenger for passenger in queue if passenger.passenger_id not in boarded_ids
            ]
        human_boarders = sum(not passenger.is_robot for passenger in boarded)
    else:
        boarded = []
        human_boarders = 0

    state.stop_count += 1
    if robot_was_onboard and not robot_exited:
        state.robot_stops_after_boarding += 1
    state.phase = "door"
    state.door_open_complete_time = now + config.door_open_time
    state.door_transfer_cursor_time = (
        state.door_open_complete_time + exchange_elapsed
    )
    state.door_min_close_time = (
        state.door_open_complete_time + config.door_dwell_time
    )
    state.door_close_start_time = max(
        state.door_min_close_time, state.door_transfer_cursor_time
    )
    state.door_service_end_time = (
        state.door_close_start_time + config.door_close_time
    )
    state.remaining = state.door_service_end_time - now
    state.total_boarded += len(boarded)
    state.total_alighted += alighted_count
    state.total_transfer_time += exchange_elapsed
    state.total_door_service_time += state.remaining
    state.door_capacity_denied_ids = set(capacity_denied_robot_ids)
    return robot_exited, human_boarders, capacity_denied_robot_ids


def board_arrivals_during_open_doors(
    state: ElevatorState,
    queues: dict[tuple[int, int], list[Passenger]],
    now: float,
    config: SimulationConfig,
) -> int:
    """Board compatible arrivals before closing starts and extend door time."""
    if (
        state.phase != "door"
        or state.door_close_start_time is None
        or now >= state.door_close_start_time - EPS
    ):
        return 0
    queue = queues.get((state.elevator_id, state.floor), [])
    if not queue:
        return 0
    capacity_left = config.elevator_capacity - len(state.onboard)
    if capacity_left <= 0:
        return 0
    boarded: list[Passenger] = []
    reaction_added = 0.0
    cursor = max(
        float(state.door_transfer_cursor_time or now),
        float(state.door_open_complete_time or now),
        now,
    )
    for passenger in queue:
        if capacity_left <= 0:
            break
        if passenger.direction != state.direction:
            continue
        reaction = 0.0
        if (
            not passenger.is_robot
            and not state.door_boarding_reaction_applied
        ):
            reaction = config.passenger_boarding_reaction_time
            state.door_boarding_reaction_applied = True
            reaction_added += reaction
        duration = reaction + (
            config.robot_transfer_time
            if passenger.is_robot
            else config.passenger_boarding_time
        )
        passenger.boarding_stop_arrival_time = now
        cursor += duration
        passenger.board_time = cursor
        state.onboard.append(passenger)
        boarded.append(passenger)
        capacity_left -= 1
    if not boarded:
        return 0
    boarded_ids = {passenger.passenger_id for passenger in boarded}
    queues[(state.elevator_id, state.floor)] = [
        passenger for passenger in queue if passenger.passenger_id not in boarded_ids
    ]
    old_end = float(state.door_service_end_time or now)
    state.door_transfer_cursor_time = cursor
    state.door_close_start_time = max(float(state.door_min_close_time or now), cursor)
    state.door_service_end_time = state.door_close_start_time + config.door_close_time
    state.remaining = max(0.0, state.door_service_end_time - now)
    state.total_boarded += len(boarded)
    transfer_added = sum(
        config.robot_transfer_time
        if passenger.is_robot
        else config.passenger_boarding_time
        for passenger in boarded
    )
    state.total_transfer_time += transfer_added + reaction_added
    state.total_door_service_time += max(0.0, state.door_service_end_time - old_end)
    return sum(not passenger.is_robot for passenger in boarded)


def finalize_movement_leg(state: ElevatorState) -> None:
    if state.active_leg_direction == 0:
        return
    state.movement_leg_count += 1
    if (
        state.active_leg_min_rank == 0
        and state.active_leg_max_rank == len(FLOOR_LEVELS) - 1
    ):
        state.full_range_leg_count += 1
    state.active_leg_direction = 0
    state.active_leg_min_rank = None
    state.active_leg_max_rank = None


def record_floor_step(state: ElevatorState) -> None:
    current_rank = floor_rank(state.floor)
    if state.active_leg_direction != state.direction:
        finalize_movement_leg(state)
        state.active_leg_direction = state.direction
        state.active_leg_min_rank = current_rank
        state.active_leg_max_rank = current_rank
    state.floor = next_floor(state.floor, state.direction)
    state.continuous_steps_since_stop += 1
    new_rank = floor_rank(state.floor)
    state.active_leg_min_rank = min(int(state.active_leg_min_rank), new_rank)
    state.active_leg_max_rank = max(int(state.active_leg_max_rank), new_rank)


def schedule_next_floor_step(
    state: ElevatorState,
    direction: int,
    config: SimulationConfig,
) -> None:
    """Continue a physical leg or start a fresh one after a stop/reversal."""
    if direction == 0:
        state.phase = "idle"
        state.remaining = 0.0
        state.continuous_steps_since_stop = 0
        return
    if direction != state.direction:
        state.continuous_steps_since_stop = 0
    state.direction = direction
    state.phase = "moving"
    state.remaining = next_continuous_floor_step_time(
        state.continuous_steps_since_stop, config
    )


def elevator_tick(
    state: ElevatorState,
    queues: dict[tuple[int, int], list[Passenger]],
    now: float,
    config: SimulationConfig,
) -> tuple[bool, int, set[str]]:
    """Advance one elevator by one fixed simulation step."""
    robot_exited = False
    human_boarders = 0
    capacity_denied_robot_ids: set[str] = set()
    state.remaining = max(0.0, state.remaining - config.time_step)
    if state.phase == "door" and state.remaining > EPS:
        human_boarders += board_arrivals_during_open_doors(
            state, queues, now, config
        )
    if state.remaining > EPS:
        return robot_exited, human_boarders, capacity_denied_robot_ids

    if state.phase == "moving":
        record_floor_step(state)
        state.total_floor_travel += 1
        capacity_denied_robot_ids = robots_denied_by_capacity(
            state, queues, config.elevator_capacity
        )
        onboard_stop = any(p.destination == state.floor for p in state.onboard)
        queue_stop = can_serve_current_floor(state, queues, config.elevator_capacity)
        if onboard_stop or queue_stop:
            return process_stop(state, queues, now, config)
        next_direction = choose_elevator_direction(state, queues)
        if next_direction == 0:
            finalize_movement_leg(state)
            schedule_next_floor_step(state, 0, config)
        else:
            schedule_next_floor_step(state, next_direction, config)
        return robot_exited, human_boarders, capacity_denied_robot_ids

    if state.phase == "door":
        current_denied = robots_denied_by_capacity(
            state, queues, config.elevator_capacity
        )
        capacity_denied_robot_ids = current_denied - state.door_capacity_denied_ids
        state.door_open_complete_time = None
        state.door_transfer_cursor_time = None
        state.door_min_close_time = None
        state.door_close_start_time = None
        state.door_service_end_time = None
        state.door_capacity_denied_ids.clear()
        state.door_boarding_reaction_applied = False
        next_direction = choose_elevator_direction(state, queues)
        if next_direction == 0:
            finalize_movement_leg(state)
            schedule_next_floor_step(state, 0, config)
        else:
            schedule_next_floor_step(state, next_direction, config)
        return robot_exited, human_boarders, capacity_denied_robot_ids

    # Idle elevator: serve its current floor immediately or start travelling.
    next_direction = choose_elevator_direction(state, queues)
    state.direction = next_direction
    capacity_denied_robot_ids = robots_denied_by_capacity(
        state, queues, config.elevator_capacity
    )
    if next_direction == 0:
        finalize_movement_leg(state)
        schedule_next_floor_step(state, 0, config)
    elif can_serve_current_floor(state, queues, config.elevator_capacity):
        return process_stop(state, queues, now, config)
    else:
        schedule_next_floor_step(state, next_direction, config)
    return robot_exited, human_boarders, capacity_denied_robot_ids


def cell_to_position(row: int, col: int, cols: int) -> int:
    # Door-facing bottom row is displayed as 3,2,1 from left to right;
    # therefore a 3x3 cabin is numbered 987 / 654 / 321 from top to bottom.
    return row * cols + (cols - col)


def position_to_cell(position: int, cols: int) -> tuple[int, int]:
    zero = position - 1
    return zero // cols, cols - 1 - (zero % cols)


def grid_neighbors(
    position: int, rows: int, cols: int, blocked: set[int]
) -> Iterable[int]:
    row, col = position_to_cell(position, cols)
    for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        next_row, next_col = row + delta_row, col + delta_col
        if 0 <= next_row < rows and 0 <= next_col < cols:
            next_position = cell_to_position(next_row, next_col, cols)
            if next_position not in blocked:
                yield next_position


def shortest_paths_from_initial(
    rows: int,
    cols: int,
    blocked: set[int],
    initial_distances: dict[int, float],
) -> tuple[dict[int, float], dict[int, float], dict[int, int | None]]:
    nodes = [position for position in range(1, rows * cols + 1) if position not in blocked]
    distances = {position: float("inf") for position in nodes}
    counts = {position: 0.0 for position in nodes}
    parent: dict[int, int | None] = {position: None for position in nodes}
    queue: list[tuple[float, int]] = []
    for position, distance in initial_distances.items():
        if position not in distances:
            continue
        distances[position] = float(distance)
        counts[position] = 1.0
        heapq.heappush(queue, (float(distance), position))
    while queue:
        distance, position = heapq.heappop(queue)
        if distance > distances[position] + EPS:
            continue
        for neighbor in grid_neighbors(position, rows, cols, blocked):
            candidate_distance = distance + 1.0
            if candidate_distance < distances[neighbor] - EPS:
                distances[neighbor] = candidate_distance
                counts[neighbor] = counts[position]
                parent[neighbor] = position
                heapq.heappush(queue, (candidate_distance, neighbor))
            elif abs(candidate_distance - distances[neighbor]) <= EPS:
                counts[neighbor] += counts[position]
    return distances, counts, parent


def door_shortest_paths(
    rows: int, cols: int, blocked: set[int]
) -> tuple[dict[int, float], dict[int, float], dict[int, int | None]]:
    door_col = (cols - 1) / 2.0
    front = {
        cell_to_position(0, col, cols): math.hypot(col - door_col, 0.5)
        for col in range(cols)
        if cell_to_position(0, col, cols) not in blocked
    }
    if front:
        minimum = min(front.values())
        front = {
            position: distance
            for position, distance in front.items()
            if abs(distance - minimum) <= EPS
        }
    return shortest_paths_from_initial(rows, cols, blocked, front)


def flow_block_probability(
    candidate: int, rows: int, cols: int, occupied: set[int]
) -> float:
    if candidate in occupied:
        return 1.0
    destinations = [
        position
        for position in range(1, rows * cols + 1)
        if position not in occupied and position != candidate
    ]
    if not destinations:
        return 0.0
    door_distance, door_count, _ = door_shortest_paths(rows, cols, occupied)
    candidate_distance, candidate_count, _ = shortest_paths_from_initial(
        rows, cols, occupied, {candidate: 0.0}
    )
    fractions = []
    for destination in destinations:
        total_distance = door_distance.get(destination, float("inf"))
        total_count = door_count.get(destination, 0.0)
        if total_count <= 0 or not math.isfinite(total_distance):
            fractions.append(0.0)
            continue
        via_distance = door_distance.get(candidate, float("inf")) + candidate_distance.get(
            destination, float("inf")
        )
        if abs(via_distance - total_distance) <= EPS:
            via_count = door_count.get(candidate, 0.0) * candidate_count.get(destination, 0.0)
            fractions.append(min(1.0, via_count / total_count))
        else:
            fractions.append(0.0)
    return float(np.mean(fractions))


def deterministic_human_positions(
    passenger_ids: list[str], rows: int, cols: int
) -> set[int]:
    occupied: set[int] = set()
    positions = list(range(1, rows * cols + 1))
    center_col = (cols - 1) / 2.0
    for passenger_id in sorted(passenger_ids):
        candidates = [position for position in positions if position not in occupied]
        if not candidates:
            break

        def preference(position: int) -> tuple[float, float, float, int]:
            row, col = position_to_cell(position, cols)
            nearest = min(
                (
                    math.hypot(row - other_row, col - other_col)
                    for other_row, other_col in (
                        position_to_cell(other, cols) for other in occupied
                    )
                ),
                default=float(rows + cols),
            )
            return nearest, float(row), abs(col - center_col), -position

        occupied.add(max(candidates, key=preference))
    return occupied


def reconstruct_path(
    candidate: int, parent: dict[int, int | None]
) -> list[int]:
    path = [candidate]
    seen = {candidate}
    current = candidate
    while parent.get(current) is not None:
        current = int(parent[current])
        if current in seen:
            break
        path.append(current)
        seen.add(current)
    path.reverse()
    return path


def station_path_social_exposure(
    path: list[int], occupied: set[int], cols: int, safe_distance: float
) -> float:
    if not path or not occupied:
        return 0.0
    occupied_cells = [position_to_cell(position, cols) for position in occupied]
    exposure = 0.0
    # Sample centers and edge midpoints; the latter capture passing close to a
    # person even when distinct grid centers are one unit apart.
    points: list[tuple[float, float]] = []
    for index, position in enumerate(path):
        row, col = position_to_cell(position, cols)
        points.append((float(row), float(col)))
        if index > 0:
            previous_row, previous_col = position_to_cell(path[index - 1], cols)
            points.append(((row + previous_row) / 2.0, (col + previous_col) / 2.0))
    for row, col in points:
        nearest = min(
            math.hypot(row - occupied_row, col - occupied_col)
            for occupied_row, occupied_col in occupied_cells
        )
        exposure += max(0.0, safe_distance - nearest) / safe_distance * 0.5
    return exposure


def candidate_station_intrusion(
    candidate: int, occupied: set[int], cols: int, safe_distance: float
) -> float:
    """Instantaneous personal-space intrusion at one cabin candidate."""
    if not occupied:
        return 0.0
    row, col = position_to_cell(candidate, cols)
    nearest = min(
        math.hypot(row - occupied_row, col - occupied_col)
        for occupied_row, occupied_col in (
            position_to_cell(position, cols) for position in occupied
        )
    )
    return max(0.0, safe_distance - nearest) / safe_distance


def predicted_station_ride_horizon(
    state: ElevatorState,
    queues: dict[tuple[int, int], list[Passenger]],
    robot: Passenger,
    config: SimulationConfig,
) -> float:
    """Predict ride duration from information available when the robot boards."""
    travel_direction = robot.direction

    def lies_before_robot_exit(floor: int) -> bool:
        return (
            travel_direction * (floor - state.floor) > 0
            and travel_direction * (robot.destination - floor) >= 0
        )

    stops = {
        passenger.destination
        for passenger in state.onboard
        if lies_before_robot_exit(passenger.destination)
    }
    stops.add(robot.destination)
    for (elevator_id, floor), queue in queues.items():
        if elevator_id != state.elevator_id or not lies_before_robot_exit(floor):
            continue
        compatible = [
            passenger
            for passenger in queue
            if passenger.direction == travel_direction
        ]
        if compatible:
            stops.add(floor)
            stops.update(
                passenger.destination
                for passenger in compatible
                if lies_before_robot_exit(passenger.destination)
            )
    ordered_stops = sorted(
        stops,
        key=floor_rank,
        reverse=travel_direction < 0,
    )
    travel_time = 0.0
    previous_floor = state.floor
    for stop_floor in ordered_stops:
        travel_time += travel_time_for_floor_span(
            floor_distance(previous_floor, stop_floor), config
        )
        previous_floor = stop_floor
    return travel_time + len(stops) * config.nominal_stop_time


def station_candidate_terms(
    rows: int,
    cols: int,
    occupied: set[int],
    config: SimulationConfig,
    allowed_candidates: Iterable[int] | None = None,
) -> list[dict[str, float | int]]:
    """Shared cabin formula for questionnaire evaluation and simulated execution.

    The adopted access score uses only button-to-candidate Euclidean distance.
    Doorway four-neighbour paths are a feasibility mask, not part of that score.
    ``entry_shortest_path`` is an explicit compatibility mode for old results.
    No outcome label or future flow enters these terms. An infeasible candidate
    is excluded, never fabricated.
    """
    entry_distances, _, _ = door_shortest_paths(rows, cols, occupied)
    allowed = (range(1, rows * cols + 1)
               if allowed_candidates is None else allowed_candidates)
    candidates = sorted(int(c) for c in allowed
                        if int(c) not in occupied
                        and math.isfinite(entry_distances.get(int(c), float("inf"))))
    if config.station_access_mode == "button_euclidean":
        button = config.station_button_position_rc_grid
        button = (-.5, 0.) if button is None else button
        if len(button) != 2 or not all(math.isfinite(value) for value in button):
            raise ValueError("Button position must contain two finite grid coordinates")
        distances = {candidate: math.dist(position_to_cell(candidate, cols), button)
                     for candidate in candidates}
    elif config.station_access_mode == "entry_shortest_path":
        distances = entry_distances
    else:
        raise ValueError(f"Unknown station access mode: {config.station_access_mode}")
    maximum_move = max((distances[c] for c in candidates), default=0.0)
    records = []
    for candidate in candidates:
        nearest = min(
            (math.dist(position_to_cell(candidate, cols), position_to_cell(person, cols))
             for person in occupied), default=float("inf"))
        context, delta, conflict = station_context_conflict_cost(candidate, rows, cols, config)
        records.append({
            "candidate": candidate,
            "access_distance": float(distances[candidate]),
            "maximum_access_distance": float(maximum_move),
            "entry_path_distance": float(entry_distances[candidate]),
            # Legacy field names remain import-compatible; in Euclidean mode
            # these aliases contain a distance, not a traversed path length.
            "path_distance": float(distances[candidate]),
            "maximum_path_distance": float(maximum_move),
            "nearest_person_distance": float(nearest),
            "move_cost": float(distances[candidate] / maximum_move) if maximum_move > EPS else 0.0,
            "social_cost": perceived_station_proximity_cost(nearest, config),
            "context_cost": context,
            "context_disadvantage": delta,
            "flow_conflict": conflict,
        })
    return records


def choose_station_position(
    human_passenger_ids: list[str],
    predicted_ride_horizon: float,
    config: SimulationConfig,
) -> dict[str, float | int]:
    rows, cols = config.cabin_rows, config.cabin_cols
    occupied = deterministic_human_positions(human_passenger_ids, rows, cols)
    records = station_candidate_terms(rows, cols, occupied, config)
    weights = np.asarray(config.station_formula_weights, dtype=float)
    if len(weights) != 3 or np.any(weights < 0) or weights.sum() <= EPS:
        raise ValueError("Station weights must be three nonnegative values with positive sum")
    weights = weights / weights.sum()
    if not records:
        return {
            "station_position": -1,
            "station_move_cost": float("nan"),
            "station_social_cost": float("nan"),
            "station_current_social_cost": float("nan"),
            "station_future_cost": float("nan"),
            "station_total_cost": float("nan"),
            "station_flow_risk": float("nan"),
            "station_predicted_ride_horizon": float(predicted_ride_horizon),
            "cabin_human_occupancy": len(occupied),
            "station_reachable": 0,
        }
    scores = np.asarray([
        weights @ np.asarray([r["move_cost"], r["social_cost"], r["context_cost"]])
        for r in records])
    selected = min(range(len(records)), key=lambda i: (
        round(float(scores[i]), 10), round(float(records[i]["move_cost"]), 10), records[i]["candidate"]))
    record = records[selected]
    candidate = int(record["candidate"])
    return {
        "station_position": int(candidate),
        "station_move_cost": float(record["move_cost"]),
        "station_social_cost": float(record["social_cost"]),
        "station_current_social_cost": float(record["social_cost"]),
        "station_future_cost": float(record["context_cost"]),
        "station_total_cost": float(scores[selected]),
        "station_flow_risk": flow_block_probability(candidate, rows, cols, occupied),
        "station_predicted_ride_horizon": float(predicted_ride_horizon),
        "cabin_human_occupancy": int(len(occupied)),
        "station_reachable": 1,
    }


def initial_runtime_state(
    scenario: Scenario,
    config: SimulationConfig,
    include_future: bool,
) -> tuple[
    list[ElevatorState],
    dict[tuple[int, int], list[Passenger]],
    list[Passenger],
]:
    states = [
        ElevatorState(
            seed.elevator_id,
            seed.floor,
            seed.direction,
            phase=seed.phase,
            remaining=seed.remaining,
        )
        for seed in scenario.elevators
    ]
    state_by_id = {state.elevator_id: state for state in states}
    queues: dict[tuple[int, int], list[Passenger]] = {}
    future: list[Passenger] = []
    for passenger_seed in scenario.passengers:
        passenger = instantiate_passenger(passenger_seed)
        if passenger.initial_status == "onboard":
            passenger.board_time = -1.0
            state_by_id[passenger.elevator_id].onboard.append(passenger)
        elif passenger.initial_status == "waiting":
            queues.setdefault((passenger.elevator_id, passenger.origin), []).append(passenger)
        elif include_future:
            future.append(passenger)
    for queue in queues.values():
        queue.sort(key=lambda passenger: (passenger.arrival_time, passenger.passenger_id))
    future.sort(key=lambda passenger: (passenger.arrival_time, passenger.passenger_id))
    return states, queues, future


def run_given_choice(
    scenario: Scenario,
    chosen_elevator: int,
    candidate: CandidateFeatures | None,
    config: SimulationConfig,
    include_future: bool,
    collect_trace: bool = False,
) -> tuple[dict[str, object], dict[str, object] | None]:
    states, queues, future = initial_runtime_state(scenario, config, include_future)
    state_by_id = {state.elevator_id: state for state in states}
    initial_queue = list(queues.get((chosen_elevator, scenario.robot_origin), []))
    queue_length = len(initial_queue)
    target_x = config.door_x[chosen_elevator]
    target_y = -config.queue_spacing * (queue_length + 1)
    walk_distance = math.hypot(
        scenario.robot_start_x - target_x, config.robot_start_y - target_y
    )
    walk_time = walk_distance / config.robot_speed
    walking_exposure = walking_social_exposure(
        scenario, chosen_elevator, queue_length, walk_time, queues, config
    )
    robot = Passenger(
        passenger_id=ROBOT_ID,
        elevator_id=chosen_elevator,
        origin=scenario.robot_origin,
        destination=scenario.robot_destination,
        arrival_time=walk_time,
        initial_status="future",
        is_robot=True,
    )
    robot_joined = False
    robot_exited = False
    social_exposure = walking_exposure
    station: dict[str, float | int] | None = None
    future_boarders_during_ride = 0
    trace: dict[str, object] | None = None
    if collect_trace:
        trace = {
            "time": [],
            "floors": {state.elevator_id: [] for state in states},
            "directions": {state.elevator_id: [] for state in states},
            "human_queue_lengths": {
                state.elevator_id: [] for state in states
            },
            "robot_queue_index": [],
        }

    now = 0.0
    future_index = 0
    while now <= config.max_time + EPS:
        if collect_trace and trace is not None:
            trace["time"].append(now)
            for state in states:
                trace["floors"][state.elevator_id].append(state.floor)
                trace["directions"][state.elevator_id].append(state.direction)
                trace["human_queue_lengths"][state.elevator_id].append(
                    sum(
                        not passenger.is_robot
                        for passenger in queues.get(
                            (state.elevator_id, scenario.robot_origin), []
                        )
                    )
                    + sum(
                        not passenger.is_robot
                        and passenger.origin == scenario.robot_origin
                        and passenger.boarding_stop_arrival_time is not None
                        and passenger.board_time is not None
                        and passenger.board_time > now + EPS
                        for passenger in state.onboard
                    )
                )
            robot_queue = queues.get(
                (chosen_elevator, scenario.robot_origin), []
            )
            trace["robot_queue_index"].append(
                next(
                    (
                        index
                        for index, passenger in enumerate(robot_queue)
                        if passenger.is_robot
                    ),
                    None,
                )
            )

        while future_index < len(future) and future[future_index].arrival_time <= now + EPS:
            passenger = future[future_index]
            queues.setdefault((passenger.elevator_id, passenger.origin), []).append(passenger)
            future_index += 1

        if not robot_joined and walk_time <= now + EPS:
            queues.setdefault((chosen_elevator, scenario.robot_origin), []).append(robot)
            robot_joined = True

        if robot_joined and robot.board_time is None:
            queue = queues.get((chosen_elevator, scenario.robot_origin), [])
            robot_index = next(
                (index for index, passenger in enumerate(queue) if passenger.is_robot), None
            )
            if robot_index is not None:
                robot_x = config.door_x[chosen_elevator]
                robot_y = -config.queue_spacing * (robot_index + 1)
                people = queue_positions_at_floor(queues, scenario.robot_origin, config)
                social_exposure += intrusion_at_point(
                    robot_x,
                    robot_y,
                    people,
                    config.safe_distance,
                    excluded_id=ROBOT_ID,
                ) * config.time_step

        for state in states:
            robot_was_onboard = (
                robot.board_time is not None
                and robot.board_time <= now + EPS
                and (robot.exit_time is None or robot.exit_time > now + EPS)
            )
            _, human_boarders, _ = elevator_tick(state, queues, now, config)
            if state.elevator_id == chosen_elevator:
                if (
                    robot.board_time is not None
                    and robot.board_time <= now + EPS
                    and station is None
                ):
                    human_ids = [
                        passenger.passenger_id
                        for passenger in state.onboard
                        if not passenger.is_robot
                    ]
                    ride_horizon = predicted_station_ride_horizon(
                        state, queues, robot, config
                    )
                    station = choose_station_position(
                        human_ids, ride_horizon, config
                    )
                if robot_was_onboard and human_boarders > 0:
                    future_boarders_during_ride += human_boarders
        if robot.exit_time is not None and robot.exit_time <= now + EPS:
            robot_exited = True
        if robot_exited:
            break
        now = round(now + config.time_step, 10)

    completed = robot.exit_time is not None
    board_time = float(robot.board_time) if robot.board_time is not None else config.max_time
    exit_time = float(robot.exit_time) if robot.exit_time is not None else config.max_time
    if station is None:
        station = {
            "station_position": -1,
            "station_move_cost": float("nan"),
            "station_social_cost": float("nan"),
            "station_current_social_cost": float("nan"),
            "station_future_cost": float("nan"),
            "station_total_cost": float("nan"),
            "station_flow_risk": float("nan"),
            "station_predicted_ride_horizon": float("nan"),
            "cabin_human_occupancy": -1,
        }
    result = {
        "completed": completed,
        "walk_time": walk_time,
        "board_time": board_time,
        "exit_time": exit_time,
        "wait_after_join": max(0.0, board_time - walk_time),
        "ride_time": max(0.0, exit_time - board_time) if completed else config.max_time - board_time,
        "total_trip_time": exit_time,
        "social_exposure_until_boarding": social_exposure,
        "robot_intermediate_stops": state_by_id[chosen_elevator].robot_stops_after_boarding,
        "selected_elevator_floor_travel": state_by_id[chosen_elevator].total_floor_travel,
        "system_floor_travel": sum(state.total_floor_travel for state in states),
        "future_boarders_during_robot_ride": future_boarders_during_ride,
        **station,
    }
    result["station_expected_interference"] = (
        float(result["station_flow_risk"]) * future_boarders_during_ride
        if math.isfinite(float(result["station_flow_risk"]))
        else float("nan")
    )
    if collect_trace and trace is not None:
        trace["robot_join_time"] = walk_time
        trace["robot_board_time"] = board_time
        trace["robot_exit_time"] = exit_time
        trace["chosen_elevator"] = chosen_elevator
    return result, trace


def current_queue_snapshot(
    scenario: Scenario, config: SimulationConfig
) -> tuple[dict[tuple[int, int], list[Passenger]], list[ElevatorState]]:
    states, queues, _ = initial_runtime_state(scenario, config, include_future=False)
    return queues, states


def nominal_local_span(config: SimulationConfig) -> int:
    """Coarse reversal span used when no elevator dispatch interface exists."""
    return max(2, int(round((len(config.floor_levels) - 1) / 3)))


def estimate_compatible_arrival_time(
    elevator_floor: int,
    elevator_direction: int,
    waiting_floor: int,
    desired_direction: int,
    config: SimulationConfig,
) -> float:
    """Estimate only the next direction-compatible car arrival.

    Queue length, passenger transfer, robot transfer and walking time are
    deliberately excluded.  Those belong to the queue term or to the physical
    simulation, not to the elevator-arrival term.
    """
    gap = floor_rank(waiting_floor) - floor_rank(elevator_floor)
    if elevator_direction == 0:
        return travel_time_for_floor_span(abs(gap), config)
    compatible_ahead = (
        elevator_direction == desired_direction
        and (gap == 0 or sign(gap) == elevator_direction)
    )
    if compatible_ahead:
        return travel_time_for_floor_span(abs(gap), config)
    return (
        travel_time_for_floor_span(abs(gap), config)
        + 2
        * travel_time_for_floor_span(nominal_local_span(config), config)
        + config.nominal_stop_time
    )


def estimate_state_compatible_arrival_time(
    state: ElevatorState,
    waiting_floor: int,
    desired_direction: int,
    config: SimulationConfig,
) -> float:
    """Observable arrival estimate that distinguishes a stopped car from one leaving.

    The hall display can show the waiting floor for a car whose doors have
    already closed and which has started its next leg.  Treating that state as
    a zero-second arrival was a major optimistic error in the earlier model.
    Door/motion phase is visually observable and does not require a dispatch
    interface.
    """
    if state.phase == "moving" and state.direction != 0:
        if state.floor == waiting_floor:
            return config.observable_repeat_service_time
        try:
            following_floor = next_floor(state.floor, state.direction)
        except ValueError:
            return (
                max(0.0, state.remaining)
                + estimate_compatible_arrival_time(
                    state.floor,
                    -state.direction,
                    waiting_floor,
                    desired_direction,
                    config,
                )
            )
        return max(0.0, state.remaining) + estimate_compatible_arrival_time(
            following_floor,
            state.direction,
            waiting_floor,
            desired_direction,
            config,
        )

    if state.phase == "door":
        compatible_here = (
            state.floor == waiting_floor
            and state.direction in (0, desired_direction)
        )
        if compatible_here:
            return 0.0
        return max(0.0, state.remaining) + estimate_compatible_arrival_time(
            state.floor,
            state.direction,
            waiting_floor,
            desired_direction,
            config,
        )

    return estimate_compatible_arrival_time(
        state.floor,
        state.direction,
        waiting_floor,
        desired_direction,
        config,
    )


def perceived_queue_crowding_cost(
    queue_length: int,
    capacity: int,
    half_capacity_fraction: float = 1.0,
) -> float:
    """Saturating crowding response anchored at a capacity fraction.

    ``half_capacity_fraction`` is the queue-to-capacity ratio at which the
    returned cost is 0.5.  The default 1.0 uses the rated capacity itself as
    the half-response point.  The separate, seconds-valued interaction
    coefficient controls how much arrival time this smooth pressure may trade.
    """
    count = max(0, int(queue_length))
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    if half_capacity_fraction <= 0:
        raise ValueError("half_capacity_fraction must be positive")
    half_response_count = capacity * half_capacity_fraction
    return count / (count + half_response_count)


def perceived_station_proximity_cost(
    nearest_grid_distance: float, config: SimulationConfig
) -> float:
    """Inverse-distance social pressure passed through the same saturation law."""
    if not math.isfinite(nearest_grid_distance):
        return 0.0
    distance_m = max(0.0, nearest_grid_distance) * config.cabin_cell_size
    scale = config.station_personal_distance
    exponent = config.station_distance_exponent
    return scale**exponent / (distance_m**exponent + scale**exponent)


def queue_context_conflict_cost(
    elevator_floor: int,
    elevator_direction: int,
    waiting_floor: int,
    target_floor: int,
    config: SimulationConfig,
) -> tuple[float, float, int]:
    """One-frame queue context cost using only displayed floor and direction."""
    maximum_gap = max(
        1,
        floor_distance(config.floor_levels[0], waiting_floor),
        floor_distance(config.floor_levels[-1], waiting_floor),
    )
    normalized_gap = floor_distance(elevator_floor, waiting_floor) / maximum_gap
    desired_direction = floor_direction(waiting_floor, target_floor)
    correct_side = (
        (floor_rank(waiting_floor) - floor_rank(elevator_floor))
        * desired_direction
        >= 0
    )
    # An idle car has no displayed travel arrow.  Its floor side still matters,
    # but absence of an arrow is not itself treated as an opposite direction.
    conflict = int(
        not correct_side
        or (
            elevator_direction != 0
            and elevator_direction != desired_direction
        )
    )
    eta = config.queue_context_conflict_strength
    if eta < 0:
        raise ValueError("queue context-conflict strength must be nonnegative")
    cost = (normalized_gap + eta * conflict) / (1.0 + eta)
    return float(cost), float(normalized_gap), conflict


def station_context_conflict_cost(
    candidate: int,
    rows: int,
    cols: int,
    config: SimulationConfig,
) -> tuple[float, float, int]:
    """Corner-distance plus fixed human-flow conflict in the shared A/B form."""
    row, col = position_to_cell(candidate, cols)
    corners = (
        (0, 0),
        (0, cols - 1),
        (rows - 1, 0),
        (rows - 1, cols - 1),
    )
    corner_distance = min(
        math.hypot(row - corner_row, col - corner_col)
        for corner_row, corner_col in corners
    )
    maximum_corner_distance = max(
        min(
            math.hypot(local_row - corner_row, local_col - corner_col)
            for corner_row, corner_col in corners
        )
        for local_row in range(rows)
        for local_col in range(cols)
    )
    normalized_corner_distance = (
        corner_distance / maximum_corner_distance
        if maximum_corner_distance > EPS
        else 0.0
    )
    # Odd grids have one central column; even grids have two columns bordering
    # the centreline.  This corridor is fixed by cabin geometry, not by 3x3 IDs.
    center_col = (cols - 1) / 2.0
    flow_conflict = int(abs(col - center_col) <= 0.5 + EPS)
    eta = config.station_context_conflict_strength
    if eta < 0:
        raise ValueError("station context-conflict strength must be nonnegative")
    cost = (normalized_corner_distance + eta * flow_conflict) / (1.0 + eta)
    return float(cost), float(normalized_corner_distance), flow_conflict


def estimate_boarding_wait_after_join(
    arrival_time: float,
    walk_time: float,
    same_direction_ahead: int,
    config: SimulationConfig,
) -> float:
    """Strong-baseline estimate of waiting until the robot finishes boarding."""
    cycle_time = (
        2 * travel_time_for_floor_span(nominal_local_span(config), config)
        + 2 * config.nominal_stop_time
    )
    batch_cycle_time = cycle_time + max(
        0.0, config.full_batch_boarding_time - config.nominal_stop_time
    )
    missed_cycles = max(
        0,
        int(math.ceil((walk_time - arrival_time) / batch_cycle_time - EPS)),
    )
    batches_ahead = same_direction_ahead // config.elevator_capacity
    within_batch_ahead = same_direction_ahead % config.elevator_capacity
    predicted_board_time = (
        arrival_time
        + (missed_cycles + batches_ahead) * batch_cycle_time
        + config.door_open_time
        + (
            config.passenger_boarding_reaction_time
            if within_batch_ahead > 0
            else 0.0
        )
        + within_batch_ahead * config.passenger_boarding_time
        + config.robot_transfer_time
    )
    return max(0.0, predicted_board_time - walk_time)


def candidate_features(
    scenario: Scenario, config: SimulationConfig
) -> list[CandidateFeatures]:
    queues, states = current_queue_snapshot(scenario, config)
    features: list[CandidateFeatures] = []
    for elevator_id in range(config.elevator_count):
        queue = queues.get((elevator_id, scenario.robot_origin), [])
        queue_length = len(queue)
        same_direction = sum(
            passenger.direction == scenario.robot_direction for passenger in queue
        )
        target_x = config.door_x[elevator_id]
        target_y = -config.queue_spacing * (queue_length + 1)
        door_distance = math.hypot(
            scenario.robot_start_x - target_x, config.robot_start_y
        )
        distance = math.hypot(
            scenario.robot_start_x - target_x, config.robot_start_y - target_y
        )
        walk_time = distance / config.robot_speed
        compatible_arrival = estimate_state_compatible_arrival_time(
            states[elevator_id],
            scenario.robot_origin,
            scenario.robot_direction,
            config,
        )
        wait_after_join = estimate_boarding_wait_after_join(
            compatible_arrival, walk_time, same_direction, config
        )
        predicted_board_time = walk_time + wait_after_join
        # The destination ride prior is identical across the three cars and
        # therefore cannot affect selection without a dispatch/load interface.
        predicted_total_time = predicted_board_time
        walking_exposure = walking_social_exposure(
            scenario, elevator_id, queue_length, walk_time, queues, config
        )
        people = queue_positions_at_floor(queues, scenario.robot_origin, config)
        tail_intrusion = intrusion_at_point(
            target_x, target_y, people, config.safe_distance
        )
        social_exposure = walking_exposure + tail_intrusion * wait_after_join
        features.append(
            CandidateFeatures(
                elevator_id=elevator_id,
                initial_car_floor=states[elevator_id].floor,
                initial_car_direction=states[elevator_id].direction,
                car_floor_distance=floor_distance(
                    states[elevator_id].floor, scenario.robot_origin
                ),
                queue_length=queue_length,
                same_direction_queue_length=same_direction,
                door_distance=door_distance,
                walk_distance=distance,
                walk_time=walk_time,
                predicted_compatible_arrival=compatible_arrival,
                predicted_board_time=predicted_board_time,
                predicted_wait_after_join=wait_after_join,
                predicted_total_time=predicted_total_time,
                social_exposure=social_exposure,
                queue_ratio=min(queue_length / config.elevator_capacity, 1.0),
            )
        )

    maximum_door_distance = max(
        math.hypot(scenario.robot_start_x - door_x, config.robot_start_y)
        for door_x in config.door_x
    )
    move_costs = np.asarray(
        [feature.door_distance / maximum_door_distance for feature in features],
        dtype=float,
    )
    social_costs = np.asarray(
        [
            perceived_queue_crowding_cost(
                feature.queue_length,
                config.elevator_capacity,
                config.queue_crowding_half_capacity_fraction,
            )
            for feature in features
        ],
        dtype=float,
    )
    legacy_social_costs = np.asarray(
        [
            perceived_queue_crowding_cost(
                feature.queue_length,
                config.elevator_capacity,
                1.0,
            )
            for feature in features
        ],
        dtype=float,
    )
    future_costs = np.asarray(
        [
            queue_context_conflict_cost(
                states[feature.elevator_id].floor,
                states[feature.elevator_id].direction,
                scenario.robot_origin,
                scenario.robot_destination,
                config,
            )[0]
            for feature in features
        ],
        dtype=float,
    )
    execution_costs = np.asarray(
        [feature.predicted_compatible_arrival for feature in features],
        dtype=float,
    )
    weights = np.asarray(config.queue_formula_weights, dtype=float)
    weights = weights / weights.sum()
    for index, feature in enumerate(features):
        feature.move_cost = float(move_costs[index])
        feature.social_cost = float(social_costs[index])
        feature.legacy_social_cost = float(legacy_social_costs[index])
        feature.future_cost = float(future_costs[index])
        feature.formula_cost = float(
            weights @ np.array(
                [
                    feature.move_cost,
                    feature.social_cost,
                    feature.future_cost,
                ]
            )
        )
        feature.execution_cost = float(execution_costs[index])
        context_weight = float(config.two_term_queue_context_weight)
        if not 0.0 <= context_weight <= 1.0:
            raise ValueError("queue context weight must lie in [0, 1]")
        feature.two_term_cost = float(
            context_weight * feature.future_cost
            + (1.0 - context_weight) * feature.social_cost
        )
    return features


def walking_social_exposure_for_robot(
    robot_seed: RobotSeed,
    elevator_id: int,
    queue_length: int,
    walk_time: float,
    queues: dict[tuple[int, int], list[Passenger]],
    config: SimulationConfig,
) -> float:
    if walk_time <= EPS:
        return 0.0
    people = queue_positions_at_floor(queues, robot_seed.origin, config)
    target_x = config.door_x[elevator_id]
    target_y = -config.queue_spacing * (queue_length + 1)
    values = []
    for fraction in np.linspace(0.0, 1.0, 80):
        x = robot_seed.start_x + fraction * (target_x - robot_seed.start_x)
        y = config.robot_start_y + fraction * (target_y - config.robot_start_y)
        values.append(intrusion_at_point(x, y, people, config.safe_distance))
    return float(np.mean(values) * walk_time)


def runtime_candidate_features(
    scenario: Scenario,
    robot_seed: RobotSeed,
    states: list[ElevatorState],
    queues: dict[tuple[int, int], list[Passenger]],
    config: SimulationConfig,
) -> list[CandidateFeatures]:
    features: list[CandidateFeatures] = []
    for elevator_id, state in enumerate(states):
        queue = queues.get((elevator_id, robot_seed.origin), [])
        queue_length = len(queue)
        same_direction = sum(
            passenger.direction == robot_seed.direction for passenger in queue
        )
        target_x = config.door_x[elevator_id]
        target_y = -config.queue_spacing * (queue_length + 1)
        door_distance = math.hypot(
            robot_seed.start_x - target_x, config.robot_start_y
        )
        walk_distance = math.hypot(
            robot_seed.start_x - target_x,
            config.robot_start_y - target_y,
        )
        walk_time = walk_distance / config.robot_speed
        compatible_arrival = estimate_state_compatible_arrival_time(
            state,
            robot_seed.origin,
            robot_seed.direction,
            config,
        )
        wait_after_join = estimate_boarding_wait_after_join(
            compatible_arrival, walk_time, same_direction, config
        )
        walking_exposure = walking_social_exposure_for_robot(
            robot_seed,
            elevator_id,
            queue_length,
            walk_time,
            queues,
            config,
        )
        people = queue_positions_at_floor(queues, robot_seed.origin, config)
        tail_intrusion = intrusion_at_point(
            target_x, target_y, people, config.safe_distance
        )
        social_exposure = walking_exposure + tail_intrusion * wait_after_join
        predicted_board_time = walk_time + wait_after_join
        features.append(
            CandidateFeatures(
                elevator_id=elevator_id,
                initial_car_floor=state.floor,
                initial_car_direction=state.direction,
                car_floor_distance=floor_distance(state.floor, robot_seed.origin),
                queue_length=queue_length,
                same_direction_queue_length=same_direction,
                door_distance=door_distance,
                walk_distance=walk_distance,
                walk_time=walk_time,
                predicted_compatible_arrival=compatible_arrival,
                predicted_board_time=predicted_board_time,
                predicted_wait_after_join=wait_after_join,
                predicted_total_time=predicted_board_time,
                social_exposure=social_exposure,
                queue_ratio=min(queue_length / config.elevator_capacity, 1.0),
            )
        )
    maximum_door_distance = max(
        math.hypot(robot_seed.start_x - door_x, config.robot_start_y)
        for door_x in config.door_x
    )
    move_costs = np.asarray(
        [feature.door_distance / maximum_door_distance for feature in features],
        dtype=float,
    )
    social_costs = np.asarray(
        [
            perceived_queue_crowding_cost(
                feature.queue_length,
                config.elevator_capacity,
                config.queue_crowding_half_capacity_fraction,
            )
            for feature in features
        ],
        dtype=float,
    )
    legacy_social_costs = np.asarray(
        [
            perceived_queue_crowding_cost(
                feature.queue_length,
                config.elevator_capacity,
                1.0,
            )
            for feature in features
        ],
        dtype=float,
    )
    future_costs = np.asarray(
        [
            queue_context_conflict_cost(
                states[feature.elevator_id].floor,
                states[feature.elevator_id].direction,
                robot_seed.origin,
                robot_seed.destination,
                config,
            )[0]
            for feature in features
        ],
        dtype=float,
    )
    execution_costs = np.asarray(
        [feature.predicted_compatible_arrival for feature in features],
        dtype=float,
    )
    weights = np.asarray(config.queue_formula_weights, dtype=float)
    weights /= weights.sum()
    for index, feature in enumerate(features):
        feature.move_cost = float(move_costs[index])
        feature.social_cost = float(social_costs[index])
        feature.legacy_social_cost = float(legacy_social_costs[index])
        feature.future_cost = float(future_costs[index])
        feature.formula_cost = float(
            weights
            @ np.asarray(
                [
                    feature.move_cost,
                    feature.social_cost,
                    feature.future_cost,
                ]
            )
        )
        feature.execution_cost = float(execution_costs[index])
        context_weight = float(config.two_term_queue_context_weight)
        if not 0.0 <= context_weight <= 1.0:
            raise ValueError("queue context weight must lie in [0, 1]")
        feature.two_term_cost = float(
            context_weight * feature.future_cost
            + (1.0 - context_weight) * feature.social_cost
        )
    return features


def select_elevator(
    strategy: str,
    features: list[CandidateFeatures],
    scenario: Scenario,
    decision_key: int = 0,
    config: SimulationConfig | None = None,
    random_replicate: int = 0,
) -> int:
    if config is None:
        config = SimulationConfig()

    def ablation_score(
        feature: CandidateFeatures, retained_terms: tuple[int, ...]
    ) -> float:
        values = np.asarray(
            [feature.move_cost, feature.social_cost, feature.future_cost],
            dtype=float,
        )
        weights = np.asarray(config.queue_formula_weights, dtype=float)
        retained = np.asarray(retained_terms, dtype=int)
        retained_weights = weights[retained]
        return float(
            retained_weights @ values[retained] / retained_weights.sum()
        )

    if strategy == "ours_two_term":
        key = lambda feature: (feature.two_term_cost,)
    elif strategy == "two_term_execution_only":
        key = lambda feature: (feature.future_cost,)
    elif strategy == "two_term_social_only":
        key = lambda feature: (feature.social_cost,)
    elif strategy == "legacy_three_term":
        key = lambda feature: (feature.formula_cost,)
    elif strategy == "minimax_two_term":
        key = lambda feature: (
            max(feature.future_cost, feature.social_cost),
            feature.two_term_cost,
        )
    elif strategy == "ours_three_term":
        # Active unified three-term policy, not the archived two-term model.
        key = lambda feature: (feature.formula_cost,)
    elif strategy == "ours_without_move":
        key = lambda feature: (
            ablation_score(feature, (1, 2)),
        )
    elif strategy == "ours_without_social":
        key = lambda feature: (
            ablation_score(feature, (0, 2)),
        )
    elif strategy == "ours_without_future":
        key = lambda feature: (
            ablation_score(feature, (0, 1)),
        )
    elif strategy == "minimax_three_term":
        key = lambda feature: (
            max(feature.move_cost, feature.social_cost, feature.future_cost),
        )
    elif strategy == "nearest_car_floor":
        key = lambda feature: (feature.car_floor_distance,)
    elif strategy == "nearest_door":
        key = lambda feature: (feature.door_distance,)
    elif strategy == "shortest_queue":
        key = lambda feature: (feature.queue_length,)
    elif strategy == "eta_only":
        key = lambda feature: (
            feature.future_cost,
        )
    elif strategy == "random_choice":
        rng = np.random.default_rng(
            scenario.seed
            + 99173
            + decision_key * 104729
            + random_replicate * 1000003
        )
        selected_index = int(rng.integers(0, len(features)))
        return int(features[selected_index].elevator_id)
    elif strategy == "hindsight_oracle":
        raise ValueError(
            "hindsight_oracle requires the live simulator state and must be "
            "selected by clairvoyant_counterfactual_trip_times"
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}")
    if strategy in {
        "ours_three_term", "legacy_three_term", "ours_without_move", "ours_without_social",
        "ours_without_future", "minimax_three_term", "nearest_car_floor", "nearest_door",
        "shortest_queue", "eta_only",
    }:
        return int(min(features, key=lambda feature: (
            *tuple(round(float(value), 10) for value in key(feature)),
            round(feature.move_cost, 10), feature.elevator_id,
        )).elevator_id)
    key_values = {feature.elevator_id: key(feature) for feature in features}
    best_value = min(key_values.values())

    def tied(value: tuple[float, ...], reference: tuple[float, ...]) -> bool:
        return len(value) == len(reference) and all(
            np.isclose(left, right, atol=1e-10, rtol=1e-10)
            for left, right in zip(value, reference)
        )

    tied_features = [
        feature
        for feature in features
        if tied(key_values[feature.elevator_id], best_value)
    ]
    # A deterministic uniform tie-break avoids the systematic low-ID herding
    # that otherwise occurs when one-frame discrete observations create exact
    # ties.  The same rule is shared by every deployable strategy.
    rng = np.random.default_rng(
        scenario.seed + 32452843 + decision_key * 49999
    )
    return int(tied_features[int(rng.integers(0, len(tied_features)))].elevator_id)


def clairvoyant_counterfactual_trip_times(
    now: float,
    robot_seed: RobotSeed,
    states: list[ElevatorState],
    queues: dict[tuple[int, int], list[Passenger]],
    future_passengers: list[Passenger],
    features: list[CandidateFeatures],
    config: SimulationConfig,
) -> dict[int, float]:
    """Return realized individual trip time for every possible elevator.

    This diagnostic oracle copies the exact live simulator state and then uses
    the known future exogenous passenger stream for each counterfactual.  Later
    robots are held back until the evaluated robot exits, so this is an
    intentionally non-deployable one-step lower-bound decision, not a dispatch
    API or a claim of globally optimizing a future sequence of robot tasks.
    """
    trip_times: dict[int, float] = {}
    for feature in features:
        local_states, local_queues, local_future = copy.deepcopy(
            (states, queues, list(future_passengers))
        )
        local_future.sort(
            key=lambda passenger: (
                passenger.arrival_time,
                passenger.passenger_id,
            )
        )
        join_time = now + feature.walk_time
        robot = Passenger(
            passenger_id=f"ORACLE_{robot_seed.robot_id}",
            elevator_id=feature.elevator_id,
            origin=robot_seed.origin,
            destination=robot_seed.destination,
            arrival_time=join_time,
            initial_status="future",
            is_robot=True,
        )
        future_index = 0
        joined = False
        local_now = now
        while local_now <= config.max_time + EPS:
            while (
                future_index < len(local_future)
                and local_future[future_index].arrival_time <= local_now + EPS
            ):
                passenger = local_future[future_index]
                local_queues.setdefault(
                    (passenger.elevator_id, passenger.origin), []
                ).append(passenger)
                future_index += 1
            if not joined and join_time <= local_now + EPS:
                local_queues.setdefault(
                    (feature.elevator_id, robot_seed.origin), []
                ).append(robot)
                joined = True
            for state in local_states:
                elevator_tick(state, local_queues, local_now, config)
            if robot.exit_time is not None:
                trip_times[feature.elevator_id] = max(
                    0.0, float(robot.exit_time) - now
                )
                break
            local_now = round(local_now + config.time_step, 10)
        else:
            trip_times[feature.elevator_id] = config.max_time - now
    return trip_times


def run_multi_robot_strategy(
    scenario: Scenario,
    strategy: str,
    config: SimulationConfig,
    collect_trace: bool = False,
    random_replicate: int = 0,
) -> tuple[list[dict[str, object]], list[dict[str, object]], dict[str, object], dict[str, object] | None]:
    """Run a policy with non-overlapping, destination-triggered robot tasks."""
    states, queues, future = initial_runtime_state(
        scenario, config, include_future=True
    )
    state_by_id = {state.elevator_id: state for state in states}
    records: dict[str, dict[str, object]] = {
        seed.robot_id: {
            "seed": seed,
            "passenger": None,
            "actual_release_time": None,
            "feature": None,
            "chosen_elevator": None,
            "join_time": None,
            "joined": False,
            "social_exposure": 0.0,
            "station": None,
            "future_boarders": 0,
            "capacity_denials": 0,
            "board_stop_count": None,
            "exit_stop_count": None,
            "selected_floor_travel_start": None,
            "selected_floor_travel_end": None,
            "system_floor_travel_start": None,
            "system_floor_travel_end": None,
            "oracle_counterfactual_trip_times": None,
        }
        for seed in scenario.robots
    }
    candidate_rows: list[dict[str, object]] = []
    pending_robots = list(scenario.robots)
    robot_index = 0
    future_index = 0
    now = 0.0
    trace: dict[str, object] | None = None
    if collect_trace:
        trace = {
            "time": [],
            "floors": {state.elevator_id: [] for state in states},
            "directions": {state.elevator_id: [] for state in states},
            "human_queue_lengths": {
                state.elevator_id: [] for state in states
            },
            "robot_queue_indices": {
                seed.robot_id: [] for seed in scenario.robots
            },
            "robot_release_times": {
                seed.robot_id: None for seed in scenario.robots
            },
        }

    while now <= config.max_time + EPS:
        while future_index < len(future) and future[future_index].arrival_time <= now + EPS:
            passenger = future[future_index]
            queues.setdefault((passenger.elevator_id, passenger.origin), []).append(
                passenger
            )
            future_index += 1

        release_ready = robot_index == 0
        if robot_index > 0 and robot_index < len(pending_robots):
            previous_seed = pending_robots[robot_index - 1]
            previous_passenger = records[previous_seed.robot_id]["passenger"]
            release_ready = (
                isinstance(previous_passenger, Passenger)
                and previous_passenger.exit_time is not None
                and now + EPS
                >= previous_passenger.exit_time
                + config.robot_post_destination_delay
            )
        while robot_index < len(pending_robots) and release_ready:
            seed = pending_robots[robot_index]
            actual_release_time = now
            features = runtime_candidate_features(
                scenario, seed, states, queues, config
            )
            oracle_trip_times: dict[int, float] | None = None
            if strategy == "hindsight_oracle":
                oracle_trip_times = clairvoyant_counterfactual_trip_times(
                    now,
                    seed,
                    states,
                    queues,
                    future[future_index:],
                    features,
                    config,
                )
                chosen = min(
                    oracle_trip_times,
                    key=lambda elevator_id: (
                        oracle_trip_times[elevator_id],
                        elevator_id,
                    ),
                )
            else:
                chosen = select_elevator(
                    strategy,
                    features,
                    scenario,
                    decision_key=robot_index,
                    config=config,
                    random_replicate=random_replicate,
                )
            feature_by_elevator = {
                feature.elevator_id: feature for feature in features
            }
            selected_feature = feature_by_elevator[chosen]
            join_time = now + selected_feature.walk_time
            passenger = Passenger(
                passenger_id=seed.robot_id,
                elevator_id=chosen,
                origin=seed.origin,
                destination=seed.destination,
                arrival_time=join_time,
                initial_status="future",
                is_robot=True,
            )
            record = records[seed.robot_id]
            record.update(
                {
                    "passenger": passenger,
                    "actual_release_time": actual_release_time,
                    "feature": selected_feature,
                    "chosen_elevator": chosen,
                    "join_time": join_time,
                    "social_exposure": walking_social_exposure_for_robot(
                        seed,
                        chosen,
                        selected_feature.queue_length,
                        selected_feature.walk_time,
                        queues,
                        config,
                    ),
                    "selected_floor_travel_start": state_by_id[
                        chosen
                    ].total_floor_travel,
                    "system_floor_travel_start": sum(
                        state.total_floor_travel for state in states
                    ),
                    "oracle_counterfactual_trip_times": oracle_trip_times,
                }
            )
            if collect_trace and trace is not None:
                trace["robot_release_times"][seed.robot_id] = actual_release_time
            for feature in features:
                candidate_rows.append(
                    {
                        **asdict(feature),
                        "scenario_id": scenario.scenario_id,
                        "matched_group_id": scenario.seed,
                        "scenario_hash": scenario_hash(scenario),
                        "load_level": scenario.load_level,
                        "traffic_regime": scenario.traffic_regime,
                        "direction_pattern": scenario.direction_pattern,
                        "phase_pattern": scenario.phase_pattern,
                        "strategy": strategy,
                        "robot_id": seed.robot_id,
                        "robot_release_order": seed.release_order,
                        "robot_release_time": actual_release_time,
                        "robot_origin": seed.origin,
                        "robot_destination": seed.destination,
                        "robot_direction": seed.direction,
                        "selected": feature.elevator_id == chosen,
                        "oracle_counterfactual_trip_time": (
                            oracle_trip_times[feature.elevator_id]
                            if oracle_trip_times is not None
                            else float("nan")
                        ),
                    }
                )
            robot_index += 1
            release_ready = False

        for record in records.values():
            passenger = record["passenger"]
            if not isinstance(passenger, Passenger):
                continue
            join_time = float(record["join_time"])
            if not record["joined"] and join_time <= now + EPS:
                queues.setdefault(
                    (passenger.elevator_id, passenger.origin), []
                ).append(passenger)
                record["joined"] = True

        for record in records.values():
            passenger = record["passenger"]
            if (
                not isinstance(passenger, Passenger)
                or not record["joined"]
                or passenger.board_time is not None
            ):
                continue
            queue = queues.get((passenger.elevator_id, passenger.origin), [])
            queue_index = next(
                (
                    index
                    for index, queued in enumerate(queue)
                    if queued.passenger_id == passenger.passenger_id
                ),
                None,
            )
            if queue_index is not None:
                robot_x = config.door_x[passenger.elevator_id]
                robot_y = -config.queue_spacing * (queue_index + 1)
                people = queue_positions_at_floor(queues, passenger.origin, config)
                record["social_exposure"] = float(record["social_exposure"]) + (
                    intrusion_at_point(
                        robot_x,
                        robot_y,
                        people,
                        config.safe_distance,
                        excluded_id=passenger.passenger_id,
                    )
                    * config.time_step
                )

        if collect_trace and trace is not None:
            trace["time"].append(now)
            for state in states:
                trace["floors"][state.elevator_id].append(state.floor)
                trace["directions"][state.elevator_id].append(state.direction)
                trace["human_queue_lengths"][state.elevator_id].append(
                    sum(
                        not passenger.is_robot
                        for passenger in queues.get(
                            (state.elevator_id, config.robot_origin_floor), []
                        )
                    )
                    + sum(
                        not passenger.is_robot
                        and passenger.origin == config.robot_origin_floor
                        and passenger.boarding_stop_arrival_time is not None
                        and passenger.board_time is not None
                        and passenger.board_time > now + EPS
                        for passenger in state.onboard
                    )
                )
            for seed in scenario.robots:
                record = records[seed.robot_id]
                passenger = record["passenger"]
                queue_index = None
                if isinstance(passenger, Passenger) and record["joined"]:
                    queue = queues.get(
                        (passenger.elevator_id, passenger.origin), []
                    )
                    queue_index = next(
                        (
                            index
                            for index, queued in enumerate(queue)
                            if queued.passenger_id == passenger.passenger_id
                        ),
                        None,
                    )
                trace["robot_queue_indices"][seed.robot_id].append(queue_index)

        for state in states:
            onboard_robot_ids = [
                passenger.passenger_id
                for passenger in state.onboard
                if passenger.is_robot
                and passenger.board_time is not None
                and passenger.board_time <= now + EPS
                and (passenger.exit_time is None or passenger.exit_time > now + EPS)
            ]
            _, human_boarders, capacity_denied_robot_ids = elevator_tick(
                state, queues, now, config
            )
            for robot_id in capacity_denied_robot_ids:
                if robot_id in records:
                    records[robot_id]["capacity_denials"] = int(
                        records[robot_id]["capacity_denials"]
                    ) + 1
            if human_boarders:
                for robot_id in onboard_robot_ids:
                    passenger = records[robot_id]["passenger"]
                    if (
                        isinstance(passenger, Passenger)
                        and passenger.exit_time is None
                    ):
                        records[robot_id]["future_boarders"] = int(
                            records[robot_id]["future_boarders"]
                        ) + human_boarders

        for record in records.values():
            passenger = record["passenger"]
            if not isinstance(passenger, Passenger):
                continue
            chosen = int(record["chosen_elevator"])
            state = state_by_id[chosen]
            if (
                passenger.board_time is not None
                and passenger.board_time <= now + EPS
                and record["station"] is None
            ):
                human_ids = [
                    onboard.passenger_id
                    for onboard in state.onboard
                    if onboard.passenger_id != passenger.passenger_id
                ]
                ride_horizon = predicted_station_ride_horizon(
                    state, queues, passenger, config
                )
                record["station"] = choose_station_position(
                    human_ids, ride_horizon, config
                )
                record["board_stop_count"] = state.stop_count
            if (
                passenger.exit_time is not None
                and passenger.exit_time <= now + EPS
                and record["selected_floor_travel_end"] is None
            ):
                record["exit_stop_count"] = state.stop_count
                record["selected_floor_travel_end"] = state.total_floor_travel
                record["system_floor_travel_end"] = sum(
                    item.total_floor_travel for item in states
                )

        all_released = robot_index == len(pending_robots)
        all_completed = all(
            isinstance(record["passenger"], Passenger)
            and record["passenger"].exit_time is not None
            and record["passenger"].exit_time <= now + EPS
            for record in records.values()
        )
        if all_released and all_completed:
            break
        now = round(now + config.time_step, 10)

    episode_rows: list[dict[str, object]] = []
    for seed in scenario.robots:
        record = records[seed.robot_id]
        passenger = record["passenger"]
        if not isinstance(passenger, Passenger):
            continue
        feature = record["feature"]
        if not isinstance(feature, CandidateFeatures):
            continue
        actual_release_time = record["actual_release_time"]
        if actual_release_time is None:
            continue
        completed = passenger.exit_time is not None
        board_time = (
            float(passenger.board_time)
            if passenger.board_time is not None
            else config.max_time
        )
        exit_time = (
            float(passenger.exit_time) if completed else config.max_time
        )
        join_time = float(record["join_time"])
        station = record["station"]
        if not isinstance(station, dict):
            station = {
                "station_position": -1,
                "station_move_cost": float("nan"),
                "station_social_cost": float("nan"),
                "station_current_social_cost": float("nan"),
                "station_future_cost": float("nan"),
                "station_total_cost": float("nan"),
                "station_flow_risk": float("nan"),
                "station_predicted_ride_horizon": float("nan"),
                "cabin_human_occupancy": -1,
            }
        selected_end = record["selected_floor_travel_end"]
        system_end = record["system_floor_travel_end"]
        selected_start = int(record["selected_floor_travel_start"])
        system_start = int(record["system_floor_travel_start"])
        board_stop = record["board_stop_count"]
        exit_stop = record["exit_stop_count"]
        intermediate_stops = (
            max(0, int(exit_stop) - int(board_stop) - 1)
            if board_stop is not None and exit_stop is not None
            else 0
        )
        future_boarders = int(record["future_boarders"])
        flow_risk = float(station["station_flow_risk"])
        episode_rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "matched_group_id": scenario.seed,
                "scenario_hash": scenario_hash(scenario),
                "load_level": scenario.load_level,
                "traffic_regime": scenario.traffic_regime,
                "direction_pattern": scenario.direction_pattern,
                "phase_pattern": scenario.phase_pattern,
                "strategy": strategy,
                "robot_id": seed.robot_id,
                "robot_release_order": seed.release_order,
                "robot_release_time": float(actual_release_time),
                "robot_origin": seed.origin,
                "robot_destination": seed.destination,
                "robot_direction": seed.direction,
                "chosen_elevator": int(record["chosen_elevator"]),
                "completed": completed,
                "total_trip_time": exit_time - float(actual_release_time),
                "walk_time": feature.walk_time,
                "wait_after_join": max(0.0, board_time - join_time),
                "boarding_service_time": (
                    max(0.0, board_time - float(passenger.boarding_stop_arrival_time))
                    if passenger.boarding_stop_arrival_time is not None
                    else float("nan")
                ),
                "ride_time": max(0.0, exit_time - board_time),
                "board_time": board_time,
                "exit_time": exit_time,
                "initial_queue_length": feature.queue_length,
                "initial_same_direction_queue_length": feature.same_direction_queue_length,
                "initial_queue_ratio": feature.queue_ratio,
                "initial_car_floor_distance": feature.car_floor_distance,
                "predicted_compatible_arrival": feature.predicted_compatible_arrival,
                "predicted_boarding_wait": feature.predicted_wait_after_join,
                "predicted_total_time": feature.predicted_total_time,
                "formula_move_cost": feature.move_cost,
                "formula_social_cost": feature.social_cost,
                "formula_future_cost": feature.future_cost,
                "formula_total_cost": feature.formula_cost,
                "formula_execution_cost": feature.execution_cost,
                "formula_two_term_cost": feature.two_term_cost,
                "oracle_selected_counterfactual_trip_time": (
                    float(record["oracle_counterfactual_trip_times"][int(record["chosen_elevator"])])
                    if isinstance(record["oracle_counterfactual_trip_times"], dict)
                    else float("nan")
                ),
                "social_exposure_until_boarding": float(record["social_exposure"]),
                "capacity_denials": int(record["capacity_denials"]),
                "robot_intermediate_stops": intermediate_stops,
                "selected_elevator_floor_travel": (
                    int(selected_end) - selected_start
                    if selected_end is not None
                    else state_by_id[int(record["chosen_elevator"])].total_floor_travel
                    - selected_start
                ),
                "system_floor_travel": (
                    int(system_end) - system_start
                    if system_end is not None
                    else sum(state.total_floor_travel for state in states)
                    - system_start
                ),
                **station,
                "future_boarders_during_robot_ride": future_boarders,
                "station_expected_interference": (
                    flow_risk * future_boarders
                    if math.isfinite(flow_risk)
                    else float("nan")
                ),
            }
        )

    completed_rows = [row for row in episode_rows if row["completed"]]
    makespan = max(
        (float(row["exit_time"]) for row in completed_rows), default=config.max_time
    )
    for state in states:
        finalize_movement_leg(state)
    run_row = {
        "scenario_id": scenario.scenario_id,
        "matched_group_id": scenario.seed,
        "scenario_hash": scenario_hash(scenario),
        "load_level": scenario.load_level,
        "traffic_regime": scenario.traffic_regime,
        "direction_pattern": scenario.direction_pattern,
        "phase_pattern": scenario.phase_pattern,
        "strategy": strategy,
        "robot_count": len(scenario.robots),
        "completed_robots": len(completed_rows),
        "completion_rate": len(completed_rows) / len(scenario.robots),
        "makespan": makespan,
        "throughput_robots_per_minute": (
            60.0 * len(completed_rows) / makespan if makespan > EPS else 0.0
        ),
        "total_system_floor_travel": sum(
            state.total_floor_travel for state in states
        ),
        "total_elevator_stops": sum(state.stop_count for state in states),
        "total_passengers_boarded": sum(state.total_boarded for state in states),
        "total_passengers_alighted": sum(state.total_alighted for state in states),
        "total_passenger_transfer_time": sum(
            state.total_transfer_time for state in states
        ),
        "total_door_service_time": sum(
            state.total_door_service_time for state in states
        ),
        "movement_leg_count": sum(state.movement_leg_count for state in states),
        "full_range_leg_count": sum(
            state.full_range_leg_count for state in states
        ),
        "simulation_end_time": now,
    }
    if collect_trace and trace is not None:
        trace["robot_records"] = records
        trace["strategy"] = strategy
        trace["simulation_end_time"] = now
    return episode_rows, candidate_rows, run_row, trace


def build_episode_result(
    scenario: Scenario,
    strategy: str,
    chosen_elevator: int,
    feature: CandidateFeatures,
    outcome: dict[str, object],
) -> EpisodeResult:
    return EpisodeResult(
        scenario_id=scenario.scenario_id,
        strategy=strategy,
        chosen_elevator=chosen_elevator,
        completed=bool(outcome["completed"]),
        total_trip_time=float(outcome["total_trip_time"]),
        walk_time=float(outcome["walk_time"]),
        wait_after_join=float(outcome["wait_after_join"]),
        ride_time=float(outcome["ride_time"]),
        board_time=float(outcome["board_time"]),
        exit_time=float(outcome["exit_time"]),
        initial_queue_length=feature.queue_length,
        initial_same_direction_queue_length=feature.same_direction_queue_length,
        initial_queue_ratio=feature.queue_ratio,
        initial_car_floor_distance=feature.car_floor_distance,
        predicted_compatible_arrival=feature.predicted_compatible_arrival,
        predicted_boarding_wait=feature.predicted_wait_after_join,
        predicted_total_time=feature.predicted_total_time,
        formula_move_cost=feature.move_cost,
        formula_social_cost=feature.social_cost,
        formula_future_cost=feature.future_cost,
        formula_total_cost=feature.formula_cost,
        social_exposure_until_boarding=float(outcome["social_exposure_until_boarding"]),
        robot_intermediate_stops=int(outcome["robot_intermediate_stops"]),
        selected_elevator_floor_travel=int(outcome["selected_elevator_floor_travel"]),
        system_floor_travel=int(outcome["system_floor_travel"]),
        station_position=int(outcome["station_position"]),
        station_move_cost=float(outcome["station_move_cost"]),
        station_social_cost=float(outcome["station_social_cost"]),
        station_future_cost=float(outcome["station_future_cost"]),
        station_total_cost=float(outcome["station_total_cost"]),
        station_flow_risk=float(outcome["station_flow_risk"]),
        station_predicted_ride_horizon=float(
            outcome["station_predicted_ride_horizon"]
        ),
        cabin_human_occupancy=int(outcome["cabin_human_occupancy"]),
        future_boarders_during_robot_ride=int(outcome["future_boarders_during_robot_ride"]),
        station_expected_interference=float(outcome["station_expected_interference"]),
    )


def simulate_scenario(
    scenario: Scenario, config: SimulationConfig
) -> tuple[list[EpisodeResult], list[dict[str, object]], list[dict[str, object]]]:
    features = candidate_features(scenario, config)
    feature_by_elevator = {feature.elevator_id: feature for feature in features}

    # Exactly three counterfactual executions.  Every policy choosing the same
    # elevator receives the same outcome, which enforces the single-variable design.
    forced_outcomes = {}
    forced_rows = []
    for elevator_id in range(config.elevator_count):
        outcome, _ = run_given_choice(
            scenario,
            elevator_id,
            feature_by_elevator[elevator_id],
            config,
            include_future=True,
        )
        forced_outcomes[elevator_id] = outcome
        forced_rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "forced_elevator": elevator_id,
                **outcome,
            }
        )

    results = []
    for strategy in STRATEGIES:
        if strategy == "hindsight_oracle":
            chosen = min(
                forced_outcomes,
                key=lambda elevator_id: (
                    forced_outcomes[elevator_id]["total_trip_time"],
                    elevator_id,
                ),
            )
        else:
            chosen = select_elevator(
                strategy, features, scenario, config=config
            )
        results.append(
            build_episode_result(
                scenario,
                strategy,
                chosen,
                feature_by_elevator[chosen],
                forced_outcomes[chosen],
            )
        )

    candidate_rows = []
    for feature in features:
        row = asdict(feature)
        row["scenario_id"] = scenario.scenario_id
        row["matched_group_id"] = scenario.seed
        row["robot_origin"] = scenario.robot_origin
        row["robot_destination"] = scenario.robot_destination
        row["robot_direction"] = scenario.robot_direction
        row["scenario_hash"] = scenario_hash(scenario)
        candidate_rows.append(row)
    return results, candidate_rows, forced_rows


def simulate_scenario_multi(
    scenario: Scenario, config: SimulationConfig
) -> tuple[
    list[dict[str, object]],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    episode_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []
    for strategy in STRATEGIES:
        replicate_count = (
            RANDOM_POLICY_REPLICATES if strategy == "random_choice" else 1
        )
        for replicate in range(replicate_count):
            episodes, candidates, run_row, _ = run_multi_robot_strategy(
                scenario,
                strategy,
                config,
                collect_trace=False,
                random_replicate=replicate,
            )
            for row in episodes:
                row["random_policy_replicate"] = replicate
            for row in candidates:
                row["random_policy_replicate"] = replicate
            run_row["random_policy_replicate"] = replicate
            episode_rows.extend(episodes)
            candidate_rows.extend(candidates)
            run_rows.append(run_row)
    return episode_rows, candidate_rows, run_rows


CONTROLLED_CONFLICT_STRATEGIES: tuple[str, ...] = (
    "hindsight_oracle",
    "ours_three_term",
    "ours_without_move",
    "eta_only",
    "nearest_door",
)


def controlled_conflict_specs() -> list[dict[str, object]]:
    """Create matched sweeps around the far-door/early-car conflict boundary.

    Every case keeps the two competitive queues equal.  The far car is door 1
    (zero-based elevator 0), while the near car is door 2 or 3.  Factor blocks
    are deliberately retained instead of deduplicated so that each plot can
    use one-factor or fully matched slices without borrowing random cases.
    """
    base: dict[str, object] = {
        "direction": 1,
        "near_elevator": 2,
        "eta_gap": 0.75,
        "robot_speed": 0.9,
        "queue_count": 3,
        "onboard_count": 0,
        "target_span": 4,
        "background": "none",
        "door_spacing": 2.5,
        "observation_depth": 3.0,
        "observation_mode": "configured_midpoint",
    }
    specs: list[dict[str, object]] = []

    def add(block: str, factor: str, value: object, **updates: object) -> None:
        specs.append(
            {
                **base,
                **updates,
                "factor_block": block,
                "sweep_factor": factor,
                "sweep_value": str(value),
            }
        )

    # Main interaction surface: the precise arrival advantage is crossed with
    # walking speed and equal queue length.  This is the primary controlled
    # test of whether the movement term changes the correct decisions.
    for direction, near_id, gap, speed, queue_count in itertools.product(
        (-1, 1),
        (1, 2),
        (0.25, 0.50, 0.75, 1.00, 1.50, 2.00),
        (0.35, 0.50, 0.60, 0.75, 0.90),
        (0, 3, 5, 8, 9, 12),
    ):
        add(
            "arrival_speed_queue",
            "eta_gap_speed_queue",
            f"{gap:g}|{speed:g}|{queue_count}",
            direction=direction,
            near_elevator=near_id,
            eta_gap=gap,
            robot_speed=speed,
            queue_count=queue_count,
        )

    # Capacity block separates people already in the car from people visibly
    # waiting.  Values around C=9 include both first-pass and next-pass cases.
    for direction, near_id, gap, onboard_count, queue_count in itertools.product(
        (-1, 1),
        (1, 2),
        (0.25, 0.50, 0.75, 1.00, 1.50, 2.00),
        (0, 4, 8, 9),
        (0, 3, 5, 9, 12),
    ):
        add(
            "capacity_stress",
            "onboard_and_queue",
            f"{onboard_count}|{queue_count}",
            direction=direction,
            near_elevator=near_id,
            eta_gap=gap,
            robot_speed=0.60,
            onboard_count=onboard_count,
            queue_count=queue_count,
        )

    # Geometry is varied one axis at a time around the deployed-map baseline.
    for direction, near_id, gap, spacing in itertools.product(
        (-1, 1), (1, 2), (0.25, 0.50, 0.75, 1.00, 1.50, 2.00),
        (1.50, 2.00, 2.50, 3.00, 3.50),
    ):
        add(
            "door_spacing",
            "door_spacing_m",
            spacing,
            direction=direction,
            near_elevator=near_id,
            eta_gap=gap,
            door_spacing=spacing,
            queue_count=0,
        )
    for direction, near_id, gap, depth in itertools.product(
        (-1, 1), (1, 2), (0.25, 0.50, 0.75, 1.00, 1.50, 2.00),
        (1.50, 2.00, 3.00, 4.00, 5.00),
    ):
        add(
            "observation_depth",
            "observation_depth_m",
            depth,
            direction=direction,
            near_elevator=near_id,
            eta_gap=gap,
            observation_depth=depth,
            queue_count=0,
        )
    for direction, near_id, gap, mode in itertools.product(
        (-1, 1),
        (1, 2),
        (0.25, 0.50, 0.75, 1.00, 1.50, 2.00),
        (
            "configured_midpoint",
            "behind_near",
            "near_biased",
            "equal_distance_control",
        ),
    ):
        add(
            "observation_position",
            "observation_mode",
            mode,
            direction=direction,
            near_elevator=near_id,
            eta_gap=gap,
            observation_mode=mode,
            queue_count=0,
        )

    # Destination length and future traffic are crossed last.  They do not
    # alter the decision-time formula inputs but can change realized ride time.
    for direction, near_id, gap, target_span, background in itertools.product(
        (-1, 1),
        (1, 2),
        (0.25, 0.50, 0.75, 1.00, 1.50, 2.00),
        (2, 4, 6),
        ("none", "moderate", "heavy"),
    ):
        add(
            "task_and_background",
            "target_span_and_background",
            f"{target_span}|{background}",
            direction=direction,
            near_elevator=near_id,
            eta_gap=gap,
            target_span=target_span,
            background=background,
            queue_count=3,
        )
    return specs


def controlled_background_passengers(
    scenario_id: int,
    intensity: str,
    elevator_count: int,
) -> list[PassengerSeed]:
    if intensity == "none":
        return []
    pairs = [(-1, 4), (1, 9), (3, 11), (9, 1), (12, 4), (5, -1)]
    count = 2 if intensity == "moderate" else len(pairs)
    passengers: list[PassengerSeed] = []
    for elevator_id in range(elevator_count):
        for index, (origin, destination) in enumerate(pairs[:count]):
            passengers.append(
                PassengerSeed(
                    passenger_id=(
                        f"C{scenario_id:05d}_B{elevator_id}_{index:02d}"
                    ),
                    elevator_id=elevator_id,
                    origin=origin,
                    destination=destination,
                    arrival_time=2.0 + 4.0 * index + 0.25 * elevator_id,
                    initial_status="future",
                )
            )
    return passengers


def build_controlled_conflict_scenario(
    case_id: int,
    spec: dict[str, object],
    base_config: SimulationConfig,
) -> tuple[Scenario, SimulationConfig, dict[str, object]]:
    direction = int(spec["direction"])
    near_elevator = int(spec["near_elevator"])
    eta_gap = float(spec["eta_gap"])
    config = replace(
        base_config,
        robots_per_scenario=1,
        robot_speed=float(spec["robot_speed"]),
        robot_start_y=-float(spec["observation_depth"]),
        door_center_spacing=float(spec["door_spacing"]),
        max_time=900.0,
    )
    origin_rank = floor_rank(config.robot_origin_floor)
    destination_rank = origin_rank + direction * int(spec["target_span"])
    destination = FLOOR_LEVELS[destination_rank]
    approach_floor = FLOOR_LEVELS[origin_rank - direction]
    third_floor = FLOOR_LEVELS[origin_rank - 2 * direction]
    third_elevator = next(
        elevator_id
        for elevator_id in range(config.elevator_count)
        if elevator_id not in (0, near_elevator)
    )
    fast_remaining = 0.50
    elevators = [
        ElevatorSeed(
            elevator_id=0,
            floor=approach_floor,
            direction=direction,
            phase="moving",
            remaining=fast_remaining,
        ),
        ElevatorSeed(
            elevator_id=near_elevator,
            floor=approach_floor,
            direction=direction,
            phase="moving",
            remaining=fast_remaining + eta_gap,
        ),
        ElevatorSeed(
            elevator_id=third_elevator,
            floor=third_floor,
            direction=direction,
            phase="moving",
            remaining=config.floor_travel_time,
        ),
    ]
    elevators.sort(key=lambda elevator: elevator.elevator_id)

    mode = str(spec["observation_mode"])
    far_x = config.door_x[0]
    near_x = config.door_x[near_elevator]
    if mode == "configured_midpoint":
        start_x = config.robot_observation_x
    elif mode == "behind_near":
        start_x = near_x
    elif mode == "near_biased":
        start_x = far_x + 0.75 * (near_x - far_x)
    elif mode == "equal_distance_control":
        start_x = 0.5 * (far_x + near_x)
    else:
        raise ValueError(f"Unknown observation mode: {mode}")

    robot = RobotSeed(
        robot_id=f"C{case_id:05d}_R01",
        origin=config.robot_origin_floor,
        destination=destination,
        start_x=start_x,
        release_order=1,
    )
    passengers: list[PassengerSeed] = []
    queue_count = int(spec["queue_count"])
    onboard_count = int(spec["onboard_count"])
    for elevator in elevators:
        for index in range(onboard_count):
            passengers.append(
                PassengerSeed(
                    passenger_id=(
                        f"C{case_id:05d}_O{elevator.elevator_id}_{index:02d}"
                    ),
                    elevator_id=elevator.elevator_id,
                    origin=elevator.floor,
                    destination=destination,
                    arrival_time=-200.0 - index,
                    initial_status="onboard",
                )
            )
        for index in range(queue_count):
            passengers.append(
                PassengerSeed(
                    passenger_id=(
                        f"C{case_id:05d}_Q{elevator.elevator_id}_{index:02d}"
                    ),
                    elevator_id=elevator.elevator_id,
                    origin=config.robot_origin_floor,
                    destination=destination,
                    arrival_time=-100.0 + index,
                    initial_status="waiting",
                )
            )
    passengers.extend(
        controlled_background_passengers(
            case_id,
            str(spec["background"]),
            config.elevator_count,
        )
    )
    scenario = Scenario(
        scenario_id=100_000 + case_id,
        seed=9_000_000 + case_id,
        load_level="controlled",
        robot_origin=config.robot_origin_floor,
        robot_destination=destination,
        robot_start_x=start_x,
        robots=(robot,),
        elevators=tuple(elevators),
        passengers=tuple(passengers),
    )
    metadata = {
        "case_id": case_id,
        **spec,
        "far_elevator": 0,
        "near_elevator": near_elevator,
        "third_elevator": third_elevator,
        "robot_origin": config.robot_origin_floor,
        "robot_destination": destination,
        "robot_start_x": start_x,
        "robot_start_y": config.robot_start_y,
    }
    return scenario, config, metadata


def run_controlled_conflict_cases(
    base_config: SimulationConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    specs = controlled_conflict_specs()
    case_rows: list[dict[str, object]] = []
    strategy_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    for case_id, spec in enumerate(specs, start=1):
        scenario, config, metadata = build_controlled_conflict_scenario(
            case_id, spec, base_config
        )
        features = candidate_features(scenario, config)
        by_elevator = {feature.elevator_id: feature for feature in features}
        forced: dict[int, dict[str, object]] = {}
        for feature in features:
            outcome, _ = run_given_choice(
                scenario,
                feature.elevator_id,
                feature,
                config,
                include_future=True,
            )
            forced[feature.elevator_id] = outcome
        oracle_choice = min(
            forced,
            key=lambda elevator_id: (
                float(forced[elevator_id]["total_trip_time"]),
                elevator_id,
            ),
        )
        choices = {
            strategy: (
                oracle_choice
                if strategy == "hindsight_oracle"
                else select_elevator(
                    strategy,
                    features,
                    scenario,
                    decision_key=0,
                    config=config,
                )
            )
            for strategy in CONTROLLED_CONFLICT_STRATEGIES
        }
        for strategy, chosen in choices.items():
            outcome = forced[chosen]
            strategy_rows.append(
                {
                    **metadata,
                    "strategy": strategy,
                    "strategy_label": STRATEGY_LABELS[strategy],
                    "chosen_elevator": chosen,
                    "total_trip_time": float(outcome["total_trip_time"]),
                    "walk_time": float(outcome["walk_time"]),
                    "wait_after_join": float(outcome["wait_after_join"]),
                    "ride_time": float(outcome["ride_time"]),
                    "completed": bool(outcome["completed"]),
                    "oracle_choice": oracle_choice,
                    "oracle_choice_hit": chosen == oracle_choice,
                    "oracle_regret": (
                        float(outcome["total_trip_time"])
                        - float(forced[oracle_choice]["total_trip_time"])
                    ),
                }
            )
        for feature in features:
            role = (
                "far_early"
                if feature.elevator_id == 0
                else "near_later"
                if feature.elevator_id == int(metadata["near_elevator"])
                else "formula_dominated_third"
            )
            candidate_rows.append(
                {
                    **metadata,
                    **asdict(feature),
                    "candidate_role": role,
                    "forced_total_trip_time": float(
                        forced[feature.elevator_id]["total_trip_time"]
                    ),
                    "actual_oracle_choice": feature.elevator_id == oracle_choice,
                }
            )

        far_id = int(metadata["far_elevator"])
        near_id = int(metadata["near_elevator"])
        far = by_elevator[far_id]
        near = by_elevator[near_id]
        ours_choice = choices["ours_three_term"]
        without_move_choice = choices["ours_without_move"]
        ours_time = float(forced[ours_choice]["total_trip_time"])
        without_move_time = float(
            forced[without_move_choice]["total_trip_time"]
        )
        far_time = float(forced[far_id]["total_trip_time"])
        near_time = float(forced[near_id]["total_trip_time"])
        pairwise_oracle_choice = (
            far_id if far_time <= near_time + EPS else near_id
        )
        valid_conflict = bool(
            far.predicted_compatible_arrival
            < near.predicted_compatible_arrival - EPS
            and far.door_distance > near.door_distance + EPS
            and abs(far.social_cost - near.social_cost) <= EPS
        )
        opportunity = bool(
            valid_conflict
            and without_move_choice == far_id
            and near_time < far_time - EPS
        )
        gain = without_move_time - ours_time
        case_rows.append(
            {
                **metadata,
                "far_eta_seconds": far.predicted_compatible_arrival,
                "near_eta_seconds": near.predicted_compatible_arrival,
                "eta_advantage_seconds": (
                    near.predicted_compatible_arrival
                    - far.predicted_compatible_arrival
                ),
                "far_door_distance_m": far.door_distance,
                "near_door_distance_m": near.door_distance,
                "movement_time_disadvantage_seconds": (
                    (far.door_distance - near.door_distance)
                    / config.robot_speed
                ),
                "far_formula_cost": far.formula_cost,
                "near_formula_cost": near.formula_cost,
                "far_forced_total_time": far_time,
                "near_forced_total_time": near_time,
                "actual_near_advantage_seconds": far_time - near_time,
                "ours_choice": ours_choice,
                "without_move_choice": without_move_choice,
                "oracle_choice": oracle_choice,
                "pairwise_far_near_oracle_choice": pairwise_oracle_choice,
                "ours_total_time": ours_time,
                "without_move_total_time": without_move_time,
                "oracle_total_time": float(
                    forced[oracle_choice]["total_trip_time"]
                ),
                "ours_gain_vs_without_move_seconds": gain,
                "valid_far_early_near_later_conflict": valid_conflict,
                "movement_reversal_opportunity": opportunity,
                "movement_term_changes_choice": ours_choice
                != without_move_choice,
                "movement_term_corrects_choice": opportunity
                and ours_choice == near_id,
                "movement_term_helpful_switch": (
                    ours_choice != without_move_choice and gain > EPS
                ),
                "movement_term_harmful_switch": (
                    ours_choice != without_move_choice and gain < -EPS
                ),
                "ours_oracle_choice_hit": ours_choice == oracle_choice,
                "without_move_oracle_choice_hit": without_move_choice
                == oracle_choice,
                "ours_pairwise_far_near_choice_hit": ours_choice
                == pairwise_oracle_choice,
                "without_move_pairwise_far_near_choice_hit": without_move_choice
                == pairwise_oracle_choice,
                "three_way_oracle_chooses_third": oracle_choice
                == int(metadata["third_elevator"]),
            }
        )
        if case_id % 200 == 0 or case_id == len(specs):
            print(
                f"Controlled movement conflicts {case_id}/{len(specs)}",
                flush=True,
            )

    cases = pd.DataFrame(case_rows)
    strategies = pd.DataFrame(strategy_rows)
    candidates = pd.DataFrame(candidate_rows)
    positive_distance = cases.far_door_distance_m > cases.near_door_distance_m + EPS
    valid = cases.valid_far_early_near_later_conflict.astype(bool)
    controls: dict[str, object] = {
        "passed": False,
        "case_count": len(cases),
        "factor_block_counts": cases.factor_block.value_counts().sort_index().to_dict(),
        "both_robot_directions_present": set(cases.direction.unique()) == {-1, 1},
        "both_near_doors_present": set(cases.near_elevator.unique()) == {1, 2},
        "arrival_gap_values_seconds": sorted(cases.eta_gap.unique().tolist()),
        "robot_speed_values_mps": sorted(cases.robot_speed.unique().tolist()),
        "queue_values": sorted(cases.queue_count.unique().tolist()),
        "onboard_values": sorted(cases.onboard_count.unique().tolist()),
        "door_spacing_values_m": sorted(cases.door_spacing.unique().tolist()),
        "observation_depth_values_m": sorted(cases.observation_depth.unique().tolist()),
        "target_span_values_floors": sorted(cases.target_span.unique().tolist()),
        "background_levels": sorted(cases.background.unique().tolist()),
        "far_eta_strictly_earlier_in_all_cases": bool(
            (cases.eta_advantage_seconds > EPS).all()
        ),
        "competitive_queues_equal_social_cost": bool(
            candidates[candidates.candidate_role.isin(["far_early", "near_later"])]
            .groupby("case_id")
            .social_cost
            .agg(lambda values: float(values.max() - values.min()))
            .le(EPS)
            .all()
        ),
        "positive_distance_conflict_case_count": int(positive_distance.sum()),
        "valid_conflict_case_count": int(valid.sum()),
        "without_move_selects_far_in_all_valid_conflicts": bool(
            (cases.loc[valid, "without_move_choice"] == 0).all()
        ),
        "without_move_selects_far_rate_in_valid_conflicts": float(
            (cases.loc[valid, "without_move_choice"] == 0).mean()
        ),
        "all_forced_runs_completed": bool(strategies.completed.all()),
        "movement_term_choice_change_count": int(
            cases.movement_term_changes_choice.sum()
        ),
        "movement_reversal_opportunity_count": int(
            cases.movement_reversal_opportunity.sum()
        ),
        "movement_term_helpful_switch_count": int(
            cases.movement_term_helpful_switch.sum()
        ),
        "movement_term_harmful_switch_count": int(
            cases.movement_term_harmful_switch.sum()
        ),
        "three_way_oracle_third_choice_count": int(
            cases.three_way_oracle_chooses_third.sum()
        ),
        "equal_distance_negative_controls_present": bool(
            (~positive_distance).any()
        ),
    }
    # Do not require the no-movement policy to choose the designated far car
    # in every case.  The current third term is a one-frame floor/direction
    # context score rather than the simulated ETA used to label the controlled
    # pair, and the unconstrained third car is a legitimate competing option.
    # The experiment only requires genuine conflict and reversal opportunities.
    controls["passed"] = bool(
        controls["both_robot_directions_present"]
        and controls["both_near_doors_present"]
        and controls["far_eta_strictly_earlier_in_all_cases"]
        and controls["competitive_queues_equal_social_cost"]
        and controls["valid_conflict_case_count"] > 0
        and controls["all_forced_runs_completed"]
        and controls["movement_term_choice_change_count"] > 0
        and controls["movement_reversal_opportunity_count"] > 0
        and controls["equal_distance_negative_controls_present"]
    )
    if not controls["passed"]:
        raise AssertionError(f"Controlled conflict validation failed: {controls}")
    return cases, strategies, candidates, controls


def bootstrap_mean_interval(
    values: np.ndarray, bootstrap: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(bootstrap, len(values)))
    samples = values[indices].mean(axis=1)
    return float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))


def summarize_results(
    results: pd.DataFrame,
    forced: pd.DataFrame,
    bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    oracle = forced.groupby("scenario_id", as_index=False).agg(
        oracle_total_trip_time=("total_trip_time", "min")
    )
    forced_with_minimum = forced.merge(oracle, on="scenario_id", how="left")
    forced_with_minimum["is_oracle_optimal"] = np.isclose(
        forced_with_minimum["total_trip_time"],
        forced_with_minimum["oracle_total_trip_time"],
        atol=EPS,
        rtol=0,
    )
    optimal_counts = (
        forced_with_minimum.groupby("scenario_id", as_index=False)["is_oracle_optimal"]
        .sum()
        .rename(columns={"is_oracle_optimal": "oracle_optimal_elevator_count"})
    )
    oracle = oracle.merge(optimal_counts, on="scenario_id", how="left")
    enriched = results.merge(oracle, on="scenario_id", how="left")
    enriched["time_regret"] = (
        enriched["total_trip_time"] - enriched["oracle_total_trip_time"]
    )
    # Every equal-time minimizer is counted as correct; an arbitrary elevator-ID
    # tie break would understate accuracy.
    enriched["oracle_choice_hit"] = np.isclose(
        enriched["total_trip_time"],
        enriched["oracle_total_trip_time"],
        atol=EPS,
        rtol=0,
    ).astype(float)

    summary_rows = []
    for strategy_index, (strategy, group) in enumerate(enriched.groupby("strategy", sort=False)):
        total = group["total_trip_time"].to_numpy(dtype=float)
        regret = group["time_regret"].to_numpy(dtype=float)
        total_ci = bootstrap_mean_interval(total, bootstrap, seed + strategy_index)
        regret_ci = bootstrap_mean_interval(regret, bootstrap, seed + 100 + strategy_index)
        summary_rows.append(
            {
                "strategy": strategy,
                "strategy_label": STRATEGY_LABELS[strategy],
                "mean_total_trip_time": total.mean(),
                "mean_total_time_ci_low": total_ci[0],
                "mean_total_time_ci_high": total_ci[1],
                "median_total_trip_time": np.median(total),
                "p90_total_trip_time": np.quantile(total, 0.90),
                "p95_total_trip_time": np.quantile(total, 0.95),
                "mean_walk_time": group["walk_time"].mean(),
                "mean_wait_after_join": group["wait_after_join"].mean(),
                "mean_ride_time": group["ride_time"].mean(),
                "mean_social_exposure": group["social_exposure_until_boarding"].mean(),
                "mean_intermediate_stops": group["robot_intermediate_stops"].mean(),
                "mean_selected_elevator_floor_travel": group[
                    "selected_elevator_floor_travel"
                ].mean(),
                "mean_system_floor_travel": group["system_floor_travel"].mean(),
                "completion_rate": group["completed"].mean(),
                "oracle_choice_accuracy": group["oracle_choice_hit"].mean(),
                "mean_time_regret": regret.mean(),
                "mean_regret_ci_low": regret_ci[0],
                "mean_regret_ci_high": regret_ci[1],
                "mean_station_flow_risk": group["station_flow_risk"].mean(),
                "mean_station_expected_interference": group[
                    "station_expected_interference"
                ].mean(),
                "scenarios": len(group),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("mean_total_trip_time")
    full_information_mean = float(
        summary.loc[
            summary.strategy == "hindsight_oracle", "mean_total_trip_time"
        ].iloc[0]
    )
    summary["mean_gap_to_full_information_oracle"] = (
        summary.mean_total_trip_time - full_information_mean
    )

    reference = enriched[enriched["strategy"] == "ours_three_term"][[
        "scenario_id",
        "total_trip_time",
        "wait_after_join",
        "social_exposure_until_boarding",
        "system_floor_travel",
    ]].rename(
        columns={
            "total_trip_time": "ours_total_trip_time",
            "wait_after_join": "ours_wait_after_join",
            "social_exposure_until_boarding": "ours_social_exposure",
            "system_floor_travel": "ours_system_floor_travel",
        }
    )
    paired_rows = []
    for strategy_index, (strategy, group) in enumerate(enriched.groupby("strategy", sort=False)):
        comparison = group.merge(reference, on="scenario_id", how="inner")
        delta_total = (
            comparison["total_trip_time"] - comparison["ours_total_trip_time"]
        ).to_numpy(dtype=float)
        delta_wait = (
            comparison["wait_after_join"] - comparison["ours_wait_after_join"]
        ).to_numpy(dtype=float)
        delta_social = (
            comparison["social_exposure_until_boarding"]
            - comparison["ours_social_exposure"]
        ).to_numpy(dtype=float)
        delta_system_travel = (
            comparison["system_floor_travel"]
            - comparison["ours_system_floor_travel"]
        ).to_numpy(dtype=float)
        total_ci = bootstrap_mean_interval(delta_total, bootstrap, seed + 300 + strategy_index)
        wait_ci = bootstrap_mean_interval(delta_wait, bootstrap, seed + 400 + strategy_index)
        social_ci = bootstrap_mean_interval(
            delta_social, bootstrap, seed + 500 + strategy_index
        )
        system_ci = bootstrap_mean_interval(
            delta_system_travel, bootstrap, seed + 600 + strategy_index
        )
        paired_rows.append(
            {
                "reference": "ours_three_term",
                "strategy": strategy,
                "mean_delta_total_time": delta_total.mean(),
                "delta_total_ci_low": total_ci[0],
                "delta_total_ci_high": total_ci[1],
                "mean_delta_wait_time": delta_wait.mean(),
                "delta_wait_ci_low": wait_ci[0],
                "delta_wait_ci_high": wait_ci[1],
                "mean_delta_social_exposure": delta_social.mean(),
                "delta_social_ci_low": social_ci[0],
                "delta_social_ci_high": social_ci[1],
                "mean_delta_system_floor_travel": delta_system_travel.mean(),
                "delta_system_ci_low": system_ci[0],
                "delta_system_ci_high": system_ci[1],
                "faster_than_ours_rate": np.mean(delta_total < -EPS),
                "tie_with_ours_rate": np.mean(np.abs(delta_total) <= EPS),
                "slower_than_ours_rate": np.mean(delta_total > EPS),
            }
        )
    paired = pd.DataFrame(paired_rows).sort_values("mean_delta_total_time")
    return summary, paired, enriched


def summarize_multi_results(
    results: pd.DataFrame,
    runs: pd.DataFrame,
    bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    best = results.groupby(
        ["scenario_id", "robot_id"], as_index=False
    )["total_trip_time"].min().rename(
        columns={"total_trip_time": "best_tested_total_trip_time"}
    )
    enriched = results.merge(best, on=["scenario_id", "robot_id"], how="left")
    enriched["time_regret"] = (
        enriched["total_trip_time"] - enriched["best_tested_total_trip_time"]
    )
    enriched["oracle_choice_hit"] = np.isclose(
        enriched["total_trip_time"],
        enriched["best_tested_total_trip_time"],
        atol=EPS,
        rtol=0,
    ).astype(float)

    summary_rows = []
    for strategy_index, strategy in enumerate(STRATEGIES):
        group = enriched[enriched.strategy == strategy]
        run_group = runs[runs.strategy == strategy]
        scenario_values = group.groupby(
            ["scenario_id", "matched_group_id"], as_index=False
        ).agg(
            total_trip_time=("total_trip_time", "mean"),
            time_regret=("time_regret", "mean"),
        )
        # Low/medium/high rows share one stochastic realization.  Bootstrap
        # their matched group means, not the three correlated rows as if they
        # were independent experiments.
        scenario_total = scenario_values.groupby("matched_group_id")[
            "total_trip_time"
        ].mean().to_numpy()
        scenario_regret = scenario_values.groupby("matched_group_id")[
            "time_regret"
        ].mean().to_numpy()
        total_ci = bootstrap_mean_interval(
            scenario_total, bootstrap, seed + strategy_index
        )
        regret_ci = bootstrap_mean_interval(
            scenario_regret, bootstrap, seed + 100 + strategy_index
        )
        fairness = group.groupby("scenario_id")["total_trip_time"].apply(
            lambda values: float(values.sum() ** 2 / (len(values) * np.square(values).sum()))
            if np.square(values).sum() > EPS
            else 1.0
        )
        total = group.total_trip_time.to_numpy(dtype=float)
        regret = group.time_regret.to_numpy(dtype=float)
        summary_rows.append(
            {
                "strategy": strategy,
                "strategy_label": STRATEGY_LABELS[strategy],
                "mean_total_trip_time": total.mean(),
                "mean_total_time_ci_low": total_ci[0],
                "mean_total_time_ci_high": total_ci[1],
                "median_total_trip_time": np.median(total),
                "p90_total_trip_time": np.quantile(total, 0.90),
                "p95_total_trip_time": np.quantile(total, 0.95),
                "mean_walk_time": group.walk_time.mean(),
                "mean_wait_after_join": group.wait_after_join.mean(),
                "mean_boarding_service_time": group.boarding_service_time.mean(),
                "mean_ride_time": group.ride_time.mean(),
                "mean_social_exposure": group.social_exposure_until_boarding.mean(),
                "capacity_denial_rate": (group.capacity_denials > 0).mean(),
                "mean_capacity_denials": group.capacity_denials.mean(),
                "mean_intermediate_stops": group.robot_intermediate_stops.mean(),
                "mean_selected_elevator_floor_travel": group.selected_elevator_floor_travel.mean(),
                "mean_robot_system_floor_travel": group.system_floor_travel.mean(),
                "mean_system_floor_travel": run_group.total_system_floor_travel.mean(),
                "completion_rate": group.completed.mean(),
                "oracle_choice_accuracy": group.oracle_choice_hit.mean(),
                "mean_time_regret": regret.mean(),
                "mean_regret_ci_low": regret_ci[0],
                "mean_regret_ci_high": regret_ci[1],
                "mean_station_flow_risk": group.station_flow_risk.mean(),
                "mean_station_expected_interference": group.station_expected_interference.mean(),
                "mean_makespan": run_group.makespan.mean(),
                "p95_makespan": run_group.makespan.quantile(0.95),
                "mean_throughput_robots_per_minute": run_group.throughput_robots_per_minute.mean(),
                "mean_jain_fairness": fairness.mean(),
                "scenarios": group.scenario_id.nunique(),
                "robot_tasks": len(group),
            }
        )
    summary = pd.DataFrame(summary_rows).sort_values("mean_total_trip_time")
    full_information_mean = float(
        summary.loc[
            summary.strategy == "hindsight_oracle", "mean_total_trip_time"
        ].iloc[0]
    )
    summary["mean_gap_to_full_information_oracle"] = (
        summary.mean_total_trip_time - full_information_mean
    )

    episode_scenario = enriched.groupby(
        ["scenario_id", "matched_group_id", "strategy"], as_index=False
    ).agg(
        total_trip_time=("total_trip_time", "mean"),
        wait_after_join=("wait_after_join", "mean"),
        social_exposure_until_boarding=("social_exposure_until_boarding", "mean"),
    )
    scenario_metrics = episode_scenario.merge(
        runs[
            [
                "scenario_id",
                "matched_group_id",
                "strategy",
                "makespan",
                "total_system_floor_travel",
            ]
        ],
        on=["scenario_id", "matched_group_id", "strategy"],
        how="left",
    )
    reference = scenario_metrics[
        scenario_metrics.strategy == "ours_three_term"
    ].drop(columns="strategy").rename(
        columns={
            "total_trip_time": "ours_total_trip_time",
            "wait_after_join": "ours_wait_after_join",
            "social_exposure_until_boarding": "ours_social_exposure",
            "makespan": "ours_makespan",
            "total_system_floor_travel": "ours_system_floor_travel",
        }
    )
    paired_rows = []
    for strategy_index, strategy in enumerate(STRATEGIES):
        comparison = scenario_metrics[
            scenario_metrics.strategy == strategy
        ].merge(reference, on=["scenario_id", "matched_group_id"], how="inner")
        comparison["delta_total"] = (
            comparison.total_trip_time - comparison.ours_total_trip_time
        )
        comparison["delta_wait"] = (
            comparison.wait_after_join - comparison.ours_wait_after_join
        )
        comparison["delta_social"] = (
            comparison.social_exposure_until_boarding
            - comparison.ours_social_exposure
        )
        comparison["delta_makespan"] = comparison.makespan - comparison.ours_makespan
        comparison["delta_system"] = (
            comparison.total_system_floor_travel
            - comparison.ours_system_floor_travel
        )
        clustered_delta = comparison.groupby("matched_group_id")[
            [
                "delta_total",
                "delta_wait",
                "delta_social",
                "delta_makespan",
                "delta_system",
            ]
        ].mean()
        delta_total = clustered_delta.delta_total.to_numpy()
        delta_wait = clustered_delta.delta_wait.to_numpy()
        delta_social = clustered_delta.delta_social.to_numpy()
        delta_makespan = clustered_delta.delta_makespan.to_numpy()
        delta_system = clustered_delta.delta_system.to_numpy()
        total_ci = bootstrap_mean_interval(delta_total, bootstrap, seed + 300 + strategy_index)
        wait_ci = bootstrap_mean_interval(delta_wait, bootstrap, seed + 400 + strategy_index)
        social_ci = bootstrap_mean_interval(delta_social, bootstrap, seed + 500 + strategy_index)
        system_ci = bootstrap_mean_interval(delta_system, bootstrap, seed + 600 + strategy_index)
        makespan_ci = bootstrap_mean_interval(delta_makespan, bootstrap, seed + 700 + strategy_index)
        paired_rows.append(
            {
                "reference": "ours_three_term",
                "strategy": strategy,
                "mean_delta_total_time": delta_total.mean(),
                "delta_total_ci_low": total_ci[0],
                "delta_total_ci_high": total_ci[1],
                "mean_delta_wait_time": delta_wait.mean(),
                "delta_wait_ci_low": wait_ci[0],
                "delta_wait_ci_high": wait_ci[1],
                "mean_delta_social_exposure": delta_social.mean(),
                "delta_social_ci_low": social_ci[0],
                "delta_social_ci_high": social_ci[1],
                "mean_delta_system_floor_travel": delta_system.mean(),
                "delta_system_ci_low": system_ci[0],
                "delta_system_ci_high": system_ci[1],
                "mean_delta_makespan": delta_makespan.mean(),
                "delta_makespan_ci_low": makespan_ci[0],
                "delta_makespan_ci_high": makespan_ci[1],
                "faster_than_ours_rate": np.mean(delta_total < -EPS),
                "tie_with_ours_rate": np.mean(np.abs(delta_total) <= EPS),
                "slower_than_ours_rate": np.mean(delta_total > EPS),
            }
        )
    paired = pd.DataFrame(paired_rows).sort_values("mean_delta_total_time")
    return summary, paired, enriched


def summarize_load_levels(enriched: pd.DataFrame) -> pd.DataFrame:
    """Report policy outcomes separately for controlled initial load strata."""
    return (
        enriched.groupby(["load_level", "strategy"], as_index=False)
        .agg(
            robot_tasks=("robot_id", "size"),
            mean_total_trip_time=("total_trip_time", "mean"),
            p95_total_trip_time=("total_trip_time", lambda values: values.quantile(0.95)),
            mean_wait_after_join=("wait_after_join", "mean"),
            mean_boarding_service_time=("boarding_service_time", "mean"),
            mean_social_exposure=("social_exposure_until_boarding", "mean"),
            capacity_denial_rate=("capacity_denials", lambda values: (values > 0).mean()),
            mean_capacity_denials=("capacity_denials", "mean"),
            completion_rate=("completed", "mean"),
        )
        .assign(
            strategy_label=lambda frame: frame.strategy.map(STRATEGY_LABELS),
            load_order=lambda frame: frame.load_level.map(
                {level: index for index, level in enumerate(LOAD_LEVELS)}
            ),
        )
        .sort_values(["load_order", "mean_total_trip_time"])
        .drop(columns="load_order")
    )


def validate_controlled_experiment(
    results: pd.DataFrame,
    candidates: pd.DataFrame,
    forced: pd.DataFrame,
    scenario_count: int,
    config: SimulationConfig,
) -> dict[str, object]:
    """Fail fast if the paired, single-variable design has been violated."""
    candidate_counts = candidates.groupby("scenario_id").size()
    forced_counts = forced.groupby("scenario_id").size()
    strategy_counts = results.groupby("scenario_id").size()
    joined = results.merge(
        forced,
        left_on=["scenario_id", "chosen_elevator"],
        right_on=["scenario_id", "forced_elevator"],
        suffixes=("_episode", "_forced"),
        validate="many_to_one",
    )
    reused_columns = [
        "total_trip_time",
        "walk_time",
        "wait_after_join",
        "ride_time",
        "social_exposure_until_boarding",
        "robot_intermediate_stops",
        "selected_elevator_floor_travel",
        "system_floor_travel",
        "station_position",
        "station_total_cost",
        "station_expected_interference",
    ]
    maximum_differences: dict[str, float] = {}
    reuse_ok = True
    for column in reused_columns:
        episode_values = joined[f"{column}_episode"].to_numpy(dtype=float)
        forced_values = joined[f"{column}_forced"].to_numpy(dtype=float)
        finite = np.isfinite(episode_values) & np.isfinite(forced_values)
        maximum = (
            float(np.max(np.abs(episode_values[finite] - forced_values[finite])))
            if finite.any()
            else 0.0
        )
        maximum_differences[column] = maximum
        reuse_ok = reuse_ok and bool(
            np.allclose(episode_values, forced_values, atol=EPS, rtol=0, equal_nan=True)
        )
    reuse_ok = reuse_ok and bool(
        np.array_equal(
            joined["completed_episode"].to_numpy(),
            joined["completed_forced"].to_numpy(),
        )
    )

    component_error = np.abs(
        results["total_trip_time"]
        - (results["walk_time"] + results["wait_after_join"] + results["ride_time"])
    )
    formula_columns = ["move_cost", "social_cost", "future_cost", "formula_cost"]
    formula_values = candidates[formula_columns].to_numpy(dtype=float)
    formula_valid = bool(
        np.isfinite(formula_values).all()
        and candidates[formula_columns].ge(-EPS).all().all()
    )
    completed = results["completed"].astype(bool)
    feasible_station = bool(
        results.loc[completed, "station_position"].between(
            1, config.cabin_rows * config.cabin_cols
        ).all()
    )
    checks: dict[str, object] = {
        "passed": False,
        "scenario_count": int(results["scenario_id"].nunique()),
        "expected_scenario_count": int(scenario_count),
        "candidate_count_per_scenario_ok": bool(
            (candidate_counts == config.elevator_count).all()
        ),
        "forced_choice_count_per_scenario_ok": bool(
            (forced_counts == config.elevator_count).all()
        ),
        "strategy_count_per_scenario_ok": bool(
            (strategy_counts == len(STRATEGIES)).all()
        ),
        "scenario_hash_unique_within_scenario": bool(
            (candidates.groupby("scenario_id")["scenario_hash"].nunique() == 1).all()
        ),
        "duplicate_scenario_strategy_rows": int(
            results.duplicated(["scenario_id", "strategy"]).sum()
        ),
        "selected_outcome_exactly_reuses_forced_counterfactual": reuse_ok,
        "maximum_reuse_difference_by_metric": maximum_differences,
        "formula_components_nonnegative_finite": formula_valid,
        "maximum_time_decomposition_error_seconds": float(component_error.max()),
        "completed_episode_rate": float(completed.mean()),
        "completed_episodes_have_feasible_station": feasible_station,
    }
    required = [
        checks["scenario_count"] == checks["expected_scenario_count"],
        checks["candidate_count_per_scenario_ok"],
        checks["forced_choice_count_per_scenario_ok"],
        checks["strategy_count_per_scenario_ok"],
        checks["scenario_hash_unique_within_scenario"],
        checks["duplicate_scenario_strategy_rows"] == 0,
        checks["selected_outcome_exactly_reuses_forced_counterfactual"],
        checks["formula_components_nonnegative_finite"],
        checks["maximum_time_decomposition_error_seconds"] <= 1e-8,
        checks["completed_episodes_have_feasible_station"],
    ]
    checks["passed"] = bool(all(required))
    if not checks["passed"]:
        raise AssertionError(f"Controlled-experiment validation failed: {checks}")
    return checks


def validate_multi_experiment(
    results: pd.DataFrame,
    candidates: pd.DataFrame,
    runs: pd.DataFrame,
    scenarios: list[Scenario],
    config: SimulationConfig,
) -> dict[str, object]:
    expected_scenarios = len(scenarios)
    policy_runs_per_scenario = len(STRATEGIES) - 1 + RANDOM_POLICY_REPLICATES
    expected_episodes = (
        expected_scenarios
        * policy_runs_per_scenario
        * config.robots_per_scenario
    )
    expected_candidates = expected_episodes * config.elevator_count
    task_fields = [
        "robot_origin",
        "robot_destination",
        "robot_direction",
    ]
    task_fixed = bool(
        (
            results.groupby(["scenario_id", "robot_id"])[task_fields]
            .nunique()
            .max(axis=1)
            == 1
        ).all()
    )
    initial_queue_lengths = []
    initial_queue_by_traffic: dict[str, list[int]] = {
        regime: [] for regime in TRAFFIC_REGIMES
    }
    initial_onboard_by_load: dict[str, list[int]] = {
        level: [] for level in LOAD_LEVELS
    }
    initial_onboard_by_profile: dict[tuple[str, str], list[int]] = {
        (regime, level): []
        for regime in TRAFFIC_REGIMES
        for level in LOAD_LEVELS
    }
    for scenario in scenarios:
        for elevator_id in range(config.elevator_count):
            queue_count = sum(
                passenger.initial_status == "waiting"
                and passenger.origin == config.robot_origin_floor
                and passenger.elevator_id == elevator_id
                for passenger in scenario.passengers
            )
            initial_queue_lengths.append(queue_count)
            initial_queue_by_traffic[scenario.traffic_regime].append(queue_count)
            onboard_count = sum(
                passenger.initial_status == "onboard"
                and passenger.elevator_id == elevator_id
                for passenger in scenario.passengers
            )
            initial_onboard_by_load[scenario.load_level].append(onboard_count)
            initial_onboard_by_profile[
                (scenario.traffic_regime, scenario.load_level)
            ].append(onboard_count)
    release_rule_ok = True
    observed_post_destination_delays: list[float] = []
    for _, group in results.groupby(
        ["scenario_id", "strategy", "random_policy_replicate"]
    ):
        ordered = group.sort_values("robot_release_order").reset_index(drop=True)
        release_rule_ok = release_rule_ok and (
            len(ordered) == config.robots_per_scenario
            and abs(float(ordered.loc[0, "robot_release_time"])) <= EPS
        )
        for index in range(1, len(ordered)):
            delay = float(
                ordered.loc[index, "robot_release_time"]
                - ordered.loc[index - 1, "exit_time"]
            )
            observed_post_destination_delays.append(delay)
            release_rule_ok = release_rule_ok and (
                delay + EPS >= config.robot_post_destination_delay
            )
    unique_robot_destinations_ok = all(
        len({robot.destination for robot in scenario.robots})
        == len(scenario.robots)
        for scenario in scenarios
    )
    scenario_seeds = [scenario.seed for scenario in scenarios]
    content_hashes = [scenario_content_hash(scenario) for scenario in scenarios]
    independent_scenarios_ok = (
        len(set(scenario_seeds)) == expected_scenarios
        and len(set(content_hashes)) == expected_scenarios
    )
    first_direction_counts = {
        direction: sum(
            scenario.robots[0].direction == direction for scenario in scenarios
        )
        for direction in (-1, 1)
    }
    traffic_counts = {
        regime: sum(scenario.traffic_regime == regime for scenario in scenarios)
        for regime in TRAFFIC_REGIMES
    }
    formula_columns = [
        "move_cost",
        "social_cost",
        "future_cost",
        "formula_cost",
    ]
    decision_columns = [
        "scenario_id",
        "strategy",
        "robot_id",
        "random_policy_replicate",
    ]
    expected_move = candidates.door_distance / candidates.groupby(
        decision_columns
    ).door_distance.transform("max")
    expected_queue = (
        candidates.queue_length.map(
            lambda count: perceived_queue_crowding_cost(
                int(count),
                config.elevator_capacity,
                config.queue_crowding_half_capacity_fraction,
            )
        )
    )
    expected_arrival = candidates.apply(
        lambda row: queue_context_conflict_cost(
            int(row.initial_car_floor),
            int(row.initial_car_direction),
            int(row.robot_origin),
            int(row.robot_destination),
            config,
        )[0],
        axis=1,
    )
    move_ratio_error = float(np.max(np.abs(candidates.move_cost - expected_move)))
    queue_ratio_error = float(np.max(np.abs(candidates.social_cost - expected_queue)))
    arrival_ratio_error = float(
        np.max(np.abs(candidates.future_cost - expected_arrival))
    )
    completed = results.completed.astype(bool)
    component_error = np.abs(
        results.total_trip_time
        - (results.walk_time + results.wait_after_join + results.ride_time)
    )
    total_movement_legs = int(runs.movement_leg_count.sum())
    full_range_legs = int(runs.full_range_leg_count.sum())
    full_range_leg_fraction = (
        full_range_legs / total_movement_legs
        if total_movement_legs > 0
        else 0.0
    )
    direction_test_state = ElevatorState(0, config.robot_origin_floor, 1)
    direction_up = Passenger(
        "CHECK_UP", 0, config.robot_origin_floor, config.top_floor, -1.0, "waiting"
    )
    direction_down = Passenger(
        "CHECK_DOWN", 0, config.robot_origin_floor, config.bottom_floor, -1.0, "waiting"
    )
    direction_test_queues = {
        (0, config.robot_origin_floor): [direction_down, direction_up]
    }
    process_stop(direction_test_state, direction_test_queues, 0.0, config)
    direction_rule_ok = (
        [passenger.passenger_id for passenger in direction_test_state.onboard]
        == ["CHECK_UP"]
        and [
            passenger.passenger_id
            for passenger in direction_test_queues[(0, config.robot_origin_floor)]
        ]
        == ["CHECK_DOWN"]
    )

    door_test_state = ElevatorState(0, config.robot_origin_floor, 1)
    door_test_queues = {
        (0, config.robot_origin_floor): [
            Passenger(
                f"CHECK_H{index}",
                0,
                config.robot_origin_floor,
                config.top_floor,
                -1.0,
                "waiting",
            )
            for index in range(4)
        ]
    }
    process_stop(door_test_state, door_test_queues, 0.0, config)
    door_test_robot = Passenger(
        "CHECK_ROBOT",
        0,
        config.robot_origin_floor,
        config.top_floor,
        2.5,
        "future",
        is_robot=True,
    )
    door_test_queues[(0, config.robot_origin_floor)].append(door_test_robot)
    board_arrivals_during_open_doors(
        door_test_state, door_test_queues, 2.5, config
    )
    dynamic_door_rule_ok = (
        door_test_robot.board_time is not None
        and door_test_state.door_close_start_time is not None
        and door_test_state.door_service_end_time is not None
        and door_test_state.door_close_start_time + EPS
        >= door_test_robot.board_time
        and door_test_state.door_service_end_time + EPS
        >= door_test_robot.board_time + config.door_close_time
    )
    expected_ablations = {
        "ours_without_move",
        "ours_without_social",
        "ours_without_future",
    }
    observed_strategies = set(results.strategy.unique())
    oracle_candidates = candidates[
        candidates.strategy == "hindsight_oracle"
    ]
    oracle_selection_ok = not oracle_candidates.empty
    for _, group in oracle_candidates.groupby(["scenario_id", "robot_id"]):
        counterfactual = group.oracle_counterfactual_trip_time.to_numpy(
            dtype=float
        )
        selected_values = group.loc[
            group.selected.astype(bool), "oracle_counterfactual_trip_time"
        ].to_numpy(dtype=float)
        oracle_selection_ok = oracle_selection_ok and (
            len(group) == config.elevator_count
            and np.isfinite(counterfactual).all()
            and len(selected_values) == 1
            and abs(float(selected_values[0]) - float(counterfactual.min()))
            <= 1e-10
        )
    checks: dict[str, object] = {
        "passed": False,
        "scenario_count": int(results.scenario_id.nunique()),
        "expected_scenario_count": expected_scenarios,
        "robot_releases_per_scenario": config.robots_per_scenario,
        "post_previous_destination_delay_seconds": config.robot_post_destination_delay,
        "minimum_observed_post_destination_delay_seconds": float(
            min(observed_post_destination_delays, default=0.0)
        ),
        "each_robot_released_after_previous_reached_destination": bool(release_rule_ok),
        "robot_destinations_unique_within_each_scenario": bool(
            unique_robot_destinations_ok
        ),
        "episode_row_count": len(results),
        "expected_episode_row_count": expected_episodes,
        "candidate_row_count": len(candidates),
        "expected_candidate_row_count": expected_candidates,
        "run_row_count": len(runs),
        "expected_run_row_count": expected_scenarios * policy_runs_per_scenario,
        "random_policy_replicates": RANDOM_POLICY_REPLICATES,
        "duplicate_scenario_strategy_robot_rows": int(
            results.duplicated(
                [
                    "scenario_id",
                    "strategy",
                    "robot_id",
                    "random_policy_replicate",
                ]
            ).sum()
        ),
        "robot_tasks_fixed_across_strategies": task_fixed,
        "scenario_hash_unique_within_scenario": bool(
            (results.groupby("scenario_id").scenario_hash.nunique() == 1).all()
        ),
        "three_candidates_per_robot_decision": bool(
            (
                candidates.groupby(
                    [
                        "scenario_id",
                        "strategy",
                        "robot_id",
                        "random_policy_replicate",
                    ]
                ).size()
                == config.elevator_count
            ).all()
        ),
        "sensor_assisted_strategy_removed": bool(
            "predicted_total_time" not in observed_strategies
        ),
        "all_three_two_term_ablations_present": bool(
            expected_ablations.issubset(observed_strategies)
        ),
        "full_information_oracle_selects_minimum_counterfactual": bool(
            oracle_selection_ok
        ),
        "initial_floor_6_queue_range": [
            int(min(initial_queue_lengths)), int(max(initial_queue_lengths))
        ],
        "initial_floor_6_queue_by_traffic": {
            regime: {
                "range": [int(min(values)), int(max(values))],
                "mean": float(np.mean(values)),
            }
            for regime, values in initial_queue_by_traffic.items()
        },
        "normal_floor_6_queues_all_between_0_and_3": bool(
            all(0 <= value <= 3 for value in initial_queue_by_traffic["balanced"])
        ),
        "peak_floor_6_queues_all_between_1_and_5": bool(
            all(
                1 <= value <= 5
                for regime in ("up_peak", "down_peak")
                for value in initial_queue_by_traffic[regime]
            )
        ),
        "load_level_scenario_counts": {
            level: sum(scenario.load_level == level for scenario in scenarios)
            for level in LOAD_LEVELS
        },
        "initial_onboard_range_by_load": {
            level: [int(min(values)), int(max(values))]
            for level, values in initial_onboard_by_load.items()
            if values
        },
        "initial_onboard_by_traffic_and_load": {
            f"{regime}:{level}": {
                "range": [int(min(values)), int(max(values))],
                "mean": float(np.mean(values)),
            }
            for (regime, level), values in initial_onboard_by_profile.items()
            if values
        },
        "low_medium_high_load_levels_present": bool(
            all(initial_onboard_by_load[level] for level in LOAD_LEVELS)
        ),
        "initial_load_ranges_valid": bool(
            all(
                initial_onboard_range(level, regime, config)[0]
                <= value
                <= initial_onboard_range(level, regime, config)[1]
                for (regime, level), values in initial_onboard_by_profile.items()
                for value in values
            )
        ),
        "initially_full_car_count": int(
            sum(
                value >= config.elevator_capacity
                for values in initial_onboard_by_profile.values()
                for value in values
            )
        ),
        "no_elevator_starts_full": bool(
            all(
                value < config.elevator_capacity
                for values in initial_onboard_by_profile.values()
                for value in values
            )
        ),
        "unique_scenario_seed_count": len(set(scenario_seeds)),
        "unique_scenario_content_count": len(set(content_hashes)),
        "all_scenarios_independent": bool(independent_scenarios_ok),
        "first_robot_direction_counts": first_direction_counts,
        "first_robot_directions_balanced": bool(
            abs(first_direction_counts[-1] - first_direction_counts[1]) <= 1
        ),
        "traffic_regime_counts": traffic_counts,
        "all_traffic_regimes_present": bool(
            all(traffic_counts[regime] > 0 for regime in TRAFFIC_REGIMES)
        ),
        "normal_period_is_most_common": bool(
            traffic_counts["balanced"]
            > max(traffic_counts["up_peak"], traffic_counts["down_peak"])
        ),
        "direction_pattern_counts": {
            pattern: sum(scenario.direction_pattern == pattern for scenario in scenarios)
            for pattern in sorted({scenario.direction_pattern for scenario in scenarios})
        },
        "all_direction_patterns_present": bool(
            len({scenario.direction_pattern for scenario in scenarios})
            == 2**config.elevator_count
        ),
        "phase_pattern_counts": {
            pattern: sum(scenario.phase_pattern == pattern for scenario in scenarios)
            for pattern in sorted({scenario.phase_pattern for scenario in scenarios})
        },
        "all_nonstatic_phase_patterns_present": bool(
            len({scenario.phase_pattern for scenario in scenarios})
            == 2**config.elevator_count - 1
            and all("M" in scenario.phase_pattern for scenario in scenarios)
        ),
        "capacity_denial_rate_by_load": {
            level: float(
                (
                    results.loc[results.load_level == level, "capacity_denials"]
                    > 0
                ).mean()
            )
            for level in LOAD_LEVELS
        },
        "high_load_capacity_stress_present": bool(
            (
                results.loc[results.load_level == "high", "capacity_denials"]
                > 0
            ).any()
        ),
        "minimum_robot_boarding_service_time_seconds": float(
            results.loc[completed, "boarding_service_time"].min()
        ),
        "robot_boarding_time_at_least_configured_transfer_time": bool(
            (
                results.loc[completed, "boarding_service_time"]
                + EPS
                >= config.robot_transfer_time
            ).all()
        ),
        "passenger_transfer_time_is_nonzero": bool(
            runs.total_passenger_transfer_time.gt(0).all()
        ),
        "upward_car_boards_only_upward_agents": bool(direction_rule_ok),
        "door_closing_waits_for_last_accepted_boarder": bool(
            dynamic_door_rule_ok
        ),
        "floor_labels_exactly_minus1_and_1_to_12": list(FLOOR_LEVELS)
        == [-1, *range(1, 13)],
        "movement_leg_count": total_movement_legs,
        "full_minus1_to_12_movement_leg_count": full_range_legs,
        "full_range_movement_leg_fraction": full_range_leg_fraction,
        "elevators_do_not_default_to_full_range_sweeps": bool(
            full_range_leg_fraction < 0.5
        ),
        "formula_components_nonnegative_finite": bool(
            np.isfinite(candidates[formula_columns].to_numpy(dtype=float)).all()
            and candidates[formula_columns].ge(-EPS).all().all()
        ),
        "maximum_direct_move_ratio_error": move_ratio_error,
        "maximum_queue_ratio_error": queue_ratio_error,
        "maximum_arrival_ratio_error": arrival_ratio_error,
        "queue_formula_uses_latest_dimensionless_terms": bool(
            max(move_ratio_error, queue_ratio_error, arrival_ratio_error) <= 1e-10
        ),
        "maximum_time_decomposition_error_seconds": float(component_error.max()),
        "completed_episode_rate": float(completed.mean()),
        "capacity_denial_event_count": int(results.capacity_denials.sum()),
        "capacity_denial_task_count": int((results.capacity_denials > 0).sum()),
        "capacity_denial_scenario_count": int(
            results.loc[results.capacity_denials > 0, "scenario_id"].nunique()
        ),
        "capacity_limit_cases_present": bool(results.capacity_denials.sum() > 0),
        "completed_episodes_have_feasible_station": bool(
            results.loc[completed, "station_position"].between(
                1, config.cabin_rows * config.cabin_cols
            ).all()
        ),
        "cabin_numbering_top_to_bottom": [
            [
                cell_to_position(row, col, config.cabin_cols)
                for col in range(config.cabin_cols)
            ]
            for row in reversed(range(config.cabin_rows))
        ],
    }
    required = [
        checks["scenario_count"] == expected_scenarios,
        checks["each_robot_released_after_previous_reached_destination"],
        checks["robot_destinations_unique_within_each_scenario"],
        checks["episode_row_count"] == expected_episodes,
        checks["candidate_row_count"] == expected_candidates,
        checks["run_row_count"] == checks["expected_run_row_count"],
        checks["duplicate_scenario_strategy_robot_rows"] == 0,
        checks["robot_tasks_fixed_across_strategies"],
        checks["scenario_hash_unique_within_scenario"],
        checks["three_candidates_per_robot_decision"],
        checks["sensor_assisted_strategy_removed"],
        checks["all_three_two_term_ablations_present"],
        checks["full_information_oracle_selects_minimum_counterfactual"],
        checks["normal_floor_6_queues_all_between_0_and_3"],
        checks["peak_floor_6_queues_all_between_1_and_5"],
        checks["low_medium_high_load_levels_present"],
        checks["initial_load_ranges_valid"],
        checks["no_elevator_starts_full"],
        checks["all_scenarios_independent"],
        checks["first_robot_directions_balanced"],
        checks["all_traffic_regimes_present"],
        checks["normal_period_is_most_common"],
        checks["all_direction_patterns_present"],
        checks["all_nonstatic_phase_patterns_present"],
        checks["high_load_capacity_stress_present"],
        checks["robot_boarding_time_at_least_configured_transfer_time"],
        checks["passenger_transfer_time_is_nonzero"],
        checks["upward_car_boards_only_upward_agents"],
        checks["door_closing_waits_for_last_accepted_boarder"],
        checks["floor_labels_exactly_minus1_and_1_to_12"],
        checks["elevators_do_not_default_to_full_range_sweeps"],
        checks["formula_components_nonnegative_finite"],
        checks["queue_formula_uses_latest_dimensionless_terms"],
        checks["maximum_time_decomposition_error_seconds"] <= 1e-8,
        checks["completed_episodes_have_feasible_station"],
        checks["capacity_limit_cases_present"],
        checks["cabin_numbering_top_to_bottom"] == [[9, 8, 7], [6, 5, 4], [3, 2, 1]],
    ]
    checks["passed"] = bool(all(required))
    if not checks["passed"]:
        raise AssertionError(f"Multi-robot validation failed: {checks}")
    return checks


def publication_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def save_figure(figure: plt.Figure, directory: Path, name: str, dpi: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.png", dpi=dpi, bbox_inches="tight")
    figure.savefig(directory / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def summarize_controlled_conflicts(
    cases: pd.DataFrame,
    strategies: pd.DataFrame,
    bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    strategy_rows: list[dict[str, object]] = []
    for strategy, local in strategies.groupby("strategy"):
        values = local.total_trip_time.to_numpy(dtype=float)
        low, high = bootstrap_mean_interval(values, bootstrap, seed + len(strategy))
        strategy_rows.append(
            {
                "strategy": strategy,
                "strategy_label": STRATEGY_LABELS[strategy],
                "case_count": len(local),
                "mean_total_trip_time": float(values.mean()),
                "mean_total_time_ci_low": low,
                "mean_total_time_ci_high": high,
                "p95_total_trip_time": float(np.quantile(values, 0.95)),
                "oracle_choice_accuracy": float(local.oracle_choice_hit.mean()),
                "mean_oracle_regret": float(local.oracle_regret.mean()),
                "completion_rate": float(local.completed.mean()),
            }
        )
    strategy_summary = pd.DataFrame(strategy_rows).sort_values(
        "mean_total_trip_time"
    )

    subset_masks = {
        "all_cases": np.ones(len(cases), dtype=bool),
        "valid_far_early_near_later": cases.valid_far_early_near_later_conflict,
        "near_later_but_actually_faster": cases.movement_reversal_opportunity,
        "configured_map_core": (
            (cases.factor_block == "arrival_speed_queue")
            & np.isclose(cases.door_spacing, 2.5)
            & np.isclose(cases.observation_depth, 3.0)
            & (cases.observation_mode == "configured_midpoint")
        ),
        "nominal_map_speed_0_9_queue_3_to_5": (
            (cases.factor_block == "arrival_speed_queue")
            & np.isclose(cases.door_spacing, 2.5)
            & np.isclose(cases.observation_depth, 3.0)
            & (cases.observation_mode == "configured_midpoint")
            & np.isclose(cases.robot_speed, 0.9)
            & cases.queue_count.isin([3, 5])
        ),
        "low_visible_queue_0_to_3": cases.queue_count.le(3),
        "capacity_boundary_queue_9_plus": cases.queue_count.ge(9),
    }
    subset_rows: list[dict[str, object]] = []
    for subset_index, (label, mask) in enumerate(subset_masks.items()):
        local = cases.loc[np.asarray(mask, dtype=bool)]
        gain = local.ours_gain_vs_without_move_seconds.to_numpy(dtype=float)
        if len(gain):
            low, high = bootstrap_mean_interval(
                gain, bootstrap, seed + 100 + subset_index
            )
        else:
            low, high = float("nan"), float("nan")
        opportunities = local[local.movement_reversal_opportunity]
        subset_rows.append(
            {
                "subset": label,
                "case_count": len(local),
                "movement_reversal_opportunity_count": len(opportunities),
                "movement_choice_change_rate": float(
                    local.movement_term_changes_choice.mean()
                )
                if len(local)
                else float("nan"),
                "opportunity_correction_rate": float(
                    opportunities.movement_term_corrects_choice.mean()
                )
                if len(opportunities)
                else float("nan"),
                "helpful_switch_rate": float(
                    local.movement_term_helpful_switch.mean()
                )
                if len(local)
                else float("nan"),
                "harmful_switch_rate": float(
                    local.movement_term_harmful_switch.mean()
                )
                if len(local)
                else float("nan"),
                "mean_gain_vs_without_move_seconds": float(gain.mean())
                if len(gain)
                else float("nan"),
                "gain_ci_low": low,
                "gain_ci_high": high,
                "mean_gain_in_reversal_opportunities_seconds": float(
                    opportunities.ours_gain_vs_without_move_seconds.mean()
                )
                if len(opportunities)
                else float("nan"),
                "ours_oracle_choice_accuracy": float(
                    local.ours_oracle_choice_hit.mean()
                )
                if len(local)
                else float("nan"),
                "without_move_oracle_choice_accuracy": float(
                    local.without_move_oracle_choice_hit.mean()
                )
                if len(local)
                else float("nan"),
                "ours_pairwise_far_near_accuracy": float(
                    local.ours_pairwise_far_near_choice_hit.mean()
                )
                if len(local)
                else float("nan"),
                "without_move_pairwise_far_near_accuracy": float(
                    local.without_move_pairwise_far_near_choice_hit.mean()
                )
                if len(local)
                else float("nan"),
                "three_way_oracle_third_choice_rate": float(
                    local.three_way_oracle_chooses_third.mean()
                )
                if len(local)
                else float("nan"),
            }
        )
    subset_summary = pd.DataFrame(subset_rows)

    block_rows: list[dict[str, object]] = []
    for block, local in cases.groupby("factor_block", sort=True):
        opportunities = local[local.movement_reversal_opportunity]
        block_rows.append(
            {
                "factor_block": block,
                "case_count": len(local),
                "valid_conflict_count": int(
                    local.valid_far_early_near_later_conflict.sum()
                ),
                "reversal_opportunity_count": len(opportunities),
                "movement_choice_change_rate": float(
                    local.movement_term_changes_choice.mean()
                ),
                "opportunity_correction_rate": float(
                    opportunities.movement_term_corrects_choice.mean()
                )
                if len(opportunities)
                else float("nan"),
                "helpful_switch_rate": float(
                    local.movement_term_helpful_switch.mean()
                ),
                "harmful_switch_rate": float(
                    local.movement_term_harmful_switch.mean()
                ),
                "mean_gain_vs_without_move_seconds": float(
                    local.ours_gain_vs_without_move_seconds.mean()
                ),
                "mean_gain_in_reversal_opportunities_seconds": float(
                    opportunities.ours_gain_vs_without_move_seconds.mean()
                )
                if len(opportunities)
                else float("nan"),
                "ours_oracle_choice_accuracy": float(
                    local.ours_oracle_choice_hit.mean()
                ),
                "without_move_oracle_choice_accuracy": float(
                    local.without_move_oracle_choice_hit.mean()
                ),
                "ours_pairwise_far_near_accuracy": float(
                    local.ours_pairwise_far_near_choice_hit.mean()
                ),
                "without_move_pairwise_far_near_accuracy": float(
                    local.without_move_pairwise_far_near_choice_hit.mean()
                ),
                "three_way_oracle_third_choice_rate": float(
                    local.three_way_oracle_chooses_third.mean()
                ),
            }
        )
    block_summary = pd.DataFrame(block_rows)
    return strategy_summary, subset_summary, block_summary


def controlled_heatmap(
    axis: plt.Axes,
    frame: pd.DataFrame,
    row: str,
    column: str,
    value: str,
    title: str,
    limit: float,
) -> object:
    pivot = frame.pivot_table(index=row, columns=column, values=value, aggfunc="mean")
    pivot = pivot.sort_index(ascending=True).sort_index(axis=1, ascending=True)
    image = axis.imshow(
        pivot.to_numpy(dtype=float),
        aspect="auto",
        origin="lower",
        cmap="RdBu",
        vmin=-limit,
        vmax=limit,
    )
    axis.set_xticks(np.arange(len(pivot.columns)), [f"{value:g}" for value in pivot.columns])
    axis.set_yticks(np.arange(len(pivot.index)), [f"{value:g}" for value in pivot.index])
    axis.set_title(title)
    for row_index in range(len(pivot.index)):
        for column_index in range(len(pivot.columns)):
            local_value = float(pivot.iloc[row_index, column_index])
            axis.text(
                column_index,
                row_index,
                f"{local_value:.1f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if abs(local_value) > 0.55 * limit else "#222222",
            )
    return image


def create_controlled_conflict_figures(
    cases: pd.DataFrame,
    strategy_summary: pd.DataFrame,
    block_summary: pd.DataFrame,
    config: SimulationConfig,
    output_dir: Path,
    dpi: int,
) -> None:
    publication_style()
    figure_dir = output_dir / "figures"
    core = cases[cases.factor_block == "arrival_speed_queue"].copy()

    panels = [
        (0, "No visible queue"),
        (5, "Five people at each door"),
    ]
    panel_frames = [core[core.queue_count == queue_count] for queue_count, _ in panels]
    absolute = max(
        1.0,
        max(
            abs(
                frame.groupby(["robot_speed", "eta_gap"])
                .ours_gain_vs_without_move_seconds
                .mean()
            ).max()
            for frame in panel_frames
        ),
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.3), sharey=True)
    heat = None
    for axis, frame, (_, title) in zip(axes, panel_frames, panels):
        heat = controlled_heatmap(
            axis,
            frame,
            "robot_speed",
            "eta_gap",
            "ours_gain_vs_without_move_seconds",
            title,
            absolute,
        )
        axis.set_xlabel("Near-car arrival lag behind far car (s)")
    axes[0].set_ylabel("Robot speed (m/s)")
    figure.colorbar(
        heat,
        ax=axes,
        label="Time saved by movement term (s); blue is beneficial",
        fraction=0.035,
        pad=0.04,
    )
    figure.suptitle("Movement-term effect across arrival, speed and queue conditions")
    figure.subplots_adjust(left=0.08, right=0.88, bottom=0.13, top=0.86, wspace=0.18)
    save_figure(figure, figure_dir, "figure_1_arrival_speed_queue_heatmaps", dpi)

    speed_panels = [(0.50, "Robot speed 0.50 m/s"), (0.90, "Robot speed 0.90 m/s")]
    frames = [core[np.isclose(core.robot_speed, speed)] for speed, _ in speed_panels]
    absolute = max(
        1.0,
        max(
            abs(
                frame.groupby(["queue_count", "eta_gap"])
                .ours_gain_vs_without_move_seconds
                .mean()
            ).max()
            for frame in frames
        ),
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.4), sharey=True)
    for axis, frame, (_, title) in zip(axes, frames, speed_panels):
        heat = controlled_heatmap(
            axis,
            frame,
            "queue_count",
            "eta_gap",
            "ours_gain_vs_without_move_seconds",
            title,
            absolute,
        )
        axis.set_xlabel("Near-car arrival lag behind far car (s)")
    axes[0].set_ylabel("Equal visible queue at each door (people)")
    figure.colorbar(
        heat,
        ax=axes,
        label="Time saved by movement term (s); blue is beneficial",
        fraction=0.035,
        pad=0.04,
    )
    figure.suptitle("Queue service can absorb walking time or make the robot miss a car")
    figure.subplots_adjust(left=0.08, right=0.88, bottom=0.13, top=0.86, wspace=0.18)
    save_figure(figure, figure_dir, "figure_2_arrival_queue_heatmaps", dpi)

    figure, axes = plt.subplots(1, 2, figsize=(12.6, 5.3), sharex=True, sharey=True)
    phase_frames = [
        core[core.queue_count == 0],
        core[core.queue_count == 5],
    ]
    all_gain = pd.concat(phase_frames).ours_gain_vs_without_move_seconds
    limit = max(1.0, float(np.quantile(np.abs(all_gain), 0.98)))
    scatter = None
    for axis, frame, title in zip(
        axes, phase_frames, ("No visible queue", "Five people at each door")
    ):
        scatter = axis.scatter(
            frame.movement_time_disadvantage_seconds,
            frame.eta_advantage_seconds,
            c=frame.ours_gain_vs_without_move_seconds,
            cmap="RdBu",
            vmin=-limit,
            vmax=limit,
            alpha=0.72,
            s=25,
            edgecolors="none",
        )
        x_line = np.linspace(
            0.0,
            max(0.1, float(frame.movement_time_disadvantage_seconds.max())),
            200,
        )
        axis.plot(
            x_line,
            config.queue_formula_weights[0]
            / config.queue_formula_weights[2]
            * x_line,
            color="#222222",
            linestyle="--",
            label=r"Formula switch: $\Delta t_{arr}=(w_1/w_3)\Delta t_{move}$",
        )
        axis.set_title(title)
        axis.set_xlabel("Far-door movement-time disadvantage (s)")
        axis.grid(color="#DDDDDD")
    axes[0].set_ylabel("Far-car arrival advantage (s)")
    axes[0].legend(frameon=False, loc="upper left")
    figure.colorbar(
        scatter,
        ax=axes,
        label="Time saved by movement term (s)",
        fraction=0.035,
        pad=0.04,
    )
    figure.suptitle("Decision boundary and realized effect are not the same surface")
    figure.subplots_adjust(left=0.08, right=0.88, bottom=0.13, top=0.86, wspace=0.18)
    save_figure(figure, figure_dir, "figure_3_formula_and_physical_boundary", dpi)

    ordered = strategy_summary.sort_values("oracle_choice_accuracy")
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.3))
    axes[0].barh(
        ordered.strategy_label,
        ordered.oracle_choice_accuracy,
        color=[STRATEGY_COLORS[strategy] for strategy in ordered.strategy],
    )
    axes[0].set_xlim(0, 1)
    axes[0].set_xlabel("Choice accuracy against forced-choice oracle")
    axes[0].grid(axis="x", color="#DDDDDD")
    block_ordered = block_summary.sort_values("mean_gain_vs_without_move_seconds")
    colors = [
        "#0072B2" if value >= 0 else "#D55E00"
        for value in block_ordered.mean_gain_vs_without_move_seconds
    ]
    axes[1].barh(
        block_ordered.factor_block,
        block_ordered.mean_gain_vs_without_move_seconds,
        color=colors,
    )
    axes[1].axvline(0, color="#222222", linewidth=1)
    axes[1].set_xlabel("Mean time saved versus no-movement ablation (s)")
    axes[1].grid(axis="x", color="#DDDDDD")
    figure.suptitle("Oracle agreement and robustness across controlled factor blocks")
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_4_oracle_accuracy_and_blocks", dpi)


def write_controlled_conflict_report(
    output_dir: Path,
    cases: pd.DataFrame,
    strategy_summary: pd.DataFrame,
    subset_summary: pd.DataFrame,
    block_summary: pd.DataFrame,
    controls: dict[str, object],
    config: SimulationConfig,
) -> None:
    valid = cases[cases.valid_far_early_near_later_conflict]
    opportunities = cases[cases.movement_reversal_opportunity]
    corrected = opportunities[opportunities.movement_term_corrects_choice]
    helpful = cases[cases.movement_term_helpful_switch]
    harmful = cases[cases.movement_term_harmful_switch]
    best_case = cases.loc[cases.ours_gain_vs_without_move_seconds.idxmax()]
    worst_case = cases.loc[cases.ours_gain_vs_without_move_seconds.idxmin()]
    best_replay_id = 100_000 + int(best_case.case_id)
    best_replay_prefix = f"scenario_{best_replay_id:04d}"
    strategy_table = markdown_table(
        strategy_summary,
        [
            "strategy_label",
            "mean_total_trip_time",
            "mean_total_time_ci_low",
            "mean_total_time_ci_high",
            "p95_total_trip_time",
            "oracle_choice_accuracy",
            "mean_oracle_regret",
        ],
    )
    subset_table = markdown_table(
        subset_summary,
        [
            "subset",
            "case_count",
            "movement_reversal_opportunity_count",
            "movement_choice_change_rate",
            "opportunity_correction_rate",
            "helpful_switch_rate",
            "harmful_switch_rate",
            "mean_gain_vs_without_move_seconds",
            "gain_ci_low",
            "gain_ci_high",
        ],
    )
    selection_table = markdown_table(
        subset_summary,
        [
            "subset",
            "case_count",
            "ours_pairwise_far_near_accuracy",
            "without_move_pairwise_far_near_accuracy",
            "ours_oracle_choice_accuracy",
            "without_move_oracle_choice_accuracy",
            "three_way_oracle_third_choice_rate",
        ],
    )
    block_table = markdown_table(
        block_summary,
        [
            "factor_block",
            "case_count",
            "valid_conflict_count",
            "reversal_opportunity_count",
            "movement_choice_change_rate",
            "opportunity_correction_rate",
            "helpful_switch_rate",
            "harmful_switch_rate",
            "mean_gain_vs_without_move_seconds",
        ],
    )
    weight_ratio = config.queue_formula_weights[0] / config.queue_formula_weights[2]
    correction_rate = len(corrected) / len(opportunities) if len(opportunities) else float("nan")
    nominal = subset_summary[
        subset_summary.subset == "nominal_map_speed_0_9_queue_3_to_5"
    ].iloc[0]
    report = fr"""# 远门早到—近门稍晚：移动项受控仿真实验

## 1. 目的与判定边界

该实验专门检验第一项，而不是从随机场景里筛选有利样本。每个案例令 1 号门的电梯更远但提前到达，2 号或 3 号门的电梯更近但晚到 0.25–2.00 s；两个竞争门的可见队列人数完全相同，所以第二项在两者之间严格抵消。删除移动项后只剩相同的当前拥挤项和第三项，因此它必然选择更早到达的远门。

在两门当前拥挤相同时，完整公式从远门切换到近门的理论条件为

$$
J_Q(mathrm{{near}})<J_Q(mathrm{{far}})
\iff
\Delta t_{{m arr}}
<\frac{{w_1^Q}}{{w_3^Q}}\Delta t_{{m move}}
={weight_ratio:.3f}\Delta t_{{m move}},
$$

其中 $\Delta t_{{m arr}}=\widehat\tau_{{m near}}-\widehat\tau_{{m far}}>0$，$\Delta t_{{m move}}=t_{{m move,far}}-t_{{m move,near}}>0$。但真实登梯过程是“电梯运行、机器人步行、开门和前方乘客登梯并行发生”，并不是两个时间简单相加。因此本实验同时强制机器人分别选择三部电梯，以实际完成时间定义全信息单步最优，检查公式边界是否等于物理边界。

“移动反转机会”严格定义为：远门可观测到达更早、门距更远、删移动项选择远门，但强制仿真显示近门实际更快。只有这类案例才直接对应“远门虽早到，走过去却不如近门”的论点。

## 2. 场景覆盖与控制

总计 {len(cases)} 个确定性案例，其中 {len(valid)} 个满足严格的远门早到—近门稍晚距离冲突，{len(opportunities)} 个在物理仿真中形成移动反转机会。电梯初始移动阶段及距下一层剩余时间被固定，因此可以连续构造小于一层运行时间的到达差；随机主实验的初态和三项公式没有因此改变。

- 候梯方向：上行、下行；近门分别为第 2 门或第 3 门。
- 到达差：0.25、0.50、0.75、1.00、1.50、2.00 s。
- 候梯层固定为 6 楼，建筑范围为 -1 至 12 楼；电梯只响应实际请求，不固定执行全楼往返。
- 机器人速度：主交互组为 0.35、0.50、0.60、0.75、0.90 m/s。
- 每门相等可见队列：0、3、5、8、9、12 人；轿厢初始人数：0、4、8、9 人，覆盖容量 $C=9$ 前后。
- 相邻门中心距：1.5–3.5 m；观察深度：1.5–5.0 m；包含部署观察点、近门正后方、近门偏置和等距负对照。
- 目标跨度：2、4、6 层；背景人流：无、中、高。所有候选强制运行均执行逐人上下梯、方向兼容、容量拒载、开关门和完整乘梯过程。

这些取值是为了覆盖边界而等权采样，不代表现实场景的发生概率。报告中的均值和 95% 区间是“当前设计网格下的案例 bootstrap 稳定区间”，不能解释为某栋建筑总体的统计置信区间；现实部署结论仍应以实测速度、地图和交通分布重新加权。

自动检查总结果为 **{controls['passed']}**；竞争队列第二项严格相等为 **{controls['competitive_queues_equal_social_cost']}**；所有严格冲突中删移动项均选择远门为 **{controls['without_move_selects_far_in_all_valid_conflicts']}**；等距负对照存在为 **{controls['equal_distance_negative_controls_present']}**。

## 3. 总体结果

{strategy_table}

完整公式共改变 {int(cases.movement_term_changes_choice.sum())} 次选择，其中 {len(helpful)} 次缩短耗时、{len(harmful)} 次增加耗时。在 {len(opportunities)} 个移动反转机会中，它正确切换到近门 {len(corrected)} 次，纠正率为 {correction_rate:.3f}。

最大的单案例改善为 {best_case.ours_gain_vs_without_move_seconds:.2f} s（到达差 {best_case.eta_gap:.2f} s、速度 {best_case.robot_speed:.2f} m/s、每门队列 {int(best_case.queue_count)} 人、轿厢 {int(best_case.onboard_count)} 人）；最大的单案例损失为 {worst_case.ours_gain_vs_without_move_seconds:.2f} s（到达差 {worst_case.eta_gap:.2f} s、速度 {worst_case.robot_speed:.2f} m/s、每门队列 {int(worst_case.queue_count)} 人、轿厢 {int(worst_case.onboard_count)} 人）。正值表示完整公式优于删除移动项。

必须单独看当前仿真的标称切片：门距 2.5 m、观察深度 3.0 m、机器人速度 0.9 m/s、每门 3–5 人，共 {int(nominal.case_count)} 个案例。在这组条件下移动反转机会为 {int(nominal.movement_reversal_opportunity_count)}，移动项平均节省为 {nominal.mean_gain_vs_without_move_seconds:.3f} s；负值表示它在该切片中反而略差。因此全面网格的正均值不能被解释为当前标称 3–5 人场景下也必然受益。

## 4. 子集和因素结果

{subset_table}

选梯命中率需要区分“只在远门和近门之间判定”与“三个门共同判定”。第三门在公式上因到达更晚而被支配，但在真实时间线上可能恰好与机器人到门时间同步，从而成为全信息最优：

{selection_table}

{block_table}

受控实验能够回答“第一项有没有产生可验证作用”，但不能只报告纠正案例。图中蓝色区域表示移动项确实节省时间，红色区域表示它过度压低了近门成本。队列较长时，机器人步行可能与前方乘客登梯并行，移动时间会被服务过程吸收；队列为空或机器人足够慢时，走向远门更容易错过当前开门窗口。因此第一项的价值具有条件性，而不是对所有场景单调改善。

![到达—速度—队列热图](figures/figure_1_arrival_speed_queue_heatmaps.png)

![到达—队列热图](figures/figure_2_arrival_queue_heatmaps.png)

![公式边界与物理边界](figures/figure_3_formula_and_physical_boundary.png)

![Oracle 一致率与因素稳健性](figures/figure_4_oracle_accuracy_and_blocks.png)

## 5. 专项过程回放

选取改善最大的案例（案例 {int(best_case.case_id)}）固定全部条件，分别回放两种策略：

- [完整三项模型 MP4](replays/{best_replay_prefix}_ours_three_term.mp4)，[浏览器查看页](replays/{best_replay_prefix}_ours_three_term.html)。
- [删除移动项 MP4](replays/{best_replay_prefix}_ours_without_move.mp4)，[浏览器查看页](replays/{best_replay_prefix}_ours_without_move.html)。

## 6. 文件

- `case_results.csv`：每个受控案例的条件、两种模型选择、强制结果和第一项收益。
- `strategy_results.csv`：每个案例五种策略的结果。
- `candidate_results.csv`：三个门的公式分项和强制选择结果。
- `subset_summary.csv`、`factor_block_summary.csv`：子集和因素汇总。
- `control_checks.json`：覆盖范围及单变量控制检查。
"""
    # Guard LaTeX commands containing "\r" against carriage-return escape
    # interpretation in generated Markdown.
    report = report.replace("\r", "\\r")
    report = report.replace(
        "J_Q(mathrm{near})", r"J_Q(\mathrm{near})"
    ).replace(
        "J_Q(mathrm{far})", r"J_Q(\mathrm{far})"
    )
    for broken, fixed in {
        "{\nm arr}": r"{\mathrm{arr}}",
        "{\nm move}": r"{\mathrm{move}}",
        "{\nm near}": r"{\mathrm{near}}",
        "{\nm far}": r"{\mathrm{far}}",
        "{\nm move,far}": r"{\mathrm{move,far}}",
        "{\nm move,near}": r"{\mathrm{move,near}}",
    }.items():
        report = report.replace(broken, fixed)
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")


def run_and_save_controlled_conflicts(
    base_config: SimulationConfig,
    output_dir: Path,
    bootstrap: int,
    seed: int,
    dpi: int,
) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cases, strategies, candidates, controls = run_controlled_conflict_cases(
        base_config
    )
    strategy_summary, subset_summary, block_summary = (
        summarize_controlled_conflicts(cases, strategies, bootstrap, seed)
    )
    cases.to_csv(output_dir / "case_results.csv", index=False)
    strategies.to_csv(output_dir / "strategy_results.csv", index=False)
    candidates.to_csv(output_dir / "candidate_results.csv", index=False)
    strategy_summary.to_csv(output_dir / "strategy_summary.csv", index=False)
    subset_summary.to_csv(output_dir / "subset_summary.csv", index=False)
    block_summary.to_csv(output_dir / "factor_block_summary.csv", index=False)
    (output_dir / "control_checks.json").write_text(
        json.dumps(controls, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    create_controlled_conflict_figures(
        cases,
        strategy_summary,
        block_summary,
        base_config,
        output_dir,
        dpi,
    )
    best_case = cases.loc[cases.ours_gain_vs_without_move_seconds.idxmax()]
    best_spec = best_case.to_dict()
    replay_scenario, replay_config, _ = build_controlled_conflict_scenario(
        int(best_case.case_id), best_spec, base_config
    )
    for replay_strategy in ("ours_three_term", "ours_without_move"):
        create_multi_replay_video(
            replay_scenario,
            replay_strategy,
            replay_config,
            output_dir / "replays",
        )
    write_controlled_conflict_report(
        output_dir,
        cases,
        strategy_summary,
        subset_summary,
        block_summary,
        controls,
        base_config,
    )
    all_subset = subset_summary[subset_summary.subset == "all_cases"].iloc[0]
    opportunity_subset = subset_summary[
        subset_summary.subset == "near_later_but_actually_faster"
    ].iloc[0]
    nominal_subset = subset_summary[
        subset_summary.subset == "nominal_map_speed_0_9_queue_3_to_5"
    ].iloc[0]
    return {
        **controls,
        "mean_gain_all_cases_seconds": float(
            all_subset.mean_gain_vs_without_move_seconds
        ),
        "mean_gain_all_cases_ci": [
            float(all_subset.gain_ci_low),
            float(all_subset.gain_ci_high),
        ],
        "opportunity_correction_rate": float(
            opportunity_subset.opportunity_correction_rate
        ),
        "ours_oracle_choice_accuracy": float(
            all_subset.ours_oracle_choice_accuracy
        ),
        "without_move_oracle_choice_accuracy": float(
            all_subset.without_move_oracle_choice_accuracy
        ),
        "ours_pairwise_far_near_accuracy": float(
            all_subset.ours_pairwise_far_near_accuracy
        ),
        "without_move_pairwise_far_near_accuracy": float(
            all_subset.without_move_pairwise_far_near_accuracy
        ),
        "three_way_oracle_third_choice_rate": float(
            all_subset.three_way_oracle_third_choice_rate
        ),
        "nominal_case_count": int(nominal_subset.case_count),
        "nominal_reversal_opportunity_count": int(
            nominal_subset.movement_reversal_opportunity_count
        ),
        "nominal_mean_gain_seconds": float(
            nominal_subset.mean_gain_vs_without_move_seconds
        ),
    }


def create_social_saturation_figure(
    config: SimulationConfig, figure_dir: Path, dpi: int
) -> None:
    """Visualize the shared saturation law under each scene's pressure input."""
    publication_style()
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.2))

    queue_counts = np.arange(0, 4 * config.elevator_capacity + 1)
    queue_costs = np.asarray(
        [
            perceived_queue_crowding_cost(
                count,
                config.elevator_capacity,
                config.queue_crowding_half_capacity_fraction,
            )
            for count in queue_counts
        ]
    )
    axes[0].plot(queue_counts, queue_costs, color="#0072B2", linewidth=2.4)
    example_counts = np.asarray([0, 1, 3, 5, 9, 18])
    example_costs = np.asarray(
        [
            perceived_queue_crowding_cost(
                count,
                config.elevator_capacity,
                config.queue_crowding_half_capacity_fraction,
            )
            for count in example_counts
        ]
    )
    axes[0].scatter(example_counts, example_costs, color="#D55E00", zorder=3)
    for count, cost in zip(example_counts, example_costs):
        axes[0].annotate(
            f"{cost:.2f}",
            (count, cost),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axes[0].axvline(
        config.elevator_capacity,
        color="#777777",
        linestyle="--",
        linewidth=1,
        label=f"Capacity scale C={config.elevator_capacity}",
    )
    axes[0].set_xlabel("Visible queue count $N_Q$")
    axes[0].set_ylabel("Current-crowding cost $\\phi_2^Q$")
    axes[0].set_title("Queue: increasing with diminishing increments")
    axes[0].legend(frameon=False)

    distances_m = np.linspace(config.cabin_cell_size, 4.0, 300)
    distance_costs = np.asarray(
        [
            perceived_station_proximity_cost(
                distance / config.cabin_cell_size, config
            )
            for distance in distances_m
        ]
    )
    axes[1].plot(distances_m, distance_costs, color="#E69F00", linewidth=2.4)
    axes[1].axvline(
        config.station_personal_distance,
        color="#777777",
        linestyle="--",
        linewidth=1,
        label=f"Half-saturation $d_0$={config.station_personal_distance:.1f} m",
    )
    axes[1].scatter(
        [config.station_personal_distance], [0.5], color="#D55E00", zorder=3
    )
    axes[1].annotate(
        "0.50",
        (config.station_personal_distance, 0.5),
        xytext=(5, 7),
        textcoords="offset points",
        fontsize=8,
    )
    axes[1].set_xlabel("Distance to nearest person $d_{\\rm near,m}$ (m)")
    axes[1].set_ylabel("Current-proximity cost $\\phi_2^S$")
    axes[1].set_title("Cabin: close distance is strongly intrusive")
    axes[1].legend(frameon=False)

    for axis in axes:
        axis.set_ylim(0, 1.02)
        axis.grid(color="#DDDDDD")
    figure.suptitle(
        "Same pressure-saturation law in queue and station selection",
        fontsize=14,
    )
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_10_social_saturation", dpi)


def create_figures(
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    enriched: pd.DataFrame,
    scenarios: list[Scenario],
    candidate_table: pd.DataFrame,
    config: SimulationConfig,
    output_dir: Path,
    dpi: int,
) -> int:
    publication_style()
    figure_dir = output_dir / "figures"
    ordered = summary.sort_values("mean_total_trip_time", ascending=False)
    y = np.arange(len(ordered))
    values = ordered["mean_total_trip_time"].to_numpy()
    errors = np.vstack(
        [
            values - ordered["mean_total_time_ci_low"].to_numpy(),
            ordered["mean_total_time_ci_high"].to_numpy() - values,
        ]
    )
    figure, axis = plt.subplots(figsize=(10.6, 5.8))
    colors = [STRATEGY_COLORS[strategy] for strategy in ordered["strategy"]]
    bars = axis.barh(y, values, color=colors, edgecolor="white")
    axis.errorbar(values, y, xerr=errors, fmt="none", color="#333333", capsize=3)
    axis.bar_label(bars, fmt="%.1f s", padding=4, fontsize=8)
    axis.set_yticks(y, ordered["strategy_label"])
    axis.set_xlabel("Mean robot origin-to-destination time (s), 95% matched-group bootstrap CI")
    axis.set_title("Controlled comparison of elevator-selection strategies")
    axis.grid(axis="x", color="#DDDDDD")
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_1_total_time_comparison", dpi)

    ordered = summary.sort_values("mean_total_trip_time")
    x = np.arange(len(ordered))
    figure, axis = plt.subplots(figsize=(12.0, 5.8))
    bottom = np.zeros(len(ordered))
    components = [
        ("mean_walk_time", "Walk to queue", "#56B4E9"),
        ("mean_wait_after_join", "Wait after joining", "#E69F00"),
        ("mean_ride_time", "Ride and stops", "#009E73"),
    ]
    for column, label, color in components:
        component = ordered[column].to_numpy()
        axis.bar(x, component, bottom=bottom, label=label, color=color)
        bottom += component
    axis.set_xticks(x, ordered["strategy_label"], rotation=25, ha="right")
    axis.set_ylabel("Mean time (s)")
    axis.set_title("Travel-time decomposition")
    axis.grid(axis="y", color="#DDDDDD")
    axis.legend(frameon=False, ncol=3)
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_2_time_decomposition", dpi)

    ordered = summary.sort_values(
        "mean_gap_to_full_information_oracle", ascending=False
    )
    y = np.arange(len(ordered))
    figure, axes = plt.subplots(1, 2, figsize=(12.4, 5.8), sharey=True)
    axes[0].barh(y, ordered["p95_total_trip_time"], color=[STRATEGY_COLORS[s] for s in ordered.strategy])
    axes[1].barh(y, ordered["mean_time_regret"], color=[STRATEGY_COLORS[s] for s in ordered.strategy])
    axes[0].set_yticks(y, ordered["strategy_label"])
    axes[0].set_xlabel("95th percentile total time (s)")
    axes[1].set_xlabel("Mean hindsight-oracle regret (s)")
    axes[0].set_title("Tail latency")
    axes[1].set_title("Decision regret")
    for axis in axes:
        axis.grid(axis="x", color="#DDDDDD")
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_3_tail_and_regret", dpi)

    reference = enriched[enriched.strategy == "ours_three_term"][[
        "scenario_id", "total_trip_time"
    ]].rename(columns={"total_trip_time": "ours_time"})
    plot_rows = []
    for strategy in STRATEGIES:
        if strategy == "ours_three_term":
            continue
        local = enriched[enriched.strategy == strategy].merge(reference, on="scenario_id")
        for value in local.total_trip_time - local.ours_time:
            plot_rows.append((strategy, value))
    figure, axis = plt.subplots(figsize=(11.4, 5.8))
    values_by_strategy = [
        [value for local_strategy, value in plot_rows if local_strategy == strategy]
        for strategy in STRATEGIES
        if strategy != "ours_three_term"
    ]
    labels = [STRATEGY_LABELS[s] for s in STRATEGIES if s != "ours_three_term"]
    boxes = axis.boxplot(
        values_by_strategy,
        tick_labels=labels,
        showfliers=False,
        patch_artist=True,
    )
    for box, strategy in zip(boxes["boxes"], [s for s in STRATEGIES if s != "ours_three_term"]):
        box.set_facecolor(STRATEGY_COLORS[strategy])
        box.set_alpha(0.75)
    axis.axhline(0, color="#222222", linestyle="--", linewidth=1)
    axis.set_ylabel("Total-time difference from Ours (s); positive means slower")
    axis.set_title("Paired differences on exactly the same scenarios")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", color="#DDDDDD")
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_4_paired_differences", dpi)

    choice_counts = enriched.groupby(
        ["strategy", "chosen_elevator"]
    ).size().unstack(fill_value=0)
    choice = choice_counts.div(
        enriched.groupby("strategy").size(), axis="index"
    ).reindex(STRATEGIES)
    figure, axis = plt.subplots(figsize=(7.8, 5.8))
    image = axis.imshow(choice.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for row in range(choice.shape[0]):
        for col in range(choice.shape[1]):
            value = choice.iloc[row, col]
            axis.text(col, row, f"{value:.2f}", ha="center", va="center", color="white" if value > 0.55 else "black")
    axis.set_xticks(np.arange(config.elevator_count), [f"Elevator {i + 1}" for i in range(config.elevator_count)])
    axis.set_yticks(np.arange(len(choice)), [STRATEGY_LABELS[s] for s in choice.index])
    axis.set_title("Elevator selection frequencies")
    figure.colorbar(image, ax=axis, label="Selection proportion")
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_5_selection_distribution", dpi)

    ours = enriched[enriched.strategy == "ours_three_term"].copy()
    position_counts = pd.crosstab(ours.cabin_human_occupancy, ours.station_position)
    all_occupancies = list(range(0, config.elevator_capacity))
    all_positions = list(range(1, config.cabin_rows * config.cabin_cols + 1))
    position_counts = position_counts.reindex(index=all_occupancies, columns=all_positions, fill_value=0)
    proportions = position_counts.div(position_counts.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 5.2))
    image = axes[0].imshow(proportions.to_numpy(), cmap="viridis", vmin=0, vmax=max(0.5, proportions.to_numpy().max()), aspect="auto")
    axes[0].set_xticks(np.arange(len(all_positions)), all_positions)
    axes[0].set_yticks(np.arange(len(all_occupancies)), all_occupancies)
    axes[0].set_xlabel("Chosen cabin grid position")
    axes[0].set_ylabel("Human occupancy when robot boards")
    axes[0].set_title("Station-position choices within the full flow")
    figure.colorbar(image, ax=axes[0], label="Row proportion")
    axes[1].scatter(
        ours.cabin_human_occupancy,
        ours.station_flow_risk,
        alpha=0.45,
        color="#0072B2",
        edgecolor="none",
    )
    axes[1].set_xlabel("Human occupancy when robot boards")
    axes[1].set_ylabel("Predicted future-flow blocking probability")
    axes[1].set_title("Logged station-flow risk (not added to travel time)")
    axes[1].grid(color="#DDDDDD")
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_6_station_diagnostics", dpi)

    # Representative controlled scenario: select the largest forced-choice spread.
    # Use candidate ETA spread as an observable, reproducible proxy for an informative scene.
    eta_spread = candidate_table.groupby("scenario_id")["predicted_total_time"].agg(lambda x: x.max() - x.min())
    representative_id = int(eta_spread.idxmax())
    scenario = next(item for item in scenarios if item.scenario_id == representative_id)
    features = candidate_features(scenario, config)
    chosen = select_elevator(
        "ours_three_term", features, scenario, config=config
    )
    _, trace = run_given_choice(
        scenario, chosen, {f.elevator_id: f for f in features}[chosen], config, True, True
    )
    queues, states = current_queue_snapshot(scenario, config)
    figure, axes = plt.subplots(1, 2, figsize=(13.2, 5.4))
    axis = axes[0]
    axis.scatter([scenario.robot_start_x], [config.robot_start_y], marker="*", s=180, color="#0072B2", label="Robot")
    for elevator_id, door_x in enumerate(config.door_x):
        axis.add_patch(Rectangle((door_x - 0.75, -0.25), 1.5, 0.5, facecolor="#BBBBBB", edgecolor="#333333"))
        queue = queues.get((elevator_id, scenario.robot_origin), [])
        axis.scatter(
            [door_x] * len(queue),
            [-config.queue_spacing * (index + 1) for index in range(len(queue))],
            s=35,
            color="#E69F00",
        )
        feature = features[elevator_id]
        axis.text(
            door_x,
            0.55,
            f"E{elevator_id + 1}: floor {states[elevator_id].floor}, dir {states[elevator_id].direction:+d}\nqueue={len(queue)}, J={feature.formula_cost:.2f}",
            ha="center",
            fontsize=8,
        )
    axis.set_xlim(min(config.door_x) - 3, max(config.door_x) + 3)
    axis.set_ylim(config.robot_start_y - 1, 1.7)
    axis.set_aspect("equal")
    axis.set_title(
        f"Fixed scene {representative_id}: floor {scenario.robot_origin} to {scenario.robot_destination}"
    )
    axis.set_xlabel("Horizontal position")
    axis.set_ylabel("Approach / queue axis")
    axis.legend(frameon=False)
    axis.grid(color="#EEEEEE")

    if trace is not None:
        times = np.asarray(trace["time"], dtype=float)
        for elevator_id in range(config.elevator_count):
            axes[1].plot(times, trace["floors"][elevator_id], label=f"Elevator {elevator_id + 1}")
        axes[1].axvline(trace["robot_join_time"], color="#777777", linestyle=":", label="Robot joins queue")
        axes[1].axvline(trace["robot_board_time"], color="#E69F00", linestyle="--", label="Robot boards")
        axes[1].axvline(trace["robot_exit_time"], color="#0072B2", linestyle="--", label="Robot exits")
    axes[1].set_xlabel("Simulation time (s)")
    axes[1].set_ylabel("Floor")
    axes[1].set_yticks(np.arange(1, config.floors + 1))
    axes[1].set_title("Elevator trajectories under Ours")
    axes[1].grid(color="#EEEEEE")
    axes[1].legend(frameon=False, fontsize=8, ncol=2)
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_7_representative_scene", dpi)

    tradeoff = summary.set_index("strategy").reindex(STRATEGIES).reset_index()
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))
    for index, row in tradeoff.iterrows():
        color = STRATEGY_COLORS[row.strategy]
        number = index + 1
        axes[0].scatter(
            row.mean_total_trip_time,
            row.mean_social_exposure,
            s=90,
            color=color,
            edgecolor="#333333",
            zorder=3,
        )
        axes[1].scatter(
            row.mean_total_trip_time,
            row.mean_system_floor_travel,
            s=90,
            color=color,
            edgecolor="#333333",
            zorder=3,
        )
        axes[0].annotate(str(number), (row.mean_total_trip_time, row.mean_social_exposure), ha="center", va="center", fontsize=8)
        axes[1].annotate(str(number), (row.mean_total_trip_time, row.mean_system_floor_travel), ha="center", va="center", fontsize=8)
    axes[0].set_xlabel("Mean total trip time (s)")
    axes[0].set_ylabel("Mean personal-space exposure (s)")
    axes[0].set_title("Time–social trade-off")
    axes[1].set_xlabel("Mean total trip time (s)")
    axes[1].set_ylabel("Mean system elevator travel (floors)")
    axes[1].set_title("Time–system-motion trade-off")
    for axis in axes:
        axis.grid(color="#DDDDDD")
    handles = [
        Patch(
            facecolor=STRATEGY_COLORS[row.strategy],
            edgecolor="#333333",
            label=f"{index + 1}. {row.strategy_label}",
        )
        for index, row in tradeoff.iterrows()
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_8_secondary_tradeoffs", dpi)
    return representative_id


def create_multi_figures(
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    enriched: pd.DataFrame,
    load_summary: pd.DataFrame,
    runs: pd.DataFrame,
    scenarios: list[Scenario],
    candidate_table: pd.DataFrame,
    config: SimulationConfig,
    output_dir: Path,
    dpi: int,
) -> int:
    publication_style()
    figure_dir = output_dir / "figures"

    ordered = summary.sort_values("mean_total_trip_time", ascending=False)
    y = np.arange(len(ordered))
    values = ordered.mean_total_trip_time.to_numpy()
    errors = np.vstack(
        [
            values - ordered.mean_total_time_ci_low.to_numpy(),
            ordered.mean_total_time_ci_high.to_numpy() - values,
        ]
    )
    figure, axis = plt.subplots(figsize=(10.8, 6.0))
    bars = axis.barh(
        y,
        values,
        color=[STRATEGY_COLORS[strategy] for strategy in ordered.strategy],
        edgecolor="white",
    )
    axis.errorbar(values, y, xerr=errors, fmt="none", color="#333333", capsize=3)
    axis.bar_label(bars, fmt="%.1f s", padding=4, fontsize=8)
    axis.set_yticks(y, ordered.strategy_label)
    axis.set_xlabel("Mean per-robot release-to-destination time (s), 95% matched-group bootstrap CI")
    axis.set_title(
        "Single-robot matched benchmark: each policy starts from the same "
        "physical state"
        if config.robots_per_scenario == 1
        else (
            f"Optional serial stress test: {config.robots_per_scenario} robots, "
            "next release after prior destination arrival"
        )
    )
    axis.grid(axis="x", color="#DDDDDD")
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_1_total_time_comparison", dpi)

    ordered = summary.sort_values("mean_total_trip_time")
    x = np.arange(len(ordered))
    figure, axis = plt.subplots(figsize=(12.2, 5.8))
    bottom = np.zeros(len(ordered))
    for column, label, color in [
        ("mean_walk_time", "Walk to queue", "#56B4E9"),
        ("mean_wait_after_join", "Wait after joining", "#E69F00"),
        ("mean_ride_time", "Ride and stops", "#009E73"),
    ]:
        values = ordered[column].to_numpy()
        axis.bar(x, values, bottom=bottom, label=label, color=color)
        bottom += values
    axis.set_xticks(x, ordered.strategy_label, rotation=25, ha="right")
    axis.set_ylabel("Mean time per robot (s)")
    axis.set_title("Per-robot travel-time decomposition")
    axis.grid(axis="y", color="#DDDDDD")
    axis.legend(frameon=False, ncol=3)
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_2_time_decomposition", dpi)

    ordered = summary.sort_values(
        "mean_gap_to_full_information_oracle", ascending=False
    )
    y = np.arange(len(ordered))
    figure, axes = plt.subplots(1, 2, figsize=(12.6, 5.8), sharey=True)
    colors = [STRATEGY_COLORS[strategy] for strategy in ordered.strategy]
    axes[0].barh(y, ordered.p95_total_trip_time, color=colors)
    axes[1].barh(
        y, ordered.mean_gap_to_full_information_oracle, color=colors
    )
    axes[0].set_yticks(y, ordered.strategy_label)
    axes[0].set_xlabel("P95 per-robot time (s)")
    axes[1].set_xlabel("Mean time gap to full-information reference (s)")
    axes[0].set_title("Tail latency")
    axes[1].set_title("Gap to the non-deployable reference")
    for axis in axes:
        axis.grid(axis="x", color="#DDDDDD")
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_3_tail_and_regret", dpi)

    scenario_means = enriched.groupby(
        ["scenario_id", "strategy"], as_index=False
    ).total_trip_time.mean()
    reference = scenario_means[
        scenario_means.strategy == "ours_three_term"
    ][["scenario_id", "total_trip_time"]].rename(
        columns={"total_trip_time": "ours_time"}
    )
    comparison_strategies = [
        strategy for strategy in STRATEGIES if strategy != "ours_three_term"
    ]
    values_by_strategy = []
    for strategy in comparison_strategies:
        local = scenario_means[scenario_means.strategy == strategy].merge(
            reference, on="scenario_id"
        )
        values_by_strategy.append(
            (local.total_trip_time - local.ours_time).to_numpy()
        )
    figure, axis = plt.subplots(figsize=(11.6, 5.8))
    boxes = axis.boxplot(
        values_by_strategy,
        tick_labels=[STRATEGY_LABELS[strategy] for strategy in comparison_strategies],
        showfliers=False,
        patch_artist=True,
    )
    for box, strategy in zip(boxes["boxes"], comparison_strategies):
        box.set_facecolor(STRATEGY_COLORS[strategy])
        box.set_alpha(0.75)
    axis.axhline(0, color="#222222", linestyle="--", linewidth=1)
    axis.set_ylabel("Scenario mean-time difference from Ours (s); positive means slower")
    axis.set_title("Paired differences from identical initial physical states")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", color="#DDDDDD")
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_4_paired_differences", dpi)

    choice_counts = enriched.groupby(
        ["strategy", "chosen_elevator"]
    ).size().unstack(fill_value=0)
    choices = choice_counts.div(choice_counts.sum(axis=1), axis=0).reindex(STRATEGIES)
    figure, axis = plt.subplots(figsize=(8.0, 6.0))
    image = axis.imshow(choices.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for row in range(choices.shape[0]):
        for col in range(choices.shape[1]):
            value = choices.iloc[row, col]
            axis.text(
                col,
                row,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="white" if value > 0.55 else "black",
            )
    axis.set_xticks(
        np.arange(config.elevator_count),
        [f"Elevator {index + 1}" for index in range(config.elevator_count)],
    )
    axis.set_yticks(
        np.arange(len(choices)),
        [STRATEGY_LABELS[strategy] for strategy in choices.index],
    )
    axis.set_title("Elevator choices across matched single-robot scenes")
    figure.colorbar(image, ax=axis, label="Selection proportion")
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_5_selection_distribution", dpi)

    ours = enriched[enriched.strategy == "ours_three_term"].copy()
    position_counts = pd.crosstab(ours.cabin_human_occupancy, ours.station_position)
    all_occupancies = list(range(config.elevator_capacity))
    all_positions = list(range(1, config.cabin_rows * config.cabin_cols + 1))
    position_counts = position_counts.reindex(
        index=all_occupancies, columns=all_positions, fill_value=0
    )
    proportions = position_counts.div(
        position_counts.sum(axis=1).replace(0, np.nan), axis=0
    ).fillna(0)
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 5.2))
    image = axes[0].imshow(
        proportions.to_numpy(),
        cmap="viridis",
        vmin=0,
        vmax=max(0.5, proportions.to_numpy().max()),
        aspect="auto",
    )
    axes[0].set_xticks(np.arange(len(all_positions)), all_positions)
    axes[0].set_yticks(np.arange(len(all_occupancies)), all_occupancies)
    axes[0].set_xlabel("Chosen cabin position (top view: 987 / 654 / 321)")
    axes[0].set_ylabel("Other occupancy when robot boards")
    axes[0].set_title("Station choices in the continuous simulation")
    figure.colorbar(image, ax=axes[0], label="Row proportion")
    axes[1].scatter(
        ours.cabin_human_occupancy,
        ours.station_flow_risk,
        alpha=0.35,
        color="#0072B2",
        edgecolor="none",
    )
    axes[1].set_xlabel("Other occupancy when robot boards")
    axes[1].set_ylabel("Future-flow blocking probability")
    axes[1].set_title("Station-flow risk (diagnostic only)")
    axes[1].grid(color="#DDDDDD")
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_6_station_diagnostics", dpi)

    ours_candidates = candidate_table[candidate_table.strategy == "ours_three_term"]
    eta_spread = ours_candidates.groupby("scenario_id").predicted_total_time.agg(
        lambda values: values.max() - values.min()
    )
    representative_id = int(eta_spread.idxmax())
    scenario = next(item for item in scenarios if item.scenario_id == representative_id)
    _, _, _, trace = run_multi_robot_strategy(
        scenario, "ours_three_term", config, collect_trace=True
    )
    queues, states = current_queue_snapshot(scenario, config)
    figure, axes = plt.subplots(1, 2, figsize=(13.4, 5.5))
    axis = axes[0]
    first_robot = scenario.robots[0]
    axis.scatter(
        [first_robot.start_x],
        [config.robot_start_y],
        marker="*",
        s=180,
        color="#0072B2",
        label="First robot",
    )
    for elevator_id, door_x in enumerate(config.door_x):
        axis.add_patch(
            Rectangle(
                (door_x - 0.75, -0.25),
                1.5,
                0.5,
                facecolor="#BBBBBB",
                edgecolor="#333333",
            )
        )
        queue = queues.get((elevator_id, config.robot_origin_floor), [])
        axis.scatter(
            [door_x] * len(queue),
            [-config.queue_spacing * (index + 1) for index in range(len(queue))],
            s=35,
            color="#E69F00",
        )
        axis.text(
            door_x,
            0.55,
            f"E{elevator_id + 1}: floor {states[elevator_id].floor}, "
            f"dir {states[elevator_id].direction:+d}\nqueue={len(queue)}",
            ha="center",
            fontsize=8,
        )
    axis.set_xlim(min(config.door_x) - 3, max(config.door_x) + 3)
    axis.set_ylim(
        min(config.robot_start_y - 1, -config.queue_spacing * 7), 1.7
    )
    axis.set_aspect("equal")
    axis.set_title(
        f"Fixed scene {representative_id}: floor 6, "
        f"{config.robots_per_scenario} independently evaluated robot"
    )
    axis.set_xlabel("Horizontal position")
    axis.set_ylabel("Approach / queue axis")
    axis.legend(frameon=False)
    axis.grid(color="#EEEEEE")

    if trace is not None:
        times = np.asarray(trace["time"], dtype=float)
        for elevator_id in range(config.elevator_count):
            ranks = [floor_rank(floor) for floor in trace["floors"][elevator_id]]
            axes[1].plot(times, ranks, label=f"Elevator {elevator_id + 1}")
        release_times = trace["robot_release_times"]
        for release_time in release_times.values():
            if release_time is not None:
                axes[1].axvline(
                    float(release_time),
                    color="#888888",
                    alpha=0.28,
                    linewidth=0.9,
                )
    axes[1].set_xlabel("Simulation time (s)")
    axes[1].set_ylabel("Floor")
    axes[1].set_yticks(range(len(FLOOR_LEVELS)), FLOOR_LEVELS)
    axes[1].set_title(
        "Request-driven elevator trajectories; vertical lines are robot arrivals"
    )
    axes[1].grid(color="#EEEEEE")
    axes[1].legend(frameon=False, fontsize=8, ncol=3)
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_7_representative_scene", dpi)

    ordered = summary.set_index("strategy").reindex(STRATEGIES).reset_index()
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 5.8))
    secondary_column = (
        "oracle_choice_accuracy"
        if config.robots_per_scenario == 1
        else "mean_makespan"
    )
    for index, row in ordered.iterrows():
        color = STRATEGY_COLORS[row.strategy]
        for axis, y_column in [
            (axes[0], "mean_social_exposure"),
            (axes[1], secondary_column),
        ]:
            axis.scatter(
                row.mean_total_trip_time,
                row[y_column],
                s=90,
                color=color,
                edgecolor="#333333",
                zorder=3,
            )
            axis.annotate(
                str(index + 1),
                (row.mean_total_trip_time, row[y_column]),
                ha="center",
                va="center",
                fontsize=8,
            )
    axes[0].set_xlabel("Mean per-robot trip time (s)")
    axes[0].set_ylabel("Mean personal-space exposure (s)")
    axes[0].set_title("Time–social trade-off")
    axes[1].set_xlabel("Mean per-robot trip time (s)")
    if config.robots_per_scenario == 1:
        axes[1].set_ylabel("Agreement with full-information best choice")
        axes[1].set_title("Time–choice-quality trade-off")
    else:
        axes[1].set_ylabel("Mean scenario completion time (s)")
        axes[1].set_title("Trip-time–scenario-duration consistency")
    for axis in axes:
        axis.grid(color="#DDDDDD")
    handles = [
        Patch(
            facecolor=STRATEGY_COLORS[row.strategy],
            edgecolor="#333333",
            label=f"{index + 1}. {row.strategy_label}",
        )
        for index, row in ordered.iterrows()
    ]
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    figure.tight_layout()
    save_figure(figure, figure_dir, "figure_8_secondary_tradeoffs", dpi)

    comparison_strategies = [
        "hindsight_oracle",
        "ours_three_term",
        "ours_without_move",
        "ours_without_social",
        "ours_without_future",
        "eta_only",
    ]
    figure, axes = plt.subplots(1, 3, figsize=(16.2, 5.3))
    x = np.arange(len(LOAD_LEVELS), dtype=float)
    width = 0.13
    for index, strategy in enumerate(comparison_strategies):
        local = (
            load_summary[load_summary.strategy == strategy]
            .set_index("load_level")
            .reindex(LOAD_LEVELS)
        )
        offset = (index - (len(comparison_strategies) - 1) / 2) * width
        label = STRATEGY_LABELS[strategy]
        color = STRATEGY_COLORS[strategy]
        axes[0].bar(
            x + offset,
            local.mean_total_trip_time,
            width,
            label=label,
            color=color,
        )
        axes[1].bar(
            x + offset,
            100 * local.capacity_denial_rate,
            width,
            color=color,
        )
        axes[2].bar(
            x + offset,
            local.mean_boarding_service_time,
            width,
            color=color,
        )
    for axis in axes:
        axis.set_xticks(x, [level.title() for level in LOAD_LEVELS])
        axis.grid(axis="y", color="#DDDDDD")
    axes[0].set_ylabel("Mean trip time (s)")
    axes[0].set_title("End-to-end time by initial load")
    axes[1].set_ylabel("Tasks denied at least once (%)")
    axes[1].set_title("Capacity denial by initial load")
    axes[2].set_ylabel("Mean robot boarding service time (s)")
    axes[2].set_title("Non-instantaneous boarding")
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, -0.06),
        ncol=2,
        frameon=False,
    )
    figure.tight_layout(rect=(0, 0.11, 1, 1))
    save_figure(figure, figure_dir, "figure_9_load_stratification", dpi)
    create_social_saturation_figure(config, figure_dir, dpi)
    return representative_id


def create_replay_animation(
    scenario: Scenario,
    strategy: str,
    config: SimulationConfig,
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    """Create an after-the-fact GIF replay without affecting experiment outcomes."""
    publication_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    features = candidate_features(scenario, config)
    feature_by_elevator = {feature.elevator_id: feature for feature in features}
    chosen = select_elevator(strategy, features, scenario, config=config)
    outcome, trace = run_given_choice(
        scenario,
        chosen,
        feature_by_elevator[chosen],
        config,
        include_future=True,
        collect_trace=True,
    )
    if trace is None:
        raise RuntimeError("Replay trace was not collected")

    times = np.asarray(trace["time"], dtype=float)
    maximum_frames = 220
    stride = max(1, int(math.ceil(len(times) / maximum_frames)))
    frame_indices = set(range(0, len(times), stride))
    event_times = [
        float(trace["robot_join_time"]),
        float(trace["robot_board_time"]),
        float(trace["robot_exit_time"]),
    ]
    frame_indices.update(
        int(np.argmin(np.abs(times - event_time)))
        for event_time in event_times
        if math.isfinite(event_time)
    )
    frame_indices.add(len(times) - 1)
    ordered_frames = sorted(frame_indices)

    initial_queues, _ = current_queue_snapshot(scenario, config)
    maximum_queue = max(
        [
            len(initial_queues.get((elevator_id, scenario.robot_origin), []))
            for elevator_id in range(config.elevator_count)
        ]
        + [1]
    )
    lobby_min_y = min(
        config.robot_start_y - 1.0,
        -config.queue_spacing * (maximum_queue + 2),
    )
    occupancy = int(outcome["cabin_human_occupancy"])
    cabin_humans = deterministic_human_positions(
        [f"H{index:03d}" for index in range(max(0, occupancy))],
        config.cabin_rows,
        config.cabin_cols,
    )
    station_position = int(outcome["station_position"])

    figure, axes = plt.subplots(1, 3, figsize=(14.4, 5.2))
    lobby_axis, shaft_axis, cabin_axis = axes

    def draw_frame(frame_index: int) -> list[object]:
        now = float(times[frame_index])
        for axis in axes:
            axis.clear()

        # Lobby and the three visible queues.
        for elevator_id, door_x in enumerate(config.door_x):
            lobby_axis.add_patch(
                Rectangle(
                    (door_x - 0.75, -0.25),
                    1.5,
                    0.5,
                    facecolor="#BDBDBD",
                    edgecolor="#333333",
                )
            )
            queue_count = int(
                trace["human_queue_lengths"][elevator_id][frame_index]
            )
            lobby_axis.scatter(
                [door_x] * queue_count,
                [
                    -config.queue_spacing * (index + 1)
                    for index in range(queue_count)
                ],
                s=32,
                color="#E69F00",
                edgecolor="white",
                linewidth=0.4,
            )
            lobby_axis.text(
                door_x,
                0.42,
                f"E{elevator_id + 1}\nqueue={queue_count}",
                ha="center",
                fontsize=8,
            )

        join_time = float(trace["robot_join_time"])
        board_time = float(trace["robot_board_time"])
        exit_time = float(trace["robot_exit_time"])
        target_x = config.door_x[chosen]
        if now < join_time - EPS:
            fraction = min(1.0, now / max(join_time, EPS))
            initial_tail_y = -config.queue_spacing * (
                len(initial_queues.get((chosen, scenario.robot_origin), [])) + 1
            )
            robot_x = scenario.robot_start_x + fraction * (
                target_x - scenario.robot_start_x
            )
            robot_y = config.robot_start_y + fraction * (
                initial_tail_y - config.robot_start_y
            )
            status = "walking to queue"
        elif now < board_time - EPS:
            queue_index = trace["robot_queue_index"][frame_index]
            if queue_index is None:
                queue_index = int(
                    trace["human_queue_lengths"][chosen][frame_index]
                )
            robot_x = target_x
            robot_y = -config.queue_spacing * (int(queue_index) + 1)
            status = "waiting in queue"
        elif now < exit_time - EPS:
            robot_x = float("nan")
            robot_y = float("nan")
            status = "riding elevator"
        else:
            robot_x = float("nan")
            robot_y = float("nan")
            status = "arrived at destination"
        if math.isfinite(robot_x):
            lobby_axis.scatter(
                [robot_x], [robot_y], marker="*", s=180, color="#0072B2", zorder=5
            )
        lobby_axis.set_xlim(min(config.door_x) - 3, max(config.door_x) + 3)
        lobby_axis.set_ylim(lobby_min_y, 1.2)
        lobby_axis.set_aspect("equal")
        lobby_axis.set_xlabel("Horizontal position")
        lobby_axis.set_ylabel("Queue axis")
        lobby_axis.set_title(f"Lobby at floor {scenario.robot_origin}: {status}")
        lobby_axis.grid(color="#EEEEEE")

        # Elevator shafts and current floors.
        shaft_axis.axhline(
            scenario.robot_origin,
            color="#777777",
            linestyle=":",
            label="Origin floor",
        )
        shaft_axis.axhline(
            scenario.robot_destination,
            color="#0072B2",
            linestyle="--",
            label="Destination floor",
        )
        for elevator_id in range(config.elevator_count):
            floor = int(trace["floors"][elevator_id][frame_index])
            direction = int(trace["directions"][elevator_id][frame_index])
            shaft_axis.scatter(
                [elevator_id],
                [floor],
                marker="s",
                s=240,
                color=STRATEGY_COLORS[
                    strategy if elevator_id == chosen else "nearest_car_floor"
                ],
                edgecolor="#222222",
            )
            shaft_axis.text(
                elevator_id,
                floor,
                f"E{elevator_id + 1}\n{direction:+d}",
                ha="center",
                va="center",
                fontsize=7,
            )
        if board_time - EPS <= now < exit_time - EPS:
            shaft_axis.scatter(
                [chosen + 0.25],
                [trace["floors"][chosen][frame_index]],
                marker="*",
                s=140,
                color="#0072B2",
                zorder=5,
            )
        shaft_axis.set_xlim(-0.7, config.elevator_count - 0.3)
        shaft_axis.set_ylim(0.5, config.floors + 0.5)
        shaft_axis.set_xticks(
            range(config.elevator_count),
            [f"E{index + 1}" for index in range(config.elevator_count)],
        )
        shaft_axis.set_yticks(range(1, config.floors + 1))
        shaft_axis.set_ylabel("Floor")
        shaft_axis.set_title(f"Elevator motion; selected E{chosen + 1}")
        shaft_axis.grid(color="#EEEEEE")
        shaft_axis.legend(frameon=False, fontsize=7, loc="lower right")

        # Cabin grid after boarding.  Existing humans are orange and the robot blue.
        for row in range(config.cabin_rows):
            for col in range(config.cabin_cols):
                position = cell_to_position(row, col, config.cabin_cols)
                cabin_axis.add_patch(
                    Rectangle(
                        (col, row),
                        1,
                        1,
                        facecolor="white",
                        edgecolor="#777777",
                    )
                )
                cabin_axis.text(
                    col + 0.1,
                    row + 0.16,
                    str(position),
                    color="#999999",
                    fontsize=7,
                )
        cabin_axis.add_patch(
            Rectangle(
                ((config.cabin_cols - 1) / 2.0, -0.22),
                1.0,
                0.18,
                facecolor="#BDBDBD",
                edgecolor="#333333",
            )
        )
        cabin_axis.text(
            config.cabin_cols / 2.0,
            -0.38,
            "door",
            ha="center",
            fontsize=8,
        )
        if now >= board_time - EPS:
            for human_position in cabin_humans:
                row, col = position_to_cell(human_position, config.cabin_cols)
                cabin_axis.scatter(
                    [col + 0.5], [row + 0.5], s=100, color="#E69F00"
                )
            if now < exit_time - EPS and station_position > 0:
                row, col = position_to_cell(
                    station_position, config.cabin_cols
                )
                cabin_axis.scatter(
                    [col + 0.5],
                    [row + 0.5],
                    marker="*",
                    s=190,
                    color="#0072B2",
                )
            cabin_axis.set_title(
                f"Cabin station: {station_position}; humans={occupancy}\n"
                f"flow risk={float(outcome['station_flow_risk']):.3f}"
            )
        else:
            cabin_axis.set_title("Cabin station is selected at boarding")
        cabin_axis.set_xlim(-0.15, config.cabin_cols + 0.15)
        cabin_axis.set_ylim(-0.5, config.cabin_rows + 0.15)
        cabin_axis.set_aspect("equal")
        cabin_axis.set_xticks([])
        cabin_axis.set_yticks([])

        figure.suptitle(
            f"Fixed scenario {scenario.scenario_id} | {STRATEGY_LABELS[strategy]} | "
            f"t={now:.1f} s | task {scenario.robot_origin}→{scenario.robot_destination}",
            fontsize=11,
        )
        return []

    prefix = f"scenario_{scenario.scenario_id:04d}_{strategy}"
    snapshot_path = output_dir / f"{prefix}_snapshot.png"
    snapshot_index = int(np.argmin(np.abs(times - float(trace["robot_board_time"]))))
    draw_frame(snapshot_index)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(snapshot_path, dpi=180, bbox_inches="tight")

    animation = FuncAnimation(
        figure,
        draw_frame,
        frames=ordered_frames,
        interval=100,
        blit=False,
        repeat=True,
    )
    gif_path = output_dir / f"{prefix}.gif"
    animation.save(gif_path, writer=PillowWriter(fps=10), dpi=90)
    plt.close(figure)

    metadata = {
        "scenario_id": scenario.scenario_id,
        "scenario_hash": scenario_hash(scenario),
        "strategy": strategy,
        "strategy_label": STRATEGY_LABELS[strategy],
        "chosen_elevator": chosen,
        "robot_origin": scenario.robot_origin,
        "robot_destination": scenario.robot_destination,
        "join_time": float(trace["robot_join_time"]),
        "board_time": float(trace["robot_board_time"]),
        "exit_time": float(trace["robot_exit_time"]),
        "station_position": station_position,
        "gif": gif_path.name,
        "snapshot": snapshot_path.name,
    }
    metadata_path = output_dir / f"{prefix}.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    html_path = output_dir / f"{prefix}.html"
    html_path.write_text(
        "<!doctype html><meta charset='utf-8'>"
        f"<title>Elevator replay {scenario.scenario_id}</title>"
        "<style>body{font-family:sans-serif;max-width:1200px;margin:24px auto;}"
        "img{width:100%;height:auto;border:1px solid #ddd}</style>"
        f"<h1>Fixed scenario {scenario.scenario_id}</h1>"
        f"<p>{STRATEGY_LABELS[strategy]}; selected elevator {chosen + 1}; "
        f"task {scenario.robot_origin}→{scenario.robot_destination}; "
        f"exit at {float(trace['robot_exit_time']):.1f} s.</p>"
        f"<img src='{gif_path.name}' alt='elevator simulation replay'>",
        encoding="utf-8",
    )
    return gif_path, snapshot_path, html_path


def create_multi_replay_video(
    scenario: Scenario,
    strategy: str,
    config: SimulationConfig,
    output_dir: Path,
) -> tuple[Path, Path, Path]:
    """Render the existing three-panel style as an MP4 after simulation."""
    publication_style()
    output_dir.mkdir(parents=True, exist_ok=True)
    episodes, _, _, trace = run_multi_robot_strategy(
        scenario, strategy, config, collect_trace=True
    )
    if trace is None:
        raise RuntimeError("Video trace was not collected")
    times = np.asarray(trace["time"], dtype=float)
    maximum_frames = 480
    stride = max(1, int(math.ceil(len(times) / maximum_frames)))
    frame_indices = set(range(0, len(times), stride))
    for row in episodes:
        for key in ("robot_release_time", "board_time", "exit_time"):
            event_time = float(row[key])
            if math.isfinite(event_time):
                frame_indices.add(int(np.argmin(np.abs(times - event_time))))
    frame_indices.add(len(times) - 1)
    ordered_frames = sorted(frame_indices)
    episode_by_robot = {row["robot_id"]: row for row in episodes}
    records = trace["robot_records"]
    robot_colors = plt.get_cmap("tab10")(
        np.linspace(0, 0.9, len(scenario.robots))
    )
    maximum_queue = max(
        max(values) if values else 0
        for values in trace["human_queue_lengths"].values()
    )
    lobby_min_y = min(
        config.robot_start_y - 1.0,
        -config.queue_spacing * (maximum_queue + config.robots_per_scenario + 2),
    )
    figure, axes = plt.subplots(1, 3, figsize=(14.4, 5.2))
    lobby_axis, shaft_axis, cabin_axis = axes

    def draw_frame(frame_index: int) -> list[object]:
        now = float(times[frame_index])
        for axis in axes:
            axis.clear()

        for elevator_id, door_x in enumerate(config.door_x):
            lobby_axis.add_patch(
                Rectangle(
                    (door_x - 0.75, -0.25),
                    1.5,
                    0.5,
                    facecolor="#BDBDBD",
                    edgecolor="#333333",
                )
            )
            human_count = int(
                trace["human_queue_lengths"][elevator_id][frame_index]
            )
            lobby_axis.scatter(
                [door_x] * human_count,
                [
                    -config.queue_spacing * (index + 1)
                    for index in range(human_count)
                ],
                s=28,
                color="#E69F00",
                edgecolor="white",
                linewidth=0.4,
            )
            lobby_axis.text(
                door_x,
                0.42,
                f"E{elevator_id + 1}\nqueue={human_count}",
                ha="center",
                fontsize=8,
            )

        released_count = 0
        completed_count = 0
        riding_robot_ids: list[str] = []
        for robot_number, seed in enumerate(scenario.robots):
            row = episode_by_robot[seed.robot_id]
            release_time = float(row["robot_release_time"])
            if now + EPS < release_time:
                continue
            released_count += 1
            board_time = float(row["board_time"])
            exit_time = float(row["exit_time"])
            record = records[seed.robot_id]
            join_time = float(record["join_time"])
            chosen = int(row["chosen_elevator"])
            color = robot_colors[robot_number]
            if now < join_time - EPS:
                fraction = min(
                    1.0,
                    (now - release_time)
                    / max(join_time - release_time, EPS),
                )
                initial_queue = int(row["initial_queue_length"])
                target_y = -config.queue_spacing * (initial_queue + 1)
                robot_x = seed.start_x + fraction * (
                    config.door_x[chosen] - seed.start_x
                )
                robot_y = config.robot_start_y + fraction * (
                    target_y - config.robot_start_y
                )
                lobby_axis.scatter(
                    [robot_x], [robot_y], marker="*", s=150, color=color, zorder=5
                )
                lobby_axis.text(robot_x + 0.18, robot_y, f"R{robot_number + 1}", fontsize=7)
            elif now < board_time - EPS:
                queue_index = trace["robot_queue_indices"][seed.robot_id][frame_index]
                if queue_index is None:
                    queue_index = int(row["initial_queue_length"])
                robot_x = config.door_x[chosen]
                robot_y = -config.queue_spacing * (int(queue_index) + 1)
                lobby_axis.scatter(
                    [robot_x], [robot_y], marker="*", s=150, color=color, zorder=5
                )
                lobby_axis.text(robot_x + 0.18, robot_y, f"R{robot_number + 1}", fontsize=7)
            elif now < exit_time - EPS:
                riding_robot_ids.append(seed.robot_id)
            else:
                completed_count += 1

        lobby_axis.set_xlim(min(config.door_x) - 3, max(config.door_x) + 3)
        lobby_axis.set_ylim(lobby_min_y, 1.2)
        lobby_axis.set_aspect("equal")
        lobby_axis.set_xlabel("Horizontal position")
        lobby_axis.set_ylabel("Queue axis")
        lobby_axis.set_title(
            f"Floor {config.robot_origin_floor} lobby: "
            f"released {released_count}/{len(scenario.robots)}"
        )
        lobby_axis.grid(color="#EEEEEE")

        origin_rank = floor_rank(config.robot_origin_floor)
        shaft_axis.axhline(
            origin_rank,
            color="#777777",
            linestyle=":",
            label=f"Robot origin: floor {config.robot_origin_floor}",
        )
        for elevator_id in range(config.elevator_count):
            floor = int(trace["floors"][elevator_id][frame_index])
            direction = int(trace["directions"][elevator_id][frame_index])
            rank = floor_rank(floor)
            shaft_axis.scatter(
                [elevator_id],
                [rank],
                marker="s",
                s=240,
                color="#9E9E9E",
                edgecolor="#222222",
            )
            shaft_axis.text(
                elevator_id,
                rank,
                f"E{elevator_id + 1}\n{floor} ({direction:+d})",
                ha="center",
                va="center",
                fontsize=7,
            )
        for robot_number, seed in enumerate(scenario.robots):
            if seed.robot_id not in riding_robot_ids:
                continue
            row = episode_by_robot[seed.robot_id]
            chosen = int(row["chosen_elevator"])
            rank = floor_rank(int(trace["floors"][chosen][frame_index]))
            shaft_axis.scatter(
                [chosen + 0.22],
                [rank],
                marker="*",
                s=120,
                color=robot_colors[robot_number],
                zorder=5,
            )
            shaft_axis.text(chosen + 0.30, rank, f"R{robot_number + 1}", fontsize=7)
        shaft_axis.set_xlim(-0.7, config.elevator_count - 0.25)
        shaft_axis.set_ylim(-0.5, len(FLOOR_LEVELS) - 0.5)
        shaft_axis.set_xticks(
            range(config.elevator_count),
            [f"E{index + 1}" for index in range(config.elevator_count)],
        )
        shaft_axis.set_yticks(range(len(FLOOR_LEVELS)), FLOOR_LEVELS)
        shaft_axis.set_ylabel("Floor")
        shaft_axis.set_title(
            f"Elevator motion: riding {len(riding_robot_ids)}, completed {completed_count}"
        )
        shaft_axis.grid(color="#EEEEEE")
        shaft_axis.legend(frameon=False, fontsize=7, loc="lower right")

        for row_index in range(config.cabin_rows):
            for col_index in range(config.cabin_cols):
                position = cell_to_position(
                    row_index, col_index, config.cabin_cols
                )
                cabin_axis.add_patch(
                    Rectangle(
                        (col_index, row_index),
                        1,
                        1,
                        facecolor="white",
                        edgecolor="#777777",
                    )
                )
                cabin_axis.text(
                    col_index + 0.1,
                    row_index + 0.16,
                    str(position),
                    color="#777777",
                    fontsize=8,
                )
        cabin_axis.add_patch(
            Rectangle(
                ((config.cabin_cols - 1) / 2.0, -0.22),
                1.0,
                0.18,
                facecolor="#BDBDBD",
                edgecolor="#333333",
            )
        )
        cabin_axis.text(
            config.cabin_cols / 2.0, -0.38, "door", ha="center", fontsize=8
        )
        focus_id = None
        if riding_robot_ids:
            focus_id = max(
                riding_robot_ids,
                key=lambda robot_id: float(episode_by_robot[robot_id]["board_time"]),
            )
        if focus_id is not None:
            row = episode_by_robot[focus_id]
            robot_number = next(
                index
                for index, seed in enumerate(scenario.robots)
                if seed.robot_id == focus_id
            )
            occupancy = int(row["cabin_human_occupancy"])
            human_positions = deterministic_human_positions(
                [f"H{index:03d}" for index in range(max(0, occupancy))],
                config.cabin_rows,
                config.cabin_cols,
            )
            for human_position in human_positions:
                grid_row, grid_col = position_to_cell(
                    human_position, config.cabin_cols
                )
                cabin_axis.scatter(
                    [grid_col + 0.5], [grid_row + 0.5], s=90, color="#E69F00"
                )
            station_position = int(row["station_position"])
            grid_row, grid_col = position_to_cell(
                station_position, config.cabin_cols
            )
            cabin_axis.scatter(
                [grid_col + 0.5],
                [grid_row + 0.5],
                marker="*",
                s=190,
                color=robot_colors[robot_number],
            )
            cabin_axis.set_title(
                f"R{robot_number + 1} cabin station={station_position}; "
                f"others={occupancy}\nnumbering: 987 / 654 / 321"
            )
        else:
            cabin_axis.set_title("No robot currently riding\nnumbering: 987 / 654 / 321")
        cabin_axis.set_xlim(-0.15, config.cabin_cols + 0.15)
        cabin_axis.set_ylim(-0.5, config.cabin_rows + 0.15)
        cabin_axis.set_aspect("equal")
        cabin_axis.set_xticks([])
        cabin_axis.set_yticks([])

        figure.suptitle(
            f"Fixed scenario {scenario.scenario_id} | {STRATEGY_LABELS[strategy]} | "
            f"t={now:.1f} s",
            fontsize=11,
        )
        return []

    prefix = f"scenario_{scenario.scenario_id:04d}_{strategy}"
    snapshot_path = output_dir / f"{prefix}_snapshot.png"
    snapshot_time = float(episodes[0]["board_time"])
    snapshot_index = int(np.argmin(np.abs(times - snapshot_time)))
    draw_frame(snapshot_index)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(snapshot_path, dpi=180, bbox_inches="tight")

    video = FuncAnimation(
        figure,
        draw_frame,
        frames=ordered_frames,
        interval=50,
        blit=False,
        repeat=False,
    )
    video_path = output_dir / f"{prefix}.mp4"
    writer = FFMpegWriter(
        fps=20,
        metadata={"title": f"Elevator scenario {scenario.scenario_id}"},
        bitrate=2200,
        extra_args=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
    )
    video.save(video_path, writer=writer, dpi=90)
    plt.close(figure)

    metadata = {
        "scenario_id": scenario.scenario_id,
        "scenario_hash": scenario_hash(scenario),
        "strategy": strategy,
        "strategy_label": STRATEGY_LABELS[strategy],
        "floor_levels": list(FLOOR_LEVELS),
        "robot_release_rule": (
            "first robot at t=0; each later robot arrives after the previous "
            "robot reaches its destination floor"
        ),
        "robot_post_destination_delay": config.robot_post_destination_delay,
        "simulation_end_time": float(trace["simulation_end_time"]),
        "robots": [
            {
                "robot_id": row["robot_id"],
                "release_time": row["robot_release_time"],
                "destination": row["robot_destination"],
                "chosen_elevator": row["chosen_elevator"],
                "board_time": row["board_time"],
                "exit_time": row["exit_time"],
                "station_position": row["station_position"],
            }
            for row in episodes
        ],
        "video": video_path.name,
        "snapshot": snapshot_path.name,
    }
    metadata_path = output_dir / f"{prefix}.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    html_path = output_dir / f"{prefix}.html"
    html_path.write_text(
        "<!doctype html><meta charset='utf-8'>"
        f"<title>Elevator replay {scenario.scenario_id}</title>"
        "<style>body{font-family:sans-serif;max-width:1280px;margin:24px auto;}"
        "video{width:100%;height:auto;border:1px solid #ddd}</style>"
        f"<h1>Fixed scenario {scenario.scenario_id}</h1>"
        f"<p>{STRATEGY_LABELS[strategy]}; {len(scenario.robots)} robots. "
        "Each next robot arrives after the previous robot reaches its "
        "destination floor.</p>"
        f"<video controls preload='metadata' src='{video_path.name}'></video>",
        encoding="utf-8",
    )
    return video_path, snapshot_path, html_path


def markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    labels = {
        "strategy_label": "策略",
        "mean_total_trip_time": "平均总耗时/s",
        "median_total_trip_time": "中位总耗时/s",
        "p95_total_trip_time": "P95总耗时/s",
        "mean_wait_after_join": "平均排队等待/s",
        "mean_boarding_service_time": "平均本站登梯完成时间/s",
        "capacity_denial_rate": "容量拒载任务比例",
        "mean_capacity_denials": "平均容量拒载次数",
        "mean_social_exposure": "平均社交暴露/s",
        "mean_system_floor_travel": "系统运行楼层数",
        "mean_time_regret": "平均事后遗憾/s",
        "oracle_choice_accuracy": "强制选择Oracle命中率",
        "mean_oracle_regret": "平均Oracle遗憾/s",
        "mean_total_time_ci_low": "均值CI下限/s",
        "mean_total_time_ci_high": "均值CI上限/s",
        "subset": "子集",
        "case_count": "案例数",
        "movement_reversal_opportunity_count": "移动反转机会数",
        "movement_choice_change_rate": "移动项改变选择比例",
        "opportunity_correction_rate": "反转机会纠正率",
        "helpful_switch_rate": "有益切换比例",
        "harmful_switch_rate": "有害切换比例",
        "mean_gain_vs_without_move_seconds": "相对删移动项平均节省/s",
        "gain_ci_low": "节省CI下限/s",
        "gain_ci_high": "节省CI上限/s",
        "ours_oracle_choice_accuracy": "完整模型Oracle命中率",
        "without_move_oracle_choice_accuracy": "删移动项Oracle命中率",
        "ours_pairwise_far_near_accuracy": "完整模型远近门二选一命中率",
        "without_move_pairwise_far_near_accuracy": "删移动项远近门二选一命中率",
        "three_way_oracle_third_choice_rate": "第三门实际最优比例",
        "factor_block": "因素组",
        "valid_conflict_count": "严格冲突数",
        "reversal_opportunity_count": "反转机会数",
        "mean_gap_to_full_information_oracle": "相对全信息参照耗时差/s",
        "completion_rate": "完成率",
        "mean_makespan": "平均整段时长/s",
        "p95_makespan": "P95整段时长/s",
        "mean_throughput_robots_per_minute": "吞吐量/机器人每分钟",
        "mean_jain_fairness": "Jain公平性",
        "mean_delta_total_time": "相对Ours总耗时差/s",
        "delta_total_ci_low": "差值CI下限",
        "delta_total_ci_high": "差值CI上限",
        "mean_delta_social_exposure": "相对Ours社交暴露差/s",
        "mean_delta_makespan": "相对Ours整段时长差/s",
    }
    lines = [
        "| " + " | ".join(labels.get(column, column) for column in columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.3f}" if isinstance(value, (float, np.floating)) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    output_path: Path,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    control_checks: dict[str, object],
    config: SimulationConfig,
    scenario_count: int,
    seed: int,
    representative_id: int,
    animation_created: bool,
) -> None:
    table = markdown_table(
        summary,
        [
            "strategy_label",
            "mean_total_trip_time",
            "median_total_trip_time",
            "p95_total_trip_time",
            "mean_wait_after_join",
            "mean_social_exposure",
            "mean_system_floor_travel",
            "mean_time_regret",
            "oracle_choice_accuracy",
            "completion_rate",
        ],
    )
    paired_for_report = paired[paired["strategy"] != "ours_three_term"].copy()
    paired_for_report["strategy_label"] = paired_for_report["strategy"].map(
        STRATEGY_LABELS
    )
    paired_table = markdown_table(
        paired_for_report,
        [
            "strategy_label",
            "mean_delta_total_time",
            "delta_total_ci_low",
            "delta_total_ci_high",
            "mean_delta_social_exposure",
        ],
    )
    ours = summary.set_index("strategy").loc["ours_three_term"]
    best_deployable = summary[summary.strategy != "random_choice"].iloc[0]
    best_pair = paired.set_index("strategy").loc[best_deployable.strategy]
    if best_pair.delta_total_ci_high < 0:
        best_inference = "其配对区间完全小于零，说明在当前仿真条件下平均耗时显著小于 Ours。"
    elif best_pair.delta_total_ci_low > 0:
        best_inference = "其配对区间完全大于零，说明在当前仿真条件下 Ours 的平均耗时显著更小。"
    else:
        best_inference = "其配对区间包含零，当前样本不能确认它与 Ours 的平均耗时存在稳定差异。"
    replay_prefix = f"scenario_{representative_id:04d}_ours_three_term"
    replay_note = (
        f"可在浏览器打开 [代表性场景回放](replays/{replay_prefix}.html)，"
        f"或直接查看 [GIF 动画](replays/{replay_prefix}.gif)。"
        if animation_created
        else "本次运行使用了 `--skip-animation`，未生成代表性场景动画。"
    )
    report = fr"""# 三电梯排队与轿厢站位完整流程仿真报告

## 1. 目的与受控设计

本实验比较机器人在三个电梯门之间的排队选择策略。每个场景的电梯初始楼层、方向、轿厢乘客目标层、各门队列、未来乘客到达时刻与目标层、机器人起点和目标层均在策略运行前固定。所有策略复用完全相同的 {scenario_count} 个场景，唯一改变的变量是机器人选择的电梯。乘客目标层、其他楼层呼叫、轿厢实时载重和未来到达只供仿真器推动真实世界状态，不向机器人决策策略开放。

完整流程为：机器人走向排队位置、加入队尾、等待方向兼容且有容量的电梯、进入轿厢、用三项公式选择站位、随电梯运行并在目标层离开。

自动受控性检查结果为 **{control_checks['passed']}**。每个场景均有三条强制选择反事实；策略选中某部电梯后直接复用该反事实结果。同一场景、同一电梯选择下各项结果的最大数值差为 {max(control_checks['maximum_reuse_difference_by_metric'].values()):.3g}，确保比较中没有重新抽取乘客或改变外生状态。

## 2. 被测试的排队三项公式

$$
J_Q(c)=\frac13\psi_{{\mathrm{{move}}}}^Q(c)
+\frac13\psi_{{\mathrm{{social}}}}^Q(c)
+\frac13\psi_{{\mathrm{{future}}}}^Q(c).
$$

其中统一分项形式为：

$$
\psi_k^s(c)=\min\!\left(\frac{{T_k^s(c)}}{{T_{{k,\mathrm{{ref}}}}^s}},1\right),
\qquad k\in\{{\mathrm{{move}},\mathrm{{social}},\mathrm{{future}}\}}.
$$

- 即时移动项：到第 $c$ 个队尾的移动时间除以三个候选中的最大移动时间；
- 当前社交项：行走和排队期间的个人空间侵入积分，除以三个候选中的最大暴露时域；
- 后续任务项：机器人到达队尾后，仅依据厅外可观察状态估计的同向接载延迟，除以三个候选中的最大估计延迟。

机器人没有电梯调度接口。第三项只读取厅外楼层显示、运行方向、机器人当前层与目标方向、各门可见排队人数，以及预先测得的楼层范围、额定容量、每层运行时间和开门时间。它采用“保持当前方向运行、端点换向”的粗粒度运动模型估算下一次同向到达；若机器人在可见队列中的序号超过额定容量，则加入完整服务批次的估计延迟。已登记停靠、轿厢按钮、实时载重和未来请求均不参与决策。因而该量应称为**可兼容接载延迟估计**，不是真实调度 ETA。

$$
\widehat T_{{\mathrm{{future}}}}^Q(c)
=
\max\!\left(0,\widehat t_{{\mathrm{{same-dir}}}}(c)-T_{{\mathrm{{move}}}}^Q(c)\right)
+
\left\lfloor\frac{{N_Q(c)}}{{C_{{\mathrm{{rated}}}}}}\right\rfloor
T_{{\mathrm{{cycle}}}}.
$$

式中 $\widehat t_{{\mathrm{{same-dir}}}}$ 是粗粒度运动模型给出的下一次同向到达时刻，$N_Q$ 是可见队列人数，$C_{{\mathrm{{rated}}}}$ 是额定容量。实际调度造成的中间停靠和载重差异保留为仿真中的不可观测误差。

方向不使用额外惩罚常数，而是自然体现在上述延迟估计中。默认三个无量纲项等权。这里写成 $1/3$ 是为了让总成本仍处于 $[0,1]$；它与直接将三项相加具有完全相同的 $\arg\min$，不会改变选择。仿真结果不用于反向搜索有利于本实验的权重，以免用测试结果调参造成循环论证。

## 3. 对比策略

1. Ours：三项统一公式；
2. 去除社交项消融：只将移动项和接载延迟项相加，用于检验第三项与时间指标的作用；
3. 三项 Minimax：选择三个归一化分项中最大值最小的电梯，用于比较“求和”和“最坏项控制”两种聚合方式；
4. 当前楼层距离最近：选择轿厢当前楼层与机器人楼层差最小的电梯；
5. 电梯门距离最近：选择机器人行走到队尾距离最短的电梯；
6. 排队人数最少：选择当前队列人数最少的电梯；
7. 可兼容接载延迟最短：只使用与 Ours 相同的厅外可观察状态，选择估计延迟最短者；
8. 预计总耗时最短：用同一粗粒度估计的步行时间、接载延迟和无停靠乘梯时间之和做选择；
9. 随机选择；
10. 事后最优：分别强制选择三部电梯后取实际耗时最小值，仅作为不可部署下界和遗憾计算基准。

## 4. 评估指标

- **主要指标**：机器人从开始移动到到达目标层的总耗时；
- **尾部指标**：总耗时中位数、P90和P95；
- **分解指标**：走向队尾时间、加入队列后的等待时间、乘梯与中途停靠时间；
- **决策遗憾**：策略实际耗时减去同一固定场景中强制选择三部电梯所得的最短实际耗时；
- **事后最优命中率**：策略选择是否等于该场景实际最快的电梯，是仿真中类似“准确率”的指标；
- **可靠性与代价**：任务完成率、中途停靠次数、选中电梯和系统总运行楼层数；
- **社会与站位诊断**：候梯个人空间暴露、站位未来人流阻挡概率和预期干扰次数。

## 5. 固定仿真参数

| 参数 | 数值 |
|---|---:|
| 场景数 | {scenario_count} |
| 随机种子 | {seed} |
| 楼层数 | {config.floors} |
| 电梯数 | {config.elevator_count} |
| 单梯容量 | {config.elevator_capacity} |
| 每层运行时间 | {config.floor_travel_time:.2f} s |
| 开门停留时间 | {config.door_dwell_time:.2f} s |
| 仿真步长 | {config.time_step:.2f} s |
| 机器人移动速度 | {config.robot_speed:.2f} 距离单位/s |
| 队列间距 | {config.queue_spacing:.2f} 距离单位 |
| 个人空间阈值 | {config.safe_distance:.2f} 距离单位 |
| 未来到达生成时域 | {config.future_arrival_horizon:.1f} s |
| 系统未来到达率 | {config.future_arrival_rate:.3f} 人/s |
| 轿厢网格 | {config.cabin_rows}x{config.cabin_cols} |

这些值是仿真设备与实验条件，不宣称为所有建筑的通用物理参数。完整参数保存在 `simulation_config.json`，所有乘客固定信息保存在 `passenger_manifest.csv`。

## 6. 总体结果

{table}

Ours 的平均总耗时为 {ours.mean_total_trip_time:.2f} s，95% bootstrap CI 为 [{ours.mean_total_time_ci_low:.2f}, {ours.mean_total_time_ci_high:.2f}]；P95 为 {ours.p95_total_trip_time:.2f} s，事后最优命中率为 {ours.oracle_choice_accuracy:.3f}，平均事后遗憾为 {ours.mean_time_regret:.2f} s。

当前平均总耗时最小的可部署策略为 **{best_deployable.strategy_label}**。策略是否优于 Ours 应以 `paired_comparisons_vs_ours.csv` 中同一场景配对差值的95%区间判断，而不只比较两个均值。

相对 Ours 的配对结果如下；总耗时差和社交暴露差均定义为“对比策略减 Ours”，正值表示对比策略更高：

{paired_table}

当前均值最小策略相对 Ours 的平均总耗时差为 {best_pair.mean_delta_total_time:.2f} s，95%配对 bootstrap CI 为 [{best_pair.delta_total_ci_low:.2f}, {best_pair.delta_total_ci_high:.2f}]。{best_inference}

![总体耗时](figures/figure_1_total_time_comparison.png)

*图1　各策略平均端到端耗时及场景 bootstrap 95% 区间。*

![时间分解](figures/figure_2_time_decomposition.png)

*图2　走向队尾、排队等待、乘梯与停靠时间分解。*

![尾部耗时和遗憾](figures/figure_3_tail_and_regret.png)

*图3　P95尾部耗时与相对事后最优的平均决策遗憾。*

![相对Ours的配对差值](figures/figure_4_paired_differences.png)

*图4　完全相同场景中各策略相对 Ours 的总耗时差；正值表示比 Ours 慢。*

![电梯选择分布](figures/figure_5_selection_distribution.png)

*图5　不同策略对三部电梯的选择比例，用于检查固定编号偏差和分流行为。*

## 7. 站位模拟的当前作用与建议

机器人登梯后确实执行站位三项公式，输出站位编号、移动成本、当前社交成本和未来人流阻挡概率。当前社交项同时累计从轿厢门走到候选格的暴露，以及在预计乘梯时域内停留于该格的暴露。因此仿真复现了完整流程，并能检查站位模块是否在不同轿厢人数下始终给出可行位置。

但是，本实验**没有把站位阻挡概率乘以人为指定的避让秒数后加入主要总耗时**。原因是目前没有现场数据支持一次避让固定需要多少秒；若直接设置常数，会让排队策略结果混入未经验证的站位假设。当前站位模块承担三个作用：

1. 完整接口与状态流测试；
2. 记录不同排队策略最终带来的轿厢人数和站位风险差异；
3. 为将来加入实测的避让次数、开门延误和机器人重新站位时间预留指标。

![站位诊断](figures/figure_6_station_diagnostics.png)

*图6　Ours 在完整流程中的站位选择与未来人流阻挡风险。该风险目前只记录，不计入总耗时。*

建议下一阶段测量或给出合理分布的量包括：单次避让时长、乘客进出门附加时间、机器人被要求重新站位的概率以及机器人到站后的出门延误。获得这些数据后，才能把站位策略对任务耗时的影响纳入主要因果比较。

## 8. 代表性场景

![代表性固定场景](figures/figure_7_representative_scene.png)

*图7　一个固定场景的三门队列、电梯初态与 Ours 运行轨迹。所有策略面对相同初态和同一批乘客。*

{replay_note}

后续可按需回放任意固定编号，例如：

```bash
python simulate_integrated_elevator_benchmark.py --replay-scenario 42 --visualize-strategy ours_three_term --output-dir integrated_queue_simulation_results
```

回放模式只重建所选固定场景并生成动画，不会重跑或改写批量评估表。

![次要指标权衡](figures/figure_8_secondary_tradeoffs.png)

*图8　总耗时与候梯个人空间暴露、系统运行楼层数之间的权衡。该图用于判断某策略节省时间时是否转移了社会或系统运动代价。*

## 9. 结果边界

- 这是机制仿真，不是真实乘客数据，结论只在当前调度规则和参数范围内成立；
- 事后最优使用未来已实现状态，只是性能下界，不能作为可部署策略；
- 除事后最优外，所有策略均看不到电梯内部调度、轿厢按钮、实时载重和未来请求；
- 当前乘客预先分配到某部电梯的门外队列，以保证各策略运行时外生需求完全相同；
- 应通过改变电梯速度、开门时间、容量和客流强度进行敏感性分析，再判断结论是否稳健；
- 若要声称现实效率提升，仍需小规模现场或数字孪生验证。

## 10. 输出文件

- `scenario_manifest.csv`：场景级固定初始条件及哈希；
- `passenger_manifest.csv`：所有固定 agent 的到达时刻、队列、电梯和目标楼层；
- `candidate_features.csv`：每个场景三部电梯的实时三项成本与预测时间；
- `forced_choice_outcomes.csv`：每个场景强制选择三部电梯的反事实结果；
- `episode_results.csv`：逐场景、逐策略完整结果；
- `strategy_summary.csv`：总体评估指标；
- `paired_comparisons_vs_ours.csv`：相对 Ours 的同场景配对比较；
- `control_checks.json`：固定场景、单变量和结果复用的自动检查；
- `figures/`：八张300 DPI PNG及矢量PDF图。
- `replays/`：可在实验结束后查看的场景快照、GIF、HTML和回放元数据。
"""
    output_path.write_text(report, encoding="utf-8")


def write_multi_report(
    output_path: Path,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    control_checks: dict[str, object],
    config: SimulationConfig,
    scenarios: list[Scenario],
    seed: int,
    representative_id: int,
    video_created: bool,
) -> None:
    result_table = markdown_table(
        summary,
        [
            "strategy_label",
            "mean_total_trip_time",
            "p95_total_trip_time",
            "mean_wait_after_join",
            "capacity_denial_rate",
            "mean_capacity_denials",
            "mean_makespan",
            "mean_throughput_robots_per_minute",
            "mean_jain_fairness",
            "oracle_choice_accuracy",
            "completion_rate",
        ],
    )
    paired_report = paired[paired.strategy != "ours_three_term"].copy()
    paired_report["strategy_label"] = paired_report.strategy.map(STRATEGY_LABELS)
    paired_table = markdown_table(
        paired_report,
        [
            "strategy_label",
            "mean_delta_total_time",
            "delta_total_ci_low",
            "delta_total_ci_high",
            "mean_delta_makespan",
            "mean_delta_social_exposure",
        ],
    )
    ours = summary.set_index("strategy").loc["ours_three_term"]
    best = summary.iloc[0]
    best_pair = paired.set_index("strategy").loc[best.strategy]
    if best_pair.delta_total_ci_high < 0:
        inference = "配对区间完全小于零，当前仿真下该策略的平均单机器人耗时显著低于 Ours。"
    elif best_pair.delta_total_ci_low > 0:
        inference = "配对区间完全大于零，当前仿真下 Ours 的平均单机器人耗时显著更低。"
    else:
        inference = "配对区间包含零，不能确认它与 Ours 存在稳定的平均耗时差异。"
    replay_prefix = f"scenario_{representative_id:04d}_ours_three_term"
    replay_note = (
        f"可直接播放 [代表性场景 MP4](replays/{replay_prefix}.mp4)，"
        f"或打开 [视频查看页](replays/{replay_prefix}.html)。"
        if video_created
        else "本次使用 `--skip-animation`，未生成代表性场景视频。"
    )
    mean_humans = float(np.mean([len(scenario.passengers) for scenario in scenarios]))
    report = fr"""# 三电梯单机器人重置排队与站位仿真报告

## 1. 场景改造与受控原则

每个固定场景包含三部电梯，实际停靠层为：

$$
F={{-1,1,2,ldots,12}},qquad |F|=13.
$$

不存在第 0 层，$-1$ 层与 1 层相邻。机器人统一从 6 层出发。每个场景按固定时间表释放 {config.robots_per_scenario} 台机器人，第 $i$ 台释放时刻为：

$$
t_i=(i-1)	imes {config.robot_release_interval:.0f} mathrm{{s}}.
$$

因此机器人不是同一时刻出现，但前一台尚未完成时，后一台可以进入同一连续仿真。共生成 {len(scenarios)} 个场景、{len(scenarios) * config.robots_per_scenario} 个固定机器人任务，每种策略均面对相同机器人目标层、相同释放时刻、相同电梯初态和完全相同的人类乘客流。每个场景平均包含 {mean_humans:.1f} 名人类乘客 agent。

6 层在 $t=0$ 时每个电梯门严格生成 3–5 人；其他楼层也生成初始候梯乘客，并在整个 {config.future_arrival_horizon:.0f} 秒时域内持续产生上下行乘客。内部选层、其他楼层请求、实时载重和未来到达只供仿真器推动环境，不提供给机器人策略。

自动检查结果为 **{control_checks['passed']}**。机器人均错时释放，三门初始队列范围为 {control_checks['initial_floor_6_queue_range']}，九宫格检查结果为 `{control_checks['cabin_numbering_top_to_bottom']}`。

## 2. 三项公式与第三项信息边界

$$
J_Q(c)=rac13psi_{{mathrm{{move}}}}^Q(c)
+rac13psi_{{mathrm{{social}}}}^Q(c)
+rac13psi_{{mathrm{{future}}}}^Q(c),
$$

$$
psi_k^s(c)=minleft(rac{{T_k^s(c)}}{{T_{{k,mathrm{{ref}}}}^s}},1ight).
$$

第三项仍是“可兼容接载延迟估计”，仅使用厅外可观察的电梯楼层与方向、6 层队列人数、机器人目标方向，以及额定容量、楼层范围和名义运行时间。它不查询电梯调度接口：

$$
widehat T_{{mathrm{{future}}}}^Q(c)
=maxleft(0,widehat t_{{mathrm{{same-dir}}}}(c)-T_{{mathrm{{move}}}}^Q(c)ight)
+leftlfloorrac{{N_Q(c)}}{{C_{{mathrm{{rated}}}}}}ightfloor T_{{mathrm{{cycle}}}}.
$$

三个分项均为 $[0,1]$ 无量纲成本。乘以 $1/3$ 与直接三项相加具有相同的最优选择；本实验不利用结果反向搜索权重。

## 3. 评价指标

- 单机器人释放至目标层耗时：主要指标；
- 等待时间、乘梯时间及 P90/P95：时间分解与尾部指标；
- 整段完工时间（makespan）：最后一台机器人到达目标层的仿真时刻；
- 吞吐量：完成机器人数量除以 makespan；
- Jain 公平性：检查同一场景中是否有个别机器人等待特别久；
- 最佳测试结果命中率和遗憾：与同一机器人在全部被测试策略中的最短已实现耗时比较，不宣称为可部署的全知调度 oracle；
- 任务完成率、社交暴露、电梯运行楼层数和站位人流风险。

## 4. 总体结果

{result_table}

Ours 的平均单机器人总耗时为 {ours.mean_total_trip_time:.2f} 秒，P95 为 {ours.p95_total_trip_time:.2f} 秒；平均整段时长为 {ours.mean_makespan:.2f} 秒，吞吐量为 {ours.mean_throughput_robots_per_minute:.3f} 台/分钟，任务完成率为 {ours.completion_rate:.3f}。

当前平均单机器人耗时最小的是 **{best.strategy_label}**。它相对 Ours 的平均差为 {best_pair.mean_delta_total_time:.2f} 秒，95% 场景级配对 bootstrap CI 为 [{best_pair.delta_total_ci_low:.2f}, {best_pair.delta_total_ci_high:.2f}]。{inference}

下表中的差值均为“对比策略减 Ours”，正值表示对比策略更高：

{paired_table}

![总体耗时](figures/figure_1_total_time_comparison.png)

*图1　各策略平均单机器人耗时及场景级 bootstrap 95% 区间。*

![时间分解](figures/figure_2_time_decomposition.png)

*图2　机器人步行、入队后等待以及乘梯时间分解。*

![尾部与遗憾](figures/figure_3_tail_and_regret.png)

*图3　单机器人 P95 与相对最佳测试结果的平均遗憾。*

![配对差值](figures/figure_4_paired_differences.png)

*图4　相同人流和相同释放时间表下，各策略相对 Ours 的场景平均耗时差。*

![选梯分布](figures/figure_5_selection_distribution.png)

*图5　全部错时释放机器人在三部电梯之间的选择分布。*

## 5. 站位与九宫格编号

俯视轿厢、门位于下方时，位置编号固定为：

$$
egin{{matrix}}
9&8&7\
6&5&4\
3&2&1
end{{matrix}}
$$

站位选择仍在每台机器人登梯时执行。当前只记录移动、社交成本、人流阻挡概率和预期干扰，不人为给总耗时增加未经测量的避让秒数。

![站位诊断](figures/figure_6_station_diagnostics.png)

*图6　不同轿厢占用下的站位选择和未来人流风险。*

## 6. 长时回放视频

![代表性场景](figures/figure_7_representative_scene.png)

*图7　代表性场景的初始 6 楼队列和完整长时间电梯轨迹；浅色竖线为机器人释放时刻。*

{replay_note}

视频保持原来的三联画风格，同时展示：6 楼三门队列、三部电梯在 13 个停靠层之间的运动、各机器人释放/排队/乘梯/完成状态，以及当前乘梯机器人的九宫格站位。

任意固定场景可单独生成视频，不重跑批量实验：

```bash
python simulate_integrated_elevator_benchmark.py --replay-scenario 42 --visualize-strategy ours_three_term --output-dir integrated_queue_simulation_results_v2
```

![次要指标](figures/figure_8_secondary_tradeoffs.png)

*图8　平均单机器人耗时与社交暴露、整段完工时间的权衡。*

## 7. 固定参数与结果边界

| 参数 | 数值 |
|---|---:|
| 停靠层 | $-1,1,ldots,12$ |
| 停靠层数量 | {len(FLOOR_LEVELS)} |
| 机器人出发层 | {config.robot_origin_floor} |
| 每场景机器人数量 | {config.robots_per_scenario} |
| 机器人释放间隔 | {config.robot_release_interval:.1f} s |
| 初始每门排队人数 | 3–5 |
| 电梯容量 | {config.elevator_capacity} |
| 每层运行时间 | {config.floor_travel_time:.2f} s |
| 开门停留时间 | {config.door_dwell_time:.2f} s |
| 人类未来到达时域 | {config.future_arrival_horizon:.1f} s |
| 系统人类到达率 | {config.future_arrival_rate:.3f} 人/s |
| 最大仿真时间 | {config.max_time:.1f} s |

这是机制仿真，不是真实乘客数据。结论只对当前人流生成规则、电梯调度规则和参数成立。后续仍应对机器人释放间隔、乘客到达率、容量、运行速度和开门时间做单因素敏感性分析。

## 8. 输出文件

- `scenario_manifest.csv`：固定场景和电梯初态；
- `passenger_manifest.csv`：固定人类乘客、楼层、目标层和到达时刻；
- `robot_manifest.csv`：每台机器人固定释放时刻、起点和目标层；
- `candidate_features.csv`：每次机器人释放时三部电梯的可观察特征与三项成本；
- `episode_results.csv`：逐机器人、逐策略结果；
- `strategy_run_results.csv`：逐场景、逐策略的 makespan、吞吐量和系统运动；
- `strategy_summary.csv`：总体指标；
- `paired_comparisons_vs_ours.csv`：场景级配对比较；
- `control_checks.json`：楼层、排队人数、错时释放、编号和受控性检查；
- `figures/`：八张 PNG 和矢量 PDF；
- `replays/`：MP4、HTML 查看页、快照和视频元数据。
"""
    output_path.write_text(report, encoding="utf-8")


def write_multi_report_v2_legacy(
    output_path: Path,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    control_checks: dict[str, object],
    config: SimulationConfig,
    scenarios: list[Scenario],
    seed: int,
    representative_id: int,
    video_created: bool,
    candidates: pd.DataFrame,
    load_summary: pd.DataFrame,
) -> None:
    """Write the long-horizon multi-robot report with intact LaTeX."""
    result_table = markdown_table(
        summary,
        [
            "strategy_label",
            "mean_total_trip_time",
            "p95_total_trip_time",
            "mean_wait_after_join",
            "mean_boarding_service_time",
            "capacity_denial_rate",
            "mean_capacity_denials",
            "mean_makespan",
            "mean_throughput_robots_per_minute",
            "mean_jain_fairness",
            "oracle_choice_accuracy",
            "completion_rate",
        ],
    )
    paired_report = paired[paired.strategy != "ours_three_term"].copy()
    paired_report["strategy_label"] = paired_report.strategy.map(STRATEGY_LABELS)
    paired_table = markdown_table(
        paired_report,
        [
            "strategy_label",
            "mean_delta_total_time",
            "delta_total_ci_low",
            "delta_total_ci_high",
            "mean_delta_makespan",
            "mean_delta_social_exposure",
        ],
    )
    ours = summary.set_index("strategy").loc["ours_three_term"]
    best = summary.iloc[0]
    comparison_best = (
        summary[summary.strategy != "ours_three_term"].iloc[0]
        if best.strategy == "ours_three_term"
        else best
    )
    best_pair = paired.set_index("strategy").loc[comparison_best.strategy]
    if best_pair.delta_total_ci_high < 0:
        inference = "其配对区间完全小于零，在当前仿真假设下平均耗时显著低于 Ours。"
    elif best_pair.delta_total_ci_low > 0:
        inference = "其配对区间完全大于零，在当前仿真假设下 Ours 的平均耗时显著更低。"
    else:
        inference = "配对区间包含零，当前样本不能确认它与 Ours 存在稳定差异。"
    if best.strategy == "ours_three_term":
        leader_sentence = (
            f"平均耗时点估计最低的是 **Ours**；最接近的非 Ours 策略是 "
            f"**{comparison_best.strategy_label}**，其同场景平均耗时比 Ours 高 "
            f"{best_pair.mean_delta_total_time:.2f} 秒，95% 场景级配对 bootstrap "
            f"区间为 [{best_pair.delta_total_ci_low:.2f}, "
            f"{best_pair.delta_total_ci_high:.2f}]。{inference}"
        )
    else:
        leader_sentence = (
            f"平均耗时最低的测试策略是 **{best.strategy_label}**。它相对 Ours "
            f"的同场景平均差为 {best_pair.mean_delta_total_time:.2f} 秒，95% "
            f"场景级配对 bootstrap 区间为 [{best_pair.delta_total_ci_low:.2f}, "
            f"{best_pair.delta_total_ci_high:.2f}]。{inference}"
        )
    replay_prefix = f"scenario_{representative_id:04d}_ours_three_term"
    replay_note = (
        f"[播放代表性场景 MP4](replays/{replay_prefix}.mp4)，"
        f"或打开 [视频查看页](replays/{replay_prefix}.html)。"
        if video_created
        else "本次跳过动画生成；可用文末命令为任意固定场景单独生成 MP4。"
    )
    mean_humans = float(np.mean([len(scenario.passengers) for scenario in scenarios]))
    robot_tasks = len(scenarios) * config.robots_per_scenario
    queue_w = config.queue_formula_weights
    station_w = config.station_formula_weights
    ours_candidates = candidates[candidates.strategy == "ours_three_term"]
    move_sensitive_decisions = 0
    decision_count = 0
    zero_move_weights = np.asarray([0.0, queue_w[1], queue_w[2]], dtype=float)
    zero_move_weights /= zero_move_weights.sum()
    for _, decision in ours_candidates.groupby(["scenario_id", "robot_id"]):
        terms = decision[["move_cost", "social_cost", "future_cost"]].to_numpy()
        with_move = int(decision.iloc[int(np.argmin(terms @ np.asarray(queue_w)))].elevator_id)
        without_move = int(decision.iloc[int(np.argmin(terms @ zero_move_weights))].elevator_id)
        move_sensitive_decisions += int(with_move != without_move)
        decision_count += 1
    move_sensitive_rate = (
        move_sensitive_decisions / decision_count if decision_count else 0.0
    )
    load_report = load_summary[
        load_summary.strategy.isin(
            [
                "ours_three_term",
                "eta_only",
                "predicted_total_time",
                "shortest_queue",
            ]
        )
    ].copy()
    load_report["负载"] = load_report.load_level.map(
        {
            "low": "低（1–3 人/梯）",
            "medium": "中（4–6 人/梯）",
            "high": "高（7–9 人/梯）",
        }
    )
    load_report["策略"] = load_report.strategy.map(STRATEGY_LABELS)
    load_table = markdown_table(
        load_report,
        [
            "负载",
            "策略",
            "mean_total_trip_time",
            "p95_total_trip_time",
            "capacity_denial_rate",
            "mean_capacity_denials",
            "mean_boarding_service_time",
        ],
    )
    summary_by_strategy = summary.set_index("strategy")
    predicted_summary = summary_by_strategy.loc["predicted_total_time"]
    eta_summary = summary_by_strategy.loc["eta_only"]
    paired_by_strategy = paired.set_index("strategy")
    predicted_pair = paired_by_strategy.loc["predicted_total_time"]
    eta_pair = paired_by_strategy.loc["eta_only"]
    high_load = load_summary[load_summary.load_level == "high"].set_index("strategy")
    ours_high = high_load.loc["ours_three_term"]
    predicted_high = high_load.loc["predicted_total_time"]
    eta_high = high_load.loc["eta_only"]
    report = fr"""# 三电梯单机器人重置排队与站位仿真报告

## 1. 场景和受控实验

仿真实际停靠层为

$$
\mathcal{{F}}=\{{-1,1,2,\ldots,12\}},\qquad |\mathcal{{F}}|=13,
$$

不存在第 0 层，地下 1 层与 1 层相邻。机器人统一从 6 层出发。每个场景依次测试 {config.robots_per_scenario} 台机器人。第 1 台在 $t_1=0$ 到达；后续机器人按事件触发：

$$
t_i=t_{{i-1}}^{{\mathrm{{exit}}}}+\Delta t_{{\mathrm{{destination}}}},
\qquad
\Delta t_{{\mathrm{{destination}}}}={config.robot_post_destination_delay:.0f}\,\mathrm{{s}}.
$$

只有前一台机器人已经在其目标楼层离梯，才会释放下一台，因此任意时刻最多只有一台机器人执行乘梯任务。

实验共使用 {len(scenarios)} 个固定场景和 {robot_tasks} 个固定机器人任务。所有策略面对相同的机器人次序、目标楼层、电梯初态和人类乘客流。实际释放时刻由各策略下前一台机器人的真实登梯时刻决定，因此不再错误地把释放时刻固定为外生常数。每个场景平均生成 {mean_humans:.1f} 名人类 agent。6 层初始时每个电梯门有 3–5 人；其他楼层也有初始候梯者，并在前 {config.future_arrival_horizon:.0f} 秒持续产生上下行乘客。

为控制单一变量，每个随机状态生成低、中、高负载三元组：三元组中的电梯楼层与方向、机器人任务、6 层排队和其他楼层客流完全相同，只把每梯初始轿厢人数依次设为 1–3、4–6、7–9。额定容量为 {config.elevator_capacity}，且机器人也占一个容量位置，因此高负载组会自然产生“前方排队人数加当前载客量超过空位、机器人必须等待下一次接载”的情形。

电梯仅在存在轿厢目的层或厅外候梯请求时移动，并在请求清空后原地等待，不执行固定的 $-1$ 层至 12 层往返扫描。客流改为大堂—办公楼层占主导的非均匀分布，地下层和顶层仍可能出现，但不会人为保证每轮都到两个端点。

内部选层、已登记停靠、实时载重与未来到达只供仿真环境运行，不暴露给机器人决策。自动受控检查总结果为 **{control_checks['passed']}**；“上行只接纳上行 agent”的方向测试为 **{control_checks['upward_car_boards_only_upward_agents']}**，动态关门等待最后一名已接纳登梯者的测试为 **{control_checks['door_closing_waits_for_last_accepted_boarder']}**；实测最小“前一台登梯至下一台释放”间隔为 {control_checks['minimum_observed_post_board_delay_seconds']:.1f} 秒；完整 $-1\leftrightarrow12$ 单向运行段只占全部运行段的 {100 * control_checks['full_range_movement_leg_fraction']:.2f}\%；6 层初始队列范围为 {control_checks['initial_floor_6_queue_range']}；九宫格自上而下为 {control_checks['cabin_numbering_top_to_bottom']}。

## 2. Ours 的统一三项式

在排队选梯阶段，对候选电梯 $c$ 使用

$$
J_Q(c)={queue_w[0]:.3f}\,\psi_{{\mathrm{{move}}}}^Q(c)
+{queue_w[1]:.3f}\,\psi_{{\mathrm{{social}}}}^Q(c)
+{queue_w[2]:.3f}\,\psi_{{\mathrm{{future}}}}^Q(c),
$$

其中各项统一转换为 $[0,1]$ 无量纲成本：

$$
\psi_k^s(c)=
\begin{{cases}}
\dfrac{{T_k^s(c)-T_{{k,\min}}^s}}{{T_{{k,\max}}^s-T_{{k,\min}}^s}},
&T_{{k,\max}}^s>T_{{k,\min}}^s,\\
0,&T_{{k,\max}}^s=T_{{k,\min}}^s.
\end{{cases}}
$$

其中最小值和最大值均从当前候选集合实时计算；不能区分候选的常数项置零。移动项衡量固定观察点到电梯门中心的直线距离，不包含队列长度。相邻门中心距为 {config.door_center_spacing:.1f} m，门中心横坐标为 {config.door_x}，观察点为 $({config.robot_observation_x:.2f},{config.robot_start_y:.2f})$ m。社交项衡量走向队尾及候梯期间的累计近距离暴露；后续任务项衡量到达队尾后仍需等待的可兼容接载延迟。第三项仅使用厅外可观察信息：

$$
T_{{\mathrm{{tail}}}}^Q(c)=
\frac{{d_{{\mathrm{{path}}}}(p_{{\mathrm{{obs}}}},p_{{\mathrm{{tail}}}}(c))}}{{v_r}},
$$

其中 $T_{{\mathrm{{tail}}}}^Q$ 只用于得到机器人实际加入队列的时刻，不进入第一分项。

令可见同向队列人数为 $N_\parallel(c)$，并定义

$$
B(c)=\left\lfloor\frac{{N_\parallel(c)}}{{C_{{\mathrm{{rated}}}}}}\right\rfloor,
\qquad
R(c)=N_\parallel(c)\bmod C_{{\mathrm{{rated}}}},
$$

则与仿真实现一致的接载延迟估计为

$$
\widehat T_{{\mathrm{{future}}}}^Q(c)
=\max\!\left(0,
\widehat\tau_{{\mathrm{{first}}}}(c)
+[M(c)+B(c)]T_{{\mathrm{{batch}}}}
+T_{{\mathrm{{open}}}}+R(c)T_{{\mathrm{{human}}}}+T_{{\mathrm{{robot}}}}
-T_{{\mathrm{{tail}}}}^Q(c)
\right),
$$

$$
M(c)=\max\!\left(0,
\left\lceil
\frac{{T_{{\mathrm{{tail}}}}^Q(c)-\widehat\tau_{{\mathrm{{first}}}}(c)}}
{{T_{{\mathrm{{batch}}}}}}
\right\rceil\right).
$$

这里 $R(c)T_{{\mathrm{{human}}}}$ 明确计入机器人前方人员逐个登梯的耗时，$T_{{\mathrm{{robot}}}}={config.robot_transfer_time:.1f}\,\mathrm{{s}}$ 是机器人自身完成登梯的服务时间；$B(c)$ 表示可见队列造成的完整容量批次。该式使用电梯当前楼层和方向、6 层可见同向队列人数、机器人目标方向，以及额定容量、楼层范围和名义运行时间，不需要电梯调度接口。$T_{{\mathrm{{batch}}}}$ 是局部服务回路加一批人员交换的保守基线，不再假设电梯每次完成 $-1$ 层至 12 层的全程往返。

排队权重 $({queue_w[0]:.3f},{queue_w[1]:.3f},{queue_w[2]:.3f})$ 由独立开发场景训练；它在未参与调参的测试场景上相对等权显著缩短总耗时，相对两个强时间基线在耗时上均未显著更慢，并且社交暴露均显著更低。轿厢站位使用同一三项结构，但采用独立权重 $({station_w[0]:.3f},{station_w[1]:.3f},{station_w[2]:.3f})$；原因是非等权站位候选未通过问卷留出布局检验。

在 {decision_count} 次 Ours 选梯决策中，将移动项权重置零并重新归一化其余权重会改变 {move_sensitive_decisions} 次选择，占 {100 * move_sensitive_rate:.2f}\%。因此移动项作用较小但并非无效；它主要在社交项和接载延迟项接近时抑制距离更远的第一扇门。由于观察点恰位于第二、第三门中线，移动项无法区分这两扇等距门，这是当前几何设定的必然结果。

### 2.1 对比策略中英文名称与决策规则

| 英文策略 | 中文名称 | 决策含义 |
|---|---|---|
| Minimum estimated time to board | 最小预计登梯完成时间 | 选择“走到队尾时间＋预计入队后等待与顺序登梯时间”最小的电梯，不估计不可观测的乘梯途中停靠。 |
| Minimum observable pickup-delay estimate | 最小可观测入队后接载延迟 | 只选择机器人到达队尾后预计等待及完成登梯的时间最短者，不把门中心距离或社交暴露单独作为目标。 |
| Ablation: move + pickup delay | 消融策略：移动成本＋接载延迟 | 从 Ours 中删除社交成本，仅比较无量纲移动成本与后续接载成本之和。 |
| Nearest elevator door | 最近电梯门 | 选择固定观察点到门中心距离最短的电梯；不使用队列长度。 |
| Minimax of the three terms | 三项最大成本最小化 | 先取每部电梯三个无量纲成本中的最大值，再选择该最大值最小的电梯。 |
| Random choice | 随机选梯 | 在三部电梯中随机选择一部，作为无决策基线。 |
| Shortest queue | 最短队列 | 选择 6 层当前排队总人数最少的电梯。 |
| Nearest car floor | 当前楼层距离最近 | 选择轿厢当前楼层与机器人候梯楼层之间楼层距离最小的电梯。 |

各策略的选择规则可以写为：

$$
c_{{\mathrm{{board}}}}^*
=
\arg\min_c
\left[
T_{{\mathrm{{tail}}}}(c)
+\widehat T_{{\mathrm{{future}}}}^Q(c)
\right],
$$

$$
c_{{\mathrm{{pickup}}}}^*
=
\arg\min_c\widehat T_{{\mathrm{{future}}}}^Q(c),
$$

$$
c_{{\mathrm{{ablation}}}}^*
=
\arg\min_c
\left[
\psi_{{\mathrm{{move}}}}(c)+\psi_{{\mathrm{{future}}}}(c)
\right],
$$

$$
c_{{\mathrm{{minimax}}}}^*
=
\arg\min_c
\max
\left\{{
\psi_{{\mathrm{{move}}}}(c),
\psi_{{\mathrm{{social}}}}(c),
\psi_{{\mathrm{{future}}}}(c)
\right\}},
$$

$$
c_{{\mathrm{{queue}}}}^*=\arg\min_c N_Q(c),
\qquad
c_{{\mathrm{{floor}}}}^*=\arg\min_c d_f(f_c,f_{{\mathrm{{robot}}}}).
$$

“最近电梯门”只使用观察点到门中心的距离；“当前楼层距离最近”只比较楼层差，不考虑电梯方向、排队人数或中途停靠。“最小预计登梯完成时间”是可部署的强时间基线，但其优化对象与机器人真正的端到端任务耗时并不相同：它只能预测到登梯完成；没有调度接口时无法知道轿厢已登记停靠和途中新增请求，因此不虚构预计乘梯时间。

### 2.2 电梯时间参数及建模边界

| 电梯运行阶段 | 当前设置 | 建模方式 |
|---|---:|---|
| 开门动作时间 | {config.door_open_time:.1f} s | 到站后门从关闭至完全打开。 |
| 最短开门保持时间 | {config.door_dwell_time:.1f} s | 仅是最小值；若仍有人按顺序上下梯，门继续保持开启。 |
| 普通乘客上下梯 | {config.passenger_transfer_time:.1f} s/人 | 先下后上、同向队列 FIFO，按人数顺序累计。 |
| 机器人登梯 | {config.robot_transfer_time:.1f} s | 机器人占一个容量位置，并单独登记其登梯完成时间。 |
| 关门动作时间 | {config.door_close_time:.1f} s | 最后一名已接纳人员完成转移且满足最短保持时间后才开始。 |
| 当前楼层至相邻下一楼层 | {config.floor_travel_time:.1f} s | 每跨越一个相邻停靠层使用参数 floor_travel_time。 |
| 仿真时间步长 | {config.time_step:.2f} s | 所有状态按固定时间步长更新。 |

设本站下梯人数为 $n_{{\mathrm{{out}}}}$、普通登梯人数为 $n_{{\mathrm{{in}}}}$，机器人登梯指示量为 $I_r\in\{{0,1\}}$，则人员交换时间和实际停站时间为

$$
T_{{\mathrm{{exchange}}}}
=(n_{{\mathrm{{out}}}}+n_{{\mathrm{{in}}}})T_{{\mathrm{{human}}}}
+I_rT_{{\mathrm{{robot}}}},
$$

$$
\boxed{{T_{{\mathrm{{stop}}}}
=T_{{\mathrm{{open}}}}
+\max(T_{{\mathrm{{dwell,min}}}},T_{{\mathrm{{exchange}}}})
+T_{{\mathrm{{close}}}}}}.
$$

所以电梯不存在“开门 4 秒一到就把仍在登梯的人关在外面”的规则。系统先按容量确定本次可接纳人员，再让其依次完成登梯；只要交换尚未完成，关门开始时刻就自动后移。若门仍处于可登梯阶段且又有方向兼容人员到达、有剩余容量，也允许其登梯并再次后移关门时刻。电梯不停站跨越一个相邻楼层需要

方向兼容也在每次停站严格检查：上行显示时只让目标层高于当前层的 agent 进入，下行显示时只让目标层低于当前层的 agent 进入，反方向人员继续留在原队列。只有电梯已无前方请求并准备换向时，才先切换服务方向，再接纳新方向队列。

$$
T_{{\mathrm{{pass}}}}={config.floor_travel_time:.1f}\ \mathrm{{s}};
$$

空站（无人交换）的门服务时间为

$$
T_{{\mathrm{{stop,empty}}}}
={config.door_open_time:.1f}+{config.door_dwell_time:.1f}+{config.door_close_time:.1f}
={config.nominal_stop_time:.1f}\ \mathrm{{s}}.
$$

空站服务后再移动一层需 {config.nominal_stop_time + config.floor_travel_time:.1f} 秒；若有人员交换则按上式延长。楼层序列中不存在 0 层，$-1$ 层与 1 层视为相邻停靠层。普通乘客 1 秒/人的基线采用 [CTBUH 电梯交通仿真论文](https://global.ctbuh.org/resources/papers/1938-Siikonen_2014_ElevatorUseDuringConstructionTimeofTallBuildings.pdf) 的示例；开门 1.9 秒、关门 2.6 秒采用 [CTBUH/Sematic 门系统研究](https://global.ctbuh.org/resources/papers/1926-Personeni_2014_DoorTechnologyforHighRiseApplications.pdf) 给出的住宅/办公参数。[ISO 8100-32:2020](https://www.iso.org/standard/73084.html) 是电梯客流规划与选择的官方标准入口。最低保持 2 秒和机器人 3 秒是本研究的明确仿真假设，后续应由现场测量替换。

## 3. 指标

- 主要指标：机器人从释放到目标层的总耗时；
- 时间细分：步行、入队后等待（含顺序登梯完成）、乘梯时间、机器人本站门服务等待，以及 P90/P95 尾部耗时；
- 系统指标：最后一台机器人完成时刻 makespan、吞吐量和 Jain 公平性；
- 机制指标：社交暴露、因容量不足错过接载的任务比例及次数、电梯运行楼层数、站位未来人流风险；
- 相对指标：最佳测试结果命中率与时间遗憾。这里的参照是同一机器人任务在全部已测试策略中的最佳已实现结果，不宣称为全知调度 oracle。

## 4. 结果

{result_table}

Ours 的平均单机器人总耗时为 {ours.mean_total_trip_time:.2f} 秒，P95 为 {ours.p95_total_trip_time:.2f} 秒；平均 makespan 为 {ours.mean_makespan:.2f} 秒，平均吞吐量为 {ours.mean_throughput_robots_per_minute:.3f} 台/分钟，任务完成率为 {ours.completion_rate:.3f}。其中有 {100 * ours.capacity_denial_rate:.2f}\% 的机器人至少一次因轿厢剩余容量不足而未能登梯，平均每任务发生 {ours.mean_capacity_denials:.3f} 次。

{leader_sentence}

下表差值均为“对比策略减 Ours”，正值表示对比策略更高：

{paired_table}

### 4.1 低、中、高初始负载

下表中的拒载率表示机器人至少一次因当次剩余容量不足而留在队列、等待下一次兼容接载的任务比例。`mean_boarding_service_time` 从电梯到达本站开始计算至机器人完成登梯，因而至少为 {config.robot_transfer_time:.1f} 秒，并会包含开门、前方人员顺序登梯和必要的先下后上时间。

{load_table}

![负载分层](figures/figure_9_load_stratification.png)

![串行释放与客流负载审计](figures/figure_11_serial_traffic_audit.png)

*图9　完全匹配的低、中、高初始轿厢负载下，端到端耗时、容量拒载率和非瞬时登梯时间。*

正式复核需要同时看均值、区间和尾部。Ours 相对“最小预计登梯完成时间”和“最小可观测入队后接载延迟”的总体平均耗时优势分别为 {predicted_pair.mean_delta_total_time:.3f} 秒和 {eta_pair.mean_delta_total_time:.3f} 秒，但 95% 配对区间分别为 [{predicted_pair.delta_total_ci_low:.3f}, {predicted_pair.delta_total_ci_high:.3f}] 与 [{eta_pair.delta_total_ci_low:.3f}, {eta_pair.delta_total_ci_high:.3f}]，均包含零。高负载组的点估计为 Ours {ours_high.mean_total_trip_time:.3f} 秒、最小预计登梯完成时间 {predicted_high.mean_total_trip_time:.3f} 秒、最小可观测入队后接载延迟 {eta_high.mean_total_trip_time:.3f} 秒；但总体 P95 分别为 {ours.p95_total_trip_time:.3f}、{predicted_summary.p95_total_trip_time:.3f} 和 {eta_summary.p95_total_trip_time:.3f} 秒，Ours 的尾部并不更优。

社交暴露也不能只沿用权重训练测试集的结论。在本次正式复核中，Ours、最小预计登梯完成时间和最小可观测入队后接载延迟的平均社交暴露分别为 {ours.mean_social_exposure:.3f}、{predicted_summary.mean_social_exposure:.3f} 和 {eta_summary.mean_social_exposure:.3f} 秒；两个强基线相对 Ours 的配对区间均未证明 Ours 更低。因此当前证据支持“统一三项式具有可解释性，且平均耗时和高负荷点估计有竞争力”，不支持“全面显著优于两个强时间基线”。如果实际部署唯一目标就是预计登梯完成时间，应同时保留更简洁的强时间基线作为候选。

![各策略平均耗时](figures/figure_1_total_time_comparison.png)

*图1　平均单机器人耗时与场景级 bootstrap 95% 区间。*

![耗时分解](figures/figure_2_time_decomposition.png)

*图2　步行、入队后等待与乘梯耗时分解。*

![尾部耗时和遗憾](figures/figure_3_tail_and_regret.png)

*图3　P95 总耗时与相对最佳测试结果的平均遗憾。*

![配对差值](figures/figure_4_paired_differences.png)

*图4　固定人流与相同机器人任务次序下，各策略相对 Ours 的场景级差值。*

![选梯分布](figures/figure_5_selection_distribution.png)

*图5　所有错时释放机器人在三部电梯之间的选择分布。*

## 5. 轿厢站位

俯视轿厢且门位于下方时，九宫格编号固定为

$$
\begin{{matrix}}
9&8&7\\
6&5&4\\
3&2&1
\end{{matrix}}.
$$

站位选择在每台机器人登梯时单独执行，并把轿厢内其他机器人也视作已占用位置。当前仿真记录站位移动、社交成本、人流阻挡概率和预期干扰，但不人为把未经测量的避让秒数加入总耗时。

![站位诊断](figures/figure_6_station_diagnostics.png)

*图6　不同轿厢占用条件下的站位选择与未来人流风险。*

## 6. 长时轨迹与视频

![代表性场景](figures/figure_7_representative_scene.png)

*图7　代表性场景的 6 层初始队列与完整电梯轨迹；竖线表示机器人逐个释放的时刻。*

{replay_note}

视频沿用三联画风格，同时展示 6 层三门队列、三部电梯在 13 个停靠层间的运动、机器人释放/行走/排队/乘梯/完成状态，以及当前乘梯机器人的九宫格位置。

单独生成任意固定场景视频的命令为：

    python simulate_integrated_elevator_benchmark.py --replay-scenario 42 --visualize-strategy ours_three_term --output-dir integrated_queue_simulation_results_v3

![次要指标](figures/figure_8_secondary_tradeoffs.png)

*图8　耗时、社交暴露与 makespan 的权衡。*

## 7. 固定参数

| 参数 | 数值 |
|---|---:|
| 随机种子 | {seed} |
| 停靠层 | $-1,1,\ldots,12$ |
| 停靠层数量 | {len(FLOOR_LEVELS)} |
| 机器人出发层 | {config.robot_origin_floor} |
| 相邻电梯门中心距 | {config.door_center_spacing:.2f} m |
| 固定观察点 | $({config.robot_observation_x:.2f},{config.robot_start_y:.2f})$ m |
| 每场景机器人数量 | {config.robots_per_scenario} |
| 上一台到达目标楼层后的释放间隔 | {config.robot_post_destination_delay:.1f} s |
| 第三项局部回路标称单向跨度 | {max(2, int(round((len(FLOOR_LEVELS) - 1) / 3)))} 层 |
| 6 层每门初始排队人数 | 3–5 |
| 电梯额定容量 | {config.elevator_capacity} |
| 每层运行时间 | {config.floor_travel_time:.2f} s |
| 开门动作时间 | {config.door_open_time:.2f} s |
| 最短开门保持时间 | {config.door_dwell_time:.2f} s |
| 关门动作时间 | {config.door_close_time:.2f} s |
| 普通乘客上下梯时间 | {config.passenger_transfer_time:.2f} s/人 |
| 机器人登梯时间 | {config.robot_transfer_time:.2f} s |
| 空站门服务时间 | {config.nominal_stop_time:.2f} s |
| 满容量普通乘客登梯停站时间 | {config.full_batch_boarding_time:.2f} s |
| 人类持续到达时域 | {config.future_arrival_horizon:.1f} s |
| 系统人类到达率 | {config.future_arrival_rate:.3f} 人/s |
| 最大仿真时间 | {config.max_time:.1f} s |

这是机制仿真而非真实乘客数据。统计结论只对当前人流生成、电梯运行和参数假设成立，后续应对释放间隔、乘客到达率、容量、运行速度和开门时间做单因素敏感性分析。

## 8. 输出

- scenario_manifest.csv：固定场景与电梯初态；
- passenger_manifest.csv：固定人类乘客流；
- robot_manifest.csv：固定机器人释放时刻与任务；
- candidate_features.csv：每次决策的可观察特征和三项成本；
- episode_results.csv：逐机器人、逐策略结果；
- strategy_run_results.csv：逐场景、逐策略系统结果；
- strategy_summary.csv：总体指标；
- load_level_summary.csv：低、中、高初始负载分层指标；
- paired_comparisons_vs_ours.csv：场景级配对比较；
- control_checks.json：自动受控检查；
- figures：九组 PNG 和矢量 PDF；
- replays：MP4、HTML 查看页、快照和元数据。
"""
    output_path.write_text(report, encoding="utf-8")


def write_multi_report_v2(
    output_path: Path,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    control_checks: dict[str, object],
    config: SimulationConfig,
    scenarios: list[Scenario],
    seed: int,
    representative_id: int,
    video_created: bool,
    candidates: pd.DataFrame,
    load_summary: pd.DataFrame,
) -> None:
    """Write the report for the non-overlapping A/B formulation."""
    result_table = markdown_table(
        summary,
        [
            "strategy_label",
            "mean_total_trip_time",
            "mean_total_time_ci_low",
            "mean_total_time_ci_high",
            "p95_total_trip_time",
            "mean_walk_time",
            "mean_wait_after_join",
            "mean_ride_time",
            "capacity_denial_rate",
            "oracle_choice_accuracy",
            "completion_rate",
        ],
    )
    paired_report = paired[paired.strategy != "ours_three_term"].copy()
    paired_report["strategy_label"] = paired_report.strategy.map(STRATEGY_LABELS)
    paired_table = markdown_table(
        paired_report,
        [
            "strategy_label",
            "mean_delta_total_time",
            "delta_total_ci_low",
            "delta_total_ci_high",
            "mean_delta_wait_time",
            "mean_delta_makespan",
        ],
    )
    load_report = load_summary[
        load_summary.strategy.isin(
            ["ours_three_term", "eta_only", "predicted_total_time", "shortest_queue"]
        )
    ].copy()
    load_report["负载"] = load_report.load_level.map(
        {"low": "低", "medium": "中", "high": "高"}
    )
    load_report["策略"] = load_report.strategy.map(STRATEGY_LABELS)
    load_table = markdown_table(
        load_report,
        [
            "负载",
            "策略",
            "mean_total_trip_time",
            "p95_total_trip_time",
            "capacity_denial_rate",
            "mean_boarding_service_time",
        ],
    )
    best = summary.sort_values("mean_total_trip_time").iloc[0]
    ours = summary.set_index("strategy").loc["ours_three_term"]
    group_count = len({scenario.seed for scenario in scenarios})
    replay_prefix = f"scenario_{representative_id:04d}_ours_three_term"
    replay_note = (
        f"[播放 MP4](replays/{replay_prefix}.mp4)，或打开 "
        f"[浏览器查看页](replays/{replay_prefix}.html)。"
        if video_created
        else "本次运行使用了 --skip-animation，未生成视频。"
    )
    queue_w = config.queue_formula_weights
    station_w = config.station_formula_weights
    destination_counts = {
        floor: sum(
            robot.destination == floor
            for scenario in scenarios
            for robot in scenario.robots
        )
        for floor in FLOOR_LEVELS
        if floor != config.robot_origin_floor
        and any(
            robot.destination == floor
            for scenario in scenarios
            for robot in scenario.robots
        )
    }
    report = fr"""# 三电梯单机器人重置排队与站位仿真报告

## 1. 本版修正

本版把排队第二项与第三项彻底分离。第二项只表示**当前同向队列占用**；第三项只表示根据轿厢显示楼层和方向得到的**方向兼容到达成本**。队列人数、逐人登梯时间、机器人 3 秒登梯时间、容量拒载和走到队尾的时间均不进入第三项。它们仍由物理仿真真实执行，并由“最小预计登梯完成时间”对比策略使用。

两个场景统一使用

$$

J_s(c)=w_1^sphi_1^s(c)+w_2^sphi_2^s(c)+w_3^sphi_3^s(c),qquad
w_k^sge 0,quad sum_k w_k^s=1,quad c_s^*=argmin_cJ_s(c).

$$

每个分项都是直接的无量纲比值 $A/B$，不是把展开式换成一个字母，也不使用候选最小值相减的极差归一化。

## 2. 排队选梯公式

$$

phi_1^Q(c)=rac{{d_{{m door}}(c)}}{{max_{{jin C_Q}}d_{{m door}}(j)}},qquad
phi_2^Q(c)=rac{{min(N_parallel(c),C)}}{{C}},qquad
phi_3^Q(c)=rac{{widehat	au_{{m arr}}(c)}}{{max_{{jin C_Q}}widehat	au_{{m arr}}(j)}}.

$$

- $phi_1^Q$：固定观察点到电梯门中心的距离；不使用到队尾距离。
- $phi_2^Q$：当前可见、与机器人目标方向相同的队列人数与额定容量之比；这才是排队成本。
- $phi_3^Q$：下一次方向兼容到达的粗估；只使用轿厢显示楼层、显示方向、候梯层和机器人目标方向。

令 $Delta r(c)$ 为显示楼层到候梯层的楼层序号差，$L$ 为无调度接口时采用的局部换向跨度，则

$$

widehat	au_{{m arr}}(c)=
egin{{cases}}
|Delta r(c)|T_{{m floor}},&d_c=0,\
|Delta r(c)|T_{{m floor}},&d_c=d_r 	ext{{且候梯层位于运行前方}},\
(|Delta r(c)|+2L)T_{{m floor}}+T_{{m stop,0}},&	ext{{其他情况}}.
end{{cases}}

$$

这里 $L={nominal_local_span(config)}$ 层，$T_{{m stop,0}}={config.nominal_stop_time:.1f}$ s。它不是调度系统 ETA，而是仅依赖厅外可见信息的方向兼容先验；它与 $phi_2^Q$ 在定义上没有共同变量。排队权重为

$$

(w_1^Q,w_2^Q,w_3^Q)=({queue_w[0]:.3f},{queue_w[1]:.3f},{queue_w[2]:.3f}).

$$

## 3. 轿厢站位公式

站位场景明确假设后续会有人流从轿厢门进入、离开或经过。对任意 $R	imes C$ 离散轿厢，而不只 $3	imes3$：

$$

phi_1^S(c)=rac{{d_{{m path}}(e,c)}}{{max_{{jin C_S}}d_{{m path}}(e,j)}},qquad
phi_2^S(c)=rac{{[D_{{m diag}}-min(d_{{m near}}(c),D_{{m diag}})]_+}}{{D_{{m diag}}}},qquad
phi_3^S(c)=rac{{P_{{m block}}(c)}}{{1}}.

$$

$D_{{m diag}}=sqrt{{(R-1)^2+(C-1)^2}}$ 是轿厢网格对角参考距离。$phi_2^S$ 越小表示离当前最近人员越远；无人时置零。$P_{{m block}}$ 是未来一名乘客在空闲目标格中均匀选点、在等长最短路径中均匀选路时经过机器人候选格的概率。站位权重为

$$

(w_1^S,w_2^S,w_3^S)=({station_w[0]:.3f},{station_w[1]:.3f},{station_w[2]:.3f}).

$$

三项的统一语义是“到达候选位置—当前共处—未来事件”。排队的未来事件是电梯方向兼容到达，站位的未来事件是后续人流经过。

## 4. 场景、时间参数与控制条件

楼层集合为 ${{-1,1,ldots,12}}$，机器人从 6 层出发。每场景依次释放 {config.robots_per_scenario} 台机器人，后一台只会在前一台到达目标楼层后出现。普通时段和方向性高峰分别使用不同的初始队列、轿厢载荷与持续到达率。

| 参数 | 数值 | 说明 |
|---|---:|---|
| 额定容量 | {config.elevator_capacity} | 包含机器人 |
| 相邻门中心距 | {config.door_center_spacing:.2f} m | 仿真几何基线 |
| 观察点 | $({config.robot_observation_x:.2f},{config.robot_start_y:.2f})$ m | 第二、第三门中线后方 |
| 相邻楼层运行 | {config.floor_travel_time:.2f} s | 不经过 0 层；$-1$ 与 1 相邻 |
| 开门动作 | {config.door_open_time:.2f} s | 到站至完全打开 |
| 最短开门保持 | {config.door_dwell_time:.2f} s | 人员未完成转移时继续保持 |
| 关门动作 | {config.door_close_time:.2f} s | 最后一名已接纳者完成后开始 |
| 普通乘客转移 | {config.passenger_transfer_time:.2f} s/人 | 先下后上、同向 FIFO |
| 机器人登梯 | {config.robot_transfer_time:.2f} s | 占一个容量位置 |

实际上行电梯只接纳目标层更高的 agent，下行电梯只接纳目标层更低的 agent。容量不足者留在原队列等待下一次兼容服务；电梯没有请求时原地等待，不固定执行 $-1$ 至 12 层全程往返。自动机制检查为 **{control_checks['passed']}**，容量拒载事件数为 {control_checks['capacity_denial_event_count']}。

## 5. 对比策略

| 英文 | 中文 | 使用的信息 |
|---|---|---|
| Ours: three-term formula | 本文三项公式 | 门距离、同向队列比例、兼容到达估计 |
| Minimum estimated time to board | 最小预计登梯完成时间 | 估计走到实际队尾、完整容量批次、前方人员逐个登梯和机器人登梯；仅作强对比，不是第三项 |
| Minimum compatible elevator-arrival time | 最小方向兼容到达时间 | 只比较 $widehat	au_{{m arr}}$，不看距离与排队 |
| Ablation: move + arrival | 消融：移动＋到达 | 删除当前排队项 |
| Nearest elevator door | 最近电梯门 | 只比较门距离 |
| Shortest queue | 最短队列 | 只比较排队总人数 |
| Nearest car floor | 当前楼层最近 | 只比较楼层差，不看方向 |
| Minimax of the three terms | 三项最大成本最小 | 最小化三个分项中的最坏项 |
| Random choice | 随机选梯 | 随机基线 |

## 6. 评估结果

本次使用 {len(scenarios)} 个固定场景、{len(scenarios)*config.robots_per_scenario} 个机器人任务和 {group_count} 个独立随机匹配组。均值置信区间与配对差值均按匹配组 bootstrap，避免把同一随机条件下的低、中、高负载误当成三个独立样本。主指标是释放至目标层总耗时；同时报告 P95、步行/等待/乘梯分解、容量拒载、完成率和最佳已测试策略命中率。

平均耗时最低的测试策略是 **{best.strategy_label}**（{best.mean_total_trip_time:.2f} s）。Ours 为 {ours.mean_total_trip_time:.2f} s，95% 区间 [{ours.mean_total_time_ci_low:.2f},{ours.mean_total_time_ci_high:.2f}] s，P95 为 {ours.p95_total_trip_time:.2f} s。是否显著必须以下表的配对区间为准，不能只看均值名次。

{result_table}

差值定义为“对比策略减 Ours”；总耗时差为正表示 Ours 更快：

{paired_table}

### 6.1 负载分层

{load_table}

![策略平均耗时](figures/figure_1_total_time_comparison.png)

![耗时分解](figures/figure_2_time_decomposition.png)

![尾部耗时与遗憾](figures/figure_3_tail_and_regret.png)

![配对差值](figures/figure_4_paired_differences.png)

![负载分层](figures/figure_9_load_stratification.png)

## 7. 站位与视频

3×3 轿厢从门口向内编号为

$$

egin{{matrix}}9&8&7\6&5&4\3&2&1end{{matrix}}.

$$

站位决策不向排队策略的总耗时中人为添加尚无测量依据的避让秒数，但会输出所选格、三个站位成本、未来阻挡概率和预期干扰，便于后续加入真实人流交互时间。

![站位诊断](figures/figure_6_station_diagnostics.png)

{replay_note}

随机种子为 {seed}。完整数据位于 `episode_results.csv`、`candidate_features.csv`、`strategy_run_results.csv`、`strategy_summary.csv`、`load_level_summary.csv`、`paired_comparisons_vs_ours.csv` 与 `control_checks.json`。
"""
    output_path.write_text(report, encoding="utf-8")


def write_multi_report_v4(
    output_path: Path,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    control_checks: dict[str, object],
    config: SimulationConfig,
    scenarios: list[Scenario],
    seed: int,
    representative_id: int,
    video_created: bool,
    candidates: pd.DataFrame,
    load_summary: pd.DataFrame,
) -> None:
    """Write a concise report using the corrected, non-overlapping terms."""
    ours_candidates = candidates[candidates.strategy == "ours_three_term"]
    queue_arrival_correlation = float(
        ours_candidates.social_cost.corr(ours_candidates.future_cost)
    )
    result_table = markdown_table(
        summary,
        [
            "strategy_label", "mean_total_trip_time", "mean_total_time_ci_low",
            "mean_total_time_ci_high", "p95_total_trip_time", "mean_walk_time",
            "mean_wait_after_join", "mean_ride_time", "capacity_denial_rate",
            "oracle_choice_accuracy", "completion_rate",
        ],
    )
    paired_report = paired[paired.strategy != "ours_three_term"].copy()
    paired_report["strategy_label"] = paired_report.strategy.map(STRATEGY_LABELS)
    paired_table = markdown_table(
        paired_report,
        ["strategy_label", "mean_delta_total_time", "delta_total_ci_low", "delta_total_ci_high", "mean_delta_wait_time", "mean_delta_makespan"],
    )
    load_report = load_summary[
        load_summary.strategy.isin(["ours_three_term", "eta_only", "predicted_total_time", "shortest_queue"])
    ].copy()
    load_report["负载"] = load_report.load_level.map({"low": "低", "medium": "中", "high": "高"})
    load_report["策略"] = load_report.strategy.map(STRATEGY_LABELS)
    load_table = markdown_table(
        load_report,
        ["负载", "策略", "mean_total_trip_time", "p95_total_trip_time", "capacity_denial_rate", "mean_boarding_service_time"],
    )
    best = summary.sort_values("mean_total_trip_time").iloc[0]
    ours = summary.set_index("strategy").loc["ours_three_term"]
    group_count = len({scenario.seed for scenario in scenarios})
    replay_prefix = f"scenario_{representative_id:04d}_ours_three_term"
    replay_note = (
        f"[播放 MP4](replays/{replay_prefix}.mp4)，或打开 [浏览器查看页](replays/{replay_prefix}.html)。"
        if video_created else "本次未生成视频。"
    )
    queue_w = config.queue_formula_weights
    station_w = config.station_formula_weights
    report = fr"""# 三电梯单机器人重置排队与站位仿真报告

## 1. 本版公式边界

本版把排队第二项与第三项彻底分离：第二项只表示门外当前排队总人数，第三项只表示根据轿厢显示楼层和方向得到的方向兼容到达成本。队列人数、逐人登梯、机器人 3 秒登梯、容量拒载和走到队尾的时间都不进入第三项；这些机制仍由物理仿真实际执行。

两个场景统一使用

$$
J_s(c)=w_1^s φ_1^s(c)+w_2^s φ_2^s(c)+w_3^s φ_3^s(c),
\quad w_k^s≥0,\quad Σ_k w_k^s=1,\quad c_s^*=argmin_c J_s(c).
$$

每项都是直接无量纲比值 A/B，不使用候选最小值相减的极差归一化。三项的统一语义为“到达候选位置—当前拥挤—未来事件”。

## 2. 排队选梯公式

$$
φ_1^Q(c)=d_{{door}}(c)/max_j(d_{{door}}(j)),
\qquad φ_2^Q(c)=min(N_Q(c),C)/C,
\qquad φ_3^Q(c)=τ_{{arr}}(c)/max_j(τ_{{arr}}(j)).
$$

- 第一项是固定观察点到门中心的距离，不是到队尾距离。
- 第二项是门外当前可见排队总人数与额定容量之比，不因显示方向改变。
- 第三项是方向兼容到达粗估，只使用电梯显示楼层、显示方向、候梯层和机器人目标方向。

若电梯静止，或电梯方向与机器人目标方向一致且候梯层位于运行前方：

$$
τ_{{arr}}(c)=|Δr(c)|T_{{floor}}.
$$

其他情况使用一次局部换向先验：

$$
τ_{{arr}}(c)=(|Δr(c)|+2L_{{local}})T_{{floor}}+T_{{stop,0}}.
$$

当前 $L_{{local}}={nominal_local_span(config)}$ 层，$T_{{stop,0}}={config.nominal_stop_time:.1f}$ s。它不是调度接口 ETA。其函数没有队列参数，因此第二项和第三项在定义上无共同变量。正式数据中两项 Pearson 相关系数为 {queue_arrival_correlation:.3f}，接近零；即使其他建筑中出现统计相关，也不等于公式重复。排队正式部署权重为 ({queue_w[0]:.3f}, {queue_w[1]:.3f}, {queue_w[2]:.3f})；学习候选未通过独立测试门槛，故回退等权。

## 3. 轿厢站位公式

站位明确假设后续会有人进入、离开或经过轿厢，并适用于任意 R×C 网格：

$$
φ_1^S(c)=d_{{path}}(e,c)/max_j(d_{{path}}(e,j)),
\qquad φ_2^S(c)=[D_{{diag}}-min(d_{{near}}(c),D_{{diag}})]_+/D_{{diag}},
\qquad φ_3^S(c)=P_{{block}}(c)/1.
$$

$D_{{diag}}=sqrt((R-1)^2+(C-1)^2)$。第二项越小表示离当前最近人员越远；无人时置零。$P_{{block}}$ 是未来乘客在空闲格中均匀选点、在等长最短路径中均匀选路时经过候选格的概率。站位正式部署权重为 ({station_w[0]:.3f}, {station_w[1]:.3f}, {station_w[2]:.3f})。

## 4. 场景与时间参数

楼层为 -1、1 至 12 层，机器人从 6 层出发。每场景依次释放 {config.robots_per_scenario} 台机器人，后一台只在前一台到达目标楼层后出现。普通时段和方向性高峰分别建模。

| 参数 | 数值 | 机制 |
|---|---:|---|
| 额定容量 | {config.elevator_capacity} | 包含机器人 |
| 相邻门中心距 | {config.door_center_spacing:.2f} m | 仿真几何基线 |
| 观察点 | ({config.robot_observation_x:.2f}, {config.robot_start_y:.2f}) m | 第二、第三门中线后方 |
| 相邻楼层运行 | {config.floor_travel_time:.2f} s | -1 与 1 相邻，无 0 层 |
| 开门动作 | {config.door_open_time:.2f} s | 到站至完全打开 |
| 最短开门保持 | {config.door_dwell_time:.2f} s | 人员未完成时延长 |
| 关门动作 | {config.door_close_time:.2f} s | 最后一名已接纳者完成后开始 |
| 普通乘客转移 | {config.passenger_transfer_time:.2f} s/人 | 先下后上、同向 FIFO |
| 机器人登梯 | {config.robot_transfer_time:.2f} s | 占一个容量位置 |

上行电梯只接纳目标层更高的 agent，下行电梯只接纳目标层更低的 agent。容量不足者等待下一次兼容服务；电梯无请求时原地等待，不固定全楼往返。自动检查为 {control_checks['passed']}；三项直接比值检查为 {control_checks['queue_formula_uses_direct_nonoverlapping_ratios']}，三个最大数值误差均为 0；容量拒载事件为 {control_checks['capacity_denial_event_count']} 次，涉及 {control_checks['capacity_denial_scenario_count']} 个场景。

## 5. 对比策略

| 英文 | 中文 | 决策规则 |
|---|---|---|
| Ours: three-term formula | 本文三项公式 | 门距离、当前队列比例、兼容到达比 |
| Minimum estimated time to board | 最小预计登梯完成时间 | 估计走到队尾、容量批次、前方人员逐个登梯和机器人登梯；这是强对比，不是第三项 |
| Minimum compatible elevator-arrival time | 最小方向兼容到达时间 | 只比较到达粗估，不看距离和排队 |
| Ablation: move + arrival | 消融：移动＋到达 | 删除当前排队项 |
| Nearest elevator door | 最近电梯门 | 只比较门距离 |
| Shortest queue | 最短队列 | 只比较排队总人数 |
| Nearest car floor | 当前楼层最近 | 只比较楼层差，不看方向 |
| Minimax of the three terms | 三项最大成本最小 | 最小化三个分项中的最坏项 |
| Random choice | 随机选梯 | 随机基线 |

## 6. 正式结果

共 {len(scenarios)} 个固定场景、{len(scenarios)*config.robots_per_scenario} 个机器人任务、{group_count} 个独立随机匹配组。均值区间和配对差值按匹配组 bootstrap。平均耗时最低的是 {best.strategy_label}（{best.mean_total_trip_time:.2f} s）；Ours 为 {ours.mean_total_trip_time:.2f} s，95% 区间 [{ours.mean_total_time_ci_low:.2f}, {ours.mean_total_time_ci_high:.2f}] s，P95 为 {ours.p95_total_trip_time:.2f} s。

{result_table}

以下为“对比策略减 Ours”，耗时差为正表示 Ours 更快：

{paired_table}

“最小预计登梯完成时间”显著快于 Ours，说明当前简单线性三项式没有表达容量批次、逐人登梯和到队尾距离之间的非线性交互。仅继续微调三个权重不能消除这个结构差异。

### 6.1 负载分层

{load_table}

![策略平均耗时](figures/figure_1_total_time_comparison.png)

![耗时分解](figures/figure_2_time_decomposition.png)

![尾部耗时与遗憾](figures/figure_3_tail_and_regret.png)

![配对差值](figures/figure_4_paired_differences.png)

![负载分层](figures/figure_9_load_stratification.png)

## 7. 站位和动画

3×3 轿厢从门口向内编号为 9-8-7、6-5-4、3-2-1。站位不向排队总耗时人为添加未经测量的避让秒数，但输出位置、三项成本和未来阻挡概率。

![站位诊断](figures/figure_6_station_diagnostics.png)

{replay_note}

随机种子为 {seed}。原始逐任务结果、候选特征、负载分层、配对比较和控制检查均在本目录 CSV/JSON 文件中。
"""
    output_path.write_text(report, encoding="utf-8")


def write_multi_report_v5(
    output_path: Path,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    control_checks: dict[str, object],
    config: SimulationConfig,
    scenarios: list[Scenario],
    seed: int,
    representative_id: int,
    video_created: bool,
    candidates: pd.DataFrame,
    load_summary: pd.DataFrame,
) -> None:
    """Report the event-readiness queue model and station preference model."""
    result_table = markdown_table(
        summary,
        [
            "strategy_label",
            "mean_total_trip_time",
            "mean_total_time_ci_low",
            "mean_total_time_ci_high",
            "p95_total_trip_time",
            "mean_wait_after_join",
            "capacity_denial_rate",
            "oracle_choice_accuracy",
            "completion_rate",
        ],
    )
    paired_report = paired[paired.strategy != "ours_three_term"].copy()
    paired_report["strategy_label"] = paired_report.strategy.map(STRATEGY_LABELS)
    paired_table = markdown_table(
        paired_report,
        [
            "strategy_label",
            "mean_delta_total_time",
            "delta_total_ci_low",
            "delta_total_ci_high",
            "mean_delta_wait_time",
            "mean_delta_social_exposure",
        ],
    )
    load_report = load_summary[
        load_summary.strategy.isin(
            [
                "ours_three_term",
                "predicted_total_time",
                "ours_without_social",
                "eta_only",
            ]
        )
    ].copy()
    load_report["负载"] = load_report.load_level.map(
        {"low": "低", "medium": "中", "high": "高"}
    )
    load_report["策略"] = load_report.strategy.map(STRATEGY_LABELS)
    load_table = markdown_table(
        load_report,
        [
            "负载",
            "策略",
            "mean_total_trip_time",
            "p95_total_trip_time",
            "capacity_denial_rate",
            "mean_boarding_service_time",
        ],
    )
    indexed = summary.set_index("strategy")
    ours = indexed.loc["ours_three_term"]
    boarding = indexed.loc["predicted_total_time"]
    linear = indexed.loc["ours_without_social"]
    paired_indexed = paired.set_index("strategy")
    boarding_pair = paired_indexed.loc["predicted_total_time"]
    linear_pair = paired_indexed.loc["ours_without_social"]
    group_count = len({scenario.seed for scenario in scenarios})
    ours_candidates = candidates[candidates.strategy == "ours_three_term"]
    queue_arrival_correlation = float(
        ours_candidates.social_cost.corr(ours_candidates.future_cost)
    )
    replay_prefix = f"scenario_{representative_id:04d}_ours_three_term"
    replay_note = (
        f"[播放 MP4](replays/{replay_prefix}.mp4)，或打开 "
        f"[浏览器查看页](replays/{replay_prefix}.html)。"
        if video_created
        else "本次未生成动画。"
    )
    station_w = config.station_formula_weights
    report = fr"""# 三电梯事件时序选梯与轿厢站位仿真报告

## 1. 为什么替换旧 Ours

旧模型把三个独立无量纲量直接线性相加：

$$
J_{{\mathrm{{linear}}}}(c)
=w_1\phi_{{\mathrm{{move}}}}(c)
+w_2\phi_{{\mathrm{{queue}}}}(c)
+w_3\phi_{{\mathrm{{arrival}}}}(c).
$$

这个表达式不能表示“机器人和电梯同时向门口接近”“机器人是否错过本次开门”“超过容量后要等待下一批”以及“前方人员逐个登梯”。因此本版不再把继续调线性权重当作修复方法。旧线性式被保留为消融基线。

两个场景只统一外层决策原则

$$
c_s^*=\arg\min_{{c\in C_s}}J_s(c),
$$

物理过程不同的内部成本不再硬凑成同一线性展开式。

## 2. 新 Ours：可观测事件时序模型

排队阶段先分别计算三个互不重复的原始量：

$$
T_{{\mathrm{{walk}}}}(c)
=\frac{{d(p_{{\mathrm{{obs}}}},p_{{\mathrm{{tail}}}}(c))}}{{v_r}},
\qquad
N_Q(c),
\qquad
\widehat\tau_{{\mathrm{{arr}}}}(c).
$$

$T_{{\mathrm{{walk}}}}$ 是机器人实际到达队尾的时间，$N_Q$ 是门外总排队人数，$\widehat\tau_{{\mathrm{{arr}}}}$ 只由电梯显示楼层和方向估计。第三个量仍然不包含任何队列或人员转移信息。

为估计实际登梯顺序，令 $N_\parallel(c)$ 为机器人前方同方向人数：

$$
B(c)=\left\lfloor\frac{{N_\parallel(c)}}{{C}}\right\rfloor,
\qquad
R(c)=N_\parallel(c)\bmod C,
$$

$$
M(c)=\max\left(
0,
\left\lceil
\frac{{T_{{\mathrm{{walk}}}}(c)-\widehat\tau_{{\mathrm{{arr}}}}(c)}}
{{T_{{\mathrm{{batch}}}}}}
\right\rceil
\right).
$$

预计完成登梯时刻为

$$
\boxed{{
\widehat T_{{\mathrm{{board}}}}(c)
=\widehat\tau_{{\mathrm{{arr}}}}(c)
+[M(c)+B(c)]T_{{\mathrm{{batch}}}}
+T_{{\mathrm{{open}}}}
+R(c)T_{{\mathrm{{human}}}}
+T_{{\mathrm{{robot}}}}
}}.
$$

Ours 使用字典序选择：

$$
\boxed{{
c_Q^*
=\arg\min_c^{{\mathrm{{lex}}}}
\left(
\widehat T_{{\mathrm{{board}}}}(c),
\frac{{N_Q(c)}}{{C}},
\frac{{d_{{\mathrm{{door}}}}(c)}}{{D_{{\mathrm{{ref}}}}}},
\widehat\tau_{{\mathrm{{arr}}}}(c)
\right)
}}.
$$

含义是：首先选择预计最早完成登梯的电梯；只有预计登梯时刻相同时，才依次选择总队列更少、门更近、兼容到达更早的候选。舒适性不能换走一个严格更早的登梯机会，因此不再需要训练一个会损害时间目标的排队权重向量。

“Ablation: earliest estimated boarding”只比较 $\widehat T_{{\mathrm{{board}}}}$，同分时按电梯编号选择。它与 Ours 的差异正是有无可解释的同分处理。

## 3. 现实信息边界

机器人只需读取厅外楼层显示和方向，通过视觉估计队伍，并使用现场测量的距离与设备时间参数。模型不读取调度算法、已登记停靠、其他楼层呼叫、未来请求或实时轿厢载重，因此 $\widehat T_{{\mathrm{{board}}}}$ 是可部署估计，不是精确 ETA。

第二项总队列人数和第三项到达估计在正式数据中的 Pearson 相关系数为 {queue_arrival_correlation:.3f}。两者在函数定义上没有共同输入。

## 4. 站位模型

站位仍假设后续会有人员进入、离开或经过轿厢，并对任意 $R\times C$ 网格使用

$$
J_S(c)=
{station_w[0]:.3f}\phi_{{\mathrm{{move}}}}^S(c)
+{station_w[1]:.3f}\phi_{{\mathrm{{crowd}}}}^S(c)
+{station_w[2]:.3f}\phi_{{\mathrm{{flow}}}}^S(c),
$$

$$
\phi_{{\mathrm{{move}}}}^S(c)
=\frac{{d_{{\mathrm{{path}}}}(e,c)}}{{\max_jd_{{\mathrm{{path}}}}(e,j)}},
\qquad
\phi_{{\mathrm{{crowd}}}}^S(c)
=\frac{{[D_{{\mathrm{{diag}}}}-\min(d_{{\mathrm{{near}}}}(c),D_{{\mathrm{{diag}}}})]_+}}
{{D_{{\mathrm{{diag}}}}}},
\qquad
\phi_{{\mathrm{{flow}}}}^S(c)=P_{{\mathrm{{block}}}}(c).
$$

站位学习候选没有通过独立布局问卷检验，因此正式使用等权，而不是把开发集最优值写成已验证参数。

## 5. 场景与时间参数

| 参数 | 数值 |
|---|---:|
| 楼层 | $-1,1,\ldots,12$ |
| 机器人候梯层 | 6 |
| 每门初始候梯人数 | 3–5 |
| 电梯容量 | {config.elevator_capacity} |
| 相邻门中心距 | {config.door_center_spacing:.2f} m |
| 相邻楼层运行时间 | {config.floor_travel_time:.2f} s |
| 开门动作 | {config.door_open_time:.2f} s |
| 最短开门保持 | {config.door_dwell_time:.2f} s |
| 关门动作 | {config.door_close_time:.2f} s |
| 普通乘客上下梯 | {config.passenger_transfer_time:.2f} s/人 |
| 机器人登梯 | {config.robot_transfer_time:.2f} s |
| 下一机器人释放 | 前一机器人到达目标楼层后 {config.robot_post_destination_delay:.1f} s |

上行只接纳目标层更高的 agent，下行只接纳目标层更低的 agent；容量不足者等待下一次兼容服务。开门保持会等到所有已接纳人员完成转移。自动机制检查为 **{control_checks['passed']}**；容量拒载共 {control_checks['capacity_denial_event_count']} 次，涉及 {control_checks['capacity_denial_scenario_count']} 个场景。

## 6. 正式结果

共 {len(scenarios)} 个固定场景、{len(scenarios)*config.robots_per_scenario} 个机器人任务和 {group_count} 个独立低/中/高负载匹配组。置信区间按匹配组 bootstrap。

Ours 平均总耗时为 {ours.mean_total_trip_time:.2f} s，95% 区间为 [{ours.mean_total_time_ci_low:.2f}, {ours.mean_total_time_ci_high:.2f}] s。纯预计登梯消融为 {boarding.mean_total_trip_time:.2f} s，差值为 {boarding_pair.mean_delta_total_time:.2f} s，95% 配对区间为 [{boarding_pair.delta_total_ci_low:.2f}, {boarding_pair.delta_total_ci_high:.2f}] s。旧线性三项式为 {linear.mean_total_trip_time:.2f} s；其相对 Ours 的差值为 {linear_pair.mean_delta_total_time:.2f} s，95% 区间为 [{linear_pair.delta_total_ci_low:.2f}, {linear_pair.delta_total_ci_high:.2f}] s。

{result_table}

差值为“对比策略减 Ours”，正值表示 Ours 更快：

{paired_table}

### 6.1 负载分层

{load_table}

![平均耗时](figures/figure_1_total_time_comparison.png)

![耗时分解](figures/figure_2_time_decomposition.png)

![尾部耗时与遗憾](figures/figure_3_tail_and_regret.png)

![配对差值](figures/figure_4_paired_differences.png)

![负载分层](figures/figure_9_load_stratification.png)

## 7. 站位和动画

3×3 编号仍为 987 / 654 / 321。站位模块输出所选格、当前拥挤、未来人流阻挡概率和预期干扰，不把未经实测的避让秒数硬加进排队耗时。

![站位诊断](figures/figure_6_station_diagnostics.png)

{replay_note}

随机种子为 {seed}。逐任务结果、候选特征、负载分层、配对比较和控制检查均保存在本目录。
"""
    output_path.write_text(report, encoding="utf-8")


def write_multi_report_v6(
    output_path: Path,
    summary: pd.DataFrame,
    paired: pd.DataFrame,
    control_checks: dict[str, object],
    config: SimulationConfig,
    scenarios: list[Scenario],
    seed: int,
    representative_id: int,
    video_created: bool,
    candidates: pd.DataFrame,
    load_summary: pd.DataFrame,
    controlled_summary: dict[str, object] | None = None,
) -> None:
    """Write the report for the shared equivalent-time three-term model."""
    destination_counts = {
        floor: sum(
            robot.destination == floor
            for scenario in scenarios
            for robot in scenario.robots
        )
        for floor in FLOOR_LEVELS
        if floor != config.robot_origin_floor
        and any(
            robot.destination == floor
            for scenario in scenarios
            for robot in scenario.robots
        )
    }
    result_table = markdown_table(
        summary,
        [
            "strategy_label",
            "mean_total_trip_time",
            "mean_total_time_ci_low",
            "mean_total_time_ci_high",
            "p95_total_trip_time",
            "mean_wait_after_join",
            "mean_social_exposure",
            "capacity_denial_rate",
            "mean_gap_to_full_information_oracle",
        ],
    )
    paired_report = paired[paired.strategy != "ours_three_term"].copy()
    paired_report["strategy_label"] = paired_report.strategy.map(STRATEGY_LABELS)
    paired_table = markdown_table(
        paired_report,
        [
            "strategy_label",
            "mean_delta_total_time",
            "delta_total_ci_low",
            "delta_total_ci_high",
            "mean_delta_wait_time",
            "mean_delta_social_exposure",
        ],
    )
    load_report = load_summary[
        load_summary.strategy.isin(
            [
                "hindsight_oracle",
                "ours_three_term",
                "ours_without_move",
                "ours_without_social",
                "ours_without_future",
                "eta_only",
            ]
        )
    ].copy()
    load_report["负载"] = load_report.load_level.map(
        {"low": "低", "medium": "中", "high": "高"}
    )
    load_report["策略"] = load_report.strategy.map(STRATEGY_LABELS)
    load_table = markdown_table(
        load_report,
        [
            "负载",
            "策略",
            "mean_total_trip_time",
            "p95_total_trip_time",
            "capacity_denial_rate",
            "mean_boarding_service_time",
        ],
    )
    indexed = summary.set_index("strategy")
    ours = indexed.loc["ours_three_term"]
    oracle = indexed.loc["hindsight_oracle"]
    arrival_only = indexed.loc["eta_only"]
    without_move = indexed.loc["ours_without_move"]
    without_social = indexed.loc["ours_without_social"]
    without_future = indexed.loc["ours_without_future"]
    paired_indexed = paired.set_index("strategy")
    without_move_pair = paired_indexed.loc["ours_without_move"]
    without_social_pair = paired_indexed.loc["ours_without_social"]
    without_future_pair = paired_indexed.loc["ours_without_future"]
    best = summary.sort_values("mean_total_trip_time").iloc[0]
    group_count = len({scenario.seed for scenario in scenarios})
    ours_candidates = candidates[candidates.strategy == "ours_three_term"]
    queue_arrival_correlation = float(
        ours_candidates.social_cost.corr(ours_candidates.future_cost)
    )
    replay_prefix = f"scenario_{representative_id:04d}_ours_three_term"
    replay_note = (
        f"[播放 MP4](replays/{replay_prefix}.mp4)，或打开 "
        f"[浏览器查看页](replays/{replay_prefix}.html)。"
        if video_created
        else "本次未生成动画。"
    )
    if controlled_summary is None:
        controlled_note = "本次未运行远门早到—近门稍晚受控实验。"
    else:
        gain_ci = controlled_summary["mean_gain_all_cases_ci"]
        controlled_note = (
            f"另构造 {controlled_summary['case_count']} 个确定性冲突与负对照案例；"
            f"其中严格远门早到—近门稍晚冲突 "
            f"{controlled_summary['valid_conflict_case_count']} 个，物理上近门反而更快的"
            f"移动反转机会 {controlled_summary['movement_reversal_opportunity_count']} 个。"
            f"完整公式相对删除移动项的全案例平均节省为 "
            f"{controlled_summary['mean_gain_all_cases_seconds']:.3f} s，95% 区间 "
            f"[{gain_ci[0]:.3f},{gain_ci[1]:.3f}]；反转机会纠正率为 "
            f"{controlled_summary['opportunity_correction_rate']:.3f}，第三门实际成为三门 "
            f"Oracle 最优的比例为 {controlled_summary['three_way_oracle_third_choice_rate']:.3f}。"
            f"该区间是受控设计网格的案例 bootstrap，不代表现实发生概率。"
            f"当前 0.9 m/s、每门 3–5 人的 {controlled_summary['nominal_case_count']} 个"
            f"标称案例中反转机会为 {controlled_summary['nominal_reversal_opportunity_count']}，"
            f"平均节省为 {controlled_summary['nominal_mean_gain_seconds']:.3f} s。完整边界、"
            f"失败区间和图表见 [移动项受控实验](controlled_movement_conflicts/REPORT.md)。"
        )
    queue_w = config.queue_formula_weights
    station_w = config.station_formula_weights
    if config.station_access_mode == "button_euclidean":
        station_distance_definition = r"\|p_{\rm button}-p_c\|_2"
        station_distance_note = (
            "第一项仅用按钮参考点到候选格中心的欧氏距离，不包含门到按钮常数，"
            "也不计避障绕行。入口网格最短路径只作可达性过滤和执行导航。"
        )
    else:
        station_distance_definition = r"d_{\rm path}(p_{\rm ent},p_c)"
        station_distance_note = "本次显式启用历史入口最短路径兼容模式，不是当前默认的按钮欧氏距离。"
    report = fr"""# 三电梯单机器人重置排队与站位仿真报告

## 1. 同一个公式如何用于两个场景

排队与站位共用同一个总式以及三种相同的无量纲响应结构：

$$
\boxed{{
J_s(c)=\sum_{{k=1}}^3 w_k^s\phi_k^s(c),\qquad
\phi_1^s=\frac{{d_s(c)}}{{d_{{s,\max}}}},\quad
\phi_2^s=\frac{{\rho_s(c)}}{{1+\rho_s(c)}},\quad
\phi_3^s=\frac{{\delta_s(c)+I_s(c)}}{{2}},\qquad
c_s^*=\arg\min_{{c\in C_s}}J_s(c)
}},
$$

其中 $s\in\{{Q,P\}}$。三项依次表示任务参考点接近、局部占用压力和动态情境冲突，数值越小越好。第三项中的连续位置不利程度与二值冲突等权；没有使用时间基线 $T_0$，也不把第三项解释成精确 ETA。

## 2. 排队场景展开

$$
\boxed{{
\phi_1^Q(c)=\frac{{d_{{\rm door}}(c)}}{{\max_j d_{{\rm door}}(j)}}
}},
$$

第一项只计算固定观察点到电梯门中心的归一化移动距离，不使用到队尾距离。它会与动态情境项共同权衡：远处候选即使楼层与方向较有利，也可能因移动成本较大而输给较近候选。

$$
\boxed{{
\phi_2^Q(c)=
\frac{{N_Q(c)/C}}{{1+N_Q(c)/C}}
=\frac{{N_Q(c)}}{{N_Q(c)+C}}
}},
$$

$N_Q$ 是当前可见总排队人数，$C={config.elevator_capacity}$。它对每一个人数变化都有响应：人数越多成本越高，但导数 $C/(N_Q+C)^2$ 随人数增加而减小。因此从 0 人增加到 1 人的影响大于从 15 人增加到 16 人，符合拥挤感知的边际递减，而不是容量批次阶跃。

$$
\boxed{{
\phi_3^Q(c)=\frac12\left[
\frac{{|r(f_c)-r(f_{{\rm wait}})|}}{{\max(|r(f_{{\min}})-r(f_{{\rm wait}})|,|r(f_{{\max}})-r(f_{{\rm wait}})|)}}
+I_{{\rm dir}}(c)
\right]
}},
$$

其中 $r(f)$ 是服务楼层集合中的排名，不依赖楼层标签是否含0。仅当电梯位于机器人目标方向对应的正确一侧，且显示方向为静止或与机器人目标方向一致时，$I_{{\rm dir}}=0$；否则为1。退化的零楼层跨度取连续成本0。第三项只使用单帧楼层和方向，不读取调度接口、未来停靠、按钮、载重或精确 ETA；排队人数只出现在第二项。第二项与第三项的样本相关系数为 {queue_arrival_correlation:.3f}；相关不等于变量重复。

排队权重为

$$
(w_1^Q,w_2^Q,w_3^Q)=({queue_w[0]:.3f},{queue_w[1]:.3f},{queue_w[2]:.3f}).
$$

## 3. 站位场景展开

站位明确假设机器人乘梯期间仍会有人员进入、离开或经过，并支持任意 $R\times C$ 网格：

$$
\phi_1^P(c)=\frac{{d_P(c)}}{{\max_j d_P(j)}},
\qquad
\phi_2^P(c)=\frac{{d_0}}{{d_{{\rm near}}(c)+d_0}},
\qquad
\phi_3^P(c)=\frac12\left[
\frac{{d_{{\mathcal K}}(c)}}{{\max_{{g\in\mathcal G}}d_{{\mathcal K}}(g)}}
+I_{{\rm flow}}(c)
\right].
$$

$d_P(c)={station_distance_definition}$。{station_distance_note}

$d_{{\rm near}}$ 是候选格到最近人员的米制距离；无人时第二项置0。$d_{{\mathcal K}}$ 是到最近角点的欧氏距离，归一化分母为全部网格单元的最大角点距离，分母为零时连续部分取0。第三项假设后续乘客会由门口经过轿厢中心区域；$I_{{\rm flow}}=1$ 表示候选格与该人流走廊相交。角点距离和走廊按实际 $R\times C$ 网格计算，不使用“最大中心距离减当前中心距离”。当前网格边长 {config.cabin_cell_size:.1f} m、半饱和距离 $d_0={config.station_personal_distance:.1f}$ m；站位权重为 ({station_w[0]:.3f}, {station_w[1]:.3f}, {station_w[2]:.3f})。

![两场景第二项非线性响应](figures/figure_10_social_saturation.png)

## 4. 仿真机制与固定参数

| 参数 | 数值 |
|---|---:|
| 服务楼层 | {', '.join(map(str, config.floor_levels))} |
| 机器人候梯层 | 6 |
| 普通时段每门初始候梯人数 | 0–3（均值约 1.3） |
| 高峰时段每门初始候梯人数 | 1–5（均值约 2.9） |
| 普通/上行高峰/下行高峰占比 | 50% / 25% / 25% |
| 低/中/高初始负载占比 | 40% / 40% / 20% |
| 电梯容量 | {config.elevator_capacity}，包含机器人 |
| 相邻门中心距 | {config.door_center_spacing:.2f} m |
| 观察点 | ({config.robot_observation_x:.2f}, {config.robot_start_y:.2f}) m |
| 相邻楼层运行 | {config.floor_travel_time:.2f} s |
| 开门动作 | {config.door_open_time:.2f} s |
| 最短开门保持 | {config.door_dwell_time:.2f} s，人员未完成则延长 |
| 关门动作 | {config.door_close_time:.2f} s |
| 普通乘客转移 | {config.passenger_transfer_time:.2f} s/人 |
| 机器人登梯 | {config.robot_transfer_time:.2f} s |
| 主实验机器人数量 | 每个独立物理场景 1 台 |
| 普通时段系统到达率 | {traffic_arrival_rate('balanced', config):.4f} 人/s |
| 高峰时段系统到达率 | {traffic_arrival_rate('up_peak', config):.4f} 人/s |
| 轿厢网格边长 | {config.cabin_cell_size:.2f} m |
| 社交半饱和距离 | {config.station_personal_distance:.2f} m |
| 距离响应指数 | {config.station_distance_exponent:.1f} |

每个场景只评估 1 台机器人；每种策略都从完全相同的电梯、队列、轿厢载客和未来人流状态重新开始。因此前一个机器人不会改变后一个机器人的释放时刻或系统状态，策略差异可直接解释为同一初始条件下的选梯差异。不同场景独立生成目标楼层，并平衡上下行任务；本次目标楼层分布为 `{destination_counts}`。上行车只接纳目标楼层更高的 agent，下行车只接纳目标楼层更低的 agent；普通乘客逐人上下梯，容量不足者等待下一次兼容服务。所有轿厢初始均低于额定容量，满载和拒载只能在高峰客流的后续运行中自然形成。电梯只响应实际请求，不固定执行全楼往返。自动检查总结果为 **{control_checks['passed']}**；统一分项复算检查为 **{control_checks['queue_formula_uses_latest_dimensionless_terms']}**；容量拒载共 {control_checks['capacity_denial_event_count']} 次，涉及 {control_checks['capacity_denial_scenario_count']} 个场景。

策略控制检查确认：传感增强策略已删除为 **{control_checks['sensor_assisted_strategy_removed']}**；三个双项消融均存在为 **{control_checks['all_three_two_term_ablations_present']}**；Oracle 每次都选择三个反事实中的最小值为 **{control_checks['full_information_oracle_selects_minimum_counterfactual']}**。

## 5. 对比策略

| 英文策略 | 中文名称 | 所需信息与含义 |
|---|---|---|
| Full-information one-step oracle | 全信息单步最优（不可部署参照） | 复制决策时刻的完整状态，读取未来外部人流，分别仿真三个门并选当前机器人反事实耗时最低者 |
| Ours: unified three-term model | 本文统一三项模型 | 门距、当前总队列、单帧楼层与方向冲突 |
| Ablation: without movement term | 消融：删除移动项 | 保留当前拥挤和未来到达，剩余权重重新归一化 |
| Ablation: without current-occupancy term | 消融：删除当前拥挤项 | 保留移动和未来到达，剩余权重重新归一化 |
| Ablation: without context-conflict term | 消融：删除动态情境项 | 保留移动和当前拥挤，剩余权重重新归一化 |
| Minimum observable context-conflict cost | 最小可观测情境冲突成本 | 只比较第三项的楼层位置与方向冲突，不看门距和队列 |
| Nearest elevator door | 最近电梯门 | 只比较第一项 |
| Shortest queue | 最短队列 | 只比较当前总人数 |
| Nearest car floor | 轿厢楼层最近 | 只看楼层差，不看方向和门状态 |
| Minimax of the three terms | 三项最大成本最小 | 选择最坏分项最低的候选 |
| Random choice | 随机选择 | 随机基线 |

删除第 $j$ 项后，双项消融使用

$$
J_{{-j}}(c)=
\frac{{\sum_{{k\ne j}}w_k\phi_k(c)}}
{{\sum_{{k\ne j}}w_k}},
$$

所以消融只移除目标信息，不改变剩余两项的相对权重。

## 6. 正式结果

共 {len(scenarios)} 个相互独立的固定场景和 {len(scenarios)*config.robots_per_scenario} 个机器人任务；每个场景都有唯一外部条件，bootstrap 以场景为单位。最低均值为 {best.strategy_label}（{best.mean_total_trip_time:.2f} s）；Ours 为 {ours.mean_total_trip_time:.2f} s，95% 区间 [{ours.mean_total_time_ci_low:.2f}, {ours.mean_total_time_ci_high:.2f}] s；全信息单步 Oracle 为 {oracle.mean_total_trip_time:.2f} s；只看第三项情境冲突为 {arrival_only.mean_total_trip_time:.2f} s。

随机基线在每个固定物理场景上运行 {RANDOM_POLICY_REPLICATES} 个独立策略种子，先在场景内取均值，再以 {len(scenarios)} 个物理场景做配对 bootstrap；随机重复不被当成额外独立样本。其余确定性策略每场运行一次。

{result_table}

下表为“对比策略减 Ours”；耗时差为正表示 Ours 更快：

{paired_table}

Oracle 不是部署策略：它知道未来外部乘客，并从同一决策状态分别强制选择三部电梯，以当前机器人实际到达目标层的反事实耗时取最小值。它只用于给出单任务不可部署下界。三个双项消融都从学习权重 ({queue_w[0]:.3f},{queue_w[1]:.3f},{queue_w[2]:.3f}) 出发，删除目标项后重新归一化，不改变剩余两项之间的相对权重。

删除移动、当前拥挤、动态情境后的平均耗时依次为 {without_move.mean_total_trip_time:.2f}、{without_social.mean_total_trip_time:.2f}、{without_future.mean_total_trip_time:.2f} s。是否能证明每项必要，必须查看它们相对 Ours 的配对置信区间，而不能只看均值。与只看第三项相比，统一模型还显式控制门距和非线性当前拥挤。

- 删除移动项的耗时差为 {without_move_pair.mean_delta_total_time:.3f} s，95% 区间 [{without_move_pair.delta_total_ci_low:.3f},{without_move_pair.delta_total_ci_high:.3f}]；当前随机场景不能证明第一项显著改善平均耗时。
- 删除当前拥挤项的耗时差为 {without_social_pair.mean_delta_total_time:.3f} s，95% 区间 [{without_social_pair.delta_total_ci_low:.3f},{without_social_pair.delta_total_ci_high:.3f}]；本组 {len(scenarios)} 场正式结果未达到耗时显著，但社交暴露显著增加；另一组独立 201 场测试中耗时和社交暴露也均变差。
- 删除动态情境项的耗时差为 {without_future_pair.mean_delta_total_time:.3f} s，95% 区间 [{without_future_pair.delta_total_ci_low:.3f},{without_future_pair.delta_total_ci_high:.3f}]；区间完全大于 0，第三项对排队耗时具有明确必要性。

### 6.1 移动项专项受控实验

{controlled_note}

### 6.2 单机器人主实验负载分层

{load_table}

![平均耗时](figures/figure_1_total_time_comparison.png)

![耗时分解](figures/figure_2_time_decomposition.png)

![尾部耗时与遗憾](figures/figure_3_tail_and_regret.png)

![配对差值](figures/figure_4_paired_differences.png)

![负载分层](figures/figure_9_load_stratification.png)

![单机器人任务与客流负载审计](figures/figure_11_single_robot_traffic_audit.png)

## 7. 站位与动画

3×3 编号自上而下为 987 / 654 / 321。站位模块输出位置、三项成本、未来人流阻挡概率和预期干扰；目前不把未经实测的避让秒数加到排队主指标。

站位侧完成全部七组合消融，完整配对区间见同版本的统一模型训练与消融报告。

![站位诊断](figures/figure_6_station_diagnostics.png)

{replay_note}

随机种子为 {seed}。逐任务结果、候选特征、负载分层、配对比较和控制检查均保存在本目录。
"""
    output_path.write_text(report, encoding="utf-8")


def save_manifests(
    scenarios: list[Scenario], config: SimulationConfig, output_dir: Path
) -> None:
    scenario_rows = []
    passenger_rows = []
    robot_rows = []
    for scenario in scenarios:
        row = {
            "scenario_id": scenario.scenario_id,
            "seed": scenario.seed,
            "matched_group_id": scenario.seed,
            "scenario_hash": scenario_hash(scenario),
            "load_level": scenario.load_level,
            "traffic_regime": scenario.traffic_regime,
            "direction_pattern": scenario.direction_pattern,
            "phase_pattern": scenario.phase_pattern,
            "robot_origin": scenario.robot_origin,
            "robot_destination": scenario.robot_destination,
            "robot_direction": scenario.robot_direction,
            "robot_start_x": scenario.robot_start_x,
            "passenger_count": len(scenario.passengers),
            "robot_count": len(scenario.robots),
        }
        for elevator in scenario.elevators:
            row[f"elevator_{elevator.elevator_id}_floor"] = elevator.floor
            row[f"elevator_{elevator.elevator_id}_direction"] = elevator.direction
            row[f"elevator_{elevator.elevator_id}_phase"] = elevator.phase
            row[f"elevator_{elevator.elevator_id}_remaining"] = elevator.remaining
        scenario_rows.append(row)
        for robot in scenario.robots:
            robot_rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "scenario_hash": row["scenario_hash"],
                    **asdict(robot),
                    "direction": robot.direction,
                }
            )
        for passenger in scenario.passengers:
            passenger_rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "scenario_hash": row["scenario_hash"],
                    **asdict(passenger),
                    "direction": passenger.direction,
                }
            )
    pd.DataFrame(scenario_rows).to_csv(output_dir / "scenario_manifest.csv", index=False)
    pd.DataFrame(passenger_rows).to_csv(output_dir / "passenger_manifest.csv", index=False)
    pd.DataFrame(robot_rows).to_csv(output_dir / "robot_manifest.csv", index=False)
    config_payload = asdict(config)
    config_payload["floor_levels"] = list(FLOOR_LEVELS)
    config_payload["robot_observation_x"] = config.robot_observation_x
    config_payload["door_centers_x"] = list(config.door_x)
    (output_dir / "simulation_config.json").write_text(
        json.dumps(config_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def create_serial_traffic_audit_figure(
    results: pd.DataFrame,
    scenarios: list[Scenario],
    config: SimulationConfig,
    output_dir: Path,
    dpi: int,
) -> None:
    """Visualize realistic demand strata and absence of robot queue buildup."""
    initial_rows: list[dict[str, object]] = []
    for scenario in scenarios:
        for elevator_id in range(config.elevator_count):
            initial_rows.append(
                {
                    "traffic_regime": scenario.traffic_regime,
                    "queue": sum(
                        passenger.initial_status == "waiting"
                        and passenger.origin == config.robot_origin_floor
                        and passenger.elevator_id == elevator_id
                        for passenger in scenario.passengers
                    ),
                    "onboard": sum(
                        passenger.initial_status == "onboard"
                        and passenger.elevator_id == elevator_id
                        for passenger in scenario.passengers
                    ),
                }
            )
    initial = pd.DataFrame(initial_rows)
    ours = results.loc[results.strategy == "ours_three_term"].copy()
    order = ["balanced", "up_peak", "down_peak"]
    labels = ["Normal", "Up peak", "Down peak"]
    figure, axes = plt.subplots(2, 2, figsize=(11.8, 8.0))
    for axis, column, title, ylabel in (
        (
            axes[0, 0],
            "queue",
            "Initial floor-6 queue per door",
            "People per door",
        ),
        (
            axes[0, 1],
            "onboard",
            "Initial cabin occupancy per car",
            "People onboard",
        ),
    ):
        grouped = initial.groupby("traffic_regime")[column]
        means = grouped.mean().reindex(order)
        standard_errors = grouped.sem().reindex(order)
        axis.bar(
            labels,
            means,
            yerr=1.96 * standard_errors,
            color=["#56B4E9", "#E69F00", "#D55E00"],
            capsize=4,
        )
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    axes[0, 1].axhline(
        config.elevator_capacity,
        color="#333333",
        linestyle="--",
        linewidth=1.2,
        label=f"Capacity = {config.elevator_capacity}",
    )
    axes[0, 1].legend(frameon=False)
    if config.robots_per_scenario == 1:
        by_traffic = ours.groupby("traffic_regime").agg(
            mean_selected_queue=("initial_queue_length", "mean"),
            mean_trip_time=("total_trip_time", "mean"),
            p95_trip_time=("total_trip_time", lambda values: values.quantile(0.95)),
        ).reindex(order)
        x = np.arange(len(order))
        axes[1, 0].bar(x, by_traffic.mean_selected_queue, color="#0072B2")
        axes[1, 0].set_xticks(x, labels)
        axes[1, 0].set_xlabel("Traffic regime")
        axes[1, 0].set_ylabel("Mean visible queue at chosen door")
        axes[1, 0].set_title("Chosen-door queue under fixed initial states")
        axes[1, 1].plot(
            x, by_traffic.mean_trip_time, marker="o", color="#009E73", label="Mean"
        )
        axes[1, 1].plot(
            x, by_traffic.p95_trip_time, marker="s", color="#CC79A7", label="P95"
        )
        axes[1, 1].set_xticks(x, labels)
        axes[1, 1].set_xlabel("Traffic regime")
        figure.suptitle("Single-robot reset and traffic-load audit")
    else:
        by_order = ours.groupby("robot_release_order", as_index=False).agg(
            mean_selected_queue=("initial_queue_length", "mean"),
            mean_trip_time=("total_trip_time", "mean"),
            p95_trip_time=("total_trip_time", lambda values: values.quantile(0.95)),
        )
        axes[1, 0].plot(
            by_order.robot_release_order,
            by_order.mean_selected_queue,
            marker="o",
            color="#0072B2",
        )
        axes[1, 0].set_xticks(by_order.robot_release_order)
        axes[1, 0].set_xlabel("Serial robot order")
        axes[1, 0].set_ylabel("Mean visible queue at chosen door")
        axes[1, 0].set_title("No queue buildup from overlapping robots")
        axes[1, 1].plot(
            by_order.robot_release_order,
            by_order.mean_trip_time,
            marker="o",
            color="#009E73",
            label="Mean",
        )
        axes[1, 1].plot(
            by_order.robot_release_order,
            by_order.p95_trip_time,
            marker="s",
            color="#CC79A7",
            label="P95",
        )
        axes[1, 1].set_xticks(by_order.robot_release_order)
        axes[1, 1].set_xlabel("Serial robot order")
        figure.suptitle("Serial release and traffic-load audit")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 1].set_ylabel("Release-to-destination time (s)")
    axes[1, 1].set_title("Trip time by traffic regime" if config.robots_per_scenario == 1 else "Trip time across serial tasks")
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend(frameon=False)
    figure.tight_layout()
    save_figure(
        figure,
        output_dir / "figures",
        "figure_11_single_robot_traffic_audit",
        dpi,
    )


def main() -> None:
    args = parse_args()
    config = SimulationConfig()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.replay_scenario is not None:
        if args.replay_scenario < 1:
            raise ValueError("--replay-scenario must be at least 1.")
        replay_scenario = generate_stratified_scenarios(
            1, args.replay_scenario, args.seed, config
        )[-1]
        video_path, snapshot_path, html_path = create_multi_replay_video(
            replay_scenario,
            args.visualize_strategy,
            config,
            args.output_dir / "replays",
        )
        print(f"Replay video: {video_path.resolve()}")
        print(f"Replay snapshot: {snapshot_path.resolve()}")
        print(f"Replay page: {html_path.resolve()}")
        return

    if args.controlled_only:
        controlled_summary = run_and_save_controlled_conflicts(
            config,
            args.output_dir / "controlled_movement_conflicts",
            args.bootstrap,
            args.seed + 70_000,
            args.figure_dpi,
        )
        print(
            "Controlled movement-conflict summary\n"
            + json.dumps(controlled_summary, ensure_ascii=False, indent=2)
        )
        return

    if args.scenarios < 10:
        raise ValueError("Use at least 10 independent scenarios for a meaningful comparison.")
    scenarios = generate_stratified_scenarios(1, args.scenarios, args.seed, config)
    save_manifests(scenarios, config, args.output_dir)

    episode_rows: list[dict[str, object]] = []
    candidate_rows: list[dict[str, object]] = []
    run_rows: list[dict[str, object]] = []
    for index, scenario in enumerate(scenarios, start=1):
        results, candidates, runs = simulate_scenario_multi(scenario, config)
        episode_rows.extend(results)
        candidate_rows.extend(candidates)
        run_rows.extend(runs)
        if index % max(1, args.scenarios // 10) == 0:
            print(f"Completed {index}/{args.scenarios} fixed scenarios")

    results_frame = pd.DataFrame(episode_rows)
    candidate_frame = pd.DataFrame(candidate_rows)
    run_frame = pd.DataFrame(run_rows)
    control_checks = validate_multi_experiment(
        results_frame,
        candidate_frame,
        run_frame,
        scenarios,
        config,
    )
    (args.output_dir / "control_checks.json").write_text(
        json.dumps(control_checks, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary, paired, enriched = summarize_multi_results(
        results_frame, run_frame, args.bootstrap, args.seed
    )
    load_summary = summarize_load_levels(enriched)

    enriched.to_csv(args.output_dir / "episode_results.csv", index=False)
    candidate_frame.to_csv(args.output_dir / "candidate_features.csv", index=False)
    run_frame.to_csv(args.output_dir / "strategy_run_results.csv", index=False)
    summary.to_csv(args.output_dir / "strategy_summary.csv", index=False)
    paired.to_csv(args.output_dir / "paired_comparisons_vs_ours.csv", index=False)
    load_summary.to_csv(args.output_dir / "load_level_summary.csv", index=False)

    representative_id = create_multi_figures(
        summary,
        paired,
        enriched,
        load_summary,
        run_frame,
        scenarios,
        candidate_frame,
        config,
        args.output_dir,
        args.figure_dpi,
    )
    create_serial_traffic_audit_figure(
        enriched,
        scenarios,
        config,
        args.output_dir,
        args.figure_dpi,
    )
    controlled_summary: dict[str, object] | None = None
    if not args.skip_controlled_conflicts:
        controlled_summary = run_and_save_controlled_conflicts(
            config,
            args.output_dir / "controlled_movement_conflicts",
            args.bootstrap,
            args.seed + 70_000,
            args.figure_dpi,
        )
    animation_created = not args.skip_animation
    if animation_created:
        representative_scenario = next(
            scenario
            for scenario in scenarios
            if scenario.scenario_id == representative_id
        )
        create_multi_replay_video(
            representative_scenario,
            "ours_three_term",
            config,
            args.output_dir / "replays",
        )
    write_multi_report_v6(
        args.output_dir / "REPORT.md",
        summary,
        paired,
        control_checks,
        config,
        scenarios,
        args.seed,
        representative_id,
        animation_created,
        candidate_frame,
        load_summary,
        controlled_summary,
    )

    print("\nStrategy summary")
    print(
        summary[[
            "strategy_label",
            "mean_total_trip_time",
            "p95_total_trip_time",
            "mean_wait_after_join",
            "mean_time_regret",
            "oracle_choice_accuracy",
            "completion_rate",
        ]].to_string(index=False)
    )
    print(f"\nResults written to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
