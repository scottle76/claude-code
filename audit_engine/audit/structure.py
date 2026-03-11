"""Pillar 2 — Structure (System Floor)

Implements a "Structural Resistance" variable per sport:
  • NBA/CBB: home-court gravity vs. defensive efficiency.
  • LoL: Patch-Sync (buff/nerf alignment) and Fearless Draft depth.
  • Tennis: Court Speed Index (CPI) vs. Player Surface Synergy.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from audit_engine.schema import MarketState, Sport

logger = logging.getLogger(__name__)


# ── NBA / CBB ──────────────────────────────────────────────────

@dataclass
class BasketballStructure:
    """Structural factors for NBA and CBB markets."""
    home_court_advantage: float = 0.03   # baseline HCA (~3 pp for NBA)
    home_def_rating: float = 110.0       # pts per 100 possessions allowed
    away_off_rating: float = 110.0       # pts per 100 possessions scored
    league_avg_def_rating: float = 112.0
    is_neutral_site: bool = False

    @property
    def structural_resistance(self) -> float:
        """Positive means home side is structurally favoured beyond the raw line.

        Formula: HCA * (1 + def_efficiency_edge)
          where def_efficiency_edge = (league_avg - home_def) / league_avg
        """
        if self.is_neutral_site:
            return 0.0
        def_edge = (self.league_avg_def_rating - self.home_def_rating) / self.league_avg_def_rating
        return self.home_court_advantage * (1.0 + def_edge)


# ── LoL / Esports ─────────────────────────────────────────────

@dataclass
class LoLStructure:
    """Structural factors for League of Legends markets."""
    # Patch-Sync: how well the team's champion pool aligns with current patch meta.
    # 1.0 = perfect alignment, 0.0 = completely off-meta.
    patch_sync_a: float = 0.5
    patch_sync_b: float = 0.5

    # Fearless Draft depth: number of unique champions the team has shown
    # proficiency on in the current split / tournament.
    fearless_depth_a: int = 25
    fearless_depth_b: int = 25
    league_avg_depth: int = 22

    # Blue/Red side advantage
    is_blue_side_a: bool = True
    blue_side_bonus: float = 0.015  # ~1.5 pp

    @property
    def structural_resistance(self) -> float:
        """Positive = side A structurally favoured.

        Components:
          1. Patch-Sync differential (max ±0.06)
          2. Fearless depth edge (max ±0.04)
          3. Side advantage (±0.015)
        """
        # Patch sync
        ps_diff = (self.patch_sync_a - self.patch_sync_b) * 0.12  # scale to max ~0.06

        # Fearless depth
        depth_a_edge = (self.fearless_depth_a - self.league_avg_depth) / self.league_avg_depth
        depth_b_edge = (self.fearless_depth_b - self.league_avg_depth) / self.league_avg_depth
        depth_diff = (depth_a_edge - depth_b_edge) * 0.08  # scale

        # Side
        side = self.blue_side_bonus if self.is_blue_side_a else -self.blue_side_bonus

        return ps_diff + depth_diff + side


# ── Tennis ─────────────────────────────────────────────────────

@dataclass
class TennisStructure:
    """Structural factors for Tennis markets."""
    # Court Speed Index (CPI): 1–6 scale.
    # 1 = very slow (clay), 6 = very fast (indoor hard / grass).
    court_speed_index: float = 3.0

    # Player surface synergy: fraction of career wins on this surface type.
    surface_synergy_a: float = 0.50
    surface_synergy_b: float = 0.50

    # Surface categories: "clay", "hard", "grass", "indoor_hard"
    surface: str = "hard"

    @property
    def structural_resistance(self) -> float:
        """Positive = player A structurally favoured by surface conditions.

        Surface synergy differential weighted by how extreme the CPI is.
        A very slow or very fast court amplifies surface-specialist edges.
        """
        synergy_diff = self.surface_synergy_a - self.surface_synergy_b
        # Extremity factor: neutral at CPI=3.5, peaks at CPI=1 or CPI=6
        extremity = abs(self.court_speed_index - 3.5) / 2.5  # 0.0–1.0
        amplifier = 1.0 + extremity * 0.6  # 1.0–1.6
        return synergy_diff * 0.10 * amplifier


# ── Unified Interface ─────────────────────────────────────────

@dataclass
class StructuralInput:
    """Wrapper that holds the sport-specific structural data."""
    basketball: Optional[BasketballStructure] = None
    lol: Optional[LoLStructure] = None
    tennis: Optional[TennisStructure] = None


def compute_structural_resistance(
    market: MarketState,
    structure: StructuralInput,
) -> float:
    """Return a single float: positive = side A favoured, negative = side B.

    The caller adds this to side A's probability and subtracts from side B's.
    """
    if market.sport in (Sport.NBA, Sport.CBB) and structure.basketball:
        val = structure.basketball.structural_resistance
    elif market.sport == Sport.LOL and structure.lol:
        val = structure.lol.structural_resistance
    elif market.sport == Sport.TENNIS and structure.tennis:
        val = structure.tennis.structural_resistance
    else:
        val = 0.0

    logger.debug(
        "Structural resistance for '%s' (%s): %.4f",
        market.event_title, market.sport.value, val,
    )
    return val
