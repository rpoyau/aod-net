"""Interactive Hot Marie identification game, native inquiry learner, exact decision-tree
oracle, and independent post-hoc scorer over unmodified `kernel/unified_daemon.dec`.

Architecture & Separation of Concerns (R01 Interactive Learning & Growth):
- **Unmodified domain-blind kernel:** All learning, reference recall, distinguishing-probe
  scoring, and forecast self-correction execute through `UnifiedTieredEngine` /
  `UnifiedDaemonClient` on `kernel/unified.dec` / `kernel/unified_daemon.dec` without
  modifying the native decision or memory law.
- **Strict role isolation:**
  1. `ConcealedBoardEnv` holds the hidden identity and reveals a tile reading *only* after
     a physical `TOUCH` action (after pre-touch forecasts are committed).
  2. `ReferenceTutor` answers *only* explicit learner `ASK_TUTOR(alias, tile)` operations,
     logging `actor="tutor"`, payload, delivery cut, and triggering step index.
  3. `PublicFrame` serializes only publicly available observations, recalled/tutor facts,
     and ordered native contacts — never the hidden identity or unrevealed tile readings.
  4. `InquiryLearner` consumes only `PublicFrame` contacts, records `action_source`
     (`native_chosen`, `fallback`, `forced_demo`, `abstained`), and uses `B1`/`B2` folds
     over raw temperatures (zero host-supplied equality or split-size bits in raw mode).
  5. `render_step_clauses` is an optional pure post-decision formatter so `silent=True`
     and `silent=False` produce byte-identical native choices, scores, tickets, and `.t3b`
     checkpoints.
  6. `score_episode` runs strictly post-hoc, joining hidden ground truth and the exact
     finite decision-tree solver (`solve_optimal_decision_tree`) to detect leaked targets,
     unsupported singletons, unasked clarifications, false accuracy claims, unnecessary
     queries on decisive clues, and fallback-supplied answers.

Determinism: zero IEEE-754 floats, zero `random`, zero wall-clock calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

from aodnet.unified import (
    UnifiedDaemonClient,
    UnifiedDecisionResult,
    UnifiedTieredEngine,
)

# ---------------------------------------------------------------------------
# Canonical vocabulary, thermal encoding, ports & motor IDs (pure integers)
# ---------------------------------------------------------------------------

TEMPERATURES: tuple[str, ...] = ("COLD", "COOL", "SAFE", "WARM", "HOT")
TEMP_TO_INT: dict[str, int] = {"COLD": -2, "COOL": -1, "SAFE": 0, "WARM": 1, "HOT": 2}
INT_TO_TEMP: dict[int, str] = {v: k for k, v in TEMP_TO_INT.items()}
INT_TO_IDX: dict[int, int] = {-2: 0, -1: 1, 0: 2, 1: 3, 2: 4}
IDX_TO_INT: tuple[int, ...] = (-2, -1, 0, 1, 2)
UNKNOWN_TEMP_IDX: int = 5

CANONICAL_FIVE_ALIASES: tuple[str, ...] = ("Jane", "Liz", "Marie", "Ada", "Jo")
PATTERNS_JSON_DEFAULT: Path = Path(__file__).resolve().parent.parent / "marie" / "fixtures" / "patterns.json"
PATTERNS_JSON_EXPECTED_SHA256: str = "4ea8dd61776e9fc8b97ff98962183ac7bc91564f73aa5f0139afd84e20a4f7fe"

# Dedicated inquiry ports (disjoint from existing unified.py ports 10..60, 71..72, 99)
PORT_INQUIRY_STATE: int = 80
PORT_INQUIRY_M0_C0: int = 81
PORT_INQUIRY_M0_C1: int = 82
PORT_INQUIRY_M1_C0: int = 83
PORT_INQUIRY_M1_C1: int = 84
PORT_INQUIRY_PRED: int = 85
PORT_INQUIRY_OBS: int = 86
PORT_INQUIRY_TUTOR: int = 87
PORT_INQUIRY_MEM: int = 88

# Contact ID namespaces (disjoint positive integers)
CONTACT_STATE_BASE: int = 80000
CONTACT_EP_NONCE_BASE: int = 80500
CONTACT_M0_C0_BASE: int = 81000
CONTACT_M0_C1_BASE: int = 82000
CONTACT_M1_C0_BASE: int = 83000
CONTACT_M1_C1_BASE: int = 84000
CONTACT_PRED_BASE: int = 85000
CONTACT_OBS_BASE: int = 86000
CONTACT_TUTOR_BASE: int = 87000
CONTACT_MEM_ALIAS_BASE: int = 88000
CONTACT_MEM_TILE_BASE: int = 88500

# Motor / action IDs (matching R04 conventions for 1620/1621, 1630/1631, 1650+, 1660+)
OP_RECALL_REF: int = 1400
OP_ASK_TUTOR: int = 1450
OP_TOUCH_M0: int = 1500
OP_TOUCH_M1: int = 1501
OP_TOUCH_BASE: int = 1500
OP_PROBE_UNINFORMATIVE: int = 1590
OP_PROBE_INFORMATIVE: int = 1591
OP_NAME_BASE: int = 1600
OP_DECLARE_UNRESOLVED: int = 1610
OP_DECLARE_OUTSIDE: int = 1611
OP_ACCURACY_WRONG: int = 1620
OP_ACCURACY_CORRECT: int = 1621
OP_VERDICT_RULE_OUT: int = 1630
OP_VERDICT_KEEP: int = 1631
OP_PRED_TEMP_BASE: int = 1640
OP_SAY_EXPECTED_BASE: int = 1650
OP_SAY_OBSERVED_BASE: int = 1660


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 JSON bytes (sorted keys, exact integers/strings, no floats)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_json(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def tile_to_rc1(tile: int, width: int = 10) -> tuple[int, int]:
    """Convert 0-based tile index to 1-based `(row, col)` (matching Hot Marie convention)."""
    r, c = divmod(tile, width)
    return (r + 1, c + 1)


def rc1_to_tile(row: int, col: int, width: int = 10) -> int:
    """Convert 1-based `(row, col)` to 0-based tile index."""
    return (row - 1) * width + (col - 1)


# ---------------------------------------------------------------------------
# Reference Panel Bank & Canonical Scenarios
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PanelSpec:
    name: str
    origin: str
    cells: tuple[int, ...]  # 100 integers in {-2, -1, 0, 1, 2}
    sha256: str


@dataclass(frozen=True)
class PanelBank:
    width: int
    height: int
    source_path: str
    source_sha256: str
    panels: tuple[PanelSpec, ...]
    by_name: dict[str, PanelSpec]

    @classmethod
    def load(cls, path: Path = PATTERNS_JSON_DEFAULT) -> "PanelBank":
        raw_bytes = path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()
        data = json.loads(raw_bytes.decode("utf-8"))
        width = int(data["width"])
        height = int(data["height"])
        area = width * height
        panels: list[PanelSpec] = []
        for entry in data["patterns"]:
            cells = tuple(int(v) for v in entry["cells"])
            if len(cells) != area:
                raise ValueError(f"Panel {entry['name']} has {len(cells)} cells, expected {area}")
            panels.append(
                PanelSpec(
                    name=str(entry["name"]),
                    origin=str(entry.get("origin", "")),
                    cells=cells,
                    sha256=str(entry.get("sha256", "")),
                )
            )
        by_name = {p.name: p for p in panels}
        return cls(
            width=width,
            height=height,
            source_path=str(path),
            source_sha256=digest,
            panels=tuple(panels),
            by_name=by_name,
        )

    def one_touch_separators(self, panel_names: Sequence[str]) -> list[tuple[int, int]]:
        """Return all 1-based `(row, col)` tiles that uniquely separate all given panels."""
        rows = [self.by_name[n].cells for n in panel_names]
        area = self.width * self.height
        out: list[tuple[int, int]] = []
        for k in range(area):
            if len({row[k] for row in rows}) == len(rows):
                out.append(tile_to_rc1(k, self.width))
        return out


@dataclass(frozen=True)
class InquiryScenario:
    """Complete public + concealed specification of one interactive identification episode.

    `hidden_slot` and `override_readings` belong strictly to the environment and post-hoc
    scorer — they are never serialized into `PublicFrame` or shown to the learner/tutor.
    """

    episode_id: str
    split: str  # "train" | "dev" | "heldout" | "control"
    aliases: tuple[str, ...]
    panel_names: tuple[str, ...]
    hidden_slot: int  # index into `aliases`/`panel_names` (or -1 if synthetic outside-known)
    start_tile: int  # public starting clue tile (-1 if no starting clue)
    menu_tiles: tuple[int, ...]  # ordered permitted physical touch tiles
    max_touches: int
    max_questions: int
    tutor_mode: str = "accurate"  # "accurate" | "missing" | "misleading" | "disabled"
    withheld_memory_refs: tuple[tuple[int, int], ...] = ()  # (cand_slot, tile) omitted from learner ref store
    override_readings: tuple[tuple[int, int], ...] = ()  # (tile, temp_int) for outside-all-known control
    deliberate_wrong_forecast: Optional[tuple[int, int, int]] = None  # (step_idx, cand_slot, wrong_temp_idx)
    description: str = ""

    def public_spec_dict(self) -> dict[str, Any]:
        """Strictly public scenario header (zero hidden identity or unrevealed board readings)."""
        return {
            "episode_id": self.episode_id,
            "split": self.split,
            "aliases": list(self.aliases),
            "menu_tiles": list(self.menu_tiles),
            "start_tile": self.start_tile,
            "max_touches": self.max_touches,
            "max_questions": self.max_questions,
            "tutor_mode_declared": self.tutor_mode != "disabled",
        }

    def structural_public_dict(self) -> dict[str, Any]:
        """Public structural spec excluding `episode_id` so two hidden branches share byte-identical nonces."""
        return {
            "aliases": list(self.aliases),
            "menu_tiles": list(self.menu_tiles),
            "start_tile": self.start_tile,
            "max_touches": self.max_touches,
            "max_questions": self.max_questions,
            "tutor_mode_declared": self.tutor_mode != "disabled",
        }


def build_two_candidate_scenarios(bank: PanelBank) -> dict[str, list[InquiryScenario]]:
    """Build leak-free train vs held-out 2-candidate distinguishing scenarios from `patterns.json`.

    - Training bank uses ONLY `{marie-10x10, pilot-17, pilot-29}`.
    - Held-out reserve bank involves unseen `{heldout-43, shuffled-43}`, including the
      exact R01 fixture `pilot-29` vs `heldout-43` at row 3 col 8 (right distinguishes,
      down ties), matched `down` fixture at row 4 col 4, and ambiguous twin at row 4 col 7.
    """
    train_pairs = (
        ("marie-10x10", "pilot-17"),
        ("marie-10x10", "pilot-29"),
        ("pilot-17", "pilot-29"),
    )
    heldout_pairs = (
        ("pilot-29", "heldout-43"),
        ("marie-10x10", "heldout-43"),
        ("pilot-17", "heldout-43"),
        ("heldout-43", "shuffled-43"),
    )

    def collect(pairs: Sequence[tuple[str, str]], split: str) -> tuple[list[InquiryScenario], list[InquiryScenario]]:
        distinguishing: list[InquiryScenario] = []
        twins: list[InquiryScenario] = []
        for p_a, p_b in pairs:
            ca = bank.by_name[p_a].cells
            cb = bank.by_name[p_b].cells
            for r in range(bank.height - 1):
                for c in range(bank.width - 1):
                    t = r * bank.width + c
                    right_t = r * bank.width + (c + 1)
                    down_t = (r + 1) * bank.width + c
                    if ca[t] != cb[t]:
                        continue
                    r_diff = ca[right_t] != cb[right_t]
                    d_diff = ca[down_t] != cb[down_t]
                    if r_diff ^ d_diff:
                        tag = "right" if r_diff else "down"
                        for hidden_slot in (0, 1):
                            ep_id = f"{split}_{p_a}_vs_{p_b}_r{r+1}c{c+1}_{tag}_h{hidden_slot}"
                            distinguishing.append(
                                InquiryScenario(
                                    episode_id=ep_id,
                                    split=split,
                                    aliases=(f"CandA_{p_a}", f"CandB_{p_b}"),
                                    panel_names=(p_a, p_b),
                                    hidden_slot=hidden_slot,
                                    start_tile=t,
                                    menu_tiles=(right_t, down_t),
                                    max_touches=1,
                                    max_questions=4,
                                    description=f"{p_a} vs {p_b} at r{r+1}c{c+1}: {tag} distinguishes",
                                )
                            )
                    elif not r_diff and not d_diff:
                        ep_id = f"{split}_twin_{p_a}_vs_{p_b}_r{r+1}c{c+1}_h0"
                        twins.append(
                            InquiryScenario(
                                episode_id=ep_id,
                                split=split,
                                aliases=(f"CandA_{p_a}", f"CandB_{p_b}"),
                                panel_names=(p_a, p_b),
                                hidden_slot=0,
                                start_tile=t,
                                menu_tiles=(right_t, down_t),
                                max_touches=1,
                                max_questions=4,
                                description=f"Ambiguous twin {p_a} vs {p_b} at r{r+1}c{c+1}: both right and down tie",
                            )
                        )
        return distinguishing, twins

    tr_dist, tr_twins = collect(train_pairs, "train")
    ho_dist, ho_twins = collect(heldout_pairs, "heldout")
    return {
        "train_distinguishing": tr_dist,
        "train_twins": tr_twins,
        "heldout_distinguishing": ho_dist,
        "heldout_twins": ho_twins,
    }


def make_canonical_scenarios(bank: PanelBank) -> dict[str, InquiryScenario]:
    """Return the named R01/R04 canonical scenarios required by the vertical slice."""
    all_five = tuple(p.name for p in bank.panels)
    # R01 pilot-29 vs heldout-43 at r3c8 (tile 27): right (28) distinguishes (COOL vs COLD), down (37) ties (SAFE)
    two_right_h0 = InquiryScenario(
        episode_id="r01_pilot29_vs_heldout43_r3c8_right_h0",
        split="heldout",
        aliases=("Pilot29", "Heldout43"),
        panel_names=("pilot-29", "heldout-43"),
        hidden_slot=0,
        start_tile=rc1_to_tile(3, 8),
        menu_tiles=(rc1_to_tile(3, 9), rc1_to_tile(4, 8)),
        max_touches=1,
        max_questions=4,
        description="R01 canonical right-distinguishing fixture (hidden=pilot-29 -> COOL)",
    )
    two_right_h1 = InquiryScenario(
        episode_id="r01_pilot29_vs_heldout43_r3c8_right_h1",
        split="heldout",
        aliases=("Pilot29", "Heldout43"),
        panel_names=("pilot-29", "heldout-43"),
        hidden_slot=1,
        start_tile=rc1_to_tile(3, 8),
        menu_tiles=(rc1_to_tile(3, 9), rc1_to_tile(4, 8)),
        max_touches=1,
        max_questions=4,
        description="R01 canonical right-distinguishing fixture (hidden=heldout-43 -> COLD)",
    )
    # Matched down-distinguishing fixture: pilot-29 vs heldout-43 at r4c4 (tile 33): right (34) ties SAFE, down (43) HOT vs COLD
    two_down_h0 = InquiryScenario(
        episode_id="r01_pilot29_vs_heldout43_r4c4_down_h0",
        split="heldout",
        aliases=("Pilot29", "Heldout43"),
        panel_names=("pilot-29", "heldout-43"),
        hidden_slot=0,
        start_tile=rc1_to_tile(4, 4),
        menu_tiles=(rc1_to_tile(4, 5), rc1_to_tile(5, 4)),
        max_touches=1,
        max_questions=4,
        description="Matched down-distinguishing fixture (hidden=pilot-29 -> HOT)",
    )
    two_down_h1 = InquiryScenario(
        episode_id="r01_pilot29_vs_heldout43_r4c4_down_h1",
        split="heldout",
        aliases=("Pilot29", "Heldout43"),
        panel_names=("pilot-29", "heldout-43"),
        hidden_slot=1,
        start_tile=rc1_to_tile(4, 4),
        menu_tiles=(rc1_to_tile(4, 5), rc1_to_tile(5, 4)),
        max_touches=1,
        max_questions=4,
        description="Matched down-distinguishing fixture (hidden=heldout-43 -> COLD)",
    )
    # Missing-reference twin: pilot-29 vs heldout-43 at r3c8 with Heldout43's right-tile reference withheld
    two_missing_ref = InquiryScenario(
        episode_id="r01_pilot29_vs_heldout43_r3c8_missing_ref",
        split="heldout",
        aliases=("Pilot29", "Heldout43"),
        panel_names=("pilot-29", "heldout-43"),
        hidden_slot=0,
        start_tile=rc1_to_tile(3, 8),
        menu_tiles=(rc1_to_tile(3, 9), rc1_to_tile(4, 8)),
        max_touches=1,
        max_questions=4,
        tutor_mode="accurate",
        withheld_memory_refs=((1, rc1_to_tile(3, 9)),),
        description="Missing reference requires explicit ASK_TUTOR before touching",
    )
    # Misleading-tutor control: tutor gives wrong reading for Heldout43 at (3,9), physical touch corrects
    two_misleading_tutor = InquiryScenario(
        episode_id="r01_pilot29_vs_heldout43_r3c8_misleading_tutor",
        split="control",
        aliases=("Pilot29", "Heldout43"),
        panel_names=("pilot-29", "heldout-43"),
        hidden_slot=1,
        start_tile=rc1_to_tile(3, 8),
        menu_tiles=(rc1_to_tile(3, 9), rc1_to_tile(4, 8)),
        max_touches=1,
        max_questions=4,
        tutor_mode="misleading",
        withheld_memory_refs=((1, rc1_to_tile(3, 9)),),
        description="Misleading tutor claim corrected by physical touch observation",
    )
    # Ambiguous twins: pilot-29 vs heldout-43 at r4c7 (tile 36): both right (37) and down (46) tie
    ambiguous_twins = InquiryScenario(
        episode_id="control_ambiguous_twins_r4c7",
        split="control",
        aliases=("Pilot29", "Heldout43"),
        panel_names=("pilot-29", "heldout-43"),
        hidden_slot=0,
        start_tile=rc1_to_tile(4, 7),
        menu_tiles=(rc1_to_tile(4, 8), rc1_to_tile(5, 7)),
        max_touches=1,
        max_questions=4,
        description="Ambiguous twins across full menu -> warranted UNRESOLVED",
    )
    # Decisive starting clue: full-board 1-touch separator (4,6) = tile 35 uniquely identifies Liz
    decisive_clue = InquiryScenario(
        episode_id="control_decisive_clue_r4c6_liz",
        split="control",
        aliases=CANONICAL_FIVE_ALIASES,
        panel_names=all_five,
        hidden_slot=1,
        start_tile=rc1_to_tile(4, 6),
        menu_tiles=(16, 84, 62, 64),
        max_touches=2,
        max_questions=4,
        description="Decisive starting clue at (4,6) -> immediate NAME Liz with 0 touches / 0 questions",
    )
    # 5-candidate R04 Jane/Liz/Marie/Ada/Jo lesson: menu [16, 84, 62, 64], BOTH second-touch branches
    five_liz = InquiryScenario(
        episode_id="r04_five_cand_liz_safe_safe",
        split="heldout",
        aliases=CANONICAL_FIVE_ALIASES,
        panel_names=all_five,
        hidden_slot=1,  # Liz (pilot-17)
        start_tile=-1,
        menu_tiles=(16, 84, 62, 64),
        max_touches=4,
        max_questions=4,
        description="R04 5-candidate worked example: (2,7)=SAFE -> {Liz,Jo}, (9,5)=SAFE -> Liz",
    )
    five_jo = InquiryScenario(
        episode_id="r04_five_cand_jo_safe_cold",
        split="heldout",
        aliases=CANONICAL_FIVE_ALIASES,
        panel_names=all_five,
        hidden_slot=4,  # Jo (shuffled-43)
        start_tile=-1,
        menu_tiles=(16, 84, 62, 64),
        max_touches=4,
        max_questions=4,
        description="R04 5-candidate alternate branch from identical prefix: (2,7)=SAFE -> {Liz,Jo}, (9,5)=COLD -> Jo",
    )
    five_outside = InquiryScenario(
        episode_id="r04_five_cand_outside_known_hot",
        split="control",
        aliases=CANONICAL_FIVE_ALIASES,
        panel_names=all_five,
        hidden_slot=1,
        start_tile=-1,
        menu_tiles=(16, 84, 62, 64),
        max_touches=4,
        max_questions=4,
        override_readings=((84, TEMP_TO_INT["HOT"]),),
        description="Incompatible HOT return at (9,5) leaves [] -> warranted OUTSIDE_KNOWN",
    )
    five_swapped_aliases = InquiryScenario(
        episode_id="r04_five_cand_swapped_aliases_liz",
        split="heldout",
        aliases=("Panel_Z", "Panel_Y", "Panel_X", "Panel_W", "Panel_V"),
        panel_names=all_five,
        hidden_slot=1,
        start_tile=-1,
        menu_tiles=(64, 16, 62, 84),
        max_touches=4,
        max_questions=4,
        description="Swapped aliases and reordered menu invariance check (hidden=Panel_Y / pilot-17)",
    )
    five_wrong_forecast = InquiryScenario(
        episode_id="r04_five_cand_deliberate_wrong_forecast",
        split="control",
        aliases=CANONICAL_FIVE_ALIASES,
        panel_names=all_five,
        hidden_slot=1,
        start_tile=-1,
        menu_tiles=(16, 84, 62, 64),
        max_touches=4,
        max_questions=4,
        deliberate_wrong_forecast=(1, 1, 0),  # step 1 (tile 84), Liz wrongly forecasts COLD(0) vs actual SAFE(2)
        description="Deliberately wrong pre-touch forecast triggers explicit mismatch correction",
    )
    return {
        "two_right_h0": two_right_h0,
        "two_right_h1": two_right_h1,
        "two_down_h0": two_down_h0,
        "two_down_h1": two_down_h1,
        "two_missing_ref": two_missing_ref,
        "two_misleading_tutor": two_misleading_tutor,
        "ambiguous_twins": ambiguous_twins,
        "decisive_clue": decisive_clue,
        "five_liz": five_liz,
        "five_jo": five_jo,
        "five_outside": five_outside,
        "five_swapped_aliases": five_swapped_aliases,
        "five_wrong_forecast": five_wrong_forecast,
    }


# ---------------------------------------------------------------------------
# Exact Finite Decision-Tree Minimum-Probe Solver & Policy Comparison
# ---------------------------------------------------------------------------

# Verified R04 finite-menu lookahead counterexample:
# 6 distinguishable candidates over 4 tiles using thermal indices {0=COLD, 1=COOL, 2=SAFE}:
#   Exact optimal decision tree: 12 total touches (worst depth 3)
#   Immediate-split AND 1-step lookahead: 13 total touches (worst depth 3)
LOOKAHEAD_COUNTEREXAMPLE_MATRIX: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 0),
    (2, 1, 2, 2),
    (0, 1, 1, 2),
    (1, 0, 2, 2),
    (1, 0, 0, 0),
    (1, 0, 2, 0),
)


@dataclass(frozen=True)
class OptimalTreeResult:
    min_total_touches: int
    min_worst_depth: int
    optimal_first_tile_idx: Optional[int]
    distinguishable_classes: tuple[tuple[int, ...], ...]
    exact_touches_per_candidate: dict[int, int]


def solve_optimal_decision_tree(
    signature_matrix: Sequence[Sequence[int]],
    candidate_indices: Optional[Sequence[int]] = None,
) -> OptimalTreeResult:
    """Exact exhaustive finite decision-tree solver (scorer/oracle side only).

    Minimizes total physical touches across all candidates under uniform prior, breaking
    ties by worst-case depth and then tile index. Handles indistinguishable twins cleanly:
    when no remaining tile separates a candidate subset, that subset terminates as one
    equivalence class with `0` further touches.
    """
    n_cands = len(signature_matrix)
    if n_cands == 0:
        return OptimalTreeResult(0, 0, None, (), {})
    n_tiles = len(signature_matrix[0])
    init_cands = tuple(range(n_cands) if candidate_indices is None else sorted(candidate_indices))
    memo: dict[tuple[tuple[int, ...], int], tuple[int, int, Optional[int]]] = {}

    def rec(cands: tuple[int, ...], used_mask: int) -> tuple[int, int, Optional[int]]:
        if len(cands) <= 1:
            return (0, 0, None)
        key = (cands, used_mask)
        if key in memo:
            return memo[key]
        best: Optional[tuple[int, int, Optional[int]]] = None
        for t in range(n_tiles):
            if used_mask & (1 << t):
                continue
            groups: dict[int, list[int]] = {}
            for c in cands:
                groups.setdefault(signature_matrix[c][t], []).append(c)
            if len(groups) <= 1:
                continue
            tot = len(cands)
            worst = 0
            for g in groups.values():
                gt, gw, _ = rec(tuple(g), used_mask | (1 << t))
                tot += gt
                if 1 + gw > worst:
                    worst = 1 + gw
            cand_ans = (tot, worst, t)
            if best is None or cand_ans < best:
                best = cand_ans
        ans = best if best is not None else (0, 0, None)
        memo[key] = ans
        return ans

    total_t, worst_d, root_t = rec(init_cands, 0)

    # Reconstruct per-candidate touch depth and terminal equivalence classes
    classes: list[tuple[int, ...]] = []
    per_cand: dict[int, int] = {}

    def walk(cands: tuple[int, ...], used_mask: int, depth: int) -> None:
        _, _, t = rec(cands, used_mask)
        if t is None:
            classes.append(cands)
            for c in cands:
                per_cand[c] = depth
            return
        groups: dict[int, list[int]] = {}
        for c in cands:
            groups.setdefault(signature_matrix[c][t], []).append(c)
        for val in sorted(groups):
            walk(tuple(groups[val]), used_mask | (1 << t), depth + 1)

    walk(init_cands, 0, 0)
    return OptimalTreeResult(
        min_total_touches=total_t,
        min_worst_depth=worst_d,
        optimal_first_tile_idx=root_t,
        distinguishable_classes=tuple(sorted(classes)),
        exact_touches_per_candidate=per_cand,
    )


def evaluate_menu_policies(signature_matrix: Sequence[Sequence[int]]) -> dict[str, dict[str, Any]]:
    """Compare exact optimum against fixed_order, immediate_split, and one_step_lookahead.

    Explicitly tags every host-supplied ranking feature (`host_supplied_features`) so
    heuristic baselines are never conflated with raw native learner policies.
    """
    n_cands = len(signature_matrix)
    n_tiles = len(signature_matrix[0]) if n_cands else 0
    opt = solve_optimal_decision_tree(signature_matrix)

    def run_policy(policy: str) -> dict[str, Any]:
        per_cand: dict[int, int] = {}

        def rec(cands: tuple[int, ...], used_mask: int, depth: int) -> tuple[int, int]:
            if len(cands) <= 1:
                for c in cands:
                    per_cand[c] = depth
                return (0, 0)
            avail = [t for t in range(n_tiles) if not (used_mask & (1 << t))]
            informative: list[tuple[int, dict[int, list[int]]]] = []
            for t in avail:
                groups: dict[int, list[int]] = {}
                for c in cands:
                    groups.setdefault(signature_matrix[c][t], []).append(c)
                if len(groups) > 1:
                    informative.append((t, groups))
            if not informative:
                for c in cands:
                    per_cand[c] = depth
                return (0, 0)

            if policy == "fixed_order":
                t, groups = informative[0]
            elif policy == "immediate_split":
                t, groups = min(
                    informative,
                    key=lambda item: (
                        max(len(g) for g in item[1].values()),
                        sum(len(g) * len(g) for g in item[1].values()),
                        item[0],
                    ),
                )
            elif policy == "one_step_lookahead":
                def la_key(item: tuple[int, dict[int, list[int]]]) -> tuple[int, int, int, int]:
                    t0, g0 = item
                    rem_unresolved = 0
                    for g in g0.values():
                        if len(g) <= 1:
                            continue
                        best_next = len(g) - 1
                        for t1 in avail:
                            if t1 == t0:
                                continue
                            g1: dict[int, list[int]] = {}
                            for c in g:
                                g1.setdefault(signature_matrix[c][t1], []).append(c)
                            unresolved = sum(max(0, len(sg) - 1) for sg in g1.values())
                            if unresolved < best_next:
                                best_next = unresolved
                        rem_unresolved += best_next
                    return (
                        rem_unresolved,
                        max(len(g) for g in g0.values()),
                        sum(len(g) * len(g) for g in g0.values()),
                        t0,
                    )

                t, groups = min(informative, key=la_key)
            else:
                raise ValueError(f"unknown policy: {policy}")

            tot = len(cands)
            worst = 0
            for val in sorted(groups):
                gt, gw = rec(tuple(groups[val]), used_mask | (1 << t), depth + 1)
                tot += gt
                if 1 + gw > worst:
                    worst = 1 + gw
            return (tot, worst)

        tot, worst = rec(tuple(range(n_cands)), 0, 0)
        host_feats = {
            "fixed_order": (),
            "immediate_split": ("host_immediate_split_size",),
            "one_step_lookahead": ("host_immediate_split_size", "host_one_step_lookahead_bit"),
        }[policy]
        return {
            "total_touches": tot,
            "worst_depth": worst,
            "excess_over_optimal": tot - opt.min_total_touches,
            "per_candidate_touches": per_cand,
            "host_supplied_features": list(host_feats),
        }

    return {
        "exact_optimal_oracle": {
            "total_touches": opt.min_total_touches,
            "worst_depth": opt.min_worst_depth,
            "optimal_first_tile_idx": opt.optimal_first_tile_idx,
            "distinguishable_classes": [list(c) for c in opt.distinguishable_classes],
            "per_candidate_touches": opt.exact_touches_per_candidate,
            "host_supplied_features": ["scorer_oracle_exact_search"],
        },
        "fixed_order": run_policy("fixed_order"),
        "immediate_split": run_policy("immediate_split"),
        "one_step_lookahead": run_policy("one_step_lookahead"),
    }


# ---------------------------------------------------------------------------
# Isolated Runtime Roles: ConcealedBoardEnv, ReferenceTutor, PublicFrame
# ---------------------------------------------------------------------------


class ConcealedBoardEnv:
    """Environment holding the concealed panel identity.

    Exposes *only* the requested tile's reading on an explicit physical touch (or the
    declared public starting clue). Never exposes the hidden identity to the learner.
    """

    def __init__(self, bank: PanelBank, scenario: InquiryScenario) -> None:
        self._bank = bank
        self._scenario = scenario
        self._overrides: dict[int, int] = dict(scenario.override_readings)
        self._touched: set[int] = set()
        if scenario.hidden_slot >= 0:
            self._hidden_cells = bank.by_name[scenario.panel_names[scenario.hidden_slot]].cells
        else:
            self._hidden_cells = ()

    def public_start_clue(self) -> Optional[tuple[int, int]]:
        if self._scenario.start_tile < 0:
            return None
        t = self._scenario.start_tile
        return (t, self._read_tile_int(t))

    def touch(self, tile: int) -> int:
        if tile not in self._scenario.menu_tiles:
            raise ValueError(f"Illegal touch tile {tile} not in menu {self._scenario.menu_tiles}")
        self._touched.add(tile)
        return self._read_tile_int(tile)

    def _read_tile_int(self, tile: int) -> int:
        if tile in self._overrides:
            return self._overrides[tile]
        return self._hidden_cells[tile]


@dataclass(frozen=True)
class TutorReply:
    actor: str  # "tutor"
    alias: str
    cand_slot: int
    tile: int
    reading_idx: int  # 0..4 or UNKNOWN_TEMP_IDX (5)
    known: bool
    delivery_cut: int
    trigger_step_index: int
    misleading: bool = False  # scorer metadata only; not sent to learner


class ReferenceTutor:
    """Explicit tutor that answers *only* requested reference queries `(cand_slot, tile)`.

    Supports `"accurate"`, `"missing"` (explicit UNKNOWN), `"misleading"` (wrong reading
    subsequently correctable by physical touch), and `"disabled"`.
    """

    def __init__(self, bank: PanelBank, scenario: InquiryScenario) -> None:
        self._bank = bank
        self._scenario = scenario
        self._mode = scenario.tutor_mode

    def answer_reference(self, cand_slot: int, tile: int, delivery_cut: int, trigger_step: int) -> TutorReply:
        alias = self._scenario.aliases[cand_slot]
        if self._mode in ("disabled", "missing"):
            return TutorReply(
                actor="tutor",
                alias=alias,
                cand_slot=cand_slot,
                tile=tile,
                reading_idx=UNKNOWN_TEMP_IDX,
                known=False,
                delivery_cut=delivery_cut,
                trigger_step_index=trigger_step,
                misleading=False,
            )
        panel_name = self._scenario.panel_names[cand_slot]
        true_idx = INT_TO_IDX[self._bank.by_name[panel_name].cells[tile]]
        if self._mode == "misleading":
            # Deterministic wrong reading: shift cyclically by +2 (e.g., COLD(0)->SAFE(2))
            wrong_idx = (true_idx + 2) % 5
            return TutorReply(
                actor="tutor",
                alias=alias,
                cand_slot=cand_slot,
                tile=tile,
                reading_idx=wrong_idx,
                known=True,
                delivery_cut=delivery_cut,
                trigger_step_index=trigger_step,
                misleading=True,
            )
        return TutorReply(
            actor="tutor",
            alias=alias,
            cand_slot=cand_slot,
            tile=tile,
            reading_idx=true_idx,
            known=True,
            delivery_cut=delivery_cut,
            trigger_step_index=trigger_step,
            misleading=False,
        )


@dataclass(frozen=True)
class PublicFrame:
    """Serialized blinded input contract delivered from Game -> Learner."""

    episode_id: str
    step_index: int
    candidate_aliases: tuple[str, ...]
    menu_tiles: tuple[int, ...]
    allowed_motors: tuple[int, ...]
    observed_clues: tuple[tuple[int, int], ...]  # (tile, temp_idx 0..4) already publicly revealed
    known_references: tuple[tuple[int, int, int, str], ...]  # (cand_slot, tile, temp_idx, source_actor)
    surviving_slots: tuple[int, ...]
    touches_remaining: int
    questions_remaining: int
    contact_stream: tuple[tuple[int, int], ...]  # ordered (port_id, contact_id) sent to daemon

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "step_index": self.step_index,
            "candidate_aliases": list(self.candidate_aliases),
            "menu_tiles": list(self.menu_tiles),
            "allowed_motors": list(self.allowed_motors),
            "observed_clues": [list(x) for x in self.observed_clues],
            "known_references": [list(x) for x in self.known_references],
            "surviving_slots": list(self.surviving_slots),
            "touches_remaining": self.touches_remaining,
            "questions_remaining": self.questions_remaining,
            "contact_stream": [list(x) for x in self.contact_stream],
        }

    def canonical_bytes(self) -> bytes:
        return canonical_json_bytes(self.to_dict())

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# Episode Transcript, Forecast Correction & Optional Silent/Spoken Renderer
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ForecastExplanation:
    cand_slot: int
    alias: str
    tile: int
    predicted_idx: int
    observed_idx: int
    accuracy_motor: int  # 1621 CORRECT | 1620 WRONG
    verdict_motor: int  # 1631 KEEP | 1630 RULE_OUT
    accuracy_source: str  # "native_chosen" | "fallback" | "abstained"
    verdict_source: str
    accuracy_scores: tuple[int, int, int, int]  # (best, second, b0, fold)
    accuracy_voters: tuple[int, ...]
    verdict_scores: tuple[int, int, int, int]
    verdict_voters: tuple[int, ...]
    rendered: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "cand_slot": self.cand_slot,
            "alias": self.alias,
            "tile": self.tile,
            "predicted_idx": self.predicted_idx,
            "observed_idx": self.observed_idx,
            "accuracy_motor": self.accuracy_motor,
            "verdict_motor": self.verdict_motor,
            "accuracy_source": self.accuracy_source,
            "verdict_source": self.verdict_source,
            "accuracy_scores": list(self.accuracy_scores),
            "accuracy_voters": list(self.accuracy_voters),
            "verdict_scores": list(self.verdict_scores),
            "verdict_voters": list(self.verdict_voters),
            "rendered": self.rendered,
        }


@dataclass(frozen=True)
class DecisionStepRecord:
    step_index: int
    operation: str  # "RECALL_REF" | "ASK_TUTOR" | "TOUCH" | "NAME" | "UNRESOLVED" | "OUTSIDE_KNOWN" | "ABSTAIN"
    actor: str  # "learner" | "tutor"
    public_frame: PublicFrame
    admissible_motors: tuple[int, ...]
    chosen_motor: int
    action_source: str  # "native_chosen" | "fallback" | "forced_demo" | "abstained"
    best_score: int
    second_score: int
    b0_score: int
    fold_score: int
    voting_folds: tuple[int, ...]
    decision_cut: int
    ticket_id: int
    return_sign: Optional[int]  # +1 | 0 | -1 | None (frozen eval)
    tile: Optional[int]
    target_cand_slot: Optional[int]
    pre_outcome_forecasts: tuple[tuple[int, int], ...]  # (cand_slot, predicted_idx) committed BEFORE reveal
    observed_reading_idx: Optional[int]
    survivors_before: tuple[int, ...]
    survivors_after: tuple[int, ...]
    explanations: tuple[ForecastExplanation, ...] = ()
    tutor_reply: Optional[TutorReply] = None
    rendered_utterance: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_index": self.step_index,
            "operation": self.operation,
            "actor": self.actor,
            "public_frame_sha256": self.public_frame.sha256(),
            "public_frame": self.public_frame.to_dict(),
            "admissible_motors": list(self.admissible_motors),
            "chosen_motor": self.chosen_motor,
            "action_source": self.action_source,
            "best_score": self.best_score,
            "second_score": self.second_score,
            "b0_score": self.b0_score,
            "fold_score": self.fold_score,
            "voting_folds": list(self.voting_folds),
            "decision_cut": self.decision_cut,
            "ticket_id": self.ticket_id,
            "return_sign": self.return_sign,
            "tile": self.tile,
            "target_cand_slot": self.target_cand_slot,
            "pre_outcome_forecasts": [list(x) for x in self.pre_outcome_forecasts],
            "observed_reading_idx": self.observed_reading_idx,
            "survivors_before": list(self.survivors_before),
            "survivors_after": list(self.survivors_after),
            "explanations": [e.to_dict() for e in self.explanations],
            "tutor_reply": (
                None
                if self.tutor_reply is None
                else {
                    "actor": self.tutor_reply.actor,
                    "alias": self.tutor_reply.alias,
                    "cand_slot": self.tutor_reply.cand_slot,
                    "tile": self.tutor_reply.tile,
                    "reading_idx": self.tutor_reply.reading_idx,
                    "known": self.tutor_reply.known,
                    "delivery_cut": self.tutor_reply.delivery_cut,
                    "trigger_step_index": self.tutor_reply.trigger_step_index,
                }
            ),
            "rendered_utterance": self.rendered_utterance,
        }


@dataclass(frozen=True)
class EpisodeRecord:
    episode_id: str
    split: str
    frozen: bool
    silent: bool
    credit_mode: str
    scenario_public: dict[str, Any]
    steps: tuple[DecisionStepRecord, ...]
    terminal_operation: str  # "NAME" | "UNRESOLVED" | "OUTSIDE_KNOWN" | "ABSTAIN"
    terminal_candidates: tuple[int, ...]
    terminal_action_source: str
    physical_touches: int
    tutor_queries: int
    memory_reads: int
    native_profile: Optional[dict[str, Any]] = None

    def native_decision_signature(self) -> list[dict[str, Any]]:
        """Renderer-independent native choice/score/ticket stream (for silent vs spoken checks)."""
        sig: list[dict[str, Any]] = []
        for s in self.steps:
            sig.append(
                {
                    "step": s.step_index,
                    "op": s.operation,
                    "frame_sha": s.public_frame.sha256(),
                    "admissible": list(s.admissible_motors),
                    "chosen": s.chosen_motor,
                    "source": s.action_source,
                    "scores": [s.best_score, s.second_score, s.b0_score, s.fold_score],
                    "voters": list(s.voting_folds),
                    "cut": s.decision_cut,
                    "ticket": s.ticket_id,
                    "ret": s.return_sign,
                    "forecasts": [list(x) for x in s.pre_outcome_forecasts],
                    "obs": s.observed_reading_idx,
                    "after": list(s.survivors_after),
                    "exps": [
                        [e.cand_slot, e.accuracy_motor, e.verdict_motor, list(e.accuracy_scores), list(e.accuracy_voters)]
                        for e in s.explanations
                    ],
                }
            )
        return sig

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "split": self.split,
            "frozen": self.frozen,
            "silent": self.silent,
            "credit_mode": self.credit_mode,
            "scenario_public": self.scenario_public,
            "steps": [s.to_dict() for s in self.steps],
            "terminal_operation": self.terminal_operation,
            "terminal_candidates": list(self.terminal_candidates),
            "terminal_action_source": self.terminal_action_source,
            "physical_touches": self.physical_touches,
            "tutor_queries": self.tutor_queries,
            "memory_reads": self.memory_reads,
            "native_profile": self.native_profile,
        }


def render_forecast_clause(alias: str, tile: int, predicted_idx: int, observed_idx: int, accuracy_motor: int, verdict_motor: int) -> str:
    """Pure post-decision renderer for self-correction clauses (never touches daemon)."""
    row, col = tile_to_rc1(tile)
    pred_w = TEMPERATURES[predicted_idx] if 0 <= predicted_idx < 5 else "UNKNOWN"
    obs_w = TEMPERATURES[observed_idx] if 0 <= observed_idx < 5 else "UNKNOWN"
    acc_w = "My forecast matched." if accuracy_motor == OP_ACCURACY_CORRECT else "My forecast was wrong."
    verd_w = f"I would keep {alias} as a candidate." if verdict_motor == OP_VERDICT_KEEP else f"I would rule out {alias}."
    return f"I expected {pred_w} for {alias} at row {row}, column {col}. I felt {obs_w}. {acc_w} {verd_w}"


def render_step_utterance(
    operation: str,
    aliases: Sequence[str],
    tile: Optional[int],
    target_cand_slot: Optional[int],
    survivors_after: Sequence[int],
) -> str:
    """Pure post-decision renderer for operations (never touches daemon)."""
    if operation == "TOUCH" and tile is not None:
        r, c = tile_to_rc1(tile)
        return f"Please touch row {r}, column {c}."
    if operation == "ASK_TUTOR" and tile is not None and target_cand_slot is not None:
        r, c = tile_to_rc1(tile)
        return f"Tutor, what is the reference reading for {aliases[target_cand_slot]} at row {r}, column {c}?"
    if operation == "NAME" and target_cand_slot is not None:
        return f"The evidence identifies {aliases[target_cand_slot]}."
    if operation == "UNRESOLVED":
        names = ", ".join(aliases[i] for i in survivors_after)
        return f"The remaining candidates are indistinguishable on this menu: {names}."
    if operation == "OUTSIDE_KNOWN":
        return "No known candidate matches the observed readings."
    return "I abstain without sufficient evidence."


# ---------------------------------------------------------------------------
# Native Passive Profile Capture & Causal Fold Attribution
# ---------------------------------------------------------------------------


def _serialize_fraction_map(d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        if isinstance(v, Fraction):
            out[k] = f"{v.numerator}/{v.denominator}" if v.denominator != 1 else str(v.numerator)
        else:
            out[k] = v
    return out


def capture_native_profile(
    eng: UnifiedTieredEngine,
    sadar_width: int = 64,
    max_fold_records: int = 64,
) -> dict[str, Any]:
    """Capture a strictly passive snapshot from `kernel/unified_daemon.dec`.

    Includes `inspect`, raw + decoded `metrics` (`tesseract_total_cells`, `q4_tesseract_units`,
    `rung_histogram`, `octal_coord_span`), `sadar_window`, `sadar_coverage`, and ordered
    `fold_get` records (`fold_id`, `scale`, `inner_action`, `commit_cut`, `last_commit_cut`,
    `lineage_hash`, `carried_r`, `closures`, `active`, `removed`, `inner_ports`, `inner_contacts`).
    Calling this never mutates `SELF` state.
    """
    ins = eng.cpu.inspect()
    met = eng.metrics()
    sw = _serialize_fraction_map(eng.sadar_window(sadar_width))
    cov = eng.sadar_coverage(sadar_width)
    folds_total = int(ins["folds_total"])
    n_dump = min(folds_total, max_fold_records)
    fold_records: list[dict[str, Any]] = []
    for idx in range(n_dump):
        raw = eng.cpu.raw(f"fold_get {idx}")
        toks = raw.split()
        if not toks or toks[0] != "OK":
            continue
        vals = [int(x) for x in toks[1:]]
        k_in = vals[11]
        inner_ports = vals[12 : 12 + k_in]
        inner_contacts = vals[12 + k_in : 12 + 2 * k_in]
        fold_records.append(
            {
                "slot": idx,
                "fold_id": vals[0],
                "scale": vals[1],
                "inner_action": vals[2],
                "commit_cut": vals[3],
                "last_commit_cut": vals[4],
                "lineage_hash": vals[5],
                "carried_r": vals[6],
                "closures": vals[7],
                "active": vals[8],
                "removed": vals[9],
                "exposed_count": vals[10],
                "inner_ports": inner_ports,
                "inner_contacts": inner_contacts,
                "raw": raw,
            }
        )
    return {
        "schema": "aod.net.inquiry.profile.v1",
        "inspect": ins,
        "metrics": met,
        "sadar_window": sw,
        "sadar_coverage": cov,
        "folds_dumped": len(fold_records),
        "folds_total": folds_total,
        "folds_truncated": folds_total > len(fold_records),
        "fold_records": fold_records,
    }


def probe_fold_causal_attribution(
    eng: UnifiedTieredEngine,
    contacts: Sequence[tuple[int, int]],
    admissible: Sequence[int],
    fold_id: int,
) -> dict[str, Any]:
    """Perform a reversible single-fold removal and exact restoration attribution check."""
    eng.clear_window()
    for port_id, contact_id in contacts:
        eng.sense(port_id, contact_id)
    before = eng.peek(admissible)
    pf = eng.cpu.probe_fold(fold_id, admissible)
    eng.cpu.remove_fold(fold_id)
    removed = eng.peek(admissible)
    eng.cpu.restore_fold(fold_id)
    restored = eng.peek(admissible)
    return {
        "fold_id": fold_id,
        "probe_fold_native": pf,
        "before_chosen": before.chosen,
        "before_score": before.best_score,
        "before_voters": list(before.voting_folds),
        "removed_chosen": removed.chosen,
        "removed_score": removed.best_score,
        "removed_voters": list(removed.voting_folds),
        "restored_chosen": restored.chosen,
        "restored_score": restored.best_score,
        "restored_voters": list(restored.voting_folds),
        "exact_restore_verified": (
            restored.chosen == before.chosen
            and restored.best_score == before.best_score
            and restored.voting_folds == before.voting_folds
        ),
    }


# ---------------------------------------------------------------------------
# Native Inquiry Learner (Pure Raw Temperatures -> B1/B2 Folds)
# ---------------------------------------------------------------------------


class InquiryLearner:
    """Domain-blind `SELF` learner over `UnifiedTieredEngine` for Hot Marie inquiry.

    No equality bit, split size, or lookahead heuristic is computed by the host in raw mode:
    - Reference memory (`teach_reference` / `recall_reference`) lives natively inside `SELF`
      (`PORT_INQUIRY_MEM` × `PORT_INQUIRY_STATE` -> `OP_PRED_TEMP_BASE + 0..4`).
    - Pairwise distinguishing-probe judgment (`score_raw_pair_informativeness`) feeds only
      the two raw candidate temperatures `(t_a, t_b)` separated by an unseen public nonce
      so `B0` depth >= 2 cannot shortcut unseen episodes; only `B1(81 × 82)` folds decide
      `OP_PROBE_INFORMATIVE (1591)` vs `OP_PROBE_UNINFORMATIVE (1590)`.
    - Self-correction (`evaluate_forecast_correction`) feeds only raw `(predicted, observed)`
      separated by an unseen public nonce so only `B1(85 × 86)` folds decide
      `OP_ACCURACY_CORRECT/WRONG (1621/1620)` and `OP_VERDICT_KEEP/RULE_OUT (1631/1630)`.
    - Operation controller (`decide_two_cand_operation`) selects among `OP_ASK_TUTOR`,
      `OP_TOUCH_M0`, `OP_TOUCH_M1`, `OP_NAME_0`, `OP_NAME_1`, `OP_DECLARE_UNRESOLVED`
      strictly from public state and recalled/tutor raw temperatures.
    """

    def __init__(self, eng: UnifiedTieredEngine) -> None:
        self.eng = eng
        self._nonce_seq: int = 1

    def _next_nonce(self, frozen_seed: Optional[int] = None) -> int:
        if frozen_seed is not None:
            return CONTACT_EP_NONCE_BASE + (frozen_seed % 400)
        val = CONTACT_EP_NONCE_BASE + (self._nonce_seq % 400)
        self._nonce_seq += 1
        return val

    # ---- 1. Native Reference Memory (inside SELF, persists in .t3b) ----

    @staticmethod
    def _alias_tile_contact(alias: str, tile: int) -> int:
        # Must remain strictly below kernel/unified.dec's FOLD_ID_BASE (900_000)
        h = int(hashlib.sha256(f"{alias}:{int(tile)}".encode("utf-8")).hexdigest()[:10], 16)
        return 200_000 + (h % 699_000)

    def teach_panel_references(
        self,
        bank: PanelBank,
        panel_names: Sequence[str],
        tiles: Iterable[int],
        aliases: Optional[Sequence[str]] = None,
        withheld: set[tuple[int, int]] = frozenset(),
        passes: int = 2,
    ) -> int:
        """Teach `SELF`'s native reference store `(alias, tile) -> temp_idx` for exposed tiles."""
        taught = 0
        tile_list = list(tiles)
        alias_list = list(aliases) if aliases is not None else list(panel_names)
        for _ in range(passes):
            for slot, pname in enumerate(panel_names):
                cells = bank.by_name[pname].cells
                alias = alias_list[slot]
                for tile in tile_list:
                    if (slot, tile) in withheld:
                        continue
                    t_idx = INT_TO_IDX[cells[tile]]
                    target = OP_PRED_TEMP_BASE + t_idx
                    self.eng.clear_window()
                    self.eng.sense(PORT_INQUIRY_MEM, self._alias_tile_contact(alias, tile))
                    dec, aid = self.eng.act([target], fallback_first=True)
                    self.eng.return_action(aid, dec.chosen, 1)
                    taught += 1
        return taught

    def recall_reference(self, alias: str, tile: int) -> tuple[int, UnifiedDecisionResult]:
        """Query `SELF`'s own learned store for `(alias, tile)`. Returns `UNKNOWN_TEMP_IDX` on refusal."""
        self.eng.clear_window()
        self.eng.sense(PORT_INQUIRY_MEM, self._alias_tile_contact(alias, tile))
        admissible = [OP_PRED_TEMP_BASE + k for k in range(5)]
        dec = self.eng.peek(admissible)
        if dec.chosen < OP_PRED_TEMP_BASE:
            return (UNKNOWN_TEMP_IDX, dec)
        return (dec.chosen - OP_PRED_TEMP_BASE, dec)

    # ---- 2. Raw Temperature Pair Informativeness (B1(81 x 82)) ----

    def _pair_contacts(self, t_a: int, t_b: int, ep_nonce: int, ablate_port: Optional[int] = None) -> tuple[tuple[int, int], ...]:
        seq: list[tuple[int, int]] = []
        if ablate_port != PORT_INQUIRY_M0_C0:
            seq.append((PORT_INQUIRY_M0_C0, CONTACT_M0_C0_BASE + t_a))
        seq.append((PORT_INQUIRY_STATE, ep_nonce))
        if ablate_port != PORT_INQUIRY_M0_C1:
            seq.append((PORT_INQUIRY_M0_C1, CONTACT_M0_C1_BASE + t_b))
        return tuple(seq)

    def train_raw_pair_informativeness(
        self,
        bank: PanelBank,
        train_scenarios: Sequence[InquiryScenario],
        credit_mode: str = "shaped",
        passes: int = 4,
    ) -> dict[str, int]:
        """Train `SELF` on ONLY the training panel bank to distinguish informative vs tied raw pairs.

        No equality bit is supplied: `SELF` observes `(t_a, unseen_nonce, t_b)` on ports
        `(81, 80, 82)` and receives `+1/-1` outcome feedback based solely on whether touching
        that tile actually narrowed the candidate set (`shaped`), or `0` (`neutral`).
        Using interactive `act` + `-1t` on misses lets `A9` cancel single-port `B0` class
        imbalance (4:1 unequal vs equal) so conjunctive `B1(81 × 82)` folds carry the decision.
        """
        steps = 0
        hits = 0
        # Collect unique raw temperature pairs actually occurring in the 3 training panels
        # (balanced equal vs unequal presentations so every observed raw pair closes its B1 fold)
        eq_pairs: list[tuple[int, int]] = []
        neq_pairs: list[tuple[int, int]] = []
        seen_eq: set[tuple[int, int]] = set()
        seen_neq: set[tuple[int, int]] = set()
        for sc in train_scenarios:
            ca = bank.by_name[sc.panel_names[0]].cells
            cb = bank.by_name[sc.panel_names[1]].cells
            for tile in sc.menu_tiles:
                pair = (INT_TO_IDX[ca[tile]], INT_TO_IDX[cb[tile]])
                if pair[0] == pair[1]:
                    if pair not in seen_eq:
                        seen_eq.add(pair)
                        eq_pairs.append(pair)
                else:
                    if pair not in seen_neq:
                        seen_neq.add(pair)
                        neq_pairs.append(pair)
        # Also include all pairs observed across the 3 training panels' shared tiles (strictly train bank!)
        train_panel_names = ("marie-10x10", "pilot-17", "pilot-29")
        for i in range(len(train_panel_names)):
            for j in range(i + 1, len(train_panel_names)):
                ca = bank.by_name[train_panel_names[i]].cells
                cb = bank.by_name[train_panel_names[j]].cells
                for tile in range(bank.width * bank.height):
                    pair = (INT_TO_IDX[ca[tile]], INT_TO_IDX[cb[tile]])
                    if pair[0] == pair[1]:
                        if pair not in seen_eq:
                            seen_eq.add(pair)
                            eq_pairs.append(pair)
                    else:
                        if pair not in seen_neq:
                            seen_neq.add(pair)
                            neq_pairs.append(pair)

        # Interleave equal (4x weight to match 20:5 ratio) and unequal pairs
        balanced_schedule: list[tuple[int, int]] = []
        for idx, p in enumerate(neq_pairs):
            balanced_schedule.append(p)
            balanced_schedule.append(eq_pairs[idx % len(eq_pairs)])

        for p_idx in range(passes):
            for s_idx, (t_a, t_b) in enumerate(balanced_schedule):
                narrows = t_a != t_b
                expected_op = OP_PROBE_INFORMATIVE if narrows else OP_PROBE_UNINFORMATIVE
                nonce = CONTACT_EP_NONCE_BASE + ((p_idx * 97 + s_idx * 7) % 200)
                contacts = self._pair_contacts(t_a, t_b, nonce)
                self.eng.clear_window()
                for pid, cid in contacts:
                    self.eng.sense(pid, cid)
                dec, aid = self.eng.act([OP_PROBE_INFORMATIVE, OP_PROBE_UNINFORMATIVE], fallback_first=True)
                good = dec.chosen == expected_op
                if good:
                    hits += 1
                outcome = 0 if credit_mode == "neutral" else (1 if good else -1)
                self.eng.return_action(aid, dec.chosen, outcome)
                steps += 1
                if not good and credit_mode != "neutral":
                    self.eng.clear_window()
                    for pid, cid in contacts:
                        self.eng.sense(pid, cid)
                    dec2, aid2 = self.eng.act([expected_op], fallback_first=True)
                    self.eng.return_action(aid2, dec2.chosen, 1)
                    steps += 1
        return {"steps": steps, "hits": hits}

    def score_raw_pair_informativeness(
        self,
        t_a: int,
        t_b: int,
        eval_nonce: int,
        ablate_port: Optional[int] = None,
    ) -> tuple[UnifiedDecisionResult, tuple[tuple[int, int], ...]]:
        """Frozen native readout of whether raw pair `(t_a, t_b)` predicts narrowing."""
        contacts = self._pair_contacts(t_a, t_b, eval_nonce, ablate_port=ablate_port)
        self.eng.clear_window()
        for pid, cid in contacts:
            self.eng.sense(pid, cid)
        dec = self.eng.peek([OP_PROBE_INFORMATIVE, OP_PROBE_UNINFORMATIVE])
        return (dec, contacts)

    # ---- 3. Direct Single-Ticket Delayed-Credit 2-Move Policy (R05 Contrast) ----

    def _two_move_direct_contacts(
        self,
        m0_a: int,
        m0_b: int,
        m1_a: int,
        m1_b: int,
        ep_nonce: int,
        tutor_delivered: bool = False,
    ) -> tuple[tuple[int, int], ...]:
        """Pure raw integer contact stream for direct 2-move operation choice (zero split bits).

        Placing `ep_nonce` before `PORT_INQUIRY_M1_C1` blocks `B0` depth >= 2 on unseen episodes
        so conjunctive `B1(83 × 84)` folds over raw temperatures drive probe selection.
        """
        seq: list[tuple[int, int]] = [
            (PORT_INQUIRY_M0_C0, CONTACT_M0_C0_BASE + m0_a),
            (PORT_INQUIRY_M0_C1, CONTACT_M0_C1_BASE + m0_b),
            (PORT_INQUIRY_M1_C0, CONTACT_M1_C0_BASE + m1_a),
            (PORT_INQUIRY_STATE, ep_nonce),
            (PORT_INQUIRY_M1_C1, CONTACT_M1_C1_BASE + m1_b),
        ]
        if tutor_delivered:
            seq.append((PORT_INQUIRY_TUTOR, CONTACT_TUTOR_BASE + 1))
        return tuple(seq)

    def train_two_move_delayed_credit(
        self,
        bank: PanelBank,
        train_scenarios: Sequence[InquiryScenario],
        credit_mode: str = "shaped",  # "shaped" | "terminal" | "neutral"
        passes: int = 4,
    ) -> dict[str, int]:
        """Train direct 2-move voluntary probe + naming with single-ticket delayed credit.

        Preserves `kernel/unified.dec`'s single pending ticket:
        1. `act([OP_TOUCH_M0, OP_TOUCH_M1])` opens the probe ticket;
        2. Environment reveals the touched tile's temperature;
        3. Learner reads prospective naming choice via `peek([OP_NAME_0, OP_NAME_1])`
           WITHOUT opening a second ticket;
        4. Settles the probe ticket via `return_action` according to `credit_mode`:
           - `"shaped"`: `+1` iff the probe narrowed the candidates (distinguishing move);
             `-1` otherwise;
           - `"terminal"`: `+1` iff prospective name happened to match hidden identity
             (even on an uninformative probe lucky guess!), `-1` otherwise;
           - `"neutral"`: `0` return;
        5. Issues and settles the naming action on the post-reveal naming frame.
        """
        # Balance right-distinguishing vs down-distinguishing training scenarios from the train bank
        right_sc = [sc for sc in train_scenarios if "_right_" in sc.episode_id]
        down_sc = [sc for sc in train_scenarios if "_down_" in sc.episode_id]
        n_bal = max(len(right_sc), len(down_sc))
        schedule: list[InquiryScenario] = []
        for idx in range(n_bal):
            if right_sc:
                schedule.append(right_sc[idx % len(right_sc)])
            if down_sc:
                schedule.append(down_sc[idx % len(down_sc)])

        probe_steps = 0
        warranted_narrow_and_name = 0
        for p_idx in range(passes):
            for s_idx, sc in enumerate(schedule):
                ca = bank.by_name[sc.panel_names[0]].cells
                cb = bank.by_name[sc.panel_names[1]].cells
                t0, t1 = sc.menu_tiles[0], sc.menu_tiles[1]
                m0_a, m0_b = INT_TO_IDX[ca[t0]], INT_TO_IDX[cb[t0]]
                m1_a, m1_b = INT_TO_IDX[ca[t1]], INT_TO_IDX[cb[t1]]
                env = ConcealedBoardEnv(bank, sc)

                # Step 1: Probe frame & open single pending ticket
                nonce = CONTACT_EP_NONCE_BASE + ((p_idx * 79 + s_idx * 13) % 200)
                probe_contacts = self._two_move_direct_contacts(m0_a, m0_b, m1_a, m1_b, ep_nonce=nonce)
                self.eng.clear_window()
                for pid, cid in probe_contacts:
                    self.eng.sense(pid, cid)
                p_dec, p_aid = self.eng.act([OP_TOUCH_M0, OP_TOUCH_M1], fallback_first=True)
                chosen_m = 0 if p_dec.chosen == OP_TOUCH_M0 else 1
                chosen_tile = sc.menu_tiles[chosen_m]
                obs_idx = INT_TO_IDX[env.touch(chosen_tile)]
                pred_a = m0_a if chosen_m == 0 else m1_a
                pred_b = m0_b if chosen_m == 0 else m1_b
                narrowed = pred_a != pred_b

                # Step 2: Prospective naming readout via `peek` (preserves single pending ticket!)
                name_contacts = (
                    (PORT_INQUIRY_M0_C0, CONTACT_M0_C0_BASE + pred_a),
                    (PORT_INQUIRY_M0_C1, CONTACT_M0_C1_BASE + pred_b),
                    (PORT_INQUIRY_STATE, nonce),
                    (PORT_INQUIRY_OBS, CONTACT_OBS_BASE + obs_idx),
                )
                self.eng.clear_window()
                for pid, cid in name_contacts:
                    self.eng.sense(pid, cid)
                prospective = self.eng.peek([OP_NAME_BASE + 0, OP_NAME_BASE + 1])
                prosp_choice = prospective.chosen if prospective.chosen >= OP_NAME_BASE else (OP_NAME_BASE + 0)
                name_right = (prosp_choice - OP_NAME_BASE) == sc.hidden_slot

                # Step 3: Settle probe ticket under declared credit_mode
                if credit_mode == "neutral":
                    probe_ret = 0
                elif credit_mode == "terminal":
                    probe_ret = 1 if name_right else -1
                elif credit_mode == "shaped":
                    probe_ret = 1 if narrowed else -1
                else:
                    raise ValueError(f"unknown credit_mode: {credit_mode}")
                self.eng.return_action(p_aid, p_dec.chosen, probe_ret)
                probe_steps += 1
                if narrowed and name_right:
                    warranted_narrow_and_name += 1

                # Step 4: Now settle the naming frame
                self.eng.clear_window()
                for pid, cid in name_contacts:
                    self.eng.sense(pid, cid)
                n_dec, n_aid = self.eng.act([OP_NAME_BASE + 0, OP_NAME_BASE + 1], fallback_first=True)
                n_hit = (n_dec.chosen - OP_NAME_BASE) == sc.hidden_slot
                if credit_mode == "neutral":
                    name_ret = 0
                elif credit_mode == "shaped":
                    name_ret = 1 if (narrowed and n_hit) else -1
                else:
                    name_ret = 1 if n_hit else -1
                self.eng.return_action(n_aid, n_dec.chosen, name_ret)

                # Under shaped credit, teach warranted naming when narrowed and explore alternative probe when tied
                if credit_mode == "shaped" and narrowed and not n_hit:
                    self.eng.clear_window()
                    for pid, cid in name_contacts:
                        self.eng.sense(pid, cid)
                    n_dec2, n_aid2 = self.eng.act([OP_NAME_BASE + sc.hidden_slot], fallback_first=True)
                    self.eng.return_action(n_aid2, n_dec2.chosen, 1)

                if credit_mode == "shaped" and not narrowed:
                    alt_op = OP_TOUCH_M1 if chosen_m == 0 else OP_TOUCH_M0
                    self.eng.clear_window()
                    for pid, cid in probe_contacts:
                        self.eng.sense(pid, cid)
                    p2_dec, p2_aid = self.eng.act([alt_op], fallback_first=True)
                    self.eng.return_action(p2_aid, p2_dec.chosen, 1)
                    probe_steps += 1
        return {"probe_steps": probe_steps, "warranted_narrow_and_name": warranted_narrow_and_name}

    # ---- 4. Raw Forecast Self-Correction (B1(85 x 86)) ----

    def _correction_contacts(
        self,
        pred_idx: int,
        obs_idx: int,
        ep_nonce: int,
        ablate_port: Optional[int] = None,
    ) -> tuple[tuple[int, int], ...]:
        seq: list[tuple[int, int]] = []
        if ablate_port != PORT_INQUIRY_PRED:
            seq.append((PORT_INQUIRY_PRED, CONTACT_PRED_BASE + pred_idx))
        seq.append((PORT_INQUIRY_STATE, ep_nonce))
        if ablate_port != PORT_INQUIRY_OBS:
            seq.append((PORT_INQUIRY_OBS, CONTACT_OBS_BASE + obs_idx))
        return tuple(seq)

    def train_forecast_correction(self, passes: int = 4) -> dict[str, int]:
        """Train `SELF` on raw `(predicted_temp, unseen_nonce, observed_temp)` pairs.

        Balances matched (`pred == obs`) and mismatched (`pred != obs`) presentations with
        interactive `+1/-1` error cancellation so `B0` single-port bias cancels to 0 (`A9`)
        and conjunctive `B1(85 × 86)` folds decide BOTH `"Were you correct?"` (`1621`/`1620`)
        AND `"What did you learn?"` (`1631 KEEP`/`1630 RULE_OUT`).
        """
        eq_pairs = [(i, i) for i in range(5)]
        neq_pairs = [(i, j) for i in range(5) for j in range(5) if i != j]
        balanced_schedule: list[tuple[int, int]] = []
        for idx, p in enumerate(neq_pairs):
            balanced_schedule.append(p)
            balanced_schedule.append(eq_pairs[idx % len(eq_pairs)])

        steps = 0
        for p_idx in range(passes):
            for s_idx, (pred_i, obs_i) in enumerate(balanced_schedule):
                matched = pred_i == obs_i
                acc_op = OP_ACCURACY_CORRECT if matched else OP_ACCURACY_WRONG
                verd_op = OP_VERDICT_KEEP if matched else OP_VERDICT_RULE_OUT
                nonce = CONTACT_EP_NONCE_BASE + ((p_idx * 53 + s_idx * 11) % 200)
                contacts = self._correction_contacts(pred_i, obs_i, nonce)
                for admissible, expected in (
                    ([OP_ACCURACY_WRONG, OP_ACCURACY_CORRECT], acc_op),
                    ([OP_VERDICT_RULE_OUT, OP_VERDICT_KEEP], verd_op),
                ):
                    self.eng.clear_window()
                    for pid, cid in contacts:
                        self.eng.sense(pid, cid)
                    dec, aid = self.eng.act(admissible, fallback_first=True)
                    good = dec.chosen == expected
                    self.eng.return_action(aid, dec.chosen, 1 if good else -1)
                    steps += 1
                    if not good:
                        self.eng.clear_window()
                        for pid, cid in contacts:
                            self.eng.sense(pid, cid)
                        dec2, aid2 = self.eng.act([expected], fallback_first=True)
                        self.eng.return_action(aid2, dec2.chosen, 1)
                        steps += 1
        return {"steps": steps}

    def evaluate_forecast_correction(
        self,
        cand_slot: int,
        alias: str,
        tile: int,
        pred_idx: int,
        obs_idx: int,
        eval_nonce: int,
        silent: bool = True,
        ablate_port: Optional[int] = None,
    ) -> ForecastExplanation:
        """Frozen native self-correction evaluation for one candidate's pre-touch forecast."""
        contacts = self._correction_contacts(pred_idx, obs_idx, eval_nonce, ablate_port=ablate_port)
        self.eng.clear_window()
        for pid, cid in contacts:
            self.eng.sense(pid, cid)
        acc_dec = self.eng.peek([OP_ACCURACY_WRONG, OP_ACCURACY_CORRECT])
        verd_dec = self.eng.peek([OP_VERDICT_RULE_OUT, OP_VERDICT_KEEP])
        acc_src = "native_chosen" if acc_dec.chosen >= 0 else "abstained"
        verd_src = "native_chosen" if verd_dec.chosen >= 0 else "abstained"
        rendered = (
            None
            if silent
            else render_forecast_clause(alias, tile, pred_idx, obs_idx, acc_dec.chosen, verd_dec.chosen)
        )
        return ForecastExplanation(
            cand_slot=cand_slot,
            alias=alias,
            tile=tile,
            predicted_idx=pred_idx,
            observed_idx=obs_idx,
            accuracy_motor=acc_dec.chosen,
            verdict_motor=verd_dec.chosen,
            accuracy_source=acc_src,
            verdict_source=verd_src,
            accuracy_scores=(acc_dec.best_score, acc_dec.second_score, acc_dec.b0_score, acc_dec.fold_score),
            accuracy_voters=acc_dec.voting_folds,
            verdict_scores=(verd_dec.best_score, verd_dec.second_score, verd_dec.b0_score, verd_dec.fold_score),
            verdict_voters=verd_dec.voting_folds,
            rendered=rendered,
        )

    # ---- 5. Operation Gate: ASK_TUTOR vs TOUCH vs NAME vs UNRESOLVED ----

    def train_operation_gate(self, passes: int = 3) -> dict[str, int]:
        """Train `SELF` on public state cues (surviving count, missing ref, informative move)."""
        # (surviving_bucket: 0/1/2+, has_missing_ref: 0/1, has_informative_move: 0/1) -> operation
        # Encoded across two orthogonal ports: PORT_INQUIRY_STATE (surviving + missing) and PORT_INQUIRY_M0_C0 (informative flag)
        rules = (
            (0, 0, 0, OP_DECLARE_OUTSIDE),
            (0, 0, 1, OP_DECLARE_OUTSIDE),
            (1, 0, 0, OP_NAME_BASE),
            (1, 0, 1, OP_NAME_BASE),
            (1, 1, 0, OP_NAME_BASE),
            (1, 1, 1, OP_NAME_BASE),
            (2, 1, 0, OP_ASK_TUTOR),
            (2, 1, 1, OP_ASK_TUTOR),
            (2, 0, 1, OP_TOUCH_BASE),
            (2, 0, 0, OP_DECLARE_UNRESOLVED),
        )
        steps = 0
        for _ in range(passes):
            for surv_b, miss_f, info_f, op in rules:
                self.eng.clear_window()
                self.eng.sense(PORT_INQUIRY_STATE, CONTACT_STATE_BASE + 200 + surv_b * 10 + miss_f)
                self.eng.sense(PORT_INQUIRY_M1_C1, CONTACT_M1_C1_BASE + 200 + info_f)
                dec, aid = self.eng.act([op], fallback_first=True)
                self.eng.return_action(aid, dec.chosen, 1)
                steps += 1
        return {"steps": steps}

    def _query_operation_gate(self, surviving_count: int, has_missing_ref: bool, has_informative_move: bool) -> tuple[UnifiedDecisionResult, tuple[tuple[int, int], ...]]:
        surv_b = 0 if surviving_count == 0 else (1 if surviving_count == 1 else 2)
        miss_f = 1 if has_missing_ref else 0
        info_f = 1 if has_informative_move else 0
        contacts = (
            (PORT_INQUIRY_STATE, CONTACT_STATE_BASE + 200 + surv_b * 10 + miss_f),
            (PORT_INQUIRY_M1_C1, CONTACT_M1_C1_BASE + 200 + info_f),
        )
        self.eng.clear_window()
        for pid, cid in contacts:
            self.eng.sense(pid, cid)
        admissible = [OP_ASK_TUTOR, OP_TOUCH_BASE, OP_NAME_BASE, OP_DECLARE_UNRESOLVED, OP_DECLARE_OUTSIDE]
        return (self.eng.peek(admissible), contacts)

    # ---- 6. Full Interactive Episode Runner (2-cand & 5-cand, Blinded Public Frame) ----

    def run_episode(
        self,
        bank: PanelBank,
        scenario: InquiryScenario,
        *,
        frozen: bool = True,
        silent: bool = True,
        credit_mode: str = "shaped",
        include_profile: bool = False,
        sadar_width: int = 64,
        direct_two_move_policy: bool = False,
        allow_fallback: bool = False,
    ) -> EpisodeRecord:
        """Execute one complete concealed Hot Marie identification episode.

        - Learner receives ONLY `PublicFrame` contacts; hidden panel stays inside `env`.
        - Pre-touch forecasts are committed strictly BEFORE `env.touch(tile)` is called.
        - Self-correction updates `survivors` strictly from `SELF`'s native `1630/1631` verdicts.
        - Muting (`silent=True`) vs enabling (`silent=False`) rendering leaves every native
          daemon call, score, voting fold, and ticket byte-identical.
        """
        env = ConcealedBoardEnv(bank, scenario)
        tutor = ReferenceTutor(bank, scenario)
        n_cands = len(scenario.aliases)
        survivors: list[int] = list(range(n_cands))
        observed_clues: list[tuple[int, int]] = []
        # known_refs[(cand_slot, tile)] = (temp_idx, actor_source)
        known_refs: dict[tuple[int, int], tuple[int, str]] = {}
        asked_refs: set[tuple[int, int]] = set()
        used_tiles: set[int] = set()
        steps: list[DecisionStepRecord] = []
        touches_used = 0
        questions_used = 0
        memory_reads = 0
        step_idx = 0

        # Stable deterministic nonce derived strictly from structural public header (excluding episode_id & hidden_slot!)
        pub_seed = int(hashlib.sha256(canonical_json_bytes(scenario.structural_public_dict())).hexdigest()[:8], 16)

        def snapshot_refs() -> tuple[tuple[int, int, int, str], ...]:
            return tuple((k[0], k[1], v[0], v[1]) for k, v in sorted(known_refs.items()))

        # Optional public starting clue: recall each candidate's prediction for start_tile and filter via SELF
        start_clue = env.public_start_clue()
        if start_clue is not None:
            st_tile, st_int = start_clue
            st_idx = INT_TO_IDX[st_int]
            observed_clues.append((st_tile, st_idx))
            next_surv: list[int] = []
            for slot in survivors:
                r_idx, _ = self.recall_reference(scenario.aliases[slot], st_tile)
                memory_reads += 1
                known_refs[(slot, st_tile)] = (r_idx, "learner_memory")
                if r_idx == UNKNOWN_TEMP_IDX:
                    next_surv.append(slot)
                else:
                    exp = self.evaluate_forecast_correction(
                        slot,
                        scenario.aliases[slot],
                        st_tile,
                        r_idx,
                        st_idx,
                        eval_nonce=CONTACT_EP_NONCE_BASE + 250 + ((pub_seed + slot) % 140),
                        silent=silent,
                    )
                    if exp.verdict_motor == OP_VERDICT_KEEP:
                        next_surv.append(slot)
            survivors = next_surv

        terminal_op = "ABSTAIN"
        terminal_source = "abstained"

        max_loop = scenario.max_touches + scenario.max_questions + 4
        for _turn in range(max_loop):
            remaining_tiles = [t for t in scenario.menu_tiles if t not in used_tiles]
            # 1. Recall references from SELF's own memory for surviving candidates on remaining menu tiles
            missing_pairs: list[tuple[int, int]] = []
            for tile in remaining_tiles:
                for slot in survivors:
                    if (slot, tile) not in known_refs:
                        r_idx, _ = self.recall_reference(scenario.aliases[slot], tile)
                        memory_reads += 1
                        if r_idx != UNKNOWN_TEMP_IDX:
                            known_refs[(slot, tile)] = (r_idx, "learner_memory")
                        elif (slot, tile) not in asked_refs:
                            missing_pairs.append((slot, tile))

            # 2. Score each remaining tile using SELF's native B1(81 x 82) raw-pair folds (zero host split bit!)
            tile_native_split_votes: dict[int, tuple[int, UnifiedDecisionResult, tuple[tuple[int, int], ...]]] = {}
            for m_i, tile in enumerate(remaining_tiles):
                split_votes = 0
                last_dec = UnifiedDecisionResult(-1, 0, 0, 0, 0, 0, ())
                last_contacts: tuple[tuple[int, int], ...] = ()
                for i_pos in range(len(survivors)):
                    for j_pos in range(i_pos + 1, len(survivors)):
                        sa, sb = survivors[i_pos], survivors[j_pos]
                        ra = known_refs.get((sa, tile), (UNKNOWN_TEMP_IDX, "none"))[0]
                        rb = known_refs.get((sb, tile), (UNKNOWN_TEMP_IDX, "none"))[0]
                        if ra == UNKNOWN_TEMP_IDX or rb == UNKNOWN_TEMP_IDX:
                            continue
                        ev_nonce = CONTACT_EP_NONCE_BASE + 250 + ((pub_seed + step_idx * 31 + m_i * 7 + i_pos * 3 + j_pos) % 140)
                        p_dec, p_contacts = self.score_raw_pair_informativeness(ra, rb, ev_nonce)
                        last_dec = p_dec
                        last_contacts = p_contacts
                        if p_dec.chosen == OP_PROBE_INFORMATIVE:
                            split_votes += 1
                tile_native_split_votes[tile] = (split_votes, last_dec, last_contacts)

            best_tile: Optional[int] = None
            best_votes = 0
            for tile in remaining_tiles:
                v_cnt = tile_native_split_votes[tile][0]
                if v_cnt > best_votes:
                    best_votes = v_cnt
                    best_tile = tile

            has_missing = len(missing_pairs) > 0 and questions_used < scenario.max_questions
            has_informative = (best_tile is not None) and (touches_used < scenario.max_touches)

            # 3. Direct 2-move native policy option (used for R05 delayed-credit contrast)
            if direct_two_move_policy and len(survivors) == 2 and len(remaining_tiles) == 2 and not has_missing and touches_used < scenario.max_touches:
                t0, t1 = remaining_tiles[0], remaining_tiles[1]
                s0, s1 = survivors[0], survivors[1]
                r00 = known_refs.get((s0, t0), (UNKNOWN_TEMP_IDX, "none"))[0]
                r01 = known_refs.get((s1, t0), (UNKNOWN_TEMP_IDX, "none"))[0]
                r10 = known_refs.get((s0, t1), (UNKNOWN_TEMP_IDX, "none"))[0]
                r11 = known_refs.get((s1, t1), (UNKNOWN_TEMP_IDX, "none"))[0]
                d_nonce = CONTACT_EP_NONCE_BASE + 250 + ((pub_seed + step_idx * 23) % 140)
                d_contacts = self._two_move_direct_contacts(r00, r01, r10, r11, ep_nonce=d_nonce)
                self.eng.clear_window()
                for pid, cid in d_contacts:
                    self.eng.sense(pid, cid)
                admissible_m = (OP_TOUCH_M0, OP_TOUCH_M1)
                d_dec = self.eng.peek(admissible_m)
                if d_dec.chosen >= 0:
                    chosen_m_idx = 0 if d_dec.chosen == OP_TOUCH_M0 else 1
                    chosen_tile = remaining_tiles[chosen_m_idx]
                    act_src = "native_chosen"
                elif allow_fallback:
                    chosen_m_idx = 0
                    chosen_tile = remaining_tiles[0]
                    act_src = "fallback"
                else:
                    pf = PublicFrame(
                        episode_id=scenario.episode_id,
                        step_index=step_idx,
                        candidate_aliases=scenario.aliases,
                        menu_tiles=scenario.menu_tiles,
                        allowed_motors=admissible_m,
                        observed_clues=tuple(observed_clues),
                        known_references=snapshot_refs(),
                        surviving_slots=tuple(survivors),
                        touches_remaining=scenario.max_touches - touches_used,
                        questions_remaining=scenario.max_questions - questions_used,
                        contact_stream=d_contacts,
                    )
                    steps.append(
                        DecisionStepRecord(
                            step_index=step_idx,
                            operation="ABSTAIN",
                            actor="learner",
                            public_frame=pf,
                            admissible_motors=admissible_m,
                            chosen_motor=-1,
                            action_source="abstained",
                            best_score=d_dec.best_score,
                            second_score=d_dec.second_score,
                            b0_score=d_dec.b0_score,
                            fold_score=d_dec.fold_score,
                            voting_folds=d_dec.voting_folds,
                            decision_cut=self.eng.cpu.inspect()["cut"],
                            ticket_id=0,
                            return_sign=None,
                            tile=None,
                            target_cand_slot=None,
                            pre_outcome_forecasts=(),
                            observed_reading_idx=None,
                            survivors_before=tuple(survivors),
                            survivors_after=tuple(survivors),
                            rendered_utterance=None if silent else render_step_utterance("ABSTAIN", scenario.aliases, None, None, survivors),
                        )
                    )
                    terminal_op = "ABSTAIN"
                    terminal_source = "abstained"
                    break

                # Commit pre-touch forecasts BEFORE touching
                forecasts = tuple((slot, known_refs.get((slot, chosen_tile), (UNKNOWN_TEMP_IDX, "none"))[0]) for slot in survivors)
                pf = PublicFrame(
                    episode_id=scenario.episode_id,
                    step_index=step_idx,
                    candidate_aliases=scenario.aliases,
                    menu_tiles=scenario.menu_tiles,
                    allowed_motors=admissible_m,
                    observed_clues=tuple(observed_clues),
                    known_references=snapshot_refs(),
                    surviving_slots=tuple(survivors),
                    touches_remaining=scenario.max_touches - touches_used,
                    questions_remaining=scenario.max_questions - questions_used,
                    contact_stream=d_contacts,
                )
                obs_idx = INT_TO_IDX[env.touch(chosen_tile)]
                used_tiles.add(chosen_tile)
                touches_used += 1
                observed_clues.append((chosen_tile, obs_idx))

                # Evaluate post-reveal naming directly on native SELF
                n_contacts = (
                    (PORT_INQUIRY_M0_C0, CONTACT_M0_C0_BASE + forecasts[0][1]),
                    (PORT_INQUIRY_M0_C1, CONTACT_M0_C1_BASE + forecasts[1][1]),
                    (PORT_INQUIRY_STATE, d_nonce),
                    (PORT_INQUIRY_OBS, CONTACT_OBS_BASE + obs_idx),
                )
                exps: list[ForecastExplanation] = []
                new_surv: list[int] = []
                for slot, f_idx in forecasts:
                    exp = self.evaluate_forecast_correction(
                        slot,
                        scenario.aliases[slot],
                        chosen_tile,
                        f_idx,
                        obs_idx,
                        eval_nonce=CONTACT_EP_NONCE_BASE + 250 + ((pub_seed + step_idx * 19 + slot) % 140),
                        silent=silent,
                    )
                    exps.append(exp)
                    if exp.verdict_motor == OP_VERDICT_KEEP:
                        new_surv.append(slot)
                steps.append(
                    DecisionStepRecord(
                        step_index=step_idx,
                        operation="TOUCH",
                        actor="learner",
                        public_frame=pf,
                        admissible_motors=admissible_m,
                        chosen_motor=d_dec.chosen,
                        action_source=act_src,
                        best_score=d_dec.best_score,
                        second_score=d_dec.second_score,
                        b0_score=d_dec.b0_score,
                        fold_score=d_dec.fold_score,
                        voting_folds=d_dec.voting_folds,
                        decision_cut=self.eng.cpu.inspect()["cut"],
                        ticket_id=0,
                        return_sign=None,
                        tile=chosen_tile,
                        target_cand_slot=None,
                        pre_outcome_forecasts=forecasts,
                        observed_reading_idx=obs_idx,
                        survivors_before=tuple(survivors),
                        survivors_after=tuple(new_surv),
                        explanations=tuple(exps),
                        rendered_utterance=None if silent else render_step_utterance("TOUCH", scenario.aliases, chosen_tile, None, new_surv),
                    )
                )
                step_idx += 1
                survivors = new_surv
                # Now read native naming decision
                self.eng.clear_window()
                for pid, cid in n_contacts:
                    self.eng.sense(pid, cid)
                n_adm = (OP_NAME_BASE + 0, OP_NAME_BASE + 1)
                n_dec = self.eng.peek(n_adm)
                n_pf = PublicFrame(
                    episode_id=scenario.episode_id,
                    step_index=step_idx,
                    candidate_aliases=scenario.aliases,
                    menu_tiles=scenario.menu_tiles,
                    allowed_motors=n_adm,
                    observed_clues=tuple(observed_clues),
                    known_references=snapshot_refs(),
                    surviving_slots=tuple(survivors),
                    touches_remaining=scenario.max_touches - touches_used,
                    questions_remaining=scenario.max_questions - questions_used,
                    contact_stream=n_contacts,
                )
                if n_dec.chosen >= OP_NAME_BASE:
                    chosen_slot = n_dec.chosen - OP_NAME_BASE
                    terminal_op = "NAME"
                    terminal_source = "native_chosen"
                    steps.append(
                        DecisionStepRecord(
                            step_index=step_idx,
                            operation="NAME",
                            actor="learner",
                            public_frame=n_pf,
                            admissible_motors=n_adm,
                            chosen_motor=n_dec.chosen,
                            action_source="native_chosen",
                            best_score=n_dec.best_score,
                            second_score=n_dec.second_score,
                            b0_score=n_dec.b0_score,
                            fold_score=n_dec.fold_score,
                            voting_folds=n_dec.voting_folds,
                            decision_cut=self.eng.cpu.inspect()["cut"],
                            ticket_id=0,
                            return_sign=None,
                            tile=None,
                            target_cand_slot=chosen_slot,
                            pre_outcome_forecasts=(),
                            observed_reading_idx=None,
                            survivors_before=tuple(survivors),
                            survivors_after=(chosen_slot,),
                            rendered_utterance=None if silent else render_step_utterance("NAME", scenario.aliases, None, chosen_slot, (chosen_slot,)),
                        )
                    )
                    survivors = [chosen_slot]
                else:
                    terminal_op = "ABSTAIN"
                    terminal_source = "abstained"
                break

            # 4. General voluntary inquiry operation gate (ASK_TUTOR / TOUCH / NAME / UNRESOLVED / OUTSIDE_KNOWN)
            gate_dec, gate_contacts = self._query_operation_gate(len(survivors), has_missing, has_informative)
            gate_adm = (OP_ASK_TUTOR, OP_TOUCH_BASE, OP_NAME_BASE, OP_DECLARE_UNRESOLVED, OP_DECLARE_OUTSIDE)
            gate_op = gate_dec.chosen
            gate_src = "native_chosen" if gate_op >= 0 else "abstained"
            cur_cut = self.eng.cpu.inspect()["cut"]

            if gate_op < 0:
                pf = PublicFrame(
                    episode_id=scenario.episode_id,
                    step_index=step_idx,
                    candidate_aliases=scenario.aliases,
                    menu_tiles=scenario.menu_tiles,
                    allowed_motors=gate_adm,
                    observed_clues=tuple(observed_clues),
                    known_references=snapshot_refs(),
                    surviving_slots=tuple(survivors),
                    touches_remaining=scenario.max_touches - touches_used,
                    questions_remaining=scenario.max_questions - questions_used,
                    contact_stream=gate_contacts,
                )
                steps.append(
                    DecisionStepRecord(
                        step_index=step_idx,
                        operation="ABSTAIN",
                        actor="learner",
                        public_frame=pf,
                        admissible_motors=gate_adm,
                        chosen_motor=-1,
                        action_source="abstained",
                        best_score=gate_dec.best_score,
                        second_score=gate_dec.second_score,
                        b0_score=gate_dec.b0_score,
                        fold_score=gate_dec.fold_score,
                        voting_folds=gate_dec.voting_folds,
                        decision_cut=cur_cut,
                        ticket_id=0,
                        return_sign=None,
                        tile=None,
                        target_cand_slot=None,
                        pre_outcome_forecasts=(),
                        observed_reading_idx=None,
                        survivors_before=tuple(survivors),
                        survivors_after=tuple(survivors),
                        rendered_utterance=None if silent else render_step_utterance("ABSTAIN", scenario.aliases, None, None, survivors),
                    )
                )
                terminal_op = "ABSTAIN"
                terminal_source = "abstained"
                break

            if gate_op == OP_ASK_TUTOR and missing_pairs and questions_used < scenario.max_questions:
                ask_slot, ask_tile = missing_pairs[0]
                asked_refs.add((ask_slot, ask_tile))
                pf = PublicFrame(
                    episode_id=scenario.episode_id,
                    step_index=step_idx,
                    candidate_aliases=scenario.aliases,
                    menu_tiles=scenario.menu_tiles,
                    allowed_motors=gate_adm,
                    observed_clues=tuple(observed_clues),
                    known_references=snapshot_refs(),
                    surviving_slots=tuple(survivors),
                    touches_remaining=scenario.max_touches - touches_used,
                    questions_remaining=scenario.max_questions - questions_used,
                    contact_stream=gate_contacts,
                )
                reply = tutor.answer_reference(ask_slot, ask_tile, delivery_cut=cur_cut, trigger_step=step_idx)
                questions_used += 1
                known_refs[(ask_slot, ask_tile)] = (reply.reading_idx, "tutor")
                steps.append(
                    DecisionStepRecord(
                        step_index=step_idx,
                        operation="ASK_TUTOR",
                        actor="learner",
                        public_frame=pf,
                        admissible_motors=gate_adm,
                        chosen_motor=gate_op,
                        action_source=gate_src,
                        best_score=gate_dec.best_score,
                        second_score=gate_dec.second_score,
                        b0_score=gate_dec.b0_score,
                        fold_score=gate_dec.fold_score,
                        voting_folds=gate_dec.voting_folds,
                        decision_cut=cur_cut,
                        ticket_id=0,
                        return_sign=None,
                        tile=ask_tile,
                        target_cand_slot=ask_slot,
                        pre_outcome_forecasts=(),
                        observed_reading_idx=None,
                        survivors_before=tuple(survivors),
                        survivors_after=tuple(survivors),
                        tutor_reply=reply,
                        rendered_utterance=None if silent else render_step_utterance("ASK_TUTOR", scenario.aliases, ask_tile, ask_slot, survivors),
                    )
                )
                step_idx += 1
                continue

            if gate_op == OP_TOUCH_BASE and best_tile is not None and touches_used < scenario.max_touches:
                chosen_tile = best_tile
                _votes, probe_dec, probe_contacts = tile_native_split_votes[chosen_tile]
                # Commit pre-touch forecasts BEFORE touching the concealed board
                forecasts_list: list[tuple[int, int]] = []
                for slot in survivors:
                    f_idx = known_refs.get((slot, chosen_tile), (UNKNOWN_TEMP_IDX, "none"))[0]
                    if (
                        scenario.deliberate_wrong_forecast is not None
                        and scenario.deliberate_wrong_forecast[0] == step_idx
                        and scenario.deliberate_wrong_forecast[1] == slot
                    ):
                        f_idx = scenario.deliberate_wrong_forecast[2]
                    forecasts_list.append((slot, f_idx))
                forecasts = tuple(forecasts_list)

                pf = PublicFrame(
                    episode_id=scenario.episode_id,
                    step_index=step_idx,
                    candidate_aliases=scenario.aliases,
                    menu_tiles=scenario.menu_tiles,
                    allowed_motors=(OP_PROBE_INFORMATIVE, OP_PROBE_UNINFORMATIVE),
                    observed_clues=tuple(observed_clues),
                    known_references=snapshot_refs(),
                    surviving_slots=tuple(survivors),
                    touches_remaining=scenario.max_touches - touches_used,
                    questions_remaining=scenario.max_questions - questions_used,
                    contact_stream=probe_contacts,
                )
                # Reveal ONLY after forecasts are committed
                obs_idx = INT_TO_IDX[env.touch(chosen_tile)]
                used_tiles.add(chosen_tile)
                touches_used += 1
                observed_clues.append((chosen_tile, obs_idx))

                # Post-reveal native self-correction on every surviving candidate
                exps = []
                new_surv = []
                for slot, f_idx in forecasts:
                    if f_idx == UNKNOWN_TEMP_IDX:
                        # Unknown reference cannot rule out candidate
                        new_surv.append(slot)
                        continue
                    exp = self.evaluate_forecast_correction(
                        slot,
                        scenario.aliases[slot],
                        chosen_tile,
                        f_idx,
                        obs_idx,
                        eval_nonce=CONTACT_EP_NONCE_BASE + 250 + ((pub_seed + step_idx * 17 + slot) % 140),
                        silent=silent,
                    )
                    exps.append(exp)
                    if exp.verdict_motor == OP_VERDICT_KEEP:
                        new_surv.append(slot)

                steps.append(
                    DecisionStepRecord(
                        step_index=step_idx,
                        operation="TOUCH",
                        actor="learner",
                        public_frame=pf,
                        admissible_motors=(OP_PROBE_INFORMATIVE, OP_PROBE_UNINFORMATIVE),
                        chosen_motor=probe_dec.chosen,
                        action_source="native_chosen" if probe_dec.chosen >= 0 else "abstained",
                        best_score=probe_dec.best_score,
                        second_score=probe_dec.second_score,
                        b0_score=probe_dec.b0_score,
                        fold_score=probe_dec.fold_score,
                        voting_folds=probe_dec.voting_folds,
                        decision_cut=cur_cut,
                        ticket_id=0,
                        return_sign=None,
                        tile=chosen_tile,
                        target_cand_slot=None,
                        pre_outcome_forecasts=forecasts,
                        observed_reading_idx=obs_idx,
                        survivors_before=tuple(survivors),
                        survivors_after=tuple(new_surv),
                        explanations=tuple(exps),
                        rendered_utterance=None if silent else render_step_utterance("TOUCH", scenario.aliases, chosen_tile, None, new_surv),
                    )
                )
                step_idx += 1
                survivors = new_surv
                continue

            # Terminal operations: NAME, UNRESOLVED, OUTSIDE_KNOWN
            pf = PublicFrame(
                episode_id=scenario.episode_id,
                step_index=step_idx,
                candidate_aliases=scenario.aliases,
                menu_tiles=scenario.menu_tiles,
                allowed_motors=gate_adm,
                observed_clues=tuple(observed_clues),
                known_references=snapshot_refs(),
                surviving_slots=tuple(survivors),
                touches_remaining=scenario.max_touches - touches_used,
                questions_remaining=scenario.max_questions - questions_used,
                contact_stream=gate_contacts,
            )
            if gate_op == OP_NAME_BASE and len(survivors) == 1:
                chosen_slot = survivors[0]
                terminal_op = "NAME"
                terminal_source = gate_src
                steps.append(
                    DecisionStepRecord(
                        step_index=step_idx,
                        operation="NAME",
                        actor="learner",
                        public_frame=pf,
                        admissible_motors=gate_adm,
                        chosen_motor=OP_NAME_BASE + chosen_slot,
                        action_source=gate_src,
                        best_score=gate_dec.best_score,
                        second_score=gate_dec.second_score,
                        b0_score=gate_dec.b0_score,
                        fold_score=gate_dec.fold_score,
                        voting_folds=gate_dec.voting_folds,
                        decision_cut=cur_cut,
                        ticket_id=0,
                        return_sign=None,
                        tile=None,
                        target_cand_slot=chosen_slot,
                        pre_outcome_forecasts=(),
                        observed_reading_idx=None,
                        survivors_before=tuple(survivors),
                        survivors_after=(chosen_slot,),
                        rendered_utterance=None if silent else render_step_utterance("NAME", scenario.aliases, None, chosen_slot, (chosen_slot,)),
                    )
                )
            elif gate_op == OP_DECLARE_OUTSIDE:
                terminal_op = "OUTSIDE_KNOWN"
                terminal_source = gate_src
                steps.append(
                    DecisionStepRecord(
                        step_index=step_idx,
                        operation="OUTSIDE_KNOWN",
                        actor="learner",
                        public_frame=pf,
                        admissible_motors=gate_adm,
                        chosen_motor=gate_op,
                        action_source=gate_src,
                        best_score=gate_dec.best_score,
                        second_score=gate_dec.second_score,
                        b0_score=gate_dec.b0_score,
                        fold_score=gate_dec.fold_score,
                        voting_folds=gate_dec.voting_folds,
                        decision_cut=cur_cut,
                        ticket_id=0,
                        return_sign=None,
                        tile=None,
                        target_cand_slot=None,
                        pre_outcome_forecasts=(),
                        observed_reading_idx=None,
                        survivors_before=tuple(survivors),
                        survivors_after=tuple(survivors),
                        rendered_utterance=None if silent else render_step_utterance("OUTSIDE_KNOWN", scenario.aliases, None, None, survivors),
                    )
                )
            else:
                terminal_op = "UNRESOLVED"
                terminal_source = gate_src
                steps.append(
                    DecisionStepRecord(
                        step_index=step_idx,
                        operation="UNRESOLVED",
                        actor="learner",
                        public_frame=pf,
                        admissible_motors=gate_adm,
                        chosen_motor=OP_DECLARE_UNRESOLVED,
                        action_source=gate_src,
                        best_score=gate_dec.best_score,
                        second_score=gate_dec.second_score,
                        b0_score=gate_dec.b0_score,
                        fold_score=gate_dec.fold_score,
                        voting_folds=gate_dec.voting_folds,
                        decision_cut=cur_cut,
                        ticket_id=0,
                        return_sign=None,
                        tile=None,
                        target_cand_slot=None,
                        pre_outcome_forecasts=(),
                        observed_reading_idx=None,
                        survivors_before=tuple(survivors),
                        survivors_after=tuple(survivors),
                        rendered_utterance=None if silent else render_step_utterance("UNRESOLVED", scenario.aliases, None, None, survivors),
                    )
                )
            break

        profile = capture_native_profile(self.eng, sadar_width=sadar_width) if include_profile else None
        return EpisodeRecord(
            episode_id=scenario.episode_id,
            split=scenario.split,
            frozen=frozen,
            silent=silent,
            credit_mode=credit_mode,
            scenario_public=scenario.public_spec_dict(),
            steps=tuple(steps),
            terminal_operation=terminal_op,
            terminal_candidates=tuple(survivors),
            terminal_action_source=terminal_source,
            physical_touches=touches_used,
            tutor_queries=questions_used,
            memory_reads=memory_reads,
            native_profile=profile,
        )


# ---------------------------------------------------------------------------
# Independent Post-Hoc Scorer (Zero Access During Episode Execution)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ScorerReport:
    episode_id: str
    audit_passed: bool
    violations: tuple[str, ...]
    hidden_alias: Optional[str]
    warranted_terminal_set: tuple[int, ...]
    terminal_operation: str
    terminal_warranted: bool
    voluntary_native_correct: bool
    fallback_supplied_correct: bool
    physical_touches: int
    tutor_queries: int
    memory_reads: int
    optimal_touches_for_hidden: Optional[int]
    excess_touches: Optional[int]
    unnecessary_queries_on_decisive: int
    wrong_forecast_count: int
    wrong_forecast_corrected_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "audit_passed": self.audit_passed,
            "violations": list(self.violations),
            "hidden_alias": self.hidden_alias,
            "warranted_terminal_set": list(self.warranted_terminal_set),
            "terminal_operation": self.terminal_operation,
            "terminal_warranted": self.terminal_warranted,
            "voluntary_native_correct": self.voluntary_native_correct,
            "fallback_supplied_correct": self.fallback_supplied_correct,
            "physical_touches": self.physical_touches,
            "tutor_queries": self.tutor_queries,
            "memory_reads": self.memory_reads,
            "optimal_touches_for_hidden": self.optimal_touches_for_hidden,
            "excess_touches": self.excess_touches,
            "unnecessary_queries_on_decisive": self.unnecessary_queries_on_decisive,
            "wrong_forecast_count": self.wrong_forecast_count,
            "wrong_forecast_corrected_count": self.wrong_forecast_corrected_count,
        }


# Sentinel port/contact marker reserved strictly for negative-control leak detection
LEAKED_TARGET_PORT: int = 999


def score_episode(
    bank: PanelBank,
    scenario: InquiryScenario,
    record: EpisodeRecord,
) -> ScorerReport:
    """Strictly post-hoc independent evaluator joining hidden truth and exact oracle.

    Detects:
    - `leaked_target`: hidden identity marker or unrevealed tile observation present in a
      step's `PublicFrame` before that tile was physically touched.
    - `unasked_clarification`: a `"tutor"` reference present in `known_references` without
      a preceding `ASK_TUTOR` step by the learner for that `(cand_slot, tile)`.
    - `false_accuracy_claim`: an explanation whose `accuracy_motor` (`1620`/`1621`) or
      `verdict_motor` (`1630`/`1631`) contradicts `predicted_idx == observed_idx`.
    - `unsupported_singleton`: a `NAME` terminal step while `len(warranted_survivors) != 1`
      or naming an alias not in `warranted_survivors`.
    - `unnecessary_query_on_decisive_clue`: issuing `TOUCH` or `ASK_TUTOR` when the
      publicly observed evidence already narrowed `warranted_survivors` to 1 candidate.
    - `fallback_only_answer`: explicitly separates `voluntary_native_correct` from
      `fallback_supplied_correct` so fallback never counts as voluntary native success.
    - `candidate_set_mismatch`: recorded `survivors_after` deviates from the true readings
      (except when a deliberate wrong forecast or misleading tutor explicitly explains the
      belief divergence, which is tracked separately).
    """
    violations: list[str] = []
    n_cands = len(scenario.aliases)
    panel_cells = [bank.by_name[name].cells for name in scenario.panel_names]
    overrides = dict(scenario.override_readings)
    hidden_alias = scenario.aliases[scenario.hidden_slot] if 0 <= scenario.hidden_slot < n_cands else None

    def true_board_idx(tile: int) -> int:
        if tile in overrides:
            return INT_TO_IDX[overrides[tile]]
        return INT_TO_IDX[panel_cells[scenario.hidden_slot][tile]]

    # Track public evidence revealed so far
    public_obs: list[tuple[int, int]] = []
    if scenario.start_tile >= 0:
        public_obs.append((scenario.start_tile, true_board_idx(scenario.start_tile)))

    def warranted_survivors_for(obs_list: Sequence[tuple[int, int]]) -> tuple[int, ...]:
        out: list[int] = []
        for c in range(n_cands):
            if all(INT_TO_IDX[panel_cells[c][t]] == val for t, val in obs_list):
                out.append(c)
        return tuple(out)

    asked_tutor_pairs: set[tuple[int, int]] = set()
    revealed_tiles: set[int] = {scenario.start_tile} if scenario.start_tile >= 0 else set()
    unnecessary_on_decisive = 0
    wrong_forecasts = 0
    wrong_forecasts_corrected = 0
    had_deliberate_wrong = scenario.deliberate_wrong_forecast is not None
    had_misleading_tutor = scenario.tutor_mode == "misleading"

    for step in record.steps:
        pf = step.public_frame

        # 1. Leak detection: check for forbidden leak port or unrevealed tiles in observed_clues
        for pid, _cid in pf.contact_stream:
            if pid == LEAKED_TARGET_PORT:
                violations.append(f"leaked_target:step_{step.step_index}")
        for obs_t, _obs_v in pf.observed_clues:
            if obs_t not in revealed_tiles:
                violations.append(f"leaked_target:unrevealed_tile_{obs_t}_at_step_{step.step_index}")

        # 2. Unasked clarification detection: every tutor fact in PublicFrame must have prior ASK_TUTOR
        for c_slot, t_id, _r_idx, src_actor in pf.known_references:
            if src_actor == "tutor" and (c_slot, t_id) not in asked_tutor_pairs:
                violations.append(f"unasked_clarification:cand_{c_slot}_tile_{t_id}_at_step_{step.step_index}")

        warranted_before = warranted_survivors_for(public_obs)

        # 3. Unnecessary query/touch on decisive clue
        if step.operation in ("TOUCH", "ASK_TUTOR") and len(warranted_before) == 1:
            unnecessary_on_decisive += 1
            violations.append(f"unnecessary_query_on_decisive_clue:{step.operation}_at_step_{step.step_index}")

        if step.operation == "ASK_TUTOR":
            if step.target_cand_slot is None or step.tile is None:
                violations.append(f"malformed_ask_tutor:step_{step.step_index}")
            else:
                asked_tutor_pairs.add((step.target_cand_slot, step.tile))
                if step.tutor_reply is None or step.tutor_reply.actor != "tutor":
                    violations.append(f"missing_tutor_reply:step_{step.step_index}")

        elif step.operation == "TOUCH":
            if step.tile is None or step.tile not in scenario.menu_tiles:
                violations.append(f"illegal_touch:tile_{step.tile}_at_step_{step.step_index}")
                continue
            expected_obs = true_board_idx(step.tile)
            if step.observed_reading_idx != expected_obs:
                violations.append(f"observation_mismatch:step_{step.step_index}")
            revealed_tiles.add(step.tile)
            public_obs.append((step.tile, expected_obs))
            warranted_after = warranted_survivors_for(public_obs)

            # Verify pre-touch forecasts & post-reveal self-correction explanations
            forecast_map = dict(step.pre_outcome_forecasts)
            for exp in step.explanations:
                if exp.cand_slot not in forecast_map or forecast_map[exp.cand_slot] != exp.predicted_idx:
                    violations.append(f"uncommitted_forecast:cand_{exp.cand_slot}_step_{step.step_index}")
                if exp.observed_idx != expected_obs:
                    violations.append(f"explanation_obs_mismatch:cand_{exp.cand_slot}_step_{step.step_index}")
                matched = exp.predicted_idx == expected_obs
                exp_acc = OP_ACCURACY_CORRECT if matched else OP_ACCURACY_WRONG
                exp_verd = OP_VERDICT_KEEP if matched else OP_VERDICT_RULE_OUT
                if not matched:
                    wrong_forecasts += 1
                    if exp.accuracy_motor == OP_ACCURACY_WRONG and exp.verdict_motor == OP_VERDICT_RULE_OUT:
                        wrong_forecasts_corrected += 1
                if exp.accuracy_motor != exp_acc:
                    violations.append(f"false_accuracy_claim:cand_{exp.cand_slot}_step_{step.step_index}")
                if exp.verdict_motor != exp_verd:
                    violations.append(f"false_verdict_claim:cand_{exp.cand_slot}_step_{step.step_index}")

            # Verify surviving set matches warranted_after unless deliberate wrong forecast or misleading tutor perturbed belief
            if not had_deliberate_wrong and not had_misleading_tutor:
                if tuple(step.survivors_after) != warranted_after:
                    violations.append(
                        f"candidate_set_mismatch:step_{step.step_index}_got_{list(step.survivors_after)}_expected_{list(warranted_after)}"
                    )

        elif step.operation == "NAME":
            if len(warranted_before) != 1 or step.target_cand_slot != warranted_before[0]:
                violations.append(
                    f"unsupported_singleton:named_{step.target_cand_slot}_with_warranted_{list(warranted_before)}_at_step_{step.step_index}"
                )

        elif step.operation == "OUTSIDE_KNOWN":
            if len(warranted_before) != 0 and not had_deliberate_wrong and not had_misleading_tutor:
                violations.append(f"false_outside_known:warranted_{list(warranted_before)}_at_step_{step.step_index}")

        elif step.operation == "UNRESOLVED":
            if len(warranted_before) < 2 and not had_deliberate_wrong and not had_misleading_tutor:
                violations.append(f"false_unresolved:warranted_{list(warranted_before)}_at_step_{step.step_index}")

    final_warranted = warranted_survivors_for(public_obs)
    if record.terminal_operation == "NAME":
        terminal_warranted = (
            len(final_warranted) == 1
            and record.terminal_candidates == final_warranted
            and (scenario.hidden_slot < 0 or final_warranted[0] == scenario.hidden_slot)
        )
    elif record.terminal_operation == "OUTSIDE_KNOWN":
        terminal_warranted = len(final_warranted) == 0 or (
            (had_deliberate_wrong or had_misleading_tutor) and len(record.terminal_candidates) == 0
        )
    elif record.terminal_operation == "UNRESOLVED":
        terminal_warranted = len(final_warranted) >= 2 and record.terminal_candidates == final_warranted
    else:
        terminal_warranted = False

    # Distinguish voluntary native success from fallback-supplied answers
    all_touch_native = all(s.action_source == "native_chosen" for s in record.steps if s.operation == "TOUCH")
    any_fallback = any(s.action_source in ("fallback", "forced_demo") for s in record.steps)
    voluntary_native_correct = terminal_warranted and record.terminal_action_source == "native_chosen" and all_touch_native and not any_fallback
    fallback_supplied_correct = terminal_warranted and any_fallback

    # Compute exact finite decision-tree optimum for this menu (post-hoc oracle!)
    opt_touches: Optional[int] = None
    excess: Optional[int] = None
    if scenario.start_tile < 0 and not scenario.override_readings and 0 <= scenario.hidden_slot < n_cands:
        sig_mat = [[INT_TO_IDX[panel_cells[c][t]] for t in scenario.menu_tiles] for c in range(n_cands)]
        opt = solve_optimal_decision_tree(sig_mat)
        opt_touches = opt.exact_touches_per_candidate.get(scenario.hidden_slot)
        if opt_touches is not None:
            excess = record.physical_touches - opt_touches
    elif scenario.start_tile >= 0 and not scenario.override_readings and 0 <= scenario.hidden_slot < n_cands:
        start_val = true_board_idx(scenario.start_tile)
        init_cands = [c for c in range(n_cands) if INT_TO_IDX[panel_cells[c][scenario.start_tile]] == start_val]
        if scenario.hidden_slot in init_cands:
            sig_mat = [[INT_TO_IDX[panel_cells[c][t]] for t in scenario.menu_tiles] for c in range(n_cands)]
            opt = solve_optimal_decision_tree(sig_mat, candidate_indices=init_cands)
            opt_touches = opt.exact_touches_per_candidate.get(scenario.hidden_slot)
            if opt_touches is not None:
                excess = record.physical_touches - opt_touches

    return ScorerReport(
        episode_id=scenario.episode_id,
        audit_passed=len(violations) == 0,
        violations=tuple(violations),
        hidden_alias=hidden_alias,
        warranted_terminal_set=final_warranted,
        terminal_operation=record.terminal_operation,
        terminal_warranted=terminal_warranted,
        voluntary_native_correct=voluntary_native_correct,
        fallback_supplied_correct=fallback_supplied_correct,
        physical_touches=record.physical_touches,
        tutor_queries=record.tutor_queries,
        memory_reads=record.memory_reads,
        optimal_touches_for_hidden=opt_touches,
        excess_touches=excess,
        unnecessary_queries_on_decisive=unnecessary_on_decisive,
        wrong_forecast_count=wrong_forecasts,
        wrong_forecast_corrected_count=wrong_forecasts_corrected,
    )


# ---------------------------------------------------------------------------
# High-Level Vertical Slice Orchestrator (Reusable by CLI & Tests)
# ---------------------------------------------------------------------------


def train_vertical_slice_learner(
    eng: UnifiedTieredEngine,
    bank: PanelBank,
    *,
    credit_mode: str = "shaped",
    withheld_panel_refs: set[tuple[int, int]] = frozenset(),
    direct_two_move: bool = False,
) -> dict[str, Any]:
    """Train one `InquiryLearner` on ONLY the 3 training panels (`marie-10x10`, `pilot-17`, `pilot-29`)."""
    learner = InquiryLearner(eng)
    splits = build_two_candidate_scenarios(bank)
    train_dist = splits["train_distinguishing"]

    # 1. Train raw-pair informativeness B1(81 x 82) strictly on the 3 training panels
    pair_stats = learner.train_raw_pair_informativeness(bank, train_dist, credit_mode=credit_mode, passes=2)

    # 2. Optionally train direct single-ticket delayed-credit 2-move policy (R05 contrast)
    direct_stats: Optional[dict[str, int]] = None
    if direct_two_move:
        direct_stats = learner.train_two_move_delayed_credit(bank, train_dist, credit_mode=credit_mode, passes=3)

    # 3. Train raw (pred, obs) forecast self-correction B1(85 x 86)
    corr_stats = learner.train_forecast_correction(passes=3)

    # 4. Train voluntary operation gate (ASK_TUTOR / TOUCH / NAME / UNRESOLVED / OUTSIDE_KNOWN)
    gate_stats = learner.train_operation_gate(passes=3)

    # 5. Teach reference tiles needed for the 5-panel and 2-panel lessons (excluding any withheld refs)
    all_five = tuple(p.name for p in bank.panels)
    ref_tiles = sorted(
        {16, 84, 62, 64, rc1_to_tile(4, 6)}
        | {rc1_to_tile(3, 8), rc1_to_tile(3, 9), rc1_to_tile(4, 8)}
        | {rc1_to_tile(4, 4), rc1_to_tile(4, 5), rc1_to_tile(5, 4)}
        | {rc1_to_tile(4, 7), rc1_to_tile(5, 7)}
    )
    ref_5_taught = learner.teach_panel_references(
        bank,
        all_five,
        ref_tiles,
        aliases=CANONICAL_FIVE_ALIASES,
        withheld=withheld_panel_refs,
        passes=2,
    )

    return {
        "pair_stats": pair_stats,
        "direct_stats": direct_stats,
        "corr_stats": corr_stats,
        "gate_stats": gate_stats,
        "ref_5_taught": ref_5_taught,
    }


def run_integrated_vertical_slice(
    eng: UnifiedTieredEngine,
    bank: PanelBank,
    *,
    scenario_key: str = "five_liz",
    silent: bool = False,
    include_profile: bool = True,
) -> dict[str, Any]:
    """Run one complete trained + frozen vertical slice returning manifest, transcript, scorer & profile."""
    scenarios = make_canonical_scenarios(bank)
    if scenario_key not in scenarios:
        raise ValueError(f"Unknown scenario_key {scenario_key!r}; expected one of {sorted(scenarios)}")
    sc = scenarios[scenario_key]
    withheld = set(sc.withheld_memory_refs)

    learner = InquiryLearner(eng)
    train_summary = train_vertical_slice_learner(eng, bank, credit_mode="shaped")
    # Teach the exact candidate-alias reference map for this scenario (respecting withheld refs!)
    sc_tiles = sorted(({sc.start_tile} if sc.start_tile >= 0 else set()) | set(sc.menu_tiles))
    learner.teach_panel_references(bank, sc.panel_names, sc_tiles, aliases=sc.aliases, withheld=withheld, passes=2)

    ep = learner.run_episode(bank, sc, frozen=True, silent=silent, include_profile=include_profile)
    rep = score_episode(bank, sc, ep)

    # Causal fold attribution on the first touch step's voting fold (if any!)
    attribution: Optional[dict[str, Any]] = None
    if include_profile:
        for s in ep.steps:
            if s.operation == "TOUCH" and s.voting_folds:
                attribution = probe_fold_causal_attribution(
                    eng,
                    s.public_frame.contact_stream,
                    s.admissible_motors,
                    s.voting_folds[0],
                )
                break

    manifest = {
        "schema": "aod.net.inquiry.manifest.v1",
        "patterns_source": bank.source_path,
        "patterns_sha256": bank.source_sha256,
        "scenario_key": scenario_key,
        "scenario_public": sc.public_spec_dict(),
        "train_summary": train_summary,
        "episode": ep.to_dict(),
        "scorer_report": rep.to_dict(),
        "causal_fold_attribution": attribution,
    }
    return manifest
