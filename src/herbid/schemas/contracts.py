"""Core data contracts, VLM output validator, and concurrency conditional-write guard."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence

from herbid.config import load_traits_vocab


class DecisionState(str, Enum):
    AUTO_SUGGEST = "AUTO_SUGGEST"
    REJECT_TO_PHARMACIST = "REJECT_TO_PHARMACIST"


@dataclass(frozen=True)
class ConcurrencyToken:
    """Hospital workstation conditional-write guard (event_id + view_version + deadline_ms)."""

    event_id: str
    view_version: int
    deadline_ms: int

    def can_commit(self, current_event_id: str, current_view_version: int, now_ms: int) -> bool:
        return (
            self.event_id == current_event_id
            and self.view_version == current_view_version
            and now_ms <= self.deadline_ms
        )


@dataclass
class ContractValidationResult:
    valid: bool
    errors: List[str] = field(default_factory=list)
    non_visual_violation: bool = False


def validate_vlm_output(
    payload: Dict[str, Any],
    allowed_candidate_ids: Sequence[str] = (),
    vocab: Optional[Dict[str, Any]] = None,
    require_selected_herb: bool = True,
) -> ContractValidationResult:
    """Validate L2/V short-output JSON against docs/03 contracts.

    Supports both:
      - Pure visual observer mode (`require_selected_herb=False`): VLM ONLY extracts visible traits.
      - Legacy candidate-rerank mode (`require_selected_herb=True`): also validates `selected_herb_id`.
    """
    vocab = vocab or load_traits_vocab()
    errors: List[str] = []
    non_visual_violation = False

    if require_selected_herb:
        selected = payload.get("selected_herb_id")
        allowed = set(allowed_candidate_ids) | {"NONE"}
        if selected not in allowed:
            errors.append(f"selected_herb_id={selected!r} not in allowed candidates or 'NONE'")

    for forbidden_conf in ("confidence", "vlm_confidence", "score", "probability"):
        if forbidden_conf in payload and payload[forbidden_conf] is not None:
            errors.append(f"Verbal confidence field {forbidden_conf!r} is forbidden in VLM output")

    # Enforce zero non-visual guessing (HerbID-STD-04)
    forbidden_nv = vocab.get("forbidden_non_visual_fields") or list((vocab.get("non_visual_traits") or {}).keys()) or [
        "odor",
        "taste",
        "texture_feel",
    ]
    non_visual = payload.get("non_visual_traits") or {}
    if isinstance(non_visual, dict):
        for k in forbidden_nv:
            val = non_visual.get(k)
            if val is not None:
                non_visual_violation = True
                errors.append(f"VLM illegally guessed non-visual trait {k!r}={val!r}")
    for k in forbidden_nv:
        if k in payload and payload[k] is not None:
            non_visual_violation = True
            errors.append(f"VLM illegally guessed non-visual trait {k!r}={payload[k]!r}")

    # Validate visual traits
    visual = payload.get("visual_traits")
    if not isinstance(visual, dict):
        errors.append("visual_traits must be a dict")
    else:
        for field_name, spec in vocab["visual_traits"].items():
            if field_name not in visual or visual[field_name] is None:
                continue
            val = visual[field_name]
            allowed_vals = set(spec["values"])
            if spec.get("multi_select"):
                if not isinstance(val, list):
                    errors.append(f"visual_traits.{field_name} must be a list")
                else:
                    max_items = spec.get("max_items")
                    if max_items and len(val) > max_items:
                        errors.append(f"visual_traits.{field_name} exceeds max_items={max_items}")
                    bad = [x for x in val if x not in allowed_vals]
                    if bad:
                        errors.append(f"visual_traits.{field_name} has invalid enums: {bad}")
            else:
                if val not in allowed_vals:
                    errors.append(f"visual_traits.{field_name}={val!r} not in controlled vocab")

        extra_tags = visual.get("extra_tags")
        if extra_tags is not None:
            max_extra = vocab["visual_traits"]["special_structures"].get("max_extra_tags", 3)
            if not isinstance(extra_tags, list) or len(extra_tags) > max_extra:
                errors.append(f"visual_traits.extra_tags must be a list of <= {max_extra} items")

    # Validate conditional traits
    cond = payload.get("conditional_traits") or {}
    if isinstance(cond, dict):
        scale_ok = bool(cond.get("scale_calibrated", False))
        if not scale_ok:
            for dim in ("diameter_mm", "length_mm"):
                if cond.get(dim) is not None:
                    non_visual_violation = True
                    errors.append(f"conditional_traits.{dim} set without scale_calibrated=True")
        section_ok = bool(cond.get("cross_section_visible", False))
        if not section_ok:
            for sec in ("cross_section_color", "cross_section_pattern"):
                if cond.get(sec) not in (None, "unknown"):
                    errors.append(f"conditional_traits.{sec} set when cross_section_visible=False")

    # Validate optional Top-2 differential visual comparison block
    diff_cmp = payload.get("differential_comparison")
    if diff_cmp is not None:
        if not isinstance(diff_cmp, dict):
            errors.append("differential_comparison must be a dict")
        else:
            closer = diff_cmp.get("closer_reference")
            if closer not in {"A", "B", "UNCERTAIN"}:
                errors.append(f"differential_comparison.closer_reference={closer!r} must be 'A', 'B', or 'UNCERTAIN'")
            rationale = diff_cmp.get("visual_rationale")
            if rationale is not None:
                if not isinstance(rationale, str):
                    errors.append("differential_comparison.visual_rationale must be a string")
                else:
                    forbidden_phrases = ("气味", "气香", "气微", "味苦", "味甘", "味辛", "味酸", "味咸", "嚼之", "手感", "摸起来")
                    for ph in forbidden_phrases:
                        if ph in rationale:
                            non_visual_violation = True
                            errors.append(f"differential_comparison.visual_rationale mentions non-visual cue {ph!r}")

    return ContractValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        non_visual_violation=non_visual_violation,
    )
