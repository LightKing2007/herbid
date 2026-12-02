"""Active identification selector: cost-weighted Information Gain over ambiguous candidates (ADR-05)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set

from herbid.knowledge.kb import PharmacopoeiaKB


@dataclass(frozen=True)
class SupplementAction:
    action_id: str
    trait_key: str
    action_type: str  # "IMAGE_CAPTURE" or "TRAIT_QUESTION"
    title: str
    reason: str
    options: List[str]
    expected_info_gain: float
    acquisition_cost: float
    utility_score: float


ACTION_CATALOG: Dict[str, Dict[str, object]] = {
    "rhizome_structure": {
        "action_id": "ACT_RHIZOME_CLOSEUP",
        "type": "IMAGE_CAPTURE",
        "title": "补拍根茎连接处特写",
        "reason": "观察根茎节间形态与根须着生方式",
        "cost": 1.2,
    },
    "cross_section_pattern": {
        "action_id": "ACT_SECTION_CLOSEUP",
        "type": "IMAGE_CAPTURE",
        "title": "补拍饮片断面特写",
        "reason": "观察断面纹理（如菊花心、朱砂点、角质或粉性）",
        "cost": 1.2,
    },
    "special_structures": {
        "action_id": "ACT_STRUCTURE_CLOSEUP",
        "type": "IMAGE_CAPTURE",
        "title": "补拍局部特殊结构特写",
        "reason": "确认芦头、根须、油点、粉霜或种脐等鉴别特征",
        "cost": 1.1,
    },
    "odor": {
        "action_id": "ACT_ODOR_INPUT",
        "type": "TRAIT_QUESTION",
        "title": "补充气味信息",
        "reason": "普通照片无法判断气味，气味对易混根茎与皮类区分度极高",
        "cost": 0.9,
    },
    "taste": {
        "action_id": "ACT_TASTE_INPUT",
        "type": "TRAIT_QUESTION",
        "title": "补充味道信息（仅限专业人员/已知性状）",
        "reason": "味道（如辛辣麻舌、极苦、甘淡）可快速锁定易混品种",
        "cost": 1.0,
    },
    "texture_feel": {
        "action_id": "ACT_TEXTURE_INPUT",
        "type": "TRAIT_QUESTION",
        "title": "补充折断质地信息",
        "reason": "区分质硬难折、质脆易断、粉性或韧性",
        "cost": 1.0,
    },
}


def _entropy(probs: Sequence[float]) -> float:
    h = 0.0
    for p in probs:
        if p > 1e-12:
            h -= p * math.log2(p)
    return h


def select_best_supplements(
    kb: PharmacopoeiaKB,
    candidate_probs: Dict[str, float],
    already_observed_keys: Set[str],
    max_actions: int = 2,
) -> List[SupplementAction]:
    """Rank unasked traits by Information Gain / acquisition_cost (ADR-05)."""
    # Normalize posterior over ambiguous candidates
    total_p = sum(max(0.0, v) for v in candidate_probs.values())
    if total_p <= 0 or len(candidate_probs) < 2:
        return []
    post = {k: max(0.0, v) / total_p for k, v in candidate_probs.items()}
    h_before = _entropy(list(post.values()))

    # Collect traits per candidate
    cand_trait_map: Dict[str, Dict[str, List[str]]] = {}
    for cid in post:
        cand_trait_map[cid] = {r.trait_key: r.expected_values for r in kb.get_traits(cid)}

    actions: List[SupplementAction] = []
    for trait_key, meta in ACTION_CATALOG.items():
        if trait_key in already_observed_keys:
            continue

        # Build union of distinct answer values across candidates
        all_vals: List[str] = []
        for cid in post:
            for v in cand_trait_map[cid].get(trait_key, []):
                if v not in all_vals:
                    all_vals.append(v)
        if len(all_vals) < 2:
            continue

        # Compute P(answer=v | candidate=c) uniformly over c's expected values
        expected_h_after = 0.0
        for v in all_vals:
            joint = {}
            for cid, p_c in post.items():
                exp_vals = cand_trait_map[cid].get(trait_key, [])
                if not exp_vals:
                    p_v_given_c = 1.0 / len(all_vals)
                else:
                    p_v_given_c = (1.0 / len(exp_vals)) if v in exp_vals else 0.05 / len(all_vals)
                joint[cid] = p_c * p_v_given_c
            p_v = sum(joint.values())
            if p_v > 1e-12:
                cond_probs = [val / p_v for val in joint.values()]
                expected_h_after += p_v * _entropy(cond_probs)

        ig = max(0.0, h_before - expected_h_after)
        if ig < 0.05:
            continue
        cost = float(meta["cost"])
        actions.append(
            SupplementAction(
                action_id=str(meta["action_id"]),
                trait_key=trait_key,
                action_type=str(meta["type"]),
                title=str(meta["title"]),
                reason=str(meta["reason"]),
                options=all_vals + ["无法判断"],
                expected_info_gain=round(ig, 4),
                acquisition_cost=cost,
                utility_score=round(ig / cost, 4),
            )
        )

    actions.sort(key=lambda a: a.utility_score, reverse=True)
    return actions[:max_actions]
