"""L4 R0 Hierarchical Triage & Pure-Visual Evidence Fusion Engine (HerbID-STD-01/04).

Hospital-triage design (strict separation of concerns, single-image pure visual):
1. Fast Path (Vision-only): High-confidence, wide-margin, in-distribution, non-confusable,
   non-toxic candidates auto-accept directly without calling VLM.
2. Slow Path (On-demand Pure-Trait VLM + KB + Decision Fusion): Uncertain or confusable
   samples invoke VLM strictly as a pure visual trait observer (`extract_traits()`, NEVER
   guessing herb names). Decision layer fuses vision + trait match (F_i) + KB consistency
   (K_i) with fatal-conflict & toxicity hard blocks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from herbid.knowledge.kb import PharmacopoeiaKB
from herbid.schemas.contracts import DecisionState
from herbid.vlm.client import BaseVLMClient


@dataclass
class VisionCandidate:
    herb_id: str
    name_zh: str
    vision_prob: float                    # Calibrated classifier probability
    retrieval_sim: float = 0.0            # Retrieval probability or cosine similarity from train-only index
    min_cosine_dist: float = 0.0
    fused_vision_prob: Optional[float] = None  # Pre-calibrated model fused_prob (respects model alpha_retrieval)


@dataclass
class RankedCandidate:
    herb_id: str
    name_zh: str
    part_category: str
    fused_score: float
    evidence_breakdown: Dict[str, float]
    supporting_traits: List[str]
    conflicts: List[str]
    risk_level: str


@dataclass
class FusionDecision:
    decision_state: DecisionState
    candidates: List[RankedCandidate]
    reason: str
    vlm_called: bool
    route: str = "SLOW_PATH_VLM_DECISION"  # FAST_PATH_VISION | SLOW_PATH_VLM_DECISION | OOD_REJECT
    vlm_fallback_reason: Optional[str] = None
    extracted_traits: Optional[Dict[str, Any]] = None
    advisory_notice: str = "仅供辅助鉴别，不可替代显微鉴别、理化检测及执业药师人工签认。"


class R0FusionEngine:
    """Interpretable R0 hierarchical triage & pure-visual safety decision engine."""

    def __init__(
        self,
        kb: PharmacopoeiaKB,
        vlm_client: Optional[BaseVLMClient] = None,
        high_conf_min: float = 0.72,
        margin_min: float = 0.30,
        fast_path_conf_min: Optional[float] = None,
        fast_path_margin_min: Optional[float] = None,
        ood_dist_max: float = 0.22,
        weights: Optional[Dict[str, float]] = None,
    ) -> None:
        self.kb = kb
        self.vlm_client = vlm_client
        self.high_conf_min = high_conf_min
        self.margin_min = margin_min
        self.fast_path_conf_min = fast_path_conf_min if fast_path_conf_min is not None else high_conf_min
        self.fast_path_margin_min = fast_path_margin_min if fast_path_margin_min is not None else margin_min
        self.ood_dist_max = ood_dist_max
        self.weights = weights or {
            "vision": 0.45,
            "retrieval": 0.35,
            "traits": 0.12,
            "knowledge": 0.08,
        }

    def _blend_vision(self, vc: VisionCandidate) -> float:
        if vc.fused_vision_prob is not None:
            return float(vc.fused_vision_prob)
        if vc.retrieval_sim > 0:
            return 0.45 * vc.vision_prob + 0.55 * vc.retrieval_sim
        return vc.vision_prob

    def decide(
        self,
        vision_candidates: Sequence[VisionCandidate],
        image_path: Optional[Path] = None,
        force_vlm: bool = False,
        pre_extracted_traits: Optional[Dict[str, Any]] = None,
    ) -> FusionDecision:
        if not vision_candidates:
            return FusionDecision(
                decision_state=DecisionState.REJECT_TO_PHARMACIST,
                candidates=[],
                reason="NO_VISION_CANDIDATES",
                vlm_called=False,
                route="OOD_REJECT",
            )

        sorted_vc = sorted(vision_candidates, key=self._blend_vision, reverse=True)
        top1 = sorted_vc[0]
        top1_v = self._blend_vision(top1)
        top2_v = self._blend_vision(sorted_vc[1]) if len(sorted_vc) > 1 else 0.0
        margin = top1_v - top2_v
        cand_ids = [c.herb_id for c in sorted_vc[:5]]
        top1_info = self.kb.get_herb(top1.herb_id)

        # 1. OOD distance check
        if top1.min_cosine_dist > self.ood_dist_max:
            return FusionDecision(
                decision_state=DecisionState.REJECT_TO_PHARMACIST,
                candidates=[],
                reason=f"OOD_DISTANCE_EXCEEDED ({top1.min_cosine_dist:.3f} > {self.ood_dist_max:.3f})",
                vlm_called=False,
                route="OOD_REJECT",
            )

        # 2. Toxic hard block even before fast path
        if top1_info and top1_info.risk_level == "TOXIC":
            ranked_fast = [
                RankedCandidate(
                    herb_id=vc.herb_id,
                    name_zh=(self.kb.get_herb(vc.herb_id).name_zh if self.kb.get_herb(vc.herb_id) else vc.name_zh),
                    part_category=(self.kb.get_herb(vc.herb_id).part_category if self.kb.get_herb(vc.herb_id) else "unknown"),
                    fused_score=round(self._blend_vision(vc), 4),
                    evidence_breakdown={"vision": round(self._blend_vision(vc), 4), "traits": 0.5, "knowledge": 0.5},
                    supporting_traits=[],
                    conflicts=[],
                    risk_level=(self.kb.get_herb(vc.herb_id).risk_level if self.kb.get_herb(vc.herb_id) else "NORMAL"),
                )
                for vc in sorted_vc[:5]
            ]
            return FusionDecision(
                decision_state=DecisionState.REJECT_TO_PHARMACIST,
                candidates=ranked_fast,
                reason=f"TOXIC_HARD_BLOCK ({top1_info.name_zh} 属毒性饮片，强制人工复核)",
                vlm_called=False,
                route="FAST_PATH_VISION",
            )

        # 3. Hospital-triage Fast Path: confident, wide-margin, non-confusable -> accept without VLM
        is_confusable = self.kb.has_confusable_pair(cand_ids[:3])
        can_fast_accept = (
            not force_vlm
            and not is_confusable
            and top1_v >= self.fast_path_conf_min
            and margin >= self.fast_path_margin_min
            and top1.min_cosine_dist <= self.ood_dist_max
        )
        if can_fast_accept:
            ranked_fast = [
                RankedCandidate(
                    herb_id=vc.herb_id,
                    name_zh=(self.kb.get_herb(vc.herb_id).name_zh if self.kb.get_herb(vc.herb_id) else vc.name_zh),
                    part_category=(self.kb.get_herb(vc.herb_id).part_category if self.kb.get_herb(vc.herb_id) else "unknown"),
                    fused_score=round(self._blend_vision(vc), 4),
                    evidence_breakdown={"vision": round(self._blend_vision(vc), 4), "traits": 0.5, "knowledge": 0.5},
                    supporting_traits=[],
                    conflicts=[],
                    risk_level=(self.kb.get_herb(vc.herb_id).risk_level if self.kb.get_herb(vc.herb_id) else "NORMAL"),
                )
                for vc in sorted_vc[:5]
            ]
            return FusionDecision(
                decision_state=DecisionState.AUTO_SUGGEST,
                candidates=ranked_fast,
                reason="FAST_PATH_VISION_HIGH_CONF",
                vlm_called=False,
                route="FAST_PATH_VISION",
            )

        # 4. Slow Path: On-demand Pure-Trait VLM observer (NEVER guesses herb name)
        vlm_called = False
        vlm_fallback_reason: Optional[str] = None
        visual_traits: Dict[str, Any] = {}
        conditional_traits: Dict[str, Any] = {}

        if pre_extracted_traits is not None:
            vlm_called = True
            visual_traits = dict(pre_extracted_traits.get("visual_traits") or {})
            conditional_traits = dict(pre_extracted_traits.get("conditional_traits") or {})
        elif self.vlm_client is not None:
            vlm_called = True
            vlm_res = self.vlm_client.extract_traits(image_path=image_path)
            if vlm_res.ok and vlm_res.payload is not None:
                visual_traits = dict(vlm_res.payload.get("visual_traits") or {})
                conditional_traits = dict(vlm_res.payload.get("conditional_traits") or {})
            else:
                vlm_fallback_reason = vlm_res.fallback_reason

        # 5. Fuse multi-source evidence: Uncertainty-Adaptive Vision + VLM Traits (F_i) + KB Consistency (K_i)
        # Protects confident vision Top-1 from noisy VLM soft-trait flips while allowing trait rescue on ties.
        ranked: List[RankedCandidate] = []
        ev_map: Dict[str, Any] = {}

        base_w_vis = self.weights.get("vision", 0.45) + self.weights.get("retrieval", 0.35)
        base_w_f = self.weights.get("traits", 0.12)
        base_w_k = self.weights.get("knowledge", 0.08)

        uncertainty = max(0.0, min(1.0, 1.0 - margin / 0.35))
        has_vlm_traits = bool(visual_traits or conditional_traits)
        if has_vlm_traits:
            shift = 0.18 * uncertainty
            w_vis = max(0.55, base_w_vis - shift)
            w_f = base_w_f + 0.65 * shift
            w_k = base_w_k + 0.35 * shift
        else:
            w_vis, w_f, w_k = base_w_vis, base_w_f, base_w_k
        w_sum = max(1e-9, w_vis + w_f + w_k)

        for vc in sorted_vc[:5]:
            info = self.kb.get_herb(vc.herb_id)
            ev = self.kb.score_candidate_evidence(
                herb_id=vc.herb_id,
                visual_traits=visual_traits,
                conditional_traits=conditional_traits,
            )
            ev_map[vc.herb_id] = ev
            v_score = self._blend_vision(vc)

            fused = (w_vis * v_score + w_f * ev.visual_match_score + w_k * ev.knowledge_match_score) / w_sum
            soft_cnt = max(0, len(ev.conflicts) - len(ev.fatal_conflicts))
            soft_penalty = min(0.08, 0.03 * soft_cnt * (0.25 + 0.75 * uncertainty))
            fused = max(0.0, fused - soft_penalty - 0.35 * len(ev.fatal_conflicts))

            ranked.append(
                RankedCandidate(
                    herb_id=vc.herb_id,
                    name_zh=info.name_zh if info else vc.name_zh,
                    part_category=info.part_category if info else "unknown",
                    fused_score=round(fused, 4),
                    evidence_breakdown={
                        "vision": round(v_score, 4),
                        "traits": ev.visual_match_score,
                        "knowledge": ev.knowledge_match_score,
                        "uncertainty": round(uncertainty, 3),
                    },
                    supporting_traits=ev.supporting_traits,
                    conflicts=ev.conflicts,
                    risk_level=info.risk_level if info else "NORMAL",
                )
            )

        ranked.sort(key=lambda r: r.fused_score, reverse=True)
        best = ranked[0]
        second_score = ranked[1].fused_score if len(ranked) > 1 else 0.0
        fused_margin = best.fused_score - second_score
        best_ev = ev_map[best.herb_id]

        # 6. Hard safety gates
        if best.risk_level == "TOXIC":
            return FusionDecision(
                decision_state=DecisionState.REJECT_TO_PHARMACIST,
                candidates=ranked,
                reason=f"TOXIC_HARD_BLOCK ({best.name_zh} 属毒性饮片，强制人工复核)",
                vlm_called=vlm_called,
                route="SLOW_PATH_VLM_DECISION",
                vlm_fallback_reason=vlm_fallback_reason,
                extracted_traits={"visual_traits": visual_traits, "conditional_traits": conditional_traits},
            )

        if len(best_ev.fatal_conflicts) > 0:
            return FusionDecision(
                decision_state=DecisionState.REJECT_TO_PHARMACIST,
                candidates=ranked,
                reason=f"FATAL_TRAIT_CONFLICT: {'; '.join(best_ev.fatal_conflicts)}",
                vlm_called=vlm_called,
                route="SLOW_PATH_VLM_DECISION",
                vlm_fallback_reason=vlm_fallback_reason,
                extracted_traits={"visual_traits": visual_traits, "conditional_traits": conditional_traits},
            )

        # 7. Slow-path accept vs reject gating
        if best.fused_score >= self.high_conf_min and fused_margin >= self.margin_min:
            return FusionDecision(
                decision_state=DecisionState.AUTO_SUGGEST,
                candidates=ranked,
                reason="SLOW_PATH_HIGH_CONF_NO_FATAL_CONFLICT",
                vlm_called=vlm_called,
                route="SLOW_PATH_VLM_DECISION",
                vlm_fallback_reason=vlm_fallback_reason,
                extracted_traits={"visual_traits": visual_traits, "conditional_traits": conditional_traits},
            )

        return FusionDecision(
            decision_state=DecisionState.REJECT_TO_PHARMACIST,
            candidates=ranked,
            reason="LOW_CONFIDENCE_OR_MARGIN_REJECT",
            vlm_called=vlm_called,
            route="SLOW_PATH_VLM_DECISION",
            vlm_fallback_reason=vlm_fallback_reason,
            extracted_traits={"visual_traits": visual_traits, "conditional_traits": conditional_traits},
        )
