"""
temporal_analyzer.py
时序表情动态分析、闭口惊讶防误触校准、眨眼/低头防误判难过校准与长时序表观状态趋势模块。

四层稳定机制：
1. 连续平滑的闭口惊讶阻尼校准（Surprise Calibration）：
   - 结合内唇开合比 (mar_inner) 从 0.085 到 0.19 连续线性过渡 (0.35 -> 1.0)，彻底消除硬阈值跳变与闭口误触惊讶。
2. 眨眼/低头防误判难过 & 睁眼真实难过形态协同（Blink/Pitch-Decoupled Sadness Calibration）：
   - 纯眨眼 (ear < 0.155 / eyeBlink > 0.50) 或明显低头 (pitch > 15°) 且缺乏嘴角下撇/八字眉形态时，温和抑制 P(sad)。
   - 睁眼且具备明确嘴角下撇/内眉上扬/mouthFrown 等面部形态证据时，增强 P(sad)。
3. 短时滤波 + 滞回 + 连续帧确认 + 丢脸宽限保持（Missing-Face Grace Period）：
   - 默认 EMA(alpha=0.18) + 滞回阈值 0.12 + 连续 3 帧确认。
   - 短暂 1~7 帧丢脸不清空 EMA 状态，彻底消除频繁 init->... 重置。
4. 长时滑动时间窗趋势（默认 15 秒）：
   - 统计各类占比、当前持续时长、切换频次、表观效价与长时趋势参考（明确标注非心理/医学诊断）。
"""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np

from core.action_labels import FIVE_CLASSES, FIVE_NAMES_ZH
from core.personal_expressions import PersonalExpressions, TARGETS

DEFAULT_CLASSES = ("neutral", "smile", "surprise", "sad")
SEVEN_CLASSES = frozenset(DEFAULT_CLASSES).union(TARGETS)

TREND_DISCLAIMER_EN = "Apparent facial trend only (not true psychological diagnosis)"
TREND_DISCLAIMER_ZH = "仅基于可见面部形态的长时序趋势参考，不用于推断真实心理或医学诊断"
ACTION_DISCLAIMER_ZH = "仅统计时间窗内各面部动作的帧占比和切换次数。"


@dataclass
class FrameRecord:
    ts: float
    raw_label: str
    smooth_label: str
    probs: Dict[str, float]
    conf: float
    detected: bool = True


def calibrate_expression_probs(
    prob_dict: Dict[str, float],
    geo_metrics: Optional[Dict[str, float]] = None,
    surprise_scale: float = 0.65,
    head_pose: Optional[Dict[str, float]] = None,
    blendshapes: Optional[Dict[str, float]] = None,
    neutral_baseline: Optional[Dict] = None,
) -> Tuple[Dict[str, float], str]:
    """
    对原始模型概率执行连续温和校准：
    - 可选个人自然脸型基线纠偏（仅在接近静息基线几何时温和回收静息非自然偏置，不阻挡真实表情）；
    - 连续阻尼闭口自然脸误判为惊讶，并将被抑制的闭口伪惊讶概率回流至 neutral（防止重归一化放大 sad）；
    - 抑制纯眨眼/低头导致的难过误报，仅在具备明确嘴角下撇/嘴部悲伤形态时协同强化 P(sad)。
    返回: (校准后归一化概率字典, 校准说明标记)
    """
    # Five-action scores are final at the classifier boundary.
    if prob_dict.keys() == FIVE_NAMES_ZH.keys():
        return dict(prob_dict), "none"
    probs = {k: max(0.0, float(v)) for k, v in prob_dict.items()}
    notes: List[str] = []
    legacy_shape_rules = set(probs).issubset(DEFAULT_CLASSES)

    geo = geo_metrics or {}
    bs = blendshapes or {}
    mar_inner = float(geo.get("mar_inner", 0.15)) if geo_metrics is not None else 0.15
    smile_curv = float(geo.get("smile_curvature", 0.02))
    brow_slope = 0.5 * (float(geo.get("brow_slope_l", 0.06)) + float(geo.get("brow_slope_r", 0.06)))

    # 0. 可选个人静息自然基线校准
    if neutral_baseline is not None and "neutral" in probs:
        base_probs = neutral_baseline.get("raw_probs", {})
        d_curv = abs(smile_curv - float(neutral_baseline.get("smile_curvature", smile_curv)))
        d_mar = max(0.0, mar_inner - float(neutral_baseline.get("mar_inner", mar_inner)))
        d_brow = abs(brow_slope - float(neutral_baseline.get("brow_slope", brow_slope)))
        act_level = float(np.clip(d_curv * 18.0 + d_mar * 8.0 + d_brow * 8.0, 0.0, 1.0))
        if act_level < 1.0:
            reclaimed_base = 0.0
            for c in (k for k in probs if k != "neutral"):
                b_c = float(base_probs.get(c, 0.0))
                if c in probs and b_c > 0.22:
                    excess = (b_c - 0.15) * (1.0 - act_level)
                    cut = min(probs[c] * 0.78, excess * 0.85)
                    probs[c] -= cut
                    probs["neutral"] += cut
                    reclaimed_base += cut
            if reclaimed_base > 0.02:
                notes.append(f"base_cal(+{reclaimed_base:.2f})")

    # 1. 连续平滑的闭口惊讶阻尼 + 伪惊讶质量回流至 neutral（防止重归一化意外推高 sad）
    if legacy_shape_rules and "surprise" in probs:
        base_s = float(np.clip(surprise_scale, 0.1, 1.5))
        su_before = probs["surprise"]
        if geo_metrics is not None and base_s < 0.99:
            t_open = float(np.clip((mar_inner - 0.085) / (0.19 - 0.085), 0.0, 1.0))
            open_mult = 0.35 + 0.65 * t_open
            factor = base_s * open_mult
            su_after = su_before * factor
            probs["surprise"] = su_after
            if "neutral" in probs and su_before > su_after:
                reclaim = (su_before - su_after) * (0.85 * (1.0 - t_open))
                probs["neutral"] += reclaim
            notes.append(f"surp*={factor:.2f}(mar_in={mar_inner:.3f})")
        elif abs(base_s - 1.0) > 1e-3:
            su_after = su_before * base_s
            probs["surprise"] = su_after
            if "neutral" in probs and su_before > su_after:
                probs["neutral"] += (su_before - su_after) * 0.65
            notes.append(f"surp*={base_s:.2f}")

    # 2. 眨眼/低头解耦难过校准（仅在提供 geo_metrics 时生效）
    if legacy_shape_rules and "sad" in probs and geo_metrics is not None:
        ear = float(geo.get("ear", 0.25))
        pitch = float(head_pose.get("pitch", 0.0)) if head_pose else 0.0

        if neutral_baseline is not None:
            smile_curv_adj = smile_curv - float(neutral_baseline.get("smile_curvature", 0.0))
            brow_slope_adj = 0.06 + (brow_slope - float(neutral_baseline.get("brow_slope", 0.06)))
        else:
            smile_curv_adj = smile_curv
            brow_slope_adj = brow_slope

        mouth_frown = 0.5 * (float(bs.get("mouthFrownLeft", 0.0)) + float(bs.get("mouthFrownRight", 0.0)))
        mouth_shrug = float(bs.get("mouthShrugLower", 0.0))
        mouth_pucker = float(bs.get("mouthPucker", 0.0))
        mouth_roll_lo = float(bs.get("mouthRollLower", 0.0))
        mouth_smile = 0.5 * (float(bs.get("mouthSmileLeft", 0.0)) + float(bs.get("mouthSmileRight", 0.0)))
        eye_blink = 0.5 * (float(bs.get("eyeBlinkLeft", 0.0)) + float(bs.get("eyeBlinkRight", 0.0)))
        eye_look_down = 0.5 * (float(bs.get("eyeLookDownLeft", 0.0)) + float(bs.get("eyeLookDownRight", 0.0)))
        brow_inner_up = float(bs.get("browInnerUp", 0.0))

        # 真实难过/委屈形态协同（涵盖嘴角下压 AU15、撅嘴/撇嘴 AU17/18/22、眼神下看+嘴部动作、HRFFA 嘴宽收窄/八字眉）
        # 核心原则：必须存在明确的嘴部/眉部表情变化，光低头不改表情绝不触发 sad_boost 且会被低头守卫抑制
        has_bs = bool(bs)
        frown_curv = max(0.0, -0.014 - smile_curv_adj) * 7.0
        bs_pout = (
            max(0.0, mouth_pucker - 0.24) * 1.45
            + max(0.0, mouth_shrug - 0.30) * 0.90
            + max(0.0, mouth_roll_lo - 0.14) * 1.40
        )
        bs_mouth_sad = max(0.0, mouth_frown - 0.045) * 4.2 + bs_pout
        brow_sad = max(0.0, brow_slope_adj - 0.100) * 2.6 + max(0.0, brow_inner_up - 0.10) * 0.9
        downcast_sig = max(0.0, eye_look_down - 0.32) * 0.65

        if has_bs:
            has_mouth_cue = (
                (mouth_frown >= 0.055)
                or (mouth_pucker >= 0.32)
                or (mouth_shrug >= 0.34 and mouth_roll_lo >= 0.14)
                or (
                    eye_look_down >= 0.35
                    and (mouth_frown >= 0.04 or mouth_pucker >= 0.24 or smile_curv_adj <= -0.015)
                )
            )
            valid_sad_morph = has_mouth_cue and (mar_inner < 0.12) and (mouth_smile < 0.15)
        else:
            mouth_w = float(geo.get("mouth_width_ratio", 0.88))
            base_mw = float(neutral_baseline.get("mouth_width_ratio", 0.88)) if neutral_baseline else 0.88
            pout_mw_thr = min(0.74, base_mw * 0.85)
            pout_geo = max(0.0, pout_mw_thr - mouth_w) * 4.5
            valid_sad_morph = (
                (mar_inner < 0.12)
                and (
                    (smile_curv_adj <= -0.020 and brow_slope_adj >= 0.095)
                    or (mouth_w < pout_mw_thr and smile_curv_adj <= 0.085)
                    or (brow_slope_adj >= 0.145 and smile_curv_adj <= 0.055)
                )
            )
            frown_curv += pout_geo
        sad_morph = (frown_curv + bs_mouth_sad + brow_sad + downcast_sig) if valid_sad_morph else 0.0

        # 纯低头 (pitch>=11°) 或眨眼/眼皮下垂 (ear<0.155 / eyeBlink>0.50) 且【无任何嘴眉难过动作】时：
        # 即便模型因低头透视畸变给出了高 raw[sad]，也必须压回 neutral，杜绝“光低头无表情判难过”；
        # 只要真的撅嘴/撇嘴/嘴角下压 (sad_morph>=0.16)，则自动放行并增强。
        is_pitch_down_or_blink = (pitch >= 11.0) or (ear < 0.155) or (eye_blink > 0.50)
        if is_pitch_down_or_blink and sad_morph < 0.16:
            sad_before = probs["sad"]
            probs["sad"] = sad_before * 0.28
            if "neutral" in probs:
                probs["neutral"] += (sad_before - probs["sad"]) * 0.82
            notes.append(f"sad*=0.28(head_down/blink ear={ear:.2f} p={pitch:+.0f})")
        elif sad_morph >= 0.16 and ear >= 0.07 and probs["sad"] >= 0.30:
            mult = 1.0 + min(1.35, sad_morph * 1.20)
            add_v = min(0.24, sad_morph * 0.26)
            probs["sad"] = probs["sad"] * mult + add_v
            notes.append(f"sad_boost={sad_morph:.2f}")

    # 七类只在个人基线可用且眉嘴仍接近静息形态时，纠正低头/闭眼带来的偏差。
    if (probs.keys() == SEVEN_CLASSES and neutral_baseline and geo_metrics
            and probs["sad"] > probs["neutral"] >= .16
            and max(v for k, v in probs.items() if k not in ("neutral", "sad")) < probs["neutral"]):
        pitch = float((head_pose or {}).get("pitch", 0))
        ear = float(geo.get("ear", .25))
        base_ear = neutral_baseline.get("ear", .26)
        low_eyes = ear < .60 * base_ear or (pitch > 18 and ear < .75 * base_ear)
        has_frown = max(bs.get("mouthFrownLeft", 0), bs.get("mouthFrownRight", 0)) >= .05
        if (low_eyes and mar_inner < .12 and d_curv < .035 and d_brow < .04
                and not has_frown and bs.get("mouthPucker", 0) < .30):
            cut = .4 * probs["sad"]
            probs["sad"] -= cut
            probs["neutral"] += cut
            notes.append("sad_guard(low_eyes)")

    total = sum(probs.values())
    if total > 1e-8:
        probs = {k: v / total for k, v in probs.items()}
    return probs, (" ".join(notes) if notes else "none")


class TemporalExpressionAnalyzer:
    """结合概率校准、短时抗抖动（平滑+滞回+连续确认+丢脸宽限）与长时趋势追踪的时序分析器。"""

    def __init__(
        self,
        classes: Sequence[str] = DEFAULT_CLASSES,
        window_size: int = 9,
        ema_alpha: Optional[float] = 0.18,
        hysteresis_margin: float = 0.12,
        confirm_frames: int = 3,
        surprise_scale: float = 0.65,
        trend_window_sec: float = 15.0,
        min_trend_sec: float = 2.5,
        missing_grace_frames: int = 8,
        dynamic_weight: bool = True,
        neutral_guard: bool = False,
        blink_guard: bool = False,
        single_frame: bool = False,
    ):
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if trend_window_sec <= 0:
            raise ValueError("trend_window_sec must be > 0")

        self.classes: List[str] = list(classes)
        if set(self.classes) == FIVE_NAMES_ZH.keys():
            self.classes = list(FIVE_CLASSES)
        self.window_size: int = int(window_size)
        self.ema_alpha: Optional[float] = ema_alpha
        self.hysteresis_margin: float = float(max(0.0, hysteresis_margin))
        self.confirm_frames: int = max(1, int(confirm_frames))
        self.surprise_scale: float = float(np.clip(surprise_scale, 0.1, 1.5))
        self.trend_window_sec: float = float(trend_window_sec)
        self.min_trend_sec: float = float(min_trend_sec)
        self.missing_grace_frames: int = max(1, int(missing_grace_frames))
        self.single_frame = single_frame

        self._prob_queue: Deque[Dict[str, float]] = deque(maxlen=self.window_size)
        self._ema_probs: Optional[Dict[str, float]] = None
        self._current_label: Optional[str] = None
        self._state_start_ts: Optional[float] = None
        self._pending_candidate: Optional[str] = None
        self._pending_count: int = 0
        self._strong_count: int = 0
        self._missing_streak: int = 0

        self._history: Deque[FrameRecord] = deque()
        self._session_start_ts: Optional[float] = None
        self.neutral_baseline: Optional[Dict] = None
        self.personal = PersonalExpressions()
        self.set_dynamic_weight(dynamic_weight)
        self.neutral_guard = neutral_guard
        self._reset_relaxed()
        self.blink_guard = blink_guard
        self._reset_blink()

    def _reset_blink(self):
        self._open_since = self._last_open = self._blink_since = None

    def _hold_blink(self, now, raw_label, geo, bs):
        """A short bilateral closure can interrupt an established open-eyed neutral pose."""
        ear = geo.get("ear", -1.)
        left = bs.get("eyeBlinkLeft", 0.)
        right = bs.get("eyeBlinkRight", 0.)
        if ear >= .18 and left < .35 and right < .35:
            if raw_label != "neutral":
                self._reset_blink()
                return False
            if (self._blink_since is not None or self._last_open is None
                    or not 0 <= now - self._last_open <= .25):
                self._open_since = now
            self._last_open = now
            self._blink_since = None
            return False

        # Start the clock on closure, independent of the prediction. Allow a few
        # partially closed frames on the way down, but require new open-eyed
        # evidence after the timeout to avoid renewing a prolonged closure.
        closed = (0 <= ear <= .12 and left >= .35 and right >= .35 and left + right >= 1.)
        if self._last_open is None:
            return False
        if self._blink_since is None:
            if not 0 <= now - self._last_open <= .20:
                self._reset_blink()
                return False
            if not closed:
                return False
            self._blink_since = now
        if not 0 <= now - self._blink_since <= .30:
            self._reset_blink()
            return False

        # Lip rounding alone also occurs at rest. Require another lower-lip
        # movement before treating it as a deliberate pout.
        pout = bs.get("mouthPucker", 0.) >= .60 and (
            bs.get("mouthRollLower", 0.) >= .14 or bs.get("mouthShrugLower", 0.) >= .34)
        return (closed and self._last_open - self._open_since >= .15
                and self._current_label == "neutral" and raw_label == "sad"
                and max(self._ema_probs, key=self._ema_probs.get) == "neutral"
                and geo.get("mar_inner", 0.) < .12 and geo.get("smile_curvature", 0.) > -.025
                and max(bs.get("mouthFrownLeft", 0.), bs.get("mouthFrownRight", 0.)) < .08
                and max(bs.get("mouthSmileLeft", 0.), bs.get("mouthSmileRight", 0.)) < .25
                and not pout)

    def _reset_relaxed(self):
        self._relaxed_since = self._relaxed_last = None
        self._relaxed_frames = 0

    def _relaxed_face(self, now, probs, geo, pose, bs):
        """Experimental v5 MediaPipe correction for sustained closed-mouth frontal frames."""
        # The model may rank sad first at rest even though both lip corners sit above
        # the lip centre. Require independent mouth evidence and a neutral alternative.
        # Frontal V_Expression fit rows: projected curvature changes by about
        # .005 per degree of pitch. Only act above the posed-sad fit 90th percentile.
        pitch = pose.get("pitch", 90)
        curvature = geo.get("smile_curvature", -1) - .005 * pitch
        eligible = (
            probs["neutral"] >= .08
            and min(probs["neutral"], probs["sad"]) > max(v for k, v in probs.items() if k not in ("sad", "neutral"))
            and abs(pose.get("yaw", 90)) <= 15 and abs(pitch) <= 15
            and geo.get("mar_inner", 1) < .06 and curvature >= .065
            and (bs.get("mouthFrownLeft", 1) + bs.get("mouthFrownRight", 1)) / 2 < .05
            and bs.get("mouthPucker", 1) < .45
        )
        if not eligible:
            self._reset_relaxed()
            return False
        if geo.get("ear", 0) < .22:
            # A brief blink need not restart the timer, but cannot establish a new match.
            if self._relaxed_last is not None and now - self._relaxed_last > .2:
                self._reset_relaxed()
            return False
        if self._relaxed_last is None or not 0 <= now - self._relaxed_last <= .65:
            self._relaxed_since = now
            self._relaxed_frames = 0
        self._relaxed_last = now
        self._relaxed_frames += 1
        return self._relaxed_frames >= 4 and now - self._relaxed_since >= .5 and probs["sad"] > probs["neutral"]

    def set_dynamic_weight(self, enabled: bool) -> None:
        self.dynamic_weight = bool(enabled)
        self._reset_stability()

    def _reset_stability(self) -> None:
        self._evidence_sec = 0.0
        self._evidence_frames = 0
        self._evidence_ts = None

    def _stability_margin(self, now, raw, calibrated, smooth_top, geo, bs):
        """只提高离开当前标签所需的分差。原始分数、EMA 和个人样本不接收加权结果。"""
        current = self._current_label
        dt = 0.0 if self._evidence_ts is None else now - self._evidence_ts
        if not current or dt < 0 or dt > .65:
            self._reset_stability()
            return 0.0
        # 看屏幕时，单靠低头、眼睑开度或嘟嘴引起的高 sad 分不累积额外权重。
        if current == "sad":
            frown = (bs.get("mouthFrownLeft", 0) + bs.get("mouthFrownRight", 0)) / 2
            if geo.get("smile_curvature", 0) > -.015 and frown < .055:
                self._reset_stability()
                return 0.0

        lead = raw[current] - max(v for k, v in raw.items() if k != current)
        corrected_lead = calibrated[current] - max(v for k, v in calibrated.items() if k != current)
        if min(lead, corrected_lead) <= -.16:
            self._reset_stability()
            return 0.0
        self._evidence_ts = now
        if (smooth_top == current and raw[current] >= .45
                and lead >= .10 and corrected_lead > 0):
            self._evidence_sec = min(3., self._evidence_sec + dt)
            self._evidence_frames += 1
        else:
            # 短时接近打平可保留一些惯性，连续弱反证在约半秒内解除额外门槛。
            self._evidence_sec = max(0., self._evidence_sec - max(dt * 4., .05))
            if not self._evidence_sec:
                self._evidence_frames = 0
        if self._evidence_frames < 4:
            return 0.0
        return .08 * max(0., self._evidence_sec - 1.) / 2.

    def set_neutral_baseline(
        self,
        raw_probs: Dict[str, float],
        geo_metrics: Optional[Dict[str, float]] = None,
    ) -> Dict:
        """记录当前用户的自然静息脸型几何与原始概率偏置。"""
        if set(self.classes) == FIVE_NAMES_ZH.keys():
            return {}
        geo = geo_metrics or {}
        brow_slope = 0.5 * (
            float(geo.get("brow_slope_l", 0.06)) + float(geo.get("brow_slope_r", 0.06))
        )
        self.neutral_baseline = {
            "raw_probs": {k: float(v) for k, v in raw_probs.items()},
            "smile_curvature": float(geo.get("smile_curvature", 0.02)),
            "brow_slope": float(brow_slope),
            "mouth_width_ratio": float(geo.get("mouth_width_ratio", 0.88)),
            "mar_inner": float(geo.get("mar_inner", 0.03)),
            "ear": float(geo.get("ear", 0.26)),
        }
        self.personal = PersonalExpressions(geo if set(self.classes) == SEVEN_CLASSES else None)
        self.reset_short_term()
        return dict(self.neutral_baseline)

    def clear_neutral_baseline(self) -> None:
        self.neutral_baseline = None
        self.personal = PersonalExpressions()
        self.reset_short_term()

    def set_window_size(self, window_size: int) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self.window_size = int(window_size)
        old = list(self._prob_queue)[-self.window_size :]
        self._prob_queue = deque(old, maxlen=self.window_size)

    def reset_short_term(self) -> None:
        """人脸连续丢失或切换模型/后端时清空短时平滑状态，防止旧预测残留。"""
        self._reset_stability()
        self._reset_relaxed()
        self._reset_blink()
        self._prob_queue.clear()
        self._ema_probs = None
        self._current_label = None
        self._state_start_ts = None
        self._pending_candidate = None
        self._pending_count = 0
        self._strong_count = 0
        self.personal.recent.clear()
        self._missing_streak = 0

    def reset_all(self) -> None:
        self.reset_short_term()
        self._history.clear()
        self._session_start_ts = None

    def _prune_history(self, now_ts: float) -> None:
        cutoff = now_ts - self.trend_window_sec
        while self._history and self._history[0].ts < cutoff:
            self._history.popleft()

    def update(
        self,
        prob_dict: Optional[Dict[str, float]],
        detected: bool = True,
        timestamp: Optional[float] = None,
        geo_metrics: Optional[Dict[str, float]] = None,
        head_pose: Optional[Dict[str, float]] = None,
        blendshapes: Optional[Dict[str, float]] = None,
        min_confidence: float = 0.0,
        visible_ratio: Optional[float] = None,
        min_visible_ratio: float = 0.0,
    ) -> Dict:
        now = float(time.time() if timestamp is None else timestamp)
        if self.single_frame:
            # Independent photos have no shared history, including missing-face grace.
            self.reset_all()
        if self._session_start_ts is None:
            self._session_start_ts = now

        if not detected or not prob_dict:
            self._reset_stability()
            self._reset_relaxed()
            self._reset_blink()
            self.personal.recent.clear()
            self._pending_candidate = None
            self._pending_count = self._strong_count = 0
            self._missing_streak += 1
            self._prune_history(now)
            zero_probs = {c: 0.0 for c in self.classes}

            # 短暂丢脸宽限期：不立刻清空 _ema_probs / _current_label，防止每 1~2 帧触发 init->...
            if (
                self._missing_streak < self.missing_grace_frames
                and self._current_label is not None
                and self._ema_probs is not None
            ):
                if self._missing_streak <= 3:
                    held_probs = dict(self._ema_probs)
                    total_h = sum(held_probs.values())
                    if total_h > 1e-8:
                        held_probs = {c: v / total_h for c, v in held_probs.items()}
                    start_ts = now if self._state_start_ts is None else self._state_start_ts
                    return {
                        "detected": False,
                        "raw_label": "No Face",
                        "raw_probs": zero_probs,
                        "calibrated_probs": zero_probs,
                        "smooth_label": self._current_label,
                        "smooth_conf": float(held_probs.get(self._current_label, 0.0)),
                        "smoothed_probs": held_probs,
                        "switched": False,
                        "switch_note": f"grace_hold({self._missing_streak}/{self.missing_grace_frames})",
                        "calibration_note": "none",
                        "hold_duration_sec": round(max(0.0, now - start_ts), 2),
                        "trend": self.compute_long_term_trend(now),
                    }
                return {
                    "detected": False,
                    "raw_label": "No Face",
                    "raw_probs": zero_probs,
                    "calibrated_probs": zero_probs,
                    "smooth_label": "No Face",
                    "smooth_conf": 0.0,
                    "smoothed_probs": zero_probs,
                    "switched": False,
                    "switch_note": f"grace_no_face({self._missing_streak}/{self.missing_grace_frames})",
                    "calibration_note": "none",
                    "hold_duration_sec": 0.0,
                    "trend": self.compute_long_term_trend(now),
                }

            self.reset_short_term()
            return {
                "detected": False,
                "raw_label": "No Face",
                "raw_probs": zero_probs,
                "calibrated_probs": zero_probs,
                "smooth_label": "No Face",
                "smooth_conf": 0.0,
                "smoothed_probs": zero_probs,
                "switched": False,
                "switch_note": "no_face",
                "calibration_note": "none",
                "hold_duration_sec": 0.0,
                "trend": self.compute_long_term_trend(now),
            }

        self._missing_streak = 0
        five = prob_dict.keys() == FIVE_NAMES_ZH.keys()
        active_classes = list(FIVE_CLASSES if five else prob_dict)
        if set(active_classes) != set(self.classes):
            self.classes = active_classes
            self.reset_all()
            self.clear_neutral_baseline()

        raw_probs = {c: float(prob_dict[c]) for c in active_classes}
        raw_label = max(active_classes, key=lambda c: raw_probs[c])
        quality_bad = (
            not all(np.isfinite(v) and v >= 0 for v in raw_probs.values())
            or sum(raw_probs.values()) <= 0
            or raw_probs[raw_label] < min_confidence
            or (visible_ratio is not None and (not np.isfinite(visible_ratio) or visible_ratio < min_visible_ratio))
        )
        if quality_bad:
            self.reset_short_term()
            self._prune_history(now)
            zero = {c: 0.0 for c in self.classes}
            safe_raw = {c: v if np.isfinite(v) else 0.0 for c, v in raw_probs.items()}
            return {"detected": True, "raw_label": raw_label, "raw_probs": safe_raw,
                    "calibrated_probs": zero, "smooth_label": "Unknown", "smooth_conf": 0.0,
                    "smoothed_probs": zero, "switched": False, "switch_note": "uncertain",
                    "calibration_note": "low_confidence_or_visibility", "hold_duration_sec": 0.0,
                    "trend": self.compute_long_term_trend(now)}

        # 1. 概率连续校准（个人基线纠偏 + 闭口防误触惊讶回流 + 眨眼/低头解耦难过）
        seven = raw_probs.keys() == SEVEN_CLASSES
        raw_mode = self.single_frame or (
            (seven or five) and self.ema_alpha is None and self.window_size == 1
            and self.hysteresis_margin == 0 and self.confirm_frames == 1)
        hold_blink = False
        if self.blink_guard and seven and not raw_mode and self.neutral_baseline is None:
            hold_blink = self._hold_blink(now, raw_label, geo_metrics or {}, blendshapes or {})
        else:
            self._reset_blink()
        matched = None
        if raw_mode or five:
            cal_probs, cal_note = dict(raw_probs), "raw" if raw_mode else "none"
        elif hold_blink:
            cal_probs, cal_note = dict(self._ema_probs), "blink_guard(hold)"
        else:
            cal_probs, cal_note = calibrate_expression_probs(
                raw_probs, geo_metrics=geo_metrics, surprise_scale=self.surprise_scale,
                head_pose=head_pose, blendshapes=blendshapes, neutral_baseline=self.neutral_baseline,
            )
            if (seven and self.neutral_guard and self.neutral_baseline is None
                    and self._relaxed_face(now, raw_probs, geo_metrics or {}, head_pose or {}, blendshapes or {})):
                # Preserve the original output and the five unrelated classes.
                moved = .55 * cal_probs["sad"]
                cal_probs["sad"] -= moved
                cal_probs["neutral"] += moved
                cal_note = "neutral_guard(relaxed)"
            if seven and self.neutral_baseline is not None:
                cal_probs, matched = self.personal.observe(
                    now, geo_metrics, head_pose, visible_ratio, cal_probs)
                if matched:
                    cal_note = f"{cal_note} personal={matched}"

        # 2. 短时滤波（EMA 或滑动窗口均值）
        if self.single_frame:
            smoothed = dict(raw_probs)
        elif hold_blink:
            # Do not append a synthetic sample to the moving average either.
            smoothed = dict(self._ema_probs)
        elif self.ema_alpha is not None:
            a = float(np.clip(self.ema_alpha, 0.01, 1.0))
            if self._ema_probs is None:
                smoothed = dict(cal_probs)
            else:
                smoothed = {
                    c: float(a * cal_probs[c] + (1.0 - a) * self._ema_probs.get(c, 0.0))
                    for c in active_classes
                }
            self._ema_probs = smoothed
        else:
            self._prob_queue.append(dict(cal_probs))
            smoothed = {
                c: float(np.mean([p[c] for p in self._prob_queue if c in p]))
                for c in active_classes
            }
            self._ema_probs = dict(smoothed)

        total_p = sum(smoothed.values())
        if total_p > 1e-8 and not self.single_frame and not (five and raw_mode):
            smoothed = {c: v / total_p for c, v in smoothed.items()}

        # 3. 滞回 + 连续帧确认防抖判定
        best_candidate = max(active_classes, key=lambda c: smoothed[c])
        bonus = 0.0
        if seven and not raw_mode and self.dynamic_weight and not hold_blink:
            bonus = self._stability_margin(now, raw_probs, cal_probs, best_candidate,
                                           geo_metrics or {}, blendshapes or {})
        else:
            self._reset_stability()
        switched = False
        switch_note = "hold"

        if self._current_label is None or self._current_label not in smoothed:
            chosen = best_candidate
            self._state_start_ts = now
            self._pending_candidate = None
            self._pending_count = 0
            switched = True
            switch_note = f"init->{chosen}"
        elif best_candidate == self._current_label:
            chosen = self._current_label
            self._pending_candidate = None
            self._pending_count = 0
            switch_note = "hold_top"
        else:
            lead = smoothed[best_candidate] - smoothed[self._current_label]
            if set(self.classes).issubset(DEFAULT_CLASSES) and self._current_label == "neutral" and best_candidate == "surprise" and self.hysteresis_margin > 0:
                req_margin = self.hysteresis_margin + 0.04
            elif set(self.classes).issubset(DEFAULT_CLASSES) and self._current_label == "neutral" and best_candidate == "sad" and self.hysteresis_margin > 0:
                # 难过/委屈动作幅值普遍弱于大笑和张嘴惊讶，略微降低滞回门槛便于稳定触发
                req_margin = max(0.06, self.hysteresis_margin - 0.04)
            else:
                req_margin = self.hysteresis_margin
            # 小幅领先需要单帧与平滑结果一致，且需更长的连续确认。
            req_margin += bonus
            strong = lead >= req_margin
            sustained = ((seven or five) and lead >= .02 + bonus and smoothed[best_candidate] >= .25
                         and best_candidate == max(cal_probs, key=cal_probs.get))
            if strong or sustained:
                if self._pending_candidate == best_candidate:
                    self._pending_count += 1
                    self._strong_count = self._strong_count + 1 if strong else 0
                else:
                    self._pending_candidate = best_candidate
                    self._pending_count = 1
                    self._strong_count = int(strong)

                slow_frames = max(6, 2 * self.confirm_frames)
                if self._strong_count >= self.confirm_frames or ((seven or five) and self._pending_count >= slow_frames):
                    prev_lbl = self._current_label
                    chosen = best_candidate
                    self._state_start_ts = now
                    self._pending_candidate = None
                    self._pending_count = 0
                    switched = True
                    switch_note = f"switch {prev_lbl}->{chosen} (lead={lead:.2f})"
                else:
                    chosen = self._current_label
                    count, required = (self._strong_count, self.confirm_frames) if strong else (self._pending_count, slow_frames)
                    switch_note = f"confirming {best_candidate} ({count}/{required}, lead={lead:.2f})"
            else:
                chosen = self._current_label
                self._pending_candidate = None
                self._pending_count = 0
                switch_note = f"blocked {best_candidate} (lead={lead:.2f}<{req_margin:.2f})"

        if switched:
            self._reset_stability()
            bonus = 0.0
        self._current_label = chosen
        start_ts = now if self._state_start_ts is None else self._state_start_ts
        hold_sec = max(0.0, now - start_ts)
        conf = float(smoothed[chosen])

        self._history.append(
            FrameRecord(
                ts=now,
                raw_label=raw_label,
                smooth_label=chosen,
                probs=smoothed,
                conf=conf,
                detected=True,
            )
        )
        self._prune_history(now)

        return {
            "detected": True,
            "raw_label": raw_label,
            "raw_probs": raw_probs,
            "calibrated_probs": cal_probs,
            "matched_expression": matched,
            "stability_label": chosen if bonus > 0 else None,
            "stability_bonus": round(bonus, 5),
            "smooth_label": chosen,
            "smooth_conf": conf,
            "smoothed_probs": smoothed,
            "switched": switched,
            "switch_note": switch_note,
            "calibration_note": cal_note,
            "hold_duration_sec": round(hold_sec, 2),
            "trend": self.compute_long_term_trend(now),
        }

    def compute_long_term_trend(self, now_ts: Optional[float] = None) -> Dict:
        now = float(time.time() if now_ts is None else now_ts)
        self._prune_history(now)
        recs = list(self._history)
        n = len(recs)
        five = set(self.classes) == FIVE_NAMES_ZH.keys()
        observed_sec = max(0.0, recs[-1].ts - recs[0].ts) if n else 0.0
        counts = {c: 0 for c in self.classes}
        transitions = 0

        for idx, r in enumerate(recs):
            if r.smooth_label in counts:
                counts[r.smooth_label] += 1
            if idx > 0 and r.smooth_label != recs[idx - 1].smooth_label:
                transitions += 1

        ratios = {c: round(counts[c] / n, 4) if n else 0.0 for c in self.classes}
        dominant = max(self.classes, key=lambda c: ratios[c]) if n else "none"
        trans_per_min = (transitions / max(observed_sec, 1.0)) * 60.0 if observed_sec >= 1.0 else 0.0
        stats = {
            "window_sec": self.trend_window_sec,
            "observed_sec": round(observed_sec, 2),
            "samples": n,
            "ratios": ratios,
            "dominant_expression": dominant,
            "transitions": transitions,
            "transitions_per_min": round(trans_per_min, 1),
        }
        if five or not n:
            # The five-action view reports observations, without inferring affect.
            code, en, zh = "observing", "Observing...", "采样观察中..."
            if n and (observed_sec >= self.min_trend_sec or n >= 15):
                code = f"action_{dominant}"
                en = f"{dominant.replace('_', ' ').capitalize()} {ratios[dominant]:.1%}"
                zh = f"{FIVE_NAMES_ZH[dominant]}占比 {ratios[dominant]:.1%}"
            return {
                **stats,
                "apparent_valence": None if five else 0.0,
                "apparent_arousal": None if five else 0.0,
                "trend_code": code,
                "trend_label_en": en,
                "trend_label_zh": zh,
                "disclaimer": ACTION_DISCLAIMER_ZH if five else TREND_DISCLAIMER_ZH,
            }

        mean_probs = {c: sum(float(r.probs.get(c, 0.0)) for r in recs) / n for c in self.classes}
        p_smile = mean_probs.get("smile", 0.0)
        p_sad = mean_probs.get("sad", 0.0)
        p_surp = mean_probs.get("surprise", 0.0)
        p_neu = mean_probs.get("neutral", 0.0)

        p_anger = mean_probs.get("anger", 0.0)
        p_fear = mean_probs.get("fear", 0.0)
        p_disgust = mean_probs.get("disgust", 0.0)
        valence = float(np.clip(p_smile - p_sad - p_anger - p_fear - p_disgust, -1.0, 1.0))
        arousal = float(np.clip(p_surp + .55*p_smile + .25*p_sad + .8*p_anger + .8*p_fear + .45*p_disgust - .15*p_neu, 0.0, 1.0))

        if observed_sec < self.min_trend_sec and n < 15:
            code = "observing"
            en = "Collecting Baseline..."
            zh = "建立时序基线中..."
        elif trans_per_min >= 24.0 and ratios[dominant] < 0.55:
            code = "fluctuating"
            en = "Dynamic / Fluctuating"
            zh = "表情高频波动 (Dynamic)"
        elif dominant in ("anger", "disgust", "fear") and ratios[dominant] >= .4:
            names = {"anger": "愤怒", "disgust": "厌恶", "fear": "害怕"}
            code = "mixed_moderate"
            en = f"Predominant {dominant.capitalize()} Expression"
            zh = f"以{names[dominant]}表情形态为主"
        elif ratios.get("smile", 0.0) >= 0.45 and valence >= 0.25:
            code = "positive_active"
            en = "Sustained Positive (Cheerful)"
            zh = "持续积极微笑趋势 (Positive)"
        elif ratios.get("sad", 0.0) >= 0.40 and valence <= -0.20:
            code = "subdued_low"
            en = "Sustained Subdued (Low-Valence)"
            zh = "持续低落表情趋势 (Subdued)"
        elif ratios.get("surprise", 0.0) >= 0.30:
            code = "alert_surprised"
            en = "Alert / Surprised Pattern"
            zh = "高频惊讶唤醒趋势 (Alert)"
        elif ratios.get("neutral", 0.0) >= 0.55:
            code = "calm_stable"
            en = "Calm / Neutral (Stable)"
            zh = "平稳自然趋势 (Calm)"
        else:
            code = "mixed_moderate"
            en = f"Mixed (Mostly {dominant.capitalize()})"
            names = {"neutral":"自然","smile":"微笑","surprise":"惊讶","sad":"难过","anger":"愤怒","disgust":"厌恶","fear":"害怕"}
            zh = f"混合表情趋势 (偏{names.get(dominant, dominant)})"

        return {
            **stats,
            "apparent_valence": round(valence, 4),
            "apparent_arousal": round(arousal, 4),
            "trend_code": code,
            "trend_label_en": en,
            "trend_label_zh": zh,
            "disclaimer": TREND_DISCLAIMER_ZH,
        }

    def get_timeline_series(self, max_points: int = 90) -> Tuple[List[str], np.ndarray]:
        recs = list(self._history)
        if not recs:
            return self.classes, np.zeros((0, len(self.classes)), dtype=np.float32)

        if len(recs) > max_points:
            step = len(recs) / max_points
            indices = [int(i * step) for i in range(max_points)]
            recs = [recs[i] for i in indices]

        mat = np.array(
            [[float(r.probs.get(c, 0.0)) for c in self.classes] for r in recs],
            dtype=np.float32,
        )
        return self.classes, mat
