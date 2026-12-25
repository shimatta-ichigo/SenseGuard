"""Multi-class behavioral taxonomy and verified literature citations for SenseGuard."""

from __future__ import annotations

from dataclasses import dataclass

from senseguard.schemas import TaskResult, risk_band_for_score


@dataclass(frozen=True, slots=True)
class StationClassification:
    """Structured multi-class classification plus verified citation basis for one station."""

    task_name: str
    risk_band: str
    behavior_class: str
    primary_pct_label: str
    primary_pct_value: float | None
    citation_short: str
    citation_full: str


STATION_CITATIONS: dict[str, dict[str, str]] = {
    "gaze": {
        "short": "Jones & Klin (2013, Nature); Cilia et al. (2022, Figshare 20113592); Chang et al. (2021, JAMA Pediatr.); Ablavatski et al. (2020, MediaPipe Iris)",
        "full": (
            "Jones & Klin (2013), Nature 504:427-431 (DOI: 10.1038/nature12715); "
            "Cilia, Carette, Elbattah, Guerin & Dequen (2022), Eye-Tracking ASD Dataset "
            "(DOI: 10.6084/m9.figshare.20113592); Chang et al. (2021), JAMA Pediatrics 175(8) "
            "(DOI: 10.1001/jamapediatrics.2021.0530); Vargas-Cuentas et al. (2017), PLOS ONE "
            "(DOI: 10.1371/journal.pone.0188826); Ablavatski et al. (2020), arXiv:2006.11341."
        ),
        "classes": (
            "4 behavioral classes + 3 severity tiers (Low 0-33%, Medium 34-66%, High 67-100%): "
            "Typical Sustained Gaze (>=75% on-screen), Mild Intermittent Gaze Shift (67-74%), "
            "Borderline Gaze Aversion (34-66%), Marked Gaze Aversion (<=33%)."
        ),
    },
    "stimming": {
        "short": "Bazarevsky et al. (2020, BlazePose); AV-ASD (Deng et al.); SSBD+ (IIIT-B); StimASD (Zhao et al.)",
        "full": (
            "Bazarevsky et al. (2020), BlazePose: On-device Real-time Body Pose Tracking "
            "(arXiv:2006.10204); Deng et al., AV-ASD Dataset (github.com/ShijianDeng/AV-ASD); "
            "IIIT-B SARL, SSBD+ Dataset (github.com/sarl-iiitb/ssbdplus-dataset); "
            "Zhao et al., StimASD Dataset (github.com/iris-zhaoyx/StimASD); "
            "Billing et al. (2020), DREAM Dataset (DOI: 10.5878/17p8-6k13)."
        ),
        "classes": (
            "4 behavioral classes + 3 severity tiers (Low/Medium/High): "
            "No Stereotypy Detected, Rhythmic Hand-Arm Flapping (1.5-6.0 Hz wrists), "
            "Rhythmic Head Bobbing/Banging (1.5-6.0 Hz nose), Combined Upper-Body Stereotypy."
        ),
    },
    "audio": {
        "short": "Crosse et al. (2022, Comm. Biol. AVSRT); Eni et al. (2025, Transl. Psychiatry); Ma et al. (2024); Mauch & Dixon (2014, pYIN); Zenodo 200495",
        "full": (
            "Crosse, Foxe, Tarrit, Freedman & Molholm (2022), Communications Biology 5:601 "
            "(DOI: 10.1038/s42003-022-03519-1; AVSRT DOI: 10.6084/m9.figshare.19706680); "
            "Eni et al. (2025), Translational Psychiatry 15(1) (DOI: 10.1038/s41398-025-03233-6); "
            "Ma et al. (2024), Behavioral Sciences 14(2):90 (DOI: 10.3390/bs14020090); "
            "Mauch & Dixon (2014), IEEE ICASSP (DOI: 10.1109/ICASSP.2014.6853678); "
            "Children Speech Recording (Zenodo 200495); Silero VAD v5 (snakers4/silero-vad)."
        ),
        "classes": (
            "4 behavioral classes + 3 severity tiers (Low/Medium/High): "
            "Typical Response & Prosody, Delayed or Missed Auditory Response (latency/miss >33%), "
            "Reduced Pitch Modulation / Monotone (prosody >33%, F0 IQR <14.4 Hz), "
            "Combined Latency & Prosody Delay."
        ),
    },
    "balance": {
        "short": "AbdulRahman et al. (2020, Dryad); Baldwin et al. (2024, Behav. Sci.); Martin-Diaz et al. (2024, Autism Res.); Ganai et al. (2025, Sci. Rep.)",
        "full": (
            "AbdulRahman, Hadi & Rajihy (2020), COMPUSOFT 9(8):3791-3797 "
            "(Dryad DOI: 10.5061/dryad.s7h44j150); Baldwin, Kinsella & Byrne (2024), "
            "Behavioral Sciences 14(8):640 (DOI: 10.3390/bs14080640); "
            "Martin-Diaz et al. (2024), Autism Research 17(8):1620-1632 (DOI: 10.1002/aur.3181); "
            "Ganai et al. (2025), Scientific Reports 15(1):873 (DOI: 10.1038/s41598-025-85348-w)."
        ),
        "classes": (
            "4 behavioral classes + 3 severity tiers (Low/Medium/High): "
            "Stable Gait & Posture, Elevated Lateral Sway / Shoulder Tilt, "
            "Beam Step-Off Instability (>=2 step-offs), Guarded Arm Posture + Instability."
        ),
    },
    "fusion": {
        "short": "Baltrusaitis et al. (2019, IEEE TPAMI); Perochon et al. (2023, Nature Med.); Natraj et al. (2024, PLOS ONE); Robins et al. (2014, M-CHAT-R/F)",
        "full": (
            "Baltrusaitis, Ahuja & Morency (2019), IEEE TPAMI 41(2):423-443 "
            "(DOI: 10.1109/TPAMI.2018.2798607); Perochon et al. (2023), Nature Medicine "
            "29(10):2489-2497 (DOI: 10.1038/s41591-023-02574-3); Natraj et al. (2024), "
            "PLOS ONE 19(10):e0308388 (DOI: 10.1371/journal.pone.0308388); "
            "Robins et al. (2014), Pediatrics 133(1):37-45 (DOI: 10.1542/peds.2013-1813); "
            "Krafka et al. (2016), IEEE CVPR (DOI: 10.1109/CVPR.2016.239)."
        ),
        "classes": (
            "Decision-level renormalized late fusion (weights: Gaze 0.30, Stimming 0.30, Audio 0.25, "
            "Balance 0.15; DSM-5 core domains 85% + motor support 15%) mapped to "
            "Low Risk (0-33%), Medium Risk (34-66%), High Risk (67-100%)."
        ),
    },
}


def classify_station_result(
    task_name: str,
    res: TaskResult | None,
    *,
    low_max: float = 33.0,
    medium_max: float = 66.0,
) -> StationClassification:
    """Return multi-class behavioral label, headline percentage, and verified citation."""
    cit = STATION_CITATIONS.get(task_name, STATION_CITATIONS["fusion"])
    if res is None or not res.completed or res.risk_score is None:
        return StationClassification(
            task_name=task_name,
            risk_band="Incomplete",
            behavior_class="Not Completed / Insufficient Data",
            primary_pct_label="Completion",
            primary_pct_value=None,
            citation_short=cit["short"],
            citation_full=cit["full"],
        )

    score = float(res.risk_score)
    band = risk_band_for_score(score, low_max=low_max, medium_max=medium_max)
    m = res.metrics

    if task_name == "gaze":
        on_pct = float(m.get("social_gaze_ratio", max(0.0, 1.0 - score / 100.0))) * 100.0
        if on_pct >= 75.0:
            sub = "Typical Sustained Gaze"
        elif score <= low_max:
            sub = "Mild Intermittent Gaze Shift"
        elif score <= medium_max:
            sub = "Borderline Gaze Aversion"
        else:
            sub = "Marked Gaze Aversion"
        return StationClassification(
            task_name=task_name,
            risk_band=band,
            behavior_class=sub,
            primary_pct_label="On-Screen Gaze",
            primary_pct_value=round(on_pct, 1),
            citation_short=cit["short"],
            citation_full=cit["full"],
        )

    if task_name == "stimming":
        stim_pct = float(m.get("stimming_ratio", 0.0)) * 100.0
        part = str(m.get("dominant_body_part", "none"))
        episodes = int(m.get("episode_count", 0))
        if score <= 15.0 and episodes == 0:
            sub = "No Stereotypy Detected"
        elif part == "head_bobbing":
            sub = "Rhythmic Head Bobbing / Banging"
        elif part == "combined_upper_body":
            sub = "Combined Upper-Body Stereotypy"
        elif part == "arm_flapping" or episodes > 0 or score > low_max:
            sub = "Rhythmic Hand / Arm Flapping"
        else:
            sub = "Low-Amplitude Rhythmic Motion"
        return StationClassification(
            task_name=task_name,
            risk_band=band,
            behavior_class=sub,
            primary_pct_label="Stimming Active",
            primary_pct_value=round(stim_pct, 1),
            citation_short=cit["short"],
            citation_full=cit["full"],
        )

    if task_name == "audio":
        lat_risk = float(m.get("latency_risk", 0.0)) if "latency_risk" in m else None
        pro_risk = float(m.get("prosody_risk", score))
        has_cues = "cue_count" in m or "responded" in m
        if "cue_count" in m and int(m["cue_count"]) > 1:
            resp_pct = (1.0 - float(m.get("miss_rate", 0.0))) * 100.0
            pct_label = "Cue Response Rate"
        elif "responded" in m:
            resp_pct = 100.0 if bool(m["responded"]) else 0.0
            pct_label = "Cue Responded"
        else:
            resp_pct = max(0.0, 100.0 - pro_risk)
            pct_label = "Prosody Intonation"

        lat_elevated = has_cues and lat_risk is not None and lat_risk > low_max
        pro_elevated = pro_risk > low_max
        if lat_elevated and pro_elevated:
            sub = "Combined Latency & Prosody Delay"
        elif lat_elevated:
            sub = "Delayed / Missed Auditory Response"
        elif pro_elevated:
            sub = "Reduced Pitch Modulation (Monotone)"
        else:
            sub = "Typical Response & Prosody"
        return StationClassification(
            task_name=task_name,
            risk_band=band,
            behavior_class=sub,
            primary_pct_label=pct_label,
            primary_pct_value=round(resp_pct, 1),
            citation_short=cit["short"],
            citation_full=cit["full"],
        )

    if task_name == "balance":
        stab_pct = max(0.0, 100.0 - score)
        steps = int(m.get("step_off_count", 0))
        dryad_prob = float(m["dryad_gait_asd_prob"]) if "dryad_gait_asd_prob" in m else None
        if score <= low_max:
            sub = "Stable Gait & Posture"
        elif steps >= 2:
            sub = "Beam Step-Off Instability"
        elif dryad_prob is not None and dryad_prob >= 0.55:
            sub = "Guarded Arm Posture + Instability"
        else:
            sub = "Elevated Lateral Sway / Tilt"
        return StationClassification(
            task_name=task_name,
            risk_band=band,
            behavior_class=sub,
            primary_pct_label="Postural Stability",
            primary_pct_value=round(stab_pct, 1),
            citation_short=cit["short"],
            citation_full=cit["full"],
        )

    return StationClassification(
        task_name=task_name,
        risk_band=band,
        behavior_class=band,
        primary_pct_label="Risk Score",
        primary_pct_value=round(score, 1),
        citation_short=cit["short"],
        citation_full=cit["full"],
    )
