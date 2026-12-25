/* SenseGuard Frontend Controller: WebSocket Telemetry, 60 fps Spring Speedometer & Hands-Free HUD */

(() => {
  "use strict";

  const TASK_NAMES = ["gaze", "stimming", "audio", "balance"];
  const TASK_LABELS = {
    gaze: "1A · Eye Gaze",
    stimming: "1B · Movement",
    audio: "2 · Child Audio",
    balance: "3 · Balance Beam",
  };

  let appState = null;
  let lastLockSeq = 0;
  let lastThermalPrintSeq = 0;
  let lastAudioCueCount = 0;
  let wasAudioRecording = false;
  let examinerLoaded = false;
  let lastAnalyticsSig = "";
  let cachedAnalytics = null;
  const chartViews = {};
  let liveGraphOpen = false;
  let liveGraphFollow = true;
  let liveGraphWindowS = 15.0;
  let liveGraphViewEnd = 0.0;
  let liveGraphHoverT = null;
  let liveTraceStep = "";
  let liveTraceStartMs = performance.now();
  let liveTracePoints = [];
  let liveTraceCues = [];
  let liveTraceLastCueCount = 0;
  let videoHasFrame = false;
  let videoDecoding = false;
  let telemetryWs = null;
  let videoWs = null;
  let wsOpen = false;
  let wsBackoffMs = 1000;
  let videoBackoffMs = 1000;
  let httpPollTimer = null;
  let mjpegFallbackActive = false;
  let isCalibLive = false;
  let unloading = false;
  const lastStationSig = {};

  // Camera-locked human outline geometry & smooth idle hysteresis
  let idleGuideVisible = false;
  let idleAlignedSinceMs = null;
  let idleMisalignedSinceMs = null;
  let lastCamW = 1280;
  let lastCamH = 720;

  // 60 fps Damped Harmonic Spring Physics for Live & Report Speedometers
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let liveTarget = 0.0;
  let liveCurr = 0.0;
  let liveVel = 0.0;
  let reportTarget = 0.0;
  let reportCurr = 0.0;
  let reportVel = 0.0;
  let inReportView = false;

  const $ = (id) => document.getElementById(id);

  const viewIntro = $("viewIntro");
  const introStepOverview = $("introStepOverview");
  const introStepSetup = $("introStepSetup");
  const introStartWrap = $("introStartWrap");
  const introSetupForm = $("introSetupForm");
  const introSetupError = $("introSetupError");
  const viewLive = $("viewLive");
  const viewReport = $("viewReport");
  let introCompleted = !viewIntro;
  let introPopulated = false;
  let introHwLoaded = false;

  async function loadIntroHardwareStatus() {
    if (introHwLoaded || !viewIntro) return;
    introHwLoaded = true;
    try {
      const res = await fetch("/api/hardware");
      if (!res.ok) return;
      const hw = await res.json();
      const cams = Array.isArray(hw.cameras) ? hw.cameras : [];
      const camEl = $("introHwCameras");
      const camDot = $("introCamDot");
      if (camEl) {
        if (cams.length > 0) {
          const activeTag =
            hw.camera_running && hw.active_camera_index !== null && hw.active_camera_index !== undefined
              ? ` · Cam ${hw.active_camera_index} streaming`
              : "";
          camEl.textContent = `${cams.length} camera${cams.length === 1 ? "" : "s"} detected${activeTag}`;
          if (camDot) camDot.setAttribute("data-ready", "true");
        } else {
          camEl.textContent = hw.camera_error || "No webcam detected";
          if (camDot) camDot.setAttribute("data-ready", "warn");
        }
      }
      const micEl = $("introHwMic");
      const micDot = $("introMicDot");
      if (micEl) {
        if (hw.resolved_audio_device_name) {
          micEl.textContent = hw.resolved_audio_device_name;
          if (micDot) micDot.setAttribute("data-ready", "true");
        } else if (Array.isArray(hw.microphones) && hw.microphones.length > 0) {
          micEl.textContent = hw.microphones[0].name;
          if (micDot) micDot.setAttribute("data-ready", "true");
        } else {
          micEl.textContent = "No microphone detected";
          if (micDot) micDot.setAttribute("data-ready", "warn");
        }
      }
    } catch (_) {
      // Keep default status text on transient error
    }
  }

  function hardenPrivateInputs() {
    // Rotate ephemeral non-semantic input names so Chromium never recalls or saves
    // Single-Field Form History (prior children's names/IDs) across screening sessions.
    const nonce = `${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
    const fields = [
      ["inpIntroChildId", "cid"],
      ["inpIntroAge", "age"],
      ["inpIntroFileName", "fn"],
      ["inpChildId", "scid"],
      ["inpAge", "sage"],
      ["inpFileName", "sfn"],
    ];
    fields.forEach(([id, tag]) => {
      const el = $(id);
      if (!el) return;
      el.setAttribute("autocomplete", "off");
      el.setAttribute("name", `sg_priv_${tag}_${nonce}`);
    });
  }

  function resetIntroIntakeFields() {
    hardenPrivateInputs();
    if (!introSetupForm) return;
    const cid = $("inpIntroChildId");
    const age = $("inpIntroAge");
    const gen = $("inpIntroGender");
    const fn = $("inpIntroFileName");
    if (cid) {
      cid.value = "";
      cid.setCustomValidity("");
    }
    if (age) {
      age.value = "";
      age.setCustomValidity("");
    }
    if (gen) {
      gen.value = "";
      gen.setCustomValidity("");
    }
    if (fn) fn.value = "";
    if (introSetupError) introSetupError.classList.add("hidden");
  }

  function syncIntroFormFromState(state) {
    if (!state || !introSetupForm) return;
    if (state.settings) {
      if ($("inpIntroTrialDur")) $("inpIntroTrialDur").value = Math.round(state.settings.trial_duration_s || 15);
      if ($("inpIntroCalibDeg")) $("inpIntroCalibDeg").value = Math.round(state.settings.target_calib_deg || 15);
      if ($("chkIntroRecordVideos")) $("chkIntroRecordVideos").checked = state.settings.record_videos !== false;
      if ($("chkIntroToddlerSkip")) $("chkIntroToddlerSkip").checked = Boolean(state.settings.toddler_auto_skip);
      if ($("chkIntroHdmi")) $("chkIntroHdmi").checked = Boolean(state.settings.auto_hdmi_stim);
    }
  }

  function showIntroStep(stepName) {
    if (!viewIntro) return;
    if (stepName === "welcome") {
      introCompleted = false;
      viewIntro.classList.remove("hidden");
      viewLive.classList.add("hidden");
      viewReport.classList.add("hidden");
      if (introStepOverview) introStepOverview.classList.remove("hidden");
      if (introStepSetup) introStepSetup.classList.add("hidden");
      if (introStartWrap) introStartWrap.classList.remove("hidden");
      if (introSetupError) introSetupError.classList.add("hidden");
      introHwLoaded = false;
      loadIntroHardwareStatus();
      const h = $("introWelcomeTitle");
      if (h) h.focus();
      return;
    }
    if (stepName === "setup") {
      if (!introPopulated && appState) {
        syncIntroFormFromState(appState);
        introPopulated = true;
      }
      if (introStepOverview) introStepOverview.classList.add("hidden");
      if (introStepSetup) introStepSetup.classList.remove("hidden");
      if (introStartWrap) introStartWrap.classList.add("hidden");
      if (introSetupError) introSetupError.classList.add("hidden");
      const firstInp = $("inpIntroChildId");
      if (firstInp) {
        firstInp.focus();
        firstInp.select();
      }
      return;
    }
    introCompleted = true;
    viewIntro.classList.add("hidden");
    const showRep = Boolean(appState && appState.active_step === "report");
    inReportView = showRep;
    viewLive.classList.toggle("hidden", showRep);
    viewReport.classList.toggle("hidden", !showRep);
    if (!showRep) requestAnimationFrame(syncOutlineToCamera);
  }

  if (viewIntro) {
    resetIntroIntakeFields();
    loadIntroHardwareStatus();
  }
  const liveCanvas = $("liveCanvas");
  const liveCtx = liveCanvas ? liveCanvas.getContext("2d", { alpha: false }) : null;
  const liveMjpegImg = $("liveMjpegImg");
  const videoFallback = $("videoFallback");
  const videoFallbackMsg = $("videoFallbackMsg");
  const liveNeedle = $("liveNeedle");
  const reportNeedle = $("reportNeedle");
  const humanOutlineSvg = $("humanOutlineSvg");

  // Project the 600x540 human head-and-shoulders SVG onto the exact object-fit: cover camera frame
  function syncOutlineToCamera() {
    if (!humanOutlineSvg || !viewLive) return;
    const rect = viewLive.getBoundingClientRect();
    const vw = rect.width || window.innerWidth;
    const vh = rect.height || window.innerHeight;
    if (vw <= 0 || vh <= 0) return;

    const camW = liveCanvas && liveCanvas.width > 0 ? liveCanvas.width : lastCamW;
    const camH = liveCanvas && liveCanvas.height > 0 ? liveCanvas.height : lastCamH;
    const scale = Math.max(vw / camW, vh / camH);
    const renH = camH * scale;
    const offY = (vh - renH) * 0.5;

    // Target head height = 46% of rendered camera height (50-95 cm dual-station comfort band).
    // In viewBox 600x540, head occupies 320 units (y=18..338), center at y=178.
    const targetHeadPx = 0.46 * renH;
    const rawSvgH = targetHeadPx * (540 / 320);
    const svgH = Math.max(Math.min(vh * 0.68, 360), Math.min(rawSvgH, vh * 0.88, 780));
    const svgW = svgH * (600 / 540);

    // Align SVG head center (178/540) to camera normalized cy=0.44, clearing the top Gaze HUD
    const pyCenter = offY + 0.44 * renH;
    const minTopForHud = 122;
    const rawTop = pyCenter - (178 / 540) * svgH;
    const crownMargin = (18 / 540) * svgH;
    const svgTop = Math.max(minTopForHud - crownMargin, Math.min(rawTop, vh - svgH * 0.68));

    humanOutlineSvg.style.height = `${svgH.toFixed(1)}px`;
    humanOutlineSvg.style.width = `${svgW.toFixed(1)}px`;
    humanOutlineSvg.style.top = `${svgTop.toFixed(1)}px`;
  }

  // --- PRECISION TICK GENERATOR ---
  function buildTicks(groupId, cx, cy, r, color) {
    const g = $(groupId);
    if (!g) return;
    let out = "";
    for (let p = 0; p <= 100; p += 10) {
      const th = Math.PI * (1 - p / 100);
      const major = p % 50 === 0;
      const r1 = r - (major ? 14 : 10);
      const r2 = r - 6;
      const x1 = cx + r1 * Math.cos(th);
      const y1 = cy - r1 * Math.sin(th);
      const x2 = cx + r2 * Math.cos(th);
      const y2 = cy - r2 * Math.sin(th);
      out += `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${color}" stroke-width="${major ? 1.5 : 0.9}" opacity="${major ? 0.72 : 0.35}"/>`;
    }
    g.innerHTML = out;
  }

  buildTicks("dockTicks", 120, 106, 92, "#ffffff");
  buildTicks("reportTicks", 180, 146, 124, "#8e8e93");

  // --- GENTLE WEBAUDIO LOCK CHIME ON CALIBRATION LOCK ---
  function playGentleLockTone() {
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      const ctx = new Ctx();
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(587.33, ctx.currentTime);
      osc.frequency.exponentialRampToValueAtTime(880.0, ctx.currentTime + 0.14);
      gain.gain.setValueAtTime(0.001, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(0.08, ctx.currentTime + 0.03);
      gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.28);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.3);
      setTimeout(() => ctx.close(), 400);
    } catch (_) {
      // Audio playback blocked before interaction; safe to ignore.
    }
  }

  // --- STATION 2 BROWSER AUDIO CHIME (ensures chimes sound on headless Pi via laptop browser) ---
  function playStationChimeTone() {
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      const ctx = new Ctx();
      const now = ctx.currentTime;
      const notes = [
        [659.25, 0.0, 0.22],
        [987.77, 0.12, 0.36],
      ];
      notes.forEach(([freq, offset, dur]) => {
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "sine";
        osc.frequency.setValueAtTime(freq, now + offset);
        gain.gain.setValueAtTime(0.001, now + offset);
        gain.gain.exponentialRampToValueAtTime(0.16, now + offset + 0.025);
        gain.gain.exponentialRampToValueAtTime(0.0001, now + offset + dur);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(now + offset);
        osc.stop(now + offset + dur + 0.02);
      });
      setTimeout(() => ctx.close(), 650);
    } catch (_) {
      // Browser autoplay policy blocked; Pi speaker path still runs independently.
    }
  }

  // --- 60 FPS DIRTY-CHECKED SPRING LOOP (zero idle DOM repaints over frosted HUD) ---
  let lastLiveDeg = null;
  let lastLiveTxt = "";
  let lastRepDeg = null;
  const dockScoreEl = $("dockScore");

  function animateNeedles() {
    if (reducedMotion) {
      liveCurr = liveTarget;
      liveVel = 0;
      reportCurr = reportTarget;
      reportVel = 0;
    } else {
      if (Math.abs(liveTarget - liveCurr) > 0.015 || Math.abs(liveVel) > 0.005) {
        liveVel = (liveVel + (liveTarget - liveCurr) * 0.095) * 0.78;
        liveCurr += liveVel;
      } else {
        liveCurr = liveTarget;
        liveVel = 0;
      }
      if (inReportView) {
        if (Math.abs(reportTarget - reportCurr) > 0.015 || Math.abs(reportVel) > 0.005) {
          reportVel = (reportVel + (reportTarget - reportCurr) * 0.075) * 0.80;
          reportCurr += reportVel;
        } else {
          reportCurr = reportTarget;
          reportVel = 0;
        }
      }
    }

    const clampedLive = Math.max(0, Math.min(100, liveCurr));
    const degLive = -90 + (clampedLive / 100) * 180;
    if (liveNeedle && (lastLiveDeg === null || Math.abs(degLive - lastLiveDeg) >= 0.05)) {
      lastLiveDeg = degLive;
      liveNeedle.setAttribute("transform", `rotate(${degLive.toFixed(2)})`);
    }
    const scoreTxt = isCalibLive ? "--%" : `${clampedLive.toFixed(1)}%`;
    if (dockScoreEl && scoreTxt !== lastLiveTxt) {
      lastLiveTxt = scoreTxt;
      dockScoreEl.textContent = scoreTxt;
    }

    if (inReportView && reportNeedle) {
      const clampedRep = Math.max(0, Math.min(100, reportCurr));
      const degRep = -90 + (clampedRep / 100) * 180;
      if (lastRepDeg === null || Math.abs(degRep - lastRepDeg) >= 0.05) {
        lastRepDeg = degRep;
        reportNeedle.setAttribute("transform", `rotate(${degRep.toFixed(2)})`);
      }
    }
    requestAnimationFrame(animateNeedles);
  }
  requestAnimationFrame(animateNeedles);

  // --- COLOR HELPERS ---
  function bandColorDark(band) {
    if (band === "Low Risk") return "var(--ios-green)";
    if (band === "Medium Risk") return "var(--ios-amber)";
    if (band === "High Risk") return "var(--ios-red)";
    return "rgba(255,255,255,0.72)";
  }

  function bandColorLight(band) {
    if (band === "Low Risk") return "var(--ios-green-ink)";
    if (band === "Medium Risk") return "var(--ios-amber-ink)";
    if (band === "High Risk") return "var(--ios-red-ink)";
    return "#6e6e73";
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  async function postJson(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: body !== undefined ? { "Content-Type": "application/json" } : {},
      body: body !== undefined ? JSON.stringify(body) : undefined,
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  }

  // --- STATE RENDERER ---
  function applyState(state) {
    if (!state) return;
    const prevStep = appState ? appState.active_step : null;
    appState = state;
    document.body.classList.toggle("sg-lite", Boolean(state.lite_ui));

    if ($("profNameVal")) $("profNameVal").textContent = state.child_id || "Not specified";
    if ($("profAgeVal")) {
      const yr = state.age_years;
      $("profAgeVal").textContent = yr !== null && yr !== undefined && yr !== "" ? `${yr} ${Number(yr) === 1 ? "year" : "years"}` : "Not specified";
    }
    if ($("profGenderVal")) $("profGenderVal").textContent = state.gender || "Not specified";

    // Top Navigation Active & Completion Checks
    document.querySelectorAll(".sg-nav-btn").forEach((btn) => {
      btn.setAttribute("aria-selected", btn.dataset.step === state.active_step ? "true" : "false");
    });
    TASK_NAMES.forEach((t) => {
      const chk = $(`chk-${t}`);
      if (chk) chk.classList.toggle("hidden", !(state.stations[t] && state.stations[t].completed));
    });

    // Onboarding Sync: pre-fill Child & Flow form on initial load; bypass intro only if mid-session
    if (!introCompleted && viewIntro) {
      if (!introPopulated) {
        syncIntroFormFromState(state);
        introPopulated = true;
      }
      if (state.phase !== "idle" || state.completed_count > 0 || state.active_step === "report") {
        introCompleted = true;
      }
    }

    // View Switching (Intro Onboarding vs Live Canvas vs Summary Page)
    const showReport = state.active_step === "report";
    if (!introCompleted && viewIntro) {
      viewIntro.classList.remove("hidden");
      viewLive.classList.add("hidden");
      viewReport.classList.add("hidden");
    } else {
      if (viewIntro) viewIntro.classList.add("hidden");
      const liveWasHidden = viewLive.classList.contains("hidden");
      if (showReport !== inReportView || (showReport && prevStep !== "report") || (!showReport && liveWasHidden)) {
        inReportView = showReport;
        viewLive.classList.toggle("hidden", showReport);
        viewReport.classList.toggle("hidden", !showReport);
        if (showReport) {
          reportCurr = 0.0;
          reportVel = 0.0;
          loadRecordsTable();
          loadVideosTable();
          if (examinerLoaded === false) loadExaminerProof();
        } else {
          requestAnimationFrame(syncOutlineToCamera);
        }
      }
    }

    // Camera Canvas Visibility (driven by binary /ws/video stream with automatic /video_feed fallback)
    if (!state.camera_running) {
      videoHasFrame = false;
      disableMjpegFallback();
    }
    const wsCamOk = Boolean(state.camera_running) && videoHasFrame && !showReport;
    const mjpegCamOk = Boolean(state.camera_running) && mjpegFallbackActive && !wsCamOk && !showReport;
    const camOk = wsCamOk || mjpegCamOk;
    liveCanvas.classList.toggle("hidden", !wsCamOk);
    liveCanvas.classList.toggle("sg-dual-view", Boolean(state.dual_balance_active));
    if (liveMjpegImg) {
      liveMjpegImg.classList.toggle("hidden", !mjpegCamOk);
      liveMjpegImg.classList.toggle("sg-dual-view", Boolean(state.dual_balance_active));
    }
    videoFallback.classList.toggle("hidden", camOk);
    if (!camOk) {
      videoFallbackMsg.textContent = state.camera_error
        ? `Camera unavailable (${state.camera_error}). Open Settings -> Mic & Cameras or Dataset Replay.`
        : state.settings && !state.settings.camera_enabled
        ? "Live Camera is OFF (enable in Settings -> Mic & Cameras)."
        : "Connecting to live camera...";
    }

    // Update Left & Right Station Percentage Telemetry (diff-guarded to avoid redundant DOM churn)
    TASK_NAMES.forEach((t) => {
      const st = state.stations[t];
      if (!st) return;
      const isAct = state.active_step === t;
      const sig = `${isAct}|${state.phase}|${st.completed}|${st.risk_score}|${st.risk_band}|${st.behavior_class}|${st.primary_pct_value}|${state.calibration && state.calibration.degree_verified}|${state.calibration && state.calibration.affine_fitted}`;
      if (lastStationSig[t] === sig) return;
      lastStationSig[t] = sig;

      const blk = $(`blk-${t}`);
      if (blk) blk.setAttribute("data-active", isAct ? "true" : "false");

      const pctEl = $(`pct-${t}`);
      const barEl = $(`bar-${t}`);
      const clsEl = $(`cls-${t}`);
      const subEl = $(`sub-${t}`);

      if (st.completed && st.risk_score !== null) {
        pctEl.innerHTML = `${st.risk_score.toFixed(1)}<span>%</span>`;
        barEl.style.width = `${Math.max(4, Math.min(100, st.risk_score))}%`;
        barEl.style.background = bandColorDark(st.risk_band);
        clsEl.textContent = `${st.risk_band} · ${st.behavior_class}`;
        clsEl.style.color = bandColorDark(st.risk_band);
        subEl.textContent =
          st.primary_pct_value !== null
            ? `${st.primary_pct_label}: ${st.primary_pct_value.toFixed(1)}%`
            : "Completed";
      } else {
        pctEl.innerHTML = `--<span>%</span>`;
        barEl.style.width = "0%";
        barEl.style.background = "rgba(255,255,255,0.3)";
        clsEl.textContent = state.active_step === t && state.phase !== "idle" ? "Active..." : "Pending";
        clsEl.style.color = "rgba(255,255,255,0.70)";
        subEl.textContent =
          t === "gaze"
            ? state.calibration && state.calibration.degree_verified
              ? state.calibration.affine_fitted
                ? state.calibration.affine_y_fitted && state.calibration.affine_err_x_pct !== null && state.calibration.affine_err_y_pct !== null
                  ? `5-pt Affine (X ${Number(state.calibration.affine_err_x_pct).toFixed(1)}% / Y ${Number(state.calibration.affine_err_y_pct).toFixed(1)}%)`
                  : state.calibration.affine_err_x_pct !== null && state.calibration.affine_err_x_pct !== undefined
                  ? `5-pt Affine X (${Number(state.calibration.affine_err_x_pct).toFixed(1)}%) + Pitch Y`
                  : "5-pt 2D Affine"
                : state.calibration.vertical_verified
                ? `5-pt 2D${state.calibration.calibration_rms_deg !== null && state.calibration.calibration_rms_deg !== undefined ? ` (RMS ${Number(state.calibration.calibration_rms_deg).toFixed(1)}°)` : ""}`
                : `Calibrated (+/-${Math.round(state.calibration.target_yaw_deg)}°)`
              : "2-stage scan + 5-pt X-grid"
            : t === "stimming"
            ? "1.5-6.0 Hz upper-body"
            : t === "audio"
            ? "3-chime response & pitch"
            : "Full-body stability";
      }
    });

    // Hands-Free Auto-Calibration Overlay + Camera-Synced Tri-State Human Outline (with Idle Hysteresis)
    if (Array.isArray(state.frame_size) && state.frame_size.length === 2) {
      const fw = Number(state.frame_size[0]) || 1280;
      const fh = Number(state.frame_size[1]) || 720;
      if (fw !== lastCamW || fh !== lastCamH) {
        lastCamW = fw;
        lastCamH = fh;
        syncOutlineToCamera();
      }
    }

    const cal = state.calibration;
    const gl = state.gaze_live || {};
    const pl = state.pose_live || {};
    const isCalib = state.phase === "calibrating" && cal && cal.active;
    isCalibLive = Boolean(isCalib);
    if (viewLive) viewLive.classList.toggle("is-calibrating", Boolean(isCalib));
    const isPositionStage = isCalib && (cal.stage === "position" || cal.stage === "face_scan");
    const isPreCalibIdle =
      !showReport &&
      state.active_step === "gaze" &&
      state.phase === "idle" &&
      state.camera_running &&
      !(cal && cal.degree_verified);

    const nowMs = performance.now();
    if (isPreCalibIdle) {
      if (gl.face_in_frame) {
        idleMisalignedSinceMs = null;
        if (idleAlignedSinceMs === null) idleAlignedSinceMs = nowMs;
        if (idleGuideVisible && nowMs - idleAlignedSinceMs >= 1200) {
          idleGuideVisible = false;
        }
      } else {
        idleAlignedSinceMs = null;
        if (idleMisalignedSinceMs === null) idleMisalignedSinceMs = nowMs;
        if (nowMs - idleMisalignedSinceMs >= 400) {
          idleGuideVisible = true;
        }
      }
    } else {
      idleGuideVisible = false;
      idleAlignedSinceMs = null;
      idleMisalignedSinceMs = null;
    }

    const faceGuide = $("faceGuideOverlay");
    const showGuide = !showReport && (isPositionStage || idleGuideVisible);
    faceGuide.setAttribute("data-visible", showGuide ? "true" : "false");
    if (showGuide) {
      const alignedNow = isPositionStage ? Boolean(cal.aligned) : Boolean(gl.face_in_frame);
      const detectedNow = Boolean(gl.face_detected) || alignedNow;
      const guideState = alignedNow ? "aligned" : detectedNow ? "adjust" : "empty";
      faceGuide.setAttribute("data-state", guideState);

      const lockPct = isPositionStage
        ? (alignedNow ? Math.max(0.05, Math.min(1, Number(cal.hold_progress) || 0)) : 0)
        : (alignedNow ? 1 : 0);
      faceGuide.style.setProperty("--lock-offset", (100 * (1 - lockPct)).toFixed(1));

      const hintEl = $("faceGuideHint");
      if (hintEl) {
        hintEl.classList.toggle("hidden", isPositionStage);
        if (!isPositionStage) {
          hintEl.textContent = alignedNow
            ? "Ready - press Start Screening"
            : (gl.position_hint || "Position head and shoulders inside the outline");
        }
      }
    }

    // Station 1B (Movement) & Station 3 (Balance) Top-Center Framing Readiness Pill
    const poseHud = $("poseLiveHud");
    const showPoseHud =
      !showReport &&
      (state.active_step === "stimming" || state.active_step === "balance") &&
      state.camera_running &&
      state.phase !== "transition";
    if (poseHud) {
      poseHud.classList.toggle("hidden", !showPoseHud);
      if (showPoseHud) {
        poseHud.setAttribute("data-state", pl.status || "missing");
        $("poseHudTitle").textContent = pl.title || "NO SUBJECT DETECTED";
        $("poseHudDetail").textContent = pl.detail || "Position child in camera view";
      }
    }

    // Station 2 (Child Audio) Live Microphone Readiness HUD & 3-Chime Cue Tracker + Browser Chime
    const aud = state.audio || {};
    const mm = state.mic_monitor || {};
    const isAudRec = state.phase === "audio_recording";
    if (isAudRec) {
      if (!wasAudioRecording) {
        wasAudioRecording = true;
        lastAudioCueCount = 0;
      }
      const curCues = Number(aud.cues_done || 0);
      if (curCues > lastAudioCueCount) {
        lastAudioCueCount = curCues;
        playStationChimeTone();
      }
    } else {
      wasAudioRecording = false;
      lastAudioCueCount = 0;
    }

    const audioHud = $("audioLiveHud");
    const showAudioHud = !showReport && state.active_step === "audio" && state.phase !== "transition";
    if (audioHud) {
      audioHud.classList.toggle("hidden", !showAudioHud);
      if (showAudioHud) {
        const fillEl = $("audioHudFill");
        const peakEl = $("audioHudPeak");
        const pipsWrap = $("audioCuePips");
        if (isAudRec) {
          const dbVal = aud.db !== undefined && aud.db !== null ? Number(aud.db) : -60;
          const pct = Math.max(0, Math.min(100, Number(aud.level_pct || 0)));
          const stKey = dbVal >= -6 ? "clipping" : dbVal >= -30 ? "speech" : "quiet";
          audioHud.setAttribute("data-state", stKey);
          $("audioHudTitle").textContent = `${aud.device_name || "Microphone"} · ${dbVal.toFixed(1)} dB`;
          $("audioHudDetail").textContent = aud.status || "Recording 3-chime response...";
          fillEl.style.width = `${pct.toFixed(1)}%`;
          fillEl.style.background = stKey === "clipping" ? "var(--ios-red)" : "var(--ios-green)";
          peakEl.style.opacity = "0";
          if (pipsWrap) {
            pipsWrap.classList.remove("hidden");
            pipsWrap.querySelectorAll(".sg-cue-pip").forEach((pip) => {
              const n = Number(pip.dataset.cue || 0);
              pip.classList.toggle("done", n <= Number(aud.cues_done || 0));
            });
          }
        } else if (mm.active) {
          const stKey = mm.noise_state || "quiet";
          const pct = Math.max(0, Math.min(100, Number(mm.level_pct || 0)));
          const pkPct = Math.max(0, Math.min(100, Number(mm.peak_pct || 0)));
          audioHud.setAttribute("data-state", stKey);
          $("audioHudTitle").textContent = `${(mm.noise_label || "MIC LIVE").toUpperCase()} · ${Number(mm.db).toFixed(1)} dB`;
          $("audioHudDetail").textContent = `${mm.device_name || "Selected Mic"} @ ${mm.sample_rate || 16000} Hz · Peak ${Number(mm.peak_db).toFixed(1)} dB`;
          fillEl.style.width = `${pct.toFixed(1)}%`;
          fillEl.style.background =
            stKey === "clipping" ? "var(--ios-red)" : stKey === "silent" ? "var(--ios-amber)" : "var(--ios-green)";
          peakEl.style.left = `${pkPct.toFixed(1)}%`;
          peakEl.style.opacity = "1";
          if (pipsWrap) {
            pipsWrap.classList.remove("hidden");
            pipsWrap.querySelectorAll(".sg-cue-pip").forEach((pip) => pip.classList.remove("done"));
          }
        } else {
          audioHud.setAttribute("data-state", "standby");
          $("audioHudTitle").textContent = "STATION 2 · MICROPHONE STANDBY";
          $("audioHudDetail").textContent = "Press Run Child Audio or test mic in Settings -> Mic & Cameras";
          fillEl.style.width = "0%";
          peakEl.style.opacity = "0";
          if (pipsWrap) {
            pipsWrap.querySelectorAll(".sg-cue-pip").forEach((pip) => pip.classList.remove("done"));
          }
        }
      }
    }

    // Continuously update Settings -> Mic & Cameras live VU meter when modal is open
    const btnTestMic = $("btnTestMic");
    const micFill = $("micTestFill");
    const micPeak = $("micTestPeak");
    const micStatus = $("micTestStatus");
    if (btnTestMic && micFill && micStatus && modal && modal.open) {
      if (mm.active) {
        const pct = Math.max(0, Math.min(100, Number(mm.level_pct || 0)));
        const pkPct = Math.max(0, Math.min(100, Number(mm.peak_pct || 0)));
        const stKey = mm.noise_state || "quiet";
        btnTestMic.textContent = "Stop Mic Test";
        btnTestMic.className = "sg-btn-danger";
        micFill.style.width = `${pct.toFixed(1)}%`;
        micFill.style.background =
          stKey === "clipping" ? "var(--ios-red)" : stKey === "silent" ? "var(--ios-amber)" : "var(--ios-green)";
        if (micPeak) {
          micPeak.style.left = `${pkPct.toFixed(1)}%`;
          micPeak.style.opacity = "1";
        }
        micStatus.textContent = `${mm.noise_label} · ${Number(mm.db).toFixed(1)} dB (Peak ${Number(mm.peak_db).toFixed(1)} dB) @ ${mm.sample_rate} Hz`;
      } else {
        btnTestMic.textContent = "Start Live Mic Test";
        btnTestMic.className = "sg-btn-blue";
        micFill.style.width = "0%";
        if (micPeak) micPeak.style.opacity = "0";
      }
    }

    // Degree-Level Live Gaze Attention HUD + 2D Screen Gaze Map (visible on 1A Eye Gaze when idle or recording)
    const gazeHud = $("gazeLiveHud");
    const showGazeHud =
      !showReport &&
      state.active_step === "gaze" &&
      state.camera_running &&
      !isCalib &&
      state.phase !== "transition";
    gazeHud.classList.toggle("hidden", !showGazeHud);
    if (showGazeHud) {
      const gStatus = gl.status || "no_face";
      gazeHud.setAttribute("data-state", gStatus);
      if (gStatus === "on_screen") {
        $("gazeHudTitle").textContent = "ON-SCREEN GAZE";
      } else if (gStatus === "looking_away") {
        $("gazeHudTitle").textContent = `OFF-SCREEN · ${(gl.direction || "Looking Away").toUpperCase()}`;
      } else {
        $("gazeHudTitle").textContent = "NO FACE DETECTED";
      }
      if (gl.yaw_deg !== null && gl.yaw_deg !== undefined) {
        const ySign = gl.yaw_deg >= 0 ? "+" : "";
        const pSign = (gl.pitch_deg || 0) >= 0 ? "+" : "";
        const fixTxt = gl.rolling_on_pct !== null && gl.rolling_on_pct !== undefined ? ` · Fix ${gl.rolling_on_pct.toFixed(0)}%` : "";
        $("gazeHudMetrics").textContent = `Yaw ${ySign}${gl.yaw_deg.toFixed(1)}° · Pitch ${pSign}${(gl.pitch_deg || 0).toFixed(1)}° · Iris ${(gl.iris_x || 0.5).toFixed(2)}${fixTxt}`;
      } else {
        $("gazeHudMetrics").textContent = gl.position_hint || "Position face inside the guide";
      }
      // Update 2D Mini Gaze Screen Map dot (monitor rect x=[10..58], y=[7..37])
      const dot = $("gazeMapDot");
      if (gl.gaze_x !== null && gl.gaze_x !== undefined && gl.gaze_y !== null && gl.gaze_y !== undefined) {
        const mx = Math.max(4, Math.min(64, 10 + gl.gaze_x * 48));
        const my = Math.max(4, Math.min(40, 7 + gl.gaze_y * 30));
        dot.setAttribute("cx", mx.toFixed(1));
        dot.setAttribute("cy", my.toFixed(1));
        dot.setAttribute("fill", gStatus === "on_screen" ? "#30d158" : "#ff453a");
        dot.setAttribute("opacity", "1");
      } else {
        dot.setAttribute("opacity", "0.25");
        dot.setAttribute("fill", "#ff453a");
      }
    }

    const calibOverlay = $("calibOverlay");
    const calibTarget = $("calibTargetDot");
    const btnCalibCapture = $("btnCalibCapture");
    calibOverlay.classList.toggle("hidden", !isCalib);
    const isTwoStage = Boolean(cal && cal.calib_mode === "two_stage_5pt");
    const showTargetDot =
      isCalib &&
      !isPositionStage &&
      cal.target_screen_x !== null &&
      cal.target_screen_x !== undefined &&
      cal.target_screen_y !== null &&
      cal.target_screen_y !== undefined;
    if (calibTarget) {
      calibTarget.classList.toggle("hidden", !showTargetDot);
      if (showTargetDot) {
        calibTarget.style.left = `${(Number(cal.target_screen_x) * 100).toFixed(1)}%`;
        calibTarget.style.top = `${(Number(cal.target_screen_y) * 100).toFixed(1)}%`;
        calibTarget.setAttribute("data-aligned", cal.aligned ? "true" : "false");
        calibTarget.setAttribute("data-locked", cal.just_locked ? "true" : "false");
        const ringEl = $("calibTargetRing");
        if (ringEl) {
          const p = cal.just_locked ? 1.0 : Math.max(0, Math.min(1, Number(cal.hold_progress || 0)));
          ringEl.setAttribute("stroke-dashoffset", (100 * (1 - p)).toFixed(1));
        }
        const lblEl = $("calibTargetLabel");
        if (lblEl) {
          lblEl.textContent = cal.just_locked
            ? "LOCKED"
            : (cal.target_label || String(cal.stage || "").toUpperCase());
        }
      }
    }
    if (btnCalibCapture) {
      btnCalibCapture.classList.toggle("hidden", !(isCalib && cal.can_manual_capture));
    }
    if (isCalib) {
      calibOverlay.classList.toggle("is-avoid-top", cal.stage === "up");
      if (cal.lock_event_seq > lastLockSeq) {
        lastLockSeq = cal.lock_event_seq;
        playGentleLockTone();
      }
      const totalSteps = Number(cal.total_steps || 5);
      const fillPct = cal.just_locked ? 100 : Math.round((cal.hold_progress || 0) * 100);
      $("calibHeadline").textContent = cal.headline;
      $("calibDetail").textContent = cal.detail;
      $("calibHoldFill").style.width = `${fillPct}%`;
      $("calibHorizonWrap").classList.toggle("hidden", isPositionStage || isTwoStage);
      if (isTwoStage) {
        $("calibStepText").textContent = isPositionStage
          ? "Stage 1 · Face Scan"
          : `Stage 2 · Dot ${cal.stage_index} / ${totalSteps}`;
        $("calibYawText").textContent = cal.just_locked
          ? "100% Locked"
          : isPositionStage
          ? `Scan: ${fillPct}%`
          : `Fixation: ${fillPct}%`;
      } else {
        $("calibStepText").textContent = isPositionStage ? "Position Gate" : `Step ${cal.stage_index} / ${totalSteps}`;
        const isVert = cal.axis === "vertical";
        if (isVert) {
          const rp = Number(cal.rel_pitch_deg || 0);
          $("calibYawText").textContent =
            cal.live_pitch_deg !== null && cal.live_pitch_deg !== undefined
              ? `Pitch: ${rp >= 0 ? "+" : ""}${rp.toFixed(1)}°`
              : "Pitch: --";
        } else {
          const ry = Number(cal.rel_yaw_deg || 0);
          $("calibYawText").textContent =
            cal.live_yaw_deg !== null && cal.live_yaw_deg !== undefined
              ? `Yaw: ${ry >= 0 ? "+" : ""}${ry.toFixed(1)}°`
              : "Yaw: --";
        }

        if (!isPositionStage) {
          const spanDeg = isVert ? 24 : 30;
          const curVal = isVert
            ? (cal.live_pitch_deg !== null && cal.live_pitch_deg !== undefined ? Number(cal.rel_pitch_deg || 0) : 0)
            : (cal.live_yaw_deg !== null && cal.live_yaw_deg !== undefined ? Number(cal.rel_yaw_deg || 0) : 0);
          const tgtPct = Math.max(8, Math.min(92, ((Number(cal.target_signed_deg || 0) + spanDeg) / (2 * spanDeg)) * 100));
          $("horizonZone").style.left = `${Math.max(0, Math.min(82, tgtPct - 9))}%`;
          const curPct = Math.max(3, Math.min(97, ((curVal + spanDeg) / (2 * spanDeg)) * 100));
          $("horizonDot").style.left = `${curPct}%`;
          $("horizonDot").style.background = cal.aligned ? "var(--ios-green)" : "#ffffff";
        }
      }
    } else {
      calibOverlay.classList.remove("is-avoid-top");
    }

    // 3 s Transition Overlay
    const isTrans = state.phase === "transition";
    $("transitionOverlay").classList.toggle("hidden", !isTrans);
    if (isTrans) {
      $("transitionHeadline").textContent = `Next: 1B · Movement (${state.transition_remaining_s.toFixed(1)} s)`;
      $("transitionDetail").textContent = state.transition_message || "Keep child seated facing camera";
    }

    // Notice Banner
    const noticeEl = $("liveNotice");
    if (state.last_notice) {
      noticeEl.textContent = state.last_notice;
      noticeEl.classList.remove("hidden");
    } else {
      noticeEl.classList.add("hidden");
    }

    // Bottom Speedometer + Dock Controls
    const sp = state.speedometer;
    liveTarget = sp && sp.score !== null ? Number(sp.score) : 0.0;
    $("dockKicker").textContent = `Screening Risk · ${sp.mode}`;
    const bandEl = $("dockBand");
    bandEl.textContent = sp.band;
    bandEl.style.color = bandColorDark(sp.band);

    const recBar = $("dockRecBar");
    const recFill = $("dockRecFill");
    const primBtn = $("btnPrimaryAction");
    const curBtn = $("btnRunCurrentOnly");

    if (state.phase === "recording") {
      const pct = Math.min(100, (state.recording_elapsed_s / Math.max(1, state.recording_total_s)) * 100);
      recBar.classList.remove("hidden");
      recFill.style.width = `${pct.toFixed(1)}%`;
      recFill.style.background = "var(--ios-blue)";
      $("dockStatus").textContent = `Recording ${TASK_LABELS[state.active_step]}: ${state.recording_elapsed_s.toFixed(1)}s / ${state.recording_total_s.toFixed(0)}s`;
      primBtn.textContent = "Stop & Score";
      primBtn.className = "sg-btn-danger";
      curBtn.classList.add("hidden");
    } else if (state.phase === "audio_recording") {
      const aud = state.audio || {};
      recBar.classList.remove("hidden");
      recFill.style.width = `${Math.min(100, aud.level_pct || 0).toFixed(1)}%`;
      recFill.style.background = "var(--ios-green)";
      $("dockStatus").textContent = `${aud.status || "Listening..."} (${(aud.elapsed_s || 0).toFixed(1)}s / ${(aud.duration_s || 15).toFixed(0)}s)`;
      primBtn.textContent = "Recording Audio...";
      primBtn.className = "sg-btn-white";
      curBtn.classList.add("hidden");
    } else if (state.phase === "calibrating") {
      recBar.classList.add("hidden");
      $("dockStatus").textContent = isPositionStage
        ? "Stage 1: Hold head steady inside outline..."
        : "Stage 2: Look at each target dot (Space or click dot to capture)";
      primBtn.textContent = "Stop";
      primBtn.className = "sg-btn-danger";
      curBtn.classList.add("hidden");
    } else if (state.phase === "await_continue" && state.pending_next_station) {
      recBar.classList.add("hidden");
      $("dockStatus").textContent = state.last_notice || "Ready for next station.";
      const nxtName =
        state.pending_next_station === "audio"
          ? "Continue to 2. Audio →"
          : state.pending_next_station === "balance"
          ? "Continue to 3. Balance →"
          : "View Final Summary →";
      primBtn.textContent = nxtName;
      primBtn.className = "sg-btn-blue";
      curBtn.classList.remove("hidden");
      curBtn.textContent = `Re-Run ${TASK_LABELS[state.active_step]}`;
    } else if (state.phase === "replaying") {
      recBar.classList.remove("hidden");
      recFill.style.width = "60%";
      $("dockStatus").textContent = "Analyzing replay clip...";
      primBtn.textContent = "Analyzing...";
      primBtn.className = "sg-btn-white";
      curBtn.classList.add("hidden");
    } else {
      recBar.classList.add("hidden");
      $("dockStatus").textContent = state.live_status_text || "Camera ready.";
      primBtn.textContent = state.completed_count > 0 ? "Restart Auto-Flow" : "Start Screening";
      primBtn.className = "sg-btn-white";
      curBtn.classList.remove("hidden");
      curBtn.textContent = `Run ${TASK_LABELS[state.active_step] || "Station"}`;
    }

    // Feed rolling 30s browser ring buffer for the real-time interactive Live Graph (zero Pi CPU overhead)
    if (!showReport) {
      pushLiveGraphSample(state);
      if (liveGraphOpen) renderLiveGraph();
    }

    // Update Summary Report View if open
    if (showReport) {
      renderSummaryView(state);
      const aSig =
        `${state.child_id}|${state.completed_count}|${state.report ? state.report.session_id + ":" + state.report.overall_risk_score : "none"}|` +
        TASK_NAMES.map((t) => `${state.stations[t]?.risk_score ?? "n"}:${state.stations[t]?.completed ? 1 : 0}`).join(",");
      if (aSig !== lastAnalyticsSig) {
        lastAnalyticsSig = aSig;
        loadSummaryAnalytics();
      }
    }
  }

  // --- PURE-VECTOR CLINICAL SVG CHART GENERATORS (100% OFFLINE, PRINT-READY) ---
  function bandHexLight(band) {
    if (band === "Low Risk") return "#1e7e34";
    if (band === "Medium Risk") return "#b25e00";
    if (band === "High Risk") return "#c92a2a";
    return "#8e8e93";
  }

  const STATION_COLORS = {
    gaze: "#007aff",
    stimming: "#5856d6",
    audio: "#af52de",
    balance: "#0a84ff",
  };

  function buildFusionRadarSvg(fusion) {
    const W = 320;
    const H = 250;
    const cx = 160;
    const cy = 126;
    const R = 84;
    const items = (fusion && fusion.items) || [];
    const byKey = {};
    items.forEach((it) => {
      byKey[it.task_name] = it;
    });
    const axes = [
      { key: "gaze", label: "1A Gaze", ang: -Math.PI / 2, anchor: "middle", dx: 0, dy: -12 },
      { key: "stimming", label: "1B Move", ang: 0, anchor: "start", dx: 10, dy: 4 },
      { key: "audio", label: "2 Audio", ang: Math.PI / 2, anchor: "middle", dx: 0, dy: 16 },
      { key: "balance", label: "3 Balance", ang: Math.PI, anchor: "end", dx: -10, dy: 4 },
    ];
    const pt = (ang, frac) => [cx + Math.cos(ang) * R * frac, cy + Math.sin(ang) * R * frac];
    const polyPts = (frac) => axes.map((a) => pt(a.ang, frac).map((v) => v.toFixed(1)).join(",")).join(" ");

    const lowFrac = Number(fusion?.low_max ?? 33) / 100;
    const medFrac = Number(fusion?.medium_max ?? 66) / 100;

    let grid = `
      <polygon points="${polyPts(1.0)}" fill="#fafafa" stroke="#d1d1d6" stroke-width="1" />
      <polygon points="${polyPts(medFrac)}" fill="none" stroke="#c92a2a" stroke-width="1" stroke-dasharray="3 3" opacity="0.6" />
      <polygon points="${polyPts(lowFrac)}" fill="none" stroke="#1e7e34" stroke-width="1" stroke-dasharray="3 3" opacity="0.6" />
      <text x="${(cx + 4).toFixed(1)}" y="${(cy - R * lowFrac + 3).toFixed(1)}" font-size="9" fill="#1e7e34" font-weight="600">33%</text>
      <text x="${(cx + 4).toFixed(1)}" y="${(cy - R * medFrac + 3).toFixed(1)}" font-size="9" fill="#c92a2a" font-weight="600">66%</text>
      <text x="${(cx + 4).toFixed(1)}" y="${(cy - R + 9).toFixed(1)}" font-size="9" fill="#8e8e93">100%</text>
    `;

    axes.forEach((a) => {
      const [ex, ey] = pt(a.ang, 1.0);
      const it = byKey[a.key];
      const valTxt = it && it.completed && it.risk_score !== null ? `${Number(it.risk_score).toFixed(0)}%` : "--";
      grid += `<line x1="${cx}" y1="${cy}" x2="${ex.toFixed(1)}" y2="${ey.toFixed(1)}" stroke="#e5e5ea" stroke-width="1" />`;
      grid += `<text x="${(ex + a.dx).toFixed(1)}" y="${(ey + a.dy).toFixed(1)}" text-anchor="${a.anchor}" font-size="10.5" font-weight="700" fill="#1d1d1f">${a.label} (${valTxt})</text>`;
    });

    const dataPts = [];
    let dots = "";
    let anyDone = false;
    axes.forEach((a) => {
      const it = byKey[a.key];
      const done = Boolean(it && it.completed && it.risk_score !== null);
      const frac = done ? Math.max(0.04, Math.min(1.0, Number(it.risk_score) / 100)) : 0.04;
      if (done) anyDone = true;
      const [px, py] = pt(a.ang, frac);
      dataPts.push(`${px.toFixed(1)},${py.toFixed(1)}`);
      const col = done ? bandHexLight(it.risk_band) : "#c7c7cc";
      dots += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="${done ? 4.2 : 3}" fill="${done ? col : "#ffffff"}" stroke="${col}" stroke-width="1.8" />`;
    });

    const bandCol = bandHexLight(fusion?.overall_risk_band);
    const dataPoly = anyDone
      ? `<polygon points="${dataPts.join(" ")}" fill="${bandCol}" fill-opacity="0.16" stroke="${bandCol}" stroke-width="2" />`
      : `<text x="${cx}" y="${cy + 4}" text-anchor="middle" font-size="11" fill="#8e8e93">No stations completed</text>`;

    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Multi-modal 4-domain risk radar">${grid}${dataPoly}${dots}</svg>`;
  }

  function buildFusionContribSvg(fusion) {
    const W = 450;
    const H = 250;
    const left = 114;
    const right = 344;
    const barW = right - left;
    const items = (fusion && fusion.items) || [];
    const lowX = left + (Number(fusion?.low_max ?? 33) / 100) * barW;
    const medX = left + (Number(fusion?.medium_max ?? 66) / 100) * barW;

    let body = `
      <line x1="${left}" y1="16" x2="${left}" y2="214" stroke="#d1d1d6" stroke-width="1" />
      <line x1="${lowX.toFixed(1)}" y1="16" x2="${lowX.toFixed(1)}" y2="214" stroke="#1e7e34" stroke-width="1" stroke-dasharray="3 3" opacity="0.65" />
      <line x1="${medX.toFixed(1)}" y1="16" x2="${medX.toFixed(1)}" y2="214" stroke="#c92a2a" stroke-width="1" stroke-dasharray="3 3" opacity="0.65" />
      <text x="${left}" y="229" font-size="9.5" fill="#6e6e73">0%</text>
      <text x="${lowX.toFixed(1)}" y="229" text-anchor="middle" font-size="9.5" fill="#1e7e34" font-weight="600">33%</text>
      <text x="${medX.toFixed(1)}" y="229" text-anchor="middle" font-size="9.5" fill="#c92a2a" font-weight="600">66%</text>
      <text x="${right}" y="229" text-anchor="end" font-size="9.5" fill="#6e6e73">100%</text>
      <text x="${right + 10}" y="14" font-size="9.5" font-weight="700" fill="#6e6e73">Raw × Wt = +Pts</text>
    `;

    items.forEach((it, idx) => {
      const y = 26 + idx * 34;
      const done = Boolean(it.completed && it.risk_score !== null);
      const rawW = done ? (Math.max(0, Math.min(100, Number(it.risk_score))) / 100) * barW : 0;
      const conW = done ? (Math.max(0, Math.min(100, Number(it.weighted_contribution))) / 100) * barW : 0;
      const col = STATION_COLORS[it.task_name] || "#007aff";
      const bandCol = bandHexLight(it.risk_band);
      const wtPct = Math.round(Number(it.effective_weight || it.base_weight || 0) * 100);
      const label = `${it.label} (${wtPct}%)`;
      const rightTxt = done
        ? `${Number(it.risk_score).toFixed(1)}% × ${Number(it.effective_weight).toFixed(2)} = +${Number(it.weighted_contribution).toFixed(1)}`
        : "Pending";

      body += `
        <text x="${left - 8}" y="${y + 13}" text-anchor="end" font-size="10.5" font-weight="600" fill="#1d1d1f">${escapeHtml(label)}</text>
        <rect x="${left}" y="${y + 2}" width="${barW}" height="15" rx="3" fill="#f2f2f7" />
        ${done ? `<rect x="${left}" y="${y + 2}" width="${rawW.toFixed(1)}" height="15" rx="3" fill="${bandCol}" fill-opacity="0.22" />` : ""}
        ${done ? `<rect x="${left}" y="${y + 2}" width="${conW.toFixed(1)}" height="15" rx="3" fill="${col}" />` : ""}
        <text x="${right + 8}" y="${y + 13}" font-size="9.8" font-weight="600" fill="${done ? "#1d1d1f" : "#8e8e93"}">${rightTxt}</text>
      `;
    });

    // Bottom stacked decision-level fused bar
    const yF = 176;
    const ov = fusion && fusion.overall_risk_score !== null ? Number(fusion.overall_risk_score) : null;
    body += `
      <line x1="12" y1="164" x2="${W - 10}" y2="164" stroke="#e5e5ea" stroke-width="1" />
      <text x="${left - 8}" y="${yF + 15}" text-anchor="end" font-size="11" font-weight="700" fill="#1d1d1f">Fused Overall</text>
      <rect x="${left}" y="${yF + 2}" width="${barW}" height="20" rx="4" fill="#f2f2f7" />
    `;
    let curX = left;
    items.forEach((it) => {
      if (!it.completed || it.risk_score === null) return;
      const segW = (Math.max(0, Number(it.weighted_contribution)) / 100) * barW;
      const col = STATION_COLORS[it.task_name] || "#007aff";
      body += `<rect x="${curX.toFixed(1)}" y="${yF + 2}" width="${Math.max(0, segW).toFixed(1)}" height="20" fill="${col}" />`;
      curX += segW;
    });
    if (ov !== null) {
      const ovCol = bandHexLight(fusion.overall_risk_band);
      body += `
        <line x1="${curX.toFixed(1)}" y1="${yF - 1}" x2="${curX.toFixed(1)}" y2="${yF + 25}" stroke="#1d1d1f" stroke-width="2" />
        <text x="${right + 8}" y="${yF + 16}" font-size="11.5" font-weight="700" fill="${ovCol}">${ov.toFixed(1)}% · ${escapeHtml(fusion.overall_risk_band)}</text>
      `;
    } else {
      body += `<text x="${right + 8}" y="${yF + 16}" font-size="10.5" fill="#8e8e93">Incomplete</text>`;
    }

    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Weighted decision-level fusion contribution breakdown">${body}</svg>`;
  }

  function findNearestIdx(ts, targetT) {
    let lo = 0;
    let hi = ts.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (ts[mid] < targetT) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(ts[lo - 1] - targetT) < Math.abs(ts[lo] - targetT)) {
      return lo - 1;
    }
    return lo;
  }

  function buildStationSignalSvg(taskName, st, viewOpt = null) {
    const W = 420;
    const H = 166;
    const pL = 42;
    const pR = 14;
    const pT = 16;
    const pB = 26;
    const pw = W - pL - pR;
    const ph = H - pT - pB;

    const series = (st && st.series) || {};
    const ts = Array.isArray(series.t_s) ? series.t_s : [];
    const th = (st && st.thresholds) || {};

    if (!st || !st.completed || ts.length < 2) {
      return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHtml(TASK_LABELS[taskName])} chart">
        <line x1="${pL}" y1="${pT}" x2="${pL}" y2="${pT + ph}" stroke="#d1d1d6" stroke-width="1" />
        <line x1="${pL}" y1="${pT + ph}" x2="${pL + pw}" y2="${pT + ph}" stroke="#d1d1d6" stroke-width="1" />
        <text x="${(pL + pw / 2).toFixed(1)}" y="${(pT + ph / 2 + 4).toFixed(1)}" text-anchor="middle" font-size="11.5" fill="#8e8e93">${st && st.completed ? "Summary score loaded (no waveform series saved)" : "Station pending: run screening to plot signal"}</text>
      </svg>`;
    }

    const fullMin = ts[0];
    const fullMax = Math.max(fullMin + 0.5, ts[ts.length - 1]);
    const t0 = viewOpt && viewOpt.t0 !== undefined ? Math.max(fullMin, viewOpt.t0) : fullMin;
    const t1 = viewOpt && viewOpt.t1 !== undefined ? Math.min(fullMax, Math.max(t0 + 0.25, viewOpt.t1)) : fullMax;
    const tSpan = Math.max(0.25, t1 - t0);
    const xMap = (t) => pL + ((t - t0) / tSpan) * pw;
    const clipId = `cp-sum-${taskName}`;

    // Slice visible index window [iStart..iEnd] including 1 neighbor on each side for crisp edge clipping
    let iStart = Math.max(0, findNearestIdx(ts, t0) - 1);
    let iEnd = Math.min(ts.length - 1, findNearestIdx(ts, t1) + 1);
    if (iEnd <= iStart) {
      iStart = 0;
      iEnd = ts.length - 1;
    }

    const axesFrame = (yTicks, yLabel) => {
      const tMid = 0.5 * (t0 + t1);
      const isZoomed = tSpan < (fullMax - fullMin) * 0.98;
      let s = `
        <defs><clipPath id="${clipId}"><rect x="${pL}" y="${pT}" width="${pw}" height="${ph}" /></clipPath></defs>
        <line x1="${pL}" y1="${pT}" x2="${pL}" y2="${pT + ph}" stroke="#8e8e93" stroke-width="1" />
        <line x1="${pL}" y1="${pT + ph}" x2="${pL + pw}" y2="${pT + ph}" stroke="#8e8e93" stroke-width="1" />
        <text x="${pL}" y="${H - 6}" font-size="9.2" fill="#6e6e73">${t0.toFixed(1)} s</text>
        <text x="${(pL + pw / 2).toFixed(1)}" y="${H - 6}" text-anchor="middle" font-size="9.2" fill="#6e6e73">${tMid.toFixed(1)} s${isZoomed ? " (zoomed)" : ""}</text>
        <text x="${pL + pw}" y="${H - 6}" text-anchor="end" font-size="9.2" fill="#6e6e73">${t1.toFixed(1)} s</text>
        <text x="6" y="11" font-size="9.2" font-weight="600" fill="#6e6e73">${escapeHtml(yLabel)}</text>
      `;
      yTicks.forEach(([, yPos, lbl]) => {
        s += `<line x1="${pL}" y1="${yPos.toFixed(1)}" x2="${pL + pw}" y2="${yPos.toFixed(1)}" stroke="#f0f0f5" stroke-width="1" />`;
        s += `<text x="${pL - 5}" y="${(yPos + 3).toFixed(1)}" text-anchor="end" font-size="9" fill="#6e6e73">${lbl}</text>`;
      });
      return s;
    };

    const buildHoverOverlay = (yValArr, yMapFn, fmtFn, dotCol) => {
      if (!viewOpt || viewOpt.hoverT === null || viewOpt.hoverT === undefined) return "";
      const hT = Math.max(t0, Math.min(t1, viewOpt.hoverT));
      const idx = findNearestIdx(ts, hT);
      const tCur = ts[idx];
      const vCur = Number(yValArr[idx] ?? 0);
      const cx = xMap(tCur);
      const cy = yMapFn(vCur);
      const label = `${tCur.toFixed(2)}s · ${fmtFn(vCur, idx)}`;
      const boxW = Math.max(108, label.length * 5.6 + 14);
      const bx = cx + boxW + 10 > pL + pw ? Math.max(pL + 2, cx - boxW - 8) : cx + 8;
      const by = Math.max(pT + 2, Math.min(pT + ph - 22, cy - 11));
      return `
        <line x1="${cx.toFixed(1)}" y1="${pT}" x2="${cx.toFixed(1)}" y2="${pT + ph}" stroke="#1d1d1f" stroke-width="0.9" stroke-dasharray="2 2" opacity="0.65" />
        <circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="3.6" fill="${dotCol}" stroke="#ffffff" stroke-width="1.4" />
        <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${boxW.toFixed(1)}" height="19" rx="5" fill="#1d1d1f" fill-opacity="0.90" />
        <text x="${(bx + 7).toFixed(1)}" y="${(by + 13).toFixed(1)}" font-size="9.2" font-weight="600" fill="#ffffff">${escapeHtml(label)}</text>
      `;
    };

    if (taskName === "gaze") {
      const ys = Array.isArray(series.yaw_deg) ? series.yaw_deg : [];
      const onScr = Array.isArray(series.on_screen) ? series.on_screen : [];
      const bound = Number(th.yaw_bound_deg || 15);
      const yLim = Math.max(30, Math.ceil((Math.max(bound + 8, ...ys.map((v) => Math.abs(v))) / 5)) * 5);
      const yMap = (v) => pT + ((yLim - Math.max(-yLim, Math.min(yLim, v))) / (2 * yLim)) * ph;

      let content = axesFrame(
        [
          [yLim, yMap(yLim), `+${yLim}°`],
          [0, yMap(0), "0°"],
          [-yLim, yMap(-yLim), `-${yLim}°`],
        ],
        "Head Yaw (deg)"
      );
      const yTopB = yMap(bound);
      const yBotB = yMap(-bound);
      let inner = `
        <rect x="${pL}" y="${yTopB.toFixed(1)}" width="${pw}" height="${Math.max(2, yBotB - yTopB).toFixed(1)}" fill="#30d158" fill-opacity="0.10" />
        <line x1="${pL}" y1="${yTopB.toFixed(1)}" x2="${pL + pw}" y2="${yTopB.toFixed(1)}" stroke="#1e7e34" stroke-width="0.9" stroke-dasharray="3 3" />
        <line x1="${pL}" y1="${yBotB.toFixed(1)}" x2="${pL + pw}" y2="${yBotB.toFixed(1)}" stroke="#1e7e34" stroke-width="0.9" stroke-dasharray="3 3" />
      `;
      for (let i = iStart; i < iEnd; i++) {
        if (onScr[i] === 0) {
          const x0 = xMap(ts[i]);
          const x1 = xMap(ts[i + 1]);
          inner += `<rect x="${x0.toFixed(1)}" y="${pT}" width="${Math.max(1.5, x1 - x0).toFixed(1)}" height="${ph}" fill="#ff453a" fill-opacity="0.12" />`;
        }
      }
      const pts = [];
      for (let i = iStart; i <= iEnd; i++) {
        pts.push(`${xMap(ts[i]).toFixed(1)},${yMap(ys[i] ?? 0).toFixed(1)}`);
      }
      inner += `<polyline points="${pts.join(" ")}" fill="none" stroke="#1d1d1f" stroke-width="1.7" stroke-linejoin="round" />`;
      content += `<g clip-path="url(#${clipId})">${inner}</g>`;
      content += `<text x="${pL + pw - 2}" y="${(yTopB - 3).toFixed(1)}" text-anchor="end" font-size="8.8" fill="#1e7e34" font-weight="600">±${bound.toFixed(0)}° target band</text>`;
      content += buildHoverOverlay(
        ys,
        yMap,
        (v, idx) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}° (${onScr[idx] === 0 ? "OFF" : "ON"})`,
        "#1d1d1f"
      );
      return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="1A Eye Gaze yaw timeline">${content}</svg>`;
    }

    if (taskName === "stimming") {
      const ys = Array.isArray(series.periodicity_ratio) ? series.periodicity_ratio : [];
      const thr = Number(th.periodicity_threshold || 0.45);
      const yMap = (v) => pT + (1 - Math.max(0, Math.min(1, v))) * ph;
      let content = axesFrame(
        [
          [1, yMap(1), "1.0"],
          [0.5, yMap(0.5), "0.5"],
          [0, yMap(0), "0.0"],
        ],
        "1.5-6 Hz Periodicity"
      );
      const yThr = yMap(thr);
      let inner = `
        <rect x="${pL}" y="${pT}" width="${pw}" height="${Math.max(0, yThr - pT).toFixed(1)}" fill="#ff9f0a" fill-opacity="0.08" />
        <line x1="${pL}" y1="${yThr.toFixed(1)}" x2="${pL + pw}" y2="${yThr.toFixed(1)}" stroke="#b25e00" stroke-width="1" stroke-dasharray="3 3" />
      `;
      const pts = [];
      for (let i = iStart; i <= iEnd; i++) {
        pts.push(`${xMap(ts[i]).toFixed(1)},${yMap(ys[i] ?? 0).toFixed(1)}`);
      }
      const area = `${xMap(ts[iStart]).toFixed(1)},${(pT + ph).toFixed(1)} ${pts.join(" ")} ${xMap(ts[iEnd]).toFixed(1)},${(pT + ph).toFixed(1)}`;
      inner += `<polygon points="${area}" fill="#5856d6" fill-opacity="0.14" />`;
      inner += `<polyline points="${pts.join(" ")}" fill="none" stroke="#5856d6" stroke-width="1.8" stroke-linejoin="round" />`;
      for (let i = iStart; i <= iEnd; i++) {
        if ((ys[i] ?? 0) >= thr) {
          inner += `<circle cx="${xMap(ts[i]).toFixed(1)}" cy="${yMap(ys[i]).toFixed(1)}" r="2.8" fill="#c92a2a" />`;
        }
      }
      content += `<g clip-path="url(#${clipId})">${inner}</g>`;
      content += `<text x="${pL + pw - 2}" y="${(yThr - 3).toFixed(1)}" text-anchor="end" font-size="8.8" fill="#b25e00" font-weight="600">Episode thresh (${thr.toFixed(2)})</text>`;
      content += buildHoverOverlay(
        ys,
        yMap,
        (v) => `Ratio ${v.toFixed(2)}${v >= thr ? " (HIT)" : ""}`,
        "#5856d6"
      );
      return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="1B Movement periodicity waveform">${content}</svg>`;
    }

    if (taskName === "audio") {
      const ys = Array.isArray(series.rms) ? series.rms : [];
      const vadThr = Number(th.vad_threshold_rms || 0.0125);
      const cues = Array.isArray(th.cue_times_s) ? th.cue_times_s : [];
      const yMax = Math.max(vadThr * 1.8, 0.03, ...ys) * 1.12;
      const yMap = (v) => pT + (1 - Math.max(0, Math.min(yMax, v)) / yMax) * ph;
      let content = axesFrame(
        [
          [yMax, yMap(yMax), yMax.toFixed(2)],
          [yMax / 2, yMap(yMax / 2), (yMax / 2).toFixed(2)],
          [0, yMap(0), "0.00"],
        ],
        "Mic RMS Envelope"
      );
      let inner = "";
      cues.forEach((ct, idx) => {
        if (ct >= t0 && ct <= t1) {
          const cx = xMap(ct);
          inner += `<line x1="${cx.toFixed(1)}" y1="${pT}" x2="${cx.toFixed(1)}" y2="${pT + ph}" stroke="#007aff" stroke-width="1.1" stroke-dasharray="3 2" />`;
          inner += `<text x="${(cx + 3).toFixed(1)}" y="${pT + 10}" font-size="8.8" font-weight="700" fill="#007aff">C${idx + 1}</text>`;
        }
      });
      const yVad = yMap(vadThr);
      inner += `<line x1="${pL}" y1="${yVad.toFixed(1)}" x2="${pL + pw}" y2="${yVad.toFixed(1)}" stroke="#b25e00" stroke-width="1" stroke-dasharray="3 3" />`;
      const pts = [];
      for (let i = iStart; i <= iEnd; i++) {
        pts.push(`${xMap(ts[i]).toFixed(1)},${yMap(ys[i] ?? 0).toFixed(1)}`);
      }
      const area = `${xMap(ts[iStart]).toFixed(1)},${(pT + ph).toFixed(1)} ${pts.join(" ")} ${xMap(ts[iEnd]).toFixed(1)},${(pT + ph).toFixed(1)}`;
      inner += `<polygon points="${area}" fill="#af52de" fill-opacity="0.18" />`;
      inner += `<polyline points="${pts.join(" ")}" fill="none" stroke="#8944ab" stroke-width="1.6" stroke-linejoin="round" />`;
      content += `<g clip-path="url(#${clipId})">${inner}</g>`;
      content += `<text x="${pL + pw - 2}" y="${(yVad - 3).toFixed(1)}" text-anchor="end" font-size="8.8" fill="#b25e00" font-weight="600">VAD (${vadThr.toFixed(3)})</text>`;
      content += buildHoverOverlay(
        ys,
        yMap,
        (v) => `RMS ${v.toFixed(4)}${v >= vadThr ? " (>VAD)" : ""}`,
        "#8944ab"
      );
      return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="2 Child Audio RMS envelope">${content}</svg>`;
    }

    // Station 3 Balance Beam: lateral_sway_norm oscillogram
    const ys = Array.isArray(series.lateral_sway_norm) ? series.lateral_sway_norm : [];
    const bound = Number(th.sway_bound_norm || 0.22);
    const yLim = Math.max(0.35, bound * 1.4, ...ys.map((v) => Math.abs(v))) * 1.1;
    const yMap = (v) => pT + ((yLim - Math.max(-yLim, Math.min(yLim, v))) / (2 * yLim)) * ph;
    let content = axesFrame(
      [
        [yLim, yMap(yLim), `+${yLim.toFixed(2)}`],
        [0, yMap(0), "0.00"],
        [-yLim, yMap(-yLim), `-${yLim.toFixed(2)}`],
      ],
      "Lateral Hip Sway"
    );
    const yTopB = yMap(bound);
    const yBotB = yMap(-bound);
    let inner = `
      <rect x="${pL}" y="${yTopB.toFixed(1)}" width="${pw}" height="${Math.max(2, yBotB - yTopB).toFixed(1)}" fill="#30d158" fill-opacity="0.09" />
      <line x1="${pL}" y1="${yTopB.toFixed(1)}" x2="${pL + pw}" y2="${yTopB.toFixed(1)}" stroke="#1e7e34" stroke-width="0.9" stroke-dasharray="3 3" />
      <line x1="${pL}" y1="${yBotB.toFixed(1)}" x2="${pL + pw}" y2="${yBotB.toFixed(1)}" stroke="#1e7e34" stroke-width="0.9" stroke-dasharray="3 3" />
      <line x1="${pL}" y1="${yMap(0).toFixed(1)}" x2="${pL + pw}" y2="${yMap(0).toFixed(1)}" stroke="#c7c7cc" stroke-width="0.8" />
    `;
    const pts = [];
    for (let i = iStart; i <= iEnd; i++) {
      pts.push(`${xMap(ts[i]).toFixed(1)},${yMap(ys[i] ?? 0).toFixed(1)}`);
    }
    inner += `<polyline points="${pts.join(" ")}" fill="none" stroke="#0a84ff" stroke-width="1.7" stroke-linejoin="round" />`;
    content += `<g clip-path="url(#${clipId})">${inner}</g>`;
    content += `<text x="${pL + pw - 2}" y="${(yTopB - 3).toFixed(1)}" text-anchor="end" font-size="8.8" fill="#1e7e34" font-weight="600">±${bound.toFixed(2)} stability band</text>`;
    content += buildHoverOverlay(
      ys,
      yMap,
      (v) => `Sway ${v >= 0 ? "+" : ""}${v.toFixed(3)}`,
      "#0a84ff"
    );
    return `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="3 Balance Beam sway oscillogram">${content}</svg>`;
  }

  function redrawSingleSummaryChart(taskName) {
    if (!cachedAnalytics || !cachedAnalytics.stations) return;
    const host = document.querySelector(`.sg-svg-host[data-chart-task="${taskName}"]`);
    if (!host) return;
    const st = cachedAnalytics.stations[taskName];
    host.innerHTML = buildStationSignalSvg(taskName, st, chartViews[taskName] || null);
  }

  function zoomSummaryChart(taskName, factor, pivotFrac = 0.5) {
    const v = chartViews[taskName];
    if (!v) return;
    const fullSpan = Math.max(0.5, v.tMax - v.tMin);
    const curSpan = v.t1 - v.t0;
    const newSpan = Math.max(Math.min(0.6, fullSpan), Math.min(fullSpan, curSpan * factor));
    const pivotT = v.t0 + pivotFrac * curSpan;
    let nt0 = pivotT - pivotFrac * newSpan;
    let nt1 = nt0 + newSpan;
    if (nt0 < v.tMin) {
      nt0 = v.tMin;
      nt1 = nt0 + newSpan;
    }
    if (nt1 > v.tMax) {
      nt1 = v.tMax;
      nt0 = Math.max(v.tMin, nt1 - newSpan);
    }
    v.t0 = nt0;
    v.t1 = nt1;
    redrawSingleSummaryChart(taskName);
  }

  function resetSummaryChart(taskName) {
    const v = chartViews[taskName];
    if (!v) return;
    v.t0 = v.tMin;
    v.t1 = v.tMax;
    v.hoverT = null;
    redrawSingleSummaryChart(taskName);
  }

  function bindInteractiveSummaryCharts() {
    document.querySelectorAll(".sg-svg-host[data-chart-task]").forEach((host) => {
      const taskName = host.dataset.chartTask;
      const v = chartViews[taskName];
      if (!v) return;
      host.classList.add("is-interactive");

      const fracFromClientX = (clientX) => {
        const rect = host.getBoundingClientRect();
        if (rect.width <= 0) return 0.5;
        // Account for plot area pL=42..406 out of viewBox width 420
        const rel = (clientX - rect.left) / rect.width;
        return Math.max(0, Math.min(1, (rel - 42 / 420) / (364 / 420)));
      };

      host.addEventListener(
        "wheel",
        (e) => {
          e.preventDefault();
          const factor = e.deltaY < 0 ? 0.72 : 1.38;
          zoomSummaryChart(taskName, factor, fracFromClientX(e.clientX));
        },
        { passive: false }
      );

      let dragging = false;
      let dragStartX = 0;
      let dragT0 = 0;
      let dragT1 = 0;
      let rafPending = false;

      host.addEventListener("pointerdown", (e) => {
        if (e.button !== 0) return;
        dragging = true;
        dragStartX = e.clientX;
        dragT0 = v.t0;
        dragT1 = v.t1;
        v.hoverT = null;
        host.classList.add("is-dragging");
        if (host.setPointerCapture) host.setPointerCapture(e.pointerId);
      });

      host.addEventListener("pointermove", (e) => {
        if (dragging) {
          const rect = host.getBoundingClientRect();
          const plotPx = Math.max(40, rect.width * (364 / 420));
          const span = dragT1 - dragT0;
          const dt = -((e.clientX - dragStartX) / plotPx) * span;
          let nt0 = dragT0 + dt;
          let nt1 = dragT1 + dt;
          if (nt0 < v.tMin) {
            nt0 = v.tMin;
            nt1 = nt0 + span;
          }
          if (nt1 > v.tMax) {
            nt1 = v.tMax;
            nt0 = Math.max(v.tMin, nt1 - span);
          }
          v.t0 = nt0;
          v.t1 = nt1;
        } else {
          const f = fracFromClientX(e.clientX);
          v.hoverT = v.t0 + f * (v.t1 - v.t0);
        }
        if (!rafPending) {
          rafPending = true;
          requestAnimationFrame(() => {
            rafPending = false;
            redrawSingleSummaryChart(taskName);
          });
        }
      });

      const endDrag = () => {
        if (!dragging) return;
        dragging = false;
        host.classList.remove("is-dragging");
      };
      host.addEventListener("pointerup", endDrag);
      host.addEventListener("pointercancel", endDrag);
      host.addEventListener("pointerleave", () => {
        endDrag();
        if (v.hoverT !== null) {
          v.hoverT = null;
          redrawSingleSummaryChart(taskName);
        }
      });
      host.addEventListener("dblclick", () => resetSummaryChart(taskName));
    });

    document.querySelectorAll("[data-chart-action]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const t = btn.dataset.chartTask;
        const act = btn.dataset.chartAction;
        if (act === "in") zoomSummaryChart(t, 0.65, 0.5);
        else if (act === "out") zoomSummaryChart(t, 1.5, 0.5);
        else if (act === "reset") resetSummaryChart(t);
      });
    });
  }

  // --- REAL-TIME SCROLLING INTERACTIVE LIVE GRAPH (ON LIVE CAMERA STAGE) ---
  function resetLiveTrace(stepName) {
    liveTraceStep = stepName;
    liveTraceStartMs = performance.now();
    liveTracePoints = [];
    liveTraceCues = [];
    liveTraceLastCueCount = 0;
    liveGraphFollow = true;
    liveGraphHoverT = null;
    updateLiveFollowBtn();
  }

  function updateLiveFollowBtn() {
    const b = $("btnLgFollow");
    if (b) b.classList.toggle("is-active", liveGraphFollow);
  }

  function pushLiveGraphSample(state) {
    const step = state.active_step;
    if (!step || step === "report") return;
    if (step !== liveTraceStep) {
      resetLiveTrace(step);
    }
    const t = Number(((performance.now() - liveTraceStartMs) / 1000).toFixed(2));
    if (liveTracePoints.length && t <= liveTracePoints[liveTracePoints.length - 1].t) return;

    let val = null;
    let flag = 1;
    if (step === "gaze") {
      const gl = state.gaze_live || {};
      if (gl.yaw_deg !== null && gl.yaw_deg !== undefined) {
        val = Number(gl.yaw_deg);
        flag = gl.status === "on_screen" ? 1 : 0;
      }
    } else if (step === "audio") {
      if (state.phase === "audio_recording" && state.audio) {
        val = Number(state.audio.rms || 0);
        const c = Number(state.audio.cues_done || 0);
        if (c > liveTraceLastCueCount) {
          liveTraceLastCueCount = c;
          liveTraceCues.push({ t, label: `C${c}` });
        }
      } else if (state.mic_monitor && state.mic_monitor.active) {
        val = Number(state.mic_monitor.rms || 0);
        liveTraceLastCueCount = 0;
      }
    } else if (step === "stimming") {
      const sp = state.speedometer || {};
      if (sp.score !== null && sp.score !== undefined) val = Number(sp.score);
    } else if (step === "balance") {
      const sp = state.speedometer || {};
      if (sp.score !== null && sp.score !== undefined) val = Number(sp.score);
    }

    if (val === null || Number.isNaN(val)) return;
    liveTracePoints.push({ t, v: val, flag });
    // Keep last 45 seconds (~450 points @ 10 Hz) so operator can drag back smoothly
    const cutoff = t - 45.0;
    while (liveTracePoints.length > 480 || (liveTracePoints.length > 2 && liveTracePoints[0].t < cutoff)) {
      liveTracePoints.shift();
    }
    liveTraceCues = liveTraceCues.filter((c) => c.t >= cutoff);
  }

  function renderLiveGraph() {
    const host = $("liveGraphHost");
    const titleEl = $("liveGraphTitle");
    const valEl = $("liveGraphVal");
    if (!host || !liveGraphOpen) return;

    const W = 540;
    const H = 132;
    const pL = 42;
    const pR = 14;
    const pT = 14;
    const pB = 22;
    const pw = W - pL - pR;
    const ph = H - pT - pB;

    const step = liveTraceStep || (appState ? appState.active_step : "gaze");
    const titles = {
      gaze: "1A Eye Gaze · Live Head Yaw (deg)",
      stimming: "1B Movement · Live Activity Risk (%)",
      audio: "2 Child Audio · Live Mic RMS Envelope",
      balance: "3 Balance Beam · Live Instability Risk (%)",
    };
    if (titleEl) titleEl.textContent = titles[step] || "Live Signal";

    if (liveTracePoints.length < 2) {
      if (valEl) valEl.textContent = "Waiting for signal...";
      host.innerHTML = `<svg viewBox="0 0 ${W} ${H}"><line x1="${pL}" y1="${pT}" x2="${pL}" y2="${pT + ph}" stroke="rgba(255,255,255,0.28)" /><line x1="${pL}" y1="${pT + ph}" x2="${pL + pw}" y2="${pT + ph}" stroke="rgba(255,255,255,0.28)" /><text x="${(pL + pw / 2).toFixed(1)}" y="${(pT + ph / 2 + 4).toFixed(1)}" text-anchor="middle" font-size="11" fill="rgba(255,255,255,0.6)">Collecting live sensor trace...</text></svg>`;
      return;
    }

    const latest = liveTracePoints[liveTracePoints.length - 1];
    const earliest = liveTracePoints[0];
    if (liveGraphFollow) {
      liveGraphViewEnd = latest.t;
    } else {
      liveGraphViewEnd = Math.max(earliest.t + 1.0, Math.min(latest.t, liveGraphViewEnd));
    }
    const t1 = liveGraphViewEnd;
    const t0 = t1 - liveGraphWindowS;
    const xMap = (t) => pL + ((t - t0) / liveGraphWindowS) * pw;

    let yMin = 0;
    let yMax = 100;
    let strokeCol = "#30d158";
    let bandHtml = "";
    let fmtLive = (v) => `${v.toFixed(1)}%`;

    if (step === "gaze") {
      const bound = Number((appState && appState.settings && appState.settings.target_calib_deg) || 15);
      yMin = -35;
      yMax = 35;
      strokeCol = "#ffffff";
      fmtLive = (v) => `${v >= 0 ? "+" : ""}${v.toFixed(1)}°`;
      const yMapG = (v) => pT + ((yMax - Math.max(yMin, Math.min(yMax, v))) / (yMax - yMin)) * ph;
      const yt = yMapG(bound);
      const yb = yMapG(-bound);
      bandHtml = `
        <rect x="${pL}" y="${yt.toFixed(1)}" width="${pw}" height="${Math.max(2, yb - yt).toFixed(1)}" fill="#30d158" fill-opacity="0.14" />
        <line x1="${pL}" y1="${yt.toFixed(1)}" x2="${pL + pw}" y2="${yt.toFixed(1)}" stroke="#30d158" stroke-width="0.9" stroke-dasharray="3 3" opacity="0.8" />
        <line x1="${pL}" y1="${yb.toFixed(1)}" x2="${pL + pw}" y2="${yb.toFixed(1)}" stroke="#30d158" stroke-width="0.9" stroke-dasharray="3 3" opacity="0.8" />
      `;
    } else if (step === "audio") {
      const peakRms = Math.max(0.03, ...liveTracePoints.map((p) => p.v));
      yMin = 0;
      yMax = peakRms * 1.15;
      strokeCol = "#bf5af2";
      fmtLive = (v) => `RMS ${v.toFixed(4)}`;
      const yVad = pT + (1 - Math.min(yMax, 0.0125) / yMax) * ph;
      bandHtml = `<line x1="${pL}" y1="${yVad.toFixed(1)}" x2="${pL + pw}" y2="${yVad.toFixed(1)}" stroke="#ff9f0a" stroke-width="1" stroke-dasharray="3 3" />`;
      liveTraceCues.forEach((c) => {
        if (c.t >= t0 && c.t <= t1) {
          const cx = xMap(c.t);
          bandHtml += `<line x1="${cx.toFixed(1)}" y1="${pT}" x2="${cx.toFixed(1)}" y2="${pT + ph}" stroke="#0a84ff" stroke-width="1.2" stroke-dasharray="3 2" />`;
          bandHtml += `<text x="${(cx + 3).toFixed(1)}" y="${pT + 10}" font-size="9" font-weight="700" fill="#64d2ff">${c.label}</text>`;
        }
      });
    } else {
      yMin = 0;
      yMax = 100;
      strokeCol = step === "balance" ? "#64d2ff" : "#5e5ce6";
      const yLow = pT + (1 - 0.33) * ph;
      const yHigh = pT + (1 - 0.66) * ph;
      bandHtml = `
        <line x1="${pL}" y1="${yLow.toFixed(1)}" x2="${pL + pw}" y2="${yLow.toFixed(1)}" stroke="#30d158" stroke-width="0.9" stroke-dasharray="3 3" opacity="0.7" />
        <line x1="${pL}" y1="${yHigh.toFixed(1)}" x2="${pL + pw}" y2="${yHigh.toFixed(1)}" stroke="#ff453a" stroke-width="0.9" stroke-dasharray="3 3" opacity="0.7" />
      `;
    }

    if (valEl) valEl.textContent = fmtLive(latest.v);
    const yMap = (v) => pT + ((yMax - Math.max(yMin, Math.min(yMax, v))) / Math.max(1e-6, yMax - yMin)) * ph;
    const yMid = 0.5 * (yMin + yMax);
    const fmtAxisY = (v) => (step === "audio" ? v.toFixed(2) : step === "gaze" ? `${v > 0 ? "+" : ""}${Math.round(v)}°` : `${Math.round(v)}%`);

    const vis = liveTracePoints.filter((p) => p.t >= t0 - 0.4 && p.t <= t1 + 0.4);
    const pts = vis.map((p) => `${xMap(p.t).toFixed(1)},${yMap(p.v).toFixed(1)}`).join(" ");
    const area =
      vis.length >= 2 && step !== "gaze"
        ? `<polygon points="${xMap(vis[0].t).toFixed(1)},${(pT + ph).toFixed(1)} ${pts} ${xMap(vis[vis.length - 1].t).toFixed(1)},${(pT + ph).toFixed(1)}" fill="${strokeCol}" fill-opacity="0.18" />`
        : "";

    let hoverHtml = "";
    if (liveGraphHoverT !== null && vis.length) {
      const tsArr = liveTracePoints.map((p) => p.t);
      const idx = findNearestIdx(tsArr, liveGraphHoverT);
      const ptH = liveTracePoints[idx];
      if (ptH && ptH.t >= t0 && ptH.t <= t1) {
        const hx = xMap(ptH.t);
        const hy = yMap(ptH.v);
        const hTxt = `${(ptH.t - latest.t).toFixed(1)}s · ${fmtLive(ptH.v)}`;
        const bw = Math.max(96, hTxt.length * 5.7 + 14);
        const bx = hx + bw + 8 > pL + pw ? Math.max(pL + 2, hx - bw - 8) : hx + 8;
        const by = Math.max(pT + 2, Math.min(pT + ph - 20, hy - 10));
        hoverHtml = `
          <line x1="${hx.toFixed(1)}" y1="${pT}" x2="${hx.toFixed(1)}" y2="${pT + ph}" stroke="#ffffff" stroke-width="0.9" stroke-dasharray="2 2" opacity="0.6" />
          <circle cx="${hx.toFixed(1)}" cy="${hy.toFixed(1)}" r="3.6" fill="${strokeCol}" stroke="#ffffff" stroke-width="1.4" />
          <rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${bw.toFixed(1)}" height="18" rx="5" fill="#1c1c1e" stroke="rgba(255,255,255,0.28)" stroke-width="0.8" />
          <text x="${(bx + 7).toFixed(1)}" y="${(by + 12.5).toFixed(1)}" font-size="9.2" font-weight="700" fill="#ffffff">${escapeHtml(hTxt)}</text>
        `;
      }
    }

    const relLeft = (t0 - latest.t).toFixed(1);
    const relRight = liveGraphFollow ? "Now" : `${(t1 - latest.t).toFixed(1)}s`;
    host.innerHTML = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Live signal graph">
      <defs><clipPath id="cp-live-osc"><rect x="${pL}" y="${pT}" width="${pw}" height="${ph}" /></clipPath></defs>
      <line x1="${pL}" y1="${pT}" x2="${pL}" y2="${pT + ph}" stroke="rgba(255,255,255,0.32)" stroke-width="1" />
      <line x1="${pL}" y1="${pT + ph}" x2="${pL + pw}" y2="${pT + ph}" stroke="rgba(255,255,255,0.32)" stroke-width="1" />
      <line x1="${pL}" y1="${yMap(yMid).toFixed(1)}" x2="${pL + pw}" y2="${yMap(yMid).toFixed(1)}" stroke="rgba(255,255,255,0.10)" stroke-width="1" />
      <text x="${pL - 5}" y="${(pT + 4).toFixed(1)}" text-anchor="end" font-size="8.8" fill="rgba(255,255,255,0.65)">${fmtAxisY(yMax)}</text>
      <text x="${pL - 5}" y="${(yMap(yMid) + 3).toFixed(1)}" text-anchor="end" font-size="8.8" fill="rgba(255,255,255,0.65)">${fmtAxisY(yMid)}</text>
      <text x="${pL - 5}" y="${(pT + ph + 3).toFixed(1)}" text-anchor="end" font-size="8.8" fill="rgba(255,255,255,0.65)">${fmtAxisY(yMin)}</text>
      <text x="${pL}" y="${H - 5}" font-size="9" fill="rgba(255,255,255,0.6)">${relLeft}s</text>
      <text x="${(pL + pw / 2).toFixed(1)}" y="${H - 5}" text-anchor="middle" font-size="9" fill="rgba(255,255,255,0.55)">Window: ${liveGraphWindowS.toFixed(1)}s</text>
      <text x="${pL + pw}" y="${H - 5}" text-anchor="end" font-size="9" font-weight="700" fill="${liveGraphFollow ? "#30d158" : "#ffd080"}">${relRight}</text>
      <g clip-path="url(#cp-live-osc)">
        ${bandHtml}
        ${area}
        ${pts ? `<polyline points="${pts}" fill="none" stroke="${strokeCol}" stroke-width="1.9" stroke-linejoin="round" />` : ""}
      </g>
      ${hoverHtml}
    </svg>`;
  }

  function formatStationMetricsLine(taskName, st) {
    const m = (st && st.metrics) || {};
    if (!st || !st.completed) return "Not completed yet";
    if (taskName === "gaze") {
      const onPct = m.social_gaze_ratio !== undefined ? `${(Number(m.social_gaze_ratio) * 100).toFixed(1)}%` : "N/A";
      const calExtra =
        m.calib_model === "affine_2d" && m.calib_err_x_pct !== undefined && m.calib_err_y_pct !== undefined
          ? ` · 5-pt 2D Affine (X ${Number(m.calib_err_x_pct).toFixed(1)}% / Y ${Number(m.calib_err_y_pct).toFixed(1)}%)`
          : m.calib_model === "affine_x_pitch_y" && m.calib_err_x_pct !== undefined
          ? ` · 5-pt Affine X (${Number(m.calib_err_x_pct).toFixed(1)}%) + Pitch Y`
          : m.calib_model === "affine_2d" && m.calib_reproj_err_pct !== undefined
          ? ` · 5-pt 2D Affine (Err ${Number(m.calib_reproj_err_pct).toFixed(1)}%)`
          : m.vertical_verified && m.calib_rms_deg !== undefined
          ? ` · 5-pt 2D (RMS ${Number(m.calib_rms_deg).toFixed(1)}°)`
          : "";
      return `On-Screen: ${onPct} · Aversions: ${m.aversion_count ?? 0} · Longest Fix: ${Number(m.longest_fixation_s || 0).toFixed(2)} s${calExtra}`;
    }
    if (taskName === "stimming") {
      return `Dominant Freq: ${Number(m.dominant_freq_hz || 0).toFixed(2)} Hz · Episodes: ${m.episode_count ?? 0} · Stimming: ${(Number(m.stimming_ratio || 0) * 100).toFixed(1)}%`;
    }
    if (taskName === "audio") {
      const cues = m.cue_count ? `${m.responded_count ?? 0}/${m.cue_count} cues` : "Replay";
      return `${cues} · Noise RMS: ${Number(m.noise_floor_rms || 0).toFixed(4)} · VAD Prob: ${Number(m.max_speech_prob || 0).toFixed(2)} · F0 IQR: ${Number(m.f0_iqr_hz || 0).toFixed(1)} Hz`;
    }
    const dualTxt =
      m.dual_camera_active && m.cam1_risk_score !== undefined && m.cam2_risk_score !== undefined
        ? ` · Dual Cam 1: ${Number(m.cam1_risk_score).toFixed(1)}% / Cam 2: ${Number(m.cam2_risk_score).toFixed(1)}%`
        : "";
    return `Sway Std: ${Number(m.sway_std_norm || 0).toFixed(3)} · Tilt: ${Number(m.mean_shoulder_tilt_deg || 0).toFixed(1)}° · Step-Offs: ${m.step_off_count ?? 0}${dualTxt}`;
  }

  function renderAnalyticsCharts(analytics) {
    if (!analytics) return;
    cachedAnalytics = analytics;
    const fusion = analytics.fusion || {};
    const formulaEl = $("sumFusionFormula");
    if (formulaEl) formulaEl.textContent = fusion.formula_text || "";

    const radarBox = $("sumRadarBox");
    if (radarBox) radarBox.innerHTML = buildFusionRadarSvg(fusion);

    const contribBox = $("sumContribBox");
    if (contribBox) contribBox.innerHTML = buildFusionContribSvg(fusion);

    const grid = $("sumStationsGrid");
    if (grid && analytics.stations) {
      grid.innerHTML = TASK_NAMES.map((t) => {
        const st = analytics.stations[t];
        const ts = st && st.series && Array.isArray(st.series.t_s) ? st.series.t_s : [];
        if (st && st.completed && ts.length >= 2) {
          const tMin = ts[0];
          const tMax = Math.max(tMin + 0.5, ts[ts.length - 1]);
          chartViews[t] = { t0: tMin, t1: tMax, tMin, tMax, hoverT: null };
        } else {
          delete chartViews[t];
        }
        const scTxt = st && st.completed && st.risk_score !== null ? `${Number(st.risk_score).toFixed(1)}%` : "--%";
        const bandCol = bandColorLight(st ? st.risk_band : "Incomplete");
        const svg = buildStationSignalSvg(t, st, chartViews[t] || null);
        const footLine = formatStationMetricsLine(t, st);
        const toolsHtml = chartViews[t]
          ? `<div class="sg-chart-tools">
               <button class="sg-chart-btn" data-chart-task="${t}" data-chart-action="out" type="button" title="Zoom out">&minus;</button>
               <button class="sg-chart-btn" data-chart-task="${t}" data-chart-action="in" type="button" title="Zoom in">+</button>
               <button class="sg-chart-btn" data-chart-task="${t}" data-chart-action="reset" type="button" title="Reset zoom">Reset</button>
               <span class="sg-chart-hint">Scroll to zoom · Drag to pan</span>
             </div>`
          : "";
        return `
          <div class="sg-chart-panel">
            <div class="sg-chart-head">
              <div>
                <div class="sg-sum-station-title">${escapeHtml(TASK_LABELS[t])} <span style="color:#8e8e93;">(${st ? st.weight_pct : 0}% weight)</span></div>
                <div class="sg-chart-band" style="color:${bandCol};">${escapeHtml(st ? st.risk_band : "Pending")} · ${escapeHtml(st ? st.behavior_class : "Not completed")}</div>
              </div>
              <div class="sg-chart-score-wrap">
                <div class="sg-display sg-chart-score">${scTxt}</div>
              </div>
            </div>
            <div class="sg-svg-host" data-chart-task="${t}">${svg}</div>
            ${toolsHtml}
            <div class="sg-chart-foot">
              <div>${escapeHtml(footLine)}</div>
              <div class="sg-chart-cite">${escapeHtml(st ? st.citation_short : "")}</div>
            </div>
          </div>`;
      }).join("");
      bindInteractiveSummaryCharts();
    }
  }

  async function loadSummaryAnalytics() {
    try {
      const res = await fetch("/api/analytics");
      if (!res.ok) return;
      const data = await res.json();
      renderAnalyticsCharts(data);
    } catch (_) {
      // ignore transient errors
    }
  }

  function setExportToast(message, tone = "ok") {
    const mainToast = $("sumSaveToast");
    const modalToast = $("modalExportToast");
    if (mainToast) {
      if (!message) {
        mainToast.textContent = "";
        mainToast.classList.add("hidden");
      } else {
        mainToast.textContent = message;
        mainToast.style.color =
          tone === "error" ? "var(--ios-red-ink)" : tone === "pending" ? "#57534e" : "#1e7e34";
        mainToast.classList.remove("hidden");
      }
    }
    if (modalToast) {
      if (!message) {
        modalToast.textContent = "";
        modalToast.classList.add("hidden");
      } else {
        modalToast.textContent = message;
        modalToast.classList.toggle("is-error", tone === "error");
        modalToast.classList.toggle("is-pending", tone === "pending");
        modalToast.classList.remove("hidden");
      }
    }
  }

  function renderSummaryView(state) {
    const rep = state.report;
    $("sumHeaderMeta").textContent = "SenseGuard · Screening Summary";
    if ($("sumNameVal")) $("sumNameVal").textContent = state.child_id || "Not specified";
    if ($("sumAgeVal")) {
      const yr = state.age_years;
      $("sumAgeVal").textContent = yr !== null && yr !== undefined && yr !== "" ? `${yr} ${Number(yr) === 1 ? "year" : "years"}` : "Not specified";
    }
    if ($("sumGenderVal")) $("sumGenderVal").textContent = state.gender || "Not specified";
    if ($("sumSessionVal")) $("sumSessionVal").textContent = rep && rep.session_id ? rep.session_id : "Pending";
    if ($("sumDateVal")) {
      $("sumDateVal").textContent = rep && rep.created_at ? `${String(rep.created_at).slice(0, 19).replace("T", " ")} UTC` : "Pending";
    }
    $("sumDisclaimer").textContent = state.disclaimer || "";

    const doneCount = Number(rep ? rep.completed_count : state.completed_count || 0);

    if (!rep || rep.overall_risk_score === null) {
      reportTarget = 0.0;
      $("sumScore").textContent = "--%";
      $("sumBand").textContent = "No stations completed yet. Return to Live Camera to begin.";
      $("sumBand").style.color = "#57534e";
      $("sumFusionRef").textContent = "";
    } else {
      reportTarget = Number(rep.overall_risk_score);
      $("sumScore").textContent = `${rep.overall_risk_score.toFixed(1)}%`;
      const calTag =
        state.calibration && state.calibration.degree_verified
          ? state.calibration.affine_fitted
            ? state.calibration.affine_y_fitted && state.calibration.affine_err_x_pct !== null && state.calibration.affine_err_y_pct !== null
              ? `5-pt 2D Affine (X ${Number(state.calibration.affine_err_x_pct).toFixed(1)}% / Y ${Number(state.calibration.affine_err_y_pct).toFixed(1)}%)`
              : state.calibration.affine_err_x_pct !== null && state.calibration.affine_err_x_pct !== undefined
              ? `5-pt Affine X (${Number(state.calibration.affine_err_x_pct).toFixed(1)}%) + Pitch Y`
              : "5-pt 2D Affine"
            : state.calibration.vertical_verified
            ? `5-pt 2D Calibrated${state.calibration.calibration_rms_deg !== null && state.calibration.calibration_rms_deg !== undefined ? ` (RMS ${Number(state.calibration.calibration_rms_deg).toFixed(1)}°)` : ""}`
            : `Auto-calibrated (+/-${Math.round(state.calibration.target_yaw_deg)}°)`
          : "Uncalibrated / Default Gaze";
      $("sumBand").innerHTML = `${escapeHtml(rep.overall_risk_band)} <span style="font-weight:500; color:#57534e;">· ${rep.completed_count} of 4 stations · ${calTag}</span>`;
      $("sumBand").style.color = bandColorLight(rep.overall_risk_band);
      $("sumFusionRef").textContent = `Fusion Ref: ${rep.fusion_citation_short}`;
    }

    // 4-Station Live Glance Strip
    TASK_NAMES.forEach((t) => {
      const st = state.stations ? state.stations[t] : null;
      const scEl = $(`sumMiniScore-${t}`);
      const bdEl = $(`sumMiniBand-${t}`);
      if (!scEl || !bdEl) return;
      if (st && st.completed && st.risk_score !== null && st.risk_score !== undefined) {
        scEl.textContent = `${Number(st.risk_score).toFixed(1)}%`;
        bdEl.textContent = st.risk_band || "Scored";
        bdEl.style.color = bandColorLight(st.risk_band);
      } else {
        scEl.textContent = "--%";
        bdEl.textContent = "Pending";
        bdEl.style.color = "#57534e";
      }
    });

    // Live Side-Rail Badges
    if ($("badgeSumFusion")) {
      $("badgeSumFusion").textContent =
        rep && rep.overall_risk_score !== null
          ? `${rep.overall_risk_score.toFixed(1)}% · ${doneCount}/4`
          : `${doneCount}/4`;
    }
    if ($("badgeSumStations")) {
      $("badgeSumStations").textContent = `${doneCount}/4 Charts`;
    }

    // Flags (always keep panel body visible inside modal; show clean empty notice when 0)
    const flagsList = $("sumFlagsList");
    const flags = rep && Array.isArray(rep.summary_flags) ? rep.summary_flags : [];
    if (flagsList) {
      if (flags.length > 0) {
        flagsList.innerHTML = flags.map((f) => `<li>${escapeHtml(f)}</li>`).join("");
      } else {
        flagsList.innerHTML = `<li style="color:#57534e;">No quality flags for this session.</li>`;
      }
    }
    if ($("badgeSumFlags")) {
      $("badgeSumFlags").textContent = `${flags.length} ${flags.length === 1 ? "Notice" : "Notices"}`;
    }
    if ($("cardSumFlags")) {
      $("cardSumFlags").classList.toggle("has-flags", flags.length > 0);
    }

    // Live Thermal Auto-Print / Manual Print Status Toast
    const tp = state.thermal_print;
    if (tp && Number(tp.seq || 0) > lastThermalPrintSeq) {
      lastThermalPrintSeq = Number(tp.seq || 0);
      if (tp.message && (tp.status === "printing" || tp.status === "printed" || tp.status === "error")) {
        const tone = tp.status === "error" ? "error" : tp.status === "printed" ? "ok" : "pending";
        setExportToast(tp.message, tone);
      }
    }
  }

  // --- RECORDS TABLE & EXAMINER PROOF ---
  async function loadRecordsTable() {
    try {
      const res = await fetch("/api/sessions");
      const data = await res.json();
      const tbody = $("recordsTbody");
      const list = data.sessions || [];
      if ($("badgeSumRecords")) {
        $("badgeSumRecords").textContent = `${list.length} ${list.length === 1 ? "Session" : "Sessions"}`;
      }
      if (!list.length) {
        tbody.innerHTML = `<tr><td colspan="8" style="color:#8e8e93;">No saved sessions yet. Open "Save & Print Report" to save this session.</td></tr>`;
        return;
      }
      tbody.innerHTML = list
        .map((r) => {
          const ov = r.overall_risk_score !== null ? `${Number(r.overall_risk_score).toFixed(1)}%` : "N/A";
          const sc = (k) => (r.scores && r.scores[k] !== null && r.scores[k] !== undefined ? `${r.scores[k]}%` : "--");
          return `
            <tr class="sg-clickable" data-load-file="${escapeHtml(r.filename)}" title="Click to open this saved session">
              <td><strong>${escapeHtml(r.session_id)}</strong><br><span style="color:#8e8e93; font-size:11px;">${escapeHtml(r.created_at)} UTC</span></td>
              <td>${escapeHtml(r.child_id)} (${r.age_years || "-"}y)</td>
              <td><strong>${ov}</strong></td>
              <td style="color:${bandColorLight(r.overall_risk_band)}; font-weight:700;">${escapeHtml(r.overall_risk_band)}</td>
              <td>${sc("gaze")}</td>
              <td>${sc("stimming")}</td>
              <td>${sc("audio")}</td>
              <td>${sc("balance")}</td>
            </tr>`;
        })
        .join("");

      tbody.querySelectorAll("tr[data-load-file]").forEach((tr) => {
        tr.addEventListener("click", async () => {
          const st = await postJson("/api/sessions/load", { filename: tr.dataset.loadFile });
          lastAnalyticsSig = "";
          applyState(st);
          closeReportDetailModal();
        });
      });
    } catch (_) {
      // ignore transient errors
    }
  }

  async function loadVideosTable() {
    const host = $("videosFoldersHost");
    if (!host) return;
    try {
      const res = await fetch("/api/videos");
      const data = await res.json();
      const note = $("videosDirNote");
      if (note && data.recordings_dir) {
        note.textContent = `Root folder on device: ${data.recordings_dir} (auto-organized by station subfolder)`;
      }
      const groups = Array.isArray(data.by_station) ? data.by_station : [];
      const totalFiles = groups.reduce(
        (acc, g) => acc + Number(g.count || (Array.isArray(g.files) ? g.files.length : 0)),
        0
      );
      if ($("badgeSumVideos")) {
        $("badgeSumVideos").textContent = `${totalFiles} ${totalFiles === 1 ? "File" : "Files"}`;
      }
      if (!groups.length) {
        host.innerHTML = `<div class="sg-rec-folder-empty">No screening recordings saved yet. Run any station (1A, 1B, 2 Audio, or 3 Balance) to record automatically.</div>`;
        return;
      }
      host.innerHTML = groups
        .map((g) => {
          const files = Array.isArray(g.files) ? g.files : [];
          const count = Number(g.count || files.length);
          const countTxt =
            count > 0
              ? `${count} ${count === 1 ? "file" : "files"} · ${Number(g.total_mb || 0).toFixed(2)} MB`
              : "0 files";
          const zipHtml =
            count > 0
              ? `<a class="sg-link-blue sg-rec-zip-link" href="${escapeHtml(g.zip_url)}" download="${escapeHtml(g.folder)}.zip">Download Folder (.zip)</a>`
              : `<span style="font-size:12px; color:#8e8e93;">Empty folder</span>`;
          const bodyHtml =
            count > 0
              ? `<details class="sg-rec-folder-details" open>
                  <summary class="sg-rec-folder-summary">Recordings in ${escapeHtml(g.folder)}/ (${count})</summary>
                  <div style="overflow-x:auto;">
                    <table class="sg-table">
                      <thead>
                        <tr>
                          <th>Recording File</th>
                          <th>Recorded At</th>
                          <th>Size</th>
                          <th>Action</th>
                        </tr>
                      </thead>
                      <tbody>
                        ${files
                          .map(
                            (v) => `
                            <tr>
                              <td><strong>${escapeHtml(v.filename)}</strong></td>
                              <td>${escapeHtml(v.modified_at)}</td>
                              <td>${Number(v.size_mb).toFixed(2)} MB</td>
                              <td><a class="sg-link-blue" href="${escapeHtml(v.url)}" download="${escapeHtml(v.filename)}">${v.kind === "audio" ? "Download WAV" : "Download MP4"}</a></td>
                            </tr>`
                          )
                          .join("")}
                      </tbody>
                    </table>
                  </div>
                </details>`
              : `<div class="sg-rec-folder-empty">No recordings saved in ${escapeHtml(g.folder)}/ yet.</div>`;

          return `
            <div class="sg-rec-folder" data-station="${escapeHtml(g.station)}">
              <div class="sg-rec-folder-bar">
                <div class="sg-rec-folder-meta">
                  <strong class="sg-rec-folder-title">${escapeHtml(g.label)}</strong>
                  <code class="sg-rec-folder-path">${escapeHtml(g.dir_path || g.folder)}</code>
                  <span class="sg-rec-folder-count">${escapeHtml(countTxt)}</span>
                </div>
                ${zipHtml}
              </div>
              ${bodyHtml}
            </div>`;
        })
        .join("");
    } catch (_) {
      // ignore transient errors
    }
  }

  async function loadExaminerProof() {
    try {
      const res = await fetch("/api/examiner");
      const data = await res.json();
      examinerLoaded = true;

      const pipeHtml = (data.pipeline_rows || [])
        .map(
          (row) => `
          <tr>
            <td><strong>${escapeHtml(row.station)}</strong></td>
            <td>${escapeHtml(row.pretrained)}</td>
            <td>${escapeHtml(row.trained)}</td>
            <td><strong>${escapeHtml(row.metric)}</strong></td>
          </tr>`
        )
        .join("");

      const figHtml = (data.figures || [])
        .map(
          (f) => `
          <div class="sg-figure-card">
            <img src="${escapeHtml(f.url)}" alt="${escapeHtml(f.title)}" />
            <div class="sg-figure-cap">${escapeHtml(f.title)}</div>
          </div>`
        )
        .join("");

      const cites = data.citations || {};
      const citeRows = Object.entries(cites)
        .map(
          ([k, c]) => `
          <div style="margin-bottom:10px;">
            <strong style="text-transform:uppercase; font-size:11.5px; color:#1d1d1f;">${escapeHtml(k)}</strong>
            <div style="font-size:12px; color:#48484a; margin-top:2px;">${escapeHtml(c.classes)}</div>
            <div style="font-size:11.5px; color:#6e6e73; margin-top:2px;"><i>${escapeHtml(c.full)}</i></div>
          </div>`
        )
        .join("");

      $("examinerContent").innerHTML = `
        <div style="margin-bottom:16px;">
          <a class="sg-btn-light" href="/api/export/json">Download Raw Session JSON</a>
        </div>
        <h3 class="sg-section-title" style="font-size:14px;">1. Pretrained Feature Extractors vs. Trained Scoring Calibrators</h3>
        <div style="overflow-x:auto;">
          <table class="sg-table">
            <thead><tr><th>Station</th><th>Pretrained Extractor</th><th>Trained Scoring Calibrator &amp; Datasets</th><th>Out-of-Fold Validation</th></tr></thead>
            <tbody>${pipeHtml}</tbody>
          </table>
        </div>
        ${figHtml ? `<h3 class="sg-section-title" style="font-size:14px; margin-top:20px;">2. Validation ROC-AUC &amp; Bootstrap 95% CI Figures</h3><div class="sg-figures-grid">${figHtml}</div>` : ""}
        <h3 class="sg-section-title" style="font-size:14px; margin-top:20px;">3. Multi-Class Taxonomy &amp; Verified Peer-Reviewed References</h3>
        <div>${citeRows}</div>
      `;
    } catch (err) {
      $("examinerContent").textContent = `Could not load examiner proof: ${err.message}`;
    }
  }

  // --- DIRECT 58MM ESC/POS THERMAL RECEIPT PRINT ---
  async function printThermalSummary() {
    const btn = $("btnPrintThermal");
    if (btn) btn.disabled = true;
    setExportToast("Printing thermal summary slip...", "pending");
    try {
      const data = await postJson("/api/export/thermal-print", {});
      if (data.status && data.status.seq) {
        lastThermalPrintSeq = Math.max(lastThermalPrintSeq, Number(data.status.seq));
      }
      setExportToast(`Printed thermal slip (${data.device}, ${data.bytes_sent} B)`, "ok");
    } catch (err) {
      setExportToast(`Thermal print failed: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  // --- DIRECT 1-CLICK PRINT (A4 Times New Roman + Embedded Vector Risk Speedometer) ---
  async function printScreeningSummary() {
    try {
      const res = await fetch("/api/export/print-data");
      const data = await res.json();
      const st = data.state;
      const rep = st.report;
      if (!rep) {
        alert("Record at least one station before printing.");
        return;
      }
      const rows = TASK_NAMES.map((t) => {
        const s = st.stations[t];
        const sc = s.completed && s.risk_score !== null ? `${s.risk_score.toFixed(1)}%` : "N/A";
        const pm = s.primary_pct_value !== null ? `${s.primary_pct_label}: ${s.primary_pct_value.toFixed(1)}%` : "Incomplete";
        return `<tr><td><b>${escapeHtml(TASK_LABELS[t])}</b></td><td>${sc}</td><td>${escapeHtml(s.risk_band)}</td><td>${escapeHtml(s.behavior_class)}<br><small>${escapeHtml(pm)}</small></td><td><small>${escapeHtml(s.citation_short)}</small></td></tr>`;
      }).join("");
      const gaugeImg = data.gauge_data_uri
        ? `<div style="text-align:center; margin:10px 0;"><img src="${data.gauge_data_uri}" style="max-width:340px;" /></div>`
        : "";
      const flags = rep.summary_flags && rep.summary_flags.length
        ? rep.summary_flags.map((f) => `- ${escapeHtml(f)}`).join("<br>")
        : "None";
      const an = data.analytics || cachedAnalytics;
      const fusionChartsHtml = an
        ? `<div class="fgrid"><div>${buildFusionRadarSvg(an.fusion)}</div><div>${buildFusionContribSvg(an.fusion)}</div></div>
           <div style="font-size:9.5pt; margin:4px 0 8px 0;"><b>Fusion Equation:</b> ${escapeHtml(an.fusion.formula_text || "")}</div>`
        : "";
      const stationChartsHtml = an && an.stations
        ? `<div class="sgrid">${TASK_NAMES.map((t) => {
            const s = an.stations[t];
            return `<div class="scard"><div style="font-size:10pt; font-weight:bold;">${escapeHtml(TASK_LABELS[t])} (${s.completed && s.risk_score !== null ? s.risk_score.toFixed(1) + "%" : "N/A"} - ${escapeHtml(s.risk_band)})</div>${buildStationSignalSvg(t, s)}<div style="font-size:8.5pt; color:#333;">${escapeHtml(formatStationMetricsLine(t, s))}</div></div>`;
          }).join("")}</div>`
        : "";

      const docHtml = `<!DOCTYPE html><html><head><meta charset="utf-8"><title>SenseGuard Summary - ${escapeHtml(rep.session_id)}</title>
      <style>
        body{font-family:'Times New Roman',serif;margin:24px;color:#000;background:#fff;font-size:11.5pt;}
        h1{font-size:15pt;margin:0 0 4px 0;} h2{font-size:11.5pt;margin:12px 0 6px 0;}
        hr{border:none;border-top:1.2px solid #000;margin:8px 0;}
        table{width:100%;border-collapse:collapse;margin-top:8px;font-size:9.5pt;}
        th,td{padding:5px 7px;text-align:left;vertical-align:top;border-bottom:1px solid #ccc;}
        th{border-top:1.5px solid #000;border-bottom:1.2px solid #000;}
        .fgrid{display:grid;grid-template-columns:1fr 1.4fr;gap:12px;align-items:center;margin:8px 0;}
        .sgrid{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:8px 0;}
        .scard{border:1px solid #ccc;padding:6px 8px;break-inside:avoid;}
        svg{width:100%;height:auto;display:block;}
        .disc{font-size:8.5pt;margin-top:14px;border-top:1px solid #000;padding-top:6px;}
      </style></head><body>
      <h1>SenseGuard Early Behavioral Screening Summary</h1>
      <div>Name: <b>${escapeHtml(st.child_id)}</b> | Age: <b>${st.age_years} ${Number(st.age_years) === 1 ? "year" : "years"}</b> | Gender: <b>${escapeHtml(st.gender || "Not specified")}</b> | Session: <b>${escapeHtml(rep.session_id)}</b> | Date: ${escapeHtml((rep.created_at || "").slice(0, 19).replace("T", " "))} UTC</div><hr>
      <h2>1. Multi-Modal Decision-Level Fusion Screening Profile: ${rep.overall_risk_score !== null ? rep.overall_risk_score.toFixed(1) + "%" : "Incomplete"} (${escapeHtml(rep.overall_risk_band)}, ${rep.completed_count}/4 stations)</h2>
      ${fusionChartsHtml || gaugeImg}
      <div style="font-size:9pt;"><i>Fusion Ref: ${escapeHtml(rep.fusion_citation_short)}</i></div>
      <h2>2. Per-Station Signal &amp; Biomarker Graphical Analysis</h2>
      ${stationChartsHtml}
      <h2>3. Per-Station Multi-Class Outcomes &amp; Citations</h2>
      <table><thead><tr><th>Station</th><th>Risk</th><th>Band</th><th>Behavior Class &amp; Metric</th><th>Citation</th></tr></thead><tbody>${rows}</tbody></table>
      <h2>4. Session Notices &amp; Quality Flags</h2><div style="font-size:9.5pt;">${flags}</div>
      <div class="disc"><b>Disclaimer:</b> ${escapeHtml(st.disclaimer)}</div>
      </body></html>`;

      const w = window.open("", "_blank", "width=920,height=760");
      if (!w) {
        alert("Allow popups for localhost to open the print dialog.");
        return;
      }
      w.document.open();
      w.document.write(docHtml);
      w.document.close();
      w.focus();
      setTimeout(() => w.print(), 280);
    } catch (err) {
      alert(`Print error: ${err.message}`);
    }
  }

  // --- SETTINGS / HARDWARE / DATASET REPLAY DIALOG ---
  const modal = $("settingsModal");

  async function populateHardwareAndDatasets() {
    try {
      const [hwRes, dsRes] = await Promise.all([fetch("/api/hardware"), fetch("/api/replay/datasets")]);
      const hw = await hwRes.json();
      const ds = await dsRes.json();

      const selMic = $("selMic");
      const mics = hw.microphones || [];
      const autoMicLabel = hw.resolved_audio_device_name
        ? `Auto · ${hw.resolved_audio_device_name}`
        : "System Default Microphone";
      selMic.innerHTML =
        `<option value="auto">${escapeHtml(autoMicLabel)}</option>` +
        mics
          .map(
            (m) =>
              `<option value="${m.index}">[${m.index}] ${escapeHtml(m.name)} (${m.default_sr} Hz)${m.is_default ? " ★" : ""}</option>`
          )
          .join("");
      const selAudio = hw.selected ? hw.selected.audio_device_index : null;
      selMic.value = selAudio === null || selAudio === undefined ? "auto" : String(selAudio);

      const cams =
        Array.isArray(hw.cameras) && hw.cameras.length
          ? hw.cameras
          : [0, 1, 2, 3, 4, 5].map((i) => ({ index: i, label: `Camera ${i}` }));
      const camOptsHtml = cams
        .map((c) => `<option value="${c.index}">${escapeHtml(c.label || `Camera ${c.index}`)}</option>`)
        .join("");

      const hwCamStatus = $("hwCamStatus");
      if (hwCamStatus) {
        if (hw.camera_running && hw.active_camera_index !== null && hw.active_camera_index !== undefined) {
          if (
            hw.dual_balance_active &&
            hw.active_balance_cam2_index !== null &&
            hw.active_balance_cam2_index !== undefined
          ) {
            hwCamStatus.textContent = `Dual Balance Active · Cam ${hw.active_camera_index} + Cam ${hw.active_balance_cam2_index} Streaming Live`;
          } else {
            hwCamStatus.textContent = `Camera ${hw.active_camera_index}: Connected & Streaming Live (${cams.length} video devices detected)`;
          }
          hwCamStatus.style.color = "var(--ios-green)";
        } else if (hw.camera_error) {
          hwCamStatus.textContent = `Camera Error: ${hw.camera_error}`;
          hwCamStatus.style.color = "#ff6961";
        } else {
          hwCamStatus.textContent = `Camera standby (${cams.length} video devices detected)`;
          hwCamStatus.style.color = "rgba(255,255,255,0.75)";
        }
      }

      const setCamSelect = (selEl, defaultLabel, includeOff, selectedVal) => {
        if (!selEl) return;
        let opts = `<option value="auto">${escapeHtml(defaultLabel)}</option>`;
        if (includeOff) {
          opts += `<option value="off">Disabled (Single Camera)</option>`;
        }
        opts += camOptsHtml;
        selEl.innerHTML = opts;

        const targetVal =
          selectedVal === null || selectedVal === undefined || selectedVal === ""
            ? "auto"
            : String(selectedVal);
        if (![...selEl.options].some((o) => o.value === targetVal)) {
          const extra = document.createElement("option");
          extra.value = targetVal;
          extra.textContent = `Camera ${targetVal} (Not detected)`;
          selEl.appendChild(extra);
        }
        selEl.value = targetVal;
      };

      setCamSelect(
        $("selCamGaze"),
        "Config Default (Cam 0)",
        false,
        hw.selected ? hw.selected.gaze_cam_index : null
      );
      setCamSelect(
        $("selCamBalance"),
        "Config Default (Cam 2)",
        false,
        hw.selected ? hw.selected.balance_cam_index : null
      );
      setCamSelect(
        $("selCamBalance2"),
        "Config Default (Cam 4)",
        true,
        hw.selected ? hw.selected.balance_cam2_index : null
      );

      const selPrinter = $("selThermalPrinter");
      const printerStatus = $("printerTestStatus");
      if (selPrinter) {
        const printers = Array.isArray(hw.thermal_printers) ? hw.thermal_printers : [];
        const autoLabel = hw.resolved_thermal_printer
          ? `Auto · ${hw.resolved_thermal_printer}`
          : "Auto (/dev/rfcomm0 or /dev/usb/lp0)";
        selPrinter.innerHTML =
          `<option value="auto">${escapeHtml(autoLabel)}</option>` +
          printers
            .map(
              (p) =>
                `<option value="${escapeHtml(p.path)}">${escapeHtml(p.label)}${p.writable ? "" : " (No write perm)"}</option>`
            )
            .join("");
        const selTp = hw.selected ? hw.selected.thermal_printer_device : null;
        const tpVal = selTp === null || selTp === undefined || selTp === "" ? "auto" : String(selTp);
        if (![...selPrinter.options].some((o) => o.value === tpVal)) {
          const extra = document.createElement("option");
          extra.value = tpVal;
          extra.textContent = `${tpVal} (Not detected)`;
          selPrinter.appendChild(extra);
        }
        selPrinter.value = tpVal;
      }
      if (printerStatus) {
        if (hw.resolved_thermal_printer) {
          printerStatus.textContent = `Ready · ${hw.resolved_thermal_printer}`;
          printerStatus.style.color = "var(--ios-green)";
        } else {
          printerStatus.textContent = "No printer detected (/dev/rfcomm0 or /dev/usb/lp0)";
          printerStatus.style.color = "rgba(255,255,255,0.68)";
        }
      }
      if ($("chkAutoPrintThermal") && hw.selected && hw.selected.auto_print_thermal !== undefined) {
        $("chkAutoPrintThermal").checked = Boolean(hw.selected.auto_print_thermal);
      }

      const selDs = $("selDatasetClip");
      const items = ds.items || [];
      selDs.innerHTML = items.length
        ? items.map((it) => `<option value="${it.id}">${escapeHtml(it.label)}</option>`).join("")
        : `<option value="">No local dataset clips found</option>`;
    } catch (_) {
      // ignore
    }
  }

  function openSettings(tabName = "profile") {
    if (appState) {
      $("inpChildId").value = appState.child_id || "CHILD-001";
      $("inpAge").value = appState.age_years || 4;
      if ($("inpGender")) $("inpGender").value = appState.gender || "";
      $("inpFileName").value = appState.custom_file_name || "";
      if (appState.settings) {
        $("inpTrialDur").value = Math.round(appState.settings.trial_duration_s || 15);
        $("inpCalibDeg").value = Math.round(appState.settings.target_calib_deg || 15);
        $("chkToddlerSkip").checked = Boolean(appState.settings.toddler_auto_skip);
        $("chkRecordVideos").checked = appState.settings.record_videos !== false;
        $("chkHdmi").checked = Boolean(appState.settings.auto_hdmi_stim);
        $("chkCamOn").checked = Boolean(appState.settings.camera_enabled);
        if ($("chkAutoPrintThermal")) {
          $("chkAutoPrintThermal").checked = appState.settings.auto_print_thermal !== false;
        }
      }
    }
    selectModalTab(tabName);
    populateHardwareAndDatasets();
    modal.showModal();
  }

  function selectModalTab(name) {
    document.querySelectorAll(".sg-modal-tab").forEach((b) => {
      b.setAttribute("aria-selected", b.dataset.mtab === name ? "true" : "false");
    });
    ["profile", "hardware", "replay"].forEach((k) => {
      $(`mtab-${k}`).classList.toggle("hidden", k !== name);
    });
  }

  function optimisticSelectStep(step) {
    document.querySelectorAll(".sg-nav-btn").forEach((b) => {
      b.setAttribute("aria-selected", b.dataset.step === step ? "true" : "false");
    });
    if (step === "report") {
      viewLive.classList.add("hidden");
      viewReport.classList.remove("hidden");
    } else {
      viewReport.classList.add("hidden");
      viewLive.classList.remove("hidden");
    }
  }

  // --- EVENT WIRING ---
  document.querySelectorAll(".sg-nav-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      optimisticSelectStep(btn.dataset.step);
      applyState(await postJson(`/api/step/${btn.dataset.step}`));
    });
  });

  document.querySelectorAll(".sg-station-block").forEach((blk) => {
    blk.addEventListener("click", async (e) => {
      if (e.target.closest(".sg-cite-trigger")) return;
      optimisticSelectStep(blk.dataset.step);
      applyState(await postJson(`/api/step/${blk.dataset.step}`));
    });
  });

  function showActionError(err) {
    const noticeEl = $("liveNotice");
    if (noticeEl) {
      noticeEl.textContent = `Action error: ${err && err.message ? err.message : String(err)}`;
      noticeEl.classList.remove("hidden");
    }
  }

  $("btnPrimaryAction").addEventListener("click", async () => {
    if (!appState) return;
    try {
      if (appState.phase === "recording" || appState.phase === "calibrating") {
        applyState(await postJson("/api/session/stop"));
      } else if (appState.phase === "await_continue") {
        applyState(await postJson("/api/session/continue"));
      } else if (appState.phase === "idle") {
        applyState(await postJson("/api/session/start"));
      }
    } catch (err) {
      showActionError(err);
    }
  });

  $("btnRunCurrentOnly").addEventListener("click", async () => {
    if (!appState || appState.active_step === "report") return;
    try {
      applyState(await postJson(`/api/session/station/${appState.active_step}`));
    } catch (err) {
      showActionError(err);
    }
  });

  $("btnGoSummary").addEventListener("click", async () => {
    applyState(await postJson("/api/step/report"));
  });

  // --- NATIVE <dialog id="reportDetailModal"> SUMMARY DETAIL OVERLAY ---
  const reportDetailModal = $("reportDetailModal");
  const reportDetailTitle = $("reportDetailTitle");
  const REPORT_PANEL_TITLES = {
    export: "Save, Print & Export Report",
    fusion: "Multi-Modal Decision-Level Fusion Screening Profile",
    stations: "Per-Station Signal & Biomarker Analysis",
    records: "Recorded Sessions Log (Excel & JSON)",
    videos: "Saved Screening Videos & Audio (By Station Folder)",
    examiner: "Examiner & Research Proof",
    flags: "Session Notices & Quality Flags",
  };

  function selectReportPanel(key) {
    const panelKey = REPORT_PANEL_TITLES[key] ? key : "fusion";
    if (reportDetailTitle) {
      reportDetailTitle.textContent = REPORT_PANEL_TITLES[panelKey];
    }
    document.querySelectorAll(".sg-report-panel").forEach((p) => {
      p.classList.toggle("hidden", p.id !== `rpanel-${panelKey}`);
    });
    document.querySelectorAll(".sg-report-modal-tab").forEach((tab) => {
      tab.setAttribute("aria-selected", tab.dataset.rtab === panelKey ? "true" : "false");
    });

    if (panelKey === "examiner") {
      if ($("examinerDetails")) $("examinerDetails").open = true;
      if (!examinerLoaded) loadExaminerProof();
    } else if (panelKey === "records") {
      loadRecordsTable();
    } else if (panelKey === "videos") {
      loadVideosTable();
    } else if ((panelKey === "fusion" || panelKey === "stations") && !cachedAnalytics) {
      loadSummaryAnalytics();
    }
  }

  function openReportDetailModal(key) {
    if (!reportDetailModal) return;
    selectReportPanel(key);
    if (!reportDetailModal.open) {
      reportDetailModal.showModal();
    }
  }

  function closeReportDetailModal() {
    if (reportDetailModal && reportDetailModal.open) {
      reportDetailModal.close();
    }
  }

  document.querySelectorAll("[data-open-report]").forEach((btn) => {
    btn.addEventListener("click", () => openReportDetailModal(btn.dataset.openReport));
  });

  document.querySelectorAll(".sg-report-modal-tab").forEach((tab) => {
    tab.addEventListener("click", () => selectReportPanel(tab.dataset.rtab));
  });

  if (reportDetailModal && !("closedBy" in HTMLDialogElement.prototype)) {
    let reportDownOutside = false;
    const isOutsideModal = (e) => {
      const r = reportDetailModal.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    reportDetailModal.addEventListener("pointerdown", (e) => {
      reportDownOutside = isOutsideModal(e);
    });
    reportDetailModal.addEventListener("pointerup", (e) => {
      if (reportDownOutside && isOutsideModal(e)) {
        reportDetailModal.close();
      }
      reportDownOutside = false;
    });
  }

  $("btnBackLive").addEventListener("click", async () => {
    closeReportDetailModal();
    applyState(await postJson("/api/step/gaze"));
  });

  async function triggerManualCalibCapture() {
    if (!appState || appState.phase !== "calibrating") return;
    try {
      applyState(await postJson("/api/session/calib-capture"));
    } catch (err) {
      showActionError(err);
    }
  }

  $("btnSkipCalib").addEventListener("click", async () => {
    applyState(await postJson("/api/session/skip-calib"));
  });

  if ($("calibTargetDot")) {
    $("calibTargetDot").addEventListener("click", (e) => {
      e.preventDefault();
      triggerManualCalibCapture();
    });
  }
  if ($("btnCalibCapture")) {
    $("btnCalibCapture").addEventListener("click", (e) => {
      e.preventDefault();
      triggerManualCalibCapture();
    });
  }
  window.addEventListener("keydown", (e) => {
    if (e.code !== "Space" || e.repeat) return;
    if (!appState || appState.phase !== "calibrating") return;
    const tag = document.activeElement ? document.activeElement.tagName : "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    e.preventDefault();
    triggerManualCalibCapture();
  });

  $("btnFocusToggle").addEventListener("click", () => {
    const on = viewLive.classList.toggle("is-focus");
    $("btnFocusToggle").textContent = on ? "Exit Focus" : "Child Focus";
  });

  // Live Real-Time Signal Graph Toggle & Interactive Zoom/Drag Controls
  const btnLiveGraph = $("btnLiveGraph");
  const liveGraphDrawer = $("liveGraphDrawer");
  const liveGraphHost = $("liveGraphHost");

  function setLiveGraphOpen(open) {
    liveGraphOpen = Boolean(open);
    if (liveGraphDrawer) liveGraphDrawer.classList.toggle("hidden", !liveGraphOpen);
    if (btnLiveGraph) btnLiveGraph.setAttribute("aria-pressed", liveGraphOpen ? "true" : "false");
    if (liveGraphOpen) renderLiveGraph();
  }

  if (btnLiveGraph) {
    btnLiveGraph.addEventListener("click", () => setLiveGraphOpen(!liveGraphOpen));
  }
  if ($("btnLgClose")) {
    $("btnLgClose").addEventListener("click", () => setLiveGraphOpen(false));
  }
  if ($("btnLgFollow")) {
    $("btnLgFollow").addEventListener("click", () => {
      liveGraphFollow = true;
      liveGraphWindowS = 15.0;
      liveGraphHoverT = null;
      updateLiveFollowBtn();
      renderLiveGraph();
    });
  }
  if ($("btnLgClear")) {
    $("btnLgClear").addEventListener("click", () => {
      resetLiveTrace(liveTraceStep || (appState ? appState.active_step : "gaze"));
      renderLiveGraph();
    });
  }
  if ($("btnLgZoomIn")) {
    $("btnLgZoomIn").addEventListener("click", () => {
      liveGraphWindowS = Math.max(2.0, liveGraphWindowS * 0.65);
      renderLiveGraph();
    });
  }
  if ($("btnLgZoomOut")) {
    $("btnLgZoomOut").addEventListener("click", () => {
      liveGraphWindowS = Math.min(45.0, liveGraphWindowS * 1.5);
      renderLiveGraph();
    });
  }

  if (liveGraphHost) {
    let lgDragging = false;
    let lgStartX = 0;
    let lgStartEnd = 0;
    let lgRaf = false;

    const lgFrac = (clientX) => {
      const rect = liveGraphHost.getBoundingClientRect();
      if (rect.width <= 0) return 0.5;
      const rel = (clientX - rect.left) / rect.width;
      return Math.max(0, Math.min(1, (rel - 42 / 540) / (484 / 540)));
    };

    liveGraphHost.addEventListener(
      "wheel",
      (e) => {
        e.preventDefault();
        const factor = e.deltaY < 0 ? 0.72 : 1.38;
        liveGraphWindowS = Math.max(2.0, Math.min(45.0, liveGraphWindowS * factor));
        renderLiveGraph();
      },
      { passive: false }
    );

    liveGraphHost.addEventListener("pointerdown", (e) => {
      if (e.button !== 0 || liveTracePoints.length < 2) return;
      lgDragging = true;
      lgStartX = e.clientX;
      lgStartEnd = liveGraphFollow ? liveTracePoints[liveTracePoints.length - 1].t : liveGraphViewEnd;
      liveGraphFollow = false;
      liveGraphHoverT = null;
      updateLiveFollowBtn();
      liveGraphHost.classList.add("is-dragging");
      if (liveGraphHost.setPointerCapture) liveGraphHost.setPointerCapture(e.pointerId);
    });

    liveGraphHost.addEventListener("pointermove", (e) => {
      if (liveTracePoints.length < 2) return;
      if (lgDragging) {
        const rect = liveGraphHost.getBoundingClientRect();
        const plotPx = Math.max(40, rect.width * (484 / 540));
        const dt = -((e.clientX - lgStartX) / plotPx) * liveGraphWindowS;
        const latestT = liveTracePoints[liveTracePoints.length - 1].t;
        const earliestT = liveTracePoints[0].t;
        liveGraphViewEnd = Math.max(earliestT + 1.0, Math.min(latestT, lgStartEnd + dt));
        if (latestT - liveGraphViewEnd < 0.25) {
          liveGraphFollow = true;
          updateLiveFollowBtn();
        }
      } else {
        const endT = liveGraphFollow ? liveTracePoints[liveTracePoints.length - 1].t : liveGraphViewEnd;
        liveGraphHoverT = endT - liveGraphWindowS + lgFrac(e.clientX) * liveGraphWindowS;
      }
      if (!lgRaf) {
        lgRaf = true;
        requestAnimationFrame(() => {
          lgRaf = false;
          renderLiveGraph();
        });
      }
    });

    const stopLgDrag = () => {
      if (!lgDragging) return;
      lgDragging = false;
      liveGraphHost.classList.remove("is-dragging");
    };
    liveGraphHost.addEventListener("pointerup", stopLgDrag);
    liveGraphHost.addEventListener("pointercancel", stopLgDrag);
    liveGraphHost.addEventListener("pointerleave", () => {
      stopLgDrag();
      if (liveGraphHoverT !== null) {
        liveGraphHoverT = null;
        renderLiveGraph();
      }
    });
    liveGraphHost.addEventListener("dblclick", () => {
      liveGraphFollow = true;
      liveGraphWindowS = 15.0;
      liveGraphHoverT = null;
      updateLiveFollowBtn();
      renderLiveGraph();
    });
  }

  $("btnSettings").addEventListener("click", () => openSettings("profile"));
  $("btnProfileChip").addEventListener("click", () => openSettings("profile"));
  $("btnCloseSettings").addEventListener("click", () => modal.close());

  modal.addEventListener("close", async () => {
    if (appState && appState.mic_monitor && appState.mic_monitor.active && appState.mic_monitor.owner === "settings") {
      try {
        await postJson("/api/hardware/mic-monitor/stop");
      } catch (_) {
        // ignore
      }
    }
  });

  document.querySelectorAll(".sg-modal-tab").forEach((btn) => {
    btn.addEventListener("click", () => selectModalTab(btn.dataset.mtab));
  });

  $("btnApplySettings").addEventListener("click", async () => {
    const payload = {
      child_id: $("inpChildId").value,
      age_years: Number($("inpAge").value),
      gender: $("inpGender") ? $("inpGender").value : "",
      trial_duration_s: Number($("inpTrialDur").value),
      target_calib_deg: Number($("inpCalibDeg").value),
      custom_file_name: $("inpFileName").value,
      toddler_auto_skip: $("chkToddlerSkip").checked,
      record_videos: $("chkRecordVideos").checked,
      auto_hdmi_stim: $("chkHdmi").checked,
    };
    applyState(await postJson("/api/settings", payload));
    modal.close();
  });

  $("btnApplyHw").addEventListener("click", async () => {
    if (appState && appState.mic_monitor && appState.mic_monitor.active) {
      try {
        await postJson("/api/hardware/mic-monitor/stop");
      } catch (_) {
        // ignore
      }
    }
    const payload = {
      audio_device_index: $("selMic").value,
      gaze_cam_index: $("selCamGaze").value,
      balance_cam_index: $("selCamBalance").value,
      balance_cam2_index: $("selCamBalance2") ? $("selCamBalance2").value : "auto",
      camera_enabled: $("chkCamOn").checked,
      thermal_printer_device: $("selThermalPrinter") ? $("selThermalPrinter").value : "auto",
      auto_print_thermal: $("chkAutoPrintThermal") ? $("chkAutoPrintThermal").checked : true,
    };
    applyState(await postJson("/api/settings", payload));
    modal.close();
  });

  if ($("btnTestPrinter")) {
    $("btnTestPrinter").addEventListener("click", async () => {
      const stEl = $("printerTestStatus");
      const btn = $("btnTestPrinter");
      if (btn) btn.disabled = true;
      if (stEl) {
        stEl.textContent = "Sending test slip...";
        stEl.style.color = "rgba(255,255,255,0.82)";
      }
      try {
        const dev = $("selThermalPrinter") ? $("selThermalPrinter").value : "auto";
        const data = await postJson("/api/hardware/test-printer", { thermal_printer_device: dev });
        if (stEl) {
          stEl.textContent = `Test slip printed (${data.device}, ${data.bytes_sent} B)`;
          stEl.style.color = "var(--ios-green)";
        }
      } catch (err) {
        if (stEl) {
          stEl.textContent = `Print error: ${err.message}`;
          stEl.style.color = "#ff6961";
        }
      } finally {
        if (btn) btn.disabled = false;
      }
    });
  }

  const btnSwapBal = $("btnSwapBalanceCams");
  if (btnSwapBal) {
    btnSwapBal.addEventListener("click", () => {
      const s1 = $("selCamBalance");
      const s2 = $("selCamBalance2");
      if (!s1 || !s2 || s2.value === "off") return;
      const v1 = s1.value === "auto" ? "2" : s1.value;
      const v2 = s2.value === "auto" ? "4" : s2.value;
      if ([...s1.options].some((o) => o.value === v2) && [...s2.options].some((o) => o.value === v1)) {
        s1.value = v2;
        s2.value = v1;
      }
    });
  }

  $("btnRefreshHw").addEventListener("click", async () => {
    if (appState && appState.mic_monitor && appState.mic_monitor.active) {
      try {
        await postJson("/api/hardware/mic-monitor/stop");
      } catch (_) {
        // ignore
      }
    }
    await populateHardwareAndDatasets();
  });

  $("btnTestMic").addEventListener("click", async () => {
    const isRunning = Boolean(appState && appState.mic_monitor && appState.mic_monitor.active);
    try {
      if (isRunning) {
        await postJson("/api/hardware/mic-monitor/stop");
        $("btnTestMic").textContent = "Start Live Mic Test";
        $("btnTestMic").className = "sg-btn-blue";
        $("micTestFill").style.width = "0%";
        if ($("micTestPeak")) $("micTestPeak").style.opacity = "0";
        $("micTestStatus").textContent = "Stopped";
      } else {
        $("micTestStatus").textContent = "Starting continuous live mic monitor...";
        const data = await postJson("/api/hardware/mic-monitor/start", {
          audio_device_index: $("selMic").value,
        });
        $("btnTestMic").textContent = "Stop Mic Test";
        $("btnTestMic").className = "sg-btn-danger";
        $("micTestStatus").textContent = `Live · ${data.device_name || "Mic"} @ ${data.sample_rate || 16000} Hz`;
      }
    } catch (err) {
      $("micTestStatus").textContent = `Mic error: ${err.message}`;
    }
  });

  $("selMic").addEventListener("change", async () => {
    if (appState && appState.mic_monitor && appState.mic_monitor.active) {
      try {
        await postJson("/api/hardware/mic-monitor/start", { audio_device_index: $("selMic").value });
      } catch (err) {
        $("micTestStatus").textContent = `Mic error: ${err.message}`;
      }
    }
  });

  $("btnRunDataset").addEventListener("click", async () => {
    const id = $("selDatasetClip").value;
    if (id === "") return;
    $("replayStatus").textContent = "Running dataset clip...";
    try {
      const st = await postJson(`/api/replay/dataset/${id}`);
      applyState(st);
      $("replayStatus").textContent = st.last_notice || "Replay finished.";
    } catch (err) {
      $("replayStatus").textContent = `Error: ${err.message}`;
    }
  });

  $("btnRunUpload").addEventListener("click", async () => {
    const fileInp = $("inpUploadFile");
    if (!fileInp.files || !fileInp.files.length) {
      $("replayStatus").textContent = "Choose a video or .wav file first.";
      return;
    }
    const fd = new FormData();
    fd.append("station", $("selUploadStation").value);
    fd.append("onset_ms", $("inpUploadOnset").value || "0");
    fd.append("file", fileInp.files[0]);
    $("replayStatus").textContent = "Analyzing uploaded file...";
    try {
      const res = await fetch("/api/replay/upload", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Upload failed");
      applyState(data);
      $("replayStatus").textContent = data.last_notice || "Analysis complete.";
    } catch (err) {
      $("replayStatus").textContent = `Error: ${err.message}`;
    }
  });

  if ($("btnIntroStart")) {
    $("btnIntroStart").addEventListener("click", () => showIntroStep("setup"));
  }
  if ($("btnIntroBack")) {
    $("btnIntroBack").addEventListener("click", () => showIntroStep("welcome"));
  }
  if ($("inpIntroChildId")) {
    $("inpIntroChildId").addEventListener("input", (e) => {
      e.target.setCustomValidity("");
      if (introSetupError) introSetupError.classList.add("hidden");
    });
  }
  if (introSetupForm) {
    introSetupForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const cidInp = $("inpIntroChildId");
      if (cidInp && !cidInp.value.trim()) {
        cidInp.setCustomValidity("Please enter a Child Name or ID.");
      }
      if (!introSetupForm.reportValidity()) {
        const firstInvalid = introSetupForm.querySelector(":invalid");
        if (firstInvalid) firstInvalid.focus();
        return;
      }
      const submitBtn = $("btnIntroContinue");
      if (submitBtn) submitBtn.disabled = true;
      if (introSetupError) introSetupError.classList.add("hidden");
      try {
        const payload = {
          child_id: cidInp ? cidInp.value.trim() : "CHILD-001",
          age_years: Number($("inpIntroAge").value),
          gender: $("inpIntroGender") ? $("inpIntroGender").value : "",
          trial_duration_s: Number($("inpIntroTrialDur").value),
          target_calib_deg: Number($("inpIntroCalibDeg").value),
          custom_file_name: $("inpIntroFileName").value.trim(),
          record_videos: $("chkIntroRecordVideos").checked,
          toddler_auto_skip: $("chkIntroToddlerSkip").checked,
          auto_hdmi_stim: $("chkIntroHdmi").checked,
        };
        const updated = await postJson("/api/settings", payload);
        introCompleted = true;
        resetIntroIntakeFields();
        applyState(updated);
        showIntroStep("done");
      } catch (err) {
        if (introSetupError) {
          introSetupError.textContent = `Could not save settings: ${err.message}`;
          introSetupError.classList.remove("hidden");
        }
      } finally {
        if (submitBtn) submitBtn.disabled = false;
      }
    });
  }

  $("btnResetInModal").addEventListener("click", async () => {
    const st = await postJson("/api/session/reset");
    introPopulated = false;
    resetIntroIntakeFields();
    modal.close();
    showIntroStep("welcome");
    applyState(st);
  });

  $("btnSumReset").addEventListener("click", async () => {
    closeReportDetailModal();
    setExportToast("");
    const st = await postJson("/api/session/reset");
    introPopulated = false;
    resetIntroIntakeFields();
    showIntroStep("welcome");
    applyState(st);
  });

  $("btnSaveRecords").addEventListener("click", async () => {
    try {
      const res = await postJson("/api/session/save");
      applyState(res.state);
      setExportToast(`Saved ${res.saved_json}, ${res.saved_pdf}, and updated ${res.excel_file}`, "ok");
      loadRecordsTable();
    } catch (err) {
      setExportToast(`Save failed: ${err.message}`, "error");
    }
  });

  if ($("btnPrintThermal")) $("btnPrintThermal").addEventListener("click", printThermalSummary);
  $("btnPrintSummary").addEventListener("click", printScreeningSummary);
  $("btnRefreshRecords").addEventListener("click", loadRecordsTable);
  const btnRefVid = $("btnRefreshVideos");
  if (btnRefVid) btnRefVid.addEventListener("click", loadVideosTable);

  // Citation & Multi-Class Popover
  document.querySelectorAll(".sg-cite-trigger").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      if (!appState) return;
      const st = appState.stations[btn.dataset.cite];
      if (!st) return;
      $("citeTitle").textContent = `${TASK_LABELS[btn.dataset.cite]}: Multi-Class Taxonomy`;
      $("citeClasses").textContent = st.classes_spec;
      $("citeRefs").textContent = `References: ${st.citation_full}`;
      $("citePopover").classList.remove("hidden");
    });
  });

  $("btnCiteClose").addEventListener("click", () => $("citePopover").classList.add("hidden"));

  // --- WEBSOCKET REAL-TIME TELEMETRY & BINARY VIDEO STREAMS (SERIALIZED + HTTP FALLBACK) ---
  function startHttpStateFallback() {
    if (httpPollTimer !== null || unloading) return;
    httpPollTimer = setInterval(async () => {
      if (unloading || wsOpen) {
        stopHttpStateFallback();
        return;
      }
      try {
        const res = await fetch("/api/state");
        if (res.ok) applyState(await res.json());
      } catch (_) {
        // transient network hiccup
      }
    }, 250);
  }

  function stopHttpStateFallback() {
    if (httpPollTimer !== null) {
      clearInterval(httpPollTimer);
      httpPollTimer = null;
    }
  }

  function enableMjpegFallback() {
    if (!liveMjpegImg || mjpegFallbackActive || unloading) return;
    mjpegFallbackActive = true;
    liveMjpegImg.src = `/video_feed?t=${Date.now()}`;
    if (!inReportView) {
      liveMjpegImg.classList.remove("hidden");
      videoFallback.classList.add("hidden");
    }
  }

  function disableMjpegFallback() {
    if (!mjpegFallbackActive) return;
    mjpegFallbackActive = false;
    if (liveMjpegImg) {
      liveMjpegImg.classList.add("hidden");
      liveMjpegImg.removeAttribute("src");
    }
  }

  let videoWsStarted = false;
  function connectWs() {
    if (unloading) return;
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws`);
    telemetryWs = ws;
    ws.onopen = () => {
      wsOpen = true;
      wsBackoffMs = 1000;
      stopHttpStateFallback();
      // Serialize /ws/video after /ws opens to prevent Firefox RFC 6455 per-host handshake contention
      if (!videoWsStarted) {
        videoWsStarted = true;
        connectVideoWs();
      }
    };
    ws.onmessage = (ev) => {
      try {
        applyState(JSON.parse(ev.data));
      } catch (_) {
        // ignore malformed frame
      }
    };
    ws.onclose = () => {
      wsOpen = false;
      if (!unloading) {
        startHttpStateFallback();
        const waitMs = wsBackoffMs;
        wsBackoffMs = Math.min(5000, Math.round(wsBackoffMs * 1.6));
        setTimeout(connectWs, waitMs);
      }
    };
    ws.onerror = () => {
      ws.close();
    };
  }

  function sendVideoAck() {
    if (videoWs && videoWs.readyState === WebSocket.OPEN) {
      try { videoWs.send("n"); } catch (_) {}
    }
  }

  function renderVideoBlob(blob) {
    if (!liveCtx || videoDecoding) {
      sendVideoAck();
      return;
    }
    videoDecoding = true;
    if (typeof createImageBitmap === "function") {
      createImageBitmap(blob)
        .then((bmp) => {
          if (liveCanvas.width !== bmp.width || liveCanvas.height !== bmp.height) {
            liveCanvas.width = bmp.width;
            liveCanvas.height = bmp.height;
            lastCamW = bmp.width;
            lastCamH = bmp.height;
            syncOutlineToCamera();
          }
          liveCtx.drawImage(bmp, 0, 0);
          bmp.close();
          if (mjpegFallbackActive) disableMjpegFallback();
          if (!videoHasFrame) {
            videoHasFrame = true;
            if (!inReportView) {
              liveCanvas.classList.remove("hidden");
              videoFallback.classList.add("hidden");
            }
          }
        })
        .catch(() => {})
        .finally(() => {
          videoDecoding = false;
          sendVideoAck();
        });
    } else {
      const url = URL.createObjectURL(blob);
      const img = new Image();
      img.onload = () => {
        if (liveCanvas.width !== img.naturalWidth || liveCanvas.height !== img.naturalHeight) {
          liveCanvas.width = img.naturalWidth;
          liveCanvas.height = img.naturalHeight;
          lastCamW = img.naturalWidth;
          lastCamH = img.naturalHeight;
          syncOutlineToCamera();
        }
        liveCtx.drawImage(img, 0, 0);
        URL.revokeObjectURL(url);
        if (mjpegFallbackActive) disableMjpegFallback();
        videoHasFrame = true;
        if (!inReportView) {
          liveCanvas.classList.remove("hidden");
          videoFallback.classList.add("hidden");
        }
        videoDecoding = false;
        sendVideoAck();
      };
      img.onerror = () => {
        URL.revokeObjectURL(url);
        videoDecoding = false;
        sendVideoAck();
      };
      img.src = url;
    }
  }

  function connectVideoWs() {
    if (unloading) return;
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/video`);
    ws.binaryType = "blob";
    videoWs = ws;
    ws.onopen = () => {
      videoBackoffMs = 1000;
    };
    ws.onmessage = (ev) => {
      if (ev.data instanceof Blob) {
        renderVideoBlob(ev.data);
      }
    };
    ws.onclose = () => {
      if (!unloading) {
        const waitMs = videoBackoffMs;
        videoBackoffMs = Math.min(5000, Math.round(videoBackoffMs * 1.6));
        setTimeout(connectVideoWs, waitMs);
      }
    };
    ws.onerror = () => {
      ws.close();
    };
  }

  window.addEventListener("resize", syncOutlineToCamera);
  syncOutlineToCamera();

  window.addEventListener("beforeunload", () => {
    unloading = true;
    stopHttpStateFallback();
    disableMjpegFallback();
    try { if (telemetryWs) telemetryWs.close(); } catch (_) {}
    try { if (videoWs) videoWs.close(); } catch (_) {}
  });

  // Initial state bootstrap + serialized WebSockets with automatic 2.5 s HTTP fallback
  fetch("/api/state")
    .then((r) => r.json())
    .then((st) => applyState(st))
    .catch(() => {});
  connectWs();
  setTimeout(() => {
    if (unloading) return;
    if (!wsOpen) startHttpStateFallback();
    if (!videoHasFrame && !mjpegFallbackActive && appState && appState.camera_running && !inReportView) {
      enableMjpegFallback();
    }
  }, 2500);
})();
