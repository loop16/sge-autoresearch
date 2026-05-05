#!/usr/bin/env python3
"""
AgentSmith web launcher:
- Runs tastytrade live candle feed + ML predictions in Python.
- Serves a local TradingView Lightweight Charts dashboard.
- Keeps terminal output focused on feed/model health and timing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
import warnings
from datetime import datetime, timedelta
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Inlined from src.world.calendars to keep this file self-contained.
NY = ZoneInfo("America/New_York")

def prev_business_day(d):
    wd = d.weekday()
    if wd == 0:
        return d - timedelta(days=3)
    if wd == 6:
        return d - timedelta(days=2)
    return d - timedelta(days=1)

from live_tastytrade_terminal import (
    CandleBar,
    LiveRangePredictor,
    LiveRangePredictorV2,
    PredictionSnapshot,
    PredictionTracker,
    TastytradeCandleFeed,
    _default_cache_path,
    _is_prediction_boundary_bar,
    _load_cached_bars,
    _prediction_event_end_indices,
    _project_model_range,
    cache_gap_repair_start,
    repair_cache_gaps_with_feed,
    recommended_cache_resume_start,
    _save_cached_bars,
    _tick_size_for_symbol,
    bucket_timestamp,
    ensure_sklearn_version,
    merge_bucket_bar,
    parse_interval_to_timedelta,
)

try:
    from live_prediction_engine import LivePredictionEngine
    _HAS_ENGINE = True
except ImportError:
    _HAS_ENGINE = False

try:
    from target_session_distribution import load_or_build_target_session_distribution
    _HAS_TARGET_SESSION_DISTRIBUTION = True
except ImportError:
    _HAS_TARGET_SESSION_DISTRIBUTION = False

try:
    from sklearn.exceptions import InconsistentVersionWarning  # type: ignore
except Exception:  # pragma: no cover
    InconsistentVersionWarning = None  # type: ignore


HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AgentSmith</title>
  <script src="https://unpkg.com/lightweight-charts@4.2.3/dist/lightweight-charts.standalone.production.js"></script>
  <style>
    @import url("https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Space+Grotesk:wght@500;600;700&display=swap");

    :root {
      --bg: #000000;
      --bg-2: #010101;
      --panel: #0a0a0a;
      --panel-2: #060606;
      --line: #1a1a1a;
      --line-soft: #222222;
      --text: #f0f0f0;
      --muted: #707070;
      --ok: #00b050;
      --warn: #ff9500;
      --bad: #ff3333;
      --brand: #ff8c00;
      --chip: #0d0d0d;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: "JetBrains Mono", "Consolas", "SF Mono", monospace;
      overflow: hidden;
    }
    .shell {
      height: 100vh;
      display: grid;
      grid-template-rows: minmax(0, 1fr) 220px;
      gap: 6px;
      padding: 6px;
    }
    .top {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 0;
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 6px 10px;
      gap: 10px;
    }
    .top-left {
      display: flex;
      align-items: center;
      gap: 10px;
      min-width: 0;
    }
    .brand {
      color: var(--brand);
      font-size: 34px;
      line-height: 1;
      font-weight: 700;
      letter-spacing: 0.2px;
    }
    .top-chips {
      display: flex;
      align-items: center;
      gap: 6px;
      flex-wrap: wrap;
    }
    .chip {
      font-family: "JetBrains Mono", "Consolas", monospace;
      font-size: 11px;
      letter-spacing: 0.25px;
      padding: 3px 7px;
      border-radius: 0;
      border: 1px solid #333333;
      color: #ff9500;
      background: #0a0a0a;
      white-space: nowrap;
      text-transform: uppercase;
    }
    .chip-cyan {
      border-color: #ff8c00;
      color: #ffb347;
      background: #0d0800;
    }
    .chip-ok {
      border-color: #00b050;
      color: #33cc66;
      background: #000d04;
    }
    .chip-wait {
      border-color: #ff9500;
      color: #ffb347;
      background: #0d0800;
    }
    .top-right {
      min-width: 220px;
      max-width: 58%;
      color: var(--muted);
      font-family: "JetBrains Mono", "Consolas", monospace;
      font-size: 12px;
      white-space: nowrap;
      overflow: hidden;
      text-overflow: ellipsis;
      text-align: right;
    }
    .main {
      min-height: 0;
      display: grid;
      grid-template-columns: 1fr 380px;
      gap: 6px;
    }
    .panel {
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 0;
      overflow: hidden;
      min-height: 0;
    }
    #chartWrap {
      position: relative;
      height: 100%;
      padding: 0;
    }
    #chartStack {
      position: relative;
      width: 100%;
      height: 100%;
      border-radius: 0;
      overflow: hidden;
      border: 1px solid var(--line-soft);
      background: var(--panel-2);
    }
    #chart {
      position: absolute;
      inset: 0;
      z-index: 1;
    }
    .overlay-canvas {
      position: absolute;
      inset: 0;
      width: 100%;
      height: 100%;
      pointer-events: none;
    }
    #overlayBack { z-index: 0; }
    #overlayFront { z-index: 2; }
    #overlayLabel {
      position: absolute;
      top: 8px;
      left: 8px;
      z-index: 3;
      color: #707070;
      font-size: 11px;
      letter-spacing: 0.2px;
      font-family: "JetBrains Mono", "Consolas", monospace;
      padding: 3px 7px;
      border-radius: 0;
      border: 1px solid #222222;
      background: rgba(0, 0, 0, 0.92);
      display: flex;
      align-items: center;
      gap: 10px;
      pointer-events: auto;
    }
    #overlayLabelText {
      white-space: nowrap;
    }
    .overlay-toolbar {
      display: inline-flex;
      align-items: center;
      gap: 4px;
    }
    .overlay-btn {
      appearance: none;
      border: 1px solid #2a2a2a;
      background: #050505;
      color: #8a8a8a;
      font-family: "JetBrains Mono", "Consolas", monospace;
      font-size: 10px;
      line-height: 1;
      padding: 4px 6px;
      border-radius: 0;
      cursor: pointer;
      text-transform: uppercase;
    }
    .overlay-btn.active {
      color: #f0f0f0;
      border-color: #ff9500;
      background: #120900;
    }
    .side {
      padding: 6px;
      overflow: auto;
      display: flex;
      flex-direction: column;
      gap: 6px;
      background: var(--panel-2);
    }
    .card {
      border: 1px solid #1a1a1a;
      border-radius: 0;
      background: #080808;
      padding: 8px;
    }
    .card-title {
      color: #ff9500;
      font-weight: 700;
      margin-bottom: 7px;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0.75px;
      font-family: "JetBrains Mono", "Consolas", monospace;
    }
    .kv {
      display: grid;
      grid-template-columns: 1fr auto;
      gap: 4px 8px;
      font-size: 13px;
      line-height: 1.25;
      font-family: "JetBrains Mono", "Consolas", monospace;
    }
    .k { color: var(--muted); }
    .v { color: var(--text); }
    .ok { color: var(--ok); }
    .warn { color: var(--warn); }
    .bad { color: var(--bad); }
    .rolling {
      min-height: 0;
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: 6px;
    }
    .roll-card {
      border: 1px solid #1a1a1a;
      border-radius: 0;
      background: #080808;
      padding: 6px;
      display: grid;
      grid-template-rows: auto auto minmax(0, 1fr);
      min-height: 0;
    }
    .roll-head {
      color: #ff9500;
      font-weight: 700;
      font-size: 12px;
      margin-bottom: 3px;
      text-align: center;
      letter-spacing: 0.35px;
      font-family: "JetBrains Mono", "Consolas", monospace;
    }
    .roll-counts {
      color: #cccccc;
      font-size: 12px;
      line-height: 1.22;
      margin-bottom: 5px;
      white-space: pre;
      font-family: "JetBrains Mono", "Consolas", monospace;
    }
    .roll-canvas {
      width: 100%;
      height: 100%;
      min-height: 118px;
      border-radius: 0;
      border: 1px solid #1a1a1a;
      background: #030303;
    }
    .matrix-note {
      color: #6f6f6f;
      font-size: 11px;
      line-height: 1.35;
      margin-bottom: 8px;
    }
    .matrix-wrap {
      overflow: auto;
      border: 1px solid #181818;
      background: #040404;
    }
    .matrix-table {
      width: 100%;
      border-collapse: collapse;
      font-size: 11px;
      line-height: 1.25;
      min-width: 760px;
    }
    .matrix-table th,
    .matrix-table td {
      border: 1px solid #151515;
      padding: 6px 7px;
      vertical-align: top;
      text-align: left;
    }
    .matrix-table thead th {
      position: sticky;
      top: 0;
      z-index: 1;
      background: #070707;
      color: #ff9500;
      font-weight: 700;
      text-transform: uppercase;
      letter-spacing: 0.45px;
    }
    .matrix-target {
      color: #f0f0f0;
      font-weight: 600;
    }
    .matrix-sub {
      color: #6f6f6f;
      font-size: 10px;
      margin-top: 3px;
    }
    .matrix-pct {
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 2px 8px;
      min-width: 150px;
    }
    .matrix-pct div {
      white-space: nowrap;
    }
    .pct-u { color: #00b050; }
    .pct-d { color: #ff3333; }
    .pct-i { color: #ff9500; }
    .pct-o { color: #a855f7; }
    .matrix-acc {
      white-space: nowrap;
      color: #d0d0d0;
    }
    @media (max-width: 1280px) {
      .main { grid-template-columns: 1fr; }
      .side { max-height: 36vh; }
      .top-right { max-width: 100%; }
      .rolling { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 860px) {
      .shell { grid-template-rows: minmax(0, 1fr) 360px; }
      .top {
        align-items: flex-start;
        flex-direction: column;
        justify-content: center;
      }
      .top-right {
        max-width: 100%;
        text-align: left;
      }
      .rolling { grid-template-columns: 1fr; }
    }
    @media (max-width: 1180px), (max-height: 760px) {
      .shell {
        grid-template-rows: minmax(0, 1fr);
      }
      .main {
        grid-template-columns: 1fr;
      }
      .side,
      .rolling {
        display: none;
      }
      #overlayLabel {
        max-width: calc(100% - 16px);
        overflow: hidden;
      }
      #overlayLabelText {
        overflow: hidden;
        text-overflow: ellipsis;
      }
      .overlay-toolbar {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        margin-left: 10px;
      }
      .overlay-mode-btn {
        border: 1px solid rgba(255,149,0,0.35);
        background: rgba(0,0,0,0.35);
        color: #9a9a9a;
        font: inherit;
        font-size: 11px;
        padding: 2px 8px;
        cursor: pointer;
      }
      .overlay-mode-btn.active {
        color: #ffb347;
        border-color: rgba(255,149,0,0.85);
        background: rgba(255,149,0,0.10);
      }
    }
  </style>
</head>
<body>
  <div class="shell">
    <div class="main">
        <div class="panel" id="chartWrap">
          <div id="chartStack">
            <canvas id="overlayBack" class="overlay-canvas"></canvas>
            <div id="chart"></div>
            <canvas id="overlayFront" class="overlay-canvas"></canvas>
            <div id="overlayLabel">
            <span id="overlayLabelText">SGE Bridge cut-1 live overlay + full dashed reference, history behind candles</span>
            <span class="overlay-toolbar">
              <button type="button" class="overlay-mode-btn active" data-overlay-mode="cut1" id="overlayModeCut1">Cut-1</button>
              <button type="button" class="overlay-mode-btn" data-overlay-mode="full" id="overlayModeFull">Full</button>
              <button type="button" class="overlay-mode-btn" data-overlay-mode="both" id="overlayModeBoth">Both</button>
            </span>
          </div>
        </div>
      </div>
      <div class="panel side">
        <div class="card">
          <div class="card-title">Feed</div>
          <div class="kv">
            <div class="k">Data Symbol</div><div class="v" id="dataSymbol">-</div>
            <div class="k">Model Symbol</div><div class="v" id="modelSymbol">-</div>
            <div class="k">Status</div><div class="v" id="feedStatus">-</div>
            <div class="k">Buffered</div><div class="v" id="buffered">-</div>
            <div class="k">Last Bar</div><div class="v" id="lastBar">-</div>
            <div class="k">Last OHLCV</div><div class="v" id="ohlcv">-</div>
          </div>
        </div>
        <div class="card">
          <div class="card-title">Prediction</div>
          <div class="kv">
            <div class="k">Primary</div><div class="v" id="predLabel">-</div>
            <div class="k">Model</div><div class="v" id="predModel">-</div>
            <div class="k">Range %</div><div class="v" id="predRange">-</div>
            <div class="k">Pred High / Low</div><div class="v" id="predHL">-</div>
            <div class="k">High 20 / 50 / 80</div><div class="v" id="predHighQ">-</div>
            <div class="k">Low 20 / 50 / 80</div><div class="v" id="predLowQ">-</div>
            <div class="k">Break High P</div><div class="v" id="pbh">-</div>
            <div class="k">Break Low P</div><div class="v" id="pbl">-</div>
            <div class="k">HF P</div><div class="v" id="phf">-</div>
            <div class="k">Possible (Ref)</div><div class="v" id="predPossible">-</div>
            <div class="k">Top #1</div><div class="v" id="predTop1">-</div>
            <div class="k">Top #2</div><div class="v" id="predTop2">-</div>
            <div class="k">4-Class Live (Cut-1)</div><div class="v" id="predAll4">-</div>
            <div class="k">4-Class Full Ref</div><div class="v" id="predCut4">-</div>
            <div class="k">Latency</div><div class="v" id="predLatency">-</div>
            <div class="k">Last Pred Time</div><div class="v" id="predTime">-</div>
          </div>
        </div>
        <div class="card">
          <div class="card-title">Rolling Accuracy</div>
          <div class="kv">
            <div class="k">Model</div><div class="v" id="accPrimaryLabel">-</div>
            <div class="k">Range (20/50)</div><div class="v" id="accRangePrimary">-</div>
            <div class="k">Model (20/50)</div><div class="v" id="accModelPrimary">-</div>
            <div class="k">BH (20/50)</div><div class="v" id="accBhPrimary">-</div>
            <div class="k">BL (20/50)</div><div class="v" id="accBlPrimary">-</div>
          </div>
        </div>
        <div class="card">
          <div class="card-title">Target Session Matrix</div>
          <div class="matrix-note" id="distNote">-</div>
          <div class="matrix-wrap">
            <table class="matrix-table">
              <thead>
                <tr>
                  <th>Target</th>
                  <th>Actual</th>
                  <th id="distPrimaryHead">Primary</th>
                  <th>Acc</th>
                </tr>
              </thead>
              <tbody id="distBody">
                <tr><td colspan="4" class="matrix-sub">Loading...</td></tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
    <div class="rolling">
      <div class="roll-card">
        <div class="roll-head">BH</div>
        <div class="roll-counts" id="rollBhCounts">20: -\n50: -</div>
        <canvas class="roll-canvas" id="rollBh"></canvas>
      </div>
      <div class="roll-card">
        <div class="roll-head">BL</div>
        <div class="roll-counts" id="rollBlCounts">20: -\n50: -</div>
        <canvas class="roll-canvas" id="rollBl"></canvas>
      </div>
      <div class="roll-card">
        <div class="roll-head">Model</div>
        <div class="roll-counts" id="rollModelCounts">20: -\n50: -</div>
        <canvas class="roll-canvas" id="rollModel"></canvas>
      </div>
      <div class="roll-card">
        <div class="roll-head">Range</div>
        <div class="roll-counts" id="rollRangeCounts">20: -\n50: -</div>
        <canvas class="roll-canvas" id="rollRange"></canvas>
      </div>
    </div>
  </div>
  <script>
    const chartEl = document.getElementById("chart");
    const backCanvas = document.getElementById("overlayBack");
    const frontCanvas = document.getElementById("overlayFront");
    const backCtx = backCanvas.getContext("2d");
    const frontCtx = frontCanvas.getContext("2d");
    let displayTz = "America/New_York";
    let userPinnedView = false;
    let suppressRangeListener = false;
    let lastViewportBarTs = null;
    let lastViewportPredTs = null;
    let overlayMode = "cut1";
    function buildTimeFormatter(tz) {
      return new Intl.DateTimeFormat("en-US", {
        timeZone: tz,
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        hour12: false
      });
    }
    function buildAxisTickFormatter(tz) {
      return new Intl.DateTimeFormat("en-US", {
        timeZone: tz,
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        hour12: false
      });
    }
    let axisDateFmt = buildTimeFormatter(displayTz);
    let axisTickFmt = buildAxisTickFormatter(displayTz);
    function toEpochSeconds(t) {
      if (typeof t === "number") return t;
      if (t && typeof t === "object" && t.year && t.month && t.day) {
        return Math.floor(Date.UTC(t.year, t.month - 1, t.day) / 1000);
      }
      return 0;
    }
    function intervalLabelFromSeconds(sec) {
      const s = Number(sec || 0);
      if (!Number.isFinite(s) || s <= 0) return "--";
      if (s % 3600 === 0) return `${Math.round(s / 3600)}h`;
      if (s % 60 === 0) return `${Math.round(s / 60)}m`;
      return `${Math.round(s)}s`;
    }
    const chart = LightweightCharts.createChart(chartEl, {
      layout: { background: { color: "rgba(0,0,0,0)" }, textColor: "#808080" },
      grid: {
        vertLines: { color: "rgba(255,255,255,0.04)" },
        horzLines: { color: "rgba(255,255,255,0.04)" }
      },
      rightPriceScale: { borderColor: "#333333", entireTextOnly: false },
      timeScale: {
        borderColor: "#333333",
        timeVisible: true,
        secondsVisible: false,
        rightOffset: 12,
        tickMarkFormatter: (time) => axisTickFmt.format(new Date(toEpochSeconds(time) * 1000))
      },
      localization: {
        locale: "en-US",
        timeFormatter: (time) => axisDateFmt.format(new Date(toEpochSeconds(time) * 1000))
      },
      handleScroll: true,
      handleScale: true,
      crosshair: {
        horzLine: { color: "rgba(255,153,0,0.40)" },
        vertLine: { color: "rgba(255,153,0,0.40)" }
      },
      autoSize: true
    });

    const candleSeries = chart.addCandlestickSeries({
      upColor: "#00b050",
      downColor: "#ff3333",
      borderVisible: true,
      wickUpColor: "#808080",
      wickDownColor: "#808080",
      borderUpColor: "#00b050",
      borderDownColor: "#ff3333"
    });

    const volumeSeries = chart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "",
      color: "rgba(255,140,0,0.25)"
    });
    volumeSeries.priceScale().applyOptions({
      scaleMargins: { top: 0.82, bottom: 0.00 }
    });

    const predHighSeries = chart.addLineSeries({
      color: "#ff9500",
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
      autoscaleInfoProvider: () => null
    });
    const predLowSeries = chart.addLineSeries({
      color: "#ff9500",
      lineWidth: 1,
      lineStyle: LightweightCharts.LineStyle.Dashed,
      priceLineVisible: false,
      lastValueVisible: false,
      autoscaleInfoProvider: () => null
    });
    let latestState = null;
    let fittedOnce = false;
    const DEFAULT_VISIBLE_BARS = 1440;
    const RIGHT_BUFFER_BARS = 12;
    const rollDefs = [
      { canvasId: "rollBh", countsId: "rollBhCounts", key: "hist_bh", color: "#ff9500", ma10Color: "rgba(255,255,255,0.70)", ma20Color: "rgba(255,140,0,0.60)" },
      { canvasId: "rollBl", countsId: "rollBlCounts", key: "hist_bl", color: "#00b050", ma10Color: "rgba(255,255,255,0.70)", ma20Color: "rgba(0,176,80,0.60)" },
      { canvasId: "rollModel", countsId: "rollModelCounts", key: "hist_model", color: "#ffb347", ma10Color: "rgba(255,255,255,0.70)", ma20Color: "rgba(255,179,71,0.60)" },
      { canvasId: "rollRange", countsId: "rollRangeCounts", key: "hist_range", color: "#ff6600", ma10Color: "rgba(255,255,255,0.70)", ma20Color: "rgba(255,102,0,0.60)" }
    ];

    function syncCanvasSizes() {
      const dpr = window.devicePixelRatio || 1;
      const w = chartEl.clientWidth;
      const h = chartEl.clientHeight;
      for (const c of [backCanvas, frontCanvas]) {
        c.width = Math.max(1, Math.floor(w * dpr));
        c.height = Math.max(1, Math.floor(h * dpr));
        c.style.width = `${w}px`;
        c.style.height = `${h}px`;
      }
      backCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
      frontCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }

    function modelBoxStyle(model, alpha = 0.16) {
      if (model === "UPSIDE") return { fill: `rgba(0,176,80,${alpha})`, stroke: "rgba(0,176,80,0.70)" };
      if (model === "DOWNSIDE") return { fill: `rgba(255,51,51,${alpha})`, stroke: "rgba(255,51,51,0.70)" };
      if (model === "INSIDE") return { fill: `rgba(255,149,0,${alpha})`, stroke: "rgba(255,149,0,0.70)" };
      return { fill: `rgba(168,85,247,${alpha})`, stroke: "rgba(168,85,247,0.80)" };
    }

    function compareBoxStyle(model, alpha = 0.08, strokeAlpha = 0.85) {
      if (model === "UPSIDE") return { fill: `rgba(0,176,80,${alpha})`, stroke: `rgba(0,176,80,${strokeAlpha})` };
      if (model === "DOWNSIDE") return { fill: `rgba(255,51,51,${alpha})`, stroke: `rgba(255,51,51,${strokeAlpha})` };
      if (model === "INSIDE") return { fill: `rgba(255,149,0,${alpha})`, stroke: `rgba(255,149,0,${strokeAlpha})` };
      return { fill: `rgba(168,85,247,${alpha})`, stroke: `rgba(168,85,247,${strokeAlpha})` };
    }

    function modelStrokeColor(model, alpha = 0.9) {
      if (model === "UPSIDE") return `rgba(0,176,80,${alpha})`;
      if (model === "DOWNSIDE") return `rgba(255,51,51,${alpha})`;
      if (model === "INSIDE") return `rgba(255,149,0,${alpha})`;
      return `rgba(168,85,247,${alpha})`;
    }

    function rangeBoxGeometry(startTs, endTs, low, high) {
      const x1 = chart.timeScale().timeToCoordinate(startTs);
      const x2 = chart.timeScale().timeToCoordinate(endTs);
      const yLow = candleSeries.priceToCoordinate(low);
      const yHigh = candleSeries.priceToCoordinate(high);
      if (x1 == null || x2 == null || yLow == null || yHigh == null) return null;
      const left = Math.min(x1, x2);
      const right = Math.max(x1, x2);
      const top = Math.min(yLow, yHigh);
      const bottom = Math.max(yLow, yHigh);
      const w = Math.max(1, right - left);
      const h = Math.max(1, bottom - top);
      return { left, right, top, bottom, w, h };
    }

    function drawRangeBox(ctx, startTs, endTs, low, high, fill, stroke, lineWidth = 1, dashed = false) {
      const geom = rangeBoxGeometry(startTs, endTs, low, high);
      if (!geom) return null;
      ctx.save();
      ctx.fillStyle = fill;
      ctx.strokeStyle = stroke;
      ctx.lineWidth = lineWidth;
      if (dashed) ctx.setLineDash([6, 4]);
      ctx.fillRect(geom.left, geom.top, geom.w, geom.h);
      ctx.strokeRect(geom.left, geom.top, geom.w, geom.h);
      ctx.restore();
      return geom;
    }

    function drawRangeEdges(ctx, startTs, endTs, low, high, stroke, lineWidth = 1, dashed = false, alphaScale = 1.0) {
      const geom = rangeBoxGeometry(startTs, endTs, low, high);
      if (!geom) return null;
      const edgeColor = colorWithAlpha(stroke, Math.max(0.2, alphaScale), stroke);
      ctx.save();
      ctx.strokeStyle = edgeColor;
      ctx.lineWidth = lineWidth;
      if (dashed) ctx.setLineDash([6, 4]);
      ctx.beginPath();
      ctx.moveTo(geom.left, geom.top);
      ctx.lineTo(geom.right, geom.top);
      ctx.moveTo(geom.left, geom.bottom);
      ctx.lineTo(geom.right, geom.bottom);
      ctx.stroke();
      ctx.restore();
      return geom;
    }

    function drawLabel(ctx, text, x, y, color) {
      ctx.save();
      ctx.font = "11px SF Mono, Monaco, Menlo, Consolas, monospace";
      ctx.fillStyle = color;
      ctx.fillText(text, x, y);
      ctx.restore();
    }

    function drawConfidenceBadge(ctx, geom, text, color, dashed = false) {
      if (!geom || !text) return;
      if (geom.w < 34 || geom.h < 14) return;
      ctx.save();
      ctx.font = "10px SF Mono, Monaco, Menlo, Consolas, monospace";
      const padX = 4;
      const padY = 2;
      const labelW = ctx.measureText(text).width + padX * 2;
      const labelH = 14;
      const x = Math.max(geom.left + 2, Math.min(geom.right - labelW - 2, geom.left + 2));
      const y = geom.top + 2;
      ctx.fillStyle = "rgba(0,0,0,0.82)";
      ctx.strokeStyle = color;
      ctx.lineWidth = 1;
      if (dashed) ctx.setLineDash([4, 3]);
      ctx.fillRect(x, y, labelW, labelH);
      ctx.strokeRect(x, y, labelW, labelH);
      ctx.setLineDash([]);
      ctx.fillStyle = color;
      ctx.fillText(text, x + padX, y + 10);
      ctx.restore();
    }

    function parseMqvaLevels(mqva) {
      if (!mqva) return null;
      const high = mqva.high || {};
      const low = mqva.low || {};
      const closeMedian = Number(mqva.median_close);
      const out = {
        high20: Number(high["0.20"]),
        high50: Number(high["0.50"]),
        high80: Number(high["0.80"]),
        low20: Number(low["0.20"]),
        low50: Number(low["0.50"]),
        low80: Number(low["0.80"]),
        medianClose: closeMedian,
      };
      if (!Object.values(out).every((v) => Number.isFinite(v))) return null;
      return out;
    }

    function fmtBand(low, high) {
      if (!Number.isFinite(Number(low)) || !Number.isFinite(Number(high))) return "-";
      return `${Number(low).toFixed(2)} .. ${Number(high).toFixed(2)}`;
    }

    function colorWithAlpha(color, alpha, fallback = `rgba(255,149,0,${alpha})`) {
      if (!color) return fallback;
      if (color.startsWith("rgba(")) {
        return color.replace(/rgba\(([^)]+),\s*[\d.]+\)/, `rgba($1,${alpha})`);
      }
      if (color.startsWith("rgb(")) {
        return color.replace("rgb(", "rgba(").replace(")", `,${alpha})`);
      }
      const hex = color.trim();
      if (/^#([0-9a-fA-F]{6})$/.test(hex)) {
        const r = parseInt(hex.slice(1, 3), 16);
        const g = parseInt(hex.slice(3, 5), 16);
        const b = parseInt(hex.slice(5, 7), 16);
        return `rgba(${r},${g},${b},${alpha})`;
      }
      return fallback;
    }

    function drawMqvaBands(ctx, startTs, endTs, mqva, color, dashed = false, alphaScale = 1.0, showLabels = false) {
      const levels = parseMqvaLevels(mqva);
      if (!levels) return;
      const x1 = chart.timeScale().timeToCoordinate(startTs);
      const x2 = chart.timeScale().timeToCoordinate(endTs);
      if (x1 == null || x2 == null) return;

      const specs = [
        { key: "high20", value: levels.high20, color: colorWithAlpha("#7CFC9A", 0.55 * alphaScale), width: 1, dash: dashed ? [4, 3] : [5, 4], label: "H20" },
        { key: "high50", value: levels.high50, color: colorWithAlpha("#00C853", 0.95 * alphaScale), width: 1.8, dash: dashed ? [4, 3] : [], label: "H50" },
        { key: "high80", value: levels.high80, color: colorWithAlpha("#2E7D32", 0.75 * alphaScale), width: 1, dash: dashed ? [4, 3] : [2, 3], label: "H80" },
        { key: "low20", value: levels.low20, color: colorWithAlpha("#FF8A80", 0.55 * alphaScale), width: 1, dash: dashed ? [4, 3] : [5, 4], label: "L20" },
        { key: "low50", value: levels.low50, color: colorWithAlpha("#FF5252", 0.95 * alphaScale), width: 1.8, dash: dashed ? [4, 3] : [], label: "L50" },
        { key: "low80", value: levels.low80, color: colorWithAlpha("#C62828", 0.75 * alphaScale), width: 1, dash: dashed ? [4, 3] : [2, 3], label: "L80" },
      ];

      for (const spec of specs) {
        const y = candleSeries.priceToCoordinate(spec.value);
        if (y == null) continue;
        ctx.save();
        ctx.strokeStyle = spec.color;
        ctx.lineWidth = spec.width;
        ctx.setLineDash(spec.dash);
        ctx.beginPath();
        ctx.moveTo(x1, y);
        ctx.lineTo(x2, y);
        ctx.stroke();
        ctx.restore();

        if (showLabels) {
          drawLabel(ctx, `${spec.label} ${Number(spec.value).toFixed(2)}`, x2 + 6, Math.max(14, y - 2), spec.color);
        }
      }
    }

    function formatProjectionModels(models) {
      const rows = Array.isArray(models) ? models : [];
      if (!rows.length) return "-";
      return rows.map((m) => {
        const prob = (Number(m.prob || 0) * 100).toFixed(1);
        return `${m.model} ${prob}% | ${Number(m.low).toFixed(2)} .. ${Number(m.high).toFixed(2)}`;
      }).join("\\n");
    }

    function drawClassProjectionSet(ctx, projection, dashed = false, alphaScale = 1.0) {
      if (!(projection && Array.isArray(projection.models) && projection.models.length)) return;
      const rows = projection.models.slice();
      for (let i = rows.length - 1; i >= 0; i--) {
        const row = rows[i];
        const rank = i;
        const width = Math.max(1, 1.8 - rank * 0.2);
        const alpha = Math.max(0.35, alphaScale * (1.0 - rank * 0.14));
        drawRangeEdges(
          ctx,
          projection.start_ts,
          projection.end_ts,
          row.low,
          row.high,
          modelStrokeColor(row.model, Math.max(0.45, alpha)),
          width,
          dashed,
          alpha
        );
      }
    }

    function rollingCounter(values, windowSize, threshold = 0.5) {
      const vals = (values || []).slice(-windowSize);
      if (!vals.length) return { correct: 0, total: 0, pct: 0 };
      let correct = 0;
      for (const v of vals) if (Number(v) >= threshold) correct++;
      const pct = Math.round((correct / vals.length) * 100);
      return { correct, total: vals.length, pct };
    }

    function movingAverage(values, period) {
      const out = [];
      const p = Math.max(1, Number(period || 1));
      for (let i = 0; i < values.length; i++) {
        if (i < p - 1) {
          out.push(null);
          continue;
        }
        let sum = 0;
        for (let j = i - p + 1; j <= i; j++) sum += Number(values[j]);
        out.push(sum / p);
      }
      return out;
    }

    function drawMaLine(ctx, vals, xFn, yFn, color, lineWidth = 1.2, dash = []) {
      if (!Array.isArray(vals) || !vals.length) return;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = lineWidth;
      if (Array.isArray(dash) && dash.length) ctx.setLineDash(dash);
      let started = false;
      for (let i = 0; i < vals.length; i++) {
        const v = vals[i];
        if (v == null || !Number.isFinite(v)) continue;
        const xx = xFn(i);
        const yy = yFn(v);
        if (!started) {
          ctx.beginPath();
          ctx.moveTo(xx, yy);
          started = true;
        } else {
          ctx.lineTo(xx, yy);
        }
      }
      if (started) ctx.stroke();
      ctx.restore();
    }

    function drawPoint(ctx, x, y, size, color, square = false) {
      ctx.save();
      ctx.fillStyle = color;
      if (square) {
        ctx.fillRect(x - size, y - size, size * 2, size * 2);
      } else {
        ctx.beginPath();
        ctx.arc(x, y, size, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    function formatRollingCounts(label, values) {
      const c20 = rollingCounter(values, 20, 0.5);
      const c50 = rollingCounter(values, 50, 0.5);
      const ma10 = movingAverage(values, 10);
      const ma20 = movingAverage(values, 20);
      const ma10Last = ma10.length ? ma10[ma10.length - 1] : null;
      const ma20Last = ma20.length ? ma20[ma20.length - 1] : null;
      return {
        text: `${label} 20: ${c20.correct}/${c20.total} (${c20.pct}%) | 50: ${c50.correct}/${c50.total} (${c50.pct}%)`,
        ma10Text: (ma10Last == null || !Number.isFinite(ma10Last)) ? "-" : ma10Last.toFixed(3),
        ma20Text: (ma20Last == null || !Number.isFinite(ma20Last)) ? "-" : ma20Last.toFixed(3),
        ma10,
        ma20
      };
    }

    function drawRollingPanel(def, primaryValues, primaryLabel) {
      const canvas = document.getElementById(def.canvasId);
      const countsEl = document.getElementById(def.countsId);
      if (!canvas || !countsEl) return;
      const arr = Array.isArray(primaryValues) ? primaryValues.map((x) => Number(x)).filter((x) => Number.isFinite(x)) : [];
      const pStats = formatRollingCounts(primaryLabel, arr);
      countsEl.textContent = `${pStats.text}\nMA10 ${primaryLabel}: ${pStats.ma10Text}\nMA20 ${primaryLabel}: ${pStats.ma20Text}`;

      const dpr = window.devicePixelRatio || 1;
      const w = canvas.clientWidth || 260;
      const h = canvas.clientHeight || 130;
      canvas.width = Math.max(1, Math.floor(w * dpr));
      canvas.height = Math.max(1, Math.floor(h * dpr));
      const ctx = canvas.getContext("2d");
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);

      const left = 34;
      const right = w - 8;
      const top = 8;
      const bottom = h - 12;
      const y = (v) => bottom - Math.max(0, Math.min(1, v)) * (bottom - top);
      const x = (i, n) => left + ((n <= 1 ? 0 : i / (n - 1)) * (right - left));

      ctx.strokeStyle = "rgba(255,149,0,0.25)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(left, top);
      ctx.lineTo(left, bottom);
      ctx.stroke();

      for (const lvl of [0.75, 0.5]) {
        const yy = y(lvl);
        ctx.strokeStyle = "rgba(255,149,0,0.18)";
        ctx.setLineDash([2, 6]);
        ctx.beginPath();
        ctx.moveTo(left, yy);
        ctx.lineTo(right, yy);
        ctx.stroke();
      }
      ctx.setLineDash([]);

      ctx.fillStyle = "rgba(180,180,180,0.80)";
      ctx.font = "11px SF Mono, Monaco, Menlo, Consolas, monospace";
      ctx.fillText("1.00", 2, y(1.0) + 4);
      ctx.fillText("0.75", 2, y(0.75) + 4);
      ctx.fillText("0.50", 2, y(0.5) + 4);
      ctx.fillText("0.00", 2, y(0.0) + 4);

      if (!arr.length) return;
      if (arr.length >= 10) {
        drawMaLine(
          ctx,
          pStats.ma10,
          (i) => x(i, arr.length),
          (v) => y(v),
          def.ma10Color || "rgba(255,198,120,0.95)",
          1.2,
          []
        );
      }
      if (arr.length >= 20) {
        drawMaLine(
          ctx,
          pStats.ma20,
          (i) => x(i, arr.length),
          (v) => y(v),
          def.ma20Color || "rgba(151,210,255,0.95)",
          1.4,
          [6, 3]
        );
      }
      const recentCut = Math.max(0, arr.length - 20);
      for (let i = 0; i < arr.length; i++) {
        const xx = x(i, arr.length);
        const yy = y(arr[i]);
        const recent = i >= recentCut;
        drawPoint(ctx, xx, yy, recent ? 3 : 2.5, recent ? def.color : "rgba(180,180,180,0.60)", false);
      }
    }

    function drawRollingPanels(state) {
      const primaryLabel = state && state.model_label ? state.model_label : "Primary";
      for (const def of rollDefs) {
        drawRollingPanel(def, state ? state[def.key] : [], primaryLabel);
      }
    }

    function pctMarkup(dist) {
      const d = dist || {};
      return `
        <div class="matrix-pct">
          <div class="pct-u">U ${Number(d.UPSIDE || 0).toFixed(1)}%</div>
          <div class="pct-d">D ${Number(d.DOWNSIDE || 0).toFixed(1)}%</div>
          <div class="pct-i">I ${Number(d.INSIDE || 0).toFixed(1)}%</div>
          <div class="pct-o">O ${Number(d.OUTSIDE || 0).toFixed(1)}%</div>
        </div>
      `;
    }

    function renderTargetSessionMatrix(state) {
      const noteEl = document.getElementById("distNote");
      const bodyEl = document.getElementById("distBody");
      const primaryHeadEl = document.getElementById("distPrimaryHead");
      if (!noteEl || !bodyEl || !primaryHeadEl) return;
      const payload = state ? (state.session_distribution || null) : null;
      primaryHeadEl.textContent = (payload && payload.primary_model_label) ? payload.primary_model_label : "Primary";
      if (!(payload && Array.isArray(payload.rows) && payload.rows.length)) {
        noteEl.textContent = "Target-session distribution unavailable.";
        bodyEl.innerHTML = `<tr><td colspan="4" class="matrix-sub">No diagnostic rows.</td></tr>`;
        return;
      }
      noteEl.textContent = payload.note || "";
      bodyEl.innerHTML = payload.rows.map((row) => {
        return `
          <tr>
            <td>
              <div class="matrix-target">${row.target_label || row.target_session || "-"}</div>
              <div class="matrix-sub">${row.display_name || ""}</div>
              <div class="matrix-sub">from ${row.predictor_session || "-"} | n=${row.sample_count || 0}</div>
            </td>
            <td>${pctMarkup(row.actual_pct)}</td>
            <td>${pctMarkup(row.primary_pct)}</td>
            <td class="matrix-acc">
              ${Number(row.primary_acc || 0).toFixed(1)}%
            </td>
          </tr>
        `;
      }).join("");
    }

    function setProjectionSeries(state) {
      predHighSeries.setData([]);
      predLowSeries.setData([]);
    }

    function setOverlayMode(mode) {
      const next = (mode === "full" || mode === "both") ? mode : "cut1";
      overlayMode = next;
      for (const btn of document.querySelectorAll(".overlay-mode-btn")) {
        btn.classList.toggle("active", btn.dataset.overlayMode === overlayMode);
      }
      if (latestState) drawOverlays(latestState);
    }

    function drawOverlays(state) {
      if (!state) return;
      const w = chartEl.clientWidth;
      const h = chartEl.clientHeight;
      backCtx.clearRect(0, 0, w, h);
      frontCtx.clearRect(0, 0, w, h);

      const previewActive = !!state.preview_active;
      const fullProj = state.preview_projection || state.current_projection || null;
      const cutProj = state.cutshort_projection || null;
      const proj = overlayMode === "full"
        ? (fullProj || state.active_projection || null)
        : (overlayMode === "both" ? (cutProj || fullProj || state.active_projection || null) : (cutProj || state.active_projection || fullProj || null));
      const refProj = overlayMode === "both" && cutProj && fullProj ? fullProj : null;
      const currentPred = overlayMode === "full"
        ? (state.preview_prediction || state.last_prediction || null)
        : (state.cutshort_prediction || state.preview_prediction || state.last_prediction || null);
      const currentPredTs = Number(((overlayMode !== "full" ? state.cutshort_prediction_boundary_ts : null) || (previewActive ? state.preview_prediction_ts : state.last_prediction_ts) || 0));
      const currentStartTs = (proj && Number.isFinite(Number(proj.start_ts))) ? Number(proj.start_ts) : null;
      const currentSessionKey = currentPred && currentPred.session_key ? String(currentPred.session_key) : "";
      const fullEvents = state.prediction_events || [];
      const cutEvents = state.cutshort_prediction_events || [];
      const events = overlayMode === "full" ? fullEvents : cutEvents;
      const refEvents = overlayMode === "both" ? fullEvents : [];
      const latestTs = state.last_bar_ts || (state.bars.length ? state.bars[state.bars.length - 1].time : null);
      function drawHistoryEvents(ctx, sourceEvents, dashed, alphaScale) {
        if (!(sourceEvents.length && latestTs)) return;
        for (let i = 0; i < sourceEvents.length; i++) {
          const ev = sourceEvents[i];
          const evTs = Number(ev.ts || 0);
          const evStartTs = Number(ev.start_ts || 0);
          const evSessionKey = ev.session_key ? String(ev.session_key) : "";
          const isCurrentEvent = (
            (currentSessionKey && evSessionKey && evSessionKey === currentSessionKey) ||
            (currentPredTs && evTs === currentPredTs) ||
            (!currentSessionKey && currentStartTs != null && evStartTs === currentStartTs)
          );
          if (isCurrentEvent) {
            continue;
          }
          const nextTs = (i + 1 < sourceEvents.length) ? sourceEvents[i + 1].ts : latestTs;
          const startTs = evStartTs;
          const endTs = Number(ev.end_ts || nextTs || 0);
          const drawEndTs = Math.min(Number(latestTs), endTs);
          if (!(Number.isFinite(startTs) && Number.isFinite(drawEndTs) && startTs < drawEndTs)) continue;
          if (Array.isArray(ev.models) && ev.models.length) {
            drawClassProjectionSet(ctx, {
              start_ts: startTs,
              end_ts: drawEndTs,
              models: ev.models,
              mqva: ev.mqva || null,
            }, dashed, alphaScale);
          } else {
            const st = modelBoxStyle(ev.predicted_model, 0.13);
            if (ev.mqva) {
              drawMqvaBands(ctx, startTs, drawEndTs, ev.mqva, st.stroke, dashed, 0.8 * alphaScale, false);
            } else {
              drawRangeEdges(ctx, startTs, drawEndTs, ev.predicted_low, ev.predicted_high, st.stroke, 1, dashed, 0.45 * alphaScale);
            }
          }
        }
      }
      if (latestTs) {
        drawHistoryEvents(backCtx, events, false, 0.34);
        if (refEvents.length) {
          drawHistoryEvents(backCtx, refEvents, true, 0.22);
        }
      }

      function drawForwardProjection(prefix, projection, dash) {
        if (!(projection && Array.isArray(projection.models) && projection.models.length)) return;
        if (!projection.mqva) {
          drawClassProjectionSet(frontCtx, projection, !!dash, 1.0);
        }
        const x = chart.timeScale().timeToCoordinate(projection.end_ts);
        if (x == null) return;
        const rows = projection.models.slice();
        for (let i = 0; i < rows.length; i++) {
          const row = rows[i];
          const y = candleSeries.priceToCoordinate(Number(row.high));
          if (y == null) continue;
          drawLabel(
            frontCtx,
            `${prefix} #${i + 1} ${row.model} ${(Number(row.prob || 0) * 100).toFixed(1)}%`,
            x + 6,
            Math.max(16, y + (i * 18) - 8),
            modelStrokeColor(row.model, 0.95)
          );
        }
      }

      if (proj && Array.isArray(proj.models) && proj.models.length) {
        drawForwardProjection(
          `${state.model_label || "SGE Bridge"} ${overlayMode === "full" ? "FULL" : "CUT-1"}${previewActive ? " PREVIEW" : ""}`,
          proj,
          previewActive || overlayMode === "full"
        );
        if (proj.mqva) {
          drawMqvaBands(frontCtx, proj.start_ts, proj.end_ts, proj.mqva, previewActive ? "rgba(255,180,90,0.85)" : "rgba(255,149,0,0.95)", !!previewActive, 1.0, true);
        }
      }
      if (refProj && refProj.top1 && refProj.top2) {
        if (!refProj.mqva) {
          drawClassProjectionSet(frontCtx, refProj, true, 0.62);
        } else {
          drawMqvaBands(frontCtx, refProj.start_ts, refProj.end_ts, refProj.mqva, "rgba(208,208,208,0.82)", true, 0.72, false);
        }
        const x = chart.timeScale().timeToCoordinate(refProj.end_ts);
        const y = candleSeries.priceToCoordinate(refProj.top1.low);
        if (x != null && y != null) {
          drawLabel(frontCtx, "FULL", x + 6, Math.max(46, y + 24), "#d0d0d0");
        }
      }
    }

    function setText(id, value, className) {
      const el = document.getElementById(id);
      if (!el) return;
      el.textContent = value;
      if (className) el.className = "v " + className;
      else el.className = "v";
    }

    function fmtTs(ts) {
      if (!ts) return "-";
      return new Date(ts * 1000).toLocaleString("en-US", {
        timeZone: displayTz,
        hour12: false
      });
    }

    async function refresh() {
      try {
        const res = await fetch("/api/state", { cache: "no-store" });
        if (!res.ok) throw new Error("HTTP " + res.status);
        const s = await res.json();
        latestState = s;
        if (s.display_tz && s.display_tz !== displayTz) {
          displayTz = s.display_tz;
          axisDateFmt = buildTimeFormatter(displayTz);
          axisTickFmt = buildAxisTickFormatter(displayTz);
          chart.applyOptions({
            localization: {
              locale: "en-US",
              timeFormatter: (time) => axisDateFmt.format(new Date(toEpochSeconds(time) * 1000))
            },
            timeScale: {
              tickMarkFormatter: (time) => axisTickFmt.format(new Date(toEpochSeconds(time) * 1000))
            },
          });
        }

        const bars = Array.isArray(s.bars) ? s.bars : [];
        const futureWs = Array.isArray(s.future_whitespace_times) ? s.future_whitespace_times.map((t) => ({ time: t })) : [];
        candleSeries.setData(bars.concat(futureWs));
        const vol = bars.map((b) => ({
          time: b.time,
          value: b.volume || 0,
          color: b.close >= b.open ? "rgba(0,176,80,0.35)" : "rgba(255,51,51,0.35)"
        }));
        volumeSeries.setData(vol);
        setProjectionSeries(s);

        setText("dataSymbol", s.data_symbol || "-");
        setText("modelSymbol", s.model_symbol || "-");
        setText("feedStatus", s.feed_connected ? "Connected" : "Waiting", s.feed_connected ? "ok" : "warn");
        setText("buffered", `${s.buffered_count}/${s.target_backfill}`);
        setText("lastBar", fmtTs(s.last_bar_ts));
        const chipSymbol = document.getElementById("chipSymbol");
        const chipInterval = document.getElementById("chipInterval");
        const chipFeed = document.getElementById("chipFeed");
        if (chipSymbol) chipSymbol.textContent = `DATA ${s.data_symbol || "--"}`;
        if (chipInterval) chipInterval.textContent = `INT ${intervalLabelFromSeconds(s.interval_seconds)}`;
        if (chipFeed) {
          chipFeed.textContent = s.feed_connected ? "FEED LIVE" : "FEED WAIT";
          chipFeed.className = `chip ${s.feed_connected ? "chip-ok" : "chip-wait"}`;
        }
        const overlayLabel = document.getElementById("overlayLabelText");
        if (overlayLabel) {
          const primaryName = s.model_label || "Primary";
          const overlayModeLabel = overlayMode === "full" ? "full live overlay" : (overlayMode === "both" ? "cut-1 + full live overlay" : "cut-1 live overlay");
          overlayLabel.textContent = `${primaryName} ${overlayModeLabel}, history behind candles`;
        }

        if (s.last_bar) {
          setText(
            "ohlcv",
            `${s.last_bar.open.toFixed(2)} / ${s.last_bar.high.toFixed(2)} / ${s.last_bar.low.toFixed(2)} / ${s.last_bar.close.toFixed(2)} / ${Math.round(s.last_bar.volume)}`
          );
        } else {
          setText("ohlcv", "-");
        }

        const fullPrediction = s.preview_prediction || s.last_prediction || null;
        const fullProjection = s.preview_projection || s.current_projection || null;
        const cutPrediction = s.cutshort_prediction || null;
        const cutProjection = s.cutshort_projection || null;
        const activePrediction = overlayMode === "full"
          ? (fullPrediction || s.active_prediction || null)
          : (overlayMode === "both" ? (cutPrediction || fullPrediction || s.active_prediction || null) : (cutPrediction || s.active_prediction || fullPrediction || null));
        const activeProjection = overlayMode === "full"
          ? (fullProjection || s.active_projection || null)
          : (overlayMode === "both" ? (cutProjection || fullProjection || s.active_projection || null) : (cutProjection || s.active_projection || fullProjection || null));
        const activePredictionTs = overlayMode === "full"
          ? (s.preview_prediction_ts || s.last_prediction_ts || null)
          : (s.cutshort_prediction_boundary_ts || s.active_prediction_ts || s.preview_prediction_ts || s.last_prediction_ts || null);
        const activePredictionLatencyMs = overlayMode === "full"
          ? (s.preview_prediction_latency_ms || s.last_prediction_latency_ms || null)
          : (s.cutshort_prediction_latency_ms || s.active_prediction_latency_ms || s.preview_prediction_latency_ms || s.last_prediction_latency_ms || null);
        const previewActive = !!s.preview_active;
        if (activePrediction) {
          const p = activePrediction;
          const proj = activeProjection || null;
          const projTop = (proj && proj.top1) ? [proj.top1, (proj.top2 || proj.top1)] : null;
          const tm = projTop || (p.top_two_models || []);
          const activeTop = tm.length ? tm[0] : null;
          const pMqva = parseMqvaLevels((proj && proj.mqva) || p.mqva);
          setText("predLabel", `${s.model_label || "-"}${previewActive ? " (Preview)" : ""} (${overlayMode === "full" ? "Full Live" : (overlayMode === "both" ? "Cut-1 Live" : "Cut-1 Live")})`);
          setText("predModel", p.predicted_model || "-");
          setText("predRange", (p.predicted_range_pct || 0).toFixed(3));
          if (activeTop) {
            setText("predHL", `${Number(activeTop.high).toFixed(2)} / ${Number(activeTop.low).toFixed(2)}`);
          } else {
            setText("predHL", `${p.predicted_high.toFixed(2)} / ${p.predicted_low.toFixed(2)}`);
          }
          setText("predHighQ", pMqva ? `${pMqva.high20.toFixed(2)} / ${pMqva.high50.toFixed(2)} / ${pMqva.high80.toFixed(2)}` : "-");
          setText("predLowQ", pMqva ? `${pMqva.low20.toFixed(2)} / ${pMqva.low50.toFixed(2)} / ${pMqva.low80.toFixed(2)}` : "-");
          setText("pbh", (p.p_bh || 0).toFixed(3));
          setText("pbl", (p.p_bl || 0).toFixed(3));
          setText("phf", (p.p_hf || 0).toFixed(3));
          const possible = (proj && Array.isArray(proj.possible_models) && proj.possible_models.length)
            ? proj.possible_models.join(", ")
            : "-";
          setText("predPossible", possible);
          if (tm.length > 0) {
            setText("predTop1", `${tm[0].model} ${(tm[0].prob * 100).toFixed(1)}% | ${tm[0].low.toFixed(2)} .. ${tm[0].high.toFixed(2)}`);
          } else {
            setText("predTop1", "-");
          }
          if (tm.length > 1) {
            setText("predTop2", `${tm[1].model} ${(tm[1].prob * 100).toFixed(1)}% | ${tm[1].low.toFixed(2)} .. ${tm[1].high.toFixed(2)}`);
          } else {
            setText("predTop2", "-");
          }
          setText("predAll4", formatProjectionModels((proj && proj.models) ? proj.models : tm));
          setText("predCut4", formatProjectionModels(fullProjection ? fullProjection.models : []));
          setText("predLatency", activePredictionLatencyMs ? `${activePredictionLatencyMs.toFixed(1)} ms` : "-");
          setText("predTime", `${fmtTs(activePredictionTs)}${previewActive ? " PREVIEW" : ""}${overlayMode === "full" ? " FULL" : " CUT-1"}`);
        } else {
          setText("predLabel", s.model_label || "-");
          setText("predModel", "-");
          setText("predRange", "-");
          setText("predHL", "-");
          setText("predHighQ", "-");
          setText("predLowQ", "-");
          setText("pbh", "-");
          setText("pbl", "-");
          setText("phf", "-");
          setText("predPossible", "-");
          setText("predTop1", "-");
          setText("predTop2", "-");
          setText("predAll4", "-");
          setText("predCut4", "-");
          setText("predLatency", "-");
          setText("predTime", "-");
        }

        const pair = (a, b) => {
          const aa = (a == null) ? "-" : a.toFixed(3);
          const bb = (b == null) ? "-" : b.toFixed(3);
          return `${aa} / ${bb}`;
        };
        setText("accPrimaryLabel", s.model_label || "-");
        setText("accRangePrimary", pair(s.acc_range_20, s.acc_range_50));
        setText("accModelPrimary", pair(s.acc_model_20, s.acc_model_50));
        setText("accBhPrimary", pair(s.acc_bh_20, s.acc_bh_50));
        setText("accBlPrimary", pair(s.acc_bl_20, s.acc_bl_50));
        renderTargetSessionMatrix(s);

        const statusLine = document.getElementById("statusLine");
        if (statusLine) {
          statusLine.textContent = `${s.status || ""} | last update ${new Date().toLocaleTimeString()}`;
        }
        const barChanged = s.last_bar_ts && s.last_bar_ts !== lastViewportBarTs;
        const activePredTs = s.active_prediction_ts || s.preview_prediction_ts || s.last_prediction_ts || null;
        const predChanged = activePredTs && activePredTs !== lastViewportPredTs;
        if ((!fittedOnce && bars.length > 30) || ((!userPinnedView) && (barChanged || predChanged))) {
          const totalPoints = bars.length + futureWs.length;
          const visibleBars = Math.max(260, Math.min(DEFAULT_VISIBLE_BARS, totalPoints || 260));
          const to = totalPoints + RIGHT_BUFFER_BARS;
          const from = Math.max(-0.5, to - visibleBars);
          suppressRangeListener = true;
          chart.timeScale().setVisibleLogicalRange({ from, to });
          suppressRangeListener = false;
          fittedOnce = true;
          lastViewportBarTs = s.last_bar_ts || null;
          lastViewportPredTs = activePredTs || null;
        }
        drawOverlays(s);
        drawRollingPanels(s);
      } catch (err) {
        const statusLine = document.getElementById("statusLine");
        if (statusLine) {
          statusLine.textContent = "UI refresh error: " + err.message;
        }
      }
    }

    chart.timeScale().subscribeVisibleTimeRangeChange(() => {
      if (!suppressRangeListener && fittedOnce) {
        // Any direct pan/zoom after initial load should stop auto-follow.
        userPinnedView = true;
      }
      if (latestState) drawOverlays(latestState);
    });

    chartEl.addEventListener("dblclick", () => {
      userPinnedView = false;
    });
    for (const btn of document.querySelectorAll(".overlay-mode-btn")) {
      btn.addEventListener("click", () => setOverlayMode(btn.dataset.overlayMode || "cut1"));
    }

    const ro = new ResizeObserver(() => {
      chart.resize(chartEl.clientWidth, chartEl.clientHeight);
      syncCanvasSizes();
      if (latestState) drawOverlays(latestState);
      drawRollingPanels(latestState);
    });
    ro.observe(chartEl);
    syncCanvasSizes();
    setOverlayMode("cut1");
    drawRollingPanels(null);
    refresh();
    setInterval(refresh, 1000);
  </script>
</body>
</html>
"""


_PREDICTION_START_FROM_BOUNDARY_HHMM: Dict[int, tuple[int, int, int]] = {
    1925: (19, 30, 0),
    255: (3, 0, 0),
    355: (4, 0, 0),
    625: (6, 30, 0),
    825: (8, 30, 0),
    925: (9, 30, 0),
    1025: (10, 30, 0),
    1225: (12, 30, 0),
    1425: (14, 30, 0),
    1555: (19, 30, 0),
}

_PREDICTION_END_FROM_BOUNDARY_HHMM: Dict[int, tuple[int, int, int]] = {
    1925: (2, 55, 1),
    255: (3, 55, 0),
    355: (6, 25, 0),
    625: (8, 25, 0),
    825: (9, 25, 0),
    925: (10, 25, 0),
    1025: (12, 25, 0),
    1225: (14, 25, 0),
    1425: (15, 55, 0),
    1555: (2, 55, 1),
}


def _hhmm_ny(ts: int) -> int:
    dt = datetime.fromtimestamp(int(ts), tz=NY)
    return dt.hour * 100 + dt.minute


def _weekend_mode_business() -> bool:
    mode = str(os.getenv("AGENTSMITH_WEEKEND_MODE", "business")).strip().lower()
    return mode != "calendar"


def _next_overnight_start_date_for_1555(boundary_dt_ny: datetime) -> datetime.date:
    """For 15:55 boundary, select the correct 19:30 start date."""
    start_date = boundary_dt_ny.date()
    if not _weekend_mode_business():
        return start_date
    wd = start_date.weekday()  # Mon=0 ... Sun=6
    if wd == 4:  # Friday -> Sunday evening reopen
        return start_date + timedelta(days=2)
    if wd == 5:  # Saturday (defensive) -> Sunday evening
        return start_date + timedelta(days=1)
    return start_date


def _boundary_mapped_ts(ts: int, spec: Optional[tuple[int, int, int]]) -> Optional[int]:
    if spec is None:
        return None
    hh, mm, day_off = spec
    dt = datetime.fromtimestamp(int(ts), tz=NY)
    dd = (dt + timedelta(days=int(day_off))).date()
    out = datetime(dd.year, dd.month, dd.day, int(hh), int(mm), tzinfo=NY)
    return int(out.timestamp())


def _prediction_window_start_ts(boundary_ts: int, interval_seconds: int) -> int:
    hhmm = _hhmm_ny(boundary_ts)
    if hhmm == 1555:
        dt = datetime.fromtimestamp(int(boundary_ts), tz=NY)
        start_date = _next_overnight_start_date_for_1555(dt)
        start_dt = datetime(start_date.year, start_date.month, start_date.day, 19, 30, tzinfo=NY)
        return int(start_dt.timestamp())
    mapped = _boundary_mapped_ts(int(boundary_ts), _PREDICTION_START_FROM_BOUNDARY_HHMM.get(_hhmm_ny(boundary_ts)))
    if mapped is not None:
        return int(mapped)
    return int(boundary_ts) + int(max(interval_seconds, 1))


def _prediction_window_end_ts(boundary_ts: int, interval_seconds: int, forward_bars: int) -> int:
    hhmm = _hhmm_ny(boundary_ts)
    if hhmm == 1555:
        start_ts = _prediction_window_start_ts(boundary_ts, interval_seconds)
        start_dt = datetime.fromtimestamp(int(start_ts), tz=NY)
        end_date = (start_dt + timedelta(days=1)).date()
        end_dt = datetime(end_date.year, end_date.month, end_date.day, 2, 55, tzinfo=NY)
        return int(end_dt.timestamp())
    mapped = _boundary_mapped_ts(int(boundary_ts), _PREDICTION_END_FROM_BOUNDARY_HHMM.get(_hhmm_ny(boundary_ts)))
    if mapped is not None:
        return int(mapped)
    start_ts = _prediction_window_start_ts(boundary_ts, interval_seconds)
    return int(start_ts + int(max(1, forward_bars)) * int(max(interval_seconds, 1)))


def _prediction_to_dict(snap: PredictionSnapshot) -> Dict[str, Any]:
    top_models = []
    prior_high = float(snap.prior_high) if snap.prior_high is not None else None
    prior_low = float(snap.prior_low) if snap.prior_low is not None else None
    for model, prob in snap.top_two_models[:2]:
        if str(model) == str(snap.predicted_model):
            lo, hi = float(snap.predicted_low), float(snap.predicted_high)
        else:
            lo, hi = _project_model_range(
                snap.close,
                snap.predicted_range_pct,
                model,
                prior_high=prior_high,
                prior_low=prior_low,
                base_high=float(snap.predicted_high),
                base_low=float(snap.predicted_low),
            )
        top_models.append(
            {
                "model": str(model),
                "prob": float(prob),
                "low": float(lo),
                "high": float(hi),
            }
        )
    all_class_ranges = {}
    for model, prob in snap.probs.items():
        m = str(model)
        if m == str(snap.predicted_model):
            lo, hi = float(snap.predicted_low), float(snap.predicted_high)
        else:
            lo, hi = _project_model_range(
                snap.close,
                snap.predicted_range_pct,
                m,
                prior_high=prior_high,
                prior_low=prior_low,
                base_high=float(snap.predicted_high),
                base_low=float(snap.predicted_low),
            )
        all_class_ranges[m] = {
            "model": m,
            "prob": float(prob),
            "low": float(lo),
            "high": float(hi),
        }
    return {
        "ts": int(snap.ts),
        "close": float(snap.close),
        "predicted_model": str(snap.predicted_model),
        "session_idx": int(snap.session_idx),
        "model_probs": {str(k): float(v) for k, v in snap.probs.items()},
        "top_two_models": top_models,
        "all_class_ranges": all_class_ranges,
        "predicted_range_pct": float(snap.predicted_range_pct),
        "predicted_high": float(snap.predicted_high),
        "predicted_low": float(snap.predicted_low),
        "predicted_high_raw": float(snap.predicted_high),
        "predicted_low_raw": float(snap.predicted_low),
        "prior_high": prior_high,
        "prior_low": prior_low,
        "mqva": snap.mqva if getattr(snap, "mqva", None) is not None else None,
        "p_bh": float(snap.p_bh),
        "p_bl": float(snap.p_bl),
        "p_hf": float(snap.p_hf),
        "session_key": str(snap.session_key),
    }


def _allowed_models_from_breaks(broke_high: bool, broke_low: bool) -> List[str]:
    if broke_high and broke_low:
        return ["OUTSIDE"]
    if broke_high and not broke_low:
        return ["UPSIDE", "OUTSIDE"]
    if broke_low and not broke_high:
        return ["DOWNSIDE", "OUTSIDE"]
    return ["UPSIDE", "DOWNSIDE", "INSIDE", "OUTSIDE"]


def _projection_models_for_display(pred: Dict[str, Any], allowed_models: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    close = float(pred.get("close", 0.0))
    range_pct = float(pred.get("predicted_range_pct", 0.0))
    probs_raw = pred.get("model_probs") or {}
    pred_model = str(pred.get("predicted_model") or "")
    raw_low = pred.get("predicted_low_raw", pred.get("predicted_low"))
    raw_high = pred.get("predicted_high_raw", pred.get("predicted_high"))
    prior_high = pred.get("prior_high")
    prior_low = pred.get("prior_low")
    rows: List[Dict[str, Any]] = []
    for model, prob in probs_raw.items():
        m = str(model)
        if pred_model and m == pred_model and raw_low is not None and raw_high is not None:
            lo, hi = float(raw_low), float(raw_high)
        else:
            lo, hi = _project_model_range(
                close,
                range_pct,
                m,
                prior_high=float(prior_high) if prior_high is not None else None,
                prior_low=float(prior_low) if prior_low is not None else None,
                base_high=float(raw_high) if raw_high is not None else None,
                base_low=float(raw_low) if raw_low is not None else None,
            )
        rows.append(
            {
                "model": m,
                "prob": float(prob),
                "low": float(lo),
                "high": float(hi),
            }
        )
    rows.sort(key=lambda x: float(x.get("prob", 0.0)), reverse=True)
    if not rows:
        fallback = list(pred.get("top_two_models") or [])
        return fallback[:]
    return rows


def _model_version_label(version: Optional[str]) -> str:
    v = str(version or "").strip().lower()
    if v == "v3_final":
        return "Balanced SGE (Bridge)"
    if v == "v3_mqva":
        return "MQVA"
    if v == "v3_rmct":
        return "RMCT"
    if v == "v3":
        return "SGE Bridge"
    if v == "v2":
        return "V2"
    if v == "v1":
        return "V1"
    return v.upper() if v else "-"


def _resolve_compare_model_version(primary_version: str, requested: str) -> Optional[str]:
    req = str(requested or "auto").strip().lower()
    primary = str(primary_version or "").strip().lower()
    if req in ("off", "none", "false", "0"):
        return None
    if req == "auto":
        if primary in ("v3_rmct", "v3_mqva"):
            return "v3"
        return None
    if req == primary:
        return None
    return req

def _reference_range_feasibility(
    *,
    last_prediction_ts: int,
    proj_start_ts: int,
    last_bar_ts: int,
    bars_payload: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Feasibility filter only for reference session (19:30-02:55; boundary 15:55)."""
    if _hhmm_ny(int(last_prediction_ts)) not in {1555, 1925}:
        return None
    if not bars_payload:
        return None

    start_dt = datetime.fromtimestamp(int(proj_start_ts), tz=NY)
    if _weekend_mode_business():
        prev_day = prev_business_day(start_dt.date())
    else:
        prev_day = start_dt.date() - timedelta(days=1)

    ref_start = datetime(prev_day.year, prev_day.month, prev_day.day, 9, 30, tzinfo=NY)
    ref_end = datetime(prev_day.year, prev_day.month, prev_day.day, 15, 55, tzinfo=NY)
    ref_start_ts = int(ref_start.timestamp())
    ref_end_ts = int(ref_end.timestamp())

    prev_rows = [
        b for b in bars_payload if ref_start_ts <= int(b.get("time", 0)) <= ref_end_ts
    ]
    if not prev_rows:
        return None
    cur_rows = [
        b for b in bars_payload if int(proj_start_ts) <= int(b.get("time", 0)) <= int(last_bar_ts)
    ]
    if not cur_rows:
        return None

    prior_high = max(float(b.get("high", 0.0)) for b in prev_rows)
    prior_low = min(float(b.get("low", 0.0)) for b in prev_rows)
    cur_high = max(float(b.get("high", 0.0)) for b in cur_rows)
    cur_low = min(float(b.get("low", 0.0)) for b in cur_rows)

    broke_high = cur_high > prior_high
    broke_low = cur_low < prior_low
    return {
        "prior_high": float(prior_high),
        "prior_low": float(prior_low),
        "broke_high": bool(broke_high),
        "broke_low": bool(broke_low),
        "possible_models": _allowed_models_from_breaks(broke_high=broke_high, broke_low=broke_low),
    }


def _is_valid_ohlc(bar: CandleBar) -> bool:
    vals = [bar.open, bar.high, bar.low, bar.close]
    if not all(isinstance(v, (int, float)) for v in vals):
        return False
    if not all(v == v and abs(v) != float("inf") for v in vals):
        return False
    if min(vals) <= 0:
        return False
    if bar.high < bar.low:
        return False
    if bar.high < max(bar.open, bar.close):
        return False
    if bar.low > min(bar.open, bar.close):
        return False
    return True


def _bootstrap_tracker_history_with_predictor(
    tracker: PredictionTracker,
    predictor: LiveRangePredictor,
    bars: List[CandleBar],
    min_bars: int,
    max_predictions: int = 180,
) -> None:
    """Bootstrap tracker with predictions from the most recent session boundaries.

    Only predicts the last *max_predictions* boundaries to avoid running the
    full enrichment pipeline dozens of times during startup.
    """
    if len(bars) < min_bars:
        return
    indices = _prediction_event_end_indices(bars)
    if bars and _is_prediction_boundary_bar(int(bars[-1].ts)):
        latest_boundary_end = len(bars)
        indices = [i for i in indices if i != latest_boundary_end]
    # Only predict the last few boundaries (recent ones for UI overlay)
    indices = [i for i in indices if i >= min_bars]
    if len(indices) > max_predictions:
        indices = indices[-max_predictions:]
    for end_idx in indices:
        snap = predictor.predict(bars[:end_idx])
        if snap is not None:
            tracker.record(snap)
    tracker.update_realized(predictor.last_ranges)


def _catch_up_tracker_predictions_from_bars(
    tracker: PredictionTracker,
    predictor: LiveRangePredictor,
    bars: List[CandleBar],
    min_bars: int,
    *,
    start_after_ts: Optional[int],
) -> int:
    """Generate predictions for any closed boundaries later than start_after_ts."""
    if len(bars) < min_bars:
        return 0
    indices = _prediction_event_end_indices(bars)
    if bars and _is_prediction_boundary_bar(int(bars[-1].ts)):
        latest_boundary_end = len(bars)
        indices = [i for i in indices if i != latest_boundary_end]
    indices = [i for i in indices if i >= min_bars]
    added = 0
    for end_idx in indices:
        boundary_ts = int(bars[end_idx - 1].ts)
        if start_after_ts is not None and boundary_ts <= int(start_after_ts):
            continue
        snap = predictor.predict(bars[:end_idx])
        if snap is None:
            continue
        tracker.record(snap)
        added += 1
    if added:
        tracker.update_realized(predictor.last_ranges)
    return added


def _latest_closed_boundary_end_index(cur_bars: List[CandleBar]) -> tuple[Optional[int], Optional[int]]:
    if len(cur_bars) < 2:
        return None, None
    prev_bar = cur_bars[-2]
    latest_bar = cur_bars[-1]
    if int(latest_bar.ts) > int(prev_bar.ts) and _is_prediction_boundary_bar(int(prev_bar.ts)):
        return len(cur_bars) - 1, int(prev_bar.ts)
    return None, None


def _prediction_cache_rebuild_reason(
    predictor: Any,
    candle_cache_path: Optional[Path],
    models_dir: Path,
    model_version: str,
    symbol: str,
) -> Optional[str]:
    if not hasattr(predictor, "_prediction_cache_path"):
        return None
    try:
        pred_cache_path = predictor._prediction_cache_path()
    except Exception:
        return None
    if not pred_cache_path.exists():
        return "prediction cache missing"
    try:
        pred_mtime = pred_cache_path.stat().st_mtime
    except Exception:
        return "prediction cache unreadable"

    project_root = Path(__file__).resolve().parents[1]
    artifact_paths: List[Path] = [
        Path(__file__).resolve(),
        project_root / "scripts" / "live_prediction_engine.py",
        project_root / "src" / "world" / "m7_sessions.py",
        project_root / "src" / "world" / "m7_ranges.py",
    ]
    v2_dir = models_dir / "v2"
    if model_version == "v2":
        artifact_paths.extend(
            [
                v2_dir / f"v2_mc_{symbol}.joblib",
                v2_dir / f"v2_next_high_pct_{symbol}.joblib",
                v2_dir / f"v2_next_low_pct_{symbol}.joblib",
                v2_dir / f"v2_next_range_size_{symbol}.joblib",
                v2_dir / f"v2_bh_{symbol}.joblib",
                v2_dir / f"v2_bl_{symbol}.joblib",
                v2_dir / f"v2_meta_{symbol}.json",
            ]
        )
    elif model_version == "v3":
        artifact_paths.extend(
            [
                models_dir / "v3" / f"v3_sge_{symbol}.joblib",
                v2_dir / f"v2_next_high_pct_{symbol}.joblib",
                v2_dir / f"v2_next_low_pct_{symbol}.joblib",
                v2_dir / f"v2_next_range_size_{symbol}.joblib",
                v2_dir / f"v2_bh_{symbol}.joblib",
                v2_dir / f"v2_bl_{symbol}.joblib",
                v2_dir / f"v2_meta_{symbol}.json",
            ]
        )
    elif model_version == "v3_final":
        artifact_paths.extend(
            [
                models_dir / "v3_final" / f"v3_balanced_bundle_{symbol}.joblib",
                v2_dir / f"v2_next_high_pct_{symbol}.joblib",
                v2_dir / f"v2_next_low_pct_{symbol}.joblib",
                v2_dir / f"v2_next_range_size_{symbol}.joblib",
                v2_dir / f"v2_bh_{symbol}.joblib",
                v2_dir / f"v2_bl_{symbol}.joblib",
                v2_dir / f"v2_meta_{symbol}.json",
            ]
        )
    elif model_version == "v3_rmct":
        artifact_paths.extend(
            [
                models_dir / "v3_rmct" / f"v3_rmct_bundle_{symbol}.joblib",
                models_dir / "v3_rmct" / f"v3_rmct_metrics_{symbol}.json",
                v2_dir / f"v2_next_high_pct_{symbol}.joblib",
                v2_dir / f"v2_next_low_pct_{symbol}.joblib",
                v2_dir / f"v2_next_range_size_{symbol}.joblib",
                v2_dir / f"v2_bh_{symbol}.joblib",
                v2_dir / f"v2_bl_{symbol}.joblib",
                v2_dir / f"v2_meta_{symbol}.json",
            ]
        )
    elif model_version == "v3_mqva":
        artifact_paths.extend(
            [
                models_dir / "v3_mqva" / f"v3_mqva_bundle_{symbol}.joblib",
                v2_dir / f"v2_next_high_pct_{symbol}.joblib",
                v2_dir / f"v2_next_low_pct_{symbol}.joblib",
                v2_dir / f"v2_next_range_size_{symbol}.joblib",
                v2_dir / f"v2_bh_{symbol}.joblib",
                v2_dir / f"v2_bl_{symbol}.joblib",
                v2_dir / f"v2_meta_{symbol}.json",
            ]
        )

    if candle_cache_path is not None:
        artifact_paths.append(candle_cache_path)

    newest_path: Optional[Path] = None
    newest_mtime = pred_mtime
    for path in artifact_paths:
        if not path.exists():
            continue
        try:
            path_mtime = path.stat().st_mtime
        except Exception:
            continue
        if path_mtime > newest_mtime:
            newest_mtime = path_mtime
            newest_path = path
    if newest_path is None:
        return None
    if candle_cache_path is not None and newest_path == candle_cache_path:
        return f"candle cache {newest_path.name} is newer"
    return f"model artifact {newest_path.name} is newer"


class SharedState:
    def __init__(
        self,
        data_symbol: str,
        model_symbol: str,
        model_version: str,
        target_backfill: int,
        ui_bars: int,
        interval_seconds: int,
        forward_projection_bars: int,
        display_tz: str,
        compare_model_version: Optional[str] = None,
    ):
        self._lock = threading.Lock()
        self.data_symbol = data_symbol
        self.model_symbol = model_symbol
        self.model_version = str(model_version or "v1")
        self.compare_model_version = str(compare_model_version or "")
        self.target_backfill = int(target_backfill)
        self.ui_bars = int(ui_bars)
        self.interval_seconds = int(max(interval_seconds, 1))
        self.forward_projection_bars = int(max(forward_projection_bars, 1))
        self.display_tz = str(display_tz or "America/New_York")

        self.feed_connected = False
        self.last_feed_event_ts: Optional[int] = None
        self.last_bar_ts: Optional[int] = None
        self.buffered_count = 0
        self.status = "Starting..."
        self.last_error: Optional[str] = None

        self.bars: List[Dict[str, Any]] = []
        self.bars_for_logic: List[Dict[str, Any]] = []
        self.last_bar: Optional[Dict[str, Any]] = None

        self.last_prediction: Optional[Dict[str, Any]] = None
        self.last_prediction_ts: Optional[int] = None
        self.last_prediction_latency_ms: Optional[float] = None
        self.preview_prediction: Optional[Dict[str, Any]] = None
        self.preview_prediction_ts: Optional[int] = None
        self.preview_prediction_latency_ms: Optional[float] = None
        self.cutshort_prediction: Optional[Dict[str, Any]] = None
        self.cutshort_prediction_boundary_ts: Optional[int] = None
        self.cutshort_prediction_latency_ms: Optional[float] = None
        self.cutshort_prediction_events: List[Dict[str, Any]] = []
        self.prediction_count = 0
        self.prediction_high_path: List[Dict[str, Any]] = []
        self.prediction_low_path: List[Dict[str, Any]] = []
        self.prediction_events: List[Dict[str, Any]] = []

        self.compare_last_prediction: Optional[Dict[str, Any]] = None
        self.compare_last_prediction_ts: Optional[int] = None
        self.compare_last_prediction_latency_ms: Optional[float] = None
        self.compare_prediction_count = 0
        self.compare_prediction_events: List[Dict[str, Any]] = []

        self.acc_range_20: Optional[float] = None
        self.acc_model_20: Optional[float] = None
        self.acc_bh_20: Optional[float] = None
        self.acc_bl_20: Optional[float] = None
        self.acc_range_50: Optional[float] = None
        self.acc_model_50: Optional[float] = None
        self.acc_bh_50: Optional[float] = None
        self.acc_bl_50: Optional[float] = None
        self.hist_range: List[float] = []
        self.hist_model: List[float] = []
        self.hist_bh: List[float] = []
        self.hist_bl: List[float] = []
        self.compare_acc_range_20: Optional[float] = None
        self.compare_acc_model_20: Optional[float] = None
        self.compare_acc_bh_20: Optional[float] = None
        self.compare_acc_bl_20: Optional[float] = None
        self.compare_acc_range_50: Optional[float] = None
        self.compare_acc_model_50: Optional[float] = None
        self.compare_acc_bh_50: Optional[float] = None
        self.compare_acc_bl_50: Optional[float] = None
        self.compare_hist_range: List[float] = []
        self.compare_hist_model: List[float] = []
        self.compare_hist_bh: List[float] = []
        self.compare_hist_bl: List[float] = []
        self.session_distribution: Optional[Dict[str, Any]] = None

    def set_status(self, text: str) -> None:
        with self._lock:
            self.status = text

    def set_error(self, text: str) -> None:
        with self._lock:
            self.last_error = text
            self.status = f"Error: {text}"

    def clear_error(self) -> None:
        with self._lock:
            self.last_error = None

    def mark_feed_seen(self) -> None:
        now_ts = int(time.time())
        with self._lock:
            self.feed_connected = True
            self.last_feed_event_ts = now_ts

    def set_bars(self, all_bars: List[CandleBar]) -> None:
        valid_bars = [b for b in all_bars if _is_valid_ohlc(b)]
        trimmed = valid_bars[-max(20, self.ui_bars) :]
        logic_trim = valid_bars[-max(self.target_backfill * 2, self.ui_bars * 8, 2000) :]
        bar_payload = [
            {
                "time": int(b.ts),
                "open": float(b.open),
                "high": float(b.high),
                "low": float(b.low),
                "close": float(b.close),
                "volume": float(b.volume),
            }
            for b in trimmed
        ]
        logic_payload = [
            {
                "time": int(b.ts),
                "open": float(b.open),
                "high": float(b.high),
                "low": float(b.low),
                "close": float(b.close),
                "volume": float(b.volume),
            }
            for b in logic_trim
        ]
        with self._lock:
            self.bars = bar_payload
            self.bars_for_logic = logic_payload
            self.buffered_count = len(valid_bars)
            if valid_bars:
                latest = valid_bars[-1]
                self.last_bar_ts = int(latest.ts)
                self.last_bar = {
                    "open": float(latest.open),
                    "high": float(latest.high),
                    "low": float(latest.low),
                    "close": float(latest.close),
                    "volume": float(latest.volume),
                }

    def _accuracy_snapshot(self, tracker: PredictionTracker) -> Dict[str, Any]:
        def _avg(arr: List[float], n: int) -> Optional[float]:
            if not arr:
                return None
            tail = arr[-n:]
            return float(sum(tail) / len(tail)) if tail else None

        return {
            "acc_range_20": _avg(tracker.rolling_accuracy, 20),
            "acc_model_20": _avg(tracker.rolling_model_accuracy, 20),
            "acc_bh_20": _avg(tracker.rolling_bh_accuracy, 20),
            "acc_bl_20": _avg(tracker.rolling_bl_accuracy, 20),
            "acc_range_50": _avg(tracker.rolling_accuracy, 50),
            "acc_model_50": _avg(tracker.rolling_model_accuracy, 50),
            "acc_bh_50": _avg(tracker.rolling_bh_accuracy, 50),
            "acc_bl_50": _avg(tracker.rolling_bl_accuracy, 50),
            "hist_range": [float(x) for x in tracker.rolling_accuracy[-50:]],
            "hist_model": [float(x) for x in tracker.rolling_model_accuracy[-50:]],
            "hist_bh": [float(x) for x in tracker.rolling_bh_accuracy[-50:]],
            "hist_bl": [float(x) for x in tracker.rolling_bl_accuracy[-50:]],
        }

    def _sync_accuracy(self, tracker: PredictionTracker) -> None:
        snap = self._accuracy_snapshot(tracker)
        self.acc_range_20 = snap["acc_range_20"]
        self.acc_model_20 = snap["acc_model_20"]
        self.acc_bh_20 = snap["acc_bh_20"]
        self.acc_bl_20 = snap["acc_bl_20"]
        self.acc_range_50 = snap["acc_range_50"]
        self.acc_model_50 = snap["acc_model_50"]
        self.acc_bh_50 = snap["acc_bh_50"]
        self.acc_bl_50 = snap["acc_bl_50"]
        self.hist_range = list(snap["hist_range"])
        self.hist_model = list(snap["hist_model"])
        self.hist_bh = list(snap["hist_bh"])
        self.hist_bl = list(snap["hist_bl"])

    def _sync_compare_accuracy(self, tracker: PredictionTracker) -> None:
        snap = self._accuracy_snapshot(tracker)
        self.compare_acc_range_20 = snap["acc_range_20"]
        self.compare_acc_model_20 = snap["acc_model_20"]
        self.compare_acc_bh_20 = snap["acc_bh_20"]
        self.compare_acc_bl_20 = snap["acc_bl_20"]
        self.compare_acc_range_50 = snap["acc_range_50"]
        self.compare_acc_model_50 = snap["acc_model_50"]
        self.compare_acc_bh_50 = snap["acc_bh_50"]
        self.compare_acc_bl_50 = snap["acc_bl_50"]
        self.compare_hist_range = list(snap["hist_range"])
        self.compare_hist_model = list(snap["hist_model"])
        self.compare_hist_bh = list(snap["hist_bh"])
        self.compare_hist_bl = list(snap["hist_bl"])

    def set_session_distribution(self, payload: Optional[Dict[str, Any]]) -> None:
        with self._lock:
            self.session_distribution = dict(payload) if payload else None

    def clear_preview_prediction(self) -> None:
        with self._lock:
            self.preview_prediction = None
            self.preview_prediction_ts = None
            self.preview_prediction_latency_ms = None

    def clear_cutshort_prediction(self) -> None:
        with self._lock:
            self.cutshort_prediction = None
            self.cutshort_prediction_boundary_ts = None
            self.cutshort_prediction_latency_ms = None

    def set_preview_prediction(self, snap: PredictionSnapshot, latency_ms: float) -> None:
        pred = _prediction_to_dict(snap)
        with self._lock:
            self.preview_prediction = pred
            self.preview_prediction_ts = int(snap.ts)
            self.preview_prediction_latency_ms = float(latency_ms)

    def _prediction_event_payload(self, pred: Dict[str, Any], boundary_ts: int) -> Dict[str, Any]:
        top1 = pred["top_two_models"][0] if pred["top_two_models"] else None
        top2 = pred["top_two_models"][1] if len(pred["top_two_models"]) > 1 else None
        models = _projection_models_for_display(pred)
        return {
            "ts": int(boundary_ts),
            "session_key": str(pred.get("session_key") or ""),
            "start_ts": int(_prediction_window_start_ts(int(boundary_ts), self.interval_seconds)),
            "end_ts": int(
                _prediction_window_end_ts(
                    int(boundary_ts),
                    self.interval_seconds,
                    self.forward_projection_bars,
                )
            ),
            "predicted_model": str(pred["predicted_model"]),
            "predicted_high": float(pred["predicted_high"]),
            "predicted_low": float(pred["predicted_low"]),
            "mqva": pred.get("mqva"),
            "models": models,
            "top1": top1,
            "top2": top2,
        }

    def _merge_prediction_events(
        self,
        events: List[Dict[str, Any]],
        *,
        max_keep: int = 420,
    ) -> List[Dict[str, Any]]:
        deduped: Dict[str, Dict[str, Any]] = {}
        for event in events:
            session_key = str(event.get("session_key") or "")
            if session_key:
                key = session_key
            else:
                key = f"{int(event.get('start_ts') or 0)}:{int(event.get('ts') or 0)}"
            prev = deduped.get(key)
            if prev is None or int(event.get("ts") or 0) >= int(prev.get("ts") or 0):
                deduped[key] = event
        merged = sorted(deduped.values(), key=lambda ev: int(ev.get("ts") or 0))
        if len(merged) > max_keep:
            merged = merged[-max_keep:]
        return merged

    def set_cutshort_prediction(self, snap: PredictionSnapshot, boundary_ts: int, latency_ms: float, record_event: bool = False) -> None:
        pred = _prediction_to_dict(snap)
        event = self._prediction_event_payload(pred, boundary_ts) if record_event else None
        with self._lock:
            self.cutshort_prediction = pred
            self.cutshort_prediction_boundary_ts = int(boundary_ts)
            self.cutshort_prediction_latency_ms = float(latency_ms)
            if event is not None:
                self.cutshort_prediction_events = self._merge_prediction_events(
                    self.cutshort_prediction_events + [event]
                )

    def bootstrap_cutshort_predictions(
        self,
        predictor: LiveRangePredictor,
        bars: List[CandleBar],
        min_bars: int,
        max_predictions: int = 240,
    ) -> None:
        valid_bars = [b for b in bars if _is_valid_ohlc(b)]
        if len(valid_bars) < max(min_bars + 1, 2):
            return
        indices = _prediction_event_end_indices(valid_bars)
        if valid_bars and _is_prediction_boundary_bar(int(valid_bars[-1].ts)):
            latest_boundary_end = len(valid_bars)
            indices = [i for i in indices if i != latest_boundary_end]
        indices = [i for i in indices if (i - 1) >= min_bars]
        if len(indices) > max_predictions:
            indices = indices[-max_predictions:]
        events: List[Dict[str, Any]] = []
        pred_lookup: Dict[str, tuple[int, Dict[str, Any]]] = {}
        last_pred: Optional[Dict[str, Any]] = None
        last_boundary_ts: Optional[int] = None
        for end_idx in indices:
            boundary_ts = int(valid_bars[end_idx - 1].ts)
            try:
                snap = predictor.predict(valid_bars[: end_idx - 1])
            except Exception:
                snap = None
            if snap is None:
                continue
            pred = _prediction_to_dict(snap)
            event = self._prediction_event_payload(pred, boundary_ts)
            events.append(event)
            session_key = str(event.get("session_key") or f"ts:{boundary_ts}")
            prev = pred_lookup.get(session_key)
            if prev is None or boundary_ts >= prev[0]:
                pred_lookup[session_key] = (boundary_ts, pred)
            last_pred = pred
            last_boundary_ts = boundary_ts
        events = self._merge_prediction_events(events)
        if events:
            last_event = events[-1]
            last_boundary_ts = int(last_event.get("ts") or 0)
            lookup_key = str(last_event.get("session_key") or f"ts:{last_boundary_ts}")
            lookup_val = pred_lookup.get(lookup_key)
            if lookup_val is not None:
                last_pred = lookup_val[1]
        with self._lock:
            self.cutshort_prediction_events = events
            self.cutshort_prediction = last_pred
            self.cutshort_prediction_boundary_ts = last_boundary_ts
            if last_boundary_ts is None:
                self.cutshort_prediction_latency_ms = None

    def _build_projection(self, pred: Optional[Dict[str, Any]], pred_ts: Optional[int]) -> Optional[Dict[str, Any]]:
        if not pred or not self.last_bar_ts:
            return None
        if pred_ts:
            proj_start_ts = _prediction_window_start_ts(int(pred_ts), self.interval_seconds)
            end_ts = _prediction_window_end_ts(
                int(pred_ts),
                self.interval_seconds,
                self.forward_projection_bars,
            )
        else:
            proj_start_ts = int(self.last_bar_ts + self.interval_seconds)
            end_ts = int(proj_start_ts + self.forward_projection_bars * self.interval_seconds)

        feasibility: Optional[Dict[str, Any]] = None
        allowed_models: Optional[List[str]] = None
        if pred_ts:
            feasibility = _reference_range_feasibility(
                last_prediction_ts=int(pred_ts),
                proj_start_ts=int(proj_start_ts),
                last_bar_ts=int(self.last_bar_ts),
                bars_payload=self.bars_for_logic if self.bars_for_logic else self.bars,
            )
            if feasibility:
                allowed_models = list(feasibility.get("possible_models") or [])

        models = _projection_models_for_display(pred)
        if not models:
            return None
        top1 = models[0]
        top2 = models[1] if len(models) > 1 else models[0]
        return {
            "start_ts": proj_start_ts,
            "end_ts": end_ts,
            "models": models,
            "top1": top1,
            "top2": top2,
            "mqva": pred.get("mqva"),
            "possible_models": list(feasibility.get("possible_models") or []) if feasibility else [],
            "broke_high": bool(feasibility.get("broke_high")) if feasibility else None,
            "broke_low": bool(feasibility.get("broke_low")) if feasibility else None,
            "prior_high": float(feasibility.get("prior_high")) if feasibility and feasibility.get("prior_high") is not None else None,
            "prior_low": float(feasibility.get("prior_low")) if feasibility and feasibility.get("prior_low") is not None else None,
        }

    def bootstrap_predictions(self, tracker: PredictionTracker, bars: List[CandleBar]) -> None:
        snaps = sorted(tracker.by_session.values(), key=lambda snap: snap.ts)
        if not snaps:
            with self._lock:
                self._sync_accuracy(tracker)
            return
        events: List[Dict[str, Any]] = []
        hi_path: List[Dict[str, Any]] = []
        lo_path: List[Dict[str, Any]] = []
        last_pred: Optional[Dict[str, Any]] = None
        last_pred_ts: Optional[int] = None
        for snap in snaps[-420:]:
            pred = _prediction_to_dict(snap)
            hi_path.append({"time": int(snap.ts), "value": float(pred["predicted_high"])})
            lo_path.append({"time": int(snap.ts), "value": float(pred["predicted_low"])})
            events.append(self._prediction_event_payload(pred, int(snap.ts)))
            last_pred = pred
            last_pred_ts = int(snap.ts)
        events = self._merge_prediction_events(events)
        with self._lock:
            self.prediction_events = events
            self.prediction_high_path = hi_path[-400:]
            self.prediction_low_path = lo_path[-400:]
            self.prediction_count = len(events)
            self.last_prediction = last_pred
            self.last_prediction_ts = last_pred_ts
            self._sync_accuracy(tracker)

    def bootstrap_compare_predictions(self, tracker: PredictionTracker, bars: List[CandleBar]) -> None:
        snaps = sorted(tracker.by_session.values(), key=lambda snap: snap.ts)
        events: List[Dict[str, Any]] = []
        last_pred: Optional[Dict[str, Any]] = None
        last_pred_ts: Optional[int] = None
        for snap in snaps[-420:]:
            pred = _prediction_to_dict(snap)
            events.append(self._prediction_event_payload(pred, int(snap.ts)))
            last_pred = pred
            last_pred_ts = int(snap.ts)
        events = self._merge_prediction_events(events)
        with self._lock:
            self.compare_prediction_events = events
            self.compare_prediction_count = len(events)
            self.compare_last_prediction = last_pred
            self.compare_last_prediction_ts = last_pred_ts
            self._sync_compare_accuracy(tracker)

    def set_prediction(self, snap: PredictionSnapshot, latency_ms: float, tracker: PredictionTracker) -> None:
        pred = _prediction_to_dict(snap)
        high_point = {"time": int(snap.ts), "value": float(pred["predicted_high"])}
        low_point = {"time": int(snap.ts), "value": float(pred["predicted_low"])}
        event = self._prediction_event_payload(pred, int(snap.ts))
        with self._lock:
            self.last_prediction = pred
            self.last_prediction_ts = int(snap.ts)
            self.last_prediction_latency_ms = float(latency_ms)
            if self.preview_prediction_ts == int(snap.ts):
                self.preview_prediction = None
                self.preview_prediction_ts = None
                self.preview_prediction_latency_ms = None
            self.prediction_count += 1
            self.prediction_high_path.append(high_point)
            self.prediction_low_path.append(low_point)
            if len(self.prediction_high_path) > 400:
                self.prediction_high_path = self.prediction_high_path[-400:]
            if len(self.prediction_low_path) > 400:
                self.prediction_low_path = self.prediction_low_path[-400:]
            self.prediction_events = self._merge_prediction_events(
                self.prediction_events + [event]
            )
            self._sync_accuracy(tracker)

    def set_compare_prediction(self, snap: PredictionSnapshot, latency_ms: float, tracker: PredictionTracker) -> None:
        pred = _prediction_to_dict(snap)
        event = self._prediction_event_payload(pred, int(snap.ts))
        with self._lock:
            self.compare_last_prediction = pred
            self.compare_last_prediction_ts = int(snap.ts)
            self.compare_last_prediction_latency_ms = float(latency_ms)
            self.compare_prediction_count += 1
            self.compare_prediction_events = self._merge_prediction_events(
                self.compare_prediction_events + [event]
            )
            self._sync_compare_accuracy(tracker)

    def payload(self) -> Dict[str, Any]:
        now_ts = int(time.time())
        with self._lock:
            feed_connected = bool(self.feed_connected and self.last_feed_event_ts and (now_ts - self.last_feed_event_ts) <= 10)
            current_projection = None
            preview_projection = None
            cutshort_projection = None
            compare_projection = None
            future_whitespace_times: List[int] = []
            if self.last_bar_ts:
                default_end_ts = int(self.last_bar_ts + self.forward_projection_bars * self.interval_seconds)
                horizon_end_ts = default_end_ts
                if self.preview_prediction:
                    preview_projection = self._build_projection(self.preview_prediction, self.preview_prediction_ts)
                    if preview_projection:
                        horizon_end_ts = max(horizon_end_ts, int(preview_projection["end_ts"]))
                if self.last_prediction:
                    current_projection = self._build_projection(self.last_prediction, self.last_prediction_ts)
                    if current_projection:
                        horizon_end_ts = max(horizon_end_ts, int(current_projection["end_ts"]))
                if self.cutshort_prediction and self.cutshort_prediction_boundary_ts:
                    cutshort_projection = self._build_projection(self.cutshort_prediction, self.cutshort_prediction_boundary_ts)
                    if cutshort_projection:
                        horizon_end_ts = max(horizon_end_ts, int(cutshort_projection["end_ts"]))
                if self.compare_last_prediction:
                    compare_projection = self._build_projection(self.compare_last_prediction, self.compare_last_prediction_ts)
                    if compare_projection:
                        horizon_end_ts = max(horizon_end_ts, int(compare_projection["end_ts"]))
                if horizon_end_ts > self.last_bar_ts:
                    future_whitespace_times = [
                        int(ts)
                        for ts in range(
                            int(self.last_bar_ts + self.interval_seconds),
                            int(horizon_end_ts + self.interval_seconds),
                            int(self.interval_seconds),
                        )
                    ]
            active_prediction = (
                dict(self.cutshort_prediction)
                if self.cutshort_prediction
                else (dict(self.preview_prediction) if self.preview_prediction else (dict(self.last_prediction) if self.last_prediction else None))
            )
            active_prediction_ts = (
                self.cutshort_prediction_boundary_ts
                if self.cutshort_prediction_boundary_ts is not None
                else (self.preview_prediction_ts if self.preview_prediction_ts is not None else self.last_prediction_ts)
            )
            active_prediction_latency_ms = (
                self.cutshort_prediction_latency_ms
                if self.cutshort_prediction_latency_ms is not None
                else (
                    self.preview_prediction_latency_ms
                    if self.preview_prediction_latency_ms is not None
                    else self.last_prediction_latency_ms
                )
            )
            active_projection = cutshort_projection if cutshort_projection is not None else (preview_projection if preview_projection is not None else current_projection)
            return {
                "data_symbol": self.data_symbol,
                "model_symbol": self.model_symbol,
                "model_version": self.model_version,
                "model_label": _model_version_label(self.model_version),
                "compare_model_version": self.compare_model_version or None,
                "compare_model_label": _model_version_label(self.compare_model_version) if self.compare_model_version else None,
                "feed_connected": feed_connected,
                "last_feed_event_ts": self.last_feed_event_ts,
                "last_bar_ts": self.last_bar_ts,
                "buffered_count": int(self.buffered_count),
                "target_backfill": int(self.target_backfill),
                "bars": list(self.bars),
                "last_bar": dict(self.last_bar) if self.last_bar else None,
                "last_prediction": dict(self.last_prediction) if self.last_prediction else None,
                "last_prediction_ts": self.last_prediction_ts,
                "last_prediction_latency_ms": self.last_prediction_latency_ms,
                "preview_prediction": dict(self.preview_prediction) if self.preview_prediction else None,
                "preview_prediction_ts": self.preview_prediction_ts,
                "preview_prediction_latency_ms": self.preview_prediction_latency_ms,
                "cutshort_prediction": dict(self.cutshort_prediction) if self.cutshort_prediction else None,
                "cutshort_prediction_boundary_ts": self.cutshort_prediction_boundary_ts,
                "cutshort_prediction_latency_ms": self.cutshort_prediction_latency_ms,
                "cutshort_prediction_events": list(self.cutshort_prediction_events),
                "preview_active": bool(self.preview_prediction is not None),
                "active_prediction": active_prediction,
                "active_prediction_ts": active_prediction_ts,
                "active_prediction_latency_ms": active_prediction_latency_ms,
                "prediction_count": int(self.prediction_count),
                "prediction_high_path": list(self.prediction_high_path),
                "prediction_low_path": list(self.prediction_low_path),
                "prediction_events": list(self.prediction_events),
                "current_projection": current_projection,
                "preview_projection": preview_projection,
                "active_projection": active_projection,
                "cutshort_projection": cutshort_projection,
                "compare_last_prediction": dict(self.compare_last_prediction) if self.compare_last_prediction else None,
                "compare_last_prediction_ts": self.compare_last_prediction_ts,
                "compare_last_prediction_latency_ms": self.compare_last_prediction_latency_ms,
                "compare_prediction_count": int(self.compare_prediction_count),
                "compare_prediction_events": list(self.compare_prediction_events),
                "compare_current_projection": compare_projection,
                "future_whitespace_times": future_whitespace_times,
                "interval_seconds": self.interval_seconds,
                "display_tz": self.display_tz,
                "acc_range_20": self.acc_range_20,
                "acc_model_20": self.acc_model_20,
                "acc_bh_20": self.acc_bh_20,
                "acc_bl_20": self.acc_bl_20,
                "acc_range_50": self.acc_range_50,
                "acc_model_50": self.acc_model_50,
                "acc_bh_50": self.acc_bh_50,
                "acc_bl_50": self.acc_bl_50,
                "hist_range": list(self.hist_range),
                "hist_model": list(self.hist_model),
                "hist_bh": list(self.hist_bh),
                "hist_bl": list(self.hist_bl),
                "compare_acc_range_20": self.compare_acc_range_20,
                "compare_acc_model_20": self.compare_acc_model_20,
                "compare_acc_bh_20": self.compare_acc_bh_20,
                "compare_acc_bl_20": self.compare_acc_bl_20,
                "compare_acc_range_50": self.compare_acc_range_50,
                "compare_acc_model_50": self.compare_acc_model_50,
                "compare_acc_bh_50": self.compare_acc_bh_50,
                "compare_acc_bl_50": self.compare_acc_bl_50,
                "compare_hist_range": list(self.compare_hist_range),
                "compare_hist_model": list(self.compare_hist_model),
                "compare_hist_bh": list(self.compare_hist_bh),
                "compare_hist_bl": list(self.compare_hist_bl),
                "session_distribution": dict(self.session_distribution) if self.session_distribution else None,
                "status": self.status,
                "last_error": self.last_error,
            }


def _make_handler(state: SharedState):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            return

        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            blob = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def _send_html(self, html: str) -> None:
            blob = html.encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(blob)))
            self.end_headers()
            self.wfile.write(blob)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path == "/" or path == "/index.html":
                self._send_html(HTML_TEMPLATE)
                return
            if path == "/api/state":
                self._send_json(state.payload())
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    return Handler


def _start_server(host: str, port: int, state: SharedState) -> ThreadingHTTPServer:
    handler = _make_handler(state)
    server = ThreadingHTTPServer((host, port), handler)
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    return server


def _open_ui(url: str, chrome: bool = True) -> None:
    if sys.platform == "darwin" and chrome:
        try:
            subprocess.run(["open", "-a", "Google Chrome", url], check=False)
            return
        except Exception:
            pass
    webbrowser.open(url)


def _format_ts(ts: Optional[int], tz_name: str = "America/New_York") -> str:
    if not ts:
        return "-"
    try:
        return datetime.fromtimestamp(ts, tz=ZoneInfo(tz_name)).strftime("%Y-%m-%d %H:%M:%S %Z")
    except Exception:
        return datetime.fromtimestamp(ts, tz=NY).strftime("%Y-%m-%d %H:%M:%S %Z")


class TerminalStatusLine:
    """Fixed-size multi-line terminal status renderer."""

    def __init__(self, enabled: bool = True):
        self.enabled = bool(enabled and sys.stdout.isatty())
        self._rendered = False
        self._line_count = 0

    def update(self, lines: List[str]) -> None:
        safe = [str(x).replace("\n", " ") for x in lines]
        if not safe:
            return
        if not self.enabled:
            print(" | ".join(safe))
            return
        if self._rendered and self._line_count > 0:
            sys.stdout.write(f"\x1b[{self._line_count}F")
        esc = re.compile(r"\x1b\[[0-9;]*m")
        term_cols = max(80, int(os.get_terminal_size().columns))
        rendered_lines: List[str] = []
        for raw in safe:
            vis = esc.sub("", raw)
            if len(vis) > term_cols:
                raw = vis[:term_cols]
            rendered_lines.append(raw)
        for line in rendered_lines:
            sys.stdout.write("\x1b[2K" + line + "\n")
        sys.stdout.flush()
        self._rendered = True
        self._line_count = len(rendered_lines)

    def close(self) -> None:
        if self.enabled and self._rendered:
            sys.stdout.write("\n")
            sys.stdout.flush()


def _compact_status_lines(payload: Dict[str, Any]) -> List[str]:
    tz_name = str(payload.get("display_tz") or "America/New_York")
    try:
        now = datetime.now(tz=ZoneInfo(tz_name)).strftime("%H:%M:%S")
    except Exception:
        now = datetime.now(tz=NY).strftime("%H:%M:%S")
    feed_connected = bool(payload.get("feed_connected"))
    if feed_connected:
        dot = "[\x1b[32m●\x1b[0m]"
        feed_txt = "CONNECTED"
    else:
        dot = "[\x1b[33m●\x1b[0m]"
        feed_txt = "WAITING"
    bars = f"{payload.get('buffered_count', 0)}/{payload.get('target_backfill', 0)}"
    last_bar = _format_ts(payload.get("last_bar_ts"), tz_name=tz_name)
    preview_active = bool(payload.get("preview_active"))
    cutshort_pred = payload.get("cutshort_prediction")
    cutshort_ts = payload.get("cutshort_prediction_boundary_ts")
    cutshort_latency = payload.get("cutshort_prediction_latency_ms")
    if cutshort_pred is not None and cutshort_ts is not None:
        pred_ts_key = None
        lat_key = None
        pred_key = None
        last_pred = _format_ts(cutshort_ts, tz_name=tz_name)
        lat = cutshort_latency
        pred = cutshort_pred or {}
        mode_txt = "cut-1"
    else:
        pred_ts_key = "active_prediction_ts" if preview_active else "last_prediction_ts"
        lat_key = "active_prediction_latency_ms" if preview_active else "last_prediction_latency_ms"
        pred_key = "active_prediction" if preview_active else "last_prediction"
        last_pred = _format_ts(payload.get(pred_ts_key), tz_name=tz_name)
        lat = payload.get(lat_key)
        pred = payload.get(pred_key) or {}
        mode_txt = "preview" if preview_active else "locked"
    lat_txt = f"{float(lat):.1f}ms" if lat is not None else "-"
    run_count = int(payload.get("prediction_count", 0))
    top_models = pred.get("top_two_models") or []
    if top_models:
        pred_model = str(top_models[0].get("model", "-"))
        pred_range = f"{float(pred.get('predicted_range_pct', 0.0)):.3f}%"
        pred_hi = float(pred.get("predicted_high", 0.0))
        pred_lo = float(pred.get("predicted_low", 0.0))
        pred_txt = f"{pred_model} {pred_range} {pred_lo:.2f}..{pred_hi:.2f}"
    else:
        pred_txt = "-"
    line1 = f"[{now}] Feed {dot} {feed_txt} | Bars {bars} | Last Bar {last_bar}"
    line2 = f"ML   runs={run_count} | {mode_txt}={last_pred} | latency={lat_txt} | top1={pred_txt}"
    line3 = f"Info {payload.get('status') or '-'}"
    return [line1, line2, line3]


async def run(args: argparse.Namespace) -> None:
    if args.instrument_type == "cryptocurrency":
        os.environ.setdefault("AGENTSMITH_WEEKEND_MODE", "calendar")
    provider_secret = os.getenv(args.secret_env, "").strip()
    refresh_token = os.getenv(args.refresh_env, "").strip()
    if not provider_secret or not refresh_token:
        raise RuntimeError(
            f"Missing tastytrade OAuth credentials. Set {args.secret_env} and {args.refresh_env}."
        )

    interval_td = parse_interval_to_timedelta(args.interval)
    interval_seconds = int(max(interval_td.total_seconds(), 1))
    model_version = getattr(args, "model_version", "v2")
    compare_model_version = _resolve_compare_model_version(
        model_version,
        getattr(args, "compare_model_version", "auto"),
    )
    state = SharedState(
        data_symbol=args.symbol,
        model_symbol=args.model_symbol,
        model_version=model_version,
        target_backfill=args.target_backfill_bars,
        ui_bars=args.ui_bars,
        interval_seconds=interval_seconds,
        forward_projection_bars=args.forward_projection_bars,
        display_tz=args.display_tz,
        compare_model_version=compare_model_version,
    )
    tracker = PredictionTracker(accuracy_window=20, history_window=50)
    compare_tracker = PredictionTracker(accuracy_window=20, history_window=50) if compare_model_version else None

    # Validation for bundled model directories.
    if model_version in ["v2", "v3", "v3_final", "v3_rmct", "v3_mqva"]:
        v_dir = Path(args.models_dir) / model_version
        if not v_dir.exists():
            print(f"  {model_version.upper()} models not found at {v_dir}, falling back to V1")
            model_version = "v1"
    if compare_model_version in ["v2", "v3", "v3_final", "v3_rmct", "v3_mqva"]:
        cv_dir = Path(args.models_dir) / compare_model_version
        if not cv_dir.exists():
            print(f"  Compare model {compare_model_version.upper()} not found at {cv_dir}, disabling compare overlay")
            compare_model_version = None
            compare_tracker = None
    state.model_version = model_version
    state.compare_model_version = compare_model_version or ""

    if _HAS_TARGET_SESSION_DISTRIBUTION and model_version in ["v2", "v3", "v3_final", "v3_rmct", "v3_mqva"]:
        try:
            session_distribution = load_or_build_target_session_distribution(
                data_dir=args.data_dir,
                models_dir=args.models_dir,
                symbol=args.model_symbol,
                primary_version=model_version,
                compare_version=compare_model_version if compare_model_version in ["v2", "v3", "v3_final", "v3_rmct", "v3_mqva"] else None,
                samples_per_session=500,
                holdout_start_year=2023,
            )
            state.set_session_distribution(session_distribution)
            print(
                "  Target-session matrix: "
                f"{len(session_distribution.get('rows') or [])} sessions x "
                f"{int(session_distribution.get('samples_per_session') or 0)} samples"
            )
        except Exception as exc:
            print(f"  Target-session matrix unavailable: {exc}")

    compare_predictor: Optional[Any] = None
    if model_version in ["v2", "v3", "v3_final", "v3_rmct", "v3_mqva"]:
        if _HAS_ENGINE:
            predictor = LivePredictionEngine(
                symbol=args.model_symbol,
                data_dir=Path(args.data_dir),
                models_dir=Path(args.models_dir),
            )
            predictor.set_model_version(model_version)

            model_type = type(predictor.mc_model).__name__
            if model_version == "v3_final":
                meta_type = "Balanced SGE (Phase 33 Bridge)"
                print(f"  Model: {meta_type} ({model_type})")
                print(f"  Features: {len(predictor.feature_names)}")
                final_path = Path(args.models_dir) / "v3_final" / f"v3_balanced_bundle_{args.model_symbol}.joblib"
                if final_path.exists():
                    try:
                        final_bundle = joblib.load(final_path)
                        weights = final_bundle.get("weights") or []
                        if weights:
                            print(f"  Class weights: {', '.join(str(x) for x in weights)}")
                    except Exception:
                        pass
            elif model_version == "v3_mqva":
                meta_type = "MQVA_Elite98"
                print(f"  Model: {meta_type} ({model_type})")
                print(f"  Features: {len(predictor.feature_names)}")
                if predictor.mqva_bundle:
                    quantiles = predictor.mqva_bundle.get("quantiles") or []
                    print(f"  Quantiles: {', '.join(str(q) for q in quantiles)}")
            elif model_version == "v3_rmct":
                meta_type = "RMCT_Elite100"
                print(f"  Model: {meta_type} ({model_type})")
                print(f"  Features: {len(predictor.feature_names)}")
                metrics_path = Path(args.models_dir) / "v3_rmct" / f"v3_rmct_metrics_{args.model_symbol}.json"
                if metrics_path.exists():
                    try:
                        with open(metrics_path) as f:
                            rmct_metrics = json.load(f)
                        print(
                            "  Val (Holdout 2023-2026): "
                            f"acc={float(rmct_metrics.get('acc', 0.0)):.1%}  "
                            f"macF1={float(rmct_metrics.get('macro_f1', 0.0)):.1%}  "
                            f"geom_ok={float(rmct_metrics.get('geom_ok_rate', 0.0)):.1%}"
                        )
                    except Exception:
                        pass
            elif model_version == "v3":
                meta_type = "SGE Base (Phase 33 Bridge)"
                print(f"  Model: {meta_type} ({model_type})")
                print(f"  Features: {len(predictor.feature_names)}")
                metrics_path = Path(args.models_dir) / "v3" / f"v3_sge_metrics_{args.model_symbol}.json"
                if metrics_path.exists():
                    try:
                        with open(metrics_path) as f:
                            sge_metrics = json.load(f)
                        print(
                            "  Val (Holdout 2023-2026): "
                            f"acc={float(sge_metrics.get('holdout_acc', 0.0)):.1%}  "
                            f"macF1={float(sge_metrics.get('holdout_macro_f1', 0.0)):.1%}  "
                            f"R_OUT={float((sge_metrics.get('holdout_recall') or {}).get('OUTSIDE', 0.0)):.1%}"
                        )
                        if sge_metrics.get("ood_acc") is not None:
                            print(
                                "  OOD tail (excluded recent window): "
                                f"acc={float(sge_metrics.get('ood_acc', 0.0)):.1%}  "
                                f"macF1={float(sge_metrics.get('ood_macro_f1', 0.0)):.1%}"
                            )
                    except Exception:
                        print(f"  Val (Holdout 2023-2026): acc=62.8%  macF1=61.3%  R_OUT=40.1%")
                else:
                    print(f"  Val (Holdout 2023-2026): acc=62.8%  macF1=61.3%  R_OUT=40.1%")
            else:
                meta_type = predictor.meta.get("model_type", "unknown")
                val_metrics = predictor.meta.get("val_metrics", {})
                print(f"  Model: {meta_type} ({model_type})")
                print(f"  Features: {len(predictor.feature_names)}")
                if val_metrics:
                    print(f"  Val (held-out 2023+): acc={val_metrics.get('acc', 0):.1%}  "
                          f"macF1={val_metrics.get('macF1', 0):.1%}  "
                          f"R_OUT={val_metrics.get('R_OUTSIDE', 0):.1%}")
            
            print(f"  Bar buffer: {len(predictor._bar_buffer)} bars warmed up")
            if compare_model_version in ["v2", "v3", "v3_final", "v3_rmct", "v3_mqva"]:
                compare_predictor = LivePredictionEngine(
                    symbol=args.model_symbol,
                    data_dir=Path(args.data_dir),
                    models_dir=Path(args.models_dir),
                )
                compare_predictor.set_model_version(compare_model_version)
                print(
                    "  Compare: "
                    f"{_model_version_label(compare_model_version)} "
                    f"({type(compare_predictor.mc_model).__name__})"
                )
        else:
            predictor = LiveRangePredictorV2(
                symbol=args.model_symbol,
                data_dir=Path(args.data_dir),
                models_dir=Path(args.models_dir),
            )
            print(f"  Using V2 eval-pipeline model ({len(predictor.feature_names)} features)")
    else:
        predictor = LiveRangePredictor(
            symbol=args.model_symbol,
            data_dir=Path(args.data_dir),
            models_dir=Path(args.models_dir),
        )
        print(f"  Using V1 model ({len(predictor.feature_names)} features)")
    feed = TastytradeCandleFeed(
        symbol=args.symbol,
        interval=args.interval,
        is_test=args.test,
        provider_secret=provider_secret,
        refresh_token=refresh_token,
        instrument_type=args.instrument_type,
        streamer_symbol=args.streamer_symbol,
        include_extended_hours=not args.no_extended_hours,
    )

    by_bars_start = datetime.now(tz=NY) - timedelta(seconds=interval_seconds * max(args.target_backfill_bars * 2, 100))
    by_days_start = datetime.now(tz=NY) - timedelta(days=max(args.backfill_days, 1))
    backfill_start = min(by_bars_start, by_days_start)

    data_tick_size = _tick_size_for_symbol(args.symbol)
    bars_by_ts: Dict[int, CandleBar] = {}
    cache_dirty = False
    last_cache_flush = time.monotonic()
    cache_enabled = not args.no_cache
    cache_path: Optional[Path] = None
    required_prediction_bars = max(args.min_bars, int(args.target_backfill_bars or args.min_bars))
    prediction_history_ready = False
    prediction_repair_from: Optional[datetime] = None

    def _prediction_history_gate(current_bars_by_ts: Dict[int, CandleBar]) -> tuple[bool, Optional[datetime]]:
        if len(current_bars_by_ts) < required_prediction_bars:
            return False, None
        pending = cache_gap_repair_start(
            current_bars_by_ts,
            interval_seconds=interval_seconds,
            target_backfill=args.target_backfill_bars,
            lookback_buffer_bars=30,
        )
        return pending is None, pending

    if cache_enabled:
        cache_path = Path(args.cache_file) if args.cache_file else _default_cache_path(
            Path(args.data_dir), args.symbol, args.interval
        )
        loaded = _load_cached_bars(cache_path, interval_seconds=interval_seconds, tick_size=data_tick_size)
        bars_by_ts = {ts: b for ts, b in loaded.items() if _is_valid_ohlc(b)}
        if len(bars_by_ts) != len(loaded):
            cache_dirty = True
        if bars_by_ts:
            repaired = 0
            try:
                repaired = await repair_cache_gaps_with_feed(
                    feed=feed,
                    bars_by_ts=bars_by_ts,
                    interval_seconds=interval_seconds,
                    target_backfill=args.target_backfill_bars,
                    tick_size=data_tick_size,
                )
            except Exception as exc:
                repaired = 0
                print(f"  Cache gap repair fetch failed: {exc}")
            if repaired:
                cache_dirty = True
                print(f"  Cache gap repair merged {repaired} bars from DXLink history")
                if cache_path is not None:
                    try:
                        _save_cached_bars(cache_path, bars_by_ts)
                        cache_dirty = False
                    except Exception as exc:
                        cache_dirty = True
                        print(f"  Cache save after repair failed: {exc}")
        repair_from = cache_gap_repair_start(
            bars_by_ts,
            interval_seconds=interval_seconds,
            target_backfill=args.target_backfill_bars,
            lookback_buffer_bars=30,
        )
        if repair_from is not None:
            print(
                "Cache gap still present but keeping recent cached bars until repair succeeds: "
                f"{repair_from.strftime('%Y-%m-%d %H:%M:%S %Z')}"
            )
        latest_cached_dt = datetime.fromtimestamp(max(bars_by_ts.keys()), tz=NY) if bars_by_ts else None
        resume_from = recommended_cache_resume_start(
            bars_by_ts,
            desired_start=backfill_start,
            interval_seconds=interval_seconds,
            target_backfill=args.target_backfill_bars,
            lookback_buffer_bars=30,
        )
        if resume_from is not None:
            if latest_cached_dt is not None:
                tail_resume = latest_cached_dt - timedelta(seconds=interval_seconds * 30)
                if resume_from < tail_resume:
                    print(
                        "Cache gap detected; repairing history from "
                        f"{resume_from.strftime('%Y-%m-%d %H:%M:%S %Z')}"
                    )
            backfill_start = max(backfill_start, resume_from)

        if bars_by_ts:
            boot_bars = sorted(bars_by_ts.values(), key=lambda b: b.ts)
            state.set_bars(boot_bars)
            prediction_history_ready, prediction_repair_from = _prediction_history_gate(bars_by_ts)
            if prediction_history_ready:
                # --- Only replay cached predictions after history is contiguous. ---
                if _HAS_ENGINE and hasattr(predictor, "load_cached_predictions"):
                    try:
                        rebuild_reason = _prediction_cache_rebuild_reason(
                            predictor=predictor,
                            candle_cache_path=cache_path,
                            models_dir=Path(args.models_dir),
                            model_version=model_version,
                            symbol=args.model_symbol,
                        )
                        if rebuild_reason:
                            print(f"  Prediction cache stale; rebuilding because {rebuild_reason}")
                        else:
                            cached_snaps = predictor.load_cached_predictions()
                            if cached_snaps:
                                for snap in cached_snaps:
                                    tracker.record(snap)
                                print(f"  Prediction cache: {len(cached_snaps)} sessions loaded from disk")
                    except Exception:
                        pass
                try:
                    _bootstrap_tracker_history_with_predictor(
                        tracker=tracker,
                        predictor=predictor,
                        bars=boot_bars,
                        min_bars=args.min_bars,
                        max_predictions=240,
                    )
                    latest_cached_pred_ts = max((int(s.ts) for s in tracker.by_session.values()), default=None)
                    catch_up_added = _catch_up_tracker_predictions_from_bars(
                        tracker=tracker,
                        predictor=predictor,
                        bars=boot_bars,
                        min_bars=args.min_bars,
                        start_after_ts=latest_cached_pred_ts,
                    )
                    if hasattr(predictor, "save_predictions"):
                        snaps_to_cache = sorted(tracker.by_session.values(), key=lambda snap: snap.ts)[-420:]
                        predictor.save_predictions(snaps_to_cache, replace=True)
                    state.bootstrap_predictions(tracker, boot_bars)
                    state.bootstrap_cutshort_predictions(
                        predictor=predictor,
                        bars=boot_bars,
                        min_bars=args.min_bars,
                        max_predictions=240,
                    )
                    if compare_predictor is not None and compare_tracker is not None:
                        _bootstrap_tracker_history_with_predictor(
                            tracker=compare_tracker,
                            predictor=compare_predictor,
                            bars=boot_bars,
                            min_bars=args.min_bars,
                            max_predictions=240,
                        )
                        latest_compare_cached_ts = max((int(s.ts) for s in compare_tracker.by_session.values()), default=None)
                        _catch_up_tracker_predictions_from_bars(
                            tracker=compare_tracker,
                            predictor=compare_predictor,
                            bars=boot_bars,
                            min_bars=args.min_bars,
                            start_after_ts=latest_compare_cached_ts,
                        )
                        state.bootstrap_compare_predictions(compare_tracker, boot_bars)
                        compare_warm_bootstrap_done = True
                        compare_initial_snapshot_done = True

                    latest_boot_boundary_end_idx, latest_boot_boundary_ts = _latest_closed_boundary_end_index(boot_bars)
                    prediction_stale_vs_bars = (
                        latest_boot_boundary_ts is not None
                        and (
                            state.last_prediction_ts is None
                            or int(state.last_prediction_ts) < int(latest_boot_boundary_ts)
                            or state.cutshort_prediction_boundary_ts is None
                            or int(state.cutshort_prediction_boundary_ts) < int(latest_boot_boundary_ts)
                        )
                    )
                    if prediction_stale_vs_bars and latest_boot_boundary_end_idx is not None:
                        latest_full = predictor.predict(boot_bars[:latest_boot_boundary_end_idx])
                        if latest_full is not None:
                            tracker.record(latest_full)
                            tracker.update_realized(predictor.last_ranges)
                            state.bootstrap_predictions(tracker, boot_bars)
                            state.bootstrap_cutshort_predictions(
                                predictor=predictor,
                                bars=boot_bars,
                                min_bars=args.min_bars,
                                max_predictions=240,
                            )
                            if hasattr(predictor, "save_predictions"):
                                snaps_to_cache = sorted(tracker.by_session.values(), key=lambda snap: snap.ts)[-420:]
                                predictor.save_predictions(snaps_to_cache, replace=True)
                        if compare_predictor is not None and compare_tracker is not None:
                            latest_compare = compare_predictor.predict(boot_bars[:latest_boot_boundary_end_idx])
                            if latest_compare is not None:
                                compare_tracker.record(latest_compare)
                                compare_tracker.update_realized(compare_predictor.last_ranges)
                                state.bootstrap_compare_predictions(compare_tracker, boot_bars)
                    if catch_up_added:
                        state.set_status(
                            f"Caught up {catch_up_added} cached boundary predictions from local candle history."
                        )
                except Exception as exc:
                    state.set_status(f"Warmup tracker bootstrap skipped: {exc}")
            else:
                if prediction_repair_from is not None:
                    state.set_status(
                        "Repairing candle history before predictions "
                        f"from {prediction_repair_from.strftime('%Y-%m-%d %H:%M:%S %Z')}"
                    )
                else:
                    state.set_status(
                        f"Loading candle history before predictions ({len(boot_bars)}/{required_prediction_bars})"
                    )

    server = _start_server(args.web_host, args.web_port, state)
    status_line = TerminalStatusLine(enabled=not args.verbose_log)
    url = f"http://{args.web_host}:{args.web_port}/"
    print(f"AgentSmith UI: {url}")
    if args.open_browser:
        _open_ui(url, chrome=not args.no_chrome)

    print("### Loading feed...")
    print("### Loading model bundle...")
    print("### Preparing dashboard...")

    print(
        f"Connecting stream data={args.symbol} model={args.model_symbol} "
        f"interval={args.interval} backfill_target={args.target_backfill_bars}..."
    )
    state.set_status(
        f"Connecting stream ({args.symbol}, {args.interval}) - backfill target {args.target_backfill_bars}"
    )

    last_prediction_boundary_ts: Optional[int] = (
        int(state.last_prediction_ts) if state.last_prediction_ts is not None else None
    )
    last_cutshort_prediction_boundary_ts: Optional[int] = (
        int(state.cutshort_prediction_boundary_ts) if state.cutshort_prediction_boundary_ts is not None else None
    )
    compare_last_prediction_boundary_ts: Optional[int] = (
        int(state.compare_last_prediction_ts) if state.compare_last_prediction_ts is not None else None
    )
    cutshort_bootstrap_ready = bool(
        state.cutshort_prediction_boundary_ts is not None
        and (
            state.last_prediction_ts is None
            or int(state.cutshort_prediction_boundary_ts) >= int(state.last_prediction_ts)
        )
    )
    warm_bootstrap_done = bool(
        prediction_history_ready
        and state.last_prediction_ts is not None
        and cutshort_bootstrap_ready
    )
    warm_bootstrap_attempted = warm_bootstrap_done
    initial_snapshot_done = bool(
        prediction_history_ready
        and state.last_prediction_ts is not None
        and cutshort_bootstrap_ready
    )
    compare_warm_bootstrap_done = bool(compare_model_version and prediction_history_ready and state.compare_last_prediction_ts is not None)
    compare_initial_snapshot_done = bool(compare_model_version and prediction_history_ready and state.compare_last_prediction_ts is not None)
    last_status_print = 0.0
    last_gap_repair_attempt = 0.0
    last_live_history_poll_attempt = 0.0
    last_preview_refresh_mono = 0.0

    def _latest_closed_boundary_prefix(cur_bars: List[CandleBar]) -> tuple[Optional[int], Optional[List[CandleBar]]]:
        if len(cur_bars) < max(args.min_bars + 1, 2):
            return None, None
        prev_bar = cur_bars[-2]
        latest_bar = cur_bars[-1]
        if int(latest_bar.ts) > int(prev_bar.ts) and _is_prediction_boundary_bar(int(prev_bar.ts)):
            return int(prev_bar.ts), cur_bars[:-1]
        return None, None

    def _active_preview_boundary_prefix(cur_bars: List[CandleBar]) -> tuple[Optional[int], Optional[List[CandleBar]]]:
        if len(cur_bars) < args.min_bars:
            return None, None
        latest_bar = cur_bars[-1]
        if _is_prediction_boundary_bar(int(latest_bar.ts)):
            return int(latest_bar.ts), cur_bars
        return None, None

    def _refresh_cutshort_prediction(
        cur_bars: List[CandleBar],
        boundary_ts: Optional[int],
        *,
        latency_ms: float,
        record_event: bool,
    ) -> bool:
        nonlocal last_cutshort_prediction_boundary_ts
        if boundary_ts is None or boundary_ts == last_cutshort_prediction_boundary_ts:
            return False
        end_idx: Optional[int] = None
        for i in range(len(cur_bars) - 1, -1, -1):
            if int(cur_bars[i].ts) == int(boundary_ts):
                end_idx = i + 1
                break
        if end_idx is None or (end_idx - 1) < args.min_bars:
            return False
        try:
            cut_snap = predictor.predict(cur_bars[: end_idx - 1])
        except Exception:
            cut_snap = None
        if cut_snap is None:
            return False
        state.set_cutshort_prediction(
            cut_snap,
            boundary_ts=int(boundary_ts),
            latency_ms=float(latency_ms),
            record_event=record_event,
        )
        last_cutshort_prediction_boundary_ts = int(boundary_ts)
        return True

    try:
        async for bar in feed.stream(start_time=backfill_start):
            now_mono = time.monotonic()

            if bar is None:
                now_dt_ny = datetime.now(tz=NY)
                market_should_be_live = False
                try:
                    market_live_fn = getattr(feed, "_market_should_be_live", None)
                    if callable(market_live_fn):
                        market_should_be_live = bool(market_live_fn(now_dt_ny))
                except Exception:
                    market_should_be_live = False

                latest_seen_ts = max(bars_by_ts.keys()) if bars_by_ts else 0
                live_history_stale = (
                    market_should_be_live
                    and (
                        latest_seen_ts <= 0
                        or (int(now_dt_ny.timestamp()) - int(latest_seen_ts)) >= max(interval_seconds * 2, 600)
                    )
                )
                if live_history_stale and (now_mono - last_live_history_poll_attempt) >= 20.0:
                    last_live_history_poll_attempt = now_mono
                    recent_start = now_dt_ny - timedelta(hours=3)
                    if latest_seen_ts > 0:
                        latest_dt_ny = datetime.fromtimestamp(int(latest_seen_ts), tz=NY)
                        recent_start = max(recent_start, latest_dt_ny - timedelta(minutes=30))
                    merged_live = 0
                    try:
                        recent_hist = await feed.fetch_history_range(
                            start_time=recent_start,
                            end_time=now_dt_ny,
                            tick_size=data_tick_size,
                            idle_timeout_seconds=1.5,
                            settle_timeouts_after_end=3,
                            max_idle_timeouts=12,
                        )
                    except Exception as exc:
                        recent_hist = []
                        state.set_status(f"Live history poll failed: {exc}")
                    if recent_hist:
                        for hist_bar in recent_hist:
                            if not _is_valid_ohlc(hist_bar):
                                continue
                            hist_bts = bucket_timestamp(hist_bar.ts, interval_seconds)
                            hist_merged = merge_bucket_bar(
                                bars_by_ts.get(hist_bts),
                                hist_bar,
                                hist_bts,
                                tick_size=data_tick_size,
                            )
                            prev = bars_by_ts.get(hist_bts)
                            if (
                                prev is None
                                or prev.open != hist_merged.open
                                or prev.high != hist_merged.high
                                or prev.low != hist_merged.low
                                or prev.close != hist_merged.close
                                or prev.volume != hist_merged.volume
                            ):
                                bars_by_ts[hist_bts] = hist_merged
                                merged_live += 1
                        if merged_live > 0:
                            cache_dirty = True
                            bars = sorted(bars_by_ts.values(), key=lambda b: b.ts)
                            state.set_bars(bars)
                            state.mark_feed_seen()
                            prediction_history_ready, prediction_repair_from = _prediction_history_gate(bars_by_ts)
                            state.set_status(
                                f"Recovered {merged_live} live candles via recent history poll."
                            )
                            closed_boundary_ts, closed_boundary_bars = _latest_closed_boundary_prefix(bars)
                            if (
                                closed_boundary_ts is not None
                                and closed_boundary_bars is not None
                                and prediction_history_ready
                                and closed_boundary_ts != last_prediction_boundary_ts
                            ):
                                t0 = time.perf_counter()
                                snap = None
                                err = None
                                try:
                                    snap = predictor.predict(closed_boundary_bars)
                                except Exception as exc:
                                    err = str(exc)
                                latency_ms = (time.perf_counter() - t0) * 1000.0
                                if err:
                                    state.set_error(f"Prediction error: {err}")
                                elif snap is not None:
                                    state.clear_error()
                                    tracker.record(snap)
                                    if _HAS_ENGINE and hasattr(predictor, "_save_prediction"):
                                        predictor._save_prediction(snap)
                                    tracker.update_realized(predictor.last_ranges)
                                    state.set_prediction(snap, latency_ms=latency_ms, tracker=tracker)
                                    last_prediction_boundary_ts = closed_boundary_ts
                                    _refresh_cutshort_prediction(
                                        closed_boundary_bars,
                                        closed_boundary_ts,
                                        latency_ms=latency_ms,
                                        record_event=True,
                                    )
                                    if compare_predictor is not None and compare_tracker is not None:
                                        try:
                                            compare_snap = compare_predictor.predict(closed_boundary_bars)
                                        except Exception:
                                            compare_snap = None
                                        if compare_snap is not None:
                                            compare_tracker.record(compare_snap)
                                            compare_tracker.update_realized(compare_predictor.last_ranges)
                                            state.set_compare_prediction(compare_snap, latency_ms=latency_ms, tracker=compare_tracker)
                                            compare_last_prediction_boundary_ts = closed_boundary_ts

                if (not prediction_history_ready) and bars_by_ts and (now_mono - last_gap_repair_attempt) >= 15.0:
                    last_gap_repair_attempt = now_mono
                    try:
                        repaired = await repair_cache_gaps_with_feed(
                            feed=feed,
                            bars_by_ts=bars_by_ts,
                            interval_seconds=interval_seconds,
                            target_backfill=args.target_backfill_bars,
                            tick_size=data_tick_size,
                        )
                    except Exception as exc:
                        repaired = 0
                        state.set_status(f"Gap repair retry failed: {exc}")
                    if repaired:
                        cache_dirty = True
                        bars = sorted(bars_by_ts.values(), key=lambda b: b.ts)
                        state.set_bars(bars)
                        prediction_history_ready, prediction_repair_from = _prediction_history_gate(bars_by_ts)
                        if cache_path is not None:
                            try:
                                _save_cached_bars(cache_path, bars_by_ts)
                                cache_dirty = False
                            except Exception:
                                cache_dirty = True
                if cache_enabled and cache_dirty and cache_path is not None and (now_mono - last_cache_flush) >= args.cache_flush_seconds:
                    try:
                        _save_cached_bars(cache_path, bars_by_ts)
                        cache_dirty = False
                    except Exception:
                        pass
                    last_cache_flush = now_mono
                bars = sorted(bars_by_ts.values(), key=lambda b: b.ts)
                preview_boundary_ts, preview_bars = _active_preview_boundary_prefix(bars)
                preview_active = (
                    prediction_history_ready
                    and preview_boundary_ts is not None
                    and preview_bars is not None
                    and preview_boundary_ts != last_prediction_boundary_ts
                )
                if preview_active and (now_mono - last_preview_refresh_mono) >= 15.0:
                    t0 = time.perf_counter()
                    preview_snap: Optional[PredictionSnapshot] = None
                    preview_err: Optional[str] = None
                    try:
                        preview_snap = predictor.predict(preview_bars)
                    except Exception as exc:
                        preview_err = str(exc)
                    latency_ms = (time.perf_counter() - t0) * 1000.0
                    last_preview_refresh_mono = now_mono
                    if preview_err:
                        state.set_error(f"Preview error: {preview_err}")
                    elif preview_snap is not None:
                        state.clear_error()
                        state.set_preview_prediction(preview_snap, latency_ms=latency_ms)
                        boundary_hhmm = _hhmm_ny(preview_boundary_ts)
                        state.set_status(
                            f"Boundary candle preview active ({boundary_hhmm:04d}); locking prediction on candle close."
                        )
                elif not preview_active and state.preview_prediction_ts is not None:
                    state.clear_preview_prediction()
                if now_mono - last_status_print >= args.status_interval_seconds:
                    payload = state.payload()
                    status_line.update(_compact_status_lines(payload))
                    last_status_print = now_mono
                continue

            state.mark_feed_seen()
            if not _is_valid_ohlc(bar):
                # Skip bad feed ticks (e.g., zeroed OHLC snapshots).
                continue

            bts = bucket_timestamp(bar.ts, interval_seconds)
            merged = merge_bucket_bar(bars_by_ts.get(bts), bar, bts, tick_size=data_tick_size)
            if not _is_valid_ohlc(merged):
                continue
            prev = bars_by_ts.get(bts)
            bars_by_ts[bts] = merged
            if prev is None or prev.close != merged.close or prev.high != merged.high or prev.low != merged.low or prev.volume != merged.volume:
                cache_dirty = True

            # Keep memory bounded while preserving deep backfill history.
            max_keep = max(args.target_backfill_bars * 2, args.ui_bars * 4, 2000)
            if len(bars_by_ts) > max_keep:
                drop_n = len(bars_by_ts) - max_keep
                for ts in sorted(bars_by_ts.keys())[:drop_n]:
                    del bars_by_ts[ts]

            bars = sorted(bars_by_ts.values(), key=lambda b: b.ts)
            state.set_bars(bars)

            if not prediction_history_ready:
                prediction_history_ready, prediction_repair_from = _prediction_history_gate(bars_by_ts)

            if (
                prediction_history_ready
                and (not warm_bootstrap_done)
                and (not warm_bootstrap_attempted)
                and len(bars) >= required_prediction_bars
            ):
                warm_bootstrap_attempted = True
                try:
                    _bootstrap_tracker_history_with_predictor(
                        tracker=tracker,
                        predictor=predictor,
                        bars=bars,
                        min_bars=args.min_bars,
                        max_predictions=240,
                    )
                    latest_cached_pred_ts = max((int(s.ts) for s in tracker.by_session.values()), default=None)
                    catch_up_added = _catch_up_tracker_predictions_from_bars(
                        tracker=tracker,
                        predictor=predictor,
                        bars=bars,
                        min_bars=args.min_bars,
                        start_after_ts=latest_cached_pred_ts,
                    )
                    if hasattr(predictor, "save_predictions"):
                        snaps_to_cache = sorted(tracker.by_session.values(), key=lambda snap: snap.ts)[-420:]
                        predictor.save_predictions(snaps_to_cache, replace=True)
                    state.bootstrap_predictions(tracker, bars)
                    state.bootstrap_cutshort_predictions(
                        predictor=predictor,
                        bars=bars,
                        min_bars=args.min_bars,
                        max_predictions=240,
                    )
                    last_cutshort_prediction_boundary_ts = (
                        int(state.cutshort_prediction_boundary_ts)
                        if state.cutshort_prediction_boundary_ts is not None
                        else None
                    )
                    snaps = tracker.overlay_for_bars(bars)
                    if snaps:
                        last_prediction_boundary_ts = int(snaps[-1].ts)
                        _refresh_cutshort_prediction(
                            bars,
                            last_prediction_boundary_ts,
                            latency_ms=0.0,
                            record_event=False,
                        )
                    warm_bootstrap_done = True
                    initial_snapshot_done = True
                    if compare_predictor is not None and compare_tracker is not None:
                        _bootstrap_tracker_history_with_predictor(
                            tracker=compare_tracker,
                            predictor=compare_predictor,
                            bars=bars,
                            min_bars=args.min_bars,
                            max_predictions=240,
                        )
                        latest_compare_cached_ts = max((int(s.ts) for s in compare_tracker.by_session.values()), default=None)
                        _catch_up_tracker_predictions_from_bars(
                            tracker=compare_tracker,
                            predictor=compare_predictor,
                            bars=bars,
                            min_bars=args.min_bars,
                            start_after_ts=latest_compare_cached_ts,
                        )
                        state.bootstrap_compare_predictions(compare_tracker, bars)
                        compare_snaps = compare_tracker.overlay_for_bars(bars)
                        if compare_snaps:
                            compare_last_prediction_boundary_ts = int(compare_snaps[-1].ts)
                        compare_warm_bootstrap_done = True
                        compare_initial_snapshot_done = True
                    if catch_up_added:
                        state.set_status(
                            f"Caught up {catch_up_added} cached boundary predictions from local candle history."
                        )
                except Exception as exc:
                    state.set_status(f"Warmup tracker bootstrap skipped: {exc}")

            if prediction_history_ready and (not initial_snapshot_done) and len(bars) >= args.min_bars:
                # Bootstrap from the latest completed prediction boundary so startup
                # projection aligns with the M7 schedule (e.g., 15:55 -> 19:30-02:55).
                boundary_end_idx: Optional[int] = None
                boundary_ts: Optional[int] = None
                scan_start = len(bars) - 1
                if bars and _is_prediction_boundary_bar(int(bars[-1].ts)):
                    scan_start = len(bars) - 2
                for i in range(scan_start, -1, -1):
                    if _is_prediction_boundary_bar(bars[i].ts):
                        boundary_end_idx = i + 1
                        boundary_ts = int(bars[i].ts)
                        break

                if boundary_end_idx is not None and boundary_end_idx >= args.min_bars:
                    if boundary_ts is None or boundary_ts != last_prediction_boundary_ts:
                        t0 = time.perf_counter()
                        try:
                            snap0 = predictor.predict(bars[:boundary_end_idx])
                        except Exception as exc:
                            snap0 = None
                            state.set_status(f"Initial snapshot skipped: {exc}")
                        if snap0 is not None:
                            tracker.record(snap0)
                            if _HAS_ENGINE and hasattr(predictor, "_save_prediction"):
                                predictor._save_prediction(snap0)
                            tracker.update_realized(predictor.last_ranges)
                            state.set_prediction(
                                snap0,
                                latency_ms=(time.perf_counter() - t0) * 1000.0,
                                tracker=tracker,
                            )
                            initial_snapshot_done = True
                            if boundary_ts is not None:
                                last_prediction_boundary_ts = boundary_ts
                            _refresh_cutshort_prediction(
                                bars,
                                boundary_ts,
                                latency_ms=0.0,
                                record_event=True,
                            )
                        if (
                            compare_predictor is not None
                            and compare_tracker is not None
                            and (boundary_ts is None or boundary_ts != compare_last_prediction_boundary_ts)
                        ):
                            try:
                                compare_snap0 = compare_predictor.predict(bars[:boundary_end_idx])
                            except Exception:
                                compare_snap0 = None
                            if compare_snap0 is not None:
                                compare_tracker.record(compare_snap0)
                                compare_tracker.update_realized(compare_predictor.last_ranges)
                                state.set_compare_prediction(
                                    compare_snap0,
                                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                                    tracker=compare_tracker,
                                )
                                compare_initial_snapshot_done = True
                                if boundary_ts is not None:
                                    compare_last_prediction_boundary_ts = boundary_ts

            if not prediction_history_ready:
                if prediction_repair_from is not None:
                    state.set_status(
                        "Repairing candle history before predictions "
                        f"({len(bars)}/{args.target_backfill_bars}) from "
                        f"{prediction_repair_from.strftime('%Y-%m-%d %H:%M:%S %Z')}"
                    )
                else:
                    state.set_status(
                        f"Backfilling {len(bars)}/{args.target_backfill_bars} candles before predictions..."
                    )
            elif len(bars) < args.target_backfill_bars:
                if state.last_error:
                    state.set_status(f"{state.last_error} | Backfilling {len(bars)}/{args.target_backfill_bars}")
                else:
                    state.set_status(f"Backfilling {len(bars)}/{args.target_backfill_bars} candles...")
            else:
                if state.last_error:
                    state.set_status(f"{state.last_error} | Live feed active.")
                else:
                    state.set_status("Live feed active; predictions update on boundary candles.")

            latest = bars[-1]
            closed_boundary_ts, closed_boundary_bars = _latest_closed_boundary_prefix(bars)
            if closed_boundary_ts is not None and state.preview_prediction_ts == closed_boundary_ts:
                state.clear_preview_prediction()

            should_predict = (
                prediction_history_ready
                and closed_boundary_ts is not None
                and closed_boundary_bars is not None
                and closed_boundary_ts != last_prediction_boundary_ts
            )
            should_refresh_cutshort = (
                prediction_history_ready
                and closed_boundary_ts is not None
                and closed_boundary_bars is not None
                and closed_boundary_ts != last_cutshort_prediction_boundary_ts
            )
            if should_predict:
                t0 = time.perf_counter()
                snap: Optional[PredictionSnapshot] = None
                err: Optional[str] = None
                try:
                    snap = predictor.predict(closed_boundary_bars)
                except Exception as exc:
                    err = str(exc)
                latency_ms = (time.perf_counter() - t0) * 1000.0

                if err:
                    state.set_error(f"Prediction error: {err}")
                elif snap is not None:
                    state.clear_error()
                    tracker.record(snap)
                    if _HAS_ENGINE and hasattr(predictor, "_save_prediction"):
                        predictor._save_prediction(snap)
                    tracker.update_realized(predictor.last_ranges)
                    state.set_prediction(snap, latency_ms=latency_ms, tracker=tracker)
                    last_prediction_boundary_ts = closed_boundary_ts
                    _refresh_cutshort_prediction(
                        closed_boundary_bars,
                        closed_boundary_ts,
                        latency_ms=latency_ms,
                        record_event=True,
                    )
                    if compare_predictor is not None and compare_tracker is not None:
                        try:
                            compare_snap = compare_predictor.predict(closed_boundary_bars)
                        except Exception:
                            compare_snap = None
                        if compare_snap is not None:
                            compare_tracker.record(compare_snap)
                            compare_tracker.update_realized(compare_predictor.last_ranges)
                            state.set_compare_prediction(compare_snap, latency_ms=latency_ms, tracker=compare_tracker)
                            compare_last_prediction_boundary_ts = closed_boundary_ts
                    status_line.update(_compact_status_lines(state.payload()))
            elif should_refresh_cutshort:
                _refresh_cutshort_prediction(
                    closed_boundary_bars,
                    closed_boundary_ts,
                    latency_ms=0.0,
                    record_event=False,
                )

            preview_boundary_ts, preview_bars = _active_preview_boundary_prefix(bars)
            preview_active = (
                prediction_history_ready
                and preview_boundary_ts is not None
                and preview_bars is not None
                and preview_boundary_ts != last_prediction_boundary_ts
            )
            if preview_active and (
                state.preview_prediction_ts != preview_boundary_ts
                or (now_mono - last_preview_refresh_mono) >= 15.0
            ):
                t0 = time.perf_counter()
                preview_snap: Optional[PredictionSnapshot] = None
                preview_err: Optional[str] = None
                try:
                    preview_snap = predictor.predict(preview_bars)
                except Exception as exc:
                    preview_err = str(exc)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                last_preview_refresh_mono = now_mono
                if preview_err:
                    state.set_error(f"Preview error: {preview_err}")
                elif preview_snap is not None:
                    state.clear_error()
                    state.set_preview_prediction(preview_snap, latency_ms=latency_ms)
                    _refresh_cutshort_prediction(
                        preview_bars,
                        preview_boundary_ts,
                        latency_ms=latency_ms,
                        record_event=False,
                    )
                    boundary_hhmm = _hhmm_ny(preview_boundary_ts)
                    state.set_status(
                        f"Boundary candle preview active ({boundary_hhmm:04d}); locking prediction on candle close."
                    )
                    status_line.update(_compact_status_lines(state.payload()))
            elif not preview_active and state.preview_prediction_ts is not None:
                state.clear_preview_prediction()

            if cache_enabled and cache_dirty and cache_path is not None and (now_mono - last_cache_flush) >= args.cache_flush_seconds:
                try:
                    _save_cached_bars(cache_path, bars_by_ts)
                    cache_dirty = False
                except Exception:
                    pass
                last_cache_flush = now_mono

            if now_mono - last_status_print >= args.status_interval_seconds:
                payload = state.payload()
                status_line.update(_compact_status_lines(payload))
                last_status_print = now_mono
    finally:
        if cache_enabled and cache_dirty and cache_path is not None:
            try:
                _save_cached_bars(cache_path, bars_by_ts)
            except Exception:
                pass
        status_line.close()
        server.shutdown()
        server.server_close()


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="AgentSmith web UI runner (tastytrade feed + model + Lightweight Charts)."
    )
    p.add_argument("--symbol", default="ES", help="Data symbol label shown in UI.")
    p.add_argument("--streamer-symbol", default=None, help="Optional direct dxFeed streamer symbol override.")
    p.add_argument(
        "--instrument-type",
        default="future",
        choices=["future", "equity", "cryptocurrency"],
        help="Resolver type. Ignored when --streamer-symbol is provided.",
    )
    p.add_argument("--model-symbol", default="ES", help="Model bundle symbol used for inference (e.g. ES).")
    p.add_argument("--interval", default="5m", help="Candle interval (default: 5m).")
    p.add_argument("--backfill-days", type=int, default=5, help="Historical days to request on startup.")
    p.add_argument("--target-backfill-bars", type=int, default=5000, help="Target bars before fully warm.")
    p.add_argument("--min-bars", type=int, default=20, help="Minimum bars before prediction attempts.")
    p.add_argument("--ui-bars", type=int, default=5000, help="How many bars to send to the web chart.")
    p.add_argument(
        "--forward-projection-bars",
        type=int,
        default=12,
        help="How many bars ahead to draw current top-model projection boxes.",
    )
    p.add_argument("--web-host", default="127.0.0.1", help="Local web bind host.")
    p.add_argument("--web-port", type=int, default=8787, help="Local web bind port.")
    p.add_argument("--open-browser", action="store_true", default=True, help="Open browser on startup.")
    p.add_argument("--no-open-browser", action="store_true", help="Do not auto-open browser.")
    p.add_argument("--no-chrome", action="store_true", help="Do not force Google Chrome on macOS.")
    p.add_argument("--status-interval-seconds", type=float, default=2.0, help="Terminal status print cadence.")
    p.add_argument(
        "--display-tz",
        default=os.getenv("AGENTSMITH_DISPLAY_TZ", "America/New_York"),
        help="Display timezone for terminal/web labels (e.g. America/New_York, Etc/GMT+5).",
    )
    p.add_argument(
        "--verbose-log",
        action="store_true",
        help="Print each status line on a new line instead of fixed in-place status.",
    )
    p.add_argument("--data-dir", default="data", help="Path to project data directory.")
    p.add_argument("--models-dir", default="models", help="Path to model bundle directory.")
    p.add_argument("--model-version", default="v3", choices=["v1", "v2", "v3", "v3_final", "v3_rmct", "v3_mqva"],
                    help="Model version: v1 (orig), v2 (hydra), v3 (SGE Base / Phase 33 Bridge, default), v3_final (Balanced SGE / Phase 33 Bridge), v3_rmct, v3_mqva")
    p.add_argument(
        "--compare-model-version",
        default="auto",
        choices=["auto", "off", "v1", "v2", "v3", "v3_final", "v3_rmct", "v3_mqva"],
        help="Optional secondary model overlay. 'auto' compares MQVA/RMCT vs raw SGE, but leaves raw SGE single-model by default.",
    )
    p.add_argument("--no-cache", action="store_true", help="Disable local candle cache.")
    p.add_argument("--cache-file", default=None, help="Optional explicit cache path (parquet preferred).")
    p.add_argument("--cache-flush-seconds", type=float, default=3.0, help="How often to flush local cache.")
    p.add_argument("--test", action="store_true", help="Use tastytrade cert environment.")
    p.add_argument("--no-extended-hours", action="store_true", help="Disable extended-hours candles.")
    p.add_argument("--secret-env", default="TASTYTRADE_PROVIDER_SECRET", help="Env var with provider secret.")
    p.add_argument("--refresh-env", default="TASTYTRADE_REFRESH_TOKEN", help="Env var with refresh token.")
    return p


def main() -> None:
    if InconsistentVersionWarning is not None:
        warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
    warnings.filterwarnings("ignore", message=r"Trying to unpickle estimator IsotonicRegression.*")
    ensure_sklearn_version()
    args = build_arg_parser().parse_args()
    if args.no_open_browser:
        args.open_browser = False

    try:
        asyncio.run(run(args))
    except KeyboardInterrupt:
        print("Stopped.")
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
