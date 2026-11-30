"""Browser-local low-latency preview with sampled frames for Python inference."""

from __future__ import annotations

from camera_settings import LIVE_CAMERA

import streamlit as st


_HTML = """
<div class="sign-camera">
  <div class="sign-camera__view">
    <video class="sign-camera__source" playsinline muted></video>
    <canvas class="sign-camera__canvas" width="640" height="480"></canvas>
  </div>
  <div class="sign-camera__controls">
    <button class="sign-camera__start" type="button">Start camera</button>
    <button class="sign-camera__stop" type="button" disabled>Stop</button>
    <span class="sign-camera__status">Camera is stopped</span>
  </div>
</div>
"""

_CSS = """
.sign-camera { width: 100%; color: var(--st-text-color); }
.sign-camera__view {
  position: relative;
  width: 100%;
  overflow: hidden;
  aspect-ratio: 4 / 3;
  background: #111;
  border-radius: 8px;
}
.sign-camera__source { display: none; }
.sign-camera__canvas { display: block; width: 100%; height: 100%; object-fit: contain; }
.sign-camera__controls { display: flex; align-items: center; gap: .5rem; padding-top: .45rem; }
.sign-camera__controls button {
  border: 1px solid var(--st-primary-color);
  border-radius: 6px;
  padding: .35rem .75rem;
  color: var(--st-primary-color);
  background: var(--st-background-color);
  font: inherit;
  cursor: pointer;
}
.sign-camera__controls button:disabled { opacity: .5; cursor: default; }
.sign-camera__status { font-size: .85rem; opacity: .8; }
"""

_JS = r"""
const instances = new WeakMap();
const connections = [
  [0,1],[1,2],[2,3],[3,4], [0,5],[5,6],[6,7],[7,8],
  [5,9],[9,10],[10,11],[11,12], [9,13],[13,14],[14,15],[15,16],
  [13,17],[17,18],[18,19],[19,20], [0,17]
];
const fingerColors = [
  "#e66e23", "#28d237", "#14dcff", "#af4baa", "#149bff"
];
const pointColors = [
  [1,2,3,4], [5,6,7,8], [9,10,11,12], [13,14,15,16], [17,18,19,20]
];

function colorForPoint(i) {
  for (let f = 0; f < pointColors.length; f++) if (pointColors[f].includes(i)) return fingerColors[f];
  return "#e6e6e6";
}
function colorForEdge(a, b) {
  for (let f = 0; f < pointColors.length; f++) {
    if (pointColors[f].includes(a) && pointColors[f].includes(b)) return fingerColors[f];
  }
  return "#a5a5a5";
}

export default function(component) {
  const { parentElement, data, setTriggerValue } = component;
  let state = instances.get(parentElement);
  if (!state) {
    const video = parentElement.querySelector(".sign-camera__source");
    const canvas = parentElement.querySelector(".sign-camera__canvas");
    const startButton = parentElement.querySelector(".sign-camera__start");
    const stopButton = parentElement.querySelector(".sign-camera__stop");
    const status = parentElement.querySelector(".sign-camera__status");
    const sampleCanvas = document.createElement("canvas");
    const sampleContext = sampleCanvas.getContext("2d", {alpha: false});
    const context = canvas.getContext("2d", {alpha: false});
    state = {video, canvas, context, startButton, stopButton, status,
             sampleCanvas, sampleContext, stream: null, prediction: null,
             raf: 0, timer: 0, sequence: 0, setTriggerValue};
    instances.set(parentElement, state);

    const draw = () => {
      if (state.video.readyState >= 2) {
        const w = state.video.videoWidth || 640;
        const h = state.video.videoHeight || 480;
        if (state.canvas.width !== w || state.canvas.height !== h) {
          state.canvas.width = w;
          state.canvas.height = h;
        }
        state.context.drawImage(state.video, 0, 0, w, h);
        const p = state.prediction;
        if (p && Array.isArray(p.landmarks) && p.landmarks.length === 21) {
          const pts = p.landmarks.map(([x,y]) => [x*w,y*h]);
          for (const [a,b] of connections) {
            state.context.beginPath();
            state.context.moveTo(pts[a][0], pts[a][1]);
            state.context.lineTo(pts[b][0], pts[b][1]);
            state.context.strokeStyle = colorForEdge(a,b);
            state.context.lineWidth = Math.max(2,w/270);
            state.context.stroke();
          }
          for (let i=0;i<pts.length;i++) {
            state.context.beginPath();
            state.context.arc(pts[i][0],pts[i][1],Math.max(4,w/150),0,Math.PI*2);
            state.context.fillStyle = colorForPoint(i);
            state.context.fill();
          }
          const xs = pts.map(p=>p[0]), ys = pts.map(p=>p[1]);
          const left=Math.max(0,Math.min(...xs)-10), top=Math.max(0,Math.min(...ys)-10);
          const right=Math.min(w-1,Math.max(...xs)+10), bottom=Math.min(h-1,Math.max(...ys)+10);
          state.context.strokeStyle="#000"; state.context.lineWidth=4;
          state.context.strokeRect(left,top,right-left,bottom-top);
          const label=String(p.label || "");
          state.context.font=`bold ${Math.max(30,w*.055)}px sans-serif`;
          state.context.lineWidth=5; state.context.strokeStyle="#fff";
          state.context.strokeText(label,left,Math.max(32,top-12));
          state.context.fillStyle="#000";
          state.context.fillText(label,left,Math.max(32,top-12));
        }
      }
      state.raf = requestAnimationFrame(draw);
    };

    state.startButton.onclick = async () => {
      try {
        state.status.textContent = "Requesting camera…";
        state.stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: {
            width: {ideal: data.width, max: data.width},
            height: {ideal: data.height, max: data.height},
            frameRate: {min: data.minimumFps, ideal: data.targetFps, max: data.maxFps}
          }
        });
        state.video.srcObject = state.stream;
        await state.video.play();
        const track = state.stream.getVideoTracks()[0];
        const actual = track.getSettings();
        state.status.textContent = `Live · ${actual.width || 640}×${actual.height || 480} · ${Math.round(actual.frameRate || 0)} fps`;
        state.startButton.disabled = true;
        state.stopButton.disabled = false;
        if (!state.raf) draw();
        const period = 1000 / data.recognitionFps;
        state.timer = window.setInterval(() => {
          if (state.video.readyState < 2) return;
          const width = data.detectorWidth;
          const height = Math.round(width * state.video.videoHeight / state.video.videoWidth);
          state.sampleCanvas.width = width;
          state.sampleCanvas.height = height;
          state.sampleContext.drawImage(state.video,0,0,width,height);
          const jpeg = state.sampleCanvas.toDataURL("image/jpeg",0.68).split(",")[1];
          state.setTriggerValue("frame", {jpeg, sequence: ++state.sequence});
        }, period);
      } catch (error) {
        state.status.textContent = `Camera error: ${error.message || error}`;
      }
    };
    state.stopButton.onclick = () => {
      if (state.timer) window.clearInterval(state.timer);
      state.timer = 0;
      if (state.stream) state.stream.getTracks().forEach(track => track.stop());
      state.stream = null;
      state.video.srcObject = null;
      state.prediction = null;
      if (state.raf) cancelAnimationFrame(state.raf);
      state.raf = 0;
      state.context.clearRect(0,0,state.canvas.width,state.canvas.height);
      state.status.textContent = "Camera is stopped";
      state.startButton.disabled = false;
      state.stopButton.disabled = true;
      state.setTriggerValue("camera_stopped", true);
    };
  }
  state.prediction = data.prediction || null;
  state.setTriggerValue = setTriggerValue;
  return () => {
    if (state.timer) window.clearInterval(state.timer);
    if (state.raf) cancelAnimationFrame(state.raf);
    if (state.stream) state.stream.getTracks().forEach(track => track.stop());
    instances.delete(parentElement);
  };
}
"""


_CAMERA = st.components.v2.component(
    "sign_text_local_camera",
    html=_HTML,
    css=_CSS,
    js=_JS,
)


def live_camera(*, prediction: dict | None, key: str):
    """Render a browser-side smooth preview and sample frames for prediction."""
    return _CAMERA(
        key=key,
        width="stretch",
        height=430,
        data={
            "width": LIVE_CAMERA.width,
            "height": LIVE_CAMERA.height,
            "minimumFps": LIVE_CAMERA.minimum_fps,
            "targetFps": LIVE_CAMERA.target_fps,
            "maxFps": LIVE_CAMERA.max_fps,
            "recognitionFps": LIVE_CAMERA.recognition_fps,
            "detectorWidth": LIVE_CAMERA.detector_width,
            "prediction": prediction,
        },
        on_frame_change=lambda: None,
        on_camera_stopped_change=lambda: None,
    )
