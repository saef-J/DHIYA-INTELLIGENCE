import cv2
import streamlit as st
import tempfile
import torch
import os
import time

from pathlib import Path
from ultralytics import YOLO


# =========================================================
# 01. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="DHIYA INTELLIGENCE",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# 02. CYBER BLUE DESIGN
# =========================================================

st.markdown("""
<style>
.stApp {
    background:
        radial-gradient(ellipse at 10% 5%, rgba(0,210,255,.13), transparent 35%),
        radial-gradient(ellipse at 90% 15%, rgba(111,75,255,.13), transparent 35%),
        linear-gradient(135deg, #030916, #07152a 55%, #050b18);
    color: #eaf6ff;
}

.block-container {
    max-width: 1500px;
    padding-top: 1.8rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #091a31, #050d1c);
    border-right: 1px solid rgba(0,210,255,.25);
}

h1, h2, h3 {
    color: #f3f9ff !important;
}

p, label {
    color: #b7cde4;
}

.hero {
    position: relative;
    overflow: hidden;
    padding: 38px 30px;
    border-radius: 22px;
    border: 1px solid rgba(0,210,255,.4);
    background:
        radial-gradient(circle at 85% 50%, rgba(0,210,255,.2), transparent 30%),
        linear-gradient(120deg, #0b1c36, #101b3b);
    box-shadow: 0 12px 40px rgba(0,0,0,.35);
    margin-bottom: 24px;
}

.hero-title {
    font-size: clamp(28px, 4vw, 45px);
    font-weight: 900;
    letter-spacing: 2px;
    color: #ffffff;
}

.hero-blue {
    color: #16d9ff;
    text-shadow: 0 0 18px rgba(22,217,255,.4);
}

.hero-subtitle {
    font-size: 12px;
    letter-spacing: 2px;
    color: #a7c7e9;
    margin-top: 10px;
}

.hero-line {
    height: 3px;
    width: 110px;
    border-radius: 10px;
    margin-top: 20px;
    background: linear-gradient(90deg, #00d9ff, #9875ff);
}

.radar {
    position: absolute;
    right: 45px;
    top: 50%;
    transform: translateY(-50%);
    width: 135px;
    height: 135px;
    border: 1px solid rgba(0,217,255,.4);
    border-radius: 50%;
    background:
        repeating-radial-gradient(
            circle,
            transparent 0 19px,
            rgba(0,217,255,.18) 20px 21px
        );
    overflow: hidden;
}

.radar::before {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: 50%;
    background: conic-gradient(
        from 0deg,
        transparent 0deg,
        transparent 270deg,
        rgba(0,217,255,.65) 360deg
    );
    animation: radar-spin 4s linear infinite;
}

.radar::after {
    content: "";
    position: absolute;
    width: 7px;
    height: 7px;
    background: #00eaff;
    border-radius: 50%;
    top: 34%;
    left: 67%;
    box-shadow: 0 0 14px #00eaff;
}

@keyframes radar-spin {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}

.section-heading {
    font-size: 17px;
    font-weight: 800;
    letter-spacing: 1px;
    border-left: 4px solid #00d9ff;
    padding-left: 13px;
    margin: 20px 0 17px 0;
    color: #eaf7ff;
}

[data-testid="stMetric"] {
    background: linear-gradient(145deg, #102641, #0b1930);
    border: 1px solid rgba(0,217,255,.27);
    border-radius: 15px;
    padding: 18px;
    box-shadow: 0 8px 25px rgba(0,0,0,.2);
}

[data-testid="stMetricLabel"] {
    color: #9dbbd9 !important;
}

[data-testid="stMetricValue"] {
    color: #ffffff !important;
}

.stButton button {
    border-radius: 11px;
    min-height: 47px;
    font-weight: 800;
    border: 1px solid rgba(0,217,255,.35);
    transition: .2s ease;
}

.stButton button:hover {
    border-color: #00d9ff;
    box-shadow: 0 0 18px rgba(0,217,255,.2);
}

[data-testid="stFileUploader"] {
    background: rgba(11,29,53,.8);
    border: 1px dashed rgba(0,217,255,.5);
    border-radius: 15px;
    padding: 14px;
}

.footer {
    text-align: center;
    padding: 28px 10px;
    border-top: 1px solid rgba(0,217,255,.2);
    margin-top: 35px;
    color: #8ca9c8;
    font-size: 12px;
    line-height: 2.2;
}

.footer-name {
    color: #00d9ff;
    font-weight: 900;
    letter-spacing: 1px;
}

@media(max-width: 700px) {
    .radar {
        display: none;
    }
}
</style>

<div class="hero">
<div class="hero-title">🛡️ DHIYA <span class="hero-blue">INTELLIGENCE</span></div>
<div class="hero-subtitle">ARTIFICIAL INTELLIGENCE • COMPUTER VISION • SMART ANALYTICS</div>
<div class="hero-line"></div>
<div class="radar"></div>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 03. HARDWARE INFORMATION
# =========================================================

CUDA_AVAILABLE = torch.cuda.is_available()

DEVICE = 0 if CUDA_AVAILABLE else "cpu"

DEVICE_NAME = (
    torch.cuda.get_device_name(0)
    if CUDA_AVAILABLE
    else "CPU"
)


# =========================================================
# 04. LOAD AI MODEL
# =========================================================

@st.cache_resource
def load_model():
    ai_model = YOLO("yolo11n.pt")

    if torch.cuda.is_available():
        ai_model.to("cuda")

    return ai_model


model = load_model()


# =========================================================
# 05. SESSION STATE
# =========================================================

defaults = {
    "running": False,
    "cap": None,
    "video_path": None,
    "upload_name": None,
    "people_ids": set(),
    "vehicle_ids": set(),
    "frame_number": 0,
    "total_frames": 0,
    "current_people": 0,
    "current_vehicles": 0,
    "frame_image": None,
    "video_finished": False,
    "tracking_stopped": False,
    "last_fps": 0.0
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 06. STOP FUNCTION
# =========================================================

def stop_tracking():

    cap = st.session_state.get("cap")

    if cap is not None:
        cap.release()

    st.session_state.cap = None
    st.session_state.running = False
    st.session_state.tracking_stopped = True


# =========================================================
# 07. SIDEBAR
# =========================================================

st.sidebar.markdown("## 🛡️ SYSTEM CONTROL")
st.sidebar.markdown("---")

confidence = st.sidebar.slider(
    "Detection Confidence",
    0.1,
    0.9,
    0.4,
    0.05
)

st.sidebar.markdown("### SYSTEM STATUS")
st.sidebar.success("AI MODEL: ONLINE")
st.sidebar.info("TRACKING: BYTETRACK")

if CUDA_AVAILABLE:
    st.sidebar.success("GPU: RTX READY")
else:
    st.sidebar.warning("GPU: CPU MODE")

st.sidebar.markdown("---")
st.sidebar.markdown("### HARDWARE")

st.sidebar.markdown(f"**PROCESSOR:** {DEVICE_NAME}")
st.sidebar.markdown(
    f"**CUDA:** {'ENABLED' if CUDA_AVAILABLE else 'DISABLED'}"
)

st.sidebar.markdown("---")
st.sidebar.markdown("### PROJECT INFORMATION")

st.sidebar.markdown("""
**PROJECT:** DHIYA INTELLIGENCE

**DEVELOPER:** SAIF AL-MUNTATHER

**SPECIALIZATION:** ARTIFICIAL INTELLIGENCE SCIENCES

**TECHNOLOGY:** YOLO • PYTORCH • OPENCV
""")

st.sidebar.markdown("---")
st.sidebar.caption("INTELLIGENCE • DETECTION • ANALYSIS")


# =========================================================
# 08. VIDEO UPLOAD
# =========================================================

st.markdown(
    '<div class="section-heading">01 / VIDEO SOURCE</div>',
    unsafe_allow_html=True
)

uploaded_video = st.file_uploader(
    "SELECT VIDEO FILE",
    type=["mp4", "mov", "avi", "mkv"],
    help="Upload a video before starting AI tracking.",
    key="video_uploader"
)


# =========================================================
# 09. VIDEO FILE MANAGEMENT
# =========================================================

if uploaded_video is None:

    if not st.session_state.running:

        old_path = st.session_state.video_path

        if (
            old_path
            and old_path != "sample.mp4"
            and Path(old_path).exists()
        ):
            try:
                os.remove(old_path)
            except OSError:
                pass

        st.session_state.video_path = None
        st.session_state.upload_name = None

    else:
        st.warning(
            "Stop tracking before removing the current video."
        )

else:

    if (
        st.session_state.upload_name != uploaded_video.name
        or st.session_state.video_path is None
    ):

        if st.session_state.running:

            st.warning(
                "Stop the current analysis before changing video."
            )

        else:

            video_bytes = uploaded_video.getvalue()
            suffix = Path(uploaded_video.name).suffix

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(video_bytes)
                st.session_state.video_path = temp_file.name

            st.session_state.upload_name = uploaded_video.name

    if st.session_state.video_path:
        st.success(f"VIDEO READY: {uploaded_video.name}")


# =========================================================
# 10. SYSTEM OVERVIEW
# =========================================================

st.markdown("---")

st.markdown(
    '<div class="section-heading">02 / SYSTEM OVERVIEW</div>',
    unsafe_allow_html=True
)


# =========================================================
# 11. TRACKING PANEL
# =========================================================

@st.fragment(run_every=0.15)
def tracking_panel():

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "PEOPLE NOW",
        st.session_state.current_people
    )

    c2.metric(
        "VEHICLES NOW",
        st.session_state.current_vehicles
    )

    c3.metric(
        "UNIQUE PEOPLE",
        len(st.session_state.people_ids)
    )

    c4.metric(
        "UNIQUE VEHICLES",
        len(st.session_state.vehicle_ids)
    )

    st.markdown("---")

    st.markdown(
        '<div class="section-heading">03 / VIDEO MONITORING</div>',
        unsafe_allow_html=True
    )

    start_col, stop_col = st.columns(2)

    with start_col:
        start_clicked = st.button(
            "▶ START AI TRACKING",
            type="primary",
            disabled=st.session_state.running,
            key="start_tracking"
        )

    with stop_col:
        stop_clicked = st.button(
            "■ STOP TRACKING",
            disabled=not st.session_state.running,
            key="stop_tracking"
        )

    # STOP

    if stop_clicked:
        stop_tracking()
        st.info("TRACKING STOPPED — SYSTEM REMAINS ONLINE")

    # START

    if start_clicked:

        if (
            uploaded_video is None
            or not st.session_state.video_path
            or not Path(st.session_state.video_path).exists()
        ):

            st.error(
                "NO VIDEO UPLOADED — PLEASE UPLOAD A VIDEO FIRST."
            )

        else:

            cap = cv2.VideoCapture(
                st.session_state.video_path
            )

            if cap.isOpened():

                st.session_state.cap = cap
                st.session_state.running = True
                st.session_state.tracking_stopped = False
                st.session_state.video_finished = False

                st.session_state.people_ids = set()
                st.session_state.vehicle_ids = set()

                st.session_state.frame_number = 0

                st.session_state.total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                st.session_state.current_people = 0
                st.session_state.current_vehicles = 0
                st.session_state.frame_image = None
                st.session_state.last_fps = 0.0

            else:

                cap.release()
                st.error("UNABLE TO OPEN VIDEO SOURCE.")

    video_display = st.empty()
    progress_display = st.empty()
    status_display = st.empty()

    # IDLE OR STOPPED

    if not st.session_state.running:

        if st.session_state.frame_image is not None:
            video_display.image(
                st.session_state.frame_image,
                channels="RGB",
                width="stretch"
            )

        if st.session_state.video_finished:
            status_display.success(
                "VIDEO ANALYSIS COMPLETED"
            )

        elif st.session_state.tracking_stopped:
            status_display.info(
                "TRACKING STOPPED SUCCESSFULLY"
            )

        else:
            status_display.info(
                "SYSTEM READY — WAITING FOR VIDEO"
            )

        return

    # READ FRAME

    cap = st.session_state.cap

    if cap is None:
        st.session_state.running = False
        return

    success, frame = cap.read()

    if not success:

        cap.release()

        st.session_state.cap = None
        st.session_state.running = False
        st.session_state.video_finished = True

        status_display.success(
            "AI TRACKING COMPLETED SUCCESSFULLY"
        )

        return

    # AI DETECTION

    start_time = time.perf_counter()

    try:

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=confidence,
            device=DEVICE,
            imgsz=640,
            verbose=False
        )

    except Exception as error:

        stop_tracking()

        status_display.error(
            f"AI PROCESSING ERROR: {error}"
        )

        return

    elapsed = time.perf_counter() - start_time

    if elapsed > 0:
        st.session_state.last_fps = 1.0 / elapsed

    # COUNT OBJECTS

    people = 0
    vehicles = 0

    vehicle_classes = [
        "car",
        "bus",
        "truck",
        "motorcycle",
        "bicycle"
    ]

    boxes = results[0].boxes

    if boxes is not None:

        for box in boxes:

            if box.id is None:
                continue

            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            track_id = int(box.id[0])

            if class_name == "person":

                people += 1
                st.session_state.people_ids.add(track_id)

            elif class_name in vehicle_classes:

                vehicles += 1
                st.session_state.vehicle_ids.add(track_id)

    st.session_state.current_people = people
    st.session_state.current_vehicles = vehicles

    # DRAW DETECTIONS

    annotated = results[0].plot()

    annotated = cv2.cvtColor(
        annotated,
        cv2.COLOR_BGR2RGB
    )

    st.session_state.frame_image = annotated

    video_display.image(
        annotated,
        channels="RGB",
        width="stretch"
    )

    # PROGRESS

    st.session_state.frame_number += 1
    total = st.session_state.total_frames

    if total > 0:

        progress = min(
            st.session_state.frame_number / total,
            1.0
        )

        progress_display.progress(progress)

    # LIVE STATUS

    status_display.success(
        f"AI TRACKING ACTIVE | DEVICE: {DEVICE_NAME} | PROCESSING: {st.session_state.last_fps:.1f} FPS"
    )


tracking_panel()


# =========================================================
# 12. DEVELOPER FOOTER
# =========================================================

st.markdown("""
<div class="footer">
<div class="footer-name">DHIYA INTELLIGENCE</div>
ADVANCED ARTIFICIAL INTELLIGENCE & COMPUTER VISION
<br><br>
DEVELOPED BY
<div class="footer-name">SAIF AL-MUNTATHER | سيف المنتظر</div>
ARTIFICIAL INTELLIGENCE SCIENCES
<br>
<span style="color:#607b9c;">
UNIVERSITY PROJECT • PROTOTYPE VERSION
</span>
</div>
""", unsafe_allow_html=True)