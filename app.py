# ============================================================
# app.py — Streamlit Web App for Face Detection
# Run with: streamlit run app.py
# ============================================================

import cv2
import numpy as np
import streamlit as st
from PIL import Image
import io

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Face Detection App",
    page_icon="👤",
    layout="centered"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main { padding-top: 2rem; }
    .result-box {
        background: #f0fff4;
        border: 2px solid #21c55d;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .no-face-box {
        background: #fff7ed;
        border: 2px solid #f97316;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        margin: 1rem 0;
    }
    .result-num  { font-size: 2.5rem; font-weight: 700; color: #166534; }
    .result-text { font-size: 1rem; color: #555; }
</style>
""", unsafe_allow_html=True)

# ── Load cascade ──────────────────────────────────────────────
@st.cache_resource
def load_cascade():
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    return cv2.CascadeClassifier(cascade_path)

face_cascade = load_cascade()

# ── Header ────────────────────────────────────────────────────
st.title("👤 Face Detection App")
st.markdown("**Task 2 — AI Internship | Kodbud**")
st.markdown("Detects faces in uploaded images using **OpenCV Haar Cascades**.")
st.divider()

# ── Settings sidebar ──────────────────────────────────────────
st.sidebar.title("⚙️ Detection Settings")

scale_factor = st.sidebar.slider(
    "Scale Factor",
    min_value=1.05, max_value=1.5, value=1.1, step=0.05,
    help="How much the image is scaled at each step. Lower = more accurate but slower."
)

min_neighbors = st.sidebar.slider(
    "Min Neighbors",
    min_value=1, max_value=10, value=5, step=1,
    help="Higher = fewer but more reliable detections."
)

min_size = st.sidebar.slider(
    "Min Face Size (px)",
    min_value=10, max_value=100, value=30, step=10,
    help="Minimum size of face to detect."
)

box_color_name = st.sidebar.selectbox(
    "Box Color",
    ["Green", "Red", "Blue", "Yellow"]
)

color_map = {
    "Green" : (0, 255, 0),
    "Red"   : (0, 0, 255),
    "Blue"  : (255, 0, 0),
    "Yellow": (0, 255, 255),
}
box_color = color_map[box_color_name]

st.sidebar.divider()
st.sidebar.markdown("**ℹ️ How it works**")
st.sidebar.markdown("""
1. Upload an image
2. OpenCV converts it to grayscale
3. Haar Cascade scans for face patterns
4. Rectangles drawn around detected faces
""")

# ── Upload image ──────────────────────────────────────────────
st.subheader("📁 Upload an Image")
uploaded = st.file_uploader(
    "Choose a photo with faces",
    type=["jpg", "jpeg", "png", "webp"]
)

if uploaded is not None:
    # Read image
    file_bytes = np.asarray(bytearray(uploaded.read()), dtype=np.uint8)
    img        = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    gray       = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=min_value if (min_value := scale_factor) else 1.1,
        minNeighbors=min_neighbors,
        minSize=(min_size, min_size)
    )

    # Draw rectangles
    result_img = img.copy()
    for i, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(result_img, (x, y), (x+w, y+h), box_color, 3)
        cv2.putText(result_img, f"Face {i+1}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, box_color, 2)

    # Convert BGR to RGB for display
    result_rgb   = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
    original_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Show result count
    if len(faces) > 0:
        st.markdown(f"""
        <div class="result-box">
            <div class="result-num">👤 {len(faces)}</div>
            <div class="result-text">Face{"s" if len(faces) > 1 else ""} detected successfully!</div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="no-face-box">
            <div style="font-size:1.5rem;">😐 No faces detected</div>
            <div style="color:#555; margin-top:0.5rem;">
                Try lowering Scale Factor or Min Neighbors in the sidebar.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Show images side by side
    st.subheader("🖼️ Result")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Original**")
        st.image(original_rgb, use_container_width=True)
    with col2:
        st.markdown("**Detected Faces**")
        st.image(result_rgb, use_container_width=True)

    # Download button
    result_pil = Image.fromarray(result_rgb)
    buf = io.BytesIO()
    result_pil.save(buf, format="JPEG")
    st.download_button(
        label="⬇️ Download Result Image",
        data=buf.getvalue(),
        file_name="face_detection_result.jpg",
        mime="image/jpeg",
        use_container_width=True
    )

    # Face details
    if len(faces) > 0:
        st.divider()
        st.subheader("📊 Face Details")
        for i, (x, y, w, h) in enumerate(faces):
            st.markdown(f"**Face {i+1}** — Position: ({x}, {y}) | Size: {w}×{h}px")

else:
    st.info("👆 Upload an image above to detect faces.")
    st.markdown("""
    **Tips for best results:**
    - Use a clear, well-lit photo
    - Faces should be looking forward
    - Avoid blurry or very small faces
    """)

# ── Footer ────────────────────────────────────────────────────
st.divider()
st.caption("Built with OpenCV + Streamlit · Task 2 · AI Internship · Kodbud")
