# ============================================================
# detect_image.py — Detect faces in an image file
# Usage: python detect_image.py
# ============================================================

import cv2
import os
import sys

script_dir = os.path.dirname(os.path.abspath(__file__))

# ── Load Haar Cascade (built into OpenCV, no download needed) ─
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    print("ERROR: Could not load Haar Cascade!")
    sys.exit(1)

# ── Load image ────────────────────────────────────────────────
image_path = os.path.join(script_dir, "test_image.jpg")

if not os.path.exists(image_path):
    print("No test_image.jpg found.")
    print("Place any image named 'test_image.jpg' in this folder.")
    print("Or run: python detect_webcam.py  (for live webcam)")
    input("\nPress Enter to exit...")
    sys.exit(1)

img   = cv2.imread(image_path)
gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# ── Detect faces ──────────────────────────────────────────────
faces = face_cascade.detectMultiScale(
    gray,
    scaleFactor=1.1,
    minNeighbors=5,
    minSize=(30, 30)
)

print("="*45)
print("      FACE DETECTION — IMAGE MODE")
print("="*45)
print(f"\nImage    : {image_path}")
print(f"Faces    : {len(faces)} detected")

# ── Draw rectangles around faces ──────────────────────────────
for i, (x, y, w, h) in enumerate(faces):
    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 255, 0), 3)
    cv2.putText(img, f"Face {i+1}", (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

# ── Save output image ─────────────────────────────────────────
output_path = os.path.join(script_dir, "output_image.jpg")
cv2.imwrite(output_path, img)
print(f"Output   : saved as output_image.jpg")

# ── Show result ───────────────────────────────────────────────
print("\nShowing result... (press any key to close)")
cv2.imshow("Face Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
