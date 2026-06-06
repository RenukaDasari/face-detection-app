# ============================================================
# detect_webcam.py — Live face detection using webcam
# Usage: python detect_webcam.py
# Press Q to quit
# ============================================================

import cv2
import sys

# ── Load Haar Cascade ─────────────────────────────────────────
cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(cascade_path)

if face_cascade.empty():
    print("ERROR: Could not load Haar Cascade!")
    sys.exit(1)

# ── Open webcam ───────────────────────────────────────────────
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Could not open webcam!")
    print("Make sure your webcam is connected and not used by another app.")
    input("\nPress Enter to exit...")
    sys.exit(1)

print("="*45)
print("     FACE DETECTION — WEBCAM MODE")
print("="*45)
print("\nWebcam started!")
print("Press Q to quit.")
print("Press S to save a screenshot.")

screenshot_count = 0

while True:
    ret, frame = cap.read()

    if not ret:
        print("ERROR: Failed to read from webcam.")
        break

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30)
    )

    # Draw rectangle and label for each face
    for i, (x, y, w, h) in enumerate(faces):
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 3)
        cv2.putText(frame, f"Face {i+1}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Show face count on screen
    label = f"Faces detected: {len(faces)}"
    cv2.putText(frame, label, (10, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 200, 255), 2)

    # Show controls hint
    cv2.putText(frame, "Q = Quit | S = Screenshot", (10, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.imshow("Face Detection - Live Webcam", frame)

    key = cv2.waitKey(1) & 0xFF

    # Q to quit
    if key == ord('q') or key == ord('Q'):
        print("\nQuitting...")
        break

    # S to save screenshot
    if key == ord('s') or key == ord('S'):
        screenshot_count += 1
        filename = f"screenshot_{screenshot_count}.jpg"
        cv2.imwrite(filename, frame)
        print(f"Screenshot saved: {filename}")

cap.release()
cv2.destroyAllWindows()
print("Done!")
