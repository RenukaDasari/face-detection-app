# Task 2: Face Detection App

## Project Structure
```
face-detection/
├── app.py               ← Streamlit web app (upload image)
├── detect_image.py      ← Detect faces in test_image.jpg
├── detect_webcam.py     ← Live webcam face detection
├── requirements.txt     ← Libraries
└── test_image.jpg       ← Add your own image here (optional)
```

## Steps

### 1. Install libraries
```
pip install -r requirements.txt
```

### 2. Launch Streamlit app (upload any image)
```
streamlit run app.py
```

### OR — Detect from an image file
- Place any photo as `test_image.jpg` in this folder
```
python detect_image.py
```

### OR — Live webcam detection
```
python detect_webcam.py
```
- Press **Q** to quit
- Press **S** to save a screenshot

## Features
- Upload any image and detect all faces instantly
- Adjust detection settings (scale factor, min neighbors, box color)
- Download the result image
- Live webcam mode with screenshot support
- No external dataset needed (Haar Cascade is built into OpenCV)
