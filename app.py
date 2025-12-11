import streamlit as st
import cv2
from deepface import DeepFace
import numpy as np

# Page configuration
st.set_page_config(page_title="Real-time Emotion Detection", layout="wide")

# Title and description
st.title("🎭 Real-time Emotion Detection")
st.markdown("This app detects faces and analyzes emotions in real-time using your webcam.")

# Initialize face cascade
faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Create layout columns
col1, col2 = st.columns([3, 1])

with col2:
    st.subheader("📹 Controls")
    
    # Camera selection
    camera_index = st.selectbox("Select Camera", [0, 1], index=0, 
                                help="Try 0 for built-in webcam, 1 for external")
    
    # Control buttons
    start_button = st.button("▶️ Start Camera", use_container_width=True)
    stop_button = st.button("⏹️ Stop Camera", use_container_width=True)
    
    st.divider()
    
    st.subheader("😊 Detected Emotion")
    emotion_display = st.empty()
    
    st.divider()
    
    st.subheader("📊 Details")
    faces_count = st.empty()
    fps_display = st.empty()

with col1:
    st.subheader("📸 Live Feed")
    frame_display = st.empty()
    status_message = st.empty()

# Initialize session state
if 'camera_running' not in st.session_state:
    st.session_state.camera_running = False

# Start camera
if start_button:
    st.session_state.camera_running = True
    status_message.success("✅ Camera started")

# Stop camera
if stop_button:
    st.session_state.camera_running = False
    status_message.info("⏸️ Camera stopped")

# Main camera loop
if st.session_state.camera_running:
    # Try to open the selected webcam
    cap = cv2.VideoCapture(camera_index)
    
    if not cap.isOpened():
        # Try alternate camera
        alt_camera = 0 if camera_index == 1 else 1
        cap = cv2.VideoCapture(alt_camera)
        
        if not cap.isOpened():
            status_message.error("❌ Cannot open webcam. Please check your camera connection.")
            st.session_state.camera_running = False
        else:
            status_message.warning(f"⚠️ Camera {camera_index} not found. Using camera {alt_camera} instead.")
    
    # Process video frames
    frame_count = 0
    
    while st.session_state.camera_running:
        ret, frame = cap.read()
        
        if not ret:
            status_message.error("❌ Failed to read from camera")
            break
        
        frame_count += 1
        
        try:
            # Analyze emotion using DeepFace
            result = DeepFace.analyze(frame, actions=['emotion'], enforce_detection=False)
            
            # Handle both single and multiple face results
            if isinstance(result, list):
                dominant_emotion = result[0]['dominant_emotion'] if result else "No face detected"
                emotion_scores = result[0]['emotion'] if result else {}
            else:
                dominant_emotion = result['dominant_emotion']
                emotion_scores = result['emotion']
            
        except Exception as e:
            dominant_emotion = "Processing..."
            emotion_scores = {}
        
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces using Haar Cascade
        faces = faceCascade.detectMultiScale(gray, 1.1, 4)
        
        # Draw rectangles around detected faces
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        # Add emotion text to the frame
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, dominant_emotion, (50, 50), font, 2, (0, 0, 255), 2, cv2.LINE_AA)
        
        # Convert BGR to RGB for Streamlit display
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Display the frame
        frame_display.image(frame_rgb, channels="RGB", use_container_width=True)
        
        # Update emotion display with emoji
        emotion_emoji = {
            'happy': '😊',
            'sad': '😢',
            'angry': '😠',
            'surprise': '😲',
            'fear': '😨',
            'disgust': '🤢',
            'neutral': '😐'
        }
        
        emoji = emotion_emoji.get(dominant_emotion.lower(), '🎭')
        emotion_display.markdown(f"## {emoji} {dominant_emotion.upper()}")
        
        # Display face count
        faces_count.metric("Faces Detected", len(faces))
        
        # Display frame info
        if frame_count % 10 == 0:  # Update every 10 frames
            fps_display.caption(f"Frame: {frame_count}")
        
        # Check if stop was pressed (button state changed)
        if not st.session_state.camera_running:
            break
    
    # Release the camera
    cap.release()
    
else:
    # Show placeholder when camera is not running
    frame_display.info("👆 Click 'Start Camera' to begin emotion detection")
    emotion_display.markdown("## 🎭 Waiting...")
    faces_count.metric("Faces Detected", 0)

# Instructions in the sidebar
with st.sidebar:
    st.header("ℹ️ Instructions")
    st.markdown("""
    1. **Select your camera** from the dropdown (usually 0 or 1)
    2. Click **Start Camera** to begin
    3. Position your face in front of the camera
    4. The app will detect your face and show your emotion
    5. Click **Stop Camera** when done
    
    ### 🎯 Tips:
    - Make sure you have good lighting
    - Look directly at the camera
    - Try different facial expressions!
    - Press Stop before closing the app
    
    ### 📦 Requirements:
    ```
    pip install streamlit
    pip install opencv-python
    pip install deepface
    pip install tf-keras
    ```
    """)
    
    st.divider()
    
    st.header("🎭 Emotions Detected:")
    st.markdown("""
    - 😊 Happy
    - 😢 Sad
    - 😠 Angry
    - 😲 Surprise
    - 😨 Fear
    - 🤢 Disgust
    - 😐 Neutral
    """)