# Key Concepts  

1. Real-time Processing: The app processes 30+ frames per second
2. AI/ML Integration: Uses pre-trained models (no need to train from scratch!)
3. Computer Vision: Converting images to data computers can understand
4. Web Interface: Making AI accessible through a simple web page




## Importing Libraries :

streamlit: Creates the web interface (buttons, text, video display)
cv2 (OpenCV): Handles the camera and image processing
DeepFace: AI library that detects emotions from faces
numpy: Works with image data (arrays of numbers)


## Face Detection Setup

Loads a pre-trained model (Haar Cascade) that knows how to find faces in images
(recognizes face patterns) 


## Creating the Layout

Splits the page into 2 columns:

col1 (wider): Shows the live video
col2 (narrower): Shows controls and information


## Session State (Memory)

Streamlit "forgets" things when you click buttons
Session state = app's memory that remembers if the camera is on or off


## Main Camera Loop 🎥

 * Opening the Camera => VideoCapture
 * Reading Frames
 * Emotion Analysis 🧠 :DeepFace analyzes the frame and detects emotions /Returns the strongest emotion (e.g., "happy", "sad")

 * Face Detection : Converts image to grayscale (black & white) - easier for detection

 * Drawing Rectangles
 * Adding Text
 * Displaying the Video : Converts colors (OpenCV uses BGR, Streamlit needs RGB)

## Updating the UI  :
Shows the emotion with a matching emoji

## Cleanup
When you stop the camera, this releases the webcam so other apps can use it
