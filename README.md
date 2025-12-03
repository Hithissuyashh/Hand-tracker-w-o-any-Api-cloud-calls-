Hand Tracking Virtual Boundary System

This project implements a real-time hand tracking prototype using classical OpenCV techniques without relying on MediaPipe, OpenPose, or ML models. The system identifies the user’s fingertip and determines whether the interaction is SAFE, WARNING, or DANGER based on its distance from a virtual boundary rendered on the screen. It uses adaptive thresholding for hand segmentation, contour extraction for detecting the hand shape, and the convex hull to locate the fingertip. A defined Region of Interest (ROI) ensures that only the hand is processed, avoiding interference from the face or background. When the fingertip moves closer to the virtual red box, the system dynamically evaluates the distance and classifies the interaction: SAFE is displayed when the hand is comfortably far from the boundary 
🟢; WARNING appears when the hand is approaching 
🟡; and DANGER is triggered when the fingertip touches or crosses the threshold 
🔴. In the DANGER state, a clear on-screen “DANGER DANGER” alert is shown. 
The final output includes the hand contour, convex hull, fingertip marker, virtual zone, FPS counter, and state label. The entire pipeline runs smoothly on CPU using only Python, OpenCV, and NumPy, demonstrating that reliable gesture proximity detection can be achieved through classical computer vision methods alone.
