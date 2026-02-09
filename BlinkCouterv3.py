"""
Blink Detection System - Compatible with MediaPipe 0.10.30+
Works with the latest MediaPipe versions available on pip
"""

import cv2
import time
import tkinter as tk
from tkinter import messagebox
from collections import deque
import numpy as np

# Try different MediaPipe import methods for compatibility
try:
    import mediapipe as mp
    from mediapipe import solutions
    from mediapipe.framework.formats import landmark_pb2
    print(f"✅ MediaPipe {mp.__version__} loaded successfully")
except ImportError as e:
    print(f"❌ Error importing MediaPipe: {e}")
    print("Please install: pip install mediapipe opencv-python numpy")
    exit(1)


class BlinkDetector:
    def __init__(self, blink_threshold=12):
        """
        Initialize the blink detector
        
        Args:
            blink_threshold: Minimum number of blinks required per minute
        """
        print("Initializing Blink Detector...")
        
        # Initialize MediaPipe Face Mesh with updated API
        try:
            self.mp_face_mesh = solutions.face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            print("✅ Face Mesh initialized")
        except Exception as e:
            print(f"❌ Error initializing Face Mesh: {e}")
            exit(1)
        
        self.mp_drawing = solutions.drawing_utils
        self.mp_drawing_styles = solutions.drawing_styles
        
        # Eye landmark indices for MediaPipe Face Mesh
        self.LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
        self.RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
        
        # Blink detection parameters
        self.EAR_THRESHOLD = 0.21  # Eye Aspect Ratio threshold
        self.CONSECUTIVE_FRAMES = 2  # Frames below threshold to register blink
        
        # Tracking variables
        self.blink_counter = 0
        self.frame_counter = 0
        self.blink_timestamps = deque(maxlen=100)
        self.blink_threshold = blink_threshold
        
        # State variables
        self.last_alert_time = 0
        self.ALERT_COOLDOWN = 60  # Seconds between alerts
        
    def calculate_ear(self, eye_landmarks):
        """Calculate Eye Aspect Ratio (EAR)"""
        # Vertical distances
        v1 = np.linalg.norm(np.array(eye_landmarks[1]) - np.array(eye_landmarks[5]))
        v2 = np.linalg.norm(np.array(eye_landmarks[2]) - np.array(eye_landmarks[4]))
        
        # Horizontal distance
        h = np.linalg.norm(np.array(eye_landmarks[0]) - np.array(eye_landmarks[3]))
        
        # EAR calculation
        ear = (v1 + v2) / (2.0 * h)
        return ear
    
    def get_eye_landmarks(self, landmarks, indices, img_width, img_height):
        """Extract eye landmark coordinates"""
        coords = []
        for idx in indices:
            landmark = landmarks[idx]
            x = int(landmark.x * img_width)
            y = int(landmark.y * img_height)
            coords.append((x, y))
        return coords
    
    def draw_eye_region(self, frame, eye_coords, ear_value, label):
        """Draw eye landmarks and EAR value on frame"""
        # Draw eye points
        for coord in eye_coords:
            cv2.circle(frame, coord, 2, (0, 255, 0), -1)
        
        # Draw convex hull around eye
        hull = cv2.convexHull(np.array(eye_coords))
        cv2.drawContours(frame, [hull], -1, (0, 255, 0), 1)
        
        # Display EAR value near eye
        text_pos = (eye_coords[0][0] - 50, eye_coords[0][1] - 10)
        cv2.putText(frame, f"{label} EAR: {ear_value:.2f}", 
                   text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    def show_alert(self):
        """Show popup alert for insufficient blinking"""
        try:
            root = tk.Tk()
            root.withdraw()
            messagebox.showwarning(
                "Blink Alert",
                f"Warning: You've only blinked {self.get_blinks_last_minute()} times in the last minute!\n"
                f"Recommended: {self.blink_threshold}+ blinks per minute.\n"
                "Remember to blink regularly to avoid eye strain!"
            )
            root.destroy()
        except Exception as e:
            print(f"Alert: Low blink rate! ({self.get_blinks_last_minute()} blinks/min)")
    
    def get_blinks_last_minute(self):
        """Get number of blinks in the last 60 seconds"""
        current_time = time.time()
        one_minute_ago = current_time - 60
        recent_blinks = sum(1 for timestamp in self.blink_timestamps 
                           if timestamp >= one_minute_ago)
        return recent_blinks
    
    def check_and_alert(self):
        """Check if blinking is sufficient and alert if needed"""
        current_time = time.time()
        
        if current_time - self.last_alert_time >= self.ALERT_COOLDOWN:
            blinks_last_minute = self.get_blinks_last_minute()
            
            if blinks_last_minute < self.blink_threshold:
                self.show_alert()
                self.last_alert_time = current_time
    
    def run(self):
        """Main loop for blink detection"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Error: Cannot access camera")
            print("Please check:")
            print("  1. Camera is connected")
            print("  2. No other app is using the camera")
            print("  3. Camera permissions are granted")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        print("\n" + "="*50)
        print("🎥 BLINK DETECTION SYSTEM STARTED")
        print("="*50)
        print(f"📊 Threshold: {self.blink_threshold} blinks per minute")
        print("❌ Press 'q' to quit")
        print("="*50 + "\n")
        
        start_time = time.time()
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            # Flip frame horizontally for mirror view
            frame = cv2.flip(frame, 1)
            
            # Convert to RGB for MediaPipe
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.mp_face_mesh.process(rgb_frame)
            
            img_height, img_width = frame.shape[:2]
            
            if results.multi_face_landmarks:
                for face_landmarks in results.multi_face_landmarks:
                    # Draw face mesh (optional)
                    self.mp_drawing.draw_landmarks(
                        image=frame,
                        landmark_list=face_landmarks,
                        connections=solutions.face_mesh.FACEMESH_TESSELATION,
                        landmark_drawing_spec=None,
                        connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_tesselation_style()
                    )
                    
                    # Get eye landmarks
                    left_eye_coords = self.get_eye_landmarks(
                        face_landmarks.landmark, self.LEFT_EYE_INDICES, img_width, img_height
                    )
                    right_eye_coords = self.get_eye_landmarks(
                        face_landmarks.landmark, self.RIGHT_EYE_INDICES, img_width, img_height
                    )
                    
                    # Calculate EAR for both eyes
                    left_ear = self.calculate_ear(left_eye_coords)
                    right_ear = self.calculate_ear(right_eye_coords)
                    avg_ear = (left_ear + right_ear) / 2.0
                    
                    # Draw eye regions
                    self.draw_eye_region(frame, left_eye_coords, left_ear, "Left")
                    self.draw_eye_region(frame, right_eye_coords, right_ear, "Right")
                    
                    # Blink detection logic
                    if avg_ear < self.EAR_THRESHOLD:
                        self.frame_counter += 1
                    else:
                        if self.frame_counter >= self.CONSECUTIVE_FRAMES:
                            self.blink_counter += 1
                            self.blink_timestamps.append(time.time())
                            print(f"👁️  Blink #{self.blink_counter} detected!")
                        
                        self.frame_counter = 0
            
            # Display statistics
            blinks_last_minute = self.get_blinks_last_minute()
            
            # Draw info panel
            cv2.rectangle(frame, (10, 10), (350, 140), (0, 0, 0), -1)
            cv2.putText(frame, f"Total Blinks: {self.blink_counter}", 
                       (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, f"Blinks (Last 60s): {blinks_last_minute}", 
                       (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            cv2.putText(frame, f"Threshold: {self.blink_threshold}/min", 
                       (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            # Status indicator
            if blinks_last_minute >= self.blink_threshold:
                status = "GOOD"
                color = (0, 255, 0)
            else:
                status = "LOW"
                color = (0, 0, 255)
            
            cv2.putText(frame, f"Status: {status}", 
                       (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # Show frame
            cv2.imshow('Blink Detection System', frame)
            
            # Check for alert
            self.check_and_alert()
            
            # Quit on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        elapsed_time = time.time() - start_time
        cap.release()
        cv2.destroyAllWindows()
        self.mp_face_mesh.close()
        
        print("\n" + "="*50)
        print("📊 SESSION SUMMARY")
        print("="*50)
        print(f"Total blinks: {self.blink_counter}")
        print(f"Session duration: {elapsed_time:.1f} seconds")
        if elapsed_time > 0:
            print(f"Average blinks per minute: {(self.blink_counter / elapsed_time) * 60:.1f}")
        print("="*50)


if __name__ == "__main__":
    try:
        detector = BlinkDetector(blink_threshold=12)
        detector.run()
    except KeyboardInterrupt:
        print("\n\n⏹️  Stopped by user")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("\nIf you see import errors, run:")
        print("  pip install --upgrade mediapipe opencv-python numpy")