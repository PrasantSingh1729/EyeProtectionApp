import cv2
from cvzone.FaceMeshModule import FaceMeshDetector
detector = FaceMeshDetector(maxFaces=1)
cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()
    if not success:
        break

    # Detect face landmarks
    frame = cv2.flip(frame, 1)  # Flip horizontally for mirror view
    faces = detector.findFaceMesh(frame)

    if faces:
        # Get the landmark points of the left eye
        landmarks = faces[0]
        left_eye = landmarks[159:145:-1]
        left_eye_center = left_eye.mean(axis=0)

        # Calculate the eye aspect ratio (EAR)
        eye_width = ((left_eye[0][0] - left_eye[3][0]) ** 2 + (left_eye[0][1] - left_eye[3][1]) ** 2) ** 0.5
        eye_height1 = ((left_eye[1][0] - left_eye[5][0]) ** 2 + (left_eye[1][1] - left_eye[5][1]) ** 2) ** 0.5
        eye_height2 = ((left_eye[2][0] - left_eye[4][0]) ** 2 + (left_eye[2][1] - left_eye[4][1]) ** 2) ** 0.5
        eye_height = (eye_height1 + eye_height2) / 2
        ear = eye_height / eye_width

        # Detect blink
        # Detect blink
        if ear.size > 0 and ear[0] < 0.2:
            print("Blink detected")

    
    cv2.imshow("Frame", frame)
    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
