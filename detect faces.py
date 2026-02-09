# f = focal length of camera
# w = width of image in pixle
# d = distace b/w camera and object in cm
# W = width of object in cm
# 
# f = (w*d)/W     -   (Used for calibration)
# d = (W*f)/w     -   (Used to mesure distance)
# 
# average distance between eye = 63

import cv2
import cvzone
from cvzone.FaceMeshModule import FaceMeshDetector

cap = cv2.VideoCapture(0)
detector = FaceMeshDetector()

while True:
    success, img = cap.read()
    img, faces = detector.findFaceMesh(img, draw=True)
    
    for face in faces:
        pointLeft = face[145]
        pointRight = face[374]
        # Drawing 
        cv2.circle(img,pointLeft,5,(255,0,255),cv2.FILLED)
        cv2.circle(img,pointRight,5,(255,0,255),cv2.FILLED)
        cv2.line(img,pointLeft, pointRight, (0,200,0), 2)
        
        w,_ = detector.findDistance(pointLeft,pointRight)
        W = 6.3 # in centimeter
        f = 560
        d = (W*f)/w
        # print(d)

        cvzone.putTextRect(img,f'Depth:{int(d)}cm',(face[10][0]-75,face[10][1]-50),scale = 2)

    cv2.imshow("Image",img)
    cv2.waitKey(1)

