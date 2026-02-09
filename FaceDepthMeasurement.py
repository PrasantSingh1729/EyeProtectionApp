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
from plyer import notification

cap = cv2.VideoCapture(0)
detector = FaceMeshDetector(maxFaces=1)
notification_sent = False
while True:
    success, img = cap.read()
    img, faces = detector.findFaceMesh(img, draw=True)
    
    if faces:
        face = faces[0]
        pointLeft = face[145]
        pointRight = face[374]
        
        # Drawing 
        cv2.circle(img,pointLeft,5,(255,0,255),cv2.FILLED)
        cv2.circle(img,pointRight,5,(255,0,255),cv2.FILLED)
        cv2.line(img,pointLeft, pointRight, (0,200,0), 2)
        
        w,_ = detector.findDistance(pointLeft,pointRight)
        W = 6.3 # in centimeter
        
        # Finding the focal Length
        # d = 15
        # f = (w*d)/W
        # print(f)

        # Finding the distance
        f = 560
        d = (W*f)/w
        print(d)
        if(d<40 and not notification_sent):
            notification.notify(title="Eye Care", message="Maintain distance from screen")
            notification_sent = True
        elif(d>40):
            notification_sent = False

        cvzone.putTextRect(img,f'Depth:{int(d)}cm',(face[10][0]-75,face[10][1]-50),scale = 2)

    cv2.imshow("Image",img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

