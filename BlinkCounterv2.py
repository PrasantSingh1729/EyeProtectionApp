from pickle import FALSE
import cv2
import cvzone
from cvzone.FaceMeshModule import FaceMeshDetector
from cvzone.PlotModule import LivePlot

cap = cv2.VideoCapture(0)
detector = FaceMeshDetector()
plotY = LivePlot(640,360,[-26,26],invert=True)
ratioList = []
blinkCounter = 0
prev = 0
curr = 0
idList = [22,23,24,26,110,157,158,159,160,161,130,243]
eyeClosed = False
while True:
    success, img = cap.read()
    img, faces = detector.findFaceMesh(img,draw=False)
    for face in faces:
        for id in idList:
            cv2.circle(img,face[id],2,(255,0,255),cv2.FILLED)
        leftUp = face[159]
        leftDown = face[23]
        leftLeft = face[130]
        leftRight = face[243]
        cv2.circle(img,leftUp,2,(0,255,0),cv2.FILLED)
        cv2.circle(img,leftDown,2,(0,255,0),cv2.FILLED)
        cv2.circle(img,leftLeft,2,(0,255,0),cv2.FILLED)
        cv2.circle(img,leftRight,2,(0,255,0),cv2.FILLED)
        lengthVer,_ =detector.findDistance(leftUp,leftDown)
        lengthHor,_ =detector.findDistance(leftLeft,leftRight)

        # cv2.line(img,leftUp,leftDown,(0,200,0), 2)
        # cv2.line(img,leftLeft,leftRight,(0,200,0), 2)

        ratio = (lengthVer/lengthHor)*100
        ratioList.append(ratio)
        if len(ratioList)>5:
            ratioList.pop(0)
        
        ratioAvg = sum(ratioList)/len(ratioList)
        prev = curr
        curr = ratioAvg
        #finding change in ratio 
        dx = (prev-curr)/0.1

        if dx>10 and not eyeClosed:
            blinkCounter+=1
            eyeClosed=True
        
        if dx<10 and eyeClosed:
            eyeClosed = False
        
        
        cvzone.putTextRect(img,f'Blink Count: {blinkCounter}',(face[10][0]-75,face[10][1]-50),scale=2)
        # imgPlot = plotY.update(dx)
        # cv2.imshow("Plot",imgPlot)

    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()