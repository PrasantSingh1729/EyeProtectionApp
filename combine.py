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
from cvzone.PlotModule import LivePlot




def FaceDepthMeasurement(img, face):
    pointLeft = face[145]
    pointRight = face[374]
    # Drawing 
    # cv2.circle(img,pointLeft,5,(255,0,255),cv2.FILLED)
    # cv2.circle(img,pointRight,5,(255,0,255),cv2.FILLED)
    # cv2.line(img,pointLeft, pointRight, (0,200,0), 2)
    w,_ = detector.findDistance(pointLeft,pointRight)
    W = 6.3 # in centimeter
    # Finding the distance
    f = 560
    d = (W*f)/w
    cvzone.putTextRect(img,f'Depth:{int(d)}cm',(25,50),scale = 2)
    return d


def BlinkCounter(img, face):
    global plotY, ratioList, blinkCounter, prev, curr, idList,eyeClosed
    # for id in idList:
    #     cv2.circle(img,face[id],2,(255,0,255),cv2.FILLED)
    leftUp = face[159]
    leftDown = face[23]
    leftLeft = face[130]
    leftRight = face[243]
    # cv2.circle(img,leftUp,2,(0,255,0),cv2.FILLED)
    # cv2.circle(img,leftDown,2,(0,255,0),cv2.FILLED)
    # cv2.circle(img,leftLeft,2,(0,255,0),cv2.FILLED)
    # cv2.circle(img,leftRight,2,(0,255,0),cv2.FILLED)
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
    
    if dx<8 and eyeClosed:
        eyeClosed = False
        
     
    cvzone.putTextRect(img,f'Blink Count: {blinkCounter}',(25,100),scale=2)
    imgPlot = plotY.update(dx)
    # cv2.imshow("Plot",imgPlot)


def solve(distance, blinkCounter):
    global cap
    while True:
        success, img = cap.read()
        img, faces = detector.findFaceMesh(img, draw=False)
        
        if faces:
            face = faces[0]
            distance = FaceDepthMeasurement(img,face)
            BlinkCounter(img,face)
            cv2.imshow("Image",img)
            cv2.waitKey(1)


    


if __name__ == '__main__':

    cap = cv2.VideoCapture(0)
    detector = FaceMeshDetector(maxFaces=1)
    plotY = LivePlot(640,360,[-26,26],invert=True)
    ratioList = []
    prev = 0
    curr = 0
    idList = [22,23,24,26,110,157,158,159,160,161,130,243]
    eyeClosed = False

    distance = 0
    blinkCounter = 0
    
    solve(distance, blinkCounter)
    