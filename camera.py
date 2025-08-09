import cv2
import numpy as np
import os
import hand_tracking_module as htm

brushThickness = 15
eraserThickness = 100

folderPath = "Header"
my_list = os.listdir(folderPath)
print(my_list)
overlayList = []
for imPath in my_list:
    image = cv2.imread(f'{folderPath}/{imPath}')
    image = cv2.resize(image, (1280, 126))
    overlayList.append(image)
print(len(overlayList))
header = overlayList[0]
drawColor = (255, 0, 255)

cap = cv2.VideoCapture(0)
print(cap.get(3))
print(cap.get(4))
cap.set(3, 1280)
cap.set(4, 720)
print(cap.get(3))
print(cap.get(4))

detector = htm.HandDetector(detection_con=1, max_hands=1)

xp, yp = 0, 0
imgCanvas = np.zeros((720, 1280, 3), np.uint8)

while True:

    # 1. Import image
    success, img = cap.read()

    img = cv2.flip(img, 1)

    #2. Find Hand Landmarks
    img = detector.find_hands(img)
    lm_list = detector.find_position(img, draw=False)

    if len(lm_list) != 0:

        # print(lmList)

        # tip of index and middle fingers
        x1, y1 = lm_list[8][1:]
        x2, y2 = lm_list[12][1:]

        # 3. Check which fingers are up
        fingers = detector.fingers_up()
        # print(fingers)

        # 4. If Selection Mode - Two finger are up
        if fingers[1] and fingers[2]:
            print("Selection Mode")
            # Checking for the click
            xp, yp = 0, 0
            if y1 < 126:
                if 100 < x1 < 320:
                    header = overlayList[0]
                    drawColor = (255, 255, 0)
                elif 330 < x1 < 550:
                    header = overlayList[1]
                    drawColor = (135, 206, 235)
                elif 560 < x1 < 800:
                    header = overlayList[2]
                    drawColor = (0, 255, 0)
                elif 810 < x1 < 1100:
                    header = overlayList[3]
                    drawColor = (0, 0, 0)  # Eraser
            cv2.rectangle(img, (x1, y1 - 25), (x2, y2 + 25), drawColor, cv2.FILLED)

        # 5. If Drawing Mode - Index finger is up
        elif fingers[1] and fingers[2] == False:
            cv2.circle(img, (x1, y1), 15, drawColor, cv2.FILLED)
            print("Drawing Mode")
            if xp == 0 and yp == 0:
                xp, yp = x1, y1

            thickness = eraserThickness if drawColor == (0, 0, 0) else brushThickness
            cv2.line(img, (xp, yp), (x1, y1), drawColor, thickness)
            cv2.line(imgCanvas, (xp, yp), (x1, y1), drawColor, thickness)

            xp, yp = x1, y1

        # Clear Canvas when all fingers are up
        elif all(x == 1 for x in fingers):
            imgCanvas = np.zeros((720, 1280, 3), np.uint8)

    # Setting the header image
    img[0:126, 0:1280] = header
    imgCanvas = cv2.resize(imgCanvas, (img.shape[1], img.shape[0]))
    img = cv2.addWeighted(img, 0.5, imgCanvas, 0.5, 0)
    cv2.imshow("Image", img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()  # stop capturing the image/video
cv2.destroyAllWindows()