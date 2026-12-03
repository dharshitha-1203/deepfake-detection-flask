import cv2
import glob

path = glob.glob(r"C:\Users\USER\Downloads\face-recognition-using-deep-learning-master\face-recognition-using-deep-learning-master\dataset\aakash\*png")
for file in path:
    img = cv2.imread(file)
    cv2.imshow("Image", img)
    cv2.waitKey(1)
    break
    
