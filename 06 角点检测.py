import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

img1 = cv.imread("C:/Users/Administrator/Desktop/opencv_pythonProject/image1.jpg")
img2 = cv.imread("C:/Users/Administrator/Desktop/opencv_pythonProject/jiaodian.jpg")
gray = cv.cvtColor(img1,cv.COLOR_BGR2GRAY)
# Harris角点检测
gray1 = np.float32(gray) # 转换为浮点数
harris = cv.cornerHarris(gray1,2,3,0.05)
print(harris)
# 设置阈值，绘制角点
print(harris>0.01*harris.max())
img1[harris>0.01*harris.max()]=[0,0,255]

plt.imshow(img1[:, :, ::-1])
plt.show()



#shi-tomasi角点检测
corners = cv.goodFeaturesToTrack(gray,maxCorners=500,qualityLevel=0.1,minDistance=10)
# 绘制角点
for corner in corners:
    x,y = corner.ravel()
    cv.circle(img1,(int(x),int(y)),3,(0,255,0),-1)

plt.imshow(img1[:, :, ::-1])
plt.show()









