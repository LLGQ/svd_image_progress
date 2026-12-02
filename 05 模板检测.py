import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

img1 = cv.imread("C:/Users/Administrator/Desktop/opencv_pythonProject/image1.jpg")
template = cv.imread("C:/Users/Administrator/Desktop/opencv_pythonProject/template.jpg")
plt.rcParams['font.sans-serif'] = ['SimHei']
# 模板匹配
res = cv.matchTemplate(img1, template, cv.TM_CCOEFF) #相关系数匹配法,1 表示完美匹配，-1 表示完全不匹配,值越大，匹配度越高
print(res)
print(res.shape)
# 找到匹配位置，最大值
min_val, max_val, min_loc, max_loc = cv.minMaxLoc(res)  # 返回最大值和最小值,以及最大值和最小值的坐标
print(max_val,max_loc,min_loc,max_loc)
top_left = max_loc
bottom_right = (top_left[0] + template.shape[1], top_left[1] + template.shape[0])
# 绘制矩形框
cv.rectangle(img1, top_left, bottom_right, (0, 255, 0), 2)
# 显示结果
plt.imshow(img1[:, :, ::-1])
plt.title("模板匹配结果")  # 注意这里的颜色通道要和opencv的颜色通道一致，否则会显示错误的颜色
plt.show()






















