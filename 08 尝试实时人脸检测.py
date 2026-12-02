import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt

# 1. 加载 YuNet 模型
model_path = "face_detection_yunet_2026may.onnx"
detector = cv.FaceDetectorYN.create(
    model=model_path,
    config="",
    input_size=(320, 320),
    score_threshold=0.9,
    nms_threshold=0.3,
    top_k=5000
)


# 2. 打开默认摄像头（0 通常代表内置摄像头）
cap = cv.VideoCapture(0)

if not cap.isOpened():
    print("无法打开摄像头！")
    exit()

print("摄像头已开启，按 'q' 键退出...")

while True:
    # 3. 读取一帧画面
    ret, frame = cap.read()
    if not ret:
        print("读取摄像头画面失败")
        break

    # 4. 设置检测器的输入尺寸为当前帧的实际大小
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))

    # 5. 检测人脸
    retval, faces = detector.detect(frame)

    # 6. 绘制检测结果
    if faces is not None:
        for face in faces:
            # 人脸框左上角坐标和宽高
            x = int(face[0])
            y = int(face[1])
            w_box = int(face[2])
            h_box = int(face[3])

            # 绘制人脸框
            cv.rectangle(frame, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)

            # 绘制关键点（眼睛、鼻子、嘴角）
            cv.circle(frame, (int(face[4]), int(face[5])), 2, (255, 0, 0), -1)   # 右眼
            cv.circle(frame, (int(face[6]), int(face[7])), 2, (255, 0, 0), -1)   # 左眼
            cv.circle(frame, (int(face[8]), int(face[9])), 2, (255, 0, 0), -1)   # 鼻尖
            cv.circle(frame, (int(face[10]), int(face[11])), 2, (255, 0, 0), -1) # 右嘴角
            cv.circle(frame, (int(face[12]), int(face[13])), 2, (255, 0, 0), -1) # 左嘴角

            # 显示置信度分数
            cv.putText(frame, f"{face[14]:.2f}", (x, y - 10),
                       cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # 7. 显示画面
    cv.imshow("Real-time Face Detection", frame)

    # 8. 按 'q' 键退出循环
    if cv.waitKey(1) & 0xFF == ord('q'):
        break

# 9. 释放资源
cap.release()
cv.destroyAllWindows()














