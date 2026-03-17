#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
人脸识别系统 - LBPH识别测试脚本
用于测试LBPH算法的识别功能
"""

import cv2
import os
import numpy as np
import pickle

def test_lbph_recognition(image_path):
    """测试LBPH识别功能"""
    model_path = "trained_model/lbph_model.yml"
    label_path = "trained_model/lbph_labels.pkl"

    if not os.path.exists(model_path) or not os.path.exists(label_path):
        print("LBPH模型文件不存在，请先运行训练脚本")
        return

    # 加载模型
    lbph_recognizer = cv2.face.LBPHFaceRecognizer_create()
    lbph_recognizer.read(model_path)
    with open(label_path, 'rb') as f:
        label_dict = pickle.load(f)

    # 加载图片并转换为灰度
    image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        print(f"无法读取图片: {image_path}")
        return

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 检测人脸
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces_rect = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    print(f"在图片中检测到 {len(faces_rect)} 张人脸")

    for (x, y, w, h) in faces_rect:
        face_roi = gray[y:y+h, x:x+w]
        face_roi = cv2.resize(face_roi, (100, 100))

        # 预测
        label, confidence = lbph_recognizer.predict(face_roi)

        if confidence < 100:  # 置信度阈值
            name = label_dict.get(label, "Unknown")
        else:
            name = "Unknown"

        print(f"识别结果: {name} (置信度: {confidence:.2f})")

        # 绘制人脸框和标签
        cv2.rectangle(image, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.rectangle(image, (x, y+h-35), (x+w, y+h), (0, 255, 0), cv2.FILLED)
        cv2.putText(image, name, (x+6, y+h-6), cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 1)

    # 显示结果
    cv2.imshow('LBPH Recognition Result', image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # 测试识别功能（使用test_photos中的图片）
    test_dir = "test_photos"
    if os.path.exists(test_dir):
        for image_file in os.listdir(test_dir):
            if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                image_path = os.path.join(test_dir, image_file)
                print(f"\n测试图片: {image_file}")
                test_lbph_recognition(image_path)
    else:
        print("test_photos文件夹不存在，请添加测试图片")