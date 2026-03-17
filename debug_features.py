#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""调试脚本：检查特征和距离计算"""

import cv2
import os
import numpy as np
from optimized_recognition_system import OptimizedFaceRecognitionSystem

system = OptimizedFaceRecognitionSystem()

# 测试一个图片
print("[测试李小璐/1.jpg]")
img_path = r"faces\李小璐\1.jpg"
img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)

if img is not None:
    # 检测人脸
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    faces = cascade.detectMultiScale(gray, 1.1, 3, minSize=(30, 30))
    
    if len(faces) > 0:
        x, y, w, h = faces[0]
        face_roi = img[y:y+h, x:x+w]
        face_roi = cv2.resize(face_roi, (100, 100))
        
        # 逐个提取特征
        geom = system.feature_extractor.extract_geometric_features(face_roi)
        skin = system.feature_extractor.extract_skin_color_features(face_roi)
        texture = system.feature_extractor.extract_texture_features(face_roi)
        illum = system.feature_extractor.extract_illumination_robust_features(face_roi)
        
        print(f"几何特征维度: {geom.shape} (值: {geom})")
        print(f"肤色特征维度: {skin.shape} (值: {skin})")
        print(f"纹理特征维度: {texture.shape} (值: {texture})")
        print(f"光照特征维度: {illum.shape} (值: {illum})")
        
        total = len(geom) + len(skin) + len(texture) + len(illum)
        print(f"\n总维度: {total} (应该是 16+6+3+8=33)")
        
        # 现在提取全部特征
        features = system.feature_extractor.extract_all_features(face_roi)
        print(f"\n完整特征向量维度: {features.shape}")
