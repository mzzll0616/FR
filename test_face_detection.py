#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import os
from pathlib import Path
import numpy as np

def imread_chinese(img_path):
    """使用imdecode处理中文路径"""
    img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    return img

cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
)

face_dir = Path('faces')

for person_path in sorted(face_dir.iterdir()):
    if person_path.is_dir():
        print(f"\n{person_path.name}:")
        for img_path in sorted(person_path.iterdir())[:2]:
            if img_path.suffix.lower() in ['.jpg', '.png']:
                try:
                    img = imread_chinese(str(img_path))
                    if img is None:
                        print(f"  {img_path.name}: 无法读取")
                        continue
                    
                    h, w, c = img.shape
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    faces = cascade.detectMultiScale(gray, 1.1, 3, minSize=(30, 30))
                    print(f"  {img_path.name}: {w}x{h}, 检测到{len(faces)}张脸")
                except Exception as e:
                    print(f"  {img_path.name}: 错误 - {e}")
