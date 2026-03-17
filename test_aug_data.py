#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
from pathlib import Path

aug_dir = Path('faces_augmented')
if not aug_dir.exists():
    print("增强数据目录不存在")
else:
    print(f"增强数据目录存在")
    total_files = 0
    for person_dir in aug_dir.iterdir():
        if person_dir.is_dir():
            files = list(person_dir.glob('*.jpg')) + list(person_dir.glob('*.png'))
            print(f"{person_dir.name}: {len(files)} 张图片")
            total_files += len(files)
    print(f"总计: {total_files} 张图片")
    
    # 测试读取第一个图片
    for person_dir in aug_dir.iterdir():
        if person_dir.is_dir():
            imgs = list(person_dir.glob('*.jpg'))[:1]
            if imgs:
                import cv2
                import numpy as np
                img_path = imgs[0]
                print(f"\n测试读取: {img_path}")
                img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    print(f"成功读取，尺寸: {img.shape}")
                else:
                    print("读取失败")
                break
