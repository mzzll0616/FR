"""
数据增强脚本 - 扩展现有训练数据
从3个人的5张照片 → 每人50-100张高质量照片

使用方法:
    python data_augmentation.py
"""

import cv2
import os
import numpy as np
from pathlib import Path

class DataAugmenter:
    def __init__(self, input_dir="faces", output_dir="faces_augmented"):
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        os.makedirs(output_dir, exist_ok=True)
    
    def read_image_safe(self, filepath):
        """安全读取中文路径的图片"""
        try:
            with open(filepath, 'rb') as f:
                img_array = np.frombuffer(f.read(), dtype=np.uint8)
            return cv2.imdecode(img_array, cv2.IMREAD_COLOR)
        except Exception as e:
            print(f"  错误: 无法读取 {filepath}")
            return None
    
    def save_image_safe(self, filepath, img):
        """安全保存中文路径的图片"""
        try:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            success, buffer = cv2.imencode('.jpg', img)
            if success:
                with open(filepath, 'wb') as f:
                    f.write(buffer)
                return True
        except Exception as e:
            print(f"  错误: 无法保存 {filepath}")
        return False
    
    def has_face(self, img):
        """检查图片中是否有人脸"""
        try:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            faces = self.cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30)
            )
            return len(faces) > 0
        except:
            return False
    
    def augment_image(self, img, augmentation_type):
        """对图片进行增强"""
        h, w = img.shape[:2]
        
        if augmentation_type == 1:
            # 旋转
            angle = np.random.randint(-15, 16)
            center = (w // 2, h // 2)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            return cv2.warpAffine(img, matrix, (w, h))
        
        elif augmentation_type == 2:
            # 亮度调整
            alpha = np.random.uniform(0.7, 1.3)
            adjusted = cv2.convertScaleAbs(img, alpha=alpha, beta=0)
            return adjusted
        
        elif augmentation_type == 3:
            # 对比度调整
            lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            enhanced = cv2.merge((l, a, b))
            return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        elif augmentation_type == 4:
            # 模糊（模拟动作模糊）
            kernel_size = np.random.choice([3, 5])
            return cv2.blur(img, (kernel_size, kernel_size))
        
        elif augmentation_type == 5:
            # 水平翻转
            return cv2.flip(img, 1)
        
        elif augmentation_type == 6:
            # 放大/缩小 (Zoom)
            zoom = np.random.uniform(0.9, 1.1)
            new_h, new_w = int(h * zoom), int(w * zoom)
            resized = cv2.resize(img, (new_w, new_h))
            
            if zoom > 1:  # 裁剪中央
                y_start = (new_h - h) // 2
                x_start = (new_w - w) // 2
                return resized[y_start:y_start+h, x_start:x_start+w]
            else:  # 填充
                canvas = np.ones_like(img) * 128
                y_start = (h - new_h) // 2
                x_start = (w - new_w) // 2
                canvas[y_start:y_start+new_h, x_start:x_start+new_w] = resized
                return canvas
        
        elif augmentation_type == 7:
            # 高斯噪音
            noise = np.random.normal(0, 0.05, img.shape)
            noisy = np.clip(img.astype(float) + noise * 255, 0, 255).astype(np.uint8)
            return noisy
        
        return img
    
    def process_person(self, person_name, target_count=80):
        """处理一个人的所有照片，生成增强数据"""
        person_input_dir = os.path.join(self.input_dir, person_name)
        person_output_dir = os.path.join(self.output_dir, person_name)
        
        if not os.path.isdir(person_input_dir):
            print(f"跳过: {person_name} (文件夹不存在)")
            return
        
        print(f"\n处理: {person_name}")
        print("-" * 60)
        
        # 读取原始图片
        original_images = []
        for filename in sorted(os.listdir(person_input_dir)):
            if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                filepath = os.path.join(person_input_dir, filename)
                img = self.read_image_safe(filepath)
                if img is not None and self.has_face(img):
                    original_images.append((filename, img))
                    print(f"  加载: {filename}")
        
        if not original_images:
            print(f"  警告: 没有有效的人脸图片")
            return
        
        print(f"  找到 {len(original_images)} 张有效图片")
        print(f"  开始生成增强数据..." )
        
        # 创建输出目录
        os.makedirs(person_output_dir, exist_ok=True)
        
        # 保存原始图片
        saved_count = 0
        for filename, img in original_images:
            output_path = os.path.join(person_output_dir, f"original_{filename}")
            if self.save_image_safe(output_path, img):
                saved_count += 1
        
        print(f"  已保存 {saved_count} 张原始图片")
        
        # 生成增强图片
        augmented_count = 0
        for i in range(target_count):
            # 随机选择原始图片
            _, base_img = original_images[np.random.randint(0, len(original_images))]
            
            # 应用1-3种增强
            augmented_img = base_img.copy()
            num_augments = np.random.randint(1, 4)
            for _ in range(num_augments):
                augment_type = np.random.randint(1, 8)
                augmented_img = self.augment_image(augmented_img, augment_type)
            
            # 验证增强后的图片仍有人脸
            if self.has_face(augmented_img):
                output_path = os.path.join(
                    person_output_dir, 
                    f"augmented_{i:03d}.jpg"
                )
                if self.save_image_safe(output_path, augmented_img):
                    augmented_count += 1
        
        total_saved = saved_count + augmented_count
        print(f"  生成 {augmented_count} 张增强图片")
        print(f"  总计: {total_saved} 张图片")
    
    def run(self):
        """处理所有人的数据"""
        print("="*60)
        print("数据增强开始")
        print("="*60)
        
        people = []
        for name in os.listdir(self.input_dir):
            if os.path.isdir(os.path.join(self.input_dir, name)):
                people.append(name)
        
        if not people:
            print("错误: 在 'faces' 目录中找不到任何人物")
            return
        
        for person in sorted(people):
            self.process_person(person, target_count=80)
        
        print("\n" + "="*60)
        print("数据增强完成!")
        print(f"增强数据保存在: {self.output_dir}")
        print("="*60)


if __name__ == "__main__":
    augmenter = DataAugmenter()
    augmenter.run()
