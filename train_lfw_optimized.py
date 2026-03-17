#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LFW 数据集 + LBPH 模型优化训练脚本
支持大规模数据集训练和超参数寻优
"""

import os
import sys
import cv2
import numpy as np
import pickle
import argparse
import json
from pathlib import Path
from datetime import datetime
from collections import defaultdict


class OptimizedLBPHTrainer:
    """优化的 LBPH 训练器，支持超参数调整"""
    
    def __init__(self, model_name="lbph_optimized", 
                 radius=1, neighbors=8, grid_x=8, grid_y=8,
                 output_dir="trained_model"):
        """
        初始化训练器
        
        LBPH 超参数:
        - radius: 局部二值模式的邻域半径（1-3），越大越平滑
        - neighbors: 邻域像素数（8或24），8更快，24更精细
        - grid_x/grid_y: 直方图网格数（8-16），越大特征越细致
        """
        self.model_name = model_name
        self.radius = radius
        self.neighbors = neighbors
        self.grid_x = grid_x
        self.grid_y = grid_y
        self.output_dir = Path(output_dir)
        
        # 创建输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化模型
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=radius,
            neighbors=neighbors,
            grid_x=grid_x,
            grid_y=grid_y
        )
        
        self.cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        self.label_dict = {}
        self.current_label = 0
        self.statistics = {
            'total_persons': 0,
            'total_images': 0,
            'skipped_images': 0,
            'training_time': 0,
            'parameter_config': {
                'radius': radius,
                'neighbors': neighbors,
                'grid_x': grid_x,
                'grid_y': grid_y
            }
        }
    
    def read_image_safe(self, filepath):
        """安全读取中文路径的图片"""
        try:
            with open(filepath, 'rb') as f:
                img_array = np.frombuffer(f.read(), dtype=np.uint8)
            img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            if img is None:
                return None
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        except Exception:
            return None
    
    def extract_faces(self, gray_img, min_size=30):
        """从图片中提取人脸 ROI"""
        try:
            # 使用多个 scaleFactor 和 minNeighbors 组合以提高检测率
            faces = self.cascade.detectMultiScale(
                gray_img, 
                scaleFactor=1.1, 
                minNeighbors=3,  # 较低以提高检测率
                minSize=(min_size, min_size)
            )
            
            rois = []
            for (x, y, w, h) in faces:
                roi = gray_img[y:y+h, x:x+w]
                # 归一化到 100x100
                roi = cv2.resize(roi, (100, 100))
                rois.append(roi)
            
            return rois if rois else []
        except Exception:
            return []
    
    def process_directory(self, data_dir, min_images_per_person=20, sample_limit=None):
        """
        处理数据目录
        
        返回: (数据列表, 统计信息)
        """
        data = []
        stats = defaultdict(int)
        
        print(f"\n处理数据目录: {data_dir}")
        print("-" * 70)
        
        data_dir = Path(data_dir)
        person_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
        
        print(f"发现 {len(person_dirs)} 个人物\n")
        
        for person_idx, person_dir in enumerate(person_dirs):
            person_name = person_dir.name
            
            # 跳过特殊目录
            if person_name.startswith('.'):
                continue
            
            # 分配标签
            if person_name not in self.label_dict:
                self.label_dict[person_name] = self.current_label
                self.current_label += 1
            
            label = self.label_dict[person_name]
            
            # 收集该人的图片
            image_files = sorted([
                f for f in person_dir.iterdir()
                if f.suffix.lower() in ['.jpg', '.jpeg', '.png']
            ])
            
            # 采样限制
            if sample_limit and len(image_files) > sample_limit:
                np.random.seed(42)  # 保证可重复性
                image_files = list(np.random.choice(image_files, sample_limit, replace=False))
            
            if len(image_files) < min_images_per_person:
                stats['skipped_persons'] += 1
                stats['skipped_images'] += len(image_files)
                continue
            
            # 处理图片
            images_loaded = 0
            for img_file in image_files:
                gray_img = self.read_image_safe(img_file)
                
                if gray_img is None:
                    stats['read_failed'] += 1
                    continue
                
                # 提取人脸
                rois = self.extract_faces(gray_img)
                
                if len(rois) == 0:
                    stats['no_face_detected'] += 1
                    continue
                
                for roi in rois:
                    data.append((label, roi))
                    images_loaded += 1
            
            if images_loaded > 0:
                stats['loaded_persons'] += 1
                stats['loaded_images'] += images_loaded
            
            # 进度输出
            if (person_idx + 1) % max(1, len(person_dirs) // 10) == 0 or person_idx == len(person_dirs) - 1:
                print(f"进度: {person_idx+1}/{len(person_dirs)} | "
                      f"已加载 {stats['loaded_images']} 张 | "
                      f"跳过 {stats['skipped_persons']} 人")
        
        print(f"\n处理完成！")
        print(f"  加载人数: {stats['loaded_persons']}")
        print(f"  加载图片: {stats['loaded_images']}")
        print(f"  跳过人数: {stats['skipped_persons']} (< {min_images_per_person} 张)")
        print(f"  跳过图片: {stats['skipped_images']} (< 最小值或无人脸)")
        print(f"  读取失败: {stats['read_failed']}")
        print(f"  未检测: {stats['no_face_detected']}")
        
        return data, stats
    
    def train(self, data_dir, min_images=20, sample_limit=None):
        """训练 LBPH 模型"""
        print("\n" + "=" * 70)
        print("LBPH 模型训练")
        print("=" * 70)
        print(f"模型名: {self.model_name}")
        print(f"超参数配置:")
        print(f"  - radius: {self.radius}")
        print(f"  - neighbors: {self.neighbors}")
        print(f"  - grid_x: {self.grid_x}, grid_y: {self.grid_y}")
        
        # 步骤 1: 加载数据
        print(f"\n【步骤 1】加载训练数据...")
        all_data, load_stats = self.process_directory(
            data_dir, 
            min_images_per_person=min_images,
            sample_limit=sample_limit
        )
        
        self.statistics['total_persons'] = load_stats['loaded_persons']
        self.statistics['total_images'] = load_stats['loaded_images']
        self.statistics['skipped_images'] = load_stats['skipped_images']
        
        if not all_data:
            print("❌ 没有加载到任何训练数据！")
            return False
        
        # 步骤 2: 训练模型
        print(f"\n【步骤 2】训练 LBPH 模型...")
        print(f"数据统计: {len(all_data)} 张图片, {len(self.label_dict)} 个人物")
        print("(这可能需要几分钟...)\n")
        
        import time
        start_time = time.time()
        
        try:
            # 分离标签和图片
            labels = np.array([label for label, img in all_data])
            images = [img for label, img in all_data]
            
            # 训练
            self.recognizer.train(images, labels)
            
            training_time = time.time() - start_time
            self.statistics['training_time'] = training_time
            
            print(f"✓ 模型训练完成！(耗时 {training_time:.1f} 秒)")
            
        except Exception as e:
            print(f"❌ 训练失败: {e}")
            return False
        
        # 步骤 3: 保存模型
        print(f"\n【步骤 3】保存模型...")
        
        model_path = self.output_dir / f"{self.model_name}.yml"
        labels_path = self.output_dir / f"{self.model_name}_labels.pkl"
        stats_path = self.output_dir / f"{self.model_name}_stats.json"
        
        try:
            self.recognizer.save(str(model_path))
            with open(labels_path, 'wb') as f:
                pickle.dump(self.label_dict, f)
            with open(stats_path, 'w', encoding='utf-8') as f:
                json.dump(self.statistics, f, indent=2, ensure_ascii=False)
            
            print(f"✓ 模型已保存:")
            print(f"  模型: {model_path}")
            print(f"  标签: {labels_path}")
            print(f"  统计: {stats_path}")
            
            return True
            
        except Exception as e:
            print(f"❌ 保存失败: {e}")
            return False
    
    def print_summary(self):
        """打印训练结果摘要"""
        print("\n" + "=" * 70)
        print("训练结果摘要")
        print("=" * 70)
        print(f"模型名: {self.model_name}")
        print(f"人物数: {self.statistics['total_persons']}")
        print(f"图片数: {self.statistics['total_images']}")
        print(f"训练耗时: {self.statistics['training_time']:.1f} 秒")
        print(f"\n超参数配置:")
        for param, value in self.statistics['parameter_config'].items():
            print(f"  {param}: {value}")
        
        print(f"\n模型保存位置: {self.output_dir}/")
        print(f"\n现在可以用以下方法使用这个模型:")
        print(f"  recognizer = cv2.face.LBPHFaceRecognizer_create()")
        print(f"  recognizer.read('{self.model_name}.yml')")
        print("=" * 70)


def main():
    parser = argparse.ArgumentParser(description='优化的 LBPH 大规模训练')
    parser.add_argument('data_dir', help='训练数据目录')
    parser.add_argument('--model-name', default='lbph_optimized',
                       help='模型保存名称 (默认: lbph_optimized)')
    parser.add_argument('--min-images', type=int, default=20,
                       help='每个人最少图片数 (默认: 20)')
    parser.add_argument('--sample', type=int, default=None,
                       help='每个人最多采样图片数 (可选)')
    parser.add_argument('--radius', type=int, default=1,
                       help='LBPH 邻域半径 (默认: 1)')
    parser.add_argument('--neighbors', type=int, default=8,
                       help='LBPH 邻域像素数 (默认: 8)')
    parser.add_argument('--grid-x', type=int, default=8,
                       help='LBPH grid X 数 (默认: 8)')
    parser.add_argument('--grid-y', type=int, default=8,
                       help='LBPH grid Y 数 (默认: 8)')
    parser.add_argument('--output-dir', default='trained_model',
                       help='输出目录 (默认: trained_model)')
    
    args = parser.parse_args()
    
    # 创建训练器
    trainer = OptimizedLBPHTrainer(
        model_name=args.model_name,
        radius=args.radius,
        neighbors=args.neighbors,
        grid_x=args.grid_x,
        grid_y=args.grid_y,
        output_dir=args.output_dir
    )
    
    # 开始训练
    success = trainer.train(
        args.data_dir,
        min_images=args.min_images,
        sample_limit=args.sample
    )
    
    if success:
        trainer.print_summary()
    else:
        print("\n❌ 训练失败")


if __name__ == "__main__":
    main()
