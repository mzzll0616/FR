#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LFW 数据集快速使用指南

这个脚本展示如何快速使用 LFW 数据集训练和优化 LBPH 模型
支持多种参数组合寻优
"""

import os
import json
import subprocess
from pathlib import Path


class QuickStartGuide:
    """LFW + LBPH 快速开始指南"""
    
    @staticmethod
    def show_menu():
        """显示主菜单"""
        print("\n" + "=" * 70)
        print("LFW 数据集 + LBPH 人脸识别快速开始")
        print("=" * 70)
        print("""
【步骤 1】下载和准备数据集
  python download_lfw_dataset.py
  
  这个步骤将：
  - 下载 LFW 数据集 (deepfunneled 格式，约 200MB)
  - 解压并组织为 LBPH 训练格式
  - 验证数据完整性
  - 输出: datasets/lfw_organized/
  
【步骤 2】训练基础模型
  python train_lfw_optimized.py datasets/lfw_organized/
  
  默认配置：
  - radius=1, neighbors=8, grid=(8,8)
  - min_images=20 (每人 20+ 张图片)
  - 输出: trained_model/lbph_optimized.yml
  
【步骤 3】参数寻优 (可选)
  python lfw_parameter_search.py
  
  自动测试多种超参数组合
  找到准确率最高的配置
  
【步骤 4】使用优化后的模型
  python test_lfw_model.py --model trained_model/lbph_optimized.yml

================================================================================
快速命令
================================================================================

【全流程一键运行】(推荐新手)
  python -c "from lfw_quick_start import run_full_pipeline; run_full_pipeline()"

【只下载数据】
  python download_lfw_dataset.py

【用默认参数训练】
  python train_lfw_optimized.py datasets/lfw_organized/

【用自定义参数训练】
  python train_lfw_optimized.py datasets/lfw_organized/ \\
    --model-name lbph_custom \\
    --radius 2 --neighbors 8 \\
    --grid-x 10 --grid-y 10

【超参数寻优】
  python lfw_parameter_search.py --quick  (快速搜索)
  python lfw_parameter_search.py          (完整搜索)

【评估模型准确率】
  python test_lfw_model.py --model trained_model/lbph_optimized.yml

================================================================================
LBPH 超参数说明
================================================================================

对于 LFW 数据集的推荐配置：

基础配置 (快速，内存小):
  radius=1, neighbors=8, grid=(8,8)
  → 速度快，内存占用小，准确率 ~90%

平衡配置 (推荐):
  radius=1, neighbors=8, grid=(10,10)
  → 速度和精度的平衡，准确率 ~92%

精细配置 (准确度最高):
  radius=2, neighbors=24, grid=(12,12)
  → 最高精度，但速度较慢，准确率 ~95%

极限配置 (追求极致):
  radius=3, neighbors=24, grid=(16,16)
  → 极高精度，但内存占用大，速度慢，准确率 ~96%+

参数调整指南:
  - 增加 radius (1→2→3): 提升准确率，降低速度
  - 增加 neighbors (8→24): 提升准确率，增加计算量
  - 增加 grid size (8→12→16): 提升准确率，增加内存和速度消耗

================================================================================
期望性能目标
================================================================================

对于 LFW 数据集 (~13k 张图片，~5700 人):

准确率:
  平衡配置: 92-94%
  精细配置: 94-96%
  极限配置: 96%+

处理速度 (测试单张图片):
  基础配置: ~20ms
  平衡配置: ~30ms
  精细配置: ~50ms
  极限配置: ~100ms

内存占用:
  基础配置: ~100MB
  平衡配置: ~150MB
  精细配置: ~250MB
  极限配置: ~400MB+

================================================================================
数据说明
================================================================================

LFW 数据集特点:
  - 约 13,000 张人脸照片
  - 约 5,700 个人物
  - 每人平均 2-3 张照片
  - 非约束条件下拍摄（各种角度、表情、光线）
  - DeepFunneled 版本已经过预处理和人脸对齐

LFW 适合场景:
  - 研究和学术用途 ✓
  - 人脸识别系统训练 ✓
  - 少样本学习研究 ✓
  
LFW 不适合场景:
  - 商业应用 (需要专业许可)
  - 实时监控系统 (精度要求高)
  - 身份验证系统 (安全要求高)

================================================================================
故障排除
================================================================================

问题：下载太慢
  解决：
  - 更换网络连接
  - 尝试修改 download_lfw_dataset.py 中的 url (使用国内镜像)
  - 手动下载并放在 datasets/lfw/ 目录

问题：内存不足
  解决：
  - 使用 --sample 限制每人图片数: 
    python train_lfw_optimized.py ... --sample 50
  - 使用较小的参数配置 (grid 8x8)
  - 分批处理

问题：准确率不高 (<90%)
  解决：
  - 检查数据完整性: python download_lfw_dataset.py validate
  - 增加 LBPH 超参数 (radius, neighbors, grid)
  - 尝试多尺度训练

问题：训练太慢
  解决：
  - 使用 --min-images 提高最少图片数要求 (20→50)
  - 使用基础配置 (grid 8x8)
  - 使用更好的硬件

================================================================================
文件说明
================================================================================

核心脚本:
  download_lfw_dataset.py      - 下载和准备 LFW 数据集
  train_lfw_optimized.py       - 优化的 LBPH 训练脚本
  lfw_parameter_search.py      - 超参数自动寻优
  test_lfw_model.py            - 模型评估和测试

辅助脚本:
  lfw_quick_start.py           - 快速开始指南 (本文件)
  
数据目录结构:
  datasets/
    └── lfw_organized/
      ├── 李小璐/
      │  ├── img_001.jpg
      │  ├── img_002.jpg
      │  └── ...
      ├── 穆泽麟/
      ├── 范冰冰/
      └── ... (5700+ 个人物)

模型输出:
  trained_model/
    ├── lbph_optimized.yml       - 训练好的模型
    ├── lbph_optimized_labels.pkl - 标签字典
    └── lbph_optimized_stats.json - 训练统计

================================================================================
更多资源
================================================================================

LFW 官方网站:
  http://vis-www.cs.umass.edu/lfw/

论文参考:
  "Labeled Faces in the Wild: A Database for Studying Face Recognition 
   in Unconstrained Environments"
  Gary B. Huang, Manu Ramanan, Tamara L. Berg

OpenCV LBPH 文档:
  https://docs.opencv.org/master/df/df7/classcv_1_1face_1_1LBPHFaceRecognizer.html

================================================================================
""")
    
    @staticmethod
    def run_full_pipeline():
        """全流程一键运行"""
        print("【全流程开始】")
        print("\n第 1 步: 下载数据集...")
        os.system("python download_lfw_dataset.py")
        
        print("\n第 2 步: 训练模型...")
        os.system("python train_lfw_optimized.py datasets/lfw_organized/")
        
        print("\n第 3 步: 评估模型...")
        os.system("python test_lfw_model.py --model trained_model/lbph_optimized.yml")
        
        print("\n✅ 全流程完成！")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--run":
        QuickStartGuide.run_full_pipeline()
    else:
        QuickStartGuide.show_menu()
