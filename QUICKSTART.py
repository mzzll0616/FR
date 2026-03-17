#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
快速开始 - 改进的LBPH人脸识别系统
"""

import os
import sys

def print_header():
    """打印标题"""
    print("\n")
    print("╔════════════════════════════════════════════════════════════╗")
    print("║                                                            ║")
    print("║          改进的LBPH人脸识别系统 - 快速开始指南            ║")
    print("║                                                            ║")
    print("╚════════════════════════════════════════════════════════════╝")
    print()

def check_requirements():
    """检查依赖"""
    print("📋 检查环境依赖...")
    print("-" * 60)
    
    requirements = {
        'cv2': 'OpenCV',
        'numpy': 'NumPy',
        'PIL': 'Pillow'
    }
    
    missing = []
    for module, name in requirements.items():
        try:
            __import__(module)
            print(f"  ✓ {name:15} 已安装")
        except ImportError:
            print(f"  ✗ {name:15} 未安装")
            missing.append(name)
    
    if missing:
        print("\n⚠️  需要安装缺失的包:")
        print(f"   pip install {' '.join(missing).lower()}")
        return False
    
    print("\n✅ 所有依赖已就绪\n")
    return True

def check_data():
    """检查数据"""
    print("📁 检查数据文件...")
    print("-" * 60)
    
    required_dirs = ['faces', 'trained_model']
    required_files = {
        'trained_model/lbph_model.yml': '训练好的LBPH模型',
        'trained_model/label_dict.pkl': '标签字典'
    }
    
    all_good = True
    
    # 检查目录
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"  ✓ {dir_name:20} 存在")
        else:
            print(f"  ✗ {dir_name:20} 不存在")
            all_good = False
    
    # 检查文件
    print()
    for file_path, description in required_files.items():
        if os.path.exists(file_path):
            size_kb = os.path.getsize(file_path) / 1024
            print(f"  ✓ {description:20} ({size_kb:.1f} KB)")
        else:
            print(f"  ✗ {description:20} 不存在")
            all_good = False
    
    if all_good:
        print("\n✅ 所有数据文件已就绪\n")
    else:
        print("\n⚠️  部分数据文件缺失，需要重新训练模型\n")
    
    return all_good

def show_quick_start():
    """显示快速开始选项"""
    print("=" * 60)
    print("🚀 快速开始")
    print("=" * 60)
    print()
    
    print("选项 1️⃣  - 实时人脸识别（使用摄像头）")
    print("   运行命令：python lbph_system.py")
    print("   说明：实时识别摄像头中的人脸")
    print("   按 'q' 退出")
    print()
    
    print("选项 2️⃣  - 运行演示程序")
    print("   运行命令：python demo_improved_system.py")
    print("   说明：")
    print("     - 展示预处理效果")
    print("     - 评估图像质量")
    print("     - 批量识别图片")
    print("     - 实时识别")
    print()
    
    print("选项 3️⃣  - 识别本地图片")
    print("   运行命令：python lbph_system.py")
    print("   说明：在GUI界面选择「识别图片」")
    print()
    
    print("选项 4️⃣  - 重新训练模型")
    print("   运行代码：")
    print("     from lbph_system import LBPHFaceRecognitionSystem")
    print("     sys = LBPHFaceRecognitionSystem()")
    print("     sys.train_from_directory()")
    print()

def show_improvements():
    """显示改进内容"""
    print("=" * 60)
    print("✨ 系统改进")
    print("=" * 60)
    print()
    
    print("新增功能：")
    print("  1. 图像预处理管道")
    print("     - 直方图均衡化")
    print("     - 对比度分布均匀化（CLAHE）")
    print("     - 高斯模糊降噪")
    print()
    
    print("  2. 图像质量评估")
    print("     - Laplacian方差衡量清晰度")
    print("     - 0-100%质量评分")
    print("     - 实时显示图像质量")
    print()
    
    print("  3. 统一识别方法")
    print("     - recognize_from_roi() 方法")
    print("     - 自动应用预处理和质量评估")
    print("     - 返回：(标签，置信度，质量分数)")
    print()
    
    print("优化结果：")
    print("  ✓ 识别准确率显著提高")
    print("  ✓ 置信度更稳定")
    print("  ✓ 可视化改进（显示质量评分）")
    print()

def show_troubleshooting():
    """显示故障排除"""
    print("=" * 60)
    print("🔧 故障排除")
    print("=" * 60)
    print()
    
    print("问题 1: 运行时出现 ModuleNotFoundError")
    print("  解决：pip install opencv-contrib-python numpy pillow")
    print()
    
    print("问题 2: 模型文件不存在")
    print("  解决：")
    print("    from lbph_system import LBPHFaceRecognitionSystem")
    print("    sys = LBPHFaceRecognitionSystem()")
    print("    sys.train_from_directory()")
    print()
    
    print("问题 3: 实时识别质量分数过低 (<20%)")
    print("  解决：")
    print("    - 确保光线充足")
    print("    - 与摄像头保持20-60厘米距离")
    print("    - 避免快速移动")
    print()
    
    print("问题 4: 置信度依然很高 (>100)")
    print("  解决：")
    print("    - 检查摄像头质量")
    print("    - 重新收集训练数据")
    print("    - 根据实际情况调整置信度阈值（见 lbph_system.py 第26行）")
    print()

def show_file_structure():
    """显示文件结构"""
    print("=" * 60)
    print("📂 项目文件结构")
    print("=" * 60)
    print()
    
    print("Face_Recognition_System/")
    print("├── lbph_system.py              (主系统，已改进)")
    print("├── demo_improved_system.py     (演示程序，新建)")
    print("├── IMPROVEMENTS.md             (改进说明，新建)")
    print("├── QUICKSTART.py               (本文件)")
    print("│")
    print("├── faces/                      (原始训练照片)")
    print("│   ├── 李小璐/                (5张)")
    print("│   ├── 穆泽麟/                (3张，已清理)")
    print("│   └── 范冰冰/                (3张，已清理)")
    print("│")
    print("├── faces_augmented/            (增强后的训练样本)")
    print("│   ├── 李小璐/                (84张)")
    print("│   ├── 穆泽麟/                (83张)")
    print("│   └── 范冰冰/                (81张)")
    print("│")
    print("├── trained_model/              (训练好的模型)")
    print("│   ├── lbph_model.yml          (模型文件)")
    print("│   └── label_dict.pkl          (标签映射)")
    print("│")
    print("└── test_photos/                (测试图片)")
    print()

def main():
    """主程序"""
    print_header()
    
    # 检查环境
    if not check_requirements():
        print("\n⚠️  请安装缺失的依赖后重新运行")
        return
    
    # 检查数据
    if not check_data():
        print("💡 提示：可以运行 demo_improved_system.py 中的选项 5")
        print("   它会测试预处理和质量评估功能")
    
    # 显示信息
    show_file_structure()
    show_quick_start()
    show_improvements()
    show_troubleshooting()
    
    print("=" * 60)
    print("📖 详细文档")
    print("=" * 60)
    print("查看 IMPROVEMENTS.md 了解完整的改进内容")
    print()
    
    print("=" * 60)
    print("🎯 推荐操作步骤")
    print("=" * 60)
    print()
    print("步骤 1: 运行演示程序")
    print("   $ python demo_improved_system.py")
    print("   选择 2（质量评估）查看训练数据质量")
    print()
    print("步骤 2: 运行实时识别")
    print("   $ python lbph_system.py")
    print("   观察穆泽麟的识别结果是否稳定接近 0")
    print()
    print("步骤 3: 调整配置（如需要）")
    print("   编辑 lbph_system.py 第 26 行调整置信度阈值")
    print()
    
    print("✅ 一切就绪！现在可以开始使用了。")
    print()

if __name__ == "__main__":
    main()
