#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LFW 数据集下载和适配工具
用于下载 Labeled Faces in the Wild 数据集，并转换为可用于 LBPH 训练的格式
"""

import os
import tarfile
import urllib.request
import shutil
from pathlib import Path
import cv2
import numpy as np


class LFWDatasetManager:
    """LFW 数据集管理器"""
    
    def __init__(self, dataset_root="datasets"):
        self.dataset_root = Path(dataset_root)
        self.lfw_root = self.dataset_root / "lfw"
        self.lfw_organized = self.dataset_root / "lfw_organized"
        
        self.dataset_root.mkdir(parents=True, exist_ok=True)
        self.lfw_root.mkdir(parents=True, exist_ok=True)
        self.lfw_organized.mkdir(parents=True, exist_ok=True)
    
    def download_lfw_dataset(self, format="deepfunneled", max_size_mb=2000):
        """
        下载 LFW 数据集
        
        format 可选: 'original', 'funneled', 'deepfunneled' (推荐)
        max_size_mb: 最大下载大小限制（MB）
        """
        print(f"\n下载 LFW 数据集 ({format} 格式)...")
        print("=" * 70)
        
        # 根据格式选择对应的文件
        filenames = {
            'original': 'lfw.tgz',
            'funneled': 'lfw-funneled.tgz',
            'deepfunneled': 'lfw-deepfunneled.tgz'
        }
        
        if format not in filenames:
            print(f"❌ 不支持的格式: {format}")
            return False
        
        filename = filenames[format]
        url = f"http://vis-www.cs.umass.edu/lfw/{filename}"
        filepath = self.lfw_root / filename
        
        # 如果已存在，跳过下载
        if filepath.exists():
            print(f"✓ 数据集文件已存在: {filepath}")
            file_size_mb = filepath.stat().st_size / (1024*1024)
            print(f"  文件大小: {file_size_mb:.1f} MB")
        else:
            print(f"📥 开始下载: {url}")
            print(f"   (这可能需要几分钟，取决于网络速度...)")
            
            try:
                def progress_hook(block_num, block_size, total_size):
                    downloaded_mb = (block_num * block_size) / (1024*1024)
                    total_mb = total_size / (1024*1024)
                    percent = min(100, (block_num * block_size) / total_size * 100)
                    print(f"\r  进度: {downloaded_mb:.1f}MB / {total_mb:.1f}MB ({percent:.1f}%)", end='')
                
                urllib.request.urlretrieve(url, filepath, reporthook=progress_hook)
                print("\n✓ 下载完成！")
                
            except Exception as e:
                print(f"\n❌ 下载失败: {e}")
                return False
        
        # 下载辅助文件（pairs 和 names）
        print(f"\n📥 下载辅助文件...")
        auxiliary_files = ['lfw-names.txt', 'pairsDevTest.txt', 'pairsDevTrain.txt']
        
        for aux_file in auxiliary_files:
            aux_url = f"http://vis-www.cs.umass.edu/lfw/{aux_file}"
            aux_filepath = self.lfw_root / aux_file
            
            if not aux_filepath.exists():
                try:
                    urllib.request.urlretrieve(aux_url, aux_filepath)
                    print(f"  ✓ {aux_file}")
                except Exception as e:
                    print(f"  ⚠️  {aux_file}: {e}")
            else:
                print(f"  ✓ {aux_file} (已存在)")
        
        return True
    
    def extract_dataset(self, format="deepfunneled"):
        """解压 LFW 数据集"""
        print(f"\n解压数据集...")
        print("=" * 70)
        
        filename = {
            'original': 'lfw.tgz',
            'funneled': 'lfw-funneled.tgz',
            'deepfunneled': 'lfw-deepfunneled.tgz'
        }[format]
        
        filepath = self.lfw_root / filename
        
        if not filepath.exists():
            print(f"❌ 文件不存在: {filepath}")
            return False
        
        # 解压到临时位置
        extract_dir = self.lfw_root / "extracted"
        extract_dir.mkdir(exist_ok=True)
        
        try:
            print(f"📦 解压中... (这可能需要几分钟)")
            with tarfile.open(filepath, 'r:gz') as tar:
                tar.extractall(extract_dir)
            
            print("✓ 解压完成！")
            
            # 找到实际的数据目录
            for item in extract_dir.iterdir():
                if item.is_dir() and item.name.startswith('lfw'):
                    print(f"✓ 找到数据目录: {item.name}")
                    return item
            
            return extract_dir
            
        except Exception as e:
            print(f"❌ 解压失败: {e}")
            return False
    
    def organize_dataset_for_lbph(self, source_dir, output_dir=None, min_images_per_person=10):
        """
        组织数据集为 LBPH 训练格式
        结构: output_dir/person_name/image_1.jpg, image_2.jpg, ...
        
        只包含至少有 min_images_per_person 张图片的人物
        """
        if output_dir is None:
            output_dir = self.lfw_organized
        
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"\n组织数据集为 LBPH 格式...")
        print("=" * 70)
        print(f"源目录: {source_dir}")
        print(f"输出目录: {output_dir}")
        print(f"最小每人图片数: {min_images_per_person}")
        
        person_count = 0
        total_images = 0
        skipped_persons = 0
        skipped_images = 0
        
        # 遍历源目录中的人物目录
        source_dir = Path(source_dir)
        person_dirs = sorted([d for d in source_dir.iterdir() if d.is_dir()])
        
        print(f"\n发现 {len(person_dirs)} 个人物目录")
        print("处理中...")
        
        for person_dir in person_dirs:
            person_name = person_dir.name
            
            # 获取该人的所有图片
            image_files = sorted([
                f for f in person_dir.iterdir() 
                if f.suffix.lower() in ['.jpg', '.jpeg', '.png']
            ])
            
            # 如果图片数少于最小值，跳过
            if len(image_files) < min_images_per_person:
                skipped_persons += 1
                skipped_images += len(image_files)
                continue
            
            # 创建输出目录
            output_person_dir = output_dir / person_name
            output_person_dir.mkdir(parents=True, exist_ok=True)
            
            # 复制图片
            copied_count = 0
            for image_file in image_files:
                try:
                    output_image_path = output_person_dir / image_file.name
                    if not output_image_path.exists():
                        shutil.copy2(image_file, output_image_path)
                        copied_count += 1
                except Exception as e:
                    print(f"  ⚠️  复制失败 {image_file}: {e}")
            
            if copied_count > 0:
                person_count += 1
                total_images += copied_count
                print(f"  ✓ {person_name}: {copied_count} 张图片")
        
        print("\n" + "=" * 70)
        print(f"组织完成！")
        print(f"  人物数: {person_count}")
        print(f"  总图片数: {total_images}")
        print(f"  跳过人物: {skipped_persons} (每人 < {min_images_per_person} 张)")
        print(f"  跳过图片: {skipped_images}")
        print(f"  输出路径: {output_dir}")
        
        return output_dir, person_count, total_images
    
    def validate_images(self, data_dir, fix_corrupted=False):
        """
        验证数据集中的图片完整性
        
        fix_corrupted: 是否自动删除损坏的图片
        """
        print(f"\n验证图片完整性...")
        print("=" * 70)
        
        data_dir = Path(data_dir)
        corrupted_images = []
        total_images = 0
        
        person_dirs = sorted([d for d in data_dir.iterdir() if d.is_dir()])
        
        for person_dir in person_dirs:
            image_files = sorted([
                f for f in person_dir.iterdir() 
                if f.suffix.lower() in ['.jpg', '.jpeg', '.png']
            ])
            
            for image_file in image_files:
                total_images += 1
                
                try:
                    # 尝试读取图片
                    img = cv2.imread(str(image_file))
                    if img is None:
                        raise ValueError("无法读取图片")
                    
                    if img.size == 0:
                        raise ValueError("图片为空")
                    
                except Exception as e:
                    corrupted_images.append((image_file, str(e)))
                    
                    if fix_corrupted:
                        try:
                            image_file.unlink()
                            print(f"  ✗ 删除损坏: {image_file.relative_to(data_dir)}")
                        except Exception as del_e:
                            print(f"  ❌ 删除失败: {image_file.relative_to(data_dir)}: {del_e}")
        
        print(f"\n验证结果:")
        print(f"  总图片数: {total_images}")
        print(f"  损坏图片: {len(corrupted_images)}")
        
        if corrupted_images and not fix_corrupted:
            print(f"\n  前 5 个损坏图片:")
            for img_path, error in corrupted_images[:5]:
                print(f"    - {img_path.name}: {error}")
            print(f"\n  提示: 运行 validate_images(..., fix_corrupted=True) 来自动删除")
        
        return len(corrupted_images) == 0


def main():
    """主程序：完整的 LFW 数据集获取流程"""
    
    print("\n" + "=" * 70)
    print("LFW 数据集完整下载和适配工具")
    print("=" * 70)
    
    # 创建管理器
    manager = LFWDatasetManager(dataset_root="datasets")
    
    # 步骤 1: 下载数据集
    print("\n【步骤 1】下载 LFW 数据集")
    success = manager.download_lfw_dataset(format="deepfunneled")
    if not success:
        print("❌ 下载失败，退出")
        return
    
    # 步骤 2: 解压数据集
    print("\n【步骤 2】解压数据集")
    extracted_dir = manager.extract_dataset(format="deepfunneled")
    if not extracted_dir:
        print("❌ 解压失败，退出")
        return
    
    # 步骤 3: 组织为 LBPH 格式
    print("\n【步骤 3】组织为 LBPH 训练格式")
    output_dir, person_count, total_images = manager.organize_dataset_for_lbph(
        source_dir=extracted_dir,
        output_dir=manager.lfw_organized,
        min_images_per_person=20  # 只保留每人 20+ 张图片的人物
    )
    
    # 步骤 4: 验证数据质量
    print("\n【步骤 4】验证数据完整性")
    is_valid = manager.validate_images(output_dir)
    
    if is_valid:
        print("\n✅ 数据集已准备好，可用于 LBPH 训练！")
    else:
        print("\n⚠️  发现损坏图片，建议清理后再训练")
    
    # 输出使用说明
    print("\n" + "=" * 70)
    print("下一步：使用数据集训练 LBPH 模型")
    print("=" * 70)
    print(f"""
可用的数据集目录：
  - {manager.lfw_organized}
  
包含 {person_count} 个人物，共 {total_images} 张图片

使用 train_large_scale.py 进行训练：
  python train_large_scale.py --sources lfw_organized

或自定义训练脚本：
  from train_large_scale import LargeScaleLBPHTrainer
  trainer = LargeScaleLBPHTrainer(model_name="lbph_lfw")
  trainer.process_directory("{manager.lfw_organized}")
  trainer.train()
""")


if __name__ == "__main__":
    main()
