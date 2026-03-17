"""
CASIA-WebFace 数据集下载和处理脚本
官方数据集: 10575 个人，494414 张图片，~500MB

下载源: https://github.com/caoyuting96/CASIA-WebFace

使用方法:
    python download_casia.py
"""

import os
import urllib.request
import urllib.error
import zipfile
import shutil
from pathlib import Path
import cv2
import numpy as np

class CASIADownloader:
    def __init__(self, output_dir="datasets/CASIA-WebFace"):
        self.output_dir = output_dir
        self.download_url = "https://github.com/caoyuting96/CASIA-WebFace/raw/master/CASIA-WebFace.zip"
        # 实际推荐的国内源
        self.mirror_urls = [
            "https://github.com/caoyuting96/CASIA-WebFace/releases/download/v1.0/CASIA-WebFace.zip",
        ]
        os.makedirs(output_dir, exist_ok=True)
    
    def download_casia(self):
        """从GitHub下载CASIA数据集"""
        zip_path = os.path.join(self.output_dir, "CASIA-WebFace.zip")
        
        if os.path.exists(zip_path):
            print(f"✓ CASIA 数据集已存在: {zip_path}")
            return zip_path
        
        print("="*60)
        print("下载 CASIA-WebFace 数据集 (500MB)")
        print("="*60)
        print("说明: 这是一个大文件，可能需要10-30分钟")
        print("如果下载失败，可以手动从以下地址下载:")
        print("  https://github.com/caoyuting96/CASIA-WebFace/releases")
        print()
        
        try:
            print(f"下载中: {self.download_url}")
            urllib.request.urlretrieve(self.download_url, zip_path, reporthook=self.download_progress)
            print(f"\n✓ 下载完成: {zip_path}")
            return zip_path
        except urllib.error.URLError as e:
            print(f"\n✗ 下载失败: {e}")
            print("\n替代方案: 你可以:")
            print("1. 手动从GitHub下载: https://github.com/caoyuting96/CASIA-WebFace")
            print("2. 放入: " + self.output_dir)
            print("3. 然后运行 python download_casia.py --extract-only")
            return None
    
    def download_progress(self, block_num, block_size, total_size):
        """显示下载进度"""
        downloaded = block_num * block_size
        percentage = min(100, int(100 * downloaded / total_size))
        bar_length = 40
        filled = int(bar_length * percentage / 100)
        bar = '█' * filled + '░' * (bar_length - filled)
        print(f'\r[{bar}] {percentage}% ({downloaded//1024//1024}MB/{total_size//1024//1024}MB)', end='')
    
    def extract_casia(self, zip_path):
        """解压数据集"""
        extract_dir = os.path.join(self.output_dir, "extracted")
        
        if os.path.exists(extract_dir):
            print(f"\n✓ CASIA 数据集已解压: {extract_dir}")
            return extract_dir
        
        print(f"\n解压中: {zip_path}")
        os.makedirs(extract_dir, exist_ok=True)
        
        try:
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                total_files = len(zip_ref.namelist())
                for idx, file in enumerate(zip_ref.namelist()):
                    if idx % 5000 == 0:
                        print(f"  进度: {idx}/{total_files}")
                    zip_ref.extract(file, extract_dir)
            
            print(f"✓ 解压完成")
            return extract_dir
        except Exception as e:
            print(f"✗ 解压失败: {e}")
            return None
    
    def organize_for_training(self, extract_dir):
        """整理数据集为训练格式"""
        organized_dir = os.path.join(self.output_dir, "organized")
        
        if os.path.exists(organized_dir) and len(os.listdir(organized_dir)) > 100:
            print(f"\n✓ 已整理: {organized_dir}")
            return organized_dir
        
        print(f"\n整理数据集...")
        os.makedirs(organized_dir, exist_ok=True)
        
        casia_dir = os.path.join(extract_dir, "CASIA-WebFace")
        if not os.path.exists(casia_dir):
            # 可能的其他结构
            for root, dirs, files in os.walk(extract_dir):
                if "0000001" in dirs or "0000002" in dirs:
                    casia_dir = root
                    break
        
        if not os.path.exists(casia_dir):
            print("✗ 找不到 CASIA 数据目录")
            return None
        
        print(f"CASIA 源目录: {casia_dir}")
        
        person_count = 0
        for person_id in sorted(os.listdir(casia_dir))[:1000]:  # 限制前1000个人
            person_src = os.path.join(casia_dir, person_id)
            if not os.path.isdir(person_src):
                continue
            
            # 计数
            person_count += 1
            if person_count % 100 == 0:
                print(f"  已处理 {person_count} 个人...")
            
            # 创建目标目录
            person_dst = os.path.join(organized_dir, f"person_{person_id}")
            os.makedirs(person_dst, exist_ok=True)
            
            # 复制图片
            for filename in os.listdir(person_src):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    src_file = os.path.join(person_src, filename)
                    dst_file = os.path.join(person_dst, filename)
                    try:
                        shutil.copy2(src_file, dst_file)
                    except:
                        pass
        
        print(f"✓ 整理完成: {person_count} 个人, {organized_dir}")
        return organized_dir
    
    def get_statistics(self, organized_dir):
        """获取数据集统计"""
        total_people = 0
        total_images = 0
        
        for person_dir in os.listdir(organized_dir):
            person_path = os.path.join(organized_dir, person_dir)
            if os.path.isdir(person_path):
                total_people += 1
                images = len([f for f in os.listdir(person_path) 
                            if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                total_images += images
        
        print(f"\n数据集统计:")
        print(f"  人物数: {total_people}")
        print(f"  总图片数: {total_images}")
        if total_people > 0:
            print(f"  平均每人图片数: {total_images / total_people:.1f}")
    
    def run(self):
        """完整的下载流程"""
        print("\n" + "="*60)
        print("CASIA-WebFace 数据集处理")
        print("="*60)
        
        # 下载
        zip_path = self.download_casia()
        if not zip_path:
            print("\n提示: 请从以下方式获取数据集:")
            print("1. https://github.com/caoyuting96/CASIA-WebFace/releases")
            print("2. https://www.dropbox.com/s/jmpaz1b4f4dv1fg/CASIA-WebFace.zip")
            return
        
        # 解压
        extract_dir = self.extract_casia(zip_path)
        if not extract_dir:
            return
        
        # 整理
        organized_dir = self.organize_for_training(extract_dir)
        if not organized_dir:
            return
        
        # 统计
        self.get_statistics(organized_dir)
        
        print("\n" + "="*60)
        print("CASIA-WebFace 资源准备完成!")
        print(f"数据位置: {organized_dir}")
        print("="*60)


def main():
    import sys
    downloader = CASIADownloader()
    
    if "--extract-only" in sys.argv:
        # 只解压已有的zip
        zip_path = os.path.join(downloader.output_dir, "CASIA-WebFace.zip")
        if os.path.exists(zip_path):
            extract_dir = downloader.extract_casia(zip_path)
            organized_dir = downloader.organize_for_training(extract_dir)
            downloader.get_statistics(organized_dir)
    else:
        downloader.run()


if __name__ == "__main__":
    main()
