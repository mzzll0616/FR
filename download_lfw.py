"""
LFW (Labeled Faces in the Wild) 数据集下载脚本
官方数据集: 5749 个人，13233 张图片，~200MB (自然场景，高难度)

下载源: http://vis-www.cs.umass.edu/lfw/

使用方法:
    python download_lfw.py
"""

import os
import urllib.request
import tarfile
import shutil
from pathlib import Path

class LFWDownloader:
    def __init__(self, output_dir="datasets/LFW"):
        self.output_dir = output_dir
        # LFW官方下载链接
        self.download_urls = [
            "http://vis-www.cs.umass.edu/lfw/lfw.tgz",  # 官方源
            "https://github.com/cmusatyalab/openface/raw/master/data/lfw.tgz",  # 备用源
        ]
        os.makedirs(output_dir, exist_ok=True)
    
    def download_lfw(self):
        """下载LFW数据集"""
        tar_path = os.path.join(self.output_dir, "lfw.tgz")
        
        if os.path.exists(tar_path):
            print(f"✓ LFW 数据集已存在: {tar_path}")
            return tar_path
        
        print("="*60)
        print("下载 LFW (Labeled Faces in the Wild) 数据集 (~200MB)")
        print("="*60)
        print("说明: 这个数据集中心图片采集自网络，包含不同光照、角度、年龄")
        print("可能需要5-15分钟")
        print()
        
        for url in self.download_urls:
            try:
                print(f"尝试下载: {url}")
                urllib.request.urlretrieve(url, tar_path, reporthook=self.download_progress)
                print(f"\n✓ 下载完成: {tar_path}")
                return tar_path
            except urllib.error.URLError as e:
                print(f"\n✗ 此源失败: {e}")
                if os.path.exists(tar_path):
                    os.remove(tar_path)
                continue
        
        print("\n✗ 所有源都失败")
        print("替代方案: 你可以:")
        print("1. 手动从官方下载: http://vis-www.cs.umass.edu/lfw/")
        print("2. 放入: " + self.output_dir)
        print("3. 然后运行 python download_lfw.py --extract-only")
        return None
    
    def download_progress(self, block_num, block_size, total_size):
        """显示下载进度"""
        if total_size <= 0:
            return
        downloaded = block_num * block_size
        percentage = min(100, int(100 * downloaded / total_size))
        bar_length = 40
        filled = int(bar_length * percentage / 100)
        bar = '█' * filled + '░' * (bar_length - filled)
        print(f'\r[{bar}] {percentage}% ({downloaded//1024//1024}MB)', end='')
    
    def extract_lfw(self, tar_path):
        """解压数据集"""
        extract_dir = os.path.join(self.output_dir, "extracted")
        
        if os.path.exists(extract_dir) and len(os.listdir(extract_dir)) > 0:
            print(f"\n✓ LFW 数据集已解压: {extract_dir}")
            return extract_dir
        
        print(f"\n解压中: {tar_path}")
        os.makedirs(extract_dir, exist_ok=True)
        
        try:
            with tarfile.open(tar_path, 'r:gz') as tar_ref:
                tar_ref.extractall(extract_dir)
            
            print(f"✓ 解压完成")
            return extract_dir
        except Exception as e:
            print(f"✗ 解压失败: {e}")
            return None
    
    def organize_for_training(self, extract_dir):
        """整理数据集为训练格式"""
        organized_dir = os.path.join(self.output_dir, "organized")
        
        if os.path.exists(organized_dir) and len(os.listdir(organized_dir)) > 10:
            print(f"\n✓ 已整理: {organized_dir}")
            return organized_dir
        
        print(f"\n整理数据集...")
        os.makedirs(organized_dir, exist_ok=True)
        
        # LFW通常在 lfw/ 子目录
        lfw_dir = os.path.join(extract_dir, "lfw")
        if not os.path.exists(lfw_dir):
            # 尝试找到lfw目录
            for root, dirs, files in os.walk(extract_dir):
                if "Aaron_Eckhart" in dirs:  # LFW的第一个人物
                    lfw_dir = root
                    break
        
        if not os.path.exists(lfw_dir):
            print("✗ 找不到 LFW 数据目录")
            return None
        
        print(f"LFW 源目录: {lfw_dir}")
        
        person_count = 0
        total_images = 0
        
        for person_name in sorted(os.listdir(lfw_dir)):
            person_src = os.path.join(lfw_dir, person_name)
            if not os.path.isdir(person_src):
                continue
            
            # 创建目标目录（保留原始人名）
            person_dst = os.path.join(organized_dir, person_name)
            os.makedirs(person_dst, exist_ok=True)
            
            # 复制图片
            image_count = 0
            for filename in os.listdir(person_src):
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    src_file = os.path.join(person_src, filename)
                    dst_file = os.path.join(person_dst, filename)
                    try:
                        shutil.copy2(src_file, dst_file)
                        image_count += 1
                        total_images += 1
                    except:
                        pass
            
            if image_count > 0:
                person_count += 1
            
            if person_count % 100 == 0:
                print(f"  已处理 {person_count} 个人...")
        
        print(f"✓ 整理完成: {person_count} 个人, {total_images} 张图片")
        print(f"  位置: {organized_dir}")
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
        print("LFW (Labeled Faces in the Wild) 数据集处理")
        print("="*60)
        
        # 下载
        tar_path = self.download_lfw()
        if not tar_path:
            return
        
        # 解压
        extract_dir = self.extract_lfw(tar_path)
        if not extract_dir:
            return
        
        # 整理
        organized_dir = self.organize_for_training(extract_dir)
        if not organized_dir:
            return
        
        # 统计
        self.get_statistics(organized_dir)
        
        print("\n" + "="*60)
        print("LFW 资源准备完成!")
        print(f"数据位置: {organized_dir}")
        print("="*60)


def main():
    import sys
    downloader = LFWDownloader()
    
    if "--extract-only" in sys.argv:
        # 只解压已有的tar
        tar_path = os.path.join(downloader.output_dir, "lfw.tgz")
        if os.path.exists(tar_path):
            extract_dir = downloader.extract_lfw(tar_path)
            organized_dir = downloader.organize_for_training(extract_dir)
            downloader.get_statistics(organized_dir)
        else:
            print(f"找不到: {tar_path}")
    else:
        downloader.run()


if __name__ == "__main__":
    main()
