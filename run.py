#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
人脸识别系统启动器
自动选择可用的系统运行
"""

import os
import sys

def main():
    """主启动函数"""
    print("=" * 60)
    print("人脸识别系统启动器")
    print("=" * 60)

    # 检查可用的系统
    lbph_available = os.path.exists("lbph_system.py")
    fcs_available = os.path.exists("fcs.py")

    if lbph_available:
        print("✅ 发现 LBPH 人脸识别系统 (推荐)")
        print("   - 无需额外依赖")
        print("   - 安装简单，运行稳定")
    else:
        print("❌ 未找到 lbph_system.py")

    if fcs_available:
        print("✅ 发现 完整人脸识别系统")
        print("   - 需要 face_recognition 库")
        print("   - 功能更全面")
    else:
        print("❌ 未找到 fcs.py")

    print("\n请选择要运行的系统:")
    print("1. LBPH 人脸识别系统 (推荐)")
    print("2. 完整人脸识别系统")
    print("3. 退出")

    while True:
        try:
            choice = input("\n请输入选择 (1-3): ").strip()

            if choice == "1":
                if lbph_available:
                    print("\n🚀 启动 LBPH 人脸识别系统...")
                    os.system("python lbph_system.py")
                else:
                    print("❌ LBPH 系统文件不存在")
                break

            elif choice == "2":
                if fcs_available:
                    print("\n🚀 启动完整人脸识别系统...")
                    os.system("python fcs.py")
                else:
                    print("❌ 完整系统文件不存在")
                break

            elif choice == "3":
                print("👋 再见！")
                break

            else:
                print("❌ 无效选择，请输入 1-3")

        except KeyboardInterrupt:
            print("\n👋 用户中断，再见！")
            break
        except Exception as e:
            print(f"❌ 发生错误: {e}")

if __name__ == "__main__":
    main()