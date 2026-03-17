# -*- coding: utf-8 -*-
"""通过 VS Code 的 Run Code 按钮运行本脚本即可启动人脸识别系统。

使用方法：
  1) 在 VS Code 中打开本文件（run_code_runner.py）
  2) 直接点击右上角的 Run Code 按钮

本脚本会自动定位到项目根目录，并启动 LBPH 简化版人脸识别系统。
"""

import os
import sys


def main():
    # 确保当前工作目录是项目根目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)

    try:
        from lbph_system import main as lbph_main
    except Exception as e:
        print("无法导入 lbph_system，可能缺少依赖或文件损坏：", e)
        print("请确保已安装 opencv-contrib-python numpy pillow，并且文件位于项目目录下。")
        sys.exit(1)

    lbph_main()


if __name__ == "__main__":
    main()
