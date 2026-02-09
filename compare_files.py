import os
import subprocess

def get_all_files(directory, exclude_git=True):
    """获取目录中所有文件的相对路径"""
    files = []
    for root, dirs, filenames in os.walk(directory):
        # 排除 .git 目录
        if exclude_git and '.git' in root:
            continue
        for filename in filenames:
            full_path = os.path.join(root, filename)
            rel_path = os.path.relpath(full_path, directory)
            files.append(rel_path.replace('\\', '/'))
    return sorted(files)

# 获取两个目录的文件列表
dir1 = r"C:\Users\leiwei\Desktop\leiweiproject\pytorch_model_list-main"
dir2 = r"C:\Users\leiwei\Desktop\leiweiproject\pytorch_model_list"

files1 = set(get_all_files(dir1))
files2 = set(get_all_files(dir2))

print("=== pytorch_model_list-main 中的文件 ===")
for f in sorted(files1):
    print(f)

print("\n" + "="*60)
print("=== pytorch_model_list 中的文件 ===")
for f in sorted(files2):
    print(f)

print("\n" + "="*60)
print("=== 仅在 pytorch_model_list-main 中存在的文件（新增） ===")
only_in_main = files1 - files2
for f in sorted(only_in_main):
    print(f"➕ {f}")

print("\n" + "="*60)
print("=== 仅在 pytorch_model_list 中存在的文件 ===")
only_in_target = files2 - files1
for f in sorted(only_in_target):
    print(f"➖ {f}")
