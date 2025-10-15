import os
import re
import glob

def rename_files(folder_path):
    """
    批量重命名文件：保持原有前缀，将序号从0000开始重新编号
    例如：H_full_0005.jpg -> H_full_0000.jpg
    
    Args:
        folder_path (str): 包含要重命名文件的文件夹路径
    """
    
    # 检查文件夹是否存在
    if not os.path.exists(folder_path):
        print(f"错误：文件夹 '{folder_path}' 不存在")
        return
    
    # 获取所有匹配的图片文件
    patterns = ["*_full_*.jpg", "*_full_*.jpeg", "*_full_*.png", "*_full_*.JPG"]
    files = []
    
    for pattern in patterns:
        pattern_path = os.path.join(folder_path, pattern)
        files.extend(glob.glob(pattern_path))
    
    if not files:
        print("未找到匹配的文件 (*_full_*.[jpg|jpeg|png|JPG])")
        return
    
    # 去重（避免重复文件）
    files = list(set(files))
    print(f"找到 {len(files)} 个唯一文件")
    
    # 验证文件格式并提取信息
    valid_files = []
    
    for file_path in files:
        filename = os.path.basename(file_path)
        # 严格匹配 字母_full_数字.扩展名 的格式
        match = re.match(r'^([A-Za-z]+_full_)(\d+)\.(jpg|jpeg|png|JPG)$', filename)
        
        if match:
            prefix = match.group(1)     # 例如 "A_full_"
            number = int(match.group(2)) # 原序号
            extension = match.group(3)   # 文件扩展名
            valid_files.append((file_path, filename, prefix, number, extension))
        else:
            print(f"跳过格式不匹配的文件: {filename}")
    
    if not valid_files:
        print("没有找到符合格式的文件")
        return
    
    # 按原文件名中的数字排序
    valid_files.sort(key=lambda x: x[3])
    
    print(f"\n找到 {len(valid_files)} 个有效文件（按原序号排序）:")
    for i, (file_path, filename, prefix, number, extension) in enumerate(valid_files):
        print(f"{i+1:2d}: {filename} (原序号: {number})")
    
    print(f"\n即将进行的重命名操作：")
    
    # 生成重命名计划
    rename_plan = []
    for i, (old_file_path, old_filename, prefix, old_number, extension) in enumerate(valid_files):
        # 生成新的文件名，序号从0开始
        new_filename = f"{prefix}{i:04d}.{extension}"
        new_file_path = os.path.join(folder_path, new_filename)
        
        rename_plan.append((old_file_path, new_file_path, old_filename, new_filename))
        print(f"{old_filename} -> {new_filename}")
    
    # 确认是否继续
    print(f"\n总共需要重命名 {len(rename_plan)} 个文件")
    confirm = input("确认执行重命名操作吗？(输入 'yes' 确认): ").strip().lower()
    
    if confirm != 'yes':
        print("操作已取消")
        return
    
    # 执行重命名
    success_count = 0
    error_count = 0
    
    print("\n开始执行重命名...")
    
    for old_path, new_path, old_name, new_name in rename_plan:
        try:
            # 检查新文件名是否已存在
            if os.path.exists(new_path):
                print(f"警告：{new_name} 已存在，跳过 {old_name}")
                continue
            
            # 执行重命名
            os.rename(old_path, new_path)
            print(f"✓ {old_name} -> {new_name}")
            success_count += 1
            
        except Exception as e:
            print(f"✗ 重命名失败 {old_name}: {str(e)}")
            error_count += 1
    
    # 输出结果统计
    print(f"\n重命名完成！")
    print(f"成功: {success_count} 个文件")
    if error_count > 0:
        print(f"失败: {error_count} 个文件")

def main():
    """主函数"""
    print("=== 批量文件重命名工具 ===")
    print("功能：保持文件前缀不变，将序号从0000开始重新编号")
    print("支持格式：*_full_*.jpg, *_full_*.jpeg, *_full_*.png, *_full_*.JPG")
    print("匹配模式：字母_full_数字.扩展名")
    
    # 获取文件夹路径
    while True:
        folder_path = input("\n请输入文件夹路径 (或输入 '.' 表示当前目录): ").strip()
        
        if folder_path == '.':
            folder_path = os.getcwd()
        
        if os.path.exists(folder_path):
            break
        else:
            print("文件夹不存在，请重新输入")
    
    print(f"目标文件夹: {folder_path}")
    
    # 执行重命名
    rename_files(folder_path)

if __name__ == "__main__":
    main()
