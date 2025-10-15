import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
import math


class ChordAngleExtractor:
    """
    从HandDGP输出的21个3D关键点中提取吉他和弦分类所需的角度特征
    修复版：适配HandDGP的实际输出格式
    """

    def __init__(self):
        # MediaPipe手部关键点索引定义
        self.WRIST = 0

        # 拇指关键点
        self.THUMB_CMC = 1
        self.THUMB_MCP = 2
        self.THUMB_IP = 3
        self.THUMB_TIP = 4

        # 食指关键点
        self.INDEX_MCP = 5
        self.INDEX_PIP = 6
        self.INDEX_DIP = 7
        self.INDEX_TIP = 8

        # 中指关键点
        self.MIDDLE_MCP = 9
        self.MIDDLE_PIP = 10
        self.MIDDLE_DIP = 11
        self.MIDDLE_TIP = 12

        # 无名指关键点
        self.RING_MCP = 13
        self.RING_PIP = 14
        self.RING_DIP = 15
        self.RING_TIP = 16

        # 小指关键点
        self.PINKY_MCP = 17
        self.PINKY_PIP = 18
        self.PINKY_DIP = 19
        self.PINKY_TIP = 20

    def calculate_angle_3d(self, point1, point2, point3):
        """
        计算三个3D点形成的角度（以point2为顶点）
        """
        # 向量计算
        vector1 = np.array(point1) - np.array(point2)
        vector2 = np.array(point3) - np.array(point2)

        # 避免零向量
        norm1 = np.linalg.norm(vector1)
        norm2 = np.linalg.norm(vector2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0

        # 计算夹角
        cos_angle = np.dot(vector1, vector2) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)  # 避免数值误差
        angle = math.degrees(math.acos(cos_angle))

        return angle

    def extract_finger_angles(self, keypoints_3d):
        """
        提取单个手势的所有角度特征
        """
        angles = {}

        # 确保输入是numpy数组且形状正确
        if len(keypoints_3d) != 21:
            raise ValueError(f"期望21个关键点，但得到{len(keypoints_3d)}个")

        keypoints = np.array(keypoints_3d)

        try:
            # 1. 四指PIP关节角度（Tier 1 - 必须）
            angles['index_pip'] = self.calculate_angle_3d(
                keypoints[self.INDEX_MCP], keypoints[self.INDEX_PIP], keypoints[self.INDEX_DIP]
            )
            angles['middle_pip'] = self.calculate_angle_3d(
                keypoints[self.MIDDLE_MCP], keypoints[self.MIDDLE_PIP], keypoints[self.MIDDLE_DIP]
            )
            angles['ring_pip'] = self.calculate_angle_3d(
                keypoints[self.RING_MCP], keypoints[self.RING_PIP], keypoints[self.RING_DIP]
            )
            angles['pinky_pip'] = self.calculate_angle_3d(
                keypoints[self.PINKY_MCP], keypoints[self.PINKY_PIP], keypoints[self.PINKY_DIP]
            )

            # 2. 四指DIP关节角度（Tier 1 - 必须）
            angles['index_dip'] = self.calculate_angle_3d(
                keypoints[self.INDEX_PIP], keypoints[self.INDEX_DIP], keypoints[self.INDEX_TIP]
            )
            angles['middle_dip'] = self.calculate_angle_3d(
                keypoints[self.MIDDLE_PIP], keypoints[self.MIDDLE_DIP], keypoints[self.MIDDLE_TIP]
            )
            angles['ring_dip'] = self.calculate_angle_3d(
                keypoints[self.RING_PIP], keypoints[self.RING_DIP], keypoints[self.RING_TIP]
            )
            angles['pinky_dip'] = self.calculate_angle_3d(
                keypoints[self.PINKY_PIP], keypoints[self.PINKY_DIP], keypoints[self.PINKY_TIP]
            )

            # 3. 拇指CMC关节角度（Tier 1 - 必须）
            angles['thumb_cmc'] = self.calculate_angle_3d(
                keypoints[self.WRIST], keypoints[self.THUMB_CMC], keypoints[self.THUMB_MCP]
            )

            # 4. 四指MCP关节角度（Tier 2 - 重要）
            angles['index_mcp'] = self.calculate_angle_3d(
                keypoints[self.WRIST], keypoints[self.INDEX_MCP], keypoints[self.INDEX_PIP]
            )
            angles['middle_mcp'] = self.calculate_angle_3d(
                keypoints[self.WRIST], keypoints[self.MIDDLE_MCP], keypoints[self.MIDDLE_PIP]
            )
            angles['ring_mcp'] = self.calculate_angle_3d(
                keypoints[self.WRIST], keypoints[self.RING_MCP], keypoints[self.RING_PIP]
            )
            angles['pinky_mcp'] = self.calculate_angle_3d(
                keypoints[self.WRIST], keypoints[self.PINKY_MCP], keypoints[self.PINKY_PIP]
            )

            # 5. 相邻手指夹角（Tier 2 - 重要）
            angles['index_middle_gap'] = self.calculate_finger_gap_angle(
                keypoints[self.INDEX_TIP], keypoints[self.INDEX_MCP],
                keypoints[self.MIDDLE_TIP], keypoints[self.MIDDLE_MCP]
            )
            angles['middle_ring_gap'] = self.calculate_finger_gap_angle(
                keypoints[self.MIDDLE_TIP], keypoints[self.MIDDLE_MCP],
                keypoints[self.RING_TIP], keypoints[self.RING_MCP]
            )
            angles['ring_pinky_gap'] = self.calculate_finger_gap_angle(
                keypoints[self.RING_TIP], keypoints[self.RING_MCP],
                keypoints[self.PINKY_TIP], keypoints[self.PINKY_MCP]
            )

            # 6. 拇指与食指夹角（Tier 2 - 重要）
            angles['thumb_index_gap'] = self.calculate_finger_gap_angle(
                keypoints[self.THUMB_TIP], keypoints[self.THUMB_MCP],
                keypoints[self.INDEX_TIP], keypoints[self.INDEX_MCP]
            )

        except Exception as e:
            print(f"角度计算错误: {e}")
            # 返回默认角度避免程序崩溃
            angles = {key: 0.0 for key in [
                'index_pip', 'middle_pip', 'ring_pip', 'pinky_pip',
                'index_dip', 'middle_dip', 'ring_dip', 'pinky_dip',
                'thumb_cmc', 'index_mcp', 'middle_mcp', 'ring_mcp', 'pinky_mcp',
                'index_middle_gap', 'middle_ring_gap', 'ring_pinky_gap', 'thumb_index_gap'
            ]}

        return angles

    def calculate_finger_gap_angle(self, tip1, mcp1, tip2, mcp2):
        """
        计算两个手指之间的夹角
        """
        # 计算手指方向向量
        finger1_vector = np.array(tip1) - np.array(mcp1)
        finger2_vector = np.array(tip2) - np.array(mcp2)

        # 避免零向量
        norm1 = np.linalg.norm(finger1_vector)
        norm2 = np.linalg.norm(finger2_vector)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0

        # 计算夹角
        cos_angle = np.dot(finger1_vector, finger2_vector) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = math.degrees(math.acos(cos_angle))

        return angle

    def process_single_json(self, json_path):
        """
        处理单个JSON文件，提取角度特征
        适配HandDGP输出格式：{"sample_name": {"keypoints_3d": [...], ...}}
        """
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            print(f"处理文件: {json_path}")
            print(f"JSON数据结构: {list(data.keys())}")

            # HandDGP输出格式是嵌套的：{"sample_name": {"keypoints_3d": [...]}}
            # 我们需要处理每个样本
            results = []

            for sample_name, sample_data in data.items():
                print(f"  处理样本: {sample_name}")
                print(f"  样本数据键: {list(sample_data.keys()) if isinstance(sample_data, dict) else 'Not a dict'}")
                
                if not isinstance(sample_data, dict):
                    print(f"  跳过样本 {sample_name}：数据不是字典格式")
                    continue

                # 查找3D关键点数据
                keypoints_3d = None
                if 'keypoints_3d' in sample_data:
                    keypoints_3d = sample_data['keypoints_3d']
                    print(f"  找到keypoints_3d，长度: {len(keypoints_3d)}")
                else:
                    print(f"  在样本 {sample_name} 中未找到keypoints_3d")
                    continue

                if keypoints_3d is None or len(keypoints_3d) != 21:
                    print(f"  跳过样本 {sample_name}：关键点数据无效 (长度: {len(keypoints_3d) if keypoints_3d else 'None'})")
                    continue

                # 提取角度特征
                try:
                    angles = self.extract_finger_angles(keypoints_3d)
                    
                    # 获取文件名（作为基础标识）
                    base_filename = os.path.basename(json_path).replace('.json', '')
                    
                    # 构建结果
                    result = {
                        'sample_id': f"{base_filename}_{sample_name}",  # 组合文件名和样本名
                        'json_file': os.path.basename(json_path),
                        'original_sample_name': sample_name,
                        'detection_confidence': sample_data.get('detection_confidence', 0.0),
                        'detection_method': sample_data.get('detection_method', 'HandDGP'),
                        **angles
                    }
                    
                    results.append(result)
                    print(f"  ✓ 成功处理样本 {sample_name}")
                    
                except Exception as e:
                    print(f"  ✗ 处理样本 {sample_name} 失败: {e}")
                    continue

            return results

        except Exception as e:
            print(f"处理文件 {json_path} 时出错: {e}")
            return None

    def process_dataset(self, input_dir, output_csv_path):
        """
        批量处理整个数据集
        适配HandDGP输出格式
        """
        input_path = Path(input_dir)
        all_features = []

        # 定义和弦列表
        chord_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G']

        print(f"在目录 {input_path} 中寻找和弦文件...")
        print("预期的HandDGP输出格式：")
        print("├── A_keypoints.json")
        print("├── B_keypoints.json")
        print("├── ...")
        print("└── G_keypoints.json")

        # 遍历所有和弦标签，寻找对应的文件
        for chord in chord_labels:
            # 构建文件名模式：{chord}_keypoints.json
            json_filename = f"{chord}_keypoints.json"
            json_filepath = input_path / json_filename

            if json_filepath.exists():
                print(f"\n处理和弦 {chord} 文件: {json_filename}")
                results = self.process_single_json(json_filepath)
                
                if results is not None and len(results) > 0:
                    # 为每个样本添加和弦标签
                    for result in results:
                        result['chord_label'] = chord
                        all_features.append(result)
                    
                    print(f"  ✓ 成功处理 {chord} 和弦，提取了 {len(results)} 个样本")
                else:
                    print(f"  ✗ 处理 {chord} 和弦失败或没有有效数据")
            else:
                print(f"  警告: 文件 {json_filename} 不存在")

        # 同时检查是否有其他可能的文件命名格式
        print("\n检查其他可能的文件...")
        all_json_files = list(input_path.glob('*.json'))
        processed_files = set([f"{c}_keypoints.json" for c in chord_labels])
        
        for json_file in all_json_files:
            filename = json_file.name
            if filename not in processed_files:
                print(f"发现额外文件: {filename}")
                # 尝试从文件名推断和弦
                potential_chord = None
                for chord in chord_labels:
                    if filename.startswith(chord):
                        potential_chord = chord
                        break
                
                if potential_chord:
                    print(f"  推断为 {potential_chord} 和弦文件")
                    results = self.process_single_json(json_file)
                    if results is not None and len(results) > 0:
                        for result in results:
                            result['chord_label'] = potential_chord
                            all_features.append(result)
                        print(f"  ✓ 成功处理额外文件: {filename}，提取了 {len(results)} 个样本")

        # 转换为DataFrame并保存
        if all_features:
            df = pd.DataFrame(all_features)
            
            # 确保输出目录存在
            output_path = Path(output_csv_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            df.to_csv(output_csv_path, index=False)
            print(f"\n🎉 特征提取完成！")
            print(f"总样本数: {len(df)}")
            print(f"特征维度: {len(df.columns) - 4}")  # 减去sample_id, json_file, chord_label, original_sample_name等
            print(f"输出文件: {output_csv_path}")

            # 显示特征统计
            self.show_feature_statistics(df)

            return df
        else:
            print("\n❌ 没有成功处理任何文件！")
            print("请检查：")
            print("1. 文件路径是否正确")
            print("2. 文件名是否为 {chord}_keypoints.json 格式")
            print("3. JSON文件内容格式是否符合HandDGP输出格式")
            print("\n预期的HandDGP JSON格式示例：")
            print('''{
  "sample_name_1": {
    "keypoints_3d": [[x1,y1,z1], [x2,y2,z2], ..., [x21,y21,z21]],
    "keypoints_2d": [[x1,y1], [x2,y2], ..., [x21,y21]],
    "detection_confidence": 0.85,
    "detection_method": "HandDGP"
  },
  "sample_name_2": { ... }
}''')
            return None

    def show_feature_statistics(self, df):
        """
        显示特征统计信息
        """
        print("\n" + "="*60)
        print("📊 特征统计信息")
        print("="*60)

        # 各和弦样本数量
        print("\n🎸 各和弦样本数量:")
        chord_counts = df['chord_label'].value_counts().sort_index()
        for chord, count in chord_counts.items():
            print(f"   {chord} 和弦: {count} 个样本")

        # 置信度统计
        if 'detection_confidence' in df.columns:
            print(f"\n🎯 检测置信度统计:")
            print(f"   平均置信度: {df['detection_confidence'].mean():.3f}")
            print(f"   最低置信度: {df['detection_confidence'].min():.3f}")
            print(f"   最高置信度: {df['detection_confidence'].max():.3f}")

        # 关键角度特征的统计
        print("\n📐 关键角度特征统计:")
        angle_columns = [col for col in df.columns 
                        if col not in ['sample_id', 'json_file', 'chord_label', 
                                     'original_sample_name', 'detection_confidence', 'detection_method']]

        # Tier 1特征（最重要的9个）
        tier1_features = [
            'index_pip', 'middle_pip', 'ring_pip', 'pinky_pip',
            'index_dip', 'middle_dip', 'ring_dip', 'pinky_dip',
            'thumb_cmc'
        ]

        print(f"\n🔥 Tier 1 核心特征（{len(tier1_features)}个）:")
        for feature in tier1_features:
            if feature in df.columns:
                mean_val = df[feature].mean()
                std_val = df[feature].std()
                print(f"   {feature:15}: 均值={mean_val:6.2f}°, 标准差={std_val:5.2f}°")

        # Tier 2特征
        tier2_features = [col for col in angle_columns if col not in tier1_features]
        if tier2_features:
            print(f"\n⭐ Tier 2 辅助特征（{len(tier2_features)}个）:")
            for feature in tier2_features:
                mean_val = df[feature].mean()
                std_val = df[feature].std()
                print(f"   {feature:15}: 均值={mean_val:6.2f}°, 标准差={std_val:5.2f}°")

    def extract_angles_from_single_file(self, json_path):
        """
        从单个JSON文件提取角度特征（用于测试单个样本）
        适配HandDGP格式
        """
        results = self.process_single_json(json_path)
        if results and len(results) > 0:
            print(f"\n从文件 {json_path} 中提取了 {len(results)} 个样本的角度特征:")
            for i, result in enumerate(results):
                print(f"\n样本 {i+1}: {result.get('original_sample_name', 'Unknown')}")
                print(f"置信度: {result.get('detection_confidence', 0.0):.3f}")
                print("角度特征:")
                for key, value in result.items():
                    if key not in ['sample_id', 'json_file', 'original_sample_name', 
                                 'detection_confidence', 'detection_method', 'chord_label']:
                        print(f"  {key:18}: {value:6.2f}°")
        return results

    def create_training_data(self, csv_path, output_dir, test_ratio=0.2, random_state=42):
        """
        创建训练和测试数据集
        """
        df = pd.read_csv(csv_path)

        # 特征列（排除标识和标签列）
        exclude_columns = ['sample_id', 'json_file', 'chord_label', 
                          'original_sample_name', 'detection_confidence', 'detection_method']
        feature_columns = [col for col in df.columns if col not in exclude_columns]

        X = df[feature_columns].values
        y = df['chord_label'].values

        # 划分训练测试集
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_ratio, random_state=random_state,
            stratify=y  # 保证各类别比例
        )

        print(f"\n" + "="*50)
        print("🚀 训练数据集创建完成")
        print("="*50)
        print(f"训练集样本数: {len(X_train)}")
        print(f"测试集样本数: {len(X_test)}")
        print(f"特征维度: {X.shape[1]}")
        print(f"和弦类别: {sorted(list(set(y)))}")

        # 保存numpy格式（方便后续模型训练）
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        training_data_file = output_path / 'chord_training_data_handdgp.npz'
        np.savez(training_data_file,
                 X_train=X_train, X_test=X_test,
                 y_train=y_train, y_test=y_test,
                 feature_names=feature_columns)

        return X_train, X_test, y_train, y_test, feature_columns, str(training_data_file)


def main():
    """
    主函数 - HandDGP格式适配版，输出保存到angle_results文件夹
    """
    # 创建角度提取器
    extractor = ChordAngleExtractor()

    # 设置路径 - 根据HandDGP输出调整，输出保存到angle_results文件夹
    input_directory = "gpu_handdgp_keypoint_results/keypoint_results"  # HandDGP关键点结果文件夹
    output_dir = "angle_results"  # 输出文件夹
    output_csv = os.path.join(output_dir, "chord_angle_features_handdgp.csv")

    print("🎸 HandDGP吉他和弦角度特征提取器")
    print("="*50)
    print("✨ 适配HandDGP输出格式")
    print("📁 输入目录:", input_directory)
    print("📁 输出目录:", output_dir)
    print("📄 输出文件:", output_csv)
    print("="*50)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ 输出目录已创建: {output_dir}")

    # 批量处理数据集
    print("\n开始提取角度特征...")
    df = extractor.process_dataset(input_directory, output_csv)

    if df is not None:
        # 创建训练数据
        print("\n创建机器学习训练数据...")
        X_train, X_test, y_train, y_test, feature_names, training_data_file = extractor.create_training_data(
            output_csv, output_dir, test_ratio=0.2
        )

        print(f"\n📋 特征列表:")
        for i, name in enumerate(feature_names):
            print(f"   {i+1:2d}. {name}")

        print(f"\n🎊 处理完成！")
        print(f"📊 特征CSV: {output_csv}")
        print(f"🤖 训练数据: {training_data_file}")
        print(f"📁 所有文件已保存到: {output_dir}/")
        print("\n可以使用这些数据训练和弦分类模型了！")

        # 输出文件列表
        output_files = []
        if os.path.exists(output_csv):
            output_files.append(output_csv)
        if os.path.exists(training_data_file):
            output_files.append(training_data_file)
        
        if output_files:
            print(f"\n📂 生成的文件:")
            for file_path in output_files:
                file_size = os.path.getsize(file_path) / 1024  # KB
                print(f"   {file_path} ({file_size:.1f} KB)")


def test_single_file():
    """
    测试单个JSON文件的角度提取
    """
    extractor = ChordAngleExtractor()

    # 测试单个文件（请替换为你的实际文件路径）
    test_file = "gpu_handdgp_keypoint_results/keypoint_results/A_keypoints.json"

    print("🔍 测试单个文件的角度提取")
    print("="*40)
    
    if os.path.exists(test_file):
        print(f"测试文件: {test_file}")
        results = extractor.extract_angles_from_single_file(test_file)
        
        if results:
            print(f"\n✅ 测试成功！提取了 {len(results)} 个样本的特征")
            
            # 保存测试结果到angle_results文件夹
            output_dir = "angle_results"
            os.makedirs(output_dir, exist_ok=True)
            
            test_output_file = os.path.join(output_dir, "test_single_file_result.json")
            with open(test_output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            
            print(f"测试结果已保存到: {test_output_file}")
        else:
            print(f"\n❌ 测试失败！无法提取特征")
    else:
        print(f"❌ 测试文件不存在: {test_file}")
        print("\n请确保运行了HandDGP关键点提取，并检查文件路径")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # 测试单个文件
        test_single_file()
    else:
        # 运行主处理流程
        main()