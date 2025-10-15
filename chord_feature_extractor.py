import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
import math
from typing import Dict, List, Tuple, Optional


class ChordFeatureExtractor:
    """
    专门针对吉他和弦识别的特征提取器 - 增强版
    基于HandDGP输出的21个3D关键点，支持分层分类架构
    支持规整化和原始关键点数据，优先使用规整化数据
    
    NEW: 新增专门的食指无名指距离特征提取功能
    """

    def __init__(self):
        # MediaPipe手部关键点索引定义
        self.WRIST = 0

        # 拇指关键点
        self.THUMB_MCP = 1
        self.THUMB_PIP = 2
        self.THUMB_DIP = 3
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
        
        # 和弦分组定义
        self.chord_groups = {
            'three_finger': ['A', 'C', 'D', 'E', 'G'],  # 主要使用食指、中指、无名指
            'four_finger': ['B', 'F']  # 需要小指参与（大横按）
        }
        
        # 主要工作手指（去除大拇指）
        self.main_fingers = {
            'index': {'mcp': self.INDEX_MCP, 'pip': self.INDEX_PIP, 'dip': self.INDEX_DIP, 'tip': self.INDEX_TIP},
            'middle': {'mcp': self.MIDDLE_MCP, 'pip': self.MIDDLE_PIP, 'dip': self.MIDDLE_DIP, 'tip': self.MIDDLE_TIP},
            'ring': {'mcp': self.RING_MCP, 'pip': self.RING_PIP, 'dip': self.RING_DIP, 'tip': self.RING_TIP},
            'pinky': {'mcp': self.PINKY_MCP, 'pip': self.PINKY_PIP, 'dip': self.PINKY_DIP, 'tip': self.PINKY_TIP}
        }

    def calculate_angle_3d(self, point1: np.ndarray, point2: np.ndarray, point3: np.ndarray) -> float:
        """
        计算三个3D点形成的角度（以point2为顶点）
        """
        vector1 = np.array(point1) - np.array(point2)
        vector2 = np.array(point3) - np.array(point2)

        norm1 = np.linalg.norm(vector1)
        norm2 = np.linalg.norm(vector2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0

        cos_angle = np.dot(vector1, vector2) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = math.degrees(math.acos(cos_angle))

        return angle

    def calculate_finger_gap_angle(self, tip1: np.ndarray, mcp1: np.ndarray, 
                                 tip2: np.ndarray, mcp2: np.ndarray) -> float:
        """
        计算两个手指之间的夹角
        """
        finger1_vector = np.array(tip1) - np.array(mcp1)
        finger2_vector = np.array(tip2) - np.array(mcp2)

        norm1 = np.linalg.norm(finger1_vector)
        norm2 = np.linalg.norm(finger2_vector)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0

        cos_angle = np.dot(finger1_vector, finger2_vector) / (norm1 * norm2)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        angle = math.degrees(math.acos(cos_angle))

        return angle

    def extract_finger_pair_distance_features(self, keypoints_3d: np.ndarray, finger1_name: str, finger2_name: str, coord_suffix: str = "") -> Dict:
        """
        【NEW通用版】提取任意两个手指之间的详细距离特征
        包括多个关节点之间的距离、角度和空间关系
        
        Args:
            finger1_name: 第一个手指名称 ('index', 'middle', 'ring', 'pinky')
            finger2_name: 第二个手指名称 ('index', 'middle', 'ring', 'pinky')
        """
        features = {}
        keypoints = np.array(keypoints_3d)
        
        try:
            # 获取两个手指的所有关键点
            finger1_joints = self.main_fingers[finger1_name]
            finger2_joints = self.main_fingers[finger2_name]
            
            # 1. 指尖之间的基础距离
            finger1_tip = keypoints[finger1_joints['tip']]
            finger2_tip = keypoints[finger2_joints['tip']]
            tip_distance = np.linalg.norm(finger1_tip - finger2_tip)
            features[f'{finger1_name}_{finger2_name}_tip_distance{coord_suffix}'] = tip_distance
            
            # 2. 多关节点距离分析
            joint_distance_pairs = [
                ('tip', 'tip'),     # 指尖到指尖
                ('dip', 'dip'),     # 远端指间关节到远端指间关节
                ('pip', 'pip'),     # 近端指间关节到近端指间关节
                ('mcp', 'mcp'),     # 掌指关节到掌指关节
                ('tip', 'mcp'),     # 第一个手指指尖到第二个手指掌指关节
                ('mcp', 'tip')      # 第一个手指掌指关节到第二个手指指尖
            ]
            
            for joint1, joint2 in joint_distance_pairs:
                finger1_point = keypoints[finger1_joints[joint1]]
                finger2_point = keypoints[finger2_joints[joint2]]
                distance = np.linalg.norm(finger1_point - finger2_point)
                features[f'{finger1_name}_{joint1}_{finger2_name}_{joint2}_distance{coord_suffix}'] = distance
            
            # 3. 三维空间分量距离
            finger1_tip = keypoints[finger1_joints['tip']]
            finger2_tip = keypoints[finger2_joints['tip']]
            
            # X轴距离（水平方向，品格方向）
            x_distance = abs(finger1_tip[0] - finger2_tip[0])
            features[f'{finger1_name}_{finger2_name}_x_distance{coord_suffix}'] = x_distance
            
            # Y轴距离（垂直方向，弦的方向）
            y_distance = abs(finger1_tip[1] - finger2_tip[1])
            features[f'{finger1_name}_{finger2_name}_y_distance{coord_suffix}'] = y_distance
            
            # Z轴距离（深度方向）
            z_distance = abs(finger1_tip[2] - finger2_tip[2])
            features[f'{finger1_name}_{finger2_name}_z_distance{coord_suffix}'] = z_distance
            
            # 4. 相对位置关系
            # 第一个手指相对于第二个手指的位置向量
            relative_vector = finger1_tip - finger2_tip
            features[f'{finger1_name}_{finger2_name}_relative_x{coord_suffix}'] = relative_vector[0]
            features[f'{finger1_name}_{finger2_name}_relative_y{coord_suffix}'] = relative_vector[1]
            features[f'{finger1_name}_{finger2_name}_relative_z{coord_suffix}'] = relative_vector[2]
            
            # 5. 手指夹角分析
            # 两个手指的夹角
            finger_gap_angle = self.calculate_finger_gap_angle(
                keypoints[finger1_joints['tip']], 
                keypoints[finger1_joints['mcp']],
                keypoints[finger2_joints['tip']], 
                keypoints[finger2_joints['mcp']]
            )
            features[f'{finger1_name}_{finger2_name}_gap_angle{coord_suffix}'] = finger_gap_angle
            
            # 6. 与中指的三角形分析（如果不是中指参与的配对）
            if finger1_name != 'middle' and finger2_name != 'middle':
                middle_tip = keypoints[self.main_fingers['middle']['tip']]
                
                # 形成的三角形面积
                triangle_area = 0.5 * np.linalg.norm(np.cross(
                    middle_tip - finger1_tip, 
                    finger2_tip - finger1_tip
                ))
                features[f'{finger1_name}_middle_{finger2_name}_triangle_area{coord_suffix}'] = triangle_area
                
                # 三角形的周长
                finger1_middle_dist = np.linalg.norm(finger1_tip - middle_tip)
                middle_finger2_dist = np.linalg.norm(middle_tip - finger2_tip)
                triangle_perimeter = tip_distance + finger1_middle_dist + middle_finger2_dist
                features[f'{finger1_name}_middle_{finger2_name}_triangle_perimeter{coord_suffix}'] = triangle_perimeter
                
                # 距离比例分析
                if finger1_middle_dist > 0:
                    ratio1 = tip_distance / finger1_middle_dist
                    features[f'{finger1_name}_{finger2_name}_to_{finger1_name}_middle_ratio{coord_suffix}'] = ratio1
                else:
                    features[f'{finger1_name}_{finger2_name}_to_{finger1_name}_middle_ratio{coord_suffix}'] = 0.0
                    
                if middle_finger2_dist > 0:
                    ratio2 = tip_distance / middle_finger2_dist
                    features[f'{finger1_name}_{finger2_name}_to_middle_{finger2_name}_ratio{coord_suffix}'] = ratio2
                else:
                    features[f'{finger1_name}_{finger2_name}_to_middle_{finger2_name}_ratio{coord_suffix}'] = 0.0
            else:
                # 如果涉及中指，寻找其他手指形成三角形
                if finger1_name == 'middle':
                    third_finger = 'ring' if finger2_name == 'index' else 'index'
                else:  # finger2_name == 'middle'
                    third_finger = 'ring' if finger1_name == 'index' else 'index'
                
                if third_finger in self.main_fingers:
                    third_tip = keypoints[self.main_fingers[third_finger]['tip']]
                    
                    triangle_area = 0.5 * np.linalg.norm(np.cross(
                        third_tip - finger1_tip, 
                        finger2_tip - finger1_tip
                    ))
                    features[f'{finger1_name}_{third_finger}_{finger2_name}_triangle_area{coord_suffix}'] = triangle_area
                    
                    finger1_third_dist = np.linalg.norm(finger1_tip - third_tip)
                    third_finger2_dist = np.linalg.norm(third_tip - finger2_tip)
                    triangle_perimeter = tip_distance + finger1_third_dist + third_finger2_dist
                    features[f'{finger1_name}_{third_finger}_{finger2_name}_triangle_perimeter{coord_suffix}'] = triangle_perimeter
                    
                    if finger1_third_dist > 0:
                        ratio1 = tip_distance / finger1_third_dist
                        features[f'{finger1_name}_{finger2_name}_to_{finger1_name}_{third_finger}_ratio{coord_suffix}'] = ratio1
                    else:
                        features[f'{finger1_name}_{finger2_name}_to_{finger1_name}_{third_finger}_ratio{coord_suffix}'] = 0.0
                        
                    if third_finger2_dist > 0:
                        ratio2 = tip_distance / third_finger2_dist
                        features[f'{finger1_name}_{finger2_name}_to_{third_finger}_{finger2_name}_ratio{coord_suffix}'] = ratio2
                    else:
                        features[f'{finger1_name}_{finger2_name}_to_{third_finger}_{finger2_name}_ratio{coord_suffix}'] = 0.0
            
            # 7. 与手腕的相对距离分析
            wrist_pos = keypoints[self.WRIST]
            finger1_to_wrist = np.linalg.norm(finger1_tip - wrist_pos)
            finger2_to_wrist = np.linalg.norm(finger2_tip - wrist_pos)
            
            # 两手指到手腕距离的差值
            wrist_distance_diff = abs(finger1_to_wrist - finger2_to_wrist)
            features[f'{finger1_name}_{finger2_name}_wrist_distance_diff{coord_suffix}'] = wrist_distance_diff
            
            # 两手指到手腕距离的比值
            if finger2_to_wrist > 0:
                wrist_distance_ratio = finger1_to_wrist / finger2_to_wrist
                features[f'{finger1_name}_{finger2_name}_wrist_distance_ratio{coord_suffix}'] = wrist_distance_ratio
            else:
                features[f'{finger1_name}_{finger2_name}_wrist_distance_ratio{coord_suffix}'] = 1.0
            
            # 8. 弯曲度差异分析
            # 第一个手指弯曲度
            finger1_pip_angle = self.calculate_angle_3d(
                keypoints[finger1_joints['mcp']], 
                keypoints[finger1_joints['pip']], 
                keypoints[finger1_joints['dip']]
            )
            finger1_dip_angle = self.calculate_angle_3d(
                keypoints[finger1_joints['pip']], 
                keypoints[finger1_joints['dip']], 
                keypoints[finger1_joints['tip']]
            )
            finger1_curvature = (360 - finger1_pip_angle - finger1_dip_angle) / 360.0
            
            # 第二个手指弯曲度
            finger2_pip_angle = self.calculate_angle_3d(
                keypoints[finger2_joints['mcp']], 
                keypoints[finger2_joints['pip']], 
                keypoints[finger2_joints['dip']]
            )
            finger2_dip_angle = self.calculate_angle_3d(
                keypoints[finger2_joints['pip']], 
                keypoints[finger2_joints['dip']], 
                keypoints[finger2_joints['tip']]
            )
            finger2_curvature = (360 - finger2_pip_angle - finger2_dip_angle) / 360.0
            
            # 弯曲度差异
            curvature_diff = abs(finger1_curvature - finger2_curvature)
            features[f'{finger1_name}_{finger2_name}_curvature_diff{coord_suffix}'] = curvature_diff
            
            # 9. 空间稳定性分析
            # 计算两手指连线的稳定性指标
            joint_midpoints = []
            for joint_type in ['mcp', 'pip', 'dip', 'tip']:
                finger1_point = keypoints[finger1_joints[joint_type]]
                finger2_point = keypoints[finger2_joints[joint_type]]
                midpoint = (finger1_point + finger2_point) / 2
                joint_midpoints.append(midpoint)
            
            # 中点连线的方差（表示稳定性）
            if len(joint_midpoints) >= 2:
                midpoint_distances = []
                for i in range(len(joint_midpoints) - 1):
                    dist = np.linalg.norm(joint_midpoints[i] - joint_midpoints[i+1])
                    midpoint_distances.append(dist)
                
                stability_variance = np.var(midpoint_distances) if midpoint_distances else 0.0
                features[f'{finger1_name}_{finger2_name}_stability_variance{coord_suffix}'] = stability_variance
                
                # 平均中点距离
                avg_midpoint_distance = np.mean(midpoint_distances) if midpoint_distances else 0.0
                features[f'{finger1_name}_{finger2_name}_avg_midpoint_distance{coord_suffix}'] = avg_midpoint_distance
            else:
                features[f'{finger1_name}_{finger2_name}_stability_variance{coord_suffix}'] = 0.0
                features[f'{finger1_name}_{finger2_name}_avg_midpoint_distance{coord_suffix}'] = 0.0
            
        except Exception as e:
            print(f"{finger1_name}-{finger2_name}距离特征提取错误: {e}")
            # 返回默认值，确保所有特征都有值
            default_features = self._get_default_finger_pair_features(finger1_name, finger2_name, coord_suffix)
            features.update(default_features)
        
        return features

    def extract_index_ring_distance_features(self, keypoints_3d: np.ndarray, coord_suffix: str = "") -> Dict:
        """
        【兼容性方法】提取食指无名指距离特征（调用通用方法）
        保持原有API不变
        """
        return self.extract_finger_pair_distance_features(keypoints_3d, 'index', 'ring', coord_suffix)

    def extract_all_finger_pair_distance_features(self, keypoints_3d: np.ndarray, coord_suffix: str = "") -> Dict:
        """
        【NEW】提取所有相邻手指对的距离特征
        包括：食指-中指、中指-无名指、食指-无名指
        """
        all_features = {}
        
        # 定义要分析的手指对
        finger_pairs = [
            ('index', 'middle'),    # 食指-中指
            ('middle', 'ring'),     # 中指-无名指  
            ('index', 'ring')       # 食指-无名指（原有）
        ]
        
        # 为每个手指对提取特征
        for finger1, finger2 in finger_pairs:
            pair_features = self.extract_finger_pair_distance_features(keypoints_3d, finger1, finger2, coord_suffix)
            all_features.update(pair_features)
        
        return all_features
    
    def extract_joint_depth_features(self, keypoints_3d: np.ndarray, coord_suffix: str = "") -> Dict:
        """
        【NEW】提取关节深度特征 - 专门针对PIP/DIP/MCP关节的深度分析
        用于捕捉手指按弦的深度层次和空间分布模式
        """
        features = {}
        keypoints = np.array(keypoints_3d)
        
        try:
            wrist_pos = keypoints[self.WRIST]
            
            # 1. 单个关节深度特征（相对于手腕）
            joint_types = ['mcp', 'pip', 'dip', 'tip']
            fingers = ['index', 'middle', 'ring', 'pinky']
            
            for finger in fingers:
                for joint in joint_types:
                    joint_idx = self.main_fingers[finger][joint]
                    joint_pos = keypoints[joint_idx]
                    
                    # 关节相对手腕的深度
                    depth_to_wrist = joint_pos[2] - wrist_pos[2]
                    features[f'{finger}_{joint}_depth_to_wrist{coord_suffix}'] = depth_to_wrist
                    
                    # 关节的绝对深度值
                    features[f'{finger}_{joint}_absolute_depth{coord_suffix}'] = joint_pos[2]
            
            # 2. 三指主要关节深度方差特征（关键创新）
            main_fingers = ['index', 'middle', 'ring']
            
            for joint in ['mcp', 'pip', 'dip', 'tip']:
                # 三指同一关节的深度值
                joint_depths = []
                for finger in main_fingers:
                    joint_idx = self.main_fingers[finger][joint]
                    depth = keypoints[joint_idx][2]
                    if not np.isnan(depth):
                        joint_depths.append(depth)
                
                if len(joint_depths) >= 2:
                    # 深度方差（反映按弦层次的复杂度）
                    depth_variance = np.var(joint_depths)
                    features[f'three_finger_{joint}_depth_variance{coord_suffix}'] = depth_variance
                    
                    # 深度标准差
                    depth_std = np.std(joint_depths)
                    features[f'three_finger_{joint}_depth_std{coord_suffix}'] = depth_std
                    
                    # 深度范围（最大-最小）
                    depth_range = max(joint_depths) - min(joint_depths)
                    features[f'three_finger_{joint}_depth_range{coord_suffix}'] = depth_range
                    
                    # 深度序列梯度（相邻手指深度差）
                    if len(joint_depths) >= 3:
                        index_middle_depth_diff = joint_depths[1] - joint_depths[0]  # middle - index
                        middle_ring_depth_diff = joint_depths[2] - joint_depths[1]   # ring - middle
                        features[f'{joint}_index_middle_depth_gradient{coord_suffix}'] = index_middle_depth_diff
                        features[f'{joint}_middle_ring_depth_gradient{coord_suffix}'] = middle_ring_depth_diff
                else:
                    # 默认值
                    features[f'three_finger_{joint}_depth_variance{coord_suffix}'] = 0.0
                    features[f'three_finger_{joint}_depth_std{coord_suffix}'] = 0.0
                    features[f'three_finger_{joint}_depth_range{coord_suffix}'] = 0.0
                    features[f'{joint}_index_middle_depth_gradient{coord_suffix}'] = 0.0
                    features[f'{joint}_middle_ring_depth_gradient{coord_suffix}'] = 0.0
            
            # 3. 按弦深度模式特征（和弦特征化）
            
            # 3.1 食指主导深度模式（大横按检测）
            fingertip_depths = []
            for finger in main_fingers:
                depth = keypoints[self.main_fingers[finger]['tip']][2]
                if not np.isnan(depth):
                    fingertip_depths.append(depth)
            
            if len(fingertip_depths) >= 3:
                index_tip_depth = fingertip_depths[0]
                other_tip_depths = fingertip_depths[1:]
                
                # 食指是否为最深的手指（大横按特征）
                index_deepest_score = 1.0 if index_tip_depth >= max(other_tip_depths) else 0.0
                features[f'index_deepest_fingertip_score{coord_suffix}'] = index_deepest_score
                
                # 食指深度优势度
                depth_advantage = index_tip_depth - np.mean(other_tip_depths)
                features[f'index_depth_advantage{coord_suffix}'] = depth_advantage
                
                # 3.2 深度分层清晰度（和弦按法规整度）
                # 所有指尖深度的排序一致性
                original_order_correlation = np.corrcoef(fingertip_depths, range(len(fingertip_depths)))[0,1]
                if not np.isnan(original_order_correlation):
                    features[f'depth_order_consistency{coord_suffix}'] = original_order_correlation
                else:
                    features[f'depth_order_consistency{coord_suffix}'] = 0.0
                
                # 深度分层均匀性（相邻层次的深度差一致性）
                sorted_depths = sorted(fingertip_depths)
                if len(sorted_depths) >= 3:
                    depth_gaps = [sorted_depths[i+1] - sorted_depths[i] for i in range(len(sorted_depths)-1)]
                    gap_uniformity = 1.0 / (1.0 + np.var(depth_gaps)) if depth_gaps else 0.0
                    features[f'depth_layering_uniformity{coord_suffix}'] = gap_uniformity
                else:
                    features[f'depth_layering_uniformity{coord_suffix}'] = 0.0
            else:
                # 默认值
                features[f'index_deepest_fingertip_score{coord_suffix}'] = 0.0
                features[f'index_depth_advantage{coord_suffix}'] = 0.0
                features[f'depth_order_consistency{coord_suffix}'] = 0.0
                features[f'depth_layering_uniformity{coord_suffix}'] = 0.0
            
            # 4. 关节深度协调性特征
            
            # 4.1 手指内部关节深度一致性（每个手指的关节深度应该依次递增）
            for finger in main_fingers:
                finger_joints = self.main_fingers[finger]
                joint_depths = [
                    keypoints[finger_joints['mcp']][2],
                    keypoints[finger_joints['pip']][2], 
                    keypoints[finger_joints['dip']][2],
                    keypoints[finger_joints['tip']][2]
                ]
                
                # 过滤NaN值
                valid_depths = [d for d in joint_depths if not np.isnan(d)]
                
                if len(valid_depths) >= 3:
                    # 关节深度单调性（应该递增）
                    depth_monotonicity = np.corrcoef(valid_depths, range(len(valid_depths)))[0,1]
                    if not np.isnan(depth_monotonicity):
                        features[f'{finger}_joint_depth_monotonicity{coord_suffix}'] = depth_monotonicity
                    else:
                        features[f'{finger}_joint_depth_monotonicity{coord_suffix}'] = 0.0
                    
                    # 关节深度平滑度（相邻关节深度差的方差）
                    joint_gaps = [valid_depths[i+1] - valid_depths[i] for i in range(len(valid_depths)-1)]
                    gap_smoothness = 1.0 / (1.0 + np.var(joint_gaps)) if joint_gaps else 0.0
                    features[f'{finger}_joint_depth_smoothness{coord_suffix}'] = gap_smoothness
                else:
                    features[f'{finger}_joint_depth_monotonicity{coord_suffix}'] = 0.0
                    features[f'{finger}_joint_depth_smoothness{coord_suffix}'] = 0.0
            
            # 4.2 跨手指关节深度对齐（同一关节层面的深度一致性）
            for joint in ['mcp', 'pip', 'dip']:
                joint_depths = []
                for finger in main_fingers:
                    depth = keypoints[self.main_fingers[finger][joint]][2]
                    if not np.isnan(depth):
                        joint_depths.append(depth)
                
                if len(joint_depths) >= 2:
                    # 同层关节深度方差（越小越对齐）
                    same_level_variance = np.var(joint_depths)
                    features[f'{joint}_cross_finger_alignment{coord_suffix}'] = 1.0 / (1.0 + same_level_variance)
                else:
                    features[f'{joint}_cross_finger_alignment{coord_suffix}'] = 0.0
            
            # 5. 特殊和弦深度模式检测
            
            if len(fingertip_depths) >= 3:
                # 5.1 C和弦模式：食指较浅，其他较深
                c_chord_pattern = (fingertip_depths[0] < np.mean(fingertip_depths[1:]) - 0.001)
                features[f'c_chord_depth_pattern{coord_suffix}'] = 1.0 if c_chord_pattern else 0.0
                
                # 5.2 G和弦模式：深度差异很大
                depth_variance_large = np.var(fingertip_depths) > 0.0001  # 阈值需要实验调整
                features[f'large_depth_variance_pattern{coord_suffix}'] = 1.0 if depth_variance_large else 0.0
                
                # 5.3 E和弦模式：中指无名指深度接近
                middle_ring_depth_similarity = abs(fingertip_depths[1] - fingertip_depths[2]) < 0.002
                features[f'middle_ring_depth_similarity{coord_suffix}'] = 1.0 if middle_ring_depth_similarity else 0.0
            else:
                features[f'c_chord_depth_pattern{coord_suffix}'] = 0.0
                features[f'large_depth_variance_pattern{coord_suffix}'] = 0.0
                features[f'middle_ring_depth_similarity{coord_suffix}'] = 0.0
            
            # 6. 深度变化率特征（动态特征，虽然这里是静态，但为扩展预留）
            
            # 手指深度梯度的绝对值总和
            total_depth_gradient = 0.0
            for joint in ['tip', 'dip', 'pip']:
                gradient1 = features.get(f'{joint}_index_middle_depth_gradient{coord_suffix}', 0.0)
                gradient2 = features.get(f'{joint}_middle_ring_depth_gradient{coord_suffix}', 0.0)
                total_depth_gradient += abs(gradient1) + abs(gradient2)
            features[f'total_depth_gradient_magnitude{coord_suffix}'] = total_depth_gradient
            
            # 深度复杂度评分（综合所有深度方差）
            depth_complexity = 0.0
            for joint in ['mcp', 'pip', 'dip', 'tip']:
                variance = features.get(f'three_finger_{joint}_depth_variance{coord_suffix}', 0.0)
                depth_complexity += variance
            features[f'overall_depth_complexity{coord_suffix}'] = depth_complexity

        except Exception as e:
            print(f"关节深度特征提取错误: {e}")
            # 返回默认值
            default_features = self._get_default_depth_features(coord_suffix)
            features.update(default_features)
        
        return features

    def extract_pinky_depth_features(self, keypoints_3d: np.ndarray, coord_suffix: str = "") -> Dict:
        """
        【NEW】小拇指深度特征 - 专门用于大横按和弦（B, F）的深度分析
        """
        features = {}
        keypoints = np.array(keypoints_3d)
        
        try:
            wrist_pos = keypoints[self.WRIST]
            pinky_joints = self.main_fingers['pinky']
            
            # 1. 小拇指各关节深度
            for joint in ['mcp', 'pip', 'dip', 'tip']:
                joint_pos = keypoints[pinky_joints[joint]]
                if not np.isnan(joint_pos[2]):
                    depth_to_wrist = joint_pos[2] - wrist_pos[2]
                    features[f'pinky_{joint}_depth_to_wrist{coord_suffix}'] = depth_to_wrist
                else:
                    features[f'pinky_{joint}_depth_to_wrist{coord_suffix}'] = 0.0
            
            # 2. 小拇指与主要三指的深度关系
            main_fingers = ['index', 'middle', 'ring']
            pinky_tip_depth = keypoints[pinky_joints['tip']][2]
            
            if not np.isnan(pinky_tip_depth):
                for finger in main_fingers:
                    other_tip_depth = keypoints[self.main_fingers[finger]['tip']][2]
                    if not np.isnan(other_tip_depth):
                        depth_diff = pinky_tip_depth - other_tip_depth
                        features[f'pinky_{finger}_depth_difference{coord_suffix}'] = depth_diff
                    else:
                        features[f'pinky_{finger}_depth_difference{coord_suffix}'] = 0.0
            else:
                for finger in main_fingers:
                    features[f'pinky_{finger}_depth_difference{coord_suffix}'] = 0.0
            
            # 3. 四指深度统计（包含小拇指）
            all_tip_depths = []
            for finger in ['index', 'middle', 'ring', 'pinky']:
                depth = keypoints[self.main_fingers[finger]['tip']][2]
                if not np.isnan(depth):
                    all_tip_depths.append(depth)
            
            if len(all_tip_depths) >= 3:
                features[f'four_finger_depth_variance{coord_suffix}'] = np.var(all_tip_depths)
                features[f'four_finger_depth_range{coord_suffix}'] = max(all_tip_depths) - min(all_tip_depths)
                
                # 4. 大横按深度模式检测
                # 四指深度一致性（大横按特征）
                depth_consistency = 1.0 / (1.0 + np.var(all_tip_depths))
                features[f'four_finger_depth_consistency{coord_suffix}'] = depth_consistency
            else:
                features[f'four_finger_depth_variance{coord_suffix}'] = 0.0
                features[f'four_finger_depth_range{coord_suffix}'] = 0.0
                features[f'four_finger_depth_consistency{coord_suffix}'] = 0.0
            
        except Exception as e:
            print(f"小拇指深度特征提取错误: {e}")
            # 返回默认值
            for joint in ['mcp', 'pip', 'dip', 'tip']:
                features[f'pinky_{joint}_depth_to_wrist{coord_suffix}'] = 0.0
            for finger in ['index', 'middle', 'ring']:
                features[f'pinky_{finger}_depth_difference{coord_suffix}'] = 0.0
            features[f'four_finger_depth_variance{coord_suffix}'] = 0.0
            features[f'four_finger_depth_range{coord_suffix}'] = 0.0
            features[f'four_finger_depth_consistency{coord_suffix}'] = 0.0
        
        return features

    def _get_default_depth_features(self, coord_suffix: str) -> Dict:
        """获取深度特征的默认值"""
        features = {}
        
        # 单个关节深度特征默认值
        for finger in ['index', 'middle', 'ring', 'pinky']:
            for joint in ['mcp', 'pip', 'dip', 'tip']:
                features[f'{finger}_{joint}_depth_to_wrist{coord_suffix}'] = 0.0
                features[f'{finger}_{joint}_absolute_depth{coord_suffix}'] = 0.0
        
        # 三指关节深度统计特征默认值
        for joint in ['mcp', 'pip', 'dip', 'tip']:
            features[f'three_finger_{joint}_depth_variance{coord_suffix}'] = 0.0
            features[f'three_finger_{joint}_depth_std{coord_suffix}'] = 0.0
            features[f'three_finger_{joint}_depth_range{coord_suffix}'] = 0.0
            features[f'{joint}_index_middle_depth_gradient{coord_suffix}'] = 0.0
            features[f'{joint}_middle_ring_depth_gradient{coord_suffix}'] = 0.0
            if joint in ['mcp', 'pip', 'dip']:
                features[f'{joint}_cross_finger_alignment{coord_suffix}'] = 0.0
        
        # 按弦模式特征默认值
        features[f'index_deepest_fingertip_score{coord_suffix}'] = 0.0
        features[f'index_depth_advantage{coord_suffix}'] = 0.0
        features[f'depth_order_consistency{coord_suffix}'] = 0.0
        features[f'depth_layering_uniformity{coord_suffix}'] = 0.0
        
        # 关节协调性特征默认值
        for finger in ['index', 'middle', 'ring']:
            features[f'{finger}_joint_depth_monotonicity{coord_suffix}'] = 0.0
            features[f'{finger}_joint_depth_smoothness{coord_suffix}'] = 0.0
        
        # 特殊和弦模式默认值
        features[f'c_chord_depth_pattern{coord_suffix}'] = 0.0
        features[f'large_depth_variance_pattern{coord_suffix}'] = 0.0
        features[f'middle_ring_depth_similarity{coord_suffix}'] = 0.0
        
        # 综合深度特征默认值
        features[f'total_depth_gradient_magnitude{coord_suffix}'] = 0.0
        features[f'overall_depth_complexity{coord_suffix}'] = 0.0
        
        return features

    def _get_default_finger_pair_features(self, finger1_name: str, finger2_name: str, coord_suffix: str) -> Dict:
        """
        返回手指对距离特征的默认值
        """
        features = {}
        
        # 基础距离特征
        features[f'{finger1_name}_{finger2_name}_tip_distance{coord_suffix}'] = 0.0
        
        # 多关节点距离
        joint_pairs = [('tip', 'tip'), ('dip', 'dip'), ('pip', 'pip'), ('mcp', 'mcp'), ('tip', 'mcp'), ('mcp', 'tip')]
        for joint1, joint2 in joint_pairs:
            features[f'{finger1_name}_{joint1}_{finger2_name}_{joint2}_distance{coord_suffix}'] = 0.0
        
        # 三维分量
        for axis in ['x', 'y', 'z']:
            features[f'{finger1_name}_{finger2_name}_{axis}_distance{coord_suffix}'] = 0.0
            features[f'{finger1_name}_{finger2_name}_relative_{axis}{coord_suffix}'] = 0.0
        
        # 角度和几何特征
        features[f'{finger1_name}_{finger2_name}_gap_angle{coord_suffix}'] = 0.0
        features[f'{finger1_name}_{finger2_name}_curvature_diff{coord_suffix}'] = 0.0
        
        # 与手腕相关特征
        features[f'{finger1_name}_{finger2_name}_wrist_distance_diff{coord_suffix}'] = 0.0
        features[f'{finger1_name}_{finger2_name}_wrist_distance_ratio{coord_suffix}'] = 1.0
        
        # 稳定性特征
        features[f'{finger1_name}_{finger2_name}_stability_variance{coord_suffix}'] = 0.0
        features[f'{finger1_name}_{finger2_name}_avg_midpoint_distance{coord_suffix}'] = 0.0
        
        # 三角形和比例特征（根据手指对动态生成）
        if finger1_name != 'middle' and finger2_name != 'middle':
            # 与中指的三角形
            features[f'{finger1_name}_middle_{finger2_name}_triangle_area{coord_suffix}'] = 0.0
            features[f'{finger1_name}_middle_{finger2_name}_triangle_perimeter{coord_suffix}'] = 0.0
            features[f'{finger1_name}_{finger2_name}_to_{finger1_name}_middle_ratio{coord_suffix}'] = 0.0
            features[f'{finger1_name}_{finger2_name}_to_middle_{finger2_name}_ratio{coord_suffix}'] = 0.0
        else:
            # 涉及中指的情况，使用其他手指
            third_finger = 'ring' if 'index' in [finger1_name, finger2_name] else 'index'
            features[f'{finger1_name}_{third_finger}_{finger2_name}_triangle_area{coord_suffix}'] = 0.0
            features[f'{finger1_name}_{third_finger}_{finger2_name}_triangle_perimeter{coord_suffix}'] = 0.0
            features[f'{finger1_name}_{finger2_name}_to_{finger1_name}_{third_finger}_ratio{coord_suffix}'] = 0.0
            features[f'{finger1_name}_{finger2_name}_to_{third_finger}_{finger2_name}_ratio{coord_suffix}'] = 0.0
        
        return features

    def extract_barre_detection_features(self, keypoints_3d: np.ndarray, coord_suffix: str = "") -> Dict:
        """
        提取一级分类器特征（大横按检测器）
        核心：食指伸直度和整体手指模式
        """
        features = {}
        keypoints = np.array(keypoints_3d)
        
        try:
            # 1. 食指形态特征 - 核心区分特征
            index_joints = self.main_fingers['index']
            
            # 食指PIP角度（最关键的大横按判断指标）
            index_pip_angle = self.calculate_angle_3d(
                keypoints[index_joints['mcp']], 
                keypoints[index_joints['pip']], 
                keypoints[index_joints['dip']]
            )
            features[f'index_pip_angle{coord_suffix}'] = index_pip_angle
            
            # 食指DIP角度
            index_dip_angle = self.calculate_angle_3d(
                keypoints[index_joints['pip']], 
                keypoints[index_joints['dip']], 
                keypoints[index_joints['tip']]
            )
            features[f'index_dip_angle{coord_suffix}'] = index_dip_angle
            
            # 食指伸直度综合评分
            # 大横按时食指角度通常在150-180度之间
            index_straightness = (index_pip_angle + index_dip_angle) / 360.0  # 归一化
            features[f'index_straightness_score{coord_suffix}'] = index_straightness
            
            # 2. 食指相对位置特征
            wrist_pos = keypoints[self.WRIST]
            index_tip_pos = keypoints[self.INDEX_TIP]
            middle_tip_pos = keypoints[self.MIDDLE_TIP]
            ring_tip_pos = keypoints[self.RING_TIP]
            
            # 食指相对于其他手指的高度
            index_to_middle_height = index_tip_pos[1] - middle_tip_pos[1]
            index_to_ring_height = index_tip_pos[1] - ring_tip_pos[1]
            features[f'index_relative_height{coord_suffix}'] = (index_to_middle_height + index_to_ring_height) / 2.0
            
            # 3. 整体手指模式特征
            # 手指张开的均匀性
            fingertip_positions = [
                keypoints[self.INDEX_TIP],
                keypoints[self.MIDDLE_TIP], 
                keypoints[self.RING_TIP]
            ]
            
            # 计算手指间距的方差（大横按时方差较小）
            distances = []
            for i in range(len(fingertip_positions)):
                for j in range(i+1, len(fingertip_positions)):
                    dist = np.linalg.norm(fingertip_positions[i] - fingertip_positions[j])
                    distances.append(dist)
            
            finger_spread_uniformity = 1.0 / (1.0 + np.var(distances)) if distances else 0.0
            features[f'finger_spread_uniformity{coord_suffix}'] = finger_spread_uniformity
            
            # 多手指高度方差（大横按时高度更一致）
            heights = [pos[1] for pos in fingertip_positions]
            height_variance = np.var(heights)
            features[f'multi_finger_height_variance{coord_suffix}'] = height_variance
            
            # 4. 手势整体特征
            # 手指聚集程度评分
            center_point = np.mean(fingertip_positions, axis=0)
            total_distance_to_center = sum(np.linalg.norm(pos - center_point) for pos in fingertip_positions)
            finger_clustering_score = 1.0 / (1.0 + total_distance_to_center)
            features[f'finger_clustering_score{coord_suffix}'] = finger_clustering_score
            
            # 手掌与手指夹角（估算手部弧度）
            palm_vector = keypoints[self.MIDDLE_MCP] - wrist_pos
            finger_vector = keypoints[self.MIDDLE_TIP] - keypoints[self.MIDDLE_MCP]
            palm_finger_angle = self.calculate_angle_3d(wrist_pos, keypoints[self.MIDDLE_MCP], keypoints[self.MIDDLE_TIP])
            features[f'palm_to_fingers_angle{coord_suffix}'] = palm_finger_angle
            
        except Exception as e:
            print(f"大横按检测特征提取错误: {e}")
            # 返回默认值
            default_features = {
                f'index_pip_angle{coord_suffix}': 0.0,
                f'index_dip_angle{coord_suffix}': 0.0,
                f'index_straightness_score{coord_suffix}': 0.0,
                f'index_relative_height{coord_suffix}': 0.0,
                f'finger_spread_uniformity{coord_suffix}': 0.0,
                f'multi_finger_height_variance{coord_suffix}': 0.0,
                f'finger_clustering_score{coord_suffix}': 0.0,
                f'palm_to_fingers_angle{coord_suffix}': 0.0
            }
            features.update(default_features)
        
        return features

    def extract_all_features(self, keypoints_3d: np.ndarray, chord_label: Optional[str] = None, 
                           keypoints_3d_normalized: Optional[np.ndarray] = None) -> Dict:
        """
        提取所有特征（新增分层分类特征 + 原有兼容特征）
        优先使用规整化数据，同时保持向后兼容性
        
        NEW: 现在包含专门的食指无名指距离特征
        """
        if len(keypoints_3d) != 21:
            raise ValueError(f"期望21个关键点，但得到{len(keypoints_3d)}个")
        
        all_features = {}
        
        # 确定使用哪组数据进行特征提取
        if keypoints_3d_normalized is not None and len(keypoints_3d_normalized) == 21:
            # 优先使用规整化数据
            primary_keypoints = keypoints_3d_normalized
            is_normalized = True
            print(f"使用规整化关键点数据进行特征提取")
        else:
            # 回退到原始数据
            primary_keypoints = keypoints_3d
            is_normalized = False
            print(f"使用原始关键点数据进行特征提取")
        
        coord_suffix = "_norm" if is_normalized else "_orig"
        
        # === 新增：分层分类特征 ===
        
        # 1. 一级分类器特征（大横按检测）
        barre_detection_features = self.extract_barre_detection_features(primary_keypoints, coord_suffix)
        all_features.update(barre_detection_features)
        
        # 2. 【NEW】所有手指对的距离特征
        all_finger_pair_features = self.extract_all_finger_pair_distance_features(primary_keypoints, coord_suffix)
        all_features.update(all_finger_pair_features)

        # 3. 【NEW】关节深度特征（核心新增：80个深度特征）
        joint_depth_features = self.extract_joint_depth_features(primary_keypoints, coord_suffix)
        all_features.update(joint_depth_features)

        # 4. 【NEW】小拇指深度特征（大横按专用）
        pinky_depth_features = self.extract_pinky_depth_features(primary_keypoints, coord_suffix)
        all_features.update(pinky_depth_features)

        # 5. 几何模糊性特征（回退机制）
        ambiguity_features = self.extract_geometric_ambiguity_features(primary_keypoints, coord_suffix)
        all_features.update(ambiguity_features)
        
        # 4. 提取所有子模型特征（不再根据和弦类型条件分支）
        # BF大横按和弦特征 - 所有样本都提取
        barre_chord_features = self.extract_barre_chord_features(primary_keypoints, coord_suffix, chord_label)
        all_features.update(barre_chord_features)

        # ACDEG普通和弦特征 - 所有样本都提取  
        normal_chord_features = self.extract_normal_chord_features(primary_keypoints, coord_suffix, chord_label)
        all_features.update(normal_chord_features)
        
        # === 保持向后兼容：原有特征 ===
        
        # === 保持向后兼容：原有特征 ===

        # 7. 原有指尖位置特征
        position_features = self.extract_fingertip_position_features(primary_keypoints, chord_label, is_normalized)
        all_features.update(position_features)

        # 8. 原有手指角度特征
        angle_features = self.extract_finger_angle_features(primary_keypoints, chord_label, is_normalized)
        all_features.update(angle_features)

        # === 和弦组信息 ===
        
        # 添加和弦组信息
        if chord_label:
            # 原有逻辑保持不变
            if chord_label in self.chord_groups['three_finger']:
                all_features['chord_group'] = 0
                all_features['uses_pinky'] = 0
            elif chord_label in self.chord_groups['four_finger']:
                all_features['chord_group'] = 1
                all_features['uses_pinky'] = 1
            else:
                all_features['chord_group'] = -1
                all_features['uses_pinky'] = 0
        else:
            # 智能推断（基于小指特征）
            pinky_features = [k for k in all_features.keys() if 'pinky' in k]

            if pinky_features:
                # 检查小指是否活跃
                active_count = 0
                total_count = 0

                for key in pinky_features:
                    value = all_features[key]
                    if 'angle' in key and 20 <= value <= 160:
                        active_count += 1
                    elif ('distance' in key or 'height' in key) and abs(value) > 0.001:
                        active_count += 1
                    total_count += 1

                uses_pinky = 1 if (active_count / total_count) > 0.5 else 0
            else:
                uses_pinky = 0

            all_features['uses_pinky'] = uses_pinky
            all_features['chord_group'] = 1 if uses_pinky == 1 else 0
        
        # 添加坐标系标识
        all_features['coordinate_system'] = 'normalized' if is_normalized else 'original'
        
        # NaN值处理
        for key, value in all_features.items():
            if isinstance(value, (int, float)) and (np.isnan(value) or np.isinf(value)):
                all_features[key] = 0.0
        
        return all_features

    # ===== 以下是原有的方法，保持不变 =====
    
    def extract_geometric_ambiguity_features(self, keypoints_3d: np.ndarray, coord_suffix: str = "") -> Dict:
        """
        提取几何模糊性特征（回退机制）
        用于检测不确定或过渡状态的手势
        """
        features = {}
        keypoints = np.array(keypoints_3d)
        
        try:
            # 1. 手指位置模糊性评分
            main_fingertips = [
                keypoints[self.INDEX_TIP],
                keypoints[self.MIDDLE_TIP],
                keypoints[self.RING_TIP]
            ]
            
            # 检查手指是否过于聚集（可能的检测错误）
            center = np.mean(main_fingertips, axis=0)
            distances_to_center = [np.linalg.norm(tip - center) for tip in main_fingertips]
            clustering_score = np.mean(distances_to_center)
            
            # 转换为模糊性评分（距离越小越模糊）
            position_ambiguity = 1.0 / (1.0 + clustering_score * 10)
            features[f'finger_position_ambiguity_score{coord_suffix}'] = position_ambiguity
            
            # 2. 过渡手势似然度
            # 基于关节角度的异常检测
            angle_anomalies = 0
            total_angles = 0
            
            for finger_name in ['index', 'middle', 'ring']:
                finger_joints = self.main_fingers[finger_name]
                pip_angle = self.calculate_angle_3d(
                    keypoints[finger_joints['mcp']], 
                    keypoints[finger_joints['pip']], 
                    keypoints[finger_joints['dip']]
                )
                dip_angle = self.calculate_angle_3d(
                    keypoints[finger_joints['pip']], 
                    keypoints[finger_joints['dip']], 
                    keypoints[finger_joints['tip']]
                )
                
                # 检查角度是否在合理范围内（30-170度）
                if not (30 <= pip_angle <= 170):
                    angle_anomalies += 1
                if not (30 <= dip_angle <= 170):
                    angle_anomalies += 1
                total_angles += 2
            
            transition_likelihood = angle_anomalies / max(1, total_angles)
            features[f'transition_gesture_likelihood{coord_suffix}'] = transition_likelihood
            
            # 3. 不完整手势指标
            # 基于关键点的异常检测
            wrist_pos = keypoints[self.WRIST]
            incomplete_indicators = 0
            
            # 检查手指是否过于接近手腕（可能的检测错误）
            for fingertip in main_fingertips:
                distance_to_wrist = np.linalg.norm(fingertip - wrist_pos)
                if distance_to_wrist < 0.05:  # 5cm
                    incomplete_indicators += 1
            
            # 检查手指是否重叠（不合理的几何关系）
            for i in range(len(main_fingertips)):
                for j in range(i+1, len(main_fingertips)):
                    distance = np.linalg.norm(main_fingertips[i] - main_fingertips[j])
                    if distance < 0.015:  # 1.5cm
                        incomplete_indicators += 1
            
            incomplete_score = min(1.0, incomplete_indicators / 6.0)  # 归一化
            features[f'incomplete_gesture_indicators{coord_suffix}'] = incomplete_score
            
            # 4. 手势稳定性
            # 基于关节角度的标准化程度
            all_angles = []
            for finger_name in ['index', 'middle', 'ring']:
                finger_joints = self.main_fingers[finger_name]
                pip_angle = self.calculate_angle_3d(
                    keypoints[finger_joints['mcp']], 
                    keypoints[finger_joints['pip']], 
                    keypoints[finger_joints['dip']]
                )
                dip_angle = self.calculate_angle_3d(
                    keypoints[finger_joints['pip']], 
                    keypoints[finger_joints['dip']], 
                    keypoints[finger_joints['tip']]
                )
                all_angles.extend([pip_angle, dip_angle])
            
            # 角度分布的标准差（越小越稳定）
            angle_std = np.std(all_angles)
            gesture_stability = 1.0 / (1.0 + angle_std / 30.0)  # 归一化
            features[f'gesture_stability_score{coord_suffix}'] = gesture_stability
            
        except Exception as e:
            print(f"几何模糊性特征提取错误: {e}")
            # 返回默认值
            default_features = {
                f'finger_position_ambiguity_score{coord_suffix}': 0.0,
                f'transition_gesture_likelihood{coord_suffix}': 0.0,
                f'incomplete_gesture_indicators{coord_suffix}': 0.0,
                f'gesture_stability_score{coord_suffix}': 0.0
            }
            features.update(default_features)
        
        return features

    def extract_barre_chord_features(self, keypoints_3d: np.ndarray, coord_suffix: str = "", chord_label: Optional[str] = None) -> Dict:
        """
        提取BF子模型特征（大横按和弦：B和F）
        关注小指激活度、横按对齐度等
        """
        features = {}
        keypoints = np.array(keypoints_3d)
        
        try:
            # 1. 小指激活度分析
            pinky_joints = self.main_fingers['pinky']
            
            # 小指关节角度
            pinky_pip_angle = self.calculate_angle_3d(
                keypoints[pinky_joints['mcp']], 
                keypoints[pinky_joints['pip']], 
                keypoints[pinky_joints['dip']]
            )
            pinky_dip_angle = self.calculate_angle_3d(
                keypoints[pinky_joints['pip']], 
                keypoints[pinky_joints['dip']], 
                keypoints[pinky_joints['tip']]
            )
            
            # 小指激活度评分（基于弯曲程度）
            pinky_activation = (360 - pinky_pip_angle - pinky_dip_angle) / 360.0
            features[f'pinky_activation_score{coord_suffix}'] = pinky_activation
            
            # 2. 横按手指对齐度
            # 食指、中指、无名指、小指的高度一致性
            fingertip_heights = [
                keypoints[self.INDEX_TIP][1],
                keypoints[self.MIDDLE_TIP][1],
                keypoints[self.RING_TIP][1],
                keypoints[self.PINKY_TIP][1]
            ]
            
            height_variance = np.var(fingertip_heights)
            barre_alignment_score = 1.0 / (1.0 + height_variance * 100)  # 归一化
            features[f'barre_finger_alignment_score{coord_suffix}'] = barre_alignment_score
            
            # 3. 食指小指协作度
            index_tip = keypoints[self.INDEX_TIP]
            pinky_tip = keypoints[self.PINKY_TIP]
            
            # 食指小指距离
            index_pinky_distance = np.linalg.norm(index_tip - pinky_tip)
            features[f'index_pinky_distance{coord_suffix}'] = index_pinky_distance
            
            # 食指小指高度差
            index_pinky_height_diff = abs(index_tip[1] - pinky_tip[1])
            features[f'index_pinky_height_diff{coord_suffix}'] = index_pinky_height_diff
            
            # 协作度评分（高度差越小、距离适中越好）
            cooperation_score = 1.0 / (1.0 + index_pinky_height_diff * 50) * (1.0 / (1.0 + abs(index_pinky_distance - 0.08) * 20))
            features[f'index_pinky_cooperation_score{coord_suffix}'] = cooperation_score
            
            # 4. 四指展开模式
            all_fingertips = [
                keypoints[self.INDEX_TIP],
                keypoints[self.MIDDLE_TIP],
                keypoints[self.RING_TIP],
                keypoints[self.PINKY_TIP]
            ]
            
            # 四指跨度
            finger_span = np.linalg.norm(all_fingertips[0] - all_fingertips[-1])
            features[f'four_finger_span{coord_suffix}'] = finger_span
            
            # 四指中心点
            center_point = np.mean(all_fingertips, axis=0)
            center_to_wrist = np.linalg.norm(center_point - keypoints[self.WRIST])
            features[f'four_finger_center_to_wrist{coord_suffix}'] = center_to_wrist
            
        except Exception as e:
            print(f"大横按和弦特征提取错误: {e}")
            # 确保所有特征都有值，即使是默认值
            pass
        
        return features

    def extract_normal_chord_features(self, keypoints_3d: np.ndarray, coord_suffix: str = "", chord_label: Optional[str] = None) -> Dict:
        """
        提取ACDEG子模型特征（普通和弦：A, C, D, E, G）
        关注三指协作、按弦位置模式等
        """
        features = {}
        keypoints = np.array(keypoints_3d)
        
        try:
            # 1. 三指三角形特征
            three_fingertips = [
                keypoints[self.INDEX_TIP],
                keypoints[self.MIDDLE_TIP],
                keypoints[self.RING_TIP]
            ]
            
            # 三角形面积
            triangle_area = 0.5 * np.linalg.norm(np.cross(
                three_fingertips[1] - three_fingertips[0], 
                three_fingertips[2] - three_fingertips[0]
            ))
            features[f'three_finger_triangle_area{coord_suffix}'] = triangle_area
            
            # 三角形周长
            side1 = np.linalg.norm(three_fingertips[0] - three_fingertips[1])
            side2 = np.linalg.norm(three_fingertips[1] - three_fingertips[2])
            side3 = np.linalg.norm(three_fingertips[2] - three_fingertips[0])
            perimeter = side1 + side2 + side3
            features[f'three_finger_triangle_perimeter{coord_suffix}'] = perimeter
            
            # 指尖高度序列模式
            heights = [pos[1] for pos in three_fingertips]
            height_sequence = np.array(heights)
            
            # 高度序列的标准差（反映高低起伏）
            features[f'finger_tip_height_sequence_std{coord_suffix}'] = np.std(height_sequence)
            
            # 高度序列的最大最小差
            features[f'finger_tip_height_range{coord_suffix}'] = np.max(height_sequence) - np.min(height_sequence)
            
            # 2. 相邻手指间隙特征
            index_middle_gap = np.linalg.norm(three_fingertips[0] - three_fingertips[1])
            middle_ring_gap = np.linalg.norm(three_fingertips[1] - three_fingertips[2])
            
            features[f'index_middle_gap{coord_suffix}'] = index_middle_gap
            features[f'middle_ring_gap{coord_suffix}'] = middle_ring_gap
            
            # 间隙比例（不同和弦有不同的间隙模式）
            gap_ratio = index_middle_gap / (middle_ring_gap + 1e-6)  # 避免除零
            features[f'adjacent_finger_gap_ratio{coord_suffix}'] = gap_ratio
            
            # 3. 按弦位置编码特征
            wrist_pos = keypoints[self.WRIST]
            
            # 各手指相对于手腕的X坐标（品格位置）
            for i, finger_name in enumerate(['index', 'middle', 'ring']):
                finger_pos = three_fingertips[i]
                relative_x = finger_pos[0] - wrist_pos[0]
                features[f'{finger_name}_fret_position_x{coord_suffix}'] = relative_x
            
            # 手指在Y轴上的分布模式（弦选择）
            for i, finger_name in enumerate(['index', 'middle', 'ring']):
                finger_pos = three_fingertips[i]
                relative_y = finger_pos[1] - wrist_pos[1]
                features[f'{finger_name}_string_position_y{coord_suffix}'] = relative_y
            
            # 4. 三指弯曲特征
            finger_curvatures = []
            for finger_name in ['index', 'middle', 'ring']:
                finger_joints = self.main_fingers[finger_name]
                pip_angle = self.calculate_angle_3d(
                    keypoints[finger_joints['mcp']], 
                    keypoints[finger_joints['pip']], 
                    keypoints[finger_joints['dip']]
                )
                dip_angle = self.calculate_angle_3d(
                    keypoints[finger_joints['pip']], 
                    keypoints[finger_joints['dip']], 
                    keypoints[finger_joints['tip']]
                )
                # 弯曲程度 = (180 - 平均角度) / 180
                curvature = (360 - pip_angle - dip_angle) / 360.0
                finger_curvatures.append(curvature)
                features[f'{finger_name}_curvature_score{coord_suffix}'] = curvature
            
            # 三指弯曲一致性
            curvature_std = np.std(finger_curvatures)
            features[f'three_finger_curvature_consistency{coord_suffix}'] = 1.0 / (1.0 + curvature_std)
            
            # 5. 和弦形状特征
            # 手指展开度
            finger_spread = np.linalg.norm(three_fingertips[0] - three_fingertips[2])  # 食指到无名指距离
            features[f'three_finger_spread{coord_suffix}'] = finger_spread
            
            # 手指紧凑度
            center = np.mean(three_fingertips, axis=0)
            compactness = np.mean([np.linalg.norm(tip - center) for tip in three_fingertips])
            features[f'three_finger_compactness{coord_suffix}'] = compactness
            
        except Exception as e:
            print(f"普通和弦特征提取错误: {e}")
            # 确保所有特征都有值，即使是默认值
            pass
        
        return features

    def extract_fingertip_position_features(self, keypoints_3d: np.ndarray, chord_label: Optional[str] = None, is_normalized: bool = False) -> Dict:
        """
        提取指尖位置关系特征（修复版本 - 所有手指都分析）
        """
        features = {}
        keypoints = np.array(keypoints_3d)
        
        # 【关键修复】所有样本都分析全部手指（包括小拇指）
        fingers_to_analyze = ['index', 'middle', 'ring', 'pinky']
        
        # 添加坐标系标识
        coord_suffix = "_norm" if is_normalized else "_orig"
        
        try:
            # 1. 指尖坐标提取
            fingertip_positions = {}
            for finger in fingers_to_analyze:
                tip_idx = self.main_fingers[finger]['tip']
                fingertip_positions[finger] = keypoints[tip_idx]
            
            # 2. 指尖高度特征（Y坐标，关键的按弦位置信息）
            for finger in fingers_to_analyze:
                height = fingertip_positions[finger][1]
                if not np.isnan(height):
                    features[f'{finger}_tip_height{coord_suffix}'] = height
                else:
                    features[f'{finger}_tip_height{coord_suffix}'] = 0.0
            
            # 3. 指尖高度梯度（相邻手指高度差，反映按弦模式）
            height_gradient_pairs = [
                ('index', 'middle'),
                ('middle', 'ring'),
                ('ring', 'pinky')  # 【修复】现在总是包含小拇指
            ]
            
            for finger1, finger2 in height_gradient_pairs:
                try:
                    height_diff = fingertip_positions[finger2][1] - fingertip_positions[finger1][1]
                    if not np.isnan(height_diff):
                        features[f'{finger1}_{finger2}_height_gradient{coord_suffix}'] = height_diff
                    else:
                        features[f'{finger1}_{finger2}_height_gradient{coord_suffix}'] = 0.0
                except:
                    features[f'{finger1}_{finger2}_height_gradient{coord_suffix}'] = 0.0
            
            # 4. 指尖之间的距离特征
            distance_pairs = [
                ('index', 'middle'),
                ('middle', 'ring'),
                ('index', 'ring'),  # 跨指距离
                ('ring', 'pinky'),   # 【修复】现在总是包含
                ('middle', 'pinky'), # 跨指距离
                ('index', 'pinky')   # 最大跨指距离
            ]
            
            for finger1, finger2 in distance_pairs:
                try:
                    distance = np.linalg.norm(fingertip_positions[finger1] - fingertip_positions[finger2])
                    if not np.isnan(distance):
                        features[f'{finger1}_{finger2}_tip_distance{coord_suffix}'] = distance
                    else:
                        features[f'{finger1}_{finger2}_tip_distance{coord_suffix}'] = 0.0
                except:
                    features[f'{finger1}_{finger2}_tip_distance{coord_suffix}'] = 0.0
            
            # 5. 指尖相对于手腕的位置关系
            wrist_position = keypoints[self.WRIST]
            for finger in fingers_to_analyze:
                try:
                    relative_pos = fingertip_positions[finger] - wrist_position
                    if not any(np.isnan(relative_pos)):
                        features[f'{finger}_tip_to_wrist_x{coord_suffix}'] = relative_pos[0]
                        features[f'{finger}_tip_to_wrist_y{coord_suffix}'] = relative_pos[1]
                        features[f'{finger}_tip_to_wrist_z{coord_suffix}'] = relative_pos[2]
                        features[f'{finger}_tip_to_wrist_distance{coord_suffix}'] = np.linalg.norm(relative_pos)
                    else:
                        features[f'{finger}_tip_to_wrist_x{coord_suffix}'] = 0.0
                        features[f'{finger}_tip_to_wrist_y{coord_suffix}'] = 0.0
                        features[f'{finger}_tip_to_wrist_z{coord_suffix}'] = 0.0
                        features[f'{finger}_tip_to_wrist_distance{coord_suffix}'] = 0.0
                except:
                    features[f'{finger}_tip_to_wrist_x{coord_suffix}'] = 0.0
                    features[f'{finger}_tip_to_wrist_y{coord_suffix}'] = 0.0
                    features[f'{finger}_tip_to_wrist_z{coord_suffix}'] = 0.0
                    features[f'{finger}_tip_to_wrist_distance{coord_suffix}'] = 0.0
                    
        except Exception as e:
            print(f"指尖位置特征提取错误: {e}")
            features = self._get_default_position_features(fingers_to_analyze, coord_suffix)
        
        return features

    def extract_finger_angle_features(self, keypoints_3d: np.ndarray, chord_label: Optional[str] = None, is_normalized: bool = False) -> Dict:
        """
        提取手指角度特征（修复版本 - 所有手指都分析）
        """
        features = {}
        keypoints = np.array(keypoints_3d)
        
        # 【关键修复】所有样本都分析全部手指（包括小拇指）
        fingers_to_analyze = ['index', 'middle', 'ring', 'pinky']
        
        # 添加坐标系标识
        coord_suffix = "_norm" if is_normalized else "_orig"
        
        try:
            # 1. 关键关节角度（PIP和DIP，反映手指弯曲程度）
            for finger in fingers_to_analyze:
                finger_joints = self.main_fingers[finger]
                
                # PIP关节角度（近端指间关节）
                pip_angle = self.calculate_angle_3d(
                    keypoints[finger_joints['mcp']], 
                    keypoints[finger_joints['pip']], 
                    keypoints[finger_joints['dip']]
                )
                features[f'{finger}_pip_angle{coord_suffix}'] = pip_angle
                
                # DIP关节角度（远端指间关节）
                dip_angle = self.calculate_angle_3d(
                    keypoints[finger_joints['pip']], 
                    keypoints[finger_joints['dip']], 
                    keypoints[finger_joints['tip']]
                )
                features[f'{finger}_dip_angle{coord_suffix}'] = dip_angle
                
                # MCP关节角度（掌指关节，相对于手腕）
                mcp_angle = self.calculate_angle_3d(
                    keypoints[self.WRIST], 
                    keypoints[finger_joints['mcp']], 
                    keypoints[finger_joints['pip']]
                )
                features[f'{finger}_mcp_angle{coord_suffix}'] = mcp_angle
            
            # 2. 相邻手指夹角（反映手指张开程度）
            finger_gap_pairs = [
                ('index', 'middle'),
                ('middle', 'ring')
            ]
            if 'pinky' in fingers_to_analyze:
                finger_gap_pairs.append(('ring', 'pinky'))
            
            for finger1, finger2 in finger_gap_pairs:
                gap_angle = self.calculate_finger_gap_angle(
                    keypoints[self.main_fingers[finger1]['tip']], 
                    keypoints[self.main_fingers[finger1]['mcp']],
                    keypoints[self.main_fingers[finger2]['tip']], 
                    keypoints[self.main_fingers[finger2]['mcp']]
                )
                features[f'{finger1}_{finger2}_gap_angle{coord_suffix}'] = gap_angle
            
            # 3. 整体手指弯曲度统计
            all_pip_angles = [features[f'{finger}_pip_angle{coord_suffix}'] for finger in fingers_to_analyze]
            all_dip_angles = [features[f'{finger}_dip_angle{coord_suffix}'] for finger in fingers_to_analyze]
            
            features[f'average_pip_angle{coord_suffix}'] = np.mean(all_pip_angles)
            features[f'pip_angle_std{coord_suffix}'] = np.std(all_pip_angles)
            features[f'average_dip_angle{coord_suffix}'] = np.mean(all_dip_angles)
            features[f'dip_angle_std{coord_suffix}'] = np.std(all_dip_angles)
            
        except Exception as e:
            print(f"手指角度特征提取错误: {e}")
            features = self._get_default_angle_features(fingers_to_analyze, coord_suffix)
        
        return features

    def _get_default_position_features(self, fingers_to_analyze: List[str], coord_suffix: str) -> Dict:
        """返回位置特征的默认值"""
        features = {}
        for finger in fingers_to_analyze:
            features[f'{finger}_tip_height{coord_suffix}'] = 0.0
            features[f'{finger}_tip_to_wrist_x{coord_suffix}'] = 0.0
            features[f'{finger}_tip_to_wrist_y{coord_suffix}'] = 0.0
            features[f'{finger}_tip_to_wrist_z{coord_suffix}'] = 0.0
            features[f'{finger}_tip_to_wrist_distance{coord_suffix}'] = 0.0
        
        # 距离特征
        distance_pairs = [
            ('index', 'middle'), ('middle', 'ring'), ('index', 'ring'),
            ('ring', 'pinky'), ('middle', 'pinky'), ('index', 'pinky')
        ]
        for finger1, finger2 in distance_pairs:
            if finger1 in fingers_to_analyze and finger2 in fingers_to_analyze:
                features[f'{finger1}_{finger2}_tip_distance{coord_suffix}'] = 0.0
                features[f'{finger1}_{finger2}_height_gradient{coord_suffix}'] = 0.0
        
        return features

    def _get_default_angle_features(self, fingers_to_analyze: List[str], coord_suffix: str) -> Dict:
        """返回角度特征的默认值"""
        features = {}
        for finger in fingers_to_analyze:
            features[f'{finger}_pip_angle{coord_suffix}'] = 90.0
            features[f'{finger}_dip_angle{coord_suffix}'] = 90.0
            features[f'{finger}_mcp_angle{coord_suffix}'] = 90.0
        
        # 间隙角度
        gap_pairs = [('index', 'middle'), ('middle', 'ring'), ('ring', 'pinky')]
        for finger1, finger2 in gap_pairs:
            if finger1 in fingers_to_analyze and finger2 in fingers_to_analyze:
                features[f'{finger1}_{finger2}_gap_angle{coord_suffix}'] = 30.0
        
        # 统计特征
        features[f'average_pip_angle{coord_suffix}'] = 90.0
        features[f'pip_angle_std{coord_suffix}'] = 0.0
        features[f'average_dip_angle{coord_suffix}'] = 90.0
        features[f'dip_angle_std{coord_suffix}'] = 0.0
        
        return features

    # ===== 以下是数据处理方法，保持不变 =====
    
    def process_json_file(self, json_path: str) -> List[Dict]:
        """
        处理单个JSON文件，提取所有样本的特征
        """
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            results = []
            print(f"处理文件: {os.path.basename(json_path)}")

            for sample_name, sample_data in data.items():
                # 检查原始关键点数据
                keypoints_3d = sample_data.get('keypoints_3d')
                if keypoints_3d is None or len(keypoints_3d) != 21:
                    print(f"  跳过样本 {sample_name}：原始关键点数据无效")
                    continue

                # 尝试获取规整化关键点（新增）
                keypoints_3d_normalized = sample_data.get('keypoints_3d_normalized')
                if keypoints_3d_normalized is not None and len(keypoints_3d_normalized) != 21:
                    print(f"  警告：样本 {sample_name} 规整化关键点数据无效，将使用原始数据")
                    keypoints_3d_normalized = None

                # 从文件名推断和弦标签
                base_filename = os.path.basename(json_path).replace('.json', '')
                chord_label = base_filename.split('_')[0] if '_' in base_filename else base_filename

                try:
                    # 提取所有特征（自动选择最佳数据源）
                    features = self.extract_all_features(keypoints_3d, chord_label, keypoints_3d_normalized)
                    
                    # 构建结果
                    result = {
                        'sample_id': f"{base_filename}_{sample_name}",
                        'json_file': os.path.basename(json_path),
                        'original_sample_name': sample_name,
                        'chord_label': chord_label,
                        'detection_confidence': sample_data.get('detection_confidence', 0.0),
                        'detection_method': sample_data.get('detection_method', 'HandDGP'),
                        **features
                    }
                    
                    results.append(result)
                    coordinate_system = features.get('coordinate_system', 'unknown')
                    print(f"  ✓ 成功处理样本 {sample_name} (坐标系: {coordinate_system})")
                    
                except Exception as e:
                    print(f"  ✗ 处理样本 {sample_name} 失败: {e}")
                    continue

            return results

        except Exception as e:
            print(f"处理文件 {json_path} 时出错: {e}")
            return []

    def process_dataset(self, input_dir: str, output_csv_path: str) -> Optional[pd.DataFrame]:
        """
        批量处理整个数据集
        """
        input_path = Path(input_dir)
        all_features = []

        print(f"在目录 {input_path} 中寻找和弦文件...")
        
        # 寻找所有JSON文件
        json_files = list(input_path.glob('*.json'))
        if not json_files:
            print(f"在 {input_path} 中未找到JSON文件")
            return None

        # 处理每个JSON文件
        for json_file in json_files:
            print(f"\n处理文件: {json_file.name}")
            file_features = self.process_json_file(str(json_file))
            all_features.extend(file_features)

        if not all_features:
            print("未提取到任何特征数据")
            return None

        # 创建DataFrame
        print(f"\n创建特征DataFrame，共 {len(all_features)} 个样本...")
        df = pd.DataFrame(all_features)

        # 保存到CSV
        df.to_csv(output_csv_path, index=False)
        print(f"特征数据已保存到: {output_csv_path}")
        print(f"特征维度: {df.shape}")
        print(f"和弦类别: {sorted(df['chord_label'].unique())}")

        return df

    def create_training_data(self, csv_path: str, output_dir: str, test_ratio: float = 0.2, random_state: int = 42):
        """
        创建机器学习训练数据
        """
        # 读取特征数据
        df = pd.read_csv(csv_path)
        
        # 准备特征和标签
        feature_columns = [col for col in df.columns if col not in [
            'sample_id', 'json_file', 'original_sample_name', 'chord_label', 
            'detection_confidence', 'detection_method', 'coordinate_system'
        ]]
        
        X = df[feature_columns].values
        y = df['chord_label'].values
        
        # 划分训练测试集
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_ratio, random_state=random_state,
            stratify=y
        )

        print(f"\n" + "="*60)
        print("🚀 吉他和弦分层分类训练数据创建完成")
        print("="*60)
        print(f"训练集样本数: {len(X_train)}")
        print(f"测试集样本数: {len(X_test)}")
        print(f"特征维度: {X.shape[1]}")
        print(f"和弦类别: {sorted(list(set(y)))}")

        # 坐标系使用统计
        if 'coordinate_system' in df.columns:
            coord_counts = df['coordinate_system'].value_counts()
            print(f"\n🔍 数据来源统计:")
            for coord_system, count in coord_counts.items():
                percentage = count / len(df) * 100
                print(f"   {coord_system} 坐标系: {count} 个样本 ({percentage:.1f}%)")

        # 分层分类特征组成分析
        print(f"\n🎯 分层分类特征组成分析:")
        
        # 检测特征命名模式
        norm_features = [col for col in feature_columns if col.endswith('_norm')]
        orig_features = [col for col in feature_columns if col.endswith('_orig')]
        general_features = [col for col in feature_columns if not col.endswith('_norm') and not col.endswith('_orig')]
        
        if norm_features:
            barre_detection = [f for f in norm_features if any(x in f for x in 
                              ['index_pip_angle', 'index_straightness', 'finger_spread_uniformity'])]
            index_ring_features = [f for f in norm_features if 'index_ring' in f]
            index_middle_features = [f for f in norm_features if 'index_middle' in f and 'ring' not in f]
            middle_ring_features = [f for f in norm_features if 'middle_ring' in f and 'index' not in f]
            bf_submodel = [f for f in norm_features if any(x in f for x in 
                          ['pinky_activation', 'barre_finger_alignment'])]
            normal_submodel = [f for f in norm_features if any(x in f for x in 
                              ['three_finger_triangle', 'finger_tip_height_sequence'])]
            ambiguity = [f for f in norm_features if any(x in f for x in 
                        ['ambiguity', 'transition_gesture', 'gesture_stability'])]
            all_finger_pair_features = index_ring_features + index_middle_features + middle_ring_features
            legacy = [f for f in norm_features if any(x in f for x in 
                     ['tip_height', 'height_gradient', 'tip_distance']) and f not in normal_submodel and f not in all_finger_pair_features]
            
            print(f"   📊 规整化坐标特征:")
            print(f"     一级分类器 (大横按检测): {len(barre_detection)} 个")
            print(f"     【NEW】手指对距离特征: {len(all_finger_pair_features)} 个")
            print(f"       ├─ 食指-无名指: {len(index_ring_features)} 个")
            print(f"       ├─ 食指-中指: {len(index_middle_features)} 个") 
            print(f"       └─ 中指-无名指: {len(middle_ring_features)} 个")
            print(f"     BF子模型 (大横按细分): {len(bf_submodel)} 个")
            print(f"     ACDEG子模型 (普通和弦): {len(normal_submodel)} 个")
            print(f"     几何模糊性 (回退机制): {len(ambiguity)} 个")
            print(f"     兼容性特征: {len(legacy)} 个")
        
        if orig_features:
            print(f"   📊 原始坐标特征: {len(orig_features)} 个")
        
        if general_features:
            print(f"   📊 通用特征: {len(general_features)} 个")

        # 保存numpy格式
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        training_data_file = output_path / 'guitar_chord_hierarchical_training_data.npz'
        
        # 构建特征元数据
        feature_metadata = {
            'all_features': feature_columns,
            'normalized_features': norm_features,
            'original_features': orig_features,
            'general_features': general_features,
            'barre_detection_features': [f for f in feature_columns if any(x in f for x in 
                                        ['index_pip_angle', 'index_straightness', 'finger_spread_uniformity', 'multi_finger_height_variance'])],
            'finger_pair_distance_features': [f for f in feature_columns if any(pair in f for pair in ['index_middle', 'middle_ring', 'index_ring'])],
            'joint_depth_features': [f for f in feature_columns if 'depth' in f],  # 【NEW】
            'bf_submodel_features': [f for f in feature_columns if any(x in f for x in 
                                    ['pinky_activation', 'barre_finger_alignment', 'index_pinky_cooperation'])],
            'normal_submodel_features': [f for f in feature_columns if any(x in f for x in 
                                        ['three_finger_triangle', 'finger_tip_height_sequence', 'adjacent_finger_gap'])],
            'ambiguity_features': [f for f in feature_columns if any(x in f for x in 
                                ['ambiguity', 'transition_gesture', 'incomplete_gesture', 'gesture_stability'])]
        }
        
        np.savez(training_data_file,
                 X_train=X_train, X_test=X_test,
                 y_train=y_train, y_test=y_test,
                 feature_names=feature_columns,
                 feature_metadata=feature_metadata)

        return X_train, X_test, y_train, y_test, feature_columns, str(training_data_file)


def main():
    """
    主函数 - 专门针对吉他和弦识别的分层分类特征提取
    【NEW】现在包含增强的食指无名指距离特征
    """
    # 创建特征提取器
    extractor = ChordFeatureExtractor()

    # 设置路径
    input_directory = "results/preprocessing_result/mediapipe_keypoint_results/keypoint_results"
    output_dir = "results/preprocessing_result/chord_features_hierarchical_results_mediapipe"
    output_csv = os.path.join(output_dir, "guitar_chord_hierarchical_features_mediapipe.csv")

    print("🎸 吉他和弦识别分层分类特征提取器 - 增强版")
    print("="*60)
    print("🎯 核心创新:")
    print("   ├── 分层分类架构: 一级分类器 → 子模型分类")
    print("   ├── 大横按检测: 食指伸直度 + 整体手指模式")
    print("   ├── 【NEW】全面手指对距离特征: 食指-中指、中指-无名指、食指-无名指")
    print("   ├── 【NEW】多维度空间关系分析: 多关节点距离 + 三维分量 + 几何形态")
    print("   ├── BF子模型: 小拇指特征 + 横按对齐度")
    print("   ├── ACDEG子模型: 三指协作 + 按弦位置模式")
    print("   └── 回退机制: 几何模糊性检测")
    print()
    print("🚀 技术特性:")
    print("   ├── 优先使用规整化关键点数据")
    print("   ├── 向后兼容原始关键点数据")
    print("   ├── 智能坐标系检测和标识")
    print("   └── 保持原有API接口不变")
    print()
    print("🔋 和弦分组: A,C,D,E,G (三指) | B,F (四指大横按)")
    print("🚫 已移除: 大拇指相关特征")
    print("="*60)
    print("📁 输入目录:", input_directory)
    print("📁 输出目录:", output_dir)
    print("📄 输出文件:", output_csv)
    print("="*60)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ 输出目录已创建: {output_dir}")

    # 批量处理数据集
    print("\n开始提取吉他和弦分层分类特征...")
    df = extractor.process_dataset(input_directory, output_csv)

    if df is not None:
        # 创建训练数据
        print("\n创建机器学习训练数据...")
        X_train, X_test, y_train, y_test, feature_names, training_data_file = extractor.create_training_data(
            output_csv, output_dir, test_ratio=0.2
        )

        print(f"\n🎯 分层分类特征架构总结:")
        print(f"   🥇 一级分类器特征: 8个核心特征 (大横按 vs 普通)")
        print(f"   🎸 BF子模型特征: 6个专项特征 (B和弦 vs F和弦)")
        print(f"   🎵 ACDEG子模型特征: 13个专项特征 (5种普通和弦)")
        print(f"   【NEW】手指对距离特征: {len([f for f in feature_names if any(pair in f for pair in ['index_middle', 'middle_ring', 'index_ring'])])} 个专项特征")
        print(f"     ├─ 食指-中指: ~23个特征")
        print(f"     ├─ 中指-无名指: ~23个特征") 
        print(f"     └─ 食指-无名指: ~23个特征")
        print(f"   📄 几何模糊性特征: 4个回退特征")
        print(f"   🔗 兼容性特征: 若干传统特征")
        print(f"   📊 总特征维度: {len(feature_names)} 个")

        print(f"\n🎊 处理完成！")
        print(f"📊 特征CSV: {output_csv}")
        print(f"🤖 训练数据: {training_data_file}")
        print(f"📁 所有文件已保存到: {output_dir}/")
        print(f"\n✨ 分层分类架构特征提取完成：")
        print(f"   - 新增大横按检测特征 (食指伸直度评分等)")
        print(f"   - 【NEW】新增全面手指对距离特征集 (三个手指对×23维度分析)")
        print(f"     ├─ 食指-中指距离特征: 多关节点+空间分量+几何关系")
        print(f"     ├─ 中指-无名指距离特征: 相邻手指协作模式分析") 
        print(f"     └─ 食指-无名指距离特征: 跨指协作模式分析")
        print(f"   - 新增子模型专项特征 (小拇指激活度、三指协作等)")
        print(f"   - 新增几何模糊性特征 (回退机制支持)")
        print(f"   - 保持向后兼容性 (原有API和特征)")
        print(f"   - 智能数据源选择 (优先规整化坐标)")
        print(f"   - 完整元数据支持 (特征分组和来源追踪)")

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


if __name__ == "__main__":
    main()
