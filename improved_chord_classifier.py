#!/usr/bin/env python3
"""
硬规则增强的Grad项目分层吉他和弦分类器 - 增强版
支持新的69个手指对距离特征（食指-中指、中指-无名指、食指-无名指）
将原grad项目的第一阶段ML大横按检测替换为基于物理信息的硬规则区分器
保持完整的grad项目架构和API兼容性
"""

import sys
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from sklearn.preprocessing import StandardScaler, LabelEncoder, RobustScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import json
import pickle
from pathlib import Path
import warnings
from datetime import datetime
import logging
from collections import Counter
import math
from typing import Dict, Tuple, Optional

warnings.filterwarnings('ignore')

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)

class HierarchicalGuitarChordDataAugmentation:
    """针对分层和弦分类优化的数据增强器 - 增强版"""
    
    def __init__(self, position_noise_std=0.002, angle_noise_std=5.0, barre_noise_std=0.001):
        self.position_noise_std = position_noise_std
        self.angle_noise_std = angle_noise_std
        self.barre_noise_std = barre_noise_std
        
        # 分层特征类别
        self.barre_detection_features = [
            'index_pip_angle', 'index_dip_angle', 'index_straightness_score',
            'index_relative_height', 'finger_spread_uniformity', 
            'multi_finger_height_variance', 'finger_clustering_score',
            'palm_to_fingers_angle'
        ]
        
        self.barre_submodel_features = [
            'pinky_activation_level', 'pinky_tip_to_wrist_distance',
            'pinky_relative_position', 'barre_finger_alignment',
            'fret_coverage_pattern', 'index_pinky_cooperation'
            # 添加B/F区分的关键特征
            # 'pinky_string_position_y',           # 🔥 最关键：小拇指弦位置
            # 'middle_string_position_y',          # 🔥 中指弦位置  
            # 'four_finger_span',                  # 🔥 整体展开度
            # 'pinky_ring_relative_position',      # 🔥 小拇指无名指相对位置
        ]
        
        # self.normal_submodel_features = [
        #     'three_finger_triangle_geometry', 'finger_tip_height_sequence_std',
        #     'finger_tip_height_range', 'index_middle_gap', 'middle_ring_gap',
        #     'adjacent_finger_gap_ratio', 'three_finger_curvature_variance'

        #     # 只添加最关键的CDE区分特征 
        #     'index_middle_height_gradient', 
        #     # # 最重要：区分C和D 
        #     'middle_ring_height_gradient', 
        #     # # 最重要：区分D和E 
        #     'three_finger_depth_variance',
        #     #'depth_order_consistency',         # 【新增】C完美递增，E不是
        #     'middle_ring_depth_gradient',      # 【新增】C>0, E≈0
        # ]
        self.normal_submodel_features = [
            # 原有核心特征
            'finger_tip_height_range', 'index_middle_gap', 'middle_ring_gap',
            
            # E/C专项区分特征
            'middle_ring_height_gradient',     # 🔥 最关键：C递增，E平坦
            'middle_ring_tip_distance',        # 🔥 距离差异
            'three_finger_depth_variance',     # 🔥 深度层次：C=3层，E=2层
            'depth_order_consistency',         # 🔥 C完美递增，E不规律
            
            # 几何形状特征
            'three_finger_triangle_area',      # C更"瘦长"，E更"宽扁"
            'three_finger_spread',             # 整体展开度
        ]

        self.ambiguity_features = [
            'finger_position_ambiguity_score', 'transition_gesture_likelihood',
            'incomplete_gesture_indicators', 'gesture_stability_score'
        ]

        # 【NEW】手指对距离特征类别 - 支持69个新特征
        self.finger_pair_distance_features = self._initialize_finger_pair_features()
    
        # 【NEW】深度特征类别
        self.joint_depth_features = [
            'depth_to_wrist', 'absolute_depth', 'depth_variance', 'depth_std', 
            'depth_range', 'depth_gradient', 'depth_monotonicity', 'depth_smoothness',
            'cross_finger_alignment', 'depth_pattern', 'depth_consistency',
            'depth_complexity', 'depth_order_consistency', 'depth_layering_uniformity'
        ]
        
        self.pinky_depth_features = [
            'pinky_activation_score', 'pinky_depth_to_wrist', 'pinky_depth_difference',
            'four_finger_depth_variance', 'four_finger_depth_range', 
            'four_finger_depth_consistency'
        ]

    def _initialize_finger_pair_features(self):
        """【NEW】初始化手指对距离特征列表"""
        # 基础特征模式
        base_features = [
            'tip_distance', 'x_distance', 'y_distance', 'z_distance',
            'relative_x', 'relative_y', 'relative_z', 'gap_angle',
            'curvature_diff', 'wrist_distance_diff', 'wrist_distance_ratio',
            'stability_variance', 'avg_midpoint_distance'
        ]
        
        # 多关节点距离特征
        joint_features = [
            'tip_tip_distance', 'dip_dip_distance', 'pip_pip_distance', 
            'mcp_mcp_distance', 'tip_mcp_distance', 'mcp_tip_distance'
        ]
        
        # 三角形和比例特征（根据手指对动态生成）
        geometric_features = [
            'triangle_area', 'triangle_perimeter', 'ratio'
        ]
        
        # 手指对列表
        finger_pairs = [
            ('index', 'middle'),
            ('middle', 'ring'), 
            ('index', 'ring')
        ]
        
        all_finger_pair_features = []
        
        for finger1, finger2 in finger_pairs:
            # 基础特征
            for base_feat in base_features:
                all_finger_pair_features.append(f'{finger1}_{finger2}_{base_feat}')
            
            # 关节点距离特征
            for joint_feat in joint_features:
                all_finger_pair_features.append(f'{finger1}_{joint_feat.replace("_", f"_{finger2}_")}')
            
            # 几何特征（包含第三个手指的命名）
            if finger1 == 'index' and finger2 == 'ring':
                # 食指-无名指：与中指形成三角形
                all_finger_pair_features.extend([
                    f'{finger1}_middle_{finger2}_triangle_area',
                    f'{finger1}_middle_{finger2}_triangle_perimeter',
                    f'{finger1}_{finger2}_to_{finger1}_middle_ratio',
                    f'{finger1}_{finger2}_to_middle_{finger2}_ratio'
                ])
            elif finger1 == 'index' and finger2 == 'middle':
                # 食指-中指：与无名指形成三角形
                all_finger_pair_features.extend([
                    f'{finger1}_ring_{finger2}_triangle_area',
                    f'{finger1}_ring_{finger2}_triangle_perimeter',
                    f'{finger1}_{finger2}_to_{finger1}_ring_ratio',
                    f'{finger1}_{finger2}_to_ring_{finger2}_ratio'
                ])
            elif finger1 == 'middle' and finger2 == 'ring':
                # 中指-无名指：与食指形成三角形
                all_finger_pair_features.extend([
                    f'index_{finger1}_{finger2}_triangle_area',
                    f'index_{finger1}_{finger2}_triangle_perimeter',
                    f'{finger1}_{finger2}_to_{finger1}_index_ratio',
                    f'{finger1}_{finger2}_to_index_{finger2}_ratio'
                ])
        
        return all_finger_pair_features

    def identify_hierarchical_feature_types(self, feature_names):
        """识别分层特征类型 - 增强版"""
        barre_detection_indices = []
        barre_submodel_indices = []
        normal_submodel_indices = []
        ambiguity_indices = []
        finger_pair_distance_indices = []  # 【NEW】
        legacy_position_indices = []
        legacy_angle_indices = []
        other_indices = []
        joint_depth_indices = []      # 【NEW】关节深度特征
        pinky_depth_indices = []      # 【NEW】小拇指深度特征
        
        for i, name in enumerate(feature_names):
            base_name = name.replace('_norm', '').replace('_orig', '')
            
            # 【NEW】优先检查深度特征
            if self._is_joint_depth_feature(base_name):
                joint_depth_indices.append(i)
                # 深度特征也有助于子模型
                if any(keyword in base_name for keyword in ['three_finger', 'depth_variance', 'depth_pattern']):
                    normal_submodel_indices.append(i)  # 帮助ACDEG子模型
            elif self._is_pinky_depth_feature(base_name):
                pinky_depth_indices.append(i)
                barre_submodel_indices.append(i)  # 帮助BF子模型

            # 【NEW】优先检查手指对距离特征
            if self._is_finger_pair_distance_feature(base_name):
                finger_pair_distance_indices.append(i)
                # 手指对特征也有助于子模型
                if any(pair in base_name for pair in ['index_middle', 'middle_ring']):
                    normal_submodel_indices.append(i)  # 帮助ACDEG子模型
                if any(pair in base_name for pair in ['index_ring', 'index_middle']):
                    barre_submodel_indices.append(i)   # 帮助BF子模型
            elif any(feat in base_name for feat in self.barre_detection_features):
                barre_detection_indices.append(i)
            elif any(feat in base_name for feat in self.barre_submodel_features):
                barre_submodel_indices.append(i)
            elif any(feat in base_name for feat in self.normal_submodel_features):
                normal_submodel_indices.append(i)
            elif any(feat in base_name for feat in self.ambiguity_features):
                ambiguity_indices.append(i)
            elif any(keyword in name for keyword in [
                'tip_height', 'gradient', 'distance', 'to_wrist', 
                'triangle_area', 'uniformity', 'monotonicity'
            ]) and not self._is_finger_pair_distance_feature(base_name):
                legacy_position_indices.append(i)
            elif 'angle' in name and not any(feat in base_name for feat in self.barre_detection_features):
                legacy_angle_indices.append(i)
            else:
                other_indices.append(i)
        
        return {
            'barre_detection': barre_detection_indices,
            'barre_submodel': barre_submodel_indices,
            'normal_submodel': normal_submodel_indices,
            'ambiguity': ambiguity_indices,
            'finger_pair_distance': finger_pair_distance_indices,  # 【NEW】
            'legacy_position': legacy_position_indices,
            'legacy_angle': legacy_angle_indices,
            'other': other_indices,
            'joint_depth': joint_depth_indices,     # 【NEW】
            'pinky_depth': pinky_depth_indices     # 【NEW】
        }

    def _is_joint_depth_feature(self, feature_name):
        """【NEW】判断是否为关节深度特征"""
        return any(keyword in feature_name for keyword in self.joint_depth_features)

    def _is_pinky_depth_feature(self, feature_name):
        """【NEW】判断是否为小拇指深度特征"""
        return any(keyword in feature_name for keyword in self.pinky_depth_features)

    def _is_finger_pair_distance_feature(self, feature_name):
        """【NEW】判断是否为手指对距离特征"""
        # 检查是否包含手指对模式
        finger_pair_patterns = [
            'index_middle_', 'middle_ring_', 'index_ring_',
            'index_tip_middle_', 'middle_tip_ring_', 'index_tip_ring_',
            'index_dip_middle_', 'middle_dip_ring_', 'index_dip_ring_',
            'index_pip_middle_', 'middle_pip_ring_', 'index_pip_ring_',
            'index_mcp_middle_', 'middle_mcp_ring_', 'index_mcp_ring_'
        ]
        
        return any(pattern in feature_name for pattern in finger_pair_patterns)
    
    def augment_hierarchical_features(self, features, stage, chord_label, feature_names, intensity=1.0):
        """分层特征增强 - 增强版"""
        augmented_samples = [features.copy()]
        
        feature_types = self.identify_hierarchical_feature_types(feature_names)
        
        num_augmentations = 3 if stage == 'barre_detection' else 4
        
        for i in range(num_augmentations):
            aug_features = features.copy()
            
            # 【NEW】为手指对距离特征进行增强
            finger_pair_indices = feature_types['finger_pair_distance']
            if finger_pair_indices:
                # 根据特征类型调整噪声强度
                pair_noise_std = self.position_noise_std * intensity * 0.3  # 相对保守的增强
                finger_pair_noise = np.random.normal(0, pair_noise_std, len(finger_pair_indices))
                aug_features[finger_pair_indices] += finger_pair_noise

            # 【NEW】为深度特征进行增强
            joint_depth_indices = feature_types['joint_depth']
            if joint_depth_indices:
                # 深度特征使用更保守的增强（因为深度信息更精确）
                depth_noise_std = self.position_noise_std * intensity * 0.2
                joint_depth_noise = np.random.normal(0, depth_noise_std, len(joint_depth_indices))
                aug_features[joint_depth_indices] += joint_depth_noise
            
            pinky_depth_indices = feature_types['pinky_depth']
            if pinky_depth_indices and stage in ['barre_detection', 'barre_submodel']:
                # 小拇指深度特征主要用于大横按检测
                pinky_noise_std = self.barre_noise_std * intensity * 0.15
                pinky_depth_noise = np.random.normal(0, pinky_noise_std, len(pinky_depth_indices))
                aug_features[pinky_depth_indices] += pinky_depth_noise

            if stage == 'barre_detection':
                barre_indices = feature_types['barre_detection']
                if barre_indices:
                    barre_noise = np.random.normal(0, self.barre_noise_std * intensity, len(barre_indices))
                    aug_features[barre_indices] += barre_noise
                    
            elif stage == 'barre_submodel':
                bf_indices = feature_types['barre_submodel']
                if bf_indices:
                    bf_noise = np.random.normal(0, self.barre_noise_std * intensity * 0.8, len(bf_indices))
                    aug_features[bf_indices] += bf_noise
            
            elif stage == 'normal_submodel':
                normal_indices = feature_types['normal_submodel']
                if normal_indices:
                    normal_noise = np.random.normal(0, self.position_noise_std * intensity, len(normal_indices))
                    aug_features[normal_indices] += normal_noise
            
            # 通用的传统特征增强
            legacy_pos_indices = feature_types['legacy_position']
            if legacy_pos_indices:
                pos_noise = np.random.normal(0, self.position_noise_std * intensity * 0.5, len(legacy_pos_indices))
                aug_features[legacy_pos_indices] += pos_noise
            
            legacy_angle_indices = feature_types['legacy_angle']
            if legacy_angle_indices:
                angle_noise = np.random.normal(0, self.angle_noise_std * intensity * 0.5, len(legacy_angle_indices))
                aug_features[legacy_angle_indices] += angle_noise
                aug_features[legacy_angle_indices] = np.clip(aug_features[legacy_angle_indices], 0, 180)
            
            augmented_samples.append(aug_features)
        
        return augmented_samples

    def get_finger_pair_feature_summary(self, feature_names):
        """【NEW】获取手指对特征的统计摘要"""
        feature_types = self.identify_hierarchical_feature_types(feature_names)
        finger_pair_indices = feature_types['finger_pair_distance']
        
        summary = {
            'total_finger_pair_features': len(finger_pair_indices),
            'index_middle_features': 0,
            'middle_ring_features': 0,
            'index_ring_features': 0,
            'feature_breakdown': {}
        }
        
        for idx in finger_pair_indices:
            feature_name = feature_names[idx]
            base_name = feature_name.replace('_norm', '').replace('_orig', '')
            
            if 'index_middle' in base_name and 'ring' not in base_name:
                summary['index_middle_features'] += 1
            elif 'middle_ring' in base_name and 'index' not in base_name:
                summary['middle_ring_features'] += 1  
            elif 'index_ring' in base_name:
                summary['index_ring_features'] += 1
            
            # 特征类型统计
            if 'distance' in base_name:
                summary['feature_breakdown']['distance'] = summary['feature_breakdown'].get('distance', 0) + 1
            elif 'angle' in base_name:
                summary['feature_breakdown']['angle'] = summary['feature_breakdown'].get('angle', 0) + 1
            elif 'triangle' in base_name:
                summary['feature_breakdown']['geometric'] = summary['feature_breakdown'].get('geometric', 0) + 1
            elif 'ratio' in base_name:
                summary['feature_breakdown']['ratio'] = summary['feature_breakdown'].get('ratio', 0) + 1
        
        return summary

class HierarchicalChordDataset(Dataset):
    """分层和弦数据集"""
    
    def __init__(self, features, labels, feature_names, stage='barre_detection', augment=True, augmentation_factor=3, label_encoder=None):
        self.original_features = torch.FloatTensor(features)
        self.original_labels = torch.LongTensor(labels)
        self.feature_names = feature_names
        self.stage = stage
        self.augment = augment
        self.augmentation_factor = augmentation_factor
        self.label_encoder = label_encoder 
        
        self.augmenter = HierarchicalGuitarChordDataAugmentation() if augment else None
        self.features, self.labels = self._create_processed_data()
        
    def _create_processed_data(self):
        remapped_features, remapped_labels = self._remap_labels()
        
        if len(remapped_features) == 0:
            print(f"警告: {self.stage} 阶段重映射后数据集为空!")
            return torch.FloatTensor([]), torch.LongTensor([])
        
        if not self.augment:
            return torch.FloatTensor(remapped_features), torch.LongTensor(remapped_labels)
        
        return self._augment_data(remapped_features, remapped_labels)
    
    def _remap_labels(self):
        features_list = []
        labels_list = []
        
        for i in range(len(self.original_features)):
            original_label = self.original_labels[i].item()
            chord_name = self.label_encoder.inverse_transform([original_label])[0]
            
            if self.stage == 'barre_detection':
                if chord_name in ['B', 'F']:
                    stage_label = 1  # 大横按
                elif chord_name in ['A', 'C', 'D', 'E', 'G']:
                    stage_label = 0  # 普通
                else:
                    continue
                    
            elif self.stage == 'barre_submodel':
                if chord_name == 'B':
                    stage_label = 0
                elif chord_name == 'F':
                    stage_label = 1
                else:
                    continue
                    
            elif self.stage == 'normal_submodel':
                if chord_name == 'A':
                    stage_label = 0
                elif chord_name == 'C':
                    stage_label = 1
                elif chord_name == 'D':
                    stage_label = 2
                elif chord_name == 'E':
                    stage_label = 3
                elif chord_name == 'G':
                    stage_label = 4
                else:
                    continue
            
            features_list.append(self.original_features[i].numpy())
            labels_list.append(stage_label)
        
        unique_labels = np.unique(labels_list) if labels_list else []
        print(f"📄 {self.stage} 重新映射后标签: {unique_labels}")
        
        return features_list, labels_list
    
    def _augment_data(self, features_list, labels_list):
        if not features_list:
            return torch.FloatTensor([]), torch.LongTensor([])
        
        all_features = []
        all_labels = []
        
        if self.stage == 'barre_detection':
            stage_to_chord = {0: 'A', 1: 'B'}
        elif self.stage == 'barre_submodel':
            stage_to_chord = {0: 'B', 1: 'F'}
        elif self.stage == 'normal_submodel':
            stage_to_chord = {0: 'A', 1: 'C', 2: 'D', 3: 'E', 4: 'G'}
        else:
            stage_to_chord = {}
        
        for features, stage_label in zip(features_list, labels_list):
            chord_name = stage_to_chord.get(stage_label, 'A')
            
            if hasattr(self, 'augmenter'):
                aug_samples = self.augmenter.augment_hierarchical_features(
                    features, self.stage, chord_name, self.feature_names
                )
            else:
                aug_samples = [features]
            
            for aug_sample in aug_samples[:self.augmentation_factor + 1]:
                all_features.append(aug_sample)
                all_labels.append(stage_label)
        
        return torch.FloatTensor(all_features), torch.LongTensor(all_labels)

    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]

class HierarchicalChordMLP(nn.Module):
    """分层和弦分类MLP模型"""
    
    def __init__(self, input_dim, num_classes, stage='barre_detection', 
                 feature_types=None, hidden_dims=None, dropout_rate=0.3):
        super(HierarchicalChordMLP, self).__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.stage = stage
        self.feature_types = feature_types or {}
        
        if stage == 'barre_detection':
            self.hidden_dims = hidden_dims or [256, 128, 64]
            self.dropout_rate = 0.2
        elif stage == 'barre_submodel':
            self.hidden_dims = hidden_dims or [192, 96, 48]
            self.dropout_rate = 0.3
        elif stage == 'normal_submodel':
            self.hidden_dims = hidden_dims or [384, 192, 96, 48]
            self.dropout_rate = 0.4
        else:
            self.hidden_dims = hidden_dims or [256, 128, 64]
            self.dropout_rate = dropout_rate
        
        self._build_network()
    
    def _build_network(self):
        layers = []
        prev_dim = self.input_dim
        
        for i, hidden_dim in enumerate(self.hidden_dims):
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            if i < len(self.hidden_dims) - 1:
                layers.append(nn.Dropout(self.dropout_rate))
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, self.num_classes))
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)

class HardRuleEnhancedGuitarChordClassifier:
    """
    【核心类】硬规则增强的Grad项目分层吉他和弦分类器 - 增强版
    将原grad项目的第一阶段ML大横按检测替换为基于物理信息的硬规则区分器
    新增支持69个手指对距离特征
    """
    
    def __init__(self, save_dir="results/model_result/guitar_chord_hierarchical_models_mediapipe"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # 【保持grad项目兼容】标准化器和编码器
        self.scaler = RobustScaler(quantile_range=(5, 95))
        self.label_encoder = LabelEncoder()
        
        # 【保持grad项目兼容】设备选择
        if torch.cuda.is_available():
            try:
                test_tensor = torch.tensor([1.0]).cuda()
                del test_tensor
                self.device = torch.device('cuda')
                print(f"🚀 使用GPU: {torch.cuda.get_device_name(0)}")
            except Exception as e:
                print(f"⚠️ CUDA测试失败，切换到CPU: {e}")
                self.device = torch.device('cpu')
        else:
            self.device = torch.device('cpu')
            print(f"🚀 使用CPU")
        
        # 【保持grad项目兼容】分层模型存储
        self.models = {
            'barre_detection': None,    # 【关键】这里将被硬规则替换
            'barre_submodel': None,     # BF子模型
            'normal_submodel': None     # ACDEG子模型
        }
        
        # 【核心新增】硬规则配置
        self.hard_rule_config = {
            'use_hard_rules': True,
            'multi_indicator_fusion': True,
            
            # 主判定指标配置
            'primary_indicators': {
                'index_pip_angle': {
                    'clear_barre_threshold': 138.0,
                    'clear_normal_threshold': 125.0,
                    'weight': 0.4
                },
                'index_straightness_score': {
                    'clear_barre_threshold': 0.80,
                    'clear_normal_threshold': 0.72,
                    'weight': 0.6
                }
            },
            
            # 【NEW】深度特征的硬规则配置
            'depth_features': {
                'use_depth_features': True,
                'depth_consistency_threshold': 0.7,
                'depth_complexity_threshold': 0.001,
                'depth_confidence_boost': 0.03
            },

            # 模糊区间辅助判定配置
            'ambiguous_resolution': {
                # —— clustering 强弱区与灰带（强置信兜底）——
                # 强普通：>= strong_upper；强大横按：<= strong_lower；中间为灰带
                'clustering_strong_upper': 0.95,
                'clustering_strong_lower': 0.88,
                # 兼容旧逻辑的灰带上/下限（用于中段投票）
                'finger_clustering_upper': 0.97,
                'finger_clustering_lower': 0.90,

                # —— 翻转门槛（只有满足"强+强且一致"才允许翻转）——
                # 当 clustering 强普通时，要翻成大横按，必须同时满足：
                # DIP 高到 flip_threshold 且 rel_height 明显低于阈值
                'dip_angle_flip_threshold': 155.0,      # 建议 152~155 之间再微调
                'rel_height_flip_threshold': -0.025,     # ≤ -0.02 才算明显低

                # 当 clustering 强大横按时，翻成普通的对称门槛（可按需可用/调整）
                'dip_angle_normal_flip_threshold': 142.0,   # ≤ 145 认为不似大横按
                'rel_height_normal_flip_threshold': 0.025,    # ≥ +0.03 认为反普通

                # —— 相对高度的"中性带"（不投票，避免轻微反差把票拉偏）——
                'rel_height_neutral_low': -0.015,
                'rel_height_neutral_high': 0.025,

                # —— 中段（灰带）投票时用到的 DIP 阈值（非翻转，仅用于加票）——
                'dip_angle_mid_threshold': 148.0,

                # 仅用于中段投票时的权重（强区不看权重，走兜底/翻转门槛）
                'clustering_weight': 0.6,
                'dip_angle_weight': 0.4,
                'relative_height_weight': 0.3
            },
            
            'hard_rule_confidence': 0.90,
            'ambiguous_confidence': 0.75,
            
            # 【NEW】手指对距离特征的硬规则配置
            'finger_pair_features': {
                'use_finger_pair_rules': True,
                'index_ring_distance_threshold': 0.045,  # 食指无名指距离阈值
                'index_middle_ratio_threshold': 1.2,     # 食指中指比例阈值
                'finger_pair_confidence_boost': 0.05     # 手指对特征的置信度提升
            }
        }
        
        # 【保持grad项目兼容】分层配置
        self.hierarchical_config = {
            'barre_detection_threshold': 0.65,
            'submodel_confidence_threshold': 0.65,
            'fallback_enabled': True,
            'use_feature_branches': True
        }
        
        # 【保持grad项目兼容】训练配置
        self.train_config = {
            'learning_rate': 0.001,
            'batch_size': 32,
            'epochs': 100,
            'test_split': 0.15,
            'val_split': 0.15,
            'patience': 15,
            'weight_decay': 1e-4
        }
        
        # 【保持grad项目兼容】训练历史
        self.history = {
            'barre_detection': {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []},
            'barre_submodel': {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []},
            'normal_submodel': {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}
        }
        
        # 【保持grad项目兼容】特征信息
        self.feature_names = []
        self.hierarchical_feature_types = {}
        self.chord_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
        
        # 【核心新增】硬规则统计
        self.hard_rule_stats = {
            'total_predictions': 0,
            'hard_rule_used': 0,
            'ml_fallback_used': 0,
            'primary_clear_decisions': 0,
            'ambiguous_resolutions': 0,
            'multi_indicator_failures': 0,
            'finger_pair_enhanced_decisions': 0, # 【NEW】
            'depth_enhanced_decisions': 0 
        }
        
        self.logger = logging.getLogger(__name__)
        self.X_raw = None
        self.y_raw = None

    # === 【核心新增】手指对特征硬规则逻辑 ===
    
    def extract_finger_pair_hard_rule_features(self, features: np.ndarray) -> Dict[str, float]:
        """【NEW】提取手指对硬规则所需的关键特征"""
        if not hasattr(self, 'feature_names') or not self.feature_names:
            raise ValueError("请先调用 load_data() 初始化特征名称")
        
        finger_pair_features = {}
        
        # 定义关键的手指对特征
        key_finger_pair_indicators = [
            'index_ring_tip_distance',
            'index_middle_tip_distance', 
            'middle_ring_tip_distance',
            'index_ring_gap_angle',
            'index_middle_gap_angle',
            'index_ring_stability_variance',
            'index_ring_to_index_middle_ratio',
            'index_middle_ring_triangle_area'
        ]
        
        for indicator_name in key_finger_pair_indicators:
            # 优先查找原始特征（_orig后缀），其次规范化特征
            for variant in [f'{indicator_name}_orig', f'{indicator_name}_norm', indicator_name]:
                if variant in self.feature_names:
                    idx = self.feature_names.index(variant)
                    value = features[idx]
                    # 基本有效性检查
                    if not (np.isnan(value) or np.isinf(value)):
                        finger_pair_features[indicator_name] = value
                        break
        
        return finger_pair_features
    
    def apply_finger_pair_enhancement(self, base_decision: str, base_confidence: float, 
                                    finger_pair_features: Dict[str, float]) -> Tuple[str, float, str]:
        """【NEW】基于手指对特征增强硬规则决策"""
        if not self.hard_rule_config['finger_pair_features']['use_finger_pair_rules']:
            return base_decision, base_confidence, "手指对特征增强已禁用"
        
        enhancement_evidence = []
        confidence_adjustment = 0.0
        
        try:
            config = self.hard_rule_config['finger_pair_features']
            
            # 1. 食指无名指距离分析
            index_ring_distance = finger_pair_features.get('index_ring_tip_distance')
            if index_ring_distance is not None:
                if base_decision == 'barre':
                    # 大横按时，食指无名指距离应该相对较小且稳定
                    if index_ring_distance < config['index_ring_distance_threshold']:
                        confidence_adjustment += config['finger_pair_confidence_boost']
                        enhancement_evidence.append(f"食指无名指距离({index_ring_distance:.3f})<阈值→支持大横按")
                    else:
                        confidence_adjustment -= config['finger_pair_confidence_boost'] * 0.5
                        enhancement_evidence.append(f"食指无名指距离({index_ring_distance:.3f})>阈值→疑似非大横按")
                else:  # normal
                    # 普通和弦时，食指无名指距离通常较大且变化较大
                    if index_ring_distance > config['index_ring_distance_threshold']:
                        confidence_adjustment += config['finger_pair_confidence_boost']
                        enhancement_evidence.append(f"食指无名指距离({index_ring_distance:.3f})>阈值→支持普通")
            
            # 2. 手指比例分析
            index_middle_ratio = finger_pair_features.get('index_ring_to_index_middle_ratio')
            if index_middle_ratio is not None:
                if base_decision == 'barre':
                    # 大横按时，食指中指无名指相对均匀分布
                    if 0.8 <= index_middle_ratio <= config['index_middle_ratio_threshold']:
                        confidence_adjustment += config['finger_pair_confidence_boost'] * 0.5
                        enhancement_evidence.append(f"手指比例({index_middle_ratio:.2f})均匀→支持大横按")
                else:
                    # 普通和弦时，比例可能更不均匀
                    if index_middle_ratio > config['index_middle_ratio_threshold'] or index_middle_ratio < 0.6:
                        confidence_adjustment += config['finger_pair_confidence_boost'] * 0.5
                        enhancement_evidence.append(f"手指比例({index_middle_ratio:.2f})不均匀→支持普通")
            
            # 3. 稳定性分析
            stability_variance = finger_pair_features.get('index_ring_stability_variance')
            if stability_variance is not None:
                if base_decision == 'barre':
                    # 大横按时，手指连线应该更稳定（方差更小）
                    if stability_variance < 0.001:  # 较小的方差
                        confidence_adjustment += config['finger_pair_confidence_boost'] * 0.3
                        enhancement_evidence.append(f"稳定性方差({stability_variance:.4f})小→支持大横按")
                else:
                    # 普通和弦时，稳定性可能较差
                    if stability_variance > 0.002:
                        confidence_adjustment += config['finger_pair_confidence_boost'] * 0.3
                        enhancement_evidence.append(f"稳定性方差({stability_variance:.4f})大→支持普通")
            
            # 4. 三角形几何分析
            triangle_area = finger_pair_features.get('index_middle_ring_triangle_area')
            if triangle_area is not None:
                if base_decision == 'barre':
                    # 大横按时，三指形成的三角形面积相对较小
                    if triangle_area < 0.0015:
                        confidence_adjustment += config['finger_pair_confidence_boost'] * 0.2
                        enhancement_evidence.append(f"三角形面积({triangle_area:.4f})小→支持大横按")
                else:
                    # 普通和弦时，三角形面积可能较大
                    if triangle_area > 0.002:
                        confidence_adjustment += config['finger_pair_confidence_boost'] * 0.2
                        enhancement_evidence.append(f"三角形面积({triangle_area:.4f})大→支持普通")
            
            # 应用置信度调整
            enhanced_confidence = min(0.95, max(0.1, base_confidence + confidence_adjustment))
            
            if enhancement_evidence:
                self.hard_rule_stats['finger_pair_enhanced_decisions'] += 1
                reasoning = f"手指对特征增强({confidence_adjustment:+.3f}): " + " | ".join(enhancement_evidence)
            else:
                reasoning = "手指对特征无显著增强效果"
            
            return base_decision, enhanced_confidence, reasoning
            
        except Exception as e:
            self.logger.warning(f"手指对特征增强失败: {e}")
            return base_decision, base_confidence, f"手指对特征增强异常: {str(e)}"

    # === 【核心新增】硬规则分类逻辑 ===
    
    def extract_hard_rule_features(self, features: np.ndarray) -> Dict[str, float]:
        """提取硬规则所需的关键特征 - 增强版"""
        if not hasattr(self, 'feature_names') or not self.feature_names:
            raise ValueError("请先调用 load_data() 初始化特征名称")
        
        hard_features = {}
        
        # 提取多指标融合所需的所有特征
        multi_indicators = {
            'index_pip_angle': None,
            'index_straightness_score': None, 
            'finger_clustering_score': None,
            'index_dip_angle': None
        }

        for indicator_name in multi_indicators.keys():
            # 优先查找原始特征（_orig后缀），其次规范化特征
            for variant in [f'{indicator_name}_orig', f'{indicator_name}_norm', indicator_name]:
                if variant in self.feature_names:
                    idx = self.feature_names.index(variant)
                    value = features[idx]
                    # 如果是角度特征且值异常，进行基本验证
                    if 'angle' in indicator_name and (value < 0 or value > 180):
                        if variant.endswith('_norm'):
                            continue  # 跳过标准化值，寻找原始值
                    multi_indicators[indicator_name] = value
                    break

        hard_features.update(multi_indicators)

        # 获取辅助验证特征
        auxiliary_features = {
            'finger_spread_uniformity': None,
            'multi_finger_height_variance': None,
            'index_relative_height': None
        }
        
        for aux_name, _ in auxiliary_features.items():
            for variant in [f'{aux_name}_orig', f'{aux_name}_norm', aux_name]:
                if variant in self.feature_names:
                    idx = self.feature_names.index(variant)
                    auxiliary_features[aux_name] = features[idx]
                    break
        
        hard_features.update(auxiliary_features)
        
        # 【NEW】提取手指对特征
        finger_pair_features = self.extract_finger_pair_hard_rule_features(features)
        hard_features.update(finger_pair_features)
         # 【NEW】提取深度特征用于硬规则
        depth_indicators = {
            'index_deepest_fingertip_score': None,
            'depth_order_consistency': None,
            'three_finger_tip_depth_variance': None,
            'four_finger_depth_consistency': None,
            'c_chord_depth_pattern': None,
            'large_depth_variance_pattern': None,
            'overall_depth_complexity': None
        }
        
        for depth_name in depth_indicators.keys():
            for variant in [f'{depth_name}_orig', f'{depth_name}_norm', depth_name]:
                if variant in self.feature_names:
                    idx = self.feature_names.index(variant)
                    depth_indicators[depth_name] = features[idx]
                    break
        
        hard_features.update(depth_indicators)

        return hard_features
    
    def get_depth_feature_effectiveness_report(self):
        """【NEW】获取深度特征效果报告"""
        if not hasattr(self, 'hierarchical_feature_types'):
            return "请先载入数据以分析特征类型"
        
        joint_depth_indices = self.hierarchical_feature_types.get('joint_depth', [])
        pinky_depth_indices = self.hierarchical_feature_types.get('pinky_depth', [])
        
        return {
            'joint_depth_feature_count': len(joint_depth_indices),
            'pinky_depth_feature_count': len(pinky_depth_indices),
            'total_depth_features': len(joint_depth_indices) + len(pinky_depth_indices),
            'depth_enhancement_usage_rate': self.hard_rule_stats.get('depth_enhanced_decisions', 0) / max(1, self.hard_rule_stats.get('total_predictions', 1)) * 100
        }

    def apply_depth_feature_enhancement(self, base_decision: str, base_confidence: float, 
                                  hard_features: Dict[str, float]) -> Tuple[str, float, str]:
        """【NEW】基于深度特征增强硬规则决策"""
        if not self.hard_rule_config.get('use_depth_features', True):
            return base_decision, base_confidence, "深度特征增强已禁用"
        
        enhancement_evidence = []
        confidence_adjustment = 0.0
        
        try:
            # 1. 大横按深度模式检测
            depth_consistency = hard_features.get('four_finger_depth_consistency')
            if depth_consistency is not None:
                if base_decision == 'barre':
                    # 大横按时，四指深度应该更一致
                    if depth_consistency > 0.8:
                        confidence_adjustment += 0.03
                        enhancement_evidence.append(f"四指深度一致性({depth_consistency:.3f})→支持大横按")
                else:  # normal
                    # 普通和弦时，深度一致性可能较差
                    if depth_consistency < 0.6:
                        confidence_adjustment += 0.03
                        enhancement_evidence.append(f"四指深度一致性({depth_consistency:.3f})→支持普通")
            
            # 2. 特殊和弦深度模式
            c_pattern = hard_features.get('c_chord_depth_pattern')
            if c_pattern is not None and c_pattern > 0.5:
                if base_decision == 'normal':
                    confidence_adjustment += 0.02
                    enhancement_evidence.append("检测到C和弦深度模式→支持普通")
            
            # 3. 深度复杂度分析
            depth_complexity = hard_features.get('overall_depth_complexity')
            if depth_complexity is not None:
                if base_decision == 'normal' and depth_complexity > 0.001:
                    confidence_adjustment += 0.02
                    enhancement_evidence.append(f"深度复杂度({depth_complexity:.4f})→支持普通")
            
            # 应用置信度调整
            enhanced_confidence = min(0.95, max(0.1, base_confidence + confidence_adjustment))
            
            if enhancement_evidence:
                reasoning = f"深度特征增强({confidence_adjustment:+.3f}): " + " | ".join(enhancement_evidence)
            else:
                reasoning = "深度特征无显著增强效果"
            
            return base_decision, enhanced_confidence, reasoning
            
        except Exception as e:
            return base_decision, base_confidence, f"深度特征增强异常: {str(e)}"

    def _multi_indicator_primary_classification(self, hard_features: Dict[str, float]) -> Tuple[Optional[str], float, str]:
        """多指标主判定：基于index_pip_angle和index_straightness_score"""
        config = self.hard_rule_config['primary_indicators']
        
        pip_angle = hard_features.get('index_pip_angle')
        straightness = hard_features.get('index_straightness_score')
        
        if pip_angle is None or straightness is None:
            return None, 0.0, "主判定特征缺失"
        
        if np.isnan(pip_angle) or np.isnan(straightness):
            return None, 0.0, "主判定特征包含NaN"
        
        # 【关键修复】角度值合理性检查
        if pip_angle < 0 or pip_angle > 180:
            self.logger.warning(f"角度值异常: {pip_angle}°，可能使用了标准化特征")
            # 尝试从标准化值推断（简单线性映射）
            if pip_angle < 0:
                pip_angle = max(0, 90 + pip_angle * 30)
            elif pip_angle > 180:
                pip_angle = min(180, pip_angle * 60)
        
        # 明确大横按判定
        pip_clear_barre = pip_angle >= config['index_pip_angle']['clear_barre_threshold']
        straight_clear_barre = straightness >= config['index_straightness_score']['clear_barre_threshold']
        
        # 明确普通和弦判定  
        pip_clear_normal = pip_angle <= config['index_pip_angle']['clear_normal_threshold']
        straight_clear_normal = straightness <= config['index_straightness_score']['clear_normal_threshold']
        
        reasoning_parts = [
            f"pip_angle={pip_angle:.1f}°",
            f"straightness={straightness:.3f}"
        ]
        
        # 双指标一致判定
        if pip_clear_barre and straight_clear_barre:
            confidence = self.hard_rule_config['hard_rule_confidence']
            reasoning = f"双指标明确大横按: {' | '.join(reasoning_parts)}"
            return 'barre', confidence, reasoning
            
        elif pip_clear_normal and straight_clear_normal:
            confidence = self.hard_rule_config['hard_rule_confidence'] 
            reasoning = f"双指标明确普通: {' | '.join(reasoning_parts)}"
            return 'normal', confidence, reasoning
        
        else:
            reasoning = f"进入模糊区间: {' | '.join(reasoning_parts)}"
            return 'ambiguous', 0.0, reasoning

    def _ambiguous_region_resolution(self, hard_features: Dict[str, float]) -> Tuple[Optional[str], float, str]:
        """模糊区间辅助判定：强置信兜底 + 中性带 + 翻转门槛"""
        config = self.hard_rule_config['ambiguous_resolution']

        clustering = hard_features.get('finger_clustering_score')
        dip_angle = hard_features.get('index_dip_angle')
        rel_height = hard_features.get('index_relative_height')

        reason = []

        def is_num(x):
            return (x is not None) and (not np.isnan(x))

        # ===== 1) 强置信兜底区 =====
        if is_num(clustering):
            # 1a) 强普通兜底：只有"DIP 很高 且 rel_height 明显低"才能翻成大横按
            if clustering >= config['clustering_strong_upper']:
                reason.append(f"clustering={clustering:.3f}≥{config['clustering_strong_upper']:.3f}→强普通")
                dip_ok = is_num(dip_angle) and (dip_angle >= config['dip_angle_flip_threshold'])
                rh_ok  = is_num(rel_height) and (rel_height <= config['rel_height_flip_threshold'])
                if dip_ok and rh_ok:
                    reason.append(
                        f"DIP≥{config['dip_angle_flip_threshold']:.1f}° 且 rel_height≤{config['rel_height_flip_threshold']:.3f}→允许翻转"
                    )
                    return 'barre', self.hard_rule_config['ambiguous_confidence'], "模糊区间→强普通被翻→大横按 | " + " | ".join(reason)
                else:
                    if is_num(dip_angle): reason.append(f"DIP={dip_angle:.1f}°")
                    if is_num(rel_height): reason.append(f"rel_height={rel_height:.3f}")
                    return 'normal', self.hard_rule_config['ambiguous_confidence'], "模糊区间→强普通兜底 | " + " | ".join(reason)

            # 1b) 强大横按兜底：仅在"DIP 很低 且 rel_height 明显高"时才翻成普通（可按需弱化/关闭）
            if clustering <= config['clustering_strong_lower']:
                reason.append(f"clustering={clustering:.3f}≤{config['clustering_strong_lower']:.3f}→强大横按")
                dip_ok = is_num(dip_angle) and (dip_angle <= config['dip_angle_normal_flip_threshold'])
                rh_ok  = is_num(rel_height) and (rel_height >= config['rel_height_normal_flip_threshold'])
                if dip_ok and rh_ok:
                    reason.append(
                        f"DIP≤{config['dip_angle_normal_flip_threshold']:.1f}° 且 rel_height≥{config['rel_height_normal_flip_threshold']:.3f}→允许翻转"
                    )
                    return 'normal', self.hard_rule_config['ambiguous_confidence'], "模糊区间→强大横按被翻→普通 | " + " | ".join(reason)
                else:
                    if is_num(dip_angle): reason.append(f"DIP={dip_angle:.1f}°")
                    if is_num(rel_height): reason.append(f"rel_height={rel_height:.3f}")
                    return 'barre', self.hard_rule_config['ambiguous_confidence'], "模糊区间→强大横按兜底 | " + " | ".join(reason)

        # ===== 2) 灰带（中段）投票：只在非强区触发 =====
        normal_votes = 0
        barre_votes  = 0

        # 2a) clustering 在灰带中的"轻投票"
        if is_num(clustering):
            if clustering > config['finger_clustering_upper']:
                normal_votes += 1
                reason.append(f"clustering={clustering:.3f}→普通(+1)")
            elif clustering < config['finger_clustering_lower']:
                barre_votes += 1
                reason.append(f"clustering={clustering:.3f}→大横按(+1)")
            else:
                reason.append(f"clustering灰带({config['finger_clustering_lower']:.3f}~{config['finger_clustering_upper']:.3f})→不投票")

        # 2b) DIP 在灰带中的投票
        if is_num(dip_angle):
            if dip_angle >= config['dip_angle_mid_threshold']:
                barre_votes += 1
                reason.append(f"DIP={dip_angle:.1f}°≥{config['dip_angle_mid_threshold']:.1f}°→大横按(+1)")
            else:
                normal_votes += 1
                reason.append(f"DIP={dip_angle:.1f}°<{config['dip_angle_mid_threshold']:.1f}°→普通(+1)")

        # 2c) rel_height 中性带（不投票），超出才投票
        if is_num(rel_height):
            lo = config['rel_height_neutral_low']
            hi = config['rel_height_neutral_high']
            if lo <= rel_height <= hi:
                reason.append(f"rel_height={rel_height:.3f}∈[{lo:.3f},{hi:.3f}]→中性(0)")
            elif rel_height > hi:
                normal_votes += 1
                reason.append(f"rel_height={rel_height:.3f}>{hi:.3f}→普通(+1)")
            else:  # rel_height < lo
                barre_votes += 1
                reason.append(f"rel_height={rel_height:.3f}<{lo:.3f}→大横按(+1)")

        if normal_votes > barre_votes:
            return 'normal', self.hard_rule_config['ambiguous_confidence'], "模糊区间→普通: " + " | ".join(reason)
        elif barre_votes > normal_votes:
            return 'barre', self.hard_rule_config['ambiguous_confidence'], "模糊区间→大横按: " + " | ".join(reason)
        else:
            return None, 0.0, "模糊区间无法判定: " + " | ".join(reason)

    def apply_hard_rule_classification(self, hard_features: Dict[str, float]) -> Tuple[Optional[str], float, str]:
        """【核心方法】应用多指标融合硬规则分类 - 深度特征增强版"""
        self.hard_rule_stats['total_predictions'] += 1
        
        try:
            primary_decision, primary_confidence, primary_reasoning = self._multi_indicator_primary_classification(hard_features)
            
            if primary_decision in ['barre', 'normal']:
                # 现有的手指对特征增强
                enhanced_decision, enhanced_confidence, enhancement_reasoning = self.apply_finger_pair_enhancement(
                    primary_decision, primary_confidence, hard_features
                )
                
                # 【NEW】深度特征增强
                final_decision, final_confidence, depth_reasoning = self.apply_depth_feature_enhancement(
                    enhanced_decision, enhanced_confidence, hard_features
                )
                
                self.hard_rule_stats['hard_rule_used'] += 1
                self.hard_rule_stats['primary_clear_decisions'] += 1
                
                combined_reasoning = f"主判定: {primary_reasoning} → {enhancement_reasoning} → {depth_reasoning}"
                return final_decision, final_confidence, combined_reasoning
                
            elif primary_decision == 'ambiguous':
                aux_decision, aux_confidence, aux_reasoning = self._ambiguous_region_resolution(hard_features)
                
                if aux_decision:
                    # 对模糊区间解决的结果也应用手指对特征增强
                    enhanced_decision, enhanced_confidence, enhancement_reasoning = self.apply_finger_pair_enhancement(
                        aux_decision, aux_confidence, hard_features
                    )
                    
                    # 【NEW】对模糊区间解决的结果也应用深度特征增强
                    final_decision, final_confidence, depth_reasoning = self.apply_depth_feature_enhancement(
                        enhanced_decision, enhanced_confidence, hard_features
                    )
                    
                    self.hard_rule_stats['hard_rule_used'] += 1
                    self.hard_rule_stats['ambiguous_resolutions'] += 1
                    
                    combined_reasoning = f"{primary_reasoning} → {aux_reasoning} → {enhancement_reasoning} → {depth_reasoning}"
                    return final_decision, final_confidence, combined_reasoning
                else:
                    self.hard_rule_stats['multi_indicator_failures'] += 1
                    return None, 0.0, f"{primary_reasoning} → {aux_reasoning} → ML回退"
            
            else:
                return None, 0.0, f"主判定失败: {primary_reasoning}"
                
        except Exception as e:
            self.logger.warning(f"多指标融合分类失败: {e}")
            return None, 0.0, f"多指标融合异常: {str(e)}"

    # === 【核心替换】predict_with_fallback方法，集成硬规则 ===
    
    def predict_with_fallback(self, features):
        """
        【核心方法】带回退机制的分层预测 - 集成硬规则分类器
        这是替换grad项目第一阶段ML大横按检测的核心方法
        """
        self.hard_rule_stats['total_predictions'] += 1
        
        # 特征清理
        features_cleaned = np.nan_to_num(features, nan=0.0, posinf=10.0, neginf=-10.0)
        
        # 【核心新增】尝试硬规则分类（使用原始特征）
        if self.hard_rule_config.get('use_hard_rules', True):
            try:
                hard_features = self.extract_hard_rule_features(features_cleaned)
                if hard_features:
                    route_decision, hard_confidence, hard_reasoning = self.apply_hard_rule_classification(hard_features)
                    
                    if route_decision:
                        # 硬规则成功，直接进入对应的子模型
                        self.hard_rule_stats['hard_rule_used'] += 1
                        
                        # 标准化特征用于子模型
                        features_scaled = self.scaler.transform(features_cleaned.reshape(1, -1))[0]
                        features_scaled = np.nan_to_num(features_scaled, nan=0.0, posinf=10.0, neginf=-10.0)
                        features_tensor = torch.FloatTensor(features_scaled).unsqueeze(0).to(self.device)
                        
                        # 置信门控：若硬规则与子模型输出置信度低，则双通道并行比较
                        if route_decision == 'barre':
                            if self.models['barre_submodel'] is not None:
                                self.models['barre_submodel'].eval() 
                                with torch.no_grad():
                                    bf_outputs = self.models['barre_submodel'](features_tensor)
                                    bf_probs = torch.softmax(torch.clamp(bf_outputs, min=-10, max=10), dim=1)
                                    bf_pred = torch.argmax(bf_probs, dim=1).item()
                                    bf_confidence = bf_probs[0][bf_pred].item()

                                if bf_confidence < 0.72 and self.models['normal_submodel'] is not None:
                                    with torch.no_grad():
                                        normal_outputs = self.models['normal_submodel'](features_tensor)
                                        normal_probs = torch.softmax(torch.clamp(normal_outputs, min=-10, max=10), dim=1)
                                        normal_pred = torch.argmax(normal_probs, dim=1).item()
                                        normal_confidence = normal_probs[0][normal_pred].item()
                                    # 比较两条路径
                                    if normal_confidence > bf_confidence + 0.05:
                                        return ['A', 'C', 'D', 'E', 'G'][normal_pred], normal_confidence, f"门控触发→普通({normal_confidence:.3f})优于大横按({bf_confidence:.3f})"
                                final_chord = ['B', 'F'][bf_pred]
                                combined_confidence = (hard_confidence + bf_confidence) / 2.0
                                path = f"硬规则→大横按→{final_chord}({bf_confidence:.3f}) | {hard_reasoning}"
                                return final_chord, combined_confidence, path
                        
                        else:  # route_decision == 'normal'
                            if self.models['normal_submodel'] is not None:
                                self.models['normal_submodel'].eval()
                                with torch.no_grad():
                                    normal_outputs = self.models['normal_submodel'](features_tensor)
                                    normal_probs = torch.softmax(torch.clamp(normal_outputs, min=-10, max=10), dim=1)
                                    normal_pred = torch.argmax(normal_probs, dim=1).item()
                                    normal_confidence = normal_probs[0][normal_pred].item()

                                # 置信门控：若普通通道置信度低，则双通道并行比较
                                if normal_confidence < 0.72 and self.models['barre_submodel'] is not None:
                                    with torch.no_grad():
                                        bf_outputs = self.models['barre_submodel'](features_tensor)
                                        bf_probs = torch.softmax(torch.clamp(bf_outputs, min=-10, max=10), dim=1)
                                        bf_pred = torch.argmax(bf_probs, dim=1).item()
                                        bf_confidence = bf_probs[0][bf_pred].item()
                                    if bf_confidence > normal_confidence + 0.05:
                                        return ['B', 'F'][bf_pred], bf_confidence, f"门控触发→大横按({bf_confidence:.3f})优于普通({normal_confidence:.3f})"

                                final_chord = ['A', 'C', 'D', 'E', 'G'][normal_pred]
                                combined_confidence = (hard_confidence + normal_confidence) / 2.0
                                path = f"硬规则→普通→{final_chord}({normal_confidence:.3f}) | {hard_reasoning}"
                                return final_chord, combined_confidence, path
                            else:
                                # 子模型未训练，使用默认值
                                return 'A', hard_confidence * 0.8, f"硬规则→普通→默认A | {hard_reasoning}"

            except Exception as e:
                self.logger.warning(f"硬规则分类失败: {e}，回退到ML模型")
        
        # 【保持grad项目兼容】ML模型回退
        self.hard_rule_stats['ml_fallback_used'] += 1
        return self._original_grad_predict_with_fallback(features_cleaned)
    
    def _original_grad_predict_with_fallback(self, features: np.ndarray) -> Tuple[str, float, str]:
        """【保持grad项目兼容】原有的ML分层预测逻辑"""
        features_scaled = self.scaler.transform(features.reshape(1, -1))[0]
        features_scaled = np.nan_to_num(features_scaled, nan=0.0, posinf=10.0, neginf=-10.0)
        features_tensor = torch.FloatTensor(features_scaled).unsqueeze(0).to(self.device)
        
        try:
            # 第一阶段：ML大横按检测（如果有的话）
            with torch.no_grad():
                if self.models['barre_detection'] is not None:
                    self.models['barre_detection'].eval()
                    barre_outputs = self.models['barre_detection'](features_tensor)
                    barre_outputs = torch.clamp(barre_outputs, min=-10, max=10)
                    barre_probs = torch.softmax(barre_outputs, dim=1)
                    barre_pred = torch.argmax(barre_probs, dim=1).item()
                    barre_confidence = barre_probs[0][barre_pred].item()
                else:
                    # 如果没有ML模型，随机选择
                    barre_pred = 0
                    barre_confidence = 0.5
            
            use_barre_prediction = barre_confidence >= self.hierarchical_config['barre_detection_threshold']
            
            if use_barre_prediction and barre_pred == 1:
                # ML预测为大横按
                if self.models['barre_submodel'] is not None:
                    self.models['barre_submodel'].eval()
                    with torch.no_grad():
                        bf_outputs = self.models['barre_submodel'](features_tensor)
                        bf_outputs = torch.clamp(bf_outputs, min=-10, max=10)
                        bf_probs = torch.softmax(bf_outputs, dim=1)
                        bf_pred = torch.argmax(bf_probs, dim=1).item()
                        bf_confidence = bf_probs[0][bf_pred].item()
                    
                    final_chord = ['B', 'F'][bf_pred]
                    path = f"ML大横按检测({barre_confidence:.3f}) → {final_chord}({bf_confidence:.3f})"
                    return final_chord, bf_confidence, path
                else:
                    return 'F', barre_confidence * 0.8, f"ML大横按检测({barre_confidence:.3f}) → 默认F"
                    
            elif use_barre_prediction and barre_pred == 0:
                # ML预测为普通和弦
                if self.models['normal_submodel'] is not None:
                    self.models['normal_submodel'].eval()
                    with torch.no_grad():
                        normal_outputs = self.models['normal_submodel'](features_tensor)
                        normal_outputs = torch.clamp(normal_outputs, min=-10, max=10)
                        normal_probs = torch.softmax(normal_outputs, dim=1)
                        normal_pred = torch.argmax(normal_probs, dim=1).item()
                        normal_confidence = normal_probs[0][normal_pred].item()
                    
                    final_chord = ['A', 'C', 'D', 'E', 'G'][normal_pred]
                    path = f"ML普通检测({barre_confidence:.3f}) → {final_chord}({normal_confidence:.3f})"
                    return final_chord, normal_confidence, path
                else:
                    return 'A', barre_confidence * 0.8, f"ML普通检测({barre_confidence:.3f}) → 默认A"
            else:
                # ML置信度不足，比较两个子模型
                if self.models['barre_submodel'] and self.models['normal_submodel']:
                    with torch.no_grad():
                        bf_outputs = self.models['barre_submodel'](features_tensor)
                        bf_outputs = torch.clamp(bf_outputs, min=-10, max=10)
                        bf_probs = torch.softmax(bf_outputs, dim=1)
                        bf_pred = torch.argmax(bf_probs, dim=1).item()
                        bf_confidence = bf_probs[0][bf_pred].item()
                        
                        normal_outputs = self.models['normal_submodel'](features_tensor)
                        normal_outputs = torch.clamp(normal_outputs, min=-10, max=10)
                        normal_probs = torch.softmax(normal_outputs, dim=1)
                        normal_pred = torch.argmax(normal_probs, dim=1).item()
                        normal_confidence = normal_probs[0][normal_pred].item()
                    
                    if bf_confidence > normal_confidence + 0.05:
                        final_chord = ['B', 'F'][bf_pred]
                        path = f"ML双路径比较→大横按({bf_confidence:.3f}>{normal_confidence:.3f})"
                        return final_chord, bf_confidence, path
                    else:
                        final_chord = ['A', 'C', 'D', 'E', 'G'][normal_pred]
                        path = f"ML双路径比较→普通({normal_confidence:.3f}>{bf_confidence:.3f})"
                        return final_chord, normal_confidence, path
                else:
                    return 'A', 0.3, "ML模型未训练，默认返回"
                    
        except Exception as e:
            self.logger.error(f"ML回退预测失败: {e}")
            return 'A', 0.1, f"ML预测错误: {str(e)}"

    # === 【保持grad项目兼容】所有原有方法 ===
    
    def load_data(self, data_file: str):
        """【保持grad项目兼容】载入数据"""
        try:
            if data_file.endswith('.csv'):
                import pandas as pd
                df = pd.read_csv(data_file)

                exclude_columns = [
                    'sample_id', 'json_file', 'original_sample_name',
                    'detection_confidence', 'detection_method',
                    'coordinate_system', 'chord_group', 'uses_pinky', 'chord_label'
                ]

                if 'chord_label' not in df.columns:
                    raise ValueError("CSV中未找到 'chord_label' 列")

                y = df['chord_label'].values
                X_df = df.drop(columns=[c for c in exclude_columns if c in df.columns], errors='ignore')
                self.feature_names = X_df.columns.tolist()
                X = X_df.values
            
            else:
                raise ValueError(f"不支持的数据格式: {data_file}")
            
            # 过滤complete标签
            original_size = len(y)
            valid_indices = y != 'complete'
            X_filtered = X[valid_indices]
            y_filtered = y[valid_indices]
            
            removed_count = original_size - len(y_filtered)
            unique_labels = np.unique(y_filtered)
            
            print(f"📂 数据载入完成: {data_file}")
            print(f"   原始样本数: {original_size}")
            print(f"   过滤complete标签: {removed_count} 个")
            print(f"   有效样本数: {len(y_filtered)}")
            print(f"   有效标签: {unique_labels}")
            
            # 分析分层特征类型
            self._analyze_hierarchical_feature_types()
            
            # 【NEW】分析手指对特征
            self._analyze_finger_pair_features()
            
            print(f"📁 使用 {len(self.feature_names)} 个分层特征")
            print(f"   🥇 大横按检测特征: {len(self.hierarchical_feature_types['barre_detection'])} 个")
            print(f"   🎸 BF子模型特征: {len(self.hierarchical_feature_types['barre_submodel'])} 个")
            print(f"   🎵 ACDEG子模型特征: {len(self.hierarchical_feature_types['normal_submodel'])} 个")
            print(f"   【NEW】手指对距离特征: {len(self.hierarchical_feature_types.get('finger_pair_distance', []))} 个")
            
            self.X_raw = X_filtered
            self.y_raw = y_filtered
            
            return X_filtered, y_filtered
            
        except Exception as e:
            print(f"数据载入失败: {e}")
            raise

    def _analyze_hierarchical_feature_types(self):
        """分析分层特征类型"""
        augmenter = HierarchicalGuitarChordDataAugmentation()
        self.hierarchical_feature_types = augmenter.identify_hierarchical_feature_types(self.feature_names)

    def _analyze_finger_pair_features(self):
        """【NEW】分析手指对特征"""
        augmenter = HierarchicalGuitarChordDataAugmentation()
        finger_pair_summary = augmenter.get_finger_pair_feature_summary(self.feature_names)
        
        print(f"\n🤝 手指对距离特征分析:")
        print(f"   总计: {finger_pair_summary['total_finger_pair_features']} 个")
        print(f"   食指-中指: {finger_pair_summary['index_middle_features']} 个")
        print(f"   中指-无名指: {finger_pair_summary['middle_ring_features']} 个")
        print(f"   食指-无名指: {finger_pair_summary['index_ring_features']} 个")
        
        if finger_pair_summary['feature_breakdown']:
            print(f"   特征类型分布:")
            for feat_type, count in finger_pair_summary['feature_breakdown'].items():
                print(f"     {feat_type}: {count} 个")
    
    def preprocess_data(self, X, y):
        """【保持grad项目兼容】数据预处理"""
        print("🔧 数据预处理...")

        # 过滤掉 'complete' 标签
        valid_indices = y != 'complete'
        X = X[valid_indices]
        y = y[valid_indices]
        
        # 数值清理
        if np.isnan(X).any():
            nan_count = np.isnan(X).sum()
            print(f"⚠️ 预处理前发现 {nan_count} 个NaN值，将用0替换")
            X = np.nan_to_num(X, nan=0.0)

        if np.isinf(X).any():
            inf_count = np.isinf(X).sum()
            print(f"⚠️ 预处理前发现 {inf_count} 个无穷值，将进行裁剪")
            X = np.clip(X, -1e6, 1e6)

        # 检查特征方差
        feature_vars = np.var(X, axis=0)
        zero_var_features = np.where(feature_vars < 1e-10)[0]
        if len(zero_var_features) > 0:
            print(f"⚠️ 发现 {len(zero_var_features)} 个零方差特征，添加微小噪声")
            for i in zero_var_features:
                X[:, i] += np.random.normal(0, 1e-8, X.shape[0])

        unique_labels = np.unique(y)
        print(f"📋 过滤后的标签: {unique_labels}")
        
        # 数据划分
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, 
            test_size=self.train_config['test_split'],
            random_state=42,
            stratify=y
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=self.train_config['val_split'] / (1 - self.train_config['test_split']),
            random_state=42,
            stratify=y_temp
        )
        
        print(f"📊 数据划分: 训练集{len(X_train)}, 验证集{len(X_val)}, 测试集{len(X_test)}")
        
        # 【关键新增】保存原始测试数据用于硬规则
        self.X_test_raw = X_test.copy()
        
        # 标准化
        self.scaler.fit(X_train)
        X_train_scaled = self.scaler.transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 标签编码
        self.label_encoder.fit(y_train)
        y_train_encoded = self.label_encoder.transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        # 存储数据以供分层训练使用
        self.X_train_scaled = X_train_scaled
        self.X_val_scaled = X_val_scaled
        self.X_test_scaled = X_test_scaled
        self.y_train_encoded = y_train_encoded
        self.y_val_encoded = y_val_encoded
        self.y_test_encoded = y_test_encoded
        
        print(f"✅ 数据预处理完成")
        
        return X_train_scaled, X_val_scaled, X_test_scaled, y_train_encoded, y_val_encoded, y_test_encoded

    def create_hierarchical_data_loaders(self, X_train, X_val, X_test, y_train, y_val, y_test, stage, batch_size=32):
        """【保持grad项目兼容】创建分层数据加载器"""
        # 验证数据
        print(f"📁 创建 {stage} 阶段数据加载器...")
        print(f"  y_train 范围: [{y_train.min()}, {y_train.max()}], 唯一值: {np.unique(y_train)}")
        print(f"  y_val 范围: [{y_val.min()}, {y_val.max()}], 唯一值: {np.unique(y_val)}")
        print(f"  y_test 范围: [{y_test.min()}, {y_test.max()}], 唯一值: {np.unique(y_test)}")
        
        # 验证标签是否在合理范围内
        all_labels = np.concatenate([y_train, y_val, y_test])
        if np.any(all_labels < 0) or np.any(all_labels >= len(self.label_encoder.classes_)):
            raise ValueError(f"发现无效标签值，范围应在 [0, {len(self.label_encoder.classes_)-1}]")
    
        # 创建阶段特定的数据集
        train_dataset = HierarchicalChordDataset(
            X_train, y_train, self.feature_names, 
            stage=stage, augment=True, augmentation_factor=3,
            label_encoder=self.label_encoder
        )
        val_dataset = HierarchicalChordDataset(
            X_val, y_val, self.feature_names, 
            stage=stage, augment=False,
            label_encoder=self.label_encoder
        )
        test_dataset = HierarchicalChordDataset(
            X_test, y_test, self.feature_names, 
            stage=stage, augment=False,
            label_encoder=self.label_encoder
        )
        
        # 创建加权采样（针对不平衡数据）
        train_labels = train_dataset.labels.numpy()
        class_counts = np.bincount(train_labels)
        class_weights = 1.0 / class_counts
        sample_weights = class_weights[train_labels]
        
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        print(f"📈 {stage} 阶段数据增强后训练集大小: {len(train_dataset)}")
        
        return train_loader, val_loader, test_loader
    
    def build_hierarchical_models(self):
        """【保持grad项目兼容】构建分层模型"""
        print("🏗️ 构建分层模型架构...")
        
        input_dim = len(self.feature_names)
        
        # 1. 大横按检测器（一级分类器）
        barre_detection_model = HierarchicalChordMLP(
            input_dim=input_dim,
            num_classes=2,
            stage='barre_detection',
            feature_types=self.hierarchical_feature_types,
            hidden_dims=[256, 128, 64],
            dropout_rate=0.2
        ).to(self.device)
        
        # 2. BF子模型
        barre_submodel = HierarchicalChordMLP(
            input_dim=input_dim,
            num_classes=2,
            stage='barre_submodel',
            feature_types=self.hierarchical_feature_types,
            hidden_dims=[192, 96, 48],
            dropout_rate=0.3
        ).to(self.device)
        
        # 3. ACDEG子模型
        normal_submodel = HierarchicalChordMLP(
            input_dim=input_dim,
            num_classes=5,
            stage='normal_submodel',
            feature_types=self.hierarchical_feature_types,
            hidden_dims=[384, 192, 96, 48],
            dropout_rate=0.4
        ).to(self.device)
        
        self.models = {
            'barre_detection': barre_detection_model,
            'barre_submodel': barre_submodel,
            'normal_submodel': normal_submodel
        }
        
        # 计算总参数量
        total_params = sum(sum(p.numel() for p in model.parameters()) for model in self.models.values())
        print(f"🗃️ 分层模型构建完成:")
        print(f"   一级分类器参数: {sum(p.numel() for p in barre_detection_model.parameters()):,}")
        print(f"   BF子模型参数: {sum(p.numel() for p in barre_submodel.parameters()):,}")
        print(f"   ACDEG子模型参数: {sum(p.numel() for p in normal_submodel.parameters()):,}")
        print(f"   总参数量: {total_params:,}")
        
        return self.models
    
    def train_single_model(self, model, train_loader, val_loader, stage):
        """【保持grad项目兼容】训练单个模型"""
        print(f"🚀 开始训练 {stage} 模型...")
        
        # 验证
        expected_classes = model.num_classes
        print(f"验证: {stage} 期望类别数 = {expected_classes}")
        
        # 验证训练数据的标签范围
        sample_batch = next(iter(train_loader))
        sample_labels = sample_batch[1]
        actual_min, actual_max = sample_labels.min().item(), sample_labels.max().item()
        actual_unique = torch.unique(sample_labels).tolist()
        
        print(f"验证: {stage} 实际标签范围 [{actual_min}, {actual_max}]")
        print(f"验证: {stage} 实际唯一标签 {actual_unique}")
        
        if actual_min < 0 or actual_max >= expected_classes:
            raise ValueError(f"{stage} 标签范围错误: 期望[0, {expected_classes-1}], 实际[{actual_min}, {actual_max}]")

        if len(train_loader.dataset) == 0:
            raise ValueError(f"{stage} 训练数据集为空!")
        
        if len(val_loader.dataset) == 0:
            raise ValueError(f"{stage} 验证数据集为空!")

        # 训练配置
        optimizer = optim.Adam(
            model.parameters(), 
            lr=self.train_config['learning_rate'],
            weight_decay=self.train_config['weight_decay']
        )
        
        if stage == 'normal_submodel':
            class_weights = torch.tensor([1.0, 2.0, 1.0, 2.0, 1.0], device=self.device)
            criterion = nn.CrossEntropyLoss(weight=class_weights)
        else:
            criterion = nn.CrossEntropyLoss()

        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='max', factor=0.5, patience=7, verbose=True
        )
        best_val_acc = 0.0
        patience_counter = 0
        best_model_state = None
        
        for epoch in range(self.train_config['epochs']):
            # 训练
            model.train()
            total_loss = 0.0
            correct = 0
            total = 0
            
            for batch_features, batch_labels in train_loader:
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(batch_features)
                outputs = torch.clamp(outputs, min=-10, max=10)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
                total_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total += batch_labels.size(0)
                correct += (predicted == batch_labels).sum().item()
            
            train_acc = 100.0 * correct / total
            train_loss = total_loss / len(train_loader)
            
            # 验证
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch_features, batch_labels in val_loader:
                    batch_features = batch_features.to(self.device)
                    batch_labels = batch_labels.to(self.device)
                    
                    outputs = model(batch_features)
                    outputs = torch.clamp(outputs, min=-10, max=10)
                    loss = criterion(outputs, batch_labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_labels.size(0)
                    val_correct += (predicted == batch_labels).sum().item()
            
            val_acc = 100.0 * val_correct / val_total
            val_loss = val_loss / len(val_loader)
            
            # 记录历史
            self.history[stage]['train_loss'].append(train_loss)
            self.history[stage]['val_loss'].append(val_loss)
            self.history[stage]['train_acc'].append(train_acc)
            self.history[stage]['val_acc'].append(val_acc)
            
            # 学习率调度
            scheduler.step(val_acc)
            
            # 早停和最佳模型保存
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1
            
            if epoch % 10 == 0 or epoch == self.train_config['epochs'] - 1:
                print(f"  Epoch {epoch:3d}: 训练损失={train_loss:.4f}, 训练准确率={train_acc:.2f}%, "
                      f"验证损失={val_loss:.4f}, 验证准确率={val_acc:.2f}%")
            
            if patience_counter >= self.train_config['patience']:
                print(f"  早停于 epoch {epoch}, 验证准确率 {self.train_config['patience']} 轮未提升")
                break
            else:
                continue
        
        # 加载最佳模型
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        print(f"✅ {stage} 训练完成！最佳验证准确率: {best_val_acc:.2f}%")
        return model
    
    def train_hierarchical_models(self):
        """【保持grad项目兼容】训练分层模型"""
        print("🎯 开始分层模型训练流程...")
        
        if not hasattr(self, 'X_train_scaled'):
            raise ValueError("请先调用 preprocess_data() 方法")
        
        # 使用预处理后的数据
        X_train = self.X_train_scaled
        X_val = self.X_val_scaled
        X_test = self.X_test_scaled
        y_train = self.y_train_encoded
        y_val = self.y_val_encoded
        y_test = self.y_test_encoded
        
        # 构建模型
        if not all(self.models.values()):
            self.build_hierarchical_models()
        
        # 阶段1：训练大横按检测器（虽然会被硬规则替换，但保持兼容性）
        print("=" * 50)
        print("🥇 阶段1：训练大横按检测器")
        print("=" * 50)
        
        barre_train_loader, barre_val_loader, barre_test_loader = self.create_hierarchical_data_loaders(
            X_train, X_val, X_test, y_train, y_val, y_test, 'barre_detection'
        )
        
        self.models['barre_detection'] = self.train_single_model(
            self.models['barre_detection'], barre_train_loader, barre_val_loader, 'barre_detection'
        )
        
        # 阶段2a：训练BF子模型
        print("=" * 50)
        print("🎸 阶段2a：训练BF子模型 (B vs F)")
        print("=" * 50)
        
        bf_train_loader, bf_val_loader, bf_test_loader = self.create_hierarchical_data_loaders(
            X_train, X_val, X_test, y_train, y_val, y_test, 'barre_submodel'
        )
        
        self.models['barre_submodel'] = self.train_single_model(
            self.models['barre_submodel'], bf_train_loader, bf_val_loader, 'barre_submodel'
        )
        
        # 阶段2b：训练ACDEG子模型
        print("=" * 50)
        print("🎵 阶段2b：训练ACDEG子模型 (A,C,D,E,G)")
        print("=" * 50)
        
        normal_train_loader, normal_val_loader, normal_test_loader = self.create_hierarchical_data_loaders(
            X_train, X_val, X_test, y_train, y_val, y_test, 'normal_submodel'
        )
        
        self.models['normal_submodel'] = self.train_single_model(
            self.models['normal_submodel'], normal_train_loader, normal_val_loader, 'normal_submodel'
        )
        
        print("🎊 分层模型训练完成！")
        return self.models
    
    def evaluate_hierarchical_models(self):
        """【保持grad项目兼容】评估分层模型性能"""
        print("📊 评估分层模型性能...")
        
        if not hasattr(self, 'X_test_scaled'):
            raise ValueError("请先调用 preprocess_data() 方法")
        
        # 使用预处理后的测试数据
        X_test = self.X_test_scaled
        y_test = self.y_test_encoded
        
        # 【关键修复】使用存储的原始测试数据而不是inverse_transform
        if hasattr(self, 'X_test_raw'):
            X_test_raw = self.X_test_raw
        else:
            # 如果没有原始数据，尝试inverse_transform（不推荐）
            print("⚠️ 警告：使用inverse_transform，可能不够精确")
            X_test_raw = self.scaler.inverse_transform(X_test)
        
        # 分层预测
        all_predictions = []
        all_labels = []
        all_confidences = []
        prediction_paths = []
        
        for i in range(len(X_test)):
            features = X_test_raw[i] if hasattr(self, 'X_test_raw') else X_test[i]
            true_label = y_test[i]
            
            # 转换为和弦名称
            true_chord = self.label_encoder.inverse_transform([true_label])[0]
            
            # 分层预测（会使用硬规则）
            pred_chord, confidence, path = self.predict_with_fallback(features)
            
            # 转换回编码标签
            pred_label = list(self.label_encoder.classes_).index(pred_chord)
            
            all_predictions.append(pred_label)
            all_labels.append(true_label)
            all_confidences.append(confidence)
            prediction_paths.append(path)
        
        # 计算整体准确率
        accuracy = accuracy_score(all_labels, all_predictions)
        print(f"🎯 分层模型整体准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # 详细分类报告
        chord_names = self.label_encoder.classes_
        report = classification_report(
            all_labels, all_predictions, 
            target_names=chord_names, 
            output_dict=True,
            zero_division=0
        )
        
        print("📋 分层分类详细报告:")
        for chord in chord_names:
            if chord in report:
                metrics = report[chord]
                group = "大横按" if chord in ['B', 'F'] else "普通"
                print(
                    f"   {chord}({group}): 精确率={metrics['precision']:.3f}, "
                    f"召回率={metrics['recall']:.3f}, F1={metrics['f1-score']:.3f}"
                )
        
        # 分析预测路径
        path_analysis = {}
        for path in prediction_paths:
            if path not in path_analysis:
                path_analysis[path] = 0
            path_analysis[path] += 1
        
        print("📄 预测路径分析:")
        for path, count in path_analysis.items():
            percentage = count / len(prediction_paths) * 100
            print(f"   {path}: {count} 次 ({percentage:.1f}%)")
        
        # 显示硬规则统计
        stats = self.get_hard_rule_statistics()
        print("🔧 硬规则使用统计:")
        print(f"   总预测次数: {stats['total_predictions']}")
        print(f"   硬规则成功: {stats['hard_rule_used']} ({stats['hard_rule_success_rate']*100:.1f}%)")
        print(f"   ML回退: {stats['ml_fallback_used']} ({stats['ml_fallback_rate']*100:.1f}%)")
        print(f"   主判定明确决策: {stats['primary_clear_decisions']}")
        print(f"   模糊区间解决: {stats['ambiguous_resolutions']}")
        print(f"   【NEW】手指对特征增强: {stats['finger_pair_enhanced_decisions']}")
        
        return accuracy, all_predictions, all_labels, all_confidences
    
    def save_model(self, filename="hard_rule_enhanced_hierarchical_chord_classifier.pth"):
        """【保持grad项目兼容】保存分层模型"""
        model_path = self.save_dir / filename
        
        # 保存所有模型和配置
        checkpoint = {
            'models': {
                'barre_detection': self.models['barre_detection'].state_dict() if self.models['barre_detection'] else None,
                'barre_submodel': self.models['barre_submodel'].state_dict() if self.models['barre_submodel'] else None,
                'normal_submodel': self.models['normal_submodel'].state_dict() if self.models['normal_submodel'] else None
            },
            'model_configs': {
                'barre_detection': {
                    'input_dim': len(self.feature_names),
                    'num_classes': 2,
                    'stage': 'barre_detection',
                    'feature_types': self.hierarchical_feature_types,
                    'hidden_dims': [256, 128, 64],
                    'dropout_rate': 0.2
                },
                'barre_submodel': {
                    'input_dim': len(self.feature_names),
                    'num_classes': 2,
                    'stage': 'barre_submodel',
                    'feature_types': self.hierarchical_feature_types,
                    'hidden_dims': [192, 96, 48],
                    'dropout_rate': 0.3
                },
                'normal_submodel': {
                    'input_dim': len(self.feature_names),
                    'num_classes': 5,
                    'stage': 'normal_submodel',
                    'feature_types': self.hierarchical_feature_types,
                    'hidden_dims': [384, 192, 96, 48],
                    'dropout_rate': 0.4
                }
            },
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            'feature_names': self.feature_names,
            'hierarchical_feature_types': self.hierarchical_feature_types,
            'hierarchical_config': self.hierarchical_config,
            'hard_rule_config': self.hard_rule_config,  # 【新增】硬规则配置
            'train_config': self.train_config,
            'history': self.history,
            'hard_rule_stats': self.hard_rule_stats  # 【新增】硬规则统计
        }
        
        torch.save(checkpoint, model_path)
        print(f"💾 硬规则增强分层模型已保存: {model_path}")
        
        return model_path
    
    def plot_results(self):
        """【保持grad项目兼容】绘制训练结果"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('硬规则增强分层吉他和弦分类器训练结果 - 支持手指对特征', fontsize=16, fontweight='bold')
        
        stages = ['barre_detection', 'barre_submodel', 'normal_submodel']
        stage_names = ['大横按检测器', 'BF子模型', 'ACDEG子模型']
        
        for i, (stage, stage_name) in enumerate(zip(stages, stage_names)):
            # 训练损失
            axes[0, i].plot(self.history[stage]['train_loss'], label='训练损失', color='blue')
            axes[0, i].plot(self.history[stage]['val_loss'], label='验证损失', color='red')
            axes[0, i].set_title(f'{stage_name} - 损失曲线')
            axes[0, i].set_xlabel('Epoch')
            axes[0, i].set_ylabel('损失值')
            axes[0, i].legend()
            axes[0, i].grid(True, alpha=0.3)
            
            # 训练准确率
            axes[1, i].plot(self.history[stage]['train_acc'], label='训练准确率', color='blue')
            axes[1, i].plot(self.history[stage]['val_acc'], label='验证准确率', color='red')
            axes[1, i].set_title(f'{stage_name} - 准确率曲线')
            axes[1, i].set_xlabel('Epoch')
            axes[1, i].set_ylabel('准确率 (%)')
            axes[1, i].legend()
            axes[1, i].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        plot_path = self.save_dir / 'hard_rule_enhanced_hierarchical_guitar_chord_training_results_with_finger_pairs.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        print(f"📈 训练结果图已保存: {plot_path}")
        plt.show()
        
        return plot_path
    
    def get_hard_rule_statistics(self) -> Dict:
        """获取硬规则使用统计 - 增强版"""
        stats = self.hard_rule_stats.copy()
        if stats['total_predictions'] > 0:
            stats['hard_rule_success_rate'] = stats['hard_rule_used'] / stats['total_predictions']
            stats['ml_fallback_rate'] = stats['ml_fallback_used'] / stats['total_predictions']
            stats['finger_pair_enhancement_rate'] = stats['finger_pair_enhanced_decisions'] / stats['total_predictions']  # 【NEW】
        else:
            stats['hard_rule_success_rate'] = 0.0
            stats['ml_fallback_rate'] = 0.0
            stats['finger_pair_enhancement_rate'] = 0.0  # 【NEW】
        
        return stats
    
    def update_hard_rule_config(self, new_config: Dict):
        """动态更新硬规则配置"""
        self.hard_rule_config.update(new_config)
        print(f"硬规则配置已更新: {new_config}")

    def get_finger_pair_feature_effectiveness_report(self):
        """【NEW】获取手指对特征效果报告"""
        if not hasattr(self, 'hierarchical_feature_types'):
            return "请先载入数据以分析特征类型"
        
        finger_pair_indices = self.hierarchical_feature_types.get('finger_pair_distance', [])
        total_features = len(self.feature_names)
        
        report = {
            'finger_pair_feature_count': len(finger_pair_indices),
            'total_feature_count': total_features,
            'finger_pair_percentage': len(finger_pair_indices) / total_features * 100 if total_features > 0 else 0,
            'enhancement_usage_rate': self.hard_rule_stats.get('finger_pair_enhancement_rate', 0) * 100,
            'feature_categories': {
                'index_middle': 0,
                'middle_ring': 0,
                'index_ring': 0
            }
        }
        
        # 分析手指对特征分布
        for idx in finger_pair_indices:
            feature_name = self.feature_names[idx]
            base_name = feature_name.replace('_norm', '').replace('_orig', '')
            
            if 'index_middle' in base_name and 'ring' not in base_name:
                report['feature_categories']['index_middle'] += 1
            elif 'middle_ring' in base_name and 'index' not in base_name:
                report['feature_categories']['middle_ring'] += 1
            elif 'index_ring' in base_name:
                report['feature_categories']['index_ring'] += 1
        
        return report
    
    # === 【保持grad项目兼容】兼容性方法 ===
    
    def create_data_loaders(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """【保持grad项目兼容】创建数据加载器 - 兼容性方法"""
        # 存储数据以供分层训练使用
        self.X_train_scaled = X_train
        self.X_val_scaled = X_val
        self.X_test_scaled = X_test
        self.y_train_encoded = y_train
        self.y_val_encoded = y_val
        self.y_test_encoded = y_test
        
        # 返回一个示例数据加载器（保持API兼容性）
        return self.create_hierarchical_data_loaders(X_train, X_val, X_test, y_train, y_val, y_test, 'barre_detection')
    
    def build_model(self):
        """【保持grad项目兼容】构建模型 - 兼容性方法"""
        return self.build_hierarchical_models()

    def train_model(self):
        """【保持grad项目兼容】训练模型 - 兼容性方法"""
        return self.train_hierarchical_models()
    
    def evaluate_model(self):
        """【保持grad项目兼容】评估模型 - 兼容性方法"""
        return self.evaluate_hierarchical_models()

# === 【保持grad项目兼容】预测器类 ===

class HierarchicalGuitarChordPredictor:
    """【保持grad项目兼容】分层吉他和弦预测器 - 增强版"""
    
    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.models = {}
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        self.hierarchical_feature_types = None
        self.hierarchical_config = None
        self.hard_rule_config = None  # 【新增】硬规则配置
        
        self.load_model(model_path)
    
    def load_model(self, model_path):
        """【保持grad项目兼容】加载分层模型"""
        print(f"📂 加载硬规则增强分层吉他和弦模型: {model_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 恢复模型
        model_configs = checkpoint['model_configs']
        
        for stage in ['barre_detection', 'barre_submodel', 'normal_submodel']:
            if checkpoint['models'][stage] is not None:
                config = model_configs[stage]
                model = HierarchicalChordMLP(**config).to(self.device)
                model.load_state_dict(checkpoint['models'][stage])
                model.eval()
                self.models[stage] = model
        
        # 恢复预处理器和配置
        self.scaler = checkpoint['scaler']
        self.label_encoder = checkpoint['label_encoder']
        self.feature_names = checkpoint['feature_names']
        self.hierarchical_feature_types = checkpoint['hierarchical_feature_types']
        self.hierarchical_config = checkpoint['hierarchical_config']
        self.hard_rule_config = checkpoint.get('hard_rule_config', {})  # 【新增】
        
        print(f"✅ 模型加载完成，包含硬规则增强功能和手指对特征支持")
    
    def predict_chord(self, features):
        """【保持grad项目兼容】预测和弦"""
        # 创建临时的硬规则分类器实例来进行预测
        temp_classifier = HardRuleEnhancedGuitarChordClassifier()
        temp_classifier.models = self.models
        temp_classifier.scaler = self.scaler
        temp_classifier.label_encoder = self.label_encoder
        temp_classifier.feature_names = self.feature_names
        temp_classifier.hierarchical_feature_types = self.hierarchical_feature_types
        temp_classifier.hierarchical_config = self.hierarchical_config
        temp_classifier.hard_rule_config = self.hard_rule_config
        temp_classifier.device = self.device
        
        # 【关键修复】确保特征维度匹配
        expected_features = len(self.feature_names)
        if len(features) != expected_features:
            raise ValueError(f"特征维度不匹配: 输入{len(features)}个特征，期望{expected_features}个特征")
        
        # 使用硬规则增强的预测方法
        pred_chord, confidence, path = temp_classifier.predict_with_fallback(features)
        
        return {
            'chord': pred_chord,
            'confidence': confidence,
            'path': path
        }

# === 主程序 ===

def main():
    """主程序入口"""
    print("🎸 硬规则增强的Grad项目分层吉他和弦分类器 - 支持手指对特征")
    print("=" * 60)
    
    csv_path = "results/preprocessing_result/chord_features_hierarchical_results_mediapipe/guitar_chord_hierarchical_features_mediapipe.csv"
    
    # 提供CPU强制模式选项
    force_cpu = False
    if torch.cuda.is_available():
        try:
            choice = input("\n⚠️ 检测到CUDA错误风险。是否强制使用CPU模式？(y/n，推荐y): ").lower().strip()
            if choice == 'y' or choice == 'yes':
                force_cpu = True
                print("🖥️ 已选择CPU模式")
            else:
                print("⚡ 继续使用GPU模式（如遇CUDA错误将自动重试CPU模式）")
        except KeyboardInterrupt:
            print("\n👋 用户取消操作")
            return
    
    try:
        # 创建硬规则增强分层分类器
        if force_cpu:
            # 强制CPU模式
            classifier = HardRuleEnhancedGuitarChordClassifier(save_dir="results/model_result/guitar_chord_hierarchical_models_mediapipe")
            classifier.device = torch.device('cpu')
            print("🖥️ 强制使用CPU模式")
        else:
            classifier = HardRuleEnhancedGuitarChordClassifier(save_dir="results/model_result/guitar_chord_hierarchical_models_mediapipe")
        
        # 加载数据
        X, y = classifier.load_data(csv_path)
        
        # 预处理
        X_train, X_val, X_test, y_train, y_val, y_test = classifier.preprocess_data(X, y)
        
        # 创建数据加载器（兼容性）
        train_loader, val_loader, test_loader = classifier.create_data_loaders(
            X_train, X_val, X_test, y_train, y_val, y_test
        )
        
        # 训练分层模型
        models = classifier.train_hierarchical_models()
        
        # 评估分层模型
        accuracy, predictions, labels, confidences = classifier.evaluate_hierarchical_models()
        
        # 【新增】分析手指对特征效果
        print("\n" + "="*60)
        print("🤝 分析手指对特征的效果...")
        print("="*60)
        
        finger_pair_report = classifier.get_finger_pair_feature_effectiveness_report()
        print(f"📊 手指对特征效果报告:")
        print(f"   手指对特征数量: {finger_pair_report['finger_pair_feature_count']} 个")
        print(f"   占总特征比例: {finger_pair_report['finger_pair_percentage']:.1f}%")
        print(f"   增强使用率: {finger_pair_report['enhancement_usage_rate']:.1f}%")
        print(f"   特征分布:")
        for pair_type, count in finger_pair_report['feature_categories'].items():
            print(f"     {pair_type}: {count} 个")

        # 保存模型
        model_path = classifier.save_model(filename="hard_rule_enhanced_hierarchical_chord_with_finger_pairs.pth")
        
        # 绘制结果
        plot_path = classifier.plot_results()
        
        print(f"\n🎊 硬规则增强分层训练完成！")
        print(f"📊 最终整体准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"💾 模型文件: {model_path}")
        print(f"📈 结果图像: {plot_path}")
        
        # 显示硬规则统计
        stats = classifier.get_hard_rule_statistics()
        print(f"\n🔧 硬规则使用统计:")
        print(f"   硬规则成功率: {stats['hard_rule_success_rate']*100:.1f}%")
        print(f"   ML回退率: {stats['ml_fallback_rate']*100:.1f}%")
        print(f"   【NEW】手指对特征增强率: {stats['finger_pair_enhancement_rate']*100:.1f}%")
        
        # 测试预测功能
        print(f"\n🔍 测试硬规则增强预测功能...")
        test_enhanced_prediction_functionality(model_path, csv_path)
        
    except Exception as e:
        error_msg = str(e)
        print(f"\n❌ 训练过程中出错: {error_msg}")
        
        # CUDA错误的特殊处理
        if "CUDA" in error_msg or "device-side assert" in error_msg:
            print(f"\n🚨 检测到CUDA相关错误！")
            print(f"📋 可能的原因:")
            print(f"   1. GPU内存不足")
            print(f"   2. 标签数据异常")
            print(f"   3. CUDA驱动版本问题")
            print(f"\n🔧 建议的解决方案:")
            print(f"   1. 重启程序并选择CPU模式")
            print(f"   2. 设置环境变量: set CUDA_LAUNCH_BLOCKING=1")
            print(f"   3. 检查数据质量")
            
            # 自动尝试CPU模式
            if not force_cpu:
                try:
                    retry_choice = input("\n🔄 是否自动重试CPU模式？(y/n): ").lower().strip()
                    if retry_choice == 'y' or retry_choice == 'yes':
                        print("\n🔄 正在尝试CPU模式...")
                        main_cpu_fallback()
                        return
                except KeyboardInterrupt:
                    print("\n👋 用户取消重试")
        
        import traceback
        traceback.print_exc()

def main_cpu_fallback():
    """CPU强制模式"""
    print("\n🖥️ CPU强制模式启动")
    print("="*40)
    
    csv_path = "results/preprocessing_result/chord_features_hierarchical_results_mediapipe/guitar_chord_hierarchical_features_mediapipe.csv"
    
    try:
        # 强制使用CPU
        torch.cuda.is_available = lambda: False  # 临时禁用CUDA
        
        classifier = HardRuleEnhancedGuitarChordClassifier(save_dir="guitar_chord_hierarchical_models_cpu")
        classifier.device = torch.device('cpu')
        
        # 调整CPU模式的训练配置
        classifier.train_config['batch_size'] = 8   # 更小的batch size
        classifier.train_config['epochs'] = 60      # 减少轮数
        
        print(f"🖥️ CPU模式配置: batch_size={classifier.train_config['batch_size']}, epochs={classifier.train_config['epochs']}")
        
        # 训练流程
        X, y = classifier.load_data(csv_path)
        X_train, X_val, X_test, y_train, y_val, y_test = classifier.preprocess_data(X, y)
        train_loader, val_loader, test_loader = classifier.create_data_loaders(
            X_train, X_val, X_test, y_train, y_val, y_test
        )
        
        models = classifier.train_hierarchical_models()
        accuracy, predictions, labels, confidences = classifier.evaluate_hierarchical_models()
        
        model_path = classifier.save_model(filename="hard_rule_enhanced_hierarchical_chord_cpu_with_finger_pairs.pth")
        plot_path = classifier.plot_results()
        
        print(f"\n🎊 CPU模式训练完成！")
        print(f"📊 最终整体准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"💾 CPU模型文件: {model_path}")
        
        # 显示硬规则统计
        stats = classifier.get_hard_rule_statistics()
        print(f"\n🔧 硬规则使用统计:")
        print(f"   硬规则成功率: {stats['hard_rule_success_rate']*100:.1f}%")
        print(f"   ML回退率: {stats['ml_fallback_rate']*100:.1f}%")
        print(f"   【NEW】手指对特征增强率: {stats['finger_pair_enhancement_rate']*100:.1f}%")
        
    except Exception as cpu_error:
        print(f"❌ CPU模式也失败了: {cpu_error}")
        print("请检查数据文件或代码问题")
        import traceback
        traceback.print_exc()

def test_enhanced_prediction_functionality(model_path, csv_path):
    """测试硬规则增强预测功能"""
    print("🎯 测试硬规则增强吉他和弦预测功能")
    print("-" * 60)
    
    try:
        # 创建预测器
        predictor = HierarchicalGuitarChordPredictor(model_path)
        
        # 加载测试数据
        df = pd.read_csv(csv_path)
        
        # 数据质量检查
        print("🔍 数据质量检查:")
        # 【关键修复】确保与训练时的exclude_columns完全一致
        exclude_columns = [
            'sample_id', 'json_file', 'original_sample_name',
            'detection_confidence', 'detection_method',
            'coordinate_system', 'chord_group', 'uses_pinky', 'chord_label'
        ]
        
        # 获取所有可能的特征列
        potential_feature_columns = [col for col in df.columns if col not in exclude_columns]
        
        # 过滤出真正的数值列
        feature_columns = []
        for col in potential_feature_columns:
            try:
                pd.to_numeric(df[col], errors='raise')
                feature_columns.append(col)
            except (ValueError, TypeError):
                print(f"   ⚠️ 跳过非数值列: {col}")
        
        print(f"   ✅ 选择了 {len(feature_columns)} 个数值特征列")
        
        # 确保数据类型正确
        try:
            X_raw = df[feature_columns].select_dtypes(include=[np.number]).values.astype(np.float64)
        except Exception as e:
            print(f"   ⚠️ 数据类型转换警告: {e}")
            X_raw = []
            for col in feature_columns:
                try:
                    col_data = pd.to_numeric(df[col], errors='coerce').values.astype(np.float64)
                    X_raw.append(col_data)
                except:
                    print(f"   ❌ 跳过问题列: {col}")
            
            if X_raw:
                X_raw = np.column_stack(X_raw)
            else:
                raise ValueError("没有有效的数值特征列")
        
        y_raw = df['chord_label'].values
        
        # 过滤完整数据
        valid_mask = y_raw != 'complete'
        X_clean = X_raw[valid_mask]
        y_clean = y_raw[valid_mask]
        
        print(f"   ✅ 数据维度: {X_clean.shape}")
        print(f"   ✅ 有效标签: {np.unique(y_clean)}")
        
        # 测试多个样本
        test_indices = [0, 10, 20, 30, 40]
        
        print(f"\n🔬 测试硬规则增强预测 (支持手指对特征):")
        
        for i, idx in enumerate(test_indices):
            if idx < len(X_clean):
                features = X_clean[idx]
                true_label = y_clean[idx]
                
                result = predictor.predict_chord(features)
                
                print(f"\n  样本 {i+1} (索引{idx}):")
                print(f"    真实标签: {true_label}")
                print(f"    预测结果: {result['chord']}")
                print(f"    置信度: {result['confidence']:.3f}")
                print(f"    预测路径: {result['path']}")
                
                # 判断预测是否正确
                correct = "✅" if result['chord'] == true_label else "❌"
                print(f"    {correct} 预测{'正确' if result['chord'] == true_label else '错误'}")
        
        print(f"\n🎊 硬规则增强预测功能测试完成！")
        print(f"🤝 成功支持69个手指对距离特征的分析和预测")
        
    except Exception as e:
        print(f"❌ 预测功能测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
    # """简化版本 - 直接分析已训练模型"""
    
    # from feature_importance import check_new_features_effectiveness, validate_feature_statistics
    # import pandas as pd
    
    # # 文件路径
    # model_path = "guitar_chord_hierarchical_models/hard_rule_enhanced_hierarchical_chord_with_finger_pairs.pth"
    # csv_path = "chord_features_hierarchical_results/guitar_chord_hierarchical_features.csv"
    
    # print("🔍 加载模型和数据进行特征重要性分析...")
    
    # # 创建分类器实例
    # classifier = HardRuleEnhancedGuitarChordClassifier()
    
    # # 加载数据初始化特征名称
    # X, y = classifier.load_data(csv_path)
    # X_train, X_val, X_test, y_train, y_val, y_test = classifier.preprocess_data(X, y)
    
    # # 加载训练好的模型
    # checkpoint = torch.load(model_path, map_location=classifier.device)
    # classifier.scaler = checkpoint['scaler'] 
    # classifier.label_encoder = checkpoint['label_encoder']
    # classifier.feature_names = checkpoint['feature_names']
    # classifier.hierarchical_feature_types = checkpoint['hierarchical_feature_types']
    
    # # 重建并加载模型
    # classifier.build_hierarchical_models()
    # for stage, model in classifier.models.items():
    #     if checkpoint['models'][stage] is not None:
    #         model.load_state_dict(checkpoint['models'][stage])
    #         model.eval()
    
    # print("✅ 模型加载完成，开始分析...")
    
    # # 验证特征统计是否正确
    # stats = validate_feature_statistics(classifier.feature_names)

    # # 如果统计正确，再进行模型分析
    # if stats['total_finger_pairs'] == stats['index_ring_count'] + stats['index_middle_count'] + stats['middle_ring_count']:
    #     importance_results = check_new_features_effectiveness(classifier, X_test, y_test)

    
    # print("🎊 分析完成！结果已保存到 feature_analysis/ 目录")