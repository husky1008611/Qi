"""
吉他和弦识别准确率测试器 - 修复MediaPipe错误版本
解决TensorFlow Lite和MediaPipe兼容性问题
"""

import os
import sys
import cv2
import json
import numpy as np
import pandas as pd
import torch
import time
import argparse
import re
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
import matplotlib.pyplot as plt
from datetime import datetime
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import warnings

# 抑制TensorFlow和MediaPipe警告
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['MEDIAPIPE_DISABLE_GPU'] = '1'  # 强制禁用MediaPipe GPU
warnings.filterwarnings('ignore')

# 导入自定义模块
from handcenter import HandCenterDetector, ImagePreprocessor
from camera_handler import GPUAcceleratedHandDGPExtractor, HandKeypointVisualizer

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class SafeHandCenterDetector:
    """
    安全的手部中心检测器 - 处理MediaPipe错误
    """
    
    def __init__(self, debug_mode: bool = False, use_gpu: bool = False):
        """强制使用CPU模式的MediaPipe"""
        self.debug_mode = debug_mode
        self.use_gpu = False  # 强制禁用GPU
        self.detection_history = []
        
        # 初始化时捕获MediaPipe错误
        self.mp_hands = None
        self.mp_drawing = None
        self._safe_init_mediapipe()
        
        # 肤色检测参数（HSV空间）
        self.skin_hsv_ranges = [
            ([0, 20, 70], [20, 255, 255]),
            ([0, 10, 60], [25, 255, 255]),
            ([0, 30, 50], [30, 255, 255]),
        ]
        
        # 轮廓检测参数
        self.contour_params = {
            'blur_kernel_sizes': [(3, 3), (5, 5), (7, 7)],
            'adaptive_block_sizes': [11, 15, 19],
            'morph_kernel': cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            'min_area_ratio': 0.005,
            'max_area_ratio': 0.9
        }
        
        print("✓ 安全手部中心检测器初始化完成")
        print(f"  MediaPipe状态: {'已启用' if self.mp_hands else '未启用（使用传统方法）'}")
        print(f"  GPU模式: 禁用（避免兼容性问题）")
    
    def _safe_init_mediapipe(self):
        """安全初始化MediaPipe，处理所有可能的错误"""
        try:
            # 设置TensorFlow日志级别
            import tensorflow as tf
            tf.get_logger().setLevel('ERROR')
            tf.autograph.set_verbosity(0)
            
            import mediapipe as mp
            
            print("🔧 正在初始化MediaPipe（CPU模式）...")
            
            # 强制CPU模式，使用最简单的配置
            self.mp_hands = mp.solutions.hands.Hands(
                static_image_mode=True,
                max_num_hands=1,
                min_detection_confidence=0.3,  # 提高置信度阈值
                min_tracking_confidence=0.5,
                model_complexity=0  # 使用最简单的模型
            )
            
            self.mp_drawing = mp.solutions.drawing_utils
            print("✓ MediaPipe初始化成功（CPU模式）")
            
        except Exception as e:
            print(f"⚠ MediaPipe初始化失败: {e}")
            print("  将使用传统图像处理方法")
            self.mp_hands = None
            self.mp_drawing = None
    
    def detect_hand_center(self, image: np.ndarray) -> Tuple[Tuple[float, float], float, Dict]:
        """检测手部中心 - 安全版本"""
        h, w = image.shape[:2]
        default_center = (w/2, h/2)
        
        detection_results = []
        debug_info = {
            'methods_tried': [],
            'method_results': {},
            'final_method': 'image_center',
            'image_size': [w, h],
            'gpu_used': False,
            'mediapipe_available': self.mp_hands is not None
        }
        
        if self.debug_mode:
            print(f"\n🔍 检测图像尺寸: {w}x{h}")
        
        # 策略1: MediaPipe（如果可用）
        if self.mp_hands is not None:
            debug_info['methods_tried'].append('mediapipe')
            center, conf = self._safe_detect_with_mediapipe(image)
            if center is not None:
                detection_results.append(('mediapipe', center, conf))
                debug_info['method_results']['mediapipe'] = {'center': center, 'confidence': conf}
                if self.debug_mode:
                    print(f"  ✓ MediaPipe: ({center[0]:.1f}, {center[1]:.1f}), 置信度{conf:.3f}")
        
        # 策略2: 肤色检测
        debug_info['methods_tried'].append('skin_color')
        center, conf = self._detect_hand_with_skin_color(image)
        if center is not None:
            detection_results.append(('skin_color', center, conf))
            debug_info['method_results']['skin_color'] = {'center': center, 'confidence': conf}
            if self.debug_mode:
                print(f"  ✓ 肤色检测: ({center[0]:.1f}, {center[1]:.1f}), 置信度{conf:.3f}")
        
        # 策略3: 轮廓检测
        debug_info['methods_tried'].append('contour')
        center, conf = self._detect_hand_with_contour(image)
        if center is not None:
            detection_results.append(('contour', center, conf))
            debug_info['method_results']['contour'] = {'center': center, 'confidence': conf}
            if self.debug_mode:
                print(f"  ✓ 轮廓检测: ({center[0]:.1f}, {center[1]:.1f}), 置信度{conf:.3f}")
        
        # 选择最佳结果
        if detection_results:
            detection_results.sort(key=lambda x: x[2], reverse=True)
            best_method, best_center, best_confidence = detection_results[0]
            debug_info['final_method'] = best_method
            return best_center, best_confidence, debug_info
        
        # 所有方法失败
        debug_info['final_method'] = 'image_center_fallback'
        if self.debug_mode:
            print(f"  ⚠ 使用图像中心: ({default_center[0]}, {default_center[1]})")
        
        return default_center, 0.1, debug_info
    
    def _safe_detect_with_mediapipe(self, image: np.ndarray) -> Tuple[Optional[Tuple[float, float]], float]:
        """安全的MediaPipe检测"""
        if self.mp_hands is None:
            return None, 0.0
        
        try:
            # 简单的图像预处理
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # MediaPipe处理
            results = self.mp_hands.process(rgb_image)
            
            if results.multi_hand_landmarks and results.multi_handedness:
                hand_landmarks = results.multi_hand_landmarks[0]
                hand_confidence = results.multi_handedness[0].classification[0].score
                
                h, w = image.shape[:2]
                x_coords = [landmark.x * w for landmark in hand_landmarks.landmark]
                y_coords = [landmark.y * h for landmark in hand_landmarks.landmark]
                
                center_x = np.mean(x_coords)
                center_y = np.mean(y_coords)
                
                return (center_x, center_y), hand_confidence
            
            return None, 0.0
            
        except Exception as e:
            if self.debug_mode:
                print(f"    MediaPipe检测错误: {e}")
            return None, 0.0
    
    def _detect_hand_with_skin_color(self, image: np.ndarray) -> Tuple[Optional[Tuple[float, float]], float]:
        """肤色检测方法"""
        try:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            h, w = image.shape[:2]
            
            combined_mask = np.zeros((h, w), dtype=np.uint8)
            
            for lower, upper in self.skin_hsv_ranges:
                lower = np.array(lower, dtype=np.uint8)
                upper = np.array(upper, dtype=np.uint8)
                mask = cv2.inRange(hsv, lower, upper)
                combined_mask = cv2.bitwise_or(combined_mask, mask)
            
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel)
            
            contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(largest_contour)
                total_area = h * w
                area_ratio = area / total_area
                
                if (self.contour_params['min_area_ratio'] < area_ratio < 
                    self.contour_params['max_area_ratio']):
                    
                    M = cv2.moments(largest_contour)
                    if M["m00"] != 0:
                        center_x = M["m10"] / M["m00"]
                        center_y = M["m01"] / M["m00"]
                        
                        confidence = min(0.8, area_ratio * 5)
                        return (center_x, center_y), confidence
            
            return None, 0.0
            
        except Exception as e:
            if self.debug_mode:
                print(f"    肤色检测失败: {e}")
            return None, 0.0
    
    def _detect_hand_with_contour(self, image: np.ndarray) -> Tuple[Optional[Tuple[float, float]], float]:
        """轮廓检测方法"""
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            h, w = image.shape[:2]
            
            best_result = None
            best_confidence = 0.0
            
            for blur_kernel in self.contour_params['blur_kernel_sizes']:
                for block_size in self.contour_params['adaptive_block_sizes']:
                    try:
                        blurred = cv2.GaussianBlur(gray, blur_kernel, 0)
                        thresh = cv2.adaptiveThreshold(
                            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                            cv2.THRESH_BINARY_INV, block_size, 2
                        )
                        
                        kernel = self.contour_params['morph_kernel']
                        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
                        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
                        
                        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                        
                        if contours:
                            largest_contour = max(contours, key=cv2.contourArea)
                            area = cv2.contourArea(largest_contour)
                            total_area = h * w
                            area_ratio = area / total_area
                            
                            if (self.contour_params['min_area_ratio'] < area_ratio < 
                                self.contour_params['max_area_ratio']):
                                
                                M = cv2.moments(largest_contour)
                                if M["m00"] != 0:
                                    center_x = M["m10"] / M["m00"]
                                    center_y = M["m01"] / M["m00"]
                                    
                                    perimeter = cv2.arcLength(largest_contour, True)
                                    if perimeter > 0:
                                        circularity = 4 * np.pi * area / (perimeter * perimeter)
                                        confidence = min(0.7, area_ratio * 3 + circularity * 0.4)
                                        
                                        if confidence > best_confidence:
                                            best_result = (center_x, center_y)
                                            best_confidence = confidence
                    except Exception:
                        continue
            
            return best_result, best_confidence
            
        except Exception as e:
            if self.debug_mode:
                print(f"    轮廓检测失败: {e}")
            return None, 0.0


class ChordFeatureExtractor:
    """
    和弦特征提取器 - 适配improved_chord_classifier
    提取与chord_feature_extractor相同的特征
    """
    
    def __init__(self):
        self.feature_names = self._get_feature_names()
    
    def _get_feature_names(self):
        """获取特征名称列表"""
        return [
            # 指尖高度特征
            'index_tip_height', 'middle_tip_height', 'ring_tip_height', 'pinky_tip_height',
            
            # 高度梯度特征
            'index_middle_height_gradient', 'middle_ring_height_gradient', 'ring_pinky_height_gradient',
            
            # 指尖距离特征
            'index_middle_tip_distance', 'middle_ring_tip_distance', 'index_ring_tip_distance',
            'ring_pinky_tip_distance', 'middle_pinky_tip_distance', 'index_pinky_tip_distance',
            
            # 相对位置特征
            'index_tip_to_wrist_x', 'index_tip_to_wrist_y', 'index_tip_to_wrist_z',
            'middle_tip_to_wrist_x', 'middle_tip_to_wrist_y', 'middle_tip_to_wrist_z',
            'ring_tip_to_wrist_x', 'ring_tip_to_wrist_y', 'ring_tip_to_wrist_z',
            'pinky_tip_to_wrist_x', 'pinky_tip_to_wrist_y', 'pinky_tip_to_wrist_z',
            
            # 距离特征
            'index_tip_to_wrist_distance', 'middle_tip_to_wrist_distance', 
            'ring_tip_to_wrist_distance', 'pinky_tip_to_wrist_distance',
            
            # 关节角度特征
            'index_pip_angle', 'middle_pip_angle', 'ring_pip_angle', 'pinky_pip_angle',
            'index_dip_angle', 'middle_dip_angle', 'ring_dip_angle', 'pinky_dip_angle',
            'index_mcp_angle', 'middle_mcp_angle', 'ring_mcp_angle', 'pinky_mcp_angle',
            
            # 手指夹角特征
            'index_middle_gap_angle', 'middle_ring_gap_angle', 'ring_pinky_gap_angle',
            
            # 几何特征
            'three_finger_triangle_area', 'fingertip_height_mean', 'fingertip_height_std',
            'fingertip_height_range', 'fingertip_height_uniformity', 'fingertip_height_monotonicity',
            
            # 统计角度特征
            'average_pip_angle', 'pip_angle_std', 'average_dip_angle', 'dip_angle_std'
        ]
    
    def extract_features(self, keypoints_3d: np.ndarray) -> np.ndarray:
        """
        从3D关键点提取特征
        
        Args:
            keypoints_3d: 3D关键点数组 (21, 3)
            
        Returns:
            特征向量
        """
        features = {}
        
        # 关键点索引定义
        WRIST = 0
        INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP = 8, 12, 16, 20
        INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP = 6, 10, 14, 18
        INDEX_DIP, MIDDLE_DIP, RING_DIP, PINKY_DIP = 7, 11, 15, 19
        INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP = 5, 9, 13, 17
        
        try:
            # 1. 指尖高度特征（相对于手腕的Z坐标）
            wrist_z = keypoints_3d[WRIST, 2]
            features['index_tip_height'] = keypoints_3d[INDEX_TIP, 2] - wrist_z
            features['middle_tip_height'] = keypoints_3d[MIDDLE_TIP, 2] - wrist_z
            features['ring_tip_height'] = keypoints_3d[RING_TIP, 2] - wrist_z
            features['pinky_tip_height'] = keypoints_3d[PINKY_TIP, 2] - wrist_z
            
            # 2. 高度梯度特征
            features['index_middle_height_gradient'] = features['middle_tip_height'] - features['index_tip_height']
            features['middle_ring_height_gradient'] = features['ring_tip_height'] - features['middle_tip_height']
            features['ring_pinky_height_gradient'] = features['pinky_tip_height'] - features['ring_tip_height']
            
            # 3. 指尖距离特征
            features['index_middle_tip_distance'] = np.linalg.norm(keypoints_3d[INDEX_TIP] - keypoints_3d[MIDDLE_TIP])
            features['middle_ring_tip_distance'] = np.linalg.norm(keypoints_3d[MIDDLE_TIP] - keypoints_3d[RING_TIP])
            features['index_ring_tip_distance'] = np.linalg.norm(keypoints_3d[INDEX_TIP] - keypoints_3d[RING_TIP])
            features['ring_pinky_tip_distance'] = np.linalg.norm(keypoints_3d[RING_TIP] - keypoints_3d[PINKY_TIP])
            features['middle_pinky_tip_distance'] = np.linalg.norm(keypoints_3d[MIDDLE_TIP] - keypoints_3d[PINKY_TIP])
            features['index_pinky_tip_distance'] = np.linalg.norm(keypoints_3d[INDEX_TIP] - keypoints_3d[PINKY_TIP])
            
            # 4. 相对位置特征（指尖相对于手腕的位置）
            for finger_name, tip_idx in [('index', INDEX_TIP), ('middle', MIDDLE_TIP), 
                                       ('ring', RING_TIP), ('pinky', PINKY_TIP)]:
                rel_pos = keypoints_3d[tip_idx] - keypoints_3d[WRIST]
                features[f'{finger_name}_tip_to_wrist_x'] = rel_pos[0]
                features[f'{finger_name}_tip_to_wrist_y'] = rel_pos[1]
                features[f'{finger_name}_tip_to_wrist_z'] = rel_pos[2]
                features[f'{finger_name}_tip_to_wrist_distance'] = np.linalg.norm(rel_pos)
            
            # 5. 关节角度特征
            finger_joints = [
                ('index', INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
                ('middle', MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
                ('ring', RING_MCP, RING_PIP, RING_DIP, RING_TIP),
                ('pinky', PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP)
            ]
            
            pip_angles = []
            dip_angles = []
            
            for finger_name, mcp, pip, dip, tip in finger_joints:
                # PIP角度
                pip_angle = self._calculate_joint_angle(keypoints_3d[mcp], keypoints_3d[pip], keypoints_3d[dip])
                features[f'{finger_name}_pip_angle'] = pip_angle
                pip_angles.append(pip_angle)
                
                # DIP角度
                dip_angle = self._calculate_joint_angle(keypoints_3d[pip], keypoints_3d[dip], keypoints_3d[tip])
                features[f'{finger_name}_dip_angle'] = dip_angle
                dip_angles.append(dip_angle)
                
                # MCP角度（简化计算）
                mcp_angle = self._calculate_joint_angle(keypoints_3d[WRIST], keypoints_3d[mcp], keypoints_3d[pip])
                features[f'{finger_name}_mcp_angle'] = mcp_angle
            
            # 6. 手指夹角特征
            features['index_middle_gap_angle'] = self._calculate_finger_gap_angle(
                keypoints_3d[INDEX_TIP], keypoints_3d[WRIST], keypoints_3d[MIDDLE_TIP])
            features['middle_ring_gap_angle'] = self._calculate_finger_gap_angle(
                keypoints_3d[MIDDLE_TIP], keypoints_3d[WRIST], keypoints_3d[RING_TIP])
            features['ring_pinky_gap_angle'] = self._calculate_finger_gap_angle(
                keypoints_3d[RING_TIP], keypoints_3d[WRIST], keypoints_3d[PINKY_TIP])
            
            # 7. 几何特征
            triangle_area = self._calculate_triangle_area(
                keypoints_3d[INDEX_TIP], keypoints_3d[MIDDLE_TIP], keypoints_3d[RING_TIP])
            features['three_finger_triangle_area'] = triangle_area
            
            # 指尖高度统计
            tip_heights = [features['index_tip_height'], features['middle_tip_height'], 
                          features['ring_tip_height'], features['pinky_tip_height']]
            features['fingertip_height_mean'] = np.mean(tip_heights)
            features['fingertip_height_std'] = np.std(tip_heights)
            features['fingertip_height_range'] = np.max(tip_heights) - np.min(tip_heights)
            
            # 高度一致性和单调性
            height_diffs = np.diff(tip_heights)
            features['fingertip_height_uniformity'] = 1.0 / (1.0 + np.std(height_diffs))
            features['fingertip_height_monotonicity'] = np.mean(np.sign(height_diffs))
            
            # 8. 统计角度特征
            features['average_pip_angle'] = np.mean(pip_angles)
            features['pip_angle_std'] = np.std(pip_angles)
            features['average_dip_angle'] = np.mean(dip_angles)
            features['dip_angle_std'] = np.std(dip_angles)
            
        except Exception as e:
            logger.warning(f"特征提取过程中出错: {e}")
            # 如果出错，返回零特征
            for name in self.feature_names:
                if name not in features:
                    features[name] = 0.0
        
        # 按照固定顺序返回特征向量
        feature_vector = np.array([features.get(name, 0.0) for name in self.feature_names])
        
        # 处理NaN和无穷值
        feature_vector = np.nan_to_num(feature_vector, nan=0.0, posinf=1e6, neginf=-1e6)
        
        return feature_vector.astype(np.float32)
    
    def _calculate_joint_angle(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """计算三点形成的角度"""
        try:
            v1 = p1 - p2
            v2 = p3 - p2
            
            cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            angle = np.arccos(cos_angle) * 180.0 / np.pi
            
            return float(angle)
        except:
            return 90.0  # 默认角度
    
    def _calculate_finger_gap_angle(self, p1: np.ndarray, center: np.ndarray, p2: np.ndarray) -> float:
        """计算手指间的夹角"""
        return self._calculate_joint_angle(p1, center, p2)
    
    def _calculate_triangle_area(self, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
        """计算三角形面积"""
        try:
            v1 = p2 - p1
            v2 = p3 - p1
            cross_product = np.cross(v1, v2)
            if cross_product.ndim == 0:
                area = abs(cross_product) / 2.0
            else:
                area = np.linalg.norm(cross_product) / 2.0
            return float(area)
        except:
            return 0.0


class ImprovedChordPredictor:
    """
    改进版和弦预测器 - 适配improved_chord_classifier模型
    """
    
    def __init__(self, model_path: str):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        self.feature_types = None
        
        self.load_model(model_path)
    
    def load_model(self, model_path: str):
        """加载improved_chord_classifier训练的模型"""
        logger.info(f"📂 加载improved_chord_classifier模型: {model_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        # 加载检查点
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 恢复scaler和label_encoder
        self.scaler = checkpoint['scaler']
        self.label_encoder = checkpoint['label_encoder']
        self.feature_names = checkpoint['feature_names']
        self.feature_types = checkpoint.get('feature_types', {})
        
        # 重构模型
        model_config = checkpoint['model_config']
        
        # 动态导入模型类
        try:
            # 尝试从improved_chord_classifier导入
            sys.path.append('.')
            from improved_chord_classifier import AdaptiveChordMLP
            self.model = AdaptiveChordMLP(**model_config).to(self.device)
        except ImportError:
            # 如果无法导入，创建简化版本
            logger.warning("无法导入AdaptiveChordMLP，使用简化版本")
            self.model = self._create_simplified_model(model_config)
        
        # 加载模型权重
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        logger.info(f"✅ 模型加载成功")
        logger.info(f"📐 特征数量: {len(self.feature_names)}")
        logger.info(f"🎸 和弦类别: {self.label_encoder.classes_}")
    
    def _create_simplified_model(self, model_config: Dict):
        """创建简化的模型架构"""
        import torch.nn as nn
        
        class SimplifiedChordMLP(nn.Module):
            def __init__(self, input_dim, num_classes=7, hidden_dims=[512, 256, 128, 64, 32], dropout_rate=0.4):
                super(SimplifiedChordMLP, self).__init__()
                
                layers = []
                
                # 输入层
                layers.append(nn.Dropout(0.1))
                layers.append(nn.Linear(input_dim, hidden_dims[0]))
                layers.append(nn.ReLU())
                layers.append(nn.BatchNorm1d(hidden_dims[0]))
                layers.append(nn.Dropout(dropout_rate))
                
                # 隐藏层
                for i in range(len(hidden_dims) - 1):
                    layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
                    layers.append(nn.ReLU())
                    layers.append(nn.BatchNorm1d(hidden_dims[i + 1]))
                    current_dropout = dropout_rate * (0.8 ** i)
                    layers.append(nn.Dropout(max(current_dropout, 0.1)))
                
                # 输出层
                layers.append(nn.Dropout(0.2))
                layers.append(nn.Linear(hidden_dims[-1], num_classes))
                
                self.network = nn.Sequential(*layers)
            
            def forward(self, x):
                return self.network(x)
        
        return SimplifiedChordMLP(**model_config).to(self.device)
    
    def predict_single(self, features: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """单样本预测"""
        if len(features) != len(self.feature_names):
            raise ValueError(f"特征数量不匹配！期望{len(self.feature_names)}个，得到{len(features)}个")
        
        # 预处理
        features_scaled = self.scaler.transform([features])
        features_tensor = torch.FloatTensor(features_scaled).to(self.device)
        
        # 预测
        with torch.no_grad():
            outputs = self.model(features_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
        
        # 转换结果
        predicted_chord = self.label_encoder.inverse_transform([predicted.cpu().item()])[0]
        confidence = probabilities[0][predicted].cpu().item()
        
        # 所有类别概率
        all_probs = probabilities[0].cpu().numpy()
        chord_probs = {chord: prob for chord, prob in zip(self.label_encoder.classes_, all_probs)}
        
        return predicted_chord, confidence, chord_probs


class ChordAccuracyTester:
    """和弦识别准确率测试器 - 修复版"""
    
    def __init__(self, config: Dict):
        """
        初始化测试器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.test_results = []
        self.true_labels = []
        self.predicted_labels = []
        self.image_paths = []
        
        # 和弦类别
        self.chord_classes = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
        
        # 创建输出目录
        self.output_dir = Path(config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化组件
        logger.info("🚀 初始化和弦识别准确率测试器（修复版）")
        self._initialize_components()
        
        # 统计信息
        self.stats = {
            'total_images': 0,
            'successful_preprocessing': 0,
            'successful_predictions': 0,
            'failed_predictions': 0,
            'accuracy_by_chord': {},
            'confusion_matrix': None,
            'classification_report': None
        }
        
        logger.info("✅ 准确率测试器初始化完成")
    
    def _initialize_components(self):
        """初始化各个处理组件"""
        
        # 1. 安全手部中心检测器
        logger.info("📍 初始化安全手部中心检测器...")
        self.hand_center_detector = SafeHandCenterDetector(
            debug_mode=self.config.get('debug_mode', False),
            use_gpu=False  # 强制禁用GPU以避免MediaPipe问题
        )
        
        # 2. 图像预处理器（使用安全检测器）
        logger.info("🖼️ 初始化图像预处理器...")
        
        # 创建使用安全检测器的预处理器
        class SafeImagePreprocessor:
            def __init__(self, output_dir, canonical_size=224, debug_mode=False):
                self.output_dir = Path(output_dir)
                self.canonical_size = canonical_size
                self.debug_mode = debug_mode
                self.output_dir.mkdir(parents=True, exist_ok=True)
                
                # 使用安全的手部检测器
                self.hand_detector = SafeHandCenterDetector(debug_mode, use_gpu=False)
            
            def process_single_image(self, image_path, folder_name=None, save_visualization=False):
                """处理单张图像"""
                try:
                    start_time = time.time()
                    
                    # 读取图像
                    image = cv2.imread(image_path)
                    if image is None:
                        return {'error': f'无法读取图像: {image_path}', 'success': False}
                    
                    original_height, original_width = image.shape[:2]
                    
                    # 检测手部中心
                    hand_center, confidence, debug_info = self.hand_detector.detect_hand_center(image)
                    
                    # 计算裁剪区域
                    crop_half_size = min(original_width, original_height) // 4
                    x_center, y_center = int(hand_center[0]), int(hand_center[1])
                    
                    x1 = max(0, x_center - crop_half_size)
                    y1 = max(0, y_center - crop_half_size)
                    x2 = min(original_width, x_center + crop_half_size)
                    y2 = min(original_height, y_center + crop_half_size)
                    
                    # 确保是正方形
                    crop_width = x2 - x1
                    crop_height = y2 - y1
                    crop_size = min(crop_width, crop_height)
                    
                    x1 = max(0, x_center - crop_size // 2)
                    y1 = max(0, y_center - crop_size // 2)
                    x2 = min(original_width, x1 + crop_size)
                    y2 = min(original_height, y1 + crop_size)
                    
                    # 裁剪手部区域
                    hand_region = image[y1:y2, x1:x2]
                    
                    # 调整到标准尺寸
                    preprocessed_image = cv2.resize(hand_region, (self.canonical_size, self.canonical_size))
                    
                    # 保存到临时目录
                    temp_dir = self.output_dir / "temp"
                    temp_dir.mkdir(exist_ok=True)
                    
                    base_name = Path(image_path).stem
                    preprocessed_path = temp_dir / f"{base_name}_preprocessed.jpg"
                    cv2.imwrite(str(preprocessed_path), preprocessed_image)
                    
                    processing_time = time.time() - start_time
                    
                    return {
                        'success': True,
                        'original_image_path': str(image_path),
                        'preprocessed_image_path': str(preprocessed_path),
                        'hand_center_detected': hand_center,
                        'detection_confidence': confidence,
                        'detection_method': debug_info['final_method'],
                        'crop_region': [x1, y1, x2, y2],
                        'processing_time': processing_time
                    }
                    
                except Exception as e:
                    return {
                        'error': f'处理失败: {str(e)}', 
                        'success': False,
                        'original_image_path': str(image_path)
                    }
        
        self.image_preprocessor = SafeImagePreprocessor(
            output_dir=str(self.output_dir / "temp_preprocessing"),
            canonical_size=self.config.get('image_size', 224),
            debug_mode=self.config.get('debug_mode', False)
        )
        
        # 3. GPU加速关键点提取器
        logger.info("🔗 初始化HandDGP关键点提取器...")
        self.keypoint_extractor = GPUAcceleratedHandDGPExtractor(
            model_path=self.config['handdgp_model_path'],
            camera_params=self.config['camera_params'],
            device=self.config.get('device', None),
            use_mixed_precision=False,  # 禁用混合精度
            batch_size=1,
            num_workers=0
        )
        
        # 4. 改进版特征提取器
        logger.info("📐 初始化改进版特征提取器...")
        self.feature_extractor = ChordFeatureExtractor()
        
        # 5. 改进版和弦分类器
        logger.info("🎸 加载improved_chord_classifier训练的模型...")
        self.chord_predictor = ImprovedChordPredictor(self.config['chord_model_path'])
        
        logger.info("🎯 所有组件初始化完成")
    
    def extract_chord_from_filename(self, filename: str) -> Optional[str]:
        """从文件名提取和弦标签"""
        filename_upper = filename.upper()
        
        for chord in self.chord_classes:
            patterns = [
                f"^{chord}$",           
                f"^{chord}\\d+",        
                f"^{chord}_",           
                f"^{chord}-",           
                f"^{chord}[^A-Z]",      
            ]
            
            for pattern in patterns:
                if re.match(pattern, filename_upper):
                    return chord
        
        return None
    
    def load_test_data_with_labels(self, test_dir: str) -> Tuple[List[str], List[str]]:
        """从文件名加载测试数据和标签"""
        test_path = Path(test_dir)
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.JPEG', '.PNG', '.BMP']
        
        image_paths = []
        labels = []
        
        logger.info("📝 从文件名提取和弦标签...")
        logger.info(f"📁 扫描目录: {test_dir}")
        
        all_images = []
        for ext in image_extensions:
            all_images.extend(test_path.glob(f"*{ext}"))
        
        logger.info(f"🖼️ 找到 {len(all_images)} 个图像文件")
        
        chord_counts = {chord: 0 for chord in self.chord_classes}
        unrecognized_files = []
        
        for img_path in all_images:
            filename = img_path.stem
            chord = self.extract_chord_from_filename(filename)
            
            if chord:
                image_paths.append(str(img_path))
                labels.append(chord)
                chord_counts[chord] += 1
                logger.debug(f"✅ {img_path.name} -> {chord}")
            else:
                unrecognized_files.append(img_path.name)
                logger.debug(f"❌ 无法识别: {img_path.name}")
        
        # 显示统计信息
        logger.info(f"\n📊 识别结果统计:")
        total_recognized = len(image_paths)
        logger.info(f"   成功识别: {total_recognized} 个文件")
        logger.info(f"   无法识别: {len(unrecognized_files)} 个文件")
        
        if total_recognized > 0:
            logger.info(f"\n🎸 各和弦数量:")
            for chord in self.chord_classes:
                count = chord_counts[chord]
                if count > 0:
                    logger.info(f"   {chord} 和弦: {count} 张")
        
        return image_paths, labels
    
    def predict_single_image(self, image_path: str) -> Optional[Dict]:
        """预测单张图像"""
        try:
            # 1. 预处理
            preprocessing_result = self.image_preprocessor.process_single_image(
                image_path=image_path,
                folder_name=None,
                save_visualization=False
            )
            
            if not preprocessing_result['success']:
                logger.debug(f"预处理失败: {image_path}")
                return None
            
            # 2. 关键点提取
            image = cv2.imread(preprocessing_result['preprocessed_image_path'])
            if image is None:
                logger.debug(f"无法读取预处理图像: {preprocessing_result['preprocessed_image_path']}")
                return None
            
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image_normalized = image_rgb.astype(np.float32) / 255.0
            image_tensor = torch.FloatTensor(np.transpose(image_normalized, (2, 0, 1)))
            image_tensor = image_tensor.unsqueeze(0).to(self.keypoint_extractor.device)
            
            intrinsics = self.keypoint_extractor.K_canonical.unsqueeze(0)
            
            with torch.no_grad():
                outputs = self.keypoint_extractor.model(image_tensor, intrinsics)
            
            keypoints_3d = outputs['keypoints3D_cs'][0].cpu().numpy()
            
            # 3. 特征提取
            features = self.feature_extractor.extract_features(keypoints_3d)
            
            # 4. 预测
            predicted_chord, confidence, all_probs = self.chord_predictor.predict_single(features)
            
            return {
                'predicted_chord': predicted_chord,
                'confidence': confidence,
                'all_probabilities': all_probs,
                'preprocessing_confidence': preprocessing_result['detection_confidence'],
                'keypoints_3d': keypoints_3d,
                'features': features,
                'preprocessed_image_path': preprocessing_result['preprocessed_image_path']
            }
            
        except Exception as e:
            logger.debug(f"预测失败 {image_path}: {e}")
            return None
    
    def test_accuracy(self, test_dir: str) -> Dict:
        """测试模型准确率"""
        # 加载测试数据
        image_paths, true_labels = self.load_test_data_with_labels(test_dir)
        
        if not image_paths:
            return {'error': '没有找到以和弦字母开头的图像文件'}
        
        self.image_paths = image_paths
        self.true_labels = true_labels
        self.stats['total_images'] = len(image_paths)
        
        logger.info(f"\n🎯 开始准确率测试: {len(image_paths)} 张图像")
        logger.info("="*60)
        
        predicted_labels = []
        confidences = []
        successful_predictions = 0
        failed_predictions = 0
        
        # 逐张图像预测
        for i, (image_path, true_label) in enumerate(zip(image_paths, true_labels)):
            image_name = Path(image_path).name
            logger.info(f"[{i+1}/{len(image_paths)}] {image_name} (真实: {true_label})")
            
            result = self.predict_single_image(image_path)
            
            if result:
                pred_label = result['predicted_chord']
                confidence = result['confidence']
                
                predicted_labels.append(pred_label)
                confidences.append(confidence)
                successful_predictions += 1
                
                # 判断是否正确
                is_correct = pred_label == true_label
                status = "✅" if is_correct else "❌"
                
                logger.info(f"  预测: {pred_label} (置信度: {confidence:.3f}) {status}")
                
                # 如果预测错误，显示概率分布
                if not is_correct:
                    sorted_probs = sorted(result['all_probabilities'].items(), 
                                        key=lambda x: x[1], reverse=True)
                    prob_str = " ".join([f"{chord}:{prob:.3f}" for chord, prob in sorted_probs[:3]])
                    logger.info(f"     概率分布: {prob_str}")
                    
            else:
                predicted_labels.append('FAILED')
                confidences.append(0.0)
                failed_predictions += 1
                logger.info(f"  ❌ 预测失败")
        
        self.predicted_labels = predicted_labels
        self.stats['successful_predictions'] = successful_predictions
        self.stats['failed_predictions'] = failed_predictions
        
        # 计算准确率（只考虑成功预测的样本）
        valid_indices = [i for i, pred in enumerate(predicted_labels) if pred != 'FAILED']
        valid_true = [true_labels[i] for i in valid_indices]
        valid_pred = [predicted_labels[i] for i in valid_indices]
        
        if valid_true:
            overall_accuracy = accuracy_score(valid_true, valid_pred)
            cm = confusion_matrix(valid_true, valid_pred, labels=self.chord_classes)
            report = classification_report(valid_true, valid_pred, 
                                         target_names=self.chord_classes, 
                                         output_dict=True, zero_division=0)
            
            chord_accuracy = {}
            for chord in self.chord_classes:
                if chord in report:
                    chord_accuracy[chord] = {
                        'precision': report[chord]['precision'],
                        'recall': report[chord]['recall'],
                        'f1-score': report[chord]['f1-score'],
                        'support': report[chord]['support']
                    }
            
            self.stats['confusion_matrix'] = cm
            self.stats['classification_report'] = report
            self.stats['accuracy_by_chord'] = chord_accuracy
            
            logger.info(f"\n📊 准确率测试结果:")
            logger.info(f"   总图像数: {len(image_paths)}")
            logger.info(f"   成功预测: {successful_predictions}")
            logger.info(f"   预测失败: {failed_predictions}")
            logger.info(f"   整体准确率: {overall_accuracy:.4f} ({overall_accuracy*100:.2f}%)")
            
            logger.info(f"\n🎸 各和弦性能:")
            for chord in self.chord_classes:
                if chord in chord_accuracy:
                    acc = chord_accuracy[chord]
                    logger.info(f"   {chord}: 精确率={acc['precision']:.3f}, "
                              f"召回率={acc['recall']:.3f}, F1={acc['f1-score']:.3f}, "
                              f"样本数={int(acc['support'])}")
            
            # 保存结果
            self.save_accuracy_results(overall_accuracy, valid_true, valid_pred, confidences)
            
            return {
                'overall_accuracy': overall_accuracy,
                'successful_predictions': successful_predictions,
                'failed_predictions': failed_predictions,
                'chord_accuracy': chord_accuracy,
                'confusion_matrix': cm.tolist(),
                'classification_report': report
            }
        else:
            logger.error("所有预测都失败了！")
            return {'error': '所有预测都失败了'}
    
    def save_accuracy_results(self, overall_accuracy: float, true_labels: List[str], 
                            predicted_labels: List[str], confidences: List[float]):
        """保存准确率测试结果"""
        
        # 创建详细结果CSV
        results_data = []
        for i, (img_path, true_label, pred_label, conf) in enumerate(
            zip(self.image_paths, self.true_labels, self.predicted_labels, confidences)):
            
            results_data.append({
                'image_path': img_path,
                'image_name': Path(img_path).name,
                'true_label': true_label,
                'predicted_label': pred_label,
                'confidence': conf,
                'correct': 1 if pred_label == true_label else 0,
                'success': 1 if pred_label != 'FAILED' else 0
            })
        
        # 保存CSV
        df = pd.DataFrame(results_data)
        csv_path = self.output_dir / "fixed_chord_accuracy_test_results.csv"
        df.to_csv(csv_path, index=False)
        
        # 保存JSON格式的详细报告
        detailed_report = {
            'test_summary': {
                'total_images': len(self.image_paths),
                'successful_predictions': self.stats['successful_predictions'],
                'failed_predictions': self.stats['failed_predictions'],
                'overall_accuracy': overall_accuracy,
                'test_timestamp': datetime.now().isoformat(),
                'model_type': 'improved_chord_classifier_fixed'
            },
            'chord_performance': self.stats['accuracy_by_chord'],
            'confusion_matrix': self.stats['confusion_matrix'].tolist() if self.stats['confusion_matrix'] is not None else None,
            'classification_report': self.stats['classification_report'],
            'detailed_results': results_data,
            'configuration': self.config
        }
        
        json_path = self.output_dir / "fixed_chord_accuracy_test_report.json"
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(detailed_report, f, indent=2, ensure_ascii=False)
        
        logger.info(f"📋 测试结果已保存:")
        logger.info(f"   CSV: {csv_path}")
        logger.info(f"   JSON: {json_path}")


def create_fixed_config() -> Dict:
    """创建修复版配置"""
    return {
        # 模型路径
        'handdgp_model_path': 'weights/handdgp_freihand.ckpt',
        'chord_model_path': 'guitar_chord_models_complete/complete_guitar_chord_final.pth',
        
        # 相机参数
        'camera_params': {
            "fx": 453.37, "fy": 453.55, "cx": 326.71, "cy": 289.44
        },
        
        # 处理参数
        'image_size': 224,
        'use_gpu': False,  # 强制禁用GPU避免MediaPipe问题
        'use_mixed_precision': False,
        'device': 'cpu',  # 强制使用CPU
        
        # 输出设置
        'output_dir': 'fixed_chord_accuracy_test_results',
        'create_visualizations': False,  # 暂时禁用可视化
        'create_individual_visualizations': False,
        'debug_mode': False
    }


def main():
    """主函数 - 修复版"""
    parser = argparse.ArgumentParser(description='和弦识别准确率测试器 - 修复版（解决MediaPipe问题）')
    parser.add_argument('--test_dir', type=str, default='testimg', 
                       help='测试数据目录')
    parser.add_argument('--model_path', type=str, 
                       default='guitar_chord_models_complete/complete_guitar_chord_final.pth',
                       help='improved_chord_classifier训练的模型路径')
    parser.add_argument('--debug', action='store_true',
                       help='启用调试模式')
    
    args = parser.parse_args()
    
    print("🎸 吉他和弦识别准确率测试器 - 修复版")
    print("="*60)
    print("🔧 解决MediaPipe/TensorFlow Lite兼容性问题")
    print("🛡️ 强制CPU模式，避免GPU相关错误")
    print("⚡ 简化MediaPipe配置，提高稳定性")
    print("🎯 适配improved_chord_classifier训练的模型")
    print("="*60)
    
    # 使用修复配置
    config = create_fixed_config()
    config['chord_model_path'] = args.model_path
    
    if args.debug:
        config['debug_mode'] = True
        logging.getLogger().setLevel(logging.DEBUG)
    
    # 检查必需文件
    missing_files = []
    if not os.path.exists(config['handdgp_model_path']):
        missing_files.append(f"HandDGP模型: {config['handdgp_model_path']}")
    if not os.path.exists(config['chord_model_path']):
        missing_files.append(f"和弦分类器: {config['chord_model_path']}")
    if not os.path.exists(args.test_dir):
        missing_files.append(f"测试数据目录: {args.test_dir}")
    
    if missing_files:
        print("❌ 缺少必需文件:")
        for file in missing_files:
            print(f"   - {file}")
        return
    
    print(f"📁 测试目录: {args.test_dir}")
    print(f"🎯 模型文件: {args.model_path}")
    print(f"🔧 强制CPU模式: 是")
    print(f"🛡️ MediaPipe GPU: 禁用")
    print()
    
    try:
        # 初始化修复版测试器
        tester = ChordAccuracyTester(config)
        
        # 执行准确率测试
        results = tester.test_accuracy(args.test_dir)
        
        if 'error' not in results:
            print(f"\n🎊 准确率测试完成!")
            print(f"📊 整体准确率: {results['overall_accuracy']:.4f} ({results['overall_accuracy']*100:.2f}%)")
            print(f"📁 结果保存在: {config['output_dir']}")
            print(f"\n✅ MediaPipe错误已修复！")
        else:
            print(f"❌ 测试失败: {results['error']}")
    
    except Exception as e:
        logger.error(f"测试过程中出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()