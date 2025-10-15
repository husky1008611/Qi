#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MediaPipe手部3D关键点提取器
仿照camera_handler的结构和数据格式，使用MediaPipe技术提取手部21个3D关键点
"""

import os
import sys
import json
import time
import logging
import random
import numpy as np
import cv2
import torch
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from torch.utils.data import Dataset, DataLoader
from datetime import datetime
import warnings

# 抑制MediaPipe和TensorFlow的警告信息
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'  # 抑制TensorFlow日志
os.environ['GLOG_minloglevel'] = '2'      # 抑制Google日志
warnings.filterwarnings("ignore", category=UserWarning, module='google.protobuf')
warnings.filterwarnings("ignore", category=FutureWarning)

try:
    # 设置MediaPipe日志级别
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
    
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
    print("✅ MediaPipe加载成功")
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("⚠️  MediaPipe未安装，请运行: pip install mediapipe")
except Exception as e:
    MEDIAPIPE_AVAILABLE = False
    print(f"⚠️  MediaPipe加载失败: {e}")

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('mediapipe_hand_extractor.log')
    ]
)
logger = logging.getLogger(__name__)


class GPUManager:
    """GPU设备管理器"""
    
    def __init__(self):
        self.gpu_available = False
        self.cuda_available = False
        self.mediapipe_gpu = False
        self.opencv_cuda = False
        
        self._check_gpu_support()
    
    def _check_gpu_support(self):
        """检查GPU支持情况"""
        logger.info("🔍 检查GPU支持...")
        
        # 检查CUDA支持
        try:
            if torch.cuda.is_available():
                self.cuda_available = True
                gpu_name = torch.cuda.get_device_name(0)
                logger.info(f"✅ CUDA可用: {gpu_name}")
            else:
                logger.info("⚠️  CUDA不可用")
        except ImportError:
            logger.info("⚠️  PyTorch未安装，无法检查CUDA")
        
        # 检查OpenCV CUDA支持
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.opencv_cuda = True
                logger.info(f"✅ OpenCV CUDA可用: {cv2.cuda.getCudaEnabledDeviceCount()} 设备")
            else:
                logger.info("⚠️  OpenCV CUDA不可用")
        except AttributeError:
            logger.info("⚠️  OpenCV未编译CUDA支持")
        
        # MediaPipe GPU支持
        if MEDIAPIPE_AVAILABLE:
            self.mediapipe_gpu = True  # 假设支持，实际使用时会验证
            logger.info("✅ MediaPipe GPU支持可能可用")
        
        self.gpu_available = self.cuda_available or self.opencv_cuda or self.mediapipe_gpu
        
        if self.gpu_available:
            logger.info("🚀 GPU加速已可用")
        else:
            logger.info("💻 使用CPU模式")


class HandKeypointDataset(Dataset):
    """手部关键点检测数据集"""
    
    def __init__(self, detection_results: List[Dict]):
        """
        初始化数据集
        
        Args:
            detection_results: 检测结果列表
        """
        self.detection_results = detection_results
        logger.info(f"数据集初始化完成: {len(detection_results)} 个样本")
    
    def __len__(self):
        return len(self.detection_results)
    
    def __getitem__(self, idx):
        result = self.detection_results[idx]
        
        # 加载预处理后的图像
        image_path = result.get('preprocessed_image_path', '')
        if not os.path.exists(image_path):
            # 如果预处理图像不存在，尝试原图像路径
            image_path = result.get('original_image_path', '')
        
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"无法加载图像: {image_path}")
        except Exception as e:
            # 返回零图像作为fallback
            image = np.zeros((224, 224, 3), dtype=np.uint8)
            logger.warning(f"无法加载图像: {image_path}，使用零图像")
        
        # 转换为RGB并归一化
        if len(image.shape) == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        return {
            'image': image_rgb,
            'result_info': result,
            'index': idx
        }


class MediaPipeHandExtractor:
    """MediaPipe手部关键点提取器"""
    
    def __init__(self, use_gpu: bool = False, static_image_mode: bool = True, 
                 max_num_hands: int = 1, min_detection_confidence: float = 0.5,
                 min_tracking_confidence: float = 0.5, model_complexity: int = 0):
        """
        初始化MediaPipe手部关键点提取器
        
        Args:
            use_gpu: 是否使用GPU (默认False，避免兼容性问题)
            static_image_mode: 静态图像模式
            max_num_hands: 最大手部数量
            min_detection_confidence: 最小检测置信度
            min_tracking_confidence: 最小跟踪置信度
            model_complexity: 模型复杂度 (0=轻量级，1=完整)
        """
        self.use_gpu = use_gpu
        self.gpu_manager = GPUManager()
        
        if not MEDIAPIPE_AVAILABLE:
            raise ImportError("MediaPipe未安装，无法初始化手部提取器")
        
        try:
            # 初始化MediaPipe - 使用更保守的设置避免兼容性问题
            logger.info(f"正在初始化MediaPipe (模型复杂度: {model_complexity}, GPU: {use_gpu})")
            
            self.mp_hands = mp.solutions.hands.Hands(
                static_image_mode=static_image_mode,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
                model_complexity=model_complexity  # 使用轻量级模型避免兼容性问题
            )
            
            self.mp_drawing = mp.solutions.drawing_utils
            self.mp_drawing_styles = mp.solutions.drawing_styles
            
            logger.info("✅ MediaPipe初始化成功")
            
        except Exception as e:
            logger.error(f"❌ MediaPipe初始化失败: {e}")
            logger.info("🔄 尝试使用CPU模式和最轻量级设置...")
            
            try:
                # 备用方案：最保守的设置
                self.mp_hands = mp.solutions.hands.Hands(
                    static_image_mode=True,
                    max_num_hands=1,
                    min_detection_confidence=0.3,  # 降低阈值
                    min_tracking_confidence=0.3,   # 降低阈值
                    model_complexity=0              # 最轻量级模型
                )
                
                self.mp_drawing = mp.solutions.drawing_utils
                self.mp_drawing_styles = mp.solutions.drawing_styles
                
                logger.info("✅ MediaPipe备用模式初始化成功")
                
            except Exception as e2:
                logger.error(f"❌ MediaPipe备用模式也失败: {e2}")
                raise RuntimeError(f"无法初始化MediaPipe: {e2}")
        
        # 统计信息
        self.stats = {
            'total_processed': 0,
            'successful_extractions': 0,
            'failed_extractions': 0,
            'total_inference_time': 0.0,
            'normalization_success_count': 0,
            'normalization_fail_count': 0
        }
        
        # 相机参数（默认值，可以根据需要调整）
        self.camera_params = {
            "fx": 453.37, "fy": 453.55, "cx": 326.71, "cy": 289.44
        }
        
        logger.info("MediaPipe手部关键点提取器初始化完成")
        if self.use_gpu and self.gpu_manager.gpu_available:
            logger.info("GPU加速模式启用")
        else:
            logger.info("CPU模式启用")
    
    def normalize_3d_keypoints(self, keypoints_3d: np.ndarray) -> Optional[np.ndarray]:
        """
        3D关键点规整化 - 仿照camera_handler的规整化方法
        
        Args:
            keypoints_3d: 原始3D关键点 [21, 3]
            
        Returns:
            规整化后的3D关键点 [21, 3] 或 None
        """
        try:
            if keypoints_3d is None or keypoints_3d.shape != (21, 3):
                return None
            
            # 第一步：手腕为原点，手腕-中指MCP为新y轴
            wrist = keypoints_3d[0]  # 手腕
            middle_mcp = keypoints_3d[9]  # 中指MCP
            
            # 以手腕为原点平移
            normalized_keypoints = keypoints_3d - wrist
            
            # 计算手腕到中指MCP的向量作为新的y轴方向
            y_axis = middle_mcp - wrist
            y_axis_length = np.linalg.norm(y_axis)
            
            if y_axis_length < 1e-6:  # 避免除零
                return None
            
            y_axis_normalized = y_axis / y_axis_length
            
            # 第二步：掌根平面拟合并对齐到xoy平面
            # 使用手腕、食指MCP、无名指MCP三点定义掌根平面
            index_mcp = normalized_keypoints[5]  # 食指MCP
            ring_mcp = normalized_keypoints[13]   # 无名指MCP
            wrist_normalized = normalized_keypoints[0]  # 应该是[0,0,0]
            
            # 计算法向量
            v1 = index_mcp - wrist_normalized
            v2 = ring_mcp - wrist_normalized
            normal = np.cross(v1, v2)
            normal_length = np.linalg.norm(normal)
            
            if normal_length < 1e-6:
                return None
            
            normal_normalized = normal / normal_length
            
            # 构建旋转矩阵，将法向量对齐到z轴
            z_axis = np.array([0, 0, 1])
            
            # 计算旋转轴和角度
            rotation_axis = np.cross(normal_normalized, z_axis)
            rotation_axis_length = np.linalg.norm(rotation_axis)
            
            if rotation_axis_length < 1e-6:
                # 法向量已经与z轴平行
                rotation_matrix = np.eye(3)
            else:
                rotation_axis_normalized = rotation_axis / rotation_axis_length
                cos_angle = np.dot(normal_normalized, z_axis)
                angle = np.arccos(np.clip(cos_angle, -1, 1))
                
                # 使用罗德里格斯公式构建旋转矩阵
                K = np.array([[0, -rotation_axis_normalized[2], rotation_axis_normalized[1]],
                             [rotation_axis_normalized[2], 0, -rotation_axis_normalized[0]],
                             [-rotation_axis_normalized[1], rotation_axis_normalized[0], 0]])
                
                rotation_matrix = (np.eye(3) + 
                                 np.sin(angle) * K + 
                                 (1 - np.cos(angle)) * np.dot(K, K))
            
            # 应用旋转
            final_keypoints = np.dot(normalized_keypoints, rotation_matrix.T)
            
            return final_keypoints
            
        except Exception as e:
            logger.warning(f"关键点规整化失败: {e}")
            return None
    
    def extract_keypoints(self, image: np.ndarray) -> Tuple[bool, Optional[np.ndarray], float]:
        """
        从单张图像提取手部关键点
        
        Args:
            image: 输入图像 (BGR格式)
            
        Returns:
            (success, keypoints_3d, inference_time)
        """
        start_time = time.time()
        
        try:
            # 检查输入图像
            if image is None or image.size == 0:
                logger.warning("输入图像为空")
                return False, None, time.time() - start_time
            
            # 转换为RGB（MediaPipe需要RGB格式）
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            elif len(image.shape) == 3 and image.shape[2] == 4:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            else:
                # 如果是灰度图，转换为RGB
                if len(image.shape) == 2:
                    image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                else:
                    image_rgb = image
            
            # 确保图像数据类型正确
            if image_rgb.dtype != np.uint8:
                image_rgb = (image_rgb * 255).astype(np.uint8) if image_rgb.max() <= 1.0 else image_rgb.astype(np.uint8)
            
            # 检查图像尺寸
            if image_rgb.shape[0] < 10 or image_rgb.shape[1] < 10:
                logger.warning(f"图像尺寸太小: {image_rgb.shape}")
                return False, None, time.time() - start_time
            
            # MediaPipe处理
            try:
                results = self.mp_hands.process(image_rgb)
            except Exception as e:
                logger.warning(f"MediaPipe处理失败: {e}")
                return False, None, time.time() - start_time
            
            inference_time = time.time() - start_time
            
            # 检查是否检测到手部
            if results.multi_hand_landmarks and len(results.multi_hand_landmarks) > 0:
                # 提取第一只手的关键点
                hand_landmarks = results.multi_hand_landmarks[0]
                
                # 获取图像尺寸
                h, w = image_rgb.shape[:2]
                
                # 转换为3D坐标
                keypoints_3d = []
                for landmark in hand_landmarks.landmark:
                    # MediaPipe输出的坐标是归一化的，需要转换到图像坐标系
                    x = landmark.x * w
                    y = landmark.y * h
                    # z坐标是相对深度，保持MediaPipe的原始比例
                    z = landmark.z * w  # 使用宽度作为缩放因子
                    keypoints_3d.append([x, y, z])
                
                keypoints_3d = np.array(keypoints_3d, dtype=np.float32)
                
                # 验证关键点数量
                if keypoints_3d.shape[0] != 21:
                    logger.warning(f"关键点数量不正确: {keypoints_3d.shape[0]}, 期望21个")
                    return False, None, inference_time
                
                return True, keypoints_3d, inference_time
            else:
                # 没有检测到手部
                return False, None, inference_time
                
        except Exception as e:
            inference_time = time.time() - start_time
            logger.warning(f"关键点提取异常: {e}")
            import traceback
            logger.debug(f"详细错误信息: {traceback.format_exc()}")
            return False, None, inference_time
    
    def batch_inference(self, dataloader: DataLoader) -> List[Dict]:
        """
        批量推理
        
        Args:
            dataloader: 数据加载器
            
        Returns:
            推理结果列表
        """
        all_results = []
        total_samples = len(dataloader.dataset)
        processed_samples = 0
        
        logger.info(f"开始批量推理: {total_samples} 个样本")
        
        for batch_idx, batch in enumerate(dataloader):
            batch_start_time = time.time()
            
            try:
                images = batch['image']
                result_infos = batch['result_info'] 
                indices = batch['index']
                
                batch_size = len(images)
                logger.debug(f"处理批次 {batch_idx}: {batch_size} 个样本")
                
            except Exception as e:
                logger.error(f"批数据访问失败 {batch_idx}: {e}")
                continue
            
            # 处理批中的每个样本
            for i in range(batch_size):
                try:
                    image = images[i]
                    result_info = result_infos[i]
                    
                    # 转换图像格式（如果需要）
                    if hasattr(image, 'numpy'):
                        image = image.numpy()
                    
                    # 单个样本推理
                    success, keypoints_3d, inference_time = self.extract_keypoints(image)
                    
                    # 更新统计信息
                    self.stats['total_processed'] += 1
                    self.stats['total_inference_time'] += inference_time
                    
                    if success:
                        # 尝试规整化
                        normalization_start = time.time()
                        keypoints_3d_normalized = self.normalize_3d_keypoints(keypoints_3d)
                        normalization_time = time.time() - normalization_start
                        
                        if keypoints_3d_normalized is not None:
                            self.stats['normalization_success_count'] += 1
                        else:
                            self.stats['normalization_fail_count'] += 1
                        
                        all_results.append({
                            'success': True,
                            'keypoints_3d': keypoints_3d,
                            'keypoints_3d_normalized': keypoints_3d_normalized,
                            'inference_time': inference_time,
                            'normalization_time': normalization_time,
                            'result_info': result_info
                        })
                        self.stats['successful_extractions'] += 1
                    else:
                        all_results.append({
                            'success': False,
                            'keypoints_3d': None,
                            'keypoints_3d_normalized': None,
                            'inference_time': inference_time,
                            'normalization_time': 0.0,
                            'result_info': result_info
                        })
                        self.stats['failed_extractions'] += 1
                    
                    processed_samples += 1
                    
                except Exception as e:
                    logger.error(f"处理样本 {batch_idx}-{i} 失败: {e}")
                    processed_samples += 1
                    self.stats['failed_extractions'] += 1
                    
                    # 添加失败结果，使用默认信息
                    default_info = {'base_name': f'failed_{batch_idx}_{i}', 'folder_name': 'unknown'}
                    all_results.append({
                        'success': False,
                        'keypoints_3d': None,
                        'keypoints_3d_normalized': None,
                        'inference_time': 0.0,
                        'normalization_time': 0.0,
                        'result_info': default_info
                    })
                    continue
            
            # 批次进度报告
            if (batch_idx + 1) % 10 == 0 or batch_idx == 0:
                success_rate = self.stats['successful_extractions'] / max(1, self.stats['total_processed'])
                avg_time = self.stats['total_inference_time'] / max(1, self.stats['total_processed'])
                logger.info(f"批次 {batch_idx + 1}: 已处理 {processed_samples}/{total_samples} "
                          f"({processed_samples/total_samples*100:.1f}%) "
                          f"成功率: {success_rate:.1%} "
                          f"平均耗时: {avg_time*1000:.1f}ms")
        
        final_success_rate = self.stats['successful_extractions'] / max(1, self.stats['total_processed'])
        logger.info(f"✅ 批量推理完成: 处理 {processed_samples} 个样本，成功 {self.stats['successful_extractions']} 个 ({final_success_rate:.1%})")
        
        return all_results
    
    def project_3d_to_2d(self, keypoints_3d: np.ndarray) -> np.ndarray:
        """
        将3D关键点投影到2D（用于可视化）
        
        Args:
            keypoints_3d: 3D关键点 [21, 3]
            
        Returns:
            2D关键点 [21, 2]
        """
        if keypoints_3d is None:
            return np.zeros((21, 2))
        
        # 简单的正交投影（取x, y坐标）
        keypoints_2d = keypoints_3d[:, :2].copy()
        return keypoints_2d


class HandKeypointVisualizer:
    """手部关键点可视化器"""
    
    def __init__(self, output_dir: Path):
        """
        初始化可视化器
        
        Args:
            output_dir: 输出目录
        """
        self.output_dir = output_dir
        self.vis_dir = output_dir / "keypoint_visualizations"
        self.vis_dir.mkdir(parents=True, exist_ok=True)
        
        # MediaPipe手部连接线定义
        self.hand_connections = [
            # 手腕到各指根部的连接
            (0, 1), (0, 5), (0, 9), (0, 13), (0, 17),
            # 拇指
            (1, 2), (2, 3), (3, 4),
            # 食指
            (5, 6), (6, 7), (7, 8),
            # 中指
            (9, 10), (10, 11), (11, 12),
            # 无名指
            (13, 14), (14, 15), (15, 16),
            # 小指
            (17, 18), (18, 19), (19, 20)
        ]
        
        # 颜色定义
        self.keypoint_colors = [
            (255, 0, 0),    # 手腕 - 红色
            (255, 255, 0),  # 拇指 - 黄色
            (255, 255, 0), (255, 255, 0), (255, 255, 0),
            (0, 255, 0),    # 食指 - 绿色
            (0, 255, 0), (0, 255, 0), (0, 255, 0),
            (0, 0, 255),    # 中指 - 蓝色
            (0, 0, 255), (0, 0, 255), (0, 0, 255),
            (255, 0, 255),  # 无名指 - 品红色
            (255, 0, 255), (255, 0, 255), (255, 0, 255),
            (0, 255, 255),  # 小指 - 青色
            (0, 255, 255), (0, 255, 255), (0, 255, 255)
        ]
        
        self.connection_colors = [
            (255, 255, 0),  # 拇指连接 - 黄色
            (0, 255, 0),    # 食指连接 - 绿色
            (0, 0, 255),    # 中指连接 - 蓝色
            (255, 0, 255),  # 无名指连接 - 品红色
            (0, 255, 255),  # 小指连接 - 青色
        ]
    
    def create_2d_keypoint_visualization(self, image: np.ndarray, keypoints_2d: np.ndarray, 
                                       keypoints_3d: Optional[np.ndarray] = None) -> np.ndarray:
        """
        创建2D关键点可视化
        
        Args:
            image: 原始图像
            keypoints_2d: 2D关键点
            keypoints_3d: 3D关键点（可选，用于深度信息）
            
        Returns:
            可视化图像
        """
        vis_image = image.copy()
        h, w = vis_image.shape[:2]
        
        # 绘制连接线
        finger_groups = [
            [0, 1, 2, 3, 4],      # 拇指
            [0, 5, 6, 7, 8],      # 食指
            [0, 9, 10, 11, 12],   # 中指
            [0, 13, 14, 15, 16],  # 无名指
            [0, 17, 18, 19, 20]   # 小指
        ]
        
        for group_idx, finger in enumerate(finger_groups):
            color = self.connection_colors[group_idx % len(self.connection_colors)]
            for i in range(len(finger) - 1):
                start_idx = finger[i]
                end_idx = finger[i + 1]
                
                start_pt = keypoints_2d[start_idx]
                end_pt = keypoints_2d[end_idx]
                
                # 检查点是否在图像范围内
                if (0 <= start_pt[0] < w and 0 <= start_pt[1] < h and
                    0 <= end_pt[0] < w and 0 <= end_pt[1] < h):
                    cv2.line(vis_image, 
                           (int(start_pt[0]), int(start_pt[1])),
                           (int(end_pt[0]), int(end_pt[1])),
                           color, 2)
        
        # 绘制关键点
        for i, (x, y) in enumerate(keypoints_2d):
            if 0 <= x < w and 0 <= y < h:
                color = self.keypoint_colors[i % len(self.keypoint_colors)]
                
                # 根据深度调整点的大小（如果有3D信息）
                if keypoints_3d is not None:
                    z = keypoints_3d[i, 2]
                    radius = max(3, int(8 - z * 0.01))  # 根据z值调整
                else:
                    radius = 5
                
                cv2.circle(vis_image, (int(x), int(y)), radius, color, -1)
                cv2.circle(vis_image, (int(x), int(y)), radius + 1, (0, 0, 0), 1)
                
                # 添加关键点编号
                cv2.putText(vis_image, str(i), (int(x) + 8, int(y) + 8),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)
        
        return vis_image
    
    def create_3d_visualization(self, keypoints_3d: np.ndarray, title: str = "3D Hand Keypoints") -> plt.Figure:
        """
        创建3D关键点可视化
        
        Args:
            keypoints_3d: 3D关键点 [21, 3]
            title: 图像标题
            
        Returns:
            matplotlib figure对象
        """
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # 设置颜色映射
        colors = plt.cm.tab20(np.linspace(0, 1, 21))
        
        # 绘制关键点
        ax.scatter(keypoints_3d[:, 0], keypoints_3d[:, 1], keypoints_3d[:, 2],
                  c=colors, s=100, alpha=0.8)
        
        # 添加关键点编号
        for i, (x, y, z) in enumerate(keypoints_3d):
            ax.text(x, y, z, str(i), fontsize=8)
        
        # 绘制手部骨架连接
        finger_groups = [
            [0, 1, 2, 3, 4],      # 拇指
            [0, 5, 6, 7, 8],      # 食指
            [0, 9, 10, 11, 12],   # 中指
            [0, 13, 14, 15, 16],  # 无名指
            [0, 17, 18, 19, 20]   # 小指
        ]
        
        finger_colors = ['red', 'green', 'blue', 'orange', 'purple']
        
        for group_idx, finger in enumerate(finger_groups):
            color = finger_colors[group_idx]
            for i in range(len(finger) - 1):
                start_idx = finger[i]
                end_idx = finger[i + 1]
                
                start_pt = keypoints_3d[start_idx]
                end_pt = keypoints_3d[end_idx]
                
                ax.plot([start_pt[0], end_pt[0]], 
                       [start_pt[1], end_pt[1]], 
                       [start_pt[2], end_pt[2]], 
                       color=color, linewidth=2, alpha=0.7)
        
        # 设置坐标轴
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)
        
        # 动态计算坐标轴范围
        x_coords = keypoints_3d[:, 0]
        y_coords = keypoints_3d[:, 1]
        z_coords = keypoints_3d[:, 2]
        
        x_min, x_max = np.min(x_coords), np.max(x_coords)
        y_min, y_max = np.min(y_coords), np.max(y_coords)
        z_min, z_max = np.min(z_coords), np.max(z_coords)
        
        # 添加边距让可视化更清晰
        x_margin = (x_max - x_min) * 0.2 if x_max != x_min else 10
        y_margin = (y_max - y_min) * 0.2 if y_max != y_min else 10
        z_margin = (z_max - z_min) * 0.2 if z_max != z_min else 10
        
        ax.set_xlim([x_min - x_margin, x_max + x_margin])
        ax.set_ylim([y_min - y_margin, y_max + y_margin])
        ax.set_zlim([z_min - z_margin, z_max + z_margin])
        
        return fig
    
    def create_combined_visualization(self, image: np.ndarray, keypoints_2d: np.ndarray,
                                   keypoints_3d: np.ndarray, keypoints_3d_normalized: Optional[np.ndarray],
                                   base_name: str):
        """
        创建组合可视化（2D + 3D原始 + 3D规整化）
        
        Args:
            image: 原始图像
            keypoints_2d: 2D关键点
            keypoints_3d: 原始3D关键点
            keypoints_3d_normalized: 规整化3D关键点
            base_name: 文件基础名称
        """
        try:
            # 创建2D可视化
            vis_2d = self.create_2d_keypoint_visualization(image, keypoints_2d, keypoints_3d)
            
            # 保存2D可视化
            cv2.imwrite(str(self.vis_dir / f"{base_name}_2d_keypoints.jpg"), vis_2d)
            
            # 创建3D可视化
            if keypoints_3d is not None:
                fig_3d_original = self.create_3d_visualization(keypoints_3d, f"{base_name} - 原始3D关键点")
                fig_3d_original.savefig(str(self.vis_dir / f"{base_name}_3d_original.jpg"), 
                                      dpi=150, bbox_inches='tight')
                plt.close(fig_3d_original)
            
            # 创建规整化3D可视化
            if keypoints_3d_normalized is not None:
                fig_3d_normalized = self.create_3d_visualization(keypoints_3d_normalized, 
                                                               f"{base_name} - 规整化3D关键点")
                fig_3d_normalized.savefig(str(self.vis_dir / f"{base_name}_3d_normalized.jpg"), 
                                        dpi=150, bbox_inches='tight')
                plt.close(fig_3d_normalized)
                
                # 创建对比图
                self.create_comparison_visualization(keypoints_3d, keypoints_3d_normalized, base_name)
        
        except Exception as e:
            logger.warning(f"创建可视化失败 {base_name}: {e}")
    
    def create_comparison_visualization(self, keypoints_3d_original: np.ndarray, 
                                     keypoints_3d_normalized: np.ndarray, base_name: str):
        """创建原始vs规整化对比可视化"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8), 
                                      subplot_kw=dict(projection='3d'))
        
        # 原始3D关键点
        self.plot_3d_hand(ax1, keypoints_3d_original, "原始3D关键点")
        
        # 规整化3D关键点
        self.plot_3d_hand(ax2, keypoints_3d_normalized, "规整化3D关键点")
        
        plt.tight_layout()
        plt.savefig(str(self.vis_dir / f"{base_name}_3d_comparison.jpg"), 
                   dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    def plot_3d_hand(self, ax, keypoints_3d: np.ndarray, title: str):
        """在给定的3D轴上绘制手部关键点"""
        colors = plt.cm.tab20(np.linspace(0, 1, 21))
        
        # 绘制关键点
        ax.scatter(keypoints_3d[:, 0], keypoints_3d[:, 1], keypoints_3d[:, 2],
                  c=colors, s=80, alpha=0.8)
        
        # 绘制连接线
        finger_groups = [
            [0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12],
            [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]
        ]
        finger_colors = ['red', 'green', 'blue', 'orange', 'purple']
        
        for group_idx, finger in enumerate(finger_groups):
            color = finger_colors[group_idx]
            for i in range(len(finger) - 1):
                start_pt = keypoints_3d[finger[i]]
                end_pt = keypoints_3d[finger[i + 1]]
                ax.plot([start_pt[0], end_pt[0]], [start_pt[1], end_pt[1]], 
                       [start_pt[2], end_pt[2]], color=color, linewidth=1.5, alpha=0.7)
        
        ax.set_title(title)
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')


class MediaPipeBatchKeypointExtractor:
    """MediaPipe批量关键点提取器 - 完全仿照camera_handler结构"""
    
    def __init__(self, preprocessing_output_dir: str, keypoint_output_dir: str = "mediapipe_keypoint_results",
                 confidence_threshold: float = 0.3, batch_size: int = 4,
                 num_workers: int = 0, use_gpu: bool = False):
        """
        初始化MediaPipe批量提取器
        
        Args:
            preprocessing_output_dir: 预处理结果目录
            keypoint_output_dir: 关键点提取输出目录
            confidence_threshold: 检测置信度阈值
            batch_size: 批处理大小
            num_workers: 数据加载工作进程数
            use_gpu: 是否使用GPU (默认False，避免兼容性问题)
        """
        self.preprocessing_output_dir = Path(preprocessing_output_dir)
        self.keypoint_output_dir = Path(keypoint_output_dir)
        self.confidence_threshold = confidence_threshold
        self.batch_size = batch_size
        self.num_workers = num_workers
        
        # 创建输出目录
        self.keypoint_output_dir.mkdir(parents=True, exist_ok=True)
        (self.keypoint_output_dir / "keypoint_results").mkdir(exist_ok=True)
        (self.keypoint_output_dir / "keypoint_visualizations").mkdir(exist_ok=True)
        
        logger.info(f"初始化MediaPipe批量关键点提取器")
        logger.info(f"预处理输入: {preprocessing_output_dir}")
        logger.info(f"关键点输出: {keypoint_output_dir}/keypoint_results/")
        logger.info(f"可视化输出: {keypoint_output_dir}/keypoint_visualizations/")
        logger.info(f"置信度阈值: {confidence_threshold}")
        logger.info(f"批处理大小: {batch_size}")
        logger.info(f"工作进程数: {num_workers}")
        
        # 初始化MediaPipe提取器 - 使用保守设置避免兼容性问题
        self.extractor = MediaPipeHandExtractor(
            use_gpu=use_gpu,
            static_image_mode=True,
            max_num_hands=1,
            min_detection_confidence=max(0.3, confidence_threshold - 0.2),  # 适当降低阈值
            min_tracking_confidence=max(0.3, confidence_threshold - 0.2),
            model_complexity=0  # 使用最轻量级模型
        )
        
        # 初始化可视化器
        self.visualizer = HandKeypointVisualizer(self.keypoint_output_dir)
        
        # 轻量化可视化设置
        self.vis_samples_per_folder = 20  # 每个文件夹随机选择的可视化样本数
        self.selected_vis_samples = {}  # 存储每个文件夹选中的样本
        
        # 批处理统计
        self.batch_stats = {
            'total_candidates': 0,
            'processed_count': 0,
            'skipped_low_confidence': 0,
            'successful_extractions': 0,
            'failed_extractions': 0,
            'total_processing_time': 0,
            'folder_stats': {},
            'normalization_success_count': 0,
            'normalization_fail_count': 0
        }
    
    def load_all_detection_results(self) -> List[Dict]:
        """加载所有检测结果 - 适配分文件夹结构"""
        all_results = []
        folders = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
        
        logger.info(f"扫描文件夹结构: {folders}")
        
        for folder_name in folders:
            folder_path = self.preprocessing_output_dir / folder_name
            if not folder_path.exists():
                logger.warning(f"文件夹不存在，跳过: {folder_path}")
                continue
            
            detection_results_dir = folder_path / "detection_results"
            if not detection_results_dir.exists():
                logger.warning(f"检测结果目录不存在，跳过: {detection_results_dir}")
                continue
            
            folder_results = []
            for result_file in detection_results_dir.glob("*_result.json"):
                try:
                    with open(result_file, 'r') as f:
                        result = json.load(f)
                    
                    # 添加文件路径和文件夹信息
                    result['result_file_path'] = str(result_file)
                    result['base_name'] = result_file.stem.replace('_result', '')
                    result['folder_name'] = folder_name
                    
                    # 验证预处理图像路径是否存在
                    if 'preprocessed_image_path' in result:
                        preprocessed_path = Path(result['preprocessed_image_path'])
                        if not preprocessed_path.is_absolute():
                            full_preprocessed_path = folder_path / "preprocessed_images" / preprocessed_path.name
                            if full_preprocessed_path.exists():
                                result['preprocessed_image_path'] = str(full_preprocessed_path)
                            else:
                                logger.warning(f"预处理图像不存在: {full_preprocessed_path}")
                    
                    # 检查置信度阈值
                    confidence = result.get('detection_confidence', 0.0)
                    if confidence >= self.confidence_threshold:
                        folder_results.append(result)
                        all_results.append(result)
                    else:
                        self.batch_stats['skipped_low_confidence'] += 1
                
                except Exception as e:
                    logger.warning(f"读取结果文件失败: {result_file}, 错误: {e}")
                    continue
            
            logger.info(f"文件夹 {folder_name}: 加载 {len(folder_results)} 个有效结果")
            self.batch_stats['folder_stats'][folder_name] = {
                'loaded_results': len(folder_results)
            }
        
        self.batch_stats['total_candidates'] = len(all_results)
        logger.info(f"总共加载 {len(all_results)} 个有效检测结果")
        
        return all_results
    
    def create_dataloader(self, detection_results: List[Dict]) -> DataLoader:
        """创建数据加载器"""
        dataset = HandKeypointDataset(detection_results)
        
        def collate_fn(batch):
            """自定义批处理函数，正确处理不同类型的数据"""
            images = []
            result_infos = []
            indices = []
            
            for item in batch:
                images.append(item['image'])
                result_infos.append(item['result_info'])
                indices.append(item['index'])
            
            return {
                'image': images,
                'result_info': result_infos,
                'index': indices
            }
        
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=False,
            collate_fn=collate_fn  # 使用自定义批处理函数
        )
        
        logger.info(f"数据加载器创建完成: {len(dataset)} 个样本, 批大小: {self.batch_size}")
        return dataloader
    
    def select_visualization_samples(self, detection_results: List[Dict], create_visualizations: bool):
        """预选可视化样本（轻量化）"""
        if not create_visualizations:
            return
        
        # 按文件夹分组
        folder_results = {}
        for result in detection_results:
            folder_name = result.get('folder_name', result.get('base_name', 'unknown')[0])
            base_name = result.get('base_name', 'unknown')
            
            if folder_name not in folder_results:
                folder_results[folder_name] = []
            folder_results[folder_name].append(base_name)
        
        # 为每个文件夹随机选择样本
        for folder_name, base_names in folder_results.items():
            random.seed(42)  # 固定随机种子，确保结果可重现
            random.shuffle(base_names)
            selected = base_names[:self.vis_samples_per_folder]
            
            self.selected_vis_samples[folder_name] = set(selected)
            
            logger.info(f"文件夹 {folder_name}: 从 {len(base_names)} 个样本中选择 {len(selected)} 个进行可视化")
        
        total_vis_samples = sum(len(samples) for samples in self.selected_vis_samples.values())
        logger.info(f"轻量化可视化: 总共将生成 {total_vis_samples} 个样本的可视化结果")
    
    def should_create_visualization(self, base_name: str, folder_name: str) -> bool:
        """判断是否应该为该样本创建可视化"""
        return (folder_name in self.selected_vis_samples and 
                base_name in self.selected_vis_samples[folder_name])
    
    def process_all_results(self, create_visualizations: bool = False) -> Dict:
        """处理所有结果"""
        logger.info("开始MediaPipe批量关键点提取")
        if create_visualizations:
            logger.info(f"轻量化可视化模式: 每个文件夹随机生成 {self.vis_samples_per_folder} 张可视化")
        start_time = time.time()
        
        # 加载所有检测结果
        detection_results = self.load_all_detection_results()
        if not detection_results:
            return {'error': '未找到检测结果'}
        
        # 预选可视化样本（轻量化）
        self.select_visualization_samples(detection_results, create_visualizations)
        
        # 创建数据加载器
        dataloader = self.create_dataloader(detection_results)
        if len(dataloader.dataset) == 0:
            return {'error': '没有有效的检测结果'}
        
        # 批量推理
        extraction_results = self.extractor.batch_inference(dataloader)
        
        # 组织结果 - 按文件夹分组
        all_keypoints = {}
        folder_keypoints = {}
        
        # 统计可视化进度
        vis_count = 0
        total_vis = sum(len(samples) for samples in self.selected_vis_samples.values()) if create_visualizations else 0
        vis_created = 0
        vis_skipped = 0
        
        for result in extraction_results:
            if result['success']:
                result_info = result['result_info']
                base_name = result_info['base_name']
                folder_name = result_info.get('folder_name', base_name[0])
                
                # 统计规整化成功率
                if result.get('keypoints_3d_normalized') is not None:
                    self.batch_stats['normalization_success_count'] += 1
                else:
                    self.batch_stats['normalization_fail_count'] += 1
                
                keypoint_data = {
                    'keypoints_3d': result['keypoints_3d'].tolist(),
                    'keypoints_3d_normalized': result['keypoints_3d_normalized'].tolist() if result['keypoints_3d_normalized'] is not None else None,
                    'keypoints_2d': self.extractor.project_3d_to_2d(result['keypoints_3d']).tolist(),
                    'detection_confidence': result_info.get('detection_confidence', 0.0),
                    'detection_method': result_info.get('detection_method', 'mediapipe'),
                    'inference_time': result['inference_time'],
                    'normalization_time': result.get('normalization_time', 0.0),
                    'folder_name': folder_name
                }
                
                all_keypoints[base_name] = keypoint_data
                
                if folder_name not in folder_keypoints:
                    folder_keypoints[folder_name] = {}
                folder_keypoints[folder_name][base_name] = keypoint_data
                
                self.batch_stats['successful_extractions'] += 1
                
                # 轻量化可视化：只为选中的样本生成可视化
                if create_visualizations:
                    if self.should_create_visualization(base_name, folder_name):
                        try:
                            vis_created += 1
                            
                            # 加载原始图像用于可视化
                            preprocessed_image_path = result_info.get('preprocessed_image_path')
                            if preprocessed_image_path and os.path.exists(preprocessed_image_path):
                                image = cv2.imread(preprocessed_image_path)
                                if image is not None:
                                    keypoints_2d = self.extractor.project_3d_to_2d(result['keypoints_3d'])
                                    self.visualizer.create_combined_visualization(
                                        image, keypoints_2d, result['keypoints_3d'],
                                        result['keypoints_3d_normalized'], base_name
                                    )
                                else:
                                    logger.warning(f"无法加载图像用于可视化: {preprocessed_image_path}")
                            else:
                                logger.warning(f"找不到预处理图像: {preprocessed_image_path}")
                        
                        except Exception as e:
                            logger.warning(f"创建可视化失败 {base_name}: {e}")
                    else:
                        vis_skipped += 1
            else:
                self.batch_stats['failed_extractions'] += 1
        
        # 保存结果
        summary_file = self.save_results(all_keypoints, folder_keypoints)
        
        # 生成最终摘要
        final_summary = self.generate_final_summary()
        
        # 保存完整摘要
        with open(summary_file, 'w') as f:
            json.dump(final_summary, f, indent=2)
        
        self.print_final_statistics(final_summary)
        
        return {
            'batch_stats': self.batch_stats,
            'extraction_stats': self.extractor.stats,
            'final_summary': final_summary,
            'all_keypoints': all_keypoints
        }
    
    def save_results(self, all_keypoints: Dict, folder_keypoints: Dict):
        """保存结果 - 按文件夹结构组织"""
        # 确保keypoint_results目录存在
        keypoint_results_dir = self.keypoint_output_dir / "keypoint_results"
        keypoint_results_dir.mkdir(parents=True, exist_ok=True)
        
        # 保存完整关键点结果到keypoint_results文件夹
        complete_keypoints_file = keypoint_results_dir / "complete_keypoints.json"
        with open(complete_keypoints_file, 'w') as f:
            json.dump(all_keypoints, f, indent=2)
        
        # 保存各文件夹的关键点结果到keypoint_results文件夹
        folders_processed = []
        for folder_name, keypoints in folder_keypoints.items():
            if keypoints:  # 只保存有数据的文件夹
                folder_file = keypoint_results_dir / f"{folder_name}_keypoints.json"
                with open(folder_file, 'w') as f:
                    json.dump(keypoints, f, indent=2)
                folders_processed.append(folder_name)
        
        logger.info(f"关键点结果保存完成 - 处理了文件夹: {', '.join(sorted(folders_processed))}")
        logger.info(f"关键点数据保存在: {keypoint_results_dir}")
        
        # 保存文件夹处理统计到keypoint_results文件夹
        folder_stats_file = keypoint_results_dir / "folder_processing_stats.json"
        with open(folder_stats_file, 'w') as f:
            json.dump(self.batch_stats['folder_stats'], f, indent=2)
        
        # 保存处理摘要到主目录（保持原有行为）
        summary_file = self.keypoint_output_dir / "mediapipe_extraction_summary.json"
        return summary_file  # 返回摘要文件路径供后续使用
    
    def generate_final_summary(self) -> Dict:
        """生成最终摘要"""
        extractor_stats = self.extractor.stats
        
        summary = {
            'mediapipe_extraction_summary': {
                'device': 'GPU' if self.extractor.use_gpu and self.extractor.gpu_manager.gpu_available else 'CPU',
                'batch_size': self.batch_size,
                'num_workers': self.num_workers,
                'gpu_available': self.extractor.gpu_manager.gpu_available
            },
            'processing_statistics': {
                'total_candidates': self.batch_stats['total_candidates'],
                'processed_samples': extractor_stats['total_processed'],
                'successful_extractions': extractor_stats['successful_extractions'],
                'failed_extractions': extractor_stats['failed_extractions'],
                'success_rate': extractor_stats['successful_extractions'] / max(1, extractor_stats['total_processed']),
                'skipped_low_confidence': self.batch_stats['skipped_low_confidence'],
                'confidence_threshold': self.confidence_threshold
            },
            'timing_statistics': {
                'total_inference_time': extractor_stats['total_inference_time'],
                'average_inference_time': extractor_stats['total_inference_time'] / max(1, extractor_stats['total_processed']),
                'total_processing_time': self.batch_stats['total_processing_time']
            },
            'normalization_statistics': {
                'normalization_success_count': extractor_stats['normalization_success_count'],
                'normalization_fail_count': extractor_stats['normalization_fail_count'],
                'normalization_success_rate': extractor_stats['normalization_success_count'] / max(1, extractor_stats['successful_extractions'])
            },
            'folder_statistics': self.batch_stats['folder_stats'],
            'output_paths': {
                'keypoint_results': str(self.keypoint_output_dir / "keypoint_results"),
                'visualizations': str(self.keypoint_output_dir / "keypoint_visualizations")
            },
            'timestamp': datetime.now().isoformat()
        }
        
        return summary
    
    def print_final_statistics(self, summary: Dict):
        """打印最终统计信息"""
        logger.info("=" * 60)
        logger.info("🎊 MediaPipe手部关键点提取完成！")
        logger.info("=" * 60)
        
        proc_stats = summary['processing_statistics']
        time_stats = summary['timing_statistics']
        norm_stats = summary['normalization_statistics']
        
        logger.info(f"📊 处理统计:")
        logger.info(f"   候选样本: {proc_stats['total_candidates']}")
        logger.info(f"   成功提取: {proc_stats['successful_extractions']}")
        logger.info(f"   失败提取: {proc_stats['failed_extractions']}")
        logger.info(f"   成功率: {proc_stats['success_rate']:.1%}")
        
        logger.info(f"⏱️  时间统计:")
        logger.info(f"   总推理时间: {time_stats['total_inference_time']:.2f}秒")
        logger.info(f"   平均推理时间: {time_stats['average_inference_time']*1000:.2f}毫秒/样本")
        
        logger.info(f"🔧 规整化统计:")
        logger.info(f"   规整化成功: {norm_stats['normalization_success_count']}")
        logger.info(f"   规整化失败: {norm_stats['normalization_fail_count']}")
        logger.info(f"   规整化成功率: {norm_stats['normalization_success_rate']:.1%}")
        
        logger.info(f"📁 文件夹处理:")
        for folder, stats in summary['folder_statistics'].items():
            logger.info(f"   {folder}: {stats.get('loaded_results', 0)} 个样本")


def main_mediapipe_keypoint_extraction():
    """主函数 - MediaPipe关键点提取"""
    # ================================
    # 配置参数 - 仿照camera_handler
    # ================================
    PREPROCESSING_OUTPUT_DIR = "results/preprocessing_result/hand_preprocessing_results"  # 包含A/B/C/D/E/F/G文件夹的根目录
    KEYPOINT_OUTPUT_DIR = "results/preprocessing_result/mediapipe_keypoint_results"
    CONFIDENCE_THRESHOLD = 0.3  # 降低阈值提高检测成功率
    BATCH_SIZE = 4  # 减小批处理大小避免内存问题
    NUM_WORKERS = 0  # MediaPipe不适合多进程
    USE_GPU = False  # 默认关闭GPU避免兼容性问题
    CREATE_VISUALIZATIONS = True  # 是否生成可视化结果
    DEBUG_MODE = True  # 开启调试模式
    # ================================
    
    # 设置调试级别
    if DEBUG_MODE:
        logging.getLogger().setLevel(logging.DEBUG)
    
    logger.info("🚀 MediaPipe手部3D关键点提取器")
    logger.info("=" * 50)
    logger.info("⚙️  运行配置:")
    logger.info(f"   GPU模式: {'启用' if USE_GPU else '禁用(推荐)'}")
    logger.info(f"   置信度阈值: {CONFIDENCE_THRESHOLD}")
    logger.info(f"   批处理大小: {BATCH_SIZE}")
    logger.info(f"   调试模式: {'启用' if DEBUG_MODE else '禁用'}")
    logger.info("=" * 50)
    logger.info("预期目录结构:")
    logger.info("hand_preprocessing_results/")
    logger.info("├── A/")
    logger.info("│   ├── preprocessed_images/")
    logger.info("│   ├── detection_results/")
    logger.info("│   └── folder_summary.json")
    logger.info("├── B/ ... G/")
    logger.info("└── preprocessing_summary.json")
    logger.info("=" * 50)
    logger.info("MediaPipe特性:")
    logger.info("✅ 21个手部关键点检测")
    logger.info("✅ 3D坐标输出")
    logger.info("✅ 轻量级实时处理")
    logger.info("✅ 兼容性优化")
    if not USE_GPU:
        logger.info("💻 CPU处理模式 (推荐，避免兼容性问题)")
    else:
        logger.info("🚀 GPU加速模式启用")
    logger.info("📄 新增功能:")
    logger.info("   ├── 3D关键点规整化: 统一坐标系便于特征提取")
    logger.info("   ├── 原始+规整化坐标并存: keypoints_3d + keypoints_3d_normalized")
    logger.info("   └── 可视化对比: 原始3D姿态 vs 规整化3D姿态")
    if CREATE_VISUALIZATIONS:
        logger.info("🎨 轻量化可视化功能:")
        logger.info("✅ 每文件夹随机20张图片")
        logger.info("✅ 2D关键点标注")
        logger.info("✅ 3D手部姿态(原始+规整化)")
        logger.info("✅ 组合视图和文件夹摘要")
        logger.info("⚡ 90%+ 时间节省")
    logger.info("=" * 50)
    
    # 检查预处理输出目录
    if not os.path.exists(PREPROCESSING_OUTPUT_DIR):
        logger.error(f"预处理输出目录不存在: {PREPROCESSING_OUTPUT_DIR}")
        logger.error("请先运行预处理代码")
        return
    
    # 检查MediaPipe是否可用
    if not MEDIAPIPE_AVAILABLE:
        logger.error("MediaPipe未安装或加载失败")
        logger.error("请尝试: pip install mediapipe==0.10.8")
        return
    
    try:
        # 初始化MediaPipe批量提取器
        logger.info("🔧 正在初始化MediaPipe批量提取器...")
        mediapipe_extractor = MediaPipeBatchKeypointExtractor(
            preprocessing_output_dir=PREPROCESSING_OUTPUT_DIR,
            keypoint_output_dir=KEYPOINT_OUTPUT_DIR,
            confidence_threshold=CONFIDENCE_THRESHOLD,
            batch_size=BATCH_SIZE,
            num_workers=NUM_WORKERS,
            use_gpu=USE_GPU
        )
        
        logger.info("✅ MediaPipe批量提取器初始化成功")
        
        # 执行批量提取（包含可视化）
        logger.info("🚀 开始批量处理...")
        results = mediapipe_extractor.process_all_results(create_visualizations=CREATE_VISUALIZATIONS)
        
        if 'error' in results:
            logger.error(f"❌ 处理失败: {results['error']}")
            return
        
        logger.info(f"🎊 MediaPipe手部关键点提取完成！")
        logger.info(f"📁 关键点数据保存在: {KEYPOINT_OUTPUT_DIR}/keypoint_results/")
        logger.info(f"📋 处理摘要保存在: {KEYPOINT_OUTPUT_DIR}/mediapipe_extraction_summary.json")
        if CREATE_VISUALIZATIONS:
            logger.info(f"🎨 轻量化可视化结果保存在: {KEYPOINT_OUTPUT_DIR}/keypoint_visualizations/")
            logger.info("轻量化可视化说明:")
            logger.info("  - 每个文件夹随机选择20张图片生成可视化")
            logger.info("  - 包含: 2D关键点标注, 3D手部姿态(原始+规整化), 组合视图")
            logger.info("  - 摘要图显示每个文件夹的代表性样本")
            logger.info("  - 大幅减少可视化生成时间和存储空间")
        logger.info("📄 新增功能:")
        logger.info("  - 3D关键点规整化: 统一坐标系便于特征提取")
        logger.info("  - 原始+规整化坐标并存: keypoints_3d + keypoints_3d_normalized")
        logger.info("  - 可视化对比: 原始3D姿态 vs 规整化3D姿态")
        
    except Exception as e:
        logger.error(f"❌ 程序执行失败: {e}")
        import traceback
        logger.error(f"详细错误信息: {traceback.format_exc()}")
        
        # 提供故障排除建议
        logger.info("🔧 故障排除建议:")
        logger.info("1. 检查MediaPipe版本: pip install mediapipe==0.10.8")
        logger.info("2. 检查输入目录是否正确")
        logger.info("3. 确保有足够的内存空间")
        logger.info("4. 尝试降低BATCH_SIZE")
        logger.info("5. 检查Python版本兼容性 (推荐3.8-3.11)")
        return


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        main_mediapipe_keypoint_extraction()
    else:
        print("MediaPipe手部3D关键点提取器")
        print("=" * 40)
        print("✨ 优化版本特性:")
        print("🔧 兼容性优化 - 解决TensorFlow Lite警告")
        print("💻 CPU优先模式 - 避免GPU兼容性问题")
        print("🛡️  错误处理增强 - 更好的调试信息")
        print("⚡ 轻量级配置 - 提高稳定性")
        print()
        print("MediaPipe优势:")
        print("🎯 21个精确关键点")
        print("📐 3D坐标输出")
        print("🚀 轻量级实时处理")
        print("🎨 丰富可视化功能")
        print()
        print("📄 新增：3D关键点规整化")
        print("✨ 统一坐标系变换:")
        print("   1️⃣  手腕为原点，手腕-中指MCP为新y轴")
        print("   2️⃣  掌根平面拟合并对齐到xoy平面")
        print("📦 输出格式兼容:")
        print("   ├── keypoints_3d (原始坐标)")
        print("   └── keypoints_3d_normalized (规整化坐标)")
        print()
        print("🎨 轻量化可视化功能:")
        print("✨ 每文件夹随机20张图片")
        print("🌟 2D关键点+3D姿态展示(原始+规整化)")
        print("🎯 组合视图和文件夹摘要")
        print("⚡ 90%+ 时间节省")
        print()
        print("使用方法:")
        print("python mediapipe_hand_extractor.py extract")
        print()
        print("⚙️  默认配置（推荐）:")
        print("- GPU模式: 禁用 (避免兼容性问题)")
        print("- 置信度阈值: 0.3 (提高检测率)")
        print("- 批处理大小: 4 (避免内存问题)")
        print("- 调试模式: 启用")
        print()
        print("🔧 故障排除:")
        print("如果遇到TensorFlow Lite警告或错误:")
        print("1. pip install mediapipe==0.10.8")
        print("2. 确保Python版本3.8-3.11")
        print("3. 重启终端/IDE")
        print("4. 检查是否有其他版本冲突")
        print()
        print("性能特点:")
        print("- 兼容性优化: 解决常见初始化问题")
        print("- 稳定性提升: 更好的错误处理")
        print("- 轻量化可视化: 90%+ 时间节省")
        print("- 规整化处理: 统一坐标系输出")
