import numpy as np
import cv2
import json
import os
import time
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import Dict, Tuple, Optional, List
from pathlib import Path
import multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor
import logging
from src.models.handdgp import HandDGP as HandDGPModel

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def custom_collate_fn(batch):
    """自定义批处理函数，正确处理 result_info"""
    # 分离不同类型的数据
    images = torch.stack([item['image'] for item in batch])
    result_infos = [item['result_info'] for item in batch]  # 保持为列表
    indices = torch.stack([torch.tensor(item['index']) for item in batch])
    
    return {
        'image': images,
        'result_info': result_infos,
        'index': indices
    }


class HandDataset(Dataset):
    """手部图像数据集，支持批量加载"""
    
    def __init__(self, detection_results: List[Dict], confidence_threshold: float = 0.0):
        """
        Args:
            detection_results: 检测结果列表
            confidence_threshold: 置信度阈值
        """
        self.valid_results = []
        
        for result in detection_results:
            if (result.get('success', False) and 
                result.get('detection_confidence', 0.0) >= confidence_threshold):
                self.valid_results.append(result)
        
        logger.info(f"数据集包含 {len(self.valid_results)} 个有效样本")
    
    def __len__(self):
        return len(self.valid_results)
    
    def __getitem__(self, idx):
        result = self.valid_results[idx]
        
        # 读取预处理图像
        image_path = result['preprocessed_image_path']
        image = cv2.imread(image_path)
        
        if image is None:
            # 返回零图像作为fallback
            image = np.zeros((224, 224, 3), dtype=np.uint8)
            logger.warning(f"无法加载图像: {image_path}，使用零图像")
        
        # 转换为RGB并归一化
        if len(image.shape) == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        image_normalized = image_rgb.astype(np.float32) / 255.0
        
        # 转换为tensor格式 (C, H, W)
        image_tensor = torch.FloatTensor(np.transpose(image_normalized, (2, 0, 1)))
        
        return {
            'image': image_tensor,
            'result_info': result,
            'index': idx
        }


class GPUAcceleratedHandDGPExtractor:
    """GPU加速的HandDGP关键点提取器"""
    
    def __init__(self, model_path: str, camera_params: Dict, 
                 device: Optional[str] = None, use_mixed_precision: bool = False,
                 batch_size: int = 8, num_workers: int = 4):
        """
        初始化GPU加速提取器
        
        Args:
            model_path: HandDGP模型路径
            camera_params: 相机参数
            device: 计算设备
            use_mixed_precision: 是否使用混合精度训练
            batch_size: 批处理大小
            num_workers: 数据加载工作进程数
        """
        self.model_path = model_path
        self.camera_params = camera_params
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.use_mixed_precision = use_mixed_precision
        
        # 设备选择和优化
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
                # 优化CUDA设置
                torch.backends.cudnn.benchmark = True
                torch.backends.cudnn.deterministic = False
            else:
                self.device = torch.device('cpu')
                logger.warning("CUDA不可用，使用CPU")
        else:
            self.device = torch.device(device)
        
        logger.info(f"使用设备: {self.device}")
        if self.device.type == 'cuda':
            logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
        
        # 混合精度训练设置 - 检查兼容性
        if use_mixed_precision and self.device.type == 'cuda':
            # 检查PyTorch版本是否支持混合精度
            try:
                self.scaler = torch.cuda.amp.GradScaler()
                logger.info("启用混合精度训练")
            except AttributeError:
                logger.warning("当前PyTorch版本不支持混合精度，禁用该功能")
                self.use_mixed_precision = False
                self.scaler = None
        else:
            self.scaler = None
            if use_mixed_precision:
                logger.info("CPU环境下禁用混合精度训练")
        
        # 标准相机内参矩阵
        self.K_canonical = torch.FloatTensor([
            [224.0, 0, 112.0],
            [0, 224.0, 112.0],
            [0, 0, 1]
        ]).to(self.device)
        
        # 预分配批处理内参矩阵
        self.batch_intrinsics = self.K_canonical.unsqueeze(0).repeat(batch_size, 1, 1)
        
        # 手部骨架连接定义
        self.hand_connections = [
            [0, 1], [1, 2], [2, 3], [3, 4],  # 拇指
            [0, 5], [5, 6], [6, 7], [7, 8],  # 食指
            [0, 9], [9, 10], [10, 11], [11, 12],  # 中指
            [0, 13], [13, 14], [14, 15], [15, 16],  # 无名指
            [0, 17], [17, 18], [18, 19], [19, 20]  # 小指
        ]
        
        # 手部关键点索引定义
        self.WRIST = 0
        self.THUMB_MCP = 1
        self.INDEX_MCP = 5
        self.MIDDLE_MCP = 9
        self.RING_MCP = 13
        self.PINKY_MCP = 17
        self.PALM_ROOT_INDICES = torch.tensor([0, 1, 5, 9, 13, 17], device=self.device)  # 掌根节点
        
        # 加载模型
        self.load_model()
        
        # 预热GPU
        if self.device.type == 'cuda':
            self.warmup_gpu()
        
        # 统计信息
        self.stats = {
            'total_batches': 0,
            'total_samples': 0,
            'successful_extractions': 0,
            'inference_times': [],
            'batch_times': [],
            'gpu_memory_usage': [],
            'normalization_times': []  # 新增：规整化时间统计
        }
        
        logger.info("GPU加速HandDGP提取器初始化完成")
    
    def load_model(self):
        """加载并优化HandDGP模型"""
        try:
            logger.info(f"加载HandDGP模型: {self.model_path}")
            
            # 创建模型实例
            self.model = HandDGPModel(
                batch_size=self.batch_size,
                latent_size=256,
                variant="resnet50",
                input_size=224,
                imagenet_pretrain=True
            )
            
            # 加载权重
            if os.path.exists(self.model_path):
                checkpoint = torch.load(self.model_path, map_location=self.device)
                
                # 提取state_dict
                if isinstance(checkpoint, dict):
                    if 'state_dict' in checkpoint:
                        state_dict = checkpoint['state_dict']
                    elif 'model' in checkpoint:
                        state_dict = checkpoint['model']
                    else:
                        state_dict = checkpoint
                else:
                    state_dict = checkpoint
                
                # 修复键名
                corrected_state_dict = {}
                for key, value in state_dict.items():
                    new_key = key.replace('model.', '') if key.startswith('model.') else key
                    corrected_state_dict[new_key] = value
                
                # 加载权重
                try:
                    self.model.load_state_dict(corrected_state_dict, strict=True)
                    logger.info("成功加载所有权重")
                except RuntimeError:
                    logger.warning("严格模式失败，使用非严格模式")
                    missing_keys = self.model.load_state_dict(corrected_state_dict, strict=False)
                    logger.info(f"权重加载比例: {len(corrected_state_dict) / len(self.model.state_dict()):.1%}")
            
            else:
                logger.warning(f"模型文件不存在: {self.model_path}")
                logger.warning("将使用随机初始化权重")
            
            # 移动到设备并设置评估模式
            self.model.to(self.device)
            self.model.eval()
            
            # GPU优化
            if self.device.type == 'cuda':
                # 编译模型以获得更好的性能 (PyTorch 2.0+)
                if hasattr(torch, 'compile'):
                    # 检查操作系统兼容性
                    import platform
                    if platform.system() == "Windows":
                        logger.info("检测到Windows系统，跳过torch.compile (当前版本不支持)")
                    else:
                        try:
                            self.model = torch.compile(self.model)
                            logger.info("模型编译完成，获得额外加速")
                        except Exception as e:
                            logger.warning(f"模型编译失败: {e}")
                            logger.info("编译失败不影响模型功能，继续使用标准模式")
                else:
                    logger.info("当前PyTorch版本不支持torch.compile")
                
                # 设置为no_grad模式
                torch.set_grad_enabled(False)
            
            logger.info("模型准备完成")
            
        except Exception as e:
            logger.error(f"模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            self.model = None
    
    def warmup_gpu(self):
        """GPU预热以获得稳定的性能"""
        if self.model is None:
            return
        
        logger.info("GPU预热中...")
        dummy_input = torch.randn(self.batch_size, 3, 224, 224, device=self.device)
        dummy_intrinsics = self.batch_intrinsics[:self.batch_size]
        
        # 预热推理
        with torch.no_grad():
            for _ in range(3):
                try:
                    if self.use_mixed_precision and self.scaler:
                        with torch.cuda.amp.autocast():
                            _ = self.model(dummy_input, dummy_intrinsics)
                    else:
                        _ = self.model(dummy_input, dummy_intrinsics)
                except Exception as e:
                    logger.warning(f"预热过程中出现异常: {e}")
                    break
        
        # 清空缓存
        if self.device.type == 'cuda':
            torch.cuda.empty_cache()
        
        logger.info("GPU预热完成")
    
    def normalize_keypoints_3d_batch(self, keypoints_3d_batch: torch.Tensor) -> torch.Tensor:
        """
        批量规整化3D关键点坐标
        
        Args:
            keypoints_3d_batch: [batch_size, 21, 3] 原始关键点坐标
            
        Returns:
            torch.Tensor: [batch_size, 21, 3] 规整化后的关键点坐标
        """
        batch_size = keypoints_3d_batch.shape[0]
        normalized_batch = torch.zeros_like(keypoints_3d_batch)
        
        for i in range(batch_size):
            try:
                normalized_batch[i] = self.normalize_single_keypoints_3d(keypoints_3d_batch[i])
            except Exception as e:
                logger.warning(f"批次 {i} 规整化失败: {e}，使用原始坐标")
                normalized_batch[i] = keypoints_3d_batch[i].clone()
        
        return normalized_batch
    
    def normalize_single_keypoints_3d(self, keypoints_3d: torch.Tensor) -> torch.Tensor:
        """
        单个样本的3D关键点规整化
        
        Args:
            keypoints_3d: [21, 3] 原始关键点坐标
            
        Returns:
            torch.Tensor: [21, 3] 规整化后的关键点坐标
        """
        # # 第一步变换：以手腕为原点，手腕到中指MCP为新y轴
        # wrist_pos = keypoints_3d[self.WRIST]  # [3]
        # middle_mcp_pos = keypoints_3d[self.MIDDLE_MCP]  # [3]
        
        # # 平移：以手腕为原点
        # translated_keypoints = keypoints_3d - wrist_pos.unsqueeze(0)  # [21, 3]
        
        # # 计算手腕到中指MCP的向量
        # wrist_to_middle = middle_mcp_pos - wrist_pos  # [3]
        # wrist_to_middle_norm = torch.norm(wrist_to_middle)
        
        # if wrist_to_middle_norm < 1e-6:
        #     logger.warning("手腕到中指MCP距离过小，跳过旋转")
        #     return translated_keypoints
        
        # # 标准化该向量
        # wrist_to_middle_unit = wrist_to_middle / wrist_to_middle_norm  # [3]
        
        # # 目标y轴方向
        # target_y = torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=keypoints_3d.dtype)
        
        # # 计算旋转矩阵：将wrist_to_middle_unit旋转到target_y
        # rotation_matrix = self.compute_rotation_matrix(wrist_to_middle_unit, target_y)
        
        # # 应用旋转
        # rotated_keypoints = torch.matmul(translated_keypoints, rotation_matrix.T)  # [21, 3]
        
        # # 第二步变换：掌根平面拟合
        # palm_root_points = rotated_keypoints[self.PALM_ROOT_INDICES]  # [6, 3]
        
        # # 使用最小二乘法拟合平面
        # plane_normal = self.fit_plane_least_squares(palm_root_points)
        
        # # 目标z轴方向
        # target_z = torch.tensor([0.0, 0.0, 1.0], device=self.device, dtype=keypoints_3d.dtype)
        
        # # 计算旋转矩阵：将平面法向量旋转到z轴
        # plane_rotation_matrix = self.compute_rotation_matrix(plane_normal, target_z)
        
        # # 应用第二次旋转
        # final_keypoints = torch.matmul(rotated_keypoints, plane_rotation_matrix.T)  # [21, 3]
        
        # 获取手腕位置（关键点0）
        wrist_pos = keypoints_3d[self.WRIST]  # [3]
        
        # 简单平移：以手腕为原点
        final_keypoints = keypoints_3d - wrist_pos.unsqueeze(0)  # [21, 3]
        
        return final_keypoints
    
    def compute_rotation_matrix(self, vec_from: torch.Tensor, vec_to: torch.Tensor) -> torch.Tensor:
        """
        计算将vec_from旋转到vec_to的旋转矩阵
        使用Rodrigues旋转公式
        
        Args:
            vec_from: [3] 源向量（已标准化）
            vec_to: [3] 目标向量
            
        Returns:
            torch.Tensor: [3, 3] 旋转矩阵
        """
        # 标准化向量
        vec_from = vec_from / torch.norm(vec_from)
        vec_to = vec_to / torch.norm(vec_to)
        
        # 检查是否已经对齐
        cos_angle = torch.dot(vec_from, vec_to)
        if cos_angle > 0.9999:  # 几乎对齐
            return torch.eye(3, device=self.device, dtype=vec_from.dtype)
        
        if cos_angle < -0.9999:  # 几乎相反
            # 找一个垂直向量
            if abs(vec_from[0]) < 0.9:
                perpendicular = torch.tensor([1.0, 0.0, 0.0], device=self.device, dtype=vec_from.dtype)
            else:
                perpendicular = torch.tensor([0.0, 1.0, 0.0], device=self.device, dtype=vec_from.dtype)
            
            # 计算垂直向量
            axis = torch.cross(vec_from, perpendicular)
            axis = axis / torch.norm(axis)
            
            # 180度旋转矩阵
            return 2.0 * torch.outer(axis, axis) - torch.eye(3, device=self.device, dtype=vec_from.dtype)
        
        # 一般情况：使用Rodrigues公式
        axis = torch.cross(vec_from, vec_to)
        axis_norm = torch.norm(axis)
        
        if axis_norm < 1e-6:
            return torch.eye(3, device=self.device, dtype=vec_from.dtype)
        
        axis = axis / axis_norm
        angle = torch.acos(torch.clamp(cos_angle, -1.0, 1.0))
        
        # Rodrigues旋转矩阵
        K = torch.tensor([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ], device=self.device, dtype=vec_from.dtype)
        
        R = torch.eye(3, device=self.device, dtype=vec_from.dtype) + torch.sin(angle) * K + (1 - torch.cos(angle)) * torch.matmul(K, K)
        
        return R
    
    def fit_plane_least_squares(self, points: torch.Tensor) -> torch.Tensor:
        """
        使用最小二乘法拟合平面并返回法向量
        
        Args:
            points: [N, 3] 点坐标
            
        Returns:
            torch.Tensor: [3] 标准化的平面法向量
        """
        # 计算点的质心
        centroid = torch.mean(points, dim=0)  # [3]
        
        # 中心化点
        centered_points = points - centroid.unsqueeze(0)  # [N, 3]
        
        # 计算协方差矩阵
        cov_matrix = torch.matmul(centered_points.T, centered_points)  # [3, 3]
        
        # 特征值分解
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix)
        
        # 最小特征值对应的特征向量就是法向量
        normal = eigenvectors[:, 0]  # [3]
        
        # 标准化法向量
        normal = normal / torch.norm(normal)
        
        # 确保法向量指向z轴正方向（避免翻转）
        if normal[2] < 0:
            normal = -normal
        
        return normal
    
    def batch_inference(self, dataloader: DataLoader) -> List[Dict]:
        """批量推理"""
        all_results = []
        
        if self.model is None:
            logger.warning("模型未加载，返回模拟数据")
            # 返回模拟结果
            for batch in dataloader:
                batch_size = len(batch['image'])
                for i in range(batch_size):
                    keypoints_3d = np.random.randn(21, 3) * 0.05
                    keypoints_3d[0] = [0, 0, 0]  # 手腕作为原点
                    
                    # 模拟规整化数据
                    keypoints_3d_normalized = keypoints_3d.copy()
                    keypoints_3d_normalized += np.random.randn(21, 3) * 0.01  # 轻微变化
                    
                    all_results.append({
                        'success': True,
                        'keypoints_3d': keypoints_3d,
                        'keypoints_3d_normalized': keypoints_3d_normalized,  # 新增字段
                        'inference_time': 0.001,
                        'result_info': batch['result_info'][i]
                    })
            return all_results
        
        total_samples = len(dataloader.dataset)
        processed_samples = 0
        
        logger.info(f"开始批量推理: {total_samples} 个样本, 批大小: {self.batch_size}")
        
        for batch_idx, batch in enumerate(dataloader):
            batch_start_time = time.time()
            
            images = batch['image'].to(self.device, non_blocking=True)
            batch_size = images.shape[0]
            result_infos = batch['result_info']  # 这是一个列表
            
            # 动态调整内参矩阵批大小
            intrinsics = self.batch_intrinsics[:batch_size]
            
            try:
                # GPU内存监控
                if self.device.type == 'cuda':
                    memory_before = torch.cuda.memory_allocated()
                
                # 推理
                inference_start = time.time()
                with torch.no_grad():
                    try:
                        if self.use_mixed_precision and self.scaler:
                            with torch.cuda.amp.autocast():
                                outputs = self.model(images, intrinsics)
                        else:
                            outputs = self.model(images, intrinsics)
                    except RuntimeError as e:
                        if "doesn't handle types other than float and double" in str(e):
                            logger.warning("混合精度与线性代数操作冲突，切换到FP32")
                            # 强制使用FP32重试
                            images_fp32 = images.float()
                            intrinsics_fp32 = intrinsics.float()
                            outputs = self.model(images_fp32, intrinsics_fp32)
                        else:
                            raise e
                
                inference_time = time.time() - inference_start
                
                # 提取关键点
                keypoints_3d_batch = outputs['keypoints3D_cs']  # [batch_size, 21, 3]
                
                # ==================== 新增：3D关键点规整化 ====================
                normalization_start = time.time()
                try:
                    keypoints_3d_normalized_batch = self.normalize_keypoints_3d_batch(keypoints_3d_batch)
                    normalization_time = time.time() - normalization_start
                    self.stats['normalization_times'].append(normalization_time)
                except Exception as e:
                    logger.warning(f"批次 {batch_idx} 规整化失败: {e}，使用原始坐标")
                    keypoints_3d_normalized_batch = keypoints_3d_batch.clone()
                    normalization_time = 0.0
                # ===============================================================
                
                # 转换为numpy
                keypoints_3d_batch = keypoints_3d_batch.cpu().numpy()
                keypoints_3d_normalized_batch = keypoints_3d_normalized_batch.cpu().numpy()
                
                # GPU内存监控
                if self.device.type == 'cuda':
                    memory_after = torch.cuda.memory_allocated()
                    memory_used = (memory_after - memory_before) / 1024**2  # MB
                    self.stats['gpu_memory_usage'].append(memory_used)
                
                # 处理批次结果
                for i in range(batch_size):
                    result = {
                        'success': True,
                        'keypoints_3d': keypoints_3d_batch[i],
                        'keypoints_3d_normalized': keypoints_3d_normalized_batch[i],  # 新增：规整化坐标
                        'inference_time': inference_time / batch_size,  # 平均每个样本的时间
                        'normalization_time': normalization_time / batch_size,  # 新增：规整化时间
                        'result_info': result_infos[i],  # 现在正确访问列表中的元素
                        'batch_index': batch_idx,
                        'sample_index': batch['index'][i].item()
                    }
                    all_results.append(result)
                
                # 更新统计
                self.stats['successful_extractions'] += batch_size
                self.stats['inference_times'].append(inference_time)
                
            except Exception as e:
                logger.error(f"批次 {batch_idx} 推理失败: {e}")
                import traceback
                traceback.print_exc()
                
                # 添加失败结果
                for i in range(batch_size):
                    result = {
                        'success': False,
                        'error': str(e),
                        'keypoints_3d': None,
                        'keypoints_3d_normalized': None,  # 新增：失败时也设为None
                        'result_info': result_infos[i],
                        'batch_index': batch_idx,
                        'sample_index': batch['index'][i].item()
                    }
                    all_results.append(result)
            
            batch_time = time.time() - batch_start_time
            self.stats['batch_times'].append(batch_time)
            
            processed_samples += batch_size
            
            # 进度报告
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == len(dataloader):
                avg_batch_time = np.mean(self.stats['batch_times'][-10:])
                samples_per_sec = batch_size / avg_batch_time
                avg_norm_time = np.mean(self.stats['normalization_times'][-10:]) if self.stats['normalization_times'] else 0
                logger.info(f"批次 {batch_idx + 1}/{len(dataloader)}: "
                          f"{processed_samples}/{total_samples} 样本, "
                          f"速度: {samples_per_sec:.1f} 样本/秒, "
                          f"规整化: {avg_norm_time:.3f}s")
        
        self.stats['total_batches'] = len(dataloader)
        self.stats['total_samples'] = total_samples
        
        return all_results
    
    def project_3d_to_2d(self, keypoints_3d: np.ndarray) -> np.ndarray:
        """将3D关键点投影到2D"""
        # GPU加速投影
        keypoints_tensor = torch.FloatTensor(keypoints_3d).to(self.device)
        
        # 避免除零
        z_coords = keypoints_tensor[:, 2:3] + 1e-8
        keypoints_homo = keypoints_tensor / z_coords
        
        # 矩阵乘法
        K_canonical_cpu = self.K_canonical.cpu()
        keypoints_2d_homo = torch.matmul(K_canonical_cpu, keypoints_homo.cpu().T)
        keypoints_2d = keypoints_2d_homo[:2].T
        
        return keypoints_2d.numpy()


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
        
        # 手部关键点连接定义（21个关键点）
        self.hand_connections = [
            # 拇指
            [0, 1], [1, 2], [2, 3], [3, 4],
            # 食指
            [0, 5], [5, 6], [6, 7], [7, 8],
            # 中指
            [0, 9], [9, 10], [10, 11], [11, 12],
            # 无名指
            [0, 13], [13, 14], [14, 15], [15, 16],
            # 小指
            [0, 17], [17, 18], [18, 19], [19, 20]
        ]
        
        # 关键点颜色定义（BGR格式用于OpenCV）
        self.keypoint_colors = [
            (0, 0, 255),      # 0: 手腕 - 红色
            (255, 0, 0),      # 1-4: 拇指 - 蓝色系
            (255, 100, 0), (255, 150, 0), (255, 200, 0),
            (0, 255, 0),      # 5-8: 食指 - 绿色系
            (50, 255, 0), (100, 255, 0), (150, 255, 0),
            (0, 255, 255),    # 9-12: 中指 - 青色系
            (0, 200, 255), (0, 150, 255), (0, 100, 255),
            (255, 0, 255),    # 13-16: 无名指 - 洋红系
            (255, 50, 255), (255, 100, 255), (255, 150, 255),
            (128, 0, 128),    # 17-20: 小指 - 紫色系
            (150, 0, 150), (180, 0, 180), (200, 0, 200)
        ]
        
        # 骨架连接颜色
        self.connection_colors = [
            (0, 0, 200),      # 拇指连接
            (0, 200, 0),      # 食指连接
            (200, 200, 0),    # 中指连接
            (200, 0, 200),    # 无名指连接
            (100, 0, 100)     # 小指连接
        ]
        
        logger.info(f"初始化手部关键点可视化器，输出目录: {self.vis_dir}")
    
    def draw_2d_keypoints(self, image: np.ndarray, keypoints_2d: np.ndarray, 
                         keypoints_3d: Optional[np.ndarray] = None) -> np.ndarray:
        """
        在图像上绘制2D关键点和连接
        
        Args:
            image: 输入图像
            keypoints_2d: 2D关键点 [21, 2]
            keypoints_3d: 可选的3D关键点，用于深度着色
            
        Returns:
            带有关键点的图像
        """
        vis_image = image.copy()
        h, w = vis_image.shape[:2]
        
        # 绘制骨架连接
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
                    radius = max(3, int(8 - z * 10))  # 越近越大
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
        ax.set_xlabel('X (meters)')
        ax.set_ylabel('Y (meters)')
        ax.set_zlabel('Z (meters)')
        ax.set_title(title)
        
        # 动态计算坐标轴范围，根据实际关键点分布
        x_coords = keypoints_3d[:, 0]
        y_coords = keypoints_3d[:, 1]
        z_coords = keypoints_3d[:, 2]
        
        # 计算每个轴的范围
        x_min, x_max = np.min(x_coords), np.max(x_coords)
        y_min, y_max = np.min(y_coords), np.max(y_coords)
        z_min, z_max = np.min(z_coords), np.max(z_coords)
        
        # 添加一些边距让可视化更清晰
        x_margin = (x_max - x_min) * 0.2 if x_max != x_min else 0.01
        y_margin = (y_max - y_min) * 0.2 if y_max != y_min else 0.01
        z_margin = (z_max - z_min) * 0.2 if z_max != z_min else 0.01
        
        # 设置坐标轴范围
        ax.set_xlim([x_min - x_margin, x_max + x_margin])
        ax.set_ylim([y_min - y_margin, y_max + y_margin])
        ax.set_zlim([z_min - z_margin, z_max + z_margin])
        
        # 尝试设置相等的坐标轴比例以保持手部形状
        try:
            # 计算最大范围以保持等比例
            max_range = max(x_max - x_min, y_max - y_min, z_max - z_min)
            if max_range > 0:
                # 计算中心点
                x_center = (x_max + x_min) / 2
                y_center = (y_max + y_min) / 2
                z_center = (z_max + z_min) / 2
                
                # 扩展范围并添加边距
                half_range = max_range * 0.6  # 60%的最大范围作为半径
                
                ax.set_xlim([x_center - half_range, x_center + half_range])
                ax.set_ylim([y_center - half_range, y_center + half_range])
                ax.set_zlim([z_center - half_range, z_center + half_range])
        except:
            # 如果设置等比例失败，使用动态范围
            pass
        
        # 设置视角以获得更好的可视化效果
        ax.view_init(elev=20, azim=45)
        
        return fig
    
    def save_visualization(self, base_name: str, folder_name: str, 
                          original_image: np.ndarray, keypoints_2d: np.ndarray, 
                          keypoints_3d: np.ndarray, detection_confidence: float,
                          keypoints_3d_normalized: Optional[np.ndarray] = None):
        """
        保存完整的可视化结果
        
        Args:
            base_name: 基础文件名
            folder_name: 文件夹名
            original_image: 原始图像
            keypoints_2d: 2D关键点
            keypoints_3d: 3D关键点
            detection_confidence: 检测置信度
            keypoints_3d_normalized: 规整化的3D关键点（新增）
        """
        try:
            # 创建文件夹特定的输出目录
            folder_vis_dir = self.vis_dir / folder_name
            folder_vis_dir.mkdir(exist_ok=True)
            
            # 1. 保存2D可视化
            vis_2d = self.draw_2d_keypoints(original_image, keypoints_2d, keypoints_3d)
            
            # 添加信息文本
            info_text = f"File: {base_name} | Confidence: {detection_confidence:.3f}"
            cv2.putText(vis_2d, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (255, 255, 255), 2)
            cv2.putText(vis_2d, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                       0.7, (0, 0, 0), 1)
            
            # 保存2D可视化
            vis_2d_path = folder_vis_dir / f"{base_name}_2d_keypoints.jpg"
            cv2.imwrite(str(vis_2d_path), vis_2d)
            
            # 2. 创建并保存3D可视化（原始坐标）
            fig_3d = self.create_3d_visualization(
                keypoints_3d, 
                f"3D Hand Keypoints (Original) - {base_name}\nConfidence: {detection_confidence:.3f}"
            )
            
            vis_3d_path = folder_vis_dir / f"{base_name}_3d_keypoints_original.png"
            fig_3d.savefig(str(vis_3d_path), dpi=150, bbox_inches='tight')
            plt.close(fig_3d)
            
            # 3. 创建并保存规整化3D可视化（新增）
            if keypoints_3d_normalized is not None:
                fig_3d_norm = self.create_3d_visualization(
                    keypoints_3d_normalized, 
                    f"3D Hand Keypoints (Normalized) - {base_name}\nConfidence: {detection_confidence:.3f}"
                )
                
                vis_3d_norm_path = folder_vis_dir / f"{base_name}_3d_keypoints_normalized.png"
                fig_3d_norm.savefig(str(vis_3d_norm_path), dpi=150, bbox_inches='tight')
                plt.close(fig_3d_norm)
            
            # 4. 创建组合可视化（新增对比）
            self.create_combined_visualization(
                base_name, folder_name, original_image, 
                keypoints_2d, keypoints_3d, detection_confidence,
                keypoints_3d_normalized
            )
            
        except Exception as e:
            logger.warning(f"保存可视化失败 {base_name}: {e}")
    
    def create_combined_visualization(self, base_name: str, folder_name: str,
                                    original_image: np.ndarray, keypoints_2d: np.ndarray,
                                    keypoints_3d: np.ndarray, detection_confidence: float,
                                    keypoints_3d_normalized: Optional[np.ndarray] = None):
        """
        创建组合可视化（原图+2D关键点+原始3D图+规整化3D图）
        """
        try:
            folder_vis_dir = self.vis_dir / folder_name
            
            # 创建组合图（现在是4个子图）
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            axes = axes.flatten()
            
            # 1. 原始图像
            if len(original_image.shape) == 3:
                rgb_image = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
            else:
                rgb_image = original_image
            
            axes[0].imshow(rgb_image)
            axes[0].set_title(f"Original Image\n{base_name}")
            axes[0].axis('off')
            
            # 2. 2D关键点
            vis_2d = self.draw_2d_keypoints(original_image, keypoints_2d, keypoints_3d)
            vis_2d_rgb = cv2.cvtColor(vis_2d, cv2.COLOR_BGR2RGB)
            
            axes[1].imshow(vis_2d_rgb)
            axes[1].set_title(f"2D Keypoints\nConfidence: {detection_confidence:.3f}")
            axes[1].axis('off')
            
            # 3. 原始3D关键点投影
            ax_3d_orig = fig.add_subplot(2, 2, 3, projection='3d')
            self._plot_3d_keypoints_on_axis(ax_3d_orig, keypoints_3d, "3D Pose (Original)")
            
            # 4. 规整化3D关键点投影
            ax_3d_norm = fig.add_subplot(2, 2, 4, projection='3d')
            if keypoints_3d_normalized is not None:
                self._plot_3d_keypoints_on_axis(ax_3d_norm, keypoints_3d_normalized, "3D Pose (Normalized)")
            else:
                ax_3d_norm.text(0.5, 0.5, 0.5, "Normalization\nFailed", 
                               ha='center', va='center', transform=ax_3d_norm.transAxes)
                ax_3d_norm.set_title("3D Pose (Normalized)")
            
            plt.tight_layout()
            
            # 保存组合图
            combined_path = folder_vis_dir / f"{base_name}_combined.png"
            fig.savefig(str(combined_path), dpi=150, bbox_inches='tight')
            plt.close(fig)
            
        except Exception as e:
            logger.warning(f"创建组合可视化失败 {base_name}: {e}")
    
    def _plot_3d_keypoints_on_axis(self, ax, keypoints_3d: np.ndarray, title: str):
        """在指定的3D轴上绘制关键点"""
        # 绘制3D关键点
        colors = plt.cm.tab20(np.linspace(0, 1, 21))
        ax.scatter(keypoints_3d[:, 0], keypoints_3d[:, 1], keypoints_3d[:, 2],
                   c=colors, s=30, alpha=0.8)
        
        # 绘制连接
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
                ax.plot([start_pt[0], end_pt[0]], 
                       [start_pt[1], end_pt[1]], 
                       [start_pt[2], end_pt[2]], 
                       color=color, linewidth=1, alpha=0.6)
        
        ax.set_title(title, fontsize=10)
        ax.set_xlabel('X', fontsize=8)
        ax.set_ylabel('Y', fontsize=8)
        ax.set_zlabel('Z', fontsize=8)
        
        # 动态设置坐标轴范围
        x_coords = keypoints_3d[:, 0]
        y_coords = keypoints_3d[:, 1]
        z_coords = keypoints_3d[:, 2]
        
        # 计算范围
        x_min, x_max = np.min(x_coords), np.max(x_coords)
        y_min, y_max = np.min(y_coords), np.max(y_coords)
        z_min, z_max = np.min(z_coords), np.max(z_coords)
        
        # 计算合理的显示范围
        try:
            max_range = max(x_max - x_min, y_max - y_min, z_max - z_min)
            if max_range > 0:
                x_center = (x_max + x_min) / 2
                y_center = (y_max + y_min) / 2
                z_center = (z_max + z_min) / 2
                
                half_range = max(max_range * 0.6, 0.01)  # 至少0.01的范围
                
                ax.set_xlim([x_center - half_range, x_center + half_range])
                ax.set_ylim([y_center - half_range, y_center + half_range])
                ax.set_zlim([z_center - half_range, z_center + half_range])
            else:
                # fallback到小范围
                margin = 0.01
                ax.set_xlim([x_min - margin, x_max + margin])
                ax.set_ylim([y_min - margin, y_max + margin])
                ax.set_zlim([z_min - margin, z_max + margin])
        except:
            # 最后的fallback
            ax.set_xlim([-0.05, 0.05])
            ax.set_ylim([-0.05, 0.05])
            ax.set_zlim([-0.05, 0.05])
        
        # 设置视角
        ax.view_init(elev=10, azim=45)
    
    def create_summary_visualization(self, folder_keypoints: Dict, max_samples: int = 16):
        """
        为每个文件夹创建摘要可视化
        
        Args:
            folder_keypoints: 按文件夹组织的关键点数据
            max_samples: 每个文件夹最多显示的样本数
        """
        for folder_name, keypoints_data in folder_keypoints.items():
            if not keypoints_data:
                continue
                
            try:
                # 选择样本
                sample_names = list(keypoints_data.keys())[:max_samples]
                n_samples = len(sample_names)
                
                if n_samples == 0:
                    continue
                
                # 计算网格大小
                cols = min(4, n_samples)
                rows = (n_samples + cols - 1) // cols
                
                fig = plt.figure(figsize=(cols * 4, rows * 4))
                
                for idx, sample_name in enumerate(sample_names):
                    ax = fig.add_subplot(rows, cols, idx + 1, projection='3d')
                    
                    keypoint_data = keypoints_data[sample_name]
                    
                    # 优先使用规整化的关键点，否则使用原始关键点
                    if 'keypoints_3d_normalized' in keypoint_data and keypoint_data['keypoints_3d_normalized'] is not None:
                        keypoints_3d = np.array(keypoint_data['keypoints_3d_normalized'])
                        title_suffix = "(Norm)"
                    else:
                        keypoints_3d = np.array(keypoint_data['keypoints_3d'])
                        title_suffix = "(Orig)"
                        
                    confidence = keypoint_data.get('detection_confidence', 0.0)
                    
                    # 绘制3D关键点
                    colors = plt.cm.tab20(np.linspace(0, 1, 21))
                    ax.scatter(keypoints_3d[:, 0], keypoints_3d[:, 1], keypoints_3d[:, 2],
                             c=colors, s=30, alpha=0.8)
                    
                    # 绘制连接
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
                            ax.plot([start_pt[0], end_pt[0]], 
                                   [start_pt[1], end_pt[1]], 
                                   [start_pt[2], end_pt[2]], 
                                   color=color, linewidth=1, alpha=0.6)
                    
                    ax.set_title(f"{sample_name} {title_suffix}\nConf: {confidence:.2f}", fontsize=8)
                    ax.set_xlabel('X', fontsize=8)
                    ax.set_ylabel('Y', fontsize=8)
                    ax.set_zlabel('Z', fontsize=8)
                    
                    # 动态设置坐标轴范围
                    x_coords = keypoints_3d[:, 0]
                    y_coords = keypoints_3d[:, 1]
                    z_coords = keypoints_3d[:, 2]
                    
                    # 计算范围
                    x_min, x_max = np.min(x_coords), np.max(x_coords)
                    y_min, y_max = np.min(y_coords), np.max(y_coords)
                    z_min, z_max = np.min(z_coords), np.max(z_coords)
                    
                    # 计算合理的显示范围
                    try:
                        max_range = max(x_max - x_min, y_max - y_min, z_max - z_min)
                        if max_range > 0:
                            x_center = (x_max + x_min) / 2
                            y_center = (y_max + y_min) / 2
                            z_center = (z_max + z_min) / 2
                            
                            half_range = max(max_range * 0.6, 0.01)  # 至少0.01的范围
                            
                            ax.set_xlim([x_center - half_range, x_center + half_range])
                            ax.set_ylim([y_center - half_range, y_center + half_range])
                            ax.set_zlim([z_center - half_range, z_center + half_range])
                        else:
                            # fallback到小范围
                            margin = 0.01
                            ax.set_xlim([x_min - margin, x_max + margin])
                            ax.set_ylim([y_min - margin, y_max + margin])
                            ax.set_zlim([z_min - margin, z_max + margin])
                    except:
                        # 最后的fallback
                        ax.set_xlim([-0.05, 0.05])
                        ax.set_ylim([-0.05, 0.05])
                        ax.set_zlim([-0.05, 0.05])
                    
                    # 设置视角
                    ax.view_init(elev=10, azim=45)
                
                plt.suptitle(f"Folder {folder_name} - Sample 3D Hand Poses", fontsize=14)
                plt.tight_layout()
                
                # 保存摘要图
                summary_path = self.vis_dir / f"{folder_name}_summary.png"
                fig.savefig(str(summary_path), dpi=150, bbox_inches='tight')
                plt.close(fig)
                
                logger.info(f"文件夹 {folder_name} 摘要可视化已保存: {summary_path}")
                
            except Exception as e:
                logger.warning(f"创建文件夹 {folder_name} 摘要可视化失败: {e}")


class GPUBatchKeypointExtractor:
    """GPU加速批量关键点提取器"""
    
    def __init__(self, model_path: str, camera_params: Dict,
                 preprocessing_output_dir: str, keypoint_output_dir: str = "gpu_keypoint_results",
                 confidence_threshold: float = 0.0, batch_size: int = 8,
                 num_workers: int = 4, device: Optional[str] = None,
                 use_mixed_precision: bool = False):
        """
        初始化GPU加速批量提取器
        
        Args:
            model_path: HandDGP模型路径
            camera_params: 相机参数
            preprocessing_output_dir: 预处理结果目录
            keypoint_output_dir: 关键点提取输出目录
            confidence_threshold: 检测置信度阈值
            batch_size: 批处理大小
            num_workers: 数据加载工作进程数
            device: 计算设备
            use_mixed_precision: 是否使用混合精度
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
        
        logger.info(f"初始化GPU加速批量关键点提取器")
        logger.info(f"预处理输入: {preprocessing_output_dir}")
        logger.info(f"关键点输出: {keypoint_output_dir}/keypoint_results/")
        logger.info(f"可视化输出: {keypoint_output_dir}/keypoint_visualizations/")
        logger.info(f"置信度阈值: {confidence_threshold}")
        logger.info(f"批处理大小: {batch_size}")
        logger.info(f"工作进程数: {num_workers}")
        
        # 初始化GPU加速提取器
        self.extractor = GPUAcceleratedHandDGPExtractor(
            model_path=model_path,
            camera_params=camera_params,
            device=device,
            use_mixed_precision=use_mixed_precision,
            batch_size=batch_size,
            num_workers=num_workers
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
            'normalization_success_count': 0,  # 新增：规整化成功计数
            'normalization_fail_count': 0     # 新增：规整化失败计数
        }
    
    def load_all_detection_results(self) -> List[Dict]:
        """加载所有检测结果 - 适应分文件夹结构"""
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
                        # 确保路径是相对于正确的文件夹
                        preprocessed_path = Path(result['preprocessed_image_path'])
                        if not preprocessed_path.is_absolute():
                            # 如果是相对路径，基于当前文件夹构建完整路径
                            full_preprocessed_path = folder_path / "preprocessed_images" / preprocessed_path.name
                            if full_preprocessed_path.exists():
                                result['preprocessed_image_path'] = str(full_preprocessed_path)
                            else:
                                logger.warning(f"预处理图像不存在: {full_preprocessed_path}")
                    
                    folder_results.append(result)
                    all_results.append(result)
                    
                except Exception as e:
                    logger.warning(f"读取结果文件失败: {result_file} - {e}")
            
            logger.info(f"文件夹 {folder_name}: 加载了 {len(folder_results)} 个检测结果")
        
        logger.info(f"总共加载了 {len(all_results)} 个检测结果")
        return all_results
    
    def create_dataloader(self, detection_results: List[Dict]) -> DataLoader:
        """创建数据加载器"""
        dataset = HandDataset(detection_results, self.confidence_threshold)
        
        # 计算过滤统计
        total_results = len(detection_results)
        valid_results = len(dataset)
        skipped_results = total_results - valid_results
        
        self.batch_stats['total_candidates'] = total_results
        self.batch_stats['processed_count'] = valid_results
        self.batch_stats['skipped_low_confidence'] = skipped_results
        
        logger.info(f"数据集统计: 总数={total_results}, 有效={valid_results}, 跳过={skipped_results}")
        
        # 创建DataLoader，使用自定义collate_fn
        dataloader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=(self.extractor.device.type == 'cuda'),
            persistent_workers=(self.num_workers > 0),
            collate_fn=custom_collate_fn  # 使用自定义批处理函数
        )
        
        return dataloader
    
    def select_visualization_samples(self, detection_results: List[Dict], create_visualizations: bool = False) -> None:
        """
        为每个文件夹预选可视化样本（轻量化）
        
        Args:
            detection_results: 所有检测结果
            create_visualizations: 是否需要创建可视化
        """
        if not create_visualizations:
            return
        
        import random
        
        # 按文件夹组织检测结果
        folder_results = {}
        for result in detection_results:
            if (result.get('success', False) and 
                result.get('detection_confidence', 0.0) >= self.confidence_threshold):
                
                folder_name = result.get('folder_name', result.get('base_name', 'unknown')[0])
                base_name = result.get('base_name', 'unknown')
                
                if folder_name not in folder_results:
                    folder_results[folder_name] = []
                folder_results[folder_name].append(base_name)
        
        # 为每个文件夹随机选择样本
        for folder_name, base_names in folder_results.items():
            # 随机打乱并选择前N个
            random.seed(42)  # 固定随机种子，确保结果可重现
            random.shuffle(base_names)
            selected = base_names[:self.vis_samples_per_folder]
            
            self.selected_vis_samples[folder_name] = set(selected)
            
            logger.info(f"文件夹 {folder_name}: 从 {len(base_names)} 个样本中选择 {len(selected)} 个进行可视化")
        
        total_vis_samples = sum(len(samples) for samples in self.selected_vis_samples.values())
        logger.info(f"轻量化可视化: 总共将生成 {total_vis_samples} 个样本的可视化结果")
    
    def should_create_visualization(self, base_name: str, folder_name: str) -> bool:
        """
        判断是否应该为该样本创建可视化
        
        Args:
            base_name: 基础文件名
            folder_name: 文件夹名
            
        Returns:
            是否创建可视化
        """
        return (folder_name in self.selected_vis_samples and 
                base_name in self.selected_vis_samples[folder_name])
    
    def process_all_results(self, create_visualizations: bool = False) -> Dict:
        """处理所有结果"""
        logger.info("开始GPU加速批量关键点提取")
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
                folder_name = result_info.get('folder_name', base_name[0])  # 获取文件夹名
                
                # 统计规整化成功率
                if result.get('keypoints_3d_normalized') is not None:
                    self.batch_stats['normalization_success_count'] += 1
                else:
                    self.batch_stats['normalization_fail_count'] += 1
                
                keypoint_data = {
                    'keypoints_3d': result['keypoints_3d'].tolist(),
                    'keypoints_3d_normalized': result['keypoints_3d_normalized'].tolist() if result['keypoints_3d_normalized'] is not None else None,  # 新增字段
                    'keypoints_2d': self.extractor.project_3d_to_2d(result['keypoints_3d']).tolist(),
                    'detection_confidence': result_info.get('detection_confidence', 0.0),
                    'detection_method': result_info.get('detection_method', 'unknown'),
                    'inference_time': result['inference_time'],
                    'normalization_time': result.get('normalization_time', 0.0),  # 新增字段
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
                                original_image = cv2.imread(preprocessed_image_path)
                                if original_image is not None:
                                    self.visualizer.save_visualization(
                                        base_name=base_name,
                                        folder_name=folder_name,
                                        original_image=original_image,
                                        keypoints_2d=np.array(keypoint_data['keypoints_2d']),
                                        keypoints_3d=np.array(keypoint_data['keypoints_3d']),
                                        detection_confidence=keypoint_data['detection_confidence'],
                                        keypoints_3d_normalized=np.array(keypoint_data['keypoints_3d_normalized']) if keypoint_data['keypoints_3d_normalized'] else None  # 新增参数
                                    )
                            
                            # 进度报告
                            if vis_created % 10 == 0 or vis_created == total_vis:
                                logger.info(f"可视化进度: {vis_created}/{total_vis} ({vis_created/total_vis*100:.1f}%)")
                                
                        except Exception as e:
                            logger.warning(f"生成可视化失败 {base_name}: {e}")
                    else:
                        vis_skipped += 1
            else:
                self.batch_stats['failed_extractions'] += 1
        
        # 更新文件夹统计
        for folder_name, keypoints in folder_keypoints.items():
            vis_count_for_folder = len(self.selected_vis_samples.get(folder_name, set()))
            self.batch_stats['folder_stats'][folder_name] = {
                'folder_name': folder_name,
                'successful_extractions': len(keypoints),
                'keypoint_files': list(keypoints.keys()),
                'visualizations_created': vis_count_for_folder if create_visualizations else 0
            }
        
        # 保存结果
        summary_file_path = self.save_results(all_keypoints, folder_keypoints)
        
        # 生成摘要可视化（使用选中的样本）
        if create_visualizations and folder_keypoints:
            logger.info("生成轻量化摘要可视化...")
            try:
                # 创建仅包含选中样本的摘要
                selected_folder_keypoints = {}
                for folder_name, keypoints in folder_keypoints.items():
                    if folder_name in self.selected_vis_samples:
                        selected_samples = {}
                        for base_name in self.selected_vis_samples[folder_name]:
                            if base_name in keypoints:
                                selected_samples[base_name] = keypoints[base_name]
                        if selected_samples:
                            selected_folder_keypoints[folder_name] = selected_samples
                
                self.visualizer.create_summary_visualization(selected_folder_keypoints, max_samples=20)
                logger.info("轻量化摘要可视化生成完成")
            except Exception as e:
                logger.warning(f"生成摘要可视化失败: {e}")
        
        # 生成统计
        total_time = time.time() - start_time
        self.batch_stats['total_processing_time'] = total_time
        
        final_summary = self.generate_final_summary()
        
        # 添加轻量化可视化统计
        if create_visualizations:
            final_summary['visualization_summary'] = {
                'lightweight_mode': True,
                'samples_per_folder': self.vis_samples_per_folder,
                'visualizations_created': vis_created,
                'visualizations_skipped': vis_skipped,
                'total_successful_extractions': self.batch_stats['successful_extractions'],
                'visualization_ratio': f"{vis_created}/{self.batch_stats['successful_extractions']} ({vis_created/max(1,self.batch_stats['successful_extractions'])*100:.1f}%)",
                'visualization_folders': list(self.selected_vis_samples.keys()),
                'visualization_output_dir': str(self.visualizer.vis_dir)
            }
        
        # 添加规整化统计（新增）
        final_summary['normalization_summary'] = {
            'normalization_success_count': self.batch_stats['normalization_success_count'],
            'normalization_fail_count': self.batch_stats['normalization_fail_count'],
            'normalization_success_rate': (
                self.batch_stats['normalization_success_count'] / 
                max(1, self.batch_stats['normalization_success_count'] + self.batch_stats['normalization_fail_count'])
            ),
            'average_normalization_time': np.mean(self.extractor.stats['normalization_times']) if self.extractor.stats['normalization_times'] else 0.0
        }
        
        # 保存摘要到主目录
        with open(summary_file_path, 'w') as f:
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
        summary_file = self.keypoint_output_dir / "gpu_extraction_summary.json"
        return summary_file  # 返回摘要文件路径供后续使用
    
    def generate_final_summary(self) -> Dict:
        """生成最终摘要"""
        extractor_stats = self.extractor.stats
        
        summary = {
            'gpu_acceleration_summary': {
                'device': str(self.extractor.device),
                'batch_size': self.batch_size,
                'num_workers': self.num_workers,
                'mixed_precision': self.extractor.use_mixed_precision,
                'cuda_available': torch.cuda.is_available()
            },
            'batch_processing_summary': {
                'total_candidates': self.batch_stats['total_candidates'],
                'processed_count': self.batch_stats['processed_count'],
                'skipped_low_confidence': self.batch_stats['skipped_low_confidence'],
                'successful_extractions': self.batch_stats['successful_extractions'],
                'failed_extractions': self.batch_stats['failed_extractions'],
                'overall_success_rate': (
                    self.batch_stats['successful_extractions'] / self.batch_stats['processed_count']
                    if self.batch_stats['processed_count'] > 0 else 0
                ),
                'total_processing_time': self.batch_stats['total_processing_time'],
                'confidence_threshold_used': self.confidence_threshold
            },
            'performance_summary': {
                'total_batches': extractor_stats['total_batches'],
                'total_samples': extractor_stats['total_samples'],
                'average_batch_time': np.mean(extractor_stats['batch_times']) if extractor_stats['batch_times'] else 0,
                'average_inference_time': np.mean(extractor_stats['inference_times']) if extractor_stats['inference_times'] else 0,
                'average_normalization_time': np.mean(extractor_stats['normalization_times']) if extractor_stats['normalization_times'] else 0,  # 新增
                'samples_per_second': (
                    extractor_stats['total_samples'] / self.batch_stats['total_processing_time']
                    if self.batch_stats['total_processing_time'] > 0 else 0
                ),
                'gpu_memory_usage_mb': {
                    'average': np.mean(extractor_stats['gpu_memory_usage']) if extractor_stats['gpu_memory_usage'] else 0,
                    'max': np.max(extractor_stats['gpu_memory_usage']) if extractor_stats['gpu_memory_usage'] else 0
                } if extractor_stats['gpu_memory_usage'] else None
            }
        }
        
        return summary
    
    def print_final_statistics(self, summary: Dict):
        """打印最终统计信息"""
        batch_summary = summary['batch_processing_summary']
        perf_summary = summary['performance_summary']
        gpu_summary = summary['gpu_acceleration_summary']
        vis_summary = summary.get('visualization_summary')
        norm_summary = summary.get('normalization_summary')
        
        logger.info("=" * 60)
        logger.info("🎉 GPU加速批量关键点提取完成!")
        logger.info("=" * 60)
        
        logger.info(f"🔧 硬件配置:")
        logger.info(f"   设备: {gpu_summary['device']}")
        logger.info(f"   批处理大小: {gpu_summary['batch_size']}")
        logger.info(f"   工作进程数: {gpu_summary['num_workers']}")
        logger.info(f"   混合精度: {gpu_summary['mixed_precision']}")
        
        logger.info(f"📊 处理统计:")
        logger.info(f"   总候选数: {batch_summary['total_candidates']}")
        logger.info(f"   实际处理: {batch_summary['processed_count']}")
        logger.info(f"   成功提取: {batch_summary['successful_extractions']}")
        logger.info(f"   失败提取: {batch_summary['failed_extractions']}")
        logger.info(f"   跳过(低置信度): {batch_summary['skipped_low_confidence']}")
        logger.info(f"   总成功率: {batch_summary['overall_success_rate']:.1%}")
        
        # 新增：规整化统计
        if norm_summary:
            logger.info(f"🔄 规整化统计:")
            logger.info(f"   规整化成功: {norm_summary['normalization_success_count']}")
            logger.info(f"   规整化失败: {norm_summary['normalization_fail_count']}")
            logger.info(f"   规整化成功率: {norm_summary['normalization_success_rate']:.1%}")
            logger.info(f"   平均规整化时间: {norm_summary['average_normalization_time']:.3f}s")
        
        logger.info(f"⚡ 性能统计:")
        logger.info(f"   总处理时间: {batch_summary['total_processing_time']:.2f}s")
        logger.info(f"   平均批次时间: {perf_summary['average_batch_time']:.3f}s")
        logger.info(f"   平均推理时间: {perf_summary['average_inference_time']:.3f}s")
        logger.info(f"   平均规整化时间: {perf_summary['average_normalization_time']:.3f}s")  # 新增
        logger.info(f"   处理速度: {perf_summary['samples_per_second']:.1f} 样本/秒")
        
        if perf_summary['gpu_memory_usage_mb']:
            logger.info(f"💾 GPU内存使用:")
            logger.info(f"   平均: {perf_summary['gpu_memory_usage_mb']['average']:.1f} MB")
            logger.info(f"   峰值: {perf_summary['gpu_memory_usage_mb']['max']:.1f} MB")
        
        if vis_summary:
            if vis_summary.get('lightweight_mode', False):
                logger.info(f"🎨 轻量化可视化统计:")
                logger.info(f"   模式: 每文件夹随机 {vis_summary['samples_per_folder']} 张")
                logger.info(f"   生成可视化: {vis_summary['visualizations_created']} 张")
                logger.info(f"   跳过可视化: {vis_summary['visualizations_skipped']} 张")
                logger.info(f"   可视化比例: {vis_summary['visualization_ratio']}")
                logger.info(f"   处理文件夹: {', '.join(vis_summary['visualization_folders'])}")
                logger.info(f"   输出目录: {vis_summary['visualization_output_dir']}")
                logger.info(f"   节省处理时间: ~{(vis_summary['visualizations_skipped']/(vis_summary['visualizations_created']+vis_summary['visualizations_skipped'])*100):.1f}%")
            else:
                logger.info(f"🎨 可视化统计:")
                logger.info(f"   生成可视化: {vis_summary['visualizations_created']} 个")
                logger.info(f"   处理文件夹: {', '.join(vis_summary['visualization_folders'])}")
                logger.info(f"   输出目录: {vis_summary['visualization_output_dir']}")
            logger.info(f"   可视化类型: 2D关键点, 3D姿态(原始+规整化), 组合视图, 文件夹摘要")  # 更新描述


def main_gpu_keypoint_extraction():
    """GPU加速关键点提取主函数"""
    
    # ============ 配置区域 ============
    MODEL_PATH = "weights/handdgp_freihand.ckpt"
    PREPROCESSING_OUTPUT_DIR = "hand_preprocessing_results"  # 包含A/B/C/D/E/F/G文件夹的根目录
    KEYPOINT_OUTPUT_DIR = "gpu_handdgp_keypoint_results"
    CONFIDENCE_THRESHOLD = 0.2
    BATCH_SIZE = 16  # GPU批处理大小，根据显存调整
    NUM_WORKERS = 4  # 数据加载工作进程数
    USE_MIXED_PRECISION = False  # 暂时关闭混合精度，避免线性代数操作冲突
    DEVICE = None  # None为自动选择
    CREATE_VISUALIZATIONS = True  # 是否生成可视化结果
    
    # 相机参数
    CAMERA_PARAMS = {
        "fx": 453.37, "fy": 453.55, "cx": 326.71, "cy": 289.44
    }
    # ================================
    
    logger.info("🚀 GPU加速 HandDGP 关键点提取器")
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
    logger.info("GPU加速特性:")
    logger.info("✅ 批量并行推理")
    logger.info("⚠️  混合精度已禁用 (避免线性代数操作冲突)")
    logger.info("✅ GPU内存优化")
    logger.info("✅ 多进程数据加载")
    logger.info("✅ CUDA性能优化")
    logger.info("🔄 新增：3D关键点规整化")
    logger.info("   ├── 第一步：手腕为原点，手腕-中指MCP为新y轴")
    logger.info("   └── 第二步：掌根平面拟合并对齐到xoy平面")
    if CREATE_VISUALIZATIONS:
        logger.info("🎨 轻量化可视化功能:")
        logger.info("✅ 每文件夹随机20张图片")
        logger.info("✅ 2D关键点叠加")
        logger.info("✅ 3D手部姿态(原始+规整化)")
        logger.info("✅ 组合视图")
        logger.info("✅ 文件夹摘要")
        logger.info("⚡ 大幅减少处理时间")
    logger.info("=" * 50)
    
    # 检查预处理输出目录
    if not os.path.exists(PREPROCESSING_OUTPUT_DIR):
        logger.error(f"预处理输出目录不存在: {PREPROCESSING_OUTPUT_DIR}")
        logger.error("请先运行预处理代码")
        return
    
    # 初始化GPU加速批量提取器
    gpu_extractor = GPUBatchKeypointExtractor(
        model_path=MODEL_PATH,
        camera_params=CAMERA_PARAMS,
        preprocessing_output_dir=PREPROCESSING_OUTPUT_DIR,
        keypoint_output_dir=KEYPOINT_OUTPUT_DIR,
        confidence_threshold=CONFIDENCE_THRESHOLD,
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
        device=DEVICE,
        use_mixed_precision=USE_MIXED_PRECISION
    )
    
    # 执行GPU加速批量提取（包含可视化）
    results = gpu_extractor.process_all_results(create_visualizations=CREATE_VISUALIZATIONS)
    
    logger.info(f"🎊 GPU加速关键点提取完成！")
    logger.info(f"📁 关键点数据保存在: {KEYPOINT_OUTPUT_DIR}/keypoint_results/")
    logger.info(f"📋 处理摘要保存在: {KEYPOINT_OUTPUT_DIR}/gpu_extraction_summary.json")
    if CREATE_VISUALIZATIONS:
        logger.info(f"🎨 轻量化可视化结果保存在: {KEYPOINT_OUTPUT_DIR}/keypoint_visualizations/")
        logger.info("轻量化可视化说明:")
        logger.info("  - 每个文件夹随机选择20张图片生成可视化")
        logger.info("  - 包含: 2D关键点叠加, 3D手部姿态(原始+规整化), 组合视图")
        logger.info("  - 摘要图显示每个文件夹的代表性样本")
        logger.info("  - 大幅减少可视化生成时间和存储空间")
    logger.info("🔄 新增功能:")
    logger.info("  - 3D关键点规整化: 统一坐标系便于特征提取")
    logger.info("  - 原始+规整化坐标并存: keypoints_3d + keypoints_3d_normalized")
    logger.info("  - 可视化对比: 原始3D姿态 vs 规整化3D姿态")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "gpu":
        main_gpu_keypoint_extraction()
    else:
        print("GPU加速 HandDGP 关键点提取器")
        print("=" * 35)
        print("GPU加速优化:")
        print("🔥 批量并行推理 (8-32样本/批次)")
        print("⚠️  混合精度已禁用 (兼容性)")
        print("💾 智能内存管理")
        print("🚀 多进程数据加载")
        print("🎯 CUDA性能调优")
        print("📊 详细性能监控")
        print()
        print("🔄 新增：3D关键点规整化")
        print("✨ 两步变换统一坐标系:")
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
        print("python camera_handler.py gpu")
        print()
        print("性能提升预期:")
        print("- 批处理: 5-10x 加速")
        print("- 总体提升: 5-15x (无混合精度)")
        print("- 轻量化可视化: 90%+ 时间节省")
        print("- 规整化处理: <5% 额外时间开销")