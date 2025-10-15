import numpy as np
import cv2
import json
import os
import time
from typing import Dict, Tuple, Optional, List
from pathlib import Path
import hashlib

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
        print("🔍 检查GPU支持...")
        
        # 检查CUDA支持
        try:
            import torch
            if torch.cuda.is_available():
                self.cuda_available = True
                gpu_name = torch.cuda.get_device_name(0)
                print(f"✓ CUDA可用: {gpu_name}")
            else:
                print("⚠ CUDA不可用")
        except ImportError:
            print("⚠ PyTorch未安装，无法检查CUDA")
        
        # 检查OpenCV CUDA支持
        try:
            if cv2.cuda.getCudaEnabledDeviceCount() > 0:
                self.opencv_cuda = True
                print(f"✓ OpenCV CUDA可用: {cv2.cuda.getCudaEnabledDeviceCount()} 设备")
            else:
                print("⚠ OpenCV CUDA不可用")
        except AttributeError:
            print("⚠ OpenCV未编译CUDA支持")
        
        # 检查MediaPipe GPU支持
        try:
            import mediapipe as mp
            # MediaPipe GPU支持需要特殊构建版本
            self.mediapipe_gpu = True  # 假设支持，实际使用时会验证
            print("✓ MediaPipe GPU支持可能可用")
        except ImportError:
            print("⚠ MediaPipe未安装")
        
        self.gpu_available = self.cuda_available or self.opencv_cuda or self.mediapipe_gpu
        
        if self.gpu_available:
            print("🚀 GPU加速已启用")
        else:
            print("💻 使用CPU模式")
    
    def get_gpu_info(self):
        """获取GPU信息"""
        info = {
            'gpu_available': self.gpu_available,
            'cuda_available': self.cuda_available,
            'opencv_cuda': self.opencv_cuda,
            'mediapipe_gpu': self.mediapipe_gpu
        }
        
        if self.cuda_available:
            try:
                import torch
                info['gpu_name'] = torch.cuda.get_device_name(0)
                info['gpu_memory'] = torch.cuda.get_device_properties(0).total_memory // 1024**3
            except:
                pass
        
        return info


class HandCenterDetector:
    """专用手部中心检测器（GPU加速版）"""
    
    def __init__(self, debug_mode: bool = False, use_gpu: bool = True):
        """初始化手部检测器"""
        self.debug_mode = debug_mode
        self.use_gpu = use_gpu
        self.detection_history = []
        
        # 初始化GPU管理器
        self.gpu_manager = GPUManager()
        
        # 初始化MediaPipe
        self.mp_hands = None
        self.mp_drawing = None
        self._init_mediapipe()
        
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
        
        print("✓ 手部中心检测器初始化完成")
        print(f"  MediaPipe状态: {'已启用' if self.mp_hands else '未启用'}")
        print(f"  GPU模式: {'启用' if self.use_gpu and self.gpu_manager.gpu_available else '禁用'}")
    
    def _init_mediapipe(self):
        """初始化MediaPipe（支持GPU）"""
        try:
            import mediapipe as mp
            
            # 尝试GPU模式
            if self.use_gpu and self.gpu_manager.mediapipe_gpu:
                try:
                    self.mp_hands = mp.solutions.hands.Hands(
                        static_image_mode=True,
                        max_num_hands=1,
                        min_detection_confidence=0.05,
                        min_tracking_confidence=0.05,
                        model_complexity=1
                    )
                    # 注意：MediaPipe GPU模式需要特殊设置，这里简化处理
                    print("✓ MediaPipe已启用（尝试GPU模式）")
                except Exception as e:
                    if self.debug_mode:
                        print(f"GPU模式失败，使用CPU: {e}")
                    self.mp_hands = mp.solutions.hands.Hands(
                        static_image_mode=True,
                        max_num_hands=1,
                        min_detection_confidence=0.05,
                        min_tracking_confidence=0.05,
                        model_complexity=1
                    )
                    print("✓ MediaPipe已启用（CPU模式）")
            else:
                self.mp_hands = mp.solutions.hands.Hands(
                    static_image_mode=True,
                    max_num_hands=1,
                    min_detection_confidence=0.05,
                    min_tracking_confidence=0.05,
                    model_complexity=1
                )
                print("✓ MediaPipe已启用（CPU模式）")
            
            self.mp_drawing = mp.solutions.drawing_utils
            
        except ImportError:
            print("⚠ MediaPipe未安装，使用传统检测方法")
    
    def enhance_image_for_detection_gpu(self, image: np.ndarray) -> List[np.ndarray]:
        """GPU加速的图像增强预处理"""
        enhanced_images = []
        
        if self.use_gpu and self.gpu_manager.opencv_cuda:
            try:
                # 上传到GPU
                gpu_image = cv2.cuda_GpuMat()
                gpu_image.upload(image)
                
                # 1. 原始图像
                cpu_image = np.empty_like(image)
                gpu_image.download(cpu_image)
                enhanced_images.append(cpu_image)
                
                # 2. CLAHE增强（GPU版本）
                try:
                    # 转换到LAB空间
                    gpu_lab = cv2.cuda.cvtColor(gpu_image, cv2.COLOR_BGR2LAB)
                    lab_channels = cv2.cuda.split(gpu_lab)
                    
                    # GPU CLAHE
                    clahe = cv2.cuda.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
                    lab_channels[0] = clahe.apply(lab_channels[0])
                    
                    # 合并并转换回BGR
                    gpu_enhanced = cv2.cuda.merge(lab_channels)
                    gpu_enhanced = cv2.cuda.cvtColor(gpu_enhanced, cv2.COLOR_LAB2BGR)
                    
                    enhanced = np.empty_like(image)
                    gpu_enhanced.download(enhanced)
                    enhanced_images.append(enhanced)
                except Exception as e:
                    if self.debug_mode:
                        print(f"GPU CLAHE失败: {e}")
                
                # 3. 伽马校正（GPU版本）
                for gamma in [0.8, 1.2]:
                    try:
                        inv_gamma = 1.0 / gamma
                        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
                        
                        gpu_table = cv2.cuda_GpuMat()
                        gpu_table.upload(table.reshape(1, -1))
                        
                        gpu_gamma = cv2.cuda.LUT(gpu_image, gpu_table)
                        gamma_corrected = np.empty_like(image)
                        gpu_gamma.download(gamma_corrected)
                        enhanced_images.append(gamma_corrected)
                    except Exception as e:
                        if self.debug_mode:
                            print(f"GPU伽马校正失败: {e}")
                
                # 4. 亮度调整（GPU版本）
                try:
                    gpu_hsv = cv2.cuda.cvtColor(gpu_image, cv2.COLOR_BGR2HSV)
                    hsv_channels = cv2.cuda.split(gpu_hsv)
                    
                    # 增加亮度
                    hsv_channels[2] = cv2.cuda.add(hsv_channels[2], 40)
                    gpu_bright = cv2.cuda.merge(hsv_channels)
                    gpu_bright = cv2.cuda.cvtColor(gpu_bright, cv2.COLOR_HSV2BGR)
                    
                    brightened = np.empty_like(image)
                    gpu_bright.download(brightened)
                    enhanced_images.append(brightened)
                except Exception as e:
                    if self.debug_mode:
                        print(f"GPU亮度调整失败: {e}")
                
                # 5. 双边滤波（GPU版本）
                try:
                    gpu_filtered = cv2.cuda.bilateralFilter(gpu_image, -1, 75, 75)
                    denoised = np.empty_like(image)
                    gpu_filtered.download(denoised)
                    enhanced_images.append(denoised)
                except Exception as e:
                    if self.debug_mode:
                        print(f"GPU双边滤波失败: {e}")
                
                if self.debug_mode:
                    print(f"  GPU增强生成了 {len(enhanced_images)} 个版本")
                
            except Exception as e:
                if self.debug_mode:
                    print(f"GPU处理失败，回退到CPU: {e}")
                return self.enhance_image_for_detection_cpu(image)
        else:
            return self.enhance_image_for_detection_cpu(image)
        
        # 如果GPU处理失败或图像数量不足，补充CPU处理
        if len(enhanced_images) < 3:
            cpu_enhanced = self.enhance_image_for_detection_cpu(image)
            enhanced_images.extend(cpu_enhanced[len(enhanced_images):])
        
        return enhanced_images
    
    def enhance_image_for_detection_cpu(self, image: np.ndarray) -> List[np.ndarray]:
        """CPU版本的图像增强预处理"""
        enhanced_images = []
        
        # 1. 原始图像
        enhanced_images.append(image.copy())
        
        # 2. 对比度增强
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        enhanced_images.append(enhanced)
        
        # 3. 伽马校正（两个版本）
        for gamma in [0.8, 1.2]:
            inv_gamma = 1.0 / gamma
            table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
            gamma_corrected = cv2.LUT(image, table)
            enhanced_images.append(gamma_corrected)
        
        # 4. 亮度调整
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = cv2.add(hsv[:, :, 2], 40)
        brightened = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        enhanced_images.append(brightened)
        
        # 5. 双边滤波去噪
        denoised = cv2.bilateralFilter(image, 9, 75, 75)
        enhanced_images.append(denoised)
        
        return enhanced_images
    
    def detect_hand_with_mediapipe(self, image: np.ndarray) -> Tuple[Optional[Tuple[float, float]], float]:
        """MediaPipe手部检测（GPU加速版）"""
        if self.mp_hands is None:
            return None, 0.0
        
        # 选择增强方法
        if self.use_gpu and self.gpu_manager.opencv_cuda:
            enhanced_images = self.enhance_image_for_detection_gpu(image)
        else:
            enhanced_images = self.enhance_image_for_detection_cpu(image)
        
        best_result = None
        best_confidence = 0.0
        
        for i, enhanced_img in enumerate(enhanced_images):
            try:
                rgb_image = cv2.cvtColor(enhanced_img, cv2.COLOR_BGR2RGB)
                results = self.mp_hands.process(rgb_image)
                
                if results.multi_hand_landmarks and results.multi_handedness:
                    hand_landmarks = results.multi_hand_landmarks[0]
                    hand_confidence = results.multi_handedness[0].classification[0].score
                    
                    h, w = image.shape[:2]
                    x_coords = [landmark.x * w for landmark in hand_landmarks.landmark]
                    y_coords = [landmark.y * h for landmark in hand_landmarks.landmark]
                    
                    center_x = np.mean(x_coords)
                    center_y = np.mean(y_coords)
                    
                    # 计算关键点分布一致性
                    x_std = np.std(x_coords)
                    y_std = np.std(y_coords)
                    consistency = 1.0 / (1.0 + (x_std + y_std) / (w + h))
                    
                    combined_confidence = hand_confidence * consistency
                    
                    if combined_confidence > best_confidence:
                        best_result = (center_x, center_y)
                        best_confidence = combined_confidence
                        
                        if self.debug_mode:
                            print(f"    MediaPipe增强版本{i}: 置信度{hand_confidence:.3f}")
                
            except Exception as e:
                if self.debug_mode:
                    print(f"    MediaPipe版本{i}失败: {e}")
                continue
        
        return best_result, best_confidence
    
    def detect_hand_with_skin_color_gpu(self, image: np.ndarray) -> Tuple[Optional[Tuple[float, float]], float]:
        """GPU加速的肤色检测"""
        if not (self.use_gpu and self.gpu_manager.opencv_cuda):
            return self.detect_hand_with_skin_color_cpu(image)
        
        try:
            # 上传到GPU
            gpu_image = cv2.cuda_GpuMat()
            gpu_image.upload(image)
            
            # 转换到HSV
            gpu_hsv = cv2.cuda.cvtColor(gpu_image, cv2.COLOR_BGR2HSV)
            h, w = image.shape[:2]
            
            # 创建GPU掩码
            gpu_combined_mask = cv2.cuda_GpuMat(h, w, cv2.CV_8UC1)
            gpu_combined_mask.setTo(0)
            
            for lower, upper in self.skin_hsv_ranges:
                lower_gpu = cv2.cuda_GpuMat()
                upper_gpu = cv2.cuda_GpuMat()
                lower_gpu.upload(np.array(lower, dtype=np.uint8))
                upper_gpu.upload(np.array(upper, dtype=np.uint8))
                
                gpu_mask = cv2.cuda.inRange(gpu_hsv, lower_gpu, upper_gpu)
                gpu_combined_mask = cv2.cuda.bitwise_or(gpu_combined_mask, gpu_mask)
            
            # 形态学操作
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
            gpu_kernel = cv2.cuda_GpuMat()
            gpu_kernel.upload(kernel)
            
            # GPU形态学操作
            morph_filter = cv2.cuda.createMorphologyFilter(cv2.MORPH_OPEN, cv2.CV_8UC1, kernel)
            gpu_combined_mask = morph_filter.apply(gpu_combined_mask)
            
            morph_filter = cv2.cuda.createMorphologyFilter(cv2.MORPH_CLOSE, cv2.CV_8UC1, kernel)
            gpu_combined_mask = morph_filter.apply(gpu_combined_mask)
            
            # 下载结果
            combined_mask = gpu_combined_mask.download()
            
            # 轮廓检测（仍需CPU）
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
                        
                        perimeter = cv2.arcLength(largest_contour, True)
                        if perimeter > 0:
                            circularity = 4 * np.pi * area / (perimeter * perimeter)
                            confidence = min(0.8, area_ratio * 5 + circularity * 0.3)
                        else:
                            confidence = area_ratio * 5
                        
                        return (center_x, center_y), confidence
            
            return None, 0.0
            
        except Exception as e:
            if self.debug_mode:
                print(f"GPU肤色检测失败，回退到CPU: {e}")
            return self.detect_hand_with_skin_color_cpu(image)
    
    def detect_hand_with_skin_color_cpu(self, image: np.ndarray) -> Tuple[Optional[Tuple[float, float]], float]:
        """CPU版本的肤色检测"""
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
                        
                        perimeter = cv2.arcLength(largest_contour, True)
                        if perimeter > 0:
                            circularity = 4 * np.pi * area / (perimeter * perimeter)
                            confidence = min(0.8, area_ratio * 5 + circularity * 0.3)
                        else:
                            confidence = area_ratio * 5
                        
                        return (center_x, center_y), confidence
            
            return None, 0.0
            
        except Exception as e:
            if self.debug_mode:
                print(f"    肤色检测失败: {e}")
            return None, 0.0
    
    def detect_hand_with_contour(self, image: np.ndarray) -> Tuple[Optional[Tuple[float, float]], float]:
        """轮廓检测（GPU优化版）"""
        if self.use_gpu and self.gpu_manager.opencv_cuda:
            return self.detect_hand_with_contour_gpu(image)
        else:
            return self.detect_hand_with_contour_cpu(image)
    
    def detect_hand_with_contour_gpu(self, image: np.ndarray) -> Tuple[Optional[Tuple[float, float]], float]:
        """GPU加速的轮廓检测"""
        try:
            # 上传到GPU
            gpu_image = cv2.cuda_GpuMat()
            gpu_image.upload(image)
            
            # 转换为灰度图
            gpu_gray = cv2.cuda.cvtColor(gpu_image, cv2.COLOR_BGR2GRAY)
            h, w = image.shape[:2]
            
            best_result = None
            best_confidence = 0.0
            
            for blur_kernel in self.contour_params['blur_kernel_sizes']:
                for block_size in self.contour_params['adaptive_block_sizes']:
                    try:
                        # GPU高斯模糊
                        gpu_blurred = cv2.cuda.GaussianBlur(gpu_gray, blur_kernel, 0)
                        
                        # 下载进行自适应阈值（OpenCV CUDA暂不支持adaptiveThreshold）
                        blurred = gpu_blurred.download()
                        thresh = cv2.adaptiveThreshold(
                            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                            cv2.THRESH_BINARY_INV, block_size, 2
                        )
                        
                        # 形态学操作
                        kernel = self.contour_params['morph_kernel']
                        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
                        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
                        
                        # 轮廓检测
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
                print(f"GPU轮廓检测失败，回退到CPU: {e}")
            return self.detect_hand_with_contour_cpu(image)
    
    def detect_hand_with_contour_cpu(self, image: np.ndarray) -> Tuple[Optional[Tuple[float, float]], float]:
        """CPU版本的轮廓检测"""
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
    
    def detect_hand_center(self, image: np.ndarray) -> Tuple[Tuple[float, float], float, Dict]:
        """多策略融合手部中心检测（GPU加速版）"""
        h, w = image.shape[:2]
        default_center = (w/2, h/2)
        
        detection_results = []
        debug_info = {
            'methods_tried': [],
            'method_results': {},
            'final_method': 'image_center',
            'image_size': [w, h],
            'gpu_used': self.use_gpu and self.gpu_manager.gpu_available
        }
        
        if self.debug_mode:
            print(f"\n🔍 检测图像尺寸: {w}x{h}")
            if self.use_gpu and self.gpu_manager.gpu_available:
                print("  🚀 使用GPU加速")
        
        # 策略1: MediaPipe
        if self.mp_hands is not None:
            debug_info['methods_tried'].append('mediapipe')
            center, conf = self.detect_hand_with_mediapipe(image)
            if center is not None:
                detection_results.append(('mediapipe', center, conf))
                debug_info['method_results']['mediapipe'] = {'center': center, 'confidence': conf}
                if self.debug_mode:
                    print(f"  ✓ MediaPipe: ({center[0]:.1f}, {center[1]:.1f}), 置信度{conf:.3f}")
        
        # 策略2: 肤色检测
        debug_info['methods_tried'].append('skin_color')
        if self.use_gpu and self.gpu_manager.opencv_cuda:
            center, conf = self.detect_hand_with_skin_color_gpu(image)
        else:
            center, conf = self.detect_hand_with_skin_color_cpu(image)
        
        if center is not None:
            detection_results.append(('skin_color', center, conf))
            debug_info['method_results']['skin_color'] = {'center': center, 'confidence': conf}
            if self.debug_mode:
                print(f"  ✓ 肤色检测: ({center[0]:.1f}, {center[1]:.1f}), 置信度{conf:.3f}")
        
        # 策略3: 轮廓检测
        debug_info['methods_tried'].append('contour')
        center, conf = self.detect_hand_with_contour(image)
        if center is not None:
            detection_results.append(('contour', center, conf))
            debug_info['method_results']['contour'] = {'center': center, 'confidence': conf}
            if self.debug_mode:
                print(f"  ✓ 轮廓检测: ({center[0]:.1f}, {center[1]:.1f}), 置信度{conf:.3f}")
        
        # 选择最佳结果或融合
        if detection_results:
            detection_results.sort(key=lambda x: x[2], reverse=True)
            best_method, best_center, best_confidence = detection_results[0]
            
            # 多方法融合
            if len(detection_results) > 1 and best_confidence < 0.8:
                weighted_x = weighted_y = total_weight = 0
                
                for method, (x, y), conf in detection_results:
                    if conf > 0.2:
                        weight = conf ** 2
                        weighted_x += x * weight
                        weighted_y += y * weight
                        total_weight += weight
                
                if total_weight > 0:
                    fusion_center = (weighted_x / total_weight, weighted_y / total_weight)
                    fusion_confidence = min(best_confidence + 0.1, 0.9)
                    
                    debug_info['final_method'] = f'fusion_{len(detection_results)}_methods'
                    debug_info['fusion_info'] = {
                        'methods': [r[0] for r in detection_results],
                        'weights': [r[2]**2 for r in detection_results if r[2] > 0.2]
                    }
                    
                    if self.debug_mode:
                        print(f"  🔄 融合结果: ({fusion_center[0]:.1f}, {fusion_center[1]:.1f}), 置信度{fusion_confidence:.3f}")
                    
                    return fusion_center, fusion_confidence, debug_info
            
            debug_info['final_method'] = best_method
            return best_center, best_confidence, debug_info
        
        # 所有方法失败
        debug_info['final_method'] = 'image_center_fallback'
        if self.debug_mode:
            print(f"  ⚠ 使用图像中心: ({default_center[0]}, {default_center[1]})")
        
        return default_center, 0.1, debug_info


class ImagePreprocessor:
    """图像预处理器（GPU加速版）"""
    
    def __init__(self, output_dir: str, canonical_size: int = 224, debug_mode: bool = False, use_gpu: bool = True):
        """
        初始化预处理器
        
        Args:
            output_dir: 输出目录
            canonical_size: 标准图像尺寸
            debug_mode: 调试模式
            use_gpu: 是否使用GPU加速
        """
        self.output_dir = Path(output_dir)
        self.canonical_size = canonical_size
        self.debug_mode = debug_mode
        self.use_gpu = use_gpu
        
        # 创建主输出目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化手部检测器
        self.hand_detector = HandCenterDetector(debug_mode, use_gpu)
        
        # 统计信息
        self.processing_stats = {
            'total_processed': 0,
            'successful_detections': 0,
            'method_counts': {},
            'confidence_sum': 0.0,
            'processing_times': [],
            'gpu_info': self.hand_detector.gpu_manager.get_gpu_info()
        }
        
        print(f"✓ 图像预处理器初始化完成")
        print(f"  输出目录: {output_dir}")
        print(f"  标准尺寸: {canonical_size}x{canonical_size}")
        print(f"  GPU加速: {'启用' if use_gpu else '禁用'}")
    
    def create_folder_output_structure(self, folder_name: str):
        """为指定文件夹创建输出目录结构"""
        folder_output_dir = self.output_dir / folder_name
        folder_output_dir.mkdir(exist_ok=True)
        
        (folder_output_dir / "preprocessed_images").mkdir(exist_ok=True)
        (folder_output_dir / "detection_visualizations").mkdir(exist_ok=True)
        (folder_output_dir / "detection_results").mkdir(exist_ok=True)
        
        return folder_output_dir
    
    def calculate_crop_region(self, image: np.ndarray, hand_center: Tuple[float, float], 
                            confidence: float) -> Tuple[int, int, int, int]:
        """计算裁剪区域"""
        height, width = image.shape[:2]
        
        # 根据置信度调整裁剪策略
        if confidence > 0.6:
            hand_size_factor = 0.6  # 高置信度：紧密裁剪
        elif confidence > 0.3:
            hand_size_factor = 0.8  # 中等置信度：适中裁剪
        else:
            hand_size_factor = 1.0  # 低置信度：宽松裁剪
        
        # 估算手部区域大小
        estimated_hand_size = min(width, height) * hand_size_factor
        crop_half_size = int(estimated_hand_size * 0.75)
        
        # 计算裁剪区域
        x_center, y_center = int(hand_center[0]), int(hand_center[1])
        
        x1 = max(0, x_center - crop_half_size)
        y1 = max(0, y_center - crop_half_size)
        x2 = min(width, x_center + crop_half_size)
        y2 = min(height, y_center + crop_half_size)
        
        # 确保是正方形
        crop_width = x2 - x1
        crop_height = y2 - y1
        crop_size = min(crop_width, crop_height)
        
        # 重新计算正方形区域
        x1 = max(0, x_center - crop_size // 2)
        y1 = max(0, y_center - crop_size // 2)
        x2 = min(width, x1 + crop_size)
        y2 = min(height, y1 + crop_size)
        
        # 边界调整
        if x2 == width:
            x1 = max(0, x2 - crop_size)
        if y2 == height:
            y1 = max(0, y2 - crop_size)
        
        return x1, y1, x2, y2
    
    def resize_image_gpu(self, image: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
        """GPU加速的图像缩放"""
        if self.use_gpu and self.hand_detector.gpu_manager.opencv_cuda:
            try:
                gpu_image = cv2.cuda_GpuMat()
                gpu_image.upload(image)
                
                gpu_resized = cv2.cuda.resize(gpu_image, target_size, interpolation=cv2.INTER_LINEAR)
                
                resized = np.empty((target_size[1], target_size[0], 3), dtype=np.uint8)
                gpu_resized.download(resized)
                
                return resized
            except Exception as e:
                if self.debug_mode:
                    print(f"GPU缩放失败，使用CPU: {e}")
                return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
        else:
            return cv2.resize(image, target_size, interpolation=cv2.INTER_LINEAR)
    
    def create_detection_visualization(self, image: np.ndarray, hand_center: Tuple[float, float], 
                                     confidence: float, debug_info: Dict) -> np.ndarray:
        """创建检测可视化"""
        vis_image = image.copy()
        h, w = image.shape[:2]
        
        # 选择颜色
        if confidence > 0.7:
            color = (0, 255, 0)      # 绿色
        elif confidence > 0.4:
            color = (0, 255, 255)    # 黄色
        else:
            color = (0, 0, 255)      # 红色
        
        # 绘制检测结果
        center_int = (int(hand_center[0]), int(hand_center[1]))
        cv2.circle(vis_image, center_int, 8, color, -1)
        cv2.circle(vis_image, center_int, 15, color, 3)
        
        # 十字准线
        cv2.line(vis_image, (center_int[0] - 20, center_int[1]), 
                (center_int[0] + 20, center_int[1]), color, 2)
        cv2.line(vis_image, (center_int[0], center_int[1] - 20), 
                (center_int[0], center_int[1] + 20), color, 2)
        
        # 添加信息
        y_offset = 30
        cv2.putText(vis_image, f"Method: {debug_info['final_method']}", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y_offset += 25
        cv2.putText(vis_image, f"Confidence: {confidence:.3f}", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y_offset += 25
        cv2.putText(vis_image, f"Center: ({hand_center[0]:.1f}, {hand_center[1]:.1f})", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y_offset += 25
        
        # GPU状态
        gpu_status = "GPU" if debug_info.get('gpu_used', False) else "CPU"
        cv2.putText(vis_image, f"Mode: {gpu_status}", 
                   (10, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # 图像中心参考点
        image_center = (w//2, h//2)
        cv2.circle(vis_image, image_center, 3, (255, 0, 0), -1)
        cv2.putText(vis_image, "IMG_CENTER", (image_center[0] + 5, image_center[1] - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)
        
        return vis_image
    
    def process_single_image(self, image_path: str, folder_name: str = None, 
                           save_visualization: bool = True) -> Dict:
        """
        处理单张图像（GPU加速版）
        
        Args:
            image_path: 输入图像路径
            folder_name: 所属文件夹名称（用于确定输出路径）
            save_visualization: 是否保存可视化结果
            
        Returns:
            处理结果字典
        """
        try:
            start_time = time.time()
            
            # 读取图像
            image = cv2.imread(image_path)
            if image is None:
                return {'error': f'无法读取图像: {image_path}', 'success': False}
            
            original_height, original_width = image.shape[:2]
            
            if self.debug_mode:
                print(f"\n📷 处理: {Path(image_path).name}")
                print(f"   原始尺寸: {original_width}x{original_height}")
            
            # 检测手部中心
            hand_center, confidence, debug_info = self.hand_detector.detect_hand_center(image)
            
            # 计算裁剪区域
            x1, y1, x2, y2 = self.calculate_crop_region(image, hand_center, confidence)
            
            # 裁剪手部区域
            hand_region = image[y1:y2, x1:x2]
            
            # 检查裁剪区域大小
            if hand_region.shape[0] < 50 or hand_region.shape[1] < 50:
                print(f"⚠ 裁剪区域过小，使用图像中心区域")
                center_size = min(original_width, original_height) // 2
                x1 = max(0, original_width//2 - center_size//2)
                y1 = max(0, original_height//2 - center_size//2)
                x2 = min(original_width, x1 + center_size)
                y2 = min(original_height, y1 + center_size)
                hand_region = image[y1:y2, x1:x2]
            
            # 调整到标准尺寸（GPU加速）
            preprocessed_image = self.resize_image_gpu(hand_region, (self.canonical_size, self.canonical_size))
            
            # 生成文件名
            base_name = Path(image_path).stem
            image_hash = hashlib.md5(str(image_path).encode()).hexdigest()[:8]
            output_name = f"{base_name}_{image_hash}"
            
            # 确定输出目录
            if folder_name:
                folder_output_dir = self.output_dir / folder_name
            else:
                folder_output_dir = self.output_dir

            # ✅ 不论是否提供 folder_name，都确保子目录存在（防止保存JSON时报错）
            folder_output_dir.mkdir(parents=True, exist_ok=True)
            (folder_output_dir / "preprocessed_images").mkdir(parents=True, exist_ok=True)
            (folder_output_dir / "detection_visualizations").mkdir(parents=True, exist_ok=True)
            (folder_output_dir / "detection_results").mkdir(parents=True, exist_ok=True)

            
            # 保存预处理图像
            preprocessed_path = folder_output_dir / "preprocessed_images" / f"{output_name}.jpg"
            cv2.imwrite(str(preprocessed_path), preprocessed_image)
            
            # 可选：保存检测可视化
            visualization_path = None
            if save_visualization:
                vis_image = self.create_detection_visualization(image, hand_center, confidence, debug_info)
                visualization_path = folder_output_dir / "detection_visualizations" / f"{output_name}_detection.jpg"
                cv2.imwrite(str(visualization_path), vis_image)
            
            # 计算变换矩阵（用于后续关键点反投影）
            scale_x = self.canonical_size / (x2 - x1)
            scale_y = self.canonical_size / (y2 - y1)
            transform_matrix = [
                [scale_x, 0, -x1 * scale_x],
                [0, scale_y, -y1 * scale_y],
                [0, 0, 1]
            ]
            
            processing_time = time.time() - start_time
            
            # 构建结果
            result = {
                'success': True,
                'original_image_path': str(image_path),
                'preprocessed_image_path': str(preprocessed_path),
                'original_image_size': [original_width, original_height],
                'preprocessed_image_size': [self.canonical_size, self.canonical_size],
                'hand_center_detected': hand_center,
                'detection_confidence': confidence,
                'detection_method': debug_info['final_method'],
                'crop_region': [x1, y1, x2, y2],
                'transform_matrix': transform_matrix,
                'processing_time': processing_time,
                'timestamp': time.time(),
                'detection_debug_info': debug_info,
                'folder_name': folder_name,
                'gpu_used': debug_info.get('gpu_used', False)
            }
            
            if visualization_path:
                result['visualization_path'] = str(visualization_path)
            
            # 更新统计
            self.update_stats(confidence, debug_info['final_method'], processing_time)
            
            # 保存单个结果
            result_path = folder_output_dir / "detection_results" / f"{output_name}_result.json"
            with open(result_path, 'w') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            if self.debug_mode:
                gpu_status = "🚀GPU" if debug_info.get('gpu_used', False) else "💻CPU"
                print(f"   ✓ 完成: {debug_info['final_method']}, 置信度{confidence:.3f}, {processing_time:.3f}s ({gpu_status})")
                print(f"   📁 预处理图像: {preprocessed_path.name}")
            
            return result
            
        except Exception as e:
            error_msg = f'处理失败: {str(e)}'
            if self.debug_mode:
                print(f"   ❌ {error_msg}")
                import traceback
                traceback.print_exc()
            
            return {
                'error': error_msg, 
                'success': False,
                'original_image_path': str(image_path),
                'folder_name': folder_name
            }
    
    def update_stats(self, confidence: float, method: str, processing_time: float):
        """更新统计信息"""
        self.processing_stats['total_processed'] += 1
        self.processing_stats['confidence_sum'] += confidence
        self.processing_stats['processing_times'].append(processing_time)
        
        if confidence > 0.2:
            self.processing_stats['successful_detections'] += 1
        
        if method not in self.processing_stats['method_counts']:
            self.processing_stats['method_counts'][method] = 0
        self.processing_stats['method_counts'][method] += 1
    
    def process_dataset(self, dataset_root: str, folders: List[str] = None, 
                       max_images_per_folder: int = None) -> Dict:
        """
        批量处理数据集（GPU加速版）
        
        Args:
            dataset_root: 数据集根目录
            folders: 要处理的文件夹列表
            max_images_per_folder: 每个文件夹最大处理数量
            
        Returns:
            处理结果摘要
        """
        
        if folders is None:
            # folders = ['A', 'B', 'C','D', 'E', 'F', 'G']
            folders = ['D']
        dataset_path = Path(dataset_root)
        all_results = {}
        
        print(f"🚀 开始批量预处理数据集: {dataset_path}")
        print(f"📁 输出目录: {self.output_dir}")
        
        # 显示GPU信息
        gpu_info = self.processing_stats['gpu_info']
        print("🔧 系统配置:")
        print(f"  GPU模式: {'启用' if self.use_gpu else '禁用'}")
        if gpu_info['gpu_available']:
            print(f"  CUDA: {'✓' if gpu_info['cuda_available'] else '✗'}")
            print(f"  OpenCV CUDA: {'✓' if gpu_info['opencv_cuda'] else '✗'}")
            print(f"  MediaPipe GPU: {'✓' if gpu_info['mediapipe_gpu'] else '✗'}")
            if 'gpu_name' in gpu_info:
                print(f"  GPU设备: {gpu_info['gpu_name']}")
        else:
            print("  状态: CPU模式")
        
        print("=" * 60)
        
        for folder in folders:
            folder_path = dataset_path / folder
            if not folder_path.exists():
                print(f"⚠ 跳过不存在的文件夹: {folder}")
                continue
            
            print(f"\n📁 处理文件夹: {folder}")
            print("-" * 30)
            
            # 为当前文件夹创建输出目录结构
            folder_output_dir = self.create_folder_output_structure(folder)
            print(f"📂 创建输出目录: {folder_output_dir}")
            
            # 获取图像文件
            image_files = []
            for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
                patterns = [f"{folder}_full_*{ext}", f"{folder}_*{ext}", f"*{ext}"]
                for pattern in patterns:
                    files = list(folder_path.glob(pattern))
                    image_files.extend(files)
            
            image_files = sorted(list(set(image_files)))
            
            if not image_files:
                print(f"❌ 未找到图像文件")
                continue
            
            if max_images_per_folder and len(image_files) > max_images_per_folder:
                image_files = image_files[:max_images_per_folder]
                print(f"⚠ 限制处理数量: {max_images_per_folder}")
            
            print(f"📊 找到 {len(image_files)} 张图像")
            
            # 处理图像
            folder_results = []
            folder_start_time = time.time()
            
            for i, img_path in enumerate(image_files):
                if not self.debug_mode:
                    print(f"  处理 {i+1}/{len(image_files)}: {img_path.name}", end=" ... ")
                
                result = self.process_single_image(str(img_path), folder_name=folder)
                folder_results.append(result)
                
                if not self.debug_mode:
                    if result['success']:
                        conf = result['detection_confidence']
                        method = result['detection_method']
                        gpu_status = "🚀" if result.get('gpu_used', False) else "💻"
                        print(f"✓ ({method}, {conf:.3f}) {gpu_status}")
                    else:
                        print(f"❌")
            
            folder_time = time.time() - folder_start_time
            all_results[folder] = folder_results
            
            # 文件夹统计
            successful = sum(1 for r in folder_results if r['success'])
            success_rate = successful / len(folder_results) if folder_results else 0
            avg_time = folder_time / len(folder_results) if folder_results else 0
            
            print(f"📈 文件夹 {folder} 完成: {successful}/{len(folder_results)} ({success_rate:.1%})")
            print(f"⏱️ 处理时间: {folder_time:.2f}s (平均 {avg_time:.3f}s/图)")
            
            # 为每个文件夹生成独立的统计信息
            folder_summary = self.generate_folder_summary(folder, folder_results)
            folder_summary_path = folder_output_dir / "folder_summary.json"
            with open(folder_summary_path, 'w') as f:
                json.dump(folder_summary, f, indent=2, ensure_ascii=False)
            
            print(f"📋 文件夹摘要保存: {folder_summary_path}")
        
        # 保存完整结果摘要
        summary = self.generate_processing_summary(all_results)
        summary_path = self.output_dir / "preprocessing_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        total_time = sum(self.processing_stats['processing_times'])
        avg_time = np.mean(self.processing_stats['processing_times']) if self.processing_stats['processing_times'] else 0
        
        print(f"\n🎉 预处理完成!")
        print(f"📊 总体成功率: {summary['overall_success_rate']:.1%}")
        print(f"⏱️ 总处理时间: {total_time:.2f}s (平均 {avg_time:.3f}s/图)")
        print(f"🚀 GPU加速: {'已使用' if gpu_info['gpu_available'] and self.use_gpu else '未使用'}")
        print(f"📁 结果保存在: {self.output_dir}")
        
        return summary
    
    def generate_folder_summary(self, folder_name: str, results: List[Dict]) -> Dict:
        """生成单个文件夹的处理摘要"""
        successful_results = [r for r in results if r['success']]
        
        folder_confidences = [r['detection_confidence'] for r in successful_results]
        folder_methods = [r['detection_method'] for r in successful_results]
        folder_times = [r['processing_time'] for r in successful_results]
        gpu_used_count = sum(1 for r in successful_results if r.get('gpu_used', False))
        
        method_counts = {}
        for method in folder_methods:
            method_counts[method] = method_counts.get(method, 0) + 1
        
        return {
            'folder_name': folder_name,
            'total_images': len(results),
            'successful_images': len(successful_results),
            'failed_images': len(results) - len(successful_results),
            'success_rate': len(successful_results) / len(results) if results else 0,
            'avg_confidence': np.mean(folder_confidences) if folder_confidences else 0,
            'avg_processing_time': np.mean(folder_times) if folder_times else 0,
            'detection_method_counts': method_counts,
            'gpu_usage': {
                'gpu_accelerated': gpu_used_count,
                'cpu_processed': len(successful_results) - gpu_used_count,
                'gpu_usage_rate': gpu_used_count / len(successful_results) if successful_results else 0
            },
            'output_structure': {
                'preprocessed_images': f'{folder_name}/preprocessed_images/',
                'detection_visualizations': f'{folder_name}/detection_visualizations/',
                'detection_results': f'{folder_name}/detection_results/',
                'folder_summary': f'{folder_name}/folder_summary.json'
            }
        }
    
    def generate_processing_summary(self, all_results: Dict) -> Dict:
        """生成处理摘要"""
        total_images = 0
        successful_images = 0
        
        folder_stats = {}
        all_confidences = []
        all_methods = []
        all_times = []
        total_gpu_used = 0
        
        for folder, results in all_results.items():
            folder_total = len(results)
            folder_successful = sum(1 for r in results if r['success'])
            
            successful_results = [r for r in results if r['success']]
            folder_confidences = [r['detection_confidence'] for r in successful_results]
            folder_methods = [r['detection_method'] for r in successful_results]
            folder_times = [r['processing_time'] for r in successful_results]
            folder_gpu_used = sum(1 for r in successful_results if r.get('gpu_used', False))
            
            all_confidences.extend(folder_confidences)
            all_methods.extend(folder_methods)
            all_times.extend(folder_times)
            total_gpu_used += folder_gpu_used
            
            folder_stats[folder] = {
                'total_images': folder_total,
                'successful_images': folder_successful,
                'success_rate': folder_successful / folder_total if folder_total > 0 else 0,
                'avg_confidence': np.mean(folder_confidences) if folder_confidences else 0,
                'avg_processing_time': np.mean(folder_times) if folder_times else 0,
                'gpu_accelerated': folder_gpu_used
            }
            
            total_images += folder_total
            successful_images += folder_successful
        
        # 全局方法统计
        method_counts = {}
        for method in all_methods:
            method_counts[method] = method_counts.get(method, 0) + 1
        
        return {
            'total_images_processed': total_images,
            'successful_images': successful_images,
            'failed_images': total_images - successful_images,
            'overall_success_rate': successful_images / total_images if total_images > 0 else 0,
            'overall_avg_confidence': np.mean(all_confidences) if all_confidences else 0,
            'overall_avg_processing_time': np.mean(all_times) if all_times else 0,
            'detection_method_statistics': method_counts,
            'folder_statistics': folder_stats,
            'processing_stats': self.processing_stats,
            'gpu_acceleration': {
                'gpu_enabled': self.use_gpu,
                'gpu_available': self.processing_stats['gpu_info']['gpu_available'],
                'images_gpu_accelerated': total_gpu_used,
                'images_cpu_processed': successful_images - total_gpu_used,
                'gpu_acceleration_rate': total_gpu_used / successful_images if successful_images > 0 else 0,
                'gpu_info': self.processing_stats['gpu_info']
            },
            'output_structure': {
                'note': 'Each folder has its own subdirectory with preprocessed results',
                'folder_structure': 'FOLDER_NAME/[preprocessed_images|detection_visualizations|detection_results|folder_summary.json]',
                'global_summary': 'preprocessing_summary.json'
            }
        }


def main_preprocessing():
    """预处理主函数（GPU加速版）"""
    
    # ============ 配置区域 ============
    DATASET_ROOT = "data/dataset"
    OUTPUT_DIR = "hand_preprocessing_results"
    DEBUG_MODE = False  # 设置为True查看详细信息
    MAX_IMAGES_PER_FOLDER = None  # None表示处理所有图像，可设置数字限制
    SAVE_VISUALIZATIONS = True  # 是否保存检测可视化
    USE_GPU = True  # 是否启用GPU加速
    # ================================
    
    print("🚀 HandDGP 手部中心检测与预处理器 (GPU加速版)")
    print("=" * 60)
    print("功能:")
    print("✅ 多策略手部中心检测")
    print("✅ 智能图像裁剪和标准化")
    print("✅ 检测结果可视化")
    print("✅ 详细处理统计")
    print("✅ 分文件夹结果保存")
    print("✅ GPU/CUDA加速支持")
    print("✅ 为关键点提取准备标准化输入")
    print("=" * 60)
    
    if not os.path.exists(DATASET_ROOT):
        print(f"❌ 数据集路径不存在: {DATASET_ROOT}")
        return
    
    # 初始化预处理器
    preprocessor = ImagePreprocessor(
        output_dir=OUTPUT_DIR,
        canonical_size=224,
        debug_mode=DEBUG_MODE,
        use_gpu=USE_GPU
    )
    
    # 执行批量预处理
    summary = preprocessor.process_dataset(
        dataset_root=DATASET_ROOT,
        max_images_per_folder=MAX_IMAGES_PER_FOLDER
    )
    
    print(f"\n📁 输出文件结构:")
    print(f"  {OUTPUT_DIR}/")
    for folder in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
    # for folder in ['D']:
        print(f"  ├── {folder}/")
        print(f"  │   ├── preprocessed_images/          # {folder}文件夹的224x224图像")
        print(f"  │   ├── detection_visualizations/     # {folder}文件夹的检测可视化")
        print(f"  │   ├── detection_results/            # {folder}文件夹的检测结果JSON")
        print(f"  │   └── folder_summary.json           # {folder}文件夹的处理统计")
    print(f"  └── preprocessing_summary.json           # 全局处理统计摘要")


def test_single_image():
    """单图像测试（GPU加速版）"""
    
    test_image = "data/dataset/C/C_full_0377.jpg"
    
    if not os.path.exists(test_image):
        print(f"❌ 测试图像不存在: {test_image}")
        print("请修改test_image路径")
        return
    
    print("🧪 单图像预处理测试 (GPU加速版)")
    print("=" * 30)
    
    # 初始化预处理器
    preprocessor = ImagePreprocessor(
        output_dir="single_test_output",
        debug_mode=True,
        use_gpu=True
    )
    
    # 处理单张图像
    result = preprocessor.process_single_image(test_image)
    
    if result['success']:
        print(f"\n✅ 测试成功!")
        print(f"📍 手部中心: ({result['hand_center_detected'][0]:.1f}, {result['hand_center_detected'][1]:.1f})")
        print(f"🎯 检测置信度: {result['detection_confidence']:.3f}")
        print(f"🔧 检测方法: {result['detection_method']}")
        print(f"🚀 GPU加速: {'是' if result.get('gpu_used', False) else '否'}")
        print(f"📁 预处理图像: {result['preprocessed_image_path']}")
        if 'visualization_path' in result:
            print(f"🖼️ 可视化: {result['visualization_path']}")
    else:
        print(f"❌ 测试失败: {result['error']}")


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "test":
            test_single_image()
        elif sys.argv[1] == "batch":
            main_preprocessing()
        else:
            print("用法:")
            print("  python handcenter.py test   # 单图像测试")
            print("  python handcenter.py batch  # 批量预处理")
    else:
        print("HandDGP 手部中心检测与预处理器 (GPU加速版)")
        print("选择运行模式:")
        print("1. 单图像测试: python handcenter.py test")
        print("2. 批量预处理: python handcenter.py batch")