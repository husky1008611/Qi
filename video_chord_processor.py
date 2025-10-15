# video_chord_processor.py - 集成视频和弦分类处理器 (更新版)
import os
import cv2
import time
import json
import numpy as np
import argparse
from pathlib import Path
from collections import defaultdict, Counter
from typing import List, Dict, Tuple, Optional
import torch
import tempfile
import shutil

# 导入项目组件
from handcenter import ImagePreprocessor
from camera_handler import GPUAcceleratedHandDGPExtractor, HandDataset, custom_collate_fn
from chord_feature_extractor import ChordFeatureExtractor

# 导入改进的和弦分类器 (使用最新版本)
try:
    from improved_chord_classifier import HardRuleEnhancedGuitarChordClassifier as EnhancedPredictor
    print("[INFO] 使用硬规则增强分类器 (improved_chord_classifier(4))")
    USE_ENHANCED_CLASSIFIER = True
except ImportError:
    try:
        # 尝试从新文件导入
        import sys
        sys.path.append('.')
        from improved_chord_classifier import HardRuleEnhancedGuitarChordClassifier as EnhancedPredictor
        print("[INFO] 使用硬规则增强分类器")
        USE_ENHANCED_CLASSIFIER = True
    except ImportError:
        print("[WARN] 未找到硬规则增强分类器，请检查文件路径")
        sys.exit(1)


class VideoChordProcessor:
    """
    视频和弦分类处理器 (更新版)
    集成手部检测、关键点提取、特征提取和和弦分类
    支持新的69个手指对距离特征和硬规则增强分类器
    """
    
    def __init__(self, 
                 handdgp_model_path: str,
                 chord_model_path: str,
                 output_dir: str = "./video_chord_results",
                 temp_dir: str = "./temp_frames",
                 confidence_threshold: float = 0.5,
                 batch_size: int = 4,
                 device: str = None,
                 draw_skeleton: bool = True):
        """
        初始化视频和弦处理器
        
        Args:
            handdgp_model_path: HandDGP模型权重路径
            chord_model_path: 和弦分类模型路径
            output_dir: 输出目录
            temp_dir: 临时帧存储目录
            confidence_threshold: 置信度阈值
            batch_size: 批处理大小
            device: 计算设备 ('cuda' 或 'cpu')
        """
        self.handdgp_model_path = handdgp_model_path
        self.chord_model_path = chord_model_path
        self.output_dir = Path(output_dir)
        self.temp_dir = Path(temp_dir)
        self.confidence_threshold = confidence_threshold
        self.batch_size = batch_size
        self.draw_skeleton = draw_skeleton

        # 创建必要目录
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置设备
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"[INFO] 使用设备: {self.device}")
        
        # 初始化组件
        self._initialize_components()
        
        # 统计信息
        self.stats = {
            'total_frames': 0,
            'processed_frames': 0,
            'successful_detections': 0,
            'chord_predictions': defaultdict(int),
            'hard_rule_used': 0,
            'ml_fallback_used': 0,
            'processing_times': []
        }

        HAND_SKELETON_EDGES = [
        (0,1),(1,2),(2,3),(3,4),           # Thumb
        (0,5),(5,6),(6,7),(7,8),           # Index
        (0,9),(9,10),(10,11),(11,12),      # Middle
        (0,13),(13,14),(14,15),(15,16),    # Ring
        (0,17),(17,18),(18,19),(19,20)     # Pinky
    ]

    def _parse_timestamp_from_name(self, base_name: str) -> float:
        # 形如: frame_000123_1.234s -> 1.234
        try:
            ts_token = base_name.split("_")[-1]
            if ts_token.endswith("s"):
                ts_token = ts_token[:-1]
            return float(ts_token)
        except Exception:
            return 0.0

    def _invert_transform_and_map(self, pts_2d: np.ndarray, M) -> Optional[np.ndarray]:
        """
        将规范空间(预处理后的) 2D 点映射回原始帧坐标系.
        支持 2x3 仿射矩阵或 3x3 透视矩阵; M 可为 list/np.ndarray.
        """
        if pts_2d is None or M is None:
            return None

        pts = pts_2d.astype(np.float32).reshape(-1, 1, 2)
        M = np.array(M, dtype=np.float64)

        try:
            if M.shape == (2, 3):  # 仿射
                invM = cv2.invertAffineTransform(M)
                mapped = cv2.transform(pts, invM)  # Nx1x2
                return mapped.reshape(-1, 2)
            elif M.shape == (3, 3):  # 透视
                invH = np.linalg.inv(M)
                mapped = cv2.perspectiveTransform(pts, invH)  # Nx1x2
                return mapped.reshape(-1, 2)
            else:
                return None
        except Exception:
            return None

    def _draw_hand_skeleton(self, frame: np.ndarray, kp2d_xy: np.ndarray):
        """
        在 frame 上绘制一个或多个手（每 21 点为一只手）的骨架与关键点。
        """
        if kp2d_xy is None:
            return

        num_pts = kp2d_xy.shape[0]
        if num_pts < 21:
            return

        hands = num_pts // 21
        thickness = 2
        radius = 3

        for h in range(hands):
            offset = 21 * h

            # 画连线
            for (i, j) in self.HAND_SKELETON_EDGES:
                a = kp2d_xy[offset + i]
                b = kp2d_xy[offset + j]
                ax, ay = int(round(a[0])), int(round(a[1]))
                bx, by = int(round(b[0])), int(round(b[1]))
                cv2.line(frame, (ax, ay), (bx, by), (0, 255, 255), thickness, cv2.LINE_AA)

            # 画关键点
            for k in range(21):
                x, y = kp2d_xy[offset + k]
                cv2.circle(frame, (int(round(x)), int(round(y))), radius, (255, 0, 255), -1, cv2.LINE_AA)
    
    def _initialize_components(self):
        """初始化所有处理组件"""
        print("[INFO] 初始化处理组件...")
        
        # 1. 图像预处理器
        prep_output_dir = self.temp_dir / "preprocessing"
        prep_output_dir.mkdir(exist_ok=True)
        
        self.preprocessor = ImagePreprocessor(
            output_dir=str(prep_output_dir),
            canonical_size=224,
            debug_mode=False,
            use_gpu=(self.device == "cuda")
        )
        
        # 2. HandDGP关键点提取器
        try:
            self.hand_extractor = GPUAcceleratedHandDGPExtractor(
                model_path=self.handdgp_model_path,
                camera_params={},
                device=self.device,
                use_mixed_precision=False,
                batch_size=self.batch_size,
                num_workers=0
            )
            print(f"[INFO] HandDGP提取器初始化成功 (batch_size={self.batch_size})")
        except Exception as e:
            print(f"[WARN] GPU初始化失败，退回CPU模式: {e}")
            self.device = "cpu"
            self.hand_extractor = GPUAcceleratedHandDGPExtractor(
                model_path=self.handdgp_model_path,
                camera_params={},
                device="cpu",
                use_mixed_precision=False,
                batch_size=1,
                num_workers=0
            )
        
        # 3. 和弦特征提取器 (使用最新版本)
        self.feature_extractor = ChordFeatureExtractor()
        print("[INFO] 使用增强版特征提取器 (支持69个手指对距离特征)")
        
        # 4. 和弦分类器
        print(f"[INFO] 加载和弦分类模型: {self.chord_model_path}")
        self.chord_predictor = self._load_chord_model()
        
        print("[INFO] 所有组件初始化完成")
    
    def _load_chord_model(self):
        """加载和弦分类模型 (更新版)"""
        try:
            if USE_ENHANCED_CLASSIFIER:
                # 硬规则增强分类器
                print("[INFO] 加载硬规则增强分层分类器...")
                
                # 创建分类器实例
                predictor = EnhancedPredictor()
                
                # 加载模型检查点
                checkpoint = torch.load(self.chord_model_path, map_location='cpu')
                
                # 恢复模型配置
                predictor.scaler = checkpoint.get('scaler', predictor.scaler)
                predictor.label_encoder = checkpoint.get('label_encoder', predictor.label_encoder)
                predictor.feature_names = checkpoint.get('feature_names', predictor.feature_names)
                predictor.hard_rule_config = checkpoint.get('hard_rule_config', predictor.hard_rule_config)
                predictor.hierarchical_feature_types = checkpoint.get('hierarchical_feature_types', predictor.hierarchical_feature_types)
                predictor.hierarchical_config = checkpoint.get('hierarchical_config', predictor.hierarchical_config)
                
                # 设置设备
                predictor.device = torch.device(self.device)
                
                # 构建模型架构
                if hasattr(predictor, 'build_hierarchical_models'):
                    predictor.build_hierarchical_models()
                
                # 加载权重
                if 'models' in checkpoint:
                    for key in predictor.models:
                        state_dict = checkpoint['models'].get(key)
                        if state_dict is not None and predictor.models[key] is not None:
                            predictor.models[key].load_state_dict(state_dict)
                            predictor.models[key].to(predictor.device)
                            predictor.models[key].eval()
                
                print(f"[INFO] 硬规则增强分类器加载完成")
                print(f"[INFO] 特征维度: {len(predictor.feature_names) if predictor.feature_names else 'Unknown'}")
                print(f"[INFO] 支持和弦: {list(predictor.label_encoder.classes_) if predictor.label_encoder else 'Unknown'}")
                
                return predictor
            else:
                # 原版分层分类器 (备用)
                print("[INFO] 加载原版分层分类器...")
                predictor = EnhancedPredictor(self.chord_model_path)
                print("[INFO] 原版分层分类器加载完成")
                return predictor
            
        except Exception as e:
            print(f"[ERROR] 模型加载失败: {e}")
            import traceback
            traceback.print_exc()
            raise
    
    def extract_video_frames(self, video_path: str, fps_target: float = 2.0) -> List[Tuple[float, str]]:
        """
        从视频中提取帧
        
        Args:
            video_path: 视频文件路径
            fps_target: 目标提取帧率 (每秒帧数)
        
        Returns:
            List of (timestamp, frame_path) tuples
        """
        print(f"[INFO] 从视频提取帧: {video_path}")
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        # 获取视频信息
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / original_fps if original_fps > 0 else 0
        
        print(f"[INFO] 视频信息: FPS={original_fps:.2f}, 总帧数={total_frames}, 时长={duration:.2f}s")
        
        # 计算提取间隔
        frame_interval = max(1, int(original_fps / fps_target)) if original_fps > 0 else 1
        
        frame_data = []
        frame_count = 0
        extracted_count = 0
        
        # 清理临时帧目录
        frames_dir = self.temp_dir / "frames"
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 按间隔提取帧
            if frame_count % frame_interval == 0:
                timestamp = frame_count / original_fps if original_fps > 0 else extracted_count * 0.5
                frame_filename = f"frame_{extracted_count:06d}_{timestamp:.3f}s.jpg"
                frame_path = frames_dir / frame_filename
                
                # 保存帧
                cv2.imwrite(str(frame_path), frame)
                frame_data.append((timestamp, str(frame_path)))
                extracted_count += 1
            
            frame_count += 1
        
        cap.release()
        
        print(f"[INFO] 提取完成: {extracted_count} 帧, 间隔={1/fps_target:.1f}s")
        self.stats['total_frames'] = extracted_count
        
        return frame_data
    
    def process_frame_batch(self, frame_paths: List[str]) -> List[Dict]:
        """
        批量处理帧
        
        Args:
            frame_paths: 帧文件路径列表
        
        Returns:
            处理结果列表
        """
        results = []
        
        # 1. 批量预处理
        detection_results = []
        for frame_path in frame_paths:
            base_name = Path(frame_path).stem
            prep_result = self.preprocessor.process_single_image(
                str(frame_path), 
                folder_name="video_frame",
                save_visualization=False
            )
            
            if prep_result.get('success', False):
                detection_result = {
                    'success': True,
                    'original_image_path': prep_result.get('original_image_path'),
                    'preprocessed_image_path': prep_result.get('preprocessed_image_path'),
                    'detection_confidence': float(prep_result.get('detection_confidence', 0.0)),
                    'detection_method': prep_result.get('detection_method', 'unknown'),
                    'base_name': base_name,
                    'folder_name': "video_frame",
                    'transform_matrix': prep_result.get('transform_matrix'),
                    'preprocessed_image_size': prep_result.get('preprocessed_image_size', [224, 224]),
                }
                detection_results.append(detection_result)
            else:
                # 失败的帧添加空结果
                results.append({
                    'frame_path': frame_path,
                    'success': False,
                    'error': prep_result.get('error', 'preprocessing_failed')
                })
        
        if not detection_results:
            print("[WARN] 批次中没有成功预处理的帧")
            return results
        
        # 2. 批量关键点提取
        try:
            from torch.utils.data import DataLoader
            
            dataset = HandDataset(detection_results, confidence_threshold=0.0)
            dataloader = DataLoader(
                dataset, 
                batch_size=self.hand_extractor.batch_size,
                shuffle=False,
                num_workers=0,
                collate_fn=custom_collate_fn
            )
            
            keypoint_results = self.hand_extractor.batch_inference(dataloader)
            
        except Exception as e:
            print(f"[ERROR] 关键点提取失败: {e}")
            # 为所有帧添加失败结果
            for frame_path in frame_paths:
                results.append({
                    'frame_path': frame_path,
                    'success': False,
                    'error': f'keypoint_extraction_failed: {e}'
                })
            return results
        
        # 3. 特征提取和和弦预测
        for i, kp_result in enumerate(keypoint_results):
            frame_path = frame_paths[min(i, len(frame_paths)-1)]
            
            if not kp_result.get('success', False):
                results.append({
                    'frame_path': frame_path,
                    'success': False,
                    'error': 'keypoint_extraction_failed'
                })
                continue
            
            try:
                # 提取特征 (使用最新的特征提取器)
                kp_3d = np.array(kp_result['keypoints_3d'], dtype=np.float64)
                kp_3d_norm = np.array(kp_result['keypoints_3d_normalized'], dtype=np.float64) \
                    if kp_result.get('keypoints_3d_normalized') is not None else None
                
                # 使用增强版特征提取器
                features_dict = self.feature_extractor.extract_all_features(
                    kp_3d, 
                    chord_label=None, 
                    keypoints_3d_normalized=kp_3d_norm
                )
                
                # 验证特征维度
                if not hasattr(self.chord_predictor, 'feature_names') or not self.chord_predictor.feature_names:
                    print("[ERROR] 模型特征名称未初始化")
                    results.append({
                        'frame_path': frame_path,
                        'success': False,
                        'error': 'model_feature_names_not_initialized'
                    })
                    continue
                
                # 按模型要求的特征顺序构建特征向量
                feature_names = self.chord_predictor.feature_names
                feature_vector = np.array([
                    features_dict.get(name, 0.0) for name in feature_names
                ], dtype=np.float64)
                
                # 检查特征维度匹配
                expected_features = len(feature_names)
                actual_features = len(feature_vector)
                if actual_features != expected_features:
                    print(f"[WARN] 特征维度不匹配: 期望{expected_features}, 实际{actual_features}")
                
                # 执行预测 (使用硬规则增强分类器)
                if USE_ENHANCED_CLASSIFIER:
                    # 使用硬规则增强的预测方法
                    pred_chord, confidence, path = self.chord_predictor.predict_with_fallback(feature_vector)
                    
                    # 更新统计信息
                    if '硬规则' in path or 'hard_rule' in path.lower():
                        self.stats['hard_rule_used'] += 1
                    else:
                        self.stats['ml_fallback_used'] += 1
                else:
                    # 使用原版预测方法 (备用)
                    pred_result = self.chord_predictor.predict_chord(feature_vector)
                    pred_chord = pred_result['chord']
                    confidence = pred_result['confidence']
                    path = pred_result.get('path', 'ml_prediction')
                
                # —— 提取用于可视化的 2D 关键点（规范空间/预处理尺寸）与时间戳/变换矩阵
                #     优先使用模型给的 2D；若提供的是 [0,1] 归一化，则乘以预处理尺寸。
                kp2d_canonical = None
                if kp_result.get('keypoints_2d') is not None:
                    kp2d_canonical = np.array(kp_result['keypoints_2d'], dtype=np.float32)
                elif kp_result.get('keypoints_2d_normalized') is not None:
                    size = detection_results[i].get('preprocessed_image_size', [224, 224])
                    size_arr = np.array(size, dtype=np.float32)
                    kp2d_canonical = (np.array(kp_result['keypoints_2d_normalized'], dtype=np.float32) * size_arr[None, :])

                # 时间戳来自帧名
                ts = self._parse_timestamp_from_name(detection_results[i].get('base_name', Path(frame_path).stem))

                # —— 保存结果（新增字段：keypoints_2d_canonical、transform_matrix、preprocessed_image_size、timestamp）
                results.append({
                    'frame_path': frame_path,
                    'success': True,
                    'chord': pred_chord,
                    'confidence': confidence,
                    'prediction_path': path,
                    'keypoints_3d': kp_3d.tolist(),
                    'keypoints_2d_canonical': kp2d_canonical.tolist() if kp2d_canonical is not None else None,
                    'transform_matrix': detection_results[i].get('transform_matrix'),
                    'preprocessed_image_size': detection_results[i].get('preprocessed_image_size', [224, 224]),
                    'timestamp': float(ts),
                    'detection_confidence': kp_result.get('detection_confidence', 0.0),
                    'feature_count': len(feature_vector)
                })
                
                self.stats['successful_detections'] += 1
                self.stats['chord_predictions'][pred_chord] += 1
                
            except Exception as e:
                print(f"[ERROR] 特征提取或预测失败: {e}")
                import traceback
                traceback.print_exc()
                results.append({
                    'frame_path': frame_path,
                    'success': False,
                    'error': f'feature_prediction_failed: {e}'
                })
        
        return results
    
    def vote_for_chord(self, predictions: List[Dict], min_confidence: float = 0.3) -> Tuple[str, float]:
        """
        通过投票确定时间段内的和弦
        
        Args:
            predictions: 预测结果列表
            min_confidence: 最小置信度阈值
        
        Returns:
            (和弦, 平均置信度)
        """
        valid_predictions = [
            p for p in predictions 
            if p.get('success', False) and p.get('confidence', 0) >= min_confidence
        ]
        
        if not valid_predictions:
            return 'Unknown', 0.0
        
        # 投票计数
        chord_votes = Counter()
        chord_confidences = defaultdict(list)
        
        for pred in valid_predictions:
            chord = pred['chord']
            confidence = pred['confidence']
            chord_votes[chord] += 1
            chord_confidences[chord].append(confidence)
        
        # 选择得票最多的和弦
        if len(chord_votes) == 0:
            return 'Unknown', 0.0
        
        winning_chord = chord_votes.most_common(1)[0][0]
        avg_confidence = np.mean(chord_confidences[winning_chord])
        
        return winning_chord, avg_confidence
    
    def process_video(self, 
                     video_path: str, 
                     analysis_fps: float = 2.0,
                     output_video_path: str = None) -> Dict:
        """
        处理视频文件
        
        Args:
            video_path: 输入视频路径
            analysis_fps: 分析帧率 (每秒分析次数)
            output_video_path: 输出视频路径
        
        Returns:
            处理结果字典
        """
        start_time = time.time()
        print(f"[INFO] 开始处理视频: {video_path}")
        print(f"[INFO] 分析帧率: {analysis_fps} FPS")
        print(f"[INFO] 使用硬规则增强分类器: {USE_ENHANCED_CLASSIFIER}")
        
        # 提取帧
        frame_data = self.extract_video_frames(video_path, analysis_fps)
        
        if not frame_data:
            raise ValueError("未能从视频中提取任何帧")
        
        # 按时间段分组处理
        time_segments = []
        segment_duration = 1.0  # 每1秒为一个段
        current_segment = []
        current_time = 0.0
        
        for timestamp, frame_path in frame_data:
            if timestamp >= current_time + segment_duration:
                if current_segment:
                    time_segments.append((current_time, current_segment))
                current_segment = []
                current_time = timestamp
            current_segment.append((timestamp, frame_path))
        
        # 添加最后一个段
        if current_segment:
            time_segments.append((current_time, current_segment))
        
        print(f"[INFO] 分为 {len(time_segments)} 个时间段进行分析")
        
        # 处理每个时间段
        segment_results = []
        
        for segment_idx, (segment_start, segment_frames) in enumerate(time_segments):
            print(f"[INFO] 处理时间段 {segment_idx+1}/{len(time_segments)}: {segment_start:.1f}s")
            
            # 提取帧路径
            frame_paths = [frame_path for _, frame_path in segment_frames]
            
            # 批量处理
            batch_results = self.process_frame_batch(frame_paths)
            
            # 投票决定和弦
            chord, confidence = self.vote_for_chord(batch_results)
            
            segment_result = {
                'segment_index': segment_idx,
                'start_time': segment_start,
                'end_time': segment_start + segment_duration,
                'chord': chord,
                'confidence': confidence,
                'frame_count': len(frame_paths),
                'successful_predictions': sum(1 for r in batch_results if r.get('success', False)),
                'frame_results': batch_results
            }
            
            segment_results.append(segment_result)
            print(f"[INFO] 段结果: {chord} (置信度: {confidence:.3f})")
        
        # 创建带注释的输出视频
        if output_video_path:
            if output_video_path:
                self._create_annotated_video(
                    video_path, segment_results, output_video_path,
                    draw_skeleton=self.draw_skeleton  # ← 用实例属性
                )
        
        # 保存结果
        results_file = self.output_dir / f"chord_analysis_{Path(video_path).stem}.json"
        analysis_results = {
            'input_video': video_path,
            'analysis_fps': analysis_fps,
            'processing_time': time.time() - start_time,
            'total_segments': len(segment_results),
            'use_enhanced_classifier': USE_ENHANCED_CLASSIFIER,
            'feature_extractor_version': 'enhanced_with_finger_pairs',
            'statistics': self.stats,
            'segment_results': segment_results
        }
        
        with open(results_file, 'w', encoding='utf-8') as f:
            json.dump(analysis_results, f, indent=2, ensure_ascii=False)
        
        print(f"[INFO] 分析完成! 结果保存至: {results_file}")
        print(f"[INFO] 总处理时间: {time.time() - start_time:.2f}s")
        
        # 打印硬规则统计
        if USE_ENHANCED_CLASSIFIER:
            hard_rule_rate = self.stats['hard_rule_used'] / max(1, self.stats['successful_detections']) * 100
            ml_fallback_rate = self.stats['ml_fallback_used'] / max(1, self.stats['successful_detections']) * 100
            print(f"[INFO] 硬规则使用率: {hard_rule_rate:.1f}%")
            print(f"[INFO] ML回退率: {ml_fallback_rate:.1f}%")
        
        return analysis_results
    
    def _create_annotated_video(self, 
                               input_video_path: str, 
                               segment_results: List[Dict], 
                               output_video_path: str,
                               draw_skeleton: bool = True):
        """创建带和弦注释的输出视频"""
        print(f"[INFO] 创建带注释的视频: {output_video_path}")
        
        cap = cv2.VideoCapture(input_video_path)
        if not cap.isOpened():
            print(f"[ERROR] 无法打开输入视频: {input_video_path}")
            return
        
        # 获取视频属性
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # 创建输出视频写入器
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
        
        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 计算当前时间
            current_time = frame_count / fps if fps > 0 else 0
            
            # 找到对应的时间段
            current_chord = "Unknown"
            current_confidence = 0.0
            prediction_method = "Unknown"
            
            for segment in segment_results:
                if segment['start_time'] <= current_time < segment['end_time']:
                    current_chord = segment['chord']
                    current_confidence = segment['confidence']
                    # 尝试从frame_results中获取预测方法信息
                    frame_results = segment.get('frame_results', [])
                    if frame_results:
                        for result in frame_results:
                            if result.get('success') and 'prediction_path' in result:
                                if '硬规则' in result['prediction_path'] or 'hard_rule' in result['prediction_path'].lower():
                                    prediction_method = "Hard Rule"
                                else:
                                    prediction_method = "ML"
                                break
                    break
            
            # ——(新增) 叠加手部骨架：选取当前时间段中与 current_time 最接近的一帧分析结果
            if draw_skeleton:
                # 找到当前时间段对象
                chosen_frame_result = None
                min_dt = 1e9

                for segment in segment_results:
                    if segment['start_time'] <= current_time < segment['end_time']:
                        fr_list = segment.get('frame_results', [])
                        # 仅考虑成功且有 2D 关键点与变换矩阵的结果
                        for fr in fr_list:
                            if fr.get('success') and fr.get('keypoints_2d_canonical') is not None and fr.get('transform_matrix') is not None:
                                ts = fr.get('timestamp', segment['start_time'])
                                dt = abs((ts or current_time) - current_time)
                                if dt < min_dt:
                                    min_dt = dt
                                    chosen_frame_result = fr
                        break

                # 将规范空间的关键点映射回原始帧并绘制
                if chosen_frame_result is not None:
                    kp2d_canon = np.array(chosen_frame_result['keypoints_2d_canonical'], dtype=np.float32)
                    M = chosen_frame_result.get('transform_matrix')

                    kp2d_orig = self._invert_transform_and_map(kp2d_canon, M)
                    if kp2d_orig is not None:
                        self._draw_hand_skeleton(frame, kp2d_orig)

            # 在视频右上角添加和弦标注
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.2
            thickness = 2
            
            # 文本内容
            text_lines = [
                f"Chord: {current_chord}",
                f"Conf: {current_confidence:.2f}",
            ]
            
            if USE_ENHANCED_CLASSIFIER and prediction_method != "Unknown":
                text_lines.append(f"Method: {prediction_method}")
            
            # 计算背景大小
            max_width = 0
            total_height = 0
            line_heights = []
            
            for i, text in enumerate(text_lines):
                scale = font_scale if i == 0 else font_scale * 0.8
                thick = thickness if i == 0 else thickness - 1
                (text_w, text_h), _ = cv2.getTextSize(text, font, scale, thick)
                max_width = max(max_width, text_w)
                line_heights.append(text_h)
                total_height += text_h + 10  # 行间距
            
            # 绘制背景矩形
            bg_x = width - max_width - 30
            bg_y = 15
            bg_w = max_width + 20
            bg_h = total_height + 10
            
            cv2.rectangle(frame, (bg_x-5, bg_y), (bg_x + bg_w, bg_y + bg_h), (0, 0, 0), -1)
            cv2.rectangle(frame, (bg_x-5, bg_y), (bg_x + bg_w, bg_y + bg_h), (255, 255, 255), 2)
            
            # 绘制文本
            y_offset = bg_y + line_heights[0] + 10
            for i, text in enumerate(text_lines):
                scale = font_scale if i == 0 else font_scale * 0.8
                thick = thickness if i == 0 else thickness - 1
                color = (0, 255, 0) if i == 0 else (255, 255, 255)  # 第一行绿色，其他白色
                
                cv2.putText(frame, text, (bg_x, y_offset), font, scale, color, thick)
                if i < len(line_heights) - 1:
                    y_offset += line_heights[i+1] + 10
            
            # 写入输出帧
            out.write(frame)
            frame_count += 1
        
        cap.release()
        out.release()
        
        print(f"[INFO] 带注释的视频已保存: {output_video_path}")
    
    def cleanup(self):
        """清理临时文件"""
        if self.temp_dir.exists():
            shutil.rmtree(self.temp_dir)
            print(f"[INFO] 临时文件已清理: {self.temp_dir}")


def main():
    """主程序入口"""
    parser = argparse.ArgumentParser(description="视频和弦分类处理器 (增强版)")
    parser.add_argument("--video", type=str, required=True, help="输入视频文件路径")
    parser.add_argument("--handdgp", type=str, required=True, help="HandDGP模型权重路径")
    parser.add_argument("--chord_model", type=str, required=True, help="和弦分类模型路径")
    parser.add_argument("--output_dir", type=str, default="./video_chord_results", 
                       help="输出目录")
    parser.add_argument("--output_video", type=str, help="输出带注释的视频路径")
    parser.add_argument("--fps", type=float, default=2.0, 
                       help="分析帧率 (每秒分析次数)")
    parser.add_argument("--batch_size", type=int, default=4, help="批处理大小")
    parser.add_argument("--device", type=str, choices=['cuda', 'cpu'], 
                       help="计算设备")
    parser.add_argument("--confidence", type=float, default=0.3, 
                       help="最小置信度阈值")
    parser.add_argument("--no_skeleton", action="store_true", help="不在输出视频上绘制手部骨架")

    args = parser.parse_args()
    
    # 检查输入文件
    if not Path(args.video).exists():
        raise FileNotFoundError(f"视频文件不存在: {args.video}")
    if not Path(args.handdgp).exists():
        raise FileNotFoundError(f"HandDGP模型不存在: {args.handdgp}")
    if not Path(args.chord_model).exists():
        raise FileNotFoundError(f"和弦模型不存在: {args.chord_model}")
    
    print("🎸 视频和弦分类处理器 (增强版)")
    print("=" * 60)
    print(f"📹 输入视频: {args.video}")
    print(f"🤖 HandDGP模型: {args.handdgp}")
    print(f"🎵 和弦模型: {args.chord_model}")
    print(f"⚡ 分析帧率: {args.fps} FPS")
    print(f"📊 批处理大小: {args.batch_size}")
    print(f"🆕 新特性: 支持69个手指对距离特征")
    print(f"🔧 硬规则增强: {'启用' if USE_ENHANCED_CLASSIFIER else '禁用'}")
    print("=" * 60)
    
    try:
        # 创建处理器
        processor = VideoChordProcessor(
            handdgp_model_path=args.handdgp,
            chord_model_path=args.chord_model,
            output_dir=args.output_dir,
            confidence_threshold=args.confidence,
            batch_size=args.batch_size,
            device=args.device,
            draw_skeleton=(not args.no_skeleton) 
        )
        
        # 处理视频
        results = processor.process_video(
            video_path=args.video,
            analysis_fps=args.fps,
            output_video_path=args.output_video
        )
        
        # 打印统计信息
        print("\n📊 处理统计:")
        print(f"   总帧数: {results['statistics']['total_frames']}")
        print(f"   成功检测: {results['statistics']['successful_detections']}")
        success_rate = results['statistics']['successful_detections']/results['statistics']['total_frames']*100 if results['statistics']['total_frames'] > 0 else 0
        print(f"   成功率: {success_rate:.1f}%")
        print(f"   和弦分布: {dict(results['statistics']['chord_predictions'])}")
        
        # 硬规则统计
        if USE_ENHANCED_CLASSIFIER:
            hard_rule_count = results['statistics']['hard_rule_used']
            ml_fallback_count = results['statistics']['ml_fallback_used']
            total_predictions = hard_rule_count + ml_fallback_count
            if total_predictions > 0:
                print(f"   硬规则使用: {hard_rule_count} ({hard_rule_count/total_predictions*100:.1f}%)")
                print(f"   ML回退使用: {ml_fallback_count} ({ml_fallback_count/total_predictions*100:.1f}%)")
        
        # 清理临时文件
        processor.cleanup()
        
        print(f"\n🎉 视频处理完成!")
        print(f"📁 结果文件: {results.get('input_video', args.video).replace('.mp4', '_analysis.json')}")
        if args.output_video:
            print(f"🎬 带注释视频: {args.output_video}")
        
    except Exception as e:
        print(f"❌ 处理失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()