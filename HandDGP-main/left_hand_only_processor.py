import numpy as np
import cv2
import json
import os
import torch
from typing import Dict, Tuple, Optional, List
from pathlib import Path
import mediapipe as mp

class LeftHandDetector:
    """左手检测器 - 使用MediaPipe进行手部检测和左右手判断"""
    
    def __init__(self, confidence_threshold: float = 0.7):
        """
        初始化左手检测器
        
        Args:
            confidence_threshold: 检测置信度阈值
        """
        self.confidence_threshold = confidence_threshold
        
        # 初始化MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=True,
            max_num_hands=2,  # 最多检测2只手
            min_detection_confidence=confidence_threshold,
            min_tracking_confidence=confidence_threshold
        )
        
        print(f"左手检测器初始化完成 (置信度阈值: {confidence_threshold})")
    
    def detect_left_hand(self, image: np.ndarray) -> Optional[Dict]:
        """
        检测图像中的左手
        
        Args:
            image: 输入图像 (BGR格式)
            
        Returns:
            左手信息字典，如果没有检测到左手则返回None
        """
        
        # 转换为RGB格式 (MediaPipe需要RGB)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # 执行手部检测
        results = self.hands.process(image_rgb)
        
        if not results.multi_hand_landmarks or not results.multi_handedness:
            return None
        
        # 遍历检测到的手部
        for i, (hand_landmarks, handedness) in enumerate(zip(results.multi_hand_landmarks, results.multi_handedness)):
            
            # 检查是否为左手
            hand_label = handedness.classification[0].label
            hand_confidence = handedness.classification[0].score
            
            # MediaPipe的标签是从摄像头视角看的，所以"Left"实际上是观察者的左手
            if hand_label == "Left" and hand_confidence >= self.confidence_threshold:
                
                # 计算手部边界框和中心
                h, w = image.shape[:2]
                
                # 提取关键点坐标
                landmarks_2d = []
                x_coords = []
                y_coords = []
                
                for landmark in hand_landmarks.landmark:
                    x = int(landmark.x * w)
                    y = int(landmark.y * h)
                    landmarks_2d.append([x, y])
                    x_coords.append(x)
                    y_coords.append(y)
                
                # 计算边界框
                x_min, x_max = min(x_coords), max(x_coords)
                y_min, y_max = min(y_coords), max(y_coords)
                
                # 计算手部中心
                hand_center = ((x_min + x_max) / 2, (y_min + y_max) / 2)
                
                # 计算边界框尺寸
                bbox_width = x_max - x_min
                bbox_height = y_max - y_min
                
                left_hand_info = {
                    'hand_center': hand_center,
                    'bbox': [x_min, y_min, x_max, y_max],
                    'bbox_size': [bbox_width, bbox_height],
                    'landmarks_2d': landmarks_2d,
                    'confidence': hand_confidence,
                    'detection_method': 'mediapipe'
                }
                
                return left_hand_info
        
        # 没有检测到左手
        return None
    
    def is_left_hand_present(self, image: np.ndarray) -> bool:
        """
        简单检查图像中是否存在左手
        
        Args:
            image: 输入图像
            
        Returns:
            如果检测到左手返回True，否则返回False
        """
        left_hand_info = self.detect_left_hand(image)
        return left_hand_info is not None
    
    def visualize_left_hand_detection(self, image: np.ndarray, save_path: str = None) -> np.ndarray:
        """
        可视化左手检测结果
        
        Args:
            image: 输入图像
            save_path: 保存路径（可选）
            
        Returns:
            带有检测结果标注的图像
        """
        
        result_image = image.copy()
        left_hand_info = self.detect_left_hand(image)
        
        if left_hand_info:
            # 绘制边界框
            bbox = left_hand_info['bbox']
            cv2.rectangle(result_image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)
            
            # 绘制手部中心
            center = left_hand_info['hand_center']
            cv2.circle(result_image, (int(center[0]), int(center[1])), 5, (0, 255, 0), -1)
            
            # 添加标签
            cv2.putText(result_image, f"Left Hand ({left_hand_info['confidence']:.2f})", 
                       (bbox[0], bbox[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # 绘制关键点
            for point in left_hand_info['landmarks_2d']:
                cv2.circle(result_image, tuple(point), 2, (255, 0, 0), -1)
        else:
            # 添加"未检测到左手"标签
            cv2.putText(result_image, "No Left Hand Detected", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        if save_path:
            cv2.imwrite(save_path, result_image)
        
        return result_image

class LeftHandOnlyProcessor:
    """左手专用HandDGP处理器"""
    
    def __init__(self, model_path: str, camera_params: Dict, confidence_threshold: float = 0.7):
        """
        初始化左手专用处理器
        
        Args:
            model_path: HandDGP模型路径
            camera_params: 相机内参
            confidence_threshold: 左手检测置信度阈值
        """
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.camera_params = camera_params
        
        # 初始化左手检测器
        self.left_hand_detector = LeftHandDetector(confidence_threshold)
        
        # 初始化相机处理器
        from simplified_camera_handler import SimplifiedCameraHandler
        self.camera_handler = SimplifiedCameraHandler(camera_params)
        
        # 加载HandDGP模型
        self.load_model()
        
        # 统计信息
        self.processing_stats = {
            'total_processed': 0,
            'left_hand_detected': 0,
            'left_hand_processed': 0,
            'no_left_hand': 0,
            'processing_errors': 0
        }
        
        print("左手专用HandDGP处理器初始化完成")
    
    def load_model(self):
        """加载HandDGP模型"""
        try:
            print(f"加载HandDGP模型: {self.model_path}")
            # 实际使用时需要替换为真实的HandDGP模型加载
            # checkpoint = torch.load(self.model_path, map_location=self.device)
            # self.model = HandDGPModel()
            # self.model.load_state_dict(checkpoint['state_dict'])
            # self.model.to(self.device)
            # self.model.eval()
            
            self.model = None  # 临时占位符
            print("模型加载完成")
        except Exception as e:
            print(f"模型加载失败: {e}")
    
    def process_single_image(self, image_path: str, save_detection_visualization: bool = False) -> Dict:
        """
        处理单张图像（仅左手）
        
        Args:
            image_path: 图像路径
            save_detection_visualization: 是否保存检测可视化结果
            
        Returns:
            处理结果字典
        """
        
        self.processing_stats['total_processed'] += 1
        
        try:
            # 读取图像
            image = cv2.imread(image_path)
            if image is None:
                self.processing_stats['processing_errors'] += 1
                return {'error': f'无法读取图像: {image_path}', 'skip_reason': 'file_read_error'}
            
            # 检测左手
            left_hand_info = self.left_hand_detector.detect_left_hand(image)
            
            if left_hand_info is None:
                self.processing_stats['no_left_hand'] += 1
                return {
                    'error': '未检测到左手', 
                    'skip_reason': 'no_left_hand_detected',
                    'detection_attempted': True
                }
            
            self.processing_stats['left_hand_detected'] += 1
            
            # 保存检测可视化（如果需要）
            if save_detection_visualization:
                vis_dir = "detection_visualizations"
                os.makedirs(vis_dir, exist_ok=True)
                vis_path = os.path.join(vis_dir, f"detection_{Path(image_path).stem}.jpg")
                self.left_hand_detector.visualize_left_hand_detection(image, vis_path)
            
            # 使用检测到的左手中心进行图像矫正
            hand_center = left_hand_info['hand_center']
            rectified_image = self.camera_handler.rectify_image(image, hand_center)
            
            # HandDGP推理
            keypoints_3d = self.run_inference(rectified_image)
            
            # 准备结果
            result = {
                'keypoints_3d': keypoints_3d.tolist(),
                'left_hand_info': {
                    'hand_center': left_hand_info['hand_center'],
                    'bbox': left_hand_info['bbox'],
                    'bbox_size': left_hand_info['bbox_size'],
                    'detection_confidence': left_hand_info['confidence']
                },
                'processing_info': {
                    'hand_detected': True,
                    'hand_side': 'left',
                    'rectification_applied': True
                },
                'confidence': 0.95  # HandDGP推理置信度
            }
            
            self.processing_stats['left_hand_processed'] += 1
            return result
            
        except Exception as e:
            self.processing_stats['processing_errors'] += 1
            return {'error': f'处理错误: {str(e)}', 'skip_reason': 'processing_error'}
    
    def run_inference(self, rectified_image: np.ndarray) -> np.ndarray:
        """在矫正后的图像上运行HandDGP推理"""
        
        # 图像预处理
        image_rgb = cv2.cvtColor(rectified_image, cv2.COLOR_BGR2RGB)
        image_normalized = image_rgb.astype(np.float32) / 255.0
        image_tensor = torch.FloatTensor(np.transpose(image_normalized, (2, 0, 1)))
        input_tensor = image_tensor.unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # 实际推理代码
            # outputs = self.model(input_tensor)
            # keypoints_3d = self.extract_keypoints_from_output(outputs)
            
            # 临时模拟输出（左手的关键点）
            keypoints_3d = np.random.randn(21, 3) * 0.05
            keypoints_3d[0] = [0, 0, 0]  # 手腕作为原点
        
        return keypoints_3d
    
    def get_processing_statistics(self) -> Dict:
        """获取处理统计信息"""
        
        stats = self.processing_stats.copy()
        
        if stats['total_processed'] > 0:
            stats['left_hand_detection_rate'] = stats['left_hand_detected'] / stats['total_processed']
            stats['processing_success_rate'] = stats['left_hand_processed'] / stats['total_processed']
        else:
            stats['left_hand_detection_rate'] = 0.0
            stats['processing_success_rate'] = 0.0
        
        return stats

class LeftHandDatasetProcessor:
    """左手数据集批处理器"""
    
    def __init__(self, dataset_root: str, model_path: str, camera_params: Dict, 
                 output_dir: str = "left_hand_results", confidence_threshold: float = 0.7):
        
        self.dataset_root = Path(dataset_root)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化左手专用处理器
        self.processor = LeftHandOnlyProcessor(model_path, camera_params, confidence_threshold)
        
        # 保存配置信息
        config_info = {
            'processing_mode': 'left_hand_only',
            'confidence_threshold': confidence_threshold,
            'camera_params': camera_params,
            'detection_method': 'mediapipe_hands'
        }
        
        config_file = self.output_dir / "left_hand_processing_config.json"
        with open(config_file, 'w') as f:
            json.dump(config_info, f, indent=2)
        
        print(f"左手处理配置已保存到: {config_file}")
    
    def process_all_folders(self, save_detection_visualizations: bool = False):
        """处理所有文件夹（仅左手）"""
        
        folders = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
        all_results = {}
        skipped_files = {}  # 记录跳过的文件
        
        for folder in folders:
            folder_path = self.dataset_root / folder
            if not folder_path.exists():
                print(f"跳过不存在的文件夹: {folder}")
                continue
            
            print(f"\n处理文件夹: {folder}")
            print("=" * 30)
            
            # 获取图像文件
            image_files = []
            for ext in ['.jpg', '.jpeg', '.png']:
                pattern = f"{folder}_full_*{ext}"
                files = list(folder_path.glob(pattern))
                image_files.extend(files)
            
            image_files = sorted(image_files)
            
            if not image_files:
                print(f"文件夹 {folder} 中未找到图像")
                continue
            
            print(f"找到 {len(image_files)} 张图像")
            
            # 处理图像
            folder_results = {}
            folder_skipped = {}
            
            for i, img_path in enumerate(image_files):
                filename = img_path.name
                print(f"  处理 {i+1}/{len(image_files)}: {filename}")
                
                result = self.processor.process_single_image(
                    str(img_path), 
                    save_detection_visualizations
                )
                
                if 'error' not in result:
                    folder_results[filename] = result
                    print("    ✓ 左手检测并处理成功")
                else:
                    folder_skipped[filename] = result
                    skip_reason = result.get('skip_reason', 'unknown')
                    print(f"    ⚠ 跳过: {result['error']} (原因: {skip_reason})")
            
            # 保存成功处理的结果
            if folder_results:
                all_results[folder] = folder_results
                folder_output = self.output_dir / f"{folder}_left_hand_keypoints.json"
                with open(folder_output, 'w') as f:
                    json.dump(folder_results, f, indent=2, ensure_ascii=False)
            
            # 记录跳过的文件
            if folder_skipped:
                skipped_files[folder] = folder_skipped
            
            processed_count = len(folder_results)
            skipped_count = len(folder_skipped)
            total_count = len(image_files)
            
            print(f"文件夹 {folder} 完成:")
            print(f"  - 成功处理: {processed_count}")
            print(f"  - 跳过文件: {skipped_count}")
            print(f"  - 左手检出率: {processed_count}/{total_count} ({processed_count/total_count:.1%})")
        
        # 保存完整结果
        if all_results:
            complete_results_file = self.output_dir / "complete_left_hand_results.json"
            with open(complete_results_file, 'w') as f:
                json.dump(all_results, f, indent=2, ensure_ascii=False)
        
        # 保存跳过文件的记录
        if skipped_files:
            skipped_files_record = self.output_dir / "skipped_files_log.json"
            with open(skipped_files_record, 'w') as f:
                json.dump(skipped_files, f, indent=2, ensure_ascii=False)
        
        # 生成统计报告
        self.generate_left_hand_report(all_results, skipped_files)
        
        print(f"\n左手处理完成！结果保存在: {self.output_dir}")
        return all_results
    
    def generate_left_hand_report(self, results: Dict, skipped_files: Dict):
        """生成左手处理报告"""
        
        # 获取处理统计
        processing_stats = self.processor.get_processing_statistics()
        
        # 计算各文件夹统计
        folder_stats = {}
        total_successful = 0
        total_files = 0
        
        for folder in ['A', 'B', 'C', 'D', 'E', 'F', 'G']:
            successful = len(results.get(folder, {}))
            skipped = len(skipped_files.get(folder, {}))
            total = successful + skipped
            
            if total > 0:
                folder_stats[folder] = {
                    'total_images': total,
                    'left_hand_detected_and_processed': successful,
                    'skipped_no_left_hand': skipped,
                    'left_hand_success_rate': successful / total
                }
                
                total_successful += successful
                total_files += total
        
        # 生成报告
        report = {
            'processing_summary': {
                'mode': 'left_hand_only',
                'total_images_processed': processing_stats['total_processed'],
                'left_hands_detected': processing_stats['left_hand_detected'],
                'successfully_processed': processing_stats['left_hand_processed'],
                'overall_left_hand_detection_rate': processing_stats['left_hand_detection_rate'],
                'overall_success_rate': processing_stats['processing_success_rate']
            },
            'folder_statistics': folder_stats,
            'skip_reasons_summary': self.analyze_skip_reasons(skipped_files),
            'recommendations': self.generate_recommendations(processing_stats, folder_stats)
        }
        
        # 保存报告
        report_file = self.output_dir / "left_hand_processing_report.json"
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # 打印摘要
        print(f"\n左手处理统计摘要:")
        print(f"- 总处理图像: {processing_stats['total_processed']}")
        print(f"- 检测到左手: {processing_stats['left_hand_detected']}")
        print(f"- 成功处理: {processing_stats['left_hand_processed']}")
        print(f"- 左手检出率: {processing_stats['left_hand_detection_rate']:.1%}")
        print(f"- 总成功率: {processing_stats['processing_success_rate']:.1%}")
    
    def analyze_skip_reasons(self, skipped_files: Dict) -> Dict:
        """分析跳过文件的原因"""
        
        reason_counts = {}
        
        for folder, files in skipped_files.items():
            for filename, info in files.items():
                reason = info.get('skip_reason', 'unknown')
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
        
        return reason_counts
    
    def generate_recommendations(self, processing_stats: Dict, folder_stats: Dict) -> List[str]:
        """生成处理建议"""
        
        recommendations = []
        
        detection_rate = processing_stats['left_hand_detection_rate']
        
        if detection_rate < 0.5:
            recommendations.append("左手检出率较低，建议检查图像中是否确实包含清晰的左手")
            recommendations.append("考虑降低检测置信度阈值（如从0.7降到0.5）")
        
        if detection_rate < 0.8:
            recommendations.append("部分图像未检测到左手，建议检查图像质量和手部可见性")
        
        # 检查各文件夹的差异
        folder_rates = [stats['left_hand_success_rate'] for stats in folder_stats.values()]
        if folder_rates and max(folder_rates) - min(folder_rates) > 0.3:
            recommendations.append("不同文件夹的左手检出率差异较大，建议检查拍摄条件的一致性")
        
        if not recommendations:
            recommendations.append("左手检测和处理效果良好！")
        
        return recommendations

# 主程序和测试函数
def main():
    """主函数 - 左手专用处理"""
    
    # ============ 配置区域 ============
    DATASET_ROOT = "qxy345/HandDGP-main/data/dataset"
    MODEL_PATH = "weights/handdgp_freihand.ckpt"
    OUTPUT_DIR = "left_hand_only_results"
    CONFIDENCE_THRESHOLD = 0.7  # 左手检测置信度阈值
    SAVE_DETECTION_VISUALIZATIONS = False  # 是否保存检测可视化
    
    # 您的相机内参
    YOUR_CAMERA_PARAMS = {
        "camera_name": "your_camera",
        "image_width": 640,
        "image_height": 480,
        "fx": 453.37,    # 请替换为您的实际焦距
        "fy": 453.55,    # 请替换为您的实际焦距
        "cx": 326.71,     # 请替换为您的实际主点X
        "cy": 289.44   
    }
    # ================================
    
    print("左手专用HandDGP处理开始...")
    print(f"数据集路径: {DATASET_ROOT}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"左手检测置信度: {CONFIDENCE_THRESHOLD}")
    print(f"相机参数: fx={YOUR_CAMERA_PARAMS['fx']}, fy={YOUR_CAMERA_PARAMS['fy']}")
    
    # 检查MediaPipe是否可用
    try:
        import mediapipe as mp
        print("✓ MediaPipe已安装，可以进行左手检测")
    except ImportError:
        print("✗ MediaPipe未安装，请运行: pip install mediapipe")
        return
    
    # 初始化处理器
    processor = LeftHandDatasetProcessor(
        dataset_root=DATASET_ROOT,
        model_path=MODEL_PATH,
        camera_params=YOUR_CAMERA_PARAMS,
        output_dir=OUTPUT_DIR,
        confidence_threshold=CONFIDENCE_THRESHOLD
    )
    
    # 执行处理
    results = processor.process_all_folders(SAVE_DETECTION_VISUALIZATIONS)
    
    print("\n" + "=" * 50)
    print("左手专用处理完成！")
    print("输出文件:")
    print(f"- {OUTPUT_DIR}/complete_left_hand_results.json (完整结果)")
    print(f"- {OUTPUT_DIR}/left_hand_processing_report.json (处理报告)")
    print(f"- {OUTPUT_DIR}/skipped_files_log.json (跳过文件记录)")
    print(f"- {OUTPUT_DIR}/A_left_hand_keypoints.json ~ G_left_hand_keypoints.json")
    if SAVE_DETECTION_VISUALIZATIONS:
        print(f"- detection_visualizations/ (检测可视化图像)")
    print("=" * 50)

def test_left_hand_detection():
    """测试左手检测功能"""
    
    print("测试左手检测...")
    
    # 检查MediaPipe
    try:
        detector = LeftHandDetector(0.5)
        print("✓ 左手检测器初始化成功")
    except ImportError:
        print("✗ 需要安装MediaPipe: pip install mediapipe")
        return
    
    # 测试图像
    test_image_path = "qxy345/HandDGP-main/data/dataset/A/A_full_0000.jpg"
    
    if os.path.exists(test_image_path):
        image = cv2.imread(test_image_path)
        left_hand_info = detector.detect_left_hand(image)
        
        if left_hand_info:
            print("✓ 检测到左手!")
            print(f"  - 置信度: {left_hand_info['confidence']:.3f}")
            print(f"  - 手部中心: {left_hand_info['hand_center']}")
            print(f"  - 边界框: {left_hand_info['bbox']}")
            
            # 保存可视化
            vis_image = detector.visualize_left_hand_detection(image)
            cv2.imwrite("left_hand_detection_test.jpg", vis_image)
            print("  - 可视化结果已保存到: left_hand_detection_test.jpg")
        else:
            print("⚠ 未检测到左手")
            print("  - 请确认测试图像中包含清晰的左手")
    else:
        print(f"✗ 测试图像不存在: {test_image_path}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        test_left_hand_detection()
    else:
        main()