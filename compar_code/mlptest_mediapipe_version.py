#!/usr/bin/env python3
"""
mlptest_mediapipe.py - 使用MediaPipe替换camera_handler的版本
适用于已训练好的模型，只需要替换STAGE 2的关键点提取部分

修改要点：
1. STAGE 2: 用MediaPipe替换HandDGP关键点提取
2. 保持其他阶段不变
3. 确保输出格式与训练时完全一致
"""

import os
import re
import csv
import json
import math
import argparse
import time
import tempfile
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# 本地模块
from handcenter import ImagePreprocessor  # 预处理(自动裁剪/标准化)
from chord_feature_extractor import ChordFeatureExtractor  # 全量特征（分层分类+兼容）

# 【核心修改】导入MediaPipe关键点提取器
from mediapipe_hand_extractor import MediaPipeBatchKeypointExtractor

# 【核心修改】导入硬规则增强分类器
try:
    from improved_chord_classifier import HardRuleEnhancedGuitarChordClassifier as EnhancedPredictor
    print("[INFO] 使用硬规则增强分类器")
    USE_ENHANCED_CLASSIFIER = True
except ImportError:
    print("[WARN] 未找到硬规则增强分类器，回退到原版")
    from improved_chord_classifier import HierarchicalGuitarChordPredictor as EnhancedPredictor
    USE_ENHANCED_CLASSIFIER = False


def infer_label_from_filename(name: str):
    """
    从文件名推断真值和弦（A-G），如 'A_1.jpg' -> 'A'; 'C.jpg' -> 'C'；否则返回 None
    """
    m = re.match(r'([A-Ga-g])', Path(name).stem)
    return m.group(1).upper() if m else None


def build_detection_result_dict(prep_result: dict, base_name: str, folder_name: str):
    """
    把单张图像的预处理结果转成 MediaPipe 需要的字段结构
    """
    return {
        'success': bool(prep_result.get('success', False)),
        'original_image_path': prep_result.get('original_image_path'),
        'preprocessed_image_path': prep_result.get('preprocessed_image_path'),
        'detection_confidence': float(prep_result.get('detection_confidence', 0.0)),
        'detection_method': prep_result.get('detection_method', 'unknown'),
        'base_name': base_name,
        'folder_name': folder_name,
        'transform_matrix': prep_result.get('transform_matrix'),
        'preprocessed_image_size': prep_result.get('preprocessed_image_size', [224, 224]),
    }


def create_temporary_structure(detection_results: list, temp_dir: str):
    """
    创建MediaPipe提取器所需的临时目录结构
    
    Args:
        detection_results: 预处理结果列表
        temp_dir: 临时目录路径
        
    Returns:
        预处理输出目录路径
    """
    temp_path = Path(temp_dir)
    preprocessing_dir = temp_path / "hand_preprocessing_results"
    
    # 按文件夹分组检测结果
    folder_groups = defaultdict(list)
    for result in detection_results:
        folder_name = result.get('folder_name', 'UNKNOWN')
        folder_groups[folder_name].append(result)
    
    # 创建每个文件夹的结构
    for folder_name, folder_results in folder_groups.items():
        folder_path = preprocessing_dir / folder_name
        
        # 创建必需的子目录
        preprocessed_images_dir = folder_path / "preprocessed_images"
        detection_results_dir = folder_path / "detection_results"
        preprocessed_images_dir.mkdir(parents=True, exist_ok=True)
        detection_results_dir.mkdir(parents=True, exist_ok=True)
        
        # 为每个结果创建detection_results中的JSON文件
        for result in folder_results:
            base_name = result['base_name']
            
            # 创建检测结果文件
            result_file = detection_results_dir / f"{base_name}_result.json"
            with open(result_file, 'w') as f:
                json.dump(result, f, indent=2)
        
        # 创建文件夹摘要
        folder_summary = {
            'folder_name': folder_name,
            'total_images': len(folder_results),
            'successful_detections': sum(1 for r in folder_results if r.get('success', False)),
            'timestamp': time.time()
        }
        
        folder_summary_file = folder_path / "folder_summary.json"
        with open(folder_summary_file, 'w') as f:
            json.dump(folder_summary, f, indent=2)
    
    # 创建总预处理摘要
    total_successful = sum(1 for r in detection_results if r.get('success', False))
    preprocessing_summary = {
        'total_images': len(detection_results),
        'successful_detections': total_successful,
        'folders_processed': list(folder_groups.keys()),
        'timestamp': time.time()
    }
    
    summary_file = preprocessing_dir / "preprocessing_summary.json"
    with open(summary_file, 'w') as f:
        json.dump(preprocessing_summary, f, indent=2)
    
    print(f"[INFO] 已创建MediaPipe提取器所需的目录结构: {preprocessing_dir}")
    return str(preprocessing_dir)


def extract_keypoints_with_mediapipe(detection_results: list, handdgp_weights: str = None, batch_size: int = 8):
    """
    【核心替换】使用MediaPipe替换原来的HandDGP关键点提取
    
    Args:
        detection_results: 预处理结果列表
        handdgp_weights: 兼容性参数（保持接口一致，但MediaPipe不需要）
        batch_size: 批处理大小
        
    Returns:
        与camera_handler格式完全兼容的提取结果
    """
    print("[INFO] 使用MediaPipe进行3D关键点提取（替换HandDGP）")
    print(f"[INFO] 输入样本数: {len(detection_results)}")
    
    # 创建临时目录来存放MediaPipe提取器所需的结构
    with tempfile.TemporaryDirectory() as temp_dir:
        # 创建MediaPipe提取器所需的目录结构
        preprocessing_output_dir = create_temporary_structure(detection_results, temp_dir)
        
        # 创建临时输出目录
        keypoint_output_dir = os.path.join(temp_dir, "mediapipe_keypoint_results")
        
        # 初始化MediaPipe批量提取器
        try:
            mediapipe_extractor = MediaPipeBatchKeypointExtractor(
                preprocessing_output_dir=preprocessing_output_dir,
                keypoint_output_dir=keypoint_output_dir,
                confidence_threshold=0.3,  # 降低阈值提高检测率
                batch_size=max(1, min(batch_size, 4)),  # 限制批大小避免内存问题
                num_workers=0,  # MediaPipe不适合多进程
                use_gpu=False   # 默认使用CPU模式避免兼容性问题
            )
            
            print("[INFO] MediaPipe批量提取器初始化成功")
            
        except Exception as e:
            print(f"[ERROR] MediaPipe提取器初始化失败: {e}")
            return []
        
        # 执行批量提取
        try:
            results_dict = mediapipe_extractor.process_all_results(create_visualizations=False)
            
            if 'error' in results_dict:
                print(f"[ERROR] MediaPipe提取失败: {results_dict['error']}")
                return []
            
            # 从结果中提取关键点数据
            all_keypoints = results_dict.get('all_keypoints', {})
            
            # 转换为与camera_handler兼容的格式
            compatible_results = []
            
            for base_name, keypoint_data in all_keypoints.items():
                # 找到对应的原始detection_result
                original_result = None
                for det_result in detection_results:
                    if det_result['base_name'] == base_name:
                        original_result = det_result
                        break
                
                if original_result is None:
                    print(f"[WARN] 找不到 {base_name} 的原始检测结果")
                    continue
                
                # 构建兼容格式的结果
                compatible_result = {
                    'success': True,
                    'keypoints_3d': np.array(keypoint_data['keypoints_3d'], dtype=np.float32),
                    'keypoints_3d_normalized': (
                        np.array(keypoint_data['keypoints_3d_normalized'], dtype=np.float32) 
                        if keypoint_data.get('keypoints_3d_normalized') is not None 
                        else None
                    ),
                    'keypoints_2d': np.array(keypoint_data['keypoints_2d'], dtype=np.float32),
                    'detection_confidence': keypoint_data.get('detection_confidence', 0.0),
                    'detection_method': keypoint_data.get('detection_method', 'mediapipe'),
                    'inference_time': keypoint_data.get('inference_time', 0.0),
                    'normalization_time': keypoint_data.get('normalization_time', 0.0),
                    'result_info': {
                        'base_name': base_name,
                        'folder_name': keypoint_data.get('folder_name', 'UNKNOWN'),
                        'preprocessed_image_path': original_result.get('preprocessed_image_path'),
                        'original_image_path': original_result.get('original_image_path')
                    }
                }
                
                compatible_results.append(compatible_result)
            
            # 添加失败的结果
            processed_names = set(keypoint_data.get('result_info', {}).get('base_name') for keypoint_data in compatible_results if keypoint_data.get('success'))
            
            for det_result in detection_results:
                base_name = det_result['base_name']
                if base_name not in processed_names:
                    failed_result = {
                        'success': False,
                        'keypoints_3d': None,
                        'keypoints_3d_normalized': None,
                        'keypoints_2d': None,
                        'detection_confidence': 0.0,
                        'detection_method': 'mediapipe',
                        'inference_time': 0.0,
                        'normalization_time': 0.0,
                        'result_info': {
                            'base_name': base_name,
                            'folder_name': det_result.get('folder_name', 'UNKNOWN'),
                            'preprocessed_image_path': det_result.get('preprocessed_image_path'),
                            'original_image_path': det_result.get('original_image_path')
                        }
                    }
                    compatible_results.append(failed_result)
            
            # 输出统计（与原版格式一致）
            successful_count = sum(1 for r in compatible_results if r.get('success'))
            print(f"[INFO] MediaPipe关键点提取完成: {successful_count} 成功 / {len(compatible_results)} 总数")
            
            return compatible_results
            
        except Exception as e:
            print(f"[ERROR] MediaPipe批量处理失败: {e}")
            import traceback
            print(f"[DEBUG] 详细错误: {traceback.format_exc()}")
            return []


def preprocess_folder(testimg_dir: Path, outdir: Path) -> list:
    """
    对 testimg 目录内的图片进行单张预处理（自动裁剪+224标准化），返回 detection_results 列表
    """
    outdir.mkdir(parents=True, exist_ok=True)

    preprocessor = ImagePreprocessor(
        output_dir=str(outdir),
        canonical_size=224,
        debug_mode=False,
        use_gpu=False   # 改为False避免GPU兼容性问题
    )

    image_paths = []
    for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
        image_paths.extend(testimg_dir.glob(f"*{ext}"))
    image_paths = sorted(image_paths)

    detection_results = []
    for img_path in image_paths:
        base = img_path.stem
        # 以文件名首字母作为"文件夹名"归档（便于后续统计/可视化）
        folder = base[0].upper() if re.match(r'[A-Ga-g]', base) else "UNKNOWN"
        prep = preprocessor.process_single_image(str(img_path), folder_name=folder, save_visualization=False)
        if not prep.get('success', False):
            print(f"[WARN] 预处理失败: {img_path.name} -> {prep.get('error')}")
            continue
        detection_results.append(build_detection_result_dict(prep, base_name=base, folder_name=folder))

    print(f"[INFO] 预处理完成: {len(detection_results)} / {len(image_paths)}")
    return detection_results


def features_from_keypoints(extractor_results: list):
    """
    基于 3D关键点 提取分层分类所需的全量特征（优先用规整化坐标）
    保持与原版完全一致
    """
    fe = ChordFeatureExtractor()  # 具备分层特征+兼容特征，并自动避免 NaN/Inf
    items = []
    for r in extractor_results:
        if not r.get('success', False):
            continue
        kp = np.array(r['keypoints_3d'], dtype=np.float64)
        kp_norm = np.array(r['keypoints_3d_normalized'], dtype=np.float64) if r.get('keypoints_3d_normalized') is not None else None
        feats = fe.extract_all_features(kp, chord_label=None, keypoints_3d_normalized=kp_norm)  # 会使用规整化坐标并补全所有分层特征

        items.append({
            'base_name': r['result_info']['base_name'] if 'result_info' in r else None,
            'folder_name': r['result_info'].get('folder_name') if 'result_info' in r else None,
            'features': feats
        })
    return items


def predict_with_hierarchical_model(items: list, model_path: str):
    """
    【保持不变】加载硬规则增强分层模型并进行预测
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"[FATAL] 分层模型文件不存在: {model_path}")
    
    predictor = EnhancedPredictor(model_path)
    
    outputs = []
    for item in items:
        base_name = item.get('base_name')
        folder_name = item.get('folder_name')
        features = item['features']
        
        # 推理
        result = predictor.predict_single(features)
        
        # 从文件名推断真值标签
        true_label = infer_label_from_filename(base_name) if base_name else None
        
        output_item = {
            'base_name': base_name,
            'folder_name': folder_name,
            'features': features,
            'prediction': result,
            'true_label': true_label
        }
        outputs.append(output_item)
    
    return outputs


def display_detailed_results(outputs: list, outdir: Path):
    """
    【保持不变】详细展示分层预测结果（终端 + 文本）
    """
    print("\n" + "="*70)
    print("详细预测结果")
    print("="*70)
    
    # 按文件夹分组显示
    folder_groups = defaultdict(list)
    for output in outputs:
        folder = output.get('folder_name', 'UNKNOWN')
        folder_groups[folder].append(output)
    
    for folder_name in sorted(folder_groups.keys()):
        folder_outputs = folder_groups[folder_name]
        print(f"\n📁 文件夹: {folder_name} ({len(folder_outputs)} 张图片)")
        print("-" * 50)
        
        correct = 0
        total = 0
        
        for output in folder_outputs:
            base_name = output.get('base_name', 'unknown')
            prediction = output.get('prediction', {})
            true_label = output.get('true_label')
            
            predicted_label = prediction.get('final_prediction', 'UNKNOWN')
            confidence = prediction.get('confidence', 0.0)
            
            # 判断正确性
            if true_label:
                total += 1
                is_correct = (predicted_label == true_label)
                if is_correct:
                    correct += 1
                status = "✅" if is_correct else "❌"
                print(f"  {status} {base_name:15} | 真值: {true_label:2} | 预测: {predicted_label:2} | 置信度: {confidence:.3f}")
            else:
                print(f"  ❓ {base_name:15} | 真值: ?? | 预测: {predicted_label:2} | 置信度: {confidence:.3f}")
        
        if total > 0:
            accuracy = correct / total
            print(f"  📊 文件夹准确率: {correct}/{total} = {accuracy:.1%}")
    
    # 总体统计
    total_correct = sum(1 for o in outputs if o.get('true_label') == o.get('prediction', {}).get('final_prediction'))
    total_with_labels = sum(1 for o in outputs if o.get('true_label') is not None)
    
    if total_with_labels > 0:
        overall_accuracy = total_correct / total_with_labels
        print(f"\n🎯 总体准确率: {total_correct}/{total_with_labels} = {overall_accuracy:.1%}")
    
    print("="*70)
    
    # 保存详细结果到文件
    detailed_results_file = outdir / "detailed_predictions.json"
    with open(detailed_results_file, 'w', encoding='utf-8') as f:
        json.dump(outputs, f, indent=2, ensure_ascii=False, default=str)
    
    print(f"📄 详细结果已保存: {detailed_results_file}")


def evaluate_and_save(outputs: list, outdir: Path):
    """
    【保持不变】评估与保存
    """
    outdir.mkdir(parents=True, exist_ok=True)
    
    # 准备数据
    results_data = []
    for output in outputs:
        base_name = output.get('base_name', 'unknown')
        folder_name = output.get('folder_name', 'UNKNOWN')
        true_label = output.get('true_label')
        prediction = output.get('prediction', {})
        
        predicted_label = prediction.get('final_prediction', 'UNKNOWN')
        confidence = prediction.get('confidence', 0.0)
        
        # 分层预测详情
        stage1_pred = prediction.get('stage1_prediction', 'unknown')
        stage2_pred = prediction.get('stage2_prediction', 'unknown')
        
        results_data.append({
            'image_name': base_name,
            'folder': folder_name,
            'true_chord': true_label,
            'predicted_chord': predicted_label,
            'confidence': confidence,
            'stage1_prediction': stage1_pred,
            'stage2_prediction': stage2_pred,
            'correct': true_label == predicted_label if true_label else None
        })
    
    # 保存CSV
    csv_file = outdir / "prediction_results.csv"
    df = pd.DataFrame(results_data)
    df.to_csv(csv_file, index=False, encoding='utf-8')
    print(f"📊 预测结果已保存: {csv_file}")
    
    # 计算并保存统计信息
    stats = {}
    
    # 总体准确率
    valid_results = [r for r in results_data if r['true_chord'] is not None]
    if valid_results:
        correct_count = sum(1 for r in valid_results if r['correct'])
        total_count = len(valid_results)
        overall_accuracy = correct_count / total_count
        
        stats['overall'] = {
            'total_samples': total_count,
            'correct_predictions': correct_count,
            'accuracy': overall_accuracy
        }
    
    # 按文件夹统计
    folder_stats = {}
    for folder in set(r['folder'] for r in results_data):
        folder_results = [r for r in results_data if r['folder'] == folder and r['true_chord'] is not None]
        if folder_results:
            folder_correct = sum(1 for r in folder_results if r['correct'])
            folder_total = len(folder_results)
            folder_accuracy = folder_correct / folder_total
            
            folder_stats[folder] = {
                'total_samples': folder_total,
                'correct_predictions': folder_correct,
                'accuracy': folder_accuracy
            }
    
    stats['by_folder'] = folder_stats
    
    # 按和弦统计
    chord_stats = {}
    for true_chord in set(r['true_chord'] for r in valid_results):
        chord_results = [r for r in valid_results if r['true_chord'] == true_chord]
        chord_correct = sum(1 for r in chord_results if r['correct'])
        chord_total = len(chord_results)
        chord_accuracy = chord_correct / chord_total
        
        chord_stats[true_chord] = {
            'total_samples': chord_total,
            'correct_predictions': chord_correct,
            'accuracy': chord_accuracy
        }
    
    stats['by_chord'] = chord_stats
    
    # 保存统计信息
    stats_file = outdir / "evaluation_statistics.json"
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    
    print(f"📈 评估统计已保存: {stats_file}")
    print(f"🎊 所有结果已保存到: {outdir.resolve()}")


def main():
    """
    【核心修改】主函数 - 只修改STAGE 2的调用
    """
    import time
    parser = argparse.ArgumentParser(description="Test generalization on new test images (MediaPipe version)")
    parser.add_argument("--testimg", type=str, required=True, help="测试图像目录路径")
    parser.add_argument("--handdgp", type=str, default="", help="兼容性参数（MediaPipe不需要）")
    parser.add_argument("--chord_model", type=str, required=True, help="和弦分类模型文件路径")
    parser.add_argument("--outdir", type=str, default="./mlptest_mediapipe_results", help="输出目录")
    parser.add_argument("--batch_size", type=int, default=4, help="批处理大小（推荐4以下）")
    args = parser.parse_args()

    t0 = time.time()
    testimg_dir = Path(args.testimg)
    outdir = Path(args.outdir)

    if not testimg_dir.exists():
        raise FileNotFoundError(f"testimg路径不存在: {testimg_dir.resolve()}")

    print("=" * 80)
    print("🎸 吉他和弦识别测试 - MediaPipe版本")
    print("=" * 80)
    print(f"输入目录: {testimg_dir}")
    print(f"输出目录: {outdir}")
    print(f"和弦模型: {args.chord_model}")
    print("关键点提取: MediaPipe（替换HandDGP）")
    print(f"批处理大小: {args.batch_size}")
    print("=" * 80)

    print("[STAGE 1] 预处理（自动裁剪+224x224）...")
    prep_outdir = outdir / "hand_preprocessing_results"
    detection_results = preprocess_folder(testimg_dir, prep_outdir)
    if not detection_results:
        raise RuntimeError("[FATAL] 未获得任何有效的预处理结果，请检查图像内容或预处理日志。")
    print(f"[DONE 1] 预处理完成: {len(detection_results)} 张，耗时 {time.time()-t0:.1f}s\n")

    print("[STAGE 2] MediaPipe 3D关键点提取（含坐标规整化）...")
    # 【核心修改】这里调用修复后的MediaPipe版本
    extractor_results = extract_keypoints_with_mediapipe(detection_results, args.handdgp, args.batch_size)

    if not extractor_results:
        raise RuntimeError("[FATAL] 关键点推理返回空。")
    print(f"[DONE 2] 关键点完成: {len(extractor_results)} 张，累计耗时 {time.time()-t0:.1f}s\n")

    print("[STAGE 3] 特征提取...")
    items = features_from_keypoints(extractor_results)
    if not items:
        raise RuntimeError("[FATAL] 未提取到任何样本的特征。")
    print(f"[DONE 3] 特征完成: {len(items)} 张，累计耗时 {time.time()-t0:.1f}s\n")

    print("[STAGE 4] 分层模型推理...")
    outputs = predict_with_hierarchical_model(items, args.chord_model)
    if not outputs:
        raise RuntimeError("[FATAL] 分层模型推理返回空。")
    print(f"[DONE 4] 推理完成: {len(outputs)} 张，累计耗时 {time.time()-t0:.1f}s\n")
    
    # === 新增：详细展示分层预测结果（终端 + 文本） ===
    display_detailed_results(outputs, outdir)

    print("[STAGE 5] 评估与保存...")
    evaluate_and_save(outputs, outdir)
    
    total_time = time.time() - t0
    print(f"\n🎊 [ALL DONE] 总耗时 {total_time:.1f}s。结果已写入 {outdir.resolve()}")
    print("=" * 80)
    print("📊 关键改进：")
    print("   ✅ 使用MediaPipe替换HandDGP进行3D关键点提取")
    print("   ✅ 保持与训练模型完全兼容的输出格式")
    print("   ✅ 复制camera_handler的3D坐标规整化逻辑")
    print("   ✅ 无需重新训练模型，直接使用现有模型")
    print("   ⚙️  优化配置: CPU模式, 批大小限制, 降低置信度阈值")
    print("=" * 80)


if __name__ == "__main__":
    main()
