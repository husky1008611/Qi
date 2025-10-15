# mlptest.py - Modified for Hard Rule Enhanced Classifier
import os
import re
import csv
import json
import math
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

# 本地模块
from handcenter import ImagePreprocessor  # 预处理(自动裁剪/标准化)
from camera_handler import GPUAcceleratedHandDGPExtractor, HandDataset, custom_collate_fn  # HandDGP推理/规整化
from chord_feature_extractor import ChordFeatureExtractor  # 全量特征（分层分类+兼容）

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
    把单张图像的预处理结果转成 HandDataset 需要的字段结构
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


def preprocess_folder(testimg_dir: Path, outdir: Path) -> list:
    """
    对 testimg 目录内的图片进行单张预处理（自动裁剪+224标准化），返回 detection_results 列表
    """
    outdir.mkdir(parents=True, exist_ok=True)

    preprocessor = ImagePreprocessor(
        output_dir=str(outdir),
        canonical_size=224,
        debug_mode=False,
        use_gpu=True   # ← 改回 True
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
        prep = preprocessor.process_single_image(str(img_path), folder_name=folder, save_visualization=False)  # 单张图像预处理
        if not prep.get('success', False):
            print(f"[WARN] 预处理失败: {img_path.name} -> {prep.get('error')}")
            continue
        detection_results.append(build_detection_result_dict(prep, base_name=base, folder_name=folder))

    print(f"[INFO] 预处理完成: {len(detection_results)} / {len(image_paths)}")
    return detection_results


def extract_keypoints(detection_results: list, handdgp_weights: str, batch_size: int = 8):
    import os, traceback, importlib
    from torch.utils.data import DataLoader
    import torch

    if not handdgp_weights or not os.path.exists(handdgp_weights):
        raise FileNotFoundError(f"[FATAL] HandDGP 权重不存在: {handdgp_weights}")

    print(f"[DBG] Torch {torch.__version__} | CUDA avail={torch.cuda.is_available()} | devs={torch.cuda.device_count()}")
    if torch.cuda.is_available():
        print(f"[DBG] Using GPU: {torch.cuda.get_device_name(0)}")

    ch = importlib.import_module("camera_handler")

    # 先尝试 GPU
    try:
        print("[DBG] 实例化 HandDGP 提取器 (GPU)...")
        extractor = ch.GPUAcceleratedHandDGPExtractor(
            model_path=handdgp_weights,
            camera_params={},
            device=None,               # ← 让内部自动选 GPU:0
            use_mixed_precision=False, # 先关 AMP，稳定为主
            batch_size=batch_size,
            num_workers=0
        )
        print("[DBG] GPU 提取器就绪。batch_size=", extractor.batch_size)
    except BaseException as e:
        print("[WARN] GPU 初始化失败，将退回 CPU。原因：", repr(e))
        traceback.print_exc()
        print("[DBG] 实例化 HandDGP 提取器 (CPU)...")
        extractor = ch.GPUAcceleratedHandDGPExtractor(
            model_path=handdgp_weights,
            camera_params={},
            device="cpu",
            use_mixed_precision=False,
            batch_size=1,
            num_workers=0
        )
        print("[DBG] CPU 提取器就绪。batch_size=1")

    # DataLoader
    dataset = ch.HandDataset(detection_results, confidence_threshold=0.0)
    dataloader = DataLoader(dataset, batch_size=extractor.batch_size, shuffle=False,
                            num_workers=0, collate_fn=ch.custom_collate_fn)

    # 推理（捕获显存不足↴退回CPU重试）
    try:
        print("[DBG] 开始 batch_inference ...")
        results = extractor.batch_inference(dataloader)
        if not results:
            raise RuntimeError("batch_inference 返回空。")
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
            print("[WARN] GPU 推理失败（可能显存不足），退回 CPU 重试。")
            extractor = ch.GPUAcceleratedHandDGPExtractor(
                model_path=handdgp_weights,
                camera_params={},
                device="cpu",
                use_mixed_precision=False,
                batch_size=1,
                num_workers=0
            )
            dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0,
                                    collate_fn=ch.custom_collate_fn)
            results = extractor.batch_inference(dataloader)
        else:
            raise

    ok = sum(1 for r in results if r.get('success'))
    print(f"[INFO] 关键点推理完成: {ok} 成功 / {len(results)} 总数")
    return results


def features_from_keypoints(extractor_results: list):
    """
    基于 3D关键点 提取分层分类所需的全量特征（优先用规整化坐标）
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
    【核心修改】加载硬规则增强分层模型，按保存的 feature_names 对齐特征并完成预测
    """
    print(f"[INFO] 加载{'硬规则增强' if USE_ENHANCED_CLASSIFIER else '原版'}分层模型: {model_path}")
    
    try:
        # predictor = EnhancedPredictor(model_path)  # 会恢复 scaler/label_encoder/feature_names/配置
        # feature_names = predictor.feature_names
        predictor = EnhancedPredictor()
        checkpoint = torch.load(model_path, map_location='cpu')

        # 恢复 scaler / label_encoder / feature_names / 配置
        predictor.scaler = checkpoint.get('scaler', predictor.scaler)
        predictor.label_encoder = checkpoint.get('label_encoder', predictor.label_encoder)
        predictor.feature_names = checkpoint.get('feature_names', predictor.feature_names)
        predictor.hard_rule_config = checkpoint.get('hard_rule_config', predictor.hard_rule_config)
        predictor.hierarchical_feature_types = checkpoint.get('hierarchical_feature_types', predictor.hierarchical_feature_types)
        predictor.hierarchical_config = checkpoint.get('hierarchical_config', predictor.hierarchical_config)

        # 先构建空模型架构
        predictor.build_hierarchical_models()

        # 加载权重（判断 None 再加载）
        for key in predictor.models:
            state_dict = checkpoint['models'].get(key)
            if state_dict is not None:
                predictor.models[key].load_state_dict(state_dict)
        
        feature_names = predictor.feature_names
        # 【新增】如果是硬规则增强版，显示配置信息
        if USE_ENHANCED_CLASSIFIER and hasattr(predictor, 'hard_rule_config'):
            print(f"[INFO] 硬规则增强模式已启用")
            print(f"[INFO] 硬规则配置: 多指标融合={predictor.hard_rule_config.get('multi_indicator_fusion', False)}")
        
    except Exception as e:
        print(f"[ERROR] 模型加载失败: {e}")
        raise
    
    outputs = []
    successful_predictions = 0
    hard_rule_used = 0
    
    for i, x in enumerate(items):
        feats_dict = x['features']

        # 按模型保存的 feature_names 顺序取值；缺失特征填 0.0
        vec = np.array([feats_dict.get(name, 0.0) for name in feature_names], dtype=np.float64)

        try:
            # # 【核心修改】适配新的预测API
            # if USE_ENHANCED_CLASSIFIER:
            #     # 使用硬规则增强预测器的新API
            #     result = predictor.predict_chord(vec)
            #     pred_chord = result['chord']
            #     conf = result['confidence']
            #     path = result['path']
                
            #     # 检查是否使用了硬规则
            #     if "硬规则" in path or "hard_rule" in path.lower():
            #         hard_rule_used += 1
                
            #     # 生成兼容的chord_probs（近似）
            #     chord_probs = {chord: 0.1 for chord in predictor.label_encoder.classes_}
            #     chord_probs[pred_chord] = conf
                
            # else:
            #     # 原版API
            #     pred_chord, conf, chord_probs, path = predictor.predict_single(vec)
            if USE_ENHANCED_CLASSIFIER:
                pred_chord, conf, path = predictor.predict_with_fallback(vec)
                chord_probs = {chord: 0.1 for chord in predictor.label_encoder.classes_}
                chord_probs[pred_chord] = conf
            else:
                pred_chord, conf, chord_probs, path = predictor.predict_single(vec)

            outputs.append({
                'base_name': x['base_name'],
                'folder_name': x['folder_name'],
                'pred': pred_chord,
                'confidence': float(conf),
                'route': path,
                'probs': chord_probs
            })
            
            successful_predictions += 1
            
            # 显示进度
            if (i + 1) % 10 == 0 or (i + 1) == len(items):
                print(f"[PROGRESS] 预测进度: {i + 1}/{len(items)}")
                
        except Exception as e:
            print(f"[WARN] 样本 {i} ({x.get('base_name', 'unknown')}) 预测失败: {e}")
            # 添加失败的占位符
            outputs.append({
                'base_name': x['base_name'],
                'folder_name': x['folder_name'],
                'pred': 'A',  # 默认预测
                'confidence': 0.0,
                'route': f'预测失败: {str(e)}',
                'probs': {}
            })
    
    print(f"[INFO] 预测完成: {successful_predictions}/{len(items)} 成功")
    
    # 【新增】如果是硬规则增强版，显示硬规则使用统计
    if USE_ENHANCED_CLASSIFIER and hard_rule_used > 0:
        hard_rule_rate = hard_rule_used / successful_predictions * 100 if successful_predictions > 0 else 0
        print(f"[INFO] 硬规则使用统计: {hard_rule_used}/{successful_predictions} ({hard_rule_rate:.1f}%)")
    
    return outputs


def evaluate_and_save(outputs: list, outdir: Path):
    import pandas as pd, numpy as np, json
    import matplotlib.pyplot as plt
    outdir.mkdir(parents=True, exist_ok=True)

    # --- 写预测明细 ---
    rows = []
    for o in outputs:
        gt = infer_label_from_filename(o.get('base_name') or "")
        rows.append({
            "file": o.get("base_name"),
            "gt": gt if gt in list("ABCDEFG") else "",
            "pred": o.get("pred"),
            "confidence": float(o.get("confidence", 0.0)),
            "route": o.get("route"),
        })
    df = pd.DataFrame(rows)
    csv_path = outdir / "predictions.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # --- 只对能从文件名解析出的样本做评估 ---
    eval_df = df[df["gt"] != ""].copy()
    summary = {
        "total_images": int(len(df)),
        "labeled_images": int(len(eval_df)),
        "overall_accuracy": None,
        "per_class_accuracy": {},
        "hard_rule_enhanced": USE_ENHANCED_CLASSIFIER,  # 【新增】标记是否使用硬规则
    }

    if len(eval_df) == 0:
        with open(outdir / "summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        print(f"[OK] 预测结果: {csv_path}")
        print(f"[OK] 摘要: {outdir/'summary.json'}")
        print("[METRIC] 未能解析到真值，跳过评估。")
        return

    eval_df["correct"] = (eval_df["gt"] == eval_df["pred"])
    overall = eval_df["correct"].mean()
    summary["overall_accuracy"] = float(overall)

    # per-class
    classes = list("ABCDEFG")
    per_cls = {}
    for c in classes:
        sub = eval_df[eval_df["gt"] == c]
        per_cls[c] = None if len(sub) == 0 else float((sub["gt"] == sub["pred"]).mean())
    summary["per_class_accuracy"] = per_cls

    # 【新增】硬规则使用统计
    if USE_ENHANCED_CLASSIFIER:
        hard_rule_routes = eval_df[eval_df["route"].str.contains("硬规则|hard_rule", case=False, na=False)]
        summary["hard_rule_usage"] = {
            "total_hard_rule_predictions": int(len(hard_rule_routes)),
            "hard_rule_accuracy": float(hard_rule_routes["correct"].mean()) if len(hard_rule_routes) > 0 else None,
            "hard_rule_rate": float(len(hard_rule_routes) / len(eval_df)) if len(eval_df) > 0 else 0.0
        }

    # 混淆矩阵
    cm = np.zeros((len(classes), len(classes)), dtype=int)
    c2i = {c: i for i, c in enumerate(classes)}
    for _, r in eval_df.iterrows():
        if r["pred"] in c2i:
            cm[c2i[r["gt"]], c2i[r["pred"]]] += 1
    cm_df = pd.DataFrame(cm, index=[f"gt_{c}" for c in classes], columns=[f"pred_{c}" for c in classes])
    cm_df.to_csv(outdir / "confusion_matrix.csv", encoding="utf-8-sig")

    # 画个简洁的热力图（不设颜色风格，遵守绘图规范）
    plt.figure(figsize=(6,5))
    plt.imshow(cm, aspect="auto")
    title = "Confusion Matrix (A—G)"
    if USE_ENHANCED_CLASSIFIER:
        title += " [硬规则增强]"
    plt.title(title)
    plt.xticks(range(len(classes)), classes)
    plt.yticks(range(len(classes)), classes)
    plt.xlabel("Pred")
    plt.ylabel("GT")
    for i in range(len(classes)):
        for j in range(len(classes)):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(outdir / "confusion_matrix.png", dpi=160)
    plt.close()

    # 误分类样本清单（按置信度从高到低，优先检查"自信但错"的）
    wrong = eval_df[eval_df["correct"] == False].sort_values("confidence", ascending=False)
    wrong.to_csv(outdir / "misclassified.csv", index=False, encoding="utf-8-sig")

    # 正确/错误各取前20做快速抽样（便于人工浏览）
    eval_df.sort_values("confidence", ascending=False).head(20).to_csv(outdir / "top20_confident.csv", index=False, encoding="utf-8-sig")
    wrong.head(20).to_csv(outdir / "top20_confident_wrong.csv", index=False, encoding="utf-8-sig")

    with open(outdir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[OK] 预测结果: {csv_path}")
    print(f"[OK] 摘要: {outdir/'summary.json'}")
    print(f"[OK] 混淆矩阵: {outdir/'confusion_matrix.csv'} / {outdir/'confusion_matrix.png'}")
    print(f"[OK] 误分类清单: {outdir/'misclassified.csv'}")
    print(f"[METRIC] 总体准确率: {summary['overall_accuracy']:.3f}")
    print("[METRIC] 每类准确率:", " ".join([f"{k}:{(v if v is not None else 'N/A')}" for k,v in per_cls.items()]))
    
    # 【新增】显示硬规则统计
    if USE_ENHANCED_CLASSIFIER and "hard_rule_usage" in summary:
        hr_stats = summary["hard_rule_usage"]
        print(f"[METRIC] 硬规则使用率: {hr_stats['hard_rule_rate']:.3f}")
        if hr_stats['hard_rule_accuracy'] is not None:
            print(f"[METRIC] 硬规则准确率: {hr_stats['hard_rule_accuracy']:.3f}")

def _is_barre_route(route: str) -> bool:
    """
    【修改】根据分层路由字符串判断是否走了大横按分支
    适配硬规则增强版的新路由格式
    """
    if not route:
        return False
    r = route.lower()
    
    # 原有的ML路由格式
    ml_barre_indicators = ["barre", "bf", "stage1->bf"]
    
    # 【新增】硬规则路由格式
    hard_rule_barre_indicators = ["硬规则→大横按", "硬规则→barre", "大横按"]
    
    # 检查所有可能的大横按指示符
    all_indicators = ml_barre_indicators + hard_rule_barre_indicators
    
    return any(indicator in r for indicator in all_indicators)


def display_detailed_results(outputs: list, outdir: Path):
    """
    【修改】终端详细展示 + 文本保存：适配硬规则增强版的路由格式
    - 各和弦分层预测测试:
        A(普通) → A (0.965) ✅
           路径: 硬规则→普通→A | 主判定: 双指标明确普通: pip_angle=115.3° | straightness=0.680
      ...
      A和弦准确率: 3/3 = 1.000
    """
    from collections import defaultdict

    # 依据文件名首字母推断GT（A—G），B/F 视为"大横按"，其余视为"普通"
    def gt_label_and_form(base_name: str):
        gt = infer_label_from_filename(base_name or "")  # A..G or None
        if gt is None:
            return None, "未知"
        gt_form = "大横按" if gt in ("B", "F") else "普通"
        return gt, gt_form

    lines = []
    print("各和弦分层预测测试:")
    
    # 【新增】显示使用的分类器类型
    classifier_type = "硬规则增强分层分类器" if USE_ENHANCED_CLASSIFIER else "原版分层分类器"
    print(f"使用分类器: {classifier_type}")
    lines.append(f"使用分类器: {classifier_type}")

    # 按 GT 分组输出，顺序 A..G
    by_gt = defaultdict(list)
    for o in outputs:
        gt, gt_form = gt_label_and_form(o.get("base_name", ""))
        by_gt[gt].append((gt_form, o))

    classes = list("ABCDEFG")
    per_cls_total = {c: 0 for c in classes}
    per_cls_hit   = {c: 0 for c in classes}
    
    # 【新增】硬规则使用统计
    hard_rule_used_by_class = {c: 0 for c in classes}
    hard_rule_correct_by_class = {c: 0 for c in classes}

    for c in classes:
        items = by_gt.get(c, [])
        if not items:
            continue

        for gt_form, o in items:
            pred = o.get("pred")
            conf = float(o.get("confidence", 0.0))
            route = o.get("route", "")
            ok = (c == pred)
            tick = "✅" if ok else "❌"

            # 预测形态：根据路由判断是否大横按
            pred_form = "大横按" if _is_barre_route(route) else "普通"
            
            # 【新增】检查是否使用硬规则
            used_hard_rule = "硬规则" in route or "hard_rule" in route.lower()
            hard_rule_indicator = " [硬规则]" if used_hard_rule else ""

            # 打印一条
            msg = f"  {c}({gt_form}) → {pred} ({conf:.3f}) {tick}{hard_rule_indicator}\n     路径: {route}"
            print(msg)
            lines.append(msg)

            per_cls_total[c] += 1
            per_cls_hit[c]   += int(ok)
            
            # 【新增】统计硬规则使用情况
            if used_hard_rule:
                hard_rule_used_by_class[c] += 1
                if ok:
                    hard_rule_correct_by_class[c] += 1

        # 类别小结
        hit, tot = per_cls_hit[c], per_cls_total[c]
        if tot > 0:
            acc = hit / tot
            
            # 【新增】硬规则统计
            hr_used = hard_rule_used_by_class[c]
            hr_rate = hr_used / tot if tot > 0 else 0
            
            summ = f"  {c}和弦准确率: {hit}/{tot} = {acc:.3f}"
            if USE_ENHANCED_CLASSIFIER and hr_used > 0:
                hr_acc = hard_rule_correct_by_class[c] / hr_used if hr_used > 0 else 0
                summ += f" | 硬规则使用: {hr_used}/{tot} ({hr_rate:.1%}) 准确率: {hr_acc:.3f}"
            
            print(summ)
            lines.append(summ)
        print()
        lines.append("")

    # 【新增】总体硬规则统计
    if USE_ENHANCED_CLASSIFIER:
        total_hard_rule = sum(hard_rule_used_by_class.values())
        total_predictions = sum(per_cls_total.values())
        total_correct_hard_rule = sum(hard_rule_correct_by_class.values())
        
        if total_hard_rule > 0:
            overall_hr_rate = total_hard_rule / total_predictions if total_predictions > 0 else 0
            overall_hr_acc = total_correct_hard_rule / total_hard_rule if total_hard_rule > 0 else 0
            
            hr_summary = f"\n总体硬规则统计:\n  使用率: {total_hard_rule}/{total_predictions} ({overall_hr_rate:.1%})\n  准确率: {total_correct_hard_rule}/{total_hard_rule} ({overall_hr_acc:.3f})"
            print(hr_summary)
            lines.append(hr_summary)

    # 保存文本报告
    out_path = outdir / "detailed_report.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("各和弦分层预测测试:\n")
        f.write("\n".join(lines))
    print(f"[OK] 详细报告: {out_path}")


def main():
    import time
    parser = argparse.ArgumentParser(description="Test generalization on new test images (full pipeline, no preproc needed)")
    parser.add_argument("--testimg", type=str, required=True)
    parser.add_argument("--handdgp", type=str, required=True, help="Path to HandDGP weights (.pth/.pt/.ckpt)")
    parser.add_argument("--chord_model", type=str, required=True, help="Path to chord classification model")
    parser.add_argument("--outdir", type=str, default="./mlptest_results")
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    testimg_dir = Path(args.testimg)
    outdir = Path(args.outdir)

    if not testimg_dir.exists():
        raise FileNotFoundError(f"testimg路径不存在: {testimg_dir.resolve()}")

    print("[STAGE 1] 预处理（自动裁剪+224x224）...")
    prep_outdir = outdir / "hand_preprocessing_results"
    detection_results = preprocess_folder(testimg_dir, prep_outdir)
    if not detection_results:
        raise RuntimeError("[FATAL] 未获得任何有效的预处理结果，请检查图像内容或预处理日志。")
    print(f"[DONE 1] 预处理完成: {len(detection_results)} 张，耗时 {time.time()-t0:.1f}s\n")

    print("[STAGE 2] HandDGP 关键点推理（含3D规整化）...")
    extractor_results = extract_keypoints(detection_results, args.handdgp, batch_size=args.batch_size)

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
    print(f"[ALL DONE] 总耗时 {time.time()-t0:.1f}s。结果已写入 {outdir.resolve()}")


if __name__ == "__main__":
    main()