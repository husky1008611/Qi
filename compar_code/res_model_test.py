import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import os
import glob
import time

# 设置中文字体 - 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 正确显示负号

# 如果上面的方法不起作用，尝试手动添加字体
try:
    import matplotlib.font_manager as fm
    # 查找系统中可用的中文字体
    chinese_fonts = [f.name for f in fm.fontManager.ttflist if any('CJK' in x for x in f.name)]
    if chinese_fonts:
        plt.rcParams['font.sans-serif'] = [chinese_fonts[0]]
        print(f"使用中文字体: {chinese_fonts[0]}")
    else:
        print("警告: 未找到系统中文字体，中文字符可能无法正常显示")
except:
    print("字体设置失败，继续使用默认设置")

# ====================================================================================
# ResNet50模型定义 (与训练代码相同)
# ====================================================================================

class ResNet50ForGuitarChords(nn.Module):
    """ResNet50模型用于吉他和弦分类"""
    def __init__(self, num_classes=7, pretrained=True, freeze_features=False, dropout_rate=0.3):
        super().__init__()
        
        # 加载预训练的ResNet50
        self.backbone = models.resnet50(pretrained=pretrained)
        
        # 冻结特征提取器（可选）
        if freeze_features:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # 获取原始分类器的输入特征数
        num_features = self.backbone.fc.in_features
        
        # 替换分类器
        self.backbone.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout_rate/2),
            nn.Linear(256, num_classes)
        )
        
        # 存储配置
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
    
    def forward(self, x):
        return self.backbone(x)
    
    def unfreeze_features(self):
        """解冻特征提取器，用于端到端微调"""
        for param in self.backbone.parameters():
            param.requires_grad = True

# ====================================================================================
# 数据预处理
# ====================================================================================

def get_transforms():
    """测试数据变换 - 与训练时的验证/测试变换一致"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])  # ImageNet标准化
    ])

# ====================================================================================
# 加载模型函数
# ====================================================================================

def load_model(model_path, device='cpu'):
    """加载训练好的ResNet50模型"""
    print(f"🔄 正在从 {model_path} 加载ResNet50模型...")
    
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        # 检查checkpoint结构
        if 'model_config' in checkpoint:
            # 完整保存的模型
            config = checkpoint['model_config']
            chord_names = checkpoint['chord_names']
            
            model = ResNet50ForGuitarChords(
                num_classes=config['num_classes'],
                dropout_rate=config['dropout_rate'],
                pretrained=False
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            
            print(f"✅ 加载完整模型成功!")
            print(f"模型配置: {config}")
            
        else:
            # 只有state_dict的模型
            print("⚠️  检测到简化保存格式，使用默认配置...")
            model = ResNet50ForGuitarChords(
                num_classes=7,  # 默认7个和弦
                dropout_rate=0.3,
                pretrained=False
            )
            model.load_state_dict(checkpoint)
            
            # 默认和弦名称
            chord_names = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
            print("使用默认和弦名称: ", chord_names)
    
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        raise e
    
    model.to(device)
    model.eval()
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 ResNet50模型信息:")
    print(f"   总参数量: {total_params:,}")
    print(f"   和弦类别: {chord_names}")
    
    return model, chord_names

# ====================================================================================
# 预测函数
# ====================================================================================

def predict_image(model, image_path, transform, device='cpu', chord_names=None):
    """预测单张图像"""
    # 加载并预处理图像
    try:
        image = Image.open(image_path).convert('RGB')
        original_image = image.copy()  # 保存原始图像用于显示
    except Exception as e:
        print(f"❌ 无法加载图像 {image_path}: {e}")
        return None, None, None
    
    # 预处理
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # 模型预测
    start_time = time.time()
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)
    inference_time = time.time() - start_time
    
    # 获取预测结果
    probs, indices = probabilities.topk(min(3, len(chord_names)))  # 获取前三名预测结果
    probs = probs.squeeze().cpu().numpy()
    indices = indices.squeeze().cpu().numpy()
    
    # 确保probs和indices是数组（处理只有一个类别的情况）
    if probs.ndim == 0:
        probs = np.array([probs])
        indices = np.array([indices])
    
    # 从文件名提取真实标签（如果可能）
    filename = Path(image_path).stem.upper()
    # 尝试从文件名中提取和弦信息
    true_label = "未知"
    for chord in chord_names:
        if chord.upper() in filename:
            true_label = chord
            break
    
    # 将索引转换为和弦名称
    if chord_names:
        top_predictions = [(chord_names[i], p) for i, p in zip(indices, probs)]
    else:
        top_predictions = [(f"Chord_{i}", p) for i, p in zip(indices, probs)]
    
    return original_image, true_label, top_predictions, inference_time

# ====================================================================================
# 批量预测函数
# ====================================================================================

def predict_batch(model, image_paths, transform, device='cpu', chord_names=None, batch_size=16):
    """批量预测多张图像（更高效）"""
    print(f"🚀 开始批量预测 {len(image_paths)} 张图像...")
    
    all_results = []
    total_inference_time = 0
    
    for i in range(0, len(image_paths), batch_size):
        batch_paths = image_paths[i:i+batch_size]
        batch_images = []
        batch_tensors = []
        valid_indices = []
        
        # 加载批次图像
        for j, img_path in enumerate(batch_paths):
            try:
                image = Image.open(img_path).convert('RGB')
                batch_images.append(image.copy())
                batch_tensors.append(transform(image))
                valid_indices.append(j)
            except Exception as e:
                print(f"⚠️  跳过无法加载的图像 {img_path}: {e}")
                all_results.append((None, None, None, 0))
        
        if not batch_tensors:
            continue
        
        # 批量预测
        batch_tensor = torch.stack(batch_tensors).to(device)
        
        start_time = time.time()
        with torch.no_grad():
            outputs = model(batch_tensor)
            probabilities = F.softmax(outputs, dim=1)
        batch_inference_time = time.time() - start_time
        total_inference_time += batch_inference_time
        
        # 处理每个预测结果
        for j, (img_path, image) in enumerate(zip([batch_paths[k] for k in valid_indices], batch_images)):
            probs, indices = probabilities[j].topk(min(3, len(chord_names)))
            probs = probs.cpu().numpy()
            indices = indices.cpu().numpy()
            
            # 提取真实标签
            filename = Path(img_path).stem.upper()
            true_label = "未知"
            for chord in chord_names:
                if chord.upper() in filename:
                    true_label = chord
                    break
            
            # 转换预测结果
            top_predictions = [(chord_names[i], p) for i, p in zip(indices, probs)]
            
            all_results.append((image, true_label, top_predictions, batch_inference_time/len(batch_tensors)))
    
    print(f"✅ 批量预测完成! 总推理时间: {total_inference_time:.4f}秒")
    print(f"📊 平均每张图像推理时间: {total_inference_time/len(image_paths)*1000:.2f}毫秒")
    
    return all_results

# ====================================================================================
# 可视化函数
# ====================================================================================

def visualize_results(images, true_labels, predictions, inference_times, chord_names, save_path='resnet50_test_results.png'):
    """可视化ResNet50预测结果"""
    n = len(images)
    if n == 0:
        print("❌ 没有有效的预测结果可视化")
        return
    
    cols = 4
    rows = (n + cols - 1) // cols
    
    plt.figure(figsize=(20, 5 * rows))
    plt.suptitle('ResNet50 - 吉他和弦分类测试结果', fontsize=24, fontweight='bold', y=0.98)
    
    correct_count = 0
    total_inference_time = sum(inference_times)
    
    for i, (img, true_label, preds, inf_time) in enumerate(zip(images, true_labels, predictions, inference_times)):
        if img is None:
            continue
            
        plt.subplot(rows, cols, i+1)
        
        # 显示图像
        plt.imshow(img)
        
        # 检查预测是否正确
        top_prediction = preds[0][0] if preds else "无预测"
        is_correct = (top_prediction.upper() == true_label.upper()) and (true_label != "未知")
        if is_correct:
            correct_count += 1
        
        # 设置标题颜色
        title_color = 'green' if is_correct else 'red' if true_label != "未知" else 'blue'
        
        plt.title(f"真实: {true_label} | 预测: {top_prediction}\n推理时间: {inf_time*1000:.1f}ms", 
                 fontsize=12, color=title_color, fontweight='bold')
        plt.axis('off')
        
        # 添加预测信息
        prediction_text = "预测概率:\n"
        for j, (chord, prob) in enumerate(preds[:3]):  # 只显示前3个
            symbol = "★ " if j == 0 else "  "
            prediction_text += f"{symbol}{chord}: {prob:.3f}\n"
        
        # 添加置信度指示
        confidence = preds[0][1] if preds else 0
        if confidence > 0.9:
            conf_color = 'darkgreen'
            conf_text = "高置信度"
        elif confidence > 0.7:
            conf_color = 'orange'
            conf_text = "中等置信度"
        else:
            conf_color = 'red'
            conf_text = "低置信度"
        
        prediction_text += f"\n{conf_text}: {confidence:.3f}"
        
        plt.text(10, img.height - 60, prediction_text, 
                 fontsize=11, 
                 bbox=dict(facecolor='white', alpha=0.9, edgecolor=conf_color, linewidth=2),
                 verticalalignment='top')
    
    # 添加统计信息
    if true_labels.count("未知") < len(true_labels):
        valid_predictions = len(true_labels) - true_labels.count("未知")
        accuracy = correct_count / valid_predictions * 100 if valid_predictions > 0 else 0
        stats_text = f"ResNet50性能统计:\n"
        stats_text += f"正确预测: {correct_count}/{valid_predictions}\n"
        stats_text += f"准确率: {accuracy:.1f}%\n"
        stats_text += f"总推理时间: {total_inference_time:.3f}s\n"
        stats_text += f"平均推理时间: {total_inference_time/n*1000:.1f}ms/张"
        
        plt.figtext(0.02, 0.02, stats_text, fontsize=12, 
                   bbox=dict(facecolor='lightblue', alpha=0.8),
                   verticalalignment='bottom')
    
    plt.tight_layout(rect=[0, 0.1, 1, 0.95])
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.show()
    print(f"📸 测试结果已保存至: {save_path}")

# ====================================================================================
# 性能分析函数
# ====================================================================================

def analyze_performance(true_labels, predictions, inference_times, chord_names):
    """分析ResNet50性能"""
    print("\n" + "="*60)
    print("📊 ResNet50性能详细分析")
    print("="*60)
    
    # 整体统计
    total_images = len(predictions)
    valid_predictions = [i for i, label in enumerate(true_labels) if label != "未知"]
    
    if valid_predictions:
        correct_predictions = 0
        confidence_scores = []
        
        for i in valid_predictions:
            true_label = true_labels[i]
            pred_label = predictions[i][0][0] if predictions[i] else "无预测"
            confidence = predictions[i][0][1] if predictions[i] else 0
            
            if pred_label.upper() == true_label.upper():
                correct_predictions += 1
            confidence_scores.append(confidence)
        
        accuracy = correct_predictions / len(valid_predictions) * 100
        avg_confidence = np.mean(confidence_scores)
        
        print(f"🎯 分类性能:")
        print(f"   正确预测: {correct_predictions}/{len(valid_predictions)}")
        print(f"   准确率: {accuracy:.2f}%")
        print(f"   平均置信度: {avg_confidence:.4f}")
        print(f"   置信度标准差: {np.std(confidence_scores):.4f}")
    
    # 推理性能
    avg_inference_time = np.mean(inference_times) * 1000  # 转换为毫秒
    total_inference_time = sum(inference_times)
    
    print(f"\n⚡ 推理性能:")
    print(f"   总推理时间: {total_inference_time:.4f}秒")
    print(f"   平均推理时间: {avg_inference_time:.2f}毫秒/张")
    print(f"   推理速度: {1/np.mean(inference_times):.1f} 张/秒")
    
    # 按和弦分析（如果有足够数据）
    chord_stats = {}
    for i, (true_label, preds) in enumerate(zip(true_labels, predictions)):
        if true_label != "未知" and preds:
            if true_label not in chord_stats:
                chord_stats[true_label] = {'correct': 0, 'total': 0, 'confidences': []}
            
            chord_stats[true_label]['total'] += 1
            if preds[0][0].upper() == true_label.upper():
                chord_stats[true_label]['correct'] += 1
            chord_stats[true_label]['confidences'].append(preds[0][1])
    
    if chord_stats:
        print(f"\n🎸 各和弦识别性能:")
        for chord, stats in chord_stats.items():
            accuracy = stats['correct'] / stats['total'] * 100
            avg_conf = np.mean(stats['confidences'])
            print(f"   {chord}: {stats['correct']}/{stats['total']} ({accuracy:.1f}%) - 平均置信度: {avg_conf:.3f}")

# ====================================================================================
# 主测试函数
# ====================================================================================

def test_resnet50_model():
    """ResNet50主测试函数"""
    print("="*80)
    print("🎸 ResNet50吉他和弦识别模型测试")
    print("="*80)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'🖥️  使用设备: {device}')
    if torch.cuda.is_available():
        print(f'🎮 GPU: {torch.cuda.get_device_name(0)}')
    
    # 加载模型
    model_path = 'resnet50_guitar_chord_complete.pth'  # 确保这是训练好的模型路径
    if not os.path.exists(model_path):
        model_path = 'best_resnet50_final.pth'  # 备用路径
        if not os.path.exists(model_path):
            print(f"❌ 未找到模型文件! 请确保以下文件之一存在:")
            print(f"   - resnet50_guitar_chord_complete.pth")
            print(f"   - best_resnet50_final.pth")
            return
    
    try:
        model, chord_names = load_model(model_path, device)
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return
    
    # 获取测试图像路径
    test_folder = 'testimg'  # 测试文件夹路径
    if not os.path.exists(test_folder):
        print(f"❌ 测试文件夹 '{test_folder}' 不存在!")
        print("请创建测试文件夹并放入测试图像")
        return
    
    # 支持多种图像格式
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    test_images = []
    for ext in image_extensions:
        test_images.extend(glob.glob(os.path.join(test_folder, ext)))
        test_images.extend(glob.glob(os.path.join(test_folder, ext.upper())))
    
    if not test_images:
        print(f"❌ 在 '{test_folder}' 文件夹中未找到测试图像!")
        print(f"支持的格式: {', '.join(image_extensions)}")
        return
    
    print(f"📁 找到 {len(test_images)} 张测试图像")
    for img in test_images[:5]:  # 显示前5个文件名
        print(f"   - {Path(img).name}")
    if len(test_images) > 5:
        print(f"   ... 以及其他 {len(test_images)-5} 张图像")
    
    # 准备数据变换
    transform = get_transforms()
    
    # 选择预测方式
    if len(test_images) > 10:
        print(f"\n🚀 图像较多，使用批量预测模式...")
        results = predict_batch(model, test_images, transform, device, chord_names, batch_size=16)
        images = [r[0] for r in results]
        true_labels = [r[1] for r in results]
        all_predictions = [r[2] for r in results]
        inference_times = [r[3] for r in results]
    else:
        print(f"\n🔍 逐个预测图像...")
        images = []
        true_labels = []
        all_predictions = []
        inference_times = []
        
        for img_path in test_images:
            print(f"正在处理: {Path(img_path).name}")
            image, true_label, predictions, inf_time = predict_image(
                model, img_path, transform, device, chord_names
            )
            
            if image is not None:
                images.append(image)
                true_labels.append(true_label)
                all_predictions.append(predictions)
                inference_times.append(inf_time)
                
                # 打印当前结果
                print(f"  真实标签: {true_label}")
                print(f"  预测结果: {predictions[0][0]} (置信度: {predictions[0][1]:.4f})")
                print(f"  推理时间: {inf_time*1000:.2f}ms")
    
    if not images:
        print("❌ 没有成功处理的图像!")
        return
    
    # 可视化所有结果
    print(f"\n🎨 生成可视化结果...")
    visualize_results(images, true_labels, all_predictions, inference_times, chord_names)
    
    # 性能分析
    analyze_performance(true_labels, all_predictions, inference_times, chord_names)
    
    print(f"\n🎉 ResNet50测试完成!")

# ====================================================================================
# 单张图像测试函数
# ====================================================================================

def test_single_image(image_path, model_path='resnet50_guitar_chord_complete.pth'):
    """测试单张图像的便捷函数"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载模型
    model, chord_names = load_model(model_path, device)
    transform = get_transforms()
    
    # 预测
    image, true_label, predictions, inf_time = predict_image(
        model, image_path, transform, device, chord_names
    )
    
    if image is not None:
        print(f"\n🎸 单张图像预测结果:")
        print(f"图像: {Path(image_path).name}")
        print(f"真实标签: {true_label}")
        print(f"推理时间: {inf_time*1000:.2f}ms")
        print(f"预测结果:")
        for i, (chord, prob) in enumerate(predictions):
            star = "★ " if i == 0 else "  "
            print(f"  {star}{chord}: {prob:.4f}")
        
        # 简单可视化
        plt.figure(figsize=(8, 6))
        plt.imshow(image)
        plt.title(f"ResNet50预测: {predictions[0][0]} (置信度: {predictions[0][1]:.3f})")
        plt.axis('off')
        plt.show()
    
    return predictions

# ====================================================================================
# 执行测试
# ====================================================================================

if __name__ == "__main__":
    test_resnet50_model()
    
    # 如果想测试单张图像，可以取消下面的注释
    # test_single_image("path/to/your/test_image.jpg")