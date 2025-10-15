import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import timm
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import os
import glob

# 设置中文字体 - 解决中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False    # 正确显示负号

# 如果上面的方法不起作用，尝试手动添加字体
try:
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
# 模型定义 (与训练代码相同)
# ====================================================================================

class ConvNeXtForGuitarChords(nn.Module):
    """ConvNeXt模型用于吉他和弦分类"""
    def __init__(self, model_name='convnext_tiny', num_classes=7, pretrained=True, freeze_features=False):
        super().__init__()
        
        self.backbone = timm.create_model(
            model_name, 
            pretrained=pretrained,
            num_classes=0,
            global_pool='avg'
        )
        
        if freeze_features:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            feature_dim = features.shape[1]
        
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        self.model_name = model_name
        self.num_classes = num_classes
    
    def forward(self, x):
        features = self.backbone(x)
        output = self.classifier(features)
        return output
    
    def unfreeze_features(self):
        for param in self.backbone.parameters():
            param.requires_grad = True

# ====================================================================================
# 数据预处理
# ====================================================================================

def get_transforms():
    """测试数据变换"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

# ====================================================================================
# 加载模型函数
# ====================================================================================

def load_model(model_path, device='cpu'):
    """加载训练好的模型"""
    checkpoint = torch.load(model_path, map_location=device)
    config = checkpoint['model_config']
    chord_names = checkpoint['chord_names']
    
    model = ConvNeXtForGuitarChords(
        model_name=config['model_name'],
        num_classes=config['num_classes'],
        pretrained=False
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, chord_names

# ====================================================================================
# 预测函数
# ====================================================================================

def predict_image(model, image_path, transform, device='cpu', chord_names=None):
    """预测单张图像"""
    # 加载并预处理图像
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    # 模型预测
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)
    
    # 获取预测结果
    probs, indices = probabilities.topk(3)  # 获取前三名预测结果
    probs = probs.squeeze().cpu().numpy()
    indices = indices.squeeze().cpu().numpy()
    
    # 从文件名提取真实标签
    true_label = Path(image_path).stem.upper()
    true_label = true_label[0]
    
    # 将索引转换为和弦名称
    if chord_names:
        top_predictions = [(chord_names[i], p) for i, p in zip(indices, probs)]
    else:
        top_predictions = [(f"Chord_{i}", p) for i, p in zip(indices, probs)]
    
    return image, true_label, top_predictions

# ====================================================================================
# 可视化函数
# ====================================================================================

def visualize_results(images, true_labels, predictions, chord_names, save_path='test_results.png'):
    """可视化预测结果"""
    n = len(images)
    cols = 4
    rows = (n + cols - 1) // cols
    
    plt.figure(figsize=(18, 4 * rows))
    plt.suptitle('吉他和弦分类测试结果', fontsize=20, y=0.99)
    
    for i, (img, true_label, preds) in enumerate(zip(images, true_labels, predictions)):
        plt.subplot(rows, cols, i+1)
        
        # 显示图像
        plt.imshow(img)
        plt.title(f"真实标签: {true_label}", fontsize=14)
        plt.axis('off')
        
        # 添加预测信息
        prediction_text = "预测结果:\n"
        for chord, prob in preds:
            prediction_text += f"{chord}: {prob:.4f}\n"
        
        # 高亮显示最可能的预测
        top_chord = preds[0][0]
        if top_chord == true_label:
            color = 'green'
        else:
            color = 'red'
        
        plt.text(10, 250, prediction_text, 
                 fontsize=12, 
                 bbox=dict(facecolor='white', alpha=0.8),
                 color=color)
    
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"测试结果已保存至: {save_path}")

def analyze_performance(true_labels, predictions, chord_names):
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

def test_model():
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 加载模型
    model_path = 'convnext_guitar_chord_final.pth'  # 确保这是训练好的模型路径
    model, chord_names = load_model(model_path, device)
    print(f"加载模型成功! 和弦类别: {chord_names}")
    
    # 获取测试图像路径
    test_folder = 'testimg'  # 测试文件夹路径
    test_images = glob.glob(os.path.join(test_folder, '*.jpg')) + \
                 glob.glob(os.path.join(test_folder, '*.jpeg')) + \
                 glob.glob(os.path.join(test_folder, '*.png'))
    
    if not test_images:
        print(f"在 {test_folder} 文件夹中未找到测试图像!")
        return
    
    print(f"找到 {len(test_images)} 张测试图像")
    
    # 准备数据变换
    transform = get_transforms()
    
    # 存储结果
    images = []
    true_labels = []
    all_predictions = []
    
    # 对每张图像进行预测
    for img_path in test_images:
        image, true_label, predictions = predict_image(model, img_path, transform, device, chord_names)
        images.append(image)
        true_labels.append(true_label)
        all_predictions.append(predictions)
        
        # 打印当前结果
        print(f"\n图像: {Path(img_path).name}")
        print(f"真实标签: {true_label}")
        print("预测结果:")
        for chord, prob in predictions:
            print(f"  {chord}: {prob:.4f}")
    
    # 可视化所有结果
    visualize_results(images, true_labels, all_predictions, chord_names)
    analyze_performance(true_labels, all_predictions, chord_names)

# ====================================================================================
# 执行测试
# ====================================================================================

if __name__ == "__main__":
    test_model()