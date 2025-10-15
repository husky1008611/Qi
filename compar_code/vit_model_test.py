import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import os
import glob
import time

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ====================================================================================
# ViT模型定义（与训练代码相同的核心组件）
# ====================================================================================

class PatchEmbedding(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)
        
    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim=768, n_heads=12, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        return x

class MLP(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, dropout=0.1):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4
        
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim=768, n_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, n_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = MLP(embed_dim, mlp_hidden_dim, dropout=dropout)
        
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class VisionTransformerForGuitarChords(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=7,
                 embed_dim=768, depth=12, n_heads=12, mlp_ratio=4.0, 
                 dropout=0.1, drop_path_rate=0.0):
        super().__init__()
        
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.n_patches
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)
        
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim, 
                n_heads=n_heads, 
                mlp_ratio=mlp_ratio,
                dropout=dropout
            )
            for i in range(depth)
        ])
        
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )
    
    def forward(self, x):
        B = x.shape[0]
        x = self.patch_embed(x)
        
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_dropout(x)
        
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        cls_token_final = x[:, 0]
        x = self.head(cls_token_final)
        return x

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

def load_vit_model(model_path, device='cpu'):
    """加载训练好的ViT模型"""
    print(f"🔄 正在从 {model_path} 加载Vision Transformer模型...")
    
    try:
        checkpoint = torch.load(model_path, map_location=device)
        
        if 'model_config' in checkpoint:
            config = checkpoint['model_config']
            chord_names = checkpoint['chord_names']
            
            # ViT模型配置
            vit_configs = {
                'tiny': {'embed_dim': 192, 'depth': 12, 'n_heads': 3},
                'small': {'embed_dim': 384, 'depth': 12, 'n_heads': 6},
                'base': {'embed_dim': 768, 'depth': 12, 'n_heads': 12}
            }
            
            variant = config.get('variant', 'small')
            vit_config = vit_configs[variant]
            
            model = VisionTransformerForGuitarChords(
                num_classes=config['num_classes'],
                embed_dim=vit_config['embed_dim'],
                depth=vit_config['depth'],
                n_heads=vit_config['n_heads']
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            
            print(f"✅ 加载ViT-{variant.title()}模型成功!")
            print(f"模型配置: {config}")
            
        else:
            print("⚠️  检测到简化保存格式，使用默认ViT-Small配置...")
            model = VisionTransformerForGuitarChords(
                num_classes=7,
                embed_dim=384,
                depth=12,
                n_heads=6
            )
            model.load_state_dict(checkpoint)
            chord_names = ['C', 'D', 'E', 'F', 'G', 'A', 'B']
            print("使用默认和弦名称: ", chord_names)
    
    except Exception as e:
        print(f"❌ 加载模型失败: {e}")
        raise e
    
    model.to(device)
    model.eval()
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    print(f"📊 Vision Transformer模型信息:")
    print(f"   嵌入维度: {model.embed_dim}")
    print(f"   深度: {model.depth}")
    print(f"   总参数量: {total_params:,}")
    print(f"   和弦类别: {chord_names}")
    
    return model, chord_names

# ====================================================================================
# 预测函数
# ====================================================================================

def predict_image(model, image_path, transform, device='cpu', chord_names=None):
    """预测单张图像"""
    try:
        image = Image.open(image_path).convert('RGB')
        original_image = image.copy()
    except Exception as e:
        print(f"❌ 无法加载图像 {image_path}: {e}")
        return None, None, None, None
    
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    start_time = time.time()
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)
    inference_time = time.time() - start_time
    
    probs, indices = probabilities.topk(min(3, len(chord_names)))
    probs = probs.squeeze().cpu().numpy()
    indices = indices.squeeze().cpu().numpy()
    
    if probs.ndim == 0:
        probs = np.array([probs])
        indices = np.array([indices])
    
    # 从文件名提取真实标签
    filename = Path(image_path).stem.upper()
    true_label = "未知"
    for chord in chord_names:
        if chord.upper() in filename:
            true_label = chord
            break
    
    if chord_names:
        top_predictions = [(chord_names[i], p) for i, p in zip(indices, probs)]
    else:
        top_predictions = [(f"Chord_{i}", p) for i, p in zip(indices, probs)]
    
    return original_image, true_label, top_predictions, inference_time

# ====================================================================================
# 可视化函数
# ====================================================================================

def visualize_vit_results(images, true_labels, predictions, inference_times, chord_names, save_path='vit_test_results.png'):
    """可视化ViT预测结果"""
    n = len(images)
    if n == 0:
        print("❌ 没有有效的预测结果可视化")
        return
    
    cols = 4
    rows = (n + cols - 1) // cols
    
    plt.figure(figsize=(20, 5 * rows))
    plt.suptitle('Vision Transformer - 吉他和弦分类测试结果', fontsize=24, fontweight='bold', y=0.98)
    
    correct_count = 0
    total_inference_time = sum(inference_times)
    
    for i, (img, true_label, preds, inf_time) in enumerate(zip(images, true_labels, predictions, inference_times)):
        if img is None:
            continue
            
        plt.subplot(rows, cols, i+1)
        plt.imshow(img)
        
        top_prediction = preds[0][0] if preds else "无预测"
        is_correct = (top_prediction.upper() == true_label.upper()) and (true_label != "未知")
        if is_correct:
            correct_count += 1
        
        title_color = 'green' if is_correct else 'red' if true_label != "未知" else 'blue'
        
        plt.title(f"真实: {true_label} | 预测: {top_prediction}\n推理时间: {inf_time*1000:.1f}ms", 
                 fontsize=12, color=title_color, fontweight='bold')
        plt.axis('off')
        
        # 预测信息
        prediction_text = "ViT预测概率:\n"
        for j, (chord, prob) in enumerate(preds[:3]):
            symbol = "★ " if j == 0 else "  "
            prediction_text += f"{symbol}{chord}: {prob:.3f}\n"
        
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
    
    # 统计信息
    if true_labels.count("未知") < len(true_labels):
        valid_predictions = len(true_labels) - true_labels.count("未知")
        accuracy = correct_count / valid_predictions * 100 if valid_predictions > 0 else 0
        stats_text = f"Vision Transformer性能统计:\n"
        stats_text += f"正确预测: {correct_count}/{valid_predictions}\n"
        stats_text += f"准确率: {accuracy:.1f}%\n"
        stats_text += f"总推理时间: {total_inference_time:.3f}s\n"
        stats_text += f"平均推理时间: {total_inference_time/n*1000:.1f}ms/张"
        
        plt.figtext(0.02, 0.02, stats_text, fontsize=12, 
                   bbox=dict(facecolor='lightcyan', alpha=0.8),
                   verticalalignment='bottom')
    
    plt.tight_layout(rect=[0, 0.1, 1, 0.95])
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    plt.show()
    print(f"📸 ViT测试结果已保存至: {save_path}")

# ====================================================================================
# 主测试函数
# ====================================================================================

def test_vit_model():
    """ViT主测试函数"""
    print("="*80)
    print("🎸 Vision Transformer吉他和弦识别模型测试")
    print("="*80)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'🖥️  使用设备: {device}')
    if torch.cuda.is_available():
        print(f'🎮 GPU: {torch.cuda.get_device_name(0)}')
    
    # 加载模型
    model_path = 'vit_result/vit_session_20250820_100213/model_checkpoints/latest_checkpoint.pth'
    if not os.path.exists(model_path):
        model_path = 'vit_result/vit_session_20250820_100213/model_checkpoints/latest_checkpoint.pth'
        if not os.path.exists(model_path):
            print(f"❌ 未找到模型文件! 请确保以下文件之一存在:")
            print(f"   - vit_guitar_chord_complete.pth")
            print(f"   - best_vit.pth")
            return
    
    try:
        model, chord_names = load_vit_model(model_path, device)
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return
    
    # 获取测试图像
    test_folder = 'testimg'
    if not os.path.exists(test_folder):
        print(f"❌ 测试文件夹 '{test_folder}' 不存在!")
        return
    
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    test_images = []
    for ext in image_extensions:
        test_images.extend(glob.glob(os.path.join(test_folder, ext)))
        test_images.extend(glob.glob(os.path.join(test_folder, ext.upper())))
    
    if not test_images:
        print(f"❌ 在 '{test_folder}' 文件夹中未找到测试图像!")
        return
    
    print(f"📁 找到 {len(test_images)} 张测试图像")
    
    transform = get_transforms()
    
    # 预测图像
    images = []
    true_labels = []
    all_predictions = []
    inference_times = []
    
    print(f"\n🔍 开始ViT预测...")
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
            
            print(f"  真实标签: {true_label}")
            print(f"  ViT预测: {predictions[0][0]} (置信度: {predictions[0][1]:.4f})")
            print(f"  推理时间: {inf_time*1000:.2f}ms")
    
    if not images:
        print("❌ 没有成功处理的图像!")
        return
    
    # 可视化结果
    print(f"\n🎨 生成ViT可视化结果...")
    visualize_vit_results(images, true_labels, all_predictions, inference_times, chord_names)
    
    # 性能总结
    correct_count = 0
    valid_count = 0
    for true_label, preds in zip(true_labels, all_predictions):
        if true_label != "未知" and preds:
            valid_count += 1
            if preds[0][0].upper() == true_label.upper():
                correct_count += 1
    
    if valid_count > 0:
        accuracy = correct_count / valid_count * 100
        avg_inference_time = np.mean(inference_times) * 1000
        
        print(f"\n📊 Vision Transformer性能总结:")
        print(f"   测试准确率: {accuracy:.2f}% ({correct_count}/{valid_count})")
        print(f"   平均推理时间: {avg_inference_time:.2f}ms/张")
        print(f"   推理速度: {1/np.mean(inference_times):.1f} 张/秒")
    
    print(f"\n🎉 ViT测试完成!")

# ====================================================================================
# 单张图像测试函数
# ====================================================================================

def test_single_image_vit(image_path, model_path='vit_guitar_chord_complete.pth'):
    """测试单张图像的便捷函数"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model, chord_names = load_vit_model(model_path, device)
    transform = get_transforms()
    
    image, true_label, predictions, inf_time = predict_image(
        model, image_path, transform, device, chord_names
    )
    
    if image is not None:
        print(f"\n🎸 ViT单张图像预测结果:")
        print(f"图像: {Path(image_path).name}")
        print(f"真实标签: {true_label}")
        print(f"推理时间: {inf_time*1000:.2f}ms")
        print(f"预测结果:")
        for i, (chord, prob) in enumerate(predictions):
            star = "★ " if i == 0 else "  "
            print(f"  {star}{chord}: {prob:.4f}")
        
        plt.figure(figsize=(8, 6))
        plt.imshow(image)
        plt.title(f"ViT预测: {predictions[0][0]} (置信度: {predictions[0][1]:.3f})")
        plt.axis('off')
        plt.show()
    
    return predictions

# ====================================================================================
# 执行测试
# ====================================================================================

if __name__ == "__main__":
    test_vit_model()