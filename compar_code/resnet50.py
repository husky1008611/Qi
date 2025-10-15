import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
import time
import pandas as pd

# ====================================================================================
# ResNet50模型定义
# ====================================================================================

class ResNet50ForGuitarChords(nn.Module):
    """
    ResNet50模型用于吉他和弦分类
    支持预训练和自定义分类头
    """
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
    
    def get_feature_maps(self, x):
        """获取中间特征图用于可视化"""
        features = []
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        features.append(x)
        
        x = self.backbone.maxpool(x)
        x = self.backbone.layer1(x)
        features.append(x)
        
        x = self.backbone.layer2(x)
        features.append(x)
        
        x = self.backbone.layer3(x)
        features.append(x)
        
        x = self.backbone.layer4(x)
        features.append(x)
        
        return features

# ====================================================================================
# 数据集类定义
# ====================================================================================

class GuitarChordDataset(Dataset):
    """
    吉他和弦数据集类
    支持多种数据增强策略
    """
    def __init__(self, image_paths, labels, transform=None, chord_names=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.chord_names = chord_names or [f"Chord_{i}" for i in range(7)]
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # 加载图像
        image_path = self.image_paths[idx]
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            # 返回一个默认图像
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        label = self.labels[idx]
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ====================================================================================
# 数据增强策略
# ====================================================================================

def get_transforms(phase='train', input_size=224, augmentation_level='medium'):
    """
    获取数据变换，支持不同级别的数据增强
    """
    if phase == 'train':
        if augmentation_level == 'light':
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop(input_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        elif augmentation_level == 'medium':
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop(input_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225])
            ])
        elif augmentation_level == 'strong':
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop(input_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.15),
                transforms.RandomGrayscale(p=0.1),
                transforms.RandomPerspective(distortion_scale=0.2, p=0.3),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.1, scale=(0.02, 0.33))
            ])
    else:
        return transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])

# ====================================================================================
# ResNet50训练器类
# ====================================================================================

class ResNet50Trainer:
    """
    ResNet50训练器
    支持两阶段训练和详细的性能分析
    """
    def __init__(self, model, device, chord_names=None):
        self.model = model.to(device)
        self.device = device
        self.chord_names = chord_names or [f"Chord_{i}" for i in range(7)]
        
        # 训练历史
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.learning_rates = []
        
        # 时间记录
        self.epoch_times = []
        self.start_time = None
    
    def train_epoch(self, train_loader, optimizer, criterion, epoch):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        epoch_start = time.time()
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # 前向传播
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪（可选）
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # 进度显示
            if batch_idx % 20 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f'Epoch {epoch+1} Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}, '
                      f'Acc: {100.*correct/total:.2f}%, '
                      f'LR: {current_lr:.6f}')
        
        epoch_time = time.time() - epoch_start
        self.epoch_times.append(epoch_time)
        
        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100. * correct / total
        return epoch_loss, epoch_acc
    
    def validate(self, val_loader, criterion):
        """验证"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100. * correct / total
        return epoch_loss, epoch_acc
    
    def train(self, train_loader, val_loader, num_epochs=50, lr=1e-3, 
              freeze_epochs=10, patience=10, scheduler_type='cosine'):
        """
        两阶段训练
        1. 冻结特征提取器训练分类头
        2. 端到端微调
        """
        self.start_time = time.time()
        
        # 第一阶段：冻结特征提取器
        print("=" * 80)
        print("🚀 阶段1: 冻结ResNet50特征提取器，训练分类头")
        print("=" * 80)
        
        # 优化器和损失函数
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr, weight_decay=0.01
        )
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # 学习率调度器
        if scheduler_type == 'cosine':
            scheduler = CosineAnnealingLR(optimizer, T_max=freeze_epochs)
        else:
            scheduler = StepLR(optimizer, step_size=freeze_epochs//3, gamma=0.1)
        
        best_val_acc = 0
        patience_counter = 0
        
        for epoch in range(freeze_epochs):
            print(f'\nEpoch {epoch+1}/{freeze_epochs}')
            print('-' * 60)
            
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion, epoch)
            val_loss, val_acc = self.validate(val_loader, criterion)
            
            # 学习率调度
            scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            
            # 记录历史
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)
            self.learning_rates.append(current_lr)
            
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            print(f'Learning Rate: {current_lr:.6f}')
            print(f'Epoch Time: {self.epoch_times[-1]:.2f}s')
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'best_resnet50_stage1.pth')
                patience_counter = 0
                print(f'✅ 新的最佳模型已保存! 验证准确率: {val_acc:.2f}%')
            else:
                patience_counter += 1
            
            if patience_counter >= patience//2:
                print(f'Early stopping after {epoch+1} epochs')
                break
        
        # 第二阶段：端到端微调
        print("\n" + "=" * 80)
        print("🔥 阶段2: 端到端微调整个ResNet50")
        print("=" * 80)
        
        # 解冻特征提取器
        self.model.unfreeze_features()
        
        # 重新设置优化器（更小的学习率）
        optimizer = torch.optim.AdamW([
            {'params': self.model.backbone.fc.parameters(), 'lr': lr/5},  # 分类头
            {'params': list(self.model.backbone.parameters())[:-6], 'lr': lr/20}  # backbone
        ], weight_decay=0.01)
        
        # 新的学习率调度器
        remaining_epochs = num_epochs - freeze_epochs
        if scheduler_type == 'cosine':
            scheduler = CosineAnnealingLR(optimizer, T_max=remaining_epochs)
        else:
            scheduler = StepLR(optimizer, step_size=remaining_epochs//3, gamma=0.1)
        
        patience_counter = 0
        
        for epoch in range(freeze_epochs, num_epochs):
            print(f'\nEpoch {epoch+1}/{num_epochs}')
            print('-' * 60)
            
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion, epoch)
            val_loss, val_acc = self.validate(val_loader, criterion)
            
            # 学习率调度
            scheduler.step()
            current_lrs = [group['lr'] for group in optimizer.param_groups]
            
            # 记录历史
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)
            self.learning_rates.append(current_lrs[0])  # 记录主要学习率
            
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            print(f'Learning Rates: Classifier={current_lrs[0]:.6f}, Backbone={current_lrs[1]:.6f}')
            print(f'Epoch Time: {self.epoch_times[-1]:.2f}s')
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'best_resnet50_final.pth')
                patience_counter = 0
                print(f'✅ 新的最佳模型已保存! 验证准确率: {val_acc:.2f}%')
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f'Early stopping after {epoch+1} epochs')
                break
        
        total_time = time.time() - self.start_time
        print(f'\n🎉 训练完成! 总时间: {total_time/3600:.2f}小时')
        print(f'最佳验证准确率: {best_val_acc:.2f}%')
        return best_val_acc
    
    def evaluate(self, test_loader, save_results=True):
        """详细评估"""
        print("\n" + "=" * 80)
        print("📊 ResNet50详细评估")
        print("=" * 80)
        
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        inference_times = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                
                # 测量推理时间
                start_time = time.time()
                outputs = self.model(images)
                inference_time = time.time() - start_time
                inference_times.append(inference_time / images.size(0))  # 每张图片的时间
                
                probs = F.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # 计算准确率
        accuracy = 100 * sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
        avg_inference_time = np.mean(inference_times) * 1000  # 转换为毫秒
        
        print(f"测试准确率: {accuracy:.2f}%")
        print(f"平均推理时间: {avg_inference_time:.2f}ms/image")
        
        # 分类报告
        print("\n详细分类报告:")
        print("=" * 60)
        report = classification_report(all_labels, all_preds, 
                                     target_names=self.chord_names,
                                     digits=4)
        print(report)
        
        # 混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)
        self.plot_confusion_matrix(cm)
        
        # 置信度分析
        self.analyze_predictions(all_probs, all_labels, all_preds)
        
        if save_results:
            # 保存详细结果
            results = {
                'test_accuracy': accuracy,
                'inference_time_ms': avg_inference_time,
                'predictions': all_preds,
                'labels': all_labels,
                'probabilities': all_probs,
                'classification_report': classification_report(all_labels, all_preds, 
                                                              target_names=self.chord_names,
                                                              output_dict=True)
            }
            torch.save(results, 'resnet50_test_results.pth')
        
        return accuracy, all_preds, all_labels
    
    def plot_confusion_matrix(self, cm):
        """绘制混淆矩阵"""
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.chord_names,
                   yticklabels=self.chord_names,
                   cbar_kws={'label': '样本数量'})
        plt.title('ResNet50 - 吉他和弦识别混淆矩阵', fontsize=16, fontweight='bold')
        plt.ylabel('真实标签', fontsize=12)
        plt.xlabel('预测标签', fontsize=12)
        plt.tight_layout()
        plt.savefig('resnet50_confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 分析混淆模式
        print("\n混淆分析:")
        total_samples = cm.sum()
        correct_samples = np.trace(cm)
        print(f"正确预测: {correct_samples}/{total_samples}")
        
        # 找出最容易混淆的类别对
        off_diagonal = cm.copy()
        np.fill_diagonal(off_diagonal, 0)
        if off_diagonal.max() > 0:
            max_confusion_idx = np.unravel_index(off_diagonal.argmax(), off_diagonal.shape)
            true_chord = self.chord_names[max_confusion_idx[0]]
            pred_chord = self.chord_names[max_confusion_idx[1]]
            confusion_count = off_diagonal[max_confusion_idx]
            print(f"最大混淆: {true_chord} → {pred_chord} ({confusion_count}次)")
    
    def analyze_predictions(self, all_probs, all_labels, all_preds):
        """分析预测结果"""
        print("\n📈 预测分析:")
        print("-" * 40)
        
        all_probs = np.array(all_probs)
        
        # 置信度统计
        confidences = np.max(all_probs, axis=1)
        print(f"平均置信度: {confidences.mean():.4f}")
        print(f"置信度标准差: {confidences.std():.4f}")
        print(f"最低置信度: {confidences.min():.4f}")
        print(f"最高置信度: {confidences.max():.4f}")
        
        # 正确vs错误预测的置信度
        correct_mask = np.array(all_preds) == np.array(all_labels)
        if not correct_mask.all():
            print(f"正确预测平均置信度: {confidences[correct_mask].mean():.4f}")
            print(f"错误预测平均置信度: {confidences[~correct_mask].mean():.4f}")
    
    def plot_training_history(self):
        """绘制训练历史"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # 损失曲线
        ax1.plot(epochs, self.train_losses, 'b-', label='训练损失', linewidth=2)
        ax1.plot(epochs, self.val_losses, 'r-', label='验证损失', linewidth=2)
        ax1.set_title('ResNet50损失曲线', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 准确率曲线
        ax2.plot(epochs, self.train_accs, 'b-', label='训练准确率', linewidth=2)
        ax2.plot(epochs, self.val_accs, 'r-', label='验证准确率', linewidth=2)
        ax2.set_title('ResNet50准确率曲线', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 学习率曲线
        ax3.plot(epochs, self.learning_rates, 'g-', linewidth=2)
        ax3.set_title('学习率变化', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)
        
        # 训练时间分析
        ax4.plot(epochs, self.epoch_times, 'purple', linewidth=2)
        ax4.set_title('每轮训练时间', fontsize=14, fontweight='bold')
        ax4.set_xlabel('Epoch')
        ax4.set_ylabel('Time (seconds)')
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('resnet50_training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 打印训练统计
        print(f"\n训练统计:")
        print(f"总训练轮数: {len(epochs)}")
        print(f"平均每轮时间: {np.mean(self.epoch_times):.2f}秒")
        print(f"总训练时间: {sum(self.epoch_times)/3600:.2f}小时")

# ====================================================================================
# 数据加载辅助函数
# ====================================================================================

def load_data(data_dir, test_split=0.2, val_split=0.1):
    """加载数据并划分数据集"""
    from sklearn.model_selection import train_test_split
    
    data_dir = Path(data_dir)
    image_paths = []
    labels = []
    chord_names = []
    
    # 遍历每个和弦文件夹
    for chord_idx, chord_folder in enumerate(sorted(data_dir.iterdir())):
        if chord_folder.is_dir():
            chord_names.append(chord_folder.name)
            for img_path in chord_folder.glob('*.jpg'):
                image_paths.append(str(img_path))
                labels.append(chord_idx)
    
    # 划分数据集
    X_temp, X_test, y_temp, y_test = train_test_split(
        image_paths, labels, test_size=test_split, stratify=labels, random_state=42
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_split/(1-test_split), stratify=y_temp, random_state=42
    )
    
    print(f"ResNet50数据划分:")
    print(f"训练集: {len(X_train)} 张")
    print(f"验证集: {len(X_val)} 张") 
    print(f"测试集: {len(X_test)} 张")
    print(f"和弦类别: {chord_names}")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), chord_names

# ====================================================================================
# 性能对比分析工具
# ====================================================================================

def compare_with_other_methods(resnet_results, convnext_results=None, mlp_3d_results=None):
    """与其他方法进行对比分析"""
    print("\n" + "=" * 80)
    print("🔄 方法对比分析")
    print("=" * 80)
    
    comparison_data = []
    
    # ResNet50结果
    comparison_data.append({
        'Method': 'ResNet50',
        'Test_Acc': f"{resnet_results['test_accuracy']:.2f}%",
        'Inference_Time': f"{resnet_results['inference_time_ms']:.2f}ms",
        'Parameters': '~25M',
        'Architecture': 'CNN (Classic)',
        'Year': '2015'
    })
    
    # 添加其他方法的结果（如果提供）
    if convnext_results:
        comparison_data.append({
            'Method': 'ConvNeXt-Tiny',
            'Test_Acc': f"{convnext_results.get('test_accuracy', 'N/A')}",
            'Inference_Time': f"{convnext_results.get('inference_time_ms', 'N/A')}",
            'Parameters': '~28M',
            'Architecture': 'CNN (Modern)',
            'Year': '2022'
        })
    
    # 创建对比表
    df = pd.DataFrame(comparison_data)
    print(df.to_string(index=False))
    
    return df

# ====================================================================================
# 主函数
# ====================================================================================

def main():
    """ResNet50主训练流程"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    print(f'CUDA可用: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}GB')
    
    # 数据路径（请修改为你的数据路径）
    data_dir = "data/dataset"
    
    # 加载数据
    (X_train, y_train), (X_val, y_val), (X_test, y_test), chord_names = load_data(data_dir)
    
    # 创建数据集 - 使用中等程度的数据增强
    train_dataset = GuitarChordDataset(X_train, y_train, 
                                     transform=get_transforms('train', augmentation_level='medium'),
                                     chord_names=chord_names)
    val_dataset = GuitarChordDataset(X_val, y_val,
                                   transform=get_transforms('val'),
                                   chord_names=chord_names)
    test_dataset = GuitarChordDataset(X_test, y_test,
                                    transform=get_transforms('test'),
                                    chord_names=chord_names)
    
    # 创建数据加载器
    batch_size = 32  # 根据GPU内存调整
    num_workers = 4  # 根据CPU核心数调整
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                            shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                          shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=num_workers, pin_memory=True)
    
    # 创建ResNet50模型
    model = ResNet50ForGuitarChords(
        num_classes=len(chord_names),
        pretrained=True,
        freeze_features=True,  # 初期冻结特征提取器
        dropout_rate=0.3
    )
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nResNet50模型信息:")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    print(f"冻结参数: {total_params - trainable_params:,}")
    
    # 创建训练器
    trainer = ResNet50Trainer(model, device, chord_names)
    
    # 开始训练
    print(f"\n🚀 开始ResNet50训练")
    print(f"批次大小: {batch_size}")
    print(f"数据增强: medium")
    print(f"优化器: AdamW")
    print(f"学习率调度: CosineAnnealing")
    
    best_val_acc = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=50,
        lr=1e-3,
        freeze_epochs=15,  # ResNet50可能需要更多的冻结训练
        patience=12,
        scheduler_type='cosine'
    )
    
    # 加载最佳模型进行测试
    model.load_state_dict(torch.load('best_resnet50_final.pth'))
    
    # 详细评估
    test_acc, preds, labels = trainer.evaluate(test_loader)
    print(f"\n🎯 ResNet50最终测试准确率: {test_acc:.2f}%")
    
    # 绘制训练历史
    trainer.plot_training_history()
    
    # 保存完整模型和结果
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'num_classes': model.num_classes,
            'dropout_rate': model.dropout_rate
        },
        'chord_names': chord_names,
        'test_accuracy': test_acc,
        'training_history': {
            'train_losses': trainer.train_losses,
            'val_losses': trainer.val_losses,
            'train_accs': trainer.train_accs,
            'val_accs': trainer.val_accs,
            'learning_rates': trainer.learning_rates
        }
    }, 'resnet50_guitar_chord_complete.pth')
    
    print("✅ ResNet50训练完成！模型已保存到 resnet50_guitar_chord_complete.pth")
    
    # 性能总结
    print(f"\n📊 ResNet50性能总结:")
    print(f"验证准确率: {best_val_acc:.2f}%")
    print(f"测试准确率: {test_acc:.2f}%")
    print(f"总训练时间: {sum(trainer.epoch_times)/3600:.2f}小时")
    print(f"模型大小: ~100MB")

if __name__ == "__main__":
    main()

# ====================================================================================
# 单张图像推理示例
# ====================================================================================

def predict_single_image(model_path, image_path, chord_names):
    """
    ResNet50单张图像预测示例
    """
    # 加载模型
    checkpoint = torch.load(model_path, map_location='cpu')
    config = checkpoint['model_config']
    
    model = ResNet50ForGuitarChords(
        num_classes=config['num_classes'],
        dropout_rate=config['dropout_rate'],
        pretrained=False
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    # 预处理
    transform = get_transforms('test')
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0)
    
    # 预测
    with torch.no_grad():
        start_time = time.time()
        output = model(input_tensor)
        inference_time = time.time() - start_time
        
        probabilities = F.softmax(output, dim=1)
        predicted_class = output.argmax(1).item()
        confidence = probabilities[0][predicted_class].item()
    
    predicted_chord = chord_names[predicted_class]
    
    print(f"ResNet50预测结果:")
    print(f"预测和弦: {predicted_chord}")
    print(f"置信度: {confidence:.4f}")
    print(f"推理时间: {inference_time*1000:.2f}ms")
    
    return predicted_chord, confidence, inference_time

# 使用示例:
# predicted_chord, confidence, inference_time = predict_single_image(
#     "resnet50_guitar_chord_complete.pth", 
#     "test_image.jpg", 
#     chord_names
# )