import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
import timm
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from torch.optim.lr_scheduler import CosineAnnealingLR
# import wandb  # 可选：用于实验跟踪

# ====================================================================================
# ConvNeXt模型定义 (基于timm库，也可以从scratch实现)
# ====================================================================================

class ConvNeXtForGuitarChords(nn.Module):
    """
    ConvNeXt模型用于吉他和弦分类
    支持不同的ConvNeXt变体：tiny, small, base
    """
    def __init__(self, model_name='convnext_tiny', num_classes=7, pretrained=True, freeze_features=False):
        super().__init__()
        
        # 加载预训练的ConvNeXt模型
        self.backbone = timm.create_model(
            model_name, 
            pretrained=pretrained,
            num_classes=0,  # 移除分类头
            global_pool='avg'
        )
        
        # 冻结特征提取器（可选，用于初期快速训练）
        if freeze_features:
            for param in self.backbone.parameters():
                param.requires_grad = False
        
        # 获取特征维度
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            features = self.backbone(dummy_input)
            feature_dim = features.shape[1]
        
        # 自定义分类头
        self.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
        # 存储配置
        self.model_name = model_name
        self.num_classes = num_classes
    
    def forward(self, x):
        # 特征提取
        features = self.backbone(x)
        # 分类
        output = self.classifier(features)
        return output
    
    def unfreeze_features(self):
        """解冻特征提取器，用于端到端微调"""
        for param in self.backbone.parameters():
            param.requires_grad = True

# ====================================================================================
# 数据集类定义
# ====================================================================================

class GuitarChordDataset(Dataset):
    """
    吉他和弦数据集类
    支持数据增强和标准化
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
        image = Image.open(image_path).convert('RGB')
        label = self.labels[idx]
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ====================================================================================
# 数据增强和预处理
# ====================================================================================

def get_transforms(phase='train', input_size=224):
    """
    获取数据变换
    ConvNeXt通常使用224x224输入
    """
    if phase == 'train':
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(input_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])  # ImageNet标准化
        ])
    else:
        return transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])

# ====================================================================================
# 训练器类
# ====================================================================================

class ConvNeXtTrainer:
    """
    ConvNeXt训练器
    支持两阶段训练：冻结特征+端到端微调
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
    
    def train_epoch(self, train_loader, optimizer, criterion):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # 前向传播
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 统计
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # 进度显示
            if batch_idx % 20 == 0:
                print(f'Batch {batch_idx}/{len(train_loader)}, '
                      f'Loss: {loss.item():.4f}, '
                      f'Acc: {100.*correct/total:.2f}%')
        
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
              freeze_epochs=10, patience=7):
        """
        两阶段训练
        1. 冻结特征提取器训练分类头
        2. 端到端微调
        """
        # 第一阶段：冻结特征提取器
        print("=" * 60)
        print("阶段1: 冻结特征提取器，训练分类头")
        print("=" * 60)
        
        # 优化器和调度器
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr, weight_decay=0.01
        )
        criterion = nn.CrossEntropyLoss()
        
        best_val_acc = 0
        patience_counter = 0
        
        for epoch in range(freeze_epochs):
            print(f'\nEpoch {epoch+1}/{freeze_epochs}')
            print('-' * 40)
            
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion)
            val_loss, val_acc = self.validate(val_loader, criterion)
            
            # 记录历史
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)
            
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'best_convnext_stage1.pth')
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f'Early stopping after {epoch+1} epochs')
                break
        
        # 第二阶段：端到端微调
        print("\n" + "=" * 60)
        print("阶段2: 端到端微调")
        print("=" * 60)
        
        # 解冻特征提取器
        self.model.unfreeze_features()
        
        # 重新设置优化器（更小的学习率）
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr/10,  # 更小的学习率
            weight_decay=0.01
        )
        scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs-freeze_epochs)
        
        patience_counter = 0
        
        for epoch in range(freeze_epochs, num_epochs):
            print(f'\nEpoch {epoch+1}/{num_epochs}')
            print('-' * 40)
            
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion)
            val_loss, val_acc = self.validate(val_loader, criterion)
            
            # 学习率调度
            scheduler.step()
            
            # 记录历史
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)
            
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            print(f'Learning Rate: {scheduler.get_last_lr()[0]:.6f}')
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'best_convnext_final.pth')
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f'Early stopping after {epoch+1} epochs')
                break
        
        print(f'\n训练完成! 最佳验证准确率: {best_val_acc:.2f}%')
        return best_val_acc
    
    def evaluate(self, test_loader):
        """详细评估"""
        self.model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                outputs = self.model(images)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
        
        # 计算准确率
        accuracy = 100 * sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
        
        # 分类报告
        print("\n详细分类报告:")
        print("=" * 60)
        report = classification_report(all_labels, all_preds, 
                                     target_names=self.chord_names,
                                     digits=4)
        print(report)
        
        # 混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.chord_names,
                   yticklabels=self.chord_names)
        plt.title('ConvNeXt - 吉他和弦识别混淆矩阵')
        plt.ylabel('真实标签')
        plt.xlabel('预测标签')
        plt.tight_layout()
        plt.savefig('convnext_confusion_matrix.png', dpi=300)
        plt.show()
        
        return accuracy, all_preds, all_labels
    
    def plot_training_history(self):
        """绘制训练历史"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # 损失曲线
        ax1.plot(self.train_losses, label='训练损失', color='blue')
        ax1.plot(self.val_losses, label='验证损失', color='red')
        ax1.set_title('ConvNeXt训练损失')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # 准确率曲线
        ax2.plot(self.train_accs, label='训练准确率', color='blue')
        ax2.plot(self.val_accs, label='验证准确率', color='red')
        ax2.set_title('ConvNeXt训练准确率')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('convnext_training_history.png', dpi=300)
        plt.show()

# ====================================================================================
# 数据加载辅助函数
# ====================================================================================

def load_data(data_dir, test_split=0.2, val_split=0.1):
    """
    加载数据并划分训练/验证/测试集
    假设数据结构:
    data_dir/
        chord_0/
            image1.jpg
            image2.jpg
        chord_1/
            ...
    """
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
    
    print(f"数据划分完成:")
    print(f"训练集: {len(X_train)} 张")
    print(f"验证集: {len(X_val)} 张") 
    print(f"测试集: {len(X_test)} 张")
    print(f"和弦类别: {chord_names}")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), chord_names

# ====================================================================================
# 主函数
# ====================================================================================

def main():
    """主训练流程"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    
    # 数据路径（请修改为你的数据路径）
    data_dir = "data/dataset"
    
    # 加载数据
    (X_train, y_train), (X_val, y_val), (X_test, y_test), chord_names = load_data(data_dir)
    
    # 创建数据集
    train_dataset = GuitarChordDataset(X_train, y_train, 
                                     transform=get_transforms('train'),
                                     chord_names=chord_names)
    val_dataset = GuitarChordDataset(X_val, y_val,
                                   transform=get_transforms('val'),
                                   chord_names=chord_names)
    test_dataset = GuitarChordDataset(X_test, y_test,
                                    transform=get_transforms('test'),
                                    chord_names=chord_names)
    
    # 创建数据加载器
    batch_size = 32  # 根据GPU内存调整
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    
    # 创建模型
    model = ConvNeXtForGuitarChords(
        model_name='convnext_tiny',  # 可选: convnext_small, convnext_base
        num_classes=len(chord_names),
        pretrained=True,
        freeze_features=True  # 初期冻结特征提取器
    )
    
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"可训练参数: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # 创建训练器
    trainer = ConvNeXtTrainer(model, device, chord_names)
    
    # 开始训练
    best_val_acc = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=50,
        lr=1e-3,
        freeze_epochs=10,
        patience=7
    )
    
    # 加载最佳模型进行测试
    model.load_state_dict(torch.load('best_convnext_final.pth'))
    
    # 评估模型
    test_acc, preds, labels = trainer.evaluate(test_loader)
    print(f"\n最终测试准确率: {test_acc:.2f}%")
    
    # 绘制训练历史
    trainer.plot_training_history()
    
    # 保存最终模型
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'model_name': model.model_name,
            'num_classes': model.num_classes
        },
        'chord_names': chord_names,
        'test_accuracy': test_acc
    }, 'convnext_guitar_chord_final.pth')
    
    print("训练完成！模型已保存到 convnext_guitar_chord_final.pth")

if __name__ == "__main__":
    main()

# ====================================================================================
# 推理示例代码
# ====================================================================================

def predict_single_image(model_path, image_path, chord_names):
    """
    单张图像预测示例
    """
    # 加载模型
    checkpoint = torch.load(model_path, map_location='cpu')
    config = checkpoint['model_config']
    
    model = ConvNeXtForGuitarChords(
        model_name=config['model_name'],
        num_classes=config['num_classes'],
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
        output = model(input_tensor)
        probabilities = F.softmax(output, dim=1)
        predicted_class = output.argmax(1).item()
        confidence = probabilities[0][predicted_class].item()
    
    predicted_chord = chord_names[predicted_class]
    
    print(f"预测和弦: {predicted_chord}")
    print(f"置信度: {confidence:.4f}")
    
    return predicted_chord, confidence

# 使用示例:
# predicted_chord, confidence = predict_single_image(
#     "convnext_guitar_chord_final.pth", 
#     "test_image.jpg", 
#     chord_names
# )