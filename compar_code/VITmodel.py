import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR
import time
import pandas as pd
import os
from datetime import datetime
import json
import math

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ====================================================================================
# Vision Transformer核心组件
# ====================================================================================

class PatchEmbedding(nn.Module):
    """
    将图像分割为patches并转换为嵌入向量
    """
    def __init__(self, img_size=224, patch_size=16, in_channels=3, embed_dim=768):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2
        
        # 使用卷积层来实现patch embedding
        self.proj = nn.Conv2d(
            in_channels, embed_dim, 
            kernel_size=patch_size, stride=patch_size
        )
        
    def forward(self, x):
        # x: (B, C, H, W)
        x = self.proj(x)  # (B, embed_dim, n_patches_sqrt, n_patches_sqrt)
        x = x.flatten(2)  # (B, embed_dim, n_patches)
        x = x.transpose(1, 2)  # (B, n_patches, embed_dim)
        return x

class MultiHeadSelfAttention(nn.Module):
    """
    多头自注意力机制
    """
    def __init__(self, embed_dim=768, n_heads=12, dropout=0.1):
        super().__init__()
        self.embed_dim = embed_dim
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        
        assert embed_dim % n_heads == 0, "embed_dim must be divisible by n_heads"
        
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        B, N, C = x.shape
        
        # 生成Q, K, V
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, n_heads, N, head_dim)
        q, k, v = qkv[0], qkv[1], qkv[2]
        
        # 计算注意力分数
        attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        
        # 应用注意力权重
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        
        return x

class MLP(nn.Module):
    """
    前馈神经网络
    """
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
    """
    Transformer编码器块
    """
    def __init__(self, embed_dim=768, n_heads=12, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, n_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        
        mlp_hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = MLP(embed_dim, mlp_hidden_dim, dropout=dropout)
        
    def forward(self, x):
        # 残差连接 + Layer Norm
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

# ====================================================================================
# Vision Transformer主模型
# ====================================================================================

class VisionTransformerForGuitarChords(nn.Module):
    """
    Vision Transformer用于吉他和弦分类
    """
    def __init__(self, img_size=224, patch_size=16, in_channels=3, num_classes=7,
                 embed_dim=768, depth=12, n_heads=12, mlp_ratio=4.0, 
                 dropout=0.1, drop_path_rate=0.0):
        super().__init__()
        
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.depth = depth
        
        # Patch Embedding
        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.n_patches
        
        # Class token和位置编码
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_dropout = nn.Dropout(dropout)
        
        # Transformer blocks
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=embed_dim, 
                n_heads=n_heads, 
                mlp_ratio=mlp_ratio,
                dropout=dropout + dpr[i]  # 渐增的dropout
            )
            for i in range(depth)
        ])
        
        # 分类头
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim // 2, num_classes)
        )
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        """权重初始化"""
        # 初始化位置编码
        torch.nn.init.trunc_normal_(self.pos_embed, std=0.02)
        torch.nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # 初始化线性层
        for m in self.modules():
            if isinstance(m, nn.Linear):
                torch.nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    torch.nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                torch.nn.init.constant_(m.bias, 0)
                torch.nn.init.constant_(m.weight, 1.0)
    
    def forward(self, x):
        B = x.shape[0]
        
        # Patch embedding
        x = self.patch_embed(x)  # (B, n_patches, embed_dim)
        
        # 添加class token
        cls_tokens = self.cls_token.expand(B, -1, -1)  # (B, 1, embed_dim)
        x = torch.cat((cls_tokens, x), dim=1)  # (B, n_patches + 1, embed_dim)
        
        # 添加位置编码
        x = x + self.pos_embed
        x = self.pos_dropout(x)
        
        # Transformer blocks
        for block in self.blocks:
            x = block(x)
        
        # 分类
        x = self.norm(x)
        cls_token_final = x[:, 0]  # 取class token
        x = self.head(cls_token_final)
        
        return x
    
    def get_attention_maps(self, x, layer_idx=-1):
        """获取注意力图用于可视化"""
        B = x.shape[0]
        x = self.patch_embed(x)
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_dropout(x)
        
        # 前向传播到指定层
        for i, block in enumerate(self.blocks):
            if i == layer_idx or (layer_idx == -1 and i == len(self.blocks) - 1):
                # 在这一层获取注意力权重
                x_norm = block.norm1(x)
                B, N, C = x_norm.shape
                qkv = block.attn.qkv(x_norm).reshape(B, N, 3, block.attn.n_heads, block.attn.head_dim)
                qkv = qkv.permute(2, 0, 3, 1, 4)
                q, k, v = qkv[0], qkv[1], qkv[2]
                attn = (q @ k.transpose(-2, -1)) * (block.attn.head_dim ** -0.5)
                attn = F.softmax(attn, dim=-1)
                return attn
            x = block(x)

# ====================================================================================
# 结果保存管理器
# ====================================================================================

class ViTResultSaver:
    """管理ViT训练结果的保存"""
    def __init__(self, base_dir='vit_result'):
        self.base_dir = Path(base_dir)
        self.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.base_dir / f"vit_session_{self.timestamp}"
        
        self.create_directories()
        self.config_log = []
        self.training_log = []
        
    def create_directories(self):
        """创建结果保存文件夹结构"""
        directories = [
            self.session_dir,
            self.session_dir / "training_curves",
            self.session_dir / "confusion_matrices", 
            self.session_dir / "performance_analysis",
            self.session_dir / "model_checkpoints",
            self.session_dir / "attention_maps",
            self.session_dir / "logs"
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
        
        print(f"📁 ViT结果保存目录已创建: {self.session_dir}")
    
    def save_config(self, config_dict):
        """保存训练配置"""
        config_path = self.session_dir / "logs" / "training_config.json"
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)
        print(f"💾 ViT训练配置已保存: {config_path}")
    
    def save_training_log(self, epoch, train_loss, train_acc, val_loss, val_acc, lr, epoch_time):
        """记录训练日志"""
        log_entry = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'train_acc': train_acc,
            'val_loss': val_loss,
            'val_acc': val_acc,
            'learning_rate': lr,
            'epoch_time': epoch_time,
            'timestamp': datetime.now().isoformat()
        }
        self.training_log.append(log_entry)
        
        log_path = self.session_dir / "logs" / "training_log.json"
        with open(log_path, 'w', encoding='utf-8') as f:
            json.dump(self.training_log, f, indent=2, ensure_ascii=False)
    
    def get_save_path(self, subfolder, filename):
        """获取保存路径"""
        return self.session_dir / subfolder / filename

# ====================================================================================
# 数据集类定义
# ====================================================================================

class GuitarChordDataset(Dataset):
    """吉他和弦数据集类"""
    def __init__(self, image_paths, labels, transform=None, chord_names=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
        self.chord_names = chord_names or [f"Chord_{i}" for i in range(7)]
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image {image_path}: {e}")
            image = Image.new('RGB', (224, 224), (0, 0, 0))
        
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

# ====================================================================================
# 数据增强策略（针对ViT优化）
# ====================================================================================

def get_vit_transforms(phase='train', input_size=224, augmentation_level='medium'):
    """
    获取适用于ViT的数据变换
    ViT通常对数据增强更敏感，需要更强的正则化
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
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
                transforms.RandomGrayscale(p=0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.2, scale=(0.02, 0.33))
            ])
        elif augmentation_level == 'strong':
            return transforms.Compose([
                transforms.Resize((256, 256)),
                transforms.RandomCrop(input_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=20),
                transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
                transforms.RandomGrayscale(p=0.2),
                transforms.RandomPerspective(distortion_scale=0.3, p=0.5),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                   std=[0.229, 0.224, 0.225]),
                transforms.RandomErasing(p=0.3, scale=(0.02, 0.33))
            ])
    else:
        return transforms.Compose([
            transforms.Resize((input_size, input_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])

# ====================================================================================
# ViT训练器类
# ====================================================================================

class ViTTrainer:
    """
    Vision Transformer训练器
    """
    def __init__(self, model, device, chord_names=None, save_results=True):
        self.model = model.to(device)
        self.device = device
        self.chord_names = chord_names or [f"Chord_{i}" for i in range(7)]
        
        # 结果保存器
        self.save_results = save_results
        if save_results:
            self.result_saver = ViTResultSaver()
        
        # 训练历史
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        self.learning_rates = []
        
        # 时间记录
        self.epoch_times = []
        self.start_time = None
        
        # 最佳模型记录
        self.best_val_acc = 0
        self.best_epoch = 0
        
        # 新增：断点续训相关属性
        self.start_epoch = 0
        self.optimizer = None
        self.scheduler = None
        self.criterion = None
    
    def save_checkpoint(self, epoch, optimizer, scheduler, criterion, is_best=False):
        """保存完整的训练检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'criterion_state_dict': criterion.state_dict() if hasattr(criterion, 'state_dict') else None,
            'best_val_acc': self.best_val_acc,
            'best_epoch': self.best_epoch,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accs': self.train_accs,
            'val_accs': self.val_accs,
            'learning_rates': self.learning_rates,
            'epoch_times': self.epoch_times,
            'chord_names': self.chord_names,
            'model_config': {
                'num_classes': self.model.num_classes,
                'embed_dim': self.model.embed_dim,
                'depth': self.model.depth
            }
        }
        
        if self.save_results:
            # 保存最新检查点
            latest_path = self.result_saver.get_save_path("model_checkpoints", "latest_checkpoint.pth")
            torch.save(checkpoint, latest_path)
            
            # 如果是最佳模型，额外保存一份
            if is_best:
                best_path = self.result_saver.get_save_path(
                    "model_checkpoints", f"best_checkpoint_epoch_{epoch+1}.pth"
                )
                torch.save(checkpoint, best_path)
                print(f"✅ 最佳检查点已保存: {best_path}")
        else:
            # 如果不使用结果保存器，保存到当前目录
            torch.save(checkpoint, 'latest_checkpoint.pth')
            if is_best:
                torch.save(checkpoint, f'best_checkpoint_epoch_{epoch+1}.pth')
    
    def load_checkpoint(self, checkpoint_path, resume_training=True):
        """
        加载检查点
        
        Args:
            checkpoint_path: 检查点文件路径
            resume_training: 是否恢复训练状态（优化器、调度器等）
        
        Returns:
            bool: 是否成功加载
        """
        if not os.path.exists(checkpoint_path):
            print(f"⚠️ 检查点文件不存在: {checkpoint_path}")
            return False
        
        try:
            print(f"📂 正在加载检查点: {checkpoint_path}")
            obj = torch.load(checkpoint_path, map_location=self.device)

            # 识别并拿到要灌入模型的 state_dict
            checkpoint = None
            state_dict = None

            if isinstance(obj, dict) and 'model_state_dict' in obj and isinstance(obj['model_state_dict'], dict):
                # 这是当前脚本保存的“完整检查点”格式
                checkpoint = obj
                state_dict = obj['model_state_dict']
            elif isinstance(obj, dict) and 'state_dict' in obj and isinstance(obj['state_dict'], dict):
                # 一些框架习惯保存成 {'state_dict': ...}
                checkpoint = obj
                state_dict = obj['state_dict']
            elif isinstance(obj, dict) and all(isinstance(k, str) for k in obj.keys()):
                # 这是“纯 state_dict”（直接 torch.save(model.state_dict(), ...) 保存）
                state_dict = obj
                checkpoint = {}  # 没有训练状态可恢复
                print("ℹ️ 检测到纯 state_dict；将仅加载模型权重，无法恢复优化器/调度器/epoch。")
            else:
                raise ValueError(f"无法识别的检查点格式，包含键: {list(obj)[:10]}")

            # 灌权重（纯权重文件可能与当前头部不完全一致，strict=False 更稳妥）
            incompat = self.model.load_state_dict(state_dict, strict=False)
            try:
                missing, unexpected = incompat.missing_keys, incompat.unexpected_keys
            except:
                missing, unexpected = [], []  # 兼容旧版 PyTorch 返回值

            if missing:
                print(f"⚠️ 模型缺少权重: {missing[:8]}{' ...' if len(missing)>8 else ''}")
            if unexpected:
                print(f"⚠️ 检查点包含未用权重: {unexpected[:8]}{' ...' if len(unexpected)>8 else ''}")
            print("✅ 模型权重加载成功")

            # 如需恢复训练状态（仅当检查点真的带有这些字段）
            if resume_training and checkpoint:
                self.start_epoch = checkpoint.get('epoch', -1) + 1 if 'epoch' in checkpoint else 0
                self.best_val_acc = checkpoint.get('best_val_acc', 0)
                self.best_epoch = checkpoint.get('best_epoch', 0)

                self.train_losses = checkpoint.get('train_losses', [])
                self.val_losses = checkpoint.get('val_losses', [])
                self.train_accs = checkpoint.get('train_accs', [])
                self.val_accs = checkpoint.get('val_accs', [])
                self.learning_rates = checkpoint.get('learning_rates', [])
                self.epoch_times = checkpoint.get('epoch_times', [])
                self.chord_names = checkpoint.get('chord_names', self.chord_names)

                # 让 train() 里去恢复 optimizer/scheduler（如果有的话）
                self._checkpoint_data = checkpoint if checkpoint else {}

                print(f"✅ 训练状态恢复成功（若检查点包含优化器/调度器，将在 train() 里加载）")
            else:
                self.start_epoch = 0

                
            return True
            
        except Exception as e:
            print(f"❌ 加载检查点失败: {e}")
            return False
    
    def save_intermediate_plots(self, epoch):
        """保存中间训练图表"""
        if not self.save_results or epoch < 5:
            return
        
        if (epoch + 1) % 10 == 0:
            self.plot_training_curves(
                save_path=self.result_saver.get_save_path(
                    "training_curves", f"training_progress_epoch_{epoch+1}.png"
                ),
                show_plot=False,
                title_suffix=f" (Epoch {epoch+1})"
            )
    
    def train_epoch(self, train_loader, optimizer, criterion, epoch, warmup_steps=None):
        """训练一个epoch"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        epoch_start = time.time()
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(self.device), labels.to(self.device)
            
            # Warmup学习率调度
            if warmup_steps and epoch == 0:
                lr_scale = min(1.0, (batch_idx + 1) / warmup_steps)
                for param_group in optimizer.param_groups:
                    param_group['lr'] = param_group['lr'] * lr_scale
            
            # 前向传播
            optimizer.zero_grad()
            outputs = self.model(images)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪（ViT通常需要）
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
    
    def train(self, train_loader, val_loader, num_epochs=100, lr=1e-3, 
              weight_decay=0.05, warmup_epochs=5, patience=15, resume_from=None):
        """
        训练ViT - 使用适合Transformer的训练策略
        
        Args:
            resume_from: 检查点路径，用于断点续训
        """
        # 如果指定了断点续训
        if resume_from:
            if not self.load_checkpoint(resume_from, resume_training=True):
                print("❌ 无法从检查点恢复，将从头开始训练")
                self.start_epoch = 0
        
        self.start_time = time.time()
        
        # 保存训练配置
        if self.save_results:
            config = {
                'model': 'Vision Transformer',
                'architecture': f'ViT-{self.model.embed_dim//64}',
                'embed_dim': self.model.embed_dim,
                'depth': self.model.depth,
                'num_classes': len(self.chord_names),
                'chord_names': self.chord_names,
                'num_epochs': num_epochs,
                'learning_rate': lr,
                'weight_decay': weight_decay,
                'warmup_epochs': warmup_epochs,
                'patience': patience,
                'batch_size': train_loader.batch_size,
                'train_size': len(train_loader.dataset),
                'val_size': len(val_loader.dataset),
                'device': str(self.device),
                'start_time': datetime.now().isoformat(),
                'resume_from': resume_from,
                'start_epoch': self.start_epoch
            }
            self.result_saver.save_config(config)
        
        print("=" * 80)
        print("🚀 开始Vision Transformer训练")
        if resume_from:
            print(f"📂 从检查点恢复训练: {resume_from}")
            print(f"📊 继续从第 {self.start_epoch + 1} 轮开始")
        print("=" * 80)
        
        # 优化器和损失函数
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr, 
            weight_decay=weight_decay,
            betas=(0.9, 0.999)
        )
        
        # ViT常用的标签平滑
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
        
        # 学习率调度器
        warmup_steps = warmup_epochs * len(train_loader)
        total_steps = num_epochs * len(train_loader)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_epochs - warmup_epochs, eta_min=lr * 0.01
        )
        
        # 如果是断点续训，恢复优化器和调度器状态
        if resume_from and hasattr(self, '_checkpoint_data'):
            if 'optimizer_state_dict' in self._checkpoint_data:
                optimizer.load_state_dict(self._checkpoint_data['optimizer_state_dict'])
                print("✅ 优化器状态已恢复")
            
            if 'scheduler_state_dict' in self._checkpoint_data and self._checkpoint_data['scheduler_state_dict']:
                scheduler.load_state_dict(self._checkpoint_data['scheduler_state_dict'])
                print("✅ 学习率调度器状态已恢复")
            
            # 清理临时数据
            delattr(self, '_checkpoint_data')
        
        # 保存引用以便检查点保存
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.criterion = criterion
        
        patience_counter = 0
        
        for epoch in range(self.start_epoch, num_epochs):
            print(f'\nEpoch {epoch+1}/{num_epochs}')
            print('-' * 60)
            
            # 训练
            train_loss, train_acc = self.train_epoch(
                train_loader, optimizer, criterion, epoch - self.start_epoch,
                warmup_steps if epoch < warmup_epochs else None
            )
            val_loss, val_acc = self.validate(val_loader, criterion)
            
            # 学习率调度
            if epoch >= warmup_epochs:
                scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            
            # 记录历史
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accs.append(train_acc)
            self.val_accs.append(val_acc)
            self.learning_rates.append(current_lr)
            
            # 保存训练日志
            if self.save_results:
                self.result_saver.save_training_log(
                    epoch, train_loss, train_acc, val_loss, val_acc, current_lr, self.epoch_times[-1]
                )
            
            print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%')
            print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%')
            print(f'Learning Rate: {current_lr:.6f}')
            print(f'Epoch Time: {self.epoch_times[-1]:.2f}s')
            
            # 早停和模型保存
            is_best = False
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch + 1
                is_best = True
                patience_counter = 0
                print(f'✅ 新的最佳模型! 验证准确率: {val_acc:.2f}%')
            else:
                patience_counter += 1
            
            # 保存检查点
            self.save_checkpoint(epoch, optimizer, scheduler, criterion, is_best)
            
            # 保存中间图表
            self.save_intermediate_plots(epoch)
            
            # 早停检查
            if patience_counter >= patience:
                print(f'Early stopping after {epoch+1} epochs')
                break
            
            # ViT过拟合检查
            if train_acc > 98 and val_acc < train_acc - 10:
                print(f'⚠️ 检测到严重过拟合，考虑早停')
        
        total_time = time.time() - self.start_time
        print(f'\n🎉 ViT训练完成! 总时间: {total_time/3600:.2f}小时')
        print(f'最佳验证准确率: {self.best_val_acc:.2f}% (第{self.best_epoch}轮)')
        
        # 保存最终训练图表
        if self.save_results:
            self.plot_training_curves(
                save_path=self.result_saver.get_save_path("training_curves", "final_training_curves.png"),
                show_plot=True,
                title_suffix=" (最终结果)"
            )
        
        return self.best_val_acc
    
    def plot_training_curves(self, save_path=None, show_plot=True, title_suffix=""):
        """绘制训练曲线"""
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # 损失曲线
        ax1.plot(epochs, self.train_losses, 'b-', label='训练损失', linewidth=2)
        ax1.plot(epochs, self.val_losses, 'r-', label='验证损失', linewidth=2)
        ax1.set_title(f'Vision Transformer损失曲线{title_suffix}', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 准确率曲线
        ax2.plot(epochs, self.train_accs, 'b-', label='训练准确率', linewidth=2)
        ax2.plot(epochs, self.val_accs, 'r-', label='验证准确率', linewidth=2)
        ax2.set_title(f'Vision Transformer准确率曲线{title_suffix}', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 最佳准确率标注
        if self.best_epoch > 0:
            ax2.axvline(x=self.best_epoch, color='g', linestyle='--', alpha=0.7)
            ax2.text(self.best_epoch, self.best_val_acc, 
                    f'Best: {self.best_val_acc:.2f}%\nEpoch: {self.best_epoch}',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgreen", alpha=0.7))
        
        # 学习率曲线
        ax3.plot(epochs, self.learning_rates, 'g-', linewidth=2)
        ax3.set_title(f'学习率变化{title_suffix}', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)
        
        # 过拟合监控
        if len(epochs) > 5:
            overfitting = [t_acc - v_acc for t_acc, v_acc in zip(self.train_accs, self.val_accs)]
            ax4.plot(epochs, overfitting, 'purple', linewidth=2)
            ax4.axhline(y=10, color='r', linestyle='--', alpha=0.7, label='过拟合警戒线')
            ax4.set_title(f'过拟合监控{title_suffix}', fontsize=14, fontweight='bold')
            ax4.set_xlabel('Epoch')
            ax4.set_ylabel('Train Acc - Val Acc (%)')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 ViT训练曲线已保存: {save_path}")
        
        if show_plot:
            plt.show()
        else:
            plt.close()
    
    def evaluate(self, test_loader, save_results=True):
        """详细评估"""
        print("\n" + "=" * 80)
        print("📊 Vision Transformer详细评估")
        print("=" * 80)
        
        self.model.eval()
        all_preds = []
        all_labels = []
        all_probs = []
        inference_times = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(self.device)
                
                start_time = time.time()
                outputs = self.model(images)
                inference_time = time.time() - start_time
                inference_times.append(inference_time / images.size(0))
                
                probs = F.softmax(outputs, dim=1)
                _, predicted = outputs.max(1)
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())
        
        # 计算准确率
        accuracy = 100 * sum(p == l for p, l in zip(all_preds, all_labels)) / len(all_labels)
        avg_inference_time = np.mean(inference_times) * 1000
        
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
        
        if self.save_results:
            cm_path = self.result_saver.get_save_path("confusion_matrices", "final_confusion_matrix.png")
        else:
            cm_path = 'vit_confusion_matrix.png'
        
        self.plot_confusion_matrix(cm, save_path=cm_path)
        
        # 保存详细结果
        if save_results and self.save_results:
            results = {
                'test_accuracy': accuracy,
                'inference_time_ms': avg_inference_time,
                'predictions': all_preds,
                'labels': all_labels,
                'probabilities': all_probs,
                'classification_report': classification_report(all_labels, all_preds, 
                                                              target_names=self.chord_names,
                                                              output_dict=True),
                'confusion_matrix': cm.tolist(),
                'model_info': {
                    'best_val_acc': self.best_val_acc,
                    'best_epoch': self.best_epoch,
                    'total_epochs': len(self.train_losses),
                    'total_training_time': sum(self.epoch_times)
                }
            }
            
            results_path = self.result_saver.get_save_path("performance_analysis", "test_results.json")
            with open(results_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"📊 测试结果已保存: {results_path}")
        
        return accuracy, all_preds, all_labels
    
    def plot_confusion_matrix(self, cm, save_path=None):
        """绘制混淆矩阵"""
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.chord_names,
                   yticklabels=self.chord_names,
                   cbar_kws={'label': '样本数量'})
        plt.title('Vision Transformer - 吉他和弦识别混淆矩阵', fontsize=16, fontweight='bold')
        plt.ylabel('真实标签', fontsize=12)
        plt.xlabel('预测标签', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 混淆矩阵已保存: {save_path}")
        
        plt.show()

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
    
    for chord_idx, chord_folder in enumerate(sorted(data_dir.iterdir())):
        if chord_folder.is_dir():
            chord_names.append(chord_folder.name)
            for img_path in chord_folder.glob('*.jpg'):
                image_paths.append(str(img_path))
                labels.append(chord_idx)
    
    X_temp, X_test, y_temp, y_test = train_test_split(
        image_paths, labels, test_size=test_split, stratify=labels, random_state=42
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_split/(1-test_split), stratify=y_temp, random_state=42
    )
    
    print(f"ViT数据划分:")
    print(f"训练集: {len(X_train)} 张")
    print(f"验证集: {len(X_val)} 张") 
    print(f"测试集: {len(X_test)} 张")
    print(f"和弦类别: {chord_names}")
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), chord_names

# ====================================================================================
# ViT模型工厂
# ====================================================================================

def create_vit_model(variant='small', num_classes=7, img_size=224):
    """
    创建不同大小的ViT模型
    """
    configs = {
        'tiny': {
            'embed_dim': 192,
            'depth': 12,
            'n_heads': 3,
            'patch_size': 16,
            'mlp_ratio': 4.0,
            'dropout': 0.1,
            'drop_path_rate': 0.1
        },
        'small': {
            'embed_dim': 384,
            'depth': 12, 
            'n_heads': 6,
            'patch_size': 16,
            'mlp_ratio': 4.0,
            'dropout': 0.1,
            'drop_path_rate': 0.1
        },
        'base': {
            'embed_dim': 768,
            'depth': 12,
            'n_heads': 12,
            'patch_size': 16,
            'mlp_ratio': 4.0,
            'dropout': 0.1,
            'drop_path_rate': 0.1
        }
    }
    
    if variant not in configs:
        raise ValueError(f"Unsupported variant: {variant}. Choose from {list(configs.keys())}")
    
    config = configs[variant]
    
    model = VisionTransformerForGuitarChords(
        img_size=img_size,
        patch_size=config['patch_size'],
        num_classes=num_classes,
        embed_dim=config['embed_dim'],
        depth=config['depth'],
        n_heads=config['n_heads'],
        mlp_ratio=config['mlp_ratio'],
        dropout=config['dropout'],
        drop_path_rate=config['drop_path_rate']
    )
    
    return model

# ====================================================================================
# 主函数
# ====================================================================================

def main():
    """ViT主训练流程"""
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'使用设备: {device}')
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f}GB')
    
    # 数据路径
    data_dir = "data/dataset"
    
    # 加载数据
    (X_train, y_train), (X_val, y_val), (X_test, y_test), chord_names = load_data(data_dir)
    
    # 创建数据集
    train_dataset = GuitarChordDataset(X_train, y_train, 
                                     transform=get_vit_transforms('train', augmentation_level='medium'),
                                     chord_names=chord_names)
    val_dataset = GuitarChordDataset(X_val, y_val,
                                   transform=get_vit_transforms('val'),
                                   chord_names=chord_names)
    test_dataset = GuitarChordDataset(X_test, y_test,
                                    transform=get_vit_transforms('test'),
                                    chord_names=chord_names)
    
    # 创建数据加载器
    batch_size = 32  # ViT通常使用较小的batch size
    num_workers = 4
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                            shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                          shuffle=False, num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=num_workers, pin_memory=True)
    
    # 创建ViT模型
    vit_variant = 'small'  # 可选: 'tiny', 'small', 'base'
    model = create_vit_model(variant=vit_variant, num_classes=len(chord_names))
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    print(f"\nVision Transformer模型信息:")
    print(f"变体: ViT-{vit_variant.title()}")
    print(f"嵌入维度: {model.embed_dim}")
    print(f"深度: {model.depth}")
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    # 创建训练器
    trainer = ViTTrainer(model, device, chord_names, save_results=True)
    
    # 断点续训设置（可选）
    # 如果要从检查点恢复训练，取消注释下面的行并指定正确的路径
    resume_checkpoint = "vit_result/vit_session_20250819_192506/model_checkpoints/best_vit_epoch_99.pth"
    # resume_checkpoint = None
    
    # 开始训练
    print(f"\n🚀 开始Vision Transformer训练")
    print(f"批次大小: {batch_size}")
    print(f"数据增强: medium")
    print(f"优化器: AdamW")
    print(f"学习率调度: Cosine Annealing with Warmup")
    if resume_checkpoint:
        print(f"📂 断点续训: {resume_checkpoint}")
    print(f"结果保存目录: {trainer.result_saver.session_dir}")
    
    best_val_acc = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=100,  # ViT通常需要更多训练轮数
        lr=3e-4,  # ViT推荐的学习率
        weight_decay=0.05,
        warmup_epochs=5,
        patience=20,
        resume_from=resume_checkpoint  # 新增参数
    )
    
    # 加载最佳模型进行测试
    best_model_path = trainer.result_saver.get_save_path(
        "model_checkpoints", f"best_checkpoint_epoch_{trainer.best_epoch}.pth"
    )
    if os.path.exists(best_model_path):
        trainer.load_checkpoint(best_model_path, resume_training=False)
        print(f"✅ 已加载最佳模型 (第{trainer.best_epoch}轮)")
    
    # 详细评估
    test_acc, preds, labels = trainer.evaluate(test_loader)
    print(f"\n🎯 Vision Transformer最终测试准确率: {test_acc:.2f}%")
    
    # 保存完整模型
    final_model_data = {
        'model_state_dict': model.state_dict(),
        'model_config': {
            'variant': vit_variant,
            'num_classes': model.num_classes,
            'embed_dim': model.embed_dim,
            'depth': model.depth
        },
        'chord_names': chord_names,
        'test_accuracy': test_acc,
        'best_val_accuracy': best_val_acc,
        'best_epoch': trainer.best_epoch,
        'training_history': {
            'train_losses': trainer.train_losses,
            'val_losses': trainer.val_losses,
            'train_accs': trainer.train_accs,
            'val_accs': trainer.val_accs,
            'learning_rates': trainer.learning_rates
        }
    }
    
    final_model_path = trainer.result_saver.get_save_path("model_checkpoints", "vit_guitar_chord_complete.pth")
    torch.save(final_model_data, final_model_path)
    
    print("✅ Vision Transformer训练完成！")
    print(f"📁 所有结果已保存到: {trainer.result_saver.session_dir}")
    print(f"🎯 性能总结:")
    print(f"   验证准确率: {best_val_acc:.2f}%")
    print(f"   测试准确率: {test_acc:.2f}%")
    print(f"   总训练时间: {sum(trainer.epoch_times)/3600:.2f}小时")

if __name__ == "__main__":
    main()