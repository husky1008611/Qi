"""
完整的吉他和弦MLP分类器
包含训练、保存、加载和预测功能
使用所有17个角度特征进行训练

中文字体显示说明：
- Windows: 通常自带SimHei、Microsoft YaHei字体
- macOS: 通常自带PingFang SC、Hiragino Sans GB字体  
- Linux: 需要安装中文字体
  - Ubuntu/Debian: sudo apt install fonts-wqy-microhei
  - CentOS/RHEL: sudo yum install wqy-microhei-fonts
- 如果中文显示异常，程序会自动回退到英文显示

环境检查和依赖安装：
如果遇到模块导入错误，请运行：pip install scikit-learn torch pandas matplotlib
"""

import os
import sys

# 环境检查和自动修复
def check_and_install_dependencies():
    """检查和安装必要的依赖"""
    required_packages = {
        'sklearn': 'scikit-learn',
        'torch': 'torch', 
        'pandas': 'pandas',
        'matplotlib': 'matplotlib',
        'numpy': 'numpy'
    }
    
    missing_packages = []
    
    for package, pip_name in required_packages.items():
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(pip_name)
    
    if missing_packages:
        print("❌ 缺少以下依赖包:")
        for pkg in missing_packages:
            print(f"   - {pkg}")
        
        print("\n🔧 请运行以下命令安装:")
        print(f"pip install {' '.join(missing_packages)}")
        
        # 尝试自动安装
        install_choice = input("\n是否尝试自动安装? (y/n): ").lower().strip()
        if install_choice == 'y':
            try:
                import subprocess
                print("🚀 正在安装依赖...")
                for pkg in missing_packages:
                    print(f"安装 {pkg}...")
                    subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])
                print("✅ 依赖安装完成!")
                return True
            except Exception as e:
                print(f"❌ 自动安装失败: {e}")
                print("请手动运行: pip install scikit-learn torch pandas matplotlib")
                return False
        else:
            print("请手动安装依赖后重新运行程序")
            return False
    
    return True

# 执行环境检查
if not check_and_install_dependencies():
    print("❌ 依赖检查失败，程序退出")
    sys.exit(1)

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt
import seaborn as sns
import json
import pickle
from pathlib import Path
import warnings
from datetime import datetime
import logging

warnings.filterwarnings('ignore')

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)


class ChordAngleDataset(Dataset):
    """手部角度数据集"""
    
    def __init__(self, features, labels):
        self.features = torch.FloatTensor(features)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class ChordMLP(nn.Module):
    """
    吉他和弦分类MLP模型
    专门针对17个角度特征设计
    """
    
    def __init__(self, input_dim=17, num_classes=7, hidden_dims=[256, 128, 64], dropout_rate=0.3):
        super(ChordMLP, self).__init__()
        
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        
        # 构建网络层
        layers = []
        
        # 输入层
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(nn.ReLU())
        layers.append(nn.BatchNorm1d(hidden_dims[0]))
        layers.append(nn.Dropout(dropout_rate))
        
        # 隐藏层
        for i in range(len(hidden_dims) - 1):
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i + 1]))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_dims[i + 1]))
            layers.append(nn.Dropout(dropout_rate * 0.8))
        
        # 输出层
        layers.append(nn.Linear(hidden_dims[-1], num_classes))
        
        self.network = nn.Sequential(*layers)
        
        # 权重初始化
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Xavier初始化"""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.network(x)
    
    def get_feature_importance(self):
        """获取特征重要性（基于第一层权重）"""
        first_layer_weights = self.network[0].weight.data
        # 计算每个输入特征的权重绝对值平均
        feature_importance = torch.abs(first_layer_weights).mean(dim=0)
        return feature_importance.cpu().numpy()


class ChordClassifierTrainer:
    """
    完整的和弦分类器训练器
    """
    
    def __init__(self, save_dir="trained_models"):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        # 预处理器
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # 设备
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🚀 使用设备: {self.device}")
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': [],
            'learning_rates': []
        }
        
        # 特征名称（必须与角度提取器一致）
        self.feature_names = [
            'index_pip', 'middle_pip', 'ring_pip', 'pinky_pip',
            'index_dip', 'middle_dip', 'ring_dip', 'pinky_dip',
            'thumb_cmc', 'index_mcp', 'middle_mcp', 'ring_mcp', 'pinky_mcp',
            'index_middle_gap', 'middle_ring_gap', 'ring_pinky_gap', 'thumb_index_gap'
        ]
        
        # 和弦标签
        self.chord_labels = ['A', 'B', 'C', 'D', 'E', 'F', 'G']
        
        # 模型配置
        self.model_config = {
            'input_dim': 17,
            'num_classes': 7,
            'hidden_dims': [256, 128, 64],
            'dropout_rate': 0.3
        }
        
        # 训练配置
        self.train_config = {
            'epochs': 200,
            'batch_size': 32,
            'learning_rate': 0.001,
            'weight_decay': 1e-4,
            'patience': 25,
            'val_split': 0.2,
            'test_split': 0.1
        }
        
        # 设置日志
        self._setup_logging()
    
    def _setup_logging(self):
        """设置日志"""
        log_dir = self.save_dir / "logs"
        log_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_file = log_dir / f"training_{timestamp}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
        
        self.logger.info("="*60)
        self.logger.info("🎸 吉他和弦MLP分类器训练开始")
        self.logger.info("="*60)
    
    def load_data(self, csv_path):
        """
        从CSV文件加载角度特征数据
        """
        self.logger.info(f"📂 加载数据: {csv_path}")
        
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"数据文件不存在: {csv_path}")
        
        df = pd.read_csv(csv_path)
        self.logger.info(f"📊 数据形状: {df.shape}")
        
        # 检查和弦分布
        chord_dist = df['chord_label'].value_counts().sort_index()
        self.logger.info(f"🎸 和弦分布:")
        for chord, count in chord_dist.items():
            self.logger.info(f"   {chord}: {count} 个样本")
        
        # 提取特征和标签
        exclude_columns = ['sample_id', 'json_file', 'chord_label', 
                          'original_sample_name', 'detection_confidence', 'detection_method']
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        
        # 验证特征名称
        expected_features = set(self.feature_names)
        actual_features = set(feature_columns)
        
        if expected_features != actual_features:
            missing = expected_features - actual_features
            extra = actual_features - expected_features
            if missing:
                self.logger.warning(f"⚠️  缺少特征: {missing}")
            if extra:
                self.logger.warning(f"⚠️  额外特征: {extra}")
        
        # 使用实际存在的特征
        valid_features = [f for f in self.feature_names if f in feature_columns]
        self.feature_names = valid_features
        
        X = df[valid_features].values
        y = df['chord_label'].values
        
        self.logger.info(f"📐 使用 {len(valid_features)} 个角度特征:")
        for i, name in enumerate(valid_features):
            self.logger.info(f"   {i+1:2d}. {name}")
        
        return X, y
    
    def preprocess_data(self, X, y):
        """
        数据预处理：标准化和编码
        """
        self.logger.info("🔧 数据预处理...")
        
        # 数据划分
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, 
            test_size=self.train_config['test_split'],
            random_state=42,
            stratify=y
        )
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=self.train_config['val_split'],
            random_state=42,
            stratify=y_temp
        )
        
        self.logger.info(f"📊 数据划分:")
        self.logger.info(f"   训练集: {X_train.shape[0]} 样本")
        self.logger.info(f"   验证集: {X_val.shape[0]} 样本")
        self.logger.info(f"   测试集: {X_test.shape[0]} 样本")
        
        # 特征标准化
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = self.scaler.transform(X_test)
        
        # 标签编码
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)
        y_test_encoded = self.label_encoder.transform(y_test)
        
        self.logger.info(f"✅ 特征标准化完成")
        self.logger.info(f"✅ 标签编码: {dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))}")
        
        return (X_train_scaled, X_val_scaled, X_test_scaled, 
                y_train_encoded, y_val_encoded, y_test_encoded)
    
    def create_data_loaders(self, X_train, X_val, X_test, y_train, y_val, y_test):
        """创建数据加载器"""
        batch_size = self.train_config['batch_size']
        
        train_dataset = ChordAngleDataset(X_train, y_train)
        val_dataset = ChordAngleDataset(X_val, y_val)
        test_dataset = ChordAngleDataset(X_test, y_test)
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader
    
    def build_model(self):
        """构建MLP模型"""
        # 更新输入维度
        self.model_config['input_dim'] = len(self.feature_names)
        
        model = ChordMLP(**self.model_config).to(self.device)
        
        # 计算参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        self.logger.info(f"🏗️  模型构建完成:")
        self.logger.info(f"   架构: {self.model_config['hidden_dims']}")
        self.logger.info(f"   输入维度: {self.model_config['input_dim']}")
        self.logger.info(f"   输出类别: {self.model_config['num_classes']}")
        self.logger.info(f"   总参数量: {total_params:,}")
        self.logger.info(f"   可训练参数: {trainable_params:,}")
        
        return model
    
    def _setup_chinese_font(self):
        """设置中文字体显示"""
        import matplotlib
        
        # 常用的中文字体列表（按优先级排序）
        chinese_fonts = [
            'SimHei',           # 黑体 (Windows)
            'Microsoft YaHei',   # 微软雅黑 (Windows)
            'PingFang SC',      # 苹方 (macOS)
            'Hiragino Sans GB', # 冬青黑体 (macOS)
            'Source Han Sans',  # 思源黑体
            'WenQuanYi Micro Hei', # 文泉驿微米黑 (Linux)
            'Droid Sans Fallback', # Android字体
            'Arial Unicode MS', # 通用Unicode字体
            'DejaVu Sans'       # 备用字体
        ]
        
        # 获取系统可用字体
        available_fonts = [f.name for f in matplotlib.font_manager.fontManager.ttflist]
        
        # 查找可用的中文字体
        font_to_use = None
        for font in chinese_fonts:
            if font in available_fonts:
                font_to_use = font
                break
        
        if font_to_use:
            # 设置字体
            plt.rcParams['font.sans-serif'] = [font_to_use] + plt.rcParams['font.sans-serif']
            plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
            self.logger.info(f"✅ 中文字体设置成功: {font_to_use}")
        else:
            # 如果没有找到中文字体，使用英文
            self.logger.warning("⚠️  未找到中文字体，将使用英文显示")
            return False
        
        return True
    
    def train_model(self, model, train_loader, val_loader):
        """训练模型"""
        self.logger.info("🚀 开始训练...")
        
        # 优化器和损失函数
        optimizer = optim.Adam(
            model.parameters(), 
            lr=self.train_config['learning_rate'],
            weight_decay=self.train_config['weight_decay']
        )
        
        criterion = nn.CrossEntropyLoss()
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        
        # 早停参数
        best_val_loss = float('inf')
        patience_counter = 0
        best_model_state = None
        
        epochs = self.train_config['epochs']
        patience = self.train_config['patience']
        
        self.logger.info(f"   训练轮数: {epochs}")
        self.logger.info(f"   早停耐心: {patience}")
        self.logger.info(f"   学习率: {self.train_config['learning_rate']}")
        
        # 训练循环
        for epoch in range(epochs):
            # 训练阶段
            model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_features, batch_labels in train_loader:
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = model(batch_features)
                loss = criterion(outputs, batch_labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += batch_labels.size(0)
                train_correct += (predicted == batch_labels).sum().item()
            
            # 验证阶段
            model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch_features, batch_labels in val_loader:
                    batch_features = batch_features.to(self.device)
                    batch_labels = batch_labels.to(self.device)
                    
                    outputs = model(batch_features)
                    loss = criterion(outputs, batch_labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += batch_labels.size(0)
                    val_correct += (predicted == batch_labels).sum().item()
            
            # 计算平均指标
            avg_train_loss = train_loss / len(train_loader)
            avg_val_loss = val_loss / len(val_loader)
            train_accuracy = 100 * train_correct / train_total
            val_accuracy = 100 * val_correct / val_total
            
            # 记录历史
            self.history['train_loss'].append(avg_train_loss)
            self.history['val_loss'].append(avg_val_loss)
            self.history['train_acc'].append(train_accuracy)
            self.history['val_acc'].append(val_accuracy)
            self.history['learning_rates'].append(optimizer.param_groups[0]['lr'])
            
            # 学习率调度
            scheduler.step(avg_val_loss)
            
            # 早停检查
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                patience_counter = 0
                best_model_state = model.state_dict().copy()
            else:
                patience_counter += 1
            
            # 打印进度
            if (epoch + 1) % 20 == 0 or epoch == 0:
                self.logger.info(
                    f"Epoch [{epoch+1:3d}/{epochs}] | "
                    f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_accuracy:.2f}% | "
                    f"Val Loss: {avg_val_loss:.4f} | Val Acc: {val_accuracy:.2f}% | "
                    f"LR: {optimizer.param_groups[0]['lr']:.2e}"
                )
            
            # 早停
            if patience_counter >= patience:
                self.logger.info(f"🔄 早停触发，在第 {epoch+1} 轮停止训练")
                break
        
        # 加载最佳模型
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        
        self.logger.info(f"✅ 训练完成！最佳验证损失: {best_val_loss:.4f}")
        return model
    
    def evaluate_model(self, model, test_loader):
        """评估模型"""
        self.logger.info("📊 评估模型性能...")
        
        model.eval()
        all_predictions = []
        all_labels = []
        all_probabilities = []
        
        with torch.no_grad():
            for batch_features, batch_labels in test_loader:
                batch_features = batch_features.to(self.device)
                batch_labels = batch_labels.to(self.device)
                
                outputs = model(batch_features)
                probabilities = torch.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(batch_labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
        
        # 计算指标
        accuracy = accuracy_score(all_labels, all_predictions)
        self.logger.info(f"🎯 测试集准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # 详细分类报告
        chord_names = self.label_encoder.classes_
        report = classification_report(
            all_labels, all_predictions, 
            target_names=chord_names, 
            output_dict=True,
            zero_division=0
        )
        
        self.logger.info("📋 详细分类报告:")
        for chord in chord_names:
            if chord in report:
                metrics = report[chord]
                self.logger.info(
                    f"   {chord}: 精确率={metrics['precision']:.3f}, "
                    f"召回率={metrics['recall']:.3f}, F1={metrics['f1-score']:.3f}"
                )
        
        return accuracy, all_predictions, all_labels, all_probabilities
    
    def analyze_feature_importance(self, model):
        """分析特征重要性"""
        self.logger.info("🔍 分析特征重要性...")
        
        feature_importance = model.get_feature_importance()
        
        # 排序特征重要性
        importance_pairs = list(zip(self.feature_names, feature_importance))
        importance_pairs.sort(key=lambda x: x[1], reverse=True)
        
        self.logger.info("📊 特征重要性排序:")
        for i, (feature, importance) in enumerate(importance_pairs):
            self.logger.info(f"   {i+1:2d}. {feature:18}: {importance:.4f}")
        
        return importance_pairs
    
    def save_complete_model(self, model, filename="complete_chord_model.pth"):
        """保存完整的模型和相关信息"""
        model_path = self.save_dir / filename
        
        # 获取特征重要性
        feature_importance = model.get_feature_importance()
        
        checkpoint = {
            # 模型相关
            'model_state_dict': model.state_dict(),
            'model_config': self.model_config,
            'model_architecture': str(model),
            
            # 预处理器
            'scaler': self.scaler,
            'label_encoder': self.label_encoder,
            
            # 特征信息
            'feature_names': self.feature_names,
            'feature_importance': feature_importance.tolist(),
            
            # 训练信息
            'train_config': self.train_config,
            'training_history': self.history,
            
            # 元信息
            'num_classes': len(self.label_encoder.classes_),
            'class_names': self.label_encoder.classes_.tolist(),
            'timestamp': datetime.now().isoformat(),
            'device': str(self.device)
        }
        
        torch.save(checkpoint, model_path)
        self.logger.info(f"💾 完整模型已保存: {model_path}")
        
        # 额外保存为JSON格式的元信息
        meta_info = {
            'model_config': self.model_config,
            'train_config': self.train_config,
            'feature_names': self.feature_names,
            'feature_importance': {name: float(imp) for name, imp in zip(self.feature_names, feature_importance)},
            'class_names': self.label_encoder.classes_.tolist(),
            'final_accuracy': self.history['val_acc'][-1] if self.history['val_acc'] else 0,
            'timestamp': datetime.now().isoformat()
        }
        
        meta_path = self.save_dir / filename.replace('.pth', '_info.json')
        with open(meta_path, 'w', encoding='utf-8') as f:
            json.dump(meta_info, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"📄 模型信息已保存: {meta_path}")
        return model_path, meta_path
    
    def plot_results(self):
        """绘制训练结果"""
        if not self.history['train_loss']:
            return
        
        # 设置中文字体
        self._setup_chinese_font()
        
        # 创建图形
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 损失曲线
        ax1.plot(self.history['train_loss'], label='Training Loss', linewidth=2, color='blue')
        ax1.plot(self.history['val_loss'], label='Validation Loss', linewidth=2, color='red')
        ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 准确率曲线
        ax2.plot(self.history['train_acc'], label='Training Accuracy', linewidth=2, color='blue')
        ax2.plot(self.history['val_acc'], label='Validation Accuracy', linewidth=2, color='red')
        ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 学习率曲线
        ax3.plot(self.history['learning_rates'], linewidth=2, color='green')
        ax3.set_title('Learning Rate Schedule', fontsize=14, fontweight='bold')
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Learning Rate')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)
        
        # 特征重要性（如果有模型的话）
        if hasattr(self, 'model') and self.model is not None:
            importance = self.model.get_feature_importance()
            feature_names_short = [name.replace('_', '\n') for name in self.feature_names]
            
            bars = ax4.bar(range(len(importance)), importance, color='skyblue', edgecolor='navy')
            ax4.set_title('Feature Importance', fontsize=14, fontweight='bold')
            ax4.set_xlabel('Features')
            ax4.set_ylabel('Importance')
            ax4.set_xticks(range(len(self.feature_names)))
            ax4.set_xticklabels(feature_names_short, rotation=45, ha='right', fontsize=8)
            ax4.grid(True, alpha=0.3, axis='y')
            
            # 添加数值标签
            for bar, val in zip(bars, importance):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        else:
            ax4.text(0.5, 0.5, 'Model not trained\nCannot display feature importance', 
                    ha='center', va='center', transform=ax4.transAxes, fontsize=12)
            ax4.set_title('Feature Importance', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # 保存图像
        plot_path = self.save_dir / 'training_results.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"📈 训练结果图已保存: {plot_path}")
        plt.show()
        
        return plot_path
    
    def plot_results_chinese(self):
        """绘制训练结果（中文版本）"""
        if not self.history['train_loss']:
            return
        
        # 设置中文字体
        font_available = self._setup_chinese_font()
        
        if not font_available:
            self.logger.warning("⚠️  中文字体不可用，建议安装中文字体或使用英文版本 plot_results()")
            return self.plot_results()  # 回退到英文版本
        
        # 创建图形
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
        
        # 损失曲线
        ax1.plot(self.history['train_loss'], label='训练损失', linewidth=2, color='blue')
        ax1.plot(self.history['val_loss'], label='验证损失', linewidth=2, color='red')
        ax1.set_title('训练和验证损失', fontsize=14, fontweight='bold')
        ax1.set_xlabel('训练轮次')
        ax1.set_ylabel('损失值')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 准确率曲线
        ax2.plot(self.history['train_acc'], label='训练准确率', linewidth=2, color='blue')
        ax2.plot(self.history['val_acc'], label='验证准确率', linewidth=2, color='red')
        ax2.set_title('训练和验证准确率', fontsize=14, fontweight='bold')
        ax2.set_xlabel('训练轮次')
        ax2.set_ylabel('准确率 (%)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 学习率曲线
        ax3.plot(self.history['learning_rates'], linewidth=2, color='green')
        ax3.set_title('学习率变化曲线', fontsize=14, fontweight='bold')
        ax3.set_xlabel('训练轮次')
        ax3.set_ylabel('学习率')
        ax3.set_yscale('log')
        ax3.grid(True, alpha=0.3)
        
        # 特征重要性（如果有模型的话）
        if hasattr(self, 'model') and self.model is not None:
            importance = self.model.get_feature_importance()
            feature_names_chinese = self._translate_feature_names(self.feature_names)
            
            bars = ax4.bar(range(len(importance)), importance, color='skyblue', edgecolor='navy')
            ax4.set_title('特征重要性分析', fontsize=14, fontweight='bold')
            ax4.set_xlabel('角度特征')
            ax4.set_ylabel('重要性权重')
            ax4.set_xticks(range(len(self.feature_names)))
            ax4.set_xticklabels(feature_names_chinese, rotation=45, ha='right', fontsize=8)
            ax4.grid(True, alpha=0.3, axis='y')
            
            # 添加数值标签
            for bar, val in zip(bars, importance):
                height = bar.get_height()
                ax4.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                        f'{val:.3f}', ha='center', va='bottom', fontsize=8)
        else:
            ax4.text(0.5, 0.5, '模型尚未训练\n无法显示特征重要性', 
                    ha='center', va='center', transform=ax4.transAxes, fontsize=12)
            ax4.set_title('特征重要性分析', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        # 保存图像
        plot_path = self.save_dir / 'training_results_chinese.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        self.logger.info(f"📈 训练结果图（中文版）已保存: {plot_path}")
        plt.show()
        
        return plot_path
    
    def _translate_feature_names(self, feature_names):
        """将特征名称翻译为中文"""
        translation_dict = {
            'index_pip': '食指PIP',
            'middle_pip': '中指PIP', 
            'ring_pip': '无名指PIP',
            'pinky_pip': '小指PIP',
            'index_dip': '食指DIP',
            'middle_dip': '中指DIP',
            'ring_dip': '无名指DIP', 
            'pinky_dip': '小指DIP',
            'thumb_cmc': '拇指CMC',
            'index_mcp': '食指MCP',
            'middle_mcp': '中指MCP',
            'ring_mcp': '无名指MCP',
            'pinky_mcp': '小指MCP',
            'index_middle_gap': '食中间隙',
            'middle_ring_gap': '中无间隙',
            'ring_pinky_gap': '无小间隙',
            'thumb_index_gap': '拇食间隙'
        }
        
        chinese_names = []
        for name in feature_names:
            chinese_name = translation_dict.get(name, name)
            chinese_names.append(chinese_name)
        
        return chinese_names


class ChordPredictor:
    """
    使用训练好的模型进行预测
    """
    
    def __init__(self, model_path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.scaler = None
        self.label_encoder = None
        self.feature_names = None
        
        self.load_model(model_path)
    
    def load_model(self, model_path):
        """加载训练好的模型"""
        print(f"📂 加载模型: {model_path}")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")
        
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # 恢复模型
        model_config = checkpoint['model_config']
        self.model = ChordMLP(**model_config).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        # 恢复预处理器
        self.scaler = checkpoint['scaler']
        self.label_encoder = checkpoint['label_encoder']
        self.feature_names = checkpoint['feature_names']
        
        print(f"✅ 模型加载成功")
        print(f"📐 特征数量: {len(self.feature_names)}")
        print(f"🎸 和弦类别: {self.label_encoder.classes_}")
    
    def predict_single(self, angle_features):
        """预测单个样本"""
        # 验证输入
        if len(angle_features) != len(self.feature_names):
            raise ValueError(f"特征数量不匹配！期望{len(self.feature_names)}个，得到{len(angle_features)}个")
        
        # 预处理
        features_scaled = self.scaler.transform([angle_features])
        features_tensor = torch.FloatTensor(features_scaled).to(self.device)
        
        # 预测
        with torch.no_grad():
            outputs = self.model(features_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
        
        # 转换结果
        predicted_chord = self.label_encoder.inverse_transform([predicted.cpu().item()])[0]
        confidence = probabilities[0][predicted].cpu().item()
        
        # 所有类别概率
        all_probs = probabilities[0].cpu().numpy()
        chord_probs = {chord: prob for chord, prob in zip(self.label_encoder.classes_, all_probs)}
        
        return predicted_chord, confidence, chord_probs
    
    def predict_batch(self, angle_features_list):
        """批量预测"""
        features_scaled = self.scaler.transform(angle_features_list)
        features_tensor = torch.FloatTensor(features_scaled).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(features_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)
        
        predicted_chords = self.label_encoder.inverse_transform(predicted.cpu().numpy())
        confidences = torch.max(probabilities, dim=1)[0].cpu().numpy()
        
        return predicted_chords, confidences


def main():
    """主训练流程"""
    print("🎸 完整的吉他和弦MLP分类器")
    print("="*60)
    
    # 数据路径
    csv_path = "angle_results/chord_angle_features_handdgp.csv"
    
    # 检查数据文件
    if not os.path.exists(csv_path):
        print(f"❌ 数据文件不存在: {csv_path}")
        print("请先运行角度提取器生成数据文件")
        return
    
    # 创建训练器
    trainer = ChordClassifierTrainer(save_dir="trained_models")
    
    try:
        # 加载数据
        X, y = trainer.load_data(csv_path)
        
        # 预处理数据
        X_train, X_val, X_test, y_train, y_val, y_test = trainer.preprocess_data(X, y)
        
        # 创建数据加载器
        train_loader, val_loader, test_loader = trainer.create_data_loaders(
            X_train, X_val, X_test, y_train, y_val, y_test
        )
        
        # 构建模型
        model = trainer.build_model()
        trainer.model = model  # 保存引用用于绘图
        
        # 训练模型
        model = trainer.train_model(model, train_loader, val_loader)
        
        # 评估模型
        accuracy, predictions, labels, probabilities = trainer.evaluate_model(model, test_loader)
        
        # 特征重要性分析
        feature_importance = trainer.analyze_feature_importance(model)
        
        # 保存完整模型
        model_path, meta_path = trainer.save_complete_model(model, "chord_mlp_final.pth")
        
        # 绘制结果（提供中英文两个版本）
        try:
            plot_path = trainer.plot_results_chinese()  # 尝试中文版本
        except:
            plot_path = trainer.plot_results()  # 回退到英文版本
        
        print(f"\n🎊 训练完成！")
        print(f"📊 最终测试准确率: {accuracy:.4f} ({accuracy*100:.2f}%)")
        print(f"💾 模型文件: {model_path}")
        print(f"📄 模型信息: {meta_path}")
        print(f"📈 结果图像: {plot_path}")
        
        # 运行增强版测试功能
        print(f"\n" + "="*60)
        print("🚀 开始运行增强版测试...")
        print("="*60)
        
        try:
            # 创建临时预测器进行测试
            print("📂 加载训练好的模型进行测试...")
            test_predictor = ChordPredictor(model_path)
            
            # 运行三种测试方案
            run_enhanced_testing(test_predictor, csv_path)
            
        except Exception as e:
            trainer.logger.error(f"增强版测试失败: {e}")
            print(f"❌ 增强版测试失败: {e}")
            print("🔄 回退到基础测试...")
            
            # 回退到基础测试
            test_sample = X_test[0]
            true_label = trainer.label_encoder.inverse_transform([y_test[0]])[0]
            
            predicted_chord, confidence, all_probs = test_predictor.predict_single(test_sample)
            
            print(f"   真实和弦: {true_label}")
            print(f"   预测和弦: {predicted_chord}")
            print(f"   预测置信度: {confidence:.4f} ({confidence*100:.2f}%)")
            print(f"   预测{'✅正确' if predicted_chord == true_label else '❌错误'}")
        
    except Exception as e:
        trainer.logger.error(f"训练过程中出错: {e}")
        raise


def run_enhanced_testing(predictor, csv_path):
    """
    运行增强版测试的三种方案
    """
    import random
    
    print("📂 从CSV加载测试数据...")
    
    if not os.path.exists(csv_path):
        print(f"❌ 数据文件不存在: {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    
    # 提取特征列
    exclude_columns = ['sample_id', 'json_file', 'chord_label', 
                      'original_sample_name', 'detection_confidence', 'detection_method']
    feature_columns = [col for col in df.columns if col not in exclude_columns]
    
    print(f"📊 数据统计:")
    print(f"   总样本数: {len(df)}")
    chord_counts = df['chord_label'].value_counts().sort_index()
    for chord, count in chord_counts.items():
        print(f"   {chord}和弦: {count} 个")
    
    # ====== 测试方案1: 随机选择20个样本 ======
    print(f"\n🎯 测试方案1: 随机选择100个样本")
    print("-" * 50)
    
    random_indices = np.random.choice(len(df), size=min(100, len(df)), replace=False)
    correct_count = 0
    
    for i, idx in enumerate(random_indices):
        sample = df.iloc[idx]
        true_chord = sample['chord_label']
        
        # 提取角度特征
        angles = sample[feature_columns].values
        
        # 预测
        pred_chord, confidence, all_probs = predictor.predict_single(angles)
        
        # 判断正确性
        is_correct = pred_chord == true_chord
        if is_correct:
            correct_count += 1
        
        status = "✅" if is_correct else "❌"
        print(f"   {i+1:2d}. 样本#{idx:4d} | 真实:{true_chord} → 预测:{pred_chord} | 置信度:{confidence:.3f} {status}")
    
    random_accuracy = correct_count / len(random_indices)
    print(f"\n📊 随机样本准确率: {correct_count}/{len(random_indices)} = {random_accuracy:.4f} ({random_accuracy*100:.2f}%)")
    
    # ====== 测试方案2: 专门测试A和C和弦 ======
    print(f"\n🎯 测试方案2: 专门测试A和C和弦各30个样本")
    print("-" * 50)
    
    # 检查A和C和弦样本数量
    a_available = len(df[df['chord_label'] == 'A'])
    c_available = len(df[df['chord_label'] == 'C'])
    
    a_test_count = min(30, a_available)
    c_test_count = min(30, c_available)
    
    if a_available > 0:
        a_samples = df[df['chord_label'] == 'A'].sample(n=a_test_count)
    else:
        a_samples = pd.DataFrame()
        
    if c_available > 0:
        c_samples = df[df['chord_label'] == 'C'].sample(n=c_test_count)
    else:
        c_samples = pd.DataFrame()
    
    def test_chord_samples(samples, chord_name):
        if len(samples) == 0:
            print(f"⚠️  没有{chord_name}和弦样本可供测试")
            return 0, {}
            
        correct = 0
        confusion_count = {}
        
        print(f"\n🎸 测试{chord_name}和弦样本:")
        for i, (idx, sample) in enumerate(samples.iterrows()):
            angles = sample[feature_columns].values
            pred_chord, confidence, all_probs = predictor.predict_single(angles)
            
            is_correct = pred_chord == chord_name
            if is_correct:
                correct += 1
            else:
                confusion_count[pred_chord] = confusion_count.get(pred_chord, 0) + 1
            
            status = "✅" if is_correct else "❌"
            
            # 显示详细信息
            print(f"   {i+1:2d}. 样本#{idx:4d} | 预测:{pred_chord} | 置信度:{confidence:.3f} {status}")
            
            # 如果预测错误，显示概率分布
            if not is_correct:
                print(f"       概率分布: ", end="")
                sorted_probs = sorted(all_probs.items(), key=lambda x: x[1], reverse=True)
                for chord, prob in sorted_probs[:3]:  # 只显示前3个
                    marker = "👈" if chord == pred_chord else ""
                    true_marker = "✅" if chord == chord_name else ""
                    print(f"{chord}:{prob:.3f}{marker}{true_marker} ", end="")
                print()
        
        accuracy = correct / len(samples) if len(samples) > 0 else 0
        print(f"   {chord_name}和弦准确率: {correct}/{len(samples)} = {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        if confusion_count:
            print(f"   主要混淆: ", end="")
            for confused_chord, count in confusion_count.items():
                print(f"{chord_name}→{confused_chord}({count}次) ", end="")
            print()
        
        return accuracy, confusion_count
    
    a_accuracy, a_confusion = test_chord_samples(a_samples, 'A')
    c_accuracy, c_confusion = test_chord_samples(c_samples, 'C')
    
    # ====== 测试方案3: A和C混淆深度分析 ======
    print(f"\n🎯 测试方案3: 检查A和C之间的混淆情况")
    print("-" * 50)
    
    # 检查更大样本的A和C混淆
    a_large_count = min(100, a_available)
    c_large_count = min(100, c_available)
    
    a_to_c_count = 0
    c_to_a_count = 0
    high_conf_errors = []
    
    if a_available > 0:
        print("🔍 检查A和弦误识别为C和弦的情况:")
        a_large_sample = df[df['chord_label'] == 'A'].sample(n=a_large_count)
        
        for idx, sample in a_large_sample.iterrows():
            angles = sample[feature_columns].values
            pred_chord, confidence, all_probs = predictor.predict_single(angles)
            
            if pred_chord == 'C':
                a_to_c_count += 1
                if confidence > 0.8:  # 高置信度错误
                    high_conf_errors.append(('A', 'C', idx, confidence, all_probs))
                print(f"   样本#{idx}: A → C, 置信度:{confidence:.3f}")
    
    if c_available > 0:
        print(f"\n🔍 检查C和弦误识别为A和弦的情况:")
        c_large_sample = df[df['chord_label'] == 'C'].sample(n=c_large_count)
        
        for idx, sample in c_large_sample.iterrows():
            angles = sample[feature_columns].values
            pred_chord, confidence, all_probs = predictor.predict_single(angles)
            
            if pred_chord == 'A':
                c_to_a_count += 1
                if confidence > 0.8:  # 高置信度错误
                    high_conf_errors.append(('C', 'A', idx, confidence, all_probs))
                print(f"   样本#{idx}: C → A, 置信度:{confidence:.3f}")
    
    print(f"\n📊 A和C混淆统计:")
    if a_large_count > 0:
        print(f"   A误识别为C: {a_to_c_count}/{a_large_count} = {a_to_c_count/a_large_count*100:.1f}%")
    if c_large_count > 0:
        print(f"   C误识别为A: {c_to_a_count}/{c_large_count} = {c_to_a_count/c_large_count*100:.1f}%")
    print(f"   高置信度错误: {len(high_conf_errors)} 个")
    
    # 分析高置信度错误
    if high_conf_errors:
        print(f"\n🚨 高置信度错误样本分析:")
        for i, (true_chord, pred_chord, idx, conf, probs) in enumerate(high_conf_errors[:3]):  # 只显示前3个
            print(f"   {i+1}. 样本#{idx}: {true_chord}→{pred_chord}, 置信度:{conf:.3f}")
            print(f"      概率分布: A:{probs['A']:.3f}, C:{probs['C']:.3f}")
    
    # ====== 总结 ======
    print(f"\n🎊 增强版测试总结:")
    print("="*50)
    print(f"   随机样本准确率: {random_accuracy*100:.2f}%")
    if a_available > 0:
        print(f"   A和弦专项准确率: {a_accuracy*100:.2f}%")
    if c_available > 0:
        print(f"   C和弦专项准确率: {c_accuracy*100:.2f}%")
    
    total_confusion = a_to_c_count + c_to_a_count
    total_tested = a_large_count + c_large_count
    if total_tested > 0:
        print(f"   A↔C混淆率: {total_confusion}/{total_tested} = {total_confusion/total_tested*100:.1f}%")
    
    # 给出评估结论
    if random_accuracy > 0.95 and total_confusion < total_tested * 0.05:
        print(f"   ✅ 模型表现优秀！A错误识别为C确实是特例")
    elif total_confusion < total_tested * 0.1:
        print(f"   ✅ A和C混淆率很低，之前的错误识别是偶发情况")
    else:
        print(f"   ⚠️  A和C之间存在一定混淆，可能需要进一步优化")
    
    print(f"\n💡 建议:")
    if random_accuracy > 0.98:
        print(f"   🎉 模型性能优秀，可以投入实际使用")
    elif random_accuracy > 0.95:
        print(f"   👍 模型性能良好，基本满足需求")
    else:
        print(f"   🔧 建议进行模型优化或参数调整")


def basic_test_prediction():
    """测试训练好的模型预测功能 - 增强版"""
    print("🔍 测试训练好的模型预测功能")
    print("="*60)
    
    # 简单的中文字体设置（用于控制台输出）
    import locale
    try:
        locale.setlocale(locale.LC_ALL, 'zh_CN.UTF-8')
    except:
        pass  # 如果设置失败就忽略
    
    model_path = "trained_models/chord_mlp_final.pth"
    csv_path = "angle_results/chord_angle_features_handdgp.csv"
    
    # 详细的文件检查
    print("📂 检查必要文件...")
    print(f"   模型文件: {model_path}")
    model_exists = os.path.exists(model_path)
    print(f"   存在: {'✅' if model_exists else '❌'}")
    
    print(f"   CSV文件: {csv_path}")
    csv_exists = os.path.exists(csv_path)
    print(f"   存在: {'✅' if csv_exists else '❌'}")
    
    if not model_exists:
        print(f"❌ 模型文件不存在: {model_path}")
        print("请先运行 main() 训练模型: python your_script.py")
        return
    
    if not csv_exists:
        print(f"❌ CSV数据文件不存在: {csv_path}")
        print("请先运行角度提取器生成数据")
        print("🔄 回退到基础测试模式...")
        basic_test_prediction(model_path)
        return
    
    # 检查CSV文件内容
    print("\n📊 检查CSV文件内容...")
    try:
        df = pd.read_csv(csv_path)
        print(f"   行数: {len(df)}")
        print(f"   列数: {len(df.columns)}")
        
        if 'chord_label' in df.columns:
            chord_counts = df['chord_label'].value_counts().sort_index()
            print(f"   和弦分布: {dict(chord_counts)}")
        else:
            print("   ❌ 缺少chord_label列")
            print("   🔄 回退到基础测试模式...")
            basic_test_prediction(model_path)
            return
            
    except Exception as e:
        print(f"   ❌ CSV文件读取失败: {e}")
        print("   🔄 回退到基础测试模式...")
        basic_test_prediction(model_path)
        return
    
    # 加载预测器
    print("\n📂 加载训练好的模型...")
    try:
        predictor = ChordPredictor(model_path)
        print("   ✅ 模型加载成功")
    except Exception as e:
        print(f"   ❌ 模型加载失败: {e}")
        return
    
    # 运行增强版测试
    print("\n🚀 开始运行增强版测试...")
    print("="*60)
    
    try:
        print("🔄 调用增强版测试功能...")
        run_enhanced_testing(predictor, csv_path)
        print("\n✅ 增强版测试完成！")
        
    except Exception as e:
        print(f"❌ 增强版测试失败: {e}")
        print(f"错误类型: {type(e).__name__}")
        print(f"错误详情: {str(e)}")
        
        # 打印完整的错误追踪
        import traceback
        print("\n🔍 完整错误追踪:")
        traceback.print_exc()
        
        print("\n🔄 回退到基础测试模式...")
        basic_test_prediction(model_path)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        # 测试预测功能
        basic_test_prediction()
    else:
        # 运行完整训练流程
        main()