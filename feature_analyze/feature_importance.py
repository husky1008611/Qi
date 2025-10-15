#!/usr/bin/env python3
"""
特征权重和重要性分析工具
用于分析神经网络模型中各特征的重要性，特别是新增的食指无名指距离特征
扩展支持：食指-中指、中指-无名指、食指-无名指距离特征
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
import os

class FeatureImportanceAnalyzer:
    """特征重要性分析器"""
    
    def __init__(self, classifier, feature_names):
        self.classifier = classifier
        self.feature_names = feature_names
        self.device = classifier.device
        
    def analyze_first_layer_weights(self, model, model_name):
        """分析第一层权重 - 最直接的特征重要性指标"""
        print(f"\n🔍 分析 {model_name} 第一层权重...")
        
        # 获取第一层权重
        first_layer = None
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                first_layer = module
                break
        
        if first_layer is None:
            print("未找到线性层")
            return None
        
        # 获取权重矩阵 (output_dim, input_dim)
        weights = first_layer.weight.data.cpu().numpy()
        
        # 计算每个特征的重要性（所有输出神经元权重的绝对值平均）
        feature_importance = np.mean(np.abs(weights), axis=0)
        
        # 创建特征重要性数据框
        importance_df = pd.DataFrame({
            'feature_name': self.feature_names,
            'importance': feature_importance,
            'abs_importance': np.abs(feature_importance)
        })
        
        # 按重要性排序
        importance_df = importance_df.sort_values('abs_importance', ascending=False)
        
        # 【修正】更精确的特征识别逻辑
        importance_df['is_index_ring'] = importance_df['feature_name'].str.contains('index_ring') & ~importance_df['feature_name'].str.contains('index_middle') & ~importance_df['feature_name'].str.contains('middle_ring')
        importance_df['is_index_middle'] = importance_df['feature_name'].str.contains('index_middle') & ~importance_df['feature_name'].str.contains('ring')
        importance_df['is_middle_ring'] = importance_df['feature_name'].str.contains('middle_ring') & ~importance_df['feature_name'].str.contains('index')
        importance_df['is_finger_pair'] = importance_df['is_index_ring'] | importance_df['is_index_middle'] | importance_df['is_middle_ring']
        
        # 【调试】输出特征统计以验证
        print(f"   [调试] 特征统计验证:")
        print(f"      食指无名指特征数: {importance_df['is_index_ring'].sum()}")
        print(f"      食指中指特征数: {importance_df['is_index_middle'].sum()}")  
        print(f"      中指无名指特征数: {importance_df['is_middle_ring'].sum()}")
        print(f"      手指对特征总数: {importance_df['is_finger_pair'].sum()}")
        print(f"      总特征数: {len(importance_df)}")
        
        print(f"📊 {model_name} 特征重要性排名（前20）:")
        print("-" * 80)
        for i, (_, row) in enumerate(importance_df.head(20).iterrows()):
            # 扩展标记，但保持原有的index_ring为主要标识
            if row['is_index_ring']:
                marker = "🔥"  # 保持原有标记
            elif row['is_index_middle']:
                marker = "🟦"  # 新增：食指中指
            elif row['is_middle_ring']:
                marker = "🟩"  # 新增：中指无名指
            else:
                marker = "  "
            print(f"{i+1:2d}. {marker} {row['feature_name']:<40} {row['abs_importance']:.6f}")
        
        # 分析新特征表现 - 保持原有变量名和逻辑
        index_ring_features = importance_df[importance_df['is_index_ring']]
        if len(index_ring_features) > 0:
            print(f"\n🎯 食指无名指距离特征分析:")
            print(f"   总数: {len(index_ring_features)}")
            print(f"   平均重要性: {index_ring_features['abs_importance'].mean():.6f}")
            print(f"   最高重要性: {index_ring_features['abs_importance'].max():.6f}")
            
            # 【修正】正确统计进入前N的新特征数量
            top_20_count = len(importance_df.head(20)[importance_df.head(20)['is_index_ring']])
            print(f"   进入前20的数量: {top_20_count} 个")
            
            # 显示最重要的新特征
            print(f"\n🏆 最重要的食指无名指特征（前5）:")
            for i, (_, row) in enumerate(index_ring_features.head(5).iterrows()):
                rank = importance_df.index.get_loc(row.name) + 1
                print(f"   {i+1}. {row['feature_name']:<40} (总排名: {rank:2d})")
        
        # 扩展分析：其他手指对特征
        self._analyze_additional_finger_pairs(importance_df)
        
        return importance_df

    def _analyze_additional_finger_pairs(self, importance_df):
        """分析其他手指对特征（新增方法，不影响原有API）"""
        print(f"\n📈 其他手指对特征分析:")
        
        # 食指中指特征
        index_middle_features = importance_df[importance_df['is_index_middle']]
        if len(index_middle_features) > 0:
            top_20_count = len(importance_df.head(20)[importance_df.head(20)['is_index_middle']])
            print(f"   🟦 食指中指距离特征:")
            print(f"      总数: {len(index_middle_features)}, 平均重要性: {index_middle_features['abs_importance'].mean():.6f}")
            print(f"      进入前20: {top_20_count} 个")
            
            # 显示最重要的食指中指特征
            if len(index_middle_features) > 0:
                best_im_feature = index_middle_features.iloc[0]
                rank_im = importance_df.index.get_loc(best_im_feature.name) + 1
                print(f"      最佳特征: {best_im_feature['feature_name']} (排名: {rank_im})")
        
        # 中指无名指特征
        middle_ring_features = importance_df[importance_df['is_middle_ring']]
        if len(middle_ring_features) > 0:
            top_20_count = len(importance_df.head(20)[importance_df.head(20)['is_middle_ring']])
            print(f"   🟩 中指无名指距离特征:")
            print(f"      总数: {len(middle_ring_features)}, 平均重要性: {middle_ring_features['abs_importance'].mean():.6f}")
            print(f"      进入前20: {top_20_count} 个")
            
            # 显示最重要的中指无名指特征
            if len(middle_ring_features) > 0:
                best_mr_feature = middle_ring_features.iloc[0]
                rank_mr = importance_df.index.get_loc(best_mr_feature.name) + 1
                print(f"      最佳特征: {best_mr_feature['feature_name']} (排名: {rank_mr})")
        
        # 所有手指对特征总结
        all_finger_pairs = importance_df[importance_df['is_finger_pair']]
        if len(all_finger_pairs) > 0:
            top_20_finger_pairs = len(importance_df.head(20)[importance_df.head(20)['is_finger_pair']])
            print(f"   📊 所有手指对特征总计:")
            print(f"      总数: {len(all_finger_pairs)}, 平均重要性: {all_finger_pairs['abs_importance'].mean():.6f}")
            print(f"      进入前20: {top_20_finger_pairs} 个 ({top_20_finger_pairs/20*100:.1f}%)")
            
            # 【修正】与开头统计数据的一致性检查
            expected_total = len(importance_df[importance_df['is_index_ring']]) + len(importance_df[importance_df['is_index_middle']]) + len(importance_df[importance_df['is_middle_ring']])
            if len(all_finger_pairs) != expected_total:
                print(f"   ⚠️  统计不一致: 计算得 {len(all_finger_pairs)} 个，预期 {expected_total} 个")
                print(f"       食指无名指: {len(importance_df[importance_df['is_index_ring']])} 个")
                print(f"       食指中指: {len(importance_df[importance_df['is_index_middle']])} 个") 
                print(f"       中指无名指: {len(importance_df[importance_df['is_middle_ring']])} 个")
    
    def debug_feature_statistics(self):
        """【新增】调试特征统计 - 验证特征识别是否正确"""
        print("🔍 调试特征统计...")
        
        # 统计所有特征名中包含手指对关键词的数量
        all_finger_pair_patterns = []
        index_ring_features = []
        index_middle_features = []
        middle_ring_features = []
        
        for feature_name in self.feature_names:
            # 严格的特征识别
            if 'index_ring' in feature_name and 'index_middle' not in feature_name and 'middle_ring' not in feature_name:
                index_ring_features.append(feature_name)
                all_finger_pair_patterns.append(feature_name)
            elif 'index_middle' in feature_name and 'ring' not in feature_name:
                index_middle_features.append(feature_name)
                all_finger_pair_patterns.append(feature_name)
            elif 'middle_ring' in feature_name and 'index' not in feature_name:
                middle_ring_features.append(feature_name)
                all_finger_pair_patterns.append(feature_name)
        
        print(f"📊 特征统计验证结果:")
        print(f"   食指无名指特征: {len(index_ring_features)} 个")
        print(f"   食指中指特征: {len(index_middle_features)} 个") 
        print(f"   中指无名指特征: {len(middle_ring_features)} 个")
        print(f"   手指对特征总计: {len(all_finger_pair_patterns)} 个")
        print(f"   总特征数: {len(self.feature_names)} 个")
        
        # 显示前几个特征样例
        if index_ring_features:
            print(f"\n📝 食指无名指特征样例（前3个）:")
            for i, feat in enumerate(index_ring_features[:3]):
                print(f"      {i+1}. {feat}")
        
        if index_middle_features:
            print(f"\n📝 食指中指特征样例（前3个）:")
            for i, feat in enumerate(index_middle_features[:3]):
                print(f"      {i+1}. {feat}")
        
        if middle_ring_features:
            print(f"\n📝 中指无名指特征样例（前3个）:")
            for i, feat in enumerate(middle_ring_features[:3]):
                print(f"      {i+1}. {feat}")
        
        return {
            'index_ring_count': len(index_ring_features),
            'index_middle_count': len(index_middle_features),
            'middle_ring_count': len(middle_ring_features),
            'total_finger_pairs': len(all_finger_pair_patterns),
            'total_features': len(self.feature_names)
        }
        """分析其他手指对特征（新增方法，不影响原有API）"""
        print(f"\n📈 其他手指对特征分析:")
        
        # 食指中指特征
        index_middle_features = importance_df[importance_df['is_index_middle']]
        if len(index_middle_features) > 0:
            top_20_count = len(importance_df.head(20)[importance_df.head(20)['is_index_middle']])
            print(f"   🟦 食指中指距离特征:")
            print(f"      总数: {len(index_middle_features)}, 平均重要性: {index_middle_features['abs_importance'].mean():.6f}")
            print(f"      进入前20: {top_20_count} 个")
        
        # 中指无名指特征
        middle_ring_features = importance_df[importance_df['is_middle_ring']]
        if len(middle_ring_features) > 0:
            top_20_count = len(importance_df.head(20)[importance_df.head(20)['is_middle_ring']])
            print(f"   🟩 中指无名指距离特征:")
            print(f"      总数: {len(middle_ring_features)}, 平均重要性: {middle_ring_features['abs_importance'].mean():.6f}")
            print(f"      进入前20: {top_20_count} 个")
        
        # 所有手指对特征总结
        all_finger_pairs = importance_df[importance_df['is_finger_pair']]
        if len(all_finger_pairs) > 0:
            top_20_finger_pairs = len(importance_df.head(20)[importance_df.head(20)['is_finger_pair']])
            print(f"   📊 所有手指对特征总计:")
            print(f"      总数: {len(all_finger_pairs)}, 平均重要性: {all_finger_pairs['abs_importance'].mean():.6f}")
            print(f"      进入前20: {top_20_finger_pairs} 个 ({top_20_finger_pairs/20*100:.1f}%)")
    
    def analyze_all_models(self):
        """分析所有子模型的特征重要性"""
        results = {}
        
        # 分析BF子模型
        if self.classifier.models['barre_submodel'] is not None:
            results['barre_submodel'] = self.analyze_first_layer_weights(
                self.classifier.models['barre_submodel'], 
                "BF子模型 (B vs F)"
            )
        
        # 分析ACDEG子模型  
        if self.classifier.models['normal_submodel'] is not None:
            results['normal_submodel'] = self.analyze_first_layer_weights(
                self.classifier.models['normal_submodel'],
                "ACDEG子模型 (A,C,D,E,G)"
            )
        
        return results
    
    def plot_feature_importance(self, importance_results, save_dir="feature_analysis"):
        """绘制特征重要性图表"""
        os.makedirs(save_dir, exist_ok=True)
        
        for model_name, importance_df in importance_results.items():
            if importance_df is None:
                continue
                
            # 获取前30个最重要的特征
            top_features = importance_df.head(30)
            
            plt.figure(figsize=(12, 10))
            
            # 设置颜色：扩展颜色方案，但保持index_ring为红色主色调
            colors = []
            for _, row in top_features.iterrows():
                if row['is_index_ring']:
                    colors.append('red')  # 保持原有颜色
                elif row['is_index_middle']:
                    colors.append('dodgerblue')  # 食指中指
                elif row['is_middle_ring']:
                    colors.append('forestgreen')  # 中指无名指
                else:
                    colors.append('skyblue')  # 其他特征
            
            # 绘制水平条形图
            bars = plt.barh(range(len(top_features)), top_features['abs_importance'], color=colors)
            
            # 设置标签
            plt.yticks(range(len(top_features)), top_features['feature_name'], fontsize=8)
            plt.xlabel('特征重要性 (第一层权重绝对值平均)')
            plt.title(f'{model_name} - 特征重要性分析\n🔥食指无名指 🟦食指中指 🟩中指无名指 🔵其他特征')
            plt.gca().invert_yaxis()  # 最重要的在顶部
            
            # 添加数值标签
            for i, bar in enumerate(bars):
                width = bar.get_width()
                plt.text(width + width*0.01, bar.get_y() + bar.get_height()/2, 
                        f'{width:.4f}', ha='left', va='center', fontsize=7)
            
            plt.tight_layout()
            
            # 保存图片
            plot_path = f"{save_dir}/{model_name}_feature_importance.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            print(f"📈 {model_name} 重要性图表已保存: {plot_path}")
            plt.show()
    
    def permutation_importance(self, model, X_test, y_test, model_name, n_repeats=5):
        """排列重要性分析 - 更准确但计算量大"""
        print(f"\n🔀 计算 {model_name} 排列重要性（可能需要几分钟）...")
        
        model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_test).to(self.device)
            y_tensor = torch.LongTensor(y_test).to(self.device)
            
            # 基线准确率
            outputs = model(X_tensor)
            _, predicted = torch.max(outputs, 1)
            baseline_acc = (predicted == y_tensor).float().mean().item()
        
        importance_scores = []
        
        for feature_idx in range(X_test.shape[1]):
            scores = []
            
            for _ in range(n_repeats):
                # 复制数据并打乱指定特征
                X_permuted = X_test.copy()
                X_permuted[:, feature_idx] = np.random.permutation(X_permuted[:, feature_idx])
                
                # 计算打乱后的准确率
                with torch.no_grad():
                    X_perm_tensor = torch.FloatTensor(X_permuted).to(self.device)
                    outputs = model(X_perm_tensor)
                    _, predicted = torch.max(outputs, 1)
                    perm_acc = (predicted == y_tensor).float().mean().item()
                
                # 重要性 = 基线准确率 - 打乱后准确率
                importance = baseline_acc - perm_acc
                scores.append(importance)
            
            importance_scores.append(np.mean(scores))
        
        # 创建结果数据框
        perm_df = pd.DataFrame({
            'feature_name': self.feature_names,
            'permutation_importance': importance_scores
        })
        perm_df = perm_df.sort_values('permutation_importance', ascending=False)
        # 【修正】统一特征识别逻辑
        perm_df['is_index_ring'] = perm_df['feature_name'].str.contains('index_ring') & ~perm_df['feature_name'].str.contains('index_middle') & ~perm_df['feature_name'].str.contains('middle_ring')
        perm_df['is_index_middle'] = perm_df['feature_name'].str.contains('index_middle') & ~perm_df['feature_name'].str.contains('ring')
        perm_df['is_middle_ring'] = perm_df['feature_name'].str.contains('middle_ring') & ~perm_df['feature_name'].str.contains('index')
        
        print(f"📊 {model_name} 排列重要性排名（前15）:")
        print("-" * 80)
        for i, (_, row) in enumerate(perm_df.head(15).iterrows()):
            if row['is_index_ring']:
                marker = "🔥"  # 保持原有标记
            elif row['is_index_middle']:
                marker = "🟦"
            elif row['is_middle_ring']:
                marker = "🟩"
            else:
                marker = "  "
            print(f"{i+1:2d}. {marker} {row['feature_name']:<40} {row['permutation_importance']:.6f}")
        
        return perm_df
    
    def compare_feature_groups(self, importance_results):
        """比较不同特征组的表现"""
        print(f"\n📋 特征组表现对比:")
        print("=" * 60)
        
        for model_name, importance_df in importance_results.items():
            if importance_df is None:
                continue
                
            print(f"\n🎯 {model_name}:")
            
            # 分组分析 - 保持原有的index_ring_features变量名
            index_ring_features = importance_df[importance_df['is_index_ring']]
            other_features = importance_df[~importance_df['is_index_ring']]
            
            # 【修正】正确计算前N名中新特征的占比
            top_10_features = importance_df.head(10)
            top_20_features = importance_df.head(20)
            top_50_features = importance_df.head(50)
            
            top_10_new_count = len(top_10_features[top_10_features['is_index_ring']])
            top_20_new_count = len(top_20_features[top_20_features['is_index_ring']])
            top_50_new_count = len(top_50_features[top_50_features['is_index_ring']])
            
            print(f"   食指无名指距离特征:")
            print(f"      数量: {len(index_ring_features)}")
            print(f"      平均重要性: {index_ring_features['abs_importance'].mean():.6f}")
            print(f"      进入前10: {top_10_new_count} 个 ({top_10_new_count/10*100:.1f}%)")
            print(f"      进入前20: {top_20_new_count} 个 ({top_20_new_count/20*100:.1f}%)")
            print(f"      进入前50: {top_50_new_count} 个 ({top_50_new_count/min(50,len(importance_df))*100:.1f}%)")
            
            # 扩展分析：其他手指对特征
            if 'is_index_middle' in importance_df.columns:
                index_middle_features = importance_df[importance_df['is_index_middle']]
                if len(index_middle_features) > 0:
                    top_20_im_count = len(top_20_features[top_20_features['is_index_middle']])
                    print(f"   食指中指距离特征:")
                    print(f"      数量: {len(index_middle_features)}")
                    print(f"      平均重要性: {index_middle_features['abs_importance'].mean():.6f}")
                    print(f"      进入前20: {top_20_im_count} 个 ({top_20_im_count/20*100:.1f}%)")
            
            if 'is_middle_ring' in importance_df.columns:
                middle_ring_features = importance_df[importance_df['is_middle_ring']]
                if len(middle_ring_features) > 0:
                    top_20_mr_count = len(top_20_features[top_20_features['is_middle_ring']])
                    print(f"   中指无名指距离特征:")
                    print(f"      数量: {len(middle_ring_features)}")
                    print(f"      平均重要性: {middle_ring_features['abs_importance'].mean():.6f}")
                    print(f"      进入前20: {top_20_mr_count} 个 ({top_20_mr_count/20*100:.1f}%)")
            
            # 所有手指对特征总计
            if 'is_finger_pair' in importance_df.columns:
                all_finger_pairs = importance_df[importance_df['is_finger_pair']]
                if len(all_finger_pairs) > 0:
                    top_20_fp_count = len(top_20_features[top_20_features['is_finger_pair']])
                    print(f"   所有手指对特征总计:")
                    print(f"      数量: {len(all_finger_pairs)}")
                    print(f"      平均重要性: {all_finger_pairs['abs_importance'].mean():.6f}")
                    print(f"      进入前20: {top_20_fp_count} 个 ({top_20_fp_count/20*100:.1f}%)")
            
            print(f"   其他特征:")
            print(f"      数量: {len(other_features)}")  
            print(f"      平均重要性: {other_features['abs_importance'].mean():.6f}")
    
    def generate_report(self, save_dir="feature_analysis"):
        """生成完整的特征分析报告"""
        print("🎯 生成特征重要性分析报告...")
        
        # 分析所有模型
        importance_results = self.analyze_all_models()
        
        # 绘制图表
        self.plot_feature_importance(importance_results, save_dir)
        
        # 对比分析
        self.compare_feature_groups(importance_results)
        
        # 保存详细结果
        for model_name, importance_df in importance_results.items():
            if importance_df is not None:
                csv_path = f"{save_dir}/{model_name}_feature_importance.csv"
                importance_df.to_csv(csv_path, index=False)
                print(f"💾 {model_name} 详细结果已保存: {csv_path}")
        
        return importance_results

# 【新增】独立的特征统计验证函数
def validate_feature_statistics(feature_names):
    """在模型分析前验证特征统计是否正确"""
    print("🔍 验证特征统计...")
    
    # 直接实现特征统计逻辑，不依赖分析器类
    all_finger_pair_patterns = []
    index_ring_features = []
    index_middle_features = []
    middle_ring_features = []
    
    for feature_name in feature_names:
        # 严格的特征识别
        if 'index_ring' in feature_name and 'index_middle' not in feature_name and 'middle_ring' not in feature_name:
            index_ring_features.append(feature_name)
            all_finger_pair_patterns.append(feature_name)
        elif 'index_middle' in feature_name and 'ring' not in feature_name:
            index_middle_features.append(feature_name)
            all_finger_pair_patterns.append(feature_name)
        elif 'middle_ring' in feature_name and 'index' not in feature_name:
            middle_ring_features.append(feature_name)
            all_finger_pair_patterns.append(feature_name)
    
    stats = {
        'index_ring_count': len(index_ring_features),
        'index_middle_count': len(index_middle_features),
        'middle_ring_count': len(middle_ring_features),
        'total_finger_pairs': len(all_finger_pair_patterns),
        'total_features': len(feature_names)
    }
    
    print(f"📊 特征统计验证结果:")
    print(f"   食指无名指特征: {stats['index_ring_count']} 个")
    print(f"   食指中指特征: {stats['index_middle_count']} 个") 
    print(f"   中指无名指特征: {stats['middle_ring_count']} 个")
    print(f"   手指对特征总计: {stats['total_finger_pairs']} 个")
    print(f"   总特征数: {stats['total_features']} 个")
    
    # 显示前几个特征样例
    if index_ring_features:
        print(f"\n📝 食指无名指特征样例（前3个）:")
        for i, feat in enumerate(index_ring_features[:3]):
            print(f"      {i+1}. {feat}")
    
    if index_middle_features:
        print(f"\n📝 食指中指特征样例（前3个）:")
        for i, feat in enumerate(index_middle_features[:3]):
            print(f"      {i+1}. {feat}")
    
    if middle_ring_features:
        print(f"\n📝 中指无名指特征样例（前3个）:")
        for i, feat in enumerate(middle_ring_features[:3]):
            print(f"      {i+1}. {feat}")
    
    # 检查是否有统计不一致
    total_calculated = stats['index_ring_count'] + stats['index_middle_count'] + stats['middle_ring_count']
    
    if total_calculated != stats['total_finger_pairs']:
        print(f"\n⚠️  发现统计不一致:")
        print(f"   分项统计总和: {total_calculated}")
        print(f"   直接统计结果: {stats['total_finger_pairs']}")
        print(f"   建议检查特征命名规范")
        
        # 查找可能重复的特征
        all_individual = set(index_ring_features + index_middle_features + middle_ring_features)
        if len(all_individual) != total_calculated:
            print(f"   可能存在重复特征: {total_calculated - len(all_individual)} 个")
    else:
        print(f"\n✅ 特征统计一致性检查通过")
    
    return stats

# 使用示例 - 保持原有函数名
def analyze_trained_model(classifier):
    """分析已训练的分类器"""
    analyzer = FeatureImportanceAnalyzer(classifier, classifier.feature_names)
    results = analyzer.generate_report()
    return results

# 在训练完成后调用的函数 - 保持原有函数名
def check_new_features_effectiveness(classifier, X_test=None, y_test=None):
    """检查新特征的有效性"""
    print("🔍 检查食指无名指距离特征的有效性...")
    print("   扩展支持：食指-中指、中指-无名指、食指-无名指")
    
    # 【修正】直接调用独立的验证函数
    debug_stats = validate_feature_statistics(classifier.feature_names)
    
    analyzer = FeatureImportanceAnalyzer(classifier, classifier.feature_names)
    
    # 基础权重分析
    importance_results = analyzer.analyze_all_models()
    
    # 如果有测试数据，进行排列重要性分析
    if X_test is not None and y_test is not None:
        if classifier.models['barre_submodel'] is not None:
            analyzer.permutation_importance(
                classifier.models['barre_submodel'], 
                X_test, y_test, "BF子模型"
            )
        
        if classifier.models['normal_submodel'] is not None:
            analyzer.permutation_importance(
                classifier.models['normal_submodel'],
                X_test, y_test, "ACDEG子模型"  
            )
    
    # 生成图表和报告
    analyzer.plot_feature_importance(importance_results)
    analyzer.compare_feature_groups(importance_results)
    
    return importance_results