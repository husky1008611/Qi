import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from typing import Dict, List, Tuple, Optional, Union
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
from statsmodels.stats.multicomp import pairwise_tukeyhsd
import itertools

warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class ChordInterGroupAnalyzer:
    """
    和弦组间差异分析器
    专门用于分析不同和弦之间的技术特征差异和可区分性
    """
    
    def __init__(self, figsize_base=(12, 8), random_state=42):
        self.figsize_base = figsize_base
        self.random_state = random_state
        
        # 和弦颜色配置（一致性）
        self.chord_colors = {
            'A': '#FF6B6B',  # 红色
            'B': '#4ECDC4',  # 青色 
            'C': '#45B7D1',  # 蓝色
            'D': '#96CEB4',  # 绿色
            'E': '#FFEAA7',  # 黄色
            'F': '#DDA0DD',  # 紫色
            'G': '#98D8C8'   # 薄荷绿
        }
        
        # 和弦理论信息
        self.chord_theory = {
            'A': {'difficulty': 1, 'type': 'open', 'barre': False, 'fingers': 3, 'fret_span': 2},
            'B': {'difficulty': 4, 'type': 'barre', 'barre': True, 'fingers': 4, 'fret_span': 4},
            'C': {'difficulty': 1, 'type': 'open', 'barre': False, 'fingers': 3, 'fret_span': 3},
            'D': {'difficulty': 2, 'type': 'open', 'barre': False, 'fingers': 3, 'fret_span': 3},
            'E': {'difficulty': 1, 'type': 'open', 'barre': False, 'fingers': 3, 'fret_span': 2},
            'F': {'difficulty': 3, 'type': 'barre', 'barre': True, 'fingers': 4, 'fret_span': 3},
            'G': {'difficulty': 2, 'type': 'open', 'barre': False, 'fingers': 4, 'fret_span': 3}
        }
        
        # 特征分组
        self.feature_groups = {
            'barre_detection': ['index_pip_angle', 'index_straightness', 'finger_spread_uniformity', 
                               'multi_finger_height_variance'],
            'barre_submodel': ['pinky_activation', 'barre_finger_alignment', 'index_pinky_cooperation'],
            'normal_submodel': ['three_finger_triangle', 'finger_tip_height_sequence', 'adjacent_finger_gap'],
            'ambiguity': ['ambiguity', 'transition_gesture', 'incomplete_gesture', 'gesture_stability'],
            'legacy_position': ['tip_height', 'height_gradient', 'tip_distance'],
            'legacy_angle': ['angle', 'angle_variance']
        }
        
        # 统计显著性阈值
        self.significance_levels = {
            'highly_significant': 0.001,
            'very_significant': 0.01,
            'significant': 0.05,
            'marginally_significant': 0.1
        }
    
    def load_and_prepare_data(self, csv_path: str) -> Tuple[pd.DataFrame, List[str]]:
        """加载并准备数据"""
        print("📊 Loading and preparing data for inter-group analysis...")
        
        df = pd.read_csv(csv_path)
        print(f"✅ Loaded {len(df)} samples with {len(df.columns)} features")
        
        # 统计各和弦样本数
        chord_counts = df['chord_label'].value_counts().sort_index()
        print(f"\n🎸 Chord sample distribution:")
        for chord, count in chord_counts.items():
            print(f"   {chord}: {count} samples")
        
        # 识别特征列
        exclude_columns = ['sample_id', 'json_file', 'chord_label', 'original_sample_name', 
                          'detection_confidence', 'detection_method', 'coordinate_system',
                          'chord_group', 'uses_pinky']
        
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        print(f"🔍 Identified {len(feature_columns)} feature columns")
        
        # 数据预处理
        df_clean = self._preprocess_data(df, feature_columns)
        
        return df_clean, feature_columns
    
    def _preprocess_data(self, df: pd.DataFrame, feature_columns: List[str]) -> pd.DataFrame:
        """数据预处理"""
        df_clean = df.copy()
        
        # 处理缺失值和异常值
        for col in feature_columns:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())
            
            # 处理极端异常值（使用IQR方法）
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR
            
            df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
        
        print(f"✅ Data preprocessing completed")
        return df_clean
    
    def perform_comprehensive_inter_group_analysis(self, df: pd.DataFrame, feature_columns: List[str]) -> Dict:
        """执行全面的组间差异分析"""
        print("\n" + "="*80)
        print("🔍 COMPREHENSIVE INTER-GROUP ANALYSIS")
        print("="*80)
        
        analysis_results = {}
        
        # 1. 描述性统计分析
        print("\n📊 Step 1: Descriptive Statistics Analysis...")
        analysis_results['descriptive_stats'] = self._analyze_descriptive_statistics(df, feature_columns)
        
        # 2. 统计显著性检验
        print("\n📈 Step 2: Statistical Significance Testing...")
        analysis_results['significance_tests'] = self._perform_significance_tests(df, feature_columns)
        
        # 3. 效应大小分析
        print("\n📏 Step 3: Effect Size Analysis...")
        analysis_results['effect_sizes'] = self._calculate_effect_sizes(df, feature_columns)
        
        # 4. 主成分分析和降维可视化
        print("\n🎯 Step 4: Dimensionality Reduction Analysis...")
        analysis_results['dimensionality_analysis'] = self._perform_dimensionality_analysis(df, feature_columns)
        
        # 5. 判别分析
        print("\n🎯 Step 5: Discriminant Analysis...")
        analysis_results['discriminant_analysis'] = self._perform_discriminant_analysis(df, feature_columns)
        
        # 6. 特征重要性分析
        print("\n⭐ Step 6: Feature Importance Analysis...")
        analysis_results['feature_importance'] = self._analyze_feature_importance(df, feature_columns)
        
        # 7. 组间距离分析
        print("\n📐 Step 7: Inter-group Distance Analysis...")
        analysis_results['distance_analysis'] = self._analyze_inter_group_distances(df, feature_columns)
        
        # 8. 成对比较分析
        print("\n🔄 Step 8: Pairwise Comparison Analysis...")
        analysis_results['pairwise_comparisons'] = self._perform_pairwise_comparisons(df, feature_columns)
        
        print("\n✅ Comprehensive inter-group analysis completed!")
        return analysis_results
    
    def _analyze_descriptive_statistics(self, df: pd.DataFrame, feature_columns: List[str]) -> Dict:
        """描述性统计分析"""
        stats_by_chord = {}
        
        for chord in sorted(df['chord_label'].unique()):
            chord_data = df[df['chord_label'] == chord][feature_columns]
            
            stats_by_chord[chord] = {
                'sample_count': len(chord_data),
                'mean': chord_data.mean().to_dict(),
                'std': chord_data.std().to_dict(),
                'median': chord_data.median().to_dict(),
                'q25': chord_data.quantile(0.25).to_dict(),
                'q75': chord_data.quantile(0.75).to_dict(),
                'coefficient_of_variation': (chord_data.std() / chord_data.mean()).to_dict()
            }
        
        # 计算总体统计
        overall_stats = {
            'total_samples': len(df),
            'features_count': len(feature_columns),
            'chords_count': len(df['chord_label'].unique()),
            'sample_distribution': df['chord_label'].value_counts().to_dict()
        }
        
        return {
            'by_chord': stats_by_chord,
            'overall': overall_stats
        }
    
    def _perform_significance_tests(self, df: pd.DataFrame, feature_columns: List[str]) -> Dict:
        """执行统计显著性检验"""
        significance_results = {}
        
        # ANOVA测试每个特征在不同和弦间的差异
        for feature in feature_columns:
            groups = [df[df['chord_label'] == chord][feature].values 
                     for chord in sorted(df['chord_label'].unique())]
            
            # 过滤空组
            groups = [group for group in groups if len(group) > 0]
            
            if len(groups) >= 2:
                f_stat, p_value = stats.f_oneway(*groups)
                
                # 确定显著性级别
                significance_level = 'not_significant'
                for level, threshold in self.significance_levels.items():
                    if p_value < threshold:
                        significance_level = level
                        break
                
                significance_results[feature] = {
                    'f_statistic': f_stat,
                    'p_value': p_value,
                    'significance_level': significance_level,
                    'is_significant': p_value < 0.05
                }
        
        # 计算显著特征统计
        significant_features = [f for f, result in significance_results.items() 
                              if result['is_significant']]
        
        summary = {
            'total_features_tested': len(feature_columns),
            'significant_features_count': len(significant_features),
            'significant_features_ratio': len(significant_features) / len(feature_columns),
            'significant_features': significant_features
        }
        
        return {
            'by_feature': significance_results,
            'summary': summary
        }
    
    def _calculate_effect_sizes(self, df: pd.DataFrame, feature_columns: List[str]) -> Dict:
        """计算效应大小"""
        effect_sizes = {}
        
        for feature in feature_columns:
            groups = []
            chord_labels = []
            
            for chord in sorted(df['chord_label'].unique()):
                chord_data = df[df['chord_label'] == chord][feature].values
                if len(chord_data) > 0:
                    groups.append(chord_data)
                    chord_labels.append(chord)
            
            if len(groups) >= 2:
                # 计算eta squared (效应大小)
                all_data = np.concatenate(groups)
                grand_mean = np.mean(all_data)
                
                # 组间平方和
                ss_between = sum(len(group) * (np.mean(group) - grand_mean) ** 2 
                               for group in groups)
                
                # 总平方和
                ss_total = sum((x - grand_mean) ** 2 for x in all_data)
                
                eta_squared = ss_between / ss_total if ss_total > 0 else 0
                
                # 效应大小解释
                if eta_squared >= 0.14:
                    effect_interpretation = 'Large effect'
                elif eta_squared >= 0.06:
                    effect_interpretation = 'Medium effect'
                elif eta_squared >= 0.01:
                    effect_interpretation = 'Small effect'
                else:
                    effect_interpretation = 'Negligible effect'
                
                effect_sizes[feature] = {
                    'eta_squared': eta_squared,
                    'effect_interpretation': effect_interpretation,
                    'group_means': {chord: np.mean(group) 
                                  for chord, group in zip(chord_labels, groups)}
                }
        
        return effect_sizes
    
    def _perform_dimensionality_analysis(self, df: pd.DataFrame, feature_columns: List[str]) -> Dict:
        """降维分析"""
        # 准备数据
        X = df[feature_columns].values
        y = df['chord_label'].values
        
        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # PCA分析
        pca = PCA(random_state=self.random_state)
        X_pca = pca.fit_transform(X_scaled)
        
        # 计算累积方差解释比例
        cumulative_variance = np.cumsum(pca.explained_variance_ratio_)
        n_components_90 = np.argmax(cumulative_variance >= 0.90) + 1
        n_components_95 = np.argmax(cumulative_variance >= 0.95) + 1
        
        # LDA分析（如果可能）
        lda_results = None
        try:
            lda = LinearDiscriminantAnalysis()
            X_lda = lda.fit_transform(X_scaled, y)
            
            lda_results = {
                'n_components': X_lda.shape[1],
                'explained_variance_ratio': lda.explained_variance_ratio_,
                'transformed_data': X_lda,
                'feature_importance': np.abs(lda.coef_).mean(axis=0)
            }
        except Exception as e:
            print(f"⚠️ LDA analysis failed: {e}")
        
        return {
            'pca': {
                'explained_variance_ratio': pca.explained_variance_ratio_,
                'cumulative_variance': cumulative_variance,
                'n_components_90_variance': n_components_90,
                'n_components_95_variance': n_components_95,
                'components': pca.components_,
                'transformed_data': X_pca,
                'feature_loadings': pca.components_.T * np.sqrt(pca.explained_variance_)
            },
            'lda': lda_results,
            'scaler_params': {
                'mean': scaler.mean_,
                'scale': scaler.scale_
            }
        }
    
    def _perform_discriminant_analysis(self, df: pd.DataFrame, feature_columns: List[str]) -> Dict:
        """判别分析"""
        X = df[feature_columns].values
        y = df['chord_label'].values
        
        # 标准化数据
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # 随机森林分类器
        rf_classifier = RandomForestClassifier(
            n_estimators=100, 
            random_state=self.random_state,
            max_depth=10
        )
        
        # 交叉验证
        cv_scores = cross_val_score(rf_classifier, X_scaled, y, cv=5)
        
        # 训练完整模型
        rf_classifier.fit(X_scaled, y)
        y_pred = rf_classifier.predict(X_scaled)
        
        # 混淆矩阵
        conf_matrix = confusion_matrix(y, y_pred)
        
        # 分类报告
        class_report = classification_report(y, y_pred, output_dict=True)
        
        return {
            'classification_accuracy': {
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'training_accuracy': rf_classifier.score(X_scaled, y),
                'cv_scores': cv_scores.tolist()
            },
            'confusion_matrix': conf_matrix,
            'classification_report': class_report,
            'feature_importance_rf': dict(zip(feature_columns, rf_classifier.feature_importances_))
        }
    
    def _analyze_feature_importance(self, df: pd.DataFrame, feature_columns: List[str]) -> Dict:
        """特征重要性分析"""
        importance_analysis = {}
        
        # 基于方差的重要性
        feature_variances = {}
        for feature in feature_columns:
            chord_means = []
            for chord in sorted(df['chord_label'].unique()):
                chord_data = df[df['chord_label'] == chord][feature]
                if len(chord_data) > 0:
                    chord_means.append(chord_data.mean())
            
            if len(chord_means) > 1:
                feature_variances[feature] = np.var(chord_means)
        
        # 标准化方差重要性
        max_variance = max(feature_variances.values()) if feature_variances else 1
        normalized_variance_importance = {
            feature: variance / max_variance 
            for feature, variance in feature_variances.items()
        }
        
        # 按特征组汇总重要性
        group_importance = {}
        for group_name, group_features in self.feature_groups.items():
            group_scores = [normalized_variance_importance.get(feature, 0) 
                          for feature in group_features if feature in feature_columns]
            if group_scores:
                group_importance[group_name] = {
                    'mean_importance': np.mean(group_scores),
                    'max_importance': np.max(group_scores),
                    'feature_count': len(group_scores),
                    'total_importance': np.sum(group_scores)
                }
        
        # 排序特征
        top_features = sorted(normalized_variance_importance.items(), 
                            key=lambda x: x[1], reverse=True)[:20]
        
        return {
            'variance_based': normalized_variance_importance,
            'group_importance': group_importance,
            'top_features': top_features,
            'feature_ranking': {feature: rank + 1 
                              for rank, (feature, _) in enumerate(top_features)}
        }
    
    def _analyze_inter_group_distances(self, df: pd.DataFrame, feature_columns: List[str]) -> Dict:
        """组间距离分析"""
        # 计算每个和弦的中心点
        chord_centers = {}
        for chord in sorted(df['chord_label'].unique()):
            chord_data = df[df['chord_label'] == chord][feature_columns]
            if len(chord_data) > 0:
                chord_centers[chord] = chord_data.mean().values
        
        # 计算距离矩阵
        chords = list(chord_centers.keys())
        centers_matrix = np.array([chord_centers[chord] for chord in chords])
        
        # 欧氏距离
        distance_matrix = squareform(pdist(centers_matrix, metric='euclidean'))
        
        # 标准化距离（相对于最大距离）
        max_distance = np.max(distance_matrix)
        normalized_distance_matrix = distance_matrix / max_distance if max_distance > 0 else distance_matrix
        
        # 寻找最相似和最不同的和弦对
        distance_pairs = []
        for i in range(len(chords)):
            for j in range(i + 1, len(chords)):
                distance_pairs.append({
                    'chord_pair': (chords[i], chords[j]),
                    'distance': distance_matrix[i, j],
                    'normalized_distance': normalized_distance_matrix[i, j]
                })
        
        # 排序
        distance_pairs.sort(key=lambda x: x['distance'])
        
        return {
            'chord_centers': chord_centers,
            'distance_matrix': distance_matrix,
            'normalized_distance_matrix': normalized_distance_matrix,
            'chord_labels': chords,
            'most_similar_pairs': distance_pairs[:3],
            'most_different_pairs': distance_pairs[-3:],
            'all_pairs': distance_pairs
        }
    
    def _perform_pairwise_comparisons(self, df: pd.DataFrame, feature_columns: List[str]) -> Dict:
        """成对比较分析"""
        pairwise_results = {}
        
        # 为每个特征进行成对t检验
        for feature in feature_columns[:10]:  # 限制数量避免过多计算
            feature_results = {}
            
            chords = sorted(df['chord_label'].unique())
            for i in range(len(chords)):
                for j in range(i + 1, len(chords)):
                    chord1, chord2 = chords[i], chords[j]
                    
                    data1 = df[df['chord_label'] == chord1][feature].dropna()
                    data2 = df[df['chord_label'] == chord2][feature].dropna()
                    
                    if len(data1) > 1 and len(data2) > 1:
                        # t检验
                        t_stat, p_value = stats.ttest_ind(data1, data2)
                        
                        # 效应大小 (Cohen's d)
                        pooled_std = np.sqrt(((len(data1) - 1) * data1.var() + 
                                            (len(data2) - 1) * data2.var()) / 
                                           (len(data1) + len(data2) - 2))
                        
                        cohens_d = (data1.mean() - data2.mean()) / pooled_std if pooled_std > 0 else 0
                        
                        feature_results[f"{chord1}_vs_{chord2}"] = {
                            't_statistic': t_stat,
                            'p_value': p_value,
                            'cohens_d': cohens_d,
                            'mean_difference': data1.mean() - data2.mean(),
                            'significant': p_value < 0.05
                        }
            
            pairwise_results[feature] = feature_results
        
        return pairwise_results
    
    def visualize_inter_group_analysis(self, df: pd.DataFrame, feature_columns: List[str], 
                                     analysis_results: Dict, save_dir: Optional[str] = None):
        """可视化组间差异分析结果"""
        if save_dir:
            save_path = Path(save_dir)
            save_path.mkdir(parents=True, exist_ok=True)
        
        # 1. PCA可视化
        self._plot_pca_visualization(df, feature_columns, analysis_results, save_dir)
        
        # 2. 特征重要性可视化
        self._plot_feature_importance(analysis_results, save_dir)
        
        # 3. 组间距离热力图
        self._plot_distance_heatmap(analysis_results, save_dir)
        
        # 4. 特征分布箱线图
        self._plot_feature_distributions(df, feature_columns, save_dir)
        
        # 5. 效应大小可视化
        self._plot_effect_sizes(analysis_results, save_dir)
        
        # 6. 判别分析结果
        self._plot_discriminant_results(analysis_results, save_dir)
    
    def _plot_pca_visualization(self, df: pd.DataFrame, feature_columns: List[str], 
                               analysis_results: Dict, save_dir: Optional[str] = None):
        """PCA可视化"""
        pca_data = analysis_results['dimensionality_analysis']['pca']
        X_pca = pca_data['transformed_data']
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
        
        # PC1 vs PC2 散点图
        chords = sorted(df['chord_label'].unique())
        for chord in chords:
            mask = df['chord_label'] == chord
            ax1.scatter(X_pca[mask, 0], X_pca[mask, 1], 
                       c=self.chord_colors.get(chord, 'gray'), 
                       label=f'{chord} chord', alpha=0.7, s=60)
        
        ax1.set_xlabel(f'PC1 ({pca_data["explained_variance_ratio"][0]:.1%} variance)')
        ax1.set_ylabel(f'PC2 ({pca_data["explained_variance_ratio"][1]:.1%} variance)')
        ax1.set_title('PCA: Chord Distribution in 2D Space')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 方差解释比例
        ax2.plot(range(1, len(pca_data['explained_variance_ratio']) + 1), 
                pca_data['cumulative_variance'], 'bo-')
        ax2.axhline(y=0.90, color='red', linestyle='--', alpha=0.7, label='90% variance')
        ax2.axhline(y=0.95, color='orange', linestyle='--', alpha=0.7, label='95% variance')
        ax2.set_xlabel('Number of Components')
        ax2.set_ylabel('Cumulative Explained Variance')
        ax2.set_title('PCA: Cumulative Variance Explained')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 特征加载图
        loadings = pca_data['feature_loadings']
        feature_names = feature_columns[:10]  # 显示前10个特征
        
        x_pos = np.arange(len(feature_names))
        ax3.barh(x_pos, loadings[:len(feature_names), 0], alpha=0.7, color='skyblue', label='PC1')
        ax3.barh(x_pos, loadings[:len(feature_names), 1], alpha=0.7, color='lightcoral', label='PC2')
        ax3.set_yticks(x_pos)
        ax3.set_yticklabels([name[:15] + '...' if len(name) > 15 else name for name in feature_names])
        ax3.set_xlabel('Loading Values')
        ax3.set_title('Feature Loadings on PC1 and PC2')
        ax3.legend()
        ax3.grid(True, alpha=0.3)
        
        # PC1 vs PC3 散点图
        if X_pca.shape[1] > 2:
            for chord in chords:
                mask = df['chord_label'] == chord
                ax4.scatter(X_pca[mask, 0], X_pca[mask, 2], 
                           c=self.chord_colors.get(chord, 'gray'), 
                           label=f'{chord} chord', alpha=0.7, s=60)
            
            ax4.set_xlabel(f'PC1 ({pca_data["explained_variance_ratio"][0]:.1%} variance)')
            ax4.set_ylabel(f'PC3 ({pca_data["explained_variance_ratio"][2]:.1%} variance)')
            ax4.set_title('PCA: PC1 vs PC3 Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        else:
            ax4.text(0.5, 0.5, 'Not enough components\nfor PC3 visualization', 
                    ha='center', va='center', transform=ax4.transAxes)
            ax4.set_title('PC3 Not Available')
        
        plt.tight_layout()
        
        if save_dir:
            plt.savefig(Path(save_dir) / "pca_analysis.png", dpi=300, bbox_inches='tight')
            print(f"💾 PCA visualization saved")
        
        plt.show()
    
    def _plot_feature_importance(self, analysis_results: Dict, save_dir: Optional[str] = None):
        """特征重要性可视化"""
        importance_data = analysis_results['feature_importance']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 顶级特征重要性
        top_features = importance_data['top_features'][:15]
        features, scores = zip(*top_features)
        
        y_pos = np.arange(len(features))
        ax1.barh(y_pos, scores, color='lightblue', alpha=0.8)
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels([f[:20] + '...' if len(f) > 20 else f for f in features])
        ax1.set_xlabel('Importance Score (Normalized Variance)')
        ax1.set_title('Top 15 Most Discriminative Features')
        ax1.grid(True, alpha=0.3)
        
        # 特征组重要性
        group_importance = importance_data['group_importance']
        groups = list(group_importance.keys())
        group_scores = [group_importance[group]['mean_importance'] for group in groups]
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(groups)))
        bars = ax2.bar(groups, group_scores, color=colors, alpha=0.8)
        ax2.set_ylabel('Mean Importance Score')
        ax2.set_title('Feature Group Importance')
        ax2.tick_params(axis='x', rotation=45)
        ax2.grid(True, alpha=0.3)
        
        # 添加数值标签
        for bar, score in zip(bars, group_scores):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{score:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_dir:
            plt.savefig(Path(save_dir) / "feature_importance.png", dpi=300, bbox_inches='tight')
            print(f"💾 Feature importance visualization saved")
        
        plt.show()
    
    def _plot_distance_heatmap(self, analysis_results: Dict, save_dir: Optional[str] = None):
        """组间距离热力图"""
        distance_data = analysis_results['distance_analysis']
        distance_matrix = distance_data['normalized_distance_matrix']
        chord_labels = distance_data['chord_labels']
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        im = ax.imshow(distance_matrix, cmap='YlOrRd', aspect='auto')
        
        # 设置标签
        ax.set_xticks(range(len(chord_labels)))
        ax.set_yticks(range(len(chord_labels)))
        ax.set_xticklabels(chord_labels)
        ax.set_yticklabels(chord_labels)
        
        # 添加数值标签
        for i in range(len(chord_labels)):
            for j in range(len(chord_labels)):
                text = ax.text(j, i, f'{distance_matrix[i, j]:.2f}',
                             ha="center", va="center", color="black" if distance_matrix[i, j] < 0.5 else "white")
        
        ax.set_title('Inter-Chord Distance Matrix\n(Normalized Euclidean Distance)', fontweight='bold')
        
        # 颜色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Normalized Distance')
        
        plt.tight_layout()
        
        if save_dir:
            plt.savefig(Path(save_dir) / "distance_heatmap.png", dpi=300, bbox_inches='tight')
            print(f"💾 Distance heatmap saved")
        
        plt.show()
    
    def _plot_feature_distributions(self, df: pd.DataFrame, feature_columns: List[str], 
                                   save_dir: Optional[str] = None):
        """特征分布箱线图"""
        # 选择最重要的特征进行可视化
        important_features = feature_columns[:12]  # 前12个特征
        
        fig, axes = plt.subplots(3, 4, figsize=(20, 15))
        axes = axes.flatten()
        
        for i, feature in enumerate(important_features):
            ax = axes[i]
            
            # 准备数据
            data_by_chord = []
            labels = []
            
            for chord in sorted(df['chord_label'].unique()):
                chord_data = df[df['chord_label'] == chord][feature].dropna()
                if len(chord_data) > 0:
                    data_by_chord.append(chord_data)
                    labels.append(chord)
            
            # 创建箱线图
            if data_by_chord:
                bp = ax.boxplot(data_by_chord, labels=labels, patch_artist=True)
                
                # 设置颜色
                for patch, label in zip(bp['boxes'], labels):
                    patch.set_facecolor(self.chord_colors.get(label, 'gray'))
                    patch.set_alpha(0.7)
            
            ax.set_title(f'{feature[:25]}{"..." if len(feature) > 25 else ""}')
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_dir:
            plt.savefig(Path(save_dir) / "feature_distributions.png", dpi=300, bbox_inches='tight')
            print(f"💾 Feature distributions visualization saved")
        
        plt.show()
    
    def _plot_effect_sizes(self, analysis_results: Dict, save_dir: Optional[str] = None):
        """效应大小可视化"""
        effect_sizes = analysis_results['effect_sizes']
        
        # 提取数据
        features = list(effect_sizes.keys())[:20]  # 前20个特征
        eta_squared_values = [effect_sizes[f]['eta_squared'] for f in features]
        effect_labels = [effect_sizes[f]['effect_interpretation'] for f in features]
        
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # 根据效应大小设置颜色
        colors = []
        for eta in eta_squared_values:
            if eta >= 0.14:
                colors.append('red')
            elif eta >= 0.06:
                colors.append('orange')
            elif eta >= 0.01:
                colors.append('yellow')
            else:
                colors.append('lightgray')
        
        y_pos = np.arange(len(features))
        bars = ax.barh(y_pos, eta_squared_values, color=colors, alpha=0.8)
        
        ax.set_yticks(y_pos)
        ax.set_yticklabels([f[:25] + '...' if len(f) > 25 else f for f in features])
        ax.set_xlabel('Effect Size (η²)')
        ax.set_title('Effect Sizes for Inter-Chord Feature Differences')
        ax.grid(True, alpha=0.3)
        
        # 添加效应大小阈值线
        ax.axvline(x=0.01, color='gray', linestyle='--', alpha=0.5, label='Small effect (0.01)')
        ax.axvline(x=0.06, color='orange', linestyle='--', alpha=0.5, label='Medium effect (0.06)')
        ax.axvline(x=0.14, color='red', linestyle='--', alpha=0.5, label='Large effect (0.14)')
        ax.legend()
        
        # 添加数值标签
        for bar, eta in zip(bars, eta_squared_values):
            ax.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
                   f'{eta:.3f}', va='center', ha='left')
        
        plt.tight_layout()
        
        if save_dir:
            plt.savefig(Path(save_dir) / "effect_sizes.png", dpi=300, bbox_inches='tight')
            print(f"💾 Effect sizes visualization saved")
        
        plt.show()
    
    def _plot_discriminant_results(self, analysis_results: Dict, save_dir: Optional[str] = None):
        """判别分析结果可视化"""
        discriminant_data = analysis_results['discriminant_analysis']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # 1. 分类准确率
        cv_scores = discriminant_data['classification_accuracy']['cv_scores']
        training_acc = discriminant_data['classification_accuracy']['training_accuracy']
        
        ax1.bar(['CV Mean', 'Training'], 
               [np.mean(cv_scores), training_acc],
               color=['skyblue', 'lightcoral'], alpha=0.8)
        ax1.set_ylabel('Accuracy')
        ax1.set_title('Classification Performance')
        ax1.set_ylim(0, 1)
        
        # 添加误差线（CV）
        ax1.errorbar(['CV Mean'], [np.mean(cv_scores)], 
                    yerr=[np.std(cv_scores)], fmt='none', color='black', capsize=5)
        
        # 添加数值标签
        ax1.text(0, np.mean(cv_scores) + 0.02, f'{np.mean(cv_scores):.3f}±{np.std(cv_scores):.3f}', 
                ha='center')
        ax1.text(1, training_acc + 0.02, f'{training_acc:.3f}', ha='center')
        
        ax1.grid(True, alpha=0.3)
        
        # 2. 混淆矩阵
        conf_matrix = discriminant_data['confusion_matrix']
        chords = sorted(list(set([k.split('_')[0] for k in discriminant_data['classification_report'].keys() 
                                 if '_' not in k and k not in ['accuracy', 'macro avg', 'weighted avg']])))
        
        im = ax2.imshow(conf_matrix, cmap='Blues', aspect='auto')
        
        ax2.set_xticks(range(len(chords)))
        ax2.set_yticks(range(len(chords)))
        ax2.set_xticklabels(chords)
        ax2.set_yticklabels(chords)
        ax2.set_xlabel('Predicted')
        ax2.set_ylabel('Actual')
        ax2.set_title('Confusion Matrix')
        
        # 添加数值标签
        for i in range(len(chords)):
            for j in range(len(chords)):
                text = ax2.text(j, i, conf_matrix[i, j],
                               ha="center", va="center", 
                               color="white" if conf_matrix[i, j] > conf_matrix.max()/2 else "black")
        
        plt.colorbar(im, ax=ax2)
        plt.tight_layout()
        
        if save_dir:
            plt.savefig(Path(save_dir) / "discriminant_analysis.png", dpi=300, bbox_inches='tight')
            print(f"💾 Discriminant analysis visualization saved")
        
        plt.show()
    
    def generate_comprehensive_report(self, df: pd.DataFrame, feature_columns: List[str], 
                                    analysis_results: Dict, save_path: Optional[str] = None):
        """生成综合分析报告"""
        report_lines = []
        report_lines.extend([
            "="*100,
            "🎸 GUITAR CHORD INTER-GROUP DIFFERENCE ANALYSIS - COMPREHENSIVE REPORT",
            "="*100,
            ""
        ])
        
        # 执行摘要
        report_lines.extend([
            "📊 EXECUTIVE SUMMARY",
            "-"*50,
            f"Total Samples Analyzed: {len(df)}",
            f"Number of Chord Types: {len(df['chord_label'].unique())}",
            f"Number of Features: {len(feature_columns)}",
            ""
        ])
        
        # 样本分布
        sample_dist = df['chord_label'].value_counts().sort_index()
        report_lines.append("Sample Distribution by Chord:")
        for chord, count in sample_dist.items():
            report_lines.append(f"  {chord}: {count} samples")
        report_lines.append("")
        
        # 统计显著性结果
        sig_results = analysis_results['significance_tests']
        report_lines.extend([
            "📈 STATISTICAL SIGNIFICANCE ANALYSIS",
            "-"*50,
            f"Total Features Tested: {sig_results['summary']['total_features_tested']}",
            f"Significantly Different Features: {sig_results['summary']['significant_features_count']}",
            f"Significance Ratio: {sig_results['summary']['significant_features_ratio']:.1%}",
            ""
        ])
        
        if sig_results['summary']['significant_features']:
            report_lines.append("Most Significantly Different Features:")
            sig_features = sig_results['summary']['significant_features'][:10]
            for feature in sig_features:
                p_val = sig_results['by_feature'][feature]['p_value']
                level = sig_results['by_feature'][feature]['significance_level']
                report_lines.append(f"  • {feature}: p={p_val:.4f} ({level})")
            report_lines.append("")
        
        # 效应大小分析
        effect_sizes = analysis_results['effect_sizes']
        large_effects = [f for f, data in effect_sizes.items() if data['eta_squared'] >= 0.14]
        medium_effects = [f for f, data in effect_sizes.items() if 0.06 <= data['eta_squared'] < 0.14]
        
        report_lines.extend([
            "📏 EFFECT SIZE ANALYSIS",
            "-"*50,
            f"Features with Large Effects (η² ≥ 0.14): {len(large_effects)}",
            f"Features with Medium Effects (0.06 ≤ η² < 0.14): {len(medium_effects)}",
            ""
        ])
        
        if large_effects:
            report_lines.append("Features with Large Effect Sizes:")
            for feature in large_effects[:5]:
                eta_sq = effect_sizes[feature]['eta_squared']
                report_lines.append(f"  • {feature}: η² = {eta_sq:.3f}")
            report_lines.append("")
        
        # 特征重要性
        importance_data = analysis_results['feature_importance']
        report_lines.extend([
            "⭐ FEATURE IMPORTANCE RANKING",
            "-"*50,
            "Top 10 Most Discriminative Features:"
        ])
        
        for i, (feature, importance) in enumerate(importance_data['top_features'][:10], 1):
            report_lines.append(f"  {i:2}. {feature}: {importance:.3f}")
        report_lines.append("")
        
        # 特征组分析
        group_importance = importance_data['group_importance']
        report_lines.extend([
            "Feature Group Importance:",
        ])
        sorted_groups = sorted(group_importance.items(), key=lambda x: x[1]['mean_importance'], reverse=True)
        for group, data in sorted_groups:
            report_lines.append(f"  • {group}: {data['mean_importance']:.3f} (avg), {data['feature_count']} features")
        report_lines.append("")
        
        # 判别分析结果
        disc_results = analysis_results['discriminant_analysis']
        report_lines.extend([
            "🎯 CHORD CLASSIFICATION ANALYSIS",
            "-"*50,
            f"Cross-Validation Accuracy: {disc_results['classification_accuracy']['cv_mean']:.3f} ± {disc_results['classification_accuracy']['cv_std']:.3f}",
            f"Training Accuracy: {disc_results['classification_accuracy']['training_accuracy']:.3f}",
            ""
        ])
        
        # 距离分析
        distance_data = analysis_results['distance_analysis']
        report_lines.extend([
            "📐 INTER-CHORD DISTANCE ANALYSIS",
            "-"*50,
            "Most Similar Chord Pairs:"
        ])
        
        for pair_data in distance_data['most_similar_pairs']:
            chord1, chord2 = pair_data['chord_pair']
            distance = pair_data['normalized_distance']
            report_lines.append(f"  • {chord1} ↔ {chord2}: {distance:.3f}")
        
        report_lines.append("\nMost Different Chord Pairs:")
        for pair_data in distance_data['most_different_pairs']:
            chord1, chord2 = pair_data['chord_pair']
            distance = pair_data['normalized_distance']
            report_lines.append(f"  • {chord1} ↔ {chord2}: {distance:.3f}")
        report_lines.append("")
        
        # 和弦特征分析
        desc_stats = analysis_results['descriptive_stats']['by_chord']
        report_lines.extend([
            "🎸 CHORD-SPECIFIC CHARACTERISTICS",
            "-"*50,
        ])
        
        for chord in sorted(desc_stats.keys()):
            theory_info = self.chord_theory.get(chord, {})
            stats = desc_stats[chord]
            
            report_lines.extend([
                f"\n{chord} CHORD:",
                f"  Sample Count: {stats['sample_count']}",
                f"  Theoretical Difficulty: {theory_info.get('difficulty', 'Unknown')}/4",
                f"  Chord Type: {theory_info.get('type', 'Unknown')}",
                f"  Barre Required: {'Yes' if theory_info.get('barre', False) else 'No'}",
            ])
        
        # 主要发现和建议
        report_lines.extend([
            "",
            "💡 KEY FINDINGS AND RECOMMENDATIONS",
            "-"*50,
            ""
        ])
        
        # 基于分析结果生成洞察
        cv_accuracy = disc_results['classification_accuracy']['cv_mean']
        if cv_accuracy > 0.8:
            report_lines.append("✅ Excellent chord discrimination - features clearly distinguish between chords")
        elif cv_accuracy > 0.6:
            report_lines.append("✅ Good chord discrimination - most chords can be reliably identified")
        else:
            report_lines.append("⚠️ Moderate chord discrimination - some chords may be difficult to distinguish")
        
        sig_ratio = sig_results['summary']['significant_features_ratio']
        if sig_ratio > 0.7:
            report_lines.append("✅ High feature informativeness - most features contribute to chord differences")
        elif sig_ratio > 0.4:
            report_lines.append("✅ Moderate feature informativeness - good feature set for analysis")
        else:
            report_lines.append("⚠️ Low feature informativeness - consider feature selection or engineering")
        
        # 技术建议
        report_lines.extend([
            "",
            "🔧 TECHNICAL RECOMMENDATIONS:",
            ""
        ])
        
        if len(large_effects) > 5:
            report_lines.append("• Focus analysis on high-effect features for better chord discrimination")
        
        most_similar = distance_data['most_similar_pairs'][0]
        chord1, chord2 = most_similar['chord_pair']
        report_lines.append(f"• {chord1} and {chord2} chords show high similarity - investigate shared techniques")
        
        most_different = distance_data['most_different_pairs'][0]
        chord1, chord2 = most_different['chord_pair']
        report_lines.append(f"• {chord1} and {chord2} chords are most distinct - ideal for comparative studies")
        
        # 教学建议
        report_lines.extend([
            "",
            "🎓 EDUCATIONAL IMPLICATIONS:",
            ""
        ])
        
        # 基于理论难度和实际数据的建议
        barre_chords = [chord for chord, info in self.chord_theory.items() 
                       if info.get('barre', False)]
        open_chords = [chord for chord, info in self.chord_theory.items() 
                      if not info.get('barre', False)]
        
        if barre_chords:
            report_lines.append(f"• Barre chords ({', '.join(barre_chords)}) show distinct patterns - teach as separate category")
        
        if open_chords:
            report_lines.append(f"• Open chords ({', '.join(open_chords)}) may benefit from comparative teaching approaches")
        
        report_lines.extend([
            "",
            "="*100,
            "🎯 END OF INTER-GROUP ANALYSIS REPORT",
            "="*100
        ])
        
        # 打印和保存报告
        full_report = "\n".join(report_lines)
        print(full_report)
        
        if save_path:
            try:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                with open(save_path, 'w', encoding='utf-8') as f:
                    f.write(full_report)
                print(f"\n💾 Comprehensive inter-group analysis report saved to: {save_path}")
            except Exception as e:
                print(f"⚠️ Failed to save report: {e}")
        
        return full_report

def main():
    """主函数 - 演示组间差异分析器的使用"""
    
    # 配置参数
    csv_path = r"C:\Users\chuanfei\Desktop\projectYang\HandDGP\chord_features_hierarchical_results\guitar_chord_hierarchical_features.csv"
    output_dir = "inter_group_analysis_results"
    
    try:
        print("🎸 Guitar Chord Inter-Group Difference Analyzer")
        print("=" * 60)
        
        # 创建分析器
        analyzer = ChordInterGroupAnalyzer()
        
        # 加载和准备数据
        df, feature_columns = analyzer.load_and_prepare_data(csv_path)
        
        # 执行全面的组间分析
        analysis_results = analyzer.perform_comprehensive_inter_group_analysis(df, feature_columns)
        
        # 生成可视化
        print("\n📊 Generating visualizations...")
        analyzer.visualize_inter_group_analysis(df, feature_columns, analysis_results, output_dir)
        
        # 生成综合报告
        print("\n📋 Generating comprehensive report...")
        report_path = Path(output_dir) / "inter_group_analysis_report.txt"
        analyzer.generate_comprehensive_report(df, feature_columns, analysis_results, report_path)
        
        print(f"\n✅ Inter-group analysis completed successfully!")
        print(f"📁 All results saved to: {output_dir}/")
        
        # 打印关键发现摘要
        print("\n📋 QUICK SUMMARY:")
        print("-" * 40)
        
        sig_features = len(analysis_results['significance_tests']['summary']['significant_features'])
        total_features = analysis_results['significance_tests']['summary']['total_features_tested']
        cv_accuracy = analysis_results['discriminant_analysis']['classification_accuracy']['cv_mean']
        
        print(f"Significantly Different Features: {sig_features}/{total_features} ({sig_features/total_features:.1%})")
        print(f"Chord Classification Accuracy: {cv_accuracy:.3f}")
        
        distance_data = analysis_results['distance_analysis']
        most_similar = distance_data['most_similar_pairs'][0]
        most_different = distance_data['most_different_pairs'][0]
        
        print(f"Most Similar Chords: {most_similar['chord_pair'][0]} ↔ {most_similar['chord_pair'][1]}")
        print(f"Most Different Chords: {most_different['chord_pair'][0]} ↔ {most_different['chord_pair'][1]}")
        
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("Please ensure the CSV file exists at the specified path")
    except Exception as e:
        print(f"❌ Analysis failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()