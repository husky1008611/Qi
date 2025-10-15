import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist, squareform
import matplotlib.patches as patches
from collections import defaultdict
import os

warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class ChordInternalClusteringAnalyzer:
    """
    和弦内部聚类相似度分析器
    专门用于分析每个和弦类别内部样本的聚类模式和相似度
    """
    
    def __init__(self, figsize_base=(12, 8), random_state=42):
        self.figsize_base = figsize_base
        self.random_state = random_state
        
        # 和弦颜色配置
        self.chord_colors = {
            'A': '#FF6B6B',  # 红色
            'B': '#4ECDC4',  # 青色 
            'C': '#45B7D1',  # 蓝色
            'D': '#96CEB4',  # 绿色
            'E': '#FFEAA7',  # 黄色
            'F': '#DDA0DD',  # 紫色
            'G': '#98D8C8'   # 薄荷绿
        }
        
        # 聚类算法配置
        self.clustering_methods = {
            'kmeans': KMeans,
            'dbscan': DBSCAN,
            'agglomerative': AgglomerativeClustering
        }
        
        # 特征分组定义（与之前保持一致）
        self.feature_groups = {
            'barre_detection': ['index_pip_angle', 'index_straightness', 'finger_spread_uniformity', 
                               'multi_finger_height_variance'],
            'barre_submodel': ['pinky_activation', 'barre_finger_alignment', 'index_pinky_cooperation'],
            'normal_submodel': ['three_finger_triangle', 'finger_tip_height_sequence', 'adjacent_finger_gap'],
            'ambiguity': ['ambiguity', 'transition_gesture', 'incomplete_gesture', 'gesture_stability'],
            'legacy_position': ['tip_height', 'height_gradient', 'tip_distance'],
            'legacy_angle': ['angle', 'angle_variance']
        }
    
    def load_data(self, csv_path: str) -> pd.DataFrame:
        """加载特征数据"""
        try:
            # 检查文件是否存在
            if not os.path.exists(csv_path):
                raise FileNotFoundError(f"文件不存在: {csv_path}")
            
            # 检查文件是否可读
            if not os.access(csv_path, os.R_OK):
                raise PermissionError(f"文件无法读取，权限不足: {csv_path}")
            
            df = pd.read_csv(csv_path)
            print(f"📊 加载数据: {len(df)} 个样本, {len(df.columns)} 个特征")
            
            # 统计每个和弦的样本数量
            chord_counts = df['chord_label'].value_counts().sort_index()
            print(f"🎸 各和弦样本分布:")
            for chord, count in chord_counts.items():
                print(f"   {chord}: {count} 个样本")
            
            return df
            
        except Exception as e:
            print(f"❌ 加载数据时出错: {e}")
            raise
    
    def identify_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """识别特征列"""
        exclude_columns = ['sample_id', 'json_file', 'chord_label', 'original_sample_name', 
                          'detection_confidence', 'detection_method', 'coordinate_system',
                          'chord_group', 'uses_pinky']
        
        feature_columns = [col for col in df.columns if col not in exclude_columns]
        print(f"🔍 识别到 {len(feature_columns)} 个特征列")
        return feature_columns
    
    def preprocess_features_for_chord(self, chord_data: pd.DataFrame, feature_columns: List[str]) -> np.ndarray:
        """为单个和弦预处理特征数据"""
        # 提取特征矩阵
        X = chord_data[feature_columns].values
        
        # 处理缺失值和异常值
        X = np.nan_to_num(X, nan=0.0, posinf=1e6, neginf=-1e6)
        
        # 标准化
        if X.shape[0] > 1:  # 至少需要2个样本才能标准化
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
        else:
            X_scaled = X
        
        return X_scaled
    
    def determine_optimal_clusters(self, X: np.ndarray, max_clusters: int = 8) -> Dict:
        """确定最优聚类数量"""
        if len(X) < 2:
            return {'optimal_k': 1, 'scores': {}, 'method': 'insufficient_data'}
        
        max_k = min(max_clusters, len(X) - 1)
        if max_k < 2:
            return {'optimal_k': 1, 'scores': {}, 'method': 'insufficient_data'}
        
        scores = {
            'silhouette': [],
            'calinski_harabasz': [],
            'davies_bouldin': [],
            'inertia': [],
            'k_values': list(range(2, max_k + 1))
        }
        
        for k in range(2, max_k + 1):
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init=10)
            cluster_labels = kmeans.fit_predict(X)
            
            # 确保有多个聚类
            if len(np.unique(cluster_labels)) > 1:
                scores['silhouette'].append(silhouette_score(X, cluster_labels))
                scores['calinski_harabasz'].append(calinski_harabasz_score(X, cluster_labels))
                scores['davies_bouldin'].append(davies_bouldin_score(X, cluster_labels))
                scores['inertia'].append(kmeans.inertia_)
            else:
                scores['silhouette'].append(-1)
                scores['calinski_harabasz'].append(0)
                scores['davies_bouldin'].append(float('inf'))
                scores['inertia'].append(float('inf'))
        
        # 选择最优K值（基于轮廓系数）
        if scores['silhouette']:
            optimal_k = scores['k_values'][np.argmax(scores['silhouette'])]
        else:
            optimal_k = 2
        
        return {
            'optimal_k': optimal_k,
            'scores': scores,
            'method': 'silhouette_optimized'
        }
    
    def perform_clustering_analysis(self, chord_data: pd.DataFrame, chord_name: str, 
                                  feature_columns: List[str]) -> Dict:
        """对单个和弦进行聚类分析"""
        print(f"\n🔍 分析 {chord_name} 和弦 ({len(chord_data)} 个样本)...")
        
        # 预处理特征
        X = self.preprocess_features_for_chord(chord_data, feature_columns)
        
        if len(X) < 2:
            return {
                'chord': chord_name,
                'n_samples': len(X),
                'analysis_possible': False,
                'reason': '样本数量不足(< 2)'
            }
        
        # 确定最优聚类数
        cluster_info = self.determine_optimal_clusters(X)
        optimal_k = cluster_info['optimal_k']
        
        # 执行聚类
        kmeans = KMeans(n_clusters=optimal_k, random_state=self.random_state, n_init=10)
        cluster_labels = kmeans.fit_predict(X)
        
        # 计算聚类质量指标
        if len(np.unique(cluster_labels)) > 1:
            silhouette_avg = silhouette_score(X, cluster_labels)
            calinski_score = calinski_harabasz_score(X, cluster_labels)
            davies_bouldin = davies_bouldin_score(X, cluster_labels)
        else:
            silhouette_avg = -1
            calinski_score = 0
            davies_bouldin = float('inf')
        
        # 计算样本间相似度矩阵
        similarity_matrix = self.compute_similarity_matrix(X)
        
        # 聚类中心分析
        cluster_centers = kmeans.cluster_centers_
        cluster_stats = self.analyze_cluster_characteristics(X, cluster_labels, feature_columns, chord_name)
        
        # 降维可视化
        visualization_data = self.prepare_visualization_data(X, cluster_labels)
        
        return {
            'chord': chord_name,
            'n_samples': len(X),
            'analysis_possible': True,
            'optimal_k': optimal_k,
            'cluster_labels': cluster_labels,
            'cluster_centers': cluster_centers,
            'similarity_matrix': similarity_matrix,
            'cluster_stats': cluster_stats,
            'visualization_data': visualization_data,
            'quality_metrics': {
                'silhouette_score': silhouette_avg,
                'calinski_harabasz_score': calinski_score,
                'davies_bouldin_score': davies_bouldin,
                'inertia': kmeans.inertia_
            },
            'optimization_info': cluster_info
        }
    
    def compute_similarity_matrix(self, X: np.ndarray) -> np.ndarray:
        """计算样本间相似度矩阵"""
        # 计算欧氏距离矩阵
        distances = pdist(X, metric='euclidean')
        distance_matrix = squareform(distances)
        
        # 转换为相似度矩阵（距离越小，相似度越高）
        max_distance = np.max(distance_matrix)
        if max_distance > 0:
            similarity_matrix = 1 - (distance_matrix / max_distance)
        else:
            similarity_matrix = np.ones_like(distance_matrix)
        
        return similarity_matrix
    
    def analyze_cluster_characteristics(self, X: np.ndarray, cluster_labels: np.ndarray, 
                                     feature_columns: List[str], chord_name: str) -> Dict:
        """分析聚类特征"""
        cluster_stats = {}
        unique_clusters = np.unique(cluster_labels)
        
        for cluster_id in unique_clusters:
            cluster_mask = cluster_labels == cluster_id
            cluster_data = X[cluster_mask]
            
            cluster_stats[f'cluster_{cluster_id}'] = {
                'size': np.sum(cluster_mask),
                'percentage': np.sum(cluster_mask) / len(cluster_labels) * 100,
                'center': np.mean(cluster_data, axis=0),
                'std': np.std(cluster_data, axis=0),
                'feature_importance': self.calculate_feature_importance(cluster_data, feature_columns)
            }
        
        return cluster_stats
    
    def calculate_feature_importance(self, cluster_data: np.ndarray, feature_columns: List[str]) -> Dict:
        """计算特征重要性（基于方差）"""
        if len(cluster_data) <= 1:
            return {feature: 0.0 for feature in feature_columns[:cluster_data.shape[1]]}
        
        feature_variances = np.var(cluster_data, axis=0)
        # 归一化方差作为重要性指标
        total_variance = np.sum(feature_variances)
        if total_variance > 0:
            importance_scores = feature_variances / total_variance
        else:
            importance_scores = np.zeros_like(feature_variances)
        
        return {
            feature_columns[i]: float(importance_scores[i]) 
            for i in range(min(len(feature_columns), len(importance_scores)))
        }
    
    def prepare_visualization_data(self, X: np.ndarray, cluster_labels: np.ndarray) -> Dict:
        """准备可视化数据"""
        visualization_data = {}
        
        # PCA降维
        if X.shape[1] > 2:
            pca = PCA(n_components=2, random_state=self.random_state)
            pca_coords = pca.fit_transform(X)
            visualization_data['pca'] = {
                'coordinates': pca_coords,
                'explained_variance_ratio': pca.explained_variance_ratio_,
                'total_variance_explained': np.sum(pca.explained_variance_ratio_)
            }
        else:
            visualization_data['pca'] = {
                'coordinates': X,
                'explained_variance_ratio': [1.0, 1.0],
                'total_variance_explained': 1.0
            }
        
        # t-SNE降维（如果样本数量足够）
        if len(X) >= 4 and X.shape[1] > 2:
            try:
                tsne = TSNE(n_components=2, random_state=self.random_state, perplexity=min(30, len(X)-1))
                tsne_coords = tsne.fit_transform(X)
                visualization_data['tsne'] = {'coordinates': tsne_coords}
            except:
                visualization_data['tsne'] = None
        else:
            visualization_data['tsne'] = None
        
        return visualization_data
    
    def analyze_all_chords(self, df: pd.DataFrame) -> Dict[str, Dict]:
        """分析所有和弦的内部聚类"""
        feature_columns = self.identify_feature_columns(df)
        all_results = {}
        
        chords = sorted(df['chord_label'].unique())
        
        for chord in chords:
            chord_data = df[df['chord_label'] == chord].copy()
            result = self.perform_clustering_analysis(chord_data, chord, feature_columns)
            all_results[chord] = result
        
        return all_results
    
    def safe_save_plot(self, save_path: Optional[str], plot_type: str):
        """安全保存图片，带错误处理"""
        if save_path:
            try:
                # 确保目录存在
                save_dir = Path(save_path).parent
                save_dir.mkdir(parents=True, exist_ok=True)
                
                plt.savefig(save_path, dpi=300, bbox_inches='tight')
                print(f"💾 {plot_type}已保存: {save_path}")
            except Exception as e:
                print(f"⚠️ 保存{plot_type}失败: {e}")
    
    def plot_similarity_heatmap(self, chord_results: Dict, chord_name: str, save_path: Optional[str] = None):
        """绘制和弦内部相似度热力图"""
        result = chord_results[chord_name]
        
        if not result['analysis_possible']:
            print(f"⚠️ {chord_name} 和弦无法进行聚类分析: {result['reason']}")
            return
        
        similarity_matrix = result['similarity_matrix']
        cluster_labels = result['cluster_labels']
        
        # 根据聚类标签排序相似度矩阵
        sorted_indices = np.argsort(cluster_labels)
        sorted_similarity = similarity_matrix[np.ix_(sorted_indices, sorted_indices)]
        sorted_labels = cluster_labels[sorted_indices]
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 绘制热力图
        im = ax.imshow(sorted_similarity, cmap='YlOrRd', aspect='auto')
        
        # 添加聚类分割线
        cluster_boundaries = []
        current_cluster = sorted_labels[0]
        for i, label in enumerate(sorted_labels):
            if label != current_cluster:
                cluster_boundaries.append(i - 0.5)
                current_cluster = label
        
        for boundary in cluster_boundaries:
            ax.axhline(y=boundary, color='blue', linestyle='-', linewidth=2, alpha=0.7)
            ax.axvline(x=boundary, color='blue', linestyle='-', linewidth=2, alpha=0.7)
        
        # 设置标题和标签
        ax.set_title(f'{chord_name} Chord Internal Sample Similarity Matrix\n'
                    f'({result["n_samples"]} samples, {result["optimal_k"]} clusters)', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel('Sample Index', fontsize=12)
        ax.set_ylabel('Sample Index', fontsize=12)
        
        # 添加颜色条
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Similarity', fontsize=12)
        
        # 添加聚类质量信息
        quality_text = (f"Silhouette Score: {result['quality_metrics']['silhouette_score']:.3f}\n"
                       f"Calinski-Harabasz: {result['quality_metrics']['calinski_harabasz_score']:.1f}\n"
                       f"Davies-Bouldin: {result['quality_metrics']['davies_bouldin_score']:.3f}")
        
        ax.text(0.02, 0.98, quality_text, transform=ax.transAxes, 
                verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                fontsize=10)
        
        plt.tight_layout()
        
        self.safe_save_plot(save_path, f"{chord_name} 相似度热力图")
        plt.show()
    
    def plot_cluster_visualization(self, chord_results: Dict, chord_name: str, 
                                 method: str = 'pca', save_path: Optional[str] = None):
        """绘制聚类可视化图"""
        result = chord_results[chord_name]
        
        if not result['analysis_possible']:
            print(f"⚠️ {chord_name} 和弦无法进行可视化: {result['reason']}")
            return
        
        viz_data = result['visualization_data']
        cluster_labels = result['cluster_labels']
        
        if method == 'pca':
            coords = viz_data['pca']['coordinates']
            title_suffix = f"(PCA, Explained Variance: {viz_data['pca']['total_variance_explained']:.1%})"
        elif method == 'tsne' and viz_data['tsne'] is not None:
            coords = viz_data['tsne']['coordinates']
            title_suffix = "(t-SNE)"
        else:
            print(f"⚠️ {method} 方法不可用，使用 PCA")
            coords = viz_data['pca']['coordinates']
            title_suffix = f"(PCA, Explained Variance: {viz_data['pca']['total_variance_explained']:.1%})"
        
        # 创建图形
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # 绘制不同聚类
        unique_clusters = np.unique(cluster_labels)
        colors = plt.cm.Set3(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster_id in enumerate(unique_clusters):
            cluster_mask = cluster_labels == cluster_id
            cluster_coords = coords[cluster_mask]
            cluster_stats = result['cluster_stats'][f'cluster_{cluster_id}']
            
            ax.scatter(cluster_coords[:, 0], cluster_coords[:, 1], 
                      c=[colors[i]], label=f'Cluster {cluster_id} ({cluster_stats["size"]} samples, {cluster_stats["percentage"]:.1f}%)',
                      alpha=0.7, s=60)
        
        # 设置标题和标签
        ax.set_title(f'{chord_name} Chord Internal Clustering Visualization {title_suffix}\n'
                    f'Silhouette Score: {result["quality_metrics"]["silhouette_score"]:.3f}', 
                    fontsize=14, fontweight='bold')
        ax.set_xlabel(f'Dimension 1', fontsize=12)
        ax.set_ylabel(f'Dimension 2', fontsize=12)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        self.safe_save_plot(save_path, f"{chord_name} 聚类可视化")
        plt.show()
    
    def generate_clustering_summary_report(self, all_results: Dict[str, Dict], save_path: Optional[str] = None):
        """生成聚类分析汇总报告"""
        
        # 创建汇总表格
        summary_data = []
        for chord, result in all_results.items():
            if result['analysis_possible']:
                summary_data.append({
                    'Chord': chord,
                    'Samples': result['n_samples'],
                    'Optimal_Clusters': result['optimal_k'],
                    'Silhouette_Score': result['quality_metrics']['silhouette_score'],
                    'Calinski_Harabasz': result['quality_metrics']['calinski_harabasz_score'],
                    'Davies_Bouldin': result['quality_metrics']['davies_bouldin_score'],
                    'Method': 'K-Means'
                })
            else:
                summary_data.append({
                    'Chord': chord,
                    'Samples': result['n_samples'],
                    'Optimal_Clusters': 'N/A',
                    'Silhouette_Score': 'N/A',
                    'Calinski_Harabasz': 'N/A',
                    'Davies_Bouldin': 'N/A',
                    'Method': result['reason']
                })
        
        summary_df = pd.DataFrame(summary_data)
        
        # 绘制汇总图表
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. 各和弦样本数分布
        valid_results = [r for r in all_results.values() if r['analysis_possible']]
        chords = [r['chord'] for r in valid_results]
        sample_counts = [r['n_samples'] for r in valid_results]
        
        ax1.bar(chords, sample_counts, color=[self.chord_colors.get(c, 'gray') for c in chords])
        ax1.set_title('Sample Distribution by Chord', fontweight='bold')
        ax1.set_ylabel('Number of Samples')
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. 最优聚类数分布
        optimal_ks = [r['optimal_k'] for r in valid_results]
        ax2.bar(chords, optimal_ks, color=[self.chord_colors.get(c, 'gray') for c in chords])
        ax2.set_title('Optimal Number of Clusters by Chord', fontweight='bold')
        ax2.set_ylabel('Number of Clusters')
        ax2.tick_params(axis='x', rotation=45)
        
        # 3. 轮廓系数对比
        silhouette_scores = [r['quality_metrics']['silhouette_score'] for r in valid_results]
        bars = ax3.bar(chords, silhouette_scores, color=[self.chord_colors.get(c, 'gray') for c in chords])
        ax3.set_title('Clustering Quality (Silhouette Score)', fontweight='bold')
        ax3.set_ylabel('Silhouette Score')
        ax3.tick_params(axis='x', rotation=45)
        ax3.axhline(y=0.5, color='red', linestyle='--', alpha=0.7, label='Good Threshold (0.5)')
        ax3.legend()
        
        # 4. 聚类内变异性分析
        cluster_variations = []
        for result in valid_results:
            # 计算聚类内平均变异性
            total_variation = 0
            total_samples = 0
            for cluster_info in result['cluster_stats'].values():
                cluster_variation = np.mean(cluster_info['std'])
                total_variation += cluster_variation * cluster_info['size']
                total_samples += cluster_info['size']
            avg_variation = total_variation / total_samples if total_samples > 0 else 0
            cluster_variations.append(avg_variation)
        
        ax4.bar(chords, cluster_variations, color=[self.chord_colors.get(c, 'gray') for c in chords])
        ax4.set_title('Internal Variability by Chord', fontweight='bold')
        ax4.set_ylabel('Average Standard Deviation')
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        self.safe_save_plot(save_path, "聚类汇总报告")
        plt.show()
        
        # 打印文本报告
        print("\n" + "="*80)
        print("🎸 Chord Internal Clustering Analysis Summary Report")
        print("="*80)
        print(summary_df.to_string(index=False))
        
        # 分析见解
        print(f"\n📊 Key Findings:")
        analyzable_chords = [chord for chord, result in all_results.items() if result['analysis_possible']]
        if analyzable_chords:
            best_chord = max(analyzable_chords, key=lambda c: all_results[c]['quality_metrics']['silhouette_score'])
            worst_chord = min(analyzable_chords, key=lambda c: all_results[c]['quality_metrics']['silhouette_score'])
            
            print(f"   📈 Best clustering quality: {best_chord} (Silhouette Score: {all_results[best_chord]['quality_metrics']['silhouette_score']:.3f})")
            print(f"   📉 Worst clustering quality: {worst_chord} (Silhouette Score: {all_results[worst_chord]['quality_metrics']['silhouette_score']:.3f})")
            
            most_complex = max(analyzable_chords, key=lambda c: all_results[c]['optimal_k'])
            most_simple = min(analyzable_chords, key=lambda c: all_results[c]['optimal_k'])
            
            print(f"   🔧 Most complex internal structure: {most_complex} ({all_results[most_complex]['optimal_k']} clusters)")
            print(f"   🎯 Simplest internal structure: {most_simple} ({all_results[most_simple]['optimal_k']} clusters)")
        
        return summary_df
    
    def analyze_specific_chord_clusters(self, chord_results: Dict, chord_name: str):
        """详细分析特定和弦的聚类特征"""
        result = chord_results[chord_name]
        
        if not result['analysis_possible']:
            print(f"⚠️ {chord_name} chord cannot be analyzed in detail: {result['reason']}")
            return
        
        print(f"\n🔍 {chord_name} Chord Detailed Clustering Analysis")
        print("="*60)
        print(f"Total samples: {result['n_samples']}")
        print(f"Optimal clusters: {result['optimal_k']}")
        print(f"Clustering quality metrics:")
        print(f"  - Silhouette Score: {result['quality_metrics']['silhouette_score']:.3f}")
        print(f"  - Calinski-Harabasz: {result['quality_metrics']['calinski_harabasz_score']:.1f}")
        print(f"  - Davies-Bouldin: {result['quality_metrics']['davies_bouldin_score']:.3f}")
        
        print(f"\n📊 Detailed information for each cluster:")
        for cluster_name, cluster_info in result['cluster_stats'].items():
            print(f"\n  {cluster_name}:")
            print(f"    Sample count: {cluster_info['size']} ({cluster_info['percentage']:.1f}%)")
            
            # 显示最重要的前5个特征
            feature_importance = cluster_info['feature_importance']
            top_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)[:5]
            print(f"    Main features:")
            for feature, importance in top_features:
                if importance > 0.01:  # 只显示重要性>1%的特征
                    print(f"      {feature}: {importance:.3f}")

def main():
    """主函数 - 演示聚类分析器的使用"""
    analyzer = ChordInternalClusteringAnalyzer()
    
    # 你需要修改这个路径为你的实际CSV文件路径
    csv_path = r"C:\Users\chuanfei\Desktop\projectYang\HandDGP\chord_features_hierarchical_results\guitar_chord_hierarchical_features.csv"
    
    try:
        # 加载数据
        print("🎸 Chord Internal Clustering Similarity Analyzer")
        print("=" * 50)
        df = analyzer.load_data(csv_path)
        
        # 分析所有和弦
        print("\n🔍 Starting analysis of internal clustering for all chords...")
        all_results = analyzer.analyze_all_chords(df)
        
        # 创建输出目录
        output_dir = Path("clustering_analysis_results")
        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"📁 Created output directory: {output_dir}")
        
        # 生成汇总报告
        print("\n📊 Generating clustering summary report...")
        summary_df = analyzer.generate_clustering_summary_report(
            all_results, 
            save_path=output_dir / "clustering_summary.png"
        )
        
        # 为每个和弦生成详细分析
        for chord_name, result in all_results.items():
            if result['analysis_possible']:
                print(f"\n📈 Generating detailed analysis for {chord_name} chord...")
                
                # 相似度热力图
                analyzer.plot_similarity_heatmap(
                    all_results, chord_name,
                    save_path=output_dir / f"{chord_name}_similarity_heatmap.png"
                )
                
                # 聚类可视化
                analyzer.plot_cluster_visualization(
                    all_results, chord_name, method='pca',
                    save_path=output_dir / f"{chord_name}_cluster_visualization.png"
                )
                
                # 详细聚类特征分析
                analyzer.analyze_specific_chord_clusters(all_results, chord_name)
        
        print(f"\n✅ Clustering analysis completed! All results saved to {output_dir}/ directory")
        
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("Please ensure the feature CSV file exists, or modify the csv_path variable to the correct path")
    except PermissionError as e:
        print(f"❌ Permission error: {e}")
        print("Please check file permissions or run with appropriate privileges")
    except Exception as e:
        print(f"❌ Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()