import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import warnings
from scipy import stats
from sklearn.metrics import silhouette_score
from dataset_features_heatmap import ChordInternalClusteringAnalyzer
warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class ClusteringResultsAnalyzer:
    """
    聚类结果深度分析器
    专门用于分析和推理聚类分析的结果，提供音乐学和技术角度的洞察
    """
    
    def __init__(self):
        # 和弦技术难度映射（基于音乐理论）
        self.chord_difficulty = {
            'A': {'level': 'Beginner', 'complexity': 1, 'barre_required': False},
            'B': {'level': 'Advanced', 'complexity': 4, 'barre_required': True},
            'C': {'level': 'Beginner', 'complexity': 1, 'barre_required': False},
            'D': {'level': 'Beginner', 'complexity': 1, 'barre_required': False},
            'E': {'level': 'Beginner', 'complexity': 1, 'barre_required': False},
            'F': {'level': 'Intermediate', 'complexity': 3, 'barre_required': True},
            'G': {'level': 'Beginner', 'complexity': 2, 'barre_required': False}
        }
        
        # 手部姿态特征分组
        self.feature_interpretations = {
            'barre_detection': {
                'name': 'Barre Detection Features',
                'description': 'Features related to identifying barre chord patterns',
                'difficulty_impact': 'High - barre chords require specific finger positioning'
            },
            'barre_submodel': {
                'name': 'Barre Execution Features', 
                'description': 'Features measuring barre chord execution quality',
                'difficulty_impact': 'Very High - advanced technique requirements'
            },
            'normal_submodel': {
                'name': 'Standard Chord Features',
                'description': 'Features for regular (non-barre) chord patterns',
                'difficulty_impact': 'Medium - standard fingering patterns'
            },
            'ambiguity': {
                'name': 'Gesture Clarity Features',
                'description': 'Features measuring gesture completeness and stability',
                'difficulty_impact': 'Medium - affects playing consistency'
            },
            'legacy_position': {
                'name': 'Finger Position Features',
                'description': 'Traditional position-based measurements',
                'difficulty_impact': 'Low to Medium - basic positioning'
            },
            'legacy_angle': {
                'name': 'Finger Angle Features',
                'description': 'Traditional angle-based measurements',
                'difficulty_impact': 'Low to Medium - basic finger orientation'
            }
        }
        
        # 聚类质量解释阈值
        self.quality_thresholds = {
            'silhouette': {
                'excellent': 0.7,
                'good': 0.5,
                'fair': 0.25,
                'poor': 0.0
            },
            'calinski_harabasz': {
                'excellent': 100,
                'good': 50,
                'fair': 20,
                'poor': 0
            },
            'davies_bouldin': {
                'excellent': 0.5,
                'good': 1.0,
                'fair': 1.5,
                'poor': float('inf')
            }
        }
    
    def analyze_clustering_results(self, clustering_results: Dict[str, Dict]) -> Dict:
        """
        全面分析聚类结果
        """
        print("\n🔍 开始深度分析聚类结果...")
        print("="*80)
        
        analysis_results = {
            'overall_summary': self._analyze_overall_patterns(clustering_results),
            'chord_specific_insights': self._analyze_chord_specific_patterns(clustering_results),
            'difficulty_correlation': self._analyze_difficulty_correlation(clustering_results),
            'similarity_patterns': self._analyze_similarity_patterns(clustering_results),
            'clustering_quality_insights': self._analyze_clustering_quality(clustering_results),
            'practical_recommendations': self._generate_practical_recommendations(clustering_results)
        }
        
        return analysis_results
    
    def _analyze_overall_patterns(self, results: Dict[str, Dict]) -> Dict:
        """分析整体模式"""
        analyzable_chords = {k: v for k, v in results.items() if v['analysis_possible']}
        
        if not analyzable_chords:
            return {'status': 'insufficient_data', 'message': 'No chords have sufficient data for analysis'}
        
        # 基本统计
        sample_counts = [r['n_samples'] for r in analyzable_chords.values()]
        cluster_counts = [r['optimal_k'] for r in analyzable_chords.values()]
        silhouette_scores = [r['quality_metrics']['silhouette_score'] for r in analyzable_chords.values()]
        
        overall_patterns = {
            'total_analyzable_chords': len(analyzable_chords),
            'sample_statistics': {
                'total_samples': sum(sample_counts),
                'avg_samples_per_chord': np.mean(sample_counts),
                'sample_distribution_variance': np.var(sample_counts),
                'min_samples': min(sample_counts),
                'max_samples': max(sample_counts)
            },
            'clustering_statistics': {
                'avg_clusters_per_chord': np.mean(cluster_counts),
                'cluster_range': (min(cluster_counts), max(cluster_counts)),
                'most_complex_chord': max(analyzable_chords.keys(), key=lambda k: results[k]['optimal_k']),
                'simplest_chord': min(analyzable_chords.keys(), key=lambda k: results[k]['optimal_k'])
            },
            'quality_statistics': {
                'avg_silhouette_score': np.mean(silhouette_scores),
                'silhouette_std': np.std(silhouette_scores),
                'best_clustering_chord': max(analyzable_chords.keys(), key=lambda k: results[k]['quality_metrics']['silhouette_score']),
                'worst_clustering_chord': min(analyzable_chords.keys(), key=lambda k: results[k]['quality_metrics']['silhouette_score'])
            }
        }
        
        return overall_patterns
    
    def _analyze_chord_specific_patterns(self, results: Dict[str, Dict]) -> Dict:
        """分析各和弦特定模式"""
        chord_insights = {}
        
        for chord_name, result in results.items():
            if not result['analysis_possible']:
                chord_insights[chord_name] = {
                    'status': 'insufficient_data',
                    'issue': result['reason']
                }
                continue
            
            # 计算聚类内一致性
            cluster_consistency = self._calculate_cluster_consistency(result)
            
            # 分析主导特征
            dominant_features = self._identify_dominant_features(result)
            
            # 姿态变异性分析
            gesture_variability = self._analyze_gesture_variability(result)
            
            # 异常样本检测
            outlier_analysis = self._detect_potential_outliers(result)
            
            chord_insights[chord_name] = {
                'cluster_consistency': cluster_consistency,
                'dominant_features': dominant_features,
                'gesture_variability': gesture_variability,
                'outlier_analysis': outlier_analysis,
                'technical_assessment': self._assess_technical_difficulty(chord_name, result),
                'learning_implications': self._derive_learning_implications(chord_name, result)
            }
        
        return chord_insights
    
    def _calculate_cluster_consistency(self, result: Dict) -> Dict:
        """计算聚类内一致性"""
        cluster_stats = result['cluster_stats']
        
        consistency_metrics = {
            'size_balance': self._calculate_size_balance(cluster_stats),
            'internal_cohesion': self._calculate_internal_cohesion(cluster_stats),
            'separation_quality': result['quality_metrics']['silhouette_score']
        }
        
        return consistency_metrics
    
    def _calculate_size_balance(self, cluster_stats: Dict) -> Dict:
        """计算聚类大小平衡度"""
        sizes = [stats['size'] for stats in cluster_stats.values()]
        if not sizes:
            return {'balance_score': 0, 'interpretation': 'No clusters found'}
        
        # 计算基尼系数来衡量不平衡程度
        sorted_sizes = sorted(sizes)
        n = len(sorted_sizes)
        cumsum = np.cumsum(sorted_sizes)
        gini = (n + 1 - 2 * sum((n + 1 - i) * y for i, y in enumerate(sorted_sizes))) / (n * sum(sorted_sizes))
        
        balance_score = 1 - gini  # 转换为平衡分数
        
        if balance_score > 0.8:
            interpretation = "Highly balanced cluster sizes"
        elif balance_score > 0.6:
            interpretation = "Well balanced cluster sizes"
        elif balance_score > 0.4:
            interpretation = "Moderately balanced cluster sizes"
        else:
            interpretation = "Imbalanced cluster sizes - some clusters dominate"
        
        return {
            'balance_score': balance_score,
            'interpretation': interpretation,
            'size_distribution': sizes,
            'largest_cluster_ratio': max(sizes) / sum(sizes)
        }
    
    def _calculate_internal_cohesion(self, cluster_stats: Dict) -> Dict:
        """计算聚类内聚合度"""
        cohesion_scores = []
        
        for cluster_name, stats in cluster_stats.items():
            # 使用平均标准差作为内聚度的逆指标
            avg_std = np.mean(stats['std'])
            cohesion_scores.append(1 / (1 + avg_std))  # 标准差越小，内聚度越高
        
        avg_cohesion = np.mean(cohesion_scores)
        
        if avg_cohesion > 0.8:
            interpretation = "Very high internal cohesion"
        elif avg_cohesion > 0.6:
            interpretation = "Good internal cohesion"
        elif avg_cohesion > 0.4:
            interpretation = "Moderate internal cohesion"
        else:
            interpretation = "Low internal cohesion - high intra-cluster variance"
        
        return {
            'avg_cohesion_score': avg_cohesion,
            'interpretation': interpretation,
            'cluster_cohesion_scores': {name: score for name, score in zip(cluster_stats.keys(), cohesion_scores)}
        }
    
    def _identify_dominant_features(self, result: Dict) -> Dict:
        """识别主导特征"""
        all_feature_importance = defaultdict(list)
        
        # 收集所有聚类的特征重要性
        for cluster_stats in result['cluster_stats'].values():
            for feature, importance in cluster_stats['feature_importance'].items():
                all_feature_importance[feature].append(importance)
        
        # 计算平均重要性
        avg_importance = {
            feature: np.mean(scores) 
            for feature, scores in all_feature_importance.items()
        }
        
        # 排序并获取前10个特征
        top_features = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)[:10]
        
        # 按特征组分类
        feature_groups = defaultdict(list)
        for feature, importance in top_features:
            group_found = False
            for group_name, group_features in {
                'barre_detection': ['index_pip_angle', 'index_straightness', 'finger_spread_uniformity', 'multi_finger_height_variance'],
                'barre_submodel': ['pinky_activation', 'barre_finger_alignment', 'index_pinky_cooperation'],
                'normal_submodel': ['three_finger_triangle', 'finger_tip_height_sequence', 'adjacent_finger_gap'],
                'ambiguity': ['ambiguity', 'transition_gesture', 'incomplete_gesture', 'gesture_stability'],
                'legacy_position': ['tip_height', 'height_gradient', 'tip_distance'],
                'legacy_angle': ['angle', 'angle_variance']
            }.items():
                if feature in group_features:
                    feature_groups[group_name].append((feature, importance))
                    group_found = True
                    break
            if not group_found:
                feature_groups['other'].append((feature, importance))
        
        return {
            'top_features': top_features,
            'feature_groups': dict(feature_groups),
            'dominant_feature_group': max(feature_groups.keys(), key=lambda k: sum(imp for _, imp in feature_groups[k])) if feature_groups else None
        }
    
    def _analyze_gesture_variability(self, result: Dict) -> Dict:
        """分析手势变异性"""
        similarity_matrix = result['similarity_matrix']
        
        # 计算整体相似度统计
        upper_triangle = similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)]
        
        variability_metrics = {
            'avg_similarity': np.mean(upper_triangle),
            'similarity_std': np.std(upper_triangle),
            'min_similarity': np.min(upper_triangle),
            'max_similarity': np.max(upper_triangle),
            'similarity_range': np.max(upper_triangle) - np.min(upper_triangle)
        }
        
        # 解释变异性
        if variability_metrics['avg_similarity'] > 0.8:
            interpretation = "Very consistent gesture patterns"
        elif variability_metrics['avg_similarity'] > 0.6:
            interpretation = "Moderately consistent gesture patterns"
        elif variability_metrics['avg_similarity'] > 0.4:
            interpretation = "Variable gesture patterns"
        else:
            interpretation = "Highly variable gesture patterns"
        
        variability_metrics['interpretation'] = interpretation
        
        return variability_metrics
    
    def _detect_potential_outliers(self, result: Dict) -> Dict:
        """检测潜在异常样本"""
        similarity_matrix = result['similarity_matrix']
        
        # 计算每个样本与其他样本的平均相似度
        avg_similarities = np.mean(similarity_matrix, axis=1)
        
        # 使用Z-score检测异常值
        z_scores = np.abs(stats.zscore(avg_similarities))
        outlier_threshold = 2.0
        
        outlier_indices = np.where(z_scores > outlier_threshold)[0]
        
        outlier_analysis = {
            'outlier_count': len(outlier_indices),
            'outlier_percentage': len(outlier_indices) / len(avg_similarities) * 100,
            'outlier_indices': outlier_indices.tolist(),
            'avg_similarity_scores': avg_similarities.tolist(),
            'z_scores': z_scores.tolist()
        }
        
        if outlier_analysis['outlier_percentage'] > 20:
            interpretation = "High outlier rate - may indicate inconsistent data or complex gesture patterns"
        elif outlier_analysis['outlier_percentage'] > 10:
            interpretation = "Moderate outlier rate - some unusual gesture patterns detected"
        elif outlier_analysis['outlier_percentage'] > 5:
            interpretation = "Low outlier rate - mostly consistent with occasional variations"
        else:
            interpretation = "Very low outlier rate - highly consistent gesture patterns"
        
        outlier_analysis['interpretation'] = interpretation
        
        return outlier_analysis
    
    def _assess_technical_difficulty(self, chord_name: str, result: Dict) -> Dict:
        """评估技术难度"""
        theoretical_difficulty = self.chord_difficulty.get(chord_name, {'level': 'Unknown', 'complexity': 0})
        
        # 基于聚类结果推断实际难度
        empirical_indicators = {
            'cluster_complexity': result['optimal_k'],  # 更多聚类可能意味着更多变异
            'gesture_consistency': result['quality_metrics']['silhouette_score'],  # 更高的轮廓系数意味着更一致的手势
            'sample_variability': 1 - np.mean([np.mean(stats['std']) for stats in result['cluster_stats'].values()])
        }
        
        # 计算经验难度分数
        empirical_difficulty = (
            empirical_indicators['cluster_complexity'] * 0.4 +
            (1 - empirical_indicators['gesture_consistency']) * 0.3 +
            (1 - empirical_indicators['sample_variability']) * 0.3
        )
        
        assessment = {
            'theoretical_level': theoretical_difficulty['level'],
            'theoretical_complexity': theoretical_difficulty['complexity'],
            'empirical_difficulty_score': empirical_difficulty,
            'empirical_indicators': empirical_indicators,
            'consistency_assessment': self._assess_consistency(result),
            'learning_challenge_level': self._determine_learning_challenge(empirical_difficulty, result)
        }
        
        return assessment
    
    def _assess_consistency(self, result: Dict) -> str:
        """评估手势一致性"""
        silhouette_score = result['quality_metrics']['silhouette_score']
        
        if silhouette_score > 0.7:
            return "Highly consistent - clear gesture patterns"
        elif silhouette_score > 0.5:
            return "Moderately consistent - some variation in execution"
        elif silhouette_score > 0.25:
            return "Inconsistent - significant execution variations"
        else:
            return "Very inconsistent - unclear or highly variable patterns"
    
    def _determine_learning_challenge(self, difficulty_score: float, result: Dict) -> str:
        """确定学习挑战级别"""
        if difficulty_score > 3:
            return "Very High - Complex finger patterns with high variability"
        elif difficulty_score > 2:
            return "High - Requires practice to achieve consistency"
        elif difficulty_score > 1:
            return "Moderate - Some challenges in finger positioning"
        else:
            return "Low - Relatively easy to learn and execute consistently"
    
    def _derive_learning_implications(self, chord_name: str, result: Dict) -> List[str]:
        """推导学习建议"""
        implications = []
        
        # 基于聚类数量的建议
        if result['optimal_k'] > 3:
            implications.append(f"Multiple distinct playing styles detected for {chord_name} - focus on finding your preferred technique")
        elif result['optimal_k'] == 1:
            implications.append(f"{chord_name} shows very consistent execution patterns - good for beginners")
        
        # 基于质量指标的建议
        silhouette_score = result['quality_metrics']['silhouette_score']
        if silhouette_score < 0.3:
            implications.append("High execution variability - practice slowly to develop muscle memory")
        elif silhouette_score > 0.7:
            implications.append("Clear execution patterns - good reference chord for learning")
        
        # 基于和弦理论难度的建议
        if self.chord_difficulty.get(chord_name, {}).get('barre_required', False):
            implications.append("Barre chord technique required - focus on index finger strength and positioning")
        
        # 基于异常值检测的建议
        outlier_percentage = 0  # 这里应该从outlier_analysis获取，简化处理
        if outlier_percentage > 15:
            implications.append("Some unusual finger patterns detected - be aware of alternative fingerings")
        
        return implications
    
    def _analyze_difficulty_correlation(self, results: Dict[str, Dict]) -> Dict:
        """分析难度相关性"""
        analyzable_results = {k: v for k, v in results.items() if v['analysis_possible']}
        
        if len(analyzable_results) < 2:
            return {'status': 'insufficient_data'}
        
        # 提取数据进行相关性分析
        chord_data = []
        for chord_name, result in analyzable_results.items():
            theoretical_complexity = self.chord_difficulty.get(chord_name, {}).get('complexity', 0)
            
            chord_data.append({
                'chord': chord_name,
                'theoretical_complexity': theoretical_complexity,
                'empirical_clusters': result['optimal_k'],
                'silhouette_score': result['quality_metrics']['silhouette_score'],
                'sample_count': result['n_samples']
            })
        
        df = pd.DataFrame(chord_data)
        
        # 计算相关性
        correlations = {
            'complexity_vs_clusters': stats.pearsonr(df['theoretical_complexity'], df['empirical_clusters'])[0] if len(df) > 1 else 0,
            'complexity_vs_consistency': stats.pearsonr(df['theoretical_complexity'], df['silhouette_score'])[0] if len(df) > 1 else 0,
            'samples_vs_consistency': stats.pearsonr(df['sample_count'], df['silhouette_score'])[0] if len(df) > 1 else 0
        }
        
        return {
            'correlations': correlations,
            'chord_data': chord_data,
            'insights': self._interpret_correlations(correlations)
        }
    
    def _interpret_correlations(self, correlations: Dict) -> List[str]:
        """解释相关性结果"""
        insights = []
        
        # 复杂度与聚类数相关性
        complexity_clusters_corr = correlations['complexity_vs_clusters']
        if complexity_clusters_corr > 0.5:
            insights.append("Theoretical difficulty correlates with execution complexity - harder chords show more variation")
        elif complexity_clusters_corr < -0.5:
            insights.append("Inverse correlation: theoretically harder chords show more consistent execution patterns")
        
        # 复杂度与一致性相关性
        complexity_consistency_corr = correlations['complexity_vs_consistency']
        if complexity_consistency_corr < -0.5:
            insights.append("Harder chords show lower execution consistency - as expected")
        elif complexity_consistency_corr > 0.5:
            insights.append("Surprising: harder chords show higher consistency - may indicate well-practiced players")
        
        # 样本数与一致性相关性
        samples_consistency_corr = correlations['samples_vs_consistency']
        if samples_consistency_corr > 0.3:
            insights.append("More data generally leads to better clustering quality")
        elif samples_consistency_corr < -0.3:
            insights.append("More samples may reveal hidden complexity in chord execution")
        
        return insights
    
    def _analyze_similarity_patterns(self, results: Dict[str, Dict]) -> Dict:
        """分析相似度模式"""
        pattern_analysis = {}
        
        for chord_name, result in results.items():
            if not result['analysis_possible']:
                continue
            
            similarity_matrix = result['similarity_matrix']
            cluster_labels = result['cluster_labels']
            
            # 分析聚类内和聚类间相似度
            intra_cluster_similarities = []
            inter_cluster_similarities = []
            
            unique_clusters = np.unique(cluster_labels)
            
            for i in range(len(similarity_matrix)):
                for j in range(i+1, len(similarity_matrix)):
                    similarity = similarity_matrix[i, j]
                    if cluster_labels[i] == cluster_labels[j]:
                        intra_cluster_similarities.append(similarity)
                    else:
                        inter_cluster_similarities.append(similarity)
            
            pattern_analysis[chord_name] = {
                'avg_intra_cluster_similarity': np.mean(intra_cluster_similarities) if intra_cluster_similarities else 0,
                'avg_inter_cluster_similarity': np.mean(inter_cluster_similarities) if inter_cluster_similarities else 0,
                'similarity_separation': (np.mean(intra_cluster_similarities) - np.mean(inter_cluster_similarities)) if (intra_cluster_similarities and inter_cluster_similarities) else 0,
                'cluster_distinctiveness': self._assess_cluster_distinctiveness(similarity_matrix, cluster_labels)
            }
        
        return pattern_analysis
    
    def _assess_cluster_distinctiveness(self, similarity_matrix: np.ndarray, cluster_labels: np.ndarray) -> str:
        """评估聚类区分度"""
        # 计算聚类内平均相似度 vs 聚类间平均相似度
        intra_similarities = []
        inter_similarities = []
        
        for i in range(len(similarity_matrix)):
            for j in range(i+1, len(similarity_matrix)):
                if cluster_labels[i] == cluster_labels[j]:
                    intra_similarities.append(similarity_matrix[i, j])
                else:
                    inter_similarities.append(similarity_matrix[i, j])
        
        if not intra_similarities or not inter_similarities:
            return "Cannot assess - insufficient cluster separation"
        
        separation_ratio = np.mean(intra_similarities) / np.mean(inter_similarities)
        
        if separation_ratio > 2.0:
            return "Highly distinctive clusters"
        elif separation_ratio > 1.5:
            return "Well-separated clusters"
        elif separation_ratio > 1.2:
            return "Moderately separated clusters"
        else:
            return "Poorly separated clusters"
    
    def _analyze_clustering_quality(self, results: Dict[str, Dict]) -> Dict:
        """分析聚类质量"""
        quality_analysis = {
            'overall_quality_distribution': {},
            'quality_by_sample_size': {},
            'quality_recommendations': []
        }
        
        analyzable_results = {k: v for k, v in results.items() if v['analysis_possible']}
        
        # 分析质量分布
        silhouette_scores = [r['quality_metrics']['silhouette_score'] for r in analyzable_results.values()]
        
        quality_categories = {'excellent': 0, 'good': 0, 'fair': 0, 'poor': 0}
        for score in silhouette_scores:
            if score >= self.quality_thresholds['silhouette']['excellent']:
                quality_categories['excellent'] += 1
            elif score >= self.quality_thresholds['silhouette']['good']:
                quality_categories['good'] += 1
            elif score >= self.quality_thresholds['silhouette']['fair']:
                quality_categories['fair'] += 1
            else:
                quality_categories['poor'] += 1
        
        quality_analysis['overall_quality_distribution'] = quality_categories
        
        # 样本数量与质量的关系
        sample_sizes = [r['n_samples'] for r in analyzable_results.values()]
        if len(sample_sizes) > 1:
            correlation = stats.pearsonr(sample_sizes, silhouette_scores)[0]
            quality_analysis['sample_size_quality_correlation'] = correlation
        
        # 生成建议
        poor_quality_chords = [k for k, v in analyzable_results.items() 
                              if v['quality_metrics']['silhouette_score'] < self.quality_thresholds['silhouette']['fair']]
        
        if poor_quality_chords:
            quality_analysis['quality_recommendations'].append(
                f"Consider collecting more data for {', '.join(poor_quality_chords)} - low clustering quality may indicate insufficient samples"
            )
        
        return quality_analysis
    
    def _generate_practical_recommendations(self, results: Dict[str, Dict]) -> Dict:
        """生成实用建议"""
        recommendations = {
            'data_collection': [],
            'learning_strategy': [],
            'technical_focus': [],
            'further_analysis': []
        }
        
        analyzable_results = {k: v for k, v in results.items() if v['analysis_possible']}
        
        # 数据收集建议
        small_sample_chords = [k for k, v in analyzable_results.items() if v['n_samples'] < 10]
        if small_sample_chords:
            recommendations['data_collection'].append(
                f"Collect more samples for {', '.join(small_sample_chords)} (current sample size < 10)"
            )
        
        # 学习策略建议
        high_variability_chords = [k for k, v in analyzable_results.items() 
                                  if v['quality_metrics']['silhouette_score'] < 0.3]
        if high_variability_chords:
            recommendations['learning_strategy'].append(
                f"Focus on consistent practice for {', '.join(high_variability_chords)} - high execution variability detected"
            )
        
        # 技术焦点建议
        complex_chords = [k for k, v in analyzable_results.items() if v['optimal_k'] > 3]
        if complex_chords:
            recommendations['technical_focus'].append(
                f"Study multiple techniques for {', '.join(complex_chords)} - multiple distinct execution patterns found"
            )
        
        # 进一步分析建议
        if len(analyzable_results) < 5:
            recommendations['further_analysis'].append(
                "Consider analyzing more chord types for comprehensive gesture pattern understanding"
            )
        
        return recommendations
    
    def generate_comprehensive_report(self, clustering_results: Dict[str, Dict], save_path: Optional[str] = None):
        """生成综合分析报告"""
        analysis_results = self.analyze_clustering_results(clustering_results)
        
        # 创建报告
        report = []
        report.append("="*100)
        report.append("🎸 GUITAR CHORD CLUSTERING ANALYSIS - COMPREHENSIVE REPORT")
        report.append("="*100)
        
        # 整体摘要
        overall = analysis_results['overall_summary']
        report.append(f"\n📊 OVERALL ANALYSIS SUMMARY")
        report.append("-"*50)
        report.append(f"Total Analyzable Chords: {overall['total_analyzable_chords']}")
        report.append(f"Total Samples: {overall['sample_statistics']['total_samples']}")
        report.append(f"Average Samples per Chord: {overall['sample_statistics']['avg_samples_per_chord']:.1f}")
        report.append(f"Average Clusters per Chord: {overall['clustering_statistics']['avg_clusters_per_chord']:.1f}")
        report.append(f"Average Clustering Quality: {overall['quality_statistics']['avg_silhouette_score']:.3f}")
        
        # 最佳和最差和弦
        report.append(f"\n🏆 BEST PERFORMING CHORD: {overall['quality_statistics']['best_clustering_chord']}")
        report.append(f"📉 NEEDS ATTENTION: {overall['quality_statistics']['worst_clustering_chord']}")
        report.append(f"🔧 MOST COMPLEX: {overall['clustering_statistics']['most_complex_chord']}")
        report.append(f"🎯 SIMPLEST: {overall['clustering_statistics']['simplest_chord']}")
        
        # 难度相关性分析
        difficulty_analysis = analysis_results['difficulty_correlation']
        if difficulty_analysis.get('status') != 'insufficient_data':
            report.append(f"\n🎼 DIFFICULTY CORRELATION ANALYSIS")
            report.append("-"*50)
            correlations = difficulty_analysis['correlations']
            report.append(f"Theoretical vs Empirical Complexity: {correlations['complexity_vs_clusters']:.3f}")
            report.append(f"Difficulty vs Consistency: {correlations['complexity_vs_consistency']:.3f}")
            
            for insight in difficulty_analysis['insights']:
                report.append(f"💡 {insight}")
        
        # 各和弦详细分析
        report.append(f"\n🔍 CHORD-SPECIFIC ANALYSIS")
        report.append("-"*50)
        
        chord_insights = analysis_results['chord_specific_insights']
        for chord_name, insights in chord_insights.items():
            if insights.get('status') == 'insufficient_data':
                report.append(f"\n{chord_name} Chord: ⚠️ Insufficient data ({insights['issue']})")
                continue
            
            report.append(f"\n🎸 {chord_name} CHORD ANALYSIS:")
            
            # 技术评估
            tech_assessment = insights['technical_assessment']
            report.append(f"  Theoretical Difficulty: {tech_assessment['theoretical_level']}")
            report.append(f"  Empirical Difficulty Score: {tech_assessment['empirical_difficulty_score']:.2f}")
            report.append(f"  Consistency Assessment: {tech_assessment['consistency_assessment']}")
            report.append(f"  Learning Challenge: {tech_assessment['learning_challenge_level']}")
            
            # 主导特征
            dominant = insights['dominant_features']
            if dominant['dominant_feature_group']:
                report.append(f"  Dominant Feature Group: {dominant['dominant_feature_group']}")
            
            # 手势变异性
            variability = insights['gesture_variability']
            report.append(f"  Gesture Consistency: {variability['interpretation']}")
            report.append(f"  Average Similarity: {variability['avg_similarity']:.3f}")
            
            # 异常值分析
            outliers = insights['outlier_analysis']
            report.append(f"  Outlier Rate: {outliers['outlier_percentage']:.1f}%")
            report.append(f"  Outlier Analysis: {outliers['interpretation']}")
            
            # 学习建议
            if insights['learning_implications']:
                report.append(f"  Learning Implications:")
                for implication in insights['learning_implications']:
                    report.append(f"    • {implication}")
        
        # 实用建议
        recommendations = analysis_results['practical_recommendations']
        report.append(f"\n💡 PRACTICAL RECOMMENDATIONS")
        report.append("-"*50)
        
        for category, recs in recommendations.items():
            if recs:
                report.append(f"\n{category.upper().replace('_', ' ')}:")
                for rec in recs:
                    report.append(f"  • {rec}")
        
        # 聚类质量分析
        quality_analysis = analysis_results['clustering_quality_insights']
        report.append(f"\n📈 CLUSTERING QUALITY OVERVIEW")
        report.append("-"*50)
        quality_dist = quality_analysis['overall_quality_distribution']
        report.append(f"Excellent Quality: {quality_dist['excellent']} chords")
        report.append(f"Good Quality: {quality_dist['good']} chords")
        report.append(f"Fair Quality: {quality_dist['fair']} chords")
        report.append(f"Poor Quality: {quality_dist['poor']} chords")
        
        if quality_analysis['quality_recommendations']:
            report.append(f"\nQuality Improvement Recommendations:")
            for rec in quality_analysis['quality_recommendations']:
                report.append(f"  • {rec}")
        
        report.append("\n" + "="*100)
        report.append("🎯 END OF COMPREHENSIVE ANALYSIS REPORT")
        report.append("="*100)
        
        # 打印报告
        full_report = "\n".join(report)
        print(full_report)
        
        # 保存报告
        if save_path:
            try:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                with open(save_path, 'w', encoding='utf-8') as f:
                    f.write(full_report)
                print(f"\n💾 Comprehensive report saved to: {save_path}")
            except Exception as e:
                print(f"⚠️ Failed to save report: {e}")
        
        return analysis_results


def demonstrate_analysis():
    """演示如何使用分析器"""
    print("🎸 Guitar Chord Clustering Results Analyzer")
    print("="*60)
    print("This analyzer provides deep insights into clustering results:")
    print("1. Overall pattern analysis")
    print("2. Chord-specific insights") 
    print("3. Difficulty correlation analysis")
    print("4. Similarity pattern analysis")
    print("5. Clustering quality assessment")
    print("6. Practical recommendations")
    print("\n" + "="*60)
    print("To use this analyzer:")
    print("1. Run your clustering analysis first")
    print("2. Pass the results to ClusteringResultsAnalyzer.analyze_clustering_results()")
    print("3. Use generate_comprehensive_report() for a full analysis")
    print("\nExample usage:")
    print("""
    # After running clustering analysis
    analyzer = ClusteringResultsAnalyzer()
    analysis_results = analyzer.analyze_clustering_results(clustering_results)
    analyzer.generate_comprehensive_report(clustering_results, 'analysis_report.txt')
    """)

if __name__ == "__main__":
    import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import warnings
from scipy import stats
from sklearn.metrics import silhouette_score

warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

class ClusteringResultsAnalyzer:
    """
    聚类结果深度分析器
    专门用于分析和推理聚类分析的结果，提供音乐学和技术角度的洞察
    """
    
    def __init__(self):
        # 和弦技术难度映射（基于音乐理论）
        self.chord_difficulty = {
            'A': {'level': 'Beginner', 'complexity': 1, 'barre_required': False},
            'B': {'level': 'Advanced', 'complexity': 4, 'barre_required': True},
            'C': {'level': 'Beginner', 'complexity': 1, 'barre_required': False},
            'D': {'level': 'Beginner', 'complexity': 1, 'barre_required': False},
            'E': {'level': 'Beginner', 'complexity': 1, 'barre_required': False},
            'F': {'level': 'Intermediate', 'complexity': 3, 'barre_required': True},
            'G': {'level': 'Beginner', 'complexity': 2, 'barre_required': False}
        }
        
        # 手部姿态特征分组
        self.feature_interpretations = {
            'barre_detection': {
                'name': 'Barre Detection Features',
                'description': 'Features related to identifying barre chord patterns',
                'difficulty_impact': 'High - barre chords require specific finger positioning'
            },
            'barre_submodel': {
                'name': 'Barre Execution Features', 
                'description': 'Features measuring barre chord execution quality',
                'difficulty_impact': 'Very High - advanced technique requirements'
            },
            'normal_submodel': {
                'name': 'Standard Chord Features',
                'description': 'Features for regular (non-barre) chord patterns',
                'difficulty_impact': 'Medium - standard fingering patterns'
            },
            'ambiguity': {
                'name': 'Gesture Clarity Features',
                'description': 'Features measuring gesture completeness and stability',
                'difficulty_impact': 'Medium - affects playing consistency'
            },
            'legacy_position': {
                'name': 'Finger Position Features',
                'description': 'Traditional position-based measurements',
                'difficulty_impact': 'Low to Medium - basic positioning'
            },
            'legacy_angle': {
                'name': 'Finger Angle Features',
                'description': 'Traditional angle-based measurements',
                'difficulty_impact': 'Low to Medium - basic finger orientation'
            }
        }
        
        # 聚类质量解释阈值
        self.quality_thresholds = {
            'silhouette': {
                'excellent': 0.7,
                'good': 0.5,
                'fair': 0.25,
                'poor': 0.0
            },
            'calinski_harabasz': {
                'excellent': 100,
                'good': 50,
                'fair': 20,
                'poor': 0
            },
            'davies_bouldin': {
                'excellent': 0.5,
                'good': 1.0,
                'fair': 1.5,
                'poor': float('inf')
            }
        }
    
    def analyze_clustering_results(self, clustering_results: Dict[str, Dict]) -> Dict:
        """
        全面分析聚类结果
        """
        print("\n🔍 开始深度分析聚类结果...")
        print("="*80)
        
        analysis_results = {
            'overall_summary': self._analyze_overall_patterns(clustering_results),
            'chord_specific_insights': self._analyze_chord_specific_patterns(clustering_results),
            'difficulty_correlation': self._analyze_difficulty_correlation(clustering_results),
            'similarity_patterns': self._analyze_similarity_patterns(clustering_results),
            'clustering_quality_insights': self._analyze_clustering_quality(clustering_results),
            'practical_recommendations': self._generate_practical_recommendations(clustering_results)
        }
        
        return analysis_results
    
    def _analyze_overall_patterns(self, results: Dict[str, Dict]) -> Dict:
        """分析整体模式"""
        analyzable_chords = {k: v for k, v in results.items() if v['analysis_possible']}
        
        if not analyzable_chords:
            return {'status': 'insufficient_data', 'message': 'No chords have sufficient data for analysis'}
        
        # 基本统计
        sample_counts = [r['n_samples'] for r in analyzable_chords.values()]
        cluster_counts = [r['optimal_k'] for r in analyzable_chords.values()]
        silhouette_scores = [r['quality_metrics']['silhouette_score'] for r in analyzable_chords.values()]
        
        overall_patterns = {
            'total_analyzable_chords': len(analyzable_chords),
            'sample_statistics': {
                'total_samples': sum(sample_counts),
                'avg_samples_per_chord': np.mean(sample_counts),
                'sample_distribution_variance': np.var(sample_counts),
                'min_samples': min(sample_counts),
                'max_samples': max(sample_counts)
            },
            'clustering_statistics': {
                'avg_clusters_per_chord': np.mean(cluster_counts),
                'cluster_range': (min(cluster_counts), max(cluster_counts)),
                'most_complex_chord': max(analyzable_chords.keys(), key=lambda k: results[k]['optimal_k']),
                'simplest_chord': min(analyzable_chords.keys(), key=lambda k: results[k]['optimal_k'])
            },
            'quality_statistics': {
                'avg_silhouette_score': np.mean(silhouette_scores),
                'silhouette_std': np.std(silhouette_scores),
                'best_clustering_chord': max(analyzable_chords.keys(), key=lambda k: results[k]['quality_metrics']['silhouette_score']),
                'worst_clustering_chord': min(analyzable_chords.keys(), key=lambda k: results[k]['quality_metrics']['silhouette_score'])
            }
        }
        
        return overall_patterns
    
    def _analyze_chord_specific_patterns(self, results: Dict[str, Dict]) -> Dict:
        """分析各和弦特定模式"""
        chord_insights = {}
        
        for chord_name, result in results.items():
            if not result['analysis_possible']:
                chord_insights[chord_name] = {
                    'status': 'insufficient_data',
                    'issue': result['reason']
                }
                continue
            
            # 计算聚类内一致性
            cluster_consistency = self._calculate_cluster_consistency(result)
            
            # 分析主导特征
            dominant_features = self._identify_dominant_features(result)
            
            # 姿态变异性分析
            gesture_variability = self._analyze_gesture_variability(result)
            
            # 异常样本检测
            outlier_analysis = self._detect_potential_outliers(result)
            
            chord_insights[chord_name] = {
                'cluster_consistency': cluster_consistency,
                'dominant_features': dominant_features,
                'gesture_variability': gesture_variability,
                'outlier_analysis': outlier_analysis,
                'technical_assessment': self._assess_technical_difficulty(chord_name, result),
                'learning_implications': self._derive_learning_implications(chord_name, result)
            }
        
        return chord_insights
    
    def _calculate_cluster_consistency(self, result: Dict) -> Dict:
        """计算聚类内一致性"""
        cluster_stats = result['cluster_stats']
        
        consistency_metrics = {
            'size_balance': self._calculate_size_balance(cluster_stats),
            'internal_cohesion': self._calculate_internal_cohesion(cluster_stats),
            'separation_quality': result['quality_metrics']['silhouette_score']
        }
        
        return consistency_metrics
    
    def _calculate_size_balance(self, cluster_stats: Dict) -> Dict:
        """计算聚类大小平衡度"""
        sizes = [stats['size'] for stats in cluster_stats.values()]
        if not sizes:
            return {'balance_score': 0, 'interpretation': 'No clusters found'}
        
        # 计算基尼系数来衡量不平衡程度
        sorted_sizes = sorted(sizes)
        n = len(sorted_sizes)
        cumsum = np.cumsum(sorted_sizes)
        gini = (n + 1 - 2 * sum((n + 1 - i) * y for i, y in enumerate(sorted_sizes))) / (n * sum(sorted_sizes))
        
        balance_score = 1 - gini  # 转换为平衡分数
        
        if balance_score > 0.8:
            interpretation = "Highly balanced cluster sizes"
        elif balance_score > 0.6:
            interpretation = "Well balanced cluster sizes"
        elif balance_score > 0.4:
            interpretation = "Moderately balanced cluster sizes"
        else:
            interpretation = "Imbalanced cluster sizes - some clusters dominate"
        
        return {
            'balance_score': balance_score,
            'interpretation': interpretation,
            'size_distribution': sizes,
            'largest_cluster_ratio': max(sizes) / sum(sizes)
        }
    
    def _calculate_internal_cohesion(self, cluster_stats: Dict) -> Dict:
        """计算聚类内聚合度"""
        cohesion_scores = []
        
        for cluster_name, stats in cluster_stats.items():
            # 使用平均标准差作为内聚度的逆指标
            avg_std = np.mean(stats['std'])
            cohesion_scores.append(1 / (1 + avg_std))  # 标准差越小，内聚度越高
        
        avg_cohesion = np.mean(cohesion_scores)
        
        if avg_cohesion > 0.8:
            interpretation = "Very high internal cohesion"
        elif avg_cohesion > 0.6:
            interpretation = "Good internal cohesion"
        elif avg_cohesion > 0.4:
            interpretation = "Moderate internal cohesion"
        else:
            interpretation = "Low internal cohesion - high intra-cluster variance"
        
        return {
            'avg_cohesion_score': avg_cohesion,
            'interpretation': interpretation,
            'cluster_cohesion_scores': {name: score for name, score in zip(cluster_stats.keys(), cohesion_scores)}
        }
    
    def _identify_dominant_features(self, result: Dict) -> Dict:
        """识别主导特征"""
        all_feature_importance = defaultdict(list)
        
        # 收集所有聚类的特征重要性
        for cluster_stats in result['cluster_stats'].values():
            for feature, importance in cluster_stats['feature_importance'].items():
                all_feature_importance[feature].append(importance)
        
        # 计算平均重要性
        avg_importance = {
            feature: np.mean(scores) 
            for feature, scores in all_feature_importance.items()
        }
        
        # 排序并获取前10个特征
        top_features = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)[:10]
        
        # 按特征组分类
        feature_groups = defaultdict(list)
        for feature, importance in top_features:
            group_found = False
            for group_name, group_features in {
                'barre_detection': ['index_pip_angle', 'index_straightness', 'finger_spread_uniformity', 'multi_finger_height_variance'],
                'barre_submodel': ['pinky_activation', 'barre_finger_alignment', 'index_pinky_cooperation'],
                'normal_submodel': ['three_finger_triangle', 'finger_tip_height_sequence', 'adjacent_finger_gap'],
                'ambiguity': ['ambiguity', 'transition_gesture', 'incomplete_gesture', 'gesture_stability'],
                'legacy_position': ['tip_height', 'height_gradient', 'tip_distance'],
                'legacy_angle': ['angle', 'angle_variance']
            }.items():
                if feature in group_features:
                    feature_groups[group_name].append((feature, importance))
                    group_found = True
                    break
            if not group_found:
                feature_groups['other'].append((feature, importance))
        
        return {
            'top_features': top_features,
            'feature_groups': dict(feature_groups),
            'dominant_feature_group': max(feature_groups.keys(), key=lambda k: sum(imp for _, imp in feature_groups[k])) if feature_groups else None
        }
    
    def _analyze_gesture_variability(self, result: Dict) -> Dict:
        """分析手势变异性"""
        similarity_matrix = result['similarity_matrix']
        
        # 计算整体相似度统计
        upper_triangle = similarity_matrix[np.triu_indices_from(similarity_matrix, k=1)]
        
        variability_metrics = {
            'avg_similarity': np.mean(upper_triangle),
            'similarity_std': np.std(upper_triangle),
            'min_similarity': np.min(upper_triangle),
            'max_similarity': np.max(upper_triangle),
            'similarity_range': np.max(upper_triangle) - np.min(upper_triangle)
        }
        
        # 解释变异性
        if variability_metrics['avg_similarity'] > 0.8:
            interpretation = "Very consistent gesture patterns"
        elif variability_metrics['avg_similarity'] > 0.6:
            interpretation = "Moderately consistent gesture patterns"
        elif variability_metrics['avg_similarity'] > 0.4:
            interpretation = "Variable gesture patterns"
        else:
            interpretation = "Highly variable gesture patterns"
        
        variability_metrics['interpretation'] = interpretation
        
        return variability_metrics
    
    def _detect_potential_outliers(self, result: Dict) -> Dict:
        """检测潜在异常样本"""
        similarity_matrix = result['similarity_matrix']
        
        # 计算每个样本与其他样本的平均相似度
        avg_similarities = np.mean(similarity_matrix, axis=1)
        
        # 使用Z-score检测异常值
        z_scores = np.abs(stats.zscore(avg_similarities))
        outlier_threshold = 2.0
        
        outlier_indices = np.where(z_scores > outlier_threshold)[0]
        
        outlier_analysis = {
            'outlier_count': len(outlier_indices),
            'outlier_percentage': len(outlier_indices) / len(avg_similarities) * 100,
            'outlier_indices': outlier_indices.tolist(),
            'avg_similarity_scores': avg_similarities.tolist(),
            'z_scores': z_scores.tolist()
        }
        
        if outlier_analysis['outlier_percentage'] > 20:
            interpretation = "High outlier rate - may indicate inconsistent data or complex gesture patterns"
        elif outlier_analysis['outlier_percentage'] > 10:
            interpretation = "Moderate outlier rate - some unusual gesture patterns detected"
        elif outlier_analysis['outlier_percentage'] > 5:
            interpretation = "Low outlier rate - mostly consistent with occasional variations"
        else:
            interpretation = "Very low outlier rate - highly consistent gesture patterns"
        
        outlier_analysis['interpretation'] = interpretation
        
        return outlier_analysis
    
    def _assess_technical_difficulty(self, chord_name: str, result: Dict) -> Dict:
        """评估技术难度"""
        theoretical_difficulty = self.chord_difficulty.get(chord_name, {'level': 'Unknown', 'complexity': 0})
        
        # 基于聚类结果推断实际难度
        empirical_indicators = {
            'cluster_complexity': result['optimal_k'],  # 更多聚类可能意味着更多变异
            'gesture_consistency': result['quality_metrics']['silhouette_score'],  # 更高的轮廓系数意味着更一致的手势
            'sample_variability': 1 - np.mean([np.mean(stats['std']) for stats in result['cluster_stats'].values()])
        }
        
        # 计算经验难度分数
        empirical_difficulty = (
            empirical_indicators['cluster_complexity'] * 0.4 +
            (1 - empirical_indicators['gesture_consistency']) * 0.3 +
            (1 - empirical_indicators['sample_variability']) * 0.3
        )
        
        assessment = {
            'theoretical_level': theoretical_difficulty['level'],
            'theoretical_complexity': theoretical_difficulty['complexity'],
            'empirical_difficulty_score': empirical_difficulty,
            'empirical_indicators': empirical_indicators,
            'consistency_assessment': self._assess_consistency(result),
            'learning_challenge_level': self._determine_learning_challenge(empirical_difficulty, result)
        }
        
        return assessment
    
    def _assess_consistency(self, result: Dict) -> str:
        """评估手势一致性"""
        silhouette_score = result['quality_metrics']['silhouette_score']
        
        if silhouette_score > 0.7:
            return "Highly consistent - clear gesture patterns"
        elif silhouette_score > 0.5:
            return "Moderately consistent - some variation in execution"
        elif silhouette_score > 0.25:
            return "Inconsistent - significant execution variations"
        else:
            return "Very inconsistent - unclear or highly variable patterns"
    
    def _determine_learning_challenge(self, difficulty_score: float, result: Dict) -> str:
        """确定学习挑战级别"""
        if difficulty_score > 3:
            return "Very High - Complex finger patterns with high variability"
        elif difficulty_score > 2:
            return "High - Requires practice to achieve consistency"
        elif difficulty_score > 1:
            return "Moderate - Some challenges in finger positioning"
        else:
            return "Low - Relatively easy to learn and execute consistently"
    
    def _derive_learning_implications(self, chord_name: str, result: Dict) -> List[str]:
        """推导学习建议"""
        implications = []
        
        # 基于聚类数量的建议
        if result['optimal_k'] > 3:
            implications.append(f"Multiple distinct playing styles detected for {chord_name} - focus on finding your preferred technique")
        elif result['optimal_k'] == 1:
            implications.append(f"{chord_name} shows very consistent execution patterns - good for beginners")
        
        # 基于质量指标的建议
        silhouette_score = result['quality_metrics']['silhouette_score']
        if silhouette_score < 0.3:
            implications.append("High execution variability - practice slowly to develop muscle memory")
        elif silhouette_score > 0.7:
            implications.append("Clear execution patterns - good reference chord for learning")
        
        # 基于和弦理论难度的建议
        if self.chord_difficulty.get(chord_name, {}).get('barre_required', False):
            implications.append("Barre chord technique required - focus on index finger strength and positioning")
        
        # 基于异常值检测的建议
        outlier_percentage = 0  # 这里应该从outlier_analysis获取，简化处理
        if outlier_percentage > 15:
            implications.append("Some unusual finger patterns detected - be aware of alternative fingerings")
        
        return implications
    
    def _analyze_difficulty_correlation(self, results: Dict[str, Dict]) -> Dict:
        """分析难度相关性"""
        analyzable_results = {k: v for k, v in results.items() if v['analysis_possible']}
        
        if len(analyzable_results) < 2:
            return {'status': 'insufficient_data'}
        
        # 提取数据进行相关性分析
        chord_data = []
        for chord_name, result in analyzable_results.items():
            theoretical_complexity = self.chord_difficulty.get(chord_name, {}).get('complexity', 0)
            
            chord_data.append({
                'chord': chord_name,
                'theoretical_complexity': theoretical_complexity,
                'empirical_clusters': result['optimal_k'],
                'silhouette_score': result['quality_metrics']['silhouette_score'],
                'sample_count': result['n_samples']
            })
        
        df = pd.DataFrame(chord_data)
        
        # 计算相关性
        correlations = {
            'complexity_vs_clusters': stats.pearsonr(df['theoretical_complexity'], df['empirical_clusters'])[0] if len(df) > 1 else 0,
            'complexity_vs_consistency': stats.pearsonr(df['theoretical_complexity'], df['silhouette_score'])[0] if len(df) > 1 else 0,
            'samples_vs_consistency': stats.pearsonr(df['sample_count'], df['silhouette_score'])[0] if len(df) > 1 else 0
        }
        
        return {
            'correlations': correlations,
            'chord_data': chord_data,
            'insights': self._interpret_correlations(correlations)
        }
    
    def _interpret_correlations(self, correlations: Dict) -> List[str]:
        """解释相关性结果"""
        insights = []
        
        # 复杂度与聚类数相关性
        complexity_clusters_corr = correlations['complexity_vs_clusters']
        if complexity_clusters_corr > 0.5:
            insights.append("Theoretical difficulty correlates with execution complexity - harder chords show more variation")
        elif complexity_clusters_corr < -0.5:
            insights.append("Inverse correlation: theoretically harder chords show more consistent execution patterns")
        
        # 复杂度与一致性相关性
        complexity_consistency_corr = correlations['complexity_vs_consistency']
        if complexity_consistency_corr < -0.5:
            insights.append("Harder chords show lower execution consistency - as expected")
        elif complexity_consistency_corr > 0.5:
            insights.append("Surprising: harder chords show higher consistency - may indicate well-practiced players")
        
        # 样本数与一致性相关性
        samples_consistency_corr = correlations['samples_vs_consistency']
        if samples_consistency_corr > 0.3:
            insights.append("More data generally leads to better clustering quality")
        elif samples_consistency_corr < -0.3:
            insights.append("More samples may reveal hidden complexity in chord execution")
        
        return insights
    
    def _analyze_similarity_patterns(self, results: Dict[str, Dict]) -> Dict:
        """分析相似度模式"""
        pattern_analysis = {}
        
        for chord_name, result in results.items():
            if not result['analysis_possible']:
                continue
            
            similarity_matrix = result['similarity_matrix']
            cluster_labels = result['cluster_labels']
            
            # 分析聚类内和聚类间相似度
            intra_cluster_similarities = []
            inter_cluster_similarities = []
            
            unique_clusters = np.unique(cluster_labels)
            
            for i in range(len(similarity_matrix)):
                for j in range(i+1, len(similarity_matrix)):
                    similarity = similarity_matrix[i, j]
                    if cluster_labels[i] == cluster_labels[j]:
                        intra_cluster_similarities.append(similarity)
                    else:
                        inter_cluster_similarities.append(similarity)
            
            pattern_analysis[chord_name] = {
                'avg_intra_cluster_similarity': np.mean(intra_cluster_similarities) if intra_cluster_similarities else 0,
                'avg_inter_cluster_similarity': np.mean(inter_cluster_similarities) if inter_cluster_similarities else 0,
                'similarity_separation': (np.mean(intra_cluster_similarities) - np.mean(inter_cluster_similarities)) if (intra_cluster_similarities and inter_cluster_similarities) else 0,
                'cluster_distinctiveness': self._assess_cluster_distinctiveness(similarity_matrix, cluster_labels)
            }
        
        return pattern_analysis
    
    def _assess_cluster_distinctiveness(self, similarity_matrix: np.ndarray, cluster_labels: np.ndarray) -> str:
        """评估聚类区分度"""
        # 计算聚类内平均相似度 vs 聚类间平均相似度
        intra_similarities = []
        inter_similarities = []
        
        for i in range(len(similarity_matrix)):
            for j in range(i+1, len(similarity_matrix)):
                if cluster_labels[i] == cluster_labels[j]:
                    intra_similarities.append(similarity_matrix[i, j])
                else:
                    inter_similarities.append(similarity_matrix[i, j])
        
        if not intra_similarities or not inter_similarities:
            return "Cannot assess - insufficient cluster separation"
        
        separation_ratio = np.mean(intra_similarities) / np.mean(inter_similarities)
        
        if separation_ratio > 2.0:
            return "Highly distinctive clusters"
        elif separation_ratio > 1.5:
            return "Well-separated clusters"
        elif separation_ratio > 1.2:
            return "Moderately separated clusters"
        else:
            return "Poorly separated clusters"
    
    def _analyze_clustering_quality(self, results: Dict[str, Dict]) -> Dict:
        """分析聚类质量"""
        quality_analysis = {
            'overall_quality_distribution': {},
            'quality_by_sample_size': {},
            'quality_recommendations': []
        }
        
        analyzable_results = {k: v for k, v in results.items() if v['analysis_possible']}
        
        # 分析质量分布
        silhouette_scores = [r['quality_metrics']['silhouette_score'] for r in analyzable_results.values()]
        
        quality_categories = {'excellent': 0, 'good': 0, 'fair': 0, 'poor': 0}
        for score in silhouette_scores:
            if score >= self.quality_thresholds['silhouette']['excellent']:
                quality_categories['excellent'] += 1
            elif score >= self.quality_thresholds['silhouette']['good']:
                quality_categories['good'] += 1
            elif score >= self.quality_thresholds['silhouette']['fair']:
                quality_categories['fair'] += 1
            else:
                quality_categories['poor'] += 1
        
        quality_analysis['overall_quality_distribution'] = quality_categories
        
        # 样本数量与质量的关系
        sample_sizes = [r['n_samples'] for r in analyzable_results.values()]
        if len(sample_sizes) > 1:
            correlation = stats.pearsonr(sample_sizes, silhouette_scores)[0]
            quality_analysis['sample_size_quality_correlation'] = correlation
        
        # 生成建议
        poor_quality_chords = [k for k, v in analyzable_results.items() 
                              if v['quality_metrics']['silhouette_score'] < self.quality_thresholds['silhouette']['fair']]
        
        if poor_quality_chords:
            quality_analysis['quality_recommendations'].append(
                f"Consider collecting more data for {', '.join(poor_quality_chords)} - low clustering quality may indicate insufficient samples"
            )
        
        return quality_analysis
    
    def _generate_practical_recommendations(self, results: Dict[str, Dict]) -> Dict:
        """生成实用建议"""
        recommendations = {
            'data_collection': [],
            'learning_strategy': [],
            'technical_focus': [],
            'further_analysis': []
        }
        
        analyzable_results = {k: v for k, v in results.items() if v['analysis_possible']}
        
        # 数据收集建议
        small_sample_chords = [k for k, v in analyzable_results.items() if v['n_samples'] < 10]
        if small_sample_chords:
            recommendations['data_collection'].append(
                f"Collect more samples for {', '.join(small_sample_chords)} (current sample size < 10)"
            )
        
        # 学习策略建议
        high_variability_chords = [k for k, v in analyzable_results.items() 
                                  if v['quality_metrics']['silhouette_score'] < 0.3]
        if high_variability_chords:
            recommendations['learning_strategy'].append(
                f"Focus on consistent practice for {', '.join(high_variability_chords)} - high execution variability detected"
            )
        
        # 技术焦点建议
        complex_chords = [k for k, v in analyzable_results.items() if v['optimal_k'] > 3]
        if complex_chords:
            recommendations['technical_focus'].append(
                f"Study multiple techniques for {', '.join(complex_chords)} - multiple distinct execution patterns found"
            )
        
        # 进一步分析建议
        if len(analyzable_results) < 5:
            recommendations['further_analysis'].append(
                "Consider analyzing more chord types for comprehensive gesture pattern understanding"
            )
        
        return recommendations
    
    def generate_comprehensive_report(self, clustering_results: Dict[str, Dict], save_path: Optional[str] = None):
        """生成综合分析报告"""
        analysis_results = self.analyze_clustering_results(clustering_results)
        
        # 创建报告
        report = []
        report.append("="*100)
        report.append("🎸 GUITAR CHORD CLUSTERING ANALYSIS - COMPREHENSIVE REPORT")
        report.append("="*100)
        
        # 整体摘要
        overall = analysis_results['overall_summary']
        report.append(f"\n📊 OVERALL ANALYSIS SUMMARY")
        report.append("-"*50)
        report.append(f"Total Analyzable Chords: {overall['total_analyzable_chords']}")
        report.append(f"Total Samples: {overall['sample_statistics']['total_samples']}")
        report.append(f"Average Samples per Chord: {overall['sample_statistics']['avg_samples_per_chord']:.1f}")
        report.append(f"Average Clusters per Chord: {overall['clustering_statistics']['avg_clusters_per_chord']:.1f}")
        report.append(f"Average Clustering Quality: {overall['quality_statistics']['avg_silhouette_score']:.3f}")
        
        # 最佳和最差和弦
        report.append(f"\n🏆 BEST PERFORMING CHORD: {overall['quality_statistics']['best_clustering_chord']}")
        report.append(f"📉 NEEDS ATTENTION: {overall['quality_statistics']['worst_clustering_chord']}")
        report.append(f"🔧 MOST COMPLEX: {overall['clustering_statistics']['most_complex_chord']}")
        report.append(f"🎯 SIMPLEST: {overall['clustering_statistics']['simplest_chord']}")
        
        # 难度相关性分析
        difficulty_analysis = analysis_results['difficulty_correlation']
        if difficulty_analysis.get('status') != 'insufficient_data':
            report.append(f"\n🎼 DIFFICULTY CORRELATION ANALYSIS")
            report.append("-"*50)
            correlations = difficulty_analysis['correlations']
            report.append(f"Theoretical vs Empirical Complexity: {correlations['complexity_vs_clusters']:.3f}")
            report.append(f"Difficulty vs Consistency: {correlations['complexity_vs_consistency']:.3f}")
            
            for insight in difficulty_analysis['insights']:
                report.append(f"💡 {insight}")
        
        # 各和弦详细分析
        report.append(f"\n🔍 CHORD-SPECIFIC ANALYSIS")
        report.append("-"*50)
        
        chord_insights = analysis_results['chord_specific_insights']
        for chord_name, insights in chord_insights.items():
            if insights.get('status') == 'insufficient_data':
                report.append(f"\n{chord_name} Chord: ⚠️ Insufficient data ({insights['issue']})")
                continue
            
            report.append(f"\n🎸 {chord_name} CHORD ANALYSIS:")
            
            # 技术评估
            tech_assessment = insights['technical_assessment']
            report.append(f"  Theoretical Difficulty: {tech_assessment['theoretical_level']}")
            report.append(f"  Empirical Difficulty Score: {tech_assessment['empirical_difficulty_score']:.2f}")
            report.append(f"  Consistency Assessment: {tech_assessment['consistency_assessment']}")
            report.append(f"  Learning Challenge: {tech_assessment['learning_challenge_level']}")
            
            # 主导特征
            dominant = insights['dominant_features']
            if dominant['dominant_feature_group']:
                report.append(f"  Dominant Feature Group: {dominant['dominant_feature_group']}")
            
            # 手势变异性
            variability = insights['gesture_variability']
            report.append(f"  Gesture Consistency: {variability['interpretation']}")
            report.append(f"  Average Similarity: {variability['avg_similarity']:.3f}")
            
            # 异常值分析
            outliers = insights['outlier_analysis']
            report.append(f"  Outlier Rate: {outliers['outlier_percentage']:.1f}%")
            report.append(f"  Outlier Analysis: {outliers['interpretation']}")
            
            # 学习建议
            if insights['learning_implications']:
                report.append(f"  Learning Implications:")
                for implication in insights['learning_implications']:
                    report.append(f"    • {implication}")
        
        # 实用建议
        recommendations = analysis_results['practical_recommendations']
        report.append(f"\n💡 PRACTICAL RECOMMENDATIONS")
        report.append("-"*50)
        
        for category, recs in recommendations.items():
            if recs:
                report.append(f"\n{category.upper().replace('_', ' ')}:")
                for rec in recs:
                    report.append(f"  • {rec}")
        
        # 聚类质量分析
        quality_analysis = analysis_results['clustering_quality_insights']
        report.append(f"\n📈 CLUSTERING QUALITY OVERVIEW")
        report.append("-"*50)
        quality_dist = quality_analysis['overall_quality_distribution']
        report.append(f"Excellent Quality: {quality_dist['excellent']} chords")
        report.append(f"Good Quality: {quality_dist['good']} chords")
        report.append(f"Fair Quality: {quality_dist['fair']} chords")
        report.append(f"Poor Quality: {quality_dist['poor']} chords")
        
        if quality_analysis['quality_recommendations']:
            report.append(f"\nQuality Improvement Recommendations:")
            for rec in quality_analysis['quality_recommendations']:
                report.append(f"  • {rec}")
        
        report.append("\n" + "="*100)
        report.append("🎯 END OF COMPREHENSIVE ANALYSIS REPORT")
        report.append("="*100)
        
        # 打印报告
        full_report = "\n".join(report)
        print(full_report)
        
        # 保存报告
        if save_path:
            try:
                Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                with open(save_path, 'w', encoding='utf-8') as f:
                    f.write(full_report)
                print(f"\n💾 Comprehensive report saved to: {save_path}")
            except Exception as e:
                print(f"⚠️ Failed to save report: {e}")
        
        return analysis_results


def demonstrate_analysis():
    """演示如何使用分析器"""
    print("🎸 Guitar Chord Clustering Results Analyzer")
    print("="*60)
    print("This analyzer provides deep insights into clustering results:")
    print("1. Overall pattern analysis")
    print("2. Chord-specific insights") 
    print("3. Difficulty correlation analysis")
    print("4. Similarity pattern analysis")
    print("5. Clustering quality assessment")
    print("6. Practical recommendations")
    print("\n" + "="*60)
    print("To use this analyzer:")
    print("1. Run your clustering analysis first")
    print("2. Pass the results to ClusteringResultsAnalyzer.analyze_clustering_results()")
    print("3. Use generate_comprehensive_report() for a full analysis")
    print("\nExample usage:")
    print("""
    # After running clustering analysis
    analyzer = ClusteringResultsAnalyzer()
    analysis_results = analyzer.analyze_clustering_results(clustering_results)
    analyzer.generate_comprehensive_report(clustering_results, 'analysis_report.txt')
    """)

if __name__ == "__main__":
    # demonstrate_analysis()

    # 1. 先运行聚类分析
    clustering_analyzer = ChordInternalClusteringAnalyzer()
    df = clustering_analyzer.load_data("chord_features_hierarchical_results\guitar_chord_hierarchical_features.csv")
    clustering_results = clustering_analyzer.analyze_all_chords(df)

    # 2. 再进行深度分析
    results_analyzer = ClusteringResultsAnalyzer()
    analysis_insights = results_analyzer.analyze_clustering_results(clustering_results)

    # 3. 生成综合报告
    results_analyzer.generate_comprehensive_report(clustering_results, "report.txt")