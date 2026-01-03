import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei']
matplotlib.rcParams['axes.unicode_minus'] = False

# ============ 修改这个路径 ============
DATA_ROOT = "D:/Downloads/archive/dataset"  
# =======================================

OUTPUT_DIR = "./optimized_cataract_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 特征提取函数
def extract_advanced_features(img_path, target_size=(32, 32)):
    try:
        img = Image.open(img_path).convert('L')  # 灰度
        img_resized = img.resize(target_size)
        img_array = np.array(img_resized)
        
        features = []
        
        # 1. 展平像素值
        flat_pixels = img_array.flatten()
        features.extend(flat_pixels)
        
        # 2. 统计特征
        features.extend([
            np.mean(img_array),      # 均值
            np.std(img_array),       # 标准差
            np.median(img_array),    # 中位数
            np.min(img_array),       # 最小值
            np.max(img_array),       # 最大值
            np.percentile(img_array, 25),  # 25百分位
            np.percentile(img_array, 75),  # 75百分位
            np.mean(np.gradient(img_array)[0]),  # 平均梯度
        ])
        
        # 3. 直方图特征（简化）
        hist, _ = np.histogram(img_array, bins=10, range=(0, 256))
        features.extend(hist / hist.sum())  # 归一化直方图
        
        # 4. 纹理特征（简化）
        # 计算局部方差
        from scipy.ndimage import uniform_filter
        local_mean = uniform_filter(img_array, size=3)
        local_var = uniform_filter(img_array**2, size=3) - local_mean**2
        features.extend([
            np.mean(local_var),
            np.std(local_var)
        ])
        
        return np.array(features)
        
    except Exception as e:
        print(f"  特征提取失败 {img_path.name}: {e}")
        return None

# 主函数
def main_optimized():
    print("=" * 60)
    print("白内障分类模型优化版")
    print("=" * 60)
    
    # 检查文件夹
    normal_dir = os.path.join(DATA_ROOT, "normal")
    cataract_dir = os.path.join(DATA_ROOT, "cataract")
    
    if not os.path.exists(normal_dir) or not os.path.exists(cataract_dir):
        print("错误: 找不到数据文件夹")
        return
    
    # 加载图像
    print("加载图像并提取特征...")
    
    X = []
    y = []
    
    # 加载正常图像
    normal_images = list(Path(normal_dir).glob("*.jpg")) + list(Path(normal_dir).glob("*.png"))
    print(f"正常图像: {len(normal_images)} 张")
    
    for img_path in normal_images[:1000]: 
        features = extract_advanced_features(img_path)
        if features is not None:
            X.append(features)
            y.append(0)  # 正常标签
    
    # 加载白内障图像
    cataract_images = list(Path(cataract_dir).glob("*.jpg")) + list(Path(cataract_dir).glob("*.png"))
    print(f"白内障图像: {len(cataract_images)} 张")
    
    for img_path in cataract_images[:1000]:  
        features = extract_advanced_features(img_path)
        if features is not None:
            X.append(features)
            y.append(1)  # 白内障标签
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\n特征矩阵形状: {X.shape}")
    print(f"正常样本数: {sum(y == 0)}")
    print(f"白内障样本数: {sum(y == 1)}")
    
    if len(X) == 0:
        print("错误: 没有提取到特征")
        return
    
    # 数据标准化
    print("\n标准化特征...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # PCA降维
    use_pca = True
    if use_pca and X_scaled.shape[1] > 100:
        print("应用PCA降维...")
        pca = PCA(n_components=0.95)  # 保留95%方差
        X_processed = pca.fit_transform(X_scaled)
        print(f"降维后: {X_processed.shape[1]} 个特征")
    else:
        X_processed = X_scaled
    
    # 划分数据集
    X_train, X_test, y_train, y_test = train_test_split(
        X_processed, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n数据划分:")
    print(f"  训练集: {X_train.shape[0]} 样本")
    print(f"  测试集: {X_test.shape[0]} 样本")
    
    # 尝试不同模型
    print("\n训练模型...")
    
    # 模型1：随机森林
    print("\n1. 随机森林...")
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        bootstrap=True,
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    
    # 交叉验证评估
    cv_scores = cross_val_score(rf_model, X_train, y_train, cv=5, scoring='accuracy')
    print(f"  交叉验证准确率: {cv_scores.mean():.3f} (+/- {cv_scores.std():.3f})")
    
    # 训练最终模型
    rf_model.fit(X_train, y_train)
    rf_train_score = rf_model.score(X_train, y_train)
    rf_test_score = rf_model.score(X_test, y_test)
    print(f"  训练集准确率: {rf_train_score:.3f}")
    print(f"  测试集准确率: {rf_test_score:.3f}")
    
    # 模型2：梯度提升树
    print("\n2. 梯度提升树...")
    gb_model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=5,
        random_state=42
    )
    
    gb_model.fit(X_train, y_train)
    gb_test_score = gb_model.score(X_test, y_test)
    print(f"  测试集准确率: {gb_test_score:.3f}")
    
    # 选择最佳模型
    if rf_test_score >= gb_test_score:
        best_model = rf_model
        model_name = "随机森林"
        best_score = rf_test_score
    else:
        best_model = gb_model
        model_name = "梯度提升树"
        best_score = gb_test_score
    
    print(f"\n最佳模型: {model_name}, 准确率: {best_score:.3f}")
    
    # 详细评估
    print("\n详细评估:")
    y_pred = best_model.predict(X_test)
    y_prob = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, 'predict_proba') else None
    
    print(classification_report(y_test, y_pred, target_names=["正常", "白内障"]))
    
    # 计算AUC
    if y_prob is not None:
        auc = roc_auc_score(y_test, y_prob)
        print(f"AUC: {auc:.3f}")
    
    # 保存结果
    results_df = pd.DataFrame({
        '真实标签': y_test,
        '预测标签': y_pred,
        '预测概率': y_prob if y_prob is not None else [np.nan] * len(y_test)
    })
    
    results_df.to_csv(os.path.join(OUTPUT_DIR, "optimized_results.csv"), index=False)
    
    # 特征重要性（仅随机森林）
    if hasattr(best_model, 'feature_importances_'):
        importances = best_model.feature_importances_
        
        # 绘制特征重要性
        plt.figure(figsize=(12, 6))
        indices = np.argsort(importances)[-30:]  # 取最重要的30个特征
        plt.title('特征重要性')
        plt.barh(range(len(indices)), importances[indices], color='b', align='center')
        plt.yticks(range(len(indices)), [f'特征{i}' for i in indices])
        plt.xlabel('重要性')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
        plt.close()
    
    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # 混淆矩阵图
    im = axes[0].imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    axes[0].set_title('混淆矩阵')
    plt.colorbar(im, ax=axes[0])
    
    classes = ["正常", "白内障"]
    tick_marks = np.arange(len(classes))
    axes[0].set_xticks(tick_marks)
    axes[0].set_yticks(tick_marks)
    axes[0].set_xticklabels(classes)
    axes[0].set_yticklabels(classes)
    
    # 添加数字
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            axes[0].text(j, i, format(cm[i, j], 'd'),
                        horizontalalignment="center",
                        color="white" if cm[i, j] > thresh else "black")
    
    axes[0].set_ylabel('真实标签')
    axes[0].set_xlabel('预测标签')
    
    # 准确率对比图
    models = ['随机森林', '梯度提升树']
    scores = [rf_test_score, gb_test_score]
    
    axes[1].bar(models, scores, color=['blue', 'orange'])
    axes[1].set_title('模型性能对比')
    axes[1].set_ylabel('准确率')
    axes[1].set_ylim([0, 1])
    
    # 添加数值
    for i, v in enumerate(scores):
        axes[1].text(i, v + 0.02, f'{v:.3f}', ha='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "evaluation_plots.png"), dpi=150)
    plt.close()
    
    # 保存模型
    import joblib
    joblib.dump(best_model, os.path.join(OUTPUT_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(OUTPUT_DIR, "scaler.pkl"))
    
    print(f"\n所有结果已保存到: {OUTPUT_DIR}")
    print("=" * 60)

# 运行
if __name__ == "__main__":
    if DATA_ROOT == "D:/your/dataset/path":
        print("请先修改 DATA_ROOT 变量为数据集路径")
    else:
        main_optimized()