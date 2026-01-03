import os
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.decomposition import PCA
from sklearn.multiclass import OneVsRestClassifier
import joblib
import warnings
warnings.filterwarnings('ignore')
import matplotlib.pyplot as plt
import matplotlib

# 修复中文字体显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============ 配置部分 ============
DATA_ROOT = "D:/Downloads/archive/dataset"  
OUTPUT_DIR = "./retina_4class_results"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 类别定义
CLASS_MAPPING = {
    "normal": 0,
    "diabetic_retinopathy": 1, 
    "cataract": 2,
    "glaucoma": 3
}

CLASS_NAMES = {
    0: "正常视网膜",
    1: "糖尿病视网膜病变",
    2: "白内障", 
    3: "青光眼视网膜图像"
}

# 图像参数
IMG_SIZE = (32, 32)  # 提取特征用的小尺寸
MAX_IMAGES_PER_CLASS = 800  # 每类最大图像数

# ============ 特征提取函数 ============
def extract_advanced_features(img_path, target_size=IMG_SIZE):
    """
    提取多种特征用于四分类
    """
    try:
        # 1. 加载图像并预处理
        img = Image.open(img_path)
        
        # 转换为RGB（确保一致性）
        if img.mode != 'RGB':
            img = img.convert('RGB')
        
        # 调整大小
        img_resized = img.resize(target_size)
        img_array = np.array(img_resized)
        
        # 转换为灰度用于某些特征
        img_gray = np.array(img_resized.convert('L'))
        
        features = []
        
        # 2. 颜色特征（RGB通道统计）
        for channel in range(3):
            channel_data = img_array[:, :, channel]
            features.extend([
                np.mean(channel_data),
                np.std(channel_data),
                np.median(channel_data),
                np.percentile(channel_data, 25),
                np.percentile(channel_data, 75)
            ])
        
        # 3. 灰度图像特征
        features.extend([
            np.mean(img_gray),
            np.std(img_gray),
            np.median(img_gray),
            np.max(img_gray) - np.min(img_gray),  # 对比度
            np.mean(np.gradient(img_gray)[0]),    # 平均梯度
        ])
        
        # 4. 直方图特征（RGB）
        for channel in range(3):
            hist, _ = np.histogram(img_array[:, :, channel], bins=8, range=(0, 256))
            features.extend(hist / (img_array.shape[0] * img_array.shape[1]))  # 归一化
        
        # 5. 灰度直方图
        gray_hist, _ = np.histogram(img_gray, bins=16, range=(0, 256))
        features.extend(gray_hist / gray_hist.sum())
        
        # 6. 纹理特征（局部方差）
        from scipy.ndimage import uniform_filter
        window_size = 3
        local_mean = uniform_filter(img_gray.astype(float), size=window_size)
        local_sq_mean = uniform_filter(img_gray.astype(float)**2, size=window_size)
        local_var = local_sq_mean - local_mean**2
        
        features.extend([
            np.mean(local_var),
            np.std(local_var),
            np.percentile(local_var.flatten(), 50),
            np.percentile(local_var.flatten(), 90)
        ])
        
        # 7. 边缘特征（Sobel梯度幅值）
        from scipy.ndimage import sobel
        dx = sobel(img_gray, axis=0)
        dy = sobel(img_gray, axis=1)
        gradient_magnitude = np.sqrt(dx**2 + dy**2)
        
        features.extend([
            np.mean(gradient_magnitude),
            np.std(gradient_magnitude),
            np.percentile(gradient_magnitude.flatten(), 75)
        ])
        
        # 8. 形状/分布特征（基于二值化）
        _, binary = cv2.threshold(img_gray, 128, 255, cv2.THRESH_BINARY) if 'cv2' in locals() else (None, None)
        if binary is not None:
            white_pixels = np.sum(binary > 128)
            total_pixels = binary.size
            features.extend([
                white_pixels / total_pixels,  # 白色像素比例
                np.mean(binary) / 255.0
            ])
        
        return np.array(features)
        
    except Exception as e:
        print(f"特征提取失败 {Path(img_path).name}: {e}")
        return None

# ============ 加载和准备数据 ============
def load_and_prepare_data(data_root):
    """
    加载所有四类数据并提取特征
    """
    data_root = Path(data_root)
    
    X = []  # 特征
    y = []  # 标签
    file_paths = []  # 文件路径
    
    print("开始加载四类视网膜图像...")
    print("=" * 60)
    
    for class_name, class_id in CLASS_MAPPING.items():
        class_dir = data_root / class_name
        
        if not class_dir.exists():
            print(f"警告: 文件夹不存在 - {class_dir}")
            continue
        
        # 查找图像文件
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(list(class_dir.glob(ext)))
            image_files.extend(list(class_dir.glob(ext.upper())))
        
        # 限制每类图像数量
        image_files = image_files[:MAX_IMAGES_PER_CLASS]
        
        print(f"处理类别: {class_name}")
        print(f"  找到图像: {len(image_files)} 张")
        
        processed_count = 0
        for img_path in image_files:
            # 提取特征
            features = extract_advanced_features(img_path)
            
            if features is not None:
                X.append(features)
                y.append(class_id)
                file_paths.append(str(img_path))
                processed_count += 1
            
            # 显示进度
            if processed_count % 100 == 0 and processed_count > 0:
                print(f"  已处理: {processed_count} 张")
        
        print(f"  成功提取特征: {processed_count} 张")
        print("-" * 40)
    
    X = np.array(X)
    y = np.array(y)
    file_paths = np.array(file_paths)
    
    print(f"\n数据加载完成!")
    print(f"总样本数: {len(X)}")
    print(f"特征维度: {X.shape[1]}")
    
    # 统计每个类别的样本数
    unique, counts = np.unique(y, return_counts=True)
    for class_id, count in zip(unique, counts):
        print(f"  {CLASS_NAMES[class_id]}: {count} 张")
    
    return X, y, file_paths

# ============ 训练多个模型并选择最佳 ============
def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """
    训练多个模型并选择最佳
    """
    print("\n训练和评估多个模型...")
    print("=" * 60)
    
    models = {}
    results = {}
    
    # 1. 随机森林
    print("\n1. 训练随机森林模型...")
    rf_model = RandomForestClassifier(
        n_estimators=300,
        max_depth=25,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        random_state=42,
        n_jobs=-1,
        verbose=0
    )
    rf_model.fit(X_train, y_train)
    rf_score = rf_model.score(X_test, y_test)
    models['RandomForest'] = rf_model
    results['RandomForest'] = rf_score
    print(f"  测试准确率: {rf_score:.4f}")
    
    # 2. 梯度提升树
    print("\n2. 训练梯度提升树模型...")
    gb_model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=5,
        random_state=42,
        verbose=0
    )
    gb_model.fit(X_train, y_train)
    gb_score = gb_model.score(X_test, y_test)
    models['GradientBoosting'] = gb_model
    results['GradientBoosting'] = gb_score
    print(f"  测试准确率: {gb_score:.4f}")
    
    # 3. 支持向量机
    print("\n3. 训练支持向量机模型...")
    svm_scaler = StandardScaler()
    X_train_svm = svm_scaler.fit_transform(X_train)
    X_test_svm = svm_scaler.transform(X_test)
    
    svm_model = SVC(
        C=1.0,
        kernel='rbf',
        gamma='scale',
        probability=True,  # 需要概率用于投票
        random_state=42,
        verbose=0
    )
    svm_model.fit(X_train_svm, y_train)
    svm_score = svm_model.score(X_test_svm, y_test)
    models['SVM'] = (svm_model, svm_scaler)  # 保存模型和标准化器
    results['SVM'] = svm_score
    print(f"  测试准确率: {svm_score:.4f}")
    
    # 4. 集成模型（投票分类器）
    print("\n4. 训练集成投票模型...")
    
    # 为投票分类器准备估计器
    estimators = [
        ('rf', rf_model),
        ('gb', gb_model),
        ('svm', svm_model)  
    ]
    
    # 使用OneVsRest策略处理多分类
    voting_model = VotingClassifier(
        estimators=estimators,
        voting='soft',  # 使用概率投票
        n_jobs=-1
    )
    
    # 由于SVM需要标准化数据，这里我们只使用RF和GB进行投票
    voting_model_simple = VotingClassifier(
        estimators=[('rf', rf_model), ('gb', gb_model)],
        voting='soft',
        n_jobs=-1
    )
    
    voting_model_simple.fit(X_train, y_train)
    voting_score = voting_model_simple.score(X_test, y_test)
    models['Voting'] = voting_model_simple
    results['Voting'] = voting_score
    print(f"  测试准确率: {voting_score:.4f}")
    
    # 选择最佳模型
    best_model_name = max(results, key=results.get)
    best_model = models[best_model_name]
    best_score = results[best_model_name]
    
    print(f"\n最佳模型: {best_model_name}, 准确率: {best_score:.4f}")
    
    # 打印所有模型性能
    print("\n模型性能对比:")
    for name, score in results.items():
        print(f"  {name}: {score:.4f}")
    
    return models, results, best_model_name, best_model

# ============ 详细评估和可视化 ============
def evaluate_model_comprehensively(model, X_test, y_test, model_name):
    """
    对模型进行详细评估
    """
    print(f"\n详细评估 {model_name} 模型:")
    print("=" * 60)
    
    # 预测
    y_pred = model.predict(X_test)
    
    # 分类报告
    print("\n分类报告:")
    print(classification_report(y_test, y_pred, 
                               target_names=[CLASS_NAMES[i] for i in range(4)]))
    
    # 混淆矩阵
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=[CLASS_NAMES[i] for i in range(4)],
                yticklabels=[CLASS_NAMES[i] for i in range(4)])
    plt.title(f'混淆矩阵 - {model_name}')
    plt.ylabel('真实标签')
    plt.xlabel('预测标签')
    plt.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, f"confusion_matrix_{model_name}.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"混淆矩阵已保存: {cm_path}")
    
    # 计算每个类别的准确率
    class_accuracies = []
    for i in range(4):
        idx = (y_test == i)
        if np.sum(idx) > 0:
            class_acc = np.sum(y_pred[idx] == y_test[idx]) / np.sum(idx)
            class_accuracies.append(class_acc)
            print(f"  {CLASS_NAMES[i]}: {class_acc:.4f}")
    
    overall_accuracy = accuracy_score(y_test, y_pred)
    print(f"\n总体准确率: {overall_accuracy:.4f}")
    
    return overall_accuracy, cm

# ============ 特征重要性分析 ============
def analyze_feature_importance(model, feature_names=None):
    """
    分析特征重要性（仅适用于树模型）
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        
        # 创建特征重要性图
        plt.figure(figsize=(12, 6))
        
        # 获取最重要的20个特征
        indices = np.argsort(importances)[-20:][::-1]
        
        # 生成特征名称
        if feature_names is None:
            feature_names = [f'特征_{i}' for i in range(len(importances))]
        
        plt.title('特征重要性 (前20个)')
        plt.barh(range(20), importances[indices], align='center')
        plt.yticks(range(20), [feature_names[i] for i in indices])
        plt.xlabel('重要性')
        plt.tight_layout()
        
        imp_path = os.path.join(OUTPUT_DIR, "feature_importance.png")
        plt.savefig(imp_path, dpi=150)
        plt.close()
        print(f"特征重要性图已保存: {imp_path}")
        
        # 打印最重要的5个特征
        print("\n最重要的5个特征:")
        for i in range(5):
            idx = indices[i]
            print(f"  {i+1}. {feature_names[idx]}: {importances[idx]:.4f}")
        
        return importances
    else:
        print("该模型不支持特征重要性分析")
        return None

# ============ 保存模型和结果 ============
def save_model_and_results(model, model_name, scaler, X, y, file_paths):
    """
    保存模型和所有结果
    """
    print(f"\n保存模型和结果...")
    
    # 1. 保存模型
    model_path = os.path.join(OUTPUT_DIR, f"retina_4class_{model_name}.pkl")
    joblib.dump(model, model_path)
    print(f"模型已保存: {model_path}")
    
    # 2. 保存标准化器（如果存在）
    if scaler is not None:
        scaler_path = os.path.join(OUTPUT_DIR, "scaler.pkl")
        joblib.dump(scaler, scaler_path)
        print(f"标准化器已保存: {scaler_path}")
    
    # 3. 保存数据集信息
    dataset_info = pd.DataFrame({
        'filepath': file_paths,
        'label': y,
        'label_name': [CLASS_NAMES[label] for label in y]
    })
    dataset_info.to_csv(os.path.join(OUTPUT_DIR, "dataset_info.csv"), index=False)
    print(f"数据集信息已保存: dataset_info.csv")
    
    # 4. 保存特征矩阵
    # np.save(os.path.join(OUTPUT_DIR, "features.npy"), X)
    # print(f"特征矩阵已保存: features.npy")
    
    # 5. 保存配置信息
    config = {
        'class_mapping': CLASS_MAPPING,
        'class_names': CLASS_NAMES,
        'img_size': IMG_SIZE,
        'model_name': model_name,
        'n_samples': len(X),
        'n_features': X.shape[1]
    }
    
    import json
    with open(os.path.join(OUTPUT_DIR, "config.json"), 'w', encoding='utf-8') as f:
        json.dump(config, f, ensure_ascii=False, indent=2)
    
    print(f"配置信息已保存: config.json")

# ============ 预测新图像 ============
class RetinaClassifier:
    """
    四分类视网膜识别器
    """
    def __init__(self, model_path=None):
        if model_path:
            self.model = joblib.load(model_path)
        else:
            # 默认加载最佳模型
            default_model = os.path.join(OUTPUT_DIR, "retina_4class_best.pkl")
            if os.path.exists(default_model):
                self.model = joblib.load(default_model)
            else:
                raise FileNotFoundError("模型文件不存在")
        
        # 尝试加载标准化器
        scaler_path = os.path.join(OUTPUT_DIR, "scaler.pkl")
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        else:
            self.scaler = None
    
    def predict_image(self, image_path):
        """
        预测单张图像
        """
        # 提取特征
        features = extract_advanced_features(image_path)
        
        if features is None:
            return None
        
        # 标准化（如果需要）
        if self.scaler is not None:
            features = self.scaler.transform(features.reshape(1, -1))
        else:
            features = features.reshape(1, -1)
        
        # 预测
        prediction = self.model.predict(features)[0]
        probability = self.model.predict_proba(features)[0]
        
        result = {
            'prediction': prediction,
            'prediction_name': CLASS_NAMES[prediction],
            'probabilities': {
                CLASS_NAMES[i]: prob for i, prob in enumerate(probability)
            },
            'confidence': max(probability) * 100
        }
        
        return result
    
    def predict_batch(self, image_paths):
        """
        批量预测
        """
        results = []
        for img_path in image_paths:
            result = self.predict_image(img_path)
            if result:
                results.append({
                    'file': Path(img_path).name,
                    **result
                })
        
        return results

# ============ 主函数 ============
def main():
    """
    主流程：训练四分类视网膜识别模型
    """
    print("四分类视网膜识别模型训练")
    print("=" * 60)
    
    # 1. 加载和准备数据
    X, y, file_paths = load_and_prepare_data(DATA_ROOT)
    
    if len(X) == 0:
        print("错误: 没有提取到任何特征")
        return
    
    # 2. 数据标准化
    print("\n标准化特征...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # 3. 划分数据集
    print("\n划分数据集...")
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X_scaled, y, range(len(y)), test_size=0.2, random_state=42, stratify=y
    )
    
    file_paths_train = file_paths[idx_train]
    file_paths_test = file_paths[idx_test]
    
    print(f"训练集: {X_train.shape[0]} 样本")
    print(f"测试集: {X_test.shape[0]} 样本")
    
    # 4. 训练和评估多个模型
    models, results, best_model_name, best_model = train_and_evaluate_models(
        X_train, X_test, y_train, y_test
    )
    
    # 5. 详细评估最佳模型
    best_accuracy, _ = evaluate_model_comprehensively(
        best_model, X_test, y_test, best_model_name
    )
    
    # 6. 特征重要性分析
    print("\n特征重要性分析...")
    analyze_feature_importance(best_model)
    
    # 7. 保存最佳模型和结果
    save_model_and_results(
        best_model, best_model_name, scaler, 
        X, y, file_paths
    )
    
    # 8. 保存所有模型结果
    results_df = pd.DataFrame(list(results.items()), columns=['Model', 'Accuracy'])
    results_df.to_csv(os.path.join(OUTPUT_DIR, "model_results.csv"), index=False)
    
    # 9. 绘制模型比较图
    plt.figure(figsize=(10, 6))
    plt.bar(results_df['Model'], results_df['Accuracy'], color=['blue', 'orange', 'green', 'red'])
    plt.title('模型性能比较')
    plt.ylabel('准确率')
    plt.ylim([0, 1])
    plt.xticks(rotation=45)
    
    # 添加数值标签
    for i, v in enumerate(results_df['Accuracy']):
        plt.text(i, v + 0.02, f'{v:.3f}', ha='center')
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
    plt.close()
    
    print(f"\n所有结果已保存到: {OUTPUT_DIR}")
    print("=" * 60)
    
    # 10. 创建预测器实例
    classifier = RetinaClassifier(os.path.join(OUTPUT_DIR, f"retina_4class_{best_model_name}.pkl"))
    print(f"预测器已创建，使用模型: {best_model_name}")
    
    return classifier

# ============ 快速测试函数 ============
def quick_test(image_path):
    """
    快速测试训练好的模型
    """
    # 加载模型
    model_files = list(Path(OUTPUT_DIR).glob("retina_4class_*.pkl"))
    if not model_files:
        print("未找到训练好的模型，请先运行main()训练模型")
        return
    
    model_path = model_files[0]
    classifier = RetinaClassifier(str(model_path))
    
    # 预测
    result = classifier.predict_image(image_path)
    
    if result:
        print("\n" + "=" * 50)
        print("视网膜图像识别结果")
        print("=" * 50)
        print(f"图像: {Path(image_path).name}")
        print(f"诊断: {result['prediction_name']}")
        print(f"置信度: {result['confidence']:.1f}%")
        print("\n各类别概率:")
        for class_name, prob in result['probabilities'].items():
            print(f"  {class_name}: {prob:.2%}")
        print("=" * 50)
        
        # 可视化
        plt.figure(figsize=(12, 5))
        
        # 显示图像
        plt.subplot(1, 2, 1)
        img = Image.open(image_path)
        plt.imshow(img)
        plt.title(f"输入图像")
        plt.axis('off')
        
        # 显示概率
        plt.subplot(1, 2, 2)
        classes = list(result['probabilities'].keys())
        probs = list(result['probabilities'].values())
        colors = ['green', 'orange', 'blue', 'red'][:len(classes)]
        
        bars = plt.bar(classes, probs, color=colors, alpha=0.7)
        plt.title('诊断概率分布')
        plt.ylabel('概率')
        plt.ylim([0, 1])
        plt.xticks(rotation=45)
        
        # 添加数值
        for bar, prob in zip(bars, probs):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.02,
                    f'{prob:.1%}', ha='center')
        
        plt.tight_layout()
        plt.show()
        
        return result

# ============ 运行程序 ============
if __name__ == "__main__":
    # 检查数据路径
    if DATA_ROOT == "/path/to/your/dataset":
        print("请先修改 DATA_ROOT 变量为您的数据集路径")
        print("确保数据文件夹结构如下:")
        print(f"  {DATA_ROOT}/")
        print("     正常视网膜/")
        print("     糖尿病视网膜病变/")
        print("     白内障/")
        print("     青光眼视网膜图像/")
    else:
        # 训练模型
        classifier = main()
        
        # 测试示例（取消注释并修改路径）
        # test_image = "测试图片.jpg"
        # if os.path.exists(test_image):
        #     quick_test(test_image)