import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.datasets import make_blobs
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn import metrics
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold

digits = datasets.load_digits()
X = digits.data  
y = digits.target 

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 创建决策树分类器（可调整参数防止过拟合）
clf = DecisionTreeClassifier(
    random_state=42, 
    max_depth=10  # 限制树深度，避免过拟合
)

# 训练模型
clf.fit(X_train, y_train)

# 预测测试集
y_pred = clf.predict(X_test)

# 评估模型性能
print("测试集准确率: {:.2f}%".format(accuracy_score(y_test, y_pred) * 100))
# print("\n混淆矩阵:\n", confusion_matrix(y_test, y_pred))
# print("\n分类报告:\n", classification_report(y_test, y_pred))

fig, axes = plt.subplots(8, 8, figsize=(8, 8))
for i, ax in enumerate(axes.flat):
    ax.imshow(X_test[i].reshape(8, 8), cmap='gray')  # 将展平数据恢复为8x8图像
    ax.set_title(f"pred: {y_pred[i]}\ntarget: {y_test[i]}")
    ax.axis('off')
plt.tight_layout()
plt.show()

# params = {'max_depth': [i for i in range(1,21)],
#         'min_samples_split': [j for j in range(2,11)],
#         'min_samples_leaf': [k for k in range(1,6)],
#         'criterion': ['gini', 'entropy']}
# cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
# grid = GridSearchCV(
#     clf, 
#     params,
#     cv=cv,
#     scoring='f1_weighted',
#     n_jobs=-1
#     )
# grid.fit(X_train, y_train)
# print("最佳参数:",grid.best_params_)
# # 训练模型
# clf_best=grid.best_estimator_
# y_pred_best = clf_best.predict(X_test)
# print("调整参数后测试集准确率: {:.2f}%".format(accuracy_score(y_test, y_pred_best) * 100))
