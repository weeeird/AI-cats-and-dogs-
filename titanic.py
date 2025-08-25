# 数据分析
import pandas as pd
import numpy as np
# 绘图
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn import svm
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.ensemble import RandomForestClassifier

def fillna_data(df_train,df_test):
    df_train['Age']=df_train['Age'].fillna(df_train['Age'].mean())
    df_test['Age']=df_test['Age'].fillna(df_test['Age'].mean())
    df_train['Cabin']=df_train['Cabin'].fillna('Missing')
    df_test['Cabin']=df_test['Cabin'].fillna('Missing')
    df_train['Embarked']=df_train['Embarked'].fillna(df_train['Embarked'].mode()[0])
    df_test['Embarked']=df_test['Embarked'].fillna(df_test['Embarked'].mode()[0])
    return df_train,df_test

# 对数据集中的字符串数据进行编码处理
def preprocess_data(train, test):
    Embarked = pd.get_dummies(train['Embarked'], prefix='Embarked')
    tmp_train = pd.concat([train, Embarked], axis=1)
    tmp_train.drop(columns=['Embarked'], inplace=True)
    Embarked = pd.get_dummies(test['Embarked'], prefix='Embarked')
    tmp_test = pd.concat([test, Embarked], axis=1)
    tmp_test.drop(columns=['Embarked'], inplace=True)
    tmp_train['Age'] = (tmp_train['Age'] - tmp_train['Age'].min()) / (tmp_train['Age'].max() - tmp_train['Age'].min())
    tmp_test['Age'] = (tmp_test['Age'] - tmp_test['Age'].min()) / (tmp_test['Age'].max() - tmp_test['Age'].min())
    if 'Fare' in tmp_train.columns:
        tmp_train['Fare'] = (tmp_train['Fare'] - tmp_train['Fare'].min()) / (tmp_train['Fare'].max() - tmp_train['Fare'].min())
    if 'Fare' in tmp_test.columns:
        tmp_test['Fare'] = (tmp_test['Fare'] - tmp_test['Fare'].min()) / (tmp_test['Fare'].max() - tmp_test['Fare'].min())
    gender_class = {'female': 0, 'male': 1}
    tmp_train['Sex'] = tmp_train['Sex'].map(gender_class)
    tmp_test['Sex'] = tmp_test['Sex'].map(gender_class)
    
    return tmp_train, tmp_test

df_train = pd.read_csv('./titanic/train.csv')
df_test = pd.read_csv('./titanic/test.csv')
df_gender_submission=pd.read_csv('./titanic/gender_submission.csv')
df_train,df_test=fillna_data(df_train=df_train,df_test=df_test)
id_test = df_test.loc[:, 'PassengerId']
df_train.drop(['Name','Ticket','Fare','Cabin','PassengerId','SibSp', 'Parch'],axis=1,inplace=True)
df_test.drop(['Name','Ticket','Fare','Cabin','PassengerId','SibSp', 'Parch'],axis=1,inplace=True)
# print(df_train.info())

data_train, data_test = preprocess_data(df_train, df_test)
# print(data_train.head())
# sns.heatmap(data_train.corr(), annot=True)
# plt.show()

label_train = data_train.loc[:, 'Survived']
data_train = data_train.drop(columns=['Survived'])
train_X, test_X, train_y, test_y = train_test_split(data_train,
                                                    label_train,
                                                    train_size=0.8)

extest_X=data_test
extest_y=df_gender_submission.loc[:,'Survived']

clf_RFC = RandomForestClassifier()# 未填参数，需调优
# 训练随机森林分类器模型
clf_RFC.fit(train_X, train_y)
pred_RFC = clf_RFC.predict(test_X)
print(confusion_matrix(test_y, pred_RFC))

train_acc_RFC = cross_val_score(clf_RFC, train_X, train_y, cv=10, scoring='accuracy')
test_acc_RFC = cross_val_score(clf_RFC, test_X, test_y, cv=10, scoring='accuracy')
extest_acc_RFC = cross_val_score(clf_RFC, extest_X, extest_y, cv=10, scoring='accuracy')

# print('Random Forest Classifier Model on Train Data Accuracy: %f' %(train_acc_RFC.mean()))
# print('Random Forest Classifier Model on Test Data Accuracy: %f' %(test_acc_RFC.mean()))
# print('Random Forest Classifier Model on exTest Data Accuracy: %f' %(extest_acc_RFC.mean()))
keys = ['Pclass', 'Sex', 'Age', 'Embarked_C', 'Embarked_Q', 'Embarked_S']
values = clf_RFC.feature_importances_
feature_importances_dict = dict(zip(keys, values))
print('=====随机森林算法中，各个特征的重要性=====')
for k, v in feature_importances_dict.items():
    print(f'{k}:{v*100:.2f}%')

rfc = RandomForestClassifier()
parameters = {
    'n_estimators': range(10,71,10)
}
# 暴力搜索调优
# 通过GridSearchCV函数可以根据给定的模型自动进行交叉验证，通过调节每一个参数来跟踪评分结果。
better_clf_RFC = GridSearchCV(rfc, parameters, cv=5, n_jobs=8)
# 训练模型
better_clf_RFC.fit(train_X, train_y)
print(better_clf_RFC.best_params_)

# 获取到最优的分类器
best_clf_RFC = better_clf_RFC.best_estimator_
print(better_clf_RFC.best_estimator_)
# 进行预测
best_pred_RFC = best_clf_RFC.predict(test_X)
train_acc_best_RFC = cross_val_score(best_clf_RFC, train_X, train_y, cv=10, scoring='accuracy')
test_acc_best_RFC = cross_val_score(best_clf_RFC, test_X, test_y, cv=10, scoring='accuracy')
extest_acc_best_RFC = cross_val_score(best_clf_RFC, extest_X, extest_y, cv=10, scoring='accuracy')

print('Optimal RFC Model on Train Data Accuracy: %f' %(train_acc_best_RFC.mean()))
print('Optimal RFC Model on Test Data Accuracy: %f' %(test_acc_best_RFC.mean()))
print('Optimal RFC Model on exTest Data Accuracy: %f' %(extest_acc_best_RFC.mean()))
print('------------------------------------------------------')
print('Original RFC Model on Train Data Accuracy: %f' %(train_acc_RFC.mean()))
print('Original RFC Model on Test Data Accuracy: %f' %(test_acc_RFC.mean()))
print('Original RFC Model on exTest Data Accuracy: %f' %(extest_acc_RFC.mean()))