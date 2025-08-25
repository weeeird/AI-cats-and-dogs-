import pandas as pd 
import numpy as np 
from sklearn import datasets 
from sklearn.model_selection import train_test_split 
from sklearn.preprocessing import StandardScaler 
from sklearn.linear_model import LinearRegression 
from sklearn import metrics 
from sklearn.metrics import r2_score 
from sklearn.metrics import mean_squared_error 
from sklearn.metrics import mean_absolute_error
import matplotlib 
import matplotlib.pyplot as plt 
matplotlib.rc("font", family='SimHei')
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV 
from sklearn.neighbors import KNeighborsRegressor
def drawScatter(x, y, xlabel): 
    plt.scatter(x, y,s=20) 
    plt.title('%s 与房价散点图' %xlabel) 
    plt.xlabel(xlabel) 
    plt.ylabel('房价') 
    plt.yticks(range(0,5,1)) 
    plt.grid() 
    plt.show()

california = fetch_california_housing() 
x=california.data
y=california.target
df=pd.DataFrame(data=np.c_[x,y],columns=np.append(california.feature_names,['MedHouseVal']))
# drawScatter(df['AveRooms'], y, '平均房间数') 
# drawScatter(df['AveOccup'], y, '平均入住率') 
# drawScatter(df['HouseAge'], y, '房龄')
# x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2)
# scaler = StandardScaler()
# x_train = scaler.fit_transform(x_train) 
# x_test = scaler.transform(x_test)
# linreg = LinearRegression() 
# model = linreg.fit(x_train,y_train)
# print(model.score(x_test,y_test)) 
# print("MSE 均方误差：",mean_squared_error(y_train,model.predict(x_train))) 
# print("RMSE 均方根误差：",mean_squared_error(y_train,model.predict(x_train)) ** 0.5)
# print("MAE 平均绝对误差：",mean_absolute_error(y_train,model.predict(x_train)))
# y_test_pred=model.predict(x_test)
# plt.scatter(range(len(y_test)),sorted(y_test),s=2)
# plt.scatter(range(len(y_test_pred)),y_test_pred[np.argsort(y_test)],s=1,c='r',label='predict',alpha=0.3)
# plt.show()


#KNN
scaler = StandardScaler() 
#将数据归化到正态分布，均值为0,方差为1 
californiaStd_1 = scaler.fit_transform(df.values) 
showcaliforniaStd_1 = pd.DataFrame(californiaStd_1,columns=df.columns) 
# print(showcaliforniaStd_1.head(10)) 
x = californiaStd_1[:, :-1]   
y = californiaStd_1[:, -1]    
# 划分数据集 
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=0)
regr = LinearRegression() 
regr.fit(x_train,y_train) 
y_pred = regr.predict(x_test) 
regr.score(x_test,y_test) 
# print(regr.coef_ )
knn_reg = KNeighborsRegressor() 
grid_param = [ 
{ 
    'weights':['uniform'], 
    'n_neighbors':[i for i in range(1,11)] 
}, 
{ 
    'weights':['distance'], 
    'n_neighbors':[i for i in range(1,11)], 
    'p':[i for i in range(1,6)]
} 
] 

knn_reg = KNeighborsRegressor()
grid_search = GridSearchCV(knn_reg,grid_param,n_jobs=-1,verbose=0,cv=10) 
# 调用fit 方法执行网格搜索 
grid_search.fit(x_train,y_train.astype('int')) 
print(grid_search.best_params_) 
print(grid_search.best_score_) 
print(grid_search.best_estimator_.score(x_test,y_test)) 
mse_test = np.sum((y_pred-y_test)**2)/len(y_test) 
mae_test = np.sum(np.absolute(y_pred-y_test))/len(y_test) 
rmse_test = mse_test**0.5 
r2_score = 1-(mse_test/np.var(y_test)) 
print("MSE 均方误差:",mse_test)
print("RMSE 均方根误差:",rmse_test) 
print("MAE 平均绝对误差:",mae_test) 
print("r2_score 为:",r2_score) 