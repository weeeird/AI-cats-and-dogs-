import matplotlib.pyplot as plt 
import numpy as np 
import keras 
import os,shutil
from keras.api import layers,optimizers,losses,metrics,models 
from keras._tf_keras.keras.datasets import mnist
from keras._tf_keras.keras.utils import to_categorical
from keras._tf_keras.keras.preprocessing.image import ImageDataGenerator
from keras._tf_keras.keras.preprocessing import image

original_dataset_dir = "./dogs-vs-cats-train/train/train/" 
# 放部分数据集的文件 
base_dir = 'cats_and_dogs_small' 
if not os.path.exists(base_dir): 
    os.mkdir(base_dir)
train_dir = os.path.join(base_dir, 'train') 
if not os.path.exists(train_dir): 
    os.mkdir(train_dir) 
validation_dir = os.path.join(base_dir, 'validation') 
if not os.path.exists(validation_dir): 
    os.mkdir(validation_dir) 
test_dir = os.path.join(base_dir, 'test') 
if not os.path.exists(test_dir): 
    os.mkdir(test_dir) 
train_cats_dir = os.path.join(train_dir, 'cats') 
if not os.path.exists(train_cats_dir): 
    os.mkdir(train_cats_dir) 
train_dogs_dir = os.path.join(train_dir, 'dogs') 
if not os.path.exists(train_dogs_dir): 
    os.mkdir(train_dogs_dir) 
validation_cats_dir = os.path.join(validation_dir, 'cats') 
if not os.path.exists(validation_cats_dir): 
    os.mkdir(validation_cats_dir) 
validation_dogs_dir = os.path.join(validation_dir, 'dogs') 
if not os.path.exists(validation_dogs_dir): 
    os.mkdir(validation_dogs_dir) 
test_cats_dir = os.path.join(test_dir, 'cats') 
if not os.path.exists(test_cats_dir): 
    os.mkdir(test_cats_dir) 
test_dogs_dir = os.path.join(test_dir, 'dogs') 
if not os.path.exists(test_dogs_dir): 
    os.mkdir(test_dogs_dir) 


fnames = ['cat.{}.jpg'.format(i) for i in range(1,1001)] 
for fname in fnames: 
    src = os.path.join(original_dataset_dir, fname) 
    dst = os.path.join(train_cats_dir, fname) 
    shutil.copyfile(src, dst) 
fnames = ['cat.{}.jpg'.format(i) for i in range(1001, 1501)] 
for fname in fnames: 
    src = os.path.join(original_dataset_dir, fname) 
    dst = os.path.join(validation_cats_dir, fname) 
    shutil.copyfile(src, dst) 
fnames = ['cat.{}.jpg'.format(i) for i in range(1501, 2001)] 
for fname in fnames: 
    src = os.path.join(original_dataset_dir, fname) 
    dst = os.path.join(test_cats_dir, fname) 
    shutil.copyfile(src, dst) 
fnames = ['dog.{}.jpg'.format(i) for i in range(1,1001)] 
for fname in fnames: 
    src = os.path.join(original_dataset_dir, fname) 
    dst = os.path.join(train_dogs_dir, fname) 
    shutil.copyfile(src, dst) 
fnames = ['dog.{}.jpg'.format(i) for i in range(1001, 1501)] 
for fname in fnames: 
    src = os.path.join(original_dataset_dir, fname) 
    dst = os.path.join(validation_dogs_dir, fname) 
    shutil.copyfile(src, dst) 
fnames = ['dog.{}.jpg'.format(i) for i in range(1501, 2001)] 
for fname in fnames: 
    src = os.path.join(original_dataset_dir, fname) 
    dst = os.path.join(test_dogs_dir, fname) 
    shutil.copyfile(src, dst) 
print('total training cat images:', len(os.listdir(train_cats_dir))) 
print('total training dog images:', len(os.listdir(train_dogs_dir))) 
print('total validation cat images:', len(os.listdir(validation_cats_dir))) 
print('total validation dog images:', len(os.listdir(validation_dogs_dir))) 
print('total test cat images:', len(os.listdir(test_cats_dir))) 
print('total test dog images:', len(os.listdir(test_dogs_dir))) 

model = models.Sequential() 
model.add(layers.Conv2D(32, (3, 3), activation='relu', 
input_shape=(150, 150, 3))) 
model.add(layers.MaxPooling2D((2, 2))) 
model.add(layers.Conv2D(64, (3, 3), activation='relu')) 
model.add(layers.MaxPooling2D((2, 2))) 
model.add(layers.Conv2D(128, (3, 3), activation='relu')) 
model.add(layers.MaxPooling2D((2, 2))) 
model.add(layers.Conv2D(128, (3, 3), activation='relu')) 
model.add(layers.MaxPooling2D((2, 2))) 
model.add(layers.Flatten()) 
model.add(layers.Dense(512, activation='relu')) 
model.add(layers.Dense(1, activation='sigmoid')) 
model.summary()

model.compile(loss='binary_crossentropy', 
optimizer=optimizers.RMSprop(learning_rate=1e-4), 
metrics=['acc'])

train_datagen = ImageDataGenerator(rescale=1./255) 
test_datagen = ImageDataGenerator(rescale=1./255) 
train_generator = train_datagen.flow_from_directory( 
# 目标数据所在位置 
train_dir, 
# 图像转化为150x150的数据 
target_size=(150, 150), 
batch_size=20, 
# 分类模式为binary，即0或1 
class_mode='binary') 
validation_generator = test_datagen.flow_from_directory( 
validation_dir, 
target_size=(150, 150), 
batch_size=20, 
class_mode='binary') 
for data_batch, labels_batch in train_generator: 
    print('data batch shape:', data_batch.shape) 
    print('labels batch shape:', labels_batch.shape) 
    break 

history = model.fit( 
train_generator, 
steps_per_epoch=100, 
epochs=15, 
validation_data=validation_generator, 
validation_steps=50)
model.save('cats_and_dogs_small_1.h5') 

acc = history.history['acc'] 
val_acc = history.history['val_acc'] 
loss = history.history['loss'] 
val_loss = history.history['val_loss'] 
epochs = range(len(acc)) 
plt.plot(epochs, acc, 'bo', label='Training acc') 
plt.plot(epochs, val_acc, 'b', label='Validation acc') 
plt.title('Training and validataon accuracy') 
plt.legend() 
plt.figure() 
plt.plot(epochs, loss, 'bo', label='Training loss') 
plt.plot(epochs, val_loss, 'b', label='Validation loss') 
plt.title('Training and validation loss') 
plt.legend() 
plt.show()
#数据增强
datagen = ImageDataGenerator( 
rotation_range=40, 
width_shift_range=0.2, 
height_shift_range=0.2, 
shear_range=0.2, 
zoom_range=0.2, 
horizontal_flip=True, 
fill_mode='nearest') 
fnames = [os.path.join(train_cats_dir, fname) for fname in os.listdir(train_cats_dir)] 
img_path = fnames[3] 
# 选择一张图像，进行增强 
img = image.load_img(img_path, target_size=(150, 150)) 
# 读取图像并调整大小 
x = image.img_to_array(img) 
# 将形状转换为150*150*3的numpy数组 
x = x.reshape((1,) + x.shape) 
# 改变形状(1, 150, 150, 3) 
# 生成随机变换后的图像批量 
# 循环是无限的，因此你需要在某个时刻终止循环 
i = 0 
for batch in datagen.flow(x, batch_size=1): 
    plt.figure(i) 
    imgplot = plt.imshow(image.array_to_img(batch[0])) 
    i += 1 
    if i % 4 == 0: 
        break 
plt.show()
model = models.Sequential() 
model.add(layers.Conv2D(32, (3, 3), activation='relu', 
input_shape=(150, 150, 3))) 
model.add(layers.MaxPooling2D((2, 2))) 
model.add(layers.Conv2D(64, (3, 3), activation='relu')) 
model.add(layers.MaxPooling2D((2, 2))) 
model.add(layers.Conv2D(128, (3, 3), activation='relu')) 
model.add(layers.MaxPooling2D((2, 2))) 
model.add(layers.Conv2D(128, (3, 3), activation='relu')) 
model.add(layers.MaxPooling2D((2, 2))) 
model.add(layers.Flatten()) 
model.add(layers.Dropout(0.5)) 
model.add(layers.Dense(512, activation='relu')) 
model.add(layers.Dense(1, activation='sigmoid')) 
model.compile(loss='binary_crossentropy', 
optimizer=optimizers.RMSprop(learning_rate=1e-4), 
metrics=['acc'])
train_datagen = ImageDataGenerator( 
rescale=1./255, 
rotation_range=40, 
width_shift_range=0.2, 
height_shift_range=0.2, 
shear_range=0.2, 
zoom_range=0.2, 
horizontal_flip=True,) 
# 注意：测试数据不应使用数据增强 
test_datagen = ImageDataGenerator(rescale=1./255) 
train_generator = train_datagen.flow_from_directory( 
# 目标路径 
train_dir, 
# 所有图像会被缩放到150x150 
target_size=(150, 150), 
batch_size=32, 
# 类别标签为binary 
class_mode='binary') 
validation_generator = test_datagen.flow_from_directory( 
validation_dir, 
target_size=(150, 150), 
batch_size=32, 
class_mode='binary') 
history = model.fit( 
train_generator, 
steps_per_epoch=100, 
epochs=15, 
validation_data=validation_generator, 
validation_steps=50)
model.save('cats_and_dogs_small_2.h5') 
acc = history.history['acc'] 
val_acc = history.history['val_acc'] 
loss = history.history['loss'] 
val_loss = history.history['val_loss'] 
epochs = range(len(acc)) 
plt.plot(epochs, acc, 'bo', label='Training acc') 
plt.plot(epochs, val_acc, 'b', label='Validation acc') 
plt.title('Training and validation accuracy') 
plt.legend() 
plt.figure() 
plt.plot(epochs, loss, 'bo', label='Training loss') 
plt.plot(epochs, val_loss, 'b', label='Validation loss') 
plt.title('Training and validation loss') 
plt.legend() 
plt.show() 