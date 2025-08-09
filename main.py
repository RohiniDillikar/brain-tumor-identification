!pip install tensorflow keras

from google.colab import files
files.upload()

!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

import shutil
shutil.move('kaggle.json', '/root/.kaggle/kaggle.json')

!kaggle datasets download -d sartajbhuvaji/brain-tumor-classification-mri

import zipfile
import os
zip_path = "/content/brain-tumor-classification-mri.zip"
extract_path = "/content/brain_tumor_data"
with zipfile.ZipFile(zip_path, 'r') as zip_ref:
    zip_ref.extractall(extract_path)
print("Extracted files:")
os.listdir(extract_path)

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from collections import Counter
import os
import cv2

# ... (previous code for data loading and extraction) ...

X_train = []
Y_train = []
image_size = 150
labels = ['glioma_tumor','meningioma_tumor','no_tumor','pituitary_tumor']
for i in labels:
    folderPath = os.path.join('/content/brain_tumor_data/Training',i)
    for j in os.listdir(folderPath):
        img = cv2.imread(os.path.join(folderPath,j))
        img = cv2.resize(img,(image_size,image_size))
        X_train.append(img)
        Y_train.append(i)

for i in labels:
    folderPath = os.path.join('/content/brain_tumor_data/Testing',i)
    for j in os.listdir(folderPath):
        img = cv2.imread(os.path.join(folderPath,j))
        img = cv2.resize(img,(image_size,image_size))
        X_train.append(img)
        Y_train.append(i)
X_train = np.array(X_train)
Y_train = np.array(Y_train)

# Now Y_train is defined and can be used in the plotting section
# Assuming 'Y_train' contains labels of the dataset
class_counts = Counter(Y_train)  # Count occurrences of each class
classes = list(class_counts.keys())  # Unique class labels
counts = list(class_counts.values())  # Number of samples per class
# Plot Bar Graph
plt.figure(figsize=(10, 5))
sns.barplot(x=classes, y=counts, palette="viridis")

plt.xlabel("Class Labels")
plt.ylabel("Number of Images")
plt.title("Class Distribution in Dataset")
plt.xticks(rotation=45)  # Rotate labels if needed
plt.show()

import keras
from keras.models import Sequential
from keras.layers import Conv2D,Flatten,Dense,MaxPooling2D,Dropout
from sklearn.metrics import accuracy_score
import ipywidgets as widgets
import io
from PIL import Image
import tqdm
from sklearn.model_selection import train_test_split
import cv2
from sklearn.utils import shuffle
import tensorflow as tf

X_train = []
Y_train = []
image_size = 150
labels = ['glioma_tumor','meningioma_tumor','no_tumor','pituitary_tumor']
for i in labels:
    folderPath = os.path.join('/content/brain_tumor_data/Training',i)
    for j in os.listdir(folderPath):
        img = cv2.imread(os.path.join(folderPath,j))
        img = cv2.resize(img,(image_size,image_size))
        X_train.append(img)
        Y_train.append(i)
for i in labels:
    folderPath = os.path.join('/content/brain_tumor_data/Testing',i)
    for j in os.listdir(folderPath):
        img = cv2.imread(os.path.join(folderPath,j))
        img = cv2.resize(img,(image_size,image_size))
        X_train.append(img)
        Y_train.append(i)

import numpy as np
X_train = np.array(X_train)
Y_train = np.array(Y_train)

X_train,Y_train = shuffle(X_train,Y_train,random_state=101)
X_train.shape

X_train,X_test,y_train,y_test = train_test_split(X_train,Y_train,test_size=0.1,random_state=101)
y_train_new = []
for i in y_train:
    y_train_new.append(labels.index(i))
y_train=y_train_new
y_train = tf.keras.utils.to_categorical(y_train)

y_test_new = []
for i in y_test:
    y_test_new.append(labels.index(i))
y_test=y_test_new
y_test = tf.keras.utils.to_categorical(y_test)

#Convolutional Neural Network
model = Sequential()
model.add(Conv2D(32,(3,3),activation = 'relu',input_shape=(150,150,3)))
model.add(Conv2D(64,(3,3),activation='relu'))
model.add(MaxPooling2D(2,2))
model.add(Dropout(0.3))
model.add(Conv2D(64,(3,3),activation='relu'))
model.add(Conv2D(64,(3,3),activation='relu'))
model.add(Dropout(0.3))
model.add(MaxPooling2D(2,2))
model.add(Dropout(0.3))
model.add(Conv2D(128,(3,3),activation='relu'))
model.add(Conv2D(128,(3,3),activation='relu'))
model.add(Conv2D(128,(3,3),activation='relu'))
model.add(MaxPooling2D(2,2))
model.add(Dropout(0.3))
model.add(Conv2D(128,(3,3),activation='relu'))
model.add(Conv2D(256,(3,3),activation='relu'))
model.add(MaxPooling2D(2,2))
model.add(Dropout(0.3))
model.add(Flatten())
model.add(Dense(512,activation = 'relu'))
model.add(Dense(512,activation = 'relu'))
model.add(Dropout(0.3))
model.add(Dense(4,activation='softmax'))

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
# Get the predicted class indices
y_pred = model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)  # Convert one-hot to class index
y_true_classes = np.argmax(y_test, axis=1)  # Convert one-hot to class index
# Compute Confusion Matrix
cm = confusion_matrix(y_true_classes, y_pred_classes)
# Define class names
class_labels = ["glioma", "meningioma", "no_tumor", "pituitary"]
# Plot the Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_labels, yticklabels=class_labels)
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix for Brain Tumor Classification")
plt.show()

# Print Classification Report (Precision, Recall, F1-score)
print("Classification Report:")
print(classification_report(y_true_classes, y_pred_classes, target_names=class_labels))
from tensorflow.keras.utils import plot_model
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
# Visualize and save the model architecture
plot_model(model, to_file='model_architecture.png', show_shapes=True, show_layer_names=True)
# Load the image with matplotlib and resize
img = mpimg.imread('model_architecture.png')
plt.figure(figsize=(50,50))  # Adjust the size as needed
plt.imshow(img)
plt.axis('off')  # Hide axes
plt.savefig('model_architecture_resized.png', dpi=100)  # Save the resized image
plt.show()

model.summary()

model.compile(loss='categorical_crossentropy',optimizer='Adam',metrics=['accuracy'])

history = model.fit(X_train,y_train,epochs=20,validation_split=0.1)
train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
print(f"Training Accuracy: {train_acc * 100:.2f}%")

val_loss, val_acc = model.evaluate(
    X_train[int(len(X_train) * 0.9):],  # Last 10% of training data
    y_train[int(len(y_train) * 0.9):],
    verbose=0
)
print(f"Validation Accuracy: {val_acc * 100:.2f}%")

import matplotlib.pyplot as plt
import seaborn as sns
#model.save('braintumor.h5')
acc = history.history['accuracy']
val_acc = history.history['val_accuracy']
epochs = range(len(acc))
fig = plt.figure(figsize=(14,7))
plt.plot(epochs,acc,'r',label="Training Accuracy")
plt.plot(epochs,val_acc,'b',label="Validation Accuracy")
plt.legend(loc='upper left')
plt.show()

loss = history.history['loss']
val_loss = history.history['val_loss']
epochs = range(len(loss))
fig = plt.figure(figsize=(14,7))
plt.plot(epochs,loss,'r',label="Training loss")
plt.plot(epochs,val_loss,'b',label="Validation loss")
plt.legend(loc='upper left')
plt.show()

#Prediction1
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from tensorflow.keras.preprocessing import image

# Load and preprocess the image
img_path = "/content/brain_tumor_data/Testing/meningioma_tumor/image(1).jpg"  # Change this if needed

# Extract the actual class from the file path
actual_tumor = img_path.split("/")[-2]  # Gets 'meningioma_tumor' from the path
actual_tumor = actual_tumor.replace("_tumor", "")  # Clean the label

# Check if the image exists
if not os.path.exists(img_path):
    print(f"Error: Image not found at {img_path}. Check file path!")
else:
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not load image from {img_path}. The file may be corrupted.")
    else:
        # Resize and reshape image
        img = cv2.resize(img, (150, 150))
        img_array = np.array(img)
        img_array = img_array.reshape(1, 150, 150, 3)  # Reshape for model input

        # Predict the tumor type
        tumor_names = ["glioma", "meningioma", "no_tumor", "pituitary"]
        predictions = model.predict(img_array)
        max_probability_index = np.argmax(predictions)
        predicted_tumor = tumor_names[max_probability_index]

        # Display the image with actual and predicted tumor type
        plt.figure(figsize=(6, 6))
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # Convert BGR to RGB
        plt.axis("off")
        plt.title(f"Actual: {actual_tumor.capitalize()}\nPredicted: {predicted_tumor.capitalize()}",
                  fontsize=14, color="red")
        plt.show()

#Prediction2
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from tensorflow.keras.preprocessing import image

# Load and preprocess the image
img_path = "/content/brain_tumor_data/Testing/pituitary_tumor/image(13).jpg"  # Change this if needed

# Extract the actual class from the file path
actual_tumor = img_path.split("/")[-2]  # Gets 'meningioma_tumor' from the path
actual_tumor = actual_tumor.replace("_tumor", "")  # Clean the label

# Check if the image exists
if not os.path.exists(img_path):
    print(f"Error: Image not found at {img_path}. Check file path!")
else:
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not load image from {img_path}. The file may be corrupted.")
    else:
        # Resize and reshape image
        img = cv2.resize(img, (150, 150))
        img_array = np.array(img)
        img_array = img_array.reshape(1, 150, 150, 3)  # Reshape for model input

        # Predict the tumor type
        tumor_names = ["glioma", "meningioma", "no_tumor", "pituitary"]
        predictions = model.predict(img_array)
        max_probability_index = np.argmax(predictions)
        predicted_tumor = tumor_names[max_probability_index]

        # Display the image with actual and predicted tumor type
        plt.figure(figsize=(6, 6))
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # Convert BGR to RGB
        plt.axis("off")
        plt.title(f"Actual: {actual_tumor.capitalize()}\nPredicted: {predicted_tumor.capitalize()}",
                  fontsize=14, color="red")
        plt.show()


#Prediction3
import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from tensorflow.keras.preprocessing import image

# Load and preprocess the image
img_path = "/content/brain_tumor_data/Testing/glioma_tumor/image(19).jpg"  # Change this if needed

# Extract the actual class from the file path
actual_tumor = img_path.split("/")[-2]  # Gets 'meningioma_tumor' from the path
actual_tumor = actual_tumor.replace("_tumor", "")  # Clean the label

# Check if the image exists
if not os.path.exists(img_path):
    print(f"Error: Image not found at {img_path}. Check file path!")
else:
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not load image from {img_path}. The file may be corrupted.")
    else:
        # Resize and reshape image
        img = cv2.resize(img, (150, 150))
        img_array = np.array(img)
        img_array = img_array.reshape(1, 150, 150, 3)  # Reshape for model input

        # Predict the tumor type
        tumor_names = ["glioma", "meningioma", "no_tumor", "pituitary"]
        predictions = model.predict(img_array)
        max_probability_index = np.argmax(predictions)
        predicted_tumor = tumor_names[max_probability_index]

        # Display the image with actual and predicted tumor type
        plt.figure(figsize=(6, 6))
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # Convert BGR to RGB
        plt.axis("off")
        plt.title(f"Actual: {actual_tumor.capitalize()}\nPredicted: {predicted_tumor.capitalize()}",
                  fontsize=14, color="red")
        plt.show()

import numpy as np
import matplotlib.pyplot as plt
import cv2
import os
from tensorflow.keras.preprocessing import image

# Load and preprocess the.jpg" image
img_path = "/content/brain_tumor_data/Testing/no_tumor/image(101).jpg"  # Change this if needed

# Extract the actual class from the file path
actual_tumor = img_path.split("/")[-2]  # Gets 'meningioma_tumor' from the path
actual_tumor = actual_tumor.replace("_tumor", "")  # Clean the label

# Check if the image exists
if not os.path.exists(img_path):
    print(f"Error: Image not found at {img_path}. Check file path!")
else:
    img = cv2.imread(img_path)
    if img is None:
        print(f"Error: Could not load image from {img_path}. The file may be corrupted.")
    else:
        # Resize and reshape image
        img = cv2.resize(img, (150, 150))
        img_array = np.array(img)
        img_array = img_array.reshape(1, 150, 150, 3)  # Reshape for model input

        # Predict the tumor type
        tumor_names = ["glioma", "meningioma", "no_tumor", "pituitary"]
        predictions = model.predict(img_array)
        max_probability_index = np.argmax(predictions)
        predicted_tumor = tumor_names[max_probability_index]

        # Display the image with actual and predicted tumor type
        plt.figure(figsize=(6, 6))
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))  # Convert BGR to RGB
        plt.axis("off")
        plt.title(f"Actual: {actual_tumor.capitalize()}\nPredicted: {predicted_tumor.capitalize()}",
                  fontsize=14, color="red")
        plt.show()
