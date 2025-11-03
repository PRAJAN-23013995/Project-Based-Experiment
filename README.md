<H3> NAME : PRAJAN P </H3>
<H3> REG NO : 212223240121 </H3>
Aim : To Build a Multilayer Perceptron (MLP) to classify handwritten digits in python.
CODE: 
```
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = x_train.reshape(-1, 28 * 28)
x_test = x_test.reshape(-1, 28 * 28)

model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),  
    layers.Dropout(0.2),                                       
    layers.Dense(64, activation='relu'),                       
    layers.Dense(10, activation='softmax')                     
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=128,
    validation_split=0.1,
    verbose=2
)
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")
import matplotlib.pyplot as plt

idx = np.random.randint(0, len(x_test))
img = x_test[idx].reshape(28, 28)

pred = np.argmax(model.predict(x_test[idx].reshape(1, -1)), axis=1)[0]

plt.imshow(img, cmap='gray')
plt.title(f"Predicted: {pred}, True: {y_test[idx]}")
plt.show()
```<H3> NAME : PRAJAN P </H3>
<H3> REG NO : 212223240121 </H3>
Aim : To Build a Multilayer Perceptron (MLP) to classify handwritten digits in python.
CODE: 
```
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0
x_train = x_train.reshape(-1, 28 * 28)
x_test = x_test.reshape(-1, 28 * 28)

model = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(784,)),  
    layers.Dropout(0.2),                                       
    layers.Dense(64, activation='relu'),                       
    layers.Dense(10, activation='softmax')                     
])

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
history = model.fit(
    x_train, y_train,
    epochs=10,
    batch_size=128,
    validation_split=0.1,
    verbose=2
)
test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
print(f"Test accuracy: {test_acc:.4f}")
import matplotlib.pyplot as plt

idx = np.random.randint(0, len(x_test))
img = x_test[idx].reshape(28, 28)

pred = np.argmax(model.predict(x_test[idx].reshape(1, -1)), axis=1)[0]

plt.imshow(img, cmap='gray')
plt.title(f"Predicted: {pred}, True: {y_test[idx]}")
plt.show()
```
