import streamlit as st
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Handwritten Digit Classifier", layout="centered")

st.title("🧠 Handwritten Digit Classifier (Mini CNN)")

st.write("This model is trained on the MNIST dataset to classify handwritten digits (0-9).")

# Load dataset
(x_train, y_train), (x_test, y_test) = mnist.load_data()

# Normalize data
x_train = x_train / 255.0
x_test = x_test / 255.0

# Reshape for CNN
x_train = x_train.reshape(-1, 28, 28, 1)
x_test = x_test.reshape(-1, 28, 28, 1)

# Build CNN model
model = Sequential([
    Conv2D(32, kernel_size=(3,3), activation='relu', input_shape=(28,28,1)),
    MaxPooling2D(pool_size=(2,2)),
    Conv2D(64, kernel_size=(3,3), activation='relu'),
    MaxPooling2D(pool_size=(2,2)),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(10, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

st.write("Training model... Please wait.")

model.fit(x_train, y_train, epochs=1, verbose=0)

loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

st.success(f"Model Accuracy: {round(accuracy*100, 2)}%")

# Test random sample
st.subheader("🔢 Random Test Prediction")

index = np.random.randint(0, len(x_test))
sample_image = x_test[index]
prediction = model.predict(sample_image.reshape(1,28,28,1))
predicted_digit = np.argmax(prediction)

fig, ax = plt.subplots()
ax.imshow(sample_image.reshape(28,28), cmap='gray')
ax.set_title(f"Predicted Digit: {predicted_digit}")
ax.axis('off')

st.pyplot(fig)
