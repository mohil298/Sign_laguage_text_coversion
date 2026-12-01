
import os
import cv2
import mediapipe as mp
import numpy as np
import pickle
import sklearn
import flask
from flask_socketio import SocketIO

print("Checking project dependencies...")

print("OpenCV:", cv2.__version__)
print("MediaPipe:", mp.__version__)
print("NumPy:", np.__version__)

print("\nChecking model files...")

for file in ["data.pickle", "model.p"]:
    if os.path.exists(file):
        print(file, "FOUND")
    else:
        print(file, "NOT FOUND")

print("\nProject dependency check completed!")
