import cv2
import numpy as np
from tensorflow.keras.models import model_from_json, Sequential
from tensorflow.keras.saving import register_keras_serializable
from tensorflow.keras.preprocessing.image import img_to_array

# ----------------------------
# ✅ Register Sequential class
# ----------------------------
@register_keras_serializable()
class RegisteredSequential(Sequential):
    """Sequential model with Keras serialization compatibility"""
    pass

# ----------------------------
# ✅ Load the model architecture
# ----------------------------
try:
    with open("facialemotionmodel.json", "r") as json_file:
        model_json = json_file.read()
    model = model_from_json(model_json, custom_objects={"Sequential": RegisteredSequential})
    model.load_weights("facialemotionmodel.h5")
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

# ----------------------------
# ✅ Emotion labels
# ----------------------------
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# ----------------------------
# ✅ Initialize face detector
# ----------------------------
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# ----------------------------
# ✅ Start webcam feed
# ----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot access webcam.")
    exit()
print("🎥 Starting webcam... Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame capture failed, stopping...")
        break

    # Convert to grayscale for detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), 2)

        # Extract and preprocess face ROI
        roi_gray = gray[y:y+h, x:x+w]
        roi_gray = cv2.resize(roi_gray, (48, 48))
        roi = roi_gray.astype("float32") / 255.0
        roi = img_to_array(roi)
        roi = np.expand_dims(roi, axis=0)

        # Predict emotion
        preds = model.predict(roi, verbose=0)[0]
        label = emotions[preds.argmax()]
        label_position = (x, y - 10)
        cv2.putText(frame, label, label_position, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Real-Time Emotion Detector", frame)

    # Press 'q' to quit
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# ----------------------------
# ✅ Cleanup
# ----------------------------
cap.release()
cv2.destroyAllWindows()
print("👋 Webcam closed successfully.")
