from flask import Flask, request, render_template
import numpy as np
import cv2
import imutils
from model import get_model, model_prediction
import os
import joblib
import glob
import base64

app = Flask(__name__)

# Load models and other necessary components
model_cnn = get_model(os.path.join('assets', 'model', 'model.hdf5'))
detector = cv2.dnn.readNetFromCaffe("face_detection_model/deploy.prototxt", "face_detection_model/res10_300x300_ssd_iter_140000.caffemodel")
embedder = cv2.dnn.readNetFromTorch('openface_nn4.small2.v1.t7')
recognizer = joblib.load('recognizer.pickle')
le = joblib.load('le.pickle')

# Define route for uploading image and processing
@app.route('/upload', methods=['POST'])
def upload_image():
    # Check if a file is uploaded
    if 'file' not in request.files:
        return render_template('index.html', error='No file uploaded')

    file = request.files['file']

    # Check if the file is an image
    if file.filename == '':
        return render_template('index.html', error='No file selected')
    
    if file:
        # Save the uploaded image temporarily
        filename = 'temp.jpg'
        file.save(filename)

        # Process the image
        prediction_label, _, _ = model_prediction(filename, model_cnn)
        
        # Load and process the image
        image = cv2.imread(filename)
        image = imutils.resize(image, width=600)
        (h, w) = image.shape[:2]

        imageBlob = cv2.dnn.blobFromImage(
            cv2.resize(image, (300, 300)), 1.0, (300, 300),
            (104.0, 177.0, 123.0), swapRB=False, crop=False)
        
        detector.setInput(imageBlob)
        detections = detector.forward()

        matched_score = None  # Initialize matched score
        
        # Loop over the detections
        for i in range(0, detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > 0.5:
                box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                (startX, startY, endX, endY) = box.astype("int")

                face = image[startY:endY, startX:endX]
                (fH, fW) = face.shape[:2]

                if fW < 20 or fH < 20:
                    continue

                faceBlob = cv2.dnn.blobFromImage(face, 1.0 / 255, (96, 96), (0, 0, 0), swapRB=True, crop=False)
                embedder.setInput(faceBlob)
                vec = embedder.forward()

                preds = recognizer.predict_proba(vec)[0]
                j = np.argmax(preds)
                proba = preds[j]
                if proba > 0.3:
                    name = le.classes_[j]
                    text = "{}: {:.2f}%".format(name, proba * 100)
                    
                    # Store the matched score
                    matched_score = proba * 100
                    
                else:
                    name = 'Unknown'
                    text = 'Unknown'

                y = startY - 10 if startY - 10 > 10 else startY + 10
                cv2.rectangle(image, (startX, startY), (endX, endY), (0, 0, 255), 2)
                cv2.putText(image, text, (startX, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)
                break

        if name != 'Unknown' and prediction_label == 'Fake Face':
            highest_score = 0
            matching_image_path = None
            for file_path in glob.glob("./dataset/" + name + "/*jpg"):
                img = cv2.imread(file_path)
                img = imutils.resize(img, width=600)

                # Calculate embedding
                blob = cv2.dnn.blobFromImage(img, 1.0 / 255, (96, 96), (0, 0, 0), swapRB=True, crop=False)
                embedder.setInput(blob)
                vec = embedder.forward()
                vec = vec.flatten()  # Flatten the embedding
                
                # Calculate similarity score
                similarity_score = np.dot(vec, vec)
                if similarity_score > highest_score:
                    highest_score = similarity_score
                    matching_image_path = file_path
            
            if matching_image_path:
                img = cv2.imread(matching_image_path)
                img = imutils.resize(img, width=600)
                cv2.imwrite("reconstructed_image.jpg", img)  # Save the reconstructed image

        # Convert the image to HTML base64 string
        retval, buffer = cv2.imencode('.jpg', image)
        img_str = base64.b64encode(buffer).decode('utf-8')

        if os.path.exists("reconstructed_image.jpg"):
            with open("reconstructed_image.jpg", "rb") as img_file:
                reconstructed_img_bytes = img_file.read()
                reconstructed_img_str = base64.b64encode(reconstructed_img_bytes).decode('utf-8')
            os.remove("reconstructed_image.jpg")  # Remove the temporary file
            
            # Set the classification label based on prediction
            classification_label = "Fake" if prediction_label == "Fake Face" else "Real"
            
            return render_template('result.html', img_str=img_str, reconstructed_img_str=reconstructed_img_str, classification_label=classification_label, matched_score=matched_score)
        else:
            # Redirect to the index page if there's no reconstructed image
            # Set the classification label based on prediction
            classification_label = "Fake" if prediction_label == "Fake Face" else "Real"
            return render_template('result.html', img_str=img_str, classification_label=classification_label, matched_score=matched_score)

# Define the main route
@app.route('/')
def index():
    return render_template('index.html')

if __name__ == "__main__":
    app.run(debug=True)
