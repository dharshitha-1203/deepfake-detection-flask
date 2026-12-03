# Deepfake Detection and Reconstruction of the Original Image

B.Tech final-year project (Information Technology, 2023–24). A Flask web app that classifies an uploaded face image as real or fake and, for a fake image, shows a stored photo of the recognised person next to it.

## How it works
1. **Real/fake classification:** a CNN (TensorFlow/Keras, notebook `TDX_DSA_RealFake_faces_classification.ipynb`) classifies the image using a tuned decision threshold.
2. **Face recognition:** an OpenCV DNN detects the face, an OpenFace model produces a 128-dimensional embedding, and an SVM (scikit-learn) identifies the person.
3. **Original image retrieval:** for a fake image, a stored photo of the recognised person is retrieved and displayed with the recognition confidence.
4. **Web interface:** upload page and result page (`templates/`).

## Tech stack
Python, TensorFlow/Keras, OpenCV, scikit-learn, Flask, HTML/CSS

## Run locally
The face dataset and trained model files are not included (privacy and file size).
```bash
# 1. Put face images in dataset/<person_name>/
python extract_embeddings.py
python train_model.py
# 2. Place the trained CNN at assets/model/model.hdf5
python mc1.py
```
Open http://localhost:5000/ and upload an image.

## Note
"Reconstruction" here means retrieving a stored original photo of the recognised person. It does not generate a new image.

## Acknowledgements
The face-recognition pipeline (embedding extraction, SVM training, recognition scripts) is adapted from [aakashjhawar/face-recognition-using-opencv](https://github.com/aakashjhawar/face-recognition-using-opencv) (MIT license).

## Publication
B. Srinuvasu Kumar, A. Dharshitha, G. Charan Sai, B. Vasu Vamsi Krishna, Ch. Karthik Eshwar, "Deepfake Detection and Reconstruction of the Original Image", Journal of Advanced Zoology, Vol. 45, Issue S2, 2024.
