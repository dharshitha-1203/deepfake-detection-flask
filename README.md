# Deepfake Detection and Reconstruction of the Original Image

B.Tech final-year project (Information Technology, 2023–24). A Flask web app that checks whether an uploaded face image is real or fake. For a fake image, it identifies the person and shows a stored original photo of that person next to the result.

## What the app does
1. The user uploads a face image.
2. A CNN classifies it as **real** or **fake**.
3. A face-recognition step identifies the person in the image.
4. For a fake image, the app retrieves a stored original photo of that person and shows both images side by side, with the recognition confidence.

## Project scope and credits
This project combines existing components with our own integration work.

| Part | Source |
|------|--------|
| Real/fake CNN classifier | Existing public notebook, *"TDX Data Science Academy Project – Real-Fake face classification"* (`TDX_DSA_RealFake_faces_classification.ipynb`). Source: *(add link)* |
| Face recognition (OpenCV DNN detector, OpenFace embeddings, SVM) | Adapted from [aakashjhawar/face-recognition-using-opencv](https://github.com/aakashjhawar/face-recognition-using-opencv) (MIT license) |
| Original-image retrieval ("reconstruction"), Flask web app, integration, report and paper | Our project work |

"Reconstruction" here means **retrieving a stored original photo** of the recognised person. The app does not generate a new image.

## Classifier results
Reported in the notebook, on 600 test images (300 real, 300 fake), trained on 1,400 images:

| Metric | Base CNN (used in the app) |
|--------|----------------------------|
| Test accuracy | 81.8% |
| Accuracy at tuned threshold (0.423) | 83.2% |
| Precision / Recall | 83.1% / 83.3% |
| F1-score / ROC AUC | 0.832 / 0.896 |

The notebook also tests transfer learning (VGGFace VGG16 and SENet50). These models are not used in the app.

## Tech stack
Python, TensorFlow/Keras, OpenCV (DNN), scikit-learn, Flask, imutils, HTML/CSS

## Repository structure
```
deep fake/
├── mc1.py                  Flask app (upload, classification, recognition, retrieval)
├── model.py                loads the CNN and predicts real/fake
├── extract_embeddings.py   creates face embeddings from the dataset
├── train_model.py          trains the SVM face recogniser
├── recognize_image.py      recognition on a single image
├── recognize_video.py      recognition on a video stream
├── real fake.py            quick test of the real/fake classifier
├── templates/              index.html, result.html
├── assets/                 CSS and icons
├── face_detection_model/   OpenCV face detector (deploy.prototxt)
└── TDX_DSA_RealFake_faces_classification.ipynb   classifier training notebook
```

## Setup
The face dataset, trained models and some model weights are **not included** (privacy and file size).

1. Install the packages:
   ```bash
   pip install flask tensorflow opencv-python imutils scikit-learn joblib numpy
   ```
2. Download the model files:
   - `res10_300x300_ssd_iter_140000.caffemodel` into `face_detection_model/` (next to `deploy.prototxt`)
   - `openface_nn4.small2.v1.t7` into the project folder
3. Train the real/fake CNN with the notebook and save it as `assets/model/model.hdf5`.
4. Create your own face dataset: one folder per person, `dataset/<person_name>/*.jpg`.

## Run
```bash
cd "deep fake"
mkdir output
python extract_embeddings.py     # face embeddings -> output/embeddings.pickle
python train_model.py            # trains the SVM -> recognizer.pickle, le.pickle
python mc1.py                    # starts the web app
```
Open http://localhost:5000/ and upload an image.

## Limitations
- The classifier reaches about 83% accuracy on a small dataset, so it is a student project and not a production detector.
- Face recognition works only for people in your dataset. For anyone else the app shows "Unknown" and no original.
- The original image is retrieved from the dataset. It is not generated.

## Publication
B. Srinuvasu Kumar, A. Dharshitha, G. Charan Sai, B. Vasu Vamsi Krishna, Ch. Karthik Eshwar, "Deepfake Detection and Reconstruction of the Original Image", Journal of Advanced Zoology, Vol. 45, Issue S2, 2024.

## License
MIT, see `LICENSE`. The face-recognition code is adapted from the MIT-licensed project credited above.
