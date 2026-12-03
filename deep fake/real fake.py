from os import path, remove
from random import randint

from PIL import Image

from model import get_model, get_model_summary, model_prediction


model_cnn = get_model(path.join('assets', 'model', 'model.hdf5'))


if(1):
    uploaded_file_name = '1.jpg'
    prediction_label, real_face_prob, fake_face_prob = model_prediction(uploaded_file_name, model_cnn)
    print(prediction_label)
