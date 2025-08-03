import cv2
import numpy as np
from skimage.feature import greycoprops, greycomatrix

def haralick_rgb(image):
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gris = cv2.resize(gris, (64, 64))
    glcm = greycomatrix(gris, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contraste = greycoprops(glcm, 'contrast')[0, 0]
    correlation = greycoprops(glcm, 'correlation')[0, 0]
    energie = greycoprops(glcm, 'energy')[0, 0]
    homogen = greycoprops(glcm, 'homogeneity')[0, 0]
    return [contraste, correlation, energie, homogen]
