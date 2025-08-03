import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops

def glcm_rgb(image):
    gris = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gris = cv2.resize(gris, (64, 64))
    glcm = graycomatrix(gris, distances=[1], angles=[0], symmetric=True, normed=True)
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    asm = graycoprops(glcm, 'ASM')[0, 0]
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
    return [contrast, correlation, homogeneity, energy, asm, dissimilarity]
