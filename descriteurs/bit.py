import cv2
import numpy as np

def bit_rgb(image):
    image = cv2.resize(image, (64, 64))
    image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    moyenne = np.mean(image)
    bit_vecteur = (image > moyenne).astype(int).flatten()
    return bit_vecteur.tolist()
