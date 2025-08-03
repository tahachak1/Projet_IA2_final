import streamlit as st
import numpy as np
import os
import cv2
from descriteurs.glcm import glcm_rgb
from descriteurs.metriques import euclidienne, manhattan, tchebychev, canberra

signatures = np.load("donnees/signatures_glcm.npy")
chemins_images = np.load("donnees/chemins_images.npy", allow_pickle=True)

st.title("Recherche d'Images CBIR - Projet IA2")

type_distance = st.selectbox("Choisissez la mesure de distance", 
                             ["euclidienne", "manhattan", "tchebychev", "canberra"])

nb_images = st.slider("Nombre d'images similaires à afficher", 1, 10, 3)
image_utilisateur = st.file_uploader("Téléversez une image de requête", type=["jpg", "png", "jpeg"])

def get_distance(nom):
    return {
        "euclidienne": euclidienne,
        "manhattan": manhattan,
        "tchebychev": tchebychev,
        "canberra": canberra
    }[nom]

if image_utilisateur:
    contenu = image_utilisateur.read()
    np_image = np.frombuffer(contenu, np.uint8)
    image_cv2 = cv2.imdecode(np_image, cv2.IMREAD_COLOR)
    
    if image_cv2 is not None:
        signature_requete = np.array(glcm_rgb(image_cv2))

        taille_base = signatures.shape[1]
        taille_requete = signature_requete.shape[0]

        if taille_requete > taille_base:
            # Tronquer la signature requête
            signature_requete = signature_requete[:taille_base]
        elif taille_requete < taille_base:
            # Compléter avec des zéros
            signature_requete = np.pad(signature_requete, (0, taille_base - taille_requete))

        fonction = get_distance(type_distance)
        distances = [fonction(signature_requete, sig) for sig in signatures]
        distances = np.array(distances)
        indices_plus_proches = np.argsort(distances)[:nb_images]

        st.image(image_utilisateur, caption="Image requête")

        st.subheader("Images similaires :")
        for indice in indices_plus_proches:
            chemin_image = os.path.join("images", chemins_images[indice])
            st.image(chemin_image, caption=f"{chemins_images[indice]} - Distance : {distances[indice]:.2f}")
    else:
        st.error("Erreur lors du décodage de l'image. Veuillez réessayer avec une autre image.")
