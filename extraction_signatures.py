import os
import numpy as np
from descriteurs.glcm import glcm_rgb

def extraire_signatures(repertoire_images, fichier_sortie, fichier_chemins):
    signatures = []
    chemins = []

    for racine, _, fichiers in os.walk(repertoire_images):
        for fichier in fichiers:
            if fichier.lower().endswith(('.png', '.jpg', 'jpeg', '.bmp')):
                chemin_complet = os.path.join(racine, fichier)
                signature = glcm_rgb(chemin_complet)
                signatures.append(signature)
                chemins.append(os.path.relpath(chemin_complet, repertoire_images))
    
    np.save(fichier_sortie, np.array(signatures))
    np.save(fichier_chemins, np.array(chemins))

if __name__ == '__main__':
    extraire_signatures("images", "donnees/signatures_glcm.npy", "donnees/chemins_images.npy")
