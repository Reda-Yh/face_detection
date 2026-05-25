# =====================================================================
# DÉTECTION ET RECONNAISSANCE FACIALE AVEC YOLOv8N-FACE
# =====================================================================

# ---------------------------------------------------------------------
# PARTIE 1 : DÉTECTION DE VISAGES (SANS ENTRAÎNEMENT)
# ---------------------------------------------------------------------

# Étape 1.1 : Installer YOLOv8 (ultralytics) et ses dépendances
pip install ultralytics

# Étape 1.2 : Télécharger les poids spécialisés (yolov8n-face.pt)
python -c "import urllib.request; urllib.request.urlretrieve('https://github.com/lindevs/yolov8-face/releases/latest/download/yolov8n-face-lindevs.pt', 'yolov8n-face.pt')"

# Étape 1.3 : Exécuter la détection de visages sur l'image de Cristiano Ronaldo
yolo detect predict model=yolov8n-face.pt source=cristiano.jpg

# Note : Le résultat sera enregistré automatiquement dans :
# runs/detect/predict/


# ---------------------------------------------------------------------
# PARTIE 2 : CONSTITUTION DU DATASET DE RECONNAISSANCE FACIALE
# ---------------------------------------------------------------------

# Étape 2.1 : Cloner le dataset de visages de Reda Yahya depuis GitHub
git clone https://github.com/Reda-Yh/faces_dataset.git

# Note : Si le dossier 'faces_dataset' existe déjà et contient un dépôt .git,
# vous pouvez plutôt restaurer les images supprimées en exécutant :
# cd faces_dataset && git restore . && cd ..

# Alternative (constitution manuelle) :
# 1. Placez vos photos dans : faces_dataset/person1/, person2/, person3/
# 2. Nommez votre portrait principal "portrait_1.jpg" et les autres "photo_1.jpg", etc.
# 3. Lancez les scripts de renommage et de complétion automatique :
# python rename_photos.py
# python duplicate_images.py

# ---------------------------------------------------------------------
# PARTIE 3 : PIPELINE DE RECONNAISSANCE FACIALE
# ---------------------------------------------------------------------

# Étape 3.1 : Installer les packages necessaires
pip install face-recognition opencv-python

# Étape 3.2 : Lancer le script d'entraînement
# Ce script va :
#   1. Détecter et recadrer (crop) chaque visage avec YOLOv8n-face
#   2. Encoder les visages avec face_recognition
#   3. Sauvegarder les encodages et labels dans 'encodings.pkl'
python train_face_recognition.py

# Étape 3.3 : Lancer la reconnaissance faciale sur une image cible
# Remplacez "faces_dataset/person1/image1.jpg" par le chemin de n'importe quelle nouvelle image a tester :
python recognize_face.py test_images/test1.jpg

# Note : L'image de sortie avec la boite verte et l'identite detectee (ex: person1 (100.0%))
# sera sauvegardee dans :
# runs/recognize/
