import os
import cv2
import pickle
from ultralytics import YOLO
import face_recognition

def train_model():
    # 1. Charger le modele YOLOv8n-face
    print("Chargement du modele YOLOv8n-face...")
    yolo_model = YOLO("yolov8n-face.pt")
    
    base_dir = "faces_dataset"
    persons = ["person1", "person2", "person3"]
    
    known_encodings = []
    known_names = []
    
    for person in persons:
        person_path = os.path.join(base_dir, person)
        if not os.path.exists(person_path):
            print(f"Dossier {person_path} introuvable, passe.")
            continue
            
        print(f"\n==================================================")
        print(f"Traitement et encodage pour : {person}")
        print(f"==================================================")
        
        # Parcourir les 30 images de chaque personne
        for i in range(1, 31):
            # Trouver l'extension correcte (.jpg ou .jpeg)
            img_name = f"image{i}"
            img_path = None
            for ext in [".jpg", ".jpeg"]:
                test_path = os.path.join(person_path, img_name + ext)
                if os.path.exists(test_path):
                    img_path = test_path
                    break
                    
            if not img_path:
                print(f"  [AVERTISSEMENT] {img_name} introuvable dans {person}.")
                continue
                
            # Charger l'image avec OpenCV
            img = cv2.imread(img_path)
            if img is None:
                print(f"  [ERREUR] Impossible de charger {img_path}.")
                continue
                
            h, w = img.shape[:2]
            
            # Tâche 3.1 : Détecter le visage avec YOLOv8n-face
            results = yolo_model(img, verbose=False)
            face_img = None
            
            for r in results:
                boxes = r.boxes
                if len(boxes) > 0:
                    # Prendre le visage avec la meilleure confiance
                    best_box = boxes[0]
                    x1, y1, x2, y2 = map(int, best_box.xyxy[0])
                    
                    # S'assurer que le recadrage reste dans les limites de l'image
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    
                    # Recadrer (crop) le visage
                    face_img = img[y1:y2, x1:x2]
                    break
            
            # Si YOLO ne detecte aucun visage, on utilise toute l'image
            if face_img is None or face_img.size == 0:
                print(f"  [!] YOLO n'a pas trouve de visage pour {img_name}, utilisation de l'image entiere.")
                face_img = img
                
            # Convertir de BGR (OpenCV) a RGB (face_recognition)
            rgb_face = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
            
            # Tâche 3.2 : Encoder le visage avec face_recognition
            # Comme l'image est deja recadree sur le visage, on definit la zone du visage
            # comme occupant toute la surface (de (0, 0) a (hauteur, largeur)).
            fh, fw = rgb_face.shape[:2]
            face_location = [(0, fw, fh, 0)] # top, right, bottom, left
            
            encodings = face_recognition.face_encodings(rgb_face, face_location)
            
            if len(encodings) > 0:
                known_encodings.append(encodings[0])
                known_names.append(person)
                print(f"  [OK] {img_name} encodee.")
            else:
                # Alternative : dlib detecte et encode lui-meme sur toute l'image
                full_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                encodings = face_recognition.face_encodings(full_rgb)
                if len(encodings) > 0:
                    known_encodings.append(encodings[0])
                    known_names.append(person)
                    print(f"  [OK - Détection par défaut] {img_name} encodee.")
                else:
                    print(f"  [ECHEC] Impossible d'encoder {img_name}.")
                    
    # Étape 3 : Stocker les encodages avec les noms (labels)
    data = {"encodings": known_encodings, "names": known_names}
    output_file = "encodings.pkl"
    with open(output_file, "wb") as f:
        pickle.dump(data, f)
        
    print(f"\n==================================================")
    print(f"ENTRAINEMENT TERMINE AVEC SUCCES !")
    print(f"Encodages de {len(known_encodings)} images sauvegardes dans '{output_file}'.")
    print(f"==================================================")

if __name__ == "__main__":
    train_model()
