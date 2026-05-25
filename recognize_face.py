import os
import sys
import cv2
import pickle
import numpy as np
from ultralytics import YOLO
import face_recognition

def run_pipeline():
    if len(sys.argv) < 2:
        print("Usage: python recognize_face.py <chemin_image_a_tester>")
        sys.exit(1)
        
    img_path = sys.argv[1]
    if not os.path.exists(img_path):
        print(f"Erreur : Le fichier '{img_path}' n'existe pas.")
        sys.exit(1)
        
    # 1. Charger les encodages et labels connus (Tâche 3.2.3)
    encodings_file = "encodings.pkl"
    if not os.path.exists(encodings_file):
        print(f"Erreur : Fichier '{encodings_file}' introuvable. Veuillez entrainer le modele d'abord.")
        sys.exit(1)
        
    print("Chargement des encodages connus...")
    with open(encodings_file, "rb") as f:
        data = pickle.load(f)
        
    known_encodings = data["encodings"]
    known_names = data["names"]
    
    # 2. Charger le modele de detection YOLOv8n-face (Tâche 3.3.1)
    print("Chargement du modele YOLOv8n-face...")
    yolo_model = YOLO("yolov8n-face.pt")
    
    # 3. Charger l'image cible
    img = cv2.imread(img_path)
    if img is None:
        print(f"Erreur : Impossible de lire l'image '{img_path}'.")
        sys.exit(1)
        
    h, w = img.shape[:2]
    annotated_img = img.copy()
    
    # 4. Executer la detection de visages YOLOv8n-face
    results = yolo_model(img, verbose=False)
    
    print("\n--- Debut de la Reconnaissance Faciale ---")
    face_detected = False
    
    for r in results:
        boxes = r.boxes
        for box in boxes:
            face_detected = True
            # Coordonnees de la boite englobante
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf_detection = float(box.conf[0])
            
            # S'assurer que le recadrage reste dans l'image
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            
            # Tâche 3.3.2 : Recadrer (crop) la zone du visage
            cropped_face = img[y1:y2, x1:x2]
            if cropped_face.size == 0:
                continue
                
            # Convertir de BGR a RGB
            rgb_face = cv2.cvtColor(cropped_face, cv2.COLOR_BGR2RGB)
            
            # Tâche 3.3.3 : Encodage du visage avec face_recognition
            fh, fw = rgb_face.shape[:2]
            face_location = [(0, fw, fh, 0)]
            encodings = face_recognition.face_encodings(rgb_face, face_location)
            
            name = "Inconnu"
            confidence_str = ""
            
            if len(encodings) > 0:
                new_encoding = encodings[0]
                
                # Tâche 3.3.4 : Comparaison avec la base de donnees
                # compare_faces effectue une premiere validation sur un seuil de tolerance de 0.6
                matches = face_recognition.compare_faces(known_encodings, new_encoding, tolerance=0.6)
                
                # face_distance calcule la distance euclidienne exacte entre le nouveau visage et tous les visages connus
                face_distances = face_recognition.face_distance(known_encodings, new_encoding)
                
                if len(face_distances) > 0:
                    best_match_idx = np.argmin(face_distances)
                    if matches[best_match_idx]:
                        name = known_names[best_match_idx]
                        
                        # Calculer un score de confiance de reconnaissance base sur la distance
                        # Seuil maximum d'acceptabilité = 0.6. Distance = 0.0 veut dire match parfait (100%).
                        distance = face_distances[best_match_idx]
                        accuracy = (1.0 - distance) * 100
                        confidence_str = f" ({accuracy:.1f}%)"
            
            # Tâche 3.3.5 : Afficher et dessiner les informations
            print(f"  [VISAGE DETECTE] Boite: [{x1}, {y1}, {x2}, {y2}] -> Reconnu comme: {name}{confidence_str}")
            
            # Dessiner la boite verte sur l'image originale
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Afficher le nom et le score sur l'image
            label = f"{name}{confidence_str}"
            cv2.putText(annotated_img, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                        
    if not face_detected:
        print("  Aucun visage detecte par YOLOv8n-face sur cette image.")
        
    # Enregistrer le resultat de reconnaissance
    output_dir = "runs/recognize"
    os.makedirs(output_dir, exist_ok=True)
    filename = os.path.basename(img_path)
    output_path = os.path.join(output_dir, filename)
    cv2.imwrite(output_path, annotated_img)
    
    print("\n-----------------------------------------")
    print(f"Resultat enregistre dans : {output_path}")
    print("-----------------------------------------")

if __name__ == "__main__":
    run_pipeline()
