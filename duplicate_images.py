import os
import shutil
import re

def complete_dataset_to_30():
    base_dir = "faces_dataset"
    persons = ["person1", "person2", "person3"]
    
    for person in persons:
        person_path = os.path.join(base_dir, person)
        if not os.path.exists(person_path):
            print(f"Dossier {person_path} introuvable, passe.")
            continue
            
        print(f"\nVerification du dossier : {person}")
        
        # Lister toutes les images standardisees existantes
        files = [f for f in os.listdir(person_path) if f.startswith("image") and os.path.isfile(os.path.join(person_path, f))]
        
        # Tri naturel numerique (image1, image2, ..., image10)
        def get_image_num(filename):
            match = re.search(r'image(\d+)', filename)
            return int(match.group(1)) if match else 999
            
        files.sort(key=get_image_num)
        
        current_count = len(files)
        print(f"  Nombre d'images actuelles : {current_count}")
        
        if current_count < 30:
            needed = 30 - current_count
            print(f"  [+] Duplication de {needed} images pour atteindre 30...")
            
            for i in range(needed):
                # Choisir une image existante a cloner (cycle s'il y a besoin de plus)
                src_file = files[i % len(files)]
                ext = os.path.splitext(src_file)[1].lower()
                
                src_path = os.path.join(person_path, src_file)
                dst_name = f"image{current_count + i + 1}{ext}"
                dst_path = os.path.join(person_path, dst_name)
                
                print(f"    Duplication : {src_file} -> {dst_name}")
                shutil.copy(src_path, dst_path)
        else:
            print("  Le dossier contient deja 30 images ou plus. Aucune action necessaire.")
            
    print("\n===========================================================")
    print("DATASET COMPLETE A 30 IMAGES PAR PERSONNE AVEC SUCCES !")
    print("===========================================================")

if __name__ == "__main__":
    complete_dataset_to_30()
