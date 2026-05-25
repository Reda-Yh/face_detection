import os
import re

def rename_dataset_photos():
    base_dir = "faces_dataset"
    persons = ["person1", "person2", "person3"]
    
    for person in persons:
        person_path = os.path.join(base_dir, person)
        if not os.path.exists(person_path):
            print(f"Dossier {person_path} introuvable, passe.")
            continue
            
        print(f"\nRenommage dans le dossier : {person}")
        files = os.listdir(person_path)
        
        # 1. Identifier le portrait principal
        portrait_file = None
        for f in files:
            if f.lower().startswith("portrait"):
                portrait_file = f
                break
        
        # 2. Identifier et trier les autres photos par leur numero
        photo_files = []
        for f in files:
            if f.lower().startswith("photo_"):
                # Extraire le numero pour un tri numerique correct (1, 2, ... 10)
                match = re.search(r'photo_(\d+)', f, re.IGNORECASE)
                if match:
                    num = int(match.group(1))
                    photo_files.append((num, f))
                else:
                    photo_files.append((999, f))
                    
        # Tri par numero
        photo_files.sort(key=lambda x: x[0])
        
        # 3. Renommer le portrait en image1
        if portrait_file:
            ext = os.path.splitext(portrait_file)[1].lower()
            src = os.path.join(person_path, portrait_file)
            dst = os.path.join(person_path, f"image1{ext}")
            print(f"  [PORTRAIT] {portrait_file} -> image1{ext}")
            # Si le fichier de destination existe deja, on le supprime d'abord
            if os.path.exists(dst) and src != dst:
                os.remove(dst)
            os.rename(src, dst)
        else:
            print("  [ATTENTION] Aucun portrait trouve !")
            
        # 4. Renommer les photos a partir de image2
        for idx, (num, f) in enumerate(photo_files, 2):
            ext = os.path.splitext(f)[1].lower()
            src = os.path.join(person_path, f)
            dst = os.path.join(person_path, f"image{idx}{ext}")
            print(f"  [PHOTO] {f} -> image{idx}{ext}")
            if os.path.exists(dst) and src != dst:
                os.remove(dst)
            os.rename(src, dst)
            
    print("\n===========================================================")
    print("TOUTES LES IMAGES ONT ETE RENOMMEES AVEC SUCCES !")
    print("===========================================================")

if __name__ == "__main__":
    rename_dataset_photos()
