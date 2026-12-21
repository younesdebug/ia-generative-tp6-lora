"""Reproduit le modèle fusionné à partir du petit adaptateur, sans entraînement."""
from pathlib import Path
from peft import PeftModel
from transformers import AutoTokenizer
from entrainer import BASE, charger

if __name__ == "__main__":
    rep = Path("resultats/fusion_locale")
    if rep.exists():
        raise FileExistsError("Le dossier de destination existe déjà.")
    m = PeftModel.from_pretrained(charger(BASE), "resultats/adaptateur")
    m = m.merge_and_unload(safe_merge=True)
    m.save_pretrained(rep, safe_serialization=True)
    AutoTokenizer.from_pretrained(BASE).save_pretrained(rep)
    print("Modèle fusionné disponible dans", rep)
