"""Vérifie les mesures sauvegardées, sans modèle ni dépendance externe."""
from pathlib import Path
import json
dossier=Path('resultats')
def lire(nom):
    return json.loads((dossier/(nom+'.json')).read_text(encoding='utf-8'))
bilan=lire('bilan')
assert lire('lora')==lire('fusion')
for modele in ['base','lora','fusion']:
    lignes=lire(modele)
    assert len(lignes)==bilan['validation']==7
    categories='developpement bug reunion redaction analyse_donnees administratif support_client autre'.split()
    mesures=dict.fromkeys(bilan[modele],0)
    for ligne in lignes:
        cible=ligne['attendu']
        try:
            valeur=json.loads(ligne['sortie'])
        except ValueError:
            continue
        mesures['json_valide']+=1
        if not isinstance(valeur, dict):
            continue
        mesures['schema']+=int(set(valeur)==set(cible)
            and type(valeur.get('bloquant')) is bool
            and valeur.get('priorite') in ['haute','moyenne','basse']
            and valeur.get('category') in categories)
        mesures['exact']+=int(valeur==cible and type(valeur.get('bloquant')) is bool)
        for cle,v in cible.items():
            mesures[cle]+=int(type(valeur.get(cle))==type(v) and valeur.get(cle)==v)
    assert mesures==bilan[modele]
    print(modele,mesures)
