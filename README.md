# TP 6 · Classification de tâches avec Qwen et LoRA

Younes Radouani · EMSI Casablanca · 5IADA G2

## Expérience

Le modèle Qwen/Qwen2.5-1.5B-Instruct doit renvoyer uniquement un objet JSON conforme. Les données de cours sont conservées séparément. Le code accepte val.jsonl et validation.jsonl. Il traduit la clé categorie en category pour respecter la consigne.

|Mesure sur sept tâches|Base|Adaptateur rechargé|Modèle fusionné rechargé|
|---|---|---|---|
|JSON conforme|1|7|7|
|Trois valeurs exactes|0|5|5|
|Catégorie|1|6|6|
|Priorité|1|6|6|
|Booléen|0|6|6|

Le décodage est glouton et limité à 48 tokens. Les sorties non analysables reçoivent zéro pour les trois champs. Les métriques combinent donc la conformité et la classification. Deux erreurs de tâche subsistent. Un ensemble plus grand est nécessaire pour conclure sur la généralisation.

## Reproduction

Le dépôt contient uniquement le code et des métriques agrégées. Pour un clonage neuf, commencer par l’étape 2 puis exécuter le contrôle de l’étape 1. Les étapes 1 et 3 peuvent aussi utiliser les résultats transmis séparément sur Classroom.

Utiliser Python 3.12 dans un environnement virtuel et lancer les commandes dans le répertoire extrait. Conserver une copie des résultats avant de relancer l’entraînement, qui réécrit les fichiers du dossier resultats. Installer la version de PyTorch adaptée à la machine. Prévoir environ 7 Go de stockage pour les deux modèles en plus des dépendances et du cache.

1. Pour vérifier les mesures de l’archive fournie, exécuter `python controle.py` avec la seule bibliothèque standard.
2. Pour reproduire l’expérience, placer train.jsonl et val.jsonl du cours à côté du script, puis exécuter `python -m pip install -r requirements.txt` et `python entrainer.py`. TP_DATA accepte un autre répertoire de données. QWEN_SOURCE accepte le dossier local du modèle de base.
3. Pour fusionner directement l’adaptateur fourni, installer les dépendances et exécuter `python fusionner.py`. Le modèle est écrit dans resultats/fusion_locale. Choisir le même matériel et la même précision pour réduire les écarts d’arrondi.

L’expérience utilise un CPU en BF16, trois époques de six lots, un rang de 8 et les huit derniers blocs. Les sorties complètes sont stockées dans les JSON de resultats. Le dossier resultats est exclu du suivi Git, ainsi que les exemples de cours et les poids.
