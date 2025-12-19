# Compte-rendu : Optimisation d'hyperparamètres YOLOv8 avec Optuna

Ce document résume les travaux effectués pour l'optimisation des hyperparamètres d'un modèle YOLOv8 tiny sur le dataset Tiny Person (COCO128).

## 🚀 Travaux réalisés

1.  **Configuration de l'environnement** : Mise en place d'un environnement virtuel Python et gestion stricte de l'espace disque (libération de ~6 Go).
2.  **Infrastructure MLOps** : Déploiement de MLflow, MySQL et ZenML via Docker Compose pour le suivi des expériences.
3.  **Expérience Baseline** : Entraînement initial pour valider la chaîne de tracking.
4.  **Recherche par Grille (Grid Search)** : Test de 4 combinaisons d'époques (3, 5) et de tailles d'images (320, 416).
5.  **Optimisation Optuna** : Étude de 5 essais (trials) pour maximiser le mAP50 en explorant l'espace des hyperparamètres de manière bayésienne.

## 📊 Résultats de l'étude Optuna

L'étude `cv_yolo_tiny_optuna` a permis d'identifier une configuration optimale.

| Paramètre | Valeur Optimale |
| :--- | :--- |
| **Époques** | 4 |
| **imgsz** | 320 |
| **Meilleur mAP50** | **0.2960** |

### Comparaison des Trials (Extraits)

- **Trial 0** : epochs=4, imgsz=320 -> mAP50=0.2960 (Meilleur)
- **Trial 1** : epochs=2, imgsz=416 -> mAP50=0.2621
- **Trial 4** : epochs=3, imgsz=416 -> mAP50=0.2918

## 🔍 Validation Technique

- **Tracking MLflow** : Tous les runs (baseline, grille, optuna) sont visibles dans l'interface MLflow sur le port 5000.
- **Robustesse** : Désactivation des graphiques locaux (`plots=False`) pour éviter les erreurs de mémoire/affichage sur l'hôte.
- **Dataset** : Utilisation du script `make_tiny_person_from_coco128.py` pour générer les données d'entraînement.

## 📁 Localisation des Artefacts

- **Modèles entraînés** : `runs/train/optuna_yolo_fix_trial0_e4_img320/weights/best.pt`
- **Logs MLflow** : Accessibles via le conteneur Docker `mlflow`.
