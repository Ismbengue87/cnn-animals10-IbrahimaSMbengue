# CNN de zéro vs transfert d’apprentissage \- Animals-10

## Objectif

Classer les images d’Animals-10 en 10 classes et comparer un CNN entraîné de zéro (famille A) à un ResNet-18 préentraîné sur ImageNet (famille B), avec deux optimiseurs par famille (SGD avec momentum et Adam).

## Données

- Source : [Animals-10, Alessio Corrado (Kaggle)](https://www.kaggle.com/datasets/alessiocorrado99/animals10)  
- Version Kaggle : dernière version disponible le 22 décembre 2026 (copie fournie par le cache Colab de KaggleHub, /kaggle/input/animals10) \- date de téléchargement : 22 décembre 2026  
- Organisation attendue : `raw-img/<classe_italienne>/*.jpeg` (10 dossiers)  
- Total : 26179 images ; exclusions documentées : 0 (voir `artifacts/exclusions.csv`)  
- `class_to_idx` : `artifacts/class_to_idx.json`  
- Les images ne sont pas versionnées (voir `.gitignore`).

**Téléchargement** : sur Colab, la cellule « Option B » télécharge le corpus avec KaggleHub. En local, téléchargez l’archive Kaggle et placez `raw-img` dans `data/animals10/`.

## Environnement

- Python 3.13.18, PyTorch 2.14.1+cu130, Torchvision 0.29.1+cu130  
- Matériel utilisé : Tesla T4  
- Dépendances : `requirements.txt`

## Protocole

- Graine : 42 (Python, NumPy, PyTorch, générateur du DataLoader)  
- Split stratifié 70 / 15 / 15 : `artifacts/split.csv` (identique pour toutes les expériences)  
- Prétraitement validation/test : Resize(256), CenterCrop(224), ToTensor, Normalize(ImageNet)  
- Augmentation (train uniquement) : RandomResizedCrop(224, scale 0,8–1,0), RandomHorizontalFlip, RandomRotation(10), ColorJitter(0,2 ; 0,2 ; 0,2)  
- Budget commun : batch 32, au plus 12 époques, arrêt anticipé après 4 époques sans amélioration, ReduceLROnPlateau (facteur 0,5, patience 2\)  
- Perte : CrossEntropyLoss (10 logits, sans Softmax dans le modèle)  
- Sélection : meilleur F1 macro de validation (checkpoint par expérience, puis une expérience par famille) ; test final unique sur les deux modèles retenus.

## Modèles

- **A \- CNN de zéro** : 4 blocs \[Conv3×3-BN-ReLU ×2, MaxPool\], 32-\>64-\>128-\>256 filtres, AdaptiveAvgPool, Dropout 0,5, Linear 256-\>10, initialisation Kaiming.  
- **B \- Transfert** : ResNet-18, poids `ResNet18_Weights.IMAGENET1K_V1`, couches entraînées : `layer4` \+ tête (Dropout 0,2, Linear 512-\>10) ; BatchNorm gelées en mode eval.

## Lancer les expériences

1. Ouvrir `notebook.ipynb` dans Colab, choisir un GPU.  
2. Adapter `PROJECT_NAME` (cellule Colab) ; garder `QUICK_MODE = False`.  
3. Exécuter toutes les cellules dans l’ordre. Les expériences A1, A2, B1, B2 ont chacune leur cellule ; résultats dans `results/`, checkpoints dans `checkpoints/` (non versionnés : ils se régénèrent en relançant les cellules).  
4. Rechargement / évaluation : fonction `load_checkpoint` puis section D7.

## Résultats \- expériences (validation)

| Exp. | Famille | Optimiseur | lr | weight decay | Poids | Paramètres entraînables | Époques réalisées | Meilleure époque | F1 macro val | Durée (min) | Matériel |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| A1 | cnn | sgd | 0.01 | 0.0005 | aléatoire | 1175786 | 12 | 11 | 0.6447 | 30.6 | Tesla T4 |
| A2 | cnn | adam | 0.001 | 0.0001 | aléatoire | 1175786 | 12 | 12 | 0.6598 | 31.0 | Tesla T4 |
| B1 | transfer | sgd | 0.01 | 0.0001 | ResNet18\_Weights.IMAGENET1K\_V1 | 8398858 | 11 | 7 | 0.9681 | 22.5 | Tesla T4 |
| B2 | transfer | adam | 0.0003 | 0.0001 | ResNet18\_Weights.IMAGENET1K\_V1 | 8398858 | 12 | 12 | 0.9706 | 25.0 | Tesla T4 |

## Résultats \- test final (modèles retenus)

| Modèle | Famille | Époque | F1 macro val | test loss | test acc | test precision | test recall | test f1 |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| A2 | cnn | 12 | 0.6598 | 0.9528 | 0.6972 | 0.772 | 0.6282 | 0.6635 |
| B2 | transfer | 12 | 0.9706 | 0.146 | 0.9672 | 0.9664 | 0.9617 | 0.9638 |

Figures : results/courbes\_apprentissage.png, results/\*\_confusion.png, results/\*\_erreurs.png.

## Analyse

**Convergence.** *Observation :* le transfert converge beaucoup plus vite. Dès la 1re époque, B1 et B2 atteignent un F1 macro de validation de 0,951 et 0,950, alors que le CNN de zéro part de 0,22 (A1) et 0,24 (A2). Après 12 époques, le CNN n’atteint que 0,645 (A1) et 0,660 (A2), et il progresse encore : la meilleure époque est la 11e ou la 12e, la dernière autorisée. *Hypothèse :* les filtres appris sur ImageNet reconnaissent déjà textures, pelages et formes d’animaux ; le CNN de zéro doit tout apprendre et le budget de 12 époques est trop court pour lui (sous-apprentissage).

**Surapprentissage et classes difficiles.** *Observation :* pour le CNN, l’écart final train/validation est faible (F1 0,71 contre 0,66 pour A2) : il ne surapprend pas, il n’a pas fini d’apprendre ; sa courbe de validation est très irrégulière (A1 chute à 0,34 à l’époque 7). Pour le transfert, le train atteint 0,996 contre 0,97 en validation, et la loss de validation remonte légèrement après son minimum (0,123 à l’époque 3 pour B1, puis 0,13 à 0,15) : léger surapprentissage, contenu par l’arrêt anticipé et le scheduler. Au test, A2 est très biaisé vers la classe majoritaire : « Chien » a un rappel de 0,93 mais une précision de 0,51 ; 44 % des chats, 38 % des écureuils et 30 % des moutons sont pris pour des chiens. Ses classes les plus faibles sont Mouton (F1 0,46), Écureuil (0,56) et Vache (0,57). Pour B2, toutes les classes dépassent 0,93 de F1 ; les plus faibles sont Vache (0,932) et Mouton (0,934), et la confusion la plus fréquente est Papillon \-\> Araignée (12 images sur 317). *Hypothèse :* ressemblance visuelle (quadrupèdes dans un pré, petits insectes sur des fleurs) et quelques étiquettes douteuses.

**Optimiseur et coût.** *Observation :* Adam fait un peu mieux que SGD dans les deux familles : 0,660 contre 0,645 pour le CNN, 0,971 contre 0,968 pour le transfert. Avec une seule graine, ces écarts (1,5 et 0,3 point) sont trop petits pour conclure qu’un optimiseur est meilleur. Chaque baisse du learning rate par le scheduler a été suivie d’un gain (B2 : 0,946 \-\> 0,966 à l’époque 7 quand le lr passe de 3e-4 à 1,5e-4). Le transfert est aussi moins cher : environ 2 min par époque contre 2 min 30 pour le CNN, et 22 à 25 min au total contre 31 min, alors qu’il entraîne 8,4 millions de paramètres contre 1,2 million. *Hypothèse :* les couches gelées ne calculent pas de gradient, et le CNN applique ses premières convolutions sur l’image entière en 224 × 224\. *Conclusion :* le transfert d’apprentissage gagne sur tous les plans : performance (+30 points de F1 au test), vitesse de convergence et coût.

**Écart validation / test.** A2 : 0,660 en validation, 0,663 au test ; B2 : 0,971 en validation, 0,964 au test. Les écarts (moins d’un point) montrent que le choix sur la validation n’a pas trop « collé » à la validation. Le léger recul de B2 est attendu : on a choisi la meilleure époque sur la validation, ce qui la rend un peu optimiste.

**Limites.** Une seule graine (42) ; 12 époques maximum, insuffisantes pour le CNN ; une seule recherche de learning rate par expérience ; étiquettes parfois bruitées dans Animals-10 ; quasi-doublons non détectés.

**Améliorations réalistes.** Entraîner le CNN plus longtemps (30 à 50 époques) ou sur des images plus petites ; pondérer la perte par classe pour corriger le biais vers « Chien » ; dégeler toute la base ResNet (`TRAINABLE = 'all'`) avec un petit learning rate ; essayer EfficientNet-B0 ; répéter avec 3 graines ; vérifier les images mal étiquetées repérées en D8.

## Limites et pistes d’amélioration

Une seule graine ; durée d’entraînement limitée ; étiquettes parfois bruitées dans Animals-10. Pistes : plusieurs graines, pondération des classes, fine-tuning complet, autre architecture (EfficientNet-B0).

## Vidéo

Lien : https://drive.google.com/file/d/1HVhJHbppU94WfMKOzyIhf1mzcF_fxQdk/view?usp=sharing