# Moteur de Tarification Actuarielle & Machine Learning (Assurance Auto)

## Contexte du Projet
Ce projet a été réalisé dans le cadre de ma formation d'ingénieur à **Télécom SudParis** afin d'explorer l'intersection entre l'actuariat traditionnel (Non-Vie) et la Data Science moderne. L'objectif est de concevoir un modèle de prédiction de la fréquence des sinistres en assurance automobile en comparant l'approche statistique classique et les algorithmes d'apprentissage supervisé de pointe.

---

## Jeu de Données : freMTPL2freq
Le projet s'appuie sur le dataset de référence en actuariat français : **freMTPL2freq** (disponible sur Kaggle). Il contient **678 013 contrats** d'assurance responsabilité civile automobile observés sur une année.

### Caractéristiques principales :
* `ClaimNb` : Nombre de sinistres déclarés pendant la période d'exposition (Variable cible).
* `Exposure` : Durée d'exposition du contrat en année (comprise entre 0 et 1).
* `DrivAge` : Âge du conducteur.
* `VehAge` : Âge du véhicule.
* `VehPower` : Puissance fiscale du véhicule.
* `Density` : Densité de population de la commune de l'assuré.
* `VehGas` : Type de carburant (Diesel / Essence).

---

## Pipeline de Traitement des Données

### 1. Analyse Exploratoire & Nettoyage (Data Cleaning)
L'inspection initiale via une analyse descriptive fine a révélé plusieurs anomalies structurelles majeures inhérentes aux bases de données réelles, que j'ai nettoyées afin d'éviter tout phénomène de biais ou de sur-apprentissage (*overfitting*) :
* **Exposition (`Exposure`)** : Plafonnée à `1.0` (la durée maximale d'observation d'un contrat par an) et planchée à `0.01` pour stabiliser les calculs.
* **Nombre de sinistres (`ClaimNb`)** : Plafonné à `4` pour lisser l'impact des flottes d'entreprises ou des valeurs extrêmes non représentatives d'un profil de particulier.
* **Âges (`DrivAge` & `VehAge`)** : Élagage des valeurs aberrantes (centenaires) en fixant un plafond à 90 ans pour les conducteurs et 25 ans pour les véhicules.

### 2. Feature Engineering & Préparation Mathématique
* **Distribution asymétrique** : Application d'une transformation logarithmique sur la variable `Density` (`LogDensity`) pour normaliser sa distribution géométrique très étalée.
* **Variables Catégorielles** : Encodage binaire via `OneHotEncoder` de la variable `VehGas` avec suppression de la première modalité (`drop='first'`) pour éviter la multicolinéarité dans le modèle linéaire.
* **Gestion du temps d'exposition (Offset)** : Pour le modèle statistique, introduction de la variable `LogExposure` en tant qu'**Offset** (terme constant sans coefficient) afin de modéliser une fréquence annuelle stricte tout en ajustant le risque au prorata du temps passé par l'assuré au sein du portefeuille.

---

## Modélisation & Confrontation

Le projet confronte deux paradigmes mathématiques sur un échantillon de test rigoureusement isolé (80% entraînement / 20% test) :

1.  **L'approche Actuarielle Traditionnelle : GLM de Poisson**
    * Modèle Linéaire Généralisé (GLM) avec une loi de Poisson et une fonction de lien logarithmique.
    * Outil utilisé : `statsmodels`.
2.  **L'approche Data Science Moderne : Gradient Boosting (GBM)**
    * Algorithme d'arbres de décision itératifs optimisé pour les lois de Poisson (`HistGradientBoostingRegressor`).
    * Outil utilisé : `scikit-learn` (en utilisant l'exposition brute comme `sample_weight`).

---

## Résultats & Analyse Comparative

L'évaluation des modèles est réalisée sur le jeu de test via la métrique de référence du secteur : la **Déviance de Poisson Moyenne** (une valeur plus faible indique une meilleure adéquation au risque réel).

| Modèle | Déviance de Poisson (sur Test) | Statut réglementaire | Explicabilité |
| :--- | :--- | :--- | :--- |
| **GLM Poisson (Traditionnel)** | `0.66803` | Conforme ACPR | Élevée (Coefficients directs) |
| **Gradient Boosting (Machine Learning)** | `0.59964` | Complexe à valider | Boîte noire (Interactions complexes) |

### Gain de Performance de l'IA : +10.24 %

### Interprétations Métier (Analyse Actuarielle) :
* **Significativité des variables** : Toutes les variables sélectionnées ont montré une p-value statistiquement hautement significative ($P > |z| = 0.000$).
* **Le paradoxe du carburant (`VehGas_Regular`)** : Le GLM a mis en évidence un coefficient positif de `+0.0881` pour les véhicules essence (soit un risque +9% supérieur au Diesel). Cela s'explique par l'usage urbain intense des citadines essence (générant de la fréquence de petits sinistres), tandis que les Diesel effectuent de longs trajets routiers ou autoroutiers, statistiquement beaucoup plus sûrs.
* **Arbitrage Interpretability vs. Performance** : Le gain massif de **10.24%** du Gradient Boosting s'explique par sa capacité à capturer nativement les interactions non-linéaires (ex: l'effet multiplicateur d'un jeune conducteur dans un véhicule à forte puissance). En production, un actuaire moderne utilisera le GBM comme estimateur de référence pour détecter les segments mal tarifés par le GLM traditionnel.

---

## Comment exécuter le projet

### 1. Prérequis et Installation
Clonez le dépôt sur votre machine locale, puis installez les bibliothèques requises pour l'analyse de données et le Machine Learning :

```bash
git clone https://github.com/VOTRE_USERNAME/auto-insurance-pricing-engine.git
cd auto-insurance-pricing-engine
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels
```

### 2. Récupération des Données (Étape requise)
Pour respecter les bonnes pratiques de versionnement (Git) et éviter de surcharger le dépôt, le jeu de données initial n'est pas inclus. Vous devez le télécharger manuellement avant de lancer le script.

1. Créez un dossier nommé `data` à la racine du projet.
2. Téléchargez le dataset de référence **freMTPL2freq** (format CSV) via [OpenML](https://www.openml.org/) ou [Kaggle](https://www.kaggle.com/).
3. Placez le fichier téléchargé directement dans le dossier `data/` en le nommant `freMTPL2freq.csv`.

Votre arborescence locale doit ressembler à ceci :
```text
auto-insurance-pricing-engine/
├── data/
│   └── freMTPL2freq.csv
├── main.py
└── README.md
```

### 3. Lancement de l'Analyse
Une fois les données en place, exécutez le script principal. Celui-ci se chargera d'effectuer le nettoyage, d'afficher les graphiques exploratoires, puis d'entraîner et de comparer les modèles (GLM vs GBM).

```bash
python main.py
```
