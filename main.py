"""
Moteur de Tarification Actuarielle & Machine Learning
Comparaison GLM Poisson vs HistGradientBoosting
Auteur : Clément TURPIN - Télécom SudParis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_poisson_deviance

def load_and_explore_data(filepath):
    """Charge les données et affiche les statistiques exploratoires de base."""
    print("--- CHARGEMENT ET EXPLORATION DES DONNÉES ---")
    df = pd.read_csv(filepath)
    
    print("Aperçu des données :")
    print(df.head())
    print(f"\nDimensions du dataset : {df.shape}\n")
    print(df.info())
    print("\nStatistiques descriptives brutes :")
    print(df.describe())
    
    return df

def clean_data(df):
    """Nettoie les données brutes (Plafonnement des valeurs aberrantes)."""
    print("\n--- NETTOYAGE DES DONNÉES ---")
    df_clean = df.copy()
    
    df_clean['Exposure'] = df_clean['Exposure'].clip(lower=0.01, upper=1.0)
    df_clean['ClaimNb'] = df_clean['ClaimNb'].clip(upper=4)
    df_clean['VehAge'] = df_clean['VehAge'].clip(upper=25)
    df_clean['DrivAge'] = df_clean['DrivAge'].clip(lower=18, upper=90)
    
    print("Statistiques APRÈS nettoyage :")
    print(df_clean[['ClaimNb', 'Exposure', 'VehAge', 'DrivAge']].describe())
    
    print("\nRépartition des sinistres (%) :")
    print(df_clean['ClaimNb'].value_counts(normalize=True) * 100)
    print("\nStatistiques de l'exposition :")
    print(df_clean['Exposure'].describe())
    
    return df_clean

def plot_cleaned_data(df_clean):
    """Génère les graphiques d'analyse de la population."""
    print("\n--- GÉNÉRATION DES GRAPHIQUES ---")
    sns.set_theme(style="whitegrid")
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Analyse Exploratoire des Variables Nettoyées (Portefeuille Auto)", fontsize=16, fontweight='bold')
    
    # 1. Distribution du nombre de sinistres
    sns.countplot(data=df_clean, x='ClaimNb', ax=axes[0, 0], hue='ClaimNb', palette="viridis", legend=False)
    axes[0, 0].set_title("Distribution du Nombre de Sinistres (ClaimNb)")
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_ylabel("Nombre de contrats (Log)")
    
    # 2. Distribution de l'exposition
    sns.histplot(data=df_clean, x='Exposure', bins=30, kde=False, ax=axes[0, 1], color="coral")
    axes[0, 1].set_title("Distribution de l'Exposition en années (Exposure)")
    axes[0, 1].set_ylabel("Nombre de contrats")
    
    # 3. Âge du conducteur
    sns.histplot(data=df_clean, x='DrivAge', bins=20, kde=True, ax=axes[1, 0], color="skyblue")
    axes[1, 0].set_title("Démographie : Âge des Conducteurs (DrivAge)")
    axes[1, 0].set_ylabel("Nombre de contrats")
    
    # 4. Âge du véhicule
    sns.histplot(data=df_clean, x='VehAge', bins=20, kde=True, ax=axes[1, 1], color="mediumseagreen")
    axes[1, 1].set_title("Parc Automobile : Âge des Véhicules (VehAge)")
    axes[1, 1].set_ylabel("Nombre de contrats")
    
    plt.tight_layout()
    plt.show()

def prepare_features(df_clean):
    """Génère les variables mathématiques (Feature Engineering)."""
    print("\n--- PRÉPARATION DES VARIABLES ---")
    df_ml = df_clean.copy()
    
    # Transformations mathématiques
    df_ml['LogDensity'] = np.log(df_ml['Density'])
    df_ml['LogExposure'] = np.log(df_ml['Exposure'])
    
    # Encodage de la variable catégorielle VehGas
    encoder = OneHotEncoder(drop='first', sparse_output=False) 
    gas_encoded = encoder.fit_transform(df_ml[['VehGas']])
    df_ml['VehGas_Regular'] = gas_encoded
    
    # Sélection des features
    features = ['DrivAge', 'VehAge', 'VehPower', 'LogDensity', 'VehGas_Regular']
    X = df_ml[features]
    y = df_ml['ClaimNb']
    offset = df_ml['LogExposure']
    
    return X, y, offset, df_ml['Exposure']

def train_and_evaluate_models(X, y, offset, exposure):
    """Entraîne et évalue les modèles GLM et GBM."""
    print("\n--- ENTRAÎNEMENT ET ÉVALUATION DES MODÈLES ---")
    
    # Séparation Entraînement / Test
    X_train, X_test, y_train, y_test, offset_train, offset_test, exp_train, exp_test = train_test_split(
        X, y, offset, exposure, test_size=0.2, random_state=42
    )
    
    print(f"Structure de la matrice d'entraînement : {X_train.shape}")
    print(f"Nombre de sinistres dans l'entraînement : {y_train.sum()}")
    
    # --- 1. MODÈLE GLM (Statsmodels) ---
    print("\nEntraînement du modèle GLM...")
    X_train_sm = sm.add_constant(X_train)
    X_test_sm = sm.add_constant(X_test)
    
    poisson_model = sm.GLM(
        y_train, 
        X_train_sm, 
        family=sm.families.Poisson(), 
        offset=offset_train
    )
    poisson_results = poisson_model.fit()
    print(poisson_results.summary())
    
    # --- 2. MODÈLE GBM (Scikit-Learn) ---
    print("\nEntraînement du modèle GBM...")
    y_train_freq = y_train / exp_train
    y_test_freq = y_test / exp_test
    
    gbm_model = HistGradientBoostingRegressor(loss='poisson', max_iter=100, random_state=42)
    gbm_model.fit(X_train, y_train_freq, sample_weight=exp_train)
    
    # --- 3. PRÉDICTIONS ET ÉVALUATION ---
    y_pred_glm_count = poisson_results.predict(X_test_sm)
    y_pred_glm_freq = y_pred_glm_count / exp_test
    
    y_pred_gbm_freq = gbm_model.predict(X_test)
    
    deviance_glm = mean_poisson_deviance(y_test_freq, y_pred_glm_freq, sample_weight=exp_test)
    deviance_gbm = mean_poisson_deviance(y_test_freq, y_pred_gbm_freq, sample_weight=exp_test)
    
    print("\n" + "="*40)
    print("--- COMPARAISON DES MODÈLES ---")
    print("="*40)
    print(f"Déviance Poisson sur Test - Modèle GLM (Statistique) : {deviance_glm:.5f}")
    print(f"Déviance Poisson sur Test - Modèle GBM (Machine Learning) : {deviance_gbm:.5f}")
    
    gain = (deviance_glm - deviance_gbm) / deviance_glm * 100
    print(f"Gain de performance de l'IA par rapport au modèle traditionnel : {gain:.2f}%")
    print("="*40)

# ==========================================
# POINT D'ENTRÉE DU SCRIPT
# ==========================================
if __name__ == "__main__":
    # Chemin mis à jour selon ta modification
    FILE_PATH = "./data/freMTPL2freq.csv"
    
    try:
        # 1. Chargement
        dataset = load_and_explore_data(FILE_PATH)
        
        # 2. Nettoyage
        dataset_clean = clean_data(dataset)
        
        # 3. Visualisation (met en pause le script jusqu'à la fermeture de la fenêtre)
        plot_cleaned_data(dataset_clean)
        
        # 4. Préparation
        X_features, y_target, offset_log, exposures = prepare_features(dataset_clean)
        
        # 5. Modélisation
        train_and_evaluate_models(X_features, y_target, offset_log, exposures)
        
    except FileNotFoundError:
        print(f"\n[ERREUR] Le fichier {FILE_PATH} est introuvable.")
        print("Vérifie que ton terminal est ouvert dans le bon dossier parent.")