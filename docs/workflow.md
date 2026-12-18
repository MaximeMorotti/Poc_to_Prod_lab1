# Workflow cible : du POC au projet

Statut : **brouillon, à valider avant l'implémentation**. Les termes en anglais sont définis dans
[CONTEXT.md](../CONTEXT.md).

## Vue d'ensemble

```mermaid
flowchart TB
    Author([Author])
    Admin([Administrator])

    subgraph Render["Render, plan gratuit : sert, n'entraîne jamais"]
        Caddy[Caddy, port public unique]
        UI[Streamlit<br/>boutons uniquement]
        API[FastAPI<br/>routes publiques et routes admin]
        RAM[(Un seul modèle<br/>en mémoire à la fois)]
    end

    subgraph GitHub["GitHub"]
        OAuth[Connexion GitHub<br/>et liste blanche]
        Actions[GitHub Actions<br/>données, entraînement, évaluation]
        Releases[(Releases<br/>une par Model Version)]
        Registry[(Registre<br/>Published Versions et fréquence)]
    end

    Source[(Source de Posts<br/>CSV aujourd'hui, API après accord)]

    Author -->|choisit un modèle, lit ses stats| Caddy
    Admin -->|se connecte, entraîne, publie| Caddy
    Caddy --> UI
    Caddy --> API
    UI --> API
    API <--> RAM
    API -->|vérifie l'identité| OAuth
    API -->|lance un entraînement| Actions
    API -->|lit, modifie| Registry
    API -->|télécharge la Published Version| Releases
    Source --> Actions
    Actions -->|lit la fréquence| Registry
    Actions -->|dépose un Candidate| Releases
```

## Cycle de vie d'un modèle

```mermaid
flowchart LR
    T1[Bouton de l'admin] --> D
    T2[Planification<br/>hebdo ou mensuelle] --> D
    D[Collecter et<br/>préparer les Posts] --> C[Entraîner le<br/>Classic Model]
    D --> B[Entraîner le<br/>BERT Model léger]
    C --> E[Évaluer sur test]
    B --> E
    E --> R[Candidate et<br/>rapport de résultats]
    R --> Q{L'admin publie ?}
    Q -->|non| X[Reste Candidate]
    Q -->|oui| P[Published Version]
    P --> L[L'app la charge<br/>sans redéploiement]
    L -->|problème| K[Retour à la<br/>version précédente]
    K --> L
```

## Ce que voit l'Author

```mermaid
sequenceDiagram
    actor A as Author
    participant UI as Streamlit
    participant API as FastAPI
    participant M as Mémoire
    A->>UI: ouvre la page de test
    UI->>API: GET modèles publiés
    API-->>UI: précision, Coverage, date de chaque modèle
    A->>UI: choisit un modèle et saisit un Title
    UI->>API: demande une Tag Suggestion
    alt modèle déjà en mémoire
        API->>M: calcule les scores
    else autre modèle en mémoire
        API->>M: libère l'ancien, charge le nouveau
    end
    API-->>UI: Tag Suggestion
```

Les statistiques viennent du rapport écrit à l'entraînement : les afficher ne charge aucun modèle.

## Accès

| Action | Author (sans compte) | Administrator |
| --- | :---: | :---: |
| Obtenir une Tag Suggestion (nombre de requêtes limité) | oui | oui |
| Voir les statistiques et les rapports d'entraînement | oui | oui |
| Télécharger une Published Version | oui | oui |
| Lancer un entraînement | non | oui |
| Publier une version, revenir à la précédente | non | oui |
| Choisir la fréquence d'entraînement | non | oui |

L'API contrôle chaque route admin. Cacher un bouton dans Streamlit n'est pas une protection.

## Décisions prises

1. La source de Posts est interchangeable. L'API Stack Exchange n'est activée qu'après vérification
   des conditions d'utilisation, et accord écrit si nécessaire.
2. Budget de 0 € : Render sert les modèles, GitHub Actions les entraîne.
3. Seul l'Administrator se connecte, avec son compte GitHub et une liste blanche.
4. Le Classic Model et le BERT Model léger sont tous deux proposés et téléchargeables. L'Author
   choisit, statistiques à l'appui. Un seul est en mémoire à la fois.
5. Aucune publication automatique : l'Administrator publie chaque version.

## Propositions à valider

- **Registre :** un fichier JSON dans GitHub, car le disque de Render est effacé à chaque redémarrage.
  Il contient la Published Version de chaque modèle, son empreinte SHA-256 et la fréquence.
- **Intégrité :** l'app vérifie l'empreinte avant de charger un modèle, car ouvrir un fichier
  `joblib` peut exécuter du code.
- **Modèle sous le Precision Target :** publiable, mais signalé comme expérimental et jamais
  proposé par défaut.

## Étapes d'implémentation

```mermaid
flowchart LR
    E1[1. Sécurité<br/>et mémoire, issue 12] --> E2[2. Registre et<br/>versions de modèles]
    E2 --> E3[3. BERT Model<br/>léger en ONNX]
    E2 --> E4[4. CI<br/>d'entraînement]
    E1 --> E5[5. Panel admin]
    E4 --> E5
    E4 --> E6[6. Connecteur<br/>API Stack Exchange]
```

| Étape | Terminée quand |
| --- | --- |
| 1 | Sans connexion, toute route admin est refusée ; l'app reste sous 512 Mo |
| 2 | Une nouvelle version est servie sans modifier le code ni redéployer |
| 3 | Les deux modèles répondent tour à tour sous 512 Mo, sans torch dans l'image |
| 4 | Un lancement produit un Candidate et son rapport pour chaque modèle |
| 5 | Entraîner, publier, revenir en arrière et changer la fréquence se font par boutons |
| 6 | Le connecteur est testé sur des réponses simulées, et désactivé par défaut |
