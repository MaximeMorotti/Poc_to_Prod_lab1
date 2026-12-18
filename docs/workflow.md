# Workflow : du POC au projet

Statut : **implémenté, sauf la collecte automatique**, qui est décrite mais pas développée. Les termes en
anglais sont définis dans [CONTEXT.md](../CONTEXT.md), et le déploiement dans le
[README](../README.md#deploy-with-docker-render).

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

    Dataset[(Jeu de Posts versionné<br/>stockage privé, non implémenté)]

    CSV[(CSV du dépôt<br/>source actuelle)]
    StackAPI[API Stack Exchange<br/>source idéale, non implémentée]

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
    CSV --> Actions
    StackAPI -.->|nouveaux Posts| Actions
    Actions -.->|lit et enrichit| Dataset
    Actions -->|lit la fréquence,<br/>écrit la prochaine date| Registry
    Actions -->|dépose un Candidate| Releases
```

Traits pleins : workflow retenu. Pointillés : collecte automatique, décrite ci-dessous mais non
implémentée.

## Collecte hebdomadaire depuis Stack Overflow (idéal, non implémentée)

Une fois par semaine, un workflow GitHub Actions ajoute au jeu les Posts créés depuis la dernière collecte.
Il est séparé de l'entraînement, dont l'Administrator choisit la fréquence : un entraînement prend la
dernière version du jeu.

```mermaid
flowchart TB
    Start[Planification<br/>hebdomadaire] --> Cursor[Lire la date de<br/>la dernière collecte]
    Cursor --> Call[GET /questions, site stackoverflow<br/>une page de 100 Posts au plus]
    Call --> Ok{Réponse valide ?}
    Ok -->|erreur| Retry{Encore un essai ?}
    Retry -->|oui, après une pause| Call
    Retry -->|non| Stop[Arrêt et alerte<br/>jeu et date inchangés]
    Ok -->|oui| Keep[Garder post_id, Title, Tags,<br/>dates, lien et licence]
    Keep --> More{Autre page<br/>et quota restant ?}
    More -->|oui, en respectant backoff| Call
    More -->|non| Clean[Nettoyer : Titles vides ou en double,<br/>Tags génériques]
    Clean --> Merge[Fusionner par post_id :<br/>ajouter ou mettre à jour]
    Merge --> Check{Contrôles<br/>qualité passés ?}
    Check -->|non| Stop
    Check -->|oui| Save[(Nouvelle version<br/>du jeu de Posts)]
    Save --> Date[Avancer la date<br/>de collecte]
    Date --> Enough{Assez de<br/>nouveaux Posts ?}
    Enough -->|non| Wait[Attendre la<br/>prochaine collecte]
    Enough -->|oui| Train[Entraîner et évaluer :<br/>un Candidate par modèle]
```

- **Reprise sans perte :** la date de collecte n'avance qu'après l'enregistrement du jeu. Si le
  quota s'épuise en cours de route, elle s'arrête au dernier Post reçu (tri par date de création
  croissante). Un Post reçu deux fois est fusionné grâce à son `post_id`.
- **Délai avant collecte :** seuls les Posts de plus de 7 jours sont pris, le temps que la communauté
  corrige leurs Tags.
- **Contrôles qualité :** format attendu, nombre de Posts plausible, répartition des Tags proche de
  la version précédente.
- **Test stable :** un Post garde toujours le même split. Le découpage actuel retire tout au hasard
  quand le jeu grandit : un Post d'entraînement pourrait passer en test et fausser la comparaison
  entre Model Versions.
- **Traçabilité :** chaque Model Version note la version du jeu de Posts qui l'a entraînée.
- **Clé d'API :** gardée dans les secrets de GitHub Actions, jamais dans le code ni dans Render.

Les valeurs (7 jours, seuil de nouveaux Posts, écart accepté entre versions) sont à régler.

### Quota

Chiffres connus, **à confirmer dans la [documentation officielle](https://api.stackexchange.com/docs/throttle)
avant d'écrire le connecteur** : elle n'a pas pu être relue pour ce document.

| Limite | Valeur à confirmer | Conséquence |
| --- | --- | --- |
| Requêtes par jour | 300 sans clé, 10 000 avec une clé gratuite | Utiliser une clé : les machines de GitHub Actions partagent leurs adresses IP |
| Posts par page | 100 au plus | Au mieux 1 000 000 de Posts par jour avec une clé |
| `backoff` dans une réponse | Nombre de secondes à attendre | Attendre avant de rappeler la même méthode, sinon l'API refuse les requêtes |
| `quota_remaining` dans une réponse | Requêtes restantes | S'arrêter avant 0 ; la collecte suivante reprend à la date enregistrée |

Une collecte fixe aussi son propre maximum de requêtes, bien plus bas que le quota : une erreur de boucle ne
peut pas l'épuiser.

### Déduplication

1. **Par `post_id` :** un Post déjà connu est mis à jour (Title, Tags), jamais ajouté une seconde fois.
2. **Par Title,** sans tenir compte de la casse ni des espaces : seul le premier Post est gardé. C'est la règle
   actuelle de `scripts/prepare_data.py`. Elle est nécessaire, car les Posts du CSV actuel n'ont pas de vrai
   `post_id` : un Post reçu par l'API peut déjà y être.

### Stockage privé des Posts

Ce dépôt est public, ainsi que ses releases et les journaux de ses workflows. Les Posts collectés n'y sont donc
jamais déposés, ni affichés dans un journal, ni joints à une exécution.

- **Où :** un second dépôt GitHub, privé, avec une release par version du jeu et son empreinte SHA-256.
- **Accès :** un token limité à ce dépôt privé, dans les secrets de GitHub Actions. Render n'y a pas accès : l'app
  n'a pas besoin des Posts.
- **Contenu :** pour chaque Post, `post_id`, Title, Tags, dates, lien et licence.
- **Ce qui reste public :** les modèles. Le vocabulaire du Classic Model contient des mots et des groupes de
  mots des Titles ; la vérification ci-dessous doit donc porter aussi sur la publication des modèles.

### Conditions d'utilisation à vérifier avant activation

La collecte reste désactivée tant qu'un de ces points n'a pas de réponse écrite :

- [ ] Les [conditions de l'API](https://stackoverflow.com/legal/api-terms-of-use) et la
  [politique d'usage acceptable](https://stackoverflow.com/legal/acceptable-use-policy) permettent-elles
  d'entraîner un modèle de classification ? Des sources secondaires signalent des restrictions sur
  l'entraînement de modèles : **sans autorisation claire, demander un accord écrit à Stack Overflow**.
- [ ] Permettent-elles de conserver les Posts, et combien de temps ?
- [ ] Permettent-elles de publier un modèle entraîné sur ces Posts ?
- [ ] La [licence des Posts](https://stackoverflow.com/help/licensing) (CC BY-SA, dont la version dépend de la date)
  est-elle respectée : lien vers chaque Post, auteur, et partage dans les mêmes conditions si les données sont
  diffusées ? Si l'auteur est exigé, l'ajouter aux champs gardés.
- [ ] Que faire d'un Post supprimé sur Stack Overflow après sa collecte ?

La date de la vérification et sa conclusion sont à noter ici. Si la réponse est non, la source reste le CSV du
dépôt : rien d'autre ne change dans le workflow.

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
6. Registre : `registry.json`, seul sur la branche `registry`, car le disque de Render est effacé à
   chaque redémarrage. Il contient les Model Versions avec leur empreinte SHA-256 et leurs métriques, et
   la version publiée et la précédente de chaque modèle. Il contient aussi la fréquence
   d'entraînement et la date du prochain.
7. Intégrité : l'app vérifie l'empreinte avant de charger un modèle, car ouvrir un fichier `joblib`
   peut exécuter du code.
8. Modèle sous le Precision Target : publiable, mais signalé et seulement après une confirmation
   explicite, exigée aussi par l'API.
9. Planification : chaque jour, la CI lit le registre et n'entraîne que si la date prévue est atteinte.
   Changer la fréquence ne modifie donc pas la CI. GitHub désactive les planifications d'un dépôt public
   après 60 jours sans activité : la page admin signale alors une date dépassée, et le
   [README](../README.md#train-every-week-or-every-month) explique comment réactiver.

## Étapes d'implémentation

```mermaid
flowchart LR
    E1[1. Sécurité<br/>et mémoire, issue 12] --> E2[2. Registre et<br/>versions de modèles]
    E2 --> E3[3. BERT Model<br/>léger en NumPy]
    E2 --> E4[4. CI<br/>d'entraînement]
    E1 --> E5[5. Panel admin]
    E4 --> E5
    E4 -.-> E6[6. Connecteur API Stack Exchange<br/>hors périmètre]
```

| Étape | Terminée quand |
| --- | --- |
| 1 | Sans connexion, toute route admin est refusée ; l'app reste sous 512 Mo |
| 2 | Une nouvelle version est servie sans modifier le code ni redéployer |
| 3 | Les deux modèles répondent tour à tour sous 512 Mo, sans torch dans l'image |
| 4 | Un lancement produit un Candidate et son rapport pour chaque modèle |
| 5 | Entraîner, publier, revenir en arrière et changer la fréquence se font par boutons |
| 6 | Hors périmètre : le workflow idéal est documenté, le connecteur n'est pas développé |
