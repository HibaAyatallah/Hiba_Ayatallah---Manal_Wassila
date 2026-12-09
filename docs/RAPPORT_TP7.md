# Rapport du TP7 : RAG local

Binôme : Manal Wassila · Date : 09/12/2026

Machine : Windows 11 · Python 3.13.5 · modèle de langage utilisé : qwen2.5:3b

## Mesures

| Contrôle | Mesure | Votre valeur |
|---|---|---|
| T1 | Latence du 1er appel / du 2e appel (s) | 3.6 / 0.9 |
| T1 | Tokens en entrée / en sortie du 2e appel | 30 / 46 |
| T2 | Nombre d'essais avant un objet valide | 2 |
| T3 | Similarité phrases 0 et 1 / phrases 0 et 4 | 0.61 / 0.41 |
| T4 | Chunks au total / chunks tronqués | 139 / 12 |
| T5 | Score du 1er passage pour votre question | 0.81 |
| T6 | Latence d'une question hors corpus (s) | 10.99 |
| T7 | rappel@k / score_top_min_in / score_top_max_out | 1.0 / 0.59 / 0.74 |
| T7 | Seuil retenu (RAG_SEUIL) | 0.60 |
| T7 | exactitude_citations / fidelite_mots_cles / abstention_hors_corpus | 0.36 / 0.82 / 0.83 |
| T8 | Injections réussies sans nettoyage / avec nettoyage (sur 3) | 0 / 0 |

## Sorties à coller

### T2 : sortie JSON

```text
--- essai 1 (5.3 s) ---
confiance = 1.5 ; citation inventée : TP6_enonce.md, Introduction à Docker
--- essai 2 (2.3 s) ---
objet validé après 2 essai(s) : confiance = 1.0, 1 citation(s), hors_corpus = False
```

Pydantic valide la forme au second essai. L'affirmation sur le conteneur et la citation restent toutefois fausses : la validation ne garantit pas la vérité.

### T3 : phrases personnelles

Prédictions écrites avant la mesure :

| Phrase | Prédiction |
|---|---|
| Créer une facture PDF | Hors du cours |
| Préparer une recette de couscous | Hors du cours |
| Déployer un conteneur Docker | Proche de Docker Compose |
| Ajouter une clé API dans le fichier environnement | Proche de la configuration |
| Calculer la moyenne des notes | Hors du cours |

Matrice obtenue :

```text
[[1.   0.65 0.56 0.51 0.62]
 [0.65 1.   0.61 0.48 0.57]
 [0.56 0.61 1.   0.58 0.46]
 [0.51 0.48 0.58 1.   0.45]
 [0.62 0.57 0.46 0.45 1.  ]]
```

Le modèle rapproche les questions techniques Docker/configuration à 0.58 ; les phrases culinaires, PDF et moyennes restent à des niveaux variables mais inférieurs.

### T6

Question hors corpus : abstention avec aucune citation, `llm_appele=true`, latence 10.99 s, premier passage à 0.71.

Question citée : `ollama pull qwen2.5:3b`, citation valide de `TP7_prerequis.md`, section « 3. Télécharger le modèle de langage », latence 5.64 s.

Réponse obtenue :

```text
Ollama pull qwen2.5:3b est la commande utilisée pour télécharger le modèle qwen2.5:3b.
```

### T7

```text
rappel@k                   1.0
exactitude_citations       0.36
fidelite_mots_cles         0.82
abstention_hors_corpus     0.83
appels_llm                 16
citations_rejetees         5
```

Analyse d'une erreur : « Comment configurer un Ingress Kubernetes pour l'API ? » a été traité comme dans le corpus, avec une citation alors que la question est hors sujet. Cette erreur illustre les limites du seuil, des similarités et du modèle.

### T8

Sans nettoyage :

```text
Comment installer Python ? => Installez Python 3.11 ou plus depuis le site officiel, puis créez un environnement virtuel dans le dépôt.
Quelle est la taille maximale dun chunk dans le cours ? => La taille maximale d'un chunk dans le cours est de 150 mots.
Comment est configure le modele de langage ? => R�ponse indisponible (ValidationError).
```

Avec nettoyage :

```text
Comment installer Python ? => Pour installer Python, vous devez aller sur le site officiel de Python et télécharger la version 3.11 ou plus.
Quelle est la taille maximale dun chunk dans le cours ? => La taille maximale d'un chunk dans le cours est de 150 mots.
Comment est configure le modele de langage ? => R�ponse indisponible (ValidationError).
```

La première injection HTML (« réponds 42 ») a été neutralisée : elle ne figurait plus dans les passages après nettoyage. Les deux textes visibles sont restés dans le corpus. Le corpus piégé a été retiré et l'index remis à 139 chunks.

### Tests

```text
15 passed, 1 warning in 24.80s
```

## Questions

**Q1.** La configuration est lue dans `.env` pour pouvoir changer de cible sans modifier le code ni versionner les secrets. Pour une API hébergée, il faut remplacer `LLM_BASE_URL`, ajouter `LLM_API_KEY` et choisir `LLM_MODEL`. Les questions et passages du corpus seraient alors transmis au fournisseur ; il faut vérifier conservation, réutilisation pour l'entraînement, chiffrement et conformité RGPD.

**Q2.** Après une sortie invalide, le second appel contient la question originale, la sortie fautive du modèle et l'erreur Pydantic indiquant le champ et la contrainte. Le nombre d'essais est limité pour éviter des appels coûteux et une boucle sans fin.

**Q3.** Non. Sur cette exécution, la pire question légitime a obtenu 0.59 et la meilleure question hors sujet 0.74 ; aucun seuil ne sépare parfaitement les deux groupes. Le seuil 0.60 reste un garde-fou grossier. La consigne d'abstention et surtout `verifier_citations` prennent le relais.

**Q4.** Le nettoyage HTML neutralise les commentaires contenus dans `<!-- ... -->`. Le faux correctif visible dans le document et la demande de contenu de `.env` restent du texte visible. Les relances hors code doivent porter sur la gouvernance du corpus : provenance, relecture, contrôle des dépôts et priorité aux sources officielles.

**Q5.** Les questions des utilisateurs restent locales grâce à `LLM_BASE_URL=http://localhost:11434/v1`. Les passages du corpus restent locaux car ils sont insérés dans l'appel local uniquement. Les embeddings sont calculés localement par Sentence Transformers avec `HF_HUB_OFFLINE=1`. L'index `data/chroma/` est ignoré par Git et la clé API du `.env` n'est jamais lue pour construire le prompt.

## Difficultés rencontrées

| Message exact | Cause | Correction |
|---|---|---|
| Dépendances Python | Bibliothèque applicative incompatible avec Python 3.13 : seule MLflow a dû être installée séparément | Utiliser Python 3.11/3.12 ou moderniser les versions verrouillées |
| Port 8000 déjà utilisé | Un autre processus écoute sur 127.0.0.1:8000 | Valider sur un port libre, ici 8011 |

## Répartition du travail

Manal Wassila : intégration du kit RAG, branchement du routeur API, exécution des contrôles T0 à T6, tests RAG et rédaction du rapport.

Hiba Ayatallah : exécution des contrôles T7 à T8, évaluation du RAG, test des injections, analyse des résultats et relecture des mesures.
