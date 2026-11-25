# Rapport TP5 - MLflow et DVC

## Trois essais

| n-gramme | F1 macro | Identifiant du run |
|---|---:|---|
| 1 | 0.8353 | c908c87cd57e4eb8a5e96d3c151b7c13 |
| 2 | 0.8353 | f3484af885dd42bfaf534cd68c8cbe72 |
| 3 | 0.8763 | baf8b1b418da4af4a3a594a9f78cf2a6 |

## Réponses aux questions

Un vocabulaire plus long n'est pas nécessairement meilleur : il crée des combinaisons plus rares, augmente la dispersion des paramètres et peut sur-spécialiser le modèle sur un petit jeu d'entraînement. Sur ce jeu réel, les tri-grammes ont toutefois obtenu le meilleur score.

**dvc.yaml** décrit les dépendances, sorties, paramètres et étapes reproductibles du pipeline complet. **MLproject** décrit un point d'entrée MLflow isolé pour lancer l'entraînement avec des paramètres. MLproject ne peut pas remplacer dvc.yaml, car il ne déclare ni le nettoyage, ni le découpage, ni l'ordre complet, ni la mise en cache sélective des étapes.

## Validation

Sortie ciblée des nouveaux tests :

```text
.......                                                                    [100%]
7 passed, 3 warnings
```

## Justification du seuil

Le seuil de promotion est fixé à `0.80` pour exiger une qualité macro supérieure à 80 % tout en autorisant une marge raisonnable sur ce jeu de démonstration. La meilleure F1 obtenue, `0.8763`, dépasse ce seuil. Un seuil à `0.95` provoque correctement un refus, car la qualité mesurée reste insuffisante pour cette exigence.
