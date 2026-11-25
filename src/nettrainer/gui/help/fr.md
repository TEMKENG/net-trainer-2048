# Utiliser 2048 Net Trainer

<a name="first-minute"></a>
## La première minute

À l'ouverture, l'onglet **Entraînement en direct** affiche le plateau 2048, le réseau de neurones et les quatre flèches de direction.

Appuyez sur **Démarrer** (`Espace`). Un professeur joue à 2048 et le réseau apprend en imitant ses décisions.

<a name="network-view"></a>
## Lire la vue du réseau

1. **Bleu** indique l'activité et la prédiction du réseau.
2. **Orange** met en évidence le chemin de décision jusqu'aux tuiles.
3. **Un anneau vert** marque le coup du professeur.
4. **Rouge** indique une erreur et la vague de correction.

Faites glisser pour pivoter, utilisez la molette pour zoomer, double-cliquez pour réinitialiser la caméra.

<a name="progress"></a>
## Suivre les progrès

**Progrès** affiche l'accord sur les 100 derniers coups, la perte, la courbe d'apprentissage et l'échelle des tuiles.

<a name="teacher"></a>
## Changer de professeur

Choisissez une heuristique (*Tenir le coin*, *Collecter des points*, *Faire de la place*, *Simulations aléatoires*), réglez l'anticipation (1–10 coups), ou passez à **Je joue** ou **Agent IA**.

<a name="human-play"></a>
## Jouer soi-même

Choisissez **Je joue** dans **Professeur**. Jouez avec les flèches, W/A/S/D ou les boutons. Basculez librement entre **3D avec réseau** et **Plateau 2D**.

<a name="training"></a>
## Modifier l'entraînement

Modifiez la taille de lot, les étapes par coup, le tampon, le taux d'apprentissage et l'optimiseur en direct.

<a name="network-layout"></a>
## Modifier l'architecture

Ajoutez ou supprimez des couches cachées (1–4 couches, 2–128 neurones) puis cliquez sur **Reconstruire le réseau**.

<a name="experiments"></a>
## Lancer des expériences

Dans **Expériences**, sélectionnez plusieurs valeurs par paramètre et lancez le produit cartésien avec des poids initiaux identiques.

<a name="results"></a>
## Lire les résultats

Analysez les effets principaux, les coordonnées parallèles, le tableau des essais, les courbes et les contributions de Shapley. Cliquez sur **Voir en direct** pour charger un réseau.

<a name="agents"></a>
## Laisser une IA jouer

Ouvrez **Paramètres → Agents IA**, activez **Autoriser les agents IA** et copiez la configuration pour Claude Code, Claude Desktop ou Codex.

<a name="settings"></a>
## Paramètres

Langue, thème, réduction des animations, tuile gagnante, threads CPU, mode d'exécution et agents IA s'appliquent immédiatement.

<a name="shortcuts"></a>
## Raccourcis

- `Espace` : Démarrer ou pause
- `N` : Jouer un coup
- `Flèches` / `W/A/S/D` : Jouer (quand vous êtes le professeur)
- `Ctrl+1` / `Ctrl+2` : Changer d'onglet
- `Ctrl+,` : Paramètres
- `F1` : Aide
