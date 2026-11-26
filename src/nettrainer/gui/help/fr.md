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
## Loupe d'apprentissage

L'accord seul est une mesure imprécise : dans beaucoup de positions, deux coups se valent presque, et un « écart » n'y coûte rien. La **loupe d'apprentissage** montre ce que le réseau a vraiment appris :

- **Regret** de chaque coup : la valeur perdue par le coup du réseau face au meilleur coup de l'enseignant, rapportée à l'écart entre le meilleur et le pire coup autorisé (0 % = aussi bon que l'enseignant). Il s'affiche sous *Dernière décision*.
- **Réussite à l'examen** : 160 positions fixes issues de parties séparées, notées une fois par l'enseignant de référence et jamais entraînées. Les positions présentes dans la mémoire d'entraînement (y compris tournées ou miroir) sont ignorées. L'examen a lieu environ tous les 100 coups ; son résultat est la ligne pointillée du graphique *Progrès*.
- **Gaffes** : positions d'examen où le coup du réseau est plus proche du pire coup que du meilleur.
- **Quasi-égalités** : positions où les deux meilleurs coups se valent presque. Comparer l'accord sur positions claires et sur quasi-égalités montre si les écarts sont sans gravité.
- **Compétences par phase de jeu** : réussite pour ouvertures, milieux de partie, fins de partie et plateaux encombrés.

Quand vous enseignez vous-même ou qu'un agent IA enseigne, l'examen utilise *Tenir le coin* (anticipation 2) comme référence.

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
