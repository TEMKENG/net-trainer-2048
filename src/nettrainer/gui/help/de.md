# 2048 Net Trainer verwenden

<a name="first-minute"></a>
## Die erste Minute

Nach dem Öffnen siehst du den Tab **Live-Training**. Links steht der Turm aus 2048-Brett, neuronalem Netz und vier Richtungspfeilen. Rechts findest du die Steuerung und Kennzahlen.

Drücke **Start** (`Leertaste`). Ein Lehrer spielt 2048. Vor jedem Zug rät das Netz den Zug des Lehrers und wird danach korrigiert.

<a name="network-view"></a>
## Die Netzansicht lesen

1. **Blau** zeigt aktive Neuronen und die Vorhersage des Netzes.
2. **Orange** markiert den Entscheidungspfad bis hinunter zu den Kacheln.
3. **Ein grüner Ring** markiert den Zug des Lehrers.
4. **Rot** erscheint bei einem Fehler zusammen mit der Korrekturwelle.

Ziehen dreht die Ansicht, das Mausrad zoomt, Doppelklick setzt die Kamera zurück.

<a name="progress"></a>
## Fortschritt verfolgen

**Fortschritt** zeigt die Übereinstimmung der letzten 100 Züge, den Verlust, die Lernkurve mit Markierungen für neue Rekordkacheln und die Kachelleiter.

<a name="teacher"></a>
## Lehrer wechseln

Wähle eine Heuristik (*Ecke halten*, *Punkte sammeln*, *Platz schaffen*, *Zufällige Probespiele*), stelle die Vorausschau (1–10 Züge) ein, oder wechsle zu **Ich spiele** oder **KI-Agent**.

<a name="human-play"></a>
## Selbst spielen

Wähle **Ich spiele** im Bereich **Lehrer**. Steuere mit den Pfeiltasten, W/A/S/D oder den Schaltflächen unter dem Brett. Du kannst jederzeit zwischen **3D mit Netz** und **2D-Brett** wechseln.

<a name="training"></a>
## Training anpassen

Batchgröße, Schritte pro Zug, Puffergröße, Lernrate und Optimierer lassen sich im laufenden Betrieb ändern.

<a name="network-layout"></a>
## Netzaufbau ändern

Füge verborgene Schichten hinzu oder entferne sie (1–4 Schichten, 2–128 Neuronen) und klicke auf **Netz neu bauen**.

<a name="experiments"></a>
## Experimente ausführen

Im Tab **Experimente** wählst du mehrere Werte pro Einstellung. Das Kreuzprodukt aller Kombinationen startet mit identischen Startgewichten.

<a name="results"></a>
## Ergebnisse auswerten

Vergleiche Haupteffekte, parallele Koordinaten, die Lauftabelle, Lernkurven und die Shapley-Beiträge pro Einstellung. Mit **Live ansehen** lädst du einen Lauf ins Live-Training.

<a name="agents"></a>
## Eine KI spielen lassen

Aktiviere unter **Einstellungen → KI-Agenten** die Option **KI-Agenten erlauben** und kopiere die Konfiguration für Claude Code, Claude Desktop oder Codex.

<a name="settings"></a>
## Einstellungen

Sprache, Farbschema, reduzierte Bewegung, Gewinnziel, CPU-Threads, Betriebsart und KI-Agenten wirken sofort ohne Neustart.

<a name="shortcuts"></a>
## Tastenkürzel

- `Leertaste`: Start oder Pause
- `N`: Einzelschritt
- `Pfeiltasten` / `W/A/S/D`: Zug ausführen (im Modus *Ich spiele*)
- `Strg+1` / `Strg+2`: Tabs wechseln
- `Strg+,`: Einstellungen öffnen
- `F1`: Hilfe öffnen
