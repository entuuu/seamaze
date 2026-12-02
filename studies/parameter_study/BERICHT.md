# Abschlussbericht Parameterstudie DLR-CMA-ES (v0.0.13)

Stand: 02.12.2026 (Stufe F ergänzt; A–E und R vom 27.11.2026). Grundlage:
Stufen A–E und Nachtrag R, zusammen etwa 2580 Läufe bei $n = 100$, dazu
Stufe F (Skalierung, 80 Läufe bei $n = 100$ bis 3000). Aufbau und
Einzelergebnisse: `PLAN.md`, Abschnitte 3, 4 und 10; Stufe F:
`PLAN_SKALIERUNG.md` und Abschnitt 4.6.

**Code-Stand:** seamaze `ec782a1` (CMA-ES-Pfad korrigiert, Bootstrap-Schwelle
der Rangwahl weißgemacht). Die meisten Läufe stammen von `9c36985`; für sie
ist der Code gleich (72 von 72 Kontrollläufen bitgleich). Läufe mit
adaptivem Rang in A und B sind auf `ec782a1` neu gerechnet.

**Neueste Version 0.0.14** (`fc6469f`, 29.11.2026): Sie unterscheidet sich
nur durch eine Regularisierung im Woodbury-Block, mit dem DLR die negativen
Gewichte umskaliert (dazu der Gradientenschritt, den die Studie nicht
nutzt). Die offenen Fragen sind auf 0.0.14 nachgeprüft (Stufe V14,
Abschnitt 6): Für den adaptiven Rang gilt alles unverändert, die Befunde
zum vollen Rang ändern sich deutlich.

**Kennzeichnung:** `[numerical]` = durch eigene Läufe belegt (5 Seeds,
Rosenbrock 10); `[code]` = aus dem Quelltext; `[paper]` = aus Hansen,
arXiv:1604.00772; `[conjecture]` = nicht durch einen eigenen Lauf belegt.

## Kurzfassung

- **Sphere, Bent-Cigar, Discus:** DLR in der Standardeinstellung braucht so
  viele Evaluierungen wie CMA-ES (0,97–0,99×).
- **Ellipsoid (1,56× CMA-ES):** Die Rangwahl ist schuld, Ursache (b). Rang 1
  würde reichen und wäre sogar schneller als CMA-ES. Der adaptive Rang
  wächst aber im Mittel auf 19–24 und kostet bis 2,25× Evaluierungen und
  den Großteil der Rechenzeit.
- **Rotated Ellipsoid (5,8× CMA-ES):** Die Darstellung
  $C = USU^\top + \mathrm{diag}(\psi)$ ist schuld, Ursache (a). Schon mit
  vollem Rang braucht DLR 3,45× so viele Evaluierungen, und der Abstand
  wächst mit der Populationsgröße.
- **Rosenbrock (1,68× CMA-ES):** Fehlläufe enden im lokalen Minimum und
  hängen am Startpunkt, wie bei CMA-ES, Ursache (c). Ab $\lambda = 34$
  schafft DLR alle Läufe.
- **Energietoleranz:** Kein Wert passt für alle Funktionen (Ellipsoid will
  $\ge 0{,}1$, Rotated Ellipsoid $0{,}001$). Das ist eine strukturelle
  Grenze der Rangwahl, Ursache (b).
- **Update-Intervall:** Große Intervalle kosten bei CMA-ES und DLR gleich
  viel. Das liegt an der Umsetzung in seamaze, nicht an DLR.
- **Skalierung (Stufe F):** DLR spart keine Evaluierungen, aber
  Rechenzeit, und der Vorsprung wächst mit $n$. Bis zum Ziel ist DLR
  Standard bei $n = 300$ auf Sphere, Bent-Cigar und Discus 12–16× schneller
  als CMA-ES (Intervall 1), bei $n = 1000$ auf der Sphere 166×. Auf dem
  Ellipsoid wächst der Rang bis 70 und frisst den Vorsprung fast ganz auf
  (1,4×; $r = 1$ wäre 18× schneller). Das ist wieder Ursache (b).

## 1. Was getestet wurde

### 1.1 Frage und Vorgehen

Die Studie vergleicht DLR-CMA-ES mit CMA-ES auf sieben Standardfunktionen.
Sie soll nicht die besten Einstellungen finden, sondern jede Schwäche von
DLR einer Ursache zuordnen (Abschnitt 1.5).

Vorgehen: Ein Parameter nach dem anderen wird um den Standardwert variiert,
alle anderen bleiben fest. In jeder Stufe laufen CMA-ES und mehrere
DLR-Varianten mit denselben Startpunkten.

### 1.2 Gemeinsamer Aufbau (alle Stufen)

| Größe | Wert |
|---|---|
| Dimension | $n = 100$ |
| Erfolg | Zielwert $f < 10^{-8}$ erreicht |
| Budget | $3\cdot10^4\,n = 3$ Mio. Evaluierungen je Lauf |
| Startpunkt | gleichverteilt im Suchbereich, je Seed fest und für alle Konfigurationen gleich |
| Startschrittweite $\sigma_0$ | $0{,}3\times$ Breite des Suchbereichs (außer Stufe C) |
| Populationsgröße $\lambda$ | $4 + \lfloor 3\ln n\rfloor = 17$ (außer Stufen B und D) |
| Seeds | 5 je Konfiguration, Rosenbrock 10 |
| Abbruch | Ziel erreicht, Budget aufgebraucht oder $\sigma < 10^{-14}$; Plateau-Abbruch aus |
| Bootstrap der Rangwahl | Standard (32 Ziehungen, Quantil 0,95), nicht variiert |
| CMA-ES (Bezug) | Bibliotheks-`CMAES` mit Update-Intervall 1, also Update in jeder Generation wie bei Hansen |
| DLR „Standard" | adaptiver Rang (Start 1, Toleranz $10^{-2}$), automatisches Update-Intervall |

### 1.3 Testfunktionen

| Funktion | Form | Warum dabei |
|---|---|---|
| Sphere | $\sum_i x_i^2$ | Kontrolle ohne Struktur: der Rang sollte 1 bleiben |
| Bent-Cigar | $x_1^2 + 10^6\sum_{i>1} x_i^2$ | eine einzige flache Richtung, achsenparallel |
| Discus | $10^6 x_1^2 + \sum_{i>1} x_i^2$ | eine einzige steile Richtung, achsenparallel |
| Ellipsoid | $\sum_i 10^{6(i-1)/(n-1)} x_i^2$ | alle Achsen verschieden skaliert; die ideale Kovarianz ist diagonal, braucht also keine Korrelationen |
| Rotated Ellipsoid | $\sum_i \big(\sum_{j\le i} x_j\big)^2$ | nicht separabel; braucht echte Korrelationen |
| Rosenbrock | gekrümmtes Tal | nicht separabel; lokales Minimum bei $f \approx 3{,}99$ |
| Rastrigin | viele lokale Minima | multimodal; hier sind $\lambda$ und $\sigma_0$ die klassischen Hebel |

### 1.4 Untersuchte Parameter und Stufen

Jede Stufe variiert genau einen Parameter. Die Werte aus dem Standard laufen
nur einmal und werden in den anderen Stufen mitverwendet.

| Stufe | Parameter (Argument) | Standard | getestete Werte | Verglichene Varianten | Funktionen | Läufe |
|---|---|---|---|---|---|---|
| A | Rang: fest oder adaptiv (`low_rank_is_adaptive`, `low_rank_init_dimension`) | adaptiv, Start 1 | voller Rang $r = 100$; fest $r = 1, 2, 5, 10, 25, 50$; adaptiv | jede DLR-Variante mit automatischem Intervall und mit Intervall 1; CMA-ES | alle 7 (Rastrigin nur CMA-ES, voller und adaptiver Rang) | 620 |
| B | Populationsgröße $\lambda$ (`number_of_individuals`) | 17 | 17, 34, 68, 136; Rastrigin auch 272, 544 | CMA-ES; DLR voller Rang; DLR Standard; DLR bester fester Rang $r^{\ast}$ | alle 7 (Rastrigin ohne $r^{\ast}$) | 495 |
| C | Startschrittweite $\sigma_0$ (`initial_sigma`) | $0{,}3\times$ Breite | $0{,}001$; $0{,}01$; $0{,}1$; $0{,}3$; 1; 3 $\times$ Breite | CMA-ES; DLR voller Rang; DLR Standard | alle 7 | 600 |
| D | Energietoleranz der Rangwahl (`low_rank_energy_tolerance`) | $10^{-2}$ | $10^{-3}$; $10^{-2}$; $5\cdot10^{-2}$; $10^{-1}$; $3\cdot10^{-1}$, je bei $\lambda = 17$ und 68 | nur DLR mit adaptivem Rang | Ellipsoid, Rotated Ellipsoid, Rosenbrock, Rastrigin, Bent-Cigar | 240 |
| E | Update-Intervall (`update_interval`) | DLR: automatisch $\lceil\sqrt{r/(n\,c_c)}\rceil$ (1 bei kleinem Rang, 6 bei vollem); CMA-ES: 6 | 1, 2, 5, 10, automatisch | CMA-ES; DLR voller Rang; DLR Standard; DLR $r^{\ast}$ | alle 7 (Rastrigin nur CMA-ES und Standard) | 490, dazu 60 Zeitmessläufe |
| R | Nachtrag zu B und C: Update-Intervall 1 | – | $\lambda = 34, 68, 136$ und $\sigma_0 = 0{,}001$, 3 | DLR voller Rang; DLR adaptiv; $r^{\ast} = 50$ (nur bei $\lambda$) | Rotated Ellipsoid | 65 |
| F | Dimension $n$ (`number_of_variables`), gemessen wird die Rechenzeit | 100 | F1: 100, 300, 1000, 3000; F2: 300; F3: 1000; $\lambda$ jeweils Standard | F1: CMA-ES Intervall 1 und Standardintervall, DLR $r = 1, 5, 20, 50$, voller Rang, Standard; F2: CMA-ES, DLR Standard, DLR $r = 1$; F3: DLR Standard, CMA-ES (nur Sphere) | F1: Sphere; F2: Sphere, Bent-Cigar, Discus, Ellipsoid, Rotated Ellipsoid; F3: Sphere, Bent-Cigar, Discus | 31 + 42 + 7 |

Nicht variiert wurden die Lernraten und die Bootstrap-Parameter der
Rangwahl. Die Dimension variiert nur Stufe F, mit wenigen Seeds und mit dem
Ziel Rechenzeit (Abschnitt 4.6).

Die Zeitmessläufe in E laufen mit Seed 0 nacheinander in einem Prozess auf
sonst unbelastetem Rechner (Ellipsoid, Rotated Ellipsoid, Bent-Cigar). Nur
sie werden für Aussagen zur Rechenzeit verwendet.

### 1.5 Was gemessen und wie verglichen wird

- **Hauptgröße:** Evaluierungen bis $f < 10^{-8}$, Median der erfolgreichen
  Läufe, dazu die Zahl der Erfolge $k/N$. Bei Rastrigin, wo kein Lauf das
  Ziel erreicht, der Median des Endwerts $f$.
- **Faktor:** Verhältnis der Evaluierungen zweier Varianten, z. B.
  DLR / CMA-ES. Ab 1,15 bzw. unter 0,87 gilt er als Effekt, auf Rosenbrock
  wegen der größeren Streuung erst ab 1,3.
- **Zusätzlich:** mittlerer Rang und Endrang, mittleres Update-Intervall,
  Rechenzeit.

Jede Schwäche wird einer von drei Ursachen zugeordnet:

- **(a) Niedrigrang-Ansatz:** Die Darstellung
  $C = USU^\top + \mathrm{diag}(\psi)$ selbst oder ein zu kleiner Rang
  kostet. Daran ändert keine bessere Einstellung etwas, nur ein anderer
  Algorithmus.
- **(b) Heuristiken:** Die automatischen Entscheidungen von DLR sind
  ungünstig, vor allem die Rangwahl (Energietoleranz, Bootstrap-Schwelle,
  Hysterese) und die Intervall-Automatik. Mit besseren Regeln wäre das
  behebbar.
- **(c) CMA-ES selbst:** CMA-ES zeigt dieselbe Schwäche, zum Beispiel
  Rastrigin ohne Erfolg oder Rosenbrock im lokalen Minimum. Sie hat mit
  DLR nichts zu tun.

### 1.6 Rolle der festen Ränge

DLR wird normalerweise mit adaptivem Rang benutzt; nur diese Einstellung
(„Standard") beschreibt den Algorithmus, wie ein Anwender ihn einsetzt. Die
festen Ränge in dieser Studie sind **keine empfohlenen Einstellungen**,
sondern Vergleichsmaßstäbe. Jede Variante schaltet eine Ursache aus:

| Variante | Was sie ausschaltet | Vergleich | zeigt |
|---|---|---|---|
| CMA-ES | Niedrigrang-Darstellung und Rangwahl | – | Bezug |
| DLR voller Rang ($r = n$, fest) | Rangbeschränkung und Rangwahl | voller Rang / CMA-ES | Kosten der Darstellung, (a) |
| DLR bester fester Rang $r^{\ast}$ | die Rangwahl | $r^{\ast}$ / voller Rang | Kosten oder Nutzen des niedrigen Rangs, (a) |
| DLR adaptiv (Standard) | nichts | Standard / $r^{\ast}$ | Kosten der Rangwahl, (b) |

$r^{\ast}$ ist im Nachhinein aus den Ergebnissen von Stufe A gewählt und je
Funktion verschieden (Ellipsoid 1, Rotated Ellipsoid 50, Rosenbrock 5,
sonst 1). Ein Anwender kennt ihn vorher nicht. $r^{\ast}$ zeigt deshalb, was
eine ideale Rangwahl erreichen könnte, nicht was DLR erreicht. Aussagen wie
„$r = 1$ ist auf dem Ellipsoid besser als CMA-ES" beschreiben diese
Möglichkeit; für den praktischen Vergleich mit CMA-ES zählt die Spalte
„DLR Standard".

## 2. Überblick

Evaluierungen bis zum Ziel bei Standard-$\lambda = 17$ (Median erfolgreicher
Läufe, Stufe A) `[numerical]`:

| Funktion | CMA-ES | DLR Standard | Standard / CMA-ES | DLR voller Rang, Intervall 1 | bester fester Rang, adaptives Intervall |
|---|---|---|---|---|---|
| Sphere | 12,1k | 11,9k | 0,98 | 11,7k | 11,9k ($r=1$) |
| Bent-Cigar | 36,9k | 36,6k | 0,99 | 36,4k | 36,7k ($r=1$) |
| Discus | 89,1k | 86,5k | 0,97 | 86,9k | 86,8k ($r=1$) |
| Ellipsoid | 308k | 480k | **1,56** | 211k | 214k ($r=1$) |
| Rotated Ellipsoid | 66,7k | 387k | **5,80** | 231k | 319k ($r=50$) |
| Rosenbrock | 394k (8/10) | 661k (7/10) | **1,68** | 394k (10/10) | 682k ($r=5$) |
| Rastrigin | 0/5, $f \approx 267$ | 0/5, $f \approx 270$ | – | 0/5, $f \approx 241$ | – |

Auf Sphere, Bent-Cigar und Discus ist DLR so gut wie CMA-ES. Die Schwächen
liegen auf Ellipsoid, Rotated Ellipsoid und Rosenbrock, und sie haben
verschiedene Ursachen.

## 3. Zuordnung: Funktion × Parameter

| Funktion | Rang (A) | $\lambda$ (B) | $\sigma_0$ (C) | Toleranz (D) | Intervall (E) |
|---|---|---|---|---|---|
| Sphere | kein Effekt | (c) | (c) | – | kein Effekt |
| Bent-Cigar, Discus | kein Effekt | (c) | (c) | kein Effekt (nur Bent-Cigar geprüft) | (c\*) |
| Ellipsoid | **(b)** Rangwahl; Darstellung hilft (0,68×) | (a) und (b) gegenläufig | (c) | **(b) strukturell** | (c\*), dazu (b) Automatik |
| Rotated Ellipsoid | **(a)** Darstellung, dazu (b) | **(a)** | (b) | **(b) strukturell** | (c\*), DLR unempfindlicher |
| Rosenbrock | Misserfolge (c), sonst kein Effekt | (b) | (c) | kein Effekt | (c\*) |
| Rastrigin | (c) | (c) | (c) | kein Effekt | (c) |

(c\*) = Eigenschaft der seamaze-Umsetzung des Intervalls, betrifft CMA-ES und
DLR gleich, siehe 4.5. „–" = nicht untersucht.

## 4. Befunde je Parameter

### 4.1 Rang (Stufe A)

- **Rotated Ellipsoid, (a):** Schon der volle Rang braucht mit Intervall 1
  3,45× so viele Evaluierungen wie CMA-ES (231k gegen 66,7k). Ein
  Niedrigrang verliert also nicht durch den Rang, sondern durch die
  Darstellung selbst. Die Rangwahl kostet zusätzlich 1,21× (adaptives
  Intervall) bzw. 1,38× (Intervall 1) gegenüber $r^{\ast} = 50$
  `[numerical]`.
- **Ellipsoid, (b):** Rang 1 reicht ($r=1$: 214k, voller Rang 211k, beide
  besser als CMA-ES mit 308k). Der adaptive Rang wächst aber im Mittel auf
  19 (adaptives Intervall) bzw. 24 (Intervall 1), am Ende auf 34 bzw. 65,
  und kostet 2,25× bzw. 1,32× gegenüber $r = 1$ `[numerical]`.
- **Rosenbrock:** Der volle Rang mit Intervall 1 ist so gut wie CMA-ES
  (394k, 10/10 gegen 8/10). Alle Fehlläufe enden im lokalen Minimum
  $f = 3{,}987$; ob ein Lauf dort landet, hängt am Startpunkt (bei
  $\lambda = 17$ immer die Seeds 0, 3, 4), also (c) `[numerical]`.

### 4.2 Populationsgröße $\lambda$ (Stufe B, Nachtrag R)

- **Rotated Ellipsoid, (a):** Der Abstand zu CMA-ES wächst mit $\lambda$,
  auch mit Intervall 1 und festem Rang: voller Rang 3,45 → 5,09,
  $r^{\ast} = 50$ 3,79 → 8,42, Standard (Intervall 1) 5,22 → 8,95 von
  $\lambda = 17$ bis 136 `[numerical]`. Das Intervall verstärkt den Anstieg
  nur beim vollen Rang. Warum die Darstellung mit $\lambda$ schlechter
  abschneidet, ist offen (Abschnitt 6).
- **Ellipsoid, (a) und (b) gegenläufig:** Der feste Rang $r = 1$ verliert
  seinen Vorsprung vor CMA-ES (0,69 → 0,84, ×1,22). Sein Intervall ist immer
  1, also liegt das an der Darstellung, (a). Gleichzeitig holt die Rangwahl
  auf: Der adaptive Rang fällt von 19 auf 9,5, Standard / $r = 1$ von 2,25
  auf 1,58, Standard / CMA-ES von 1,56 auf 1,32, (b) `[numerical]`. Dass
  $\lambda$ über die Bootstrap-Schwelle den Rang senkt, ist plausibel, aber
  nicht getrennt gemessen `[conjecture]`.
- **Rosenbrock, (b):** Ab $\lambda = 34$ schafft der Standard 10/10
  (vorher 7/10), und Standard / CMA-ES fällt von 1,68 auf 1,20. Voller und
  fester Rang bleiben unter der Schwelle von 1,3 (1,74 → 1,94 bzw.
  1,73 → 1,59). Es ändert sich also nur der adaptive Rang `[numerical]`.
  Sein mittleres Intervall fällt dabei von 1,9 auf 1,1; dass der Gewinn
  über das Intervall läuft, ist eine Vermutung `[conjecture]`.
- **Rastrigin, (c):** $f$ sinkt mit $\lambda$ bei allen Verfahren ähnlich
  (CMA-ES 267 → 4,0 bei $\lambda = 544$) `[numerical]`.

### 4.3 Startschrittweite $\sigma_0$ (Stufe C, Nachtrag R)

- Auf allen Funktionen außer dem Rotated Ellipsoid ändert $\sigma_0$ von
  0,001 bis 3 die Evaluierungen um höchstens 1,21× und bei DLR wie bei
  CMA-ES, also (c). Rastrigin: $f \approx 820$ bei $\sigma_0 \le 0{,}01$,
  260–300 ab 0,1, bei allen gleich `[numerical]`.
- **Rotated Ellipsoid, (b):** Mit adaptivem Intervall steigt der Abstand
  Standard / CMA-ES von 4,61 auf 5,97. Mit Intervall 1 bleibt er beim
  vollen Rang fast konstant (3,28 → 3,56, ×1,09). Beim adaptiven Rang
  bleibt mit Intervall 1 ein Anstieg von ×1,20, und adaptiv / voll steigt
  von 1,35 auf 1,50. Die $\sigma_0$-Abhängigkeit liegt also an Intervall und
  Rangwahl, nicht an der Darstellung `[numerical]`.
- Ein falsches $\sigma_0$ täuscht früh keinen Rang vor: In den ersten 10000
  Evaluierungen bleibt der Rang bei jedem $\sigma_0$ bei 1–2 (Seed 0)
  `[numerical]`.

### 4.4 Energietoleranz (Stufe D)

- **Keine Toleranz passt für alle Funktionen, (b) strukturell.** Der
  Ellipsoid braucht tol $\ge 0{,}1$ (dann 1,00× $r^{\ast}$; bei 0,001 2,75×),
  der Rotated Ellipsoid tol $= 0{,}001$ (1,04×; bei 0,1 1,41×). Bei
  $\lambda = 68$ gilt dasselbe `[numerical]`.
- Die Toleranz steuert den Rang stark: Ellipsoid 39,6 → 1,9, Rotated
  Ellipsoid 8,6 → 1,9 von tol 0,001 bis 0,3. Über den Rang ändert sie auch
  das Intervall (3,6 → 1,0) und die Rechenzeit (Ellipsoid 311 s → 13 s)
  `[numerical]`.
- Bent-Cigar, Rosenbrock und Rastrigin reagieren nicht auf die Toleranz.
  Rosenbrock bleibt bei jeder Toleranz 7/10 mit denselben Fehl-Seeds
  `[numerical]`.

### 4.5 Update-Intervall (Stufe E)

- **Der Verlust durch große Intervalle liegt an der seamaze-Umsetzung.** In
  übersprungenen Generationen fällt das ganze Kovarianz-Update weg, in
  `CMAES` und `DLRCMAES` gleich `[code]`. Hansen aktualisiert $C$ in jeder
  Generation und verzögert nur die Eigenzerlegung `[paper]`. Deshalb
  verlieren CMA-ES und DLR fast gleich viel: bei Intervall 10 Bent-Cigar
  3,63–3,65×, Discus 6,14–6,30× `[numerical]`.
- **Ellipsoid, (b):** Die Intervall-Automatik kostet den Standard 1,70×
  gegenüber Intervall 1 (mittleres Intervall 2,6, weil der Rang hoch ist)
  `[numerical]`.
- **Rotated Ellipsoid:** DLR reagiert relativ schwächer als CMA-ES
  (Intervall 10: voller Rang 1,51×, CMA-ES 3,09×). Absolut kostet Intervall
  10 bei allen ähnlich viel (+80k bis +139k) `[numerical]`.
- **Rechenzeit** (Seed 0, ein Prozess): Auf dem Ellipsoid braucht der
  Standard mit Intervall 1 186 s, mit Automatik 100 s, $r = 1$ dagegen
  7,5 s und CMA-ES 28 s. Pro Iteration 11,5 ms bei Rang bis 66 gegen 0,6 ms
  bei $r = 1$. Der hohe Rang aus 4.1 kostet also vor allem Rechenzeit, (b).
  DLR mit vollem Rang ist bei $n = 100$ pro Iteration doppelt so teuer wie
  CMA-ES (3,1–3,3 gegen 1,5 ms) `[numerical]`.

### 4.6 Skalierung über die Dimension (Stufe F)

Frage: Spart DLR bei größerem $n$ Rechenzeit, und wie viel? Weniger
Evaluierungen sind nicht zu erwarten, weil DLR in seamaze dieselben
Lernraten wie CMA-ES nutzt ($(n/r)^\beta$ mit $\beta = 0$) `[code]`.
Gerechnet am 02.12.2026 auf einem Ryzen 5 2600 mit 1 BLAS-Thread pro
Prozess. F1 lief in einem Prozess, F2 und F3 mit 5 Prozessen parallel; dort
sind Zeitverhältnisse vergleichbar, absolute Zeiten nur grob. Die
Wiederholung einer F1-Messung am Ende ergab 0,98× des Anfangswerts, also
keine Drift. Tabellen: `results/F/F_table.txt`.

**F1: Kosten pro Iteration** (ms, Mittelwert nach 30 Aufwärm-Iterationen,
Sphere, Seed 0) `[numerical]`:

| Konfiguration | $n=100$ | 300 | 1000 | 3000 | Exponent ($n \ge 300$) |
|---|---|---|---|---|---|
| CMA-ES, Intervall 1 | 1,62 | 15,1 | 340 | 8396 | 2,74 |
| CMA-ES, Standardintervall (6, 9, 16, 28) | 0,54 | 2,12 | 29,8 | 423 | 2,30 |
| DLR $r = 1$ | 0,59 | 0,86 | 1,80 | 5,32 | 0,79 |
| DLR $r = 20$ | 0,68 | 1,09 | 2,72 | 9,83 | 0,95 |
| DLR $r = 50$ | 1,15 | 2,15 | 5,90 | 43,7 | 1,30 |
| DLR voller Rang | 1,07 | 5,55 | 168 | – | 2,83 |
| DLR Standard (Rang 1) | 0,67 | 0,95 | 1,90 | 5,43 | 0,75 |

- **CMA-ES wächst wie erwartet etwa mit $n^3$, DLR bei kleinem Rang etwa
  linear.** Mit Intervall 1 zerlegt CMA-ES $C$ in jeder Iteration
  ($\mathcal{O}(n^3)$) `[code]`; der gemessene Exponent 2,74 liegt nahe 3.
  DLR mit $r \le 20$ liegt bei 0,8–1,0.
- **Break-even (log-log interpoliert):** Gegen CMA-ES mit Intervall 1 ist
  jede DLR-Variante schon bei $n = 100$ billiger. Gegen CMA-ES mit
  Standardintervall ist DLR mit $r \le 20$ ab $n \approx 110$–130 billiger,
  mit $r = 50$ ab $n \approx 300$. DLR mit vollem Rang ist bis $n = 1000$ nie
  billiger.
- **Die Rangwahl selbst kostet bei kleinem Rang fast nichts:** Standard
  gegen $r = 1$ 0,95 gegen 0,86 ms bei $n = 300$, 5,43 gegen 5,32 ms bei
  $n = 3000$. Teuer wird nur der Rang, den sie wählt.
- **Mittelwert statt Median:** Beim Standardintervall misst der Median nur
  die billigen Iterationen ohne Zerlegung (bei $n = 3000$ 129 statt
  423 ms). Deshalb wird der Mittelwert über ganze Intervalle verwendet.

**F2: bis zum Ziel bei $n = 300$** ($\lambda = 21$, 3 Seeds, alle 42 Läufe
erfolgreich; Median) `[numerical]`:

| Funktion | Evaluierungen CMA-ES | DLR Standard / CMA-ES (Evals) | Zeit CMA-ES | Zeit DLR Standard | DLR $r = 1$ | Rang Standard (Mittel / max) |
|---|---|---|---|---|---|---|
| Sphere | 34,6k | 1,00 | 35 s | 2,3 s (**15×**) | 2,0 s (17×) | 1 / 1 |
| Bent-Cigar | 108k | 1,00 | 114 s | 7,1 s (**16×**) | 6,1 s (19×) | 1,6 / 2 |
| Discus | 542k | 1,00 | 447 s | 38 s (**12×**) | 31 s (15×) | 1,6 / 3 |
| Ellipsoid | 2,28 Mio. | 1,66 | 1977 s | 1455 s (**1,4×**) | 108 s (18×; Evals 0,80) | 33 / 70 |
| Rotated Ellipsoid | 522k | 5,50 | 533 s | 307 s (**1,7×**) | – | 7,4 / 15 |

- **Wo der Rang klein bleibt, wächst der Vorsprung mit $n$.** Die
  Evaluierungen sind gleich (1,00×), DLR ist 12–16× schneller. Bei
  $n = 100$ waren es 1,6–1,9× (Stufe A, Median der Wandzeit, ebenfalls
  unter Parallellast).
- **Ellipsoid, (b):** Der Rang wächst über den ganzen Lauf fast linear mit
  den Evaluierungen, bis 48–70 (`plots/rank_n300.png`). Die Kosten pro
  Iteration steigen dabei von etwa 1,5 auf 15–17 ms unter Last. Das ist so
  viel wie CMA-ES (18 ms unter Last). Zusammen mit 1,66× Evaluierungen
  bleibt nur 1,4×. Mit $r = 1$ wäre DLR 18× schneller und bräuchte sogar
  weniger Evaluierungen (0,80×), wie bei $n = 100$ (4.1). Die Rangwahl
  frisst den Spareffekt also fast ganz `[numerical]`. In v0.0.12 wuchs der
  Rang im Pilot bei $n = 300$ bis 157, und DLR war langsamer als CMA-ES. Mit
  Bootstrap und Hysterese bleibt er kleiner, wegen anderer Last und
  Hardware ist das aber nicht direkt vergleichbar.
- **Rotated Ellipsoid, (a):** DLR braucht 5,5× so viele Evaluierungen,
  ähnlich wie bei $n = 100$ (5,8×). Dank billiger Iterationen ist es trotzdem
  1,7× schneller.

**Gesamtkosten bei teurer Zielfunktion.** Mit $E$ Evaluierungen, Kosten
$t_f$ pro Auswertung und gemessener Wandzeit $W$ ist
$T(t_f) = E\,t_f + W$ (`plots/total_cost.png`). Braucht DLR mehr
Evaluierungen, verliert es ab
$t_f^\ast = (W_{\mathrm{CMA}} - W_{\mathrm{DLR}})/(E_{\mathrm{DLR}} - E_{\mathrm{CMA}})$:

- Ellipsoid, Standard: $t_f^\ast = 0{,}35$ ms;
- Rotated Ellipsoid, Standard: $t_f^\ast = 0{,}10$ ms;
- Sphere, Bent-Cigar, Discus und Ellipsoid mit $r = 1$: keine Grenze,
  weil DLR nicht mehr Evaluierungen braucht. Für große $t_f$ geht das
  Verhältnis gegen $E_{\mathrm{DLR}}/E_{\mathrm{CMA}}$ (1,00 bzw. 0,80).

Ab etwa 10 ms pro Auswertung zählen fast nur noch die Evaluierungen
(Sphere: Verhältnis 0,92, Discus 0,93). Dort spart DLR in dieser Form kaum
noch etwas. Die Kurven sind aus gemessenen $E$ und $W$ gerechnet, nicht mit
teuren Zielfunktionen gemessen.

**F3: $n = 1000$** ($\lambda = 24$; DLR Standard Seeds 0–1, alle erfolgreich):

| Funktion | Evaluierungen DLR | Zeit DLR | Rang (max) | CMA-ES (Intervall 1) | Faktor |
|---|---|---|---|---|---|
| Sphere | 115k | 13 s | 1 | **2141 s gemessen** (Seed 0, 115k Evals) | **166×** `[numerical]` |
| Bent-Cigar | 354k | 39 s | 2 | 1,4–1,8 h hochgerechnet | 127–167× `[conjecture]` |
| Discus | 3,70 Mio. | 388 s | 2 | 14,5–19,2 h hochgerechnet | 135–178× `[conjecture]` |

Hochrechnung: Evaluierungen von DLR / $\lambda$ × Zeit pro Iteration von
CMA-ES. Die untere Grenze nutzt die Zeit aus F1 (340 ms, ein Prozess), die
obere die unter Last gemessene (448 ms, Sphere-Lauf in F3). Dass CMA-ES
gleich viele Evaluierungen braucht, ist bei $n = 100$ und 300 auf diesen
Funktionen belegt (0,97–1,00×), bei $n = 1000$ nur auf der Sphere. Die
Kontrolle an der Sphere: Mit der F1-Zeit trifft die Hochrechnung 0,76× der
Messung. Der Rest ist die Parallellast.

**Einschränkungen:**

- Der Bezug ist CMA-ES mit Intervall 1, also Hansens Algorithmus (Update in
  jeder Generation) `[paper]`. In seamaze zerlegt er $C$ in jeder Iteration
  neu. Ein größeres Intervall spart Zerlegungen, lässt in seamaze aber das
  ganze Update weg und kostet Evaluierungen (4.5). Pro Iteration ist CMA-ES
  mit Standardintervall 7× (bei $n = 300$) bis 20× (bei $n = 3000$)
  billiger als mit Intervall 1. Der Vorsprung von DLR gegenüber Intervall 1
  ist deshalb eine obere Schranke. Gegenüber dem Standardintervall beträgt
  er pro Iteration 2,2× bei $n = 300$, 16× bei $n = 1000$ und 78× bei
  $n = 3000$. Bis zum Ziel ist er für das Standardintervall nicht gemessen.
- Mit mehreren BLAS-Threads wäre CMA-ES bei großem $n$ schneller; gemessen
  wurde mit einem Thread pro Prozess.
- Wenige Seeds: 3 bei $n = 300$, 2 bei $n = 1000$, CMA-ES bei $n = 1000$
  nur einer. Die Zeitfaktoren sind groß gegen die Streuung zwischen den
  Seeds (`plots/time_n300.png`), die Evaluierungsfaktoren nahe 1 sind es
  nicht.
- Ellipsoid und Rotated Ellipsoid wurden bei $n = 1000$ nicht gerechnet.
  Ob der Rang auf dem Ellipsoid dort ähnlich wächst, ist offen.

## 5. Vergleich mit v0.0.12

Quelle: `ZWISCHENBERICHT.md`, `results_v0012/` (Stand `55e4c75`, feste
Rauschschwelle 0,02, Decay $1-c_1-c_\mu$, Budget $10^4 n$).

| Frage | v0.0.12 | v0.0.13 | Bewertung |
|---|---|---|---|
| Rotated Ellipsoid, voller Rang / CMA-ES (Intervall 1) | 3,31× | 3,45× | gleich, (a) bestätigt |
| Ellipsoid, voller Rang / CMA-ES | 0,69× | 0,68× | gleich, weiter ungeklärt |
| Ellipsoid, adaptiver Rang (Intervall 1) | mittlerer Rang 66, Endrang 86; 1,35× $r=1$ | mittlerer Rang 24, Endrang 65; 1,32× $r=1$ | Rang wächst später, die Kosten bleiben |
| Ellipsoid, hohe Toleranz | tol 0,3: 0,31× Standard | tol $\ge 0{,}1$ = $r^{\ast}$ | gleich |
| CMA-ES-Pfad | Fehler gefunden | in `ec782a1` behoben | erledigt |
| Intervall | „Eigenschaft der Kovarianz-Adaption" | Eigenschaft der seamaze-Umsetzung | korrigiert |
| Rosenbrock | lokales Minimum $3{,}987$, startpunktabhängig | ebenso | gleich |

Der wichtigste Unterschied: Mit Bootstrap und Hysterese wächst der Rang auf
dem Ellipsoid später, der mittlere Rang sinkt von 66 auf 24. Am Ende ist er
aber wieder hoch (Endrang 65), und die Mehrkosten gegenüber $r = 1$ bleiben
fast gleich (1,32× statt 1,35×). Die Zuordnung (b) ändert sich nicht
`[numerical]`; Mittelwerte über 5 Seeds bei Intervall 1, v0.0.12 aus
`results_v0012/stage1/`.

## 6. Offene Fragen

**Befunde ohne Erklärung:**

1. **Warum verliert die Darstellung auf dem Rotated Ellipsoid, und warum mit
   $\lambda$ mehr?** In v0.0.12 lag der Verlust daran, dass $\psi$ nicht am
   Kern-Update teilnimmt (Variante `psifold` war dort gleich CMA-ES). Für
   v0.0.13 ist das nicht erneut geprüft. Dass der Abstand mit $\lambda$
   wächst, könnte an $c_\mu$ liegen, das mit $\mu_{\mathrm{eff}}$ steigt
   `[conjecture]`.
   *Nachtrag 02.12.2026, seamaze 0.0.14 (Stufe V14, 5 Seeds):* Voller
   Rang mit Intervall 1 braucht dort 125k statt 231k Evaluierungen
   (1,88× statt 3,45× CMA-ES), bei $\lambda = 136$ 211k statt 605k (1,77×
   statt 5,09×). Der Abstand wächst dann nicht mehr mit $\lambda$
   `[numerical]`. Da sich nur die Umskalierung der negativen Gewichte
   unterscheidet, hängt etwa die Hälfte des Verlusts und sein Wachstum mit
   $\lambda$ an der Behandlung des aktiven Updates. Ein Verlust von etwa
   1,8× bleibt, (a) gilt also weiter.
2. **Warum ist der volle Rang auf dem Ellipsoid besser als CMA-ES (0,68×)?**
   Eine Rauschmessung auf dem alten Stand `5f688e3` zeigte: Beim vollen
   Rang wird der Low-Rank-Teil spät oft herunterskaliert, $\psi$ übernimmt
   die Varianz, die Korrelationen fallen, und genau dann wird DLR schneller
   als CMA-ES. Das ist ein zeitliches Zusammentreffen, kein Nachweis, und
   auf v0.0.13 nicht wiederholt `[conjecture]`.
   *Nachtrag 02.12.2026, seamaze 0.0.14 (Stufe V14, 5 Seeds):* Dort ist der
   Vorteil weg: 322k statt 211k Evaluierungen, 1,05× statt 0,68× CMA-ES;
   auf dem Discus 119k statt 87k, 1,33× statt 0,97× `[numerical]`. Der
   Vorteil hängt also an der Umskalierung der negativen Gewichte. Betroffen
   ist nur der volle Rang: Nur dort hat der Kern Eigenwerte gleich 0
   (`BERICHT_KOVARIANZ.md`, 2.2), und genau dann rechnet die Regularisierung
   von 0.0.14 die quadratische Form $y^\top C^{-1} y$ zu groß und stutzt
   die negativen Gewichte (synthetische Prüfung: 3- bis 14-fach, Gewichte
   auf 8–35 %, `diagnostics/version_0b77d7d/woodbury_check.txt`). Dass das
   in den Läufen so passiert, ist nicht direkt gemessen `[conjecture]`.
   Die Änderung in 0.0.14 ist damit eine Nebenwirkung einer numerisch
   ungenauen Rechnung, keine Verbesserung des Algorithmus.

**Vermutungen zur Rangwahl auf dem Ellipsoid:**

3. Auf dem alten Stand baut die Kovarianz in der Anpassungsphase
   systematische Korrelationen bis 0,17 auf, 6-mal über dem Schätzrauschen,
   bei CMA-ES genauso. Die Rangwahl folgt dieser vorübergehenden Struktur.
   Eine Rauschschwelle trennt Rauschen von Struktur, aber nicht nützliche
   von vorübergehender Struktur.
   *Nachtrag 02.12.2026, seamaze 0.0.14:* unverändert. Adaptiver Rang auf
   dem Ellipsoid im Mittel 19 bzw. 22 (Intervall auto bzw. 1), Endrang 34
   bzw. 65, 2,23× bzw. 1,28× gegenüber $r = 1$ (vorher 2,25× bzw. 1,32×)
   `[numerical]`.
4. Das Bootstrap-Nullmodell enthält nur ein einzelnes Rang-$\mu$-Update,
   ohne den Rang-1-Term, gefiltert wird aber der angesammelte Kern `[code]`.
   Mit den Rauschformeln des Betreuers und dem **alten** Decay
   $1-c_1-c_\mu$ wäre die Schwelle bei $C \approx I$ pro Eintrag grob 57-mal
   kleiner als das angesammelte Rauschen. Mit dem Decay von v0.0.13
   ($1-c_1-c_\mu\sum w^\circ$, knapp unter 1) wäre der Abstand eher größer,
   bei schwacher Selektion wächst das Rauschen mit der Zeit `[conjecture]`.
   Nachtrag 01.12.2026 (Stufe K2, `BERICHT_KOVARIANZ.md`, 2.6): Mit
   zufälliger Selektion auf `ec782a1` bleibt der Rang **nicht** bei 1. Er
   steigt nach 190–320 Iterationen und liegt danach meist bei 2–4 (maximal
   6, 3 Seeds, 20 000 Iterationen) `[numerical]`. Das passt zu dieser
   Vermutung, belegt die Ursache aber nicht.
   *Nachtrag 02.12.2026, seamaze 0.0.14:* unverändert, mittlerer Rang 3,0
   statt 3,3, maximal 5 statt 6 (5 Seeds) `[numerical]`. Die Rangwahl ist in
   0.0.14 dieselbe.

**Grenzen der Studie:**

5. Alle Parameterstufen nur bei $n = 100$. Stufe F misst über $n$ nur
   die Rechenzeit, mit Standardeinstellungen und wenigen Seeds (4.6).
6. Läufe in einem lokalen Minimum (Rastrigin, Rosenbrock-Fehlläufe) laufen
   wegen `tolerance = 0` bis zum Budget. Ränge und Zeiten dieser Läufe
   beschreiben vor allem die Stagnation.
7. Rosenbrock mit 10 Seeds: Faktoren unter 1,3 sind nicht belastbar.
   Rechenzeiten aus `E_timing` beruhen auf einem Seed.

## 7. Dateien (relativ zu `studies/parameter_study/`)

| Stufe | Tabelle | Plots |
|---|---|---|
| A Rang | `results/A/A_table.txt` | `results/A/plots/{ladder,fixed_rank,traces_default}.png` |
| B $\lambda$ | `results/B/B_table.txt` | `results/B/plots/{ratio,rastrigin}.png` |
| C $\sigma_0$ | `results/C/C_table.txt` | `results/C/plots/{sigma0,rank}.png` |
| D Toleranz | `results/D/D_table.txt` | `results/D/plots/heatmap.png` |
| E Intervall | `results/E/E_table.txt` | `results/E/plots/{interval,rank,tradeoff}.png` |
| R Nachtrag | `results/R/R_table.txt` | `results/R/plots/ratio.png` |
| V14 offene Fragen auf 0.0.14 | `results/V14/V14_table.txt` | – |
| F Skalierung | `results/F/F_table.txt` | `results/F/plots/{iter_cost,time_n300,rank_n300,total_cost}.png` |

Rohdaten: `csv_data/results/<stufe>/` (git-ignoriert, nur lokal). Plan,
Aufbau und alle Einzelbefunde: `PLAN.md`.

Eigenschaften der Kovarianzmatrix (Symmetrie, positive Definitheit,
Kondition, Orthonormalität; Stufen K1 und K2): eigener Bericht
`BERICHT_KOVARIANZ.md`, Plan `PLAN_KOVARIANZ.md`.
