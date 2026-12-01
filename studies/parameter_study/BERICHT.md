# Abschlussbericht Parameterstudie DLR-CMA-ES (v0.0.13)

Stand: 27.11.2026. Grundlage: Stufen A–E und Nachtrag R, zusammen etwa 2580
Läufe, alle bei $n = 100$, Budget $3\cdot10^4 n$, Ziel $f < 10^{-8}$,
Startschrittweite $0{,}3\times$ Bereichsbreite (außer Stufe C). Aufbau und
Einzelergebnisse: `PLAN.md`, Abschnitte 3, 4 und 10.

**Code-Stand:** seamaze `ec782a1` (CMA-ES-Pfad korrigiert, Bootstrap-Schwelle
der Rangwahl weißgemacht). Die meisten Läufe stammen von `9c36985`; für sie
ist der Code gleich (72 von 72 Kontrollläufen bitgleich). Läufe mit
adaptivem Rang in A und B sind auf `ec782a1` neu gerechnet.

**Kennzeichnung:** `[numerical]` = durch eigene Läufe belegt (5 Seeds,
Rosenbrock 10); `[code]` = aus dem Quelltext; `[paper]` = aus Hansen,
arXiv:1604.00772; `[conjecture]` = nicht durch einen eigenen Lauf belegt.
Faktoren gelten ab 1,15 bzw. unter 0,87 als Effekt, auf Rosenbrock ab 1,3.
„CMA-ES" heißt immer die Bibliotheks-`CMAES` mit Intervall 1 (Label
`CMA-ES korr.`). „Standard" heißt DLR mit adaptivem Rang (tol $10^{-2}$) und
adaptivem Intervall.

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

## Rolle der festen Ränge

DLR wird normalerweise mit adaptivem Rang benutzt; nur diese Einstellung
(„Standard") beschreibt den Algorithmus, wie ein Anwender ihn einsetzt. Die
festen Ränge in dieser Studie sind **keine empfohlenen Einstellungen**,
sondern Vergleichsmaßstäbe. Jede Variante schaltet eine Ursache aus:

| Variante | Was sie ausschaltet | Vergleich | zeigt |
|---|---|---|---|
| CMA-ES | Niedrigrang-Darstellung und Rangwahl | – | Bezug |
| DLR voller Rang ($r = n$, fest) | Rangbeschränkung und Rangwahl | voller Rang / CMA-ES | Kosten der Darstellung, (a) |
| DLR bester fester Rang $r^\*$ | die Rangwahl | $r^\*$ / voller Rang | Kosten oder Nutzen des niedrigen Rangs, (a) |
| DLR adaptiv (Standard) | nichts | Standard / $r^\*$ | Kosten der Rangwahl, (b) |

$r^\*$ ist im Nachhinein aus den Ergebnissen von Stufe A gewählt und je
Funktion verschieden (Ellipsoid 1, Rotated Ellipsoid 50, Rosenbrock 5,
sonst 1). Ein Anwender kennt ihn vorher nicht. $r^\*$ zeigt deshalb, was
eine ideale Rangwahl erreichen könnte, nicht was DLR erreicht. Aussagen wie
„$r = 1$ ist auf dem Ellipsoid besser als CMA-ES" beschreiben diese
Möglichkeit; für den praktischen Vergleich mit CMA-ES zählt die Spalte
„DLR Standard".

## 1. Überblick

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

## 2. Zuordnung: Funktion × Parameter

| Funktion | Rang | $\lambda$ | $\sigma_0$ | Toleranz | Intervall |
|---|---|---|---|---|---|
| Sphere | kein Effekt | (c) | (c) | – | kein Effekt |
| Bent-Cigar, Discus | kein Effekt | (c) | (c) | kein Effekt (nur Bent-Cigar geprüft) | (c\*) |
| Ellipsoid | **(b)** Rangwahl; Darstellung hilft (0,68×) | (a) und (b) gegenläufig | (c) | **(b) strukturell** | (c\*), dazu (b) Automatik |
| Rotated Ellipsoid | **(a)** Darstellung, dazu (b) | **(a)** | (b) | **(b) strukturell** | (c\*), DLR unempfindlicher |
| Rosenbrock | Misserfolge (c), sonst kein Effekt | (b) | (c) | kein Effekt | (c\*) |
| Rastrigin | (c) | (c) | (c) | kein Effekt | (c) |

(c\*) = Eigenschaft der seamaze-Umsetzung des Intervalls, betrifft CMA-ES und
DLR gleich, siehe 3.5. „–" = nicht untersucht.

## 3. Befunde je Parameter

### 3.1 Rang (Stufe A)

- **Rotated Ellipsoid, (a):** Schon der volle Rang braucht mit Intervall 1
  3,45× so viele Evaluierungen wie CMA-ES (231k gegen 66,7k). Ein
  Niedrigrang verliert also nicht durch den Rang, sondern durch die
  Darstellung selbst. Die Rangwahl kostet zusätzlich 1,21× (adaptives
  Intervall) bzw. 1,38× (Intervall 1) gegenüber $r^\* = 50$ `[numerical]`.
- **Ellipsoid, (b):** Rang 1 reicht ($r=1$: 214k, voller Rang 211k, beide
  besser als CMA-ES mit 308k). Der adaptive Rang wächst aber im Mittel auf
  19 (adaptives Intervall) bzw. 24 (Intervall 1), am Ende auf 34 bzw. 65,
  und kostet 2,25× bzw. 1,32×
  gegenüber $r = 1$ `[numerical]`.
- **Rosenbrock:** Der volle Rang mit Intervall 1 ist so gut wie CMA-ES
  (394k, 10/10 gegen 8/10). Alle Fehlläufe enden im lokalen Minimum
  $f = 3{,}987$; ob ein Lauf dort landet, hängt am Startpunkt (bei
  $\lambda = 17$ immer die Seeds 0, 3, 4), also (c) `[numerical]`.

### 3.2 Populationsgröße $\lambda$ (Stufe B, Nachtrag R)

- **Rotated Ellipsoid, (a):** Der Abstand zu CMA-ES wächst mit $\lambda$,
  auch mit Intervall 1 und festem Rang: voller Rang 3,45 → 5,09,
  $r^\*=50$ 3,79 → 8,42, Standard (Intervall 1) 5,22 → 8,95 von
  $\lambda = 17$ bis 136 `[numerical]`. Das Intervall verstärkt den Anstieg
  nur beim vollen Rang. Warum die Darstellung mit $\lambda$ schlechter
  abschneidet, ist offen (Abschnitt 5).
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

### 3.3 Startschrittweite $\sigma_0$ (Stufe C, Nachtrag R)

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

### 3.4 Energietoleranz (Stufe D)

- **Keine Toleranz passt für alle Funktionen, (b) strukturell.** Der
  Ellipsoid braucht tol $\ge 0{,}1$ (dann 1,00× $r^\*$; bei 0,001 2,75×),
  der Rotated Ellipsoid tol $= 0{,}001$ (1,04×; bei 0,1 1,41×). Bei
  $\lambda = 68$ gilt dasselbe `[numerical]`.
- Die Toleranz steuert den Rang stark: Ellipsoid 39,6 → 1,9, Rotated
  Ellipsoid 8,6 → 1,9 von tol 0,001 bis 0,3. Über den Rang ändert sie auch
  das Intervall (3,6 → 1,0) und die Rechenzeit (Ellipsoid 311 s → 13 s)
  `[numerical]`.
- Bent-Cigar, Rosenbrock und Rastrigin reagieren nicht auf die Toleranz.
  Rosenbrock bleibt bei jeder Toleranz 7/10 mit denselben Fehl-Seeds
  `[numerical]`.

### 3.5 Update-Intervall (Stufe E)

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
  bei $r = 1$. Der hohe Rang aus 3.1 kostet also vor allem Rechenzeit, (b).
  DLR mit vollem Rang ist bei $n = 100$ pro Iteration doppelt so teuer wie
  CMA-ES (3,1–3,3 gegen 1,5 ms) `[numerical]`.

## 4. Vergleich mit v0.0.12

Quelle: `ZWISCHENBERICHT.md`, `results_v0012/` (Stand `55e4c75`, feste
Rauschschwelle 0,02, Decay $1-c_1-c_\mu$, Budget $10^4 n$).

| Frage | v0.0.12 | v0.0.13 | Bewertung |
|---|---|---|---|
| Rotated Ellipsoid, voller Rang / CMA-ES (Intervall 1) | 3,31× | 3,45× | gleich, (a) bestätigt |
| Ellipsoid, voller Rang / CMA-ES | 0,69× | 0,68× | gleich, weiter ungeklärt |
| Ellipsoid, adaptiver Rang (Intervall 1) | mittlerer Rang 66, Endrang 86; 1,35× $r=1$ | mittlerer Rang 24, Endrang 65; 1,32× $r=1$ | Rang wächst später, die Kosten bleiben |
| Ellipsoid, hohe Toleranz | tol 0,3: 0,31× Standard | tol $\ge 0{,}1$ = $r^\*$ | gleich |
| CMA-ES-Pfad | Fehler gefunden | in `ec782a1` behoben | erledigt |
| Intervall | „Eigenschaft der Kovarianz-Adaption" | Eigenschaft der seamaze-Umsetzung | korrigiert |
| Rosenbrock | lokales Minimum $3{,}987$, startpunktabhängig | ebenso | gleich |

Der wichtigste Unterschied: Mit Bootstrap und Hysterese wächst der Rang auf
dem Ellipsoid später, der mittlere Rang sinkt von 66 auf 24. Am Ende ist er
aber wieder hoch (Endrang 65), und die Mehrkosten gegenüber $r = 1$ bleiben
fast gleich (1,32× statt 1,35×). Die Zuordnung (b) ändert sich nicht
`[numerical]`; Mittelwerte über 5 Seeds bei Intervall 1, v0.0.12 aus
`results_v0012/stage1/`.

## 5. Offene Fragen

**Befunde ohne Erklärung:**

1. **Warum verliert die Darstellung auf dem Rotated Ellipsoid, und warum mit
   $\lambda$ mehr?** In v0.0.12 lag der Verlust daran, dass $\psi$ nicht am
   Kern-Update teilnimmt (Variante `psifold` war dort gleich CMA-ES). Für
   v0.0.13 ist das nicht erneut geprüft. Dass der Abstand mit $\lambda$
   wächst, könnte an $c_\mu$ liegen, das mit $\mu_{\rm eff}$ steigt
   `[conjecture]`.
2. **Warum ist der volle Rang auf dem Ellipsoid besser als CMA-ES (0,68×)?**
   Eine Rauschmessung auf dem alten Stand `5f688e3` zeigte: Beim vollen
   Rang wird der Low-Rank-Teil spät oft herunterskaliert, $\psi$ übernimmt
   die Varianz, die Korrelationen fallen, und genau dann wird DLR schneller
   als CMA-ES. Das ist ein zeitliches Zusammentreffen, kein Nachweis, und
   auf v0.0.13 nicht wiederholt `[conjecture]`.

**Vermutungen zur Rangwahl auf dem Ellipsoid:**

3. Auf dem alten Stand baut die Kovarianz in der Anpassungsphase
   systematische Korrelationen bis 0,17 auf, 6-mal über dem Schätzrauschen,
   bei CMA-ES genauso. Die Rangwahl folgt dieser vorübergehenden Struktur.
   Eine Rauschschwelle trennt Rauschen von Struktur, aber nicht nützliche
   von vorübergehender Struktur.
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

**Grenzen der Studie:**

5. Nur $n = 100$; Skalierung (Stufe F) nicht gerechnet.
6. Läufe in einem lokalen Minimum (Rastrigin, Rosenbrock-Fehlläufe) laufen
   wegen `tolerance = 0` bis zum Budget. Ränge und Zeiten dieser Läufe
   beschreiben vor allem die Stagnation.
7. Rosenbrock mit 10 Seeds: Faktoren unter 1,3 sind nicht belastbar.
   Rechenzeiten aus `E_timing` beruhen auf einem Seed.

## 6. Dateien (relativ zu `studies/parameter_study/`)

| Stufe | Tabelle | Plots |
|---|---|---|
| A Rang | `results/A/A_table.txt` | `results/A/plots/{ladder,fixed_rank,traces_default}.png` |
| B $\lambda$ | `results/B/B_table.txt` | `results/B/plots/{ratio,rastrigin}.png` |
| C $\sigma_0$ | `results/C/C_table.txt` | `results/C/plots/{sigma0,rank}.png` |
| D Toleranz | `results/D/D_table.txt` | `results/D/plots/heatmap.png` |
| E Intervall | `results/E/E_table.txt` | `results/E/plots/{interval,rank,tradeoff}.png` |
| R Nachtrag | `results/R/R_table.txt` | `results/R/plots/ratio.png` |

Rohdaten: `csv_data/results/<stufe>/` (git-ignoriert, nur lokal). Plan,
Aufbau und alle Einzelbefunde: `PLAN.md`.

Eigenschaften der Kovarianzmatrix (Symmetrie, positive Definitheit,
Kondition, Orthonormalität; Stufen K1 und K2): eigener Bericht
`BERICHT_KOVARIANZ.md`, Plan `PLAN_KOVARIANZ.md`.
