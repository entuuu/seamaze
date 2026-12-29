# Plan: DLR-CMA-ES gegen LM-MA-ES bei $n=1000$ (Stufen V0–V2)

Stand: 28.12.2026, vor dem ersten Lauf geprüft und korrigiert (Abschnitt 7).
**V0 gerechnet, Prüfung 2 nicht bestanden** (Abschnitt 8); V1 mit der Regel aus
Abschnitt 8 gerechnet (Abschnitt 9). **V2 am 29.12.2026 fertig, Vergleich
abgeschlossen: Ergebnis in Abschnitt 10, DLR Standard gegen LM-MA-ES in Abschnitt 11.** Abschließender Vergleich, keine
weitere Verbesserung am Algorithmus.

## 1. Frage

**Wo steht DLR-CMA-ES bei $n=1000$ gegen LM-MA-ES, über eine breite Auswahl von
Funktionen?** LM-MA-ES (Loshchilov, Glasmachers, Beyer) ist für großes $n$
gebaut und liegt in der Bibliothek; in den bisherigen Studien kommt es nicht
vor. Nebenfrage: Was bringt Regel A gegenüber DLR Standard auf Funktionen, die
beim Einstellen nicht dabei waren?

Keine einzelne Funktion entscheidet (Regeln in Abschnitt 4).

## 2. Verfahren

| Kürzel | Verfahren |
|---|---|
| **A** | DLR mit Regel A (Raten aus $n$ und Rang), Update in jeder Generation, Quantil 0,95, Reskalierung; wie in T11a (Hauptstufe bei $n=1000$) |
| **S** | DLR Standard: Bibliothek mit adaptivem Rang und automatischem Intervall, ohne Reskalierung; gerechnet über `dlr_variant_tune` mit Standardwerten (bitweise gleich, `idcheck`) |
| **L** | LM-MA-ES: Bibliothek mit Standardwerten (24 Speichervektoren) |

- **Rangobergrenze 20 für A und S.** Ohne sie lief der Rang auf dem Ellipsoid
  bei $n=300$ bis 222. L hat mit 24 Vektoren einen ähnlich großen Speicher.
- **Gemeinsam:** $\lambda=24$, Startpunkt zufällig im Suchbereich und je Seed
  gleich, $\sigma_0=0{,}3\times$ Breite, Ziel $10^{-8}$, kein Gradient, Abbruch bei
  Stillstand aus.
- **CMA-ES fehlt:** 343 ms je Generation (28 ms mit seltenem Update) `[numerical]`
  (F1, Zeit je Iteration). Ein Lauf mit 30 Mio. Evaluierungen dauerte rund
  120 h bzw. 10 h. Vorhanden ist nur die Sphere (F3: 115 Tsd. Evaluierungen, 36 min).

## 3. Funktionen (vorab festgelegt)

| Gruppe | Funktionen |
|---|---|
| **G1** achsenparallel | Sphere, Ellipsoid, Discus, Bent-Cigar, Sum of Different Powers |
| **G2** dieselben gedreht | Ellipsoid, Discus, Bent-Cigar, Sum of Different Powers, je $f(Rx)$ |
| **G3** abhängige Koordinaten | Rosenbrock, Doppelsumme (heißt in seamaze `RotatedEllipsoid`) |
| **G4** multimodal | Rastrigin, Ackley, Griewank |

**Budget** nach dem Bedarf von LM-MA-ES im Paper, damit L nicht kurz vor dem Ziel
abgeschnitten wird. Abgelesen aus arXiv:1705.06693, Abbildung 3, $n=1024$, Ziel
$10^{-10}$ `[paper]`, auf etwa 10 % genau:

| Funktion | Bedarf von L im Paper | Budget |
|---|---|---|
| Ellipsoid (auch gedreht) | 16 Mio. | $3\cdot10^4n$ = 30 Mio. |
| Rosenbrock | 14 Mio. | 30 Mio. |
| Doppelsumme | nicht im Paper | 30 Mio. |
| Discus | 5 Mio. | $10^4n$ = 10 Mio. |
| Bent-Cigar, Sum of Different Powers | je 2 Mio. | 10 Mio. |
| Sphere | 0,08 Mio. | 10 Mio. |
| Rastrigin, Ackley, Griewank | nicht im Paper | $2\cdot10^3n$ = 2 Mio. |

- **Warum G2:** Die meisten Funktionen der Bibliothek sind achsenparallel. Das
  begünstigt DLR, weil $\psi$ genau diese Struktur abbildet. LM-MA-ES hängt nicht
  von der Drehung ab `[paper]` (arXiv:1705.06693, Abschnitt 3). Ohne G2 wäre der
  Vergleich unfair.
- **Drehung $R$:** zufällige Vorzeichen, zufällige Reihenfolge, dann eine
  orthonormale Kosinustransformation (`scipy.fft.dct`). $R$ ist orthogonal
  (Fehler $7\cdot10^{-16}$) und kostet nur 0,65 ms je Generation. $R$ ist für alle
  Verfahren und Seeds gleich.
- **G4** hat ein kleineres Budget, weil Rastrigin bisher früh stehen blieb und
  dort nur der erreichte Wert zählt.
- **Nicht dabei:** Schwefel und Styblinski-Tang (Ziel $10^{-8}$ passt nicht, bei
  Schwefel stören die weggelassenen Schranken), Linear Slope (ohne Schranken
  unbeschränkt), Rotated Rastrigin (nur blockweise gedreht).

**Seeds 10, 11, 12** (bei $n=1000$ noch nicht benutzt).

## 4. Auswertung (vor dem Rechnen festgelegt)

**Je Funktion**, A gegen L und A gegen S (je 3 Seeds):

1. Beide lösen mindestens einen Lauf: Es gewinnt der ERT (Evaluierungen aller
   Läufe durch Zahl der gelösten), wenn er mindestens um Faktor 1,25 kleiner
   ist, sonst unentschieden. Nicht gelöste Läufe erhöhen den ERT von selbst.
2. Nur einer löst: Er gewinnt, wenn er mindestens 2 von 3 löst. Bei nur einem
   gelösten Lauf unentschieden.
3. Keiner löst: Es gewinnt, wessen Median des besten Werts mindestens um
   Faktor 10 kleiner ist (G4: 1,25), sonst unentschieden.

Abbrüche (Kondition, singuläre Matrix) gelten als nicht gelöst und werden
einzeln aufgeführt.

**Je Gruppe:** Es gewinnt, wer mehr Funktionen gewinnt; bei Gleichstand
unentschieden.

**Gesamt** (genauso für A gegen S):

| Ergebnis | Aussage |
|---|---|
| A gewinnt mindestens 3 Gruppen | A ist bei $n=1000$ insgesamt vorzuziehen |
| L gewinnt mindestens 3 Gruppen | L ist insgesamt vorzuziehen |
| sonst | hängt vom Funktionstyp ab; es wird je Gruppe berichtet |

- **Schwäche von DLR** heißt nur, wenn A auf mindestens 3 Funktionen aus
  mindestens 2 Gruppen gegen L verliert und dort dasselbe Verhalten zeigt
  (zum Beispiel Abbruch oder Stillstand). Nur das wäre Anlass für eine Änderung.
- **Zusätzlich berichtet:** Rechenzeit, Verlauf von $f$ über den Evaluierungen,
  Rang.

**Grenzen:**
- 3 Seeds zeigen nur große Unterschiede. Rosenbrock hängt stark vom Startpunkt
  ab und bleibt deshalb unsicher.
- Einstellungen von A (Quantil, Updates, Reskalierung) wurden bei $n=100$
  auch an Funktionen aus G1 und G3 gewählt; L läuft ungetunt. Deshalb wird G2
  zusammen mit Rastrigin und Griewank noch einmal getrennt berichtet.

## 5. Laufzeit

Gemessen bei $n=1000$, ein Prozess `[numerical]`:

| | ms je Generation | 30 Mio. Evaluierungen (1,25 Mio. Generationen) |
|---|---|---|
| L | 3,4–3,9 | 71–81 min |
| S (Rang klein) | 1,9–2,9 | 40–60 min |
| A (Rang 1–4) | 3,2–3,6 | 67–75 min |
| A (Rang dauerhaft 20) | 13 | 270 min |
| Zuschlag für die Drehung | 0,65 | 14 min |

Die Zeiten für A stammen aus T11p (Zeitpilot), die für S aus der neuen Messung
und F1/F3, die für L aus der neuen Messung.

| Stufe | Inhalt | Läufe | erwartet, 5 Prozesse | höchstens |
|---|---|---|---|---|
| **V0** | Prüfungen (Abschnitt 6) | 36 | 5–10 min | 30 min |
| **V1** | alle 14 Funktionen, 3 Verfahren, Seed 10 | 42 | **3–4 h** | 10 h |
| **V2** | Seeds 11, 12 | 84 | **6–8 h** | 19 h |

- **Erwartet** `[conjecture]`: L braucht so viel wie im Paper, auf der Doppelsumme
  das volle Budget. A löst G1 wie in T11a und den gedrehten Bent-Cigar, bricht auf
  der Doppelsumme ab wie in T11b und braucht sonst das volle Budget. S braucht
  das volle Budget auf beiden Ellipsoiden, G3, dem gedrehten Discus und der
  gedrehten Sum of Different Powers.
- **Höchstens:** alle Läufe mit vollem Budget und A dauerhaft bei Rang 20.
- Nach V1 wird die Zeit für V2 aus den echten Läufen neu berechnet.

## 6. Stufen und Prüfungen

**V0, vor dem ersten großen Lauf:**
1. `_Tracker` in `study.py` liest `_update_interval`, das LM-MA-ES nicht hat.
   Nötig ist ein Ersatzwert 1. Danach prüfen, dass ein vorhandener DLR-Lauf
   bitweise gleich bleibt.
2. LM-MA-ES gegen das Paper: Speicher, $c_\sigma$, $c_{d,i}$, $c_{c,i}$ stimmen
   überein `[code]`. Die Schrittweite nutzt $\|p_\sigma\|/\chi_n-1$ und eine
   Dämpfung statt $\tfrac12(\|p_\sigma\|^2/n-1)$; nahe am Gleichgewicht ist das bei
   $n=1000$ bis auf rund 5 % dasselbe. Test mit den Einstellungen des Papers
   ($n=128$, Start in $[-5,5]^n$, $\sigma_0=3$, Ziel $10^{-10}$, Median aus 5 Seeds):

   | | Sphere | Ellipsoid | Discus | Bent-Cigar | Sum of Diff. Powers | Rosenbrock |
   |---|---|---|---|---|---|---|
   | Paper, abgelesen (Tsd.) | 10 | 2000 | 1500 | 330 | 160 | 370 |

   Bestanden, wenn alle Funktionen mindestens 3 von 5 Läufen lösen und der Median
   höchstens um Faktor 1,5 vom Paper abweicht. Rosenbrock wird nur berichtet
   (lokales Minimum).
3. Drehung: L auf dem gedrehten Ellipsoid, sonst gleich. Der Median darf
   höchstens um Faktor 1,25 vom ungedrehten abweichen.

Scheitert 2 oder 3, wird nicht weitergerechnet, sondern berichtet.

**V1:** Bericht und Zeitschätzung, **keine Wertung** (nur ein Seed), dann
Rückfrage.
**V2:** Auswertung nach Abschnitt 4, dann ist der Vergleich fertig.

**Bewusst nicht enthalten:** neue Varianten, andere $\lambda$, Nachstellen
einzelner Funktionen. Ein Vergleich mit CMA-ES wäre bei $n=300$ möglich (Läufe
aus T8c vorhanden, es fehlte nur L), aber nur auf Nachfrage.

## 7. Korrekturen vor dem Start (28.12.2026)

- **Budget:** Vorher 10 Mio. für alle Funktionen in G1 bis G3. Damit wäre L auf
  beiden Ellipsoiden und Rosenbrock vor dem Ziel abgebrochen worden, der
  Vergleich also zugunsten von A verzerrt.
- **Regel je Funktion:** Vorher gewann, wer mehr Läufe löst. Bei 3 Seeds hätte
  ein einziger Lauf (3 gegen 2) entschieden, auch gegen den ERT.
- **Prüfung von L:** Vorher nur „löst“. Jetzt gegen die Zahlen im Paper.
- **Laufzeit:** L löst laut Paper vieles, dafür ist das Budget größer. Erwartet
  sind zusammen 9–12 h statt 6–8 h.

## 8. Ergebnis V0 (28.12.2026)

Prüfungen 1 (Lauf bitweise gleich) und 3 (gedreht/ungedreht 0,98) bestanden.
**Prüfung 2 nicht bestanden** `[numerical]` (`results/V0/V0_check.txt`), $n=128$,
Median aus 5 Seeds bis $10^{-10}$:

| | gelöst | gemessen (Tsd.) | Paper, abgelesen (Tsd.) | Verhältnis |
|---|---|---|---|---|
| Sphere | 5/5 | 17 | 10 | 1,71 |
| Ellipsoid | 5/5 | 3278 | 2000 | 1,64 |
| Discus | **0/5** | über 3840 | 1500 | – |
| Bent-Cigar | 5/5 | 395 | 330 | 1,20 |
| Sum of Diff. Powers | 5/5 | 472 | 160 | 2,95 |
| Rosenbrock | 4/5 | 447 | 370 | 1,21 |

**Ursache: nicht die Bibliothek.** Eine eigene Abschrift von Algorithmus 1 aus dem
Paper (`analysis/check_lmma_reference.py`, Ausgabe `results/V0/lmma_reference.txt`)
verhält sich auf Sphere, Sum of Different Powers, Bent-Cigar und Discus fast wie die
Bibliothek `[numerical]`. Zwei fremde Implementierungen (pypop7 und das Paket
`lmmaes` nach dem Code von Glasmachers) verwenden dieselben Raten `[code]`. Die
Kurven im Paper lassen sich mit dem veröffentlichten Algorithmus also nicht
erreichen; warum, ist offen.

**Festgelegt vor V1 (mit OK des Nutzers):** L unverändert aus der Bibliothek, dazu
die Zahlen aus dem Paper als zweite Vergleichsspalte. „A gewinnt gegen L“ gilt auf
einer Funktion nur, wenn A auch gegen den Wert aus dem Paper um Faktor 1,25 vorn
liegt, soweit es einen gibt. Die Werte im Paper gelten bis $10^{-10}$, unsere bis
$10^{-8}$; das hilft A etwas und wird dazugeschrieben. Budget und Laufzeit bleiben: 3–4 h für V1.

## 9. Zwischenbericht V1 (29.12.2026, Seed 10, keine Wertung)

42/42 Läufe fertig, kein Programmfehler, 3,2 h `[numerical]`. Tabelle und Bilder:
`results/V1/V_table.txt`, `V_evals.png`, `V_curves.png` (`analysis/analyze_V.py V1`).
Evaluierungen bis $10^{-8}$; „–“: nicht gelöst, dahinter der beste Wert.

| Funktion | A (DLR, Regel A) | S (DLR Standard) | L (LM-MA-ES) | L im Paper |
|---|---|---|---|---|
| Sphere | 113 Tsd. | 115 Tsd. | 86 Tsd. | 80 Tsd. |
| Ellipsoid | 0,73 Mio. | – ($3\cdot10^{-5}$) | 18,8 Mio. | 16 Mio. |
| Discus | 0,14 Mio. | 3,7 Mio. | – (0,33) | 5 Mio. |
| Bent-Cigar | 0,26 Mio. | 0,35 Mio. | 1,8 Mio. | 2 Mio. |
| Sum of Diff. Powers | 0,23 Mio. | 3,2 Mio. | 1,3 Mio. | 2 Mio. |
| Ellipsoid, gedreht | – (43, Abbruch Kondition) | – (131) | 18,6 Mio. | 16 Mio. |
| Discus, gedreht | – (0,13) | – (959) | – (0,34) | 5 Mio. |
| Bent-Cigar, gedreht | 0,28 Mio. | 0,36 Mio. | 1,9 Mio. | 2 Mio. |
| Sum of Diff. Powers, gedreht | 2,3 Mio. | 2,8 Mio. | 1,2 Mio. | 2 Mio. |
| Rosenbrock | – (3,99, lokales Minimum) | – (514) | 7,5 Mio. | 14 Mio. |
| Doppelsumme | – (500, Abbruch Kondition) | 28,9 Mio. | 24,0 Mio. | – |
| Rastrigin | – (4610) | – (5609) | – (4093) | – |
| Ackley | – (1,04) | – (1,08) | – (1,71) | – |
| Griewank | 0,11 Mio. | 0,21 Mio. | 0,16 Mio. | – |

- Auf dem gedrehten Discus sinken A und L beim Ende des Budgets noch steil: Dort
  entscheidet das Budget, nicht das Verfahren. Das Budget bleibt trotzdem für V2
  gleich und wird bei der Wertung dazugeschrieben.
- **Zeit für V2:** doppelt so viele Läufe wie V1, also rund 6,5 h.

**Klarstellungen zur Regel aus Abschnitt 8.** Festgelegt nach V1, aber bevor ein
Lauf aus V2 fertig war:
- Die Paper-Werte gelten auch für die gedrehten Funktionen, weil L nicht von der
  Drehung abhängt.
- Die Paper-Regel gilt auch, wenn nur A löst. Verglichen wird der ERT von A.
- Löst A eine Funktion gar nicht, kann A dort nicht gewinnen, falls es einen
  Paper-Wert gibt.

## 10. Ergebnis (29.12.2026, V1 und V2, Seeds 10–12)

**Wer vorn liegt, hängt vom Funktionstyp ab.** DLR mit Regel A (A) gewinnt gegen
LM-MA-ES (L) eine Gruppe, L gewinnt zwei, eine ist unentschieden `[numerical]`.

126/126 Läufe; einer endete mit einer singulären Matrix (A, Doppelsumme, Seed 11) und
zählt als nicht gelöst. Ausgaben: `results/V/V_table.txt`, `V_evals.png`,
`V_curves.png` (`analysis/analyze_V.py V1 V2`). ERT in Mio. Evaluierungen, dahinter
gelöste Läufe, wenn nicht 3/3:

| Funktion | A (DLR, Regel A) | S (DLR Standard) | L (LM-MA-ES) | A gegen L | A gegen S |
|---|---|---|---|---|---|
| Sphere | 0,113 | 0,115 | 0,085 | L | – |
| Ellipsoid | 0,69 | 0/3 | 18,3 | **A** | **A** |
| Discus | 0,14 | 3,69 | 0/3 | **A** | **A** |
| Bent-Cigar | 0,27 | 0,35 | 1,82 | **A** | **A** |
| Sum of Diff. Powers | 0,23 | 2,95 | 1,30 | **A** | **A** |
| Ellipsoid, gedreht | 0/3 | 0/3 | 18,7 | L | – |
| Discus, gedreht | 0/3 | 0/3 | 0/3 | – | **A** |
| Bent-Cigar, gedreht | 0,28 | 0,36 | 1,83 | **A** | **A** |
| Sum of Diff. Powers, gedreht | 2,49 | 3,47 | 1,27 | L | **A** |
| Rosenbrock | 35,3 (1/3) | 86,6 (1/3) | 13,5 | L | **A** |
| Doppelsumme | 0/3 | 28,3 | 24,0 | L | S |
| Rastrigin | 0/3 | 0/3 | 0/3 | – | **A** |
| Ackley | 0/3 | 0/3 | 0/3 | **A** | – |
| Griewank | 1,10 (2/3) | 0,21 | 0,16 | L | S |

| Gruppe | A gegen L | A gegen S |
|---|---|---|
| G1 achsenparallel | **A** (4:1) | **A** (4:0) |
| G2 gedreht | **L** (1:2) | **A** (3:0) |
| G3 abhängige Koordinaten | **L** (0:2) | – (1:1) |
| G4 multimodal | – (1:1) | – (1:1) |
| **Gesamt** | hängt vom Funktionstyp ab | hängt vom Funktionstyp ab |

Auf den Funktionen, die beim Einstellen nicht benutzt wurden (G2, Rastrigin,
Griewank): A gegen L 1:3 bei 2 Unentschieden, A gegen S 4:1 bei einem Unentschieden.

- **Vorteil von A nur mit passenden Achsen oder kleinem Rang.** Achsenparallel ist A auf
  Ellipsoid, Bent-Cigar und Sum of Different Powers um Faktor 5,7–26,6 sparsamer als L
  (Sphere: L um 1,3 sparsamer; Discus: nur A löst). Gedreht bleibt das nur beim Bent-Cigar (6,7), der
  mit Rang 1 bis 2 auskommt. Passend zur Diagonalen $\psi$, die an den Achsen hängt
  `[conjecture]`.
- **A bricht ab, wenn beides fehlt:** 3/3 auf dem gedrehten Ellipsoid und 3/3 auf der
  Doppelsumme, bei mittlerem Rang 3–5. S löst die Doppelsumme 3/3; der Abbruch gehört dort also
  zu Regel A mit Update in jeder Generation und Reskalierung, nicht zur Darstellung.
- **Schwäche von DLR nach Abschnitt 4:** A verliert 6 Funktionen aus 4 Gruppen, aber
  nicht mit demselben Verhalten: Abbruch auf 2 Funktionen, Festlaufen bei zu kleinem
  $\sigma$ auf 2 (Rosenbrock 2/3, Griewank 1/3), nur langsamer auf 2 (Sphere, gedrehte
  Sum of Different Powers). Das Kriterium (3 Funktionen, gleiches Verhalten) ist
  nicht erfüllt.

**Grenzen:**
- Griewank hängt an einem einzigen Lauf (Seed 12, fest bei $f=0{,}0099$). Die beiden
  anderen Läufe von A sind schneller als L. Auch mit A als Sieger stünde es 2:2
  Gruppen, die Gesamtaussage bliebe.
- Gedrehter Discus: Alle Verfahren sinken am Ende des Budgets noch; mehr Budget könnte
  das Unentschieden ändern.
- A und S unterscheiden sich in Raten, Intervall und Reskalierung. Der Vergleich A
  gegen S misst alles zusammen.
- 3 Seeds, nur $n=1000$, Rangobergrenze 20.

## 11. Nachtrag: DLR Standard gegen LM-MA-ES (29.12.2026)

**LM-MA-ES (L) ist bei $n=1000$ insgesamt vorzuziehen: L gewinnt alle vier Gruppen gegen
DLR Standard (S)** `[numerical]`. Dieses Paar stand nicht im Plan und kam erst nach V2 dazu.
Regeln aus den Abschnitten 4 und 8 unverändert, die Paper-Regel gilt entsprechend für S.

| Gruppe | S : L | S gewinnt | L gewinnt |
|---|---|---|---|
| G1 achsenparallel | 2 : 3 | Bent-Cigar (5,2), Discus (nur S löst) | Ellipsoid (nur L löst), Sum of Diff. Powers (2,3), Sphere (1,35) |
| G2 gedreht | 1 : 3 | Bent-Cigar (5,2) | Ellipsoid (nur L löst), Sum of Diff. Powers (2,7), Discus (keiner löst, L endet tiefer) |
| G3 abhängige Koordinaten | 0 : 1 | – | Rosenbrock (6,4; S löst 1/3, L 3/3) |
| G4 multimodal | 1 : 2 | Ackley (keiner löst, S endet tiefer) | Griewank (1,3), Rastrigin (keiner löst, L endet tiefer) |

In Klammern: Faktor im ERT. Doppelsumme unentschieden (1,18 zugunsten von L).

- **G1 ist knapp:** Die Sphere entscheidet (1,35 bei einer Grenze von 1,25). Auch ohne G1
  hätte L drei Gruppen.
- **Grenze:** S lief mit Rangobergrenze 20. Der Vergleich gilt nicht für die Bibliothek
  ohne Obergrenze.
