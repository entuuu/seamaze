# Plan: CMA-ES, DLR Standard und LM-MA-ES bei $n=300$ (Stufen V3, V4)

Stand: 29.12.2026, **V3 fertig (Abschnitt 9), V4 (Rosenbrock) bis auf einen Lauf
fertig (Abschnitt 10)**. V2 (Vergleich bei $n=1000$, Seeds 11 und 12) ist fertig. Ergänzt `PLAN_VERGLEICH.md`.

## 1. Frage

**Wo steht der aktuelle DLR-CMA-ES zwischen CMA-ES und LM-MA-ES, bei Evaluierungen
und bei der Rechenzeit?** Punkt 1 der Ausschreibung verlangt den Vergleich mit
beiden. Bisher fehlt immer einer: bei $n=1000$ CMA-ES (zu teuer), bei $n=100$ und 300
LM-MA-ES. $n=300$ ist die größte Dimension, bei der alle drei bezahlbar sind.

Geprüft wird der Algorithmus, wie er ist. Regel A (Lernraten aus $n$ und Rang) und Iso
(Variante mit einem gemeinsamen Restwert) kommen nicht vor.

## 2. Verfahren und Einstellungen

| Kürzel | Verfahren |
|---|---|
| **C** | CMA-ES der Bibliothek, Update in jeder Generation |
| **S** | DLR Standard: Bibliothek, adaptiver Rang (Toleranz $10^{-2}$), automatisches Intervall, **keine** Rangobergrenze |
| **L** | LM-MA-ES der Bibliothek, Standardwerte |

Alles wie in F2 (Skalierung, Läufe bis zum Ziel bei $n=300$), damit dessen Läufe
gelten: $\lambda=21$, Ziel $10^{-8}$, Budget $3\cdot10^4n$ = 9 Mio. Evaluierungen,
$\sigma_0=0{,}3\times$ Breite, gleicher Startpunkt je Seed, 5 Prozesse.

**Unterschied zu V1/V2:** Dort hat S eine Rangobergrenze von 20, und das Budget hängt
von der Funktion ab. Zahlen aus beiden Vergleichen nicht mischen.

## 3. Funktionen und Läufe

„Doppelsumme“ heißt in seamaze `RotatedEllipsoid`. „Gedreht“ heißt $f(Rx)$ mit
demselben Drehtyp wie in V1 (`_Turned` in `study_tune.py`).

| Funktion | C | S | L |
|---|---|---|---|
| Sphere, Bent-Cigar, Discus, Ellipsoid, Doppelsumme | vorhanden (F2) | vorhanden (F2) | **neu** |
| Bent-Cigar, Discus, Ellipsoid, je gedreht | **neu** | **neu** | **neu** |
| Rosenbrock (V4) | **neu** | **neu** | **neu** |

- **V3:** Seeds 0–2 wie F2. Neu: $15+27=42$ Läufe.
- **V4:** Rosenbrock, Seeds 210–214 wie T8c (Ratenregeln bei $n=300$). 15 Läufe. Eigene
  Stufe, weil sie wegen des lokalen Minimums mehr Seeds braucht und relativ teuer ist.
- **Warum die gedrehten Funktionen:** Die Diagonale $\psi$ hängt an den Achsen. Ohne
  Drehung wäre der Vergleich zugunsten von S verzerrt.
- **Warum C auch gedreht:** C sollte dort so viel brauchen wie ungedreht. Der Startpunkt
  wird aber nicht mitgedreht, die Läufe sind also nicht dieselben. Die Messung kostet
  nur rund 25 min.

## 4. Laufzeit

Es gab **keinen Zeitpiloten** für L bei $n=300$, weil V2 noch rechnet. Grundlage:

| | ms je Generation | Herkunft |
|---|---|---|
| L | 1,3 | interpoliert `[conjecture]` zwischen 0,59 ($n=128$, V0) und 3,8 ($n=1000$, V1) |
| S, Rang bis 15 | 2,1–2,3 | gemessen in F2, Doppelsumme `[numerical]` |
| S, Rang bis 70 | 4,6–8,4 | gemessen in F2, Ellipsoid `[numerical]` |
| C | 16–23 | gemessen in F2 `[numerical]` |
| Zuschlag für die Drehung | 0,5–0,6 | interpoliert aus V0 und V1 `[conjecture]` |

Volles Budget sind 429 Tsd. Generationen: bei L rund 9 min, gedreht 14 min; bei S mit
kleinem Rang gedreht 19 min, mit hohem Rang rund 64 min.

| Stufe | Läufe | erwartet `[conjecture]` | ungünstig |
|---|---|---|---|
| **V3** | 42 | **1–1,5 h** | 3–3,5 h |
| **V4** | 15 | **1–1,5 h** | 4 h |

- **Annahmen für „erwartet“:** L braucht auf dem Ellipsoid rund 6,4 Mio. Evaluierungen
  (interpoliert), auf Discus und der Doppelsumme das volle Budget. S löst den gedrehten
  Discus und Ellipsoid nicht und bleibt bei kleinem Rang. C braucht gedreht so viel wie
  ungedreht. Auf Rosenbrock braucht C rund 3 Mio. Evaluierungen.
- **„Ungünstig“** heißt: S und L schöpfen überall das Budget aus, S bei hohem Rang; in V4
  schöpft auch C das Budget aus.

## 5. Prüfungen vor dem Start (wenige Minuten)

1. S und C auf der Sphere, $n=300$, Seed 0: Evaluierungen und Endwert bitweise gleich
   wie in F2. Sonst gelten die alten Läufe nicht als Vergleich.
2. L startet beim selben Punkt wie S und C.
3. Drehung bei $n=300$ orthogonal bis auf Rundung.
4. Zeit je Generation von L über 2000 Generationen. Ergibt sich für V3 mehr als 2 h,
   melde ich mich vor dem Start.

Scheitert 1, 2 oder 3, wird nicht gerechnet, sondern berichtet.

**Ergebnis (29.12.2026):** 1 bis 3 bestanden: S und C bitweise gleich wie in F2, gleicher
Startpunkt, Drehung orthogonal (Fehler $7\cdot10^{-16}$) `[numerical]`. L braucht 1,07 ms je
Generation, gedreht 1,60 ms (ein Prozess), also etwas weniger als in Abschnitt 4
angenommen. Die Schätzung für V3 bleibt bei 1–1,5 h.

## 6. Auswertung (vor dem Rechnen festgelegt)

ERT = Evaluierungen aller Läufe / Zahl der gelösten Läufe. Verglichen werden **S gegen
C**, **S gegen L** und **L gegen C**, je Funktion aus V3:

1. Beide lösen mindestens einen Lauf: Besser ist der kleinere ERT, wenn der Unterschied
   mindestens Faktor 1,25 beträgt, sonst gleichauf.
2. Nur einer löst: Er ist besser, wenn er mindestens 2 von 3 löst, sonst offen.
3. Keiner löst: Berichtet wird der beste Wert, ohne Urteil.

- **Rechenzeit:** Zeit aller Läufe / Zahl der gelösten, gleiche Regeln, Faktor 1,5.
  Der Bezug ist C mit Update in jeder Generation; mit seltenerer Zerlegung wäre C
  schneller. F2 lief an einem anderen Tag, deshalb die gröbere Grenze.
- **Achsenparallel und gedreht** werden getrennt berichtet.
- **Rosenbrock (V4)** wird nur berichtet: Erfolge, ERT, Endwert der Fehlläufe.
- **Kein Gesamtsieger.** Das Ergebnis ist eine Tabelle je Funktion mit den drei Paaren.
- Eine Drehung ändert ein Verfahren „deutlich“, wenn sein ERT sich um mehr als Faktor
  1,25 ändert oder es nur noch in einer der beiden Fassungen löst.

**Vorhersagen** `[conjecture]`:
- P1: Achsenparallel ist S auf Bent-Cigar und Discus besser als L, auf dem Ellipsoid
  höchstens doppelt so gut.
- P2: Gedreht löst S Discus und Ellipsoid nicht; L löst den Ellipsoid.
- P3: C braucht auf jeder Funktion außer der Sphere weniger Evaluierungen als L. Bis
  zum Ziel ist L trotzdem auf Bent-Cigar und Ellipsoid schneller.

## 7. Grenzen

- 3 Seeds zeigen nur große Unterschiede.
- **L ist langsamer als in seinem Paper:** bei $n=128$ um 1,2 bis 2,95, Discus nicht
  gelöst (`PLAN_VERGLEICH.md`, Abschnitt 8). Für $n=300$ gibt es hier keinen
  abgelesenen Paper-Wert zum Gegenprüfen. Aussagen gelten für die seamaze-Fassung.
- Auf Discus könnte bei L das Budget entscheiden: Bei $n=128$ stand L nach demselben
  Budget je Dimension bei $3\cdot10^{-3}$ bis $2\cdot10^{-2}$ und fiel noch.
- Nur eine Drehung, für alle Seeds gleich.

## 8. Code und Ausgaben

Prüfungen aus Abschnitt 5: `diagnostics/check_V3.py`.

Keine neue Variante. In `study_tune.py` Stufen `V3`, `V4`: S und C über `study.dlr` und
`study.cma` (gleiche Labels wie F2), L über `lmma`; Verläufe für alle Seeds. Eigenes
Skript `analysis/analyze_V3.py`, das F2 dazulädt. Daten in `csv_data/results/V3/`, `V4/`;
Tabellen und Bilder in `results/V3/`. `study_tune.py` wird erst nach V2 geändert.

## 9. Ergebnis V3 (29.12.2026)

**Bei $n=300$ hält DLR Standard (S) nur mit, wenn die Achsen passen oder ein sehr kleiner
Rang reicht. Der Ellipsoid und der Discus werden durch die Drehung für S unlösbar**
`[numerical]`. 42/42 Läufe, kein Programmfehler, 77 min. Ausgaben: `results/V3/V3_table.txt`,
`V3_cost.png`, `V3_curves.png` (`analysis/analyze_V3.py`). Läufe gelöst 3/3, wenn nicht anders
angegeben. C = CMA-ES (Update in jeder Generation), L = LM-MA-ES.

| Funktion | ERT C | ERT S | ERT L | Zeit C | Zeit S | Zeit L |
|---|---|---|---|---|---|---|
| Sphere | 34,5 Tsd. | 34,5 Tsd. | 29,3 Tsd. | 0,6 min | 0,04 min | 0,03 min |
| Bent-Cigar | 107 Tsd. | 107 Tsd. | 666 Tsd. | 1,9 min | 0,1 min | 0,7 min |
| Discus | 543 Tsd. | 541 Tsd. | 0/3 | 7,7 min | 0,6 min | – |
| Ellipsoid | 2,28 Mio. | 3,70 Mio. | 6,35 Mio. | 32 min | 21 min | 6,5 min |
| Doppelsumme | 0,52 Mio. | 2,87 Mio. | 2,11 Mio. | 9,2 min | 5,1 min | 2,3 min |
| Bent-Cigar, gedreht | 107 Tsd. | 108 Tsd. | 679 Tsd. | 1,7 min | 0,2 min | 1,0 min |
| Discus, gedreht | 540 Tsd. | 0/3 | 0/3 | 8,3 min | – | – |
| Ellipsoid, gedreht | 2,30 Mio. | 0/3 | 6,20 Mio. | 35 min | – | 9,4 min |

- **Evaluierungen:** S gegen C dreimal gleichauf ungedreht und einmal gedreht (Bent-Cigar),
  sonst schlechter: 1,62 (Ellipsoid), 5,48 (Doppelsumme), zweimal ungelöst. S gegen L: S
  besser auf Bent-Cigar (6,2, auch gedreht 6,3), Discus und Ellipsoid (1,7); L besser auf
  der Doppelsumme (1,36) und dem gedrehten Ellipsoid.
- **Rechenzeit:** Wo S löst, ist es 1,5- bis 16-mal schneller als C. L ist auf dem Ellipsoid
  3,2-mal und auf der Doppelsumme 2,2-mal schneller als S. Auf dem Ellipsoid wächst der
  Rang von S bis 70, und die Generation kostet bis 8,4 ms statt 1,3 ms bei L.
- **Drehung:** C und L ändern sich um höchstens 2 %, soweit sie lösen. S löst Discus und Ellipsoid
  ungedreht 3/3 und gedreht 0/3; der Rang bleibt gedreht bei höchstens 19 und 8. Passend zur
  Diagonalen $\psi$, die an den Achsen hängt `[conjecture]`.
- **Discus:** L und (gedreht) S fallen am Ende des Budgets noch. Dort entscheidet das Budget,
  ob gelöst wird; C ist aber mindestens 16-mal sparsamer.
- **Vorhersagen aus Abschnitt 6:** P1, P2 und P3 sind eingetroffen.

## 10. Ergebnis V4 (29.12.2026, Rosenbrock, 14 von 15 Läufen)

**Unvollständig:** Der Lauf von C mit Seed 213 ist abgebrochen, bevor er sein Ergebnis
geschrieben hat. Um 18:36 rechnete er noch, nach rund 105 min. `run_tune.py V4 5` holt nur
ihn nach (höchstens 2,5 h).

| Verfahren | gelöst | ERT | Zeit je Lösung | Fehllauf |
|---|---|---|---|---|
| C | 4/4, einer fehlt | 3,43 Mio. (vorläufig) | 58 min (vorläufig) | – |
| S | 4/5 | 9,05 Mio. | 14,6 min | Seed 211, $f=3{,}99$, Budget |
| L | 4/5 | 2,78 Mio. | 3,5 min | Seed 210, $f=3{,}99$, $\sigma$ zu klein |

- **S braucht 3,3-mal so viele Evaluierungen wie L** `[numerical]`. Kein Urteil nach
  Abschnitt 6, Rosenbrock wird nur berichtet.
- **C:** Der fehlende Lauf hebt den ERT auf rund 4,0 bis 5,7 Mio. (Schätzung aus seiner
  Rechenzeit und dem Budget) `[conjecture]`. C bliebe damit sparsamer als S und wäre
  teurer als L.
- Beide Fehlläufe enden im bekannten lokalen Minimum.
