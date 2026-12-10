# Abschlussbericht: Wahl der DLR-Parameter (Stufe T)

Stand: 10.12.2026. Grundlage: 5495 Läufe (T0 bis T3 nach Plan, T2b, T3e bis
T3h als Ergänzung). Aufbau und alle Einzelergebnisse: `PLAN.md`,
Abschnitte 3 bis 6 und 10. Vorgeschichte: `../parameter_study/BERICHT.md`
(im Folgenden PS) und `../learning_rate_study/BERICHT.md` (LR).

**Code-Stand:** seamaze `ec782a1`, Bibliothek unverändert. Alle Änderungen
laufen über erzeugte Kopien in `variants/`, die mit Standardwerten bitweise
gleich wie die Bibliothek rechnen.

**Kennzeichnung:** `[numerical]` = durch eigene Läufe belegt; `[code]` = aus
dem Quelltext; `[conjecture]` = nicht durch einen eigenen Lauf belegt.

## Kurzfassung

- **Die Lernraten sind der wichtigste Hebel.** Mit den 16-fachen Lernraten
  $c_1$, $c_\mu$ und einem Update in jeder Generation (Einstellung $W$)
  braucht DLR bei $n = 100$ im Mittel 0,58× so viele Evaluierungen wie
  CMA-ES. Mit den Standardwerten sind es 1,57× `[numerical]`.
- **Mehr Tuning bringt fast nichts.** Der Faktor 16 allein war schon aus LR
  bekannt. Die systematische Suche verbessert ihn nur um 2–14 %
  `[numerical]`.
- **$W$ gilt auch außerhalb des Tunings:** auf neuen Startpunkten, bei
  $n = 300$ und auf zwei neuen Funktionen. Dort ist es nirgends
  wesentlich schlechter als der Standard `[numerical]`.
- **Bei großer Population scheitert $W$ auf Rosenbrock** ($\lambda = 68$:
  0/10). Die Ursache ist ein Implementierungsproblem: Feste Schranken der
  Größe $10^{-15}$ im Code. Bringt man $C$ regelmäßig auf Skala 1, löst
  $W$ dort 10/10 `[numerical]`.
- **Auf dem Rotated Ellipsoid hilft keine getestete Einstellung.** $W$
  braucht dort etwa 5× so viele Evaluierungen wie CMA-ES, bei
  $\lambda = 68$ etwa 7× `[numerical]`. Das passt zum Befund aus PS, dass
  dort die Darstellung schuld ist.
- **Gegen ein ebenfalls abgestimmtes CMA-ES** (Faktor 4) ist der Vorsprung
  bei den Evaluierungen klein: 0,87× bei $n = 100$, keiner bei $n = 300$.
  Der Vorteil von DLR bleibt dann die Rechenzeit `[numerical]`.

## 1. Frage und Vorgehen

Viele Konstanten von DLR-CMA-ES sind von Hand gesetzt. PS und LR haben
immer nur eine davon variiert. Diese Studie fragt:

- **Q1:** Welche Konstanten verändern das Ergebnis, allein oder im
  Zusammenspiel?
- **Q2:** Gibt es eine Einstellung, die auf allen Funktionen gut ist?

| Stufe | Inhalt | Läufe |
|---|---|---|
| T0 | Variante, Prüfungen, Zeitpilot | 28 |
| T1, T1b | Q1: Screening nach Morris, 10 Parameter und ein wirkungsloser Dummy als Rauschmaß | 2394 |
| T2 | Q2: Racing, 56 Einstellungen, 10 Runden | 2220 |
| T2b | Nachprüfung der übrigen Parameter um den Sieger | 420 |
| T3 | Bewertung auf neuen Seeds, $\lambda = 68$, $n = 300$, neuen Funktionen | 213 |
| T3e–T3h | nicht geplant: Ursache des Scheiterns bei $\lambda = 68$, größere Lernraten | 220 |

**Aufbau:** $n = 100$, $\lambda = 17$, Ziel $f < 10^{-8}$, sechs glatte
Funktionen (Sphere, Bent-Cigar, Discus, Ellipsoid, Rotated Ellipsoid,
Rosenbrock). Getunt wurde auf Seeds ab 100, bewertet auf Seeds 0–4
(Rosenbrock 0–9).

**Maß:** $q = \mathrm{ERT}_{\rm DLR} / \mathrm{ERT}_{\rm CMA}$. ERT ist die
Summe aller Evaluierungen geteilt durch die Zahl der gelösten Läufe;
Fehlläufe zählen also mit. $q < 1$ heißt: DLR ist sparsamer als CMA-ES mit
Standardraten. Hauptgröße ist das geometrische Mittel von $q$ über die
Funktionen (je Funktion bei 10 gekappt).

**Nebenbedingung:** Auf keiner Funktion darf eine Einstellung schlechter
sein als DLR Standard (ERT höchstens 1,15×, Rosenbrock 1,3×, nicht weniger
gelöste Läufe). Unterschiede unter 1,15× gelten als nicht bedeutsam.

## 2. Q1: Welche Parameter wirken?

![Morris-Diagramm](results/T1/T1_morris.png)

| Parameter | Wirkung auf $q$ | Bemerkung |
|---|---|---|
| vier Lernratenfaktoren ($c_1$, $c_\mu$, je für Low-Rank-Teil und Varianzen) | **deutlich** | Richtung hängt von der Funktion ab: gut auf Discus und Ellipsoid, riskant auf Rotated Ellipsoid und Rosenbrock |
| Update-Intervall ($\kappa$) | **deutlich** | häufigere Updates helfen auf Ellipsoid und Discus, auf Rosenbrock eher nicht |
| Hysterese abwärts, Bootstrap-Quantil, Energietoleranz | grenzwertig | Toleranz steuert vor allem den Rang, nicht die Evaluierungen |
| Bootstrap-Größe, Hysterese aufwärts | keine | nicht vom Rauschen zu unterscheiden |

`[numerical]`, `results/T1/T1_table.txt`.

- Erwartet war, dass auch die Toleranz dominiert. Das trifft für den Rang
  zu (stärkster Einfluss), für die Evaluierungen nicht.
- Die Lernraten wirken stark nichtlinear. Eine Regression mit
  Haupteffekten erklärt nur 38 % der Streuung und ordnet die Parameter
  anders; als Bestätigung taugt sie nicht.
- Die Rangfolge unter den fünf wirksamen Parametern ist nicht gesichert,
  ihre Konfidenzintervalle überlappen.

## 3. Q2: Gibt es eine gemeinsame gute Einstellung?

### 3.1 Die Wahl

**$W$:** Lernratenfaktor $f = 16$ auf $c_1$ und $c_\mu$ überall, Update in
jeder Generation ($\kappa = 0$), alles andere Standard `[numerical]`.

- Von den 16 Einstellungen, die das Racing überstanden, erfüllen nur drei
  die Nebenbedingung. Alle drei haben $f = 16$ ohne Zusatzfaktor auf den
  Varianzen; zwei davon rechnen bitweise dasselbe.
- **T2b** findet keine Stufe eines anderen Parameters, die um mehr als
  1,15× besser wäre (Toleranz, Hysterese abwärts, fester Rang).
  Gegenüber dem Standard bleibt $W$ auch bei $\sigma_0 = 0{,}1$ und $1{,}0$
  und bei $\lambda = 34$ 2,1- bis 2,4-mal besser.
- **Der Rang muss klein bleiben:** Mit vollem Rang scheitert $W$ auf
  Rosenbrock (0/6). Ob er adaptiv sein muss, ist offen; fester Rang 1
  erreicht dasselbe Mittel, ist aber auf dem Rotated Ellipsoid schlechter.

### 3.2 Bewertung (T3)

![Bewertung von W](results/T3/T3_q.png)

Geometrisches Mittel von $q$ `[numerical]`, `results/T3/T3_table.txt`:

| | $W$ | DLR Standard | DLR $f = 16$ | CMA-ES $f = 4$ | Nebenbedingung $W$ |
|---|---|---|---|---|---|
| neue Seeds, $n = 100$, $\lambda = 17$ | **0,58** | 1,57 | 0,62 | 0,67 | erfüllt |
| $\lambda = 68$ | 1,24 | 1,61 | 1,27 | 0,70 | **verletzt** (Rosenbrock 0/10) |
| $n = 300$ (vier Funktionen) | **0,58** | 1,72 | 0,66 | 0,56 | erfüllt |
| neue Funktionen (Sum of Diff. Powers, Ackley) | **0,53** | 0,99 | 0,54 | 0,81 | erfüllt |

Je Funktion bei $n = 100$, $\lambda = 17$:

| | Sphere | Bent-Cigar | Discus | Ellipsoid | Rotated Ellipsoid | Rosenbrock (gelöst) |
|---|---|---|---|---|---|---|
| $W$ | 0,94 | 0,76 | 0,21 | 0,16 | 4,93 | 0,32 (9/10) |
| DLR Standard | 0,99 | 1,00 | 0,97 | 1,57 | 5,68 | 1,75 (7/10) |
| DLR $f = 16$ | 0,94 | 0,76 | 0,21 | 0,21 | 5,07 | 0,37 (9/10) |
| CMA-ES $f = 4$ | 1,02 | 0,91 | 0,44 | 0,59 | 0,58 | 0,64 (8/10) |

(CMA-ES mit $f = 1$ löst Rosenbrock 8/10. Rastrigin löst keines der
Verfahren.)

- **Gegenüber $f = 16$** liegt der Gewinn von $W$ überall unter der
  Schwelle 1,15. Er sitzt auf dem Ellipsoid (1,33× bei $n = 100$, 1,61×
  bei $n = 300$).
- **Rechenzeit** (Modellzeit aus PS, für $W$ eine untere Grenze): Bei
  $n = 100$ ist $W$ 3–10× schneller als CMA-ES $f = 4$, auf dem Rotated
  Ellipsoid aber 3× langsamer. Bei $n = 300$ ist es überall schneller
  (1,6–51×). Ein Grund ist der kleinere Rang: auf dem Ellipsoid im Mittel
  4,7 statt 19,3 beim Standard.

### 3.3 Antwort

**Ja, mit einer Ausnahme.** Bei $\lambda$ nahe dem Standard ist $W$ auf
keiner Funktion wesentlich schlechter als DLR Standard und auf den meisten
deutlich besser. Was bleibt:

- **Ellipsoid:** Die schnellste Einstellung wäre dort noch 2,4× besser als
  $W$, scheitert aber auf dem Rotated Ellipsoid (0/10). Das ist der einzige
  belegte Konflikt zwischen zwei Funktionen `[numerical]`.
- **Rotated Ellipsoid:** Kein Konflikt, sondern eine Grenze. Auch die dort
  beste der 56 Einstellungen ist nur 1,06× besser als $W$. Am nächsten kam
  DLR dem CMA-ES in LR mit vollem Rang und $f = 4$ (2,6×), also ohne den
  Rechenvorteil des kleinen Rangs `[numerical]`.
- **Rosenbrock:** T2 weist einen Preis von 1,93× aus. Das ist Zufall: Er
  entsteht aus einem einzigen Lauf von $W$ (Seed 110), der im lokalen
  Minimum endet. Wo $W$ löst, ist es schneller (176k gegen 223k
  Evaluierungen) `[numerical]`.

## 4. Warum $W$ bei $\lambda = 68$ scheitert (T3e–T3g)

Auf Rosenbrock enden alle 10 Läufe mit `MAX_COND_NUM_EXCEEDED`, nicht im
lokalen Minimum. Die Aufklärung in drei Schritten `[numerical]`:

1. **Wann:** Scheitern hängt auf Rosenbrock am Produkt $f\,c_\mu$. Bis 0,026
   werden alle Läufe gelöst, ab 0,050 keiner (T3e, 90 Läufe).
2. **Warum:** In den gescheiterten Läufen wächst $\sigma$ und $C$ schrumpft
   im Gegenzug, bis $\psi$ bei $10^{-15}$ liegt. In dieser Größe stehen
   feste Schranken in `_dlrcmaes.py` (u. a. l. 1044, 1163, 1374, 1538,
   1698) `[code]`. CMA-ES ist invariant unter $C \to aC$,
   $\sigma \to \sigma/\sqrt a$; solche Schranken brechen das.
3. **Gegentest:** Bringt man $C$ regelmäßig auf Skala 1 und rechnet
   $\sigma$ gegen, bleibt das Verfahren mathematisch gleich. Damit werden
   15/15 der zuvor gescheiterten Fälle gelöst (T3f) und 10/10 in der
   Bewertung (T3g: 367k Evaluierungen, Standard 952k, CMA-ES 635k).

**Folgerung:** Das Scheitern liegt an der Umsetzung, nicht an den
Lernraten. Setzt man T3g in die Bewertung bei $\lambda = 68$ ein, sinkt das
Mittel von 1,24 auf 0,77, und die Nebenbedingung ist erfüllt. Diese Zahl
ist nachträglich zusammengesetzt (die anderen Funktionen liefen ohne
Reskalierung).

**Größere Lernraten (T3h, nur ein Hinweis):** Mit Reskalierung laufen auch
$f = 32$ und $64$ stabil. $f = 32$ ist im Mittel 1,26× besser als $f = 16$,
ohne Rosenbrock nur 1,10×. Das ist Tuning nach der Bewertung und auf
keinen unabhängigen Läufen bestätigt; die Wahl bleibt deshalb $W$.

## 5. Einordnung

| Schwäche von DLR Standard | Was die Studie zeigt |
|---|---|
| keine Ersparnis an Evaluierungen gegenüber CMA-ES | liegt an den Lernraten, die für ein volles $C$ bemessen sind; behebbar (bestätigt LR) |
| Ellipsoid 1,57×, hoher Rang, Ursache (b) | mit $f = 16$ weitgehend behoben: der Rang bleibt klein, $q = 0{,}16$–$0{,}21$ |
| Rotated Ellipsoid 5,7×, Ursache (a) | durch keinen getesteten Parameter behebbar |
| Rosenbrock, lokales Minimum, Ursache (c) | bleibt, abhängig vom Startpunkt |
| absolute Schranken im Code | neu gefunden, Ursache (b) (Umsetzung); behebbar durch Reskalierung |

**Empfehlung:** Für DLR-CMA-ES bei $n = 100$ bis 300 und $\lambda$ nahe dem
Standard genügt auf den getesteten Funktionen der Faktor 16 auf $c_1$ und
$c_\mu$. Das Update in jeder Generation hilft zusätzlich auf dem
Ellipsoid. Bei großem $\lambda$ braucht es die Reskalierung.

## 6. Einschränkungen und offene Fragen

- **Suchraum vielleicht zu eng** `[conjecture]`: Die Obergrenze $f = 16$
  stützt sich auf drei LR-Läufe, die vermutlich selbst an den Schranken
  aus Abschnitt 4 scheiterten. Von 32 gescheiterten T1b-Läufen mit Verlauf
  tragen 15 das Merkmal. Für T2 gibt es keine Verläufe; ob dort gute
  Einstellungen (vor allem mit schnelleren Varianzen) deswegen
  ausschieden, ist offen.
- **Abhängigkeit von $n$:** Nur $n = 100$ und 300 geprüft. LR sah bei
  $n = 300$ noch Gewinne bis $f = 256$; der beste Faktor wächst also
  vermutlich mit $n$. Das wäre Stufe T4 (nicht gerechnet).
- **Wenige Wiederholungen:** 5 Seeds je Funktion, 3 bei $n = 300$. Auf
  Rosenbrock sind Unterschiede von ein bis zwei gelösten Läufen nicht
  aussagekräftig.
- **Nicht geprüft:** Rosenbrock bei $n = 300$, größere Toleranz bei
  $n = 300$, getrennte Faktoren für $c_1$ und $c_\mu$, andere rotierte
  Funktionen als der Ellipsoid.
- **`LinAlgError`:** Die Abstürze in T1 und T2 (fast alle auf dem Rotated
  Ellipsoid und Rosenbrock, bei großen Faktoren) sind nicht untersucht.
- **Welche Schranke entscheidet,** ist nicht getrennt. Die Autoren der
  Bibliothek sind noch nicht informiert.

## 7. Dateien (relativ zu `studies/parameter_tuning/`)

| Datei | Inhalt |
|---|---|
| `PLAN.md` | Plan, Regeln, alle Einzelergebnisse (§10) |
| `space.py`, `study_tune.py`, `run_tune.py`, `race.py` | Parameterraum, Konfigurationen, Runner, Racing |
| `variants/make_dlr_tune.py`, `make_dlr_tunescale.py` | erzeugen die Varianten (Parameter, Reskalierung) |
| `analysis/analyze_*.py` | Tabellen und Bilder je Stufe |
| `results/<stufe>/` | Tabellen, Bilder, Task-Listen |
| `csv_data/results/<stufe>/` | Ergebnis je Lauf |

Neu rechnen: `run_tune.py <stufe> 5`, dann `analysis/analyze_<stufe>.py`
(Einzelheiten in `PLAN.md`, Abschnitt 0).
