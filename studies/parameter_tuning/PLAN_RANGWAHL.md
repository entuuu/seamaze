# Plan: Was misst die Rangwahl? (Stufe T9)

Stand: 28.12.2026, **Entwurf; gerechnet ist nur die Vorprüfung in
Abschnitt 2**. Branch `learning-rate-rule`. Anlass: In T8c (Ratenregeln
gegen feste Lernratenfaktoren bei $n=300$) lief der Rang auf dem Ellipsoid
bis 222, obwohl dort Rang 1 reicht (`PLAN_RATENREGEL.md`, Abschnitt 9).
Regeln und Einstellungen wie in `PLAN.md`, Abschnitt 6.

## 1. Frage

Warum wächst der Rang, wo keine Korrelation zu lernen ist? Zwei
Erklärungen, die sich nicht ausschließen:

- **H1, Rauschschwelle zu klein** `[conjecture]`: Die Schwelle $\tau$ stammt
  aus den Schritten einer Generation, in $C$ steckt das Rauschen von etwa
  $1/c$ Generationen ($c=c_1+c_\mu$). Erwartetes Verhältnis:
  $1/\sqrt{2c}$.
- **H2, falsche Basis** `[conjecture]`: Die Rangwahl entfernt die Diagonale
  in der Basis $\hat U$ des Niedrigrangteils, nicht in den Koordinaten.
  Unterschiedliche Varianzen erscheinen dadurch als Struktur, und
  Struktur entlang $U$ verschwindet.

Das ist eine **Messung ohne Eingriff in den Algorithmus**. Eine geänderte
Rangwahl ist nicht Teil dieses Plans.

## 2. Vorprüfung zu H2 (falsche Basis)

Mit $\delta=\mathrm{diag}(C)$ bildet der Code (`_dlrcmaes.py`, l. 1530–1560)
`[code]`

$$\mathrm{offdiag}\bigl(B^{-1/2}\hat SB^{-1/2}\bigr),\qquad
B=\hat U^\top\mathrm{diag}(\delta)\,\hat U.$$

**Aussage** `[proven]`: Ohne neues Update (Raten 0) und bei gleichen
Varianzen, $\delta=\bar\delta\,\mathbf 1$, ist dieses Spektrum null, egal wie
stark die Korrelationen sind. Beweis: Dann ist $\hat U=[U,Q_{\rm aug}]$ (bis auf
Vorzeichen der Spalten) und $\hat S=\mathrm{diag}(s,0)$. Aus
$B=\bar\delta\,\hat U^\top\hat U=\bar\delta I$ folgt
$B^{-1/2}\hat SB^{-1/2}=\hat S/\bar\delta$, also diagonal.

Umgekehrt kommen die Nebendiagonalen des alten Anteils nur daher, dass $B$
nicht diagonal ist, also aus ungleichen Varianzen. Rechnung mit $n=100$
(`analysis/check_rank_measure.py`, `results/T9/T9_rank_measure.txt`)
`[numerical]`:

| Zustand | größter Eigenwert im Code | größter Eigenwert der Korrelationen in den Koordinaten |
|---|---|---|
| echte Struktur Rang 1, gleiche Varianzen | $\approx10^{-16}$ | 49,5 |
| echte Struktur Rang 4, gleiche Varianzen | $\approx10^{-14}$ | 24,3 |
| Varianzen 1 bis $10^6$, 10 schwache Zufallsrichtungen | 0,17 (Rangvorschlag 14) | 1,40 |

Das sind konstruierte Zustände. Wie groß der Effekt in echten Läufen ist,
zeigt erst die Messung.

**Hinweis gegen H1 als alleinige Ursache** `[numerical]`: Unter zufälliger
Selektion (K2, Stresstests zur Kovarianz, $n=100$, 20 000 Iterationen) blieb
der Rang bei 2,6–3,4, obwohl $1/\sqrt{2c}\approx24$ ist.

## 3. Messung

Nur lesender Callback, kein Eingriff in Kernel oder Zufallsströme. Er
merkt sich den Zustand vor dem Update und rechnet die Rangwahl danach in
numpy mit eigenem Generator nach. An etwa 60 Zeitpunkten je Lauf:

| Größe | Bedeutung |
|---|---|
| $\sigma^{\rm off}$, $\tau$, $r_{\rm Code}$ | Kandidatenspektrum, Schwelle und Rangvorschlag wie im Code |
| $\tau_{\rm akk}$ | Schwelle mit angesammeltem Rauschen: Schattenmatrizen (8 Stück), die dieselben Schritte mit zufälligen Vorzeichen und denselben Raten über alle Generationen mitteln |
| $V$ | Anteil der Energie von $\sigma^{\rm off}$, der verschwindet, wenn man $B$ durch seine Diagonale ersetzt |
| $r_{H1}$ | Rangvorschlag mit $\tau_{\rm akk}$ statt $\tau$ |
| $r_{H2}$ | Rangvorschlag aus den Eigenwerten von $A^\top A$, $A=\mathrm{diag}(\delta)^{-1/2}U\,\mathrm{diag}(s)^{1/2}$ (in den Koordinaten normiert), mit $\tau$ in derselben Normierung |
| $r_{H1+H2}$ | beides zusammen |

**Prüfungen vorab:** (1) Läufe mit und ohne Callback bitweise gleich.
(2) Nachgerechnete `_core` und `_psi` stimmen auf $10^{-10}$ relativ mit dem
Löser überein, solange die Erweiterung keine Zufallsvektoren braucht
($r\le\lambda+1$). (3) Schattenmatrizen auf unabhängigen Gauß-Schritten
ergeben elementweise $\sigma\sqrt{c/2}$ auf 10 %.

## 4. Läufe

Feste Faktoren auf $c_1$, $c_\mu$, sonst wie $W$ (Update in jeder Generation,
adaptiver Rang), mit Reskalierung. Ellipsoid: keine Korrelation, jeder Rang
über 1 ist falsch. Rotated Ellipsoid: echte Korrelationen. Zufällige
Selektion: keine Information, etwa gleiche Varianzen.

| Teil | $n$ | Funktionen | Einstellungen | Seeds | Läufe |
|---|---|---|---|---|---|
| T9a | 100 | Ellipsoid, Rotated Ellipsoid, zufällige Selektion (20 000 Iterationen) | Faktor 1, 16, 64 | 240, 241 | 18 |
| T9b | 300 | Ellipsoid, Rotated Ellipsoid | Faktor 16, 64 und Regel A (Rate aus $n$ und Rang) | 240 | 6 |

Dauer: T9a grob 10–20 min, T9b grob 45–90 min `[conjecture]`. Die Kosten der
Schattenmatrizen ($\propto n^2$ je Generation) sind nicht gemessen; vorher
ein Zeitpilot von 2000 Iterationen je $n$, danach nenne ich die Dauer.
$n\ge1000$ wird nicht gerechnet, die Folgerung bleibt Extrapolation.

## 5. Auswertung (vorab festgelegt)

Median über die Zeitpunkte nach den ersten $1/c$ Generationen, je Lauf.

| Ergebnis | Folgerung |
|---|---|
| $\tau_{\rm akk}/\tau$ liegt bei festen Faktoren zwischen $0{,}5$ und $2$ mal $1/\sqrt{2c}$, und $r_{H1}\le2$ auf dem Ellipsoid | H1 trägt den Rang |
| $V\ge0{,}5$ auf dem Ellipsoid und $r_{H2}\le2$ dort | H2 trägt den Rang |
| nur $r_{H1+H2}\le2$ | beide nötig |
| keine Variante $\le2$ | andere Ursache; berichten, nicht weiter raten |

Außerdem auf dem Rotated Ellipsoid: Schlagen $r_{H1}$ oder $r_{H2}$ dort
**weniger** als der Code vor, würde die Korrektur echte Struktur kosten.
T7 (Laufzeit gegen Toleranz) zeigt, dass ein kleinerer Rang dort teuer
ist: 4,17M statt 2,60M Evaluierungen bei $n=300$ `[numerical]`.

**Grenze der Messung:** Die Vorschläge gelten entlang des Verlaufs, den der
unveränderte Algorithmus nimmt. Ob eine geänderte Rangwahl besser
optimiert, zeigt erst eine Variante mit eigenem Plan.

## 6. Code und Ausgaben

`diagnostics/rank_measure.py` (Callback, Prüfungen, Läufe),
`analysis/analyze_T9.py`; Daten in `csv_data/results/T9/`, Tabellen und
Grafiken in `results/T9/`.
