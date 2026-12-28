# Plan: Was misst die Rangwahl? (Stufe T9)

Stand: 28.12.2026, **zweite Fassung nach Fehlerprüfung (Abschnitt 7);
gerechnet sind nur Vorprüfung, Codeprüfungen und Zeitpilot**. Branch
`learning-rate-rule`. Anlass: In T8c (Ratenregeln gegen feste
Lernratenfaktoren bei $n=300$) lief der Rang auf dem Ellipsoid bis 222, obwohl dort Rang 1 reicht (`PLAN_RATENREGEL.md`, Abschnitt 9).
Regeln und Einstellungen wie in `PLAN.md`, Abschnitt 6.

## 1. Frage

Warum wächst der Rang, wo keine Korrelation zu lernen ist? Zwei
Erklärungen, die sich nicht ausschließen:

- **H1, Rauschschwelle zu klein** `[conjecture]`: Die Schwelle $\tau$ stammt
  aus den Schritten einer Generation. In $C$ steckt das Rauschen von etwa
  $1/c$ Generationen ($c=c_1+c_\mu$), dazu das des Pfad-Terms
  $c_1p_cp_c^\top$, den $\tau$ gar nicht enthält.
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

**Folge für H1** (Schwelle zu klein): Bei gleichen Varianzen ist auch das
angesammelte Rauschen für die Rangwahl unsichtbar. H1 braucht also
ungleiche Varianzen, um den Rang zu treiben. Exakt gilt das nur im Fall der
Aussage oben; in Läufen sind die Varianzen nie genau gleich
`[conjecture]`. Bisherige Daten `[numerical]`:
- **Dafür:** Sphere in T8 (Ratenregeln gegen feste Faktoren): adaptiver Rang
  nie über 2, auch bei $n=300$ und Faktor 64 über etwa 13 Zeiträume $1/c$.
- **Vorsicht:** Zufällige Selektion in K2 (Stresstests zur Kovarianz,
  $n=100$, 20 000 Iterationen): mittlerer Rang 2,6–3,4, maximal 6, obwohl
  die Kondition höchstens 11 war. Wie ungleich die Varianzen sein müssen,
  ist also offen.

## 3. Messung

Nur lesender Callback, kein Eingriff in Kernel oder Zufallsströme. Er
merkt sich den Zustand vor dem Update und rechnet die Rangwahl danach in
numpy mit eigenem Generator nach, an 60 bis 120 gleichmäßig verteilten
Generationen (kurze Läufe weniger):

| Größe | Bedeutung |
|---|---|
| $\sigma^{\rm off}$, $\tau$, $r_{\rm Code}$ | Kandidatenspektrum, Schwelle und Rangvorschlag wie im Code |
| $\tau_{\rm akk}$ | Schwelle mit angesammeltem Rauschen aus 8 Schattenmatrizen (Modell unten) |
| $V$ | Anteil der Energie von $\sigma^{\rm off}$, der verschwindet, wenn man $B$ durch seine Diagonale ersetzt; misst den Beitrag ungleicher Varianzen, trennt aber **nicht** zwischen Rauschen und Struktur |
| $\rho$ | größter Eigenwert der Korrelationen des Niedrigrangteils in den Koordinaten |
| $r_{H1}$ | Rangvorschlag mit $\tau_{\rm akk}$ statt $\tau$ |
| $r_{H2}$ | Rangvorschlag, wenn die Diagonale in den Koordinaten statt in $\hat U$ entfernt wird: Eigenwerte von $P^\top D^{-1/2}\bigl(\hat C-\mathrm{diag}(\hat C)\bigr)D^{-1/2}P$ mit $\hat C=\hat U\hat S\hat U^\top$, $D=\mathrm{diag}(\delta)$, $P=\mathrm{orth}(D^{-1/2}\hat U)$; Schwelle mit $\tau$ in derselben Form |
| $r_{H1+H2}$ | beides zusammen; einmal mit Rauschen im Suchraum $P$, einmal mit der größten Rauschrichtung im ganzen Raum (obere Schranke, weil der Niedrigrangteil den führenden Richtungen folgt) |

**Rauschmodell:** Jede Schattenmatrix sammelt, was *zufällige* Selektion aus
denselben Schritten gemacht hätte: Gewichte zufällig auf die Schritte
verteilt ($\pi_b$), eigener Pfad $p_b$,
$$N_b\leftarrow(1-c)N_b+c_1p_bp_b^\top+c_\mu\sum_iw^\circ_{\pi_b(i)}y_iy_i^\top .$$
Rauschen ist $N_b$ minus Mittel über $b$. Das Vergessen läuft mit $c$, nicht
mit der Rate $d$ aus dem Kernel: $d$ ist viel kleiner ($d/c=0{,}07$ bei
$n=100$, Faktor 1; $0{,}04$ bei $n=300$, Faktor 16 `[numerical]`), den Rest
besorgen im Mittel die negativen Gewichte (mit $E[yy^\top]=C$). Das Modell
nimmt an, dass die Selektion nicht von $C$ abhängt `[conjecture]`; ob es
passt, prüft Abschnitt 5, Schritt 1.

Statistik: $r_{\rm Code}$ nutzt wie der Code das 0,95-Quantil aus 32
Vorzeichenzügen, $\tau_{\rm akk}$ das Maximum der 8 Schatten.

**Prüfungen vorab** (alle bestanden, `results/logs/T9_check.log`)
`[numerical]`: (1) Läufe mit und ohne Callback bitweise gleich.
(2) Nachgerechnete `_core` und `_psi` treffen den Löser auf $10^{-14}$,
solange die Erweiterung keine Zufallsvektoren braucht ($r\le\lambda+1$).
(3) Vorzeichen des Rangdrucks wie im Löser in 96–99 % der Generationen.
(4) Rauschen der Schatten gegen eine unabhängige Simulation zufälliger
Selektion: Abweichung höchstens 4 %.

## 4. Läufe

Feste Faktoren auf $c_1$, $c_\mu$, sonst wie $W$ (Update in jeder Generation,
adaptiver Rang), mit Reskalierung. Die drei Funktionen trennen die
Erklärungen, weil ihre wahre Struktur bekannt ist:

| Funktion | wahre Korrelation in den Koordinaten | Varianzen |
|---|---|---|
| Sphere (Kontrolle) | keine | gleich |
| Ellipsoid | keine, jeder Rang über 1 ist falsch | sehr ungleich |
| Rotated Ellipsoid | ja | – |

| Teil | $n$ | Einstellungen | Seeds | Läufe |
|---|---|---|---|---|
| T9a | 100 | beide Ellipsoide mit Faktor 1, 16, 64; Sphere mit 16, 64 | 240, 241 | 16 |
| T9b | 300 | beide Ellipsoide mit Faktor 16, 64 und Regel A (Rate aus $n$ und Rang); Sphere mit 64 und Regel A | 240 | 8 |

Die Sphere läuft nur dort, wo sich Rauschen ansammeln kann. Bei $n=100$,
Faktor 1 dauert ein Lauf 0,6 Zeiträume $1/c$, bei $n=300$, Faktor 16 nur 3,2
`[numerical]` (Iterationen aus T8). Diese Fälle entfallen.

Dauer mit 5 Prozessen: T9a etwa 5 min, T9b etwa 20–25 min (2,2–3,0 bzw.
6,0–8,3 ms je Generation im Piloten mal Iterationen aus T8; der längste Lauf
ist der Rotated Ellipsoid bei $n=300$ mit rund 142 000 Generationen).

$n\ge1000$ wird nicht gerechnet, die Folgerung bleibt Extrapolation.

## 5. Auswertung (vorab festgelegt)

Ausgewertet werden Zeitpunkte nach 3 Zeiträumen $1/c$ (Summe von $c$ über
die Generationen $\ge3$). Jede Bedingung muss im Median **über den ganzen
Lauf und über das letzte Viertel** gelten, denn der Rang läuft erst spät
davon.

**Schritt 1, taugt das Rauschmodell?** Auf dem Ellipsoid ist jede
Korrelation im Niedrigrangteil Rauschen. $\rho$ muss zwischen $0{,}5$- und
2-mal dem Median von $\tau_{\rm akk}$ (ganzer Raum) liegen. Sonst werden
$r_{H1}$ und $r_{H1+H2}$ nur berichtet, nicht gedeutet.

**Schritt 2, woher kommt der falsche Rang?** Ungleiche Varianzen sind
nötig, wenn bei gleichem Faktor $r_{\rm Code}\le2$ auf der Sphere und $>2$ auf
dem Ellipsoid ist und dort $V\ge0{,}5$. Für $n=300$, Faktor 16 gibt es
keine Kontrolle, dort bleibt dieser Schritt offen.

**Schritt 3, was würde ihn beheben?** Nur Fälle mit $r_{\rm Code}>2$ auf dem
Ellipsoid zählen; die Bedingung muss in allen diesen Fällen gelten.

| Vorschlag auf dem Ellipsoid | Folgerung |
|---|---|
| $r_{H1}\le2$ und $r_{H2}\le2$ | jede Korrektur für sich genügt; einfachere bevorzugen |
| nur $r_{H1}\le2$ | größere Schwelle genügt |
| nur $r_{H2}\le2$ | richtige Basis genügt |
| erst $r_{H1+H2}\le2$ | beides nötig |
| keiner $\le2$ | andere Ursache; berichten, nicht weiter raten |

**Schritt 4, was kostet es?** Auf dem Rotated Ellipsoid darf der Vorschlag
nicht unter $0{,}8\,r_{\rm Code}$ fallen (Median). Sonst unterdrückt die
Korrektur auch echte Struktur. Ein kleinerer Rang ist dort teuer: T7
(Laufzeit gegen Toleranz) brauchte bei $n=300$ 4,17M statt 2,60M
Evaluierungen `[numerical]`.

T9b hat nur einen Seed je Fall und dient der Bestätigung von T9a, nicht als
eigener Nachweis.

**Grenze der Messung:** Die Vorschläge gelten entlang des Verlaufs, den der
unveränderte Algorithmus nimmt. Ob eine geänderte Rangwahl besser
optimiert, zeigt erst eine Variante mit eigenem Plan.

## 6. Code und Ausgaben

`diagnostics/rank_measure.py` (Callback, Prüfungen, Läufe),
`analysis/analyze_T9.py`; Daten in `csv_data/results/T9/`, Tabellen und
Grafiken in `results/T9/`.

## 7. Korrigierte Fehler der ersten Fassung (28.12.2026, vor allen Läufen)

1. **Falsches Vergessen im Rauschmodell:** Die Schatten liefen mit der
   Zerfallsrate $d$ statt mit $c$. Bei $d\approx0$ wären sie unbegrenzt
   gewachsen, $r_{H1}$ wäre dadurch künstlich klein geworden.
2. **Pfad-Term fehlte:** $c_1p_cp_c^\top$ trägt im angesammelten Rauschen mehr
   bei als der Rang-$\mu$-Teil (elementweise 2,1- bis 3,8-mal so viel). Die
   Formel $1/\sqrt{2c}$ gilt nur für den Rang-$\mu$-Teil; insgesamt ist das
   Verhältnis 2,4- bis 3,9-mal größer `[numerical]`.
3. **Zirkuläres Kriterium:** $\tau_{\rm akk}/\tau\approx1/\sqrt{2c}$ folgt aus der
   Bauart der Schatten und hätte H1 (Schwelle zu klein) immer bestätigt.
   Ersetzt durch den Vergleich mit dem echten Rauschen auf dem Ellipsoid.
4. **Mehrdeutige Tabelle:** H1 und H2 (falsche Basis) konnten zugleich
   „den Rang tragen“; $V$ trennt sie nicht. Jetzt getrennt nach Ursache und
   Korrektur.
5. **Ungeeignete Kontrolle:** Zufällige Selektion hat keine Rückstellkraft,
   bei Faktor 64 bleiben die Varianzen vermutlich nicht gleich
   `[conjecture]`. Ersetzt durch die Sphere.
6. **Späte Phase übersehen:** Ein Median über den ganzen Lauf hätte den
   Anstieg am Ende verdecken können. Jetzt zusätzlich das letzte Viertel.
7. $r_{H2}$ sollte zuerst aus $A^\top A$, $A=D^{-1/2}U\,\mathrm{diag}(s)^{1/2}$,
   kommen; das zählt reine Varianz im Niedrigrangteil mit.
8. **Beim Gegenlesen der zweiten Fassung:** Sphere mit $n=300$, Faktor 16 war
   als Kontrolle zu kurz (3,2 Zeiträume $1/c$); ersetzt durch Regel A (Rate aus
   $n$ und Rang, 18 Zeiträume). Der Befund aus K2 (Stresstests zur Kovarianz)
   stand fälschlich als Beleg da.
