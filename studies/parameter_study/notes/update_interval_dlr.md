# Update-Intervall in DLR-CMA-ES: übersprungene Generationen gehen für $C$ verloren

Stand 26.11.2026, Code `ec782a1`. Notiz zur Parameterstudie, Stufe E
(`PLAN.md`, Abschnitt 10). Evidenz-Labels wie in `CLAUDE.md`.

## Kurzfassung

- DLR-CMA-ES aktualisiert die Kovarianz nur alle $k$ Generationen. In diesem
  Update gehen **nur die Schritte der aktuellen Generation** ein. Die
  Rank-μ-Information der $k-1$ Generationen dazwischen fließt nie in $C$ ein
  `[code]`.
- Hansen aktualisiert $C$ in jeder Generation und verzögert nur die
  Eigenzerlegung `[paper]`. Die Referenz (CMA-ES mit Intervall 1) ist davon
  nicht betroffen.
- Das automatische Intervall kostet DLR bei gleichem Rang bis Faktor 4,8 an
  Evaluierungen `[numerical]`. Wie viel davon am Verwerfen der Schritte liegt
  und wie viel am seltenen Update an sich, ist offen `[conjecture]`.
- Vorschlag: eine experimentelle Variante, die die Schritte der
  übersprungenen Generationen sammelt und beim nächsten Update gemeinsam
  einrechnet (Abschnitt 4). Bibliothek bleibt unverändert.

## 1. Was der Code macht `[code]`

`DLRCMAES.tell` (`seamaze/optimizers/_dlrcmaes.py`, ab Zeile 618):

1. Jede Generation: `_tell` aktualisiert $m$, $p_\sigma$, $\sigma$ und $p_c$
   aus den Schritten `self._steps` dieser Generation.
2. Nur wenn `self._opt_iter % self._update_interval == 0` (Zeile 651):
   `_adaptive_bug_step(self._basis, ..., self._steps, sorting, ...)`. Dieser
   Schritt bekommt nur `self._steps` der aktuellen Generation.
3. Das Intervall ist $k=\lceil\sqrt{r/(n\,c_c)}\rceil$
   (`_get_update_interval`, Zeile 403) und wird bei jeder Rangänderung neu
   gesetzt. Für $n=100$, $\lambda=17$: $k=1$ bei kleinem Rang, $k=6$ beim
   vollen Rang.

Ein Update ist ein expliziter Euler-Schritt mit $h=1$ von

$$C^+=(1-d)\,C+c_1p_cp_c^\top+c_\mu\sum_i w_i^\circ y_{i:\lambda}y_{i:\lambda}^\top .$$

Bei Intervall $k$ passiert das einmal pro $k$ Generationen. Damit gilt pro
Generation gerechnet:

- Der Zerfall $(1-d)$ wirkt nur einmal statt $k$-mal: $C$ vergisst $k$-mal
  langsamer.
- Die Quelle $c_\mu\sum_i w_i^\circ y_iy_i^\top$ enthält nur $\mu$ statt
  $k\mu$ Schritte.
- $p_c$ läuft jede Generation weiter, der Rank-one-Anteil bleibt also
  teilweise erhalten (nur der Stand in der Update-Generation geht ein).

Effektiv lernt $C$ etwa $k$-mal langsamer, als hätte man $c_1$ und $c_\mu$
durch $k$ geteilt `[conjecture]` (für den Rank-μ-Anteil folgt das direkt aus
der Formel, für das Gesamtverhalten ist es nicht gezeigt).

## 2. Was Hansen macht `[paper]`

Hansen, *The CMA Evolution Strategy: A Tutorial* (arXiv:1604.00772v2):

- Anhang C, Zeilen 69–74 (S. 36): `C = (1-c1-cmu) * C + c1 * (...) + cmu *
  (...)` steht in jeder Generation, $C$ wird also immer aktualisiert
  (Gl. (47)).
- Anhang C, Zeilen 80–83 (S. 36) und Abschnitt B.2 (S. 33): Verzögert wird
  nur die Eigenzerlegung $C=BD^2B^\top$, etwa alle
  $\max(1,\,1/(10n(c_1+c_\mu)))$ Generationen. Zweck: Aufwand $O(n^2)$ statt
  $O(n^3)$ pro Suchpunkt. Gesampelt wird solange mit dem alten $B$, $D$.

Bei Hansen spart die Verzögerung also nur Rechenzeit; die Lernrate bleibt
gleich. In seamaze spart sie Rechenzeit **und** verwirft Information.

Für `CMAES` gilt dasselbe wie für `DLRCMAES` (`_cmaes.py`, Zeile 525). Das
betrifft die Studie nicht, weil CMA-ES dort als Referenz immer mit Intervall 1
läuft.

## 3. Was die Studie dazu zeigt `[numerical]`

$n=100$, $\lambda=17$, $\sigma_0=0{,}3$. Evaluierungen bis $f<10^{-8}$,
Median erfolgreicher Läufe.

**Stufe A**, voller Rang, automatisches Intervall (= 6) gegen Intervall 1:

| Funktion | Faktor |
|---|---|
| Bent-Cigar | 2,5 |
| Discus | 4,2 |
| Ellipsoid | 4,8 |
| Rosenbrock | 1,7 |

**Stufe E**, Faktor Intervall $k$ / Intervall 1, DLR adaptiver Rang
(`results/E/E_table.txt`):

| Funktion | $k=2$ | $k=5$ | $k=10$ | auto | mittleres auto-Intervall |
|---|---|---|---|---|---|
| Bent-Cigar | 1,31 | 2,21 | 3,65 | 1,00 | 1,0 |
| Discus | 1,75 | 3,67 | 6,30 | 1,00 | 1,0 |
| Ellipsoid | 1,57 | 3,11 | 5,16 | 1,70 | 2,6 |
| Rotated Ellipsoid | 1,00 | 1,19 | 1,23 | 1,11 | 1,5 |
| Rosenbrock | 1,39 | 2,01 | 2,67 | 1,40 | 1,9 |

Weitere Beobachtungen:

- Der Faktor ist bei vollem Rang, festem Rang r* und adaptivem Rang fast
  gleich (Bent-Cigar, Discus, Rosenbrock). Er hängt also kaum von der
  Darstellung ab, sondern vom Intervall.
- Auf Discus wächst der Faktor fast linear mit $k$ (6,3 bei $k=10$). Das passt
  zu „$C$ lernt $k$-mal langsamer“, beweist es aber nicht `[conjecture]`.
- Mit größerem Intervall bleibt der adaptive Rang kleiner (Ellipsoid 23,6 →
  14,9 bei $k=1\to10$), weil die Rangwahl nur bei Updates läuft.
- Rechenzeit: folgt aus `E_timing` (läuft).

Folge für die Zuordnung: Die Kosten des Intervalls in DLR gehören zur
Umsetzung des Intervalls (b), nicht zu CMA-ES (c). Ob ein seltenes Update
grundsätzlich so teuer sein muss, lässt sich mit dem jetzigen Code nicht
beantworten.

## 4. Mögliche Variante (nicht umgesetzt)

**Idee:** Die Schritte der übersprungenen Generationen sammeln und beim
nächsten Update gemeinsam einrechnen, wie bei Hansen, aber gebündelt.

Mit eingefrorenem $C$ zwischen zwei Updates ergeben $k$ Generationen von
Gl. (47) zusammen

$$C^{(t+k)} \approx (1-d)^k\,C^{(t)} + \sum_{j=1}^{k}(1-d)^{k-j}\Bigl[c_1 p_c^{(j)}p_c^{(j)\top} + c_\mu\sum_i w_i^\circ y^{(j)}_{i:\lambda}y^{(j)\top}_{i:\lambda}\Bigr].$$

Das ist wieder „Zerfall mal $C$ plus Summe niedrigrangiger Terme“ und passt
in den matrixfreien K-Schritt:

$$K=(1-d)^k\,U\,\mathrm{diag}(s)+\sum_j(1-d)^{k-j}\Bigl[c_1p_c^{(j)}(p_c^{(j)\top}U)+c_\mu Y_j^\top W_j(Y_jU)\Bigr].$$

Aufwand und Speicher `[conjecture]`, nicht gemessen:

- K-Schritt: $O(k\mu\,n\,r)$ pro Update, also $O(\mu\,n\,r)$ pro Generation,
  etwa so viel wie das Sampeln.
- QR, Galerkin-Schritt, Eigenzerlegung bleiben bei einmal pro $k$
  Generationen. Der Bootstrap würde über $k\mu$ Schritte laufen und damit
  teurer.
- Speicher: $k\lambda$ Schritte der Länge $n$ zusätzlich.

Offene Punkte:

- Gewichte $w_i^\circ$ (negative Gewichte) und $h_\sigma$ pro Generation oder
  beim Update?
- Augmentierung: aus allen gesammelten Schritten oder nur aus den neuesten?
- Die Rangwahl sieht dann $k\mu$ statt $\mu$ Schritte; die Bootstrap-Schwelle
  verschiebt sich vermutlich.
- Diagonale $\psi$: exakte Zielvarianz $\delta^+$ ebenfalls über alle $k$
  Generationen summieren.

Einfachere Alternative: nur die Lernraten um $k$ skalieren ($h=k$ im
Euler-Schritt). Das gleicht die Zerfallsrate aus, nutzt aber weiter nur eine
Generation an Schritten (mehr Rauschen) und braucht $k(c_1+c_\mu)<1$.

## 5. Möglicher Test

Variante in einer eigenen Datei (z. B. `variants/dlrcmaes_accumulate.py`),
`seamaze/optimizers/` unverändert. Wenige Läufe:

- Konfigurationen: DLR voller Rang und DLR adaptiv, jeweils Intervall auto
  und fest 5; dazu Intervall 1 aus Stufe A/E als Bezug.
- Funktionen: Discus, Ellipsoid, Rotated Ellipsoid, Rosenbrock; 5 Seeds
  (Rosenbrock 10).
- Frage: Kommt die Variante mit Intervall auto bzw. 5 nahe an die
  Evaluierungen von Intervall 1 heran?
  - Ja: Die Intervallkosten kommen vom Verwerfen der Schritte.
  - Nein: Das seltene Update an sich kostet.
- Zeiten mit 1 Prozess messen, wie in `E_timing`.

Vor dem Bau mit dem Betreuer abstimmen: Das ist eine Designänderung am
Algorithmus, kein Fehler im engeren Sinn.
