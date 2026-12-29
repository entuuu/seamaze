# Bericht Lernratenstudie DLR-CMA-ES (Stufe L)

Stand: 06.12.2026. Grundlage: Stufen L0, L1, L2 (mit Erweiterung), D, LC
(L1c vollständig, L2c nach 3 von 27 Läufen abgebrochen) und L3, zusammen
etwa 1020 Läufe. Aufbau, Varianten und alle Einzelergebnisse: `PLAN.md`,
Abschnitte 3, 5 und 8. Vorgeschichte: `../parameter_study/BERICHT.md`
(Stufen A, F).

**Code-Stand:** seamaze `ec782a1`, Bibliothek unverändert. Alle
Änderungen laufen über erzeugte Kopien in `variants/`. Jede Variante läuft
in ihrer neutralen Einstellung ($f = 1$ bzw. $\beta = 0$) bitweise gleich
wie die Bibliothek; die Läufe mit $f = 1$ in L1 sind bitweise gleich wie
Stufe A (140/140).

**Kennzeichnung:** `[numerical]` = durch eigene Läufe belegt (5 Seeds,
Rosenbrock 10, bei $n = 300$ 3 Seeds); `[code]` = aus dem Quelltext;
`[paper]` = aus Hansen, arXiv:1604.00772v2; `[proven]` = Herleitung in
`PLAN.md`; `[conjecture]` = nicht durch einen eigenen Lauf belegt.

## Kurzfassung

- **Größere $c_1$, $c_\mu$ sparen bei DLR viele Evaluierungen.** Mit dem
  Faktor $f = 16$ braucht DLR mit Rang 1 bei $n = 100$ auf Discus und
  Ellipsoid nur 17–21 % der Evaluierungen von $f = 1$, auf Rosenbrock
  29 %. Bei $n = 300$ und $f = 256$ sind es auf dem Ellipsoid 5 %
  `[numerical]`.
- **CMA-ES verträgt das nicht im gleichen Maß.** Sein bester Faktor liegt
  bei $f \approx 4$ (Ersparnis bis 0,44×). Darüber wird es langsamer,
  bei $f = 16$ auf dem Ellipsoid 6,6× so viele Evaluierungen wie bei
  $f = 1$ `[numerical]`.
- **Damit gilt H1, nicht H2:** Kleiner Rang verträgt größere Raten;
  Hansens Raten sind nicht allgemein zu vorsichtig. Die Gleichheit der
  Evaluierungen von DLR und CMA-ES in der Parameterstudie liegt an den
  rangunabhängigen Lernraten (`CLAUDE.md`, §8, Punkt 7).
- **Bester gegen besten Faktor, $n = 100$:** DLR braucht auf Discus 0,47×,
  Ellipsoid 0,18×, Rosenbrock 0,55× der Evaluierungen von CMA-ES, auf
  Sphere und Bent-Cigar 0,84–0,94×. Bei $n = 300$ auf dem Ellipsoid
  0,073× `[numerical]`.
- **Rotated Ellipsoid bleibt die Ausnahme:** Der Faktor hilft DLR dort
  kaum (höchstens 0,75×), CMA-ES dagegen schon. Der Abstand wächst von
  5,8× auf bis zu 8,6× (Ursache (a), Darstellung) `[numerical]`.
- **Nebenwirkung:** Der adaptive Rang bleibt mit großem $f$ kleiner
  (Ellipsoid, $n = 100$: Mittel 19 → 6,5), die Laufzeit sinkt
  entsprechend (117 s → 7 s je Lauf) `[numerical]`.
- **Rangabhängiger Faktor $(n/r)^\beta$ (L3):** nicht besser als ein
  konstantes $f = 16$, bei $\beta = 1$ instabil (Rosenbrock 0/10)
  `[numerical]`.
- **Zwei Befunde zum Code:** Der Konditionstest von CMA-ES enthält eine
  absolute Schranke $\lambda_{\min} < 10^{-14}$, die bei Hansen fehlt;
  sie hat alle CMA-ES-Abbrüche bei großem $f$ ausgelöst `[numerical]`
  `[code]`. Die Lanczos-Schätzung von DLR überschätzt $\lambda_{\min}$
  auch bei Rang 1 deutlich `[numerical]`.

## 1. Frage und Vorgehen

### 1.1 Frage

seamaze gibt DLR-CMA-ES dieselben Lernraten wie CMA-ES `[code]`: $c_1$
(Hansen (57)) und $c_\mu$ (58) sind für ein volles $C$ mit etwa $n^2/2$
Freiheitsgraden bemessen `[paper]`. DLR lernt nur $O(nr)$ Parameter. Der
vorgesehene Haken $(n/r)^\beta$ in `_get_learning_rates` ist mit
`beta = 0.0` abgeschaltet (`_dlrcmaes.py`, l. 393) `[code]`. Die
Parameterstudie fand deshalb keine Ersparnis an Evaluierungen, nur an
Zeit (Stufe F).

Zwei Hypothesen:
- **H1:** Kleiner Rang verträgt größere Raten als ein volles $C$; der
  Gewinn ist DLR-spezifisch.
- **H2:** Hansens Raten sind allgemein zu vorsichtig; CMA-ES würde
  genauso profitieren (Ursache (c)).

Ziel war kein Tuning, sondern die Entscheidung zwischen H1 und H2.

### 1.2 Was verändert wurde

- **Konstanter Faktor $f$** (L0–L2, LC):
  $$c_1' = f\,c_1,\qquad c_\mu' = \min\bigl(1 - c_1',\ f\,c_\mu\bigr).$$
  Bei DLR und in einer gleich gebauten CMA-ES-Kontrolle. Die negativen
  Gewichte werden aus den neuen Raten berechnet; bei großem $f$ begrenzt
  $\alpha^-_{\rm posdef}$ (Hansen (52)) ihre Summe (bei $n = 300$:
  $-1{,}22$ bei $f = 1$, $-0{,}13$ bei $f = 256$) `[numerical]`.
- **Rangabhängiger Faktor** (L3): $(n/r)^\beta$ statt $f$, mit
  Neuberechnung der Gewichte nach jeder Rangänderung.
- **Nicht verändert:** $c_c$ (Zeithorizont des Pfads, bestimmt das
  automatische Intervall), $c_\sigma$, $d_\sigma$, $c_m$. Die
  Euler-Schrittweite $h$ ist exakt ein gemeinsamer Faktor auf $c_1$,
  $c_\mu$ und damit redundant `[proven]`.

### 1.3 Aufbau

Wie Stufe A der Parameterstudie: $n = 100$, $\lambda = 17$, Ziel
$f < 10^{-8}$, Budget $3\cdot10^4 n$, $\sigma_0 = 0{,}3\times$ Breite,
Seeds 0–4 (Rosenbrock 0–9). Bei $n = 300$ wie Stufe F2 ($\lambda = 21$,
Seeds 0–2). Konfigurationen: DLR Standard (adaptiver Rang, Intervall
automatisch), DLR $r = 1$, DLR voller Rang mit Intervall 1, CMA-ES mit
Intervall 1. Maß: Median der Evaluierungen erfolgreicher Läufe, dazu
$k/N$.

| Stufe | Inhalt | Läufe |
|---|---|---|
| L0 | Pilot, $f = 1$–32, Seed 0 | 72 |
| L1 | $f = 1, 4, 8, 16$, sechs Funktionen, mit CMA-ES-Kontrolle | 560 |
| L2 | $n = 300$, DLR bis $f = 256$, CMA-ES bis $f = 16$ | 135 |
| D | exakte Kondition in jedem Update bei großem $f$ | 72 |
| LC | CMA-ES mit Hansens relativem Abbruchtest, $f = 8, 16$ ($n = 100$), $f = 16$ ($n = 300$) | 73 |
| L3 | DLR Standard mit $(n/r)^\beta$, $\beta = 0{,}5;\ 0{,}75;\ 1$ | 105 |

## 2. Befunde

### 2.1 Konstanter Faktor bei $n = 100$ (L0, L1, LC)

Median der Evaluierungen erfolgreicher Läufe `[numerical]`
(`results/L1/L1_table.txt`):

| Funktion | DLR $r=1$, $f=1$ | DLR $r=1$, $f=16$ | DLR Std., $f=16$ | CMA-ES $f=1$ | CMA-ES $f=4$ | CMA-ES $f=16$ (Hansen-Abbruch) |
|---|---|---|---|---|---|---|
| Sphere | 11.9k | 11.6k | 11.4k | 12.1k | 12.4k | 30.9k |
| Bent-Cigar | 36.7k | 28.3k | 28.1k | 36.9k | 33.5k | 128.7k |
| Discus | 86.8k | 18.4k | 18.6k | 89.1k | 39.4k | 879k |
| Ellipsoid | 213k | 36.6k | 68.3k | 308k | 182k | 2,03 Mio. |
| Rotated Ellipsoid | 467k | 441k | 330k | 66.7k | 38.6k | 163k |
| Rosenbrock (k/10) | 644k (7) | 186k (8) | 182k (9) | 394k (8) | 328k (8) | 338k (8) |

- **DLR mit kleinem Rang** ($r = 1$, Standard) wird bis $f = 16$ auf allen
  Funktionen schneller oder bleibt gleich. Die Fehlschläge auf Rosenbrock
  sind das bekannte lokale Minimum (`SIGMA_BELOW_THRESH`), wie bei
  $f = 1$.
- **DLR mit vollem Rang** liegt dazwischen: auf Ellipsoid ähnlich gut wie
  $r = 1$ (32.1k bei $f = 16$), auf der Sphere aber 1,39× langsamer und
  auf Rosenbrock bei $f = 16$ nur 1/10 erfolgreich (echte Entartung von
  $C$, Abschnitt 2.3).
- **CMA-ES** gewinnt bis $f = 4$ (Discus 0,44×, Ellipsoid 0,59×) und wird
  darüber langsamer. Mit dem Abbruchtest der Bibliothek scheitert es ab
  $f = 8$; mit Hansens Test (LC) erreicht es das Ziel, braucht aber viel
  mehr Evaluierungen (Tabelle).
- **Rotated Ellipsoid:** DLR gewinnt höchstens 0,75× (voller Rang, $f = 4$),
  bei Rang 1 fast nichts (0,94×). CMA-ES gewinnt 0,58×.
- Beim Pilot L0 (Seed 0) scheiterte der Rotated Ellipsoid bei $f = 32$
  in allen drei DLR-Konfigurationen.

Bester Faktor je Verfahren, DLR / CMA-ES `[numerical]`:

| Funktion | bestes DLR | bestes CMA-ES | Verhältnis |
|---|---|---|---|
| Sphere | 11.4k (Std., $f = 16$) | 12.1k ($f = 1$) | 0,94 |
| Bent-Cigar | 28.1k (Std., $f = 16$) | 33.5k ($f = 4$) | 0,84 |
| Discus | 18.4k ($r = 1$, $f = 16$) | 39.0k ($f = 8$) | 0,47 |
| Ellipsoid | 32.1k (voll, $f = 16$); $r = 1$: 36.6k | 182k ($f = 4$) | 0,18; 0,20 |
| Rotated Ellipsoid | 173k (voll, $f = 4$); Std.: 330k | 38.6k ($f = 4$) | 4,5; 8,6 |
| Rosenbrock | 182k (Std., $f = 16$, 9/10) | 328k ($f = 4$, 8/10) | 0,55 |

### 2.2 Abhängigkeit von $n$ (L2, L2c)

Bei $n = 300$, Verhältnis zu $f = 1$ (Referenz Stufe F2) `[numerical]`:

| Funktion | DLR $r=1$: 16 / 64 / 256 | DLR Std.: 64 / 256 | CMA-ES: 4 / 8 / 16 |
|---|---|---|---|
| Sphere | 0,98 / 0,96 / 0,96 | 0,97 / 0,96 | 0,99 / 1,01 / 1,13 |
| Discus | 0,14 / 0,09 / 0,07 | 0,09 / 0,07 | 0,36 / 0,24 / 0,21 |
| Ellipsoid | 0,13 / 0,07 / 0,05 | 0,06 / 0,04 | 0,56 / 0,57 / 2,33 (Hansen-Abbruch) |

- DLR $r = 1$ und Standard sind bis $f = 256$ in allen Läufen
  erfolgreich; der Gewinn flacht ab $f = 128$ ab.
- Der Gewinn bei gleichem $f$ wächst mit $n$ (DLR $r = 1$, $f = 16$,
  Ellipsoid: 0,17 → 0,13).
- CMA-ES: Ellipsoid $f = 16$ mit Hansens Abbruch 5,30 Mio. Evaluierungen,
  2,3× von $f = 1$. Discus läuft bei $f = 16$ auch mit dem
  Bibliothekstest durch.
- Bester gegen besten Faktor: Ellipsoid **0,073×** (DLR $r = 1$,
  $f = 256$: 93k; CMA-ES $f = 4$: 1,28 Mio.), Discus 0,36×, Sphere 0,96×.
- DLR Standard, Ellipsoid: mittlerer Rang 28 → 6,9, Laufzeit 1455 s →
  18 s je Lauf; CMA-ES mit bestem $f$ braucht 1018 s.

### 2.3 Sind die Abbrüche echt? (D)

Die Kondition wurde in jedem Update exakt berechnet (dichte
Eigenzerlegung in einem Callback, der die Läufe nicht verändert: 72/72
bitweise gleich) `[numerical]` (`results/D/D_table.txt`).

- **DLR $r = 1$ und Standard:** Der exakte Test hätte nie ausgelöst. Die
  größte exakte Kondition liegt bei $1{,}3\cdot10^4$ bis
  $1{,}7\cdot10^9$, mindestens sechs Größenordnungen unter der Grenze.
  Die Stabilität ist echt.
- **DLR voller Rang, Rosenbrock $f = 16$:** echte Entartung
  ($\lambda_{\min} \approx 10^{-22}$, teils leicht negativ). Die
  Lanczos-Schätzung meldet sie rund 1250 Iterationen zu spät, weil
  `_lanczos_spectrum_extremes` $\lambda_{\min}$ absolut bei $10^{-15}$
  kappt (`_dlrcmaes.py`, l. 1044) `[code]`.
- **CMA-ES $f = 8$:** Alle Abbrüche kommen von der **absoluten** Schranke
  $\lambda_{\min} < 10^{-14}$ in `CMAES.check_termination` (`_cmaes.py`,
  l. 700) `[code]`, bei einer Kondition von nur $1{,}5\cdot10^4$ bis
  $1{,}1\cdot10^7$; $\sigma$ steigt dabei auf 2,5 bis 1600. Hansen prüft
  nur relativ („ConditionCov“, Anhang B.3, S. 34) `[paper]`. Deshalb
  wurde LC nachgeschoben.
- **Lanczos-Schätzung:** Auch bei $r = 1$ überschätzt sie $\lambda_{\min}$
  auf dem Ellipsoid deutlich (Median des relativen Fehlers 13 bei
  $n = 100$, 398 bei $n = 300$, $f = 256$). `CLAUDE.md`, §8, Punkt 9
  („genau bis Rang ~10“) gilt also nicht bei stark gespreizter Diagonale.
  Folgen hat das hier nicht, weil der exakte Test nie auslöst.

### 2.4 Rangabhängiger Faktor (L3)

Faktor $(n/r)^\beta$ auf $c_1$, $c_\mu$; bei $r = 1$ also 10, 32, 100 für
$\beta = 0{,}5;\ 0{,}75;\ 1$, bei vollem Rang 1 `[numerical]`
(`results/L3/L3_table.txt`):

| Funktion | Std. $f = 16$ | $\beta = 0{,}5$ | $\beta = 0{,}75$ | $\beta = 1$ | $r = 1$, $f = 16$ |
|---|---|---|---|---|---|
| Sphere | 11.4k | 11.6k | 11.0k | 10.9k | 11.6k |
| Bent-Cigar | 28.1k | 28.4k | 28.3k | 30.5k | 28.3k |
| Discus | 18.6k | 22.8k | 17.1k | **14.1k** | 18.4k |
| Ellipsoid | 68.3k | 215k | 114k | 66.0k | **36.6k** |
| Rotated Ellipsoid | 330k | 323k | 328k | 322k (2/5) | 441k |
| Rosenbrock (k/10) | 182k (9) | 334k (10) | 182k (7) | – (0) | 186k (8) |

- Nur auf dem Discus ist $\beta = 1$ besser als $f = 16$ (0,76×).
- Auf dem Ellipsoid ist $\beta = 1$ gleich schnell wie $f = 16$, der Rang
  aber größer (Mittel 12,3 statt 6,5). Fester Rang 1 mit $f = 16$ bleibt
  fast doppelt so schnell.
- $\beta = 1$ scheitert auf Rosenbrock (0/10) und auf dem Rotated
  Ellipsoid (3/5 mit `MAX_COND_NUM_EXCEEDED`). Der mittlere Rang ist dort
  2,0 bzw. 3,6, der Faktor also etwa 50 bzw. 28. Das passt zum Scheitern
  bei $f = 32$ in L0 `[conjecture]`. Ob diese Abbrüche echt sind, ist
  nicht geprüft.

## 3. Deutung

- **H1 gilt** `[numerical]`: Bei gleichem $f$ wird DLR mit kleinem Rang
  schneller, wo CMA-ES schon langsamer wird. Der Restaufwand gegenüber
  $f = 1$ ist auf Discus, Ellipsoid und Rosenbrock bei DLR $r = 1$,
  $f = 16$ 2- bis 3,5-mal kleiner als bei CMA-ES mit bestem $f$
  (0,21 / 0,17 / 0,29 gegen 0,44 / 0,59 / 0,83). H2 trifft nur schwach zu: CMA-ES gewinnt bis $f = 4$
  etwas, bei $n = 300$ etwas mehr (Discus 0,21× bei $f = 16$), Anteil (c).
- **Warum kleiner Rang mehr verträgt** `[conjecture]`: Hansens Raten
  ($c_1 \approx 2/n^2$) sind an die etwa $n^2/2$ Freiheitsgrade eines
  vollen $C$ gekoppelt. Bei $r = 1$ lernt DLR etwa $2n$ Parameter
  ($U$-Spalte und $\psi$); das Verhältnis ist etwa $n/4$, also 25 bei
  $n = 100$ und 75 bei $n = 300$. Die beobachteten Grenzen passen grob
  dazu (DLR $r = 1$ stabil bei $f = 16$ bzw. $f = 256$, Gewinn flacht ab
  $f \approx 128$ ab). Belegt ist das nicht. Zusätzlich halten $\psi$ und
  die $\alpha$-Skalierung (CLAUDE.md, §6, (h)) $\lambda_{\min}$ fern
  von 0.
- **Warum der Rotated Ellipsoid nicht profitiert** `[conjecture]`: Er
  braucht viele Richtungen außerhalb der Koordinatenachsen. Diese
  lernt DLR nur über $U$, nicht über $\psi$; schnelleres Lernen hilft der
  Darstellung nicht (Ursache (a), wie in der Parameterstudie).
- **Warum CMA-ES bei großem $f$ langsamer wird** ist nicht untersucht
  `[conjecture]`: vermutlich zu kurzes Gedächtnis (das volle $C$ mittelt
  über zu wenige Generationen) bzw. zu viel Rauschen.
- **Störgröße:** Bei großem $f$ schrumpfen die negativen Gewichte über
  $\alpha^-_{\rm posdef}$ (bei $n = 300$, $f = 256$ fast auf 0). Ein Teil
  des Effekts könnte daher kommen; getrennt wurde das nicht.
- **Rangabhängiger Faktor:** Er koppelt Rate und Rang. Steigt der Rang,
  sinkt die Rate; bleibt er sehr klein, steigt sie über die
  Stabilitätsgrenze. Ein konstantes $f$ ist einfacher und mindestens so
  gut `[numerical]` für die Messwerte, `[conjecture]` für die Deutung.

## 4. Einschränkungen und offene Fragen

- Alle Aussagen gelten für die sechs glatten Funktionen bei $n = 100$ und
  Sphere, Discus, Ellipsoid bei $n = 300$. Rastrigin und rotierte
  Funktionen fehlen bei $n = 300$.
- Die Stabilitätsgrenze von DLR bei $n = 300$ ist nicht gefunden (bis
  $f = 256$ stabil). Bei $n = 100$ liegt sie zwischen 16 und 32, aber nur
  für den Rotated Ellipsoid gemessen (L0, ein Seed).
- L2c ist nach 3 von 27 Läufen abgebrochen; $f = 32, 64$ für CMA-ES bei
  $n = 300$ fehlen, ebenso die Bitprüfung dort. Fortsetzen mit
  `run_lr.py L2c 5` (~3–4 h).
- Ob die `MAX_COND_NUM_EXCEEDED`-Abbrüche in L3 ($\beta = 1$) echt sind,
  ist nicht geprüft.
- Die Lernraten bei großem $f$ sind keine Empfehlung. Die Studie zeigt
  nur, dass die Lernrate der Grund für die gleichen Evaluierungszahlen
  ist und dass der Spielraum vom Rang abhängt.
- Abweichung der Bibliothek von Hansen B.3 (absolute Schranke im
  CMA-ES-Abbruch) und die absolute Kappung in der Lanczos-Schätzung
  sollten den Autoren gemeldet werden; bisher nicht getan.

## 5. Dateien (relativ zu `studies/learning_rate_study/`)

| Datei | Inhalt |
|---|---|
| `PLAN.md` | Plan, Varianten, Einzelergebnisse aller Stufen (§8) |
| `variants/make_*.py` | erzeugen `dlr_variant_lr.py`, `cma_variant_lr.py`, `cma_variant_lrrel.py`, `dlr_variant_lrbeta.py` |
| `study_lr.py`, `run_lr.py` | Konfigurationen und Runner (`run_lr.py <stufe> [prozesse]`, `idcheck`) |
| `diagnostics/cond_check.py` | Stufe D |
| `analysis/analyze_L.py`, `analyze_L3.py`, `analyze_D.py` | Tabellen und Bilder |
| `results/<stufe>/` | Tabellen, Bilder, Task-Listen |
| `results/logs/` | Lauf-Logs |
| `csv_data/` | Ergebnis je Lauf (getrackt); Verläufe in `traces/` git-ignoriert, nur auf dem Ryzen-PC |

## Nachtrag: Woher kommt der Gewinn? (Stufe L4, 06.12.2026)

DLR Standard, $n = 100$, $f = 16$ jeweils nur auf einen Teil der
Lernraten; alle Zeilen mit denselben Gewichten wie $f = 16$; Kontrolle K
mit den Raten von $f = 1$ und den Gewichten von $f = 16$. 175 Läufe;
Einzelheiten in `PLAN.md`, §5 und §8, Tabelle `results/L4/L4_table.txt`.

Verhältnis zu DLR Standard mit $f = 1$ `[numerical]`:

| Funktion | K | nur Varianzen | nur Struktur | nur $c_1$ | nur $c_\mu$ | $f = 16$ |
|---|---|---|---|---|---|---|
| Bent-Cigar | 1,01 | **0,69** | 1,27 | 0,82 | 1,03 | 0,77 |
| Discus | 1,17 | **0,23** | 1,17 | 1,30 | **0,22** | 0,21 |
| Ellipsoid | 1,24 | **0,10** | Absturz | 1/5 | **0,16** | 0,14 |
| Rotated Ellipsoid | 0,93 | 1,10 | 0,84 | **0,65** | 1,54 | 0,85 |
| Rosenbrock | 1,04 | 0,50 | 1,64 | 0,93 | 0,43 | **0,28** |

(Sphere überall 0,95–1,02.)

- **Die negativen Gewichte sind nicht die Ursache:** K ist gleich schnell
  oder langsamer als $f = 1$ `[numerical]`.
- **Auf den separablen Funktionen** kommt der Gewinn vom schnelleren
  Lernen der **Varianzen** ($\mathrm{diag}\,C$) und dort vom
  **Rank-$\mu$-Update**. Schnelle Varianzen allein sind auf dem Ellipsoid
  sogar besser als $f = 16$ (0,10 gegen 0,14) `[numerical]`. Damit
  verhält sich DLR hier wie eine Diagonal-Methode, deren Raten für ein
  volles $C$ bemessen sind und deshalb viel zu klein `[conjecture]`.
- **Auf dem Rotated Ellipsoid** hilft nur die **Struktur** bzw. **$c_1$**
  (Pfad $p_c$). Nur $c_1$ schnell gibt dort das beste Ergebnis von DLR Standard
  (0,65, 3,8× CMA-ES statt 5,8×; voller Rang mit $f = 4$ in L1: 2,6×), lässt aber den adaptiven Rang stark
  wachsen und scheitert auf dem Ellipsoid `[numerical]`.
- **Rosenbrock** braucht beide Teile; erst $f = 16$ auf allem ist dort am
  besten.
- **Schnelle Struktur bei langsamen Varianzen** stürzt auf dem Ellipsoid
  in allen 5 Läufen in der Woodbury-Lösung des Kernels ab `[numerical]`;
  Ursache nicht untersucht.
- Folgerung `[conjecture]`: Ein einziger Faktor auf $c_1$, $c_\mu$ mischt
  zwei Effekte. Den größten Teil liefert eine schnellere Diagonale; ein
  eigener, größerer Faktor nur für $\delta^+$ wäre die naheliegende
  Änderung. Ob er auf weiteren Funktionen und bei $n = 300$ trägt, ist
  nicht geprüft.

## Nachtrag: eigener Faktor nur für die Varianzen (Stufe L5, 06.12.2026)

DLR Standard, Faktor $f_d$ nur auf $c_1$, $c_\mu$ in der Zieldiagonale
$\delta^+$, Low-Rank-Teil unverändert; Gewichte aus den Diagonalraten.
L5a: $n = 100$, sechs Funktionen, $f_d = 4, 16, 64, 256$ (16 aus L4).
L5b: $n = 300$, Sphere, Discus, Ellipsoid, $f_d = 16, 64, 256$. 132
Läufe; Einzelheiten in `PLAN.md`, §5 und §8, `results/L5/`.

Verhältnis zu DLR Standard $f = 1$ `[numerical]`:

| Funktion | $f_d = 16$ | 64 | 256 | $f = 16$ auf allem |
|---|---|---|---|---|
| Bent-Cigar | 0,69 | **0,60** | 0,62 (4/5) | 0,77 |
| Discus | 0,23 | **0,17** | 0,22 (3/5) | 0,21 |
| Ellipsoid | 0,10 | **0,06** | 0/5 | 0,14 |
| Rotated Ellipsoid | 1,10 | 0/5 | 0/5 | **0,85** |
| Rosenbrock | 0,50 | 0/10 | 0/10 | **0,28** |
| Ellipsoid, $n = 300$ | 0,08 | 0,04 | **0,03** | 0,16 |

- **Separable Funktionen:** Ein eigener Diagonalfaktor ist besser als
  derselbe Faktor auf allen Raten. Ellipsoid $n = 100$, $f_d = 64$: 26.5k
  Evaluierungen, 0,15× des besten CMA-ES; $n = 300$, $f_d = 256$: 96k,
  0,08× `[numerical]`.
- **Nicht separable Funktionen:** schlechter als $f$ auf allem und ab
  $f_d = 64$ instabil (Rotated Ellipsoid 5/5 `MAX_COND_NUM_EXCEEDED`,
  Rosenbrock 0/10) `[numerical]`. Echtheit der `MAX_COND`-Abbrüche nicht
  geprüft.
- **Abhängigkeit von $n$:** Auf den separablen Funktionen liegt die Grenze
  bei $n = 100$ zwischen 64 und 256, bei $n = 300$ über 256 `[numerical]`.
- **Folgerung:** Ein eigener Faktor für die Varianzen ist kein
  allgemeiner Gewinn. Er lohnt sich nur, wenn die Funktion (nahezu)
  separabel ist; für eine Einstellung, die auf allen getesteten
  Funktionen läuft, ist bei $n = 100$ $f = 16$ auf allen Raten besser.
  Ob die Grenze auf nicht separablen Funktionen ebenfalls mit $n$ steigt,
  ist nicht gemessen.
