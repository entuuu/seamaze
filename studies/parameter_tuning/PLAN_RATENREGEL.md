# Plan: Lernrate aus Rang und Dimension (Stufe T8)

Stand: 28.12.2026. T8p (Zeitpilot), T8a ($n=100$), T8b ($n=30$) und T8c
($n=300$) sind fertig; Ergebnisse in Abschnitt 9. Branch
`learning-rate-rule` (von `parameter-study`, `3677550`). Baut auf
`PLAN.md` und `BERICHT.md` dieses Ordners auf; deren Regeln, Zielgröße
(Abschnitt 5) und Einstellungen (Abschnitt 6) gelten weiter, soweit hier
nichts anderes steht. Der Ansatz ist getrennt von der Iso-Variante
(`iso-variant`) und wird nicht mit ihr kombiniert.

## 1. Frage

$W$ benutzt den festen Faktor $f = 16$ auf $c_1$ und $c_\mu$. Der Wert ist
bei $n = 100$ von Hand gefunden. Bei $n = 300$ ist er zu klein: Der
Ellipsoid braucht mit $f = 16$ 606k Evaluierungen, mit $f = 128$ 146k (L2)
`[numerical]`.

**Lässt sich der Faktor aus $n$ und dem Rang $r$ berechnen, sodass dieselbe
Formel ohne Nachstellen bei mehreren $n$ funktioniert?**

- Proposal: „learning rates and population size as functions of the rank“.
- Kein Ziel: ein besseres Ergebnis als $W$ bei $n = 100$. Dort liegt das
  Optimum flach zwischen 16 und 64 (T3h, T5).
- Nicht zu erwarten: eine Lösung für den Rotated Ellipsoid. Dort bleibt
  $q \approx 5$ bei jedem bisher getesteten $f$ (T3h).

## 2. Regel

Aus dd-CMA-ES (Akimoto und Hansen, arXiv:1905.05885v1), Gl. (36), (37),
S. 17 `[paper]`, mit $\mu_w = \mu_{\rm eff}$:

$$c_1(m)=\frac{1}{2\left(\frac mn+1\right)(n+1)^{3/4}+\frac{\mu_w}{2}},\qquad
c_\mu(m)=\min\bigl(\mu' c_1(m),\,1-c_1(m)\bigr),\qquad
\mu'=\mu_w+\frac1{\mu_w}-2+\frac{\lambda}{2(\lambda+5)}.$$

$m$ ist die Zahl der Freiheitsgrade des gelernten Teils. Im Paper ist
$m = n(n+1)/2$ für die volle Matrix und $m = n$ für die Diagonale.

**Übertragung auf den Rang** `[conjecture]`:

| Regel | $m(r)$ | Begründung |
|---|---|---|
| **A** (Hauptregel) | $nr-\frac{r(r-1)}2$ | Dimension der symmetrischen Matrizen vom Rang $r$ `[proven]`. Bei $r=1$ gleich der Diagonalrate des Papers, bei $r=n$ gleich der vollen Rate |
| **B** (Vergleich) | $\min\bigl(nr-\frac{r(r-1)}2+n,\ \frac{n(n+1)}2\bigr)$ | zählt $\psi$ mit, weil beide Teile dieselbe Rate bekommen |

Umgerechnet in Faktoren auf die Bibliotheksraten, $c_1(m)/c_1$
`[numerical]` (der Faktor auf $c_\mu$ ist 3–10 % größer):

| $n$, $\lambda$ | Regel | $r=1$ | 2 | 3 | 4 | 5 | 10 | 20 | $r=n$ |
|---|---|---|---|---|---|---|---|---|---|
| 30, 14 | A | 9,0 | 6,1 | 4,7 | 3,8 | 3,3 | 2,0 | 1,3 | 1,1 |
| | B | 6,1 | 4,6 | 3,8 | 3,2 | 2,8 | 1,8 | 1,2 | 1,1 |
| 100, 17 | A | 39,5 | 26,6 | 20,1 | 16,2 | 13,6 | 7,6 | 4,2 | 1,6 |
| | B | 26,5 | 20,0 | 16,1 | 13,5 | 11,6 | 7,0 | 4,0 | 1,6 |
| 300, 21 | A | 155 | 104 | 78 | 63 | 53 | 29 | 15 | 2,1 |
| | B | 104 | 78 | 63 | 52 | 45 | 27 | 15 | 2,1 |

- Bei $n = 100$ trifft A mit den mittleren Rängen von $W$ (3,0 bis 5,0 auf
  Rosenbrock, Rotated Ellipsoid und Ellipsoid, T3h) etwa 14–20, also den
  von Hand gefundenen Wert. Das kann Zufall sein; $n = 30$ und $n = 300$
  prüfen es.
- **$n = 30$ prüft in die Gegenrichtung:** Die Regel sagt dort weniger als
  16 voraus. Stimmt sie, ist $f = 16$ bei $n = 30$ zu schnell.
- Unterschied zu L3 (Faktor $(n/r)^\beta$, instabil bei $\beta = 1$):
  A fällt flacher mit $r$ und beginnt bei $n = 100$ mit 39,5 statt 100. L3
  lief außerdem ohne Reskalierung.

**Was gleich bleibt:** $c_c$, $c_\sigma$, $d_\sigma$, $\kappa = 0$, Quantil
0,95, Toleranz 0,01, Hysterese 5/2, eine gemeinsame Rate für Struktur und
Diagonale ($g = 1$). Das Paper ändert $c_c$ mit (Gl. (38)); hier nicht,
damit nur eine Größe wechselt. **Alle** DLR-Läufe außer Standard laufen
mit Reskalierung (`rescale_exponent=20`), auch $W$.

## 3. Risiken

1. **Rückkopplung Rate–Rang** `[conjecture]`: Bei $n = 100$ sinkt der Rang
   mit $f$ (Ellipsoid 5,0 → 3,5 → 2,8 für $f = 16, 32, 64$, T3h
   `[numerical]`). Eine höhere Rate senkt also den Rang, und das erhöht die
   Rate. Nach oben ist das durch den Wert bei $r = 1$ begrenzt. Sichtbar
   im Rangverlauf der Traces; der Faktor folgt eindeutig aus $r$.
2. **Neuer Bereich bei $n = 30$:** $c_1+c_\mu$ erreicht bei $r = 1$ 0,071.
   Bei $n = 100$ war 0,056 ($f = 64$) stabil (T3h).
3. **Zu vorsichtig bei $n = 300$:** Beim Ellipsoid war $f = 128$ und 256
   am besten (L2). A gibt bei Rang 4–5 nur 53–63.
4. **Rosenbrock:** Der Erfolg hängt stark am Seed. Deshalb 20 Seeds bei
   $n = 30$ und $100$ und jede Auswertung auch ohne Rosenbrock.

## 4. Variante und Prüfungen (T8.0)

`variants/make_dlr_tunerate.py` erzeugt `dlr_variant_tunerate.py`:
Patches von `make_dlr_tunescale.py`, dazu das neue Argument
`rate_rule` (`None`, `'A'`, `'B'` und `'const'` nur zum Testen). Nach
jeder Rangänderung werden zusammen neu gesetzt: Strukturrate,
Diagonalrate und die Gewichte (`_refresh_weights`, wie in
`make_dlr_lrbeta.py`). Die Bibliothek bleibt unverändert.

Alle Prüfungen müssen bestehen, bevor eine Stufe startet:

| Prüfung | Erwartung |
|---|---|
| `rate_rule=None` gegen `dlr_tunescale` | bitweise gleich |
| `rate_rule='const'` (fester Faktor 16, aber über den neuen Weg samt Neuberechnung nach Rangwechsel) gegen $W$ mit Reskalierung | bitweise gleich |
| Regel bei festem Rang gegen Handrechnung | Tabelle aus Abschnitt 2 |
| $r = 1$ und $r = n$ | Werte des Papers für $m = n$ und $m = n(n+1)/2$ |
| nach jedem Rangwechsel | Struktur-, Diagonal- und Gewichtsraten passen zum aktuellen Rang |

**Zeitpilot T8p:** $n = 300$, Rosenbrock und Rotated Ellipsoid, Regel A und
$f = 128$, Seed 230 (4 Läufe). Rosenbrock lief bei $n = 300$ noch nie.
Obergrenze bei vollem Budget: 429k Iterationen zu 1,2–4,3 ms, also
9–31 min je Lauf.

## 5. Stufen

Budget $3\cdot10^4 n$, Ziel $10^{-8}$, Ryzen mit 5 Prozessen. Sechs
Funktionen (Sphere, Bent-Cigar, Discus, Ellipsoid, Rotated Ellipsoid,
Rosenbrock). Abstürze zählen als Fehlschlag. Nach jeder Stufe Bericht und
Warten auf Okay.

| Stufe | $n$, $\lambda$ | Konfigurationen | Seeds | Läufe | Dauer `[conjecture]` |
|---|---|---|---|---|---|
| T8a | 100, 17 | A, B, $f = 16$ ($W$), $f = 32$, DLR Standard, CMA-ES $f = 1$ und $f = 4$ | 210–214, Rosenbrock 210–229 | 315 | 35–45 min |
| T8b | 30, 14 | A, B, $f = 4, 8, 16$, DLR Standard, CMA-ES $f = 1$ | wie T8a | 315 | 10–15 min |
| T8c | 300, 21 | A, B, $f = 16, 64, 128$ | 0–2, Rosenbrock 210–214 | 100 | 1–1,5 h (nach T8p) |

- **Seeds 0–2 bei T8c**, damit CMA-ES ($f = 1$ aus F2) und DLR Standard
  (F2) nicht neu gerechnet werden: Allein CMA-ES braucht dort 32 min je
  Ellipsoid-Lauf. Die Regel hat keinen eingestellten Wert, die bekannten
  Seeds verzerren ihr Ergebnis also nicht. Die festen Faktoren sind auf
  diesen Seeds zum Teil bekannt; das begünstigt höchstens die Gegner.
- Rosenbrock bei $n = 300$ hat deshalb kein $q$, nur den Vergleich unter
  den DLR-Varianten.
- B war bei $n = 300$ nur für den Fall vorgesehen, dass A scheitert; das ist
  bei $n = 30$ eingetreten (Abschnitt 9).
- $n = 1000$ wird nicht gerechnet (Entscheidung 28.12.2026): Die Kosten auf
  dem Ellipsoid sind dort nicht abschätzbar, ein Lauf kann Stunden dauern.
  Nachtrag: Mit einer Rangobergrenze ist das jetzt geplant (`PLAN_N1000.md`).

## 6. Auswertung und Entscheidung (vorab festgelegt)

> **Änderung am 28.12.2026, nach T8a ($n=100$) und T8b ($n=30$), vor T8c
> ($n=300$):** Über die Regel entscheidet nur noch $n = 300$; $n = 30$ und
> $n = 100$ werden berichtet. Grund: Der realistische Einsatz liegt bei
> $n\ge1000$, $n = 30$ ist dafür nicht aussagekräftig (Nutzer). Die
> Änderung geschah **in Kenntnis des Ergebnisses**, dass A bei $n = 30$ an
> E1 (nicht schlechter als $W$) scheitert; nach der ursprünglichen Fassung
> unten ist A verworfen. Die Grenzwerte bleiben gleich. „Bei jedem $n$“ in
> E1 und E3 sowie „$n = 30$ oder $n = 300$“ in E2 heißt jetzt „bei
> $n = 300$“. Mit den Regeln gab es bei $n = 300$ bis dahin nur die zwei
> Pilotläufe (Seed 230, in T8c nicht enthalten). B wird genauso geprüft;
> besteht nur B, ist das weiter nur ein Hinweis und braucht neue Seeds.
> Aussagen über $n\ge1000$ bleiben Extrapolation `[conjecture]`: A gäbe
> bei $n = 1000$ und Rang 1 den Faktor 701, bei Rang 4 noch 282 vor.

Für zwei Konfigurationen $X, Y$ und jedes $n$: $G_n(X/Y)$ = geometrisches
Mittel über die Funktionen von $\mathrm{ERT}_X/\mathrm{ERT}_Y$, je Funktion
auf $[0{,}1;\,10]$ gekappt. CMA-ES kürzt sich darin heraus. Immer
doppelt: mit und ohne Rosenbrock. Dazu 95-%-Intervalle aus
Bootstrap über die Seeds (gepaart), nur zur Einordnung.

| | Bedingung für Regel A |
|---|---|
| **E1** nicht schlechter als $W$ | $G_n(A/W)\le1{,}15$ bei jedem $n$ |
| **E2** überträgt sich besser | $G_n(A/W)\le1/1{,}15$ bei $n = 30$ oder $n = 300$ |
| **E3** nah am besten festen Faktor | $G_n(A/f^\ast_n)\le1{,}15$ bei jedem $n$, $f^\ast_n$ = bester getesteter fester Faktor bei diesem $n$ |
| **E4** Nebenbedingung gegen DLR Standard | ERT je Funktion $\le1{,}15\times$ (Rosenbrock $1{,}3\times$); kein Fehlschlag, wo Standard alles löst; Rosenbrock höchstens 4 Erfolge weniger bei 20 Seeds. Bei $n = 300$ ohne Rosenbrock |

E1 bis E3 müssen mit **und** ohne Rosenbrock gelten. Die Grenze von 4
Erfolgen ersetzt „$k/N$ nicht kleiner“: Zwei gleich gute Verfahren mit
Erfolgsquote 0,7 bis 0,9 verletzen die alte Bedingung bei 20 Seeds in
39–43 % der Fälle, die neue in 1–6 % `[numerical]`.

| Ergebnis | Folgerung |
|---|---|
| E1–E4 erfüllt | A ersetzt den festen Faktor 16 |
| E1, E3, E4, aber nicht E2 | Regel gleichwertig; $W$ bleibt, A dient als Begründung des Werts |
| E1, E2, E4, aber nicht E3 | richtige Richtung, falsche Stärke; berichten, nicht nachstellen |
| E1 oder E4 verletzt | A verworfen. Erfüllt B die Bedingungen, ist das nur ein Hinweis und braucht neue Seeds |

**Kein Nachstellen:** Vorfaktoren oder Exponenten der Regel werden nach den
Läufen nicht angepasst. Sonst wäre sie wieder ein Tuning-Ergebnis.

**Berichtet wird außerdem:** $q$ und $k/N$ je Funktion, mittlerer Rang,
mittlerer Faktor (aus den Traces), Zeit pro Iteration nur zur
Einordnung. Grafik: ERT gegen festen Faktor je $n$, mit der Regel als
eigener Marke.

## 7. Danach (nicht Teil dieses Plans)

Schnellere Varianzen getrennt von der Struktur: multiplikatives Update
$C\leftarrow TCT$ mit diagonalem $T$ und der Dämpfung aus dd-CMA-ES
(Gl. (31)). Eigener Plan, erst nach T8.

## 8. Code und Ausgaben

- `variants/make_dlr_tunerate.py`; Stufen `T8p`, `T8a`, `T8b`, `T8c` in
  `study_tune.py`; Prüfungen in `run_tune.py idcheck`;
  `analysis/analyze_T8.py`.
- Neue Labels mit Zusatz `| rule=A` bzw. `| rule=B`.
- Daten in `csv_data/results/T8*/`, Tabellen und Grafiken in
  `results/T8*/`, Ergebnisse als neuer Abschnitt 9 in diesem Dokument.

## 9. Ergebnisse

### Prüfungen und Zeitpilot T8p ($n=300$, 4 Läufe, 28.12.2026)

- Alle Prüfungen aus Abschnitt 4 bestanden (`run_tune.py ratecheck`,
  `results/logs/T8_ratecheck.log`) `[numerical]`.
- Seed 230: Regel A löst den Rotated Ellipsoid (2,79M Evaluierungen,
  279 s). Der feste Faktor 128 stürzt dort ab (`LinAlgError`). Rosenbrock
  endet bei beiden im lokalen Minimum 3,987 (227 s und 422 s).
- T8c dauert danach eher 45–75 min `[conjecture]`.

> **Korrektur 28.12.2026 (gilt für T8p und T8c):** Alle Läufe mit „fest 128“
> waren falsch eingestellt. Die Struktur lief mit Faktor 128, die Diagonale nur
> mit 64 (alter Deckel in `space.py`). Die Abstürze und das schlechte Ergebnis
> sagen deshalb nichts über den Faktor 128. Mit mitlaufender Diagonale lösten
> bei $n=1000$ auch 256 und 512 alle Läufe (`PLAN_N1000.md`, Abschnitt 7).
>
> **Nachgeholt als T8r** (Faktor 128, $n=300$, gleiche Seeds, 20/20 gelöst)
> `[numerical]`: **128 ist dort der beste feste Faktor, und Regel A verletzt E3
> knapp**, $G(A/128)=1{,}153$ (95 %: 1,11–1,22; Grenze 1,15), ohne Rosenbrock
> 1,070 (1,02–1,13). E1, E2 und E4 bleiben erfüllt. Nach der Tabelle in
> Abschnitt 6 heißt das für $n=300$: „richtige Richtung, falsche Stärke“. Der
> Rückstand kommt vom Ellipsoid (235k gegen 145k) und von Rosenbrock (1,73M
> gegen 1,03M), wo der Rang ohne Obergrenze hochläuft und die Rate drückt (27,9
> und 17,3 gegen 4,0 und 2,8). Auf dem Rotated Ellipsoid ist Regel A besser
> (2,82M gegen 3,24M). 128 liegt am Rand des Rasters.

### T8a ($n=100$) und T8b ($n=30$), je 315 Läufe, kein Absturz (28.12.2026)

Tabellen: `results/T8a/T8a_table.txt`, `results/T8b/T8b_table.txt`;
Grafik: `results/T8/T8_factor.png`. Geometrisches Mittel von $q$
`[numerical]`:

| | $n=30$, alle | ohne Rosenbrock | $n=100$, alle | ohne Rosenbrock |
|---|---|---|---|---|
| Regel A | 0,900 | 0,822 | 0,576 | 0,631 |
| Regel B | 0,886 | 0,830 | 0,596 | 0,672 |
| fest 4 | 0,902 | 0,867 | – | – |
| fest 8 | 0,894 | 0,798 | – | – |
| fest 16 ($W$) | **0,777** | **0,770** | 0,663 | 0,661 |
| fest 32 | – | – | 0,590 | **0,613** |
| DLR Standard | 1,463 | 1,369 | 1,504 | 1,508 |

Kriterien aus Abschnitt 6 (Verhältnis zu $W$: alle / ohne Rosenbrock):

| | $n=30$ | $n=100$ |
|---|---|---|
| A gegen $W$ | **1,159** / 1,067 | 0,869 / 0,955 |
| B gegen $W$ | 1,141 / 1,078 | 0,899 / 1,017 |
| E1 (nicht schlechter als $W$) | A **verletzt**, B erfüllt | beide erfüllt |
| E2 (um 1,15 besser als $W$) | beide nicht | zählt hier nicht |
| E3 (nah am besten festen Faktor) | A **verletzt**, B erfüllt | beide erfüllt |
| E4 (Nebenbedingung gegen Standard) | beide erfüllt | beide erfüllt |

- **Nach der vorab festgelegten Regel ist A verworfen** (E1 bei $n=30$).
- **Das ist knapp und hängt an Rosenbrock:** 95-%-Intervall 0,98–1,34;
  lässt man je einen Rosenbrock-Seed weg, liegt der Wert zwischen 1,11 und
  1,19. A und $W$ lösen dort beide 16/20, die gelösten Läufe brauchen fast
  gleich viel (24k gegen 25k). Der Unterschied kommt nur daher, dass
  Fehlläufe von A länger bis zum Abbruch brauchen (186k gegen 59k).
- **Die Vorhersage für $n=30$ ist unabhängig davon falsch:** 16 ist dort
  nicht zu schnell, sondern der beste getestete Wert, auch ohne
  Rosenbrock, und liegt am Rand des Rasters. Die Regel gab im Mittel nur
  4,3 bis 9,0.
- **Rückkopplung auf dem Ellipsoid, $n=100$:** Der mittlere Rang ist
  bei A 11,8 und bei B 19,0 statt 5,0 bei $W$; der Faktor fällt auf etwa 10.
  Hoher Rang senkt die Rate, und der Rang bleibt hoch.
- **Rosenbrock, $n=100$:** A 19/20 und B 20/20 Erfolge gegen 15/20 bei $W$.
  Für A gegen $W$ nicht gesichert (Fisher-Test $p=0{,}18$), bei $n=30$
  nicht zu sehen (alle 16/20).

### T8c ($n=300$), 100 Läufe, 6 Abstürze (28.12.2026, 94 min)

Tabelle: `results/T8c/T8c_table.txt`. ERT relativ zu $W$ (fest 16),
geometrisches Mittel; Rang und Zeit je Lauf auf dem Ellipsoid (5 Prozesse
parallel) `[numerical]`:

| | alle | ohne Rosenbrock | Rosenbrock $k/N$ | Rang | Zeit |
|---|---|---|---|---|---|
| Regel A | 0,778 | 0,826 | 5/5 | 27,9 | 786 s |
| Regel B | 0,844 | 0,862 | 4/5 | 49,3 | 1608 s |
| fest 16 ($W$) | 1 | 1 | 4/5 | 12,6 | 139 s |
| fest 64 | 0,749 | 0,810 | 5/5 | 5,0 | 23 s |
| fest 128 (T8r, korrekt eingestellt) | **0,674** | **0,773** | 5/5 | 4,0 | 11 s |

- **Kriterien in der geänderten Fassung (nur $n=300$): A erfüllt E1, E2 und
  E4; E3 nur gegen 16 und 64, gegen 128 knapp nicht (Korrektur oben).** E1/E2 gegen $W$: 0,778 / 0,826 (nötig 1,15 bzw. 0,870). E3 gegen
  den besten festen Faktor 64: 1,039 / 1,021. E4 (Nebenbedingung gegen DLR
  Standard) ohne Verletzung. B erfüllt sie ebenfalls (0,844 / 0,862;
  1,127 / 1,064), überall etwas schwächer als A.
- **Nach der ursprünglichen Fassung bleibt A verworfen** (E1 bei $n=30$).
- **Kein fester Faktor passt überall:** Der beste getestete ist 16 bei
  $n=30$, 32 bei $n=100$ und 128 bei $n=300$. A liegt ohne Einstellen bei
  $n=100$ innerhalb von 4 %, bei $n=300$ um 15 % dahinter.
- **Hinfällig (falsche Einstellung, Korrektur oben):** Fest 128 bricht auf Ellipsoid und
  Rotated Ellipsoid in 6/6 Läufen mit `LinAlgError` ab. A erreicht bei
  Rang 1 sogar 155 und bleibt stabil. In L2 (automatisches Intervall,
  ohne Reskalierung) löste $f=128$ den Ellipsoid 3/3, dort lief die
  Diagonale mit.
- **Schwäche: Rang und Rechenzeit.** Auf dem Ellipsoid und auf Rosenbrock
  schaukelt sich der Rang hoch (A: 27,9 und 17,3; fest 64: 5,0 und 8,8).
  A braucht dort 34- bzw. 3,5-mal so viel Rechenzeit wie fest 64. Die
  Kriterien messen nur Evaluierungen und erfassen das nicht.
- Der Rotated Ellipsoid bleibt bei $q\approx5$ (A 5,39; $W$ 4,97).
- Nur 3 Seeds je Funktion (Rosenbrock 5).

### Warum der Rang hochläuft (28.12.2026, vorhandene Traces, keine neuen Läufe)

`analysis/analyze_T8_rank.py`; Tabelle `results/T8/T8_rank_table.txt`,
Grafik `results/T8/T8_rank.png`. Nur ein Lauf je Konfiguration.

- **Ellipsoid, $n=300$** `[numerical]`: Mit Regel A (Rate aus $n$ und
  Rang) steigt der Rang bis 222, der Faktor fällt von 155 auf 2,2. 96 % der
  Rechenzeit fallen bei Rang über 50 an. Bei $n=100$ dasselbe bis Rang 75.
  Der Ellipsoid ist achsenparallel, Rang 1 reicht dort (L2, D): Der
  zusätzliche Rang bildet keine Struktur der Zielfunktion ab.
- **Auch bei festem Faktor 16 steigt der Rang** (bis 33), bei 64 nicht
  (höchstens 12). Die Regel erzeugt das Problem nicht, sie verstärkt es.
- **Verstärkung:** A senkt die Rate etwa wie $1/(r+1)$. Stellt sich bei
  fester Rate $c$ der Rang $r\sim c^{-g}$ ein, schaukelt sich die Schleife
  für $g>1$ auf und bleibt für $g<1$ beschränkt. Aus den festen Faktoren
  geschätzt `[numerical]`, vier Phasen des Laufs, $n=300$:

| | 1 | 2 | 3 | 4 | Verlauf mit A |
|---|---|---|---|---|---|
| Ellipsoid | 0,53 | 0,62 | 0,96 | 1,35 | läuft in Phase 3 davon |
| Rotated Ellipsoid | 0,68 | 0,38 | 0,69 | 0,56 | beschränkt (höchstens 13) |
| Rosenbrock | 0,57 | 0,59 | 0,30 | 0,01 | bis 50, fällt dann zurück |

  Das passt zum Verlauf, ist aber aus je einem Lauf geschätzt. Bei
  $n=100$ passt es nur grob (Ellipsoid 0,82; 0,45; 1,85; 0,89).
- **Vermutete Ursache in der Rangwahl** `[conjecture]`: Die
  Rauschschwelle kommt aus einem einzigen Update und ist proportional zu
  $c$. In $C$ sammelt sich das Rauschen vieler Updates an, elementweise mit
  Streuung $\approx\sigma\sqrt{c/2}$ (gleitendes Mittel unabhängiger
  Beiträge mit Streuung $\sigma$ `[proven]`; für das gekappte $C$ und den
  größten Eigenwert nicht gezeigt). Das Verhältnis ist
  $1/\sqrt{2c}$: bei $n=300$ etwa 8 für Faktor 64, 16 für Faktor 16, 43 für
  Faktor 2,2. Je kleiner die Rate, desto mehr Rauschen gilt als Signal.
- **Nachtrag (28.12.2026):** Diese Erklärung ist vermutlich unvollständig.
  Die Rangwahl entfernt die Diagonale in der Basis des Niedrigrangteils
  statt in den Koordinaten und misst dadurch auch Varianzunterschiede.
  Beide Erklärungen prüft `PLAN_RANGWAHL.md`.
  Außerdem gilt $1/\sqrt{2c}$ nur für den Rang-$\mu$-Teil; mit dem Pfad-Term
  $c_1p_cp_c^\top$ ist das angesammelte Rauschen 2,4- bis 3,9-mal größer.
- **Folge für $n\ge1000$** `[conjecture]`: Die Raten der Bibliothek fallen
  etwa wie $1/n^2$, das Verhältnis wächst also wie $n$. Die Rangwahl wird
  mit $n$ schlechter, auch ohne Ratenregel.
