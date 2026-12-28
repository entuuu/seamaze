# Plan: Rangregel mit angesammeltem Rauschen (Stufe T10)

> **Abgelegt am 28.12.2026, wird nicht gerechnet (Ausblick).** Grund: Der
> Rang läuft nur unter Regel A (Rate aus $n$ und Rang) weit davon; mit festem
> Faktor 64 bleibt er auf dem Ellipsoid bei $n=300$ bei höchstens 12. Die
> größte Schwäche, der Rotated Ellipsoid, würde dadurch nicht besser. Vorrang
> hat die Lernratenfrage bei $n=1000$ (`PLAN_N1000.md`). Gültig bleiben die
> isolierten Vorprüfungen in Abschnitt 3, auch die Einsicht, dass eine größere
> Schwelle ohne Probeplatz den Rang bei 1 festhält.

Stand: 28.12.2026, **nichts davon ist als Optimierungslauf gerechnet, nur
die isolierten Vorprüfungen in Abschnitt 3**. Branch `learning-rate-rule`.
Folgt auf T9 (Messung der Rangwahl, `PLAN_RANGWAHL.md`, Abschnitt 8). Regeln
und Einstellungen wie in `PLAN.md`, Abschnitt 6.

## 1. Frage

T9 hat gezeigt `[numerical]`: Der Rang wächst auf dem Ellipsoid, weil die
Schwelle nur das Rauschen eines Updates kennt. Echte Struktur sieht der Code
zu schwach, weil er die Diagonale in der Basis $\hat U$ statt in den
Koordinaten entfernt.

**Hält eine Rangregel, die beides ändert, den Rang klein, wo nichts zu lernen
ist, ohne auf dem Rotated Ellipsoid Evaluierungen zu kosten?**

## 2. Regel

Im Update, statt des Rauschtests des Codes:

1. **Maß in den Koordinaten:** $\hat C=\hat U\hat S\hat U^\top$,
   $D=\mathrm{diag}(\delta^+)$, $P=\mathrm{orth}(D^{-1/2}\hat U)$. Spektrum
   $\sigma$ = Beträge der Eigenwerte von
   $P^\top D^{-1/2}\bigl(\hat C-\mathrm{diag}(\hat C)\bigr)D^{-1/2}P$.
   Kosten $O(nr^2)$, wie das Update selbst.
2. **Schwelle $\tau$ aus einer Formel** statt aus 32 Vorzeichenzügen: der
   größte Eigenwert, den zufällige Selektion bei den aktuellen Raten
   ansammelt. $\tau$ hängt nur von $n$, $c_1$, $c_\mu$, $c_c$ und den Gewichten
   ab, wird nur nach einer Ratenänderung neu berechnet und braucht keinen
   $O(n^2)$-Speicher.
3. **Zahl der gesicherten Richtungen** $r_{\rm sig}$: 99 % der Energie von
   $\max(\sigma-\tau,0)$, wie bisher; 0, wenn nichts über $\tau$ liegt.
4. **Ein Platz auf Probe:** Ziel ist $\max(1,\ r_{\rm sig}+b)$ mit $b=1$.
   Hysterese 5/2 (Rang +1 nach 5, −1 nach 2 Signalen) unverändert.

**Warum der Probeplatz nötig ist:** Beim Kürzen gehen die Korrelationen der
verworfenen Richtungen verloren, nur ihre Varianz bleibt in $\psi$ `[code]`.
Eine neue Richtung bringt also nur den Beitrag eines Updates mit. In
Korrelations-Koordinaten ist das im Mittel höchstens etwa $c\,n$ (Eigenwerte
von Korrelationsmatrizen sind $\le n$), bei $n=300$ und Faktor 64 rund 2,4
gegen $\tau=26$. Ohne Probeplatz käme sie nicht hinein. Mit Probeplatz bleibt
eine Richtung mehr gespeichert als gesichert ist und kann über $1/c$
Generationen anwachsen. T9 konnte das nicht zeigen: Dort hatte der alte Code
den Rang schon aufgebaut.

**Formel für $\tau$.** Annahme: geweißte Schritte $z\sim\mathcal N(0,I_n)$, von
den Gewichten unabhängig, Raten konstant. Das angesammelte Rauschen ist dann
$N=\sum_ja_jg_jg_j^\top$ mit unabhängigen $g_j\sim\mathcal N(0,I_n)$. Oberer Rand des
Spektrums für großes $n$, minus Mittelwert:

$$\tau=\min_{0<x<1/a_{\max}}\Bigl[\frac nx+\sum_j\frac{a_j}{1-a_jx}\Bigr]-\sum_ja_j .$$

Diese Randformel ist aus der Zufallsmatrixtheorie bekannt; eine Quelle liegt
nicht in `../Paper/`, sie ist hier nur numerisch geprüft (Abschnitt 3). Die
Summe hat zwei Teile:

- **Rang-$\mu$:** $a=c_\mu w_ie^{-cs}$; das Integral über $s$ gibt
  $-\frac1{cx}\sum_i\ln(1-x\,c_\mu w_i)$.
- **Pfad:** $p$ ist stationär mit Korrelation $e^{-g|s-s'|}$,
  $g=-\ln(1-c_c)$. Die $a_j$ sind die Eigenwerte des Kerns
  $c_1e^{-c(s+s')/2-g|s-s'|}$ auf $s,s'>0$. Mit $\varphi=e^{-cs/2}\psi$ wird
  daraus $\psi''=\bigl(g^2-\frac{2gc_1}{a}e^{-cs}\bigr)\psi$, $\psi'(0)=g\psi(0)$.
  Lösung $\psi=J_\nu(\beta e^{-cs/2})$, $\nu=2g/c$, $a=k/\beta^2$ mit
  $k=8gc_1/c^2$; die Randbedingung gibt $J_{\nu-1}(\beta)=0$ `[proven]`
  (Zeit als stetig behandelt, Näherung für $c,c_c\ll1$; größter Eigenwert
  gegen den diskretisierten Kern auf $10^{-5}$ gleich `[numerical]`). Mit $y^2=kx$:
  $$\sum_j\frac{a_j}{1-a_jx}=\frac{k\,J_\nu(y)}{2y\,J_{\nu-1}(y)} .$$

Kein Wert ist an Läufen eingestellt. $b=1$ ist der kleinste Wert, der das
Eintrittsproblem löst.

## 3. Vorprüfungen (isoliert, ohne Optimierer) `[numerical]`

**Schwelle** (`analysis/check_threshold.py`,
`results/T10/T10_threshold.txt`): Formel gegen simulierte zufällige Selektion.

| Fall | $\tau$ | Simulation Median | 95 % |
|---|---|---|---|
| $n=100$, Faktor 16 / 64 | 8,7 / 16,6 | 7,9 / 14,2 | 9,6 / 15,9 |
| $n=300$, Faktor 16 / 64 | 10,9 / 25,7 | 9,7 / 22,3 | 10,5 / 26,0 |
| $n=300$, Regel A (Rate aus $n$ und Rang), Rang 1 / 5 | 36,6 / 22,9 | 33,4 / 19,7 | 38,2 / 23,2 |
| $n=1000$, Regel A, Rang 1 / 5 | 116 / 79 | 111 / 76 | 118 / 78 |

- Die Formel liegt 4–17 % über dem Median, also nahe am 95-%-Quantil, das der
  Code auch bisher benutzt.
- Gegen die Schattenmatrizen aus T9 (echte Läufe) beträgt das Verhältnis
  Messung / Formel 0,73–1,06. Ausnahme ist der davonlaufende Rang unter Regel A
  (1,41): Dort sinkt die Rate schneller, als das alte Rauschen vergeht.

**Rangregel** (`analysis/check_rank_rule.py`,
`results/T10/T10_rank_rule.txt`): Update mit Schritten aus einem bekannten
$C^\ast$; Rang im Mittel der zweiten Hälfte, Spanne über $n=100$ (Faktor 16, 64),
$n=300$ (Faktor 64) und je 2 Seeds.

| wahre Struktur, Varianzen | Code | $b=0$ | $b=1$ | $b=2$ |
|---|---|---|---|---|
| keine, gleich | 1,1–1,8 | 1 | 1 | 2 |
| keine, 1 bis $10^6$ | 1,8–3,3 | 1 | 1 | 2 |
| 3 Richtungen, gleich | **1,3–2,2** | **1** | 3,8–4 | 4,8–5 |
| 3 Richtungen, 1 bis $10^6$ | 2,3–6,0 | **1** | 3,8–4 | 4,8–5 |

- $b=0$ findet echte Struktur nie; die Kombination aus T9 wäre so
  unbrauchbar gewesen.
- $b=1$ trifft immer 3 + 1.
- Der jetzige Code findet bei gleichen Varianzen zu wenig, bei ungleichen
  meist zu viel.
- **Grenze:** Das Modell hat feste, starke Struktur (Eigenwerte 25–100) und
  Schritte ohne Selektion. Ein echter Lauf ist schwieriger.

## 4. Risiken

1. **Struktur unter der Schwelle wird nicht gelernt.** Richtungen mit
   Korrelations-Eigenwert $<\tau$ zählen nicht. Auf dem Rotated Ellipsoid
   erwarte ich Rang 3–4 statt bisher 4–6 (T9, Regel A und Faktor 64, $n=300$)
   `[conjecture]`. Das kann Evaluierungen kosten: In T7 (Laufzeit gegen
   Toleranz) brauchte Rang 2,1 statt 10 1,6-mal so viele `[numerical]`.
2. **Regel A wird schneller und kann abstürzen.** Kleinerer Rang heißt
   größere Rate: Bei $n=300$ gibt A bei Rang 1 Faktor 155, bei Rang 2 104, bei
   Rang 3 78. Faktor 128 ist dort in T8c (Ratenregeln gegen feste Faktoren) auf
   beiden Ellipsoiden in allen Läufen gescheitert `[numerical]`. Deshalb läuft
   die Rangregel auch mit festem Faktor.
   **Nachtrag:** Diese Läufe waren falsch eingestellt (`PLAN_N1000.md`,
   Abschnitt 7), das Risiko ist damit nicht belegt.
3. **Rückkopplung unter Regel A in beide Richtungen** `[conjecture]`: $\tau$
   sinkt mit dem Rang ($n=300$: 36,6 bei Rang 1, 22,9 bei Rang 5, 10,5 bei
   Rang 20 `[numerical]`). Kleiner Rang hebt also die Schwelle und hält den
   Rang klein; wächst er einmal, wird die Schwelle niedriger und er kann
   weiter davonlaufen. Mit festem Faktor gibt es das nicht.
4. **Rauschmodell:** Auf dem Ellipsoid lag die Korrelation in T9 zeitweise
   deutlich über dem Modell, vor allem bei kleinen Raten. Dort kann der Rang
   weiter über 2 liegen.
5. **Konstante Raten:** Nach einem Ratenwechsel stimmt $\tau$ erst nach etwa
   $1/c$ Generationen.

## 5. Variante und Prüfungen (T10.0)

`variants/make_dlr_tunerank.py` erzeugt `dlr_variant_tunerank.py` aus
`dlr_variant_tunerate` mit `rank_rule=None|'acc'` und `rank_trial=1`. Die
Bibliothek bleibt unverändert. Mit `'acc'` entfallen die 32
Eigenzerlegungen je Update.

| Prüfung | Erwartung |
|---|---|
| `rank_rule=None` gegen `dlr_variant_tunerate` | bitweise gleich |
| $\tau$ im Löser gegen `check_threshold.py` | gleich, auch nach jedem Rangwechsel |
| $\tau$ für Rang 1 bis $n$, $n=30$ bis 3000 | endlich und positiv |
| Rangvorschlag im Löser gegen numpy-Nachrechnung | in jeder geprüften Generation gleich |
| isoliertes Modell aus Abschnitt 3 mit dem Kernel der Variante | 3 + 1 bzw. 1 |

## 6. Läufe

Alles übrige wie $W$ (Faktor 16 auf $c_1,c_\mu$, Update in jeder Generation),
mit Reskalierung. „Alt“ ist die jetzige Rangwahl; diese Läufe liegen aus T8
schon vor und werden auf denselben Seeds verglichen.

| Teil | $n$ | neue Rangregel mit | Seeds | Läufe | Dauer |
|---|---|---|---|---|---|
| T10a | 100 | Faktor 16, Regel A | 210–214, Rosenbrock 210–229 | 90 | 5–10 min |
| | 100 | Kontrolle $b=0$, Faktor 16, nur beide Ellipsoide | 210, 211 | 4 | |
| T10b | 300 | Faktor 64, Regel A | 0–2, Rosenbrock 210–214 | 40 | 10–30 min |

Sechs Funktionen wie in T8: Sphere, Bent-Cigar, Discus, Ellipsoid, Rotated
Ellipsoid, Rosenbrock. Dauer mit 5 Prozessen aus den Zeiten in T8 geschätzt;
die obere Zahl gilt, wenn mehrere Läufe das Budget ausschöpfen.

**$n\ge1000$** ist der eigentliche Einsatzbereich, aber erst nach T10b
sinnvoll: Dann sind Rang und Zeit je Generation bekannt, und ich schlage
einzelne Läufe mit gemessener Zeitschätzung vor. $\tau/n$ ist unter Regel A bei
$n=300$ und $n=1000$ fast gleich (Rang 1: 0,12), die Nachweisgrenze wird mit
$n$ also nicht schlechter.

## 7. Auswertung (vorab festgelegt)

**$n=300$ entscheidet**, getrennt für Faktor 64 und Regel A. $n=100$ wird
berichtet. ERT = Evaluierungen aller Läufe / Zahl der Erfolge; $G$ =
geometrisches Mittel von ERT neu / ERT alt über die Funktionen, je Funktion
auf $[0{,}1;\,10]$ gekappt. Abstürze zählen als Fehlschlag.

| | Bedingung |
|---|---|
| **R1** Rang bleibt klein | Ellipsoid: mittlerer Rang $\le4$ und Maximum $\le8$ in jedem Lauf (alt: Median 5,2 und Maximum 12 bei Faktor 64; 10,2 und 222 bei Regel A) |
| **R2** im Mittel nicht teurer | $G\le1{,}15$, mit und ohne Rosenbrock |
| **R3** nirgends deutlich teurer | ERT je Funktion $\le1{,}15\times$ alt, Rosenbrock $\le1{,}3\times$ |
| **R4** zuverlässig | kein Absturz; ohne Rosenbrock alles gelöst; Rosenbrock höchstens ein Erfolg weniger |

| Ergebnis | Folgerung |
|---|---|
| R1–R4 mit beiden Raten | neue Rangregel übernehmen; nächster Schritt $n=1000$ |
| R1–R4 nur mit Faktor 64 | Rangregel gut, aber Regel A nicht darauf abgestimmt (Risiko 2, 3) |
| R1–R4 nur mit Regel A | berichten; nur übernehmen, wenn es sich auf neuen Seeds bestätigt |
| R1 erfüllt, R2 oder R3 nur wegen Rotated Ellipsoid verletzt | Regel verwirft nützliche Struktur (Risiko 1); nicht übernehmen, berichten |
| R1 verletzt | Rauschmodell reicht in echten Läufen nicht (Risiko 4) |
| R4 verletzt | nicht übernehmen; Ursache des Absturzes berichten |

**Kontrolle $b=0$:** Vorhersage mittlerer Rang $\le1{,}2$ auf beiden
Ellipsoiden. Liegt er darüber, stimmt die Begründung des Probeplatzes in
echten Läufen nicht.

**Kein Nachstellen:** $b$, $\tau$ und die Toleranz werden nach den Läufen nicht
angepasst.

**Berichtet wird außerdem:** Rang und Zeit je Funktion, Rangverlauf aus den
Traces. Zeiten sind nur auf demselben Rechner mit 5 Prozessen vergleichbar.

**Grenzen:** Bei $n=300$ nur 3 Seeds (Rosenbrock 5), ein Unterschied um
10–15 % ist damit nicht sicher erkennbar. Die Seeds sind aus T8 bekannt, und
der davonlaufende Rang, der diesen Plan ausgelöst hat, stammt von ihnen. Die
Regel hat keinen darauf eingestellten Wert, trotzdem braucht eine Übernahme
eine Bestätigung auf neuen Seeds.

## 8. Code und Ausgaben

`variants/make_dlr_tunerank.py`; Stufen `T10a`, `T10b` in `study_tune.py` mit
Label-Zusatz `| rank=acc b=1`; Prüfungen in `run_tune.py rankcheck`;
`analysis/analyze_T10.py`; Daten in `csv_data/results/T10*/`, Tabellen und
Grafiken in `results/T10*/`.
