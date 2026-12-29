# Plan: Lernraten $c_1$, $c_\mu$ für DLR-CMA-ES (Stufe L)

Stand: 04.12.2026. Folgeplan zur Parameterstudie
(`../parameter_study/PLAN.md`, `BERICHT.md`) und zu Schritt F4 in
`../parameter_study/PLAN_SKALIERUNG.md`. Lies dieses Dokument ganz, bevor
du etwas startest. Die festen Regeln aus `../parameter_study/PLAN.md`,
Abschnitt 2, gelten weiter: Bibliothek nicht ändern, Varianten nur als
erzeugte Kopien, Commits nur auf Wunsch und nur nach `origin`, nie zwei
Studienläufe gleichzeitig, vor Läufen über 1 h Umfang und Dauer nennen,
nach jedem Schritt berichten und auf Okay warten.

## 1. Ziel

DLR-CMA-ES nutzt in seamaze dieselben Lernraten wie CMA-ES `[code]`:
$c_1$ (Hansen (57)) und $c_\mu$ (58) sind für ein volles $C$ mit etwa
$n^2/2$ Freiheitsgraden bemessen. DLR lernt nur $O(nr)$ Parameter. Der Haken
$(n/r)^\beta$ in `_get_learning_rates` ist mit `beta = 0.0` abgeschaltet
(`seamaze/optimizers/_dlrcmaes.py`, l. 393). Deshalb spart DLR keine
Evaluierungen (`BERICHT.md`, Stufe F) `[numerical]`.

| Leitfrage | Erwartung `[conjecture]` |
|---|---|
| L1: Spart ein größerer Faktor auf $c_1$, $c_\mu$ Evaluierungen bei kleinem Rang? | bei $r = 1$ auf Discus und Ellipsoid ja, weil $\psi$ dann schneller lernt; auf der Sphere eher nicht ($C = I$ ist schon richtig) |
| L1: Gilt das auch bei vollem Rang? | nein oder kaum; Hansens Raten sind für ein volles $C$ abgestimmt, große Faktoren sollten instabil werden |
| L1: Wie reagiert die Rangwahl? | offen; $c_\mu$ skaliert auch die Rauschmatrix im Bootstrap (l. 1575) |

Nur $c_1$ und $c_\mu$ werden verändert. **Nicht** verändert werden:
- $c_c$: Der Zeithorizont des Pfads hängt von $n$ ab, nicht von $r$, und
  $c_c$ bestimmt das automatische Intervall.
- $c_\sigma$, $d_\sigma$, $c_m$: Sie sind nicht DLR-spezifisch.
- Die Euler-Schrittweite $h$: Sie ist exakt ein gemeinsamer Faktor auf
  $c_1$ und $c_\mu$, also redundant (Herleitung: $d$ ist linear in $c_1$,
  $c_\mu$) `[proven]`.

**Nicht Ziel:** Tuning. Gesucht ist, ob die Lernrate der Grund für die
Gleichheit der Evaluierungen ist und ob der Gewinn vom Rang abhängt.

## 2. Was schon bekannt ist

Stufe A, $n = 100$, $\lambda = 17$, Ryzen 5 2600, 5 Prozesse; Median der
Evaluierungen erfolgreicher Läufe und Summe der Wandzeit über alle Seeds
`[numerical]` (`../parameter_study/csv_data/results/A/A.csv`):

| Funktion | CMA-ES | DLR Standard | DLR $r=1$ | DLR voll, Int. 1 |
|---|---|---|---|---|
| Sphere | 12 138 | 11 934 | 11 934 | 11 696 |
| Bent-Cigar | 36 856 | 36 584 | 36 686 | 36 431 |
| Discus | 89 148 | 86 479 | 86 819 | 86 904 |
| Ellipsoid | 307 870 | 480 029 | 213 452 | 210 698 |
| Rotated Ellipsoid | 66 742 | 386 937 | 467 347 | 230 486 |
| Rosenbrock (k/10) | 393 848 (8) | 660 790 (7) | 644 232 (7) | 393 499 (10) |
| Wandzeit ohne Rastrigin | – | 1574 s | 597 s | 1400 s |

Mittlerer Rang von DLR Standard: 1,0–1,6 auf Sphere, Bent-Cigar und Discus,
19 auf dem Ellipsoid, 3,7 auf dem Rotated Ellipsoid, 4,8 auf Rosenbrock.

Wert der Raten bei $n = 100$, $\lambda = 17$ `[numerical]`:
$c_1 = 1{,}95\cdot10^{-4}$, $c_\mu = 6{,}81\cdot10^{-4}$, $c_c = 0{,}0389$.
Bei Faktor 32 wäre $c_1 + c_\mu = 0{,}028$, weit unter 1.

## 3. Variante

`variants/make_dlr_lr.py` erzeugt `variants/dlr_variant_lr.py` aus dem
Bibliotheks-`_dlrcmaes.py` (Stand `ec782a1`), nach dem Vorbild von
`../parameter_study/variants/make_dlr_variants.py`: Textersetzungen mit
`assert count == 1`, Bibliothek unverändert.

Zwei Ersetzungen:
1. Neues Konstruktor-Argument `lr_factor=1.0` nach `random_state=42`.
2. Direkt nach der Zuweisung von `self._lr_rank_mu_base` (l. 282–289):
   $$c_1' = f\,c_1,\qquad c_\mu' = \min\bigl(1 - c_1',\ f\,c_\mu\bigr).$$

Warum das genügt `[code]`:
- `_get_learning_rates` gibt bei $\beta = 0$ die Basiswerte zurück.
- $\alpha_\mu^-$, $\alpha_{\rm posdef}^-$ und die negativen Gewichte werden
  danach aus den skalierten Werten berechnet (l. 295–308).
- $c_c$ bleibt unverändert, damit auch $p_c$ und das automatische Intervall
  $\lceil\sqrt{r/(n c_c)}\rceil$.
- Ein konstanter Faktor hängt nicht vom Rang ab. Die Gewichte, die nur in
  `__init__` berechnet werden, passen also auch nach Rangänderungen zu den
  Raten.

**Identitätsprüfung:** Mit `lr_factor=1.0` muss die Variante bitweise
gleich der Bibliothek laufen. Dazu je ein Lauf DLR Standard und DLR voll
(Rotated Ellipsoid, $n = 30$, Seed 3) mit Variante und Bibliothek und
Vergleich von `iterations`, `f_best`, `final_rank`, `mean_rank`. Zusätzlich
in L1 die Läufe mit Faktor 1 gegen die Stufe-A-CSV vergleichen
(`float_precision='round_trip'`).

## 4. Ordner und Code

```
studies/learning_rate_study/
  PLAN.md                  dieses Dokument
  variants/make_dlr_lr.py  erzeugt dlr_variant_lr.py
  study_lr.py              Konfigurationen L0, L1 (nutzt run_single,
                           make_label, FUNCTIONS aus ../parameter_study/study.py)
  run_lr.py                Runner: <stufe> [prozesse], idcheck
  analysis/analyze_L.py    Tabellen und Plots
  results/L0, results/L1   Tabellen, Plots, Task-Manifeste (getrackt)
  results/logs/            Logs (getrackt)
  csv_data/                Ergebnis je Lauf (getrackt), Verläufe (git-ignoriert)
```

- `study_lr.py` hängt `variants/` an `sys.path`. Damit findet
  `_solver_class('dlr_lr')` aus `study.py` die Variante, auch in den
  Worker-Prozessen.
- Labels: `make_label(...)` plus ` | lr=<f>`, zum Beispiel
  `DLR | lam=17 | s0=0.3 | adaptive | tol=0.01 | int=auto | lr=4`. Kein
  Label wird für eine geänderte Konfiguration wiederverwendet.
- Verläufe für Seed 0 alle 10 Iterationen. `run_single` schreibt Verläufe
  fest nach `../parameter_study/csv_data/`. Der Runner ruft es deshalb mit
  `trace=True` (nur Seed 0) auf und schreibt die Zeilen selbst nach
  `csv_data/results/traces/<stufe>/`.
- `.gitignore` braucht eine Zeile
  `studies/learning_rate_study/csv_data/**/traces/`, dazu Ausnahmen für `results/logs/*.log` wie bei der Parameterstudie.
- Einstellungen wie in Stufe A (`../parameter_study/PLAN.md`, §3):
  $n = 100$, Ziel $10^{-8}$, Budget $3\cdot10^4 n$, $\sigma_0 = 0{,}3\times$
  Breite, $\lambda = 17$, `tolerance=0`, `sigma_threshold=1e-14`, Seeds 0–4,
  Rosenbrock 0–9.

## 5. Schritte

### L0: Vorbereitung und Pilot (~15 min Wandzeit)

1. Variante erzeugen, Identitätsprüfung (Abschnitt 3), `.gitignore`.
2. Pilot mit Seed 0, 5 Prozessen:

| Größe | Werte |
|---|---|
| Faktor $f$ | 1, 2, 4, 8, 16, 32 |
| Konfigurationen | DLR Standard (adaptiv, Int. auto); DLR $r = 1$ (Int. auto, das ist hier 1); DLR voll, Int. 1 |
| Funktionen | Sphere, Discus, Ellipsoid, Rotated Ellipsoid |

Umfang: 6 × 3 × 4 = **72 Läufe**. Geschätzt ~30 min CPU, also ~10 min
Wandzeit; den Takt gibt DLR Standard auf dem Ellipsoid vor (~120 s je Lauf
bei $f = 1$) `[conjecture]`.

Zweck: den sinnvollen Bereich von $f$ finden (wo wird es besser, ab wann
instabil?) und die Zeiten für L1 neu schätzen. Danach berichten und die
Faktoren für L1 festlegen lassen.

### L1: Hauptlauf (~1–3 h Wandzeit)

| Größe | Werte |
|---|---|
| Faktor $f$ | 1 und höchstens 3 weitere aus L0 (Vorschlag: 2, 4, 8, je nach Pilot verschoben) |
| Konfigurationen | wie L0 |
| Funktionen | Sphere, Bent-Cigar, Discus, Ellipsoid, Rotated Ellipsoid, Rosenbrock |
| Seeds | 0–4, Rosenbrock 0–9 |
| Prozesse | 5 (Ryzen) |

Umfang: 4 × 3 × 35 = **420 Läufe**.

Schätzung `[conjecture]`:
- Bei $f = 1$ ~1 h CPU (Wandzeitsummen aus Abschnitt 2).
- Größere Faktoren sollten bei Erfolg schneller sein.
- Fehlschläge laufen bis zum Budget (176 000 Iterationen): $r = 1$
  ~100 s, voll ~550 s, Standard bei hohem Rang bis zum Wandzeitdeckel
  2700 s.
- Daraus 4–12 h CPU, also **~1–3 h Wandzeit**. Vor dem Start mit den
  L0-Zeiten neu rechnen und bestätigen lassen.

Rastrigin fehlt absichtlich: Es wird nie gelöst, läuft bis zum Budget und
misst Stagnation (Ursache (c)), nicht die Lernrate.

### L2 (nur nach Rückfrage): Abhängigkeit von $n$

Nur wenn L1 bei kleinem Rang einen Gewinn zeigt: bester Faktor und Faktor 1
bei $n = 300$ ($\lambda = 21$), DLR $r = 1$ und Standard auf Sphere,
Discus und Ellipsoid, Seeds 0–2. Zweck: Wächst der Gewinn mit $n/r$, wie
das Argument mit den Freiheitsgraden erwarten lässt?

Ausführung nach L1 (04.12.2026), erweitert um die CMA-ES-Kontrolle:

| Größe | Werte |
|---|---|
| $n$, $\lambda$ | 300, 21; Budget 9 Mio., Wandzeitdeckel 24 300 s |
| DLR $r = 1$, DLR Standard | $f = 4, 16, 32, 64$ |
| CMA-ES, Int. 1 (Kontrolle) | $f = 4, 8, 16$ |
| Funktionen, Seeds | Sphere, Discus, Ellipsoid; 0–2 |
| Referenz $f = 1$ | Stufe F2 der Parameterstudie (gleiche Labels ohne `lr`, gleiche Seeds), nicht neu gerechnet |

- Umfang: (2 × 4 + 3) × 3 × 3 = **99 Läufe**.
- Die DLR-Faktoren reichen bis zum Verhältnis der Freiheitsgrade,
  $n(n+1)/2$ zu $2n$, also etwa 75 bei $n = 300$. CMA-ES läuft nur bis 16,
  denn bei $n = 100$ scheiterte es dort überall.
- Leitfrage: Verschiebt sich die Stabilitätsgrenze von DLR $r = 1$ mit $n$
  nach oben, die von CMA-ES nicht? Dann hängt die verträgliche Rate an
  $n/r$ (H1).
- Schätzung aus den F2-Zeiten `[conjecture]`: etwa 3,5 h CPU, mit
  5 Prozessen **~45–75 min**. Den kritischen Pfad bilden CMA-ES auf dem
  Ellipsoid mit $f = 4$ (bei $f = 1$ ~33 min je Lauf) und DLR Standard auf
  dem Ellipsoid mit $f = 4$ (bei $f = 1$ ~24 min).

### LC: CMA-ES-Kontrolle mit Hansens Abbruchtest (nach D, 06.12.2026)

Grund: In Stufe D war jeder CMA-ES-Abbruch die absolute Schranke
$\lambda_{\min} < 10^{-14}$ in `CMAES.check_termination` (`_cmaes.py`,
l. 700). Eine echte Kondition $\ge 10^{14}$ lag nie vor. Hansen, Anhang
B.3, S. 34, prüft nur relativ.

- Variante `variants/make_cma_lrrel.py` → `cma_variant_lrrel.py`: wie
  `cma_variant_lr.py` (Faktor $f$), dazu eine Ersetzung im Abbruchtest:
  - alt: `min_eval < 1e-14 or (max_eval / (min_eval + 1e-15)) >= 1e14`;
  - neu: `min_eval <= 0.0 or max_eval >= 1e14 * min_eval`.
- Solver-Schlüssel `cma_lrrel`, Label `CMA-ES korr. | … | int=1 |
  stop=rel | lr=<f>`.
- Identitätsprüfung bei $f = 1$ gegen die Bibliothek (Rotated Ellipsoid,
  $n = 30$, Seed 3).
- Läufe, die nie an die absolute Schranke kamen, müssen bitweise gleich
  wie mit `cma_lr` laufen. Das wird bei $n = 300$, $f = 16$ auf Sphere
  und Discus geprüft.

| Teil | $f$ | Funktionen | Seeds | Läufe |
|---|---|---|---|---|
| L1c, $n = 100$ | 8, 16 | die sechs aus L1 | wie L1 | 70 |
| L2c, $n = 300$ | 16, 32, 64 | Sphere, Discus, Ellipsoid | 0–2 | 27 |

- Schätzung `[conjecture]`: ~1–1,5 h Wandzeit mit 5 Prozessen.
- Größtes Risiko: CMA-ES-Läufe bei $n = 300$ ohne Konvergenz laufen bis
  zum Budget (bis ~2 h je Lauf).
- Auswertung in `analyze_L.py` als eigene Konfiguration „CMA-ES, Hansen-
  Abbruch“ in L1 bzw. L2.

### L3 (nur nach Rückfrage): rangabhängiger Faktor $(n/r)^\beta$

Nur wenn L1 zeigt, dass kleiner Rang größere Faktoren verträgt als voller
Rang. Dann braucht die Variante zusätzlich:
- Neuberechnung von $\alpha_{\min}$ und den Gewichten nach jeder
  Rangänderung, nicht nur in `__init__`;
- Kappung $c_1 + c_\mu \le 1$;
- $c_c$ nicht skalieren. Mit dem Haken wie in der Bibliothek wäre bei
  $\beta = 1$, $r = 1$ $c_c = 3{,}89$, und $\sqrt{c_c(2-c_c)}$ in l. 1262
  würde NaN `[code]`.

Bei $\beta > 0$ hängt die Rate am Rang und der Rang an der Rate. Deshalb
kommt L3 erst nach dem konstanten Faktor.

Ausführung (freigegeben 06.12.2026):

- Variante `variants/make_dlr_lrbeta.py` → `dlr_variant_lrbeta.py` mit
  Argument `lr_beta` (Standard 0):
  - $c_1' = (n/r)^\beta c_1$ und
    $c_\mu' = \min\bigl(1 - c_1',\ (n/r)^\beta c_\mu\bigr)$;
    $c_c$ wird nicht skaliert.
  - Die Gewichte (mit $\alpha^-_{\min}$) werden in eine Methode
    ausgelagert. Sie läuft in `__init__` und nach jeder Rangänderung
    direkt nach `_get_learning_rates()`.
- Identitätsprüfung: $\beta = 0$ läuft bitweise gleich wie die Bibliothek.
- Läufe: DLR Standard (adaptiv, Int. auto) mit $\beta = 0{,}5;\ 0{,}75;\
  1$. Das ergibt bei $r = 1$ die Faktoren 10, 32, 100; bei voller Rang
  bleibt es bei 1.
  - $n = 100$, die sechs Funktionen aus L1, Seeds wie L1: 3 × 35 =
    **105 Läufe**.
  - Vergleich: Standard mit konstantem $f$ (L1), $r = 1$ mit $f = 16$,
    CMA-ES (L1, L1c).
  - Ein Lauf mit festem $r = 1$ wäre bei konstantem $f = n^\beta$ dasselbe
    wie L1 und entfällt.
- Schätzung `[conjecture]`: ~15–30 min.

### D: exakte Kondition bei großem Faktor (nach L2, 06.12.2026)

Frage: Ist die Stabilität von DLR bei großem $f$ echt, oder löst der
Abbruch `MAX_COND_NUM_EXCEEDED` bei DLR nur zu spät aus, weil er auf einer
Lanczos-Schätzung beruht (`CLAUDE.md`, §8, Punkt 9)?

- Werkzeug: `CovCheck` aus Stufe K
  (`../parameter_study/diagnostics/cov_checks.py`) mit `lanczos=True`,
  aufgerufen aus `diagnostics/cond_check.py`. Es liest nur Kopien und
  rechnet in jedem bzw. jedem 5. Update:
  - das exakte Spektrum von $C$ mit `eigvalsh`;
  - einen numpy-Nachbau der Lanczos-Schätzung mit eigenem Generator;
  - das Abbruchkriterium der Bibliothek mit exakten Werten (`stop_ex`)
    und mit Lanczos-Werten (`stop_lz`);
  - die Kondition relativ zur Hesse-Matrix (C3).
- Die Läufe bleiben bitweise gleich; `analyze_D.py` vergleicht sie mit
  L1/L2.

| Teil | Konfigurationen | Funktionen | Prüfung |
|---|---|---|---|
| D1, $n = 100$ | DLR Standard, $r = 1$, voll (Int. 1) mit $f = 16$; CMA-ES mit $f = 8$ | Discus, Ellipsoid, Rotated Ellipsoid, Rosenbrock | jedes Update |
| D2, $n = 300$ | DLR Standard, $r = 1$ mit $f = 64$ und $256$ | Discus, Ellipsoid | jedes 5. Update |

- Seeds 0–2, 72 Läufe. Schätzung ~15–30 min `[conjecture]`.
- Entscheidend sind zwei Fälle:
  - `stop_ex` > 0 in Läufen, die nicht abgebrochen wurden: Der exakte
    Test hätte gestoppt, die Stabilität wäre ein Artefakt.
  - Die maximale exakte Kondition liegt weit unter $1/\varepsilon$: Die
    Stabilität ist echt.

### L4: Aufteilung der Raten (Plan 06.12.2026, freigegeben mit K, nur DLR Standard)

**Frage.** L1 zeigt, dass $f = 16$ auf $c_1$, $c_\mu$ DLR mit kleinem Rang
stark beschleunigt. Woher kommt der Gewinn?
- **L4a:** Kommt er vom Lernen der **Varianzen** ($\mathrm{diag}\,C$) oder
  vom Lernen der **Low-Rank-Struktur** ($U$, $s$)?
- **L4b:** Kommt er von **$c_1$** (Rank-one-Update über den Pfad $p_c$) oder
  von **$c_\mu$** (Rank-$\mu$-Update)?

**Wie der Kernel die Raten nutzt** `[code]` (`_adaptive_bug_step`,
`_dlrcmaes.py`, l. 1343–1707). $c_1$ und $c_\mu$ werden nur dort
verwendet, sonst nur für die Gewichte in `__init__`:
- **Zieldiagonale** $\delta^+$ (l. 1418–1427), mit Zerfallsrate
  $d = c_1 + c_\mu\sum_j w_j^\circ - c_1\delta(h_\sigma)$:
  $$\delta^+ = c_1 p_c^{\odot2} + c_\mu\sum_i w_i^\circ y_i^{\odot2}
    + (1-d)\bigl(\mathrm{diag}(U\mathrm{diag}(s)U^\top) + \psi\bigr).$$
- **K-Schritt** (l. 1437–1441) und **S-Schritt** (l. 1508–1512): mit
  denselben $c_1$, $c_\mu$, $d$.
- **Bootstrap-Rauschmatrix** der Rangwahl (l. 1575): mit $c_\mu$.
- **Weißung** in der Rangwahl (l. 1531): mit $\delta^+$.
- **Danach** $\alpha = \min\bigl(1, \min_i \delta^+_i / \mathrm{diag}(U\mathrm{diag}(s)U^\top)_i\bigr)$,
  $s \leftarrow \alpha s$, $\psi = \delta^+ - \alpha\,\mathrm{diag}(U\mathrm{diag}(s)U^\top)$
  (l. 1697–1705).
- **Folge:** $\mathrm{diag}(C^+) = \delta^+$ exakt. $\psi$ hat keine eigene
  Regel, sondern ist der Rest. Die Diagonalrate bestimmt also, wie schnell
  die **Varianzen** lernen. Die Low-Rank-Rate bestimmt, wie schnell die
  **Richtungen und Korrelationen** in $U$, $s$ lernen. Diese bleiben durch
  $\alpha$ an die Varianzen gebunden.

**Variante** `variants/make_dlr_lrsplit.py` → `dlr_variant_lrsplit.py`
(aus `_dlrcmaes.py`, Stand `ec782a1`):
- Vier Faktoren als Konstruktor-Argumente, jeweils Standard 1:
  `lr_one_u`, `lr_mu_u` (Low-Rank-Teil: K-Schritt, S-Schritt, Bootstrap)
  und `lr_one_d`, `lr_mu_d` (Diagonale $\delta^+$).
- Je Teil gilt $c_1' = f_1 c_1$ und $c_\mu' = \min(1 - c_1',\ f_\mu c_\mu)$.
  Jeder Teil hat seine eigene Zerfallsrate $d$ aus seinen Raten.
- Kernel: zwei zusätzliche `f8`-Argumente
  (`lr_rank_one_diag`, `lr_rank_mu_diag`). Neu ist nur, dass
  `lr_rank_one_adj` und `lr_decay` für $\delta^+$ getrennt berechnet
  werden. Alles andere bleibt wie in der Bibliothek.
- **Gewichte** (über $\alpha^-_{\min}$, Hansen (52)): Sie werden aus den
  jeweils größten verwendeten Raten berechnet,
  $c_1^w = \max(c_{1,u}', c_{1,d}')$ und $c_\mu^w = \max(c_{\mu,u}', c_{\mu,d}')$.
  - Dadurch ist $\delta^+$ nie weniger geschützt als in L1 bei demselben
    Faktor.
  - L4a hat dann dieselben Gewichte wie L1 mit $f = 16$. `lr_w` (Faktor
    auf beide Raten nur für die Gewichte) überschreibt diese Regel.
  - **Geändert vor dem Start:** Alle L4-Zeilen nutzen `lr_w = 16`. Mit der
    Regel oben hätte L4b-1 eine Summe der negativen Gewichte von
    $-2{,}88$ statt $-0{,}91$ ($f = 16$) bzw. $-1{,}29$ ($f = 1$), weil
    dann $\alpha^-_{\mu_{\rm eff}}$ statt $\alpha_\mu^-$ bindet
    `[numerical]` (`results/logs/idcheck.log`). So haben alle Zeilen, K
    und L1 mit $f = 16$ dieselben Gewichte; nur die Raten unterscheiden
    sich.
- Die Bibliothek bleibt unverändert.

**Identitätsprüfung** (`run_lr.py idcheck`, Rotated Ellipsoid, $n = 30$,
Seed 3, DLR Standard):
1. Alle Faktoren 1: bitweise gleich wie die Bibliothek.
2. Alle Faktoren 16: bitweise gleich wie `dlr_lr` mit $f = 16$.
3. Bei `lr_w = 16` müssen die Gewichte gleich denen von `dlr_lr` mit
   $f = 16$ sein (direkter Vergleich der Arrays).

**Läufe** (Faktoren $f_{1,u}, f_{\mu,u}, f_{1,d}, f_{\mu,d}$; Gewichte):

| Name | Low-Rank $c_1$, $c_\mu$ | Diagonale $c_1$, $c_\mu$ | Gewichte | Frage |
|---|---|---|---|---|
| L4a-d | 1, 1 | 16, 16 | wie $f = 16$ | nur Varianzen schnell |
| L4a-u | 16, 16 | 1, 1 | wie $f = 16$ | nur Struktur schnell |
| L4b-1 | 16, 1 | 16, 1 | wie $f = 16$ | nur $c_1$ schnell |
| L4b-μ | 1, 16 | 1, 16 | wie $f = 16$ | nur $c_\mu$ schnell |
| K | 1, 1 | 1, 1 | wie $f = 16$ | Kontrolle: nur die Gewichte |

- Je Zeile nur **DLR Standard** (adaptiver Rang, Intervall automatisch),
  $n = 100$, $\lambda = 17$. Funktionen und Seeds wie L1 (sechs
  Funktionen, 35 Läufe). Zusammen 5 × 35 = **175 Läufe**. Fester Rang 1
  entfällt (Entscheidung 06.12.2026): Er ist in der Praxis keine
  sinnvolle Einstellung; gemessen wird der vollständige Algorithmus.
- **Referenzen** ohne neue Läufe: L1 mit $f = 1$ und $f = 16$, gleiche
  Konfiguration und Seeds.
- **Schätzung** `[conjecture]`: 15–25 min mit 5 Prozessen. Am teuersten
  ist DLR Standard mit langsamen Raten auf dem Ellipsoid (~2 min je Lauf
  wie bei $f = 1$).
- Labels: Basis-Label plus ` | lr1u=<f> lrmuu=<f> lr1d=<f> lrmud=<f> | w=<f|rates>`.

**Auswertung** `analysis/analyze_L4.py`:
- Tabelle je Funktion × Konfiguration × Zeile: $k/N$, Median der
  Evaluierungen, Verhältnis zu L1 $f = 1$ und $f = 16$, mittlerer und
  maximaler Rang, Zeit, Abbruchgründe.
- Effektschwelle 1,15 (Rosenbrock 1,3).
- Punktbild wie in L3.
- Ergebnisse in §8 und als Nachtrag in `BERICHT.md`.

Mögliche Befunde:

| Beobachtung | Bedeutung |
|---|---|
| L4a-d ≈ $f = 16$, L4a-u ≈ $f = 1$ | der Gewinn kommt vom schnelleren Lernen der Varianzen; DLR profitiert dann wie eine Diagonal-Methode |
| L4a-u ≈ $f = 16$ | der Gewinn kommt von der Struktur in $U$, $s$ |
| beide teilweise | beide Teile tragen bei; nicht additiv wegen der Kopplung über $\alpha$ |
| L4b-μ ≈ $f = 16$, L4b-1 ≈ $f = 1$ | das Rank-$\mu$-Update trägt den Gewinn (bei $n = 100$, $\lambda = 17$ ist $c_\mu \approx 3{,}5\,c_1$) |
| L4b-1 ≈ $f = 16$ | der Pfad $p_c$ trägt den Gewinn |
| K deutlich ≠ $f = 1$ | die kleineren negativen Gewichte allein ändern das Ergebnis (Störgröße aus `BERICHT.md`, §3) |
| Rotated Ellipsoid: L4a-u besser als $f = 16$ | schnelle Varianzen stören dort die Struktur |

**Fallstricke:**
- **Kopplung über $\alpha$.** In L4a-u kann der Low-Rank-Teil nicht mehr
  Varianz tragen, als $\delta^+$ (langsam) erlaubt. $\alpha$ drückt $s$
  dann herunter. L4a-u misst also „schnelle Richtungen bei langsamen
  Varianzen“, keine freie Struktur.
- **Rangwahl.** Die Weißung nutzt $\delta^+$ (Diagonalrate), Signal und
  Rauschmatrix nutzen die Low-Rank-Raten. In L4a verschiebt sich deshalb
  das Verhältnis von Signal und Weißung, und der adaptive Rang kann sich
  allein dadurch ändern. Das gehört zum Effekt des vollständigen
  Algorithmus; der Rang wird deshalb immer mit berichtet.
- **Gewichte:** $\alpha_\mu^- = 1 + c_1/c_\mu$ hängt am Verhältnis der
  Raten; deshalb sind die Gewichte in allen Zeilen auf die von $f = 16$
  festgelegt (siehe oben).
- **numba** kompiliert den geänderten Kernel neu (eigenes Modul, 1–3 min).
- **Keine weiteren Varianten** (etwa andere Faktoren als 16, voller Rang,
  $n = 300$) ohne Rückfrage.

### L5: eigener Faktor für die Varianzen (Plan 06.12.2026, noch nicht freigegeben)

**Ausgangslage** (L4, §8) `[numerical]`: Wenn nur die Varianzen
($\delta^+ = \mathrm{diag}\,C^+$) mit $f = 16$ lernen, ist DLR Standard auf
Discus, Ellipsoid und Bent-Cigar so schnell wie oder schneller als mit
$f = 16$ auf allem (Ellipsoid 0,10 gegen 0,14). Auf dem Rotated Ellipsoid
schadet es leicht (1,10), auf Rosenbrock reicht es nicht (0,50 gegen
0,28). L4 hat nur $f_d = 16$ bei $n = 100$ gemessen.

**Fragen:**
1. Wie hängt der Gewinn von der Größe des Diagonalfaktors $f_d$ ab, und
   wo wird es instabil? Low-Rank-Teil bleibt bei $f_u = 1$.
2. Wächst der beste $f_d$ mit $n$? Eine Diagonale hat $n$ Freiheitsgrade
   statt etwa $n^2/2$; nach der Faustregel aus `BERICHT.md`, §3, wäre ein
   Faktor in der Größenordnung $n/2$ zu erwarten (50 bei $n = 100$, 150
   bei $n = 300$) `[conjecture]`.
3. Wie viel kostet $f_d$ auf dem Rotated Ellipsoid, wo die Struktur
   zählt?

**Variante:** keine neue. `dlr_variant_lrsplit.py` aus L4 mit
`lr_one_d = lr_mu_d = f_d`, `lr_one_u = lr_mu_u = 1`. Gewichte mit der
Standardregel der Variante (`lr_w = None`): aus den größten verwendeten
Raten, hier also denen der Diagonale.
- Das schützt $\delta^+$ wie in L1 bei demselben Faktor (Hansen (52),
  $\alpha^-_{\rm posdef}$).
- Summe der negativen Gewichte bei $n = 100$: $-1{,}29$ für $f_d = 4$,
  $-0{,}91$ für 16, deutlich weniger für 64 und 256. Die genauen Werte
  gibt `idcheck` vor dem Lauf aus.
- Nach K (L4) ändern die Gewichte allein das Ergebnis höchstens um 1,24×.
- Bei $f_d = 16$ sind diese Gewichte gleich `lr_w = 16`. L4a-d ist dann
  dieselbe Konfiguration und wird nicht neu gerechnet. Die Prüfung dafür
  ist bitweise Gleichheit eines Laufs.

**Läufe** (nur DLR Standard: adaptiver Rang, Intervall automatisch):

| Teil | $n$, $\lambda$ | $f_d$ | Funktionen | Seeds | Läufe |
|---|---|---|---|---|---|
| L5a | 100, 17 | 4, 64, 256 (16 aus L4a-d) | die sechs aus L1 | wie L1 | 3 × 35 = 105 |
| L5b | 300, 21 | 16, 64, 256 | Sphere, Discus, Ellipsoid | 0–2 | 3 × 9 = 27 |

- **Referenzen** ohne neue Läufe:
  - $n = 100$: DLR Standard $f = 1$ und $f = 16$ auf allem (L1), CMA-ES
    $f = 1$ und $f = 4$ (L1);
  - $n = 300$: DLR Standard $f = 1$ (F2) und $f = 16, 64, 256$ auf allem
    (L2), CMA-ES $f = 1$ (F2) und $f = 4$ (L2).
- L5b nutzt dieselben Funktionen und Seeds wie L2. Der Rotated Ellipsoid
  fehlt dort wie in L2.
- **Schätzung** `[conjecture]`: L5a 10–20 min, L5b 10–60 min mit
  5 Prozessen. Am unsichersten ist L5b auf dem Ellipsoid: Wächst der Rang
  wie bei $f = 16$ auf allem (Mittel 25, 183 s je Lauf) oder stärker, wird
  es länger. L5a und L5b laufen nacheinander. Nach L5a wird berichtet; L5b
  wird nur nach Okay gestartet.
- Labels: Basis-Label plus ` | L5-d<f_d> | lr1u=1 lrmuu=1 lr1d=<f_d>
  lrmud=<f_d> | w=rates`.

**Auswertung** `analysis/analyze_L5.py`:
- Tabelle je Funktion und $f_d$: $k/N$, Median der Evaluierungen,
  Verhältnis zu DLR Standard $f = 1$, zu $f$ auf allem (gleicher Wert) und
  zum besten CMA-ES; mittlerer und maximaler Rang, Zeit, Abbruchgründe.
- Effektschwelle 1,15 (Rosenbrock 1,3).
- Bild: Evaluierungen über $f_d$ (log-x), ein Feld je Funktion. Linien für
  „nur Varianzen“ und „$f$ auf allem“, CMA-ES als Punkte; je ein Bild für
  $n = 100$ und $n = 300$.
- Ergebnisse in §8 und als Nachtrag in `BERICHT.md`.

Mögliche Befunde:

| Beobachtung | Bedeutung |
|---|---|
| „nur Varianzen“ ≤ „$f$ auf allem“ bei allen $f_d$ auf den separablen Funktionen | die Diagonale ist der Hebel; der Low-Rank-Teil braucht keinen Faktor |
| bester $f_d$ bei $n = 300$ deutlich größer als bei $n = 100$ | der Spielraum wächst mit $n$, passend zu $n$ Freiheitsgraden der Diagonale |
| Rotated Ellipsoid wird mit $f_d$ immer schlechter | schnelle Varianzen stören die Struktur; ein Faktor nur für $\delta^+$ ist dann kein allgemeiner Gewinn |
| Abbrüche (`SIGMA_BELOW_THRESH`, `MAX_COND_NUM_EXCEEDED`, Absturz) ab einem $f_d$ | Stabilitätsgrenze der Diagonale |
| Rang wächst mit $f_d$ | Weißung der Rangwahl mit schnellem $\delta^+$ verschiebt die Schwelle (L4, Fallstrick „Rangwahl“) |

**Fallstricke:**
- **Kopplung über $\alpha$:** Schnell schrumpfende Varianzen zwingen
  über $\alpha$ auch $s$ kleiner (Schritt (h)). Die Struktur wird also
  indirekt mitbeschleunigt. „Nur Varianzen“ heißt: nur $\delta^+$ hat den
  großen Faktor.
- **Gewichte** ändern sich mit $f_d$ (siehe oben); nach K eine kleine
  Störgröße, aber bei $f_d = 256$ fast ohne negative Gewichte.
- **Abstürze** wie in L4a-u (Woodbury-Lösung) sind möglich. Sie werden
  gezählt, aber nicht untersucht.
- **Keine weiteren Varianten ohne Rückfrage:** etwa $f_d$ zusammen mit
  $c_1$ im Low-Rank-Teil für den Rotated Ellipsoid, voller Rang oder
  weitere Funktionen.

## 6. Auswertung (`analysis/analyze_L.py`)

1. **Tabelle** je Funktion × Konfiguration × Faktor: $k/N$, Median der
   Evaluierungen erfolgreicher Läufe, Verhältnis zu $f = 1$ und zu CMA-ES
   (Stufe A), mittlerer und maximaler Rang, Wandzeit, Abbruchgründe.
   Effektschwelle 1,15 (Rosenbrock 1,3) wie bisher.
2. **Plot Evaluierungen über $f$** (log-x), ein Feld je Funktion, eine
   Linie je Konfiguration, CMA-ES als waagerechte Linie.
3. **Rang über $f$** für DLR Standard (Mittel und Maximum), dazu die
   Verläufe von Seed 0 (Rang, $\sigma$, $f_{\rm best}$, $\min\psi$).
4. Bericht: `BERICHT.md` in diesem Ordner, mit Kennzeichnung
   `[numerical]`/`[conjecture]`.

Mögliche Befunde:

| Beobachtung | Bedeutung |
|---|---|
| $r = 1$ gewinnt mit $f > 1$, voller Rang verliert | kleiner Rang verträgt größere Raten; spricht für L3 und L2 |
| beide gewinnen | Hansens Raten sind für diese Funktionen bei $n = 100$ vorsichtig; nicht DLR-spezifisch, (c) |
| keiner gewinnt | die Lernrate ist nicht der Engpass; die Gleichheit mit CMA-ES ist strukturell |
| Standard: Rang wächst mit $f$ stärker oder schwächer | Wechselwirkung mit der Rangwahl über den Bootstrap, (b) |
| Rotated Ellipsoid: Abstand zu CMA-ES schrumpft | schnelleres Lernen gleicht einen Teil von (a) aus |
| Abbrüche mit `SIGMA_BELOW_THRESH` oder `MAX_COND_NUM_EXCEEDED` bei großem $f$ | Stabilitätsgrenze |

## 7. Fallstricke

- **Zeitvergleiche** nur innerhalb von L1 (gleicher Rechner, gleiche
  Prozesszahl). Deshalb läuft $f = 1$ in L1 neu und wird nicht aus Stufe A
  übernommen; der Vergleich mit Stufe A dient nur der Bitprüfung.
- **Seeds:** `run_single` setzt numpy und numba; der Runner ändert daran
  nichts.
- **numba** kompiliert die Variante getrennt von der Bibliothek (eigenes
  Modul); die ersten Läufe dauern 1–3 min länger.
- **Bootstrap:** Die Rauschmatrix skaliert mit $c_\mu$, das Signal im
  Kern wächst mit $c_1$ und $c_\mu$. Ob sich die Schwelle relativ zum
  Signal verschiebt, ist offen; der Rang von DLR Standard ist deshalb eine
  eigene Messgröße.
- Das **Intervall** von DLR Standard hängt am Rang. Ändert $f$ den Rang,
  ändert sich auch das Intervall. Falls Standard und $r = 1$
  widersprüchlich reagieren, als Nachtrag Standard mit Intervall 1 prüfen
  (nur nach Rückfrage).

## 8. Durchführung

### L0 (04.12.2026, Ryzen 5 2600, 5 Prozesse)

- Variante: `make_dlr_lr.py`, 8 Zeilen neu, 1 geändert. Identitätsprüfung
  (`run_lr.py idcheck`, `results/logs/idcheck.log`): bitweise gleich
  `[numerical]`. Bitprüfung der 12 Läufe mit $f = 1$ gegen Stufe A: 12/12
  gleich `[numerical]`.
- Bei $f = 32$ begrenzt $\alpha^-_{\rm posdef}$ (Hansen (52)) die negativen
  Gewichte: Summe $-1{,}29 \to -0{,}45$ `[numerical]`. Bei $f \le 16$
  unverändert.
- Lauf: 72 Läufe, 311 s, keine Fehler. Tabelle und Plots in `results/L0/`.
- Befunde, nur Seed 0 `[numerical]`:
  - Discus: alle drei Konfigurationen gleich, $f = 16$: 0,21× von $f = 1$.
  - Ellipsoid: $r = 1$ und voller Rang $f = 16$: 0,16–0,17×; Standard
    $f = 32$: 0,09×, mittlerer Rang 21 → 3,5, Zeit 115 s → 3 s.
  - Sphere: DLR klein unverändert; voller Rang $f = 16$: 1,34×, $f = 32$:
    5,6×.
  - Rotated Ellipsoid: höchstens 0,73× (voll, $f = 4$), Abstand zu CMA-ES
    bleibt ≥ 2,5×; $f = 32$ scheitert in allen drei Konfigurationen mit
    `MAX_COND_NUM_EXCEEDED`.
- Folgerung: Der Gewinn ist bei vollem Rang ebenso groß wie bei $r = 1$.
  Ob er DLR-spezifisch ist, kann nur eine CMA-ES-Kontrolle mit demselben
  Faktor zeigen; voller DLR-Rang ist nicht CMA-ES (Stufe A: Ellipsoid
  0,66×, Rotated Ellipsoid 3,5×).

### L1 (04.12.2026, Ryzen 5 2600, 5 Prozesse)

- Abweichung vom Plan: zusätzlich eine **CMA-ES-Kontrolle** mit demselben
  Faktor (`variants/make_cma_lr.py`, Patch analog zur DLR-Variante,
  Solver-Schlüssel `cma_lr` über einen Wrapper in `study_lr.py`).
  Identitätsprüfung für CMA-ES bitweise gleich `[numerical]`.
- Faktoren 1, 4, 8, 16; 4 Konfigurationen × 4 Faktoren × 35 = 560 Läufe,
  2591 s, keine Fehler. Bitprüfung $f = 1$ gegen Stufe A: 140/140 gleich.
  Tabelle und Plots in `results/L1/`.
- Befunde `[numerical]` (Median der Evaluierungen erfolgreicher Läufe,
  Verhältnis zu $f = 1$ derselben Konfiguration):

  | Funktion | DLR $r = 1$, $f = 16$ | DLR Standard, $f = 16$ | CMA-ES $f = 4$ | CMA-ES $f = 8$ | CMA-ES $f = 16$ |
  |---|---|---|---|---|---|
  | Sphere | 0,97 | 0,95 | 1,02 | 1,22 | 2,55 |
  | Bent-Cigar | 0,77 | 0,77 | 0,91 | 1,36 | 0/5 |
  | Discus | 0,21 | 0,21 | 0,44 | 0,44 | 0/5 |
  | Ellipsoid | 0,17 | 0,14 | 0,59 | 0/5 | 0/5 |
  | Rotated Ellipsoid | 0,94 | 0,85 | 0,58 | 0,64 | 0/5 |
  | Rosenbrock (k/10) | 0,29 (8) | 0,28 (9) | 0,83 (8) | 0/10 | 0/10 |

  - CMA-ES scheitert ab $f = 8$ (Ellipsoid, Rosenbrock) bzw. $f = 16$
    (Bent-Cigar, Discus, Rotated Ellipsoid) immer mit
    `MAX_COND_NUM_EXCEEDED`. DLR $r = 1$ und Standard bleiben bis
    $f = 16$ stabil; ihre Fehlschläge auf Rosenbrock sind das lokale
    Minimum (`SIGMA_BELOW_THRESH`), wie bei $f = 1$.
  - DLR voller Rang liegt dazwischen: Sphere $f = 16$ 1,39×, Bent-Cigar
    1,70×, Rosenbrock $f = 16$ 1/10 (9× `MAX_COND_NUM_EXCEEDED`).
  - Bester Faktor je Verfahren, DLR / CMA-ES: Sphere 0,94 (DLR Standard
    $f = 16$ / CMA-ES $f = 1$), Bent-Cigar 0,84, Discus 0,47 ($r = 1$
    $f = 16$ / CMA-ES $f = 8$), Ellipsoid 0,20 ($r = 1$ $f = 16$ /
    CMA-ES $f = 4$), Rosenbrock 0,55 (Standard $f = 16$ / CMA-ES
    $f = 4$), **Rotated Ellipsoid 8,6** (Standard $f = 16$ / CMA-ES
    $f = 4$, Abstand wächst von 5,8).
  - DLR Standard, Ellipsoid: mittlerer Rang 19 → 6,5, Zeit je Lauf 117 s
    → 7 s (Median). Rosenbrock: Erfolge 7/10 → 9/10.
- Folgerung: Hypothese H1 (kleiner Rang verträgt größere Raten) passt zu
  den Daten, H2 (Hansens Raten allgemein zu vorsichtig) nicht: CMA-ES
  gewinnt nur bis $f = 4$ und deutlich weniger `[numerical]`. Warum DLR
  stabil bleibt, ist offen `[conjecture]`: weniger zu lernende Parameter;
  oder $\psi$ und die $\alpha$-Skalierung halten $\lambda_{\min}$ fest.
- Vorbehalt `[code]`: CMA-ES prüft die Kondition mit der exakten
  Eigenzerlegung, DLR mit einer Lanczos-Schätzung, die $\lambda_{\min}$
  bei hohem Rang überschätzt (`CLAUDE.md`, §8, Punkt 9). Für $r = 1$ und
  Standard (Rang ≤ 18 außer Ellipsoid) ist die Schätzung genau; beim
  vollen DLR-Rang könnte der Abbruch zu spät kommen.

### L2 (04.12.2026, Ryzen 5 2600, 5 Prozesse)

- 99 Läufe, 2652 s, keine Fehler. Referenz $f = 1$ aus Stufe F2. Tabelle
  und Plots in `results/L2/`.
- Befunde `[numerical]`, Verhältnis zu $f = 1$:

  | Funktion | DLR $r = 1$, $f = 16$ | DLR $r = 1$, $f = 64$ | DLR Standard, $f = 64$ | CMA-ES $f = 4$ | CMA-ES $f = 8$ | CMA-ES $f = 16$ |
  |---|---|---|---|---|---|---|
  | Sphere | 0,98 | 0,96 | 0,97 | 0,99 | 1,01 | 1,13 |
  | Discus | 0,14 | 0,09 | 0,09 | 0,36 | 0,24 | 0,21 |
  | Ellipsoid | 0,13 | 0,07 | 0,06 | 0,56 | 0,57 | 0/3 |

  - DLR $r = 1$ und Standard: alle Läufe bis $f = 64$ erfolgreich; die
    Grenze ist bei $n = 300$ nicht erreicht.
  - CMA-ES: Ellipsoid scheitert bei $f = 16$ (`MAX_COND_NUM_EXCEEDED`,
    nach ~820 s), Discus läuft bei $f = 16$ noch.
  - Vergleich mit $n = 100$ (L1), erste Stufe mit Fehlschlag:

    | | $n = 100$ | $n = 300$ |
    |---|---|---|
    | CMA-ES, Ellipsoid | $f = 8$ | $f = 16$ |
    | CMA-ES, Discus | $f = 16$ | > 16 |
    | DLR $r = 1$ | > 16 (L0 Seed 0: 32 noch erfolgreich) | > 64 |

  - Bester Faktor je Verfahren, DLR / CMA-ES: Ellipsoid **0,096**
    ($r = 1$ $f = 64$: 122k / CMA-ES $f = 4$: 1,28 Mio.; bei $n = 100$
    0,20), Discus 0,46 ($r = 1$ $f = 64$ / CMA-ES $f = 16$; bei $n = 100$
    0,47), Sphere 0,97.
  - Gewinn bei gleichem $f$ wächst mit $n$: DLR $r = 1$, $f = 16$,
    Ellipsoid 0,17 → 0,13, Discus 0,21 → 0,14.
  - DLR Standard, Ellipsoid: mittlerer Rang 28 → 6,9, Zeit je Lauf
    1455 s → 18 s; CMA-ES mit bestem $f$ braucht 1018 s.
- Folgerung `[conjecture]`: Beide Grenzen steigen mit $n$. Die von CMA-ES
  verdoppelt sich etwa von $n = 100$ auf 300; Hansens Raten
  ($\sim 2/n^2$) sind bei größerem $n$ also auch für CMA-ES vorsichtiger
  (Anteil (c)). Die Grenze von DLR liegt höher und wurde nicht erreicht.
  Ob sie wie $n/r$ wächst, zeigt L2 nicht; dafür bräuchte es größere
  Faktoren (128, 256) bei $n = 300$.

### L2, Erweiterung $f = 128, 256$ (06.12.2026)

- 36 Läufe (`run_lr.py L2` setzt fort), 117 s, keine Fehler.
- Negative Gewichte bei $n = 300$, begrenzt durch $\alpha^-_{\rm posdef}$:
  Summe $-1{,}22$ bei $f = 1$, $-0{,}51$ bei 64, $-0{,}25$ bei 128,
  $-0{,}13$ bei 256 `[numerical]`. Großes $f$ schaltet die negativen
  Gewichte also weitgehend ab. Das ist eine Störgröße für jede Deutung.
- Alle Läufe erfolgreich (3/3); Verhältnis zu $f = 1$ `[numerical]`:

  | Funktion | $r = 1$: 64 / 128 / 256 | Standard: 64 / 128 / 256 |
  |---|---|---|
  | Sphere | 0,96 / 0,95 / 0,96 | 0,97 / 0,95 / 0,96 |
  | Discus | 0,09 / 0,08 / 0,07 | 0,09 / 0,08 / 0,07 |
  | Ellipsoid | 0,07 / 0,05 / 0,05 | 0,06 / 0,04 / 0,04 |

- Die Stabilitätsgrenze von DLR ist auf diesen drei separablen Funktionen
  auch bei $f = 256$ nicht erreicht. Der Gewinn flacht ab $f = 128$ ab.
  Bester Wert, DLR $r = 1$ auf dem Ellipsoid: 93k gegen 1,28 Mio. bei
  CMA-ES mit bestem $f$, also 0,073×.
- Einschränkung: Bei $n = 100$ scheiterte DLR auf dem **Rotated
  Ellipsoid** schon bei $f = 32$, mit $r = 1$, Standard und vollem Rang
  (L0, Seed 0). Die Stabilität bei großem $f$ gilt also nur für die
  separablen Funktionen. Die rotierte Funktion fehlt in L2.

### D (06.12.2026, Ryzen 5 2600, 5 Prozesse)

- 72 Läufe, 872 s, keine Fehler. Bitprüfung gegen L1/L2: 72/72 gleich;
  die Prüfroutine verändert die Läufe also nicht `[numerical]`. Tabelle
  und Plot in `results/D/`.
- **DLR $r = 1$ und Standard** (alle Funktionen, $f = 16$ bei $n = 100$;
  $f = 64, 256$ bei $n = 300$): Der exakte Abbruchtest löst in keinem
  Update aus (`stop_ex` = 0) `[numerical]`.
  - Maximale exakte Kondition $1{,}3\cdot10^4$ (Rosenbrock) bis
    $1{,}7\cdot10^9$ ($r = 1$, $f = 256$, Ellipsoid, $n = 300$). Das liegt
    mindestens sechs Größenordnungen unter $1/\varepsilon = 4{,}5\cdot10^{15}$.
  - Die Stabilität ist also echt, nicht ein Artefakt der
    Lanczos-Schätzung.
- **DLR voller Rang, $f = 16$, Rosenbrock:** 2 von 3 Läufen brechen ab;
  der Abbruch ist echt.
  - Exaktes $\lambda_{\min} \approx 10^{-22}$ bei
    $\lambda_{\max} \approx 3\cdot10^{-7}$; im letzten Stück wird
    $\lambda_{\min}$ sogar leicht negativ (bis $-2{,}9\cdot10^{-15}$).
  - Der exakte Test hätte etwa 1250 Iterationen früher ausgelöst (bei
    Iteration 30 181 bzw. 30 861 von rund 31 500); $f_{\rm best}$ ändert
    sich in dieser Zeit kaum ($0{,}053 \to 0{,}050$).
  - Ursache der Verzögerung `[code]`: `_lanczos_spectrum_extremes` kappt
    $\lambda_{\min}$ **absolut** bei $10^{-15}$ (`_dlrcmaes.py`, l. 1044).
    Ist $C$ insgesamt klein, verdeckt das die Entartung.
- **CMA-ES, $f = 8$:** Alle Abbrüche (Ellipsoid 3/3, Rosenbrock 3/3)
  passieren, wenn $\lambda_{\min}$ die **absolute** Schranke $10^{-14}$
  erreicht. Die exakte Kondition liegt dabei nur bei
  $1{,}5\cdot10^4$ bis $1{,}1\cdot10^7$, und $\sigma$ ist auf 2,5 bis
  1600 gestiegen. Die Gesamtskala von $C$ sinkt, $\sigma$ gleicht aus
  `[numerical]`.
  - Code `[code]`: `CMAES.check_termination` (`_cmaes.py`, l. 699):
    `min_eval < 1e-14 or max_eval / (min_eval + 1e-15) >= 1e14`.
  - Hansen, Tutorial, Anhang B.3, S. 34 `[paper]`: „ConditionCov: stop if
    the condition number of the covariance matrix exceeds $10^{14}$“,
    also nur relativ. Die absolute Schranke ist eine Abweichung der
    Bibliothek. Die Lernraten-Variante hat sie unverändert übernommen.
- **Folgerung:** Die Abbrüche von CMA-ES in L1 und L2
  (`MAX_COND_NUM_EXCEEDED`) zeigen keine echte Instabilität. Es greift
  ein skalenabhängiges Abbruchkriterium, das bei DLR fehlt. Der Vergleich
  „DLR verträgt größere Raten als CMA-ES“ ist damit **nicht belegt**.
  Belegt ist nur, dass DLR mit $r = 1$ bei großem $f$ stabil bleibt.
- Nebenbefund `[numerical]`: Auch bei $r = 1$ überschätzt die
  Lanczos-Schätzung $\lambda_{\min}$ auf dem Ellipsoid deutlich (Median
  des relativen Fehlers 13 bei $n = 100$, 398 bei $n = 300$,
  $f = 256$). `CLAUDE.md`, §8, Punkt 9 („genau bis Rang ~10“) gilt also
  nicht bei stark gespreizter Diagonale `[conjecture]`. Folgen hat das
  hier nicht, weil der exakte Test nie auslöst.

### LC (06.12.2026, Ryzen 5 2600, 5 Prozesse)

- Identitätsprüfung `cma_lrrel` bei $f = 1$: bitweise gleich wie die
  Bibliothek (`results/logs/idcheck.log`) `[numerical]`.
- **L1c** ($n = 100$, 70 Läufe, 851 s): Läufe, die mit `cma_lr` nicht am
  Konditionstest abbrachen, sind mit `cma_lrrel` bitweise gleich (25/25).
  Die Variante ändert also nur den Abbruch `[numerical]`.
- **L2c** ($n = 300$): auf meine Rückfrage nach **3 von 27 Läufen
  abgebrochen** (Ellipsoid, $f = 16$, Seeds 0–2). Ein Lauf dauerte etwa
  5200 s, der Rest hätte noch ~3–4 h gebraucht; die Schätzung von
  1–1,5 h war falsch. Die Bitprüfung bei $n = 300$ (Sphere, Discus)
  fehlt deshalb. Der Rest lässt sich mit `run_lr.py L2c 5` fortsetzen.

Ergebnis `[numerical]` (Median erfolgreicher Läufe; Tabellen
`results/L1/L1_table.txt`, `results/L2/L2_table.txt`):

| Funktion | CMA $f = 1$ | CMA $f = 4$ | Hansen $f = 8$ | Hansen $f = 16$ | bestes DLR (L1) |
|---|---|---|---|---|---|
| Sphere | 12.1k | 12.4k | 14.8k | 30.9k | 11.4k |
| Bent-Cigar | 36.9k | 33.5k | 50.3k | 128.7k | 28.1k |
| Discus | 89.1k | 39.4k | 39.0k | 879k | 18.4k |
| Ellipsoid | 308k | 182k | 249k | 2.03 Mio. | 32.1k |
| Rotated Ellipsoid | 66.7k | 38.6k | 42.8k | 163k | 173k |
| Rosenbrock | 394k (8/10) | 328k (8/10) | 371k (9/10) | 338k (8/10) | 182k (9/10) |
| Ellipsoid, $n = 300$ | 2.28 Mio. (F2) | 1.28 Mio. | – | 5.30 Mio. (3/3) | 93k ($r = 1$, $f = 256$) |

- Mit Hansens Abbruch erreicht CMA-ES das Ziel auch bei $f = 8, 16$
  (bis auf die bekannten Rosenbrock-Fehlschläge), wird aber ab $f > 4$
  **langsamer**, bei $f = 16$ auf Ellipsoid und Discus um das 6,6- bzw.
  9,9-Fache gegenüber $f = 1$ `[numerical]`.
- DLR ($r = 1$, Standard) wird bis $f = 16$ ($n = 100$) bzw. $f = 256$
  ($n = 300$) weiter schneller (L1, L2).
- **Folgerung:** Die Lücke aus D ist geschlossen. Bei CMA-ES liegt das
  Optimum um $f \approx 4$, bei DLR mit kleinem Rang deutlich höher:
  DLR mit kleinem Rang verträgt größere $c_1$, $c_\mu$ als CMA-ES (H1)
  `[numerical]`, auf den getesteten Funktionen bei $n = 100$ und auf dem
  Ellipsoid bei $n = 300$. Der Vergleich der jeweils besten
  Konfigurationen aus L1 bleibt unverändert, weil das beste CMA-ES bei
  $f = 4$ liegt. Ausnahme bleibt der Rotated Ellipsoid (a).
- Warum CMA-ES bei großem $f$ langsamer wird (vermutlich zu starkes
  Vergessen bzw. Rauschen im vollen $C$), ist nicht untersucht
  `[conjecture]`.

### L3 (06.12.2026, Ryzen 5 2600, 5 Prozesse)

- Identitätsprüfung `dlr_lrbeta` bei $\beta = 0$: bitweise gleich wie die
  Bibliothek, auch mit Rangwechseln (Neuberechnung der Gewichte läuft)
  `[numerical]`.
- 105 Läufe in 380 s, keine Fehler. Tabelle `results/L3/L3_table.txt`,
  Bild `results/L3/L3_evals.png`.

Ergebnis `[numerical]` (Median erfolgreicher Läufe, $k/N$ wenn nicht
alle):

| Funktion | Std. $f = 1$ | Std. $f = 16$ | $\beta = 0{,}5$ | $\beta = 0{,}75$ | $\beta = 1$ | $r = 1$, $f = 16$ |
|---|---|---|---|---|---|---|
| Sphere | 11.9k | 11.4k | 11.6k | 11.0k | 10.9k | 11.6k |
| Bent-Cigar | 36.6k | 28.1k | 28.4k | 28.3k | 30.5k | 28.3k |
| Discus | 86.5k | 18.6k | 22.8k | 17.1k | **14.1k** | 18.4k |
| Ellipsoid | 480k | 68.3k | 215k | 114k | 66.0k | **36.6k** |
| Rotated Ellipsoid | 387k | 330k | 323k | 328k | 322k (2/5) | 441k |
| Rosenbrock | 661k (7/10) | 182k (9/10) | 334k (10/10) | 182k (7/10) | – (0/10) | 186k (8/10) |

- $(n/r)^\beta$ bringt gegenüber dem konstanten $f = 16$ nur auf dem
  Discus etwas ($\beta = 1$: 0,76× von $f = 16$). Auf dem Ellipsoid ist
  $\beta = 1$ gleich gut wie $f = 16$, aber der Rang wird größer (Mittel
  12,3 statt 6,5, max. 40), und fester Rang 1 mit $f = 16$ bleibt fast
  doppelt so schnell `[numerical]`.
- $\beta = 1$ ist instabil: Rosenbrock 0/10 (`MAX_COND_NUM_EXCEEDED` 6,
  `SIGMA_BELOW_THRESH` 4), Rotated Ellipsoid 2/5 (`MAX_COND` 3)
  `[numerical]`. Bei kleinem Rang ist der Faktor dort sehr groß (mittlerer
  Rang 2,0 bzw. 3,6, also $f \approx 50$ bzw. $28$); das passt zu L0, wo
  $f = 32$ auf dem Rotated Ellipsoid scheiterte `[conjecture]`. Ob die
  Abbrüche echte Entartung oder ein Lanczos-Effekt sind, ist nicht
  geprüft (D lief nur mit konstantem $f$).
- $\beta = 0{,}5$ ist auf Ellipsoid und Rosenbrock langsamer als $f = 16$
  (Faktor nur 10 bei $r = 1$, 3 bei $r = 10$), dafür Rosenbrock 10/10.
- **Folgerung:** Der rangabhängige Faktor ist dem konstanten $f = 16$
  nicht überlegen. Er koppelt Rate und Rang: Ein hoher Rang senkt die
  Rate, ein sehr kleiner Rang treibt sie über die Stabilitätsgrenze.
  `[numerical]` für die Messwerte, die Deutung `[conjecture]`.

### L4 (06.12.2026, Ryzen 5 2600, 5 Prozesse)

- Identitätsprüfung `dlr_lrsplit` `[numerical]` (`results/logs/idcheck.log`):
  alle Faktoren 1 bitweise gleich wie die Bibliothek, alle Faktoren 16
  bitweise gleich wie `dlr_lr` mit $f = 16$; Gewichte aller Zeilen gleich
  denen von $f = 16$ (Summe negativ $-0{,}905$; $f = 1$: $-1{,}286$).
- 175 Läufe, 1715 s. **5 Abstürze:** L4a-u auf dem Ellipsoid, alle Seeds,
  `LinAlgError('Matrix is singular to machine precision.')`. Einziger
  `solve`-Aufruf im Kernel ist die Woodbury-Lösung für die Umskalierung
  der negativen Gewichte (`_adaptive_bug_step`) `[code]`. Ursache nicht
  untersucht (nicht im Plan).
- Ergebnis `[numerical]` (Median erfolgreicher Läufe, Verhältnis zu
  DLR Standard $f = 1$ aus L1; in Klammern mittlerer Rang; Tabelle
  `results/L4/L4_table.txt`):

  | Funktion | K | L4a-d (Varianzen) | L4a-u (Struktur) | L4b-1 ($c_1$) | L4b-μ ($c_\mu$) | $f = 16$ |
  |---|---|---|---|---|---|---|
  | Sphere | 1,00 (1,0) | 0,96 (1,3) | 1,02 (1,0) | 0,98 (1,7) | 1,00 (1,0) | 0,95 (1,0) |
  | Bent-Cigar | 1,01 (1,6) | **0,69** (2,7) | 1,27 (1,3) | 0,82 (2,7) | 1,03 (1,7) | 0,77 (1,7) |
  | Discus | 1,17 (1,8) | **0,23** (2,5) | 1,17 (1,1) | 1,30 (17,4) | **0,22** (1,0) | 0,21 (1,4) |
  | Ellipsoid | 1,24 (24,2) | **0,10** (10,7) | Absturz 0/5 | 0,44, 1/5 (66,9) | **0,16** (3,2) | 0,14 (6,5) |
  | Rotated Ellipsoid | 0,93 (4,5) | 1,10 (9,2) | 0,84 (1,7) | **0,65** (19,5) | 1,54 (3,7) | 0,85 (3,7) |
  | Rosenbrock (k/10) | 1,04 (9) | 0,50 (9) | 1,64 (10) | 0,93 (8) | 0,43 (8) | **0,28** (9) |

- **K:** Die Gewichte von $f = 16$ allein machen DLR nicht schneller, eher
  langsamer (Discus 1,17×, Ellipsoid 1,24×). Der Gewinn von $f = 16$
  kommt also von den Raten, trotz der kleineren negativen Gewichte.
- **L4a:** Auf den separablen Funktionen trägt das schnelle Lernen der
  **Varianzen** den ganzen Gewinn (Discus 0,23 ≈ 0,21; Ellipsoid 0,10,
  sogar besser als $f = 16$; Bent-Cigar 0,69). Schnelle Struktur allein
  bringt dort nichts oder schadet (Bent-Cigar 1,27, Rosenbrock 1,64). Auf
  dem Rotated Ellipsoid ist es umgekehrt: Struktur 0,84 ≈ $f = 16$,
  Varianzen 1,10. Rosenbrock braucht beides (0,50 bzw. 1,64, zusammen
  0,28).
- **L4b:** Auf Discus, Ellipsoid und Rosenbrock trägt **$c_\mu$** den
  Gewinn (0,22 / 0,16 / 0,43). **$c_1$** allein hilft auf Bent-Cigar
  (0,82) und als einziges auf dem Rotated Ellipsoid (0,65, 253k; bestes
  Ergebnis von DLR Standard dort, 3,8× CMA-ES $f = 1$ statt 5,8×; voller
  Rang mit $f = 4$ in L1: 173k), lässt aber
  den Rang stark wachsen (Discus 17, Ellipsoid 67, Rotated Ellipsoid 20)
  und scheitert auf dem Ellipsoid (4/5 `SIGMA_BELOW_THRESH`).
- Vermutung zum Rangwachstum bei L4b-1 `[conjecture]`: Die
  Bootstrap-Rauschmatrix skaliert nur mit $c_\mu$ (l. 1575) `[code]`, das
  Signal im S-Schritt enthält $c_1 p_c p_c^\top$. Mit $c_1 \times 16$ und
  $c_\mu \times 1$ steigt das Signal gegenüber der Schwelle, die
  Rangwahl nimmt mehr Richtungen auf.

### L5a (06.12.2026, Ryzen 5 2600, 5 Prozesse)

- Identitätsprüfung: $f_d = 16$ mit Gewichten aus den Raten läuft bitweise
  gleich wie L4a-d `[numerical]` (`results/logs/idcheck.log`). Summe der
  negativen Gewichte bei $n = 100$: $-1{,}29$ ($f_d = 4$), $-0{,}91$ (16),
  $-0{,}22$ (64), $-0{,}04$ (256).
- 105 Läufe, 306 s, keine Abstürze. Tabelle `results/L5/L5_table.txt`,
  Bild `results/L5/L5_evals_n100.png`.
- Ergebnis `[numerical]`, Verhältnis zu DLR Standard $f = 1$ ($k/N$ wenn
  nicht alle):

  | Funktion | $f_d = 4$ | 16 | 64 | 256 | $f = 16$ auf allem |
  |---|---|---|---|---|---|
  | Sphere | 0,99 | 0,96 | 0,96 | 1,19 | 0,95 |
  | Bent-Cigar | 0,78 | 0,69 | **0,60** | 0,62 (4/5) | 0,77 |
  | Discus | 0,38 | 0,23 | **0,17** | 0,22 (3/5) | 0,21 |
  | Ellipsoid | 0,22 | 0,10 | **0,06** | 0/5 | 0,14 |
  | Rotated Ellipsoid | 0,92 | 1,10 | 0/5 | 0/5 | **0,85** |
  | Rosenbrock (k/10) | 0,74 (9) | 0,50 (9) | 0/10 | 0/10 | **0,28** (9) |

- Auf den separablen Funktionen ist $f_d = 64$ am besten. Ellipsoid:
  26.5k Evaluierungen, 0,15× des besten CMA-ES und besser als jede
  bisherige DLR-Konfiguration (L1: voller Rang $f = 16$ 32.1k, $r = 1$
  $f = 16$ 36.6k).
- Ab $f_d = 64$ scheitern Rotated Ellipsoid (5/5
  `MAX_COND_NUM_EXCEEDED`) und Rosenbrock (8× `SIGMA_BELOW_THRESH`,
  2× `MAX_COND`); bei $f_d = 256$ auch Ellipsoid (5/5
  `SIGMA_BELOW_THRESH`) und teils Discus, Bent-Cigar. Ob die
  `MAX_COND`-Abbrüche echte Entartung sind, ist nicht geprüft.
- Auf den nicht separablen Funktionen ist der Diagonalfaktor schlechter
  als $f$ auf allem (Rotated Ellipsoid 1,10 gegen 0,85, Rosenbrock 0,50
  gegen 0,28 bei 16) und nicht stabiler (Grenze zwischen 16 und 64, wie
  bei $f$ auf allem zwischen 16 und 32 in L0).
- Folgerung: Ein eigener Faktor nur für die Varianzen ist **kein
  allgemeiner Gewinn**. Er hilft nur, wenn die Funktion separabel ist, und
  verträgt dort etwa $f_d \approx 64$ (passend zur Faustregel $n/2 = 50$
  `[conjecture]`). Für eine Einstellung, die überall läuft, bleibt bei
  $n = 100$ $f = 16$ auf allem besser `[numerical]`.

### L5b (06.12.2026, Ryzen 5 2600, 5 Prozesse)

- 27 Läufe, 131 s, keine Abstürze, alle erfolgreich. Summe der negativen
  Gewichte bei $n = 300$: $-1{,}22$ ($f_d = 16$), $-0{,}51$ (64), $-0{,}12$
  (256). Bild `results/L5/L5_evals_n300.png`.
- Ergebnis `[numerical]`, Verhältnis zu DLR Standard $f = 1$ (F2); in
  Klammern $f$ auf allen Raten mit gleichem Wert (L2):

  | Funktion | $f_d = 16$ | 64 | 256 |
  |---|---|---|---|
  | Sphere | 0,99 (0,98) | 0,95 (0,97) | 0,93 (0,96) |
  | Discus | 0,17 (0,14) | 0,10 (0,09) | 0,07 (0,07) |
  | Ellipsoid | 0,08 (0,16) | 0,04 (0,06) | **0,03** (0,04) |

- Bei $n = 300$ ist $f_d = 256$ stabil; bei $n = 100$ scheiterte dort der
  Ellipsoid (0/5). Die Stabilitätsgrenze steigt also mit $n$, der beste
  $f_d$ liegt bei $n = 300$ bei $\ge 256$ (Grenze nicht erreicht)
  `[numerical]`. Das passt zur Faustregel $n/2$ (150) nur grob
  `[conjecture]`.
- Ellipsoid: $f_d = 256$ braucht 96k Evaluierungen, 0,68× von $f = 256$
  auf allem und 0,08× des besten CMA-ES ($f = 4$: 1,28 Mio.); ähnlich wie
  $r = 1$ mit $f = 256$ auf allem (93k, L2). Discus: gleich wie $f$ auf
  allem.
- Rotated Ellipsoid und Rosenbrock fehlen bei $n = 300$; ob die
  Instabilität dort ebenfalls später einsetzt, ist offen.
