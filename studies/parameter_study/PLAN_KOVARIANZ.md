# Plan: Eigenschaften der Kovarianzmatrix in DLR-CMA-ES (Stufe K)

Stand: 27.11.2026. Folgeplan zur abgeschlossenen Parameterstudie
(`PLAN.md`, `BERICHT.md`). Lies dieses Dokument ganz, bevor du etwas
startest. Die festen Regeln aus `PLAN.md`, Abschnitt 2, gelten weiter
(Bibliothek nicht ändern, Varianten nur in `variants/`, Commits nur auf
Wunsch, nie zwei Läufe gleichzeitig, vor Läufen über 1 h Umfang und Dauer
nennen, nach jedem Schritt berichten und auf Okay warten).

## 1. Ziel

Prüfen, ob die von DLR-CMA-ES gelernte Kovarianzmatrix
$C = U\,\mathrm{diag}(S)\,U^\top + \mathrm{diag}(\psi)$ während echter Läufe
die Eigenschaften behält, die eine Kovarianzmatrix haben muss, und wie gut
sie numerisch ist. Vier Eigenschaften (vom Nutzer festgelegt):

| Eigenschaft | Leitfrage |
|---|---|
| Symmetrie | Ist $C$ symmetrisch, und wie viel Asymmetrie muss der Algorithmus unterwegs wegrechnen? |
| Positive Definitheit | Ist $C$ immer positiv definit oder nur semidefinit? Wann wird es knapp? |
| Kondition | Wie groß wird $\mathrm{cond}(C)$, wie nah an der numerischen Grenze, und stimmt die Lanczos-Schätzung der Bibliothek? |
| Orthonormalität von $U$ | Bleibt $U^\top U = I$ über viele Updates und Rangwechsel erhalten? |

CMA-ES (Bibliotheks-`CMAES`, Label `CMA-ES korr.`) läuft als Bezug mit: Es
speichert $C$ voll (`_cov`) und seine Eigenbasis (`_basis`, `_core`), also
lassen sich dieselben Größen messen.

## 2. Was der Code garantiert und wo es brechen kann

Code-Stand `ec782a1`, Datei `seamaze/optimizers/_dlrcmaes.py`. Zeilennummern
vor Beginn prüfen (`git log -1 -- seamaze`).

| Eigenschaft | Garantiert durch `[code]` | Wo es brechen kann |
|---|---|---|
| Symmetrie von $C$ | $C$ existiert nur als $U$, $S$ (Vektor), $\psi$; jede daraus gebildete Matrix $USU^\top+\mathrm{diag}(\psi)$ ist bis auf Rundung symmetrisch | Zwischenmatrizen in `_adaptive_bug_step` werden mehrfach erzwungen symmetrisiert (`0.5*(A+A.T)`, ab Z. 1533); wie groß die Asymmetrie davor ist, sieht man von außen nicht (Schritt K3). numba läuft mit `fastmath=True` |
| $S \ge 0$ | `sigma = maximum(sigma, 0.0)` (Z. 1525) | negative Eigenwerte (durch negative Gewichte) werden abgeschnitten, nicht korrigiert |
| $\psi \ge 0$ | `psi_new = maximum(lr_diag_upd - alpha*lr_diag_new, 0.0)` (Z. 1705) | $\psi_i$ kann **genau 0** werden, mindestens an der Koordinate, die bei $\alpha<1$ die Herunterskalierung auslöst (Z. 1697–1702) |
| positive Definitheit | nur PSD ist garantiert ($S\ge0$, $\psi\ge0$). Hinreichend für PD: alle $\psi_i>0$, denn $\lambda_{\min}(C)\ge\min_i\psi_i$ | $\psi_i=0$ und $e_i$ fast orthogonal zu den Spalten von $U$ mit $S_j>0$ |
| Orthonormalität von $U$ | `basis_new = uhat_aug @ basis_sigma[:, :rank_new]` (Z. 1681): Produkt aus QR-Faktor (Z. 1444, 1482) und Eigenvektoren | Rundung, Rangwechsel (Augmentierung), sehr kleine oder nahe gleiche Eigenwerte im Kern |
| Kondition | Abbruch `MAX_COND_NUM_EXCEEDED`, wenn die Lanczos-Schätzung $\lambda_{\min}<\lambda_{\max}\cdot\varepsilon$ liefert (Z. 853–874) | Lanczos ist eine Näherung; $\psi_i\to0$ treibt $\lambda_{\min}\to0$ |

Folge für die Messung: Symmetrie und PSD des **Endzustands** sind fast
sicher. Interessant sind die Ränder: wie oft $\psi_i=0$ wird, wie klein
$\lambda_{\min}$ relativ zu $\lambda_{\max}$ wird, wie viel negativer Anteil
abgeschnitten wird und ob $U$ unter Rangwechseln orthonormal bleibt.

## 3. Messgrößen

Alle Größen in float64, nach jedem **Kovarianz-Update** (Iterationen mit
`_opt_iter % _update_interval == 0`), bei großem $n$ nur jedes $m$-te Update
(Abschnitt 6). $C$ wird im Callback aus `_basis`, `_core`, `_psi` gebildet:
`C = (U * S) @ U.T + diag(psi)`.

| Nr. | Größe | Formel | Grenze für „in Ordnung“ |
|---|---|---|---|
| S1 | relative Asymmetrie | $\lVert C-C^\top\rVert_F/\lVert C\rVert_F$ | $\le 10^{-14}$ |
| P1 | kleinster Eigenwert | $\lambda_{\min}(C)$ aus `eigvalsh` | $>0$ |
| P2 | relative Definitheit | $\lambda_{\min}/\lambda_{\max}$ | $> n\,\varepsilon \approx 2\cdot10^{-14}$ (sonst numerisch nur PSD) |
| P3 | Cholesky | `np.linalg.cholesky(C)` gelingt | ja |
| P4 | Nullstellen in $\psi$ | Anzahl $\psi_i \le 10^{-12}\cdot\overline{\psi}$ | wird gezählt, kein Fehler an sich |
| P5 | Nullstellen in $S$ | Anzahl $S_j = 0$, $\min S_j$ | wird gezählt |
| P6 | untere Schranke | $\min_i\psi_i$ gegen $\lambda_{\min}(C)$ | Kontrolle: $\lambda_{\min}\ge\min\psi$ |
| C1 | Kondition | $\mathrm{cond}(C)=\lambda_{\max}/\lambda_{\min}$ | Warnung ab $10^{14}$ |
| C2 | Lanczos gegen exakt | relative Fehler von `_lanczos_spectrum_extremes` gegen `eigvalsh` (nur in den Belastungstests, Schritt K2) | $\le 10^{-2}$ |
| C3 | Kondition relativ zur Hesse | $\mathrm{cond}(H^{1/2} C H^{1/2})$, nur wo $H$ bekannt ist (Abschnitt 5) | wird mit CMA-ES verglichen, kein Grenzwert |
| O1 | Orthonormalität | $\max_{ij}\lvert(U^\top U-I)_{ij}\rvert$ | $\le 10^{-12}$ in Ordnung, bis $10^{-8}$ Warnung, darüber Fehler |
| O2 | Orthonormalität (Norm) | $\lVert U^\top U-I\rVert_F$ | nur zur Darstellung |
| O3 | Rangwechsel | Flag, ob sich $r$ seit dem letzten Update geändert hat | um O1 an Rangwechseln auszuwerten |

Bezug CMA-ES: S1, P1–P3, C1, C3 aus `_cov`; O1 aus der Eigenbasis
`_basis` (Ergebnis von `eigh`, zeigt das Rundungsniveau eines
LAPACK-Eigenvektor-Satzes).

`[code]`-Hinweis zu P6: Da $USU^\top$ PSD ist, gilt nach Weyl
$\lambda_{\min}(C)\ge\min_i\psi_i$. Für große $n$ reicht diese billige
Schranke für die PD-Aussage, wenn $\min\psi>0$.

## 4. Schritte

### Schritt K0: Werkzeug und Selbsttest (kurz, keine Erkenntnisse)

1. `diagnostics/cov_checks.py` anlegen:
   - Funktion `check_state(U, S, psi, H_sqrt=None)` gibt ein dict mit allen
     Größen aus Abschnitt 3 zurück.
   - Callback-Klasse `CovCheck(every=1)`: liest nur Attribute
     (`_basis`, `_core`, `_psi`, `rank`, `_opt_iter`, `_update_interval`,
     bei CMA-ES `_cov`), ruft keine Solver-Methoden auf, sammelt Zeilen.
   - Einzelläufe über `study.run_single` mit dem Callback, Ausgabe je Lauf
     nach `csv_data/results/K/traces/` und eine Zusammenfassungszeile nach
     `csv_data/results/K/K.csv`.
2. **Selbsttest des Prüfers** an künstlichen Matrizen (`pytest`-artig, im
   Skript mit `--selftest`):
   - orthonormales $U$, positives $\psi$ → alles in Ordnung;
   - $U$ mit einer um $10^{-6}$ verdrehten Spalte → O1 meldet Warnung/Fehler;
   - ein $\psi_i=0$ mit $e_i\perp U$ → P1 = 0, P3 schlägt fehl;
   - unsymmetrische Testmatrix → S1 groß.
3. **Bitgleichheit:** Je ein Lauf (Seed 0, Ellipsoid und Rotated Ellipsoid,
   DLR Standard) mit und ohne Callback; `iterations`, `f_best`,
   `final_rank`, `mean_rank` müssen gleich sein. Der Callback darf den
   numba-Zufallsgenerator nicht berühren (CLAUDE.md, Abschnitt 8.1).

### Schritt K1: Hauptläufe ($n=100$)

| Größe | Werte |
|---|---|
| Funktionen | Sphere, Bent-Cigar, Discus, Ellipsoid, Rotated Ellipsoid, Rosenbrock |
| Konfigurationen | DLR Standard (adaptiv, Intervall auto); DLR adaptiv, Intervall 1; DLR voller Rang, Intervall 1; DLR fester Rang 10, Intervall 1; CMA-ES korr., Intervall 1 |
| Seeds | 0–4, Rosenbrock 0–9 |
| Aufbau | wie Parameterstudie (`PLAN.md`, Abschnitt 3): Budget $3\cdot10^4 n$, Ziel $10^{-8}$, $\sigma_0 = 0{,}3\times$ Breite, $\lambda=17$ |
| Prüfintervall | jedes Update |

Umfang: 5 Konfigurationen × (5 × 5 + 10) = **175 Läufe**. Grob 45–60 min
mit 5–6 Prozessen; `eigvalsh` auf $100\times100$ kostet etwa 0,5 ms je
Update `[conjecture]`, vor dem Start mit zwei Läufen messen.

Leitfragen: Wird je P1 ≤ 0 oder P3 verletzt? Wie oft $\psi_i=0$ (P4), bei
welcher Funktion und Konfiguration? Wie entwickelt sich C1 im Vergleich zu
CMA-ES? Liegt O1 auf Rundungsniveau, und springt es an Rangwechseln (O3)?

### Schritt K2: Belastungstests

Ziel: die Ränder finden, an denen eine Eigenschaft wirklich bricht.

| Test | Aufbau | warum |
|---|---|---|
| Lauf über das Ziel hinaus | Ellipsoid, Rotated Ellipsoid, Discus; `fitness_threshold=-inf`, `sigma_threshold=0`, bis `MAX_COND_NUM_EXCEEDED` oder Budget | $\sigma\to0$ und lange Laufzeit, Kondition und Rundung werden extrem |
| zufällige Selektion | Zielfunktion = Zufallszahl, 20000 Iterationen | keine Information, $C$ macht eine Irrfahrt; Kondition wächst ohne Rückstellkraft |
| hoher Rang | Ellipsoid, tol $10^{-3}$ (Rang bis ~40–60) | viele Rangwechsel, große Kerne |
| große Population | $\lambda = 136$ | andere Gewichte, mehr negative Gewichte |
| Lanczos-Kontrolle (C2) | in allen Belastungstests (nur DLR) die Lanczos-Schätzung mit `eigvalsh` vergleichen | prüft die Abbruchregel der Bibliothek |
| Dimension | $n \in \{30, 300, 600\}$ (geändert 01.12.2026, vorher 1000), Ellipsoid und Rotated Ellipsoid, DLR Standard, je höchstens 5000 Iterationen, Prüfung jedes 20. Update | Rundungsfehler wachsen mit $n$ und $r$ |

Je DLR Standard und CMA-ES korr., Seeds 0–2. Vorher mit einem Lauf messen
und dem Nutzer die Dauer nennen.

**Festlegungen (01.12.2026)** `[code]` in `diagnostics/cov_checks.py`,
`k2_groups()`; Ergebnisse nach `csv_data/results/K2/`:

| Test | Einstellungen | Läufe |
|---|---|---|
| über das Ziel hinaus (`over60k`) | n=100, Ellipsoid, Rotated Ellipsoid, Discus; `fitness_threshold=-inf`, `sigma_threshold=0`, höchstens 60 000 Iterationen (geändert 01.12.2026 nach dem Messlauf, siehe Abschnitt 9) | 18 |
| zufällige Selektion (`random`) | n=100, $f(x)$ = gleichverteilte Zufallszahl (eigener Generator je Seed, `study.RandomObjective`), 20 000 Iterationen, kein Ziel, `sigma_threshold=0` | 6 |
| hoher Rang (`highrank`) | n=100, Ellipsoid, DLR adaptiv, tol $10^{-3}$, sonst Standard (nur DLR) | 3 |
| große Population (`bigpop`) | n=100, Ellipsoid und Rotated Ellipsoid, $\lambda=136$, sonst Standard | 12 |
| Dimension (`dim`) | $n\in\{30,300,600\}$, Ellipsoid und Rotated Ellipsoid, $\lambda$ = Bibliotheksstandard $4+\lfloor3\ln n\rfloor$ (14, 21, 23), höchstens 5000 Iterationen, Ziel $10^{-8}$, Prüfung jedes 20. Update | 36 |

Zusammen 75 Läufe. `highrank` und `bigpop` haben dieselben Einstellungen wie
die Stufen D bzw. B; mit gleichem Seed sind die Läufe dort bitgleich.

**C2-Methode (01.12.2026, mit dem Nutzer):** Die Bibliotheksfunktion
`_lanczos_spectrum_extremes` zieht ihren Startvektor mit `randn` aus dem
numba-Generator; ein Aufruf im Callback würde den Lauf verändern. Deshalb
eine numpy-Nachbildung (`lanczos_extremes`) mit gleichen Schritten
(20 Krylov-Vektoren, doppelte Reorthogonalisierung, Klemmung
$\lambda_{\min}\ge10^{-15}$) und eigenem Generator. Selbsttest: Mit
demselben Startvektor stimmt sie mit der Bibliothek bis auf $\le 2{,}3\cdot
10^{-13}$ überein. C2 misst damit die Güte des Verfahrens auf dem jeweiligen
$C$, nicht den einzelnen Wert, den die Bibliothek im Abbruch verwendet
(anderer Startvektor). Zusätzlich je Update: Abbruchregel mit Lanczos- und
mit exakten Eigenwerten (`stop_lz`, `stop_ex`).

### Schritt K3 (nur nach Rückfrage): Größen aus dem Inneren des Updates

Manches ist von außen nicht sichtbar. Dafür eine Kopie
`variants/dlr_variant_checks.py`, erzeugt durch `variants/make_dlr_checks.py`
aus der Bibliotheksdatei (wie die bisherigen Varianten). Die Kopie gibt pro
Update zusätzlich zurück:

- Asymmetrie jeder Zwischenmatrix **vor** `0.5*(A+A.T)` (relativ, Frobenius);
- abgeschnittene negative Eigenwertmasse im Kern: $\sum_j \max(-\sigma_j, 0)$
  relativ zu $\sum_j\lvert\sigma_j\rvert$ vor Z. 1525;
- $\alpha$ und die Zahl der Koordinaten mit gekapptem $\psi$;
- Orthonormalität von `uhat_aug` und `basis_sigma` getrennt.

Vor der Nutzung: Identität mit der Bibliothek prüfen (gleiche Ergebnisse wie
`dlr_variant_ident`, Seed 0, drei Funktionen).

## 5. Bekannte Hesse-Matrizen für C3 (Kondition relativ zur Hesse)

Aus `seamaze/benchmarks` `[code]`; $H$ bis auf den Faktor 2, der für die
Kondition keine Rolle spielt:

| Funktion | $f(x)$ | $H$ |
|---|---|---|
| Sphere | $\sum x_i^2$ | $I$ |
| Ellipsoid | $\sum 10^{6(i-1)/(n-1)} x_i^2$ | $\mathrm{diag}(10^{6(i-1)/(n-1)})$ |
| Bent-Cigar | $x_1^2 + 10^6\sum_{i>1} x_i^2$ | $\mathrm{diag}(1, 10^6, \dots)$ |
| Discus | $10^6 x_1^2 + \sum_{i>1} x_i^2$ | $\mathrm{diag}(10^6, 1, \dots)$ |
| Rotated Ellipsoid | $\sum_i (\sum_{j\le i} x_j)^2 = \lVert Lx\rVert^2$ | $L^\top L$, $L$ untere Dreiecksmatrix aus Einsen |

Rosenbrock hat keine konstante Hesse-Matrix; dort entfällt C3. Ein fertiges
`hessian_root()` liegt in `archiv_v0012/diagnostics/diag_rotell.py`.

## 6. Auswertung

`analysis/analyze_K.py`:

1. **Tabelle** `results/K/K_table.txt`: je Funktion × Konfiguration das
   Schlechteste über alle Updates und Seeds: max S1, min P1, min P2,
   P3 verletzt (Anzahl Updates), Anteil Updates mit P4 > 0, max C1, max O1.
   Daneben die Endwerte von C3 für DLR und CMA-ES.
2. **Plots** (je Aussage einer, Titel = Befund, Regeln aus `PLAN.md`,
   Abschnitt 6):
   - $\lambda_{\min}$, $\lambda_{\max}$ und $\min\psi$ über die
     Evaluierungen (Seed 0), je Funktion ein Panel, DLR gegen CMA-ES;
   - O1 über die Evaluierungen (log), Rangwechsel als senkrechte Striche;
   - C1 und C3 über die Evaluierungen, DLR gegen CMA-ES;
   - Belastungstests: C1 und O1 über $n \in \{30, 300, 600\}$; Lanczos-Fehler gegen exakt.
3. **Bericht**: Abschnitt „Eigenschaften der Kovarianz“ in `BERICHT.md`
   oder eigene Datei, mit `[numerical]`/`[code]`/`[conjecture]`.

Mögliche Befunde und was sie bedeuten:

| Beobachtung | Bedeutung |
|---|---|
| P1 > 0, P3 gelingt immer, P4 = 0 | $C$ bleibt PD; die PSD-Konstruktion reicht praktisch |
| P4 > 0, aber P1 > 0 | $\psi$ wird 0, $U$ deckt die Richtung ab; PD nur durch den Low-Rank-Teil |
| P1 ≈ 0 oder P3 scheitert | $C$ ist nur PSD; Stichproben fallen in einen Unterraum |
| O1 wächst mit der Zahl der Updates | Orthonormalität driftet, Re-Orthonormalisierung fehlt |
| O1 springt nur an Rangwechseln | Augmentierung ist die Schwachstelle |
| C1 bei DLR deutlich größer als bei CMA-ES | Darstellung treibt die Kondition, z. B. über $\psi_i\to0$ |
| Lanczos-Fehler groß nahe der Grenze | Abbruchregel greift zu früh oder zu spät |

## 7. Zeitplan

| Schritt | Läufe | Dauer |
|---|---|---|
| K0 | Selbsttest + 4 Bitgleichheitsläufe | < 15 min |
| K1 | 175 | ~1 h (vorher messen) |
| K2 | 75 | vorher messen, Nutzer fragen |
| K3 | nach Rückfrage | – |

## 8. Fallstricke

- Den Callback nur lesen lassen; `eigvalsh`/`cholesky` auf einer **Kopie**
  rechnen, nie in-place auf Solver-Arrays.
- `_core` ist ein Vektor (Eigenwerte), keine Matrix.
- Die Zahl der Spalten von `_basis` ändert sich mit dem Rang; vor O1 immer
  `U.shape` lesen.
- Prüfen nur in Update-Iterationen, sonst misst man denselben Zustand
  mehrfach (bei Intervall auto).
- Für große $n$ statt `eigvalsh` die Schranke $\lambda_{\min}\ge\min\psi$ und
  die Lanczos-Werte nutzen und `eigvalsh` nur jedes $m$-te Update.
- Läufe im lokalen Minimum (Rosenbrock-Fehlläufe) laufen bis zum Budget;
  ihre Endwerte getrennt ausweisen.
- Rohdaten nach `csv_data/` (git-ignoriert), Tabellen und Plots nach
  `results/K/`.

## 9. Ergebnisse (laufend ergänzen)

### K0 (01.12.2026, anderer Rechner: i5-10210U, 4 Kerne)

- `diagnostics/cov_checks.py`; `study.run_single` hat ein optionales
  `callback=` (mit `attach(solver)`), ohne Argument unverändert.
- **Abweichung vom Plan, Update-Erkennung:** `tell()` setzt nach einem
  Rangwechsel das neue Intervall, bevor der Callback läuft; der Test
  `_opt_iter % _update_interval == 0` verpasst genau diese Updates. DLR:
  Erkennung über die Identität von `_basis` (neues Array je Update);
  CMA-ES: Modulo (festes Intervall). Bitgleichheitsläufe: 11 658 statt
  11 648 (Ellipsoid) und 16 950 statt 16 925 (Rotated Ellipsoid) Updates,
  alle Differenzen sind Rangwechsel `[numerical]`.
- Selbsttest 5/5 bestanden; Bitgleichheit (6 Größen, auch gleich `A.csv`)
  und Smoke-Test (alle K1-Konfigurationen, n=20) bestanden.
- Prüfkosten ≈ 3,9 ms je Update (n=100, mit C3).
- `_lanczos_spectrum_extremes` zieht `randn` aus dem numba-Generator: C2
  kann nicht im Callback laufen, vor K2 entscheiden.

### K1 (01.12.2026, 175 Läufe, 60 min, 4 Prozesse)

Tabelle `results/K/K_table.txt`, Plots `results/K/plots/` (eigen, orth,
cond). 2,58 Mio. geprüfte Updates. Alle Aussagen `[numerical]`.

- **Symmetrie:** S1 ≤ 2,4e-16 überall (DLR und CMA-ES).
- **Definitheit:** P1 > 0 und Cholesky gelingt in allen Updates; P6
  nie verletzt. Kleinstes λmin/λmax: DLR 1,6e-6, CMA-ES 1,2e-7
  (Rosenbrock), weit über n·ε.
- **λmin(C) ≈ min ψ:** Median λmin/min ψ je Lauf 1,000–1,03 (adaptiv,
  r=10), 1,01–1,32 (voll). Die Weyl-Schranke ist praktisch scharf; der
  kleinste Eigenwert von C sitzt in ψ.
- **ψᵢ = 0 nur bei vollem Rang:** Discus 33 % und Ellipsoid 13 % der
  Updates, immer genau eine Koordinate, ab ~57k bzw. ~185k Evaluierungen.
  λmin bleibt dabei ≥ 4,6e-5 (Discus) bzw. ≥ 8,2e-4 (Ellipsoid): U deckt
  die Richtung ab. Adaptiv und r=10: nie.
- **S_j = 0:** bei vollem Rang in 100 % der Updates (mindestens ein
  abgeschnittener Kern-Eigenwert); sonst nur im ersten Update bei r=10.
- **Kondition:** max cond(C) DLR 5,8e5, CMA-ES 8,1e6 (Rosenbrock),
  weit unter 1e14. C3 am Ende (Median): Rotated Ellipsoid DLR 1,2e4–2,0e4
  gegen CMA-ES 1,0e2; Ellipsoid DLR Standard 1,2e3, voll 28, CMA-ES 5,8e2;
  sonst ähnlich.
- **Orthonormalität:** O1 ≤ 8,2e-15 in allen Updates außer dem ersten
  Update bei festem Rang 10 (alle 35 Läufe, O1 = 0,02–0,12, dabei
  ein S_j ≈ 1e-19…0). Ab Update 2 wieder ≤ 6e-15. An Rangwechseln
  (adaptiv) kein Sprung: max 5,8e-15 gegen 7,6e-15 ohne Wechsel.
  `[conjecture]`: Im ersten Update startet der Kern bei 0, die Aktualisierung
  hat Rang ≤ µ+1 = 9 < 10; die überzählige Spalte stammt aus einem
  numerisch leeren Unterraum und ist nicht orthonormal. Wegen S_j ≈ 0
  wirkt sie nicht auf C. Prüfbar nur von innen (K3).
- DLR Standard und adaptiv/int=1 sind auf Sphere, Bent-Cigar, Discus
  identisch (Intervall bleibt dort 1).

### K2-Messlauf (01.12.2026, 4 DLR-Läufe, Seed 0, 4 Prozesse)

| Lauf | Dauer | davon Prüfung | Ende |
|---|---|---|---|
| Dimension n=600, Ellipsoid / Rotated Ellipsoid | je 89 s | 65 s | 5000 Iterationen |
| Zufallsselektion, 20 000 Iterationen | 179 s | 135 s | Iterationsgrenze |
| über das Ziel hinaus, Ellipsoid, volles Budget | 2 700 s | 320 s | Zeitgrenze bei Iteration 142 916 |

Über das Ziel hinaus: σ erreicht ab Iteration ~40 000 die Klemmung 1e-15
(`[code]` `_tell`, Z. 1242), f stagniert bei ~1e-28, cond(C) ≤ 1,2e6, kein
`MAX_COND_NUM_EXCEEDED`; Rang 60–70, ~17 ms je Iteration. Mit vollem Budget
hätte K2 ~16 CPU-h gedauert und Läufe an der Zeitgrenze beendet. Deshalb
mit dem Nutzer: Grenze 60 000 Iterationen (Label `over60k`). Pilotzeilen in
`csv_data/results/K2/K2_pilot.csv`, nicht als Ergebnis verwendet.

### K2 (01.12.2026, 75 Läufe, 95 min, 4 Prozesse)

Tabelle `results/K2/K2_table.txt`, Plots `results/K2/plots/` (lanczos,
dim, over). 1,06 Mio. geprüfte Updates, keine Läufe an der Zeitgrenze,
kein `MAX_COND_NUM_EXCEEDED`. Alle Aussagen `[numerical]`.

- **Symmetrie, Definitheit, Orthonormalität** halten in allen Tests:
  S1 ≤ 2,1e-16, P1 > 0, Cholesky nie gescheitert, P6 nie verletzt,
  O1 ≤ 8,9e-15 (DLR und CMA-ES, auch Rang bis 69 und n = 600).
- **Kondition:** max cond(C) 1,9e6 (CMA-ES, Discus über das Ziel); DLR
  1,4e6. Kein Test kommt in die Nähe von 1e14.
- **Über das Ziel hinaus (60k It.):** σ erreicht die Klemmung 1e-15
  (CMA-ES nach ~7k–20k, DLR nach ~7k–53k Iterationen); danach schrumpft C
  weiter, λmin bis 2e-13 (Discus), λmin/λmax bleibt ≥ 5e-7. DLR Discus:
  ein ψᵢ numerisch 0 (≤ 1e-12·mittleres ψ) in 10 244 Updates, λmin/λmax
  dabei ≥ 7e-7, U deckt die Richtung ab (wie voller Rang in K1).
- **Zufallsselektion (20k It.):** keine Irrfahrt der Kondition: cond(C)
  ≤ 11 (DLR, Rang ≤ 6) bzw. ≤ 240 (CMA-ES).
- **Dimension:** O1 und S1 wachsen nicht mit n (O1 ≤ 5,5e-15 bei n = 600).
  n = 300/600 erreichen in 5000 Iterationen das Ziel nicht (0/3); cond(C)
  ist über n deshalb nicht vergleichbar.
- **Lanczos (C2):** λmax stimmt (Fehler ≤ 0,8 %). λmin wird fast nie
  unter-, aber mit wachsendem Rang stark überschätzt: Median-Faktor 1,00
  (Rang ≤ 5), 1,05 (11–20), 8,1 (21–40), 52 (41–80), Maximum 255. Die
  Bibliothek unterschätzt damit cond(C) bei hohem Rang um bis zu gut zwei
  Größenordnungen; `MAX_COND_NUM_EXCEEDED` würde entsprechend später
  greifen. In K2 ohne Folge: Abbruchregel mit Lanczos- und mit exakten
  Werten löste in keinem Update aus.
