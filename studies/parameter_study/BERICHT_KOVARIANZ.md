# Eigenschaften der Kovarianzmatrix in DLR-CMA-ES (Stufe K)

Stand: 01.12.2026. Grundlage: Stufen K1 (175 Läufe, $n = 100$) und K2
(75 Belastungsläufe, $n$ von 30 bis 600), zusammen 3,64 Mio. geprüfte
Kovarianz-Updates. Plan, Festlegungen und Einzelergebnisse:
`PLAN_KOVARIANZ.md`, Abschnitte 4 und 9.

**Code-Stand:** seamaze `ec782a1`, wie die Parameterstudie. Gerechnet auf
einem i5-10210U mit 4 Prozessen.

**Kennzeichnung:** wie `BERICHT.md`: `[numerical]` = durch eigene Läufe
belegt; `[code]` = aus dem Quelltext; `[conjecture]` = nicht durch einen
eigenen Lauf belegt. „CMA-ES" heißt die Bibliotheks-`CMAES` mit Intervall 1,
„Standard" heißt DLR mit adaptivem Rang (tol $10^{-2}$) und adaptivem
Intervall.

## Kurzfassung

1. $C$ bleibt in allen 3,64 Mio. geprüften Updates **symmetrisch,
   positiv definit und mit orthonormalem $U$**, bei DLR wie bei CMA-ES.
   Die größte Kondition ist $1{,}9\cdot10^6$, weit unter der Grenze
   $\approx 10^{16}$ `[numerical]`.
2. Der kleinste Eigenwert von $C$ sitzt bei DLR in $\psi$:
   $\lambda_{\min}(C) \approx \min_i\psi_i$. Wird ein $\psi_i$ null (nur bei
   vollem Rang und bei Läufen über das Ziel hinaus), deckt $U$ die Richtung
   ab und $C$ bleibt positiv definit `[numerical]`.
3. Einzige Verletzung einer Grenze: Bei festem Rang 10 ist $U$ im **ersten
   Update** nicht orthonormal (O1 bis 0,12). Danach und in allen anderen
   Konfigurationen liegt O1 auf Rundungsniveau ($\le 9\cdot10^{-15}$)
   `[numerical]`.
4. Die **Lanczos-Schätzung** der Bibliothek für die Abbruchregel
   überschätzt $\lambda_{\min}$ mit wachsendem Rang stark (Rang 41–80:
   Median 52-fach, maximal 255-fach). Die Bibliothek hält $C$ dann für
   besser konditioniert, als es ist. In keinem Lauf hatte das eine Folge
   `[numerical]`.
5. Unter **zufälliger Selektion** bleibt die Kondition klein, aber der
   adaptive Rang verlässt Rang 1 nach etwa 200–300 Iterationen und liegt
   danach meist bei 2–4 `[numerical]`. Das betrifft die offene Frage 4 in
   `BERICHT.md`.

## 1. Fragestellung und Messung

DLR speichert $C$ nicht als Matrix, sondern als
$C = U\,\mathrm{diag}(S)\,U^\top + \mathrm{diag}(\psi)$ mit $U$ ($n\times r$),
Kern-Eigenwerten $S$ und Diagonale $\psi$. Der Code garantiert nur
$S \ge 0$ und $\psi \ge 0$, also positive **Semi**definitheit; $\psi_i$ kann
genau 0 werden `[code]` (Details: `PLAN_KOVARIANZ.md`, Abschnitt 2). Geprüft
wurden vier Eigenschaften:

| Eigenschaft | Messgröße | Grenze |
|---|---|---|
| Symmetrie | S1 $=\lVert C-C^\top\rVert_F/\lVert C\rVert_F$ | $\le 10^{-14}$ |
| Positive Definitheit | P1 $\lambda_{\min}>0$, P2 $\lambda_{\min}/\lambda_{\max}>n\varepsilon$, P3 Cholesky gelingt; gezählt: $\psi_i\approx0$ (P4), $S_j=0$ (P5) | siehe links |
| Kondition | C1 $=\lambda_{\max}/\lambda_{\min}$; C3 $=\mathrm{cond}(H^{1/2}CH^{1/2})$ relativ zur Hesse-Matrix; C2 Lanczos-Schätzung gegen exakt | C1: Warnung ab $10^{14}$ |
| Orthonormalität | O1 $=\max\lvert U^\top U-I\rvert$ | $\le 10^{-12}$ in Ordnung, über $10^{-8}$ Fehler |

**Messung.** Ein Callback liest nach jedem Kovarianz-Update `_basis`,
`_core`, `_psi` (bei CMA-ES `_cov`) und rechnet auf Kopien mit numpy. Läufe
mit und ohne Prüfung sind bitgleich und stimmen mit Stufe A überein
`[numerical]`. Zwei Punkte weichen vom ersten Entwurf ab:

- **Update-Erkennung.** Nach einem Rangwechsel setzt `tell()` das neue
  Intervall, bevor der Callback läuft `[code]`. Die Abfrage
  `_opt_iter % _update_interval == 0` hätte genau diese Updates verpasst
  (226 in K1). DLR-Updates werden deshalb daran erkannt, dass `_basis` ein
  neues Array ist.
- **C2.** `_lanczos_spectrum_extremes` zieht seinen Startvektor aus dem
  numba-Zufallsgenerator des Algorithmus `[code]`; ein Aufruf im Callback
  hätte den Lauf verändert. Gemessen wird deshalb mit einer
  numpy-Nachbildung mit eigenem Generator. Mit demselben Startvektor
  stimmt sie mit der Bibliothek bis auf $2{,}3\cdot10^{-13}$ überein
  `[numerical]`. C2 beschreibt also die Güte des Verfahrens, nicht den
  einzelnen Wert, den die Bibliothek im Abbruch benutzt.

Die Symmetrie wird an dem aus $U$, $S$, $\psi$ gebildeten $C$ gemessen.
Asymmetrie in Zwischenmatrizen des Updates, die die Bibliothek mit
$\tfrac12(A+A^\top)$ entfernt, ist von außen nicht sichtbar (Stufe K3, nicht
gerechnet).

**Läufe.** K1: Sphere, Bent-Cigar, Discus, Ellipsoid, Rotated Ellipsoid,
Rosenbrock; Standard, adaptiv mit Intervall 1, voller Rang, fester Rang 10,
CMA-ES; Seeds 0–4 (Rosenbrock 0–9); Aufbau wie die Parameterstudie. K2,
jeweils Standard und CMA-ES, Seeds 0–2: über das Ziel hinaus (kein Ziel,
höchstens 60 000 Iterationen), zufällige Selektion (20 000 Iterationen),
hoher Rang (tol $10^{-3}$), $\lambda = 136$, Dimension $n \in \{30, 300,
600\}$ (höchstens 5000 Iterationen).

## 2. Befunde

### 2.1 Symmetrie

S1 $\le 2{,}4\cdot10^{-16}$ in allen Läufen, bei DLR und CMA-ES gleich
`[numerical]`. Bei DLR ist $C$ als $USU^\top+\mathrm{diag}(\psi)$
konstruktionsbedingt symmetrisch; S1 misst hier nur die Rundung beim
Zusammensetzen.

### 2.2 Positive Definitheit

- $\lambda_{\min} > 0$ und Cholesky gelingt in **jedem** Update. Kleinstes
  $\lambda_{\min}/\lambda_{\max}$: DLR $7{,}1\cdot10^{-7}$, CMA-ES
  $1{,}2\cdot10^{-7}$, also mindestens 5 Größenordnungen über
  $n\varepsilon \approx 2\cdot10^{-14}$ `[numerical]`.
- **$\lambda_{\min}(C) \approx \min\psi$.** Nach Weyl gilt
  $\lambda_{\min}(C) \ge \min_i\psi_i$, weil $USU^\top$ positiv
  semidefinit ist `[code]`. In den Läufen ist diese Schranke praktisch
  scharf: Je Lauf liegt der Median von $\lambda_{\min}/\min\psi$ bei
  1,000–1,03 (adaptiv, $r = 10$) und 1,01–1,32 (voller Rang)
  `[numerical]`.
- **$\psi_i = 0$ tritt nur in zwei Fällen auf**, immer an genau einer
  Koordinate `[numerical]`:
  - voller Rang auf Discus (33 % der Updates, ab etwa 57k Evaluierungen)
    und Ellipsoid (13 %, ab etwa 185k); $\lambda_{\min}$ bleibt dabei
    $\ge 4{,}6\cdot10^{-5}$ bzw. $\ge 8{,}2\cdot10^{-4}$;
  - Standard auf Discus über das Ziel hinaus ($\psi_i \le
    10^{-12}\cdot\bar\psi$ in 10 244 Updates); $\lambda_{\min}/
    \lambda_{\max}$ bleibt $\ge 7\cdot10^{-7}$.

  In beiden Fällen deckt $U$ die Richtung $e_i$ ab. Die positive
  Definitheit hängt dann allein am Niedrigrang-Teil. Mit adaptivem Rang
  und mit $r = 10$ in K1 wurde $\psi_i$ nie null.
- **$S_j = 0$** (abgeschnittene Kern-Eigenwerte, `[code]` Z. 1525): bei
  vollem Rang in 100 % der Updates, sonst nur im ersten Update bei $r=10$
  (Abschnitt 2.4) `[numerical]`.

### 2.3 Kondition

- Größte Kondition in K1: DLR $5{,}8\cdot10^5$, CMA-ES $8{,}1\cdot10^6$
  (Rosenbrock); in K2: DLR $1{,}4\cdot10^6$, CMA-ES $1{,}9\cdot10^6$
  (Discus über das Ziel). Die Warngrenze $10^{14}$ wird nirgends erreicht,
  kein Lauf endet mit `MAX_COND_NUM_EXCEEDED` `[numerical]`.
- **Kondition relativ zur Hesse-Matrix** am Laufende (C3, Median; 1 hieße
  „$C \propto H^{-1}$ gelernt"):

  | Funktion | Standard | voller Rang | CMA-ES |
  |---|---|---|---|
  | Sphere | 1,2 | 1,3 | 1,6 |
  | Bent-Cigar | 2,3 | 2,5 | 2,9 |
  | Discus | 75 | 73 | 126 |
  | Ellipsoid | 1 230 | 28 | 578 |
  | Rotated Ellipsoid | 19 200 | 12 500 | 103 |

  Auf dem Rotated Ellipsoid lernt DLR die Hesse-Matrix auch mit vollem Rang
  nicht: C3 startet bei $\mathrm{cond}(H) = 1{,}6\cdot10^4$ und endet beim
  Standard bei $1{,}8$–$2{,}5\cdot10^4$, mit vollem Rang bei
  $1{,}2$–$1{,}3\cdot10^4$ (Plot `cond.png`). CMA-ES kommt auf 103
  `[numerical]`. Das passt zu
  Ursache (a) aus `BERICHT.md`, Abschnitt 3.2.

### 2.4 Orthonormalität von $U$

- O1 $\le 9\cdot10^{-15}$ in allen Updates aller Konfigurationen, mit einer
  Ausnahme. Rangwechsel ändern daran nichts (max. $5{,}8\cdot10^{-15}$ an
  Rangwechseln gegen $7{,}6\cdot10^{-15}$ ohne). O1 wächst weder mit der
  Zahl der Updates noch mit $n$ (bis 600) noch mit dem Rang (bis 69).
  Die Eigenbasis von CMA-ES liegt auf demselben Niveau `[numerical]`.
- **Ausnahme: fester Rang 10, erstes Update.** In allen 35 Läufen ist O1
  im ersten Update 0,02–0,12, ab dem zweiten wieder $\le 6\cdot10^{-15}$.
  Im selben Update ist ein Kern-Eigenwert $S_j \approx 0$ ($10^{-19}$ oder
  genau 0), sodass die schiefe Spalte praktisch nicht in $C$ eingeht
  `[numerical]`. Vermutete Ursache: Der Kern startet bei 0, und das erste
  Update hat höchstens Rang $\mu + 1 = 9 < 10$; die zehnte Spalte kommt aus
  einem numerisch leeren Unterraum `[conjecture]`. Prüfbar nur von innen
  (K3).

### 2.5 Lanczos-Schätzung für die Abbruchregel

Die Bibliothek bricht ab, wenn die mit 20 Lanczos-Schritten geschätzte
Kondition $\approx 1/\varepsilon$ erreicht `[code]`. Vergleich mit den
exakten Eigenwerten in allen DLR-Updates aus K2 (Plot `lanczos.png`):

| Rang | Schätzung / exakt für $\lambda_{\min}$ (Median) | 90 %-Quantil | Maximum |
|---|---|---|---|
| 1–5 | 1,00 | 1,01 | 3,5 |
| 6–10 | 1,00 | 1,10 | 15 |
| 11–20 | 1,05 | 2,6 | 86 |
| 21–40 | 8,1 | 38 | 96 |
| 41–80 | 52 | 112 | 255 |

$\lambda_{\max}$ stimmt (Fehler $\le 0{,}8\,\%$); $\lambda_{\min}$ wird fast
nie unter-, aber ab Rang 10 zunehmend überschätzt `[numerical]`. Die
geschätzte Kondition ist bei hohem Rang also bis zu gut zwei
Größenordnungen zu klein, und `MAX_COND_NUM_EXCEEDED` würde entsprechend
später greifen. In K2 löste die Abbruchregel weder mit den geschätzten noch
mit den exakten Werten je aus; die Ungenauigkeit hatte daher keine Folge
`[numerical]`. Ob sie in Läufen nahe der Grenze zu spät abbricht, ist nicht
getestet.

### 2.6 Belastungstests (K2)

- **Über das Ziel hinaus.** $\sigma$ erreicht die Klemmung $10^{-15}$
  (`[code]` `_tell`, Z. 1242), bei Seed 0 nach 6k–20k Iterationen (CMA-ES)
  bzw. 7k–53k (DLR). Danach wird $C$ weiter kleiner, $\lambda_{\min}$ bis
  $2\cdot10^{-13}$, die relative Definitheit bleibt $\ge 5\cdot10^{-7}$
  `[numerical]` (Plot `over.png`). Mit vollem Budget hätten diese Läufe die
  Zeitgrenze erreicht; deshalb die Begrenzung auf 60 000 Iterationen.
- **Zufällige Selektion.** Keine Irrfahrt der Kondition: cond$(C) \le 11$
  (DLR) bzw. $\le 240$ (CMA-ES) nach 20 000 Iterationen. Der adaptive Rang
  bleibt aber nicht bei 1: Er steigt nach 190–320 Iterationen und liegt
  danach meist bei 2 oder 4 (Rang 1 in nur 12–16 % der Updates; mittlerer
  Rang 2,6–3,4, maximal 6; 3 Seeds) `[numerical]`.
- **Dimension.** O1 und S1 wachsen nicht mit $n$ (O1 $\le 5{,}5\cdot
  10^{-15}$ bei $n = 600$, Plot `dim.png`). Bei $n = 300$ und 600 erreicht
  in 5000 Iterationen kein Lauf das Ziel, die Kondition ist über $n$ daher
  nicht vergleichbar `[numerical]`.
- **Hoher Rang** (tol $10^{-3}$, Rang bis 64) und **$\lambda = 136$**:
  sonst unauffällig; auf dem Ellipsoid treten hier große Lanczos-Fehler
  auf ($\lambda_{\min}$ bis 48- bzw. 86-fach überschätzt) `[numerical]`.

## 3. Zuordnung

| Befund | Zuordnung |
|---|---|
| $C$ bleibt symmetrisch, positiv definit, $U$ orthonormal | keine Schwäche |
| $\psi_i \to 0$ bei vollem Rang und über das Ziel hinaus | Eigenschaft der Darstellung (a), ohne Folge für die Definitheit |
| Rotated Ellipsoid: C3 bei DLR 120- bis 190-mal größer als bei CMA-ES | (a), wie `BERICHT.md` 3.2 |
| O1-Ausreißer im ersten Update bei $r = 10$ | Umsetzungsdetail beim Start mit leerem Kern; ohne Folge für $C$ `[conjecture]` |
| Lanczos überschätzt $\lambda_{\min}$ bei hohem Rang | (b) im weiteren Sinn: Umsetzung der Abbruchregel; bisher ohne Folge |
| Rang wächst unter zufälliger Selektion | (b): die Rangwahl reagiert auf Struktur, die keine Information trägt |

## 4. Offen

1. **Stufe K3** (nur nach Rückfrage): Asymmetrie der Zwischenmatrizen vor
   dem Symmetrisieren, abgeschnittene negative Eigenwertmasse, Kappung von
   $\psi$ und die Orthonormalität der Teilfaktoren. Damit ließe sich auch
   der O1-Ausreißer bei $r = 10$ prüfen.
2. **Lanczos nahe der Grenze:** Kein Lauf kam in die Nähe von
   cond $\approx 10^{16}$. Ob die Abbruchregel dort zu spät greift und ob
   mehr Krylov-Schritte nötig wären, ist offen.
3. **Rang unter zufälliger Selektion:** Warum die Rangwahl ohne Information
   auf Rang 2–4 geht, ist nicht untersucht. Vermutung 4 in `BERICHT.md`
   (Bootstrap-Schwelle zu klein gegenüber dem angesammelten Rauschen) wäre
   eine Erklärung `[conjecture]`.

## 5. Dateien (relativ zu `studies/parameter_study/`)

| Stufe | Tabelle | Plots |
|---|---|---|
| K1 | `results/K/K_table.txt` | `results/K/plots/{eigen,orth,cond}.png` |
| K2 | `results/K2/K2_table.txt` | `results/K2/plots/{lanczos,dim,over}.png` |

Werkzeug und Selbsttest: `diagnostics/cov_checks.py`; Auswertung:
`analysis/analyze_K.py`, `analysis/analyze_K2.py`. Rohdaten:
`csv_data/results/K/`, `csv_data/results/K2/` (git-ignoriert, nur lokal).
