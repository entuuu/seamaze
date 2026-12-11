# Plan: Rotationsinvariante DLR-CMA-ES-Variante mit isotropem Rest (Stufe I)

Stand: 08.12.2026. Auftrag für Claude Code. Lies dieses Dokument ganz, bevor
du etwas änderst oder startest.

Ort und Branch: Dieser Plan liegt in `studies/iso_variant/` auf dem Branch
**`iso-variant`**. Der Branch wurde am 08.12.2026 von `parameter-study`
(Commit `c40fa69`) abgezweigt, nicht von `master`. Gründe:
- `master` (`14c4095`) enthält `ec782a1` nicht, also weder die
  $p_\sigma$-Korrektur in `CMAES` noch den gewhiteten Bootstrap. Die
  CMA-ES-Referenz wäre dort falsch.
- `master` enthält keine Studien (`studies/` fehlt dort). Diese Stufe nutzt
  `../parameter_study/study.py` und das Variantenmuster aus
  `../parameter_study/variants/`.

## 0. Ziel in drei Sätzen

DLR-CMA-ES speichert heute $C = U\,\mathrm{diag}(s)\,U^\top + \mathrm{diag}(\psi)$.
Die Diagonale macht das Verfahren nicht rotationsinvariant und verhindert,
dass es bei vollem Rang CMA-ES entspricht. Baue eine Variante mit
**skalarem Rest auf dem Komplement von $U$**, prüfe ihre mathematischen
Eigenschaften mit Unit-Tests und vergleiche sie auf den Benchmarks mit
CMA-ES und der Bibliotheks-DLR.

## 1. Feste Regeln

Es gelten die Regeln aus `../parameter_study/PLAN.md`, Abschnitt 2, mit
folgenden Präzisierungen für diesen Ordner:

1. **Nur in `studies/iso_variant/` arbeiten.** Die Bibliothek `seamaze/`
   **nicht** ändern. Dateien in `../parameter_study/` und
   `../parameter_tuning/` ebenfalls nicht ändern, nur lesen und importieren
   (wie `../parameter_tuning/study_tune.py`: `sys.path` auf
   `../parameter_study` setzen). Die Variante entsteht als Kopie in
   `studies/iso_variant/variants/`, erzeugt durch
   `variants/make_dlr_iso.py`. Jede Ersetzung im Skript prüft mit
   `assert text.count(old) == 1`, dass sie genau einmal greift (Muster wie
   `../parameter_study/variants/make_dlr_variants.py`).
2. **Branch `iso-variant`.** Commits nur auf Wunsch, nur auf diesem Branch;
   nie auf `master` oder `parameter-study`, nie nach `upstream`, nie
   force-pushen. Push nur nach `origin` und nur auf Wunsch. Ein Merge zurück
   nach `parameter-study` nur auf ausdrücklichen Wunsch.
3. Nie zwei Läufe gleichzeitig. Das gilt auch gegenüber der Tuning-Studie
   (`../parameter_tuning/`, Stufe T1): Vor jedem Benchmark-Lauf prüfen, dass
   auf dem Rechner kein anderer Studienlauf aktiv ist. Vor Läufen über 1 h
   Umfang und Dauer nennen und auf Okay warten.
4. Nach jedem Schritt aus Abschnitt 5 kurz berichten und auf Okay warten.
5. Aussagen kennzeichnen: `[numerical]` (eigener Lauf/Test), `[code]`
   (aus dem Quelltext), `[conjecture]` (nicht belegt).
6. Code-Stand angeben. Die Bibliothek auf diesem Branch ist `ec782a1`
   (pyproject sagt 0.0.13). Vor Beginn mit
   `git diff ec782a1 HEAD -- seamaze/` prüfen, dass das noch stimmt.
   Zeilennummern beziehen sich darauf und müssen vor Beginn geprüft werden.
7. Referenz „CMA-ES“ = Bibliotheks-`CMAES` mit `update_interval=1`
   (ab `ec782a1` korrigiert).
8. Python aus `studies/iso_variant/` als `../../.venv/Scripts/python.exe`
   starten.

## 2. Mathematik der Variante

### 2.1 Darstellung

$$
C = U\Lambda U^\top + \psi\,P_\perp,\qquad P_\perp = I - UU^\top,\quad
U^\top U = I_r,\quad \Lambda = \mathrm{diag}(\lambda_1,\dots,\lambda_r)\succ0,
\quad \psi>0\ \text{(Skalar)}.
$$

**Achtung Semantik:** $\Lambda$ enthält die **vollen** Eigenwerte von $C$ in
den $U$-Richtungen, nicht den Überschuss über die Diagonale wie das heutige
`_core`. $\lambda_j<\psi$ ist erlaubt (kurze Richtungen). Empfehlung: neue
Attributnamen (`_lam`, `_psi_iso`) statt `_core`/`_psi`, damit keine alte
Stelle versehentlich mit falscher Bedeutung weiterläuft.

Start: $U$ = orthonormalisierte Gauß-Zufallsmatrix $n\times r_0$,
$\Lambda = I$, $\psi = 1$, also $C_0 = I$.

### 2.2 Billige exakte Operationen (ersetzen Lanczos und Woodbury)

Mit $a = U^\top v$ und $v_\perp = v - Ua$:

| Größe | Formel | Ersetzt |
|---|---|---|
| Sampling | $y = U(\sqrt{\lambda}\odot z_1) + \sqrt\psi\,(z_2 - U(U^\top z_2))$, $z_1\in\mathbb R^r$, $z_2\in\mathbb R^n$ | `ask` |
| $C^{-1/2}v$ | $U(\lambda^{-1/2}\odot a) + \psi^{-1/2}v_\perp$ | `_lanczos_inverse_sqrt_product` |
| $v^\top C^{-1}v$ | $\sum_j a_j^2/\lambda_j + \lVert v_\perp\rVert^2/\psi$ | Woodbury in Schritt 0 |
| Kondition | $\max(\lambda_\text{max},\psi)/\min(\lambda_\text{min},\psi)$ | `_lanczos_spectrum_extremes` |

Bei $r=n$ ist $v_\perp = 0$; alle Formeln bleiben gültig, $\psi$ wirkt nicht.
In der Konditionsformel $\psi$ dann ignorieren.

### 2.3 Kovarianz-Update (ersetzt `_adaptive_bug_step`)

Das CMA-ES-Ziel ist

$$
C^+ = (1-d)\,C + c_1\,p_cp_c^\top + c_\mu\sum_{i=1}^{\lambda} w_i\,y_iy_i^\top
$$

mit $d$, $w_i$ (inkl. Reskalierung der negativen Gewichte, jetzt mit exaktem
$y^\top C^{-1}y$) wie in der Bibliothek. $C^+$ nie als $n\times n$ bilden.

1. **K-Schritt.** $K = C^+U = (1-d)\,U\Lambda + c_1\,p_c(p_c^\top U) +
   c_\mu\sum_i w_iy_i(y_i^\top U)$, dann $Q = \mathrm{orth}(K)$.
   (Der isotrope Teil fällt heraus, weil $P_\perp U = 0$.)
2. **Augmentieren** wie in der Bibliothek ($p_c$, beste Schritte, zweimal
   orthogonalisiert, bei Bedarf Zufallsvektoren) zu
   $\hat U\in\mathbb R^{n\times\hat r}$, $\hat r = \min(2r, n)$.
3. **Galerkin-Matrix, inklusive isotropem Teil.** Mit $A = \hat U^\top U$:

   $$
   \hat M = \hat U^\top C^+\hat U = (1-d)\big(A\Lambda A^\top + \psi\,(I - AA^\top)\big) +
   c_1(\hat U^\top p_c)(\hat U^\top p_c)^\top + c_\mu\sum_i w_i(\hat U^\top y_i)(\hat U^\top y_i)^\top.
   $$

   Das ist der entscheidende Unterschied zur Bibliothek: Dort geht nur der
   Niedrigrang-Teil in $\hat S$ ein, negative Eigenwerte werden auf 0
   gesetzt, und $\psi$ wird getrennt nachgeführt.
4. **Eigenzerlegung** $\hat M = V\hat\Lambda V^\top$. Ist $C^+\succ0$, dann
   ist $\hat M\succ0$. Trotzdem prüfen: Zähler für Eigenwerte $\le0$
   mitschreiben und bei Bedarf auf eine kleine positive Untergrenze setzen.
5. **Rangwahl** (Abschnitt 2.4), dann Auswahl von $r_\text{neu}$
   Eigenpaaren. Phase 1: die **größten**. $U \leftarrow \hat U V_\text{sel}$,
   $\Lambda \leftarrow \hat\Lambda_\text{sel}$.
6. **Rest.** Nur falls $r_\text{neu} < n$:

   $$
   \psi \leftarrow \frac{\mathrm{tr}(P_\perp C^+)}{n - r_\text{neu}}.
   $$

   Robust ohne Auslöschung, mit $\|P_\perp v\|^2$ als $\|v - U(U^\top v)\|^2$
   der **neuen** Basis:

   $$
   \mathrm{tr}(P_\perp C^+) = (1-d)\Big(\sum_j\lambda^\text{alt}_j\|P_\perp u^\text{alt}_j\|^2 +
   \psi^\text{alt}\big(n - r_\text{alt} - r_\text{neu} + \|U^\top U_\text{alt}\|_F^2\big)\Big) +
   c_1\|P_\perp p_c\|^2 + c_\mu\sum_i w_i\|P_\perp y_i\|^2.
   $$

   Zur Kontrolle zusätzlich die Spurdifferenz
   $\mathrm{tr}\,C^+ - \sum_\text{sel}\hat\lambda_j$ mit
   $\mathrm{tr}\,C^+ = (1-d)\big(\sum_j\lambda_j + (n-r)\psi\big) + c_1\|p_c\|^2 +
   c_\mu\sum_i w_i\|y_i\|^2$
   berechnen und die Abweichung loggen. Bei $r_\text{neu}=n$: $\psi$
   unverändert lassen.
   Ist $\psi\le0$ (nur numerisch möglich): Zähler hochsetzen, auf kleine
   positive Untergrenze klemmen.

Alle drei Formeln (für $\hat M$, $\mathrm{tr}(P_\perp C^+)$, $\mathrm{tr}\,C^+$)
sind gegen dichte Matrizen geprüft (Fehler $\le 3\cdot10^{-16}$, $n=40$).
Diese Prüfung ist außerhalb des Repositorys entstanden und hier nicht
abgelegt; sie gilt erst nach U2 als `[numerical]`.

Die Zieldiagonale $\delta_\text{Ziel}$, die $\alpha$-Skalierung und das
Abschneiden bei 0 entfallen ersatzlos.

### 2.4 Rangwahl

- **Phase 1:** nur fester Rang (`low_rank_is_adaptive=False`).
- **Phase 2:** adaptiv, möglichst nah an der Bibliothek, damit der Vergleich
  fair bleibt: gleicher Bootstrap (Rademacher-Vorzeichen auf den Gewichten),
  gleiche Energietoleranz, gleiche Hysterese. Geändert wird nur die
  Statistik: Spektrum = $|\mathrm{eig}(\hat M/\psi - I)|$ statt gewhitetem
  Off-Diagonal-Spektrum; die Bootstrap-Matrizen ebenfalls durch $\psi$
  teilen; keine Diagonale abziehen. Als $\psi$ dabei den Wert aus Schritt 6
  für den aktuellen Rang verwenden. Bei $r = n$ den Mittelwert der kleinsten
  Eigenwerte von $\hat M$ als Referenz nehmen und das so dokumentieren.

### 2.5 Was gelten soll (Hypothesen, zu prüfen)

- H1: Bei $r=n$, `update_interval=1` ist ein Update exakt $C^+$
  (nicht nur in Verteilung, sondern als Matrix).
- H2: Die Variante ist rotationsäquivariant (ohne Schranken).
- H3: Bei fester Basis $U$ sind $M = U^\top C^+U$ und
  $\psi = \mathrm{tr}(P_\perp C^+)/(n-r)$ KL-optimal:
  sie minimieren $\mathrm{tr}(C^{-1}C^+) + \ln|C|$.
- H4: Die Bibliotheks-DLR erfüllt H1 nicht, sobald der Niedrigrang-Teil
  $L$ wegen negativer Gewichte indefinit ist (vereinfachte Nachbildung:
  Abweichung 0,068 bei $n=8$; Nachbildung nicht im Repository, also
  bis U4 `[conjecture]`).
- H5: Rotated Ellipsoid wird gegenüber der Bibliothek besser,
  achsenparalleler Ellipsoid schlechter (Diagonal-Vorteil fällt weg).
- H6: Ein rotierter Discus ist mit $r=1$ lösbar, mit der Bibliotheks-DLR
  nicht effizient.

## 3. Umsetzung

Ordnerstruktur (alles unter `studies/iso_variant/`):

| Pfad | Inhalt |
|---|---|
| `PLAN.md` | dieser Plan |
| `variants/make_dlr_iso.py` → `variants/dlr_variant_iso.py` | Iso-Variante |
| `variants/make_dlr_ident_rot.py` → `variants/dlr_variant_ident_rot.py` | Bibliotheks-DLR mit Rotations-Hook |
| `rotated.py` | Benchmark-Wrapper `Rotated` |
| `study_iso.py`, `run_iso.py` | Konfigurationen und Runner für I1–I4, auf `../parameter_study/study.py` aufbauend |
| `tests/` | Unit-Tests U1–U7 |
| `analysis/` | Auswertung je Stufe |
| `results/<stufe>/`, `results/logs/` | Tabellen, Plots, Logs (versioniert) |
| `csv_data/results/<stufe>/` | Roh-CSVs je Lauf (versioniert); `csv_data/**/traces/` nicht |
| `BERICHT_ISO.md` | Bericht |

1. `variants/make_dlr_iso.py` erzeugt `variants/dlr_variant_iso.py` aus
   `seamaze/optimizers/_dlrcmaes.py`. Klasse umbenennen in `DLRCMAESIso`.
   Funktionsweise ersetzen statt kleinteilig patchen ist in Ordnung (ganze
   Funktionen `_adaptive_bug_step`, Teile von `ask`, `_tell`,
   `check_termination`), solange jede Ersetzung per `assert count == 1`
   abgesichert ist. Alle numba-Funktionen weiter mit `@njit` lauffähig.
2. Einen **Rotations-Hook** einbauen (nur in den Varianten, Default aus):
   eine optionale Matrix `rotation` $R$; wenn gesetzt, werden alle
   $n$-dimensionalen Zufallsvektoren ($z_2$ im Sampling, Start-$U$,
   Zufallsvektoren der Augmentierung) mit $R^\top$ multipliziert. Gleiches
   optionales Hook auch in einer Kopie der Bibliotheks-DLR
   (`variants/dlr_variant_ident_rot.py`, erzeugt durch
   `variants/make_dlr_ident_rot.py`), damit der Negativtest möglich ist.
   Mit `rotation=None` muss die Kopie bitweise gleich zur Bibliothek laufen
   (prüfen wie bei `ident` in `../parameter_study/`).
   $r$- und $\lambda$-dimensionale Zufallszahlen ($z_1$, Bootstrap) nicht
   drehen.
3. Benchmark-Wrapper `Rotated(f, R)` in `rotated.py`:
   $\tilde f(x) = f(Rx)$, $R$ Haar-verteilt (QR einer Gauß-Matrix,
   Vorzeichen der Diagonale von $R$-Faktor korrigieren), Seed fest.
   **Wichtig:** `seamaze.benchmarks.RotatedEllipsoid`
   ($\sum_i(\sum_{j\le i}x_j)^2$) ist keine Rotation, sondern eine
   allgemeine lineare Transformation. Für Invarianztests nur `Rotated`.
4. `.gitignore` im Repository-Wurzelverzeichnis um einen Block für
   `studies/iso_variant/` ergänzen (Logs versionieren, `csv_data/**/traces/`
   ignorieren), analog zu den Blöcken der anderen Studien. Vorher fragen.

## 4. Tests

Unit-Tests unter `studies/iso_variant/tests/` (pytest, Aufruf aus
`studies/iso_variant/`: `MPLBACKEND=Agg ../../.venv/Scripts/python.exe -m pytest tests -q`),
$n$ klein (8–50), alle gegen dichte Referenzrechnungen.

| Test | Prüft | Kriterium |
|---|---|---|
| U1 Darstellung | $C$ aus Faktoren symmetrisch, PD; $C^{-1/2}$, $v^\top C^{-1}v$, Kondition gegen `numpy.linalg.eigh` | rel. Fehler $\le10^{-12}$ |
| U2 Update-Formeln | $\hat M$, $\mathrm{tr}\,C^+$, $\mathrm{tr}(P_\perp C^+)$ gegen dicht | $\le10^{-12}$ |
| U3 Voller Rang (H1) | ein Update bei $r=n$ gegen dichtes $C^+$, mit negativen Gewichten | $\le10^{-12}$ |
| U4 Bibliothek (H4) | dasselbe mit Bibliotheks-DLR bei $r=n$; Anteil negativer Eigenwerte von $L$ protokollieren | Abweichung $>0$ dokumentieren, kein Fehlschlag |
| U5 KL-Optimalität (H3) | feste Basis, 1000 Störungen von $M$, $\psi$ | keine Störung besser |
| U6 Fast voller Rang | $r = n-1$, $n-5$ bei Kondition bis $10^{12}$: robuste Formel vs. Spurdifferenz vs. dicht | Abweichungen protokollieren |
| U7 Gekoppelte Invarianz (H2) | $f$ und $f(R\,\cdot)$, $m_0$ bzw. $R^\top m_0$, Rotations-Hook an; 300 Iterationen Ellipsoid und Rosenbrock, fester Rang und adaptiv | Verläufe von $f$ gleich bis $\approx10^{-8}$ relativ; Bibliotheks-Kopie mit Hook muss **abweichen** |

Danach Benchmarks ($n=100$, 5 Seeds, Budget und Ziel wie in
`../parameter_study/PLAN.md`, `update_interval=1` und Default):

| Stufe | Funktionen | Konfigurationen |
|---|---|---|
| I1 Voller Rang | Sphere, Ellipsoid, Rotated Ellipsoid, Discus, Bent-Cigar, Rosenbrock | Iso $r=n$ fest vs. CMA-ES vs. Bibliotheks-DLR $r=n$. Erwartung: Iso ≈ CMA-ES überall |
| I2 Fester Rang | wie I1 | Iso $r\in\{1, 10, 50\}$ vs. Bibliothek gleiche Ränge |
| I3 Rotationen (H2, H5, H6) | `Rotated` Ellipsoid, Discus, Bent-Cigar, Rosenbrock, je 3 Haar-Rotationen | Iso vs. Bibliothek vs. CMA-ES; ECDF der Evaluierungen rotiert gegen unrotiert |
| I4 Adaptiver Rang | wie I1 + I3 | Iso adaptiv vs. Bibliothek adaptiv. Insbesondere: tritt das `psifold`-Versagen (Sphere 942k statt 12k) auf? |

Bibliotheks- und CMA-ES-Läufe, die es mit identischer Konfiguration
(Label, Funktion, $n$, Seed, Callback-Setup) schon in
`../parameter_study/csv_data/` gibt, dürfen übernommen statt neu gerechnet
werden; dann im Bericht die Quelle nennen. Laufzeiten nur vergleichen,
wenn Rechner und Prozesszahl gleich sind.

Für jede Stufe: Median Evaluierungen bis $f<10^{-8}$, Erfolgsquote,
Laufzeit, Rangverlauf (Seed 0), Kondition, Zähler aus 2.3 Schritt 4 und 6.
Ergebnisse nach `studies/iso_variant/results/` (Tabellen, Plots) und
`studies/iso_variant/csv_data/` (Roh-CSVs), Bericht
`studies/iso_variant/BERICHT_ISO.md` im Stil von
`../parameter_study/BERICHT_KOVARIANZ.md` (Kurzfassung, Tabellen,
Kennzeichnungen).

## 5. Reihenfolge

1. Branch `iso-variant` und Code-Stand (`ec782a1`) prüfen, Zeilennummern
   prüfen, Plan bestätigen lassen.
2. `make_dlr_iso.py` mit fester Rangwahl, U1–U6. Bericht.
3. Rotations-Hook, `make_dlr_ident_rot.py`, Wrapper `Rotated`, U7. Bericht.
4. I1 und I2 (Aufwand vorher schätzen). Bericht.
5. Adaptive Rangwahl (2.4), I3 und I4. Bericht.
6. `BERICHT_ISO.md`.

## 6. Offen, nicht in diesem Plan entscheiden

- Auswahl der Eigenpaare nach KL statt „die größten“: optimal ist es, die
  $k$ größten und $r-k$ kleinsten zu behalten (nur $r+1$ Kandidaten).
  Kleine Richtungen außerhalb von $\hat U$ findet der K-Schritt aber nicht.
  Erst nach I1–I4 als eigene Variante testen.
- Preis der Invarianz messbar machen: Diagonale mit $\kappa\in[0,1]$ zum
  Mittelwert schrumpfen, oder $C = D(U\Lambda U^\top + \psi P_\perp)D$ mit
  gelerntem diagonalem $D$.
- Lernraten als Funktion des Rangs, Update-Intervall (bei Intervall $>1$
  gilt H1 auch für Iso nicht).
- Eine Notiz `claude/dlr-cmaes-algorithmus.md`, Abschnitt 9, behauptet, der
  BUG-Schritt sei bei $r=n$ exakt das CMA-ES-Update. Nach H4 stimmt das
  nur, wenn $L$ positiv semidefinit ist. Die Datei liegt weder im
  Repository noch in `Masterarbeit/` auf diesem Rechner (Stand
  08.12.2026). Ergebnis von U4 dort nachtragen, sobald sie verfügbar ist.
- Ob und wann `iso-variant` nach `parameter-study` gemergt wird.
