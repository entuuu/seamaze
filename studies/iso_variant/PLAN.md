# Plan: Rotationsinvariante DLR-CMA-ES-Variante mit isotropem Rest (Stufe I)

Stand: 14.12.2026 (Erstfassung 08.12.2026). Auftrag für Claude Code. Lies
dieses Dokument ganz, bevor du etwas änderst oder startest.

Neu am 10.12.2026, nach dem Piloten: Optionen der Variante (2.6),
Hypothesen H7–H9, Tests U8–U12, Diagnosestufe D vor I3/I4 (Abschnitt 4 und
Schritte 4a/4b in Abschnitt 5). Der Ryzen-Auftrag (`AUFTRAG_RYZEN.md`, I1/I2)
läuft unverändert weiter.

Neu am 17.12.2026 (Wunsch des Nutzers): Tests mit $n=200$ und 300, dabei die
Wartezeit der Rangregel (Stufe I7), und das automatische Update-Intervall
(Stufe I8). Beide in Abschnitt 4, Schritte 4f bis 4h in Abschnitt 5. Die
frühere Beschränkung auf $n=100$ gilt damit nicht mehr.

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
9. **Kürzel nie allein stehen lassen.** Bezeichnungen wie I1, D1, U7, H5,
   „Form B“ oder „2.6 a“ in Berichten, Zusammenfassungen und
   Commit-Nachrichten immer mit einem kurzen Satz dazu, was gemeint ist,
   z. B. „U7 (Test: Lauf auf f und auf rotiertem f liefert dieselben
   Werte)“ oder „D1 (Diagnose: fester Rang 1/10/50 mit verschiedenen
   Auswahlregeln)“. Beim Lesen muss ohne den Plan klar sein, was geändert,
   getestet oder gerechnet wurde.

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
In der Konditionsformel $\psi$ dann ignorieren. Sampling mit nur einem
Zufallsvektor: Option `sampling='one'` in 2.6 d.

### 2.3 Kovarianz-Update (ersetzt `_adaptive_bug_step`)

Das CMA-ES-Ziel ist

$$
C^+ = (1-d)\,C + c_1\,p_cp_c^\top + c_\mu\sum_{i=1}^{\lambda} w_i\,y_iy_i^\top
$$

mit $d$, $w_i$ (inkl. Reskalierung der negativen Gewichte, jetzt mit exaktem
$y^\top C^{-1}y$) wie in der Bibliothek. $C^+$ nie als $n\times n$ bilden.

1. **K-Schritt** (Form A; Form B in 2.6 b).
   $K = C^+U = (1-d)\,U\Lambda + c_1\,p_c(p_c^\top U) +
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

   Die Bibliothek behandelt Niedrigrang-Teil und Diagonale dagegen getrennt:
   Nur der Niedrigrang-Teil $L$ geht in $\hat S$ ein. Er wird erst gekürzt,
   dann wird die Diagonale angepasst. Das ist so gewollt und kein Fehler,
   aber nicht die beste Näherung von $C^+$ in der LRPD-Familie (Niedrigrang
   plus positive Diagonale). Konkret:
   - (i) Die Rangzahl kommt aus dem gewhiteten Off-Diagonal-Spektrum, die
     behaltenen Vektoren kommen aus dem ungewhiteten $\hat S$. `[code]`
     (`_dlrcmaes.py`, Zeilen 1557 und 1518)
   - (ii) Der Kommentar zu `maximum(sigma, 0.0)` (Zeilen 1524/1525) nennt nur
     Rundungsfehler. Laut U4 ist $L$ bei $r=n$ aber in 99–100 % der Updates
     indefinit; der Anteil negativer Eigenwerte liegt je nach Lauf im Mittel
     bei 0,16–0,26. Das Abschneiden entfernt also echte Anteile.
     `[numerical]` (U4, $n=8$ und 20)
4. **Eigenzerlegung** $\hat M = V\hat\Lambda V^\top$. Ist $C^+\succ0$, dann
   ist $\hat M\succ0$. Trotzdem prüfen: Zähler für Eigenwerte $\le0$
   mitschreiben und bei Bedarf auf eine kleine positive Untergrenze setzen.
5. **Rangwahl** (Abschnitt 2.4), dann Auswahl von $r_\text{neu}$
   Eigenpaaren: die **größten** („iso-top“, Default; andere Auswahl in
   2.6 a). $U \leftarrow \hat U V_\text{sel}$,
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

**Verhältnis zur Bibliothek bei isotropem Rest** (eigene Rechnung, Kontrolle
in U10). Ist die Diagonale der Bibliothek $\psi I$, dann ist ihr Kern
$s=\lambda-\psi$. Mit $R = c_1\,p_c(p_c^\top U) + c_\mu\sum_i w_iy_i(y_i^\top U)$
folgt:

- Ihr K-Schritt $K=(1-d)\,U\,\mathrm{diag}(s)+R$ ist genau Form B (2.6 b).
- Bei gleichem $\hat U$ ist $\hat M = \hat U^\top L\hat U + (1-d)\psi I$. Die
  Eigenvektoren stimmen überein, die Eigenwerte sind nur verschoben.

Der Unterschied der Variante liegt also in den vollen Varianzen
(einschließlich $\psi(I-AA^\top)$ für neue Richtungen; zusammen ist das der
Summand $(1-d)\psi I$), im fehlenden Abschneiden und in $\psi$ über die Spur.
Beim Default kommt der K-Schritt in Form A hinzu.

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
  Andere Referenz: Option `rank_ref='background'` in 2.6 c.

### 2.5 Was gelten soll (Hypothesen, zu prüfen)

- H1: Bei $r=n$, `update_interval=1` ist ein Update exakt $C^+$
  (nicht nur in Verteilung, sondern als Matrix).
- H2: Die Variante ist rotationsäquivariant (ohne Schranken).
- H3: Bei fester Basis $U$ sind $M = U^\top C^+U$ und
  $\psi = \mathrm{tr}(P_\perp C^+)/(n-r)$ KL-optimal:
  sie minimieren $\mathrm{tr}(C^{-1}C^+) + \ln|C|$.
  **Herkunft:** eigene Rechnung, geprüft in U5. Für ein Ziel $T\succ0$ zerfällt
  $\mathrm{tr}(C^{-1}T)+\ln|C|$ in einen $M$-Teil
  $\mathrm{tr}(M^{-1}U^\top TU)+\ln|M|$ und einen $\psi$-Teil
  $\mathrm{tr}(P_\perp T)/\psi+(n-r)\ln\psi$. Die Minima liegen bei
  $M=U^\top TU$ und $\psi=\mathrm{tr}(P_\perp T)/(n-r)$. Tipping & Bishop zeigen
  nur den Spezialfall der Eigenbasis einer Stichprobenkovarianz, und zwar
  über die Likelihood ($\sigma^2_\text{ML}$ = Mittelwert der verworfenen
  Eigenwerte; Abschnitt „Properties of the ML Estimators“, S. 5, und
  Anhang A.2, S. 9). Die KL-Formulierung, die beliebige feste Basis und ein
  Ziel, das keine Stichprobenkovarianz ist, stehen dort nicht. (Das
  Kovarianzmodell selbst ist das der „Extreme Components Analysis“, Welling,
  Agakov, Williams 2003, einer Erweiterung der PPCA; dort steht auch die
  Auswahl `'kl'`. Gegenüberstellung in `BERICHT_ISO.md`, „Bezug zu PPCA und
  XCA“.)
- H4: Die Bibliotheks-DLR erfüllt H1 nicht, sobald der Niedrigrang-Teil
  $L$ wegen negativer Gewichte indefinit ist. **Belegt** `[numerical]` (U4,
  Einzel-Updates, $n=20$): relative Abweichung 0,02 bei indefinitem $L$, etwa $10^{-15}$ bei
  positiv semidefinitem $L$.
- H5: Rotated Ellipsoid wird gegenüber der Bibliothek besser,
  achsenparalleler Ellipsoid schlechter (Diagonal-Vorteil fällt weg).
- H6: Ein rotierter Discus ist mit $r=1$ lösbar, mit der Bibliotheks-DLR
  nicht effizient. (Mit iso-top nach dem Piloten nicht zu erwarten; hängt an
  H7.)
- H7: Mit `selection='deviation'` erreicht Iso mit festem kleinem Rang das
  Ziel: auf Discus schon mit Rang 1 (eine kurze Richtung), auf Ellipsoid
  mindestens mit Rang 50. Geprüft in D1.
- H8: Form B des K-Schritts hält kurze Richtungen auch über viele Updates,
  Form A verliert sie schleichend. Geprüft in D1 (Überlapp mit $e_1$ auf
  Discus).
- H9: Mit `rank_ref='background'` und `selection='deviation'` wächst der
  adaptive Rang auf Discus und Ellipsoid über 1–2 hinaus. Geprüft in D2.
  Gegenvermutung `[conjecture]`: Alles jenseits des Rangs wird bei jedem
  Update in $\psi$ gemittelt, eine neue Richtung sammelt also nie genug
  Signal. Dann hilft auch eine bessere Auswahl nicht.

### 2.6 Optionen (nach dem Piloten)

**Anlass.** Im Piloten (`results/I12/Ip_table.txt`, 1 Seed, höchstens 20 000
Iterationen) verhält sich Iso mit vollem Rang wie CMA-ES. Mit festem Rang 1,
10 und 50 erreicht Iso auf Bent-Cigar das Ziel, auf Discus und Ellipsoid
nicht. `[numerical]` Auf Discus ($r=1$) stammt der Bestwert 2565 schon aus
den ersten 10 Iterationen und wird nie verbessert. Der adaptive Rang bleibt
mit der Statistik aus 2.4 bei 1–2 (`results/rank_statistics.txt`). Nicht
aussagekräftig sind wegen der Kappung (340 000 Evaluierungen) die Fehlschläge
auf Rosenbrock und auf Rotated Ellipsoid mit $r\le10$: Dort braucht auch die
Bibliothek mehr (Vergleichsläufe aus Stufe A in derselben Tabelle).

**Vermutung** `[conjecture]`: Ursache ist vor allem die Auswahl der größten
Eigenpaare (2.3, Schritt 5). Schlecht konditionierte Probleme brauchen die
kurzen Richtungen (hohe Krümmung), und die werden so nie behalten.

Alle Änderungen kommen als Optionen von `DLRCMAESIso`. Die **Defaults
reproduzieren den Stand `a53711d` bitweise** (U8). I2 bleibt damit als
Basislinie **„iso-top“** (alle Optionen auf Default) gültig; I1 hängt bei
vollem Rang von keiner Änderung ab.

| Option | Default | Alternativen |
|---|---|---|
| `selection` | `'largest'` | `'deviation'`, optional `'kl'` |
| `k_step` | `'A'` | `'B'` |
| `rank_ref` | `'trace'` | `'background'` |
| `sampling` | `'two'` | `'one'` |

**Hintergrund $\psi_0$.** $\psi_0 = (1-d)\,\psi_\text{alt}$ ist der exakte
Hintergrund von $C^+$: $C^+-\psi_0I$ hat höchstens Rang $r+1+\lambda$. Der
Wert ist vor K-Schritt, Auswahl und Rangwahl bekannt. Form B braucht ihn
zwingend, denn die Spurreferenz gibt es erst nach dem K-Schritt.
Auch `selection='deviation'` benutzt immer diesen Wert; `rank_ref` steuert nur
die Rangstatistik. Ausnahme: Ein Lauf, der mit $r=n$ startet, hat noch kein
$\psi$. Bis zum ersten Update mit $r_\text{neu}<n$ ist $\psi_0$ dann der
Mittelwert der kleinsten 10 % der $\mu_j$.

**a) `selection`: welche $r_\text{neu}$ Eigenpaare bleiben.**

- `'largest'`: die größten $\mu_j$ (Eigenwerte von $\hat M$).
- `'deviation'`: die mit der größten Abweichung $|\mu_j/\psi_0-1|$.
  Begründung: Bei der KL-Projektion auf die Familie ist der verworfene Block
  im Spektrum zusammenhängend (Tipping & Bishop 1999, Anhang A.2, Gl. 20;
  dort erzwingt erst die Nebenbedingung $\lambda_j>\sigma^2$, Gl. 14, die
  größten). Weil $\lambda_j<\psi$ hier erlaubt ist, behält man
  die $k$ größten und die $r-k$ kleinsten. Brute-Force mit $n=10$, $r=3$:
  „nur die größten“ war nur bei 60 von 300 Spektren optimal (außerhalb des
  Repositorys gerechnet, gilt erst nach U9 als `[numerical]`).
  Grenze: Für kurze Richtungen ist die Abweichung höchstens 1, für lange
  unbeschränkt. Jede Richtung mit $\mu_j>2\psi_0$ verdrängt also jede kurze.
  Das KL-Maß $g(x)=x-1-\ln x$ urteilt anders: $g(0{,}01)=3{,}6$, aber
  $g(3)=0{,}9$. Bei kleinem Rang könnte `'deviation'` deshalb wie
  `'largest'` wirken, vor allem auf Ellipsoid. `[conjecture]` Auch auf Discus
  ist das möglich: Im Piloten lag $\lambda_\text{max}/\psi$ dort mit $r=1$ ab
  etwa 1000 Iterationen über 2. `[numerical]`
- `'kl'` (optional, dritte Stufe): exakte Suche über die $r_\text{neu}+1$
  Kandidaten $k=0,\dots,r_\text{neu}$ ($k$ größte, $r_\text{neu}-k$ kleinste).
  Minimiert wird
  $\sum_\text{sel}\ln\mu_j+(n-r_\text{neu})\ln\psi_k$ mit
  $\psi_k=(\mathrm{tr}\,C^+-\sum_\text{sel}\mu_j)/(n-r_\text{neu})$.

**b) `k_step`: Form des K-Schritts.**

- `'A'`: $K = C^+U = (1-d)\,U\Lambda + R$ ($R$ wie in 2.3).
- `'B'`: $K = (C^+-\psi_0I)\,U = (1-d)\,U(\Lambda-\psi I) + R$, also wörtlich die
  Bibliotheksformel mit $s=\lambda-\psi$. Der Eigenanteil von Spalte $j$ ist
  $(1-d)(\lambda_j-\psi)\,u_j$.

Für kurze Richtungen ist $\lambda_j\approx0$; in Form A gehen sie unter $R$
unter, in Form B nicht. Test ($n=50$, $r=2$, $\lambda=(100;\,0{,}01)$, $\psi=1$,
zufällige Selektion, 500 Wiederholungen): $\lVert Q^\top u_\text{kurz}\rVert$
im Median 0,997 in Form A (Minimum 0,969) und 1,000 in Form B (außerhalb des
Repositorys gerechnet, gilt erst nach U10 als `[numerical]`).

Nachteil von Form B: Richtungen mit $\lambda\approx\psi$ ergeben Spalten
$\approx0$, $K$ kann rangdefizient sein. QR liefert trotzdem eine
Orthonormalbasis. Offen ist dabei der Start: Mit $C_0=I$ ist $K=R$ und hat
höchstens Rang $1+\lambda=18$. Für $r>18$ bestimmt die Rundung die übrigen
Spalten von $Q$; solange $\hat U$ nicht den ganzen Raum aufspannt ($r<n/2$),
kann das H2 verletzen. D1 ($r\le10$) ist nicht betroffen. Vor Läufen mit
Form B und $18<r<n/2$ klären, z. B. fehlende Spalten durch Zufallsvektoren mit
Rotations-Hook ersetzen und zählen (U10).

**c) `rank_ref`: Referenz der Rangstatistik.**

- `'trace'`: $(\mathrm{tr}\,C^+-\text{Summe der } r \text{ größten } \mu_j)/(n-r)$. Das
  ist zirkulär, weil die Referenz von der Auswahl abhängt.
- `'background'`: $\psi_0$, auch im Bootstrap. Der Sonderfall $r=n$
  (Mittelwert der kleinsten 10 %) entfällt, außer beim Start mit $r=n$.

**d) `sampling`: Zufallszahlen pro Schritt.**

- `'two'`: $z_1\in\mathbb R^r$ und $z_2\in\mathbb R^n$ wie in 2.2.
- `'one'`: $y = U(\sqrt\lambda\odot U^\top z)+\sqrt\psi\,(z-UU^\top z) = C^{1/2}z$ mit
  einem $z\in\mathbb R^n$. Gleiche Verteilung, $n$ statt $n+r$ Zufallszahlen.
  Das ist genau die Kopplung, die U7 schon nutzt
  (`run_helpers.CoupledNormals`, $z_1=U^\top z$). Der Rotations-Hook wirkt
  dann nur auf $z$.

$C^{-1/2}\bar y$ wird in beiden Fällen mit der Formel aus 2.2 berechnet, nicht
über $\bar z$: Gradientenschritte und Bound-Reparatur brechen $y=C^{1/2}z$.
$\bar z$ dient nur als Kontrolle im Unit-Test.

### 2.7 Probierregel für den adaptiven Rang (nach Stufe D, 14.12.2026)

**Anlass** (D2–D4, Abschnitt 4): Iso hat außerhalb von $U$ kein Gedächtnis.
Eine neue Richtung zeigt nach einer Generation keine messbare Struktur;
jede Rangstatistik auf einer einzelnen Generation bleibt bei Rang 1. Die
Regel muss Evidenz über viele Generationen sammeln: Richtungen werden
ausprobiert, indem sie im Modell gehalten werden.

**Regel** (Option `rank_rule='probe'`, Prototyp D8, `diagnostics/`):

- $x_j = \mu_j/\psi_0$ für die Eigenwerte $\mu_j$ von $\hat M$. Behalten
  werden die $r$ Paare mit größtem $|\ln x_j|$ (`selection='logdev'`; das
  gleiche Maß wie die Bestätigung, sonst verdrängen lange Richtungen
  bestätigte kurze, D7).
- Bestätigt: behaltene Paare mit $|\ln x_j| > \tau$ (`probe_tau`, Default
  $\ln 5$). Vorschlag = bestätigte + 1 (die Probierrichtung).
- Ein kleinerer Vorschlag wird erst weitergegeben, wenn er `probe_wait`
  Generationen am Stück unter dem Rang lag (Default 1000, etwa der
  Lernhorizont $1/c_\mu \approx 1470$); der Zähler (`_probe_below`) beginnt
  nach jedem Schrumpfen neu. Gezählt werden **Updates**, nicht Generationen
  `[code]`; bei Intervall 1 ist das dasselbe. Danach die Hysterese der Bibliothek (5 hoch,
  2 runter). Kein Bootstrap; `rank_ref` wirkt nicht.
- `augment='worst'`: ein Kandidat mehr, die Schritt-Kandidaten abwechselnd
  aus den schlechtesten und besten Schritten (schlechteste zuerst).
- Startrang 10 (`low_rank_init_dimension`, in der Studienkonfiguration):
  Von Rang 1 aus findet die Regel die kurze Discus-Richtung nicht, der
  Kandidatenraum ist zu klein (D5b).
- Empfohlene Kombination: `rank_rule='probe'`, `selection='logdev'`,
  `k_step='B'`, `augment='worst'`, Startrang 10.

Drehunabhängig, weil nur $x_j$ eingeht. Grenzen: feste Schwelle $\tau$
(Random driftet bis $x\approx4{,}4$, Rotated Ellipsoid braucht Richtungen um
$x\approx5$); Startrang 10 nur bei $n=100$ geprüft. Tests: U13, U7, U8.

## 3. Umsetzung

Ordnerstruktur (alles unter `studies/iso_variant/`):

| Pfad | Inhalt |
|---|---|
| `PLAN.md` | dieser Plan |
| `variants/make_dlr_iso.py` → `variants/dlr_variant_iso.py` | Iso-Variante |
| `variants/make_dlr_ident_rot.py` → `variants/dlr_variant_ident_rot.py` | Bibliotheks-DLR mit Rotations-Hook |
| `rotated.py` | Benchmark-Wrapper `Rotated` |
| `study_iso.py`, `run_iso.py` | Konfigurationen und Runner für I1–I4 und D1, auf `../parameter_study/study.py` aufbauend |
| `tests/` | Unit-Tests U1–U12 |
| `diagnostics/` | Prototypen außerhalb der Läufe, u. a. `rank_statistics.py` (D2) |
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
5. **Optionen aus 2.6** als Konstruktorargumente von `DLRCMAESIso`, über
   `variants/make_dlr_iso.py` (nicht die erzeugte Datei bearbeiten).
   - Bei Default-Werten keine zusätzlichen Zufallszahlen ziehen und keine
     Rechenreihenfolge ändern. Die Kernel laufen mit `fastmath`; schon eine
     neue Verzweigung kann die Rundung ändern. Schlägt U8 deshalb fehl, die
     Optionen in eigene Kernel auslagern, nicht den Test lockern.
   - In `study_iso.py` die Labels der Default-Läufe nicht ändern (sonst
     passen Wiederaufnahme und Auswertung von I1/I2 nicht mehr);
     abweichende Optionen ans Label anhängen.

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
| U6 Fast voller Rang | $r = n-1$, $n-5$ bei Kondition bis $10^{12}$: robuste Formel vs. Spurdifferenz vs. dicht | Abweichungen protokollieren (Ergebnis unten) |
| U7 Gekoppelte Invarianz (H2) | $f$ und $f(R\,\cdot)$, $m_0$ bzw. $R^\top m_0$, Rotations-Hook an; 300 Iterationen Ellipsoid und Rosenbrock, fester Rang und adaptiv | Verläufe von $f$ gleich bis $\approx10^{-8}$ relativ; Bibliotheks-Kopie mit Hook muss **abweichen**. Auch mit den neuen Optionen; mit `sampling='one'` ohne `CoupledNormals` |
| U8 Defaults | Variante mit Default-Optionen gegen den Stand `a53711d` (Datei über `git show a53711d:…/dlr_variant_iso.py`), Muster wie `test_ident_rot_bitwise.py`; Rang 1, 10, $n$ und adaptiv, Intervall 1 und Default | Verlauf, Zustand und Zähler bitweise gleich |
| U9 `selection` | `'deviation'`: Auswahl und $C$ gegen dichte Rechnung; `'kl'`: gegen Brute-Force über alle Teilmengen ($n=10$, $r=3$, 300 Spektren) und die KL-Zielfunktion aus U5 | $\le10^{-12}$; `'kl'` immer optimal; Trefferquoten von `'largest'` und `'deviation'` protokollieren |
| U10 `k_step` | Form B gegen dichtes $(C^+-\psi_0I)U$ und gegen den Bibliotheks-K-Schritt mit $\psi I$, $s=\lambda-\psi$; $\hat M$ und $\hat U^\top L\hat U$ (2.3); Test mit 500 Wiederholungen aus 2.6 b; Start $C_0=I$ mit $n=100$, $r=30$ | $\le10^{-12}$; Überlappe und Rangdefizit protokollieren |
| U11 `rank_ref` | $C^+-\psi_0I$ dicht: Rang höchstens $r+1+\lambda$; Signal und Bootstrap-Schwelle gegen dichte Rechnung mit $\psi_0$ | $\le10^{-12}$ |
| U12 `sampling` | $y$ gegen dichtes $C^{1/2}z$ bei gleichem $z$; ohne Gradient und Schranken $C^{-1/2}\bar y=\bar z$; Hook nur auf $z$ | $\le10^{-12}$ |
| U13 Probierregel (2.7) | Regel in Einzelschritten gegen dichte Rechnung (Wachsen, Halten, Warten, Schrumpfen mit Neustart des Zählers); `'logdev'` gegen dicht; Reihenfolge der Kandidaten bei `augment='worst'`; Generator gegen Prototyp D8, gleicher Seed, ohne JIT | Zustände exakt; $\le10^{-12}$; Prototyp bitgleich |

**Ergebnis U6** `[numerical]`: Bei kurzen Richtungen ($\lambda_j$ bis
$10^{-12}$, $\psi=1$) nahe vollem Rang ist auch die robuste Spurformel ungenau:
relativer Fehler $7\cdot10^{-3}$ bei $n=20$, $r=19$ und $1{,}4\cdot10^{-2}$ bei
$n=50$, $r=49$. Die Spurdifferenz ist dort etwas besser ($1{,}4\cdot10^{-3}$ und
$2{,}4\cdot10^{-3}$). Ob das eine Rolle spielt, ist offen; mit
`selection='deviation'` kommen solche Zustände eher vor. `[conjecture]`

Danach Benchmarks ($n=100$, 5 Seeds, Budget und Ziel wie in
`../parameter_study/PLAN.md`, `update_interval=1` und Default):

| Stufe | Funktionen | Konfigurationen |
|---|---|---|
| I1 Voller Rang | Sphere, Ellipsoid, Rotated Ellipsoid, Discus, Bent-Cigar, Rosenbrock | Iso $r=n$ fest vs. CMA-ES vs. Bibliotheks-DLR $r=n$. Erwartung: Iso ≈ CMA-ES überall |
| I2 Fester Rang | wie I1 | Iso $r\in\{1, 10, 50\}$ vs. Bibliothek gleiche Ränge. Basislinie „iso-top“ (2.6) |
| D Diagnose, vor I3/I4 | siehe unten | D1 Auswahl und K-Schritt, D2 Rangstatistik |
| I3 Rotationen (H2, H5, H6) | `Rotated` Ellipsoid, Discus, Bent-Cigar, Rosenbrock, je 3 Haar-Rotationen | Iso vs. Bibliothek vs. CMA-ES; ECDF der Evaluierungen rotiert gegen unrotiert |
| I4 Adaptiver Rang | wie I1 + I3 | Iso adaptiv vs. Bibliothek adaptiv. Insbesondere: tritt das `psifold`-Versagen (Sphere 942k statt 12k) auf? Zurückgestellt, siehe Ergebnis Stufe D |
| I5 Fester Rang mit neuer Auswahl | wie I1 + I3 | Iso $r\in\{10, 50\}$ mit `selection` $\in$ {deviation, kl} und `k_step='B'`; dazu Bibliothek $r=50$ rotiert (I5L). Siehe unten |

Mit welcher Konfiguration von Iso I3 und I4 laufen, wird erst nach Stufe D
entschieden. (I3 lief schon mit „iso-top“, also den Defaults.)

**Stufe D (Diagnose).** Klein: Seed 0, $n=100$, Intervall 1, gekappt. Keine
Aussage über Erfolgsquoten.

- **D1: fester Rang.** Rang 1 und 10 auf Discus, Ellipsoid, Bent-Cigar und
  Rotated Ellipsoid, dazu Rang 50 auf Ellipsoid. Je (`selection`, `k_step`)
  $\in\{\text{largest},\text{deviation},\text{kl}\}\times\{A,B\}$, höchstens
  20 000 Iterationen wie im Piloten. Das sind 54 Konfigurationen, davon 47
  neue Läufe: Die 9 mit (largest, A) stehen im Piloten
  (`csv_data/results/Ip/`), nach bestandenem U8 werden 7 übernommen; die
  beiden auf Discus laufen neu, weil dort die Überlappspalte (unten) fehlt.
  *Frage:* Behebt `'deviation'` das Versagen auf Discus und Ellipsoid, und
  welchen Anteil hat Form B?
  *Messgrößen:* Evaluierungen bis zum Ziel, sonst $f$ am Ende; Rotated
  Ellipsoid wegen der Kappung nur über den $f$-Verlauf. Dazu
  $\psi$, $\lambda_\text{min}$, $\lambda_\text{max}$ (stehen schon im Trace) und
  auf Discus neu der Überlapp $\lVert U^\top e_1\rVert$ mit der kurzen
  Richtung. Bleibt er auch mit `'deviation'` klein, kommt die Richtung
  entweder gar nicht erst nach $\hat U$, oder lange Richtungen verdrängen sie
  (2.6 a; dann ist $\lambda_\text{max}>2\psi$).
- **D2: Rangstatistik.** `diagnostics/rank_statistics.py` mit
  `selection='deviation'` und `rank_ref='background'` wiederholen
  (Statistiken plan, log, logcount, corr; Funktionen wie bisher). Höchstens
  20 000 Iterationen wie im Piloten; die alte Tabelle lief nur bis 6000, also
  Rang und $f$ zusätzlich bei 6000 ausgeben. Neu ist die KL-Statistik $g(x)=x-1-\ln x$ mit $x=\mu_j/\psi_0$; der
  Bootstrap nutzt dasselbe $g$ mit $x=1+\nu/\psi_0$ ($\nu$ = Eigenwerte der
  Bootstrap-Matrix). Dort kann $x\le0$ werden; dann auf eine kleine positive
  Untergrenze setzen und die Fälle zählen. `k_step` nach dem Ergebnis von D1.
  *Frage:* Welche Statistik wählt einen sinnvollen Rang, wenn die Auswahl
  stimmt?

Vor dem Start den Aufwand schätzen, berichten und auf Okay warten.

**Ergebnis Stufe D** (14.12.2026, Laptop; Tabellen `results/D1/D1_table.txt`,
`results/D2/rank_statistics_D2.txt`; ein Seed, gekappt) `[numerical]`:

- D1 (fester Rang): Wirksam ist nur die Kombination aus neuer Auswahl
  (`'deviation'` oder `'kl'`, praktisch gleich) **und** K-Schritt Form B.
  Damit löst Iso Discus mit Rang 10 (87k Evaluierungen; CMA-ES 89k,
  Bibliothek $r=10$ 88k; Überlapp mit $e_1$ 1,00 statt 0,01) und den Rotated
  Ellipsoid mit Rang 10 (80k; Bibliothek $r=10$ 359k). Jede Änderung allein
  hilft kaum. Ellipsoid $r=50$: $f$ am Ende $10^{-2}$ statt 190, schon mit
  Form A; Ziel nicht erreicht. Rang 1 hilft nirgends (lange Richtung
  gewinnt, $\lambda_\text{max}/\psi = 8$–11); Bent-Cigar $r=1$ wird mit
  neuer Auswahl und Form B schlechter ($f=11$ statt gelöst).
- D2 (adaptiver Rang, `'deviation'`, Form B, `'background'`): plan, log,
  corr und kl bleiben überall bei Rang 1; logcount wächst auf etwa 21, auch
  auf Random, trennt also Signal nicht von Rauschen. H9 widerlegt.
  Vermutung `[conjecture]`: Die Energieregel summiert Quadrate der
  Abweichungen; kurze Richtungen weichen höchstens um 1 ab, lange um
  $\lambda/\psi-1\approx10$, daher reicht immer die längste Richtung.

- D3 (Diagnose der Rangregel, `diagnostics/rank_diagnosis.py`,
  `results/D3/`): Die Hysterese ist nicht der Engpass. Die schon gelernte
  Richtung liegt 100–1000-fach über der Rauschschwelle, der neue Kandidat
  nur knapp (Abweichung etwa 0,02), daher schlägt die Energieregel immer
  Rang 1 vor. Der neue Kandidat weicht auf allen Funktionen gleich ab, auch
  auf Random; Zählregeln wachsen deshalb überall gleich (Random: Rang 10
  bzw. 21).
- D4 (Rangstatistik ohne Eigenanteile, `diagnostics/rank_diagnosis_d4.py`,
  `results/D4/`): Die 0,02 sind der Eigenanteil des Pfad-Kandidaten,
  $c_1(u^\top p)^2/\psi_0 \approx c_1 n$ (vorhergesagt 0,019–0,023,
  gemessen 0,020–0,024). Ohne Eigenanteile (Pfad-Term im Bootstrap, oder
  Diagonale in den Kandidatenkoordinaten entfernt wie in der Bibliothek)
  bleibt der Rang überall bei 1, auch auf Discus und Rotated Ellipsoid. Ein
  neuer Kandidat zeigt nach einer Generation keine messbare Struktur.
  Deutung `[conjecture]`: Iso hat außerhalb von $U$ kein Gedächtnis (alles
  wird in jedem Update in $\psi$ gemittelt); die Bibliothek hat es in ihrer
  Diagonale. Eine Rangregel für Iso muss Evidenz über viele Generationen
  sammeln.
- D5–D8 (Probierregel, `diagnostics/rank_probe_*.py`, `results/D5/` bis
  `results/D8/`; ein Seed, Random drei): Ab Rang 1 löst die Regel Rotated
  Ellipsoid (320k), nicht aber Discus (D5). Zusätze aus D6 helfen kaum. D7
  (Startrang 10) hatte einen Fehler (Wartezähler nicht zurückgesetzt) und
  einen Maßwiderspruch (Auswahl nach $|x-1|$, Bestätigung nach $|\ln x|$);
  behoben in D5b–D7b. D8 (Startrang 10, Wartezeit 1000, schlechteste
  Schritte, $\tau=\ln 5$): Discus 88k, Rotated Ellipsoid 81k (fester Rang
  10: 88k/80k; Bibliothek adaptiv auf Rotated Ellipsoid 318k), Random
  mittlerer Rang etwa 4, Sphere bleibt bei Rang 10 (gelöst nach 700
  Generationen). Eingebaut als Abschnitt 2.7.

Entscheidung (Nutzer, 14.12.2026): zuerst I5, I4 zurückgestellt bis zu einer
neuen Rangregel (Abschnitt 6). Ein adaptiver Rang ist **unverzichtbar**
(er ist der Kern von DLR-CMA-ES); Iso nur mit festem Rang ist keine Option.

**Stufe I5 (fester Rang mit neuer Auswahl, Bestätigung von D1).** Frage:
Hält das D1-Ergebnis mit 5 Seeds und vollem Budget (3 Mio. Evaluierungen,
ohne Kappung), auf den nicht rotierten Funktionen von I1/I2 und den
rotierten von I3?

- Iso mit `selection` $\in$ {`'deviation'`, `'kl'`}, `k_step='B'`, Rang 10
  und 50, Intervall 1. Funktionen: die 6 aus I1 (Seeds 5, Rosenbrock 10) und
  die 12 rotierten aus I3 (je 5 Seeds). $4 \times (35 + 60) = 380$ Läufe,
  Stufe `I5` in `study_iso.py`.
- Vergleich: CMA-ES und Bibliothek nicht rotiert aus Stufe A, rotiert aus I3
  ($r=10$). Bibliothek $r=50$ rotiert fehlt bisher: 60 Läufe, Stufe `I5L`.
- Iso mit Defaults („iso-top“) zum Vergleich aus I2 und I3.
- Form B und Start $C_0=I$: Für $r=10$ hat $K$ vollen Rang, für $r=50$ spannt
  $\hat U$ schon beim ersten Update ganz $\mathbb R^n$ auf (U10); die
  Rotationsinvarianz ist also nicht betroffen.
- Aufwand (geschätzt aus den Zeiten von I2 und I3 auf dem Ryzen): Iso
  $r=10$ etwa 1,8 h Rechenzeit je Auswahl, $r=50$ 2–5,5 h je Auswahl (je
  nachdem, wie viele Läufe das Budget ausschöpfen; ein solcher Lauf dauert
  bei $r=50$ etwa 600 s); I5L etwa 6,5 h. Zusammen etwa 15–25 h
  Rechenzeit, mit 5 Prozessen **etwa 3–5 h**. Auftrag:
  `AUFTRAG_RYZEN.md`.
- Auswertung (erledigt 15.12.2026, `analysis/analyze_I5_I4n.py`, zusammen mit I4n):
  Erfolgsquote, Median der Evaluierungen, ERT-Verhältnisse zu CMA-ES, zur
  Bibliothek gleichen Rangs und zu iso-top; rotiert gegen nicht rotiert;
  Zähler.

**Stufe I4n (adaptiver Rang mit Probierregel, ersetzt den Entwurf I4).**
Frage: Hält das Ergebnis von D8 (Probierregel aus 2.7) mit 5 Seeds und
vollem Budget, und wie schneidet Iso mit adaptivem Rang gegen den adaptiven
Rang der Bibliothek ab, nicht rotiert und rotiert?

- Iso: `rank_rule='probe'`, `selection='logdev'`, `k_step='B'`,
  `augment='worst'`, adaptiver Rang mit Startrang 10
  (`low_rank_init_dimension=10`), `probe_tau` und `probe_wait` Default
  ($\ln 5$, 1000), Intervall 1. Funktionen: die 6 aus I1 (Seeds 5,
  Rosenbrock 10) und die 12 rotierten aus I3 (je 5 Seeds): 95 Läufe.
- Bibliothek adaptiv (Toleranz 0,01, Intervall 1) auf den 12 rotierten
  Funktionen: 60 Läufe. Nicht rotiert liegt sie in Stufe A vor
  (`DLR | lam=17 | s0=0.3 | adaptive | tol=0.01 | int=1`, 40 Läufe inkl.
  Rastrigin).
- Vergleich außerdem: CMA-ES (Stufe A, I3), Iso fester Rang (I2, I3, I5).
- Zusammen **155 Läufe**. Aufwand grob geschätzt `[conjecture]`: Iso etwa
  3–4 h Rechenzeit (Ellipsoid nicht rotiert und rotiert schöpft vermutlich
  das Budget bei Rang um 30 aus, etwa 400 s pro Lauf), Bibliothek rotiert
  etwa 5–6 h (scheitert vermutlich auf rotiertem Discus und Ellipsoid mit
  wachsendem Rang); mit 5 Prozessen **etwa 2–3 h**.

*Umsetzung (darf auf dem Ryzen gemacht werden, nur in
`studies/iso_variant/`, vor dem Start testen):*

1. `study_iso.py`:
   - `OPTION_DEFAULTS` um `'rank_rule': 'energy'` und `'augment': 'best'`
     ergänzen, `OPTION_LABELS` um `'rank_rule': 'rule'` und
     `'augment': 'aug'`.
   - `iso()` bekommt den Parameter `start=None`. Bei `rank == 'adaptive'`
     und `start` gesetzt: `kw['low_rank_init_dimension'] = start` und ans
     Label (nach den Optionen) `f' | r0={start}'` anhängen. Ohne `start`
     ändert sich nichts (Labels von I1, I2, I5 bleiben gleich).
   - Neue Funktion und Stufe:
     ```python
     def stageI4n_configs():
         """Adaptive rank with the probe rule (PLAN.md 2.7) on the functions
         of I1 and the rotated ones of I3; library adaptive rotated."""
         f = SMOOTH + list(ROTATIONS)
         return [iso('I4n', f, 'adaptive', interval=1, start=10,
                     rank_rule='probe', selection='logdev', k_step='B',
                     augment='worst'),
                 dlr('I4n', list(ROTATIONS), 'adaptive', interval=1)]
     ```
     und in `STAGES`: `'I4n': (stageI4n_configs, None)`.
2. `run_iso.py`: `'I4n'` zu `TRACE_STAGES`.
3. `tests/test_study_iso.py`: `('I4n', 155)` in `test_task_counts`, `'I4n'`
   in `test_keys_are_unique`; ein Test, dass bei den 95 Iso-Läufen
   `rank_rule`, `selection`, `k_step`, `augment` und
   `low_rank_init_dimension=10` in den kwargs stehen, kein
   `low_rank_is_adaptive=False`, und dass die 60 Bibliotheksläufe keine
   Iso-Optionen haben.
4. Prüfen: `NUMBA_DISABLE_JIT=1` und
   `pytest tests/test_study_iso.py -q`, danach (mit JIT)
   `pytest tests/test_u13_probe_rule.py tests/test_u8_defaults_bitwise.py -q`.
5. Code-Änderung committen (nur auf Wunsch des Nutzers), dann rechnen:
   nach I5/I5L `run_iso.py I4n 5`, Log `results/logs/I4n.log`.
6. Auswertung (erledigt 15.12.2026, `analysis/analyze_I5_I4n.py`,
   Ergebnis in `results/I5_I4n/` und `BERICHT_ISO.md`): Erfolgsquote, Median der Evaluierungen,
   ERT-Verhältnisse zu CMA-ES, zur Bibliothek adaptiv und zu Iso mit
   festem Rang 10; Rangverlauf (mittlerer und maximaler Rang, Seed 0) als
   Kostenmaß; rotiert gegen nicht rotiert.

**Stufe I6 (Empfindlichkeit der Probierregel).** Schwelle (Faktor 5) und
Wartezeit (1000 Generationen) der Rangregel sind bisher an wenigen Läufen mit
meist einem Seed gewählt, nicht hergeleitet. Frage: Hängt das Ergebnis von
genau diesen Werten ab, oder ist es über einen breiten Bereich ähnlich?

- **Gitter:** Faktor 3, 5, 8, 12 × Wartezeit 500, 1000, 2000. Alles andere
  wie in I4n (adaptiver Rang mit Probierregel), $n=100$.
- **Funktionen:** Bent-Cigar, Discus, Ellipsoid, Rotated Ellipsoid und
  Rosenbrock mit vollem Budget, dazu die Zufallsfunktion Random mit 20 000
  Iterationen. Je 5 Seeds. Rotierte Funktionen entfallen, weil Iso
  rotationsinvariant ist (U7, I4n).
- **Umfang:** 335 Läufe. Das Paar (5, 1000) kommt aus I4n (Seeds 0–4) und
  läuft nur auf Random neu.
- **Kriterien, vor dem Lauf festgelegt (15.12.2026).** Ein Paar gilt als
  gleichwertig, wenn alle drei erfüllt sind:
  1. alle Läufe auf Bent-Cigar, Discus, Ellipsoid und Rotated Ellipsoid
     gelöst;
  2. Median der Evaluierungen auf jeder der fünf Funktionen höchstens 20 %
     über (5, 1000). Bei Rosenbrock zählt nur der Median, weil Fehlläufe im
     lokalen Minimum enden;
  3. Endrang auf Random im Median höchstens 6, so viel wie bei der
     Bibliothek (D2).
- **Deutung:** Sind auch die Nachbarn von (5, 1000) gleichwertig (Faktor 3
  und 8, Wartezeit 500 und 2000), gilt die Wahl als robust. Sonst im Bericht
  als Grenze nennen. Die Standardwerte werden nicht nachträglich auf das
  beste Paar umgestellt, denn das wäre wieder eine Anpassung an dieselben
  Funktionen.
- **Aufwand:** rund 3,5–6 h Rechenzeit (85 % davon Ellipsoid, geschätzt aus
  I4n), auf dem Ryzen mit 5 Prozessen etwa 45–90 min, auf dem Laptop mit 4
  Prozessen etwa 2–4 h. Start: `run_iso.py I6 5`, Log
  `results/logs/I6.log`, Auswertung `analysis/analyze_I6.py`.
- **Ergebnis (16.12.2026)** `[numerical]`: 335 Läufe in 41 min, alle Läufe mit
  Zielwert gelöst. Gleichwertig sind Faktor 3 mit Wartezeit 500 und 1000 und
  Faktor 5 mit jeder Wartezeit. Faktor 3 mit 2000 verletzt Kriterium 3
  (Endrang 9), Faktor 8 und 12 verletzen Kriterium 2 (Ellipsoid +26 bis
  +93 %). Die Wahl ist damit robust gegenüber der Wartezeit, nicht gegenüber
  der Schwelle. Die Standardwerte bleiben; die Grenze steht im Bericht
  (`BERICHT_ISO.md`, Abschnitte 5.3 und 7).

Nicht Teil von I6: Die Wartezeit müsste mit der Dimension wachsen
($1/c_\mu$ beträgt 450 bei $n=50$, 1469 bei $n=100$, 5008 bei $n=200$). Das
prüft Stufe I7.

**Stufe I7 (größere Dimension und Wartezeit der Rangregel).** Zwei Fragen:

1. Hält das Ergebnis von I4n (Iso mit adaptivem Rang löst die Testfunktionen,
   rotationsinvariant) auch bei $n=200$ und 300?
2. Ist die Wartezeit von 1000 Generationen zu lang (Vermutung des Nutzers,
   17.12.2026)? Und muss sie mit $n$ wachsen?

*Was bekannt ist.*

- Bei $n=100$ ändern Wartezeiten von 500 bis 2000 die Evaluierungen kaum (I6).
  Kürzer heißt kleinerer mittlerer Rang (Discus 5,6 statt 7,9), also weniger
  Rechenzeit. Kürzer als 500 ist nicht geprüft.
- Pilot mit einem Seed außerhalb der Studie (`diagnostics/pilot_dimension.py`,
  `results/pilot_I7/`) `[numerical]`:

  | $n$ | $1/c_\mu$ | kurze Discus-Richtung bestätigt nach | Rang 2 erreicht nach |
  |---|---|---|---|
  | 100 | 1469 | 850 Generationen | – (Lauf vorher fertig) |
  | 200 | 5008 | 2900 | 8010 |
  | 300 | 9899 | 5750 | 8010 |

  Die Bestätigung braucht also $0{,}58/c_\mu$ Generationen, bei jedem $n$
  (Rotated Ellipsoid 0,62–0,63). Lange Richtungen gehen schneller (Bent-Cigar
  0,23–0,69).
- Der Rang fällt von 10 auf 2 nach rund 8 Wartezeiten $W$. Fällt er, bevor die
  Richtung bestätigt ist, fehlt der Suchraum, wie beim Start mit Rang 1 (D5b).

*Vorhersagen, vor den Läufen festgelegt* `[conjecture]`:

- **H10:** Die Bestätigung kurzer Richtungen dauert bei allen $n$ rund
  $0{,}6/c_\mu$ Generationen.
- **H11:** Kritisch wird $8W < 0{,}58/c_\mu$, also $W < 0{,}07/c_\mu$: rund 100
  Generationen bei $n=100$, 360 bei $n=200$ und 720 bei $n=300$. Danach wäre 1000
  bei $n=100$ tatsächlich rund zehnmal länger als nötig, bei $n=300$ aber nur noch
  knapp ausreichend. Eine feste Zahl passt dann nicht, richtig wäre
  $W=\kappa/c_\mu$.
- Gegenmöglichkeit: Auch bei kleinem Rang sammelt die behaltene Richtung weiter
  Abweichung, und kurze Wartezeiten schaden gar nicht. Dann ist H11 widerlegt,
  und $W$ kann überall klein sein.

*Läufe.* Iso wie in I4n (Probierregel, Schwelle 5, Startrang 10), Intervall 1,
Population nach Standard (17, 19, 21 für $n=100$, 200, 300), Budget
$3\cdot10^4n$, Seeds 0–2. Wartezeiten (Vorgabe des Nutzers: eher kürzer als
länger als 1000):

| | $\kappa=0{,}02$ | $\kappa=0{,}05$ | $\kappa=0{,}10$ | fest 1000 |
|---|---|---|---|---|
| $n=100$ | 29 | 73 | 147 | aus I4n und I6 |
| $n=200$ | 100 | 250 | 501 | 1000 |
| $n=300$ | 198 | 495 | (= fest 1000) | 1000 |

$\kappa=0{,}02$ und $0{,}05$ liegen unter der Grenze aus H11 (0,07),
$\kappa=0{,}10$ knapp darüber. Dazu eine Kontrolle mit längerer Wartezeit
($\kappa=0{,}7$, also 3506 und 6929), nur auf dem Rotated Ellipsoid bei $n=200$
und 300: Dort wuchs im Piloten der Abstand zu CMA-ES mit $n$. Die Kontrolle zeigt,
ob das am früh fallenden Rang liegt.

| Block | Funktionen | Läufe |
|---|---|---|
| Iso $n=100$, 3 Wartezeiten | Bent-Cigar, Discus, Rotated Ellipsoid, Ellipsoid, Random | 45 |
| Iso $n=200$, 4 Wartezeiten | Bent-Cigar, Discus, Rotated Ellipsoid, Random | 48 |
| Iso $n=200$, 4 Wartezeiten | Ellipsoid | 12 |
| Iso $n=300$, 3 Wartezeiten | Bent-Cigar, Discus, Rotated Ellipsoid, Random | 36 |
| Iso $n=200$ und 300, lange Wartezeit | Rotated Ellipsoid | 6 |
| CMA-ES $n=200$ | Bent-Cigar, Discus, Rotated Ellipsoid, Ellipsoid | 12 |
| Bibliothek adaptiv $n=200$, Intervall 1 | dieselben vier, dazu Discus mit einer Drehung | 15 |

Zusammen 174 Läufe. (Geändert am 26.12.2026 vor dem Start, Wunsch des Nutzers:
Ellipsoid bei $n=200$ mit allen vier Wartezeiten statt nur 250 und 1000, damit
jede Wartezeit auf denselben Funktionen geprüft wird. Die Kriterien sind
unverändert. Löst die Referenz 1000 eine Funktion in keinem Lauf, entfällt dort
der Vergleich der Mediane; das war in der Auswertung falsch umgesetzt.) Random läuft $13{,}6/c_\mu$ Iterationen (20 000, 68 000 und
135 000), damit die Regel bei jedem $n$ gleich viel Zeit zum Schrumpfen hat.
CMA-ES und Bibliothek bei $n=300$ kommen aus `../parameter_study/`, Stufe F2
(3 Seeds, $\lambda=21$, Bibliothek mit automatischem Intervall). Vorher prüfen,
dass Label, Seeds und Code-Stand passen. Iso läuft nicht gedreht, weil es
rotationsinvariant ist (U7, I4n).

*Ellipsoid bei $n=300$ fehlt absichtlich.* CMA-ES braucht dort 2,28 Mio.
Evaluierungen. Mit dem Faktor 4 von $n=100$ wären es für Iso rund 9 Mio., also das
ganze Budget, bei einem Rang über 100 und mehreren Stunden je Lauf. Das lohnt erst,
wenn I8 ein brauchbares Intervall liefert.

*Kriterien, vor den Läufen festgelegt (17.12.2026).*

1. **Größere Dimension:** bestanden, wenn Iso mit mindestens einer der
   Wartezeiten alle Läufe auf Bent-Cigar, Discus und Rotated Ellipsoid löst und
   auf Bent-Cigar und Discus höchstens 10 % mehr Evaluierungen braucht als CMA-ES.
   Rotated Ellipsoid und Ellipsoid: Verhältnis zu CMA-ES und zur Bibliothek
   berichten, ohne Schwelle. Im Piloten wuchs das Verhältnis zu CMA-ES auf dem
   Rotated Ellipsoid mit $n$ (bei $n=300$ rund 2,2 statt 1,2).
2. **Wartezeit:** Ein $\kappa$ gilt bei einem $n$ als gleichwertig zur festen 1000,
   wenn alle Läufe mit Ziel gelöst sind, der Median der Evaluierungen auf keiner
   gerechneten Funktion mehr als 20 % höher liegt und der Endrang auf Random im
   Median höchstens 6 ist. Verglichen werden immer nur die Seeds 0–2.
3. **Auswahl ohne erneutes Anpassen:** Das kleinste $\kappa$, das bei $n=100$ und
   200 gleichwertig ist, wird gewählt. Bei $n=300$ wird es nur noch bestätigt oder
   verworfen ($\kappa=0{,}10$ ist dort die feste 1000 selbst und gilt als
   bestätigt, wenn deren Läufe gelöst sind). Besteht es, wird $W=\kappa/c_\mu$ als
   neue Option vorgeschlagen; der Standard der Klasse ändert sich erst nach
   Zustimmung des Nutzers.
4. **H11:** widerlegt, wenn auch $\kappa=0{,}02$ bei allen $n$ gleichwertig ist.

Kosten (mittlerer Rang, Zeit pro Iteration) mitberichten, denn dort liegt der
Nutzen einer kürzeren Wartezeit.

*Start:* `run_iso.py I7 5`, Auswertung `analysis/analyze_I7_I8a.py`. Die CSV
enthält für jeden Lauf zusätzlich, wann die erste Richtung bestätigt war
(`first_confirmed`) und wann Rang 2 erreicht wurde (`first_rank2`).

*Aufwand* (grob, aus dem Piloten und I4n): rund 12–15 h Rechenzeit, davon etwa
die Hälfte für Ellipsoid bei $n=200$; auf dem Ryzen mit 5 Prozessen **etwa 3 h**.

**Stufe I8 (automatisches Update-Intervall).** Frage: Kann Iso die Kovarianz
seltener aktualisieren und so Rechenzeit sparen, ohne Evaluierungen zu verlieren?

*Was bekannt ist.*

- Die vorhandene Automatik setzt das Intervall auf
  $\lceil\sqrt{r/(n\,c_c)}\rceil$ `[code]`. Bei Rang 10 ergibt das 2, bei Rang 37
  und $n=100$ ergibt es 4.
- In übersprungenen Generationen fällt das Update ganz weg, die Schritte gehen
  verloren `[code]`. Deshalb kostet Intervall 2 auf Discus bei CMA-ES und
  Bibliothek das 1,7-Fache (`../parameter_study/BERICHT.md`, 4.5). Der Pilot
  zeigt bei Iso dasselbe: 151k statt 88k bei $n=100$, 405k statt 273k bei $n=200$.
- Der mögliche Gewinn ist bei hohem Rang groß. Gemessen bei $n=200$, Laptop, ein
  Prozess: Rang 10 0,54 → 0,40 ms, Rang 74 5,75 → 1,43 ms pro Iteration
  `[numerical]`.

Es gibt deshalb zwei Teile:

**I8a, vorhandene Automatik.** Iso wie in I4n mit `update_interval=None`, Seeds
0–2: $n=100$ auf Bent-Cigar, Discus, Rotated Ellipsoid und Ellipsoid, $n=200$ auf
den ersten drei. 21 Läufe, Vergleich mit I4n und I7 bei Intervall 1. Die
Rangregel zählt Updates, wartet hier also in Generationen gerechnet länger; das ist
bei der Deutung zu beachten. Vorhersage **H12** `[conjecture]`: mehr als 30 % mehr
Evaluierungen auf Discus, auf dem Ellipsoid trotzdem weniger Rechenzeit.

**I8b, sammelndes Intervall (neu zu bauen).** Nichts verwerfen, sondern die Schritte
der letzten $k$ Generationen aufheben und in *einem* Update verrechnen:

$$
C^+=\Big(\prod_{t=1}^{k}(1-d_t)\Big)C+\sum_{t=1}^{k}\Big(\prod_{s>t}(1-d_s)\Big)
\Big[c_1\,p_tp_t^\top+c_\mu\sum_i\tilde w_{t,i}\,y_{t,i}y_{t,i}^\top\Big].
$$

Das ist die Fassung von Hansen, der $C$ in jeder Generation aktualisiert und nur
die Zerlegung verzögert. Innerhalb eines Blocks werden alle Schritte aus demselben
$C$ gezogen, deshalb bleibt auch die Reskalierung der negativen Gewichte exakt.

- Umsetzung in `variants/make_dlr_iso.py` als Option `interval_mode`: `'skip'`
  (Standard, bitgleich wie bisher, U8) oder `'collect'`. Die Kandidaten für neue
  Richtungen kommen aus dem ganzen Block. Die Wartezeit zählt bei `'collect'` in
  Generationen.
- Neuer Test U14: Update gegen eine dichte Rechnung mit der Formel oben; bei
  $r=n$ stimmt ein ganzer Lauf mit einem dichten CMA-ES mit verzögerter Zerlegung
  überein; Intervall 1 bitgleich zu `'skip'`; Rotationsinvarianz wie U7; Zähler für
  Eigenwerte $\le0$ bleibt 0.
- Läufe: dieselben 21 wie I8a, dazu Ellipsoid bei $n=200$ (3 Seeds).
- **Kriterium, vor den Läufen festgelegt:** brauchbar, wenn alle Läufe gelöst
  sind, auf jeder Funktion höchstens 10 % mehr Evaluierungen nötig sind als bei
  Intervall 1 und die Rechenzeit auf dem Ellipsoid um mindestens 30 % sinkt.
- Nur wenn das erfüllt ist: Ellipsoid bei $n=300$ (zuerst 1 Seed, Aufwand vorher
  nennen).
- Falls nur die Evaluierungen das Kriterium verfehlen, ist das Intervall zu lang.
  Dann eine vorsichtigere Formel prüfen, z. B. die von Hansen,
  $k\le 1/(10\,n\,(c_1+c_\mu))$. Sie erlaubt 1, 2 und 2 für $n=100$, 200, 300.

*Aufwand:* I8a etwa 1 h Rechenzeit (auf dem Ryzen unter 30 min), I8b rund 2–4 h
Rechenzeit, dazu Umsetzung und Tests.

Laufzeiten innerhalb von I7 und I8 nur vergleichen, wenn Rechner und Prozesszahl
gleich sind.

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
4. I1 und I2 (Aufwand vorher schätzen). Bericht. (Seit 10.12.2026 Auftrag auf
   dem Ryzen; nicht anhalten oder ändern.)

   **4a.** Optionen aus 2.6 umsetzen, U8–U12 und U7 mit den neuen Optionen.
   Bericht. Wartet nicht auf I1/I2.

   **4b.** Stufe D (Abschnitt 4) auf dem Laptop: Aufwand schätzen, Okay
   abwarten, D1 und D2 rechnen. Bericht. Danach mit dem Nutzer entscheiden,
   mit welcher Konfiguration I3/I4 laufen. (Erledigt 14.12.2026.)

   **4c.** I5 auf dem Ryzen nach `AUFTRAG_RYZEN.md` (wann, entscheidet der
   Nutzer), dann auswerten. Bericht. (Erledigt 15.12.2026.)

   **4d.** Probierregel (2.7) im Generator, U13 (erledigt 14.12.2026).
   Danach Stufe I4n (Abschnitt 4) auf dem Ryzen, im Anschluss an I5:
   Konfiguration nach der Anleitung dort, rechnen, auswerten. Bericht.
   (Erledigt 15.12.2026.)

   **4e.** Stufe I6 (Abschnitt 4): Empfindlichkeit der Probierregel gegenüber
   Schwelle und Wartezeit. (Erledigt 16.12.2026.)

   **4f.** Stufen I7 (Dimension und Wartezeit) und I8a (vorhandene
   Intervall-Automatik) vorbereiten: Konfigurationen mit $n$ und passender
   Population in `study_iso.py` (`build_tasks` kennt bisher nur $n=100$),
   Spalte „bestätigte Richtungen“ im Trace von `run_iso.py`, Tests der
   Konfiguration, `analysis/analyze_I7_I8a.py`, kurzer Durchlauf in einen
   Testordner, `AUFTRAG_RYZEN.md`. (Erledigt 17.12.2026.)

   **4g.** I7 und I8a rechnen (Ryzen, nacheinander), auswerten, Bericht.

   **4h.** Sammelndes Intervall (I8b) bauen und mit U14 prüfen. Bericht, dann
   rechnen. Unabhängig von 4g, kann also parallel zum Ryzen-Lauf auf dem
   Laptop entstehen (nur Code und Unit-Tests, keine Läufe).
5. Adaptive Rangwahl (2.4), I3 und I4. Bericht. (I3 erledigt; I4 ersetzt
   durch I4n mit der Probierregel 2.7, Schritt 4d.)
6. `BERICHT_ISO.md`. (Neu gefasst 15.12.2026 mit I5 und I4n.)

## 6. Offen, nicht in diesem Plan entscheiden

Entschieden am 10.12.2026 (Nutzer): $\psi_0$ bei `selection='deviation'` ist immer
der Hintergrund (2.6); D1 enthält zusätzlich Ellipsoid mit Rang 50 und die
Auswahl `'kl'` (Abschnitt 4).

Entschieden am 14.12.2026 (Nutzer): nach Stufe D zuerst I5 (fester Rang mit
neuer Auswahl, Abschnitt 4); I4 zurückgestellt.

Offen:

- **Neue Rangregel für den adaptiven Rang** (vor I4, unverzichtbar;
  Stand 14.12.2026: Probierregel 2.7 eingebaut, Benchmark I4n offen). Nach
  D3/D4 kann keine Statistik auf einer einzelnen Generation neue Richtungen
  erkennen. Kandidaten: (A) Probierrichtung: eine Richtung mehr im Modell
  halten, sie über viele Generationen Abweichung sammeln lassen und über
  ihren Verbleib nach der gesammelten Abweichung entscheiden; Schwierigkeit:
  Drift ohne Struktur (D3, Random: Abweichung der gelernten Richtung wächst
  auf 3,4). (C) Gedächtnis außerhalb von $U$, z. B. ein langsam
  aktualisierter Kandidatenspeicher.
- Auswahl der Eigenpaare nach KL: jetzt Option `selection` in 2.6 a. Ob der
  K-Schritt kurze Richtungen findet: mit Form B ja (D1, Discus $r=10$,
  Überlapp mit $e_1$ 1,00), mit Form A nicht.
- Die Referenz $\psi_\text{alt}$ enthält gemittelte Masse früherer
  Kürzungen und kann zu hoch liegen. Beobachten; der $\psi$-Verlauf steht im
  Trace. Bei $r=n$ wird $\psi$ nicht nachgeführt (2.3, Schritt 6). Bleibt ein
  adaptiver Lauf länger bei $r=n$, ist $\psi_0$ danach veraltet.
- Theorie: Die Sätze von Ceruti et al. gelten für Rang-$r$-Matrizen. Verfolgt
  wird hier $C-\psi I$ mit zeitabhängigem $\psi$; die Ableitung enthält
  zusätzlich $-\dot\psi I$. Nicht in diesem Plan zu lösen.
- Preis der Invarianz messbar machen: Diagonale mit $\kappa\in[0,1]$ zum
  Mittelwert schrumpfen, oder $C = D(U\Lambda U^\top + \psi P_\perp)D$ mit
  gelerntem diagonalem $D$.
- Lernraten als Funktion des Rangs, Update-Intervall (bei Intervall $>1$
  gilt H1 auch für Iso nicht).
- `claude/dlr-cmaes-algorithmus.md`, Abschnitt 9, behauptet, der BUG-Schritt
  sei bei $r=n$ exakt das CMA-ES-Update. Nach U4 stimmt das nur, wenn $L$
  positiv semidefinit ist (H4). Die Datei liegt im claude.ai-Projekt, nicht
  im Repository; die Korrektur erledigt der Nutzer dort.
- Ob und wann `iso-variant` nach `parameter-study` gemergt wird.
