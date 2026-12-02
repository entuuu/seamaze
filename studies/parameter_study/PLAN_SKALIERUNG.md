# Plan: Skalierung über die Dimension (Stufe F)

Stand: 01.12.2026. Folgeplan zur Parameterstudie (`PLAN.md`, `BERICHT.md`)
und zur Kovarianzprüfung (`PLAN_KOVARIANZ.md`). Lies dieses Dokument ganz,
bevor du etwas startest. Die festen Regeln aus `PLAN.md`, Abschnitt 2,
gelten weiter (Bibliothek nicht ändern, Varianten nur in `variants/`,
Commits nur auf Wunsch und nur nach `origin`, nie zwei Studienläufe
gleichzeitig, vor Läufen über 1 h Umfang und Dauer nennen, nach jedem
Schritt berichten und auf Okay warten).

## 1. Ziel

Bei $n = 100$ ist DLR-CMA-ES nirgends schneller als CMA-ES. Die Frage ist,
ob der Niedrigrang-Ansatz bei größerem $n$ **Rechenzeit** spart und wie viel.

| Leitfrage | Erwartung `[code]` |
|---|---|
| F1: Wie wachsen die Kosten pro Iteration mit $n$ und $r$? Wo liegt der Break-even? | CMA-ES $\mathcal{O}(n^2)$ je Stichprobe plus $\mathcal{O}(n^3)$ Eigenzerlegung je Update; DLR $\mathcal{O}(n r)$ je Stichprobe plus $\mathcal{O}(n r^2)$ Update plus Rangwahl im Unterraum |
| F2: Wie viel schneller ist DLR **bis zum Ziel** bei $n = 300$, und bleibt der Rang dabei klein? | Vorteil nur, solange der adaptive Rang klein bleibt |
| F3: Wie groß ist der Vorteil bei $n = 1000$? | CMA-ES bis zum Ziel bei $n = 1000$ dauert Tage; deshalb DLR messen, CMA-ES hochrechnen |

**Nicht Ziel:** weniger Evaluierungen. DLR nutzt in seamaze dieselben
Lernraten wie CMA-ES (Faktor $(n/r)^\beta$ mit $\beta = 0$ in
`_get_learning_rates`) und kann deshalb höchstens gleich viele
Evaluierungen brauchen. Ob größere Lernraten ($\beta > 0$) Evaluierungen
sparen, ist eine eigene Frage (Schritt F4, nur nach Rückfrage).

## 2. Was schon bekannt ist

Zeit pro Iteration ohne Prüfroutine, Stufe K2 (dieser Laptop, i5-10210U,
4 Prozesse parallel, erste 5000 Iterationen, 3 Seeds) `[numerical]`:

| $n$ | CMA-ES (Intervall 1) | DLR Standard | Rang DLR | DLR / CMA-ES |
|---|---|---|---|---|
| 30 | 0,5–0,6 ms | 1,1–1,8 ms | 3–7 | 2–3× teurer |
| 300 | 43 ms | 3,7 ms | 1–2 | ~12× billiger |
| 600 | 252 ms | 3–5 ms | 1–2 | ~50–80× billiger |

Bei $n = 100$ (Stufe E, Seed 0, ein Prozess): CMA-ES 1,5 ms, DLR $r = 1$
0,6 ms, DLR voller Rang 3,1 ms, DLR Standard auf dem Ellipsoid 11,5 ms bei
Rang bis 66.

Vorsicht: In v0.0.12 (Pilot $n = 300$) wuchs der Rang auf dem Ellipsoid
auf 157, und DLR war mit 24 ms pro Iteration langsamer als CMA-ES mit 11 ms
`[numerical]`, alter Code. Ob das mit Bootstrap und Hysterese noch passiert,
ist die wichtigste offene Frage von F2.

Hochrechnung der Evaluierungen auf $n = 300$ aus $n = 30$ (K2) und
$n = 100$ (Stufe A), Exponent aus den beiden Punkten `[conjecture]`:

| Funktion | CMA-ES | DLR Standard |
|---|---|---|
| Sphere | ~0,04 Mio. | ~0,04 Mio. |
| Bent-Cigar | ~0,2–0,35 Mio. | wie CMA-ES |
| Discus | ~0,5–0,8 Mio. | wie CMA-ES |
| Ellipsoid | ~2,7 Mio. | ~5 Mio. (Rangwahl) |
| Rotated Ellipsoid | ~0,45 Mio. | ~3,4 Mio. |

Das Budget $3\cdot10^4 n = 9$ Mio. reicht für alle.

## 3. Schritte

### F0: Vorbereitung und Pilot (vor der Nacht, ~30 min)

1. In `study.py` Konfigurationen `stageF1_configs()`, `stageF2_configs()`,
   `stageF3_configs()` anlegen und in `STAGES` eintragen.
   - Bei $n \ne 100$ immer `lam=default_pop(n)` und für den vollen Rang
     `n=n` übergeben (`cma()` und `dlr()` nehmen sonst $\lambda = 17$ und
     $r = 100$).
   - `build_tasks(stage, n=...)` je $n$ aufrufen; der Schlüssel
     `label|function|n|seed` trennt die Dimensionen.
   - Für feste Iterationszahlen die Overrides aus Stufe K nutzen
     (`maximum_iterations`, `fitness_threshold`) statt neuer Parameter.
   - Verläufe (Rang, Intervall, Zeit) für **alle** Seeds von F2 und F3
     schreiben (`TRACE_SEEDS` je Stufe), sonst lässt sich die Rechenzeit
     nicht dem Rang zuordnen. Zusätzlich die Wandzeit seit Start in den
     Verlauf aufnehmen.
2. Pilot, sequenziell, ein Prozess:
   - CMA-ES und DLR Standard auf dem Ellipsoid bei $n = 300$ und 1000,
     je 200 Iterationen;
   - DLR Standard auf dem Ellipsoid bei $n = 300$, 20000 Iterationen, um zu
     sehen, ob und wann der Rang wächst.
3. Die Schätzungen in Abschnitt 5 mit den Pilotwerten neu rechnen und dem
   Nutzer die Nachtplanung bestätigen lassen.

### F1: Zeit pro Iteration über $n$ (sequenziell, ~30–45 min)

| Größe | Werte |
|---|---|
| $n$ | 100, 300, 1000, 3000 |
| Funktion | Sphere (Auswertung kostet fast nichts) |
| Konfigurationen | CMA-ES Intervall 1; CMA-ES Bibliotheks-Standardintervall; DLR fester Rang $r = 1, 5, 20, 50$ (automatisches Intervall); DLR voller Rang ($n \le 1000$); DLR Standard |
| Iterationen | 30 zum Aufwärmen, dann gemessen: 300; CMA-ES bei $n = 3000$ nur 10, bei $n = 1000$ 100 |
| Ablauf | **ein** Prozess, alle Konfigurationen nacheinander (numba nur einmal kompilieren), Rechner sonst unbelastet, BLAS 1 Thread |
| Seeds | 0 |

Messgröße: Median der Millisekunden pro Iteration über die gemessenen
Iterationen. DLR Standard auf der Sphere bleibt bei Rang ~1; der Abstand zu
$r = 1$ zeigt die Grundkosten der Rangwahl.

Umfang etwa 30 Messläufe. Die Dauer bestimmen CMA-ES bei $n = 1000$
(~1 s pro Iteration) und $n = 3000$ (~10–20 s pro Iteration)
`[conjecture]`.

### F2: Zeit bis zum Ziel bei $n = 300$ (parallel, ~3–5 h)

| Größe | Werte |
|---|---|
| $n$ | 300, $\lambda = 21$, $\sigma_0 = 0{,}3\times$ Breite, Budget 9 Mio. |
| Funktionen | Sphere, Bent-Cigar, Discus, Ellipsoid, Rotated Ellipsoid |
| Konfigurationen | CMA-ES Intervall 1; DLR Standard; DLR $r = 1$ (Sphere, Bent-Cigar, Discus, Ellipsoid) |
| Seeds | 0–2 |
| Prozesse | 4 (Laptop) |

Umfang: 5 + 5 + 4 Konfigurationen × 3 Seeds = **42 Läufe**.

Rosenbrock und Rastrigin fehlen absichtlich: Rosenbrock hängt am
Startpunkt und läuft im lokalen Minimum bis zum Budget, Rastrigin erreicht
das Ziel nie. Beides misst Stagnation, nicht Skalierung.

Messgrößen: Evaluierungen, Erfolge, Wandzeit bis zum Ziel, mittlerer und
maximaler Rang, Rangverlauf. CMA-ES und DLR laufen unter derselben
Parallellast; die Zeitverhältnisse sind deshalb vergleichbar, die
absoluten Zeiten nur grob.

### F3: $n = 1000$ (parallel zu F2, ~1–3 h)

| Lauf | Zweck |
|---|---|
| DLR Standard bis zum Ziel: Sphere, Bent-Cigar, Discus, Seed 0 und 1 | Zeit und Rangverlauf bei großem $n$ |
| CMA-ES Intervall 1 bis zum Ziel: Sphere, Seed 0 | Kontrolle der Hochrechnung (~5000 Iterationen × ~1 s ≈ 1,5 h) |

Die Zeit von CMA-ES auf Bent-Cigar und Discus bei $n = 1000$ wird
hochgerechnet: Evaluierungen wie DLR (auf diesen Funktionen bei $n = 100$
und 300 gleich, F2 prüft das) × Zeit pro Iteration aus F1. Im Bericht als
Hochrechnung kennzeichnen `[conjecture]`. Der Sphere-Lauf zeigt, wie gut
die Hochrechnung trifft.

### F4 (nur nach Rückfrage): größere Lernraten für DLR

Variante `variants/dlr_variant_beta.py` mit $\beta > 0$ in
`_get_learning_rates`, erzeugt durch ein `make_*.py`. Vorher prüfen, dass
die skalierten Lernraten unter 1 bleiben ($c_1 + c_\mu \le 1$, $c_c \le 1$),
sonst kappen. Nicht Teil der Nacht.

## 4. Auswertung (`analysis/analyze_F.py`)

1. **Kosten pro Iteration über $n$** (F1), log-log, eine Linie je
   Konfiguration; Steigung je Linie aus einer Geraden über die Punkte
   $n \ge 300$; Break-even-$n$ zwischen CMA-ES und DLR je Rang.
2. **Zeit bis zum Ziel bei $n = 300$** (F2): je Funktion Wandzeit und
   Evaluierungen, DLR Standard / CMA-ES und $r = 1$ / CMA-ES; dazu der
   Rangverlauf von DLR Standard mit der Zeit pro Iteration.
3. **Gesamtzeit über die Kosten einer Auswertung:**
   $T(t_f) = E \cdot t_f + I \cdot t_{\mathrm{alg}}$ mit $E$
   Evaluierungen, $I$ Iterationen, $t_{\mathrm{alg}}$ Zeit pro Iteration.
   Je Funktion zeigt das, ab welchen Kosten einer Auswertung $t_f$ der
   Vorteil von DLR verschwindet.
4. **$n = 1000$** (F3): gemessene DLR-Zeiten, hochgerechnete CMA-ES-Zeiten,
   Kontrolle am Sphere-Lauf.
5. Bericht: neuer Abschnitt in `BERICHT.md` mit Kennzeichnung
   `[numerical]`/`[conjecture]`.

Mögliche Befunde:

| Beobachtung | Bedeutung |
|---|---|
| DLR bei $n = 300$ bis zum Ziel deutlich schneller, Rang bleibt klein | Spareffekt des Niedrigrangs bestätigt, (a) als Vorteil |
| Auf dem Ellipsoid wächst der Rang, DLR verliert den Vorteil | die Rangwahl frisst den Spareffekt, (b) |
| $r = 1$ schnell, Standard langsam | wie bei $n = 100$: Rangwahl ist der Engpass, (b) |
| Rotated Ellipsoid: DLR braucht viel mehr Evaluierungen, aber jede ist billig | Abwägung hängt an $t_f$ (Plot 3) |

## 5. Nachtplanung (ca. 21:00–07:00)

Die Schätzung unten gilt für den Laptop (i5-10210U, 4 Prozesse, K2-Zeiten).
**Stufe F läuft auf dem anderen Rechner** (Ryzen 5 2600, 6 Kerne,
5 Prozesse laut `PLAN.md`, Regel 5). Dort sind die Zeiten pro Iteration
andere; in F0 neu messen und die Tabelle anpassen, `run_night_F.py` mit
5 Prozessen starten. Die Größenordnung sollte eher günstiger sein
`[conjecture]`.

Schätzung mit den K2-Zeiten (4 Prozesse) und der Hochrechnung aus
Abschnitt 2 `[conjecture]`:

| Teil | Rechenzeit (CPU) | Wandzeit |
|---|---|---|
| F1 (sequenziell, zuerst) | – | 0,5–0,75 h |
| F2 CMA-ES (15 Läufe) | ~7,5 h (Ellipsoid allein ~1,5 h je Lauf) | |
| F2 DLR Standard (15) | ~2–6 h (hängt am Rang auf dem Ellipsoid) | |
| F2 DLR $r = 1$ (12) | ~0,5 h | |
| F3 (5 Läufe) | ~2–4 h | |
| F2 + F3 mit 4 Prozessen | ~12–18 h | **~3,5–5 h** |
| **Summe** | | **~4–6 h** |

Ergebnis: **passt in eine Nacht**, mit Reserve etwa Faktor 1,7. Die Läufe
werden nach erwarteter Dauer sortiert gestartet (Ellipsoid bei CMA-ES und
DLR zuerst), damit die längsten nicht am Ende allein laufen.

Wenn der Pilot (F0) deutlich höhere Zeiten zeigt, in dieser Reihenfolge
kürzen: F3-Kontrolllauf CMA-ES Sphere streichen → F2 auf Seeds 0–1 → DLR
$r = 1$ nur Ellipsoid.

Ein Befehl für die ganze Nacht: `run_night_F.py` startet F1 sequenziell und
danach F2 und F3 gemeinsam in einem Pool mit 4 Prozessen. Jede Stufe
schreibt ihre CSV fortlaufend und ist wie bisher fortsetzbar. Log nach
`results/logs/F_night.log`.

## 6. Fallstricke

- **Laptop:** Netzteil anschließen, Deckel offen lassen oder Zuklappen auf
  „Nichts unternehmen" stellen. `run_study.py` verhindert den Ruhezustand,
  nicht aber das Zuklappen. Keine anderen Programme laufen lassen, sonst
  sind die F1-Zeiten wertlos.
- **Thermische Drosselung:** Der i5-10210U taktet unter Dauerlast herunter.
  F1 deshalb zuerst und mit kaltem Rechner; dieselbe Messung von CMA-ES
  $n = 300$ am Ende der Nacht wiederholen, um die Drift zu sehen.
- **Speicher (7,8 GB):** $n = 3000$ nur in F1 und nur sequenziell
  (eine $3000\times3000$-Matrix sind 72 MB, die Eigenzerlegung braucht
  mehrere davon).
- **numba-Kompilierung:** In F1 alles in einem Prozess, die ersten 30
  Iterationen jedes Laufs nicht messen.
- **BLAS-Threads:** wie bisher 1 Thread je Prozess. Mit mehr Threads wäre
  CMA-ES bei großem $n$ schneller; das im Bericht erwähnen.
- **CMA-ES mit Intervall 1** zerlegt $C$ in jeder Iteration neu
  ($\mathcal{O}(n^3)$). Hansens CMA-ES aktualisiert $C$ jede Generation und
  zerlegt seltener; in seamaze geht das nicht, ein größeres Intervall lässt
  das ganze Update weg. Darum misst F1 auch das Standardintervall. Der
  Vorteil von DLR gegenüber Intervall 1 ist also eine obere Schranke.
- Rohdaten nach `csv_data/results/F*/` (git-ignoriert), Tabellen und
  Plots nach `results/F/`.

## 7. Durchführung (02.12.2026, Ryzen 5 2600)

- **F0:** Konfigurationen in `study.py` (`stageF0_configs` bis
  `stageF3_configs`, `F_DIMS`, `build_tasks_dims`), Runner
  `run_night_F.py` (`pilot`, `plan`, `night`). Pilot sequenziell, 94 s
  `[numerical]`, ms pro Iteration auf dem Ellipsoid:

  | | $n = 300$ | $n = 1000$ |
  |---|---|---|
  | CMA-ES, Intervall 1 | 14,3 | 349 |
  | DLR Standard | 0,98 | 2,05 |

  DLR Standard bei $n = 300$ über 20 000 Iterationen: Rang höchstens 6.
  Neue Schätzung 0,9–2,0 h statt 4–6 h, keine Kürzung nötig.
- **Abweichungen vom Plan:**
  - F1 wertet den Mittelwert der ms pro Iteration aus, nicht den Median.
    Der Median übersieht beim Standardintervall die Iterationen mit
    Zerlegung.
  - CMA-ES mit Standardintervall misst ganze Intervalle: 306, 112 und 56
    statt 300, 100 und 10 Iterationen.
  - F3 hat 7 Läufe, wie in Abschnitt 3 beschrieben; die Tabelle in
    Abschnitt 5 nennt 5.
- **Nacht:** `run_night_F.py night 5`, 08:13–09:21, 68 min. Davon F1 499 s,
  F2+F3 3575 s, Drift-Wiederholung 5 s (0,98× des Anfangswerts). Alle 80
  Läufe ohne Fehler, alle Läufe mit Ziel erfolgreich.
- **Auswertung:** `analysis/analyze_F.py`, Ergebnisse in `BERICHT.md`,
  Abschnitt 4.6.
