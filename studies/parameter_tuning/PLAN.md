# Plan: systematische Wahl der DLR-Parameter (Stufe T)

Stand: 10.12.2026 (T0 bis T3 fertig, siehe Abschnitt 0; Ergebnisse
zusammengefasst in `BERICHT.md`). Folgeplan zur Parameterstudie
(`../parameter_study/PLAN.md`, `BERICHT.md`) und zur Lernratenstudie
(`../learning_rate_study/PLAN.md`, `BERICHT.md`). Lies dieses Dokument
ganz, bevor du etwas startest. Die festen Regeln aus
`../parameter_study/PLAN.md`, Abschnitt 2, gelten weiter:
- Bibliothek nicht ändern, Varianten nur als erzeugte Kopien.
- Commits nur auf Wunsch und nur nach `origin`.
- Nie zwei Studienläufe gleichzeitig; jede Stufe läuft auf genau einem
  Rechner.
- Vor Läufen über 1 h Umfang und Dauer nennen.
- Nach jedem Schritt berichten und auf Okay warten.
- Bezug ist CMA-ES mit korrigiertem Pfad (Bibliotheks-`CMAES` seit
  `ec782a1`), Intervall 1.

## 0. Stand und Weiterarbeit auf dem Laptop (10.12.2026)

Dieser Abschnitt reicht zum Wiedereinstieg. Details zu jeder Stufe stehen
in Abschnitt 10. Die Läufe sind abgeschlossen; T3e bis T3h kamen nach der
Bewertung dazu und stehen nicht im ursprünglichen Plan.

### 0.1 Wo die Studie steht

| Stufe | Stand | Ergebnis `[numerical]` |
|---|---|---|
| T0, T1, T1b | fertig | Wirksam sind die vier Lernratenfaktoren und $\kappa$; grenzwertig Hysterese ab, Quantil, Toleranz |
| T2 (Racing) | fertig | Wahl $W$, geometrisches Mittel $q = 0{,}65$ (Standard 1,60) |
| T2b (Nachprüfung) | fertig | keine Stufe besser als Faktor 1,15, $W$ bleibt |
| **T3 (Bewertung)** | fertig | $W$ hält auf neuen Seeds, bei $n = 300$ und auf neuen Funktionen; bei $\lambda = 68$ scheitert es auf Rosenbrock (0/10), Ursache sind absolute Schranken im Code (T3f); mit Reskalierung 10/10 (T3g). Kaum besser als $f = 16$ aus L1 (Abschnitt 10) |
| T4 | nur nach Rückfrage | – |
| T5, T6, T7 (Ergänzung) | fertig | $\lambda$, schnellere Varianzen, $c_1/c_\mu$ und $c_c$ ändern die Wahl nicht; Toleranz 0,1 spart Rechenzeit (Abschnitt 10) |

**Die Wahl $W$:** $f_u = f_{1u} = f_{\mu u} = 16$, $g = g_1 = g_\mu = 1$,
$\kappa = 0$ (Update in jeder Generation), Quantil 0,95, alles andere
Standard. Im Code: `t2_point(**T2B_WINNER)` in `study_tune.py`.

Was man über $W$ wissen muss:
- Die Zahlen aus T2 und T2b sind Tuning-Zahlen (Seeds ab 100, Budget
  $10^4 n$). Berichtet werden die aus T3 (Abschnitte 8 und 10).
- $W$ gilt nur für $\lambda$ nahe dem Standard: bei $\lambda = 34$ noch 6/6
  auf Rosenbrock (T2b), bei $\lambda = 68$ 0/10 (T3b).
- $f_u = 16$ und $g = 1$ liegen am Rand des Rasters.
- $\kappa = 0$ und $\kappa = 0{,}5$ sind nur gleich, solange der Rang klein
  bleibt (T2: $\le 13$ bei $n = 100$). Bei $n = 300$ hatte $f = 16$ auf dem
  Ellipsoid Rang 18–30 und Intervall 2,5–3 (L2); dort unterscheiden sie
  sich vermutlich `[conjecture]`.
- Auf dem Rotated Ellipsoid bringt $W$ kaum etwas ($q = 4{,}95$ gegen
  5,40). Das war zu erwarten, Ursache (a).

### 0.2 Auf dem Laptop einrichten

```
git fetch origin
git switch parameter-study
git pull --ff-only origin parameter-study
git remote -v          # upstream muss bei push "no_push" zeigen
cd studies\parameter_tuning
..\..\.venv\Scripts\python.exe run_tune.py idcheck    # 1-2 min, IDCHECK OK
```

- Arbeitsbranch der Tuning-Studie ist `parameter-study`. Auf `iso-variant`
  fehlt alles ab T1b, auch der nötige Schalter `_rng_offset` in
  `../parameter_study/study.py`.
- `PYTHONPATH` ist nur nötig, wenn man in einem zweiten Worktree arbeitet
  (auf dem Ryzen: `seamaze_ps`). Sonst nimmt Python die Bibliothek aus dem
  Hauptordner.
- Der Laptop rechnet mit 4 Prozessen, der Ryzen mit 5.
- `.claude/CLAUDE.md` liegt nicht in git. Die Kopie auf dem Laptop kann
  veraltet sein; für die Tuning-Studie gilt dieser Plan.

**Zahlen vom Ryzen dürfen weiterverwendet werden** `[numerical]`: Sechs
Läufe DLR Standard (Seed 100, alle sechs Funktionen) gibt es von beiden
Rechnern (T0p Laptop, T1 Ryzen); Evaluierungen und Endwert sind exakt
gleich. Bei vollem Rang gilt das nicht: Der `idcheck` endet dort nach 1445
(Laptop) bzw. 1456 (Ryzen) Iterationen. Für CMA-ES ist es nicht geprüft.
Evaluierungen also vergleichen, Wandzeiten nie mischen.

### 0.3 T3: Aufbau (gerechnet am 10.12.2026, Ryzen)

Ergebnis in Abschnitt 10, Ursache des Scheiterns bei $\lambda = 68$ in T3f.
Alles Weitere nur nach OK des Nutzers. Fünf
Konfigurationen: $W$, DLR Standard, DLR $f = 16$ (L1), CMA-ES $f = 1$,
CMA-ES $f = 4$. Budget $3\cdot10^4 n$ (`tune(..., budget_factor=None)`).

| Teil | neu zu rechnen | Läufe | schon vorhanden |
|---|---|---|---|
| T3a, $n = 100$ | $W$ (mit Rastrigin) | 40 | Standard, CMA-ES: A; $f = 16$, CMA-ES $f = 4$: L1 (ohne Rastrigin) |
| T3b, $\lambda = 68$ | $W$, $f = 16$, CMA-ES $f = 4$ | 105 | Standard, CMA-ES: B |
| T3c, $n = 300$ | $W$ auf vier Funktionen (12); $f = 16$ und CMA-ES $f = 4$ auf dem Rotated Ellipsoid (6) | 18 | Standard, CMA-ES: F2; $f = 16$, CMA-ES $f = 4$: L2 (Sphere, Discus, Ellipsoid) |
| T3d, Hold-out | alle fünf | 50 | – |
| Summe | | 213 | |

Dauer auf dem Ryzen: 27 min mit 5 Prozessen.

**Start** (PowerShell, aus `studies\parameter_tuning`; Laptop: 4 statt 5):
```
foreach ($s in 'T3a','T3b','T3c','T3d') { cmd /c "..\..\.venv\Scripts\python.exe run_tune.py $s 5 > results\logs\$s.log 2>&1" }
..\..\.venv\Scripts\python.exe analysis\analyze_T3.py
```
Auf dem Ryzen im Worktree `seamaze_ps` liegt kein `.venv`: dort den
Interpreter aus `seamaze\.venv` nehmen und `PYTHONPATH` auf den Worktree
setzen. Alle Teile auf demselben Rechner. Abbruch: derselbe Befehl setzt
fort, das Log wird dabei überschrieben.

**Wo die vorhandenen Läufe liegen:**
- A, B, F2: `../parameter_study/csv_data/results/<Stufe>/<Stufe>.csv` (in
  git).
- L1, L2: Die CSVs sind git-ignoriert und liegen nur auf dem Ryzen. Alle
  nötigen Werte (`evals`, `ok`, mittlerer Rang `r`, je Seed) stehen aber
  in `../learning_rate_study/results/logs/L1.log` und `L2.log` (in git).
  `analyze_T3.py` liest sie von dort.

**Gebaut und geprüft** `[numerical]`:
- `study_tune.py`: Stufen `T3a` (40), `T3b` (105), `T3c` (18), `T3d` (50),
  je Stufe ein $n$. DLR $f = 16$ und CMA-ES $f = 4$ tragen die Labels aus
  L1/L2 (über `study_lr.lr`, das auch den Löser `cma_lr` registriert).
- Vier wiederholte Läufe aus L1 ($f = 16$ und CMA-ES $f = 4$, Sphere und
  Discus, Seed 0): Evaluierungen und Endwert wie im Log. Labels von T1,
  T1b, T2b unverändert.
- `analysis/analyze_T3.py` steht vor den Läufen fest und ist mit
  Platzhalterdaten getestet. Die Modellzeit nutzt F1 (Intervall
  automatisch); für $W$ ist sie deshalb eine untere Grenze, für
  $\lambda = 68$ gibt es keine. Nach den Läufen nur Bildtitel,
  Beschriftung und Achsenstriche geändert, keine Regel.

### 0.4 Entscheidungen vor T3 (10.12.2026, Nutzer)

T3 läuft ohne Zusätze:
1. **Kein Rosenbrock bei $n = 300$.** Er fehlt in F2 und L2; 15 Läufe bis
   zu $9\cdot10^6$ Evaluierungen wären zu teuer.
2. **Keine Toleranz 0,1 oder 0,3.** T2b sah dort das gleiche Mittel wie
   $W$ bei kleinerem Rang, aber nur mit 3 Seeds; bleibt offen.
3. **Bei $n = 300$ nur $\kappa = 0$.**

## 1. Ziel

Viele Konstanten von DLR-CMA-ES sind von Hand gesetzt: die
Energietoleranz $10^{-2}$, Bootstrap 32 / 0,95, die Hysterese 5 / 2, die
Intervallregel, und in der Lernratenstudie die Faktoren $f = 16$ und
$f_d = 64$. Die bisherigen Stufen haben immer **einen** Parameter um den
Standard variiert (A–E, L0–L5). Das zeigt Effekte, aber keine
Wechselwirkungen, und es liefert keine begründete gemeinsame Einstellung.
Ausdrücklich war bisher „kein Tuning“ das Ziel.

Diese Studie stellt zwei Fragen, in dieser Reihenfolge:

| Leitfrage | Erwartung `[conjecture]` |
|---|---|
| **Q1 (Screening):** Welche Konstanten verändern das Ergebnis überhaupt, allein oder im Zusammenspiel? | Lernraten und Toleranz dominieren. Nach L4 wirkt auf separablen Funktionen vor allem $c_\mu$ der Varianzen, auf dem Rotated Ellipsoid $c_1$ der Struktur. Bootstrap-Größe ist fast egal (nur Rauschen der Schwelle). Hysterese wirkt mäßig, vor allem auf den Rang beim Ellipsoid. Starke Wechselwirkung $f \times$ Toleranz, weil großes $f$ den Rang klein hält (L, 2.2). Toleranz und Quantil wirken beide auf dieselbe Schwelle. |
| **Q2 (Kalibrierung):** Gibt es eine Einstellung, die auf allen Funktionen gut ist? Welche ist es, und was kostet die Robustheit gegenüber dem besten Wert je Funktion? | offen. Stufe D: Keine Toleranz passt für Ellipsoid und Rotated Ellipsoid zugleich. Mit großem $f$ bleibt der Rang klein; vielleicht löst sich der Konflikt dann. L5: $f_d$ hilft nur auf separablen Funktionen. |

**Zulässiges Ergebnis** ist auch: „Es gibt keine gemeinsame gute
Einstellung, die Regel selbst muss sich ändern.“ Das ist dann eine Aussage
der Kategorie (b) mit Zahlen, nicht ein Mangel der Studie.

**Nicht Ziel:**
- $\lambda$ und $\sigma_0$: Das sind allgemeine CMA-ES-Größen, Ursache (c),
  schon in B und C untersucht. $\lambda$ dient in T3 nur als Prüfachse.
- $c_c$, $c_\sigma$, $d_\sigma$, $c_m$: nicht DLR-spezifisch.
- Rang-Exponent $\beta$: L3 zeigt, dass $(n/r)^\beta$ nicht besser ist als
  ein konstantes $f$ und bei $\beta = 1$ instabil wird.

## 2. Was schon bekannt ist

Alle Werte `[numerical]` bei $n = 100$, $\lambda = 17$, Quelle in Klammern.

| Konstante | Standard | bekannter Effekt |
|---|---|---|
| Energietoleranz | $10^{-2}$ | Ellipsoid will $\ge 0{,}1$, Rotated Ellipsoid $10^{-3}$; mittlerer Rang 39,6 → 1,9 von $10^{-3}$ bis 0,3 (PS, D) |
| Bootstrap-Größe, -Quantil | 32, 0,95 | nie variiert; bei Zufallsselektion steigt der Rang trotzdem auf 2–4 (PS, K2) |
| Hysterese auf / ab | 5 / 2 | nie variiert |
| Intervallregel | $\lceil\sqrt{r/(n\,c_{\rm cov})}\rceil$ | kostet auf dem Ellipsoid 1,70× gegenüber Intervall 1 (PS, E) |
| Faktor $f$ auf $c_1$, $c_\mu$ | 1 | $f = 16$: Discus, Ellipsoid 0,17–0,21× bei $r = 1$; Rotated Ellipsoid kaum (LR, L1). Grenze bei $n = 100$ zwischen 16 und 32, aber nur Rotated Ellipsoid, ein Seed (LR, L0) |
| Faktor $f_d$ nur auf den Varianzen | 1 | $f_d = 64$ auf separablen Funktionen am besten, auf Rotated Ellipsoid und Rosenbrock instabil (LR, L5) |
| Grenze von $f$ über $n$ | – | bei $n = 300$ bis 256 stabil (LR, L2) |

PS = `../parameter_study/BERICHT.md`, LR = `../learning_rate_study/BERICHT.md`.

Die Grenze von $f$ hängt also stark von $n$ ab. Ein bei $n = 100$
gefundener Wert ist deshalb nicht übertragbar; T4 prüft das.

## 3. Parameterraum

Alle Konstanten, die bisher von Hand gesetzt sind, mit Ort im Code
(`seamaze/optimizers/_dlrcmaes.py`, Stand `ec782a1`) und vorgeschlagenem
Bereich für das Screening:

| Nr. | Parameter | Ort | Standard | Bereich T1 | Skala |
|---|---|---|---|---|---|
| 1 | $f_{1u}$: Faktor auf $c_1$ im Low-Rank-Teil | Variante `lrsplit` (`lr_one_u`) | 1 | 1, 2,5, 6,3, 16 | log |
| 2 | $f_{\mu u}$: Faktor auf $c_\mu$ im Low-Rank-Teil | Variante `lrsplit` (`lr_mu_u`) | 1 | 1, 2,5, 6,3, 16 | log |
| 3 | $g_1$: Zusatzfaktor auf $c_1$ der Varianzen, $f_{1d} = \min(g_1 f_{1u},\ 64)$ | Variante `lrsplit` (`lr_one_d`) | 1 | 1, 2,5, 6,3, 16 | log |
| 4 | $g_\mu$: Zusatzfaktor auf $c_\mu$ der Varianzen, $f_{\mu d} = \min(g_\mu f_{\mu u},\ 64)$ | Variante `lrsplit` (`lr_mu_d`) | 1 | 1, 2,5, 6,3, 16 | log |
| 5 | Energietoleranz | Argument `low_rank_energy_tolerance` | $10^{-2}$ | $10^{-3}$, $7\cdot10^{-3}$, $4\cdot10^{-2}$, 0,3 | log |
| 6 | Bootstrap-Quantil | Argument `low_rank_bootstrap_quantile` | 0,95 | 0,5, 0,75, 0,9, 0,99 | linear |
| 7 | Bootstrap-Größe | Argument `low_rank_bootstrap_size` | 32 | 8, 16, 32, 64 (nach T0) | Stufen |
| 8 | Hysterese aufwärts | hart codiert, `required_persistence_up` (l. 1626) | 5 | 1, 4, 7, 10 | ganzzahlig |
| 9 | Hysterese abwärts | hart codiert, `required_persistence_down` (l. 1627) | 2 | 1, 4, 7, 10 | ganzzahlig |
| 10 | $\kappa$: Faktor der Intervallregel, $\max(1, \lceil\kappa\sqrt{r/(n\,c_{\rm cov})}\rceil)$ | hart codiert, `_get_update_interval` (l. 403) | 1 | 0 (= Intervall 1), 0,5, 1, 2 | Stufen |
| D | Dummy: wird an den Löser nicht übergeben | – | – | 4 Stufen | – |

Jeder Parameter hat für Morris genau 4 Stufen (Spalte „Bereich T1“). Bei
den log-Parametern sind sie gleichabständig auf der log-Skala.

**Grenzen des Raums.** Bekannt instabil bei $n = 100$ sind $f = 32$ auf
dem Rotated Ellipsoid (LR, L0) und $f_d \ge 64$ allein auf Rotated
Ellipsoid und Rosenbrock (LR, L5). Ohne Grenze lägen viele Morris-Punkte
dort; die Strafwerte würden $\mu^\ast$ und $\sigma$ beherrschen, und das
Screening mäße nur die bekannte Stabilitätsgrenze. Deshalb sind die
Faktoren des Low-Rank-Teils höchstens 16, die der Varianzen höchstens 64.
Ob es an diesen Grenzen schon kippt, zeigt die Erfolgsquote, die T1
getrennt ausgibt (Abschnitt 6, T1).

$c_1$ und $c_\mu$ sind getrennt (Entscheidung 08.12.2026), weil L4 zeigt,
dass sie auf verschiedenen Funktionen wirken: $c_\mu$ der Varianzen auf
Discus und Ellipsoid, $c_1$ auf dem Rotated Ellipsoid.

Warum $g$ statt $f_d$ direkt: L4 zeigt, dass schnelle Struktur bei
langsamen Varianzen auf dem Ellipsoid abstürzt. Mit $f_d = g\,f_u$ und
$g \ge 1$ (je für $c_1$ und $c_\mu$) liegt dieser Bereich außerhalb des
Raums. $g_1 = g_\mu = 1$ und $f_{1u} = f_{\mu u}$ ist ein einheitlicher
Faktor wie in L1.

**Dummy D:** Er misst den Rauschboden. Seine $\mu^\ast$ und $\sigma$
entstehen nur aus Seed-Streuung. Ein Parameter gilt in T1 nur dann als
wirksam bzw. wechselwirkend, wenn er deutlich über dem Dummy liegt.
**Korrektur (09.12.2026):** In T1 erreichte der Dummy den Löser nicht.
Bei festen Seeds wiederholte ein Dummy-Schritt bitweise dieselben Läufe,
sein Effekt war exakt 0. Seit T1b versetzt die Stufe D die RNG-Seeds des
Lösers um $1000\,D$; der Startpunkt bleibt. Ein Dummy-Schritt misst so
nur die Streuung des Zufallsstroms (Abschnitt 10, T1b).

**Nicht im Raum** (bewusst fest): Startrang 1, Rangschritt ±1 je Update,
`low_rank_max_dimension`. Der Rangschritt ist eine strukturelle Regel,
keine Zahl; er kommt nur in Frage, wenn T1 die Hysterese als wichtig
zeigt.

## 4. Variante

`variants/make_dlr_tune.py` erzeugt `variants/dlr_variant_tune.py`. Vorbild
ist `../learning_rate_study/variants/make_dlr_lrsplit.py`: Textersetzungen
mit `assert count == 1`, Bibliothek unverändert. Am einfachsten setzt die
neue Variante auf den Patches von `lrsplit` auf (dieselbe Liste plus
weitere Ersetzungen), damit die Lernraten exakt wie in L4/L5 wirken.

Zusätzliche Konstruktor-Argumente, jeweils mit Bibliotheksstandard:
- `persist_up=5`, `persist_down=2`: werden durch `njit`-Signatur und
  `_adaptive_bug_step` als zwei `i8`-Argumente durchgereicht (dort, wo
  heute die Konstanten stehen).
- `interval_kappa=1.0`: `_get_update_interval` gibt
  `max(1, ceil(kappa * sqrt(...)))` zurück; `kappa = 0` heißt Intervall 1.
  Nur aktiv, wenn `update_interval=None`.

**Identitätsprüfung** (T0):
- Mit allen Standardwerten bitweise gleich wie die Bibliothek: DLR Standard
  und DLR voller Rang, Rotated Ellipsoid, $n = 30$, Seed 3. Vergleich von
  `iterations`, `f_best`, `final_rank`, `mean_rank`.
- Mit allen vier Lernratenfaktoren 16 bitweise gleich wie
  `dlr_variant_lr.py` mit `lr_factor=16`.
- Mit L4-Einstellungen (z. B. nur `lr_mu_d=16`) bitweise gleich wie
  `dlr_variant_lrsplit.py`.
- `interval_kappa=0` bitweise gleich wie `update_interval=1`.

## 5. Zielgröße

Die Zielgröße wird festgelegt, **bevor** gerechnet wird. Danach wird sie
nicht mehr geändert.

**Pro Funktion und Konfiguration:**
$$\mathrm{ERT} = \frac{\text{Summe der Evaluierungen aller Läufe}}{\text{Zahl der Erfolge}}$$
mit Erfolg = $f < 10^{-8}$ (wie A–F, L). Fehlläufe zählen mit ihrem
ganzen Verbrauch. Ohne Erfolg: ERT $:= 2\,N\cdot$Budget (als ob ein halber
Erfolg), in Tabellen markiert.

**Pro Funktion normiert:** $q = \mathrm{ERT}_{\rm DLR} / \mathrm{ERT}_{\rm CMA}$
mit CMA-ES korrigiert, Intervall 1, $f = 1$, auf denselben Seeds.

**Über Funktionen** (festgelegt 08.12.2026):
- **Hauptgröße:** geometrisches Mittel von $q$ über die sechs
  Trainingsfunktionen.
- **Nebenbedingung „keine Verschlechterung“:** Auf keiner Funktion darf
  eine Einstellung schlechter sein als DLR Standard der Bibliothek auf
  denselben Seeds, mit den Effektschwellen der Parameterstudie: ERT
  höchstens 1,15× (Rosenbrock 1,3×), und $k/N$ nicht kleiner. Wer sie
  verletzt, kommt nicht in Frage, egal wie gut das Mittel ist.
- **Warum nicht eine Schranke gegen CMA-ES** (z. B. $q \le 1{,}5$): Der
  Rotated Ellipsoid liegt bei 5,8× CMA-ES, und L zeigt, dass Lernraten
  das kaum ändern (Ursache (a)). Eine solche Schranke wäre unerfüllbar
  und würde nur messen, was schon bekannt ist.
- Daneben immer berichtet: schlechtestes $q$ und $k/N$ je Funktion.

**Rechenkosten** sind eine zweite Achse, kein Teil der Hauptgröße:
- Mittlerer Rang je Lauf (aus dem Verlauf bzw. `mean_rank`).
- Modellzeit aus den F1-Kosten pro Iteration bei $n = 100$
  (`../parameter_study/results/F/F_table.txt`, Interpolation über $r$)
  mal Iterationen.
- Wandzeit wird mitgeschrieben, aber nicht verglichen: Unter
  Parallellast ist sie nicht vergleichbar (PS, 4.6).
- Ergebnis für T2/T3 ist deshalb eine Pareto-Front Evaluierungen gegen
  Modellzeit, nicht eine Zahl.

**Rastrigin** erreicht das Ziel nie. Er ist nicht in der Hauptgröße,
sondern wird in T3 mit dem Median des Endwerts als Kontrolle mitgerechnet.

## 6. Ablauf

Gemeinsame Einstellungen wie Stufe A (`../parameter_study/PLAN.md`, §3):
$n = 100$, $\lambda = 17$, Ziel $10^{-8}$, $\sigma_0 = 0{,}3\times$ Breite,
`tolerance=0`, `sigma_threshold=1e-14`.

**Funktionsmenge (Training):** Sphere, Bent-Cigar, Discus, Ellipsoid,
Rotated Ellipsoid, Rosenbrock. Sphere ist billig und dient als Kontrolle
(darf durch keine Einstellung schlechter werden).

**Seeds:** Tuning (T1, T2) auf Seeds ab 100, Bewertung (T3) auf Seeds 0–4,
Rosenbrock 0–9. So sind die Bewertungsläufe direkt mit A und L
vergleichbar, und die gewählte Einstellung ist nicht auf dieselben
Startpunkte zugeschnitten. In `study.py` ist `_seeds` eine Anzahl, die
Seeds laufen also ab 0. Der Task-Builder in `study_tune.py` braucht
deshalb einen Seed-Versatz (Code-Änderung in T0, nur in der neuen Studie).

**Hold-out:** Prüfachsen sind neue Seeds, $\lambda = 68$, $n = 300$ und
zwei Bibliotheksfunktionen, die beim Tuning nie vorkommen (Entscheidung
08.12.2026): **Sum of Different Powers** (`SumOfDiffPowers`, unimodal,
Krümmung wächst von Koordinate zu Koordinate) und **Ackley** (`Ackley`,
multimodal mit globaler Trichterstruktur). Beide sind nicht rotiert und
in der Bibliothek vorhanden (Bereich $[-5, 5]^n$). Sie müssen in
`study_tune.py` zu `FUNCTIONS` hinzugefügt werden.

### T0: Variante, Prüfungen, Pilot (Laptop, ~45–60 min)

1. `make_dlr_tune.py` schreiben, Variante erzeugen, Identitätsprüfungen
   aus Abschnitt 4. Seed-Versatz im Task-Builder einbauen und prüfen,
   dass Seed 100 andere Startpunkte liefert als Seed 0.
2. Zeitpilot: je eine Ecke des Raums (alle Parameter am unteren bzw.
   oberen Ende) und der Standard, Seed 100, alle sechs Funktionen, Budget
   wie in T1. Ziel: Laufzeit je Lauf messen, Abstürze früh finden.
   Die Zeiten werden mit dem bekannten Faktor 2,4 (Stufe K1) auf den Ryzen
   umgerechnet; sie dienen nur der Abschätzung.
3. Hold-out-Pilot: CMA-ES und DLR Standard auf Sum of Different Powers und
   Ackley, Seed 0, volles Budget. Prüft, ob das Ziel $10^{-8}$ erreichbar
   ist. Erreicht auf Ackley keiner das Ziel, wird er in T3 wie Rastrigin
   über den Endwert bewertet.
4. Budget je Lauf für T1/T2 festlegen. Vorschlag: $10^4 n$ statt
   $3\cdot10^4 n$. CMA-ES braucht auf dem Ellipsoid 308k, DLR Standard
   480k; Konfigurationen, die über $10^6$ brauchen, sind ohnehin schlecht.
   Abgebrochen wird nur am Evaluierungsbudget; das ist deterministisch.
   Die Wandzeitgrenze `WALL_CAP = 2700` s aus `study.py` bleibt nur als
   Sicherheitsnetz. Eine Grenze, die als Fehlschlag zählt, würde
   Rechenkosten in Evaluierungen umrechnen und von der Last abhängen; Läufe
   mit hohem Rang (Stufe D: 311 s auf dem Ellipsoid) würden bestraft.
5. Bericht mit gemessenen Zeiten und hochgerechneter Dauer von T1.
6. Code und Pilot-Ergebnisse committen und pushen (auf Wunsch), damit der
   Ryzen sie per `git pull` bekommt. Dort vor T1 ein kurzer Zeitpilot
   (~10 min, nur die teuerste Ecke auf dem Ellipsoid), um die Umrechnung zu
   prüfen.

**Rechnerwechsel** (Entscheidung 08.12.2026): T0 auf dem Laptop, T1–T3
auf dem Ryzen. Das geht, weil T0 nur Code, Identitätsprüfungen und
Abschätzungen liefert; die Prüfungen vergleichen Variante und Bibliothek
auf demselben Rechner. Keine Zahl aus T0 geht in T1–T3 ein.

### T1: Screening (Q1)

**Methode:** Elementareffekte nach Morris. Ein Pfad ändert einen
Parameter nach dem anderen um einen festen Schritt, an zufälligem
Startpunkt im ganzen Raum. Anders als A–E liegt der Ausgangspunkt also
nicht nur beim Standard. Je Parameter ergeben sich
- $\mu^\ast$ (Mittel der Beträge): wie stark der Parameter wirkt,
- $\sigma$ (Streuung): wie stark seine Wirkung von den anderen abhängt,
  also Wechselwirkung oder Nichtlinearität.

Umsetzung selbst mit numpy (etwa 50 Zeilen, Gitter mit 4 Stufen je
Parameter), keine neuen Pakete.

**Umfang:** $k = 10$ Parameter plus Dummy, $r = 8$ Pfade →
$8 \cdot 12 = 96$ Konfigurationen. Je Konfiguration 2 Seeds (100, 101),
Rosenbrock 4 (100–103): $96 \cdot (5 \cdot 2 + 4) = 1344$ DLR-Läufe, dazu
CMA-ES und DLR Standard auf denselben Seeds (28 Läufe).

**Dauer** `[conjecture]`, wird in T0 gemessen: Stufe A brauchte für DLR
Standard im Mittel etwa 50 s je Lauf (Ellipsoid etwa 120 s). Mit großem $f$
werden Läufe schneller (L1: Ellipsoid 7 s), mit kleiner Toleranz
langsamer. Bei 40 s im Mittel: Ryzen, 5 Prozesse, etwa 3 h. Nach dem
Pilot T0 (Abschnitt 10): etwa 3–5 h, über Nacht.

**Kürzungen,** falls zu teuer:
- Sphere nur einmal je Konfiguration statt zweimal.
- $r = 6$ statt 8 (72 Konfigurationen).
- Bootstrap-Größe streichen ($k = 9$).

**Auswertung:**
- $\mu^\ast$ und $\sigma$ je Parameter, für die Hauptgröße und je Funktion.
  Dabei $\log q$ bei $\log 10$ gekappt, damit einzelne Fehlschläge mit
  Strafwert die Kennzahlen nicht beherrschen.
- Getrennt davon: Elementareffekte auf die **Erfolgsquote** $k/N$. Sie
  zeigen, welcher Parameter in die Instabilität führt.
- Dasselbe für den mittleren Rang.
- Läufe am Sicherheitsnetz `WALL_CAP`: Jeder Elementareffekt, an dessen
  Endpunkten ein solcher Lauf beteiligt ist, fällt weg. Die Zahl der
  weggefallenen Effekte je Parameter wird berichtet (Entscheidung
  08.12.2026). Genauer: Ein solcher Lauf macht das ERT dieser
  (Konfiguration, Funktion) undefiniert. Der Effekt auf dieser Funktion
  fällt weg, und der Effekt auf die Hauptgröße für diesen Schritt fällt
  ganz weg (ein Mittel über die übrigen Funktionen wäre verzerrt).

**Ergänzungen ohne zusätzliche Läufe** (08.12.2026):
- **Pfade:** Schritt von 2 Stufen (Standard bei 4 Stufen), Startstufen so
  gewählt, dass der Schritt im Gitter bleibt; Richtung je Schritt
  speichern (für das vorzeichenbehaftete $\mu$). Vorrat von 500
  zufälligen Pfaden, fester RNG-Seed (`space.select_trajectories`).
  Reine Auswahl nach größter Streuung (Campolongo et al. 2007) schiebt
  das Design an die Ränder (im Test: Toleranz-Stufe 1 nur in 6 von 96
  Punkten). Deshalb: 20 000 zufällige Sätze zu 8 Pfaden, nur Sätze, in
  denen jede Stufe jedes Parameters mindestens 12,5 % der Punkte hat
  (gleichmäßig: 25 %), davon der mit der größten Streuung. Ergebnis: 73
  ausgewogene Sätze, Streuung 8039 (zufällige Sätze: Median 7633,
  Maximum 8207), jede Stufe mindestens 12-mal. Auswahl in
  `results/T1/T1_trajectories.json`.
- **Einheiten:** Effekte in Stufen-Indizes, damit die ungleichen Abstände
  von $\kappa$, Hysterese und Bootstrap-Größe die Reihenfolge nicht
  verzerren.
- **Konfidenzintervalle:** Bootstrap über die 8 Pfade für $\mu^\ast$.
  Ein Parameter gilt nur als wirksam, wenn sein Intervall über dem des
  Dummys liegt.
- **Gegenprobe Regression:** Auf denselben 96 Punkten $\log q$ gegen die
  Stufen-Indizes, nur Haupteffekte (numpy). Jeder Lauf trägt hier zu
  jedem Effekt bei; der Koeffizient des Dummys ist ein zweiter
  Rauschboden. Stimmt die Reihenfolge mit $\mu^\ast$ überein, ist das
  Screening belastbar.
- **Quantil und Bootstrap-Größe hängen zusammen:** Die Schwelle ist die
  Ordnungsstatistik mit Index $\lfloor q\,(b-1)\rfloor$ (`_dlrcmaes.py`,
  l. 1592). Bei $b = 8$ geben $q = 0{,}9$ und $0{,}99$ denselben Index 6,
  also bitweise gleiche Läufe. Das baut eine Wechselwirkung in das
  Design ein und erhöht $\sigma$ beider Parameter. In der Auswertung wird
  deshalb zusätzlich das effektive Quantil
  $\lfloor q\,(b-1)\rfloor/(b-1)$ angegeben.
- **Erweiterung:** Liegt ein Parameter mit $\mu^\ast$ klar über dem
  Dummy, überlappen aber die Intervalle, nach Rückfrage 4 weitere Pfade
  anhängen (48 Konfigurationen, etwa 1,5–2,5 h); bisherige Läufe bleiben
  gültig.
- Der Bibliotheksstandard ist kein Gitterpunkt; die Referenzläufe DLR
  Standard (und CMA-ES) auf denselben Seeds bleiben deshalb dabei.
- Grafik $\mu^\ast$ gegen $\sigma$ (Morris-Diagramm), mit dem Dummy als
  Rauschboden.

**Entscheidung nach T1** (mit dem Nutzer): Parameter, die nicht deutlich
über dem Dummy liegen, werden auf ihrem Standard festgehalten. In T2 gehen
höchstens 4 Parameter.

### T2: Kalibrierung (Q2)

**Methode:** Racing (F-Race, Birattari et al. 2002):
1. Startmenge: volles Gitter über die Parameter aus T1, 3–5 Stufen je
   Parameter, höchstens etwa 60 Konfigurationen. Dazu immer der
   Bibliotheksstandard und die Einstellungen $f = 16$ (L1) und
   $f_d = 64$ (L5). Racing selbst geschrieben (`race.py`), keine neuen
   Pakete.
2. Runde = ein neuer Seed auf allen sechs Funktionen, für alle
   verbliebenen Konfigurationen. Gleiche Startpunkte für alle
   (gepaarter Vergleich).
3. Nach jeder Runde ab der dritten: Friedman-Test über die Blöcke
   (Funktion, Seed) mit log der Evaluierungen bzw. Strafwert bei
   Fehlschlag. Konfigurationen, die signifikant schlechter sind als die
   beste (paarweise Nachtests), fallen heraus.
   `scipy.stats.friedmanchisquare` reicht dafür.
4. Ende bei höchstens 5 Überlebenden oder nach 10 Runden.

Das Racing ist nur ein **Vorfilter**. Der Friedman-Test vergleicht Ränge
je Lauf, nicht das Maß aus Abschnitt 5; er könnte eine Konfiguration
streichen, die im Mittel etwas schlechter ist, aber als einzige die
Nebenbedingung erfüllt. Deshalb großzügig: $\alpha = 0{,}01$, und keine
Konfiguration fällt heraus, die bisher die Nebenbedingung erfüllt und im
geometrischen Mittel unter den besten drei dieser Gruppe liegt. Die Wahl
unter den Überlebenden trifft das Maß aus Abschnitt 5.

**Zusätzlich (dieselben Daten):**
- Beste Konfiguration **je Funktion** aus dem Gitter. Das Verhältnis
  robuste / beste je Funktion ist der **Preis der Robustheit**.
- Ist dieser Preis auf einer Funktion groß (Vorschlag: über 1,5), ist das
  der Befund „keine gemeinsame Einstellung“ (Abschnitt 1).

**Umfang** `[conjecture]`: bei 60 Startkonfigurationen und typischer
Ausdünnung etwa 1500–2500 Läufe, also 3–5 h auf dem Ryzen. Genaue Zahl
nach T1.

### T3: Bewertung

Konfigurationen: die 1–3 besten aus T2, DLR Standard der Bibliothek, DLR
$f = 16$ (L1), CMA-ES korrigiert mit $f = 1$ und mit seinem besten
Faktor $f = 4$ (L1). Der Vergleich mit CMA-ES $f = 4$ ist der faire
Vergleich: Beide Verfahren sind dann abgestimmt.

| Teil | Aufbau | neue Läufe |
|---|---|---|
| T3a | $n = 100$, sechs Funktionen und Rastrigin, Seeds 0–4, Rosenbrock 0–9, volles Budget $3\cdot10^4 n$ | nur die 1–3 neuen Konfigurationen: bis 3 × 40 = 120 |
| T3b | $\lambda = 68$, sonst wie T3a, ohne Rastrigin | neue Konfigurationen und DLR $f = 16$, CMA-ES $f = 4$: bis 5 × 35 = 175 |
| T3c | $n = 300$, $\lambda = 21$, Sphere, Discus, Ellipsoid, Rotated Ellipsoid, Seeds 0–2 (wie F2); ohne Rosenbrock (0.4) | 18 (Abschnitt 0.3) |
| T3d | Hold-out-Funktionen Sum of Different Powers und Ackley, $n = 100$, Seeds 0–4 | alle Konfigurationen; mit $W$ als einziger neuer 5 × 10 = 50 |

**Wiederverwendet, nicht neu gerechnet** (bitweise gleiche Läufe, in A–L
geprüft):
- $n = 100$: DLR Standard und CMA-ES $f = 1$ aus Stufe A; DLR $f = 16$ und
  CMA-ES $f = 4$ aus L1.
- $\lambda = 68$: DLR Standard und CMA-ES aus Stufe B.
- $n = 300$: DLR Standard und CMA-ES aus F2; DLR $f = 16$ bzw. höher und
  CMA-ES $f = 4$ aus L2, soweit vorhanden (Korrektur 10.12.2026: F2 hat
  keinen Rosenbrock, L2 nur Sphere, Discus, Ellipsoid; Abschnitt 0.3).

T3c ist teuer (Ellipsoid DLR Standard bei $n = 300$: 1455 s je Lauf);
Dauer nach T2 abschätzen und vorher nennen.

**Ausgabe:** Tabelle ERT, $q$, $k/N$, mittlerer Rang, Modellzeit je
Funktion; Pareto-Bild Evaluierungen gegen Modellzeit.

### T4 (nur nach Rückfrage): Regel über $n$

Wenn T1/T2 die Lernraten als wichtigsten Hebel zeigen (zu erwarten), ist
ein fester Wert von $f$ nicht übertragbar (Abschnitt 2). T4 kalibriert
dann nur die Lernratenfaktoren bei $n = 30$ und $n = 300$ (kleines Racing, die
anderen Parameter aus T2) und passt eine Regel an, z. B.
$f = a\,(n/n_0)^b$. Kandidat aus der Deutung in LR, Abschnitt 3: Das
Verhältnis der Freiheitsgrade $n^2/2$ zu $2n$ wächst wie $n$. Prüfung bei
$n = 100$ (bekannt) und $n = 1000$ (nur Sphere, Discus, 2 Seeds).

## 7. Ordner und Code

```
studies/parameter_tuning/
  PLAN.md                    dieses Dokument
  variants/make_dlr_tune.py  erzeugt dlr_variant_tune.py
  space.py                   Parameterraum, Kodierung, Morris-Pfade, Gitter
  study_tune.py              Konfigurationen T0–T4 (nutzt run_single,
                             make_label, FUNCTIONS aus ../parameter_study/study.py)
  run_tune.py                Runner: <stufe> [prozesse], idcheck
  race.py                    Racing für T2 (rundenweise, setzt nach Abbruch fort)
  analysis/analyze_T1.py     Morris-Kennzahlen und Diagramm
  analysis/analyze_T2.py     Racing-Verlauf, Preis der Robustheit
  analysis/analyze_T3.py     Bewertungstabellen, Pareto-Bild
  results/<stufe>/           Tabellen, Plots, Task-Manifeste (getrackt)
  results/logs/              Logs (getrackt)
  csv_data/                  Rohdaten je Lauf
```

- Labels: `DLR-tune | lam=17 | s0=0.3 | B=10000n | f1u=1 fmuu=1 g1=1
  gmu=1 tol=0.01 q=0.95 bs=32 pu=5 pd=2 k=1 D=0` (`space.short`), also
  alle Werte lesbar statt eines Hashs. Die Werte stehen zusätzlich als
  eigene Spalten in der CSV. Kein Label wird für eine geänderte
  Konfiguration wiederverwendet.
- Racing in T2 muss nach einem Abbruch fortsetzbar sein: Der Zustand
  (Runde, Überlebende) steht nach jeder Runde in
  `results/T2/race_state.json`.
- Verläufe nur für Seed 100 (T1, T2) bzw. Seed 0 (T3), alle 10
  Iterationen, wie in L nach `csv_data/results/traces/<stufe>/`.
- `.gitignore` bekommt nach dem Vorbild der Parameterstudie
  (Lauf-CSVs getrackt, Verläufe lokal):
  ```
  # Parameter tuning: keep the run logs and per-run CSVs, traces local
  !studies/parameter_tuning/results/logs/
  !studies/parameter_tuning/results/logs/*.log
  studies/parameter_tuning/csv_data/**/traces/
  ```

## 8. Fallstricke

- **Zwei Ziele vermischen:** Evaluierungen und Rechenzeit nicht in eine
  Zahl rechnen. Die Pareto-Front zeigt den Zielkonflikt; welcher Punkt
  „sinnvoll“ ist, hängt vom Preis einer Auswertung ab (PS, 4.6,
  $t_f^\ast$).
- **Überanpassung:** Tuning nur auf Seeds ab 100; Bewertung auf 0–4. Die
  Zahlen aus T2 sind optimistisch, berichtet werden die aus T3.
- **Kürzeres Budget in T1/T2:** kann gute, aber langsame Einstellungen
  benachteiligen. Im Bericht nennen; in T3 mit vollem Budget nachprüfen.
- **Abbrüche `MAX_COND_NUM_EXCEEDED`:** In L3 und L5 nicht auf Echtheit
  geprüft. Hier zählen sie als Fehlschlag. Häufen sie sich in einer
  Region des Raums, nachfragen, bevor diagnostiziert wird. Dasselbe gilt
  für Exceptions im Löser (z. B. `LinAlgError`, T0): Fehlschlag mit den
  bis dahin verbrauchten Evaluierungen.
- **Rosenbrock:** Fehlläufe hängen am Startpunkt (c). Auf den Seeds ab
  100 kann die Erfolgsquote anders sein als auf 0–9; deshalb immer gegen
  CMA-ES auf denselben Seeds normieren.
- **Wandzeitgrenze:** Ein Lauf, der am Sicherheitsnetz `WALL_CAP` endet,
  ist kein Fehlschlag, sondern „nicht entschieden“. Er geht nicht ins ERT
  ein, wird aber je Konfiguration gezählt und berichtet. Häufen sich
  solche Läufe, nachfragen.
- **Rechner:** T0 auf dem Laptop, T1–T2b ganz auf dem Ryzen; ab
  10.12.2026 geht es auf dem Laptop weiter (Abschnitt 0.2). Vor dem Start
  `git pull`, danach CSVs committen (auf Wunsch). Zeiten zwischen Ryzen
  und Laptop nicht mischen. Die wiederverwendeten Läufe aus A, B, F2, L1,
  L2 stammen ebenfalls vom Ryzen.

## 9. Entscheidungen (08.12.2026)

1. **Zielgröße:** geometrisches Mittel von $q$ mit der Nebenbedingung
   „keine Verschlechterung gegenüber DLR Standard“ (Abschnitt 5). Von
   Claude festgelegt, auf Wunsch des Nutzers.
2. **Parameterraum:** $c_1$ und $c_\mu$ getrennt, also 10 Parameter plus
   Dummy (Abschnitt 3).
3. **Rechner:** T0 auf dem Laptop, T1–T3 auf dem Ryzen (Abschnitt 6, T0).
   Seit 10.12.2026: Weiterarbeit auf dem Laptop (Abschnitt 0.2).
4. **Pakete:** Morris und Racing selbst geschrieben, nur numpy/scipy.
5. **Hold-out-Funktionen:** Sum of Different Powers und Ackley in T3
   (Teil T3d).

## 10. Durchführung

### T0 (08.12.2026, Laptop i5-10210U, 4 Prozesse)

**Variante und Prüfungen** (`results/logs/idcheck.log`): Alle Prüfungen
aus Abschnitt 4 bestanden. Bitweise gleich: Bibliothek gegen Variante mit
Standardwerten (DLR Standard; voller Rang mit Intervall 1),
`dlr_variant_lr` mit $f = 16$ gegen alle vier Faktoren 16,
`dlr_variant_lrsplit` mit $f_d = 16$ gegen $g_1 = g_\mu = 16$, Intervall 1
gegen $\kappa = 0$. Verschieden, wie erwartet: Hysterese 1/10 (mittlerer
Rang 2,94 → 5,03) und $\kappa = 2$ (mittleres Intervall 1,50 → 2,31).
Seeds ab 100 liefern andere Startpunkte als 0–9.

**Pilot T0p** (Seed 100, Budget $10^4 n$; `results/T0/T0_table.txt`).
Evaluierungen bis zum Ziel bzw. bis zum Abbruch `[numerical]`, ein Seed:

| Funktion | Standard | untere Ecke | obere Ecke | teuerste Ecke |
|---|---|---|---|---|
| Sphere | 12,0k | 11,9k | 11,4k | 11,9k |
| Bent-Cigar | 37,3k | 37,2k | 25,2k | 36,6k |
| Discus | 85,8k | 87,0k | 17,2k | 87,6k |
| Ellipsoid | 440k | 286k | 27,7k | 223k (Wandzeit) |
| Rotated Ellipsoid | 340k | 288k | **Absturz** bei 173k | 280k |
| Rosenbrock | 1 Mio. (lokales Minimum) | 409k | 196k | 406k |
| Wandzeit Summe (Laptop) | 474 s | 1254 s | 78 s | 6407 s |

- **Absturz:** Die obere Ecke ($f_u = 16$, $f_d = 64$, $\kappa = 2$)
  bricht auf dem Rotated Ellipsoid mit `LinAlgError: Matrix is singular
  to machine precision` ab, reproduzierbar. Passt zu L5 ($f_d \ge 64$ auf
  nicht separablen Funktionen instabil). Ursache nicht untersucht. Der
  Runner schreibt solche Läufe jetzt als Fehlschlag mit den bis dahin
  verbrauchten Evaluierungen (`stop = EXCEPTION ...`); vorher fehlte die
  Zeile.
- **Wandzeit:** Die teuerste Ecke (Bootstrap 128, Toleranz $10^{-3}$,
  Intervall 1) braucht auf dem Ellipsoid 206 ms je Iteration bei Rang 44
  und endet am Sicherheitsnetz von 2700 s. Mit Bootstrap 16 (untere
  Ecke) sind es 48 ms bei Rang 50. Die Bootstrap-Größe ist also der
  größte Kostentreiber, zusammen mit dem Rang.
- Rosenbrock mit Standard endet auf Seed 100 im lokalen Minimum
  ($f = 3{,}99$), wie bekannt (c).

**Hold-out T0h** (Seed 0, volles Budget): Beide Funktionen sind lösbar.
Ackley: CMA-ES 21,5k, DLR Standard 20,1k; Sum of Different Powers: CMA-ES
58,1k, DLR Standard 57,8k. Beide werden in T3 über das ERT bewertet.

**Hochrechnung T1 auf dem Ryzen** `[conjecture]` (Laptopzeit / 2,4,
5 Prozesse; Morris-Punkte liegen zwischen Standard und den Ecken):
- Bootstrap-Stufen 16–128 wie in Abschnitt 3: etwa 4–7 h. Punkte mit
  Bootstrap 128 und hohem Rang erreichen auch dort das Sicherheitsnetz.
- Bootstrap-Stufen 8, 16, 32, 64: etwa 3–5 h.

**Entscheidungen vor T1** (08.12.2026): Bootstrap-Stufen 8, 16, 32, 64
(Abschnitt 3). Elementareffekte mit einem Lauf am Sicherheitsnetz fallen
weg und werden gezählt (Abschnitt 6, T1).

### T1 vorbereitet (08.12.2026)

- Design: 8 Pfade × 12 Punkte = 96 Konfigurationen (keine doppelt), dazu
  CMA-ES (Intervall 1) und DLR Standard mit demselben Budget $10^4 n$:
  98 Konfigurationen, 1372 Läufe (Seeds 100–101, Rosenbrock 100–103).
  Auswahl der Pfade siehe Abschnitt 6, T1.
- DLR Standard läuft als `DLR-tune` mit den Bibliothekswerten (in T0
  bitweise gleich wie die Bibliothek).
- Der kurze Zeitpilot auf dem Ryzen (T0, Schritt 6) entfällt: Die teuerste
  Ecke mit Bootstrap 128 liegt nicht mehr im Raum, und das Log von T1
  zeigt die Zeiten ohnehin. T1 setzt nach einem Abbruch mit demselben
  Befehl fort.
- Start auf dem Ryzen (PowerShell, im Repo-Wurzelordner nach `git pull`):
  ```
  cd studies\parameter_tuning
  cmd /c "..\..\.venv\Scripts\python.exe run_tune.py T1 5 > results\logs\T1.log 2>&1"
  ```

### T1 gerechnet (08.12.2026, Ryzen 5 2600, 5 Prozesse)

- 1372 Läufe, 98 Konfigurationen, 6656 s (1,9 h; geschätzt 3–5 h).
  Stop-Gründe: Ziel 1157, `EXCEPTION LinAlgError` 70 (5,1 %; 50 Rotated
  Ellipsoid, 19 Rosenbrock, 1 Ellipsoid), `SIGMA_BELOW_THRESH` 66,
  `MAX_COND_NUM_EXCEEDED` 45, Budget 34, Wandzeitgrenze 0 `[numerical]`.
- Abstürze steigen mit $g_1$ (Stufen 0–3: 0 %, 1,8 %, 9,4 %, 15,5 %) und
  $f_{1u}$ (0 % bis 11,8 %) `[numerical]`; Ursache nicht untersucht.
- **Fehler im Design:** Der Dummy wurde nicht an den Löser übergeben, und
  jede Konfiguration lief auf denselben Seeds. Ein Dummy-Schritt
  wiederholte daher bitweise dieselben 14 Läufe (geprüft für alle 8
  Dummy-Schritte), $\mu^\ast_D = \sigma_D = 0$. Als Rauschboden für die
  Morris-Intervalle unbrauchbar. Die Regression war nicht betroffen
  (Dummy-Koeffizient $\ne 0$ durch Korrelation im Design).

### T1b (09.12.2026, Ryzen, 5 Prozesse)

Entscheidung des Nutzers: die Design-Punkte mit $D \ne 0$ neu rechnen, mit
dem Dummy als Zufallsstrom. Umsetzung:
- `study.py::run_single` nimmt optional `_rng_offset` und setzt numpy-,
  numba- und Löser-Seed auf `seed + _rng_offset`; der Startpunkt folgt
  weiter `seed`. Ohne den Schlüssel unverändert.
- `study_tune.tune(..., dummy_rng=True)` setzt `_rng_offset = 1000 D` und
  hängt ` | rng+1000D` an das Label (neue Labels, T1-Labels bleiben
  gültig). Punkte mit $D = 0$ und die Referenzen kommen aus T1.
- Prüfung (`results/logs/rngcheck_T1b.log`): $D = 0$ wiederholt T1
  bitweise (Ellipsoid, Rotated Ellipsoid, Seed 101); $D = 2$ ändert den
  Lauf bei gleichem Startpunkt.
- Umfang: 73 Konfigurationen, 1022 Läufe. Bibliothek aus dem Worktree
  (`PYTHONPATH`), weil im Hauptordner ein anderer Branch ausgecheckt war.
- `analysis/analyze_T1.py` liest T1 ($D = 0$, Referenzen) und T1b.
- Gerechnet: 1022 Läufe, 5873 s. Stop-Gründe: Ziel 837,
  `EXCEPTION LinAlgError` 73, `SIGMA_BELOW_THRESH` 51,
  `MAX_COND_NUM_EXCEEDED` 36, Budget 25, Wandzeitgrenze 0.

**Ergebnis T1 mit T1b** (`results/T1/T1_table.txt`, `T1_morris.png`,
`T1_functions.png`) `[numerical]`:
- Dummy: $\mu^\ast = 0{,}016$, KI $[0{,}005;\ 0{,}028]$.
- KI über dem Dummy-KI: $g_\mu$ 0,117, $f_{\mu u}$ 0,115, $f_{1u}$ 0,102,
  $g_1$ 0,082, $\kappa$ 0,081. Grenzwertig ($\mu^\ast$ über, KI
  überlappt): Hysterese ab 0,069, Quantil 0,053, Toleranz 0,045. Nicht
  über dem Dummy: Bootstrap-Größe 0,023, Hysterese auf 0,010.
- Die vier Lernratenfaktoren haben $|\mu| \ll \mu^\ast$ und
  $\sigma > \mu^\ast$: Sie wirken stark, aber je nach Funktion in
  entgegengesetzter Richtung (besser auf Discus/Ellipsoid, schlechter auf
  Rotated Ellipsoid/Rosenbrock) und nichtlinear.
- Regression (Haupteffekte, $R^2 = 0{,}38$): nur Quantil ($t = -3{,}7$)
  und $\kappa$ ($t = 4{,}3$) über dem Dummy ($t = 2{,}3$); die
  Lernratenfaktoren haben keinen linearen Haupteffekt. Reihenfolge
  weicht von $\mu^\ast$ ab (Spearman $\rho = -0{,}36$), erklärbar durch
  die Vorzeichenwechsel.
- Erfolgsquote: Fehlschläge nur auf Rotated Ellipsoid, Rosenbrock und
  selten Ellipsoid; stärkster Einfluss $g_\mu$, dann $f_{1u}$, $f_{\mu u}$.
- Mittlerer Rang: Toleranz ($\mu^\ast = 8{,}9$), dann $f_{\mu u}$.
- 20 von 97 Design-Punkten erfüllen die Nebenbedingung gegen DLR Standard
  (2 Seeds, nur Hinweis).

**Entscheidung nach T1** (09.12.2026, Nutzer): Weg 1. In T2 gehen
$\kappa$, das Bootstrap-Quantil und die Lernraten als zwei gekoppelte
Faktoren $f_u = f_{1u} = f_{\mu u}$ und $g = g_1 = g_\mu$. Toleranz,
Bootstrap-Größe und Hysterese bleiben auf dem Standard. Preis: $c_1$ und
$c_\mu$ werden nicht getrennt gestimmt, obwohl sie auf verschiedenen
Funktionen wirken (`T1_functions.png`).

### T2 gebaut und gestartet (09.12.2026, Ryzen, 5 Prozesse)

- Kandidaten (`study_tune.stageT2_configs`): Gitter $f_u \in \{2{,}52;\
  6{,}35;\ 16\}$, $g \in \{1;\ 2{,}52;\ 6{,}35\}$, $\kappa \in \{0;\
  0{,}5;\ 1\}$, Quantil $\in \{0{,}95;\ 0{,}99\}$ (54 Punkte; $f = 16$
  aus L1 ist darin), dazu Bibliotheksstandard und L5 ($f_u = 1$,
  $g = 64$): 56 Kandidaten. $g = 16$ fehlt, weil $g_1 = 16$ in T1 zu 19 %
  abstürzte. Übrige Parameter auf dem Standard. CMA-ES (Intervall 1) läuft
  jede Runde als Referenz mit.
- `race.py`: Runde $i$ = Seed $109 + i$ auf allen sechs Funktionen, Budget
  $10^4 n$. Wert je Lauf $\log_{10}$ Evaluierungen, Fehlschlag
  $\log_{10}$ Budget $+ 1$ (alle Fehlschläge gleich, hinter jedem Erfolg).
  Ab Runde 3 Friedman-Test, $\alpha = 0{,}01$, Nachtest nach Conover
  (kritische Differenz der Rangsummen, wie F-Race). Nie heraus: der
  Bibliotheksstandard (Referenz der Nebenbedingung) und die drei besten
  Kandidaten nach geometrischem Mittel von $q$ unter denen, die die
  Nebenbedingung erfüllen. Ende bei $\le 5$ Kandidaten (ohne Standard)
  oder nach 10 Runden. Entscheidungen nur aus der CSV, also fortsetzbar;
  Protokoll `results/T2/T2_race.json`. Selbsttest mit künstlichen Daten
  bestanden (Scheiternde heraus, Standard und Geschützte bleiben).
- Umfang `[conjecture]`: Runde 1–3 je 342 Läufe, insgesamt etwa
  1500–2500 Läufe, 2–4 h.

### T2b (geplant 09.12.2026): Nachprüfung der übrigen Parameter

Auftrag des Nutzers (09.12.2026): nach T2 die Parameter prüfen, die nicht
im Racing waren, auch die der Parameterstudie (Stufen A–E). Methode:
**einer nach dem anderen** um den Sieger von T2 (bei mehreren
gleichwertigen Siegern um die besten zwei). Das ist eine Prüfung, ob der
Sieger dort noch etwas verschenkt oder empfindlich wird, kein zweites
Tuning.

| Parameter | Herkunft | Stufen (Standard fett) | Warum prüfen |
|---|---|---|---|
| Energietoleranz | T1 grenzwertig, PS Stufe D | 0,001; **0,01**; 0,1; 0,3 | stärkster Hebel auf Rang und Rechenzeit; laut D kein Wert für alle Funktionen |
| Hysterese ab | T1 grenzwertig | 1; **2**; 4; 10 | wirkt in T1 fast nur auf dem Ellipsoid |
| Rang (fest statt adaptiv) | PS Stufe A | $r = 1$; voller Rang; adaptiv | wie viel kostet die Rangwahl mit den neuen Lernraten noch (Ursache (b))? |
| Start-Schrittweite $\sigma_0$ | PS Stufe C | 0,1; **0,3**; 1,0 | größere Lernraten und $\kappa$ könnten die Empfindlichkeit ändern |
| Populationsgröße $\lambda$ | PS Stufe B | **17**; 34 | trägt der Gewinn bei größerer Population? ($\lambda = 68$ folgt in T3b) |
| Update-Intervall | PS Stufe E | – | steckt als $\kappa$ schon in T2 |
| Bootstrap-Größe, Hysterese auf | T1 im Rauschen | – | nicht geprüft |

- CMA-ES läuft für $\sigma_0$ und $\lambda$ mit derselben Einstellung mit
  (sonst ist $q$ nicht definiert); DLR Standard ebenso, für die
  Nebenbedingung.
- Seeds 120–122, Rosenbrock 120–125 (neu, nicht in T1/T2), Budget
  $10^4 n$, sechs Trainingsfunktionen. Zusätzlich zur Hauptgröße die
  Modellzeit (Rang × Iterationen aus F1), vor allem für die Toleranz.
- Umfang `[conjecture]`: je Sieger etwa 11 Varianten + Sieger + DLR
  Standard + 3 CMA-ES-Referenzen, je 21 Läufe: etwa 340 Läufe, 1–1,5 h;
  bei zwei Siegern das Doppelte. Genaue Zahl und Dauer nach T2, Start
  erst nach OK.
- Entscheidungsregel: Ein Parameter wird nachträglich geändert, wenn eine
  Stufe das geometrische Mittel von $q$ um mehr als den Faktor 1,15
  verbessert und die Nebenbedingung hält; sonst bleibt der Standard.

### T2 gerechnet (09.12.2026, Ryzen, 5 Prozesse)

2220 Läufe, 7228 s, 10 Runden (Seeds 110–119). Stop-Gründe: Ziel 1916,
`EXCEPTION LinAlgError` 140 (alle Rotated Ellipsoid), Kondition 80,
$\sigma$ 78, Budget 6. Tabelle `results/T2/T2_table.txt`, Bild
`T2_survivors.png`, Protokoll `T2_race.json` `[numerical]`.

- Das Racing verdichtet nicht auf $\le 5$: 16 Kandidaten + Standard
  überleben. Ursache: Rangsummen bestrafen Fehlschläge kaum. 11 Überlebende
  lösen den Rotated Ellipsoid in 0/10 Läufen, sind aber auf den anderen
  Funktionen so schnell, dass sie nicht signifikant zurückfallen. Genau
  dafür entscheidet am Ende das Maß aus Abschnitt 5.
- **Wahl** (bestes geometrisches Mittel unter der Nebenbedingung; nur 3
  Überlebende erfüllen sie): $f_u = 16$, $g = 1$, Quantil 0,95,
  $\kappa = 0$ bzw. 0,5 (bitweise gleiche Läufe: Rang $\le 13$, beide
  ergeben Intervall 1). Geometrisches Mittel $q = 0{,}65$ (Standard 1,60).
  Je Funktion $q$: Sphere 0,97, Bent-Cigar 0,76, Discus 0,21, Ellipsoid
  0,17, Rotated Ellipsoid 4,95 (Standard 5,40), Rosenbrock 0,59 (1,98);
  59/60 gelöst wie der Standard. Das ist der einheitliche Faktor 16 aus L1,
  aber mit Update in jeder Generation; L1 selbst ($\kappa = 1$) schied in
  Runde 5 aus.
- Quantil 0,95 und 0,99 liegen bei $g = 1$ praktisch gleich.
- $g \ge 6{,}35$ und $f_u = 16, g = 2{,}52, \kappa = 0{,}5$ lösen den Rotated
  Ellipsoid nie (Abstürze oder Budget); $f_u = 16, g = 2{,}52, \kappa = 1$
  dagegen 10/10, verfehlt die Nebenbedingung aber knapp (Rotated
  Ellipsoid $q = 6{,}6$ gegen 5,4).
- **Preis der Robustheit** (Seeds 110–112, alle 56): Sphere 1,04,
  Bent-Cigar 1,26, Discus 1,23, Rotated Ellipsoid 1,06, **Ellipsoid 2,4**,
  **Rosenbrock 1,93**. Korrektur (10.12.2026): Ein echter Konflikt besteht
  nur auf dem Ellipsoid; der dort beste Kandidat scheitert auf dem Rotated
  Ellipsoid (0/10). Die 1,93 auf Rosenbrock kommen von einem einzigen
  Fehllauf der Wahl (Seed 110, lokales Minimum); der dort beste Kandidat
  löst den Rotated Ellipsoid (5/5) und ist auf gelösten Läufen langsamer
  (223k gegen 176k).
- Rang und Zeit der Wahl gegenüber dem Standard (Mittel über Seeds):
  Ellipsoid mittlerer Rang 5,2 statt 19,2, Wandzeit 5,9 s statt 127 s.

### T2b gebaut und gestartet (09.12.2026, Ryzen, 5 Prozesse)

Mit OK des Nutzers. Sieger $W$: $f_u = 16$, $g = 1$, Quantil 0,95,
$\kappa = 0$ (gleich $\kappa = 0{,}5$, Abschnitt T2). `study_tune.py`:
`stageT2b_configs`, `tune(..., rank=...)` für festen Rang (Label-Zusatz
`| r=1` bzw. `| r=full`, adaptive Labels unverändert).

- 20 Konfigurationen, 420 Läufe (Seeds 120–122, Rosenbrock 120–125,
  Budget $10^4 n$): $W$; Toleranz 0,001/0,1/0,3; Hysterese ab 1/4/10;
  fester Rang 1 und voll; $\sigma_0$ 0,1 und 1,0; $\lambda = 34$. DLR
  Standard und CMA-ES (Intervall 1) laufen bei $\sigma_0 \in \{0{,}1; 0{,}3;
  1{,}0\}$ und $\lambda \in \{17, 34\}$ mit.
- Start: `run_tune.py T2b 5`, Protokoll `results/logs/T2b.log`.

### T2b gerechnet (09.12.2026, Ryzen, 5 Prozesse)

420 Läufe, 1896 s. Stop-Gründe: Ziel 395, $\sigma$ 13, Kondition 9,
Budget 3; keine Abstürze. Tabelle `results/T2b/T2b_table.txt`, Bild
`T2b_variants.png` `[numerical]`. Seeds 120–122, Rosenbrock 120–125.

- **Ergebnis: nichts wird geändert, $W$ bleibt.** Keine Stufe verbessert
  das geometrische Mittel von $q$ ($W$: 0,66) um mehr als 1,15. Beste
  Stufe: Hysterese ab 1, Faktor 1,07 (Rosenbrock 6/6, $q = 0{,}45$).
- Alle 25 Fehlschläge liegen auf Rosenbrock (lokales Minimum
  $f = 3{,}987$ oder Kondition), bis auf einen Lauf mit vollem Rang auf dem
  Rotated Ellipsoid. Die Nebenbedingung fällt fast nur über $k/N$ auf
  Rosenbrock bei 6 Seeds; Unterschiede von 1–2 Erfolgen sind dort nicht
  aussagekräftig (z. B. 4/6 gegen 6/6: Fisher zweiseitig $p \approx 0{,}45$).
  Hysterese ab 4 (3/6) gegen 10 (5/6) ist nicht monoton, vermutlich
  Rauschen `[conjecture]`.
- Toleranz 0,1 und 0,3 sowie fester Rang 1: geometrisches Mittel gleich
  $W$; Rang auf dem Ellipsoid 1–2 statt 4,7, Modellzeit dort etwa 3×
  kleiner; dafür Rotated Ellipsoid $q = 5{,}7$–$6{,}7$ statt 4,9 (Rang 1
  verletzt damit die Nebenbedingung). Toleranz 0,001: Rang 24, Rosenbrock
  3/6 (zweimal Kondition), schlechter.
- **Voller Rang mit $f_u = 16$ scheitert auf Rosenbrock:** 0/6, alle mit
  `MAX_COND_NUM_EXCEEDED`; geometrisches Mittel 1,25. Mit den großen
  Lernraten muss der Rang also klein bleiben. Dass er adaptiv sein muss,
  folgt daraus nicht: fester Rang 1 erreicht dasselbe geometrische Mittel
  wie $W$.
- **$\sigma_0$ und $\lambda$:** $W$ liegt bei $\sigma_0 = 0{,}1/0{,}3/1{,}0$
  bei 0,67/0,66/0,70, bei $\lambda = 34$ bei 0,64; der Standard bei
  1,47–1,62. Faktor 2,1–2,45 zugunsten von $W$. Bei $\sigma_0 = 1$ verletzt
  $W$ die Nebenbedingung (Rosenbrock 4/6 gegen 6/6, beide Fehlschläge im
  lokalen Minimum).
- Zeit: Modellzeit auf dem Ellipsoid $1{,}4\cdot10^4$ ($W$) gegen
  $5{,}2\cdot10^5$ (Standard); Summe der Wandzeiten über die sechs
  Funktionen 55 s gegen 211 s (5 Prozesse parallel, grob).

### T3 gerechnet (10.12.2026, Ryzen, 5 Prozesse)

213 Läufe, 1611 s (256, 352, 860, 143 s). Stop-Gründe: Ziel 186,
Kondition 21, $\sigma$ 6; keine Abstürze, keine Wandzeitgrenze. Tabelle
`results/T3/T3_table.txt`, Bilder `T3_q.png`, `T3_pareto.png`
`[numerical]`. Geometrisches Mittel von $q$ (gekappt bei 10):

| | $W$ | DLR Standard | DLR $f = 16$ | CMA-ES $f = 4$ | $W$ gegen CMA-ES $f = 4$ | Nebenbedingung $W$ |
|---|---|---|---|---|---|---|
| T3a, neue Seeds | 0,58 | 1,57 | 0,62 | 0,67 | 0,87 | erfüllt |
| T3b, $\lambda = 68$ | 1,24 | 1,61 | 1,27 | 0,70 | 1,67 | **verletzt** (Rosenbrock 0/10) |
| T3c, $n = 300$ | 0,58 | 1,72 | 0,66 | 0,56 | 1,03 | erfüllt |
| T3d, Hold-out | 0,53 | 0,99 | 0,54 | 0,81 | 0,66 | erfüllt |

- **$W$ verallgemeinert beim Standard-$\lambda$.** T3a bestätigt T2 (0,58
  gegen 0,65): Ellipsoid 0,16, Discus 0,21, Rosenbrock 0,32 (9/10 gegen
  7/10). Auf Sum of Different Powers 0,31, Ackley 0,93.
- **$\lambda = 68$: $W$ und $f = 16$ scheitern auf Rosenbrock, 0/10.** Alle
  20 Läufe enden mit `MAX_COND_NUM_EXCEEDED` bei $f = 0{,}06$–$0{,}11$, also
  nicht im lokalen Minimum. DLR Standard löst dort 10/10 (B). Verlauf
  Seed 0: $\sigma$ wächst bis $7\cdot10^4$, $\psi$ schrumpft zugleich auf
  $10^{-15}$; danach laufen die $\psi_i$ auseinander, am Ende
  $\psi_{\max}/\psi_{\min} \approx 5\cdot10^{17}$. Ursache vermutlich
  absolute Konstanten der Größe $10^{-15}$ im Code, siehe T3e.
- **Das Tuning bringt kaum mehr als $f = 16$ aus L1:** Faktor 1,07 (T3a),
  1,14 (T3c), 1,02 (T3d), alle unter der Effektschwelle 1,15. Der Gewinn
  durch $\kappa = 0$ sitzt auf dem Ellipsoid (1,33× bei $n = 100$, 1,61×
  bei $n = 300$).
- **Rotated Ellipsoid bleibt ungelöst:** $q = 4{,}9$ bis $7{,}3$, gegen
  CMA-ES $f = 4$ sogar 8,5× (T3a). Ursache (a).
- **Fairer Vergleich mit abgestimmtem CMA-ES:** In T3a ist $W$ auf fünf
  von sechs Funktionen besser (Ellipsoid 0,27×, Discus 0,47×, Rosenbrock
  0,51×), im Mittel aber nur 0,87×. Bei $n = 300$ gleichauf in
  Evaluierungen.
- **Rechenzeit** (Modellzeit, $W$ untere Grenze): T3a 3–10× schneller als
  CMA-ES $f = 4$, außer auf dem Rotated Ellipsoid (3× langsamer). T3c
  1,6–51× schneller, auch dort.
- Rastrigin: kein Lauf löst; Median des Endwerts 244 gegen 270 (Standard)
  und 267 (CMA-ES).

### T3e vorbereitet (10.12.2026): Stabilitätsgrenze auf Rosenbrock

Auftrag des Nutzers (10.12.2026). Frage: Ab welchem Lernratenfaktor $f$
scheitert $W$ auf Rosenbrock, und wie hängt die Grenze von $\lambda$ ab?

- $W$ mit $f_u \in \{1, 2, 4, 8, 16, 32\}$, $\lambda \in \{34, 68, 136\}$,
  $n = 100$, Budget $3\cdot10^4 n$, Seeds 130–134 (neu; die
  Bewertungsseeds 0–9 bleiben unberührt): 18 Konfigurationen, 90 Läufe.
- Dauer auf dem Ryzen etwa 10–20 min `[conjecture]`. Start
  `run_tune.py T3e 5`, Auswertung `analysis/analyze_T3e.py`.

**Ausgangspunkt** `[numerical]` (Löser bei $n = 100$ konstruiert):

| $\lambda$ | $c_\mu$ | $16\,c_\mu$ | $\sum w_i$ bei $f = 1$ | $\sum w_i$ bei $f = 16$ | Rosenbrock mit $f = 16$ |
|---|---|---|---|---|---|
| 17 | 0,00068 | 0,011 | −0,29 | 0,09 | 9/10 (T3a) |
| 34 | 0,0015 | 0,025 | −0,13 | 0,61 | 6/6 (T2b) |
| 68 | 0,0033 | 0,052 | −0,06 | 0,82 | 0/10 (T3b) |
| 136 | 0,0066 | 0,106 | −0,03 | 0,92 | – |

Bei $f = 16$ und großem $\lambda$ bleiben also kaum negative Gewichte
übrig, und der Abklingfaktor $d = c_1 + c_\mu\sum w_i$ ist nicht mehr etwa
0, sondern 0,046 je Generation ($\lambda = 68$).

**Vorhersagen**, vor den Läufen festgelegt `[conjecture]`:
- **H1:** Entscheidend ist $f\,c_\mu$, Grenze zwischen 0,025 und 0,052.
  Dann scheitert bei $\lambda = 34$ erst $f = 32$, bei 68 erst $f = 16$, bei
  136 schon $f = 8$.
- **H2:** Entscheidend ist $f$ allein. Dann liegt die Grenze bei allen
  $\lambda$ gleich. Das passt schon jetzt schlecht: $f = 16$ löst bei
  $\lambda = 34$, aber nicht bei 68.
- Trifft H1 zu, ist die Regel für T4 ein Deckel auf $f\,c_\mu$ statt eines
  festen $f$.

Was die Läufe nicht klären: ob absolute Konstanten der Größe $10^{-15}$
im Code beteiligt sind. Dafür wird nur der Verlauf von $\psi$ und $\sigma$
(Seed 130) mitgeschrieben.

### T3e gerechnet (10.12.2026, Ryzen, 5 Prozesse)

90 Läufe, 635 s. Tabelle `results/T3e/T3e_table.txt` `[numerical]`.
Gelöste Läufe (Median der Evaluierungen):

| $f$ | $\lambda = 34$ | $\lambda = 68$ | $\lambda = 136$ |
|---|---|---|---|
| 1 | 5/5 (562k) | 5/5 (733k) | 5/5 (1080k) |
| 2 | 5/5 (426k) | 5/5 (561k) | 5/5 (858k) |
| 4 | 5/5 (320k) | 5/5 (449k) | 5/5 (737k) |
| 8 | 5/5 (263k) | 5/5 (395k) | **0/5** |
| 16 | 5/5 (234k) | **0/5** | **0/5** |
| 32 | **0/5** | **0/5** | **0/5** |

- **H1 bestätigt:** Alle drei vorhergesagten Grenzen treffen genau. Bis
  $f\,c_\mu = 0{,}026$ 5/5, ab 0,050 0/5. H2 ist widerlegt. Gilt so nur für
  Rosenbrock bei $n = 100$.
- **Aber $f\,c_\mu$ ist wohl nicht die eigentliche Ursache.** Verläufe
  (Seed 130): In allen 8 gescheiterten Konfigurationen schrumpft $C$ (bei
  wachsendem $\sigma$), und beim Unterschreiten von $\psi_{\min} = 10^{-14}$
  ist noch alles gesund ($\psi_{\max}/\psi_{\min} = 9$ bis 25, $f$ fällt
  stetig). In den vier genauer angesehenen Läufen kippt es bei
  $\psi_{\min} \approx 10^{-15}$: Das Verhältnis springt innerhalb von 100
  Iterationen auf über 100, $\sigma$ fällt danach. In allen 10 gelösten
  Konfigurationen blieb $\psi_{\min} \ge 5\cdot10^{-14}$.
- **Passt zu absoluten Schranken $10^{-15}$ im Code** (`_dlrcmaes.py`)
  `[code]`: Eigenwertschranke in $C^{-1/2}\langle y\rangle_w$ (l. 1163,
  wirkt auf $\sigma$), Lanczos-Abbruch (l. 1135) und Konditionstest
  (l. 1044), Woodbury (l. 1374, 1380), Whitening der Rangwahl (l. 1538),
  $\alpha$ (l. 1698). CMA-ES ist invariant unter $C \to aC$,
  $\sigma \to \sigma/\sqrt a$; diese Schranken brechen das. Ein großes
  $f\,c_\mu$ ließe $C$ dann nur schneller bis dorthin schrumpfen
  `[conjecture]`. Die ähnliche absolute Schranke im CMA-ES-Abbruch ist aus
  der Lernratenstudie (Stufe D, LC) bekannt.
- **Gegentest (gerechnet, siehe T3f):** Variante, die $C$ regelmäßig auf
  Skala 1 bringt und $\sigma$, $p_c$ gegenrechnet (Faktoren als
  Zweierpotenzen). Mathematisch dasselbe Verfahren. Lösen damit
  $\lambda/f = 34/32$, $68/16$, $136/8$ (je 5 Seeds), sind die Schranken
  die Ursache; sonst gilt der Deckel auf $f\,c_\mu$.

### T3f (10.12.2026, Ryzen): Gegentest zu den absoluten Schranken

`variants/make_dlr_tunescale.py` → `dlr_variant_tunescale.py`: wie
`dlr_variant_tune`, aber liegt $\mathrm{tr}(C)/n$ nach einer Generation
außerhalb $[2^{-20}, 2^{20}]$, wird $C$ mit $4^k$, $p_c$ mit $2^k$ und
$\sigma$ mit $2^{-k}$ multipliziert. Die Suchverteilung bleibt gleich.
Vorprüfung (Grenze $2^{\pm2}$, Rosenbrock und Ellipsoid, $\lambda = 34$ und
68, bis 1000 Iterationen): `f_best` und mittlerer Rang bitweise gleich wie
$W$, $\sigma$ genau um eine Zweierpotenz versetzt `[numerical]`.

15 Läufe, 134 s, Rosenbrock, Seeds 130–134 `[numerical]`:

| $\lambda$ | $f$ | $W$ (T3e) | $W$ mit Reskalierung | Evaluierungen (Median) | Vergleich: halbes $f$ (T3e) |
|---|---|---|---|---|---|
| 34 | 32 | 0/5 | **5/5** | 224k | 234k |
| 68 | 16 | 0/5 | **5/5** | 371k | 395k |
| 136 | 8 | 0/5 | **5/5** | 680k | 737k |

- **Ursache bestätigt:** Das Scheitern kommt von den absoluten Schranken
  $10^{-15}$, nicht von den Lernraten. H1 beschreibt nur, wann $C$ klein
  genug wird. Ein Deckel auf $f\,c_\mu$ ist nicht die richtige Regel. Die
  wahre Grenze für $f$ ist damit offen. Welche der Schranken entscheidet,
  ist nicht getrennt.
- **Was noch betroffen ist** (vorhandene Verläufe, ein Seed je
  Konfiguration, Erfolg aus den CSVs; Merkmal $\psi_{\max} < 10^{-13}$ zu
  irgendeinem Zeitpunkt; das zeigt Zusammentreffen, keine Ursache;
  abgestürzte Läufe haben keinen Verlauf) `[numerical]`:
  - Parameterstudie (A–E, P): keiner der Verläufe. T3a, T3c, T3d: keiner.
  - T1b: 15 von 32 gescheiterten (Rosenbrock 10, Rotated Ellipsoid 5).
  - Lernratenstudie, gescheitert: $f = 32$ auf dem Rotated Ellipsoid (L0,
    alle 3), voller Rang $f = 16$ auf Rosenbrock (L1), $\beta = 1$ (L3,
    beide), $f_d = 64$ auf Rosenbrock (L5).
  - Nicht betroffen: $f_d \ge 64$ auf dem Rotated Ellipsoid (L5).
- **Folge für den Parameterraum** `[conjecture]`: Die Obergrenze $f = 16$
  (Abschnitt 3) stützt sich auf die drei L0-Läufe mit $f = 32$, die alle
  betroffen sind. Größere $f$ könnten mit Reskalierung gehen; dann lag
  die Suche in T1 und T2 zu eng.

### T3g und T3h (10.12.2026): $W$ mit Reskalierung, größere Faktoren

Mit OK des Nutzers. Volles Budget $3\cdot10^4 n$, $n = 100$, Reskalierung
wie in T3f:
- **T3g** (10 Läufe): $W$ bei $\lambda = 68$ auf Rosenbrock, Seeds 0–9.
  Ersetzt das 0/10 aus T3b; Vergleich mit Standard und CMA-ES aus B.
- **T3h** (105 Läufe): $f_u = 16, 32, 64$ (sonst $W$) auf den sechs
  Funktionen, $\lambda = 17$, dazu DLR Standard und CMA-ES (Intervall 1).
  Neue Seeds 140–142, Rosenbrock 140–145.
- **Regel, vorab festgelegt:** Ein größeres $f$ ersetzt $f = 16$, wenn das
  geometrische Mittel von $q$ um mehr als 1,15 besser ist und die
  Nebenbedingung gegen DLR Standard hält (Abschnitt 5).

**Ergebnis** (115 Läufe, 97 + 725 s, keine Abstürze; Tabelle
`results/T3h/T3gh_table.txt`) `[numerical]`:

- **T3g:** $W$ mit Reskalierung löst Rosenbrock bei $\lambda = 68$ 10/10
  (ohne: 0/10). ERT 367k gegen 952k (Standard) und 635k (CMA-ES). Setzt
  man das in T3b ein (übrige Funktionen wie dort, ohne Reskalierung),
  wird das geometrische Mittel 0,77 statt 1,24, gegen CMA-ES $f = 4$ 1,06
  statt 1,67; die Nebenbedingung ist dann erfüllt.
- **T3h**, $q$ gegen CMA-ES:

| | Sphere | Bent-Cigar | Discus | Ellipsoid | Rot. Ell. | Rosenbrock ($k/N$) | geom. Mittel |
|---|---|---|---|---|---|---|---|
| DLR Standard | 1,02 | 1,00 | 0,96 | 1,57 | 5,34 | 0,47 (5/6) | 1,25 |
| $f = 16$ | 0,97 | 0,76 | 0,21 | 0,17 | 4,93 | 0,18 (4/6) | 0,53 |
| $f = 32$ | 0,93 | 0,79 | 0,18 | 0,13 | 4,61 | 0,07 (6/6) | **0,42** |
| $f = 64$ | 0,93 | 0,85 | 0,16 | 0,14 | 4,94 | 0,11 (5/6) | 0,46 |

  (CMA-ES löst Rosenbrock auf diesen Seeds nur 3/6; das drückt alle $q$
  dort.)
- **Nach der Regel ersetzt $f = 32$ den Wert 16:** Gewinn 1,26,
  Nebenbedingung erfüllt. **Der Gewinn ist aber nicht belastbar:** Ohne
  Rosenbrock beträgt er 1,10, ebenso über die Mediane der gelösten
  Läufe (1,11). Der Rest kommt aus 6/6 gegen 4/6 Erfolgen; alle
  Fehlschläge enden im lokalen Minimum.
- **$f = 32$ und 64 sind mit Reskalierung stabil**, auch auf dem Rotated
  Ellipsoid (je 3/3), wo $f = 32$ ohne Reskalierung in L0 scheiterte
  (anderer Seed). Das Optimum liegt flach um 32; ein weiteres Steigern
  lohnt nicht.
- Der Rotated Ellipsoid bleibt bei jedem $f$ bei $q \approx 5$.
- **Entscheidung (10.12.2026, Nutzer): Hier endet die Studie.** $f = 32$
  wird nicht auf den Seeds und Prüfachsen von T3 bewertet (wären 97
  Läufe): T3h ist Tuning nach der Bewertung und steht nicht im Plan, die
  Ergebnisse auf diesen Seeds sind schon bekannt, und der Gewinn ist
  klein. Die Wahl bleibt $W$; $f = 32$ ist nur ein Hinweis.

### T5 (10.12.2026, Ryzen): Populationsgröße und Lernrate zusammen

Ergänzung nach dem Abschlussbericht, mit OK des Nutzers. Anlass: $\lambda$
wurde nie mitgetunt (Abschnitt 1, „Nicht Ziel“). Die Begründung „Ursache
(c)“ war zu schwach: Stufe B zeigt auch DLR-eigene Effekte (Rosenbrock
7/10 → 10/10 ab $\lambda = 34$; Rang auf dem Ellipsoid 19 → 9,5). Werte
unter 17 sind nirgends getestet, und $c_\mu$ wächst mit $\lambda$, also
gehört zu jedem $\lambda$ ein eigenes $f$.

- $W$ mit $\lambda \in \{8, 12, 17, 24, 34\}$ und $f \in \{8, 16, 32\}$, alle
  mit Reskalierung (T3f); dazu DLR Standard und CMA-ES (Intervall 1) bei
  $\lambda = 17$. $n = 100$, Budget $3\cdot10^4 n$, Seeds 150–152, Rosenbrock
  150–155: 17 Konfigurationen, 357 Läufe, etwa 30–60 min `[conjecture]`.
- **Maß:** $q$ immer gegen CMA-ES mit $\lambda = 17$. Würde man gegen
  CMA-ES mit gleichem $\lambda$ normieren (wie T2b), fiele der Effekt von
  $\lambda$ zum Teil heraus.
- **Regel, vorab festgelegt:** Je $\lambda$ zählt das beste $f$. Ein
  anderes $\lambda$ als 17 lohnt sich, wenn sein geometrisches Mittel von
  $q$ um mehr als 1,15 besser ist als das beste bei $\lambda = 17$, und
  zwar **auch ohne Rosenbrock** (Lehre aus T3h: 6 Seeds dort sind zu
  wenig), und die Nebenbedingung gegen DLR Standard hält.
- Daneben: Zahl der Generationen (zählt, wenn Auswertungen parallel
  laufen) und $k/N$. `analysis/analyze_T5.py`.

**Ergebnis T5** (357 Läufe, 1339 s, keine Abstürze;
`results/T5/T5_table.txt`) `[numerical]`: **$\lambda = 17$ bleibt.** Kein
anderes $\lambda$ erreicht den Gewinn 1,15. Geometrisches Mittel von $q$
gegen CMA-ES bei $\lambda = 17$, je $\lambda$ das beste $f$:

| $\lambda$ | bestes $f$ | Mittel | Gewinn gegen 17 | ohne Rosenbrock |
|---|---|---|---|---|
| 8 | 32 | 0,594 | 1,09 | 1,05 |
| 12 | 16 | 0,598 | 1,09 | 1,07 |
| 17 | 32 | 0,649 | 1 | 1 |
| 24 | 32 | 0,635 | 1,02 | 0,92 |
| 34 | 32 | 0,732 | 0,89 | 0,81 |

(Ohne Rosenbrock ist das beste $f$ zum Teil ein anderes.)
- Das Optimum ist zwischen $\lambda = 8$ und 24 flach. Kleineres $\lambda$
  hilft am meisten auf dem Rotated Ellipsoid (bis 3,67 statt 4,93 bei
  $\lambda = 8$, $f = 8$); dort ist DLR also weiter klar schlechter als
  CMA-ES. Es kostet aber Rechenzeit, weil mehr Generationen nötig sind.
- Größeres $\lambda$ kostet Evaluierungen, auch mit passendem $f$, spart
  aber Generationen: bei $\lambda = 34$, $f = 32$ 0,5–0,7× derer von
  $\lambda = 17$, $f = 16$. Das lohnt nur, wenn Auswertungen parallel laufen.
- $f$ und $\lambda$ hängen schwach zusammen: Auf dem Ellipsoid passt bei
  $\lambda = 8$ $f = 16$, ab $\lambda = 12$ $f = 32$.
- Alle Fehlschläge enden auf Rosenbrock im lokalen Minimum (4–6 von 6
  gelöst, ohne erkennbaren Gang mit $\lambda$ außer 6/6 bei $\lambda = 34$).

### T6 und T7 (10.12.2026, Ryzen): drei weitere Parameter, Rechenzeit

Ergänzung mit OK des Nutzers, nach T5 (nacheinander, nie gleichzeitig).

**T6** um $W$ ($\lambda = 17$), alles mit Reskalierung (T3f), volles Budget,
Seeds 160–162, Rosenbrock 160–165; dazu $W$ selbst, DLR Standard und
CMA-ES: 17 Konfigurationen, 357 Läufe, etwa 30–45 min `[conjecture]`.

| Parameter | Werte | Frage |
|---|---|---|
| schnellere Varianzen, $g = g_1 = g_\mu$ | $(f_u, g)$: (16; 2,52), (16; 6,35), (6,35; 2,52), (6,35; 6,35) | In T2 auf dem Ellipsoid bis 2,4× schneller als $W$, aber auf dem Rotated Ellipsoid gescheitert. Lag das an den absoluten Schranken? |
| $c_1$, $c_\mu$ getrennt | $(f_1, f_\mu)$: (4, 16), (8, 16), (16, 4), (16, 8), (32, 16), (64, 16) | Hilft ein größeres Verhältnis $c_1 / c_\mu$ auf dem Rotated Ellipsoid (LR, L4: nur $c_1$ schnell 3,8× statt 5,8× CMA-ES), ohne anderswo zu schaden? |
| $c_c$ (Pfad $p_c$) | Faktor 0,25; 0,5; 2; 4 | noch nie getestet |

- Das Produkt $f_u g$ ist wie in T1 bei 64 gekappt. $c_c$ wirkt bei
  $\kappa = 0$ nicht auf das Intervall. Variante
  `variants/make_dlr_tunecc.py`.
- **Regel, vorab festgelegt:** wie T5. Eine Änderung lohnt sich, wenn das
  geometrische Mittel von $q$ um mehr als 1,15 besser ist als $W$, auch ohne
  Rosenbrock, und die Nebenbedingung hält. Bei 14 Varianten ist ein
  knapper Treffer Zufall zuzutrauen; er wäre auf neuen Seeds zu
  bestätigen. Getrennt berichtet: $q$ auf dem Rotated Ellipsoid.

**T7**: Wie viel schneller macht eine größere Energietoleranz den
Algorithmus? Ein Prozess, sonst keine Last, Zeit je Iteration ohne die
ersten 50 Iterationen. Toleranz 0,01, 0,1, 0,3.
- **T7a**, $n = 100$: $W$ und DLR Standard, sechs Funktionen, Seeds
  170–172 (108 Läufe).
- **T7b**, $n = 300$: $W$, Ellipsoid und Rotated Ellipsoid, Seeds 170, 171
  (12 Läufe).
- Dauer etwa 65 min `[conjecture]`. Maß: gemessene Wandzeit bis zum Ziel,
  zerlegt in Evaluierungen und Zeit je Iteration.

**Ergebnis T6** (357 Läufe, 1280 s; `results/T6/T6_table.txt`)
`[numerical]`: **Keine der 14 Änderungen lohnt sich.** Der größte Gewinn
gegen $W$ ist 1,04 ($f_1 = 32$, $f_\mu = 16$), ohne Rosenbrock 1,00; die
Schwelle ist 1,15.

- **Schnellere Varianzen ($g$):** Auf dem Ellipsoid bis 2,4× schneller
  ($q = 0{,}07$ statt 0,17). Aber drei der vier Punkte scheitern auf dem
  Rotated Ellipsoid in 0/3 Läufen, alle mit `LinAlgError`, **auch mit
  Reskalierung**. Die Vermutung, dass T2 sie nur wegen der absoluten
  Schranken verlor, ist damit widerlegt, soweit die Reskalierung diese
  Schranken umgeht (sie hält $\mathrm{tr}(C)/n$ bei etwa 1, nicht jedes
  $\psi_i$). Der vierte Punkt ($f_u = 6{,}35$, $g = 2{,}52$) ist stabil,
  aber im Mittel gleich $W$ und hat auf dem Ellipsoid Rang 26.
- **$c_1$, $c_\mu$ getrennt:** Auf dem Rotated Ellipsoid bestenfalls 4,75
  statt 4,86. Der Effekt aus L4 (nur $c_1$ schnell: 3,8) tritt bei hohem
  $c_\mu$ nicht auf; kleineres $c_\mu$ macht es dort nicht besser und kostet
  auf Discus und Ellipsoid.
- **$c_c$:** Faktor 0,25 bis 4 ändert das Mittel um höchstens 9 %;
  größeres $c_c$ schadet auf dem Rotated Ellipsoid (6,24 bei Faktor 4).

**Ergebnis T7** (120 Läufe, 1859 + 2258 s; `results/T7/T7_table.txt`)
`[numerical]`, Toleranz 0,1 gegen 0,01, Zeit bis zum Ziel:

| | Ellipsoid | Rotated Ellipsoid | Rosenbrock | geom. Mittel |
|---|---|---|---|---|
| DLR Standard, $n = 100$ | 9,5× | 0,83× | 1,2× (1/3 gelöst) | 1,45× |
| $W$, $n = 100$ | 2,0× | 1,05× | 1,14× | 1,15× |
| $W$, $n = 300$ | 6,9× | 1,7× | – | 3,4× (zwei Funktionen) |

Sphere, Bent-Cigar, Discus unverändert. Auf dem Rotated Ellipsoid braucht
$W$ 1,21× ($n = 100$) bzw. 1,60× ($n = 300$) so viele Evaluierungen; die
Nebenbedingung aus Abschnitt 5 hielte 0,1 bei $n = 300$ also nicht.
0,3 bringt nichts zusätzlich. Bei $n = 300$ auf dem Rotated Ellipsoid
schwankt die Zeit je Iteration bei gleichem Rang (1,24 gegen 1,59 ms),
die Messung war dort nicht ungestört.
