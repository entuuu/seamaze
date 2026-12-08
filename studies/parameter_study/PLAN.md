# Parameterstudie DLR-CMA-ES, Neuansatz (v0.0.13)

Stand: 18.11.2026. Dieses Dokument ersetzt `PLAN_v0012.md`. Der alte Plan und
seine Ergebnisse (`results_v0012/`, `ZWISCHENBERICHT.*`) bleiben als Archiv
erhalten. Sie gelten für seamaze `55e4c75` (v0.0.12) und werden hier nur
zitiert, wo sie eine Entscheidung begründen.

Lies dieses Dokument ganz, bevor du etwas startest.

## 1. Ziel

Den Algorithmus DLR-CMA-ES **verstehen**, ohne Gradient und auf
Standardfunktionen. Jede Auswertung soll eine Aussage der Form ermöglichen:

> Verhalten X auf Funktion Y unter Parameter Z liegt
> (a) am **Niedrigrang-Ansatz** (Darstellung $C=USU^\top+\mathrm{diag}(\psi)$, Rang),
> (b) an der **Rangwahl-Heuristik**, oder
> (c) am **CMA-ES selbst**.

Es geht nicht darum, bessere Standardwerte zu finden.

**Untersuchte Parameter** (vom Nutzer festgelegt, 18.11.2026):

| Parameter | Argument | Standard bei $n=100$ | Gibt es in CMA-ES? |
|---|---|---|---|
| Populationsgröße $\lambda$ | `number_of_individuals` | $4+\lfloor3\ln n\rfloor=17$ | ja |
| Startschrittweite $\sigma_0$ | `initial_sigma` | Studie: $0{,}3\times$ Breite des Suchbereichs | ja |
| fester / adaptiver Rang | `low_rank_is_adaptive`, `low_rank_init_dimension` | adaptiv, Start 1 | nein (CMA-ES = voller Rang) |
| Energietoleranz der Rangwahl | `low_rank_energy_tolerance` | $10^{-2}$ | nein |
| Update-Intervall | `update_interval` | DLR: $\lceil\sqrt{r/(n\,c_c)}\rceil$ (bei $\lambda=17$: 1 für $r\le3$ bis 6 für $r=n$); CMA-ES korr.: $\lceil\sqrt{1/c_c}\rceil=6$ | ja |

**Grundidee der Zuordnung.** $\lambda$, $\sigma_0$ und das Update-Intervall
gibt es auch in CMA-ES.
Für sie wird immer die Reaktion von DLR mit der Reaktion von CMA-ES korr.
verglichen:

- Gleiche Reaktion: (c).
- DLR mit vollem Rang reagiert wie CMA-ES, DLR mit kleinem Rang anders: (a).
- Der feste Rang reagiert wie CMA-ES, der adaptive anders: (b).

Rang und Toleranz gibt es nur in DLR. Sie werden gegen den vollen Rang
(Bezug für (a)) und gegen den besten festen Rang (Bezug für (b)) gemessen.

## 2. Feste Regeln

1. Nur in `studies/parameter_study/` arbeiten. Die Bibliothek `seamaze/` nicht
   ändern. Varianten nur als Kopie in `variants/`, erzeugt durch
   `make_*.py`.
2. Branch `parameter-study`. Er enthält upstream `9c36985` (v0.0.13) per
   Merge. Commits nur auf Wunsch, nie auf `master`. Pushen nur nach
   `origin` (Fork github.com/entuuu/seamaze), nie nach `upstream`
   (github.com/pyanno4rt/seamaze), nie force-pushen. Die Push-URL von
   `upstream` ist gesperrt; das ist eine lokale Git-Einstellung und muss
   **auf jedem Rechner** gesetzt sein:
   `git remote set-url --push upstream no_push`. Prüfen mit
   `git remote -v`: Die Zeile `upstream ... (push)` muss `no_push` zeigen.
   Auf dem Laptop (i5-10210U) fehlte sie bis 01.12.2026.
3. **CMA-ES-Bezug ist die Bibliotheks-`CMAES`.** Sie enthält seit `ec782a1` die
   Korrektur des $p_\sigma$-Pfads (Hansen, arXiv:1604.00772, Gl. (31)) und ist
   bitgleich mit der früheren Kopie (`archiv_9c36985/variants/`). Das Label
   `CMA-ES korr.` bleibt, damit fertige Läufe erkannt werden.
4. Keine rotierten Zusatzfunktionen (Klasse `Rotated` in `study.py`). Nur
   auf ausdrücklichen Wunsch.
5. Nie zwei Studienläufe gleichzeitig. Dieser Rechner: Ryzen 5 2600, 6
   physische Kerne, also **5 Prozesse**.
6. Vor Läufen über etwa 1 h dem Nutzer Umfang und Dauer nennen und auf sein
   Okay warten. Lange Läufe im Hintergrund.
7. Mit dem Nutzer auf Deutsch. Ergebnisse knapp, mit Zahlen.
8. Keine Diagnosen außerhalb dieses Plans ohne Rückfrage. Der alte Plan ist
   daran gescheitert, dass er in Diagnosen abgedriftet ist.
9. Nach jeder Stufe: auswerten, dem Nutzer berichten und auf sein Okay
   warten, bevor die nächste Stufe startet.
10. Ein Label nie für eine geänderte Konfiguration wiederverwenden. Fertige
    Läufe werden über `label|function|n|seed` übersprungen.

## 3. Versuchsaufbau (gilt für alle Stufen)

| Größe | Wert | Begründung |
|---|---|---|
| Code-Stand | seamaze `ec782a1` (upstream develop) | CMA-ES-Fix und Whitening, ohne Woodbury-Regularisierung (Abschnitt 10) |
| Dimension | $n=100$ | wie bisher; Skalierung höchstens am Ende (Stufe E) |
| Ziel | $f<10^{-8}$ | Erfolg |
| Budget | $3\cdot10^4\,n=3\cdot10^6$ Evaluierungen | Mit $\lambda$ bis $8\times$ reichte $10^4n$ nicht (v0.0.12: Rosenbrock $\lambda=136$ 1/5, Budgetende) |
| **Update-Intervall** | DLR: **adaptiv** (Standard, Argument nicht setzen); CMA-ES korr.: 1 | siehe unten |
| Bootstrap | Standard (32, 0,95) | nicht Gegenstand der Studie |
| Abbruch | `tolerance=0.0`, `sigma_threshold=1e-14` | Plateau-Abbruch aus |
| Zeitgrenze | Sicherheitsnetz, $3\times$ `wall_cap(n)` | |
| Startpunkt | gleichverteilt in den Schranken, `default_rng(10000+seed)` | gleich für alle Konfigurationen eines Seeds |
| $\sigma_0$ (außer Stufe C) | $0{,}3\times$ Breite des Suchbereichs | wie bisher |
| Seeds | 0–4; Rosenbrock 0–9 | Rosenbrock hängt stark am Startpunkt |
| Gradient, Schranken | nicht verwendet | Ziel ist der Mechanismus |

**Update-Intervall.**

- DLR läuft in allen Stufen so, wie der Algorithmus gebaut ist: Das
  Intervall $\lceil\sqrt{r/(n\,c_c)}\rceil$ wird bei jeder Rangänderung neu
  berechnet `[code]`. Es hängt damit vom Rang ab und über $c_c$ (via
  $\mu_{\rm eff}$) auch von $\lambda$. Diese Kopplung ist Teil des
  Mechanismus und wird nicht weggeschaltet.
- Damit sichtbar bleibt, wie viel eines Effekts über das Intervall läuft,
  wird pro Lauf das **mittlere Intervall** in die CSV geschrieben (Spalte
  `mean_interval`) und im Verlauf mitprotokolliert.
- Wo das zur Zuordnung nötig ist, läuft dieselbe Konfiguration zusätzlich
  mit Intervall 1 als **Kontrolle**. Das betrifft Stufe A und die Stufe E.
- CMA-ES korr. läuft als Bezug mit Intervall 1. So aktualisiert Hansens
  Algorithmus $C$ (Tutorial, Anhang A, Gl. (47), jede Generation) `[paper]`.
  Das Bibliotheks-Standardintervall 6 ist eine Implementierungsentscheidung
  von seamaze und läuft nur zur Einordnung in Stufe E mit.

**Funktionen** (alle aus `seamaze.benchmarks`, Schranken nur für Startpunkt
und $\sigma_0$):

| Funktion | Rolle |
|---|---|
| Sphere | Kontrolle: keine Struktur, Rang sollte 1 bleiben |
| Bent-Cigar, Discus | eine dominante Richtung (achsenparallel) |
| Ellipsoid | achsenparallel, voll konditioniert; bisher wuchs der Rang trotzdem |
| Rotated Ellipsoid ($\sum_i(\sum_{j\le i}x_j)^2$) | nicht separabel, braucht Korrelationen |
| Rosenbrock | nicht separabel, lokales Minimum bei $f\approx3{,}99$ |
| Rastrigin | multimodal; $\lambda$ und $\sigma_0$ sind hier die klassischen Hebel |

**Kennzahlen** pro (Konfiguration, Funktion):

- Erfolge $k$ von $N$ Läufen.
- Evaluierungen bis zum Ziel: Median der erfolgreichen Läufe.
- ERT = Summe der Evaluierungen aller Läufe / Erfolge.
- Laufzeit: Median, nur grob vergleichbar (parallele Läufe).
- Rang: mittlerer, maximaler und Endrang.
- Rastrigin: Erfolge und Median von $f$.

**Verläufe.** Für Seed 0 jeder Konfiguration alle 10 Iterationen
Evaluierungen, $f_{\rm best}$, $\sigma$, Rang und $\min\psi/\max\psi$ in
`results/traces/<stufe>/` speichern. Der Callback darf nur Attribute lesen
und nichts aufrufen. `MonitorDLRCMAES` ist ungeeignet: Er zieht Zufallszahlen
aus dem numba-Generator und ändert damit den Lauf (CLAUDE.md, Abschnitt 8.1).
In Stufe 0 prüfen, dass Läufe mit und ohne Verlauf identisch sind.

**Effektschwelle.** In v0.0.12 streuten die Evaluierungen zwischen Seeds um
2–8 % auf glatten Funktionen und um 31 % auf Rosenbrock `[numerical]`.
Deshalb gelten Faktoren erst ab $1{,}15$ bzw. unter $0{,}87$ als Effekt; auf
Rosenbrock erst ab $1{,}3$, dort zusätzlich die Erfolgszahlen nennen.

## 4. Stufen

Reihenfolge: 0 → A → B → C → D → E, danach optional F. Zu jeder Stufe gibt
es eine Leitfrage. Die Auswertung muss sie beantworten.

### Stufe 0: Vorbereitung (kurz, keine Erkenntnisse)

1. `study.py` aufräumen: alte Stufen (`stage1` bis `stage3`, `ladder`,
   `rotpilot`) in eine Datei `study_v0012.py` verschieben, damit `study.py`
   nur die neuen Stufen enthält. `run_study.py` entsprechend anpassen.
2. Konfigurationen A–E als Funktionen `stageA_configs()` usw. anlegen.
   Label-Schema: `<solver> | lam=<λ> | s0=<faktor> | <rang> | tol=<tol> |
   int=<k>`, z. B. `DLR | lam=34 | s0=0.3 | adaptive | tol=0.01 | int=1`.
   So bleibt jedes Label eindeutig, und Stufen können Läufe anderer Stufen
   mitverwenden.
3. Verlaufs-Callback einbauen (Abschnitt 3; zusätzlich `_update_interval`
   protokollieren) und prüfen, dass er die Ergebnisse nicht ändert. In
   `run_single` die Spalte `mean_interval` ergänzen (Mittel von
   `_update_interval` über alle Iterationen; bei CMA-ES der feste Wert).
4. `run_study.py repro` und Identität `dlr_variant_ident` gegen die
   Bibliothek prüfen (am 18.11.2026 schon bestanden, nach Änderungen an
   `study.py` wiederholen).
5. **Zeitpilot:** je ein Lauf der teuersten Kombinationen (Seed 0):
   - DLR adaptiv und CMA-ES korr. auf Ellipsoid, Rosenbrock und Rastrigin mit
     $\lambda=17$;
   - DLR adaptiv auf Rastrigin mit $\lambda=544$;
   - DLR voller Rang auf dem Ellipsoid.
   
   Daraus die Dauer jeder Stufe schätzen und in Abschnitt 5 eintragen.

### Stufe A: Rang (Referenzleiter)

**Leitfrage:** Was kostet oder bringt der Niedrigrang-Ansatz bei
Standard-$\lambda$ und Standard-$\sigma_0$? Wie nah kommt die adaptive Rangwahl
an den besten festen Rang heran?

Alle DLR-Konfigurationen laufen zweimal: mit adaptivem Intervall (so wie der
Algorithmus arbeitet) und mit Intervall 1 (Kontrolle).

| Konfiguration | Zweck |
|---|---|
| CMA-ES korr. (Intervall 1) | Bezug (c) |
| DLR voller Rang ($r=n$, fest) | Kosten der Darstellung ohne Rangbeschränkung |
| DLR fester Rang $r\in\{1,2,5,10,25,50\}$ | Effekt des Ranges, Bezug für (a) |
| DLR adaptiv, tol $=10^{-2}$, adaptives Intervall | **= DLR-Standardeinstellung** |

Funktionen: alle sieben. Rastrigin nur mit CMA-ES korr., vollem Rang und
adaptivem Rang.

Zuordnung (Faktor = Evaluierungen / Evaluierungen des Bezugs). Die erste
Spalte vergleicht immer gleiche Intervallart (adaptiv mit adaptiv, 1 mit 1):

| Beobachtung | Zuordnung |
|---|---|
| CMA-ES korr. scheitert oder braucht fast das ganze Budget | (c) |
| voller Rang (Intervall 1) / CMA-ES > 1,15 | Darstellung $USU^\top+\mathrm{diag}(\psi)$, also (a) im weiteren Sinn |
| bester fester Rang / voller Rang > 1,15 | (a) Niedrigrang kostet |
| bester fester Rang / voller Rang < 0,87 | Niedrigrang hilft |
| adaptiver Rang / bester fester Rang > 1,15 | (b) Rangwahl |
| Konfiguration mit adaptivem Intervall / dieselbe mit Intervall 1 > 1,15 | (b) Intervall-Automatik; Höhe hängt am Rang, deshalb je Rang angeben |

Plots: (1) Leiter: ein Panel je Funktion, x = Konfiguration, y =
Evaluierungen (log), adaptives Intervall und Intervall 1 als zwei Marker
nebeneinander, Einzelläufe als Punkte. (2) Evaluierungen über festen Rang,
eine Linie je Funktion, durchgezogen = adaptives Intervall, gestrichelt =
Intervall 1; waagerechte Marke für adaptiven Rang. (3) Rang- und
Intervallverlauf der Standardeinstellung (Seed 0) je Funktion.

Umfang: (1 CMA-ES + 8 DLR × 2 Intervallarten) × (5 Funktionen × 5 Seeds +
Rosenbrock × 10) + (1 + 2 × 2) × Rastrigin × 5 ≈ **620 Läufe**.

### Stufe B: Populationsgröße $\lambda$

**Leitfrage:** Reagiert DLR auf $\lambda$ wie CMA-ES? Ändert $\lambda$ den
gewählten Rang?

Ein Mechanismus ist plausibel `[code]`: Die Bootstrap-Rauschschwelle der
Rangwahl wird aus den $\lambda$ gewichteten Schritten gebildet. Mehr
Stichproben pro Generation sollten den Rang-$\mu$-Term weniger verrauschen und
damit die Schwelle und den Rang ändern `[conjecture]`.

| Größe | Werte |
|---|---|
| $\lambda$ | 17 (aus Stufe A), 34, 68, 136; Rastrigin zusätzlich 272, 544 |
| Konfigurationen | CMA-ES korr.; DLR voller Rang; DLR adaptiv (tol $10^{-2}$, = Standard); DLR fester Rang $r^\*$ = bester fester Rang aus Stufe A (je Funktion, mit adaptivem Intervall; bei Gleichstand den kleineren) |
| Intervall | DLR adaptiv, CMA-ES korr. 1 (Abschnitt 3) |
| Funktionen | alle sieben; Rastrigin ohne $r^\*$ |

Zuordnung: Verhältnis DLR / CMA-ES je $\lambda$.

- Ist es über $\lambda$ konstant (innerhalb der Effektschwelle), wirkt
  $\lambda$ wie in CMA-ES, also (c).
- Ändert sich das Verhältnis nur bei adaptivem Rang, liegt es an der
  Rangwahl (b).
- Ändert es sich auch bei festem Rang, liegt es an der Darstellung (a).
- $\lambda$ ändert über $c_c$ auch das adaptive Intervall `[code]`. Deshalb
  immer `mean_interval` mit angeben. Ändert sich das Intervall stark mit
  $\lambda$, ist der Intervall-Anteil mit den Faktoren aus Stufe A
  abzuschätzen und als Vermutung zu kennzeichnen.

Plots: (1) Evaluierungen über $\lambda$, ein Panel je Funktion, eine Linie
je Konfiguration (CMA-ES gestrichelt). (2) Mittlerer Rang und mittleres
Intervall über $\lambda$ (nur adaptiv). (3) Rastrigin: Median $f$ und
Erfolge über $\lambda$.

Umfang: 3 neue $\lambda$ × 4 Konfigurationen × (5×5 + 10) + 5 neue
$\lambda$-Werte × 3 × Rastrigin × 5 ≈ **495 Läufe**.

### Stufe C: Startschrittweite $\sigma_0$

**Leitfrage:** Hängt DLR stärker von $\sigma_0$ ab als CMA-ES? Ändert ein
falsch gewähltes $\sigma_0$ den Rangverlauf, etwa weil die Anfangsphase mit
Schrittweitenanpassung Korrelationen vortäuscht?

| Größe | Werte |
|---|---|
| $\sigma_0$ / Breite | 0,001; 0,01; 0,1; 0,3 (aus Stufe A); 1; 3 |
| Konfigurationen | CMA-ES korr.; DLR voller Rang; DLR adaptiv (= Standard) |
| Intervall | DLR adaptiv, CMA-ES korr. 1 |
| $\lambda$ | 17 |
| Funktionen | alle sieben |

Zuordnung wie in Stufe B (Verhältnis DLR / CMA-ES je $\sigma_0$).

Plots: Evaluierungen über $\sigma_0$ (log-x), ein Panel je Funktion. Dazu
Rangverlauf (Seed 0) für das kleinste und das größte $\sigma_0$ auf
Ellipsoid und Rotated Ellipsoid.

Umfang: 5 neue $\sigma_0$ × 3 × (6×5 + 10) ≈ **600 Läufe**. Bei langer
Dauer (Stufe 0) zuerst nur 0,01 / 1 / 3 rechnen.

### Stufe D: Energietoleranz (nur adaptiver Rang)

**Leitfrage:** Wie steuert die Toleranz den Rang, und hängt die Wirkung von
$\lambda$ ab? Erreicht eine passende Toleranz den besten festen Rang aus
Stufe A?

| Größe | Werte |
|---|---|
| tol | $10^{-3}$; $10^{-2}$ (aus Stufe A/B); $5\cdot10^{-2}$; $10^{-1}$; $3\cdot10^{-1}$ |
| $\lambda$ | 17 und 68 |
| Intervall | adaptiv |
| Funktionen | Ellipsoid, Rotated Ellipsoid, Rosenbrock, Rastrigin, Bent-Cigar (Kontrolle) |

Die Toleranz wirkt auf zwei Wegen: direkt über den Rang und indirekt über das
vom Rang abhängige Intervall `[code]`. Beides gehört zum Algorithmus. Die
Auswertung nennt deshalb immer Rang und mittleres Intervall zusammen.

Zuordnung: Erreicht eine Toleranz bei allen Funktionen den besten festen Rang
(Faktor ≤ 1,15), ist der Standardwert das Problem, (b) behebbar. Braucht jede
Funktion eine andere Toleranz, ist es eine Grenze der Heuristik, (b)
strukturell.

Plots: Heatmap tol × $\lambda$ je Funktion: Evaluierungen relativ zum besten
festen Rang (mit adaptivem Intervall), mittlerer Rang und mittleres Intervall
als Zahlen in der Zelle.

Umfang: 4 neue tol × 2 $\lambda$ × (4×5 + 10) ≈ **240 Läufe** (tol $10^{-2}$
kommt aus Stufe A und B).

### Stufe E: Update-Intervall

**Leitfrage:** Wie viele Evaluierungen kostet ein seltenes Kovarianz-Update,
und wie viel Rechenzeit spart es? Ist der Verlust in DLR derselbe wie in
CMA-ES? Ist die DLR-Automatik ein guter Kompromiss?

Der Kern dieser Stufe ist ein Kompromiss zwischen Evaluierungen und
Rechenzeit. Deshalb muss die Rechenzeit hier sauber gemessen werden (siehe
unten).

| Größe | Werte |
|---|---|
| Intervall | adaptiv und 1 (beide aus Stufe A); neu: fest 2, 5, 10 |
| Konfigurationen | CMA-ES korr.; DLR voller Rang; DLR adaptiv (tol $10^{-2}$); DLR fester Rang $r^\*$ (aus Stufe A) |
| $\lambda$, $\sigma_0$ | Standard |
| Funktionen | alle sieben; Rastrigin nur CMA-ES korr. und DLR adaptiv |

Bei CMA-ES korr. ist das Bibliotheks-Standardintervall $\lceil\sqrt{1/c_c}\rceil=6$
(nicht rangabhängig). Es läuft hier zusätzlich mit. Bei DLR ergibt das
adaptive Intervall beim vollen Rang ebenfalls 6, bei kleinem Rang 1.

**Saubere Zeiten:** Zusätzlich eine Zeitstufe `stageE_timing`: Seed 0, nur
Ellipsoid, Rotated Ellipsoid und Bent-Cigar, alle Intervalle und
Konfigurationen, mit **1 Prozess** auf sonst unbelastetem Rechner. Nur diese
Zeiten für Aussagen zur Rechenzeit verwenden.

Zuordnung:

| Beobachtung | Zuordnung |
|---|---|
| Faktor (Intervall $k$ / Intervall 1) bei DLR voller Rang ≈ bei CMA-ES korr. | Verlust durch seltene Updates ist (c) |
| Faktor bei DLR fester Rang $r^\*$ deutlich anders als bei vollem Rang | Darstellung / Rang ändert die Empfindlichkeit, (a) |
| DLR adaptiv mit adaptivem Intervall deutlich schlechter als mit dem besten festen Intervall (Evaluierungen bzw. Zeit) | Intervall-Automatik, (b) |

Plots: (1) Evaluierungen über Intervall, ein Panel je Funktion, eine Linie je
Konfiguration. (2) Kompromiss: x = Rechenzeit (aus `stageE_timing`), y =
Evaluierungen, ein Punkt je Intervall, je Funktion ein Panel. (3)
Rangverlauf DLR adaptiv (Seed 0) für Intervall 1 und auto, weil die
Rangwahl nur bei Updates läuft.

Umfang: 3 neue Intervalle × 4 Konfigurationen × (5×5 + 10) + CMA-ES
Intervall 6 × 35 + 4 × 2 × Rastrigin × 5 ≈ **500 Läufe**, dazu
`stageE_timing` ≈ 70 Läufe sequenziell.

### Stufe R: Nachtrag Rotated Ellipsoid mit Intervall 1 (27.11.2026)

**Leitfrage:** In B und C wächst der Abstand DLR / CMA-ES auf dem Rotated
Ellipsoid mit $\lambda$ und $\sigma_0$. Dort lief DLR nur mit adaptivem
Intervall. Liegt das Wachstum an der Darstellung (a) oder am Intervall (b)?

| Größe | Werte |
|---|---|
| Funktion | Rotated Ellipsoid |
| Intervall | 1 (adaptiv kommt aus B und C, $\lambda=17$ / $\sigma_0=0{,}3$ mit Intervall 1 aus A) |
| $\lambda$ ($\sigma_0=0{,}3$) | 34, 68, 136: DLR voller Rang, adaptiv, $r^\*=50$ |
| $\sigma_0$ ($\lambda=17$) | 0,001 und 3: DLR voller Rang, adaptiv |

Zuordnung: Wächst der Abstand auch mit Intervall 1 und bei festem Rang, ist
es (a). Bleibt er mit Intervall 1 flach, ist es das Intervall (b).
Umfang 65 Läufe. Auswertung `analysis/analyze_R.py`.

### Stufe F (optional, nach Rückfrage): Skalierung

Nur wenn A–D einen klaren Befund liefern, der von $n$ abhängen könnte. Dann
$n\in\{30,100,300\}$ für die zwei bis drei aussagekräftigsten
Konfigurationen. Für $n=300$ rechnet ein Lauf 1–2 h (Pilot v0.0.12)
`[numerical]`.

## 5. Zeitplan

| Stufe | Läufe | Dauer (5 Prozesse) |
|---|---|---|
| 0 | Pilot 10 (Stufe `P`) | 6 min (erledigt 18.11.2026) |
| A | ~620 | 2–3 h |
| B | ~495 | 2–3 h |
| C | ~600 | 2–3 h |
| D | ~240 | 1–1,5 h |
| E | ~500 + 70 sequenziell | 2–3 h + ~1 h |

Schätzung aus dem Zeitpilot (Seed 0, 5 Prozesse parallel, `results/P/`). Die
teuersten Einzelläufe dauerten:
- Läufe bis zum vollen Budget: Rastrigin 265–315 s (CMA-ES korr. und DLR,
  $\lambda=17$), Rastrigin mit $\lambda=544$ 103 s, Rosenbrock im lokalen
  Minimum 180 s.
- Ellipsoid mit Erfolg: 17–87 s. Bei Intervall 1 kostete eine Iteration
  4,3 ms mit vollem Rang, 1,4 ms mit adaptivem Rang und 1,9 ms bei CMA-ES
  korr.

Ergebnisse nach `csv_data/results/<stufe>/<stufe>.csv`, Logs nach `results/logs/`,
Verläufe nach `csv_data/results/traces/<stufe>/`. `csv_data/` (alle CSV-Dateien,
auch die der archivierten Stände, in gleicher Ordnerstruktur) steht in
`.gitignore` und liegt nur lokal; Skripte in `archiv_*` kennen den Ordner nicht.

## 6. Plots (gilt für alle Stufen)

- Ein Plot pro Aussage. Den Satz, den der Plot belegen soll, vorher
  aufschreiben und als Titel verwenden.
- Keine Linien oder Panels, die nichts zeigen (z. B. alle Werte bei 1,0,
  mittlerer Rang bei festem Rang). Keine leeren x-Positionen.
- Log-Achsen mit festen Marken (0,25 / 0,5 / 1 / 2 / 4 bzw. 10k / 100k / 1
  Mio.), keine Beschriftung der Form „6 × 10⁻¹“.
- matplotlib mit `Agg`, 150 dpi, dezente Gitter, ohne obere und rechte
  Rahmenlinie. Feste Farbe und fester Marker je Funktion bzw.
  Konfiguration. Jeden Plot nach dem Erzeugen ansehen.

## 7. Abschlussbericht

Nach Stufe E, auf Deutsch, als `BERICHT.md` (+ PDF bei Bedarf):

1. Zuordnungstabelle Funktion × Parameter → (a)/(b)/(c).
2. Je Parameter die zwei bis drei wichtigsten Befunde mit Zahlen.
3. Vergleich mit v0.0.12, wo dieselbe Frage dort beantwortet wurde
   (`results_v0012/`).
4. Offene Fragen, getrennt nach Befund und Vermutung.
5. Pfade der Plots und Tabellen.

## 8. Bekannte Fallstricke

- **Reproduzierbarkeit:** `run_single` setzt `np.random.seed(seed)` und den
  numba-Generator (`_seed_numba`). Nicht entfernen; `random_state` allein
  reicht nicht (CLAUDE.md, Abschnitt 8.1).
- **Monitore ändern den Lauf**, siehe Abschnitt 3 (Verläufe).
- **numba-Kompilierung:** Die ersten Ergebnisse kommen erst nach 1–3 min, das
  Log bleibt so lange leer.
- **numba-Version:** v0.0.13 verlangt `numba>=0.68.1`, installiert ist
  0.68.0. Tests und Läufe funktionieren; ein Upgrade nur auf Wunsch.
- **Ruhezustand:** `run_study.py` verhindert ihn unter Windows für die Dauer
  des Laufs. Zusätzlich am 18.11.2026 auf Wunsch des Nutzers im
  Energieschema „AMD Ryzen Balanced“ abgeschaltet
  (`powercfg /change standby-timeout-ac 0`, ebenso `-dc`). Vorher: 15 min
  Netz, 10 min Akku. Nach der Studie zurücksetzen mit
  `powercfg /change standby-timeout-ac 15` und
  `powercfg /change standby-timeout-dc 10`.
- **CMA-ES korr.** kann zusätzlich mit `NO_EFFECT_AXIS` abbrechen. Vor dem
  Deuten eines Misserfolgs die Spalte `stop` prüfen.
- **Rosenbrock:** Ob ein Lauf im lokalen Minimum landet, hängt am Startpunkt.
  In v0.0.12 verschwand das mit $\lambda\ge34$ (5/5 statt 3/5)
  `[numerical]`. In Stufe B gezielt darauf achten.
- **Befund und Vermutung trennen.** Ursachen, die kein eigener Lauf belegt,
  im Bericht als Vermutung kennzeichnen.

## 9. Befehle

Aus `studies/parameter_study/`:

```
../../.venv/Scripts/python.exe run_study.py <stufe> 5 <seeds> > results/logs/<stufe>.log 2>&1
../../.venv/Scripts/python.exe run_study.py repro
../../.venv/Scripts/python.exe progress.py <stufe> <seeds>
```

Fortsetzen: denselben Befehl erneut starten.

## 10. Ergebnisse (laufend ergänzen)

> **Code-Stand: upstream `ec782a1`** (seit 25.11.2026, vom Nutzer gewählt).
> Neuere upstream-Commits sind bewusst nicht gemergt: Die
> Woodbury-Regularisierung aus `968ee8f` liefert bei Null-Eigenwerten im Kern
> falsche Werte (`diagnostics/version_0b77d7d/`). `7e9f4a4` enthält außerdem
> ~5100 versehentlich eingecheckte Dateien (`rank_rule_study/`).
> Sicherung des alten Branches: `backup/parameter-study-0b77d7d` (lokal).
>
> Läufe mit adaptivem Rang in A (80) und B (130) sind auf `ec782a1` neu
> gerechnet, alle übrigen stammen von `9c36985`. Für diese ist der Code
> gleich: 72 von 72 Kontrolläufen bitgleich
> (`diagnostics/version_ec782a1/`). Alter Stand: `results_9c36985/`.

### Stufe A (620 Läufe; adaptive Läufe neu gerechnet 25.11.2026)

Dateien: `results/A/A_table.txt`, `A_summary.csv`, `r_star.json`,
`plots/`. Alles `[numerical]`, soweit nicht anders markiert.

- Voller Rang mit Intervall 1 gegen CMA-ES: 0,96–1,00×, außer Ellipsoid 0,68×
  und Rotated Ellipsoid 3,45×, also (a).
- Das adaptive Intervall kostet beim vollen Rang (Intervall 6) Bent-Cigar
  2,5×, Discus 4,2×, Ellipsoid 4,8×, Rosenbrock 1,7×; bei festem Rang wächst
  der Faktor mit dem Rang, also (b). Vergleich mit CMA-ES in Stufe E.
- Rangwahl (Whitening): Auf dem Ellipsoid wächst der mittlere Rang auf 19
  (adaptives Intervall) bzw. 24 (Intervall 1), vor dem Whitening ~4–5. Das
  kostet 2,25× bzw. 1,32× gegenüber r = 1, und die Laufzeit steigt von 17 auf
  120 s (grobe Zeiten), also (b).
- Rotated Ellipsoid: Rang 4–5; adaptiv / bester fester Rang (r = 50) 1,21×
  (auto) bzw. 1,38× (Intervall 1), also (b).
- Rosenbrock: adaptiv 7/10 wie r = 1, feste Ränge ≥ 2 8–10/10, CMA-ES 8/10.
  Bei 10 Seeds nicht belastbar. Mit Intervall 1 sinken die Evaluierungen mit
  dem festen Rang bis auf CMA-ES-Niveau.
- Rastrigin: alle 0/5, Median f 241–270, also (c).
- r* (adaptives Intervall) unverändert: Rotated Ellipsoid 50, Rosenbrock 5,
  sonst 1.

### Stufe B (495 Läufe; adaptive Läufe neu gerechnet 25.11.2026)

Dateien: `results/B/B_table.txt`, `B_summary.csv`, `plots/`.

- Sphere, Bent-Cigar, Discus: DLR Standard / CMA-ES 0,97–1,01 über
  λ = 17…136, also (c). Voller Rang (Intervall 5–6) dort bis 4,1×.
- Ellipsoid: DLR Standard / CMA-ES 1,56 → 1,32, r* = 1 0,69 → 0,84. Der
  adaptive Rang fällt mit λ von 19 auf 9,5. Die Vermutung, λ ändere über die
  Bootstrap-Schwelle den Rang, passt hier dazu `[conjecture]`: den Mechanismus
  habe ich nicht getrennt gemessen.
- Rotated Ellipsoid: der Abstand wächst mit λ, Standard 5,8 → 10,1, voller
  Rang 4,9 → 8,4, r* = 50 4,8 → 9,3. Spricht für die Darstellung (a), bleibt
  Vermutung: für λ > 17 gibt es keinen DLR-Lauf mit Intervall 1.
  → Geklärt in Stufe R: (a), der Abstand wächst auch mit Intervall 1.
- Rosenbrock: ab λ = 34 schafft DLR Standard 10/10 (vorher 7/10); DLR /
  CMA-ES 1,68 → 1,20.
- Rastrigin: kein Erfolg, f fällt mit λ bei allen ähnlich, also (c); DLR
  Standard liegt ab λ = 34 12–28 % über CMA-ES, bei λ = 544 74 % (5 Seeds,
  nicht belastbar). Der Rang steigt bei λ ≥ 272 nicht mehr (2–3 statt 19/38).

### Stufe C (600 Läufe, 25.11.2026, 2 h 20 min)

Dateien: `results/C/C_table.txt`, `C_summary.csv`, `plots/`. Alles
`[numerical]`, soweit nicht anders markiert. Spanne = größter / kleinster
Median der Evaluierungen über $\sigma_0$ = 0,001…3 × Breite.

- Sphere, Bent-Cigar, Discus: Spanne 1,04–1,21 bei allen drei Verfahren, DLR
  Standard / CMA-ES 0,96–1,02 bei jedem $\sigma_0$. Voller Rang (Intervall 6)
  konstant 2,4× bzw. 4× auf Bent-Cigar und Discus.
- Ellipsoid: Spanne 1,07 (CMA-ES), 1,06 (voll), 1,13 (Standard). DLR Standard
  / CMA-ES 1,55–1,64, also kaum von $\sigma_0$ abhängig.
- Rotated Ellipsoid: einzige Funktion mit deutlich größerer Abhängigkeit bei
  DLR. Spanne CMA-ES 1,13, voller Rang 1,27, Standard 1,43; DLR Standard /
  CMA-ES 4,6 → 6,0. Kleinstes gegen größtes $\sigma_0$: alle 5 Seeds
  getrennt, bei beiden DLR-Varianten. Der volle Rang zeigt den Anstieg auch
  (4,4 → 5,1), die Rangwahl allein erklärt ihn also nicht. Ob Darstellung (a)
  oder Intervall (b), ist offen: kein DLR-Lauf mit Intervall 1 in Stufe C.
  → Geklärt in Stufe R: Intervall und Rangwahl (b); voller Rang mit
  Intervall 1 bleibt fast flach.
- Rosenbrock: Evaluierungen unabhängig von $\sigma_0$ (Spanne ≤ 1,03).
  Erfolge über alle $\sigma_0$: CMA-ES 50/60, voll 54/60, Standard 48/60; alle
  28 Fehlläufe enden bei f = 3,987. Standard hat 5/10 bei $\sigma_0$ = 3 und
  28/30 gegen 20/30 (≤ 0,1 gegen ≥ 0,3); die Teilung ist nachträglich
  gewählt, bei 10 Seeds je Punkt nicht belastbar.
- Rastrigin: 0/90. Median f ≈ 820 bei $\sigma_0$ ≤ 0,01, ≈ 260–300 ab 0,1,
  bei allen drei Verfahren, also (c).
- Rangverlauf (Seed 0): in den ersten 10000 Evaluierungen bei jedem
  $\sigma_0$ Rang 1–2 (Mittel ≤ 1,24). Kein Hinweis, dass ein falsches
  $\sigma_0$ früh Rang vortäuscht. Ellipsoid: ähnlicher Verlauf für
  alle $\sigma_0$. Rotated Ellipsoid: 10–11 am Ende bei 0,001, 4–5 bei 3;
  über 5 Seeds (Endrang-Median 8 / 8 / 7 / 6 / 8 / 5) nicht monoton.
- Zeiten über $\sigma_0$ nicht verglichen: $\sigma_0$ = 0,3 lief in Stufe A
  unter anderer Last.

### Stufe D (240 Läufe, 26.11.2026, 68 min)

Dateien: `results/D/D_table.txt`, `plots/heatmap.png`; CSV in
`csv_data/results/D/`. Alles `[numerical]`, soweit nicht anders markiert.
Bezug: fester Rang r* (Stufe A) beim selben λ, adaptives Intervall.

- Keine Toleranz erreicht überall r* (Faktor ≤ 1,15): Der Ellipsoid braucht
  tol ≥ 0,1 (1,00 / 1,03 bei λ = 17 / 68; bei 0,001 2,75 / 2,21), der Rotated
  Ellipsoid tol = 0,001 (1,04 / 1,06; bei 0,1 1,41 / 1,58). Nach dem
  Kriterium aus Stufe D also (b) strukturell: Die Funktionen ziehen die
  Toleranz in entgegengesetzte Richtungen.
- Mittlerer Rang über tol = 0,001 → 0,3: Ellipsoid 39,6 → 1,9, Rotated
  Ellipsoid 8,6 → 1,9 (λ = 17). Das Intervall folgt dem Rang (3,6 → 1,0).
  Ellipsoid bei 0,001 dauert 311 s statt 13 s.
- λ = 68 senkt den Rang bei gleicher Toleranz (Ellipsoid 0,01: 19,3 → 14,0),
  wie in Stufe B. Die beste Toleranz je Funktion ändert sich dadurch nicht.
- Rosenbrock: λ = 17 bei jeder Toleranz 7/10, immer dieselben Seeds 0, 3, 4
  ohne Erfolg (f = 3,987); r* = 5 hatte 10/10. Erfolgreiche Läufe brauchen
  0,84–1,04× r*. λ = 68: 10/10, 0,74–0,91×.
- Bent-Cigar: unabhängig von tol (Rang 1,6, Faktor 0,99–1,01).
- Rastrigin: f am Ende je Seed für alle Toleranzen gleich. Seed 0: Der
  Endwert ist nach 18190 von 3 Mio. Evaluierungen erreicht, bei Rang 1 und
  $\sigma \approx 2{,}7\cdot10^{-6}$; die Toleranz wirkt erst danach. Bis
  zur ersten Rangänderung sind Läufe mit verschiedener Toleranz identisch,
  weil tol nur in die Rangwahl eingeht `[code]`.
- Folge für den Aufbau `[numerical]` (Seed 0), für alle Seeds nicht
  geprüft: Läufe, die in einem lokalen Minimum stecken (Rastrigin,
  Rosenbrock-Fehlläufe), laufen wegen `tolerance = 0` bis zum Budget weiter.
  Ränge und Zeiten dieser Läufe beschreiben vor allem die Stagnation. Das
  betrifft die Rangangaben zu Rastrigin in A–C und den Titel „Rosenbrock im
  lokalen Minimum bis 18" in Stufe A.

### Stufe E, Evaluierungen (490 Läufe, 26.11.2026, 73 min)

Dateien: `results/E/E_table.txt`, `plots/interval.png`, `plots/rank.png`;
CSV in `csv_data/results/E/`. Alles `[numerical]`, soweit nicht anders
markiert. Faktor = Evaluierungen bei Intervall $k$ / bei Intervall 1. Die
Zeitmessung `E_timing` steht noch aus; Aussagen zur Rechenzeit fehlen daher.

- **Umsetzung des Intervalls** `[code]` + `[paper]`: In seamaze entfällt in
  übersprungenen Generationen das ganze Kovarianz-Update, in `CMAES._tell`
  und `DLRCMAES._tell` gleich (`if self._opt_iter % self._update_interval ==
  0`). Nur die Schritte der Update-Generation gehen ein. Hansen aktualisiert
  $C$ in jeder Generation und verzögert nur die Eigenzerlegung (Tutorial,
  B.2, S. 33; Anhang C, Zeilen 69–83, S. 36). Der Verlust durch große
  Intervalle ist daher eine Eigenschaft dieser Umsetzung, nicht von CMA-ES
  nach Hansen. Die Zuordnung „(c)" aus der Tabelle in Stufe E passt so nicht.
- Faktor bei CMA-ES korr. ≈ DLR voller Rang ≈ r* ≈ adaptiv auf Bent-Cigar
  (Intervall 10: 3,63–3,65), Discus (6,14–6,30) und Rosenbrock (voller Rang
  2,09 wie CMA-ES 2,05; r* und adaptiv 2,6–2,7). Der Verlust ist also nicht
  DLR-spezifisch.
- Ellipsoid: voller Rang empfindlicher (Intervall 10: 6,88 gegen 4,89),
  weil er bei Intervall 1 besser ist (211k gegen 308k); bei Intervall 10
  liegen alle bei 1,33–1,50 Mio.
- Rotated Ellipsoid: DLR relativ unempfindlicher (Intervall 10: voll 1,51,
  r* 1,44, adaptiv 1,23 gegen CMA-ES 3,09). Absolut kostet Intervall 10
  ähnlich viel: +139k (CMA-ES), +119k (voll), +111k (r*), +80k (adaptiv).
- Rang: Mit größerem Intervall bleibt der adaptive Rang kleiner (Ellipsoid
  23,6 → 14,9, Rotated Ellipsoid 5,1 → 1,4 bei Intervall 1 → 10).
- DLR adaptiv mit automatischem Intervall gegen das beste feste Intervall
  (immer 1): Sphere, Bent-Cigar, Discus 1,00 (auto = 1); Ellipsoid 1,70
  (mittleres Intervall 2,57; fest 2 gibt 442k gegen auto 480k); Rotated
  Ellipsoid 1,11; Rosenbrock 1,40 (beide 7/10). Ob die Zeitersparnis das
  aufwiegt, zeigt erst `E_timing`.
- Rastrigin: kein Erfolg, Median f 249–307 ohne Muster; Endwert schon früh
  erreicht (siehe Stufe D).

### Stufe E, Zeitmessung (60 Läufe, 26.11.2026, 26 min, 1 Prozess)

Dateien: `results/E/E_table.txt` (letzter Block), `plots/tradeoff.png`.
Seed 0, Läufe nacheinander, Rechner sonst unbelastet `[numerical]`. Nur ein
Seed: Zeiten einzelner Läufe, keine Streuung.

- Ellipsoid: DLR adaptiv 186 s (Intervall 1) bzw. 100 s (auto) gegen 7,5 s
  bei r* = 1 und 28 s bei CMA-ES korr. Pro Iteration 11,5 ms (Intervall 1,
  Rang bis 66) gegen 0,6 ms bei r = 1. Auf dem Ellipsoid kostet also vor
  allem die Rangwahl Zeit, (b).
- Automatisches Intervall beim vollen Rang (= 6) gegen Intervall 1:
  Ellipsoid 64 s gegen 40 s (langsamer, weil 4,9× mehr Evaluierungen),
  Rotated Ellipsoid 21 s gegen 43 s (schneller), Bent-Cigar 5,8 s gegen
  6,6 s.
- DLR adaptiv: auto spart gegenüber Intervall 1 auf dem Ellipsoid 46 % und
  auf dem Rotated Ellipsoid 27 % Zeit, bei 1,71× bzw. 1,08× Evaluierungen
  (Seed 0). Bent-Cigar: auto = 1.
- Rotated Ellipsoid: CMA-ES korr. ist bei jedem Intervall am schnellsten
  (5–6 s); DLR braucht 11–44 s.
- Pro Iteration bei Intervall 1: CMA-ES korr. 1,5 ms, DLR voller Rang
  3,1–3,3 ms. DLR mit vollem Rang ist bei $n=100$ also teurer als CMA-ES.
- Die Zielfunktionen sind billig; die Zeiten messen den Aufwand des
  Algorithmus. Bei teuren Zielfunktionen zählen die Evaluierungen.

### Stufe R (65 Läufe, 27.11.2026, 22 min, 6 Prozesse, anderer Rechner)

Dateien: `results/R/R_table.txt`, `plots/ratio.png`; CSV in
`csv_data/results/R/`. Alles `[numerical]`, 5 Seeds, alle Läufe erfolgreich.
Faktor = DLR / CMA-ES korr. (Intervall 1) beim selben $\lambda$ bzw.
$\sigma_0$.

- **$\lambda$: (a).** Auch mit Intervall 1 wächst der Abstand von
  $\lambda=17$ bis 136: voller Rang 3,45 → 5,09 (×1,48), $r^\*=50$
  3,79 → 8,42 (×2,22), adaptiv 5,22 → 8,95 (×1,71). Mit adaptivem
  Intervall: voll ×1,70, $r^\*$ ×1,95, adaptiv ×1,74. Das Intervall
  verstärkt den Anstieg nur beim vollen Rang (adaptiv / Intervall 1:
  1,42 → 1,64); beim adaptiven Rang bleibt es bei 1,11–1,13.
- **$\sigma_0$: großteils Intervall und Rangwahl (b).** Voller Rang mit
  Intervall 1: Faktor 3,28 → 3,56 von $\sigma_0=0{,}001$ bis 3 (×1,09,
  unter der Effektschwelle, also wie CMA-ES). Mit adaptivem Intervall ×1,16.
  Adaptiver Rang mit Intervall 1: 4,44 → 5,35 (×1,20); mit adaptivem
  Intervall ×1,30. Der Rest beim adaptiven Rang hängt an der Rangwahl:
  adaptiv / voll bei Intervall 1 steigt von 1,35 auf 1,50.
- Der mittlere adaptive Rang ist mit Intervall 1 etwas höher (5–6 statt
  4–6), wie in Stufe E.
