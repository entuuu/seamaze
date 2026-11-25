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
   Merge. Commits nur auf Wunsch, nie auf `master`. Nie nach `upstream`
   pushen (Push-URL ist gesperrt), nie force-pushen.
3. **CMA-ES-Vergleiche nur gegen `CMA-ES korr.`**
   (`variants/cmaes_path_variant.py`). Die Bibliotheks-`CMAES` aktualisiert
   $p_\sigma$ mit $D^{-1}B^\top y$ statt $C^{-1/2}y=BD^{-1}B^\top y$. Richtig
   wäre Hansen, arXiv:1604.00772, Gl. (31). Der Fehler besteht auch in
   v0.0.13 `[code]`.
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
| Code-Stand | seamaze v0.0.13 (`9c36985`) | aktueller upstream-Stand |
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

Ergebnisse nach `results/<stufe>/<stufe>.csv`, Logs nach `results/logs/`,
Verläufe nach `results/traces/<stufe>/`.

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

> **Code-Stand der Stufen A und B: upstream `9c36985`.** Am 25.11.2026 wurde
> `upstream/develop` (`0b77d7d`) gemergt: CMA-ES-Pfad korrigiert, Bootstrap der
> Rangwahl geweißt, Woodbury-Regularisierung. Nicht mit neuen Läufen mischen:
> Die Labels sind gleich, fertige Läufe würden übersprungen. Vor jedem neuen
> Lauf `results/A` und `results/B` archivieren.
> `variants/make_cmaes_variant.py` nicht mehr ausführen: Die Bibliothek
> enthält die Korrektur, der Patch würde $B$ doppelt anwenden.

### Stufe A (abgeschlossen 18.11.2026, 620 Läufe, 68 min)

Dateien: `results/A/A_table.txt`, `A_summary.csv`, `r_star.json`,
`plots/ladder.png`, `plots/fixed_rank.png`, `plots/traces_default.png`.

- Mit Intervall 1 ist DLR mit vollem Rang gleich CMA-ES korr. (0,96–1,00×),
  außer Ellipsoid 0,68× und Rotated Ellipsoid 3,45× (wie v0.0.12, ψ-Befund).
- Das adaptive Intervall ist der größte Kostenfaktor: beim vollen Rang
  (Intervall 6) Bent-Cigar 2,5×, Discus 4,2×, Ellipsoid 4,8×, Rosenbrock
  1,7× gegenüber Intervall 1. Bei festem Rang wächst der Faktor mit dem Rang
  (Intervall 2–4). Bei adaptivem Rang: Ellipsoid 1,50×, Rosenbrock 1,36×,
  sonst ≈ 1.
- Neue Rangwahl (v0.0.13) bleibt klein: mittlerer Rang 1,0–4,8 (Rastrigin
  5,9). Auf dem Ellipsoid trifft sie mit Intervall 1 den besten festen Rang
  (0,96×); v0.0.12 wählte dort ~60.
- Rotated Ellipsoid: Rang 4,7 statt der nötigen ~50–100; adaptiv / bester
  fester Rang 1,36× (Intervall 1), 1,09× (auto), also (b).
- Rosenbrock: Seeds 0, 3, 4 scheitern bei r = 1 und adaptivem Rang (beide
  7/10); feste Ränge ≥ 2 schaffen 8–10/10, CMA-ES korr. 8/10. Bei 10 Seeds
  sind Unterschiede von 1–3 Erfolgen nicht belastbar.
- Rastrigin: alle Konfigurationen 0/5, Median f 241–270, also (c).
- r* (adaptives Intervall): Sphere, Bent-Cigar, Discus, Ellipsoid 1;
  Rotated Ellipsoid 50; Rosenbrock 5.

### Stufe B (abgeschlossen 18.11.2026, 495 Läufe, 47 min)

Dateien: `results/B/B_table.txt`, `B_summary.csv`, `plots/ratio.png`,
`plots/rastrigin.png`. λ = 17 aus Stufe A.

- Sphere, Bent-Cigar, Discus, Ellipsoid: DLR mit adaptivem Rang und r*
  reagiert auf λ wie CMA-ES korr. (Verhältnis 0,96–1,08 über λ = 17…136),
  also (c). Auf dem Ellipsoid schrumpft der Vorteil von r = 1 mit λ
  (0,69 → 0,84).
- Voller Rang mit adaptivem Intervall (5–6) kostet 2–4× bei jedem λ, leicht
  fallend mit λ (Intervall sinkt ab λ = 68 von 6 auf 5).
- Rotated Ellipsoid: DLR / CMA-ES wächst mit λ von ~5 auf 8,4–9,6, für
  vollen Rang, r* = 50 und adaptiven Rang ähnlich. Das spricht gegen Rangwahl
  und Intervall als Ursache und für die Darstellung (a), ist aber nur eine
  Vermutung: Für λ > 17 gibt es keinen DLR-Lauf mit Intervall 1.
- Rosenbrock: λ ≥ 34 beseitigt die Misserfolge des adaptiven Rangs
  (7/10 → 10/10). DLR / CMA-ES 1,3–1,9×; beim adaptiven Rang sinkt der
  Abstand mit λ (1,63 → 1,28).
- Rastrigin: Median f fällt mit λ bei allen ähnlich (≈ 270 → 4–8 bei
  λ = 544), kein Erfolg, also (c). DLR adaptiv liegt bei λ = 34…136
  12–28 % über CMA-ES (5 Seeds, Streuung nicht geprüft). Der adaptive Rang steigt erst bei
  λ ≥ 272 (19 bzw. 38).
- Der adaptive Rang hängt auf den glatten Funktionen kaum von λ ab (z. B.
  Ellipsoid 4,0–4,8). Die Vermutung, die λ-abhängige Bootstrap-Schwelle
  ändere den Rang, ist dort nicht bestätigt.
- Laufzeit: Größeres λ verkürzt sie auf Ellipsoid und Discus (DLR adaptiv
  Ellipsoid 17 s → 8 s), auf Rotated Ellipsoid und Rosenbrock kaum.
