# DLR-CMA-ES mit isotropem Rest (Stufe I)

Stand: 15.12.2026. Ersetzt die Fassung vom 11.12.2026, die nur die
ursprüngliche Auswahlregel kannte. Plan und Hypothesen: `PLAN.md`.

**Grundlage:** Benchmarks bei $n = 100$ mit 1260 Läufen, dazu
Diagnoseläufe und Unit-Tests ($n$ von 8 bis 100).

| Stufe | Inhalt | Läufe |
|---|---|---|
| I1 | Iso mit vollem Rang | 70 |
| I2 | Iso mit festem Rang 1, 10, 50, ursprüngliche Auswahl | 175 |
| I3 | rotierte Funktionen, voller Rang, Rang 10 und 1 | 420 |
| I5, I5L | Iso mit Rang 10 und 50, neue Auswahl; Bibliothek mit Rang 50 rotiert | 440 |
| I4n | Iso mit adaptivem Rang; Bibliothek mit adaptivem Rang rotiert | 155 |

**Kennzeichnung:** `[numerical]` = durch eigene Läufe oder Tests belegt;
`[code]` = aus dem Quelltext; `[conjecture]` = nicht durch einen eigenen Lauf
belegt.

**Begriffe:**

- **CMA-ES:** die Bibliotheks-`CMAES`.
- **Bibliothek:** die Bibliotheks-DLR mit
  $C = U\,\mathrm{diag}(s)\,U^\top + \mathrm{diag}(\psi)$, also mit einer
  eigenen Restvarianz je Koordinatenachse.
- **Iso:** die neue Variante mit $C = U\Lambda U^\top + \psi\,(I - UU^\top)$
  und einer einzigen Restvarianz $\psi$.
- **Lange und kurze Richtungen:** gelernte Richtungen mit
  $\lambda > \psi$ bzw. $\lambda < \psi$. Kurze Richtungen gehören zu
  hoher Krümmung der Zielfunktion.
- **Rotated Ellipsoid** ist eine eigene, leichtere Benchmark-Funktion. Der
  **rotierte Ellipsoid** ist dagegen der achsenparallele Ellipsoid nach einer
  zufälligen Drehung.
- Wo nichts anderes steht, wird die Kovarianz in jeder Generation
  aktualisiert (Intervall 1), auch bei CMA-ES.

## Worin sich Iso von der Bibliothek unterscheidet

Beide Verfahren lernen einige Richtungen $U$ einzeln und beschreiben den Rest
der Kovarianz mit wenigen Zahlen. **Der Kernunterschied ist dieser Rest:** Die
Bibliothek speichert eine Varianz je Koordinatenachse, Iso eine einzige für
alle nicht gelernten Richtungen. Daraus folgt alles Weitere. Die Bibliothek
nutzt Wissen über die Achsen und hängt deshalb vom Koordinatensystem ab. Iso
ist unabhängig von Drehungen, muss dafür aber jede besondere Richtung selbst
lernen, auch die kurzen.

Die Spalte „Iso“ beschreibt die empfohlene Einstellung (Abschnitt 1)
`[code]`.

| | Bibliothek | Iso |
|---|---|---|
| **Kovarianz** | $U\,\mathrm{diag}(s)\,U^\top + \mathrm{diag}(\psi)$ mit $n$ Werten $\psi_i$ | $U\Lambda U^\top + \psi\,(I-UU^\top)$ mit einem Wert $\psi$ |
| **Bedeutung der gelernten Werte** | $s \ge 0$: zusätzliche Varianz über der Diagonale, der gelernte Teil kann also nur verlängern | $\lambda > 0$: volle Varianz der Richtung, auch kleiner als $\psi$ |
| **Kurze Richtungen** | nur über die Diagonale, also entlang der Achsen | werden wie lange Richtungen gelernt |
| **Update** | gelernter Teil und Diagonale getrennt; negative Eigenwerte werden auf 0 gesetzt, danach wird die Diagonale angepasst | ein gemeinsames Update mit Rest; $\psi$ folgt aus der Spur. Bei vollem Rang exakt das CMA-ES-Update |
| **Welche Richtungen bleiben** | die größten Eigenwerte | die größte Abweichung vom Rest, nach oben oder unten |
| **Kandidaten für neue Richtungen** | Evolutionspfad und beste Schritte | Evolutionspfad, schlechteste und beste Schritte abwechselnd |
| **Adaptiver Rang** | in jeder Generation neu aus den Korrelationen relativ zur Diagonale, mit Rauschschwelle und 99-%-Energieregel; Start bei Rang 1 | Probierregel: eine Richtung wird zur Probe gehalten und muss sich über viele Generationen bestätigen; Start bei Rang 10 |
| **$C^{-1/2}$ und Kondition** | näherungsweise (Lanczos-Verfahren) | exakt mit geschlossener Formel |
| **Stärke** | achsenparallele Probleme, vor allem der Ellipsoid | gedrehte Probleme, Rotationsinvarianz |
| **Schwäche** | löst rotierten Discus und Ellipsoid bei Rang 1, 10, 50 und adaptiv nicht | Ellipsoid: hoher Rang und rund viermal so viele Evaluierungen wie CMA-ES |

**Unverändert übernommen** sind die Schrittweitensteuerung, die
Evolutionspfade, die Gewichte, die Lernraten, das Update-Intervall, der
Grundaufbau des Updates (Basis erweitern, kleine Matrix zerlegen, kürzen) und
die Hysterese der Rangregel (5 Vorschläge in Folge zum Wachsen, 2 zum
Schrumpfen).

## Kurzfassung

1. **Iso mit adaptivem Rang löst rotierten Discus und rotierten Ellipsoid in
   allen 15 Läufen, die Bibliothek mit Rang 10, 50 und adaptivem Rang in
   keinem.** Auf Discus braucht Iso 88k Evaluierungen, CMA-ES 90k
   `[numerical]`.
2. **Dafür waren drei Änderungen nötig.** Iso muss auch kurze Richtungen
   behalten, der K-Schritt muss sie finden können, und die Rangregel muss
   Evidenz über viele Generationen sammeln. In der ursprünglichen Form
   scheiterte Iso bei kleinem Rang auf Discus und Ellipsoid `[numerical]`.
3. **Der Ellipsoid bleibt die Schwachstelle.** Iso mit adaptivem Rang
   braucht dort rund viermal so viele Evaluierungen wie CMA-ES. Auf der
   achsenparallelen Form ist die Bibliothek klar besser (282k gegen
   1,24 Mio.) `[numerical]`.
4. **Bei vollem Rang ist Iso so gut wie CMA-ES**, unabhängig von Rotationen.
   Der Rückstand der Bibliothek auf dem Rotated Ellipsoid (230k statt 67k)
   liegt bei vollem Rang an ihrem Update, nicht an der
   Niedrigrang-Darstellung `[numerical]`.
5. **Die Aussagen gelten nur für $n = 100$.** Die Parameter der Rangregel
   wurden auf denselben Funktionen gewählt, auf denen sie hier geprüft
   werden.

## 1. Die Variante in der empfohlenen Form

| Baustein | Einstellung | Zweck |
|---|---|---|
| Auswahl der Richtungen | `selection='logdev'`: größtes $\lvert\ln(\lambda/\psi_0)\rvert$ | lange und kurze Richtungen zählen gleich |
| K-Schritt | `k_step='B'`: $K=(C^+-\psi_0I)\,U$ | kurze Richtungen bleiben im Suchraum |
| Kandidaten | `augment='worst'`: abwechselnd schlechteste und beste Schritte | schlechte Schritte zeigen in kurze Richtungen |
| Rangregel | `rank_rule='probe'`, $\tau=\ln5$, Wartezeit 1000 Generationen | siehe Abschnitt 5 |
| Startrang | 10 | genügend großer Suchraum zu Beginn |

$\psi_0$ ist die Restvarianz vor dem Update, $C^+$ das CMA-ES-Update der
laufenden Generation. Die Standardwerte der Klasse sind weiterhin die
ursprünglichen und laufen bitgleich zum Stand der Stufen I1 bis I3 (Test U8).

## 2. Hypothesen

| | Aussage | Ergebnis |
|---|---|---|
| H1 | volles Update exakt bei $r=n$ | **bestätigt**: Abweichung von $C^+$ in 600 Updates $\le 2{,}7\cdot10^{-15}$ |
| H2 | Iso ist rotationsäquivariant | **bestätigt**: gekoppelte Läufe auf $f$ und gedrehtem $f$ gleich bis $1{,}6\cdot10^{-11}$, auch mit adaptivem Rang. Ausnahme: K-Schritt B beim Start mit $1+\lambda<r<n/2$ (Abschnitt 8) |
| H3 | $M$ und $\psi$ KL-optimal bei fester Basis | **bestätigt**: keine von 3877 Störungen war besser |
| H4 | Bibliothek bei $r=n$ nicht exakt, wenn der Niedrigrang-Teil indefinit ist | **bestätigt**: Abweichung bis $7{,}6\cdot10^{-2}$; der Teil ist in 99–100 % der Updates indefinit |
| H5 | gegenüber der Bibliothek auf dem Rotated Ellipsoid besser, auf dem achsenparallelen Ellipsoid schlechter | **bestätigt** für vollen Rang und für die neue Auswahl; mit der ursprünglichen Auswahl fehlte bei kleinem Rang der Gewinn |
| H6 | rotierter Discus mit $r=1$ lösbar | **widerlegt**: 0/15; mit neuer Auswahl und $r=10$ dagegen 15/15 |
| H7 | Auswahl nach Abweichung löst Discus mit Rang 1 und Ellipsoid mit Rang 50 | **teilweise**: Discus erst mit Rang 10 und K-Schritt B, Ellipsoid mit Rang 50 in 5/5 Läufen |
| H8 | K-Schritt B hält kurze Richtungen | **bestätigt**, aber nur zusammen mit der neuen Auswahl (ein Seed) |
| H9 | die ursprüngliche Rangstatistik wächst mit neuer Auswahl über Rang 2 hinaus | **widerlegt**: Rang bleibt bei 1 (ein Seed) |

## 3. Voller Rang (I1)

Median der Evaluierungen bis $f < 10^{-8}$, in Klammern gelöste Läufe, falls
nicht alle `[numerical]`.

| Funktion | CMA-ES | Bibliothek | Iso |
|---|---|---|---|
| Sphere | 12,1k | 11,7k | 11,9k |
| Bent-Cigar | 36,9k | 36,4k | 36,9k |
| Discus | 89,1k | 86,9k | 89,1k |
| Ellipsoid | 308k | **211k** | 301k |
| Rotated Ellipsoid | 66,7k | 230k | **66,8k** |
| Rosenbrock | 394k (8/10) | 394k | 394k |

- Iso liegt überall innerhalb von 2,5 % von CMA-ES, auch mit automatischem
  Intervall.
- Auch die Bibliothek kann bei vollem Rang jedes $C$ darstellen. Ihr
  Rückstand auf dem Rotated Ellipsoid muss also am Update liegen. Es weicht
  vom CMA-ES-Update um bis zu 7,6 % ab.
- Der Vorsprung der Bibliothek auf dem Ellipsoid ist nicht robust: Nach einer
  Rotation braucht sie 740k Evaluierungen, Iso 304k. Auf rotiertem Discus
  löst sie auch mit vollem Rang nur 4 von 15 Läufen.

## 4. Fester kleiner Rang

### 4.1 Warum die ursprüngliche Auswahl scheiterte

Iso behielt zunächst die Richtungen mit den größten Eigenwerten. Damit
scheitert es auf Discus bei Rang 1, 10 und 50 und auf dem Ellipsoid bei Rang 1
und 10 (je 0/5) `[numerical]`. Beide Funktionen brauchen kurze Richtungen,
und genau diese wurden verworfen.

Diagnoseläufe mit einem Seed trennen die Ursachen `[numerical]`: Weder die
neue Auswahl noch der K-Schritt B hilft auf Discus allein. Erst zusammen
liegt die kurze Discus-Richtung in der gelernten Basis (Überlapp 1,00 statt
0,01), und der Lauf gelingt. Bei Rang 1 reicht auch das nicht.

### 4.2 Ergebnis mit neuer Auswahl (I2, I5)

Nicht rotiert, 5 Seeds, Rosenbrock 10; „–“ heißt in keinem Lauf gelöst
`[numerical]`. Neue Auswahl heißt hier größte Abweichung
$\lvert\lambda/\psi_0-1\rvert$ mit K-Schritt B. Die KL-optimale Auswahl liefert
fast dieselben Werte.

| Funktion | CMA-ES | Bibl. $r{=}10$ | Iso alt $r{=}10$ | Iso neu $r{=}10$ | Bibl. $r{=}50$ | Iso alt $r{=}50$ | Iso neu $r{=}50$ |
|---|---|---|---|---|---|---|---|
| Sphere | 12,1k | 12,1k | 11,8k | 11,9k | 11,8k | 12,0k | 12,0k |
| Bent-Cigar | 36,9k | 37,0k | 37,0k | 37,0k | 36,4k | 36,7k | 36,8k |
| Discus | 89,1k | 87,7k | **–** | **88,1k** | 88,5k | **–** | **88,7k** |
| Ellipsoid | 308k | 261k | – | – | 288k | 1,86 Mio. | 698k |
| Rotated Ellipsoid | 66,7k | 359k | 390k | **83,7k** | 253k | 265k | **66,8k** |
| Rosenbrock | 394k (8/10) | 442k (9/10) | 505k (9/10) | 551k | 394k (9/10) | 418k (8/10) | 417k |

- **Discus:** gleichauf mit CMA-ES.
- **Rotated Ellipsoid:** Iso ist bei gleichem Rang rund viermal schneller als
  die Bibliothek und erreicht mit Rang 50 das Niveau von CMA-ES.
- **Ellipsoid:** Rang 10 reicht nicht. Mit Rang 50 braucht Iso 2,3-mal so
  viele Evaluierungen wie CMA-ES.

## 5. Adaptiver Rang

### 5.1 Warum die Rangregel neu sein musste

Die Rangregel der Bibliothek, auf Iso übertragen, bleibt bei Rang 1 oder 2.
Auch andere Statistiken auf derselben Grundlage helfen nicht: Entweder bleibt
der Rang bei 1, oder er wächst auch auf einer reinen Zufallsfunktion
`[numerical]`, ein Seed.

Der Grund: Eine neue Richtung zeigt nach einer einzelnen Generation keine
messbare Struktur. Ihre Abweichung von rund 2 % ist auf allen Funktionen
gleich und fast vollständig ein Eigenanteil aus ihrer Konstruktion
(vorhergesagt 0,019–0,023, gemessen 0,020–0,024) `[numerical]`. Iso mittelt
alles außerhalb der Basis in jedem Update in $\psi$ und hat dort kein
Gedächtnis. Die Bibliothek hat es in ihrer Diagonale `[conjecture]`.

**Die Probierregel** sammelt deshalb Evidenz über viele Generationen:

- Eine Richtung gilt als bestätigt, wenn $\lvert\ln(\lambda/\psi_0)\rvert >
  \ln 5$.
- Der Zielrang ist die Zahl der bestätigten Richtungen plus eins.
- Eine unbestätigte Richtung wird erst nach 1000 Generationen entfernt.

### 5.2 Ergebnis (I4n)

Median der Evaluierungen. Rotiert: je drei Drehungen mit fünf Seeds
(15 Läufe) `[numerical]`.

| Funktion | | CMA-ES | Bibliothek adaptiv | Iso adaptiv | mittlerer Rang Bibl. / Iso |
|---|---|---|---|---|---|
| Sphere | nicht rotiert | 12,1k | 11,9k | 11,9k | 1,0 / 10,0 |
| Bent-Cigar | nicht rotiert | 36,9k | 36,6k | 36,9k | 1,6 / 9,4 |
| | rotiert | 36,8k | 37,1k | 37,0k | 1,6 / 9,4 |
| Discus | nicht rotiert | 89,1k | 86,5k | 87,7k | 1,6 / 7,9 |
| | rotiert | 89,8k | **0/15** | **87,8k** | 10,2 / 7,9 |
| Ellipsoid | nicht rotiert | 308k | **282k** | 1,24 Mio. | 23,6 / 36,8 |
| | rotiert | 307k | **0/15** | **1,17 Mio.** | 5,4 / 37,9 |
| Rotated Ellipsoid | nicht rotiert | 66,7k | 349k | **82,3k** | 5,1 / 8,1 |
| Rosenbrock | nicht rotiert | 394k (8/10) | 472k (7/10) | 554k (9/10) | 5,9 / 6,9 |
| | rotiert | 398k | 515k (13/15) | 554k (11/15) | 3,9 / 7,6 |

- **Rotation ändert bei Iso fast nichts**, bei der Bibliothek entscheidet sie
  über Erfolg und Misserfolg.
- **Der Rang passt sich an:** rund 8 auf Discus, rund 37 auf dem Ellipsoid,
  bei gleicher Einstellung. Fester Rang 10 löst den Ellipsoid nie. Fester
  Rang 50 löst ihn mit weniger Evaluierungen (rotiert 705k), muss aber vorher
  bekannt sein.
- **Die Bibliothek scheitert rotiert auch mit Rang 50** (Discus und
  Ellipsoid je 0/15). Sie kommt dem Ziel dort aber nahe: Am Ende des Budgets
  liegt der Median von $f$ bei $9\cdot10^{-5}$ bzw. $1{,}5\cdot10^{-5}$. Mit
  adaptivem Rang sind es 0,2 bzw. 0,15.
- **Rosenbrock:** Iso braucht rund 1,4-mal so viele Evaluierungen wie CMA-ES.
  Alle Fehlläufe aller Verfahren enden im lokalen Minimum $f = 3{,}99$. Die
  Erfolgsquoten (Iso 20/25, CMA-ES 23/25) unterscheiden sich nicht
  signifikant (exakter Test nach Fisher, $p = 0{,}42$).

## 6. Rechenzeit

Median pro Lauf in Sekunden, rotierte Funktionen, Ryzen mit 5 parallelen
Prozessen. Die Werte stammen aus getrennten Stufen und sind nur grob
vergleichbar `[numerical]`.

| | Bent-Cigar | Discus | Ellipsoid | Rosenbrock |
|---|---|---|---|---|
| CMA-ES | 5 | 12 | **37** | 54 |
| Bibliothek adaptiv | 2 | 706 (0/15) | 322 (0/15) | 51 |
| Iso adaptiv | **2** | **4** | 178 | **30** |

- Wo der Rang klein bleibt, ist Iso schneller als CMA-ES: 0,8–0,9 ms statt
  rund 2,2 ms pro Iteration.
- Auf dem Ellipsoid geht dieser Vorteil verloren. Dort kostet eine Iteration
  2,6 ms, und es sind viermal so viele nötig.

## 7. Grenzen und offene Punkte

- **Nur $n = 100$ und 17 Individuen.** Der Nutzen des niedrigen Rangs sollte
  mit $n$ wachsen; geprüft ist das nicht `[conjecture]`. Auch ob der
  Startrang 10 für andere $n$ passt, ist offen.
- **Parameterwahl und Prüfung auf denselben Funktionen.** Schwelle, Wartezeit
  und Startrang wurden in Diagnoseläufen mit meist einem Seed gewählt. Die
  Bestätigung mit 5 Seeds schließt Zufall weitgehend aus, nicht aber eine
  Anpassung an diese Funktionen.
- **Feste Schwelle.** Auf der Zufallsfunktion driften gelernte Richtungen
  ohne jede Struktur bis $\lambda/\psi \approx 4{,}4$. Die Schwelle 5 liegt
  knapp darüber. Im letzten Prototyp lag der Rang dort nach 20 000
  Generationen bei 3 (drei Seeds).
- **Ellipsoid.** Vermutlich passt ein niedriger Rang schlecht, weil die
  Skalen gleichmäßig über alle Richtungen verteilt sind `[conjecture]`. Ein
  Ansatz wäre eine gelernte Diagonale
  $D(U\Lambda U^\top + \psi P_\perp)D$; sie würde die Rotationsinvarianz
  aber wieder aufgeben.
- **Startrang auf einfachen Funktionen.** Kurze Läufe wie auf Sphere enden,
  bevor der Rang schrumpfen kann, und laufen durchgehend mit Rang 10.
- **Automatisches Intervall** ist für die neue Auswahl und die Probierregel
  nicht geprüft.
- **Zu `../parameter_study/BERICHT.md`:** Der Rückstand auf dem Rotated
  Ellipsoid ist dort der Darstellung zugeordnet. Bei vollem Rang stimmt das
  nicht (Abschnitt 3). Auch bei Rang 10 und 50 liegt er nicht allein am Rang,
  denn Iso ist dort mit gleichem Rang rund viermal schneller. Der Bericht
  dort ist nicht geändert.

## 8. Unit-Tests

313 Tests auf dem Laptop bestanden, vor der Konfiguration von I4n.
Protokolle in `results/unit_tests/`.

| Test | Was geprüft wird | Ergebnis `[numerical]` |
|---|---|---|
| U2 | Spurformel für $\psi$ gegen 100-stellige Referenz | relativer Fehler $\le 10^{-13}$ |
| U3 | volles Update gegen dichtes $C^+$ | $\le 2{,}7\cdot10^{-15}$ |
| U4 | Update der Bibliothek bei vollem Rang | Median der Abweichung 0,5–1,0 % je Lauf, maximal 7,6 % |
| U5 | KL-Optimalität bei fester Basis | keine Störung besser |
| U6 | nahe am vollen Rang, Kondition $10^{12}$ | Fehler von $\psi$ bis 1,4 % bei einer sehr kurzen Restrichtung, sonst $\le 6\cdot10^{-4}$ |
| U7 | Rotationsinvarianz mit allen Optionen | $\le 1{,}6\cdot10^{-11}$; die Bibliothek weicht ab dem zweiten Schritt ab |
| U8 | Standardwerte gegen den Stand von I1 bis I3 | bitgleich |
| U9 | Auswahl der Richtungen | KL-Auswahl in 600 von 600 Spektren optimal |
| U10 | K-Schritt B gegen dichte Rechnung und Bibliothek | $\le 1{,}5\cdot10^{-15}$ |
| U11, U12 | Bezugswert der Rangstatistik, Ziehen mit einem Zufallsvektor | $\le 10^{-12}$ |
| U13 | Probierregel gegen dichte Rechnung und Prototyp | Zustände exakt, Läufe bitgleich |

**Einschränkung aus U10:** Beim Start mit $C_0 = I$ und $1+\lambda < r < n/2$
(hier Rang 19 bis 49) ist $K$ im K-Schritt B rangdefizient, und die
Rotationsinvarianz geht im ersten Update verloren. Dabei ist $\lambda = 17$
die Populationsgröße. Die Läufe hier (Rang 10 und 50, adaptiv ab 10) sind
nicht betroffen. Wer mit einem Rang in diesem Bereich startet, muss das vorher
beheben.

In allen Iso-Läufen der Benchmarks trat kein Absturz auf, kein Eigenwert
$\le 0$ und kein geklemmtes $\psi$.

## Quellen

- **Code:** seamaze `ec782a1`; Variante `variants/dlr_variant_iso.py`, I1 bis
  I3 mit Stand `a53711d`, I5 und I4n mit Stand `f9b7a7a`.
- **Rechner:** alle Benchmarks auf einem Ryzen 5 2600 mit 5 Prozessen,
  Diagnose und Unit-Tests auf einem Laptop (i5-10210U).
- **Iso-Läufe:** `csv_data/results/I1/`, `I2/`, `I3/`, `I5/`, `I4n/`.
- **Vergleichsläufe:** nicht rotiert aus
  `../parameter_study/csv_data/results/A/` und `E/`; rotiert aus `I3/`,
  `I5L/` und `I4n/`. Sechs der übernommenen Läufe wurden zur Kontrolle
  nachgerechnet und stimmen überein (`Ir_ryzen/`).
- **Tabellen:** `results/I12/I12_table.txt`, `results/I3/I3_table.txt`,
  `results/I5_I4n/I5_I4n_table.txt`; Skripte in `analysis/`.
- **Diagnoseläufe zur Auswahl und zur Rangregel:** `results/D1/` bis
  `results/D8/`, Skripte in `diagnostics/`, Zusammenfassung in `PLAN.md`,
  Abschnitt 4.
