# Zwischenbericht Parameterstudie DLR-CMA-ES

Stand: 18.11.2026. Grundlage: Stufe 1 (900 Läufe), Stufe 2 (500 Läufe +
Rosenbrock auf 10 Seeds), Stufenleiter (305 Läufe + korrigierte CMA-ES-Referenz
+ `psifold`), alle bei $n = 100$, Budget $10^4 n$, Ziel $f < 10^{-8}$.
**Stufe 3 (Skalierung über $n$) fehlt hier.**

**Code-Stand:** Alle Läufe nutzen seamaze `55e4c75` (v0.0.12): feste
Rauschschwelle 0,02, lineare Energie, Rang ±1 je Update, Decay
$1-c_1-c_\mu$. Seit upstream `42989fb`/`9c36985` sind Rangwahl und
Decay-Term anders. Die Ergebnisse liegen in `results_v0012/`.

Kennzeichnung: `[numerical]` = durch Läufe in `results_v0012/` belegt (5 Seeds, wenn
nicht anders angegeben); `[code]` = aus dem Quelltext gelesen; `[conjecture]` =
nicht durch einen eigenen Lauf belegt. CMA-ES bedeutet immer die korrigierte
Kopie `variants/cmaes_path_variant.py` (Abschnitt 3.3).

## 1. Zuordnung: Funktion × Ursache

(a) Niedrigrang-Ansatz (inkl. Darstellung $C = U S U^\top + \mathrm{diag}(\psi)$),
(b) Parameterheuristiken, (c) CMA-ES selbst. Faktor = Evaluierungen der Stufe /
Evaluierungen der Stufe davor; ab 1,15 als Effekt gewertet.

| Funktion | Hauptschwäche | Ursache | Beleg |
|---|---|---|---|
| Sphere, Bent-Cigar, Discus | keine | – | alle Stufen innerhalb 0,97–1,02 `[numerical]` |
| Ellipsoid | Standard braucht 2,3× so viel wie CMA-ES | **(b)** Intervall-Automatik 2,41×, Rangwahl 1,35× | Stufenleiter `[numerical]` |
| Rotated Ellipsoid | 4,8× so viel wie CMA-ES | **(a)** Darstellung: ψ nimmt nicht am Update teil (3,31×); dazu (a) Rang 1,12×, (b) Rangwahl 1,13×, Intervall 1,16× | Stufenleiter, `psifold` `[numerical]` |
| Rosenbrock | 30 % der Läufe im lokalen Minimum; Standard 1,42× | Misserfolg: **(c)**, hängt am Startpunkt; Mehraufwand: **(b)** Intervall-Automatik | Stufe 2 mit 10 Seeds `[numerical]` |
| Rastrigin | erreicht das Ziel nie | **(c)** | Median $f$: CMA-ES 262, DLR 285 `[numerical]` |

Evaluierungen bis zum Ziel (Median erfolgreicher Läufe), Stufen 1–4 mit
Intervall 1 `[numerical]`:

| Funktion | CMA-ES | DLR voller Rang | bester fester Rang | adaptiver Rang | Standard |
|---|---|---|---|---|---|
| Sphere | 11,8k | 11,5k | 11,7k ($r=1$) | 11,7k | 11,7k |
| Bent-Cigar | 36,4k | 35,9k | 35,8k ($r=1$) | 35,9k | 35,9k |
| Discus | 88,5k | 86,0k | 85,8k ($r=1$) | 85,5k | 85,5k |
| Ellipsoid | 300k | 207k | 211k ($r=1$) | 285k | 686k |
| Rotated Ellipsoid | 65,8k | 218k | 243k ($r=50$) | 275k | 318k |
| Rosenbrock | 393k (4/5) | 395k | 392k ($r=50$) | 399k (3/5) | 566k (3/5) |

## 2. Wichtigste Befunde

### 2.1 Rotated Ellipsoid: Der Verlust liegt an der Behandlung von ψ, nicht am Rang

- DLR mit vollem Rang $r = n$ braucht 3,31× so viele Evaluierungen wie CMA-ES
  (218k gegen 65,8k). Das ist der größte Einzelverlust der Studie
  `[numerical]`.
- In `_adaptive_bug_step` geht nur $U S U^\top$ in K- und S-Schritt ein. $\psi$
  wird nur über die Diagonal-Anpassung nachgeführt und zerfällt sonst passiv
  `[code]`. Auf dem Rotated Ellipsoid bildet $\psi$ die Untergrenze des
  Spektrums ($\min\psi / \lambda_{\min}(C) \approx 0{,}9$). $\mathrm{cond}(A^{1/2} C A^{1/2})$
  bleibt bei etwa $1{,}3\cdot10^4$, bei CMA-ES sinkt sie auf 116 (Seed 0)
  `[numerical]`.
- Mit $\psi$ ins Update projiziert (`dlr_variant_psifold.py`, voller Rang,
  Intervall 1) ist DLR auf allen sechs Funktionen gleich CMA-ES. Rotated
  Ellipsoid: 64,7k gegen 65,8k `[numerical]`.
- Dieselbe Änderung kostet den Vorteil auf dem Ellipsoid (207k → 294k). Mit
  adaptivem Rang ist sie unbrauchbar (Sphere 942k statt 12k, Seed 0), weil
  Varianz außerhalb des Unterraums verloren geht `[numerical]`.
- **Folgerung:** Das ist ein Zielkonflikt der Darstellung „Niedrigrang +
  Diagonale“, also Kategorie (a). Eine einfache Korrektur gibt es nicht.

### 2.2 Ellipsoid: Die Heuristiken kosten Faktor 3, ein höherer Toleranzwert behebt das

- Die Intervall-Automatik kostet 2,41×, die Rangwahl 1,35× `[numerical]`.
- Der adaptive Rang wächst auf etwa 60, obwohl $r = 1$ genauso schnell ist wie
  der volle Rang (211k gegen 207k) `[numerical]`.
- Diagnose für Seed 0 `[numerical]`:
  - Die Rangwahl arbeitet wie entworfen. Die Kovarianz baut in der
    Annäherungsphase echte, vorübergehende Korrelationen auf; das korrigierte
    CMA-ES zeigt sie ebenso (max. $|\rho| \approx 0{,}95$).
  - Das Energiekriterium unterscheidet nicht zwischen nützlicher und nutzloser
    Struktur. Keine Kombination aus Toleranz und Schwelle bis 0,2 liefert
    Rang 1 (alle Vorschläge $\ge 16$).
- Mittlere feste Ränge sind am schlechtesten ($r = 25$: 293k, $r = 50$: 288k)
  `[numerical]`. Sie tragen die vorübergehenden Korrelationen länger mit
  `[conjecture]`, gestützt durch den Verlauf von cond bei Seed 0.
- In Stufe 2 bringt `tol=0.3` (Rang ≈ 2) 0,31× Evaluierungen und 0,16× Zeit
  `[numerical]`.
- **Folgerung:** Kategorie (b).
- Offen bleibt, warum DLR mit vollem Rang hier besser ist als CMA-ES (0,69×).
  Die `psifold`-Läufe zeigen: Der Vorteil hängt an derselben ψ-Behandlung, die
  auf dem Rotated Ellipsoid schadet `[numerical]`. Den Mechanismus habe ich
  nicht geklärt.

### 2.3 Update-Intervall: generischer Kompromiss Evaluierungen gegen Rechenzeit

- `update_interval=1` spart Evaluierungen `[numerical]`:
  - Ellipsoid 0,41×;
  - Rosenbrock 0,69–0,71× (10 Seeds, $\mathrm{tol} \le 0{,}01$);
  - Rotated Ellipsoid 0,83–0,87×.
- Der Preis ist Rechenzeit (Rotated Ellipsoid 2,5–3,5×, Rosenbrock 1,7–2,9×)
  `[numerical]`.
- Dasselbe gilt für CMA-ES `[numerical]`. Mit eigenem Auto-Intervall 6 braucht
  es auf dem Discus 361k statt 89k und schafft den Ellipsoid nur 2/5.
- **Folgerung:** Der Verlust durch seltene Updates ist eine Eigenschaft der
  Kovarianz-Adaption allgemein. Die DLR-Automatik ($\lceil\sqrt{r/(n c_c)}\rceil$)
  ist bei kleinem Rang 1 und damit gut. Bei hohem Rang wird sie groß, und
  dort entstehen die Verluste (Ellipsoid, Rosenbrock): Kategorie (b), verstärkt
  durch den zu hohen Rang aus 2.2.
- Feste Intervalle 2/3 sind in Evaluierungen nie besser als auto
  `[numerical]`.

### 2.4 Nebenbefund: Fehler in der CMA-ES-Referenz der Bibliothek

- In `seamaze/optimizers/_cmaes.py`, `_tell`, wird $p_\sigma$ mit
  $D^{-1}B^\top y$ statt mit $C^{-1/2} y = B D^{-1} B^\top y$ aktualisiert
  `[code]`. Die richtige Form steht bei Hansen, arXiv:1604.00772, Gl. (31) und
  in der Erklärung S. 21.
- Folge: Sphere 40,2k statt 11,7k, Bent-Cigar 93,6k statt 36,4k
  `[numerical]`.
- Der scheinbare Vorsprung von DLR auf diesen Funktionen ist ein Artefakt
  dieses Fehlers. Die Bibliothek ist nicht geändert. Ob der Fehler gemeldet
  wird, entscheidest du.

## 3. Einstellungsempfehlung (nur $n = 100$, achsenparallele Testfunktionen)

Kein Paar (Toleranz, Intervall) ist auf allen Funktionen am besten
`[numerical]`. Relativ zum Standard:

| Einstellung | Ellipsoid | Rotated Ellipsoid | Rosenbrock | Bent-Cigar / Discus |
|---|---|---|---|---|
| `tol=0.3` | 0,31× Eval., 0,16× Zeit | 1,25× Eval. | 1,02× | 1,0× |
| `tol=0.05` | 0,85× / 0,73× | 1,09× / 1,04× | 1,17× (verrauscht) / 0,94× | 1,0× |
| `interval=1` | 0,41× | 0,87× | 0,70× | 1,0× |

Wenn Funktionsauswertungen teuer sind, `interval=1` wählen. Wenn die
Rechenzeit zählt, das Auto-Intervall mit höherer Toleranz.

Der Rotations-Pilot (2 Seeds, nicht Teil der Hauptstudie) zeigt: Auf rotierten
Funktionen versagen niedrige Ränge (rotierter Discus/Ellipsoid ohne Erfolg).
Die Empfehlung `tol=0.3` deshalb nicht verallgemeinern `[numerical]`.

## 4. Offen

1. **Skalierung** über $n = 30, 100, 300$ (Stufe 3, läuft). Pilot $n = 300$
   (1 Seed): bei Budget $10^4 n$ scheitern DLR Standard und CMA-ES auf dem
   Ellipsoid. Der Rang wächst auf etwa $n/2$, DLR ist pro Iteration dann
   teurer als CMA-ES `[numerical]`.
2. **Warum der volle Rang auf dem Ellipsoid schneller ist als CMA-ES**: an ψ
   gebunden (2.2), Mechanismus ungeklärt.
3. **Lernraten-Skalierung** $\beta$ in $(n/r)^\beta$ (fest 0): nicht
   untersucht, weil das eine Kopie des Solvers erfordert (Schritt 5 im Plan,
   nur nach Rückfrage).
4. **Rangwahl- und Korrelationsdiagnosen** beruhen nur auf Seed 0.
5. **Rosenbrock:** Erfolg hängt fast nur am Startpunkt (Seed 3 nie). Deshalb
   ist die Zuordnung (c) für den Misserfolg sicher. Faktoren unter 1,3 sind
   dort nicht belastbar.

## 5. Dateien (relativ zu `studies/parameter_study/`)

- Stufenleiter: `results_v0012/ladder/ladder_table.txt`,
  `results_v0012/ladder/plots/ladder.png`, `results_v0012/ladder/plots/fixed_rank.png`
- Stufe 2: `results_v0012/stage2/stage2_table.txt`,
  `results_v0012/stage2/plots/{evals,time,rank}.png`
- Stufe 1: `results_v0012/stage1/stage1_table.txt`, `results_v0012/stage1/plots/`
- Diagnosen: `results_v0012/diagnostics/` (u. a. `psifold_s0.txt`,
  `rank_Ellipsoid_s0.*`, `rotell_Rotated_Ellipsoid_s0.png`)
- Rohdaten: `results_v0012/*/*.csv`. Plan und Details: `PLAN.md`.
