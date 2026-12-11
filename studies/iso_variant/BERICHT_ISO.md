# DLR-CMA-ES mit isotropem Rest (Stufe I)

Stand: 11.12.2026. Grundlage: Unit-Tests U1–U7 ($n$ von 8 bis 50) und die
Stufen I1 (70 Läufe), I2 (175 Läufe) und I3 (420 Läufe) bei $n = 100$.
**Stufe I4 (adaptiver Rang) ist nicht gerechnet.** Plan und Hypothesen:
`PLAN.md`.

**Code-Stand:** seamaze `ec782a1`, Variante `variants/dlr_variant_iso.py`.
I1–I3 gerechnet auf einem Ryzen 5 2600 mit 5 Prozessen, Unit-Tests auf dem
Laptop (i5-10210U).

**Kennzeichnung:** `[numerical]` = durch eigene Läufe oder Tests belegt;
`[code]` = aus dem Quelltext; `[conjecture]` = nicht durch einen eigenen Lauf
belegt.

**Begriffe:** „CMA-ES“ ist die Bibliotheks-`CMAES`, „Bibliothek“ die
Bibliotheks-DLR mit $C = U\,\mathrm{diag}(s)\,U^\top + \mathrm{diag}(\psi)$,
„Iso“ die neue Variante mit $C = U\Lambda U^\top + \psi\,(I - UU^\top)$ und
skalarem $\psi$. Wo nichts anderes steht, ist das Intervall 1 (auch bei
CMA-ES).

## Kurzfassung

1. **Bei vollem Rang ist Iso so gut wie CMA-ES**, auf allen sechs Funktionen
   und unabhängig von Rotationen. Der Rückstand der Bibliothek auf dem
   Rotated Ellipsoid (3,45-fach) verschwindet: 66,8k statt 230k
   Evaluierungen, CMA-ES braucht 66,7k `[numerical]`.
2. **Dieser Rückstand kommt also nicht von der Niedrigrang-Darstellung.** Bei
   vollem Rang kann auch die Bibliothek jedes $C$ darstellen; ihr
   Update trifft aber das CMA-ES-Update nicht (Abweichung bis 7,6 %)
   `[numerical]`.
3. **Bei kleinem Rang bringt Iso keinen Gewinn.** Auf dem Rotated Ellipsoid
   ist Iso 1,05-mal so teuer wie die Bibliothek. Auf Discus scheitert Iso bei
   Rang 1, 10 und 50, auf dem Ellipsoid bei Rang 1 und 10 `[numerical]`.
4. **Der Vorteil der Bibliotheks-Diagonale gilt nur achsenparallel.** Nach
   einer Rotation löst auch die Bibliothek Discus und Ellipsoid bei Rang 1
   und 10 nie (0/15), und bei vollem Rang steigt ihr Aufwand auf dem
   Ellipsoid auf das 3,6-Fache; auf Discus gelingen nur 4 von 15 Läufen
   `[numerical]`.
5. **Folgerung:** Iso behebt den Fehler bei vollem Rang, ist dort aber nur
   ein langsameres CMA-ES. Als Ersatz für die Bibliothek bei kleinem Rang
   taugt Iso in dieser Form nicht.

## 1. Hypothesen

| | Aussage | Ergebnis |
|---|---|---|
| H1 | volles Update exakt bei $r=n$ | **bestätigt**: Abweichung von $C^+$ in 600 Updates $\le 2{,}7\cdot10^{-15}$ (U3) |
| H2 | rotationsäquivariant | **bestätigt**: gekoppelte Läufe gleich bis $1{,}1\cdot10^{-11}$ (U7); I3 zeigt dasselbe statistisch |
| H3 | $M$ und $\psi$ KL-optimal bei fester Basis | **bestätigt**: keine von 3877 ausgewerteten Störungen war besser (U5) |
| H4 | Bibliothek bei $r=n$ nicht exakt, wenn der Niedrigrang-Teil indefinit ist | **bestätigt**: Abweichung bis $7{,}6\cdot10^{-2}$; der Teil ist in 99–100 % der Updates indefinit (U4) |
| H5 | Rotated Ellipsoid besser, achsenparalleler Ellipsoid schlechter | **nur teilweise**: Der Gewinn tritt nur bei vollem Rang ein, der Verlust bei jedem Rang |
| H6 | rotierter Discus mit $r=1$ lösbar | **widerlegt**: 0/15 |

## 2. Unit-Tests

Protokolle in `results/unit_tests/`, alle vom Laptop. U1 hat kein Protokoll.

| Test | Ergebnis `[numerical]` |
|---|---|
| U2 | $\mathrm{tr}(P_\perp C^+)$ gegen 100-stellige Referenz: relativer Fehler $\le 10^{-13}$ |
| U3 | volles Update gegen dichtes $C^+$: $\le 2{,}7\cdot10^{-15}$ |
| U4 | Bibliothek: Median der Abweichung 0,5–1,0 % je Lauf, maximal 7,6 % |
| U5 | keine Störung besser (vier Fälle, $n = 8$ und 20) |
| U6 | nahe am vollen Rang bei Kondition $10^{12}$: Fehler von $\psi$ bis 1,4 %, wenn das Komplement eine sehr kurze Richtung ist; sonst $\le 6\cdot10^{-4}$ |
| U7 | Iso unverändert unter Rotation; die Bibliothek weicht ab dem zweiten Schritt ab, nicht aber unter Permutationen mit Vorzeichen. Die Abweichung kommt also von der Diagonale |

U7 weicht in zwei Punkten vom Plan ab: $z_1$ wird mit der Basis gekoppelt,
weil sonst schon die willkürlichen Vorzeichen der Spalten von $U$ die Läufe
trennen. Und $r=10$ startet mit verschiedenen Eigenwerten, weil die Auswahl
der größten Eigenpaare bei $C_0 = I$ nicht eindeutig ist.

## 3. I1: voller Rang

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

- Iso liegt überall innerhalb von 2,5 % von CMA-ES. Die zwei
  Fehlläufe von CMA-ES auf Rosenbrock enden im lokalen Minimum
  $f = 3{,}987$; das ist kein belegter Vorteil von Iso.
- Iso verliert den Vorteil der Bibliothek auf dem achsenparallelen
  Ellipsoid (1,42-mal so viele Evaluierungen). Dieser Vorteil ist nicht
  robust: Nach Rotation braucht die Bibliothek 740k (Abschnitt 5).
- Mit dem automatischen Intervall gilt dasselbe: Iso und CMA-ES (ebenfalls
  automatisch) unterscheiden sich um höchstens 2,5 %, die Bibliothek braucht
  auf dem Rotated Ellipsoid 327k statt 166k.

## 4. I2: fester Rang, nicht rotiert

Median der Evaluierungen, Intervall 1; „–“ heißt in keinem Lauf gelöst
(0/5) `[numerical]`.

| Funktion | CMA-ES | Bibl. $r{=}1$ | Iso $r{=}1$ | Bibl. $r{=}10$ | Iso $r{=}10$ | Bibl. $r{=}50$ | Iso $r{=}50$ |
|---|---|---|---|---|---|---|---|
| Sphere | 12,1k | 11,9k | 12,0k | 12,1k | 11,8k | 11,8k | 12,0k |
| Bent-Cigar | 36,9k | 36,7k | 37,1k | 37,0k | 37,0k | 36,4k | 36,7k |
| Discus | 89,1k | 86,8k | **–** | 87,7k | **–** | 88,5k | **–** |
| Ellipsoid | 308k | 214k | **–** | 261k | **–** | 288k | 1,86 Mio. |
| Rotated Ellipsoid | 66,7k | 467k | 490k | 359k | 390k | 253k | 265k |
| Rosenbrock | 394k (8/10) | 644k (7/10) | 1,07 Mio. | 442k (9/10) | 505k (9/10) | 394k (9/10) | 418k (8/10) |

- **Rotated Ellipsoid:** Iso und Bibliothek sind praktisch gleich
  (ERT-Verhältnis 1,05). Hier begrenzt der Rang: Selbst mit $r=50$ brauchen
  beide rund das Vierfache von CMA-ES.
- **Discus und Ellipsoid:** Ohne Diagonale fehlt Iso die Beschreibung der
  Achsenskalen. Discus hat eine einzige kurze Richtung. Iso behält nur die
  größten Eigenpaare und kann sie mit kleinem Rang nicht speichern
  `[code]`. Die Kondition von $C$ erreicht bei $r=1$ nur $1{,}2\cdot10^2$,
  bei vollem Rang $8{,}1\cdot10^4$ `[numerical]`. Dass dies die Ursache ist,
  ist nicht getrennt geprüft `[conjecture]`.
- **Automatisches Intervall:** gleiches Bild; der Ellipsoid wird dann auch
  mit $r=50$ nicht gelöst.

## 5. I3: rotierte Funktionen

Je drei Haar-Rotationen mit fünf Startpunkten (15 Läufe), nicht rotiert
5 Läufe. Rotierte Läufe starten bei $R^\top x_0$, also beim selben
Funktionswert. Bent-Cigar (rund 37k) ist in allen Konfigurationen gleich und
fehlt hier. Alle Werte: `results/I3/I3_table.txt` `[numerical]`.

| Funktion | Verfahren | Rang | nicht rotiert | rotiert |
|---|---|---|---|---|
| Ellipsoid | CMA-ES | – | 308k | 307k |
| | Bibliothek | voll | 211k | **740k** |
| | Iso | voll | 301k | 304k |
| | Bibliothek | 10 / 1 | 261k / 214k | **0/15 / 0/15** |
| | Iso | 10 / 1 | 0/5 / 0/5 | 0/15 / 0/15 |
| Discus | CMA-ES | – | 89k | 90k |
| | Bibliothek | voll | 87k | **2,70 Mio. (4/15)** |
| | Iso | voll | 89k | 89k |
| | Bibliothek | 10 / 1 | 88k / 87k | **0/15 / 0/15** |
| | Iso | 10 / 1 | 0/5 / 0/5 | 0/15 / 0/15 |
| Rosenbrock | CMA-ES | – | 392k (4/5) | 398k |
| | Bibliothek | voll | 393k | 407k (12/15) |
| | Iso | voll | 395k | 398k (14/15) |
| | Bibliothek | 10 | 437k | 500k (14/15) |
| | Iso | 10 | 508k | 508k (14/15) |
| | Bibliothek | 1 | 642k (2/5) | 1,00 Mio. (13/15) |
| | Iso | 1 | 1,06 Mio. | 1,07 Mio. (13/15) |

![ECDF der Evaluierungen, rotiert gegen nicht rotiert](results/I3/I3_ecdf.png)

- **Iso ist unempfindlich gegen Rotationen:** Die Mediane unterscheiden sich
  um rund 1 %.
- **Die Bibliothek verliert rotiert ihren Vorsprung.** Auf Rosenbrock liegt
  sie dann fast gleichauf mit Iso, auf Ellipsoid und Discus scheitern bei
  kleinem Rang beide. Das gute Abschneiden der Bibliothek auf den
  achsenparallelen Funktionen ist also Achsenwissen der Diagonale.
- **Alle 14 ungelösten Rosenbrock-Läufe** (rotiert und nicht rotiert, alle
  Verfahren) enden im lokalen Minimum $f = 3{,}987$. Unterschiede in der
  Erfolgsquote sind bei dieser Laufzahl nicht belastbar.

## 6. Laufzeit und Zähler

Zeit pro Iteration in ms, Ellipsoid, ein Prozess, Ryzen `[numerical]`:

| | CMA-ES | $r=1$ | $r=10$ | $r=50$ | voll |
|---|---|---|---|---|---|
| Bibliothek, Intervall 1 | 1,99 | 0,82 | 1,09 | 3,96 | 4,27 |
| Iso, Intervall 1 | | 0,48 | 0,69 | 3,50 | 3,14 |
| Bibliothek, automatisch | 0,69 | – | 0,84 | 1,56 | 1,48 |
| Iso, automatisch | | – | 0,55 | 1,21 | 0,88 |

- Iso ist pro Iteration 12–42 % schneller als die Bibliothek, bei vollem
  Rang aber langsamer als CMA-ES.
- In allen 665 Läufen trat kein Absturz auf. Die 245 Iso-Läufe aus I1/I2 und
  die 180 aus I3 hatten keinen Eigenwert $\le 0$ und kein geklemmtes $\psi$.

## 7. Einordnung und offene Punkte

- **Zu `../parameter_study/BERICHT.md`:** Der Rückstand auf dem Rotated
  Ellipsoid ist dort der Darstellung (a) zugeordnet. Bei vollem Rang stimmt
  das nach I1 nicht, dort liegt er am Update der Bibliothek. Bei kleinem Rang
  bleibt es bei (a). Auch der Vorsprung der Bibliothek vor CMA-ES auf dem
  Ellipsoid bei vollem Rang ist achsenabhängig. Welcher Teil des Updates
  verantwortlich ist (Nullsetzen negativer Eigenwerte, getrennte Diagonale),
  ist nicht getrennt geprüft `[conjecture]`. Der Bericht dort ist nicht
  geändert.
- **I4 (adaptiver Rang) offen.** In einem Vorversuch vom Laptop (ein Seed,
  6000 Iterationen, `results/rank_statistics.txt`) blieb der Rang mit der
  Statistik aus dem Plan auf Discus, Ellipsoid und Rosenbrock bei 1.
  Dann wäre auf Discus und Ellipsoid dasselbe Scheitern wie in I2 zu
  erwarten `[conjecture]`.
- **Naheliegender nächster Schritt** (`PLAN.md`, Abschnitt 6): Eigenpaare
  nach KL auswählen, also auch kurze Richtungen behalten, oder eine gelernte
  Diagonale $D(U\Lambda U^\top + \psi P_\perp)D$.
- **Einschränkungen:** nur $n = 100$ und $\lambda = 17$; I3 nur mit
  Intervall 1 und den Rängen voll, 10 und 1; der rotierte Rosenbrock mit 5
  statt 10 Seeds je Rotation.

## Quellen

- Iso: `csv_data/results/I1/`, `I2/`, `I3/`; Zeiten: `It_ryzen/`.
- CMA-ES und Bibliothek nicht rotiert: aus
  `../parameter_study/csv_data/results/A/` und `E/` übernommen. Sechs dieser
  Läufe wurden zur Kontrolle nachgerechnet und sind in Evaluierungen und
  $f$ gleich (`Ir_ryzen/`).
- Tabellen: `results/I12/I12_table.txt`, `results/I3/I3_table.txt`;
  Auswertung: `analysis/analyze_I12.py`, `analysis/analyze_I3.py`.
