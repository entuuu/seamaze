# Plan: Überträgt sich die Ratenregel auf $n=1000$? (Stufe T11)

Stand: 28.12.2026, **T11p, T11k und T11a gerechnet, Ergebnisse in
Abschnitt 7**; T11b und T11c (Rotated Ellipsoid)
gerechnet, **kein Lauf gelöst** (Ende von Abschnitt 7). **Die Lernratenfrage
ist damit abgeschlossen**, Fazit am Ende. Branch `learning-rate-rule`.
Schließt die Lernratenfrage aus `PLAN_RATENREGEL.md` ab. Regeln und
Einstellungen wie in `PLAN.md`, Abschnitt 6.

## 1. Frage

Regel A berechnet die Raten $c_1$, $c_\mu$ aus $n$ und dem Rang $r$ (dd-CMA-ES,
Gl. (36), (37), mit $m=nr-r(r-1)/2$). Bei $n=300$ war sie 22 % besser als der
feste Faktor 16 und gleichauf mit Faktor 64 `[numerical]` (T8c, Ratenregeln
gegen feste Faktoren). Der beste feste Faktor wächst aber mit $n$.

**Trifft Regel A bei $n=1000$ ohne Nachstellen den besten festen Faktor?**
Dann muss man ihn nicht für jedes $n$ neu suchen, und das wäre ihr Nutzen.

Faktor, den Regel A bei $n=1000$ wählt `[numerical]`:

| Rang | 1 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| Faktor auf $c_1$ | 701 | 468 | 352 | 235 | 129 | 68 |

## 2. Einstellungen

$n=1000$, $\lambda=24$, Ziel $10^{-8}$, Budget $3\cdot10^4n$ (1,25 Mio.
Generationen), Update in jeder Generation, mit Reskalierung.

| Konfiguration | Rolle |
|---|---|
| Regel A | zu prüfen |
| Faktor 64 | bester getesteter Faktor bei $n=300$ (Stand vor T8r), unverändert übernommen |
| Faktor 256, 512 | Kandidaten für den besten Faktor bei $n=1000$ |

Faktor 16 (die Wahl $W$ aus $n=100$) entfällt: Er war schon bei $n=300$
klar schlechter.

**Rangobergrenze 20 für alle Konfigurationen** (`low_rank_max_dimension`,
vorhandenes Argument). Grund: Unter Regel A lief der Rang auf dem Ellipsoid
bei $n=300$ bis 222, ein Lauf dauerte 38 min (T8c). Mit festem Faktor 64 lag er
bei $n=300$ auf keiner Funktion über 14, die Grenze greift also
voraussichtlich nur bei Regel A. Ihr
Faktor bleibt dadurch $\ge68$.

**Kein CMA-ES:** Ein Lauf auf der Sphere dauerte 36 min (F3, Skalierung über
$n$), die anderen Funktionen dauern Stunden bis Tage. Verglichen wird unter
den DLR-Varianten. DLR Standard liegt aus F3 vor (Sphere, Bent-Cigar, Discus;
Seeds 0, 1).

## 3. Stufen

| Stufe | Inhalt | Läufe | Dauer |
|---|---|---|---|
| **T11p** Pilot | Zeit je Generation: je 2000 Generationen; Regel A und Faktor 64 auf beiden Ellipsoiden, dazu Rang 20 festgehalten, aber mit laufender Rangwahl auf dem Ellipsoid (teuerster Fall unter der Obergrenze) | 5 | wenige min |
| **T11k** Kappungstest | $n=300$, Ellipsoid, Regel A mit Obergrenze 20, Seeds 0–2, gegen die vorhandenen Läufe ohne Obergrenze | 3 | wenige min |
| **T11a** Hauptstufe | Sphere, Bent-Cigar, Discus, Ellipsoid; 4 Konfigurationen; Seeds 0–2 | 48 | 10–30 min `[conjecture]`, nach dem Piloten neu berechnet |
| **T11b** nur nach Rückfrage | Rotated Ellipsoid; Regel A und bester fester Faktor aus T11a; Seeds 0, 1 | 4 | vermutlich 1–3 h `[conjecture]` |

- **Woher die Dauer kommt:** Generationen mit dem Wachstum von $n=100$ auf
  $n=300$ (T8, Regel A) hochgerechnet: Sphere 4k, Discus 5k, Bent-Cigar 10k,
  Ellipsoid 39k, Rotated Ellipsoid 1,2 Mio. Angenommen sind 3–8 ms je
  Generation; F3 maß 2,5–2,9 ms bei Rang 1–2.
- **Zeitregel:** Ergibt der Pilot für T11a mehr als 1 h, melde ich mich vor
  dem Start.
- **Rosenbrock fehlt:** hochgerechnet 0,85 Mio. Generationen je Lauf, und
  wegen des lokalen Minimums bräuchte es viele Seeds.

**Festgelegt am 28.12.2026 vor T11b:** Bester fester Faktor ist 512. Berichtet
wird der ERT je Konfiguration. Löst ein Lauf im Budget nicht, wird der
erreichte Funktionswert verglichen, nur beschreibend. „Hält auch bei echter
Struktur“ heißt: Regel A löst mindestens so viele Läufe wie Faktor 512, und
ihr ERT ist höchstens 1,15-mal so hoch.

**T8r (Nachholung):** Faktor 128 bei $n=300$ mit mitlaufender Diagonale, sonst
genau wie in T8c (sechs Funktionen, dieselben Seeds, keine Obergrenze), 20
Läufe. Geprüft wird E3 aus `PLAN_RATENREGEL.md` (Regel A höchstens 1,15-mal so
teuer wie der beste feste Faktor, mit und ohne Rosenbrock), jetzt gegen den
besten aus 16, 64 und 128.

**Kappungstest:** bestanden, wenn alle 3 Läufe lösen und der ERT höchstens
1,15-mal so hoch ist wie ohne Obergrenze (235k). Sonst berichte ich, bevor
T11a startet.

## 4. Auswertung (vorab festgelegt)

ERT = Evaluierungen aller Läufe / Zahl der Erfolge. $G$ = geometrisches Mittel
der ERT-Verhältnisse über **Discus und Ellipsoid**. Sphere und Bent-Cigar
hängen kaum von der Rate ab (bei $n=300$ höchstens 4 % Unterschied zwischen
Regel A, Faktor 16 und 64 `[numerical]`) und würden $G$ nur verwässern; sie
zählen als Nebenbedingung. $f^\ast$ ist der feste Faktor mit dem kleinsten ERT
im geometrischen Mittel über Discus und Ellipsoid unter denen, die alle Läufe
lösen.

| | Bedingung |
|---|---|
| **M1** zuverlässig | Regel A löst alle 12 Läufe, kein Absturz |
| **M2** besser als der alte Faktor | $G(A/64)\le1/1{,}15$ |
| **M3** nah am besten Faktor | $G(A/f^\ast)\le1{,}15$; Sphere und Bent-Cigar je $\le1{,}15$ |

| Ergebnis | Folgerung |
|---|---|
| M1, M2, M3 | Regel A überträgt sich; sie ersetzt das Suchen eines Faktors |
| M1, M3, nicht M2 | Regel gut, aber Faktor 64 reicht auch bei $n=1000$; kein Nutzen belegt |
| M1, M2, nicht M3 | richtige Richtung, falsche Stärke; berichten, nicht nachstellen |
| M1, weder M2 noch M3 | Regel A überträgt sich nicht |
| nicht M1 | Regel A für große $n$ verworfen |

**Damit endet die Lernratenfrage**, egal wie es ausgeht. Regel und
Obergrenze werden nach den Läufen nicht angepasst. T11b ist eine Ergänzung und
ändert die Entscheidung nicht, zeigt aber, ob sie auf einer Funktion mit
echter Struktur hält.

**Berichtet wird außerdem:** Rang, Anteil der Generationen an der Obergrenze,
mittlerer Faktor von Regel A, Zeit je Lauf.

## 5. Risiken

1. **Absturz:** Faktor 128 brach bei $n=300$ auf beiden Ellipsoiden mit einer
   singulären Matrix ab ($c=c_1+c_\mu=0{,}016$). Bei $n=1000$ liegt Regel A mit
   höchstens $0{,}009$ darunter, Faktor 512 bei $0{,}007$. Ob $c$ allein den
   Absturz bestimmt, ist offen `[conjecture]`. **Nachtrag:** Die Läufe mit
   Faktor 128 waren falsch eingestellt (Abschnitt 7), der Vergleich ist
   hinfällig.
2. **Obergrenze prägt das Ergebnis:** Hängt Regel A lange bei Rang 20, misst
   T11a eher „Faktor 68“ als die Regel. Liegt der Anteil auf dem Ellipsoid über
   50 %, steht das als Einschränkung im Ergebnis.
3. **Bester Faktor am Rand:** Ist $f^\ast=512$, kann ein größerer noch besser
   sein. M3 gilt dann nur gegen die getesteten Faktoren.

**Grenzen:** 3 Seeds. Entscheidend sind zwei Funktionen ohne Korrelation
zwischen den Koordinaten, dort lernt vor allem die Diagonale. Für Funktionen
mit echter Struktur sagt erst T11b etwas, mit nur 2 Seeds.

## 6. Code und Ausgaben

Keine neue Variante. Stufen `T11p`, `T11k`, `T11a`, `T11b` in `study_tune.py`
mit Label-Zusatz `| rmax=20`; `analysis/analyze_T11.py`; Daten in
`csv_data/results/T11*/`, Tabellen und Grafiken in `results/T11*/`. Vor dem
Start: ein Lauf mit Obergrenze $n$ muss bitweise gleich dem Lauf ohne
Obergrenze sein, und mit Obergrenze 20 darf der Rang nie über 20 liegen.

## 7. Ergebnisse (28.12.2026)

**Auf den vier Funktionen von T11a überträgt sich Regel A auf $n=1000$: M1, M2
und M3 sind erfüllt. Auf dem Rotated Ellipsoid (T11b) scheitert sie, ebenso
Faktor 512.** Alle
Zahlen `[numerical]`; Tabelle `results/T11a/T11a_table.txt`, Grafik
`results/T11a/T11a.png`.

**Vorstufen:** Kappungstest T11k (Obergrenze 20 bei $n=300$, Ellipsoid)
bestanden: ERT 211k mit gegen 235k ohne Obergrenze; Seed 0 in 63 s statt
2265 s. Pilot T11p: 3,2–3,6 ms je Generation bei kleinem Rang, 13 ms dauerhaft
an der Obergrenze.

**Fehler in T11a, behoben:** Bei den Faktoren 256 und 512 blieb die Rate der
Diagonale bei 64 stehen. Der Deckel stammt aus dem Parameterraum von T1/T2
(`F_DIAG_MAX` in `space.py`, `PLAN.md`, Abschnitt 3) und wurde hier übersehen.
Aufgefallen ist es, weil Regel A auf dem Discus bei mittlerem Faktor 587 mit
140k Evaluierungen löste, der feste Faktor 512 aber 334k brauchte. Die 24
betroffenen Läufe sind als **T11r** mit mitlaufender Diagonale wiederholt
(Label `fd=256`, `fd=512`; Prüfung `run_tune.py factorcheck`). Regel A und
Faktor 64 sind nicht betroffen. Die falschen Läufe stehen in der Tabelle mit
Stern und zählen nicht. Kriterien und Konfigurationen blieben wie geplant.

ERT in Tausend Evaluierungen, alle Läufe gelöst (3/3):

| | Regel A | Faktor 64 | Faktor 256 | Faktor 512 | mittlerer Faktor von A |
|---|---|---|---|---|---|
| Sphere | 112 | 113 | 112 | 112 | 662 |
| Bent-Cigar | 265 | 260 | 257 | 270 | 531 |
| Discus | **140** | 214 | 160 | 143 | 587 |
| Ellipsoid | **685** | 1246 | 749 | 818 | 233 |

| Bedingung | Wert | |
|---|---|---|
| M1, Regel A löst alles | 12/12, kein Absturz | erfüllt |
| M2, $G(A/64)\le0{,}87$ | 0,60 (95 %: 0,58–0,62) | erfüllt |
| M3, $G(A/f^\ast)\le1{,}15$, $f^\ast=512$ | 0,91 (0,88–0,94); Sphere 1,00, Bent-Cigar 0,98 | erfüllt |

- **Der beste feste Faktor hängt von der Funktion ab:** 512 auf dem Discus,
  256 auf dem Ellipsoid. Regel A trifft beides, weil der Rang auf dem
  Ellipsoid höher ist (im Mittel 7 statt 1,5) und die Rate dort senkt.
- **Faktor 64 ist bei $n=1000$ zu klein**, obwohl er bei $n=300$ der beste
  unter den bis dahin richtig gerechneten war.
- **Obergrenze:** Regel A erreicht auf dem Ellipsoid zwar Rang 20, bleibt aber
  im Median unter 1 % der Generationen dort. Risiko 2 ist nicht eingetreten.
- **Zeit:** Ellipsoid 173 s je Lauf gegen 475 s bei Faktor 64.
- **Gegen DLR Standard** (F3, 2 Seeds): Discus 140k statt 3699k, Bent-Cigar
  265k statt 354k, Sphere gleich.
- **Abstürze:** Mit mitlaufender Diagonale gibt es keine mehr. Bei $n=1000$
  lagen sie an den ungleichen Raten von Struktur und Diagonale, nicht am großen
  Faktor.

**Grenzen:**
- 3 Seeds, vier Funktionen; entscheidend sind zwei ohne Korrelation zwischen
  den Koordinaten. Für echte Struktur fehlt T11b.
- $f^\ast=512$ liegt am Rand des Rasters, ein größerer Faktor ist nicht
  geprüft. 256 und 512 sind im Mittel fast gleich gut.
- Bei $n=30$ war Regel A schlechter als Faktor 16 (T8b). „Überträgt sich“ gilt
  für $n=100$ bis 1000.
- Ohne Rangobergrenze ist Regel A bei $n=1000$ nicht geprüft.

**T8r, Faktor 128 bei $n=300$ korrekt nachgeholt** (20/20 gelöst): 128 ist dort
der beste feste Faktor. Regel A (ohne Obergrenze) liegt um 15,3 % dahinter
(ohne Rosenbrock 7,0 %) und verfehlt die Grenze von 15 % knapp. Einzelheiten in
`PLAN_RATENREGEL.md`, Abschnitt 9. Damit ist der Satz „bei $n=300$ gleichauf mit
dem besten festen Faktor“ aus Abschnitt 1 überholt.

### T11b, Rotated Ellipsoid bei $n=1000$: 0 von 4 gelöst

Tabelle `results/T11b/T11b_table.txt`, Grafik `results/T11b/T11b.png`
`[numerical]`:

| | Seed | bester Wert | Evaluierungen | Ende |
|---|---|---|---|---|
| Regel A | 0 | 337 | 6,7 Mio. | Kondition zu groß |
| Regel A | 1 | 1032 | 5,7 Mio. | singuläre Matrix |
| Faktor 512 | 0 | 9043 | 2,5 Mio. | Kondition zu groß |
| Faktor 512 | 1 | 14661 | 2,3 Mio. | Kondition zu groß |

- **Die Bedingung „hält auch bei echter Struktur“ ist damit nicht belegt.**
  Formal sind es 0 gegen 0 gelöste Läufe, ein ERT existiert nicht. Regel A
  kommt weiter und entgleist später, löst aber nichts.
- **Was passiert:** Die Varianzen in $\psi$ laufen auseinander, während der
  Funktionswert stehen bleibt. $\psi_{\max}/\psi_{\min}$ steigt von $10^4$
  (Faktor 512 nach 31–34 Tsd. Generationen, Regel A nach 121 Tsd.) auf
  $10^{28}$ bis $10^{30}$ am Ende. Das Budget war nicht der Grund: Es war erst
  zu 8–22 % verbraucht.
- **Hinweis auf die Rate als Ursache** `[conjecture]`: Bei $n=300$ (alle
  gelöst, Seed 0) wächst der größte Wert von $\psi_{\max}/\psi_{\min}$ mit dem
  Faktor: 48 bei 16, 730 bei Regel A, 2600 bei 64, $2\cdot10^5$ bei 128
  `[numerical]`. Bei $n=1000$ entgleist die schnellere Einstellung früher. Ob
  ein kleiner Faktor bei $n=1000$ löst, ist nicht gerechnet.

**Folge für die Entscheidung:** Die Einstufung aus T11a bleibt wie im Plan
festgelegt, gilt aber nur für Funktionen ohne Korrelation zwischen den
Koordinaten. Allgemein sicher ist Regel A bei $n=1000$ nicht.

### T11c, letzter Test: Faktor 64 auf dem Rotated Ellipsoid

Festgelegt am 28.12.2026 vor dem Start. Faktor 64, sonst wie T11b
(Obergrenze 20, Seeds 0 und 1, volles Budget). Entgleist heißt
$\psi_{\max}/\psi_{\min}>10^{10}$ oder Abbruch wegen Kondition oder singulärer
Matrix.

| Ergebnis (beide Seeds) | Folgerung |
|---|---|
| gelöst | Regel A und Faktor 512 sind hier zu schnell |
| nicht gelöst, nicht entgleist | kleine Rate ist stabil, das Budget reicht nicht; Vergleich über den besten Wert |
| entgleist | keine der getesteten Raten schafft die Funktion bei $n=1000$ |
| Seeds uneinig | offen; so berichten |

Danach kommt zur Lernrate nichts mehr dazu.

**Ergebnis T11c** `[numerical]` (`analysis/analyze_T11c.py`,
`results/T11c/T11c_table.txt`): 0 von 2 gelöst, beide Läufe nutzen das volle
Budget von 30 Mio. Evaluierungen.

| | Seed | bester Wert | Evaluierungen | größtes $\psi_{\max}$ | $\psi_{\max}/\psi_{\min}$ am Ende |
|---|---|---|---|---|---|
| Faktor 64 | 0 | $1{,}4\cdot10^{-6}$ | 30 Mio. (Budget) | 3,8 | $1{,}5\cdot10^{3}$ |
| Faktor 64 | 1 | $3{,}1\cdot10^{-6}$ | 30 Mio. (Budget) | 80 | $1{,}0\cdot10^{4}$ |
| Regel A | 0 | 337 | 6,7 Mio. (Abbruch) | $4\cdot10^{8}$ | $2\cdot10^{30}$ |
| Faktor 512 | 0 | 9043 | 2,5 Mio. (Abbruch) | $6\cdot10^{8}$ | $2\cdot10^{28}$ |
| Faktor 512 | 1 | 14661 | 2,3 Mio. (Abbruch) | $3\cdot10^{8}$ | $2\cdot10^{29}$ |

Regel A, Seed 1 (1032 nach 5,7 Mio.) brach mit einer Ausnahme ab und hat
keinen Verlauf. Faktor 64 stand mit Seed 1 dort bei 1017, also gleichauf; mit
Seed 0 lag er nach 6,7 Mio. bei 220 gegen 337.

- **Nach der festgelegten Regel: „entgleist“.** Beide Seeds überschreiten
  zeitweise $\psi_{\max}/\psi_{\min}>10^{10}$ (Seed 0 um Generation 582–595
  Tsd., Seed 1 um 928–961 Tsd.). Wörtlich hieße das: keine getestete Rate
  schafft die Funktion bei $n=1000$. Im Budget stimmt das.
- **Nachträgliche Einordnung (nicht vorab festgelegt):** Das Kriterium trennt
  zwei verschiedene Vorgänge nicht. Bei Faktor 64 fällt nur $\psi_{\min}$
  vorübergehend auf etwa $10^{-15}$; $\psi_{\max}$ bleibt klein, $f$ fällt
  weiter, und das Verhältnis erholt sich. Bei Regel A und Faktor 512 wächst
  auch $\psi_{\max}$ auf über $10^8$, $f$ bleibt stehen, und der Lauf bricht
  ab. Inhaltlich passt daher die Zeile „kleine Rate ist stabil, das Budget
  reicht nicht“ besser.
- **Fehlendes Budget** `[conjecture]`: $f$ fällt zuletzt um 0,31
  Zehnerpotenzen je 1 Mio. Evaluierungen. Hochgerechnet fehlen 7–8 Mio., also
  rund ein Viertel mehr. Gerechnet ist das nicht.

## 8. Fazit zur Lernrate

- **Meist überträgt sich Regel A** ohne Nachstellen, verglichen mit dem besten
  getesteten festen Faktor `[numerical]`: $n=100$ innerhalb von 4 %, $n=300$
  15 % dahinter (beide mit Rosenbrock und Rotated Ellipsoid), $n=1000$ 9 %
  besser (nur Discus und Ellipsoid, mit Rangobergrenze 20). Ausnahme: Bei
  $n=30$ ist sie schlechter als Faktor 16.
- **Beim Rotated Ellipsoid, $n=1000$, ist sie zu schnell.** Faktor 64 läuft
  dort stabil, Regel A (Faktor 68 bis 701 je nach Rang) und Faktor 512
  nicht `[numerical]`, 2 Seeds.
- **Folge:** Eine Rate nur aus $n$ und Rang reicht nicht für alle Funktionen.
  Auf Discus und Ellipsoid ist Faktor 64 bei $n=1000$ im Mittel rund 1,7-mal so
  teuer wie Regel A, auf dem Rotated Ellipsoid ist er der einzige stabile.
- **Offen:** warum die Varianzen bei hoher Rate auseinanderlaufen; wo zwischen
  64 und Regel A die Grenze liegt; Verhalten ohne Rangobergrenze.
