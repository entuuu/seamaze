# DLR-CMA-ES mit isotropem Rest (Stufe I)

Stand: 16.12.2026. Ersetzt die Fassung vom 11.12.2026, die nur die
ursprüngliche Auswahlregel kannte. Plan und Hypothesen: `PLAN.md`.

**Grundlage:** Benchmarks bei $n = 100$ mit 1595 Läufen, dazu
Diagnoseläufe und Unit-Tests ($n$ von 8 bis 100).

| Stufe | Inhalt | Läufe |
|---|---|---|
| I1 | Iso mit vollem Rang | 70 |
| I2 | Iso mit festem Rang 1, 10, 50, ursprüngliche Auswahl | 175 |
| I3 | rotierte Funktionen, voller Rang, Rang 10 und 1 | 420 |
| I5, I5L | Iso mit Rang 10 und 50, neue Auswahl; Bibliothek mit Rang 50 rotiert | 440 |
| I4n | Iso mit adaptivem Rang; Bibliothek mit adaptivem Rang rotiert | 155 |
| I6 | Iso mit adaptivem Rang, andere Schwellen und Wartezeiten der Rangregel | 335 |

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
- **Lange und kurze Richtungen:** Die Kovarianz $C$ legt fest, wie weit der
  Algorithmus in jede Richtung streut, wenn er neue Punkte zieht. $\lambda$
  ist diese Streuung (als Varianz) in einer gelernten Richtung, $\psi$ die
  durchschnittliche Streuung in allen übrigen.
  - **Lang** ($\lambda > \psi$): Hier wird weiter gesucht als im
    Durchschnitt. Das passt, wenn die Zielfunktion in dieser Richtung flach
    ist und große Schritte nötig sind. Beispiel Bent-Cigar: eine flache
    Richtung, alle anderen sind steil.
  - **Kurz** ($\lambda < \psi$): Hier wird weniger weit gesucht. Das passt,
    wenn die Funktion in dieser Richtung steil ist, also schon ein kleiner
    Schritt den Wert stark ändert. Beispiel Discus: eine steile Richtung, alle
    anderen sind flach. Kennt der Algorithmus diese eine Richtung nicht, muss
    er überall kleine Schritte machen und kommt kaum voran.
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
| **Update** | gelernter Teil und Diagonale getrennt; negative Eigenwerte werden auf 0 gesetzt, danach wird die Diagonale angepasst | gelernte Richtungen und Rest werden zusammen aktualisiert, nichts wird abgeschnitten. $\psi$ ist die durchschnittliche Varianz aller nicht gelernten Richtungen. Werden alle Richtungen gelernt, ist das Ergebnis genau das CMA-ES-Update |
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
5. **Die Schwelle der Rangregel beeinflusst die Geschwindigkeit, die
   Wartezeit kaum.** Mit Schwellen von 3 bis 12 und Wartezeiten von 500 bis
   2000 Generationen lösen alle Läufe ihre Funktion. Auf dem Ellipsoid liegen
   zwischen den Schwellen 3 und 12 aber 0,9 und 2,1 Mio. Evaluierungen
   (Abschnitt 5.3) `[numerical]`.
6. **Die Aussagen gelten nur für $n = 100$.** Die Parameter der Rangregel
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

### Der K-Schritt: Form A und Form B

**Wozu der K-Schritt dient.** In jeder Generation ändert sich die Kovarianz.
Auch die gelernten Richtungen $U$ müssen sich mitdrehen. Der K-Schritt
berechnet, wohin das Update die bisherigen Richtungen verschiebt. Das Ergebnis
$K$ hat eine Spalte je gelernter Richtung. Zusammen mit einigen neuen
Kandidaten bildet es den Suchraum, aus dem danach die Richtungen für die
nächste Generation gewählt werden. Was hier verloren geht, kann die Auswahl
später nicht zurückholen.

**Der Unterschied ist das Gewicht, mit dem die alte Richtung eingeht.** Jede
Spalte ist eine Summe aus der alten Richtung $u_j$ und einem Beitrag $R_j$ der
neuen Schritte:

$$
\text{Form A: }\ K_j = (1-d)\,\lambda_j\,u_j + R_j ,
\qquad
\text{Form B: }\ K_j = (1-d)\,(\lambda_j-\psi)\,u_j + R_j .
$$

Dabei ist $1-d$ der Anteil der alten Kovarianz, der im Update erhalten bleibt
(nahe 1). $R_j$ ist in beiden Formen gleich. Es stammt aus zufällig gezogenen
Schritten und lenkt die Spalte etwas ab. Je kleiner das Gewicht der alten
Richtung ist, desto stärker wirkt diese Ablenkung.

Form A fragt also: Wie groß ist die Varianz in dieser Richtung? Form B fragt:
Wie stark **unterscheidet** sie sich vom Rest? Ein Beispiel mit $\psi=1$:

| Richtung | Varianz $\lambda$ | Gewicht in Form A | Gewicht in Form B |
|---|---|---|---|
| lang | 100 | 100 | 99 |
| kurz | 0,01 | **0,01** | **−0,99** |
| wie der Rest | 1 | 1 | 0 |

- **Lange Richtungen** behandeln beide Formen fast gleich.
- **Kurze Richtungen** haben in Form A fast kein Gewicht, obwohl sie besonders
  wichtig sind. Schon die kleine Ablenkung durch $R_j$ verdreht sie merklich.
  In Form B ist ihr Gewicht groß. Das Minuszeichen stört nicht, denn für eine
  Richtung ist das Vorzeichen egal.
- **Richtungen wie der Rest** haben in Form B kein Gewicht. Das ist
  gewollt, weil sie keine Information tragen.

**Wie groß der Effekt ist.** Im Test mit diesen Werten (lange und kurze
Richtung, 50 Dimensionen, 500 Wiederholungen) verdreht ein einziger K-Schritt
die kurze Richtung in Form A im Median um rund 6 Grad, in Form B um weniger
als 0,1 Grad `[numerical]` (U10). Ein Lauf hat Tausende Generationen, deshalb
zählt auch eine kleine Verdrehung je Schritt.

**Form B allein reicht nicht.** Sie hält kurze Richtungen im Suchraum.
Behalten werden sie erst, wenn auch die Auswahl sie nicht verwirft. Deshalb
wirken beide Änderungen nur gemeinsam (Abschnitt 4.1 und Hypothese H8).

**Verhältnis zur Bibliothek.** Form B ist deren K-Schritt: Die Bibliothek
speichert $s$, die zusätzliche Varianz über dem Rest, und das entspricht genau
$\lambda-\psi$. Form A war die erste Fassung von Iso.

**Theoretische Begründung.** Form B folgt in erster Ordnung genau der
DLR-Gleichung für dieses Modell, Form A nicht (siehe „Iso als DLR-Methode“
unten).

**Nachteil von Form B.** Zu Beginn ist $C=I$, also $\lambda_j=\psi$ für alle
Richtungen. Dann sind alle Gewichte null, und $K$ besteht nur aus den neuen
Schritten. Bei bestimmten Starträngen reichen diese nicht aus, um alle Spalten
zu füllen (Einschränkung in Abschnitt 8).

### Iso als DLR-Methode

DLR (dynamische Niedrigrang-Approximation) verfolgt eine große Matrix, die sich
nach einer Differentialgleichung $\dot C = F(C)$ entwickelt, in einer sparsamen
Form. Damit $C$ in dieser Form bleibt, wird die Änderung $F$ auf die in der Form
erlaubten Änderungen projiziert. Für die Form von Iso haben Bonnabel, Lambert
und Bach (2024) diese Projektion hergeleitet.

**Was das Paper macht.** Die Autoren ergänzen die übliche Form $URU^\top$ um
einen Rest, damit die Matrix invertierbar bleibt. Sie behandeln zwei Varianten:

| im Paper | Form | entspricht |
|---|---|---|
| „PPCA“ | $URU^\top + s\,(I-UU^\top)$ | Iso |
| „FA“ (Faktoranalyse) | $URU^\top + \mathrm{diag}(\psi)$ | Bibliothek |

Die erste Form wählen sie ausdrücklich so, dass Varianzen in den gelernten
Richtungen auch kleiner als $s$ sein dürfen. Getestet wird vor allem an einem
Kalman-Filter, nicht an einem Optimierungsverfahren. Beide Formen sind dort
deutlich genauer als reines DLR. „FA“ ist am genauesten, vor allem weil das
Rauschen im Beispiel je Koordinate verschieden ist. Das passt zum Vorteil der
Bibliothek auf dem achsenparallelen Ellipsoid.

**Was daraus für Iso folgt.** Mit $P_\perp = I-UU^\top$ und $M$ als
$r\times r$-Matrix der gelernten Varianzen (zu Beginn $\Lambda$) lautet die
projizierte Gleichung (dort Prop. 2)

$$
\dot\psi=\frac{\mathrm{tr}(P_\perp F)}{n-r},\qquad
\dot M=U^\top F U,\qquad
\dot U=P_\perp F U\,(\Lambda-\psi I)^{-1}.
$$

- **Die Formel für $\psi$ ist hergeleitet, keine Heuristik.** Iso berechnet
  $\psi$ aus der Spur von $C^+$ außerhalb der gelernten Richtungen. Das ist der
  diskrete Schritt zur ersten Gleichung.
- **K-Schritt B ist der richtige.** Nach der dritten Gleichung hängt die Drehung
  einer Richtung vom Abstand $\lambda_j-\psi$ ab. Form B dreht in erster Ordnung
  genau so. Form A dreht um den Faktor $(\lambda_j-\psi)/\lambda_j$ falsch: bei
  langen Richtungen fast 1, bei einer kurzen mit $\lambda_j/\psi=0{,}01$ aber
  $-99$. Mit immer kleinerer Schrittweite geht der Fehler eines Updates mit
  Form B gegen null, mit Form A bleibt er bei rund 21 % `[numerical]`
  ($n=50$, $r=4$). Die Herleitung ist eine eigene Rechnung und noch nicht
  gegengelesen.
- **Division durch $\Lambda-\psi I$.** Ist eine gelernte Richtung so lang wie der
  Rest, ist diese Inverse nicht definiert. Beim Start mit $C=I$ gilt das für
  alle Richtungen. Der K-Schritt von Iso braucht sie nicht.
- **Alte Basis.** Der rangadaptive Integrator von Ceruti, Kusch und Lubich (2022)
  nimmt die alte Basis $U$ mit in den Suchraum auf. Die Bibliothek und Iso tun
  das nicht `[code]`. Mit ihr wären Form A und B gleichwertig. Ob das in Läufen
  hilft, ist nicht getestet.

**Was das Paper offen lässt.** Der Rang ist dort fest. Ein Kriterium, ihn zu
wählen oder laufend anzupassen, nennen die Autoren als offene Frage. Als ersten
Ansatz schlagen sie vor, den Teil der Änderung zu messen, der bei der Projektion
verloren geht. Für Iso müsste man ihn vermutlich über viele Generationen sammeln,
denn eine einzelne reicht nicht, um neue Richtungen zu erkennen (Abschnitt 5.1)
`[conjecture]`. Kurze Richtungen lässt ihre Form zu, sie untersuchen sie aber
nicht weiter.

Herleitungen und Abbildungen dazu stehen in `betreuer/ISO_UEBERBLICK.tex`,
Abschnitt 3, die Kontrollrechnungen in `betreuer/check_theory.py`.

### Bezug zu PPCA und XCA

Das Kovarianzmodell von Iso ist aus der Statistik bekannt. Grundlage ist die
probabilistische PCA (PPCA) von Tipping und Bishop (1999). Die in Iso
verwendete Form, in der gelernte Richtungen auch kürzer sein dürfen als der
Rest, ist die „Extreme Components Analysis“ (XCA) von Welling, Agakov und
Williams (2003). Dieser Abschnitt erklärt zuerst die PPCA und danach, was XCA
daran ändert. Gleichungsnummern in Klammern beziehen sich auf die Paper und
dienen nur zum Nachschlagen; ohne weitere Angabe ist die PPCA gemeint.

**Worum es in der PPCA geht.** Gegeben sind $N$ Datenpunkte in $n$
Dimensionen mit der Stichprobenkovarianz $S$. Gesucht ist eine
Normalverteilung, die zu den Daten passt, aber mit wenigen Parametern
auskommt. Die Annahme: Die Daten streuen vor allem in $r$ wichtigen
Richtungen, dazu kommt in allen Richtungen gleich starkes Rauschen mit Varianz
$\sigma^2$. Das ergibt die Kovarianz (Gl. 3)

$$
C = WW^\top + \sigma^2 I ,
$$

wobei die $n\times r$-Matrix $W$ die wichtigen Richtungen enthält.

**1. Die Formel ist dieselbe, solange nur lange Richtungen gelernt werden.**
Die beste Wahl von $W$ lässt sich direkt angeben (Gl. 7):
$W = U(\Lambda-\sigma^2I)^{1/2}$. Dabei enthält $U$ die $r$
behaltenen Eigenvektoren von $S$ und $\Lambda$ die zugehörigen Eigenwerte,
also die Varianzen in diesen Richtungen. Einsetzen ergibt

$$
C = U(\Lambda-\sigma^2I)U^\top + \sigma^2 I
  = U\Lambda U^\top + \sigma^2\,(I-UU^\top).
$$

Das ist die Iso-Formel mit $\psi=\sigma^2$: In den gelernten Richtungen gilt
die Varianz $\lambda_j$, in allen übrigen $\psi$. Die Wurzel verlangt aber
$\lambda_j>\sigma^2$. Kurze Richtungen kann die PPCA so nicht darstellen; das
erlaubt erst XCA (unten).

**2. Der Rest wird gleich bestimmt.** In der PPCA ist $\sigma^2$ der
Mittelwert der $n-r$ verworfenen Eigenwerte (Gl. 8):

$$
\sigma^2 = \frac{1}{n-r}\sum_{j\ \text{verworfen}}\lambda_j .
$$

Iso macht dasselbe: $\psi$ ist die Varianz außerhalb der gelernten Richtungen,
gemittelt über diese $n-r$ Richtungen.

**3. Beide minimieren dieselbe Größe.** Die Ausgangsfragen klingen
verschieden:

- *PPCA:* Welche Kovarianz $C$ macht die beobachteten Daten am
  wahrscheinlichsten? Das ist die Maximum-Likelihood-Schätzung.
- *Iso:* Welche darstellbare Kovarianz $C$ kommt dem CMA-ES-Update $C^+$ am
  nächsten? Das volle $C^+$ kann Iso nicht speichern, es muss also eine
  möglichst gute Näherung finden.

Für „am nächsten“ braucht es ein Abstandsmaß. Hier ist das die
Kullback-Leibler-Divergenz (KL-Abstand). Sie misst, wie stark sich zwei
Wahrscheinlichkeitsverteilungen unterscheiden, und ist nur dann null, wenn
beide gleich sind. Für zwei Normalverteilungen mit gleichem Mittelwert gilt

$$
\mathrm{KL}(C^+\,\|\,C) = \tfrac12\Big[\mathrm{tr}(C^{-1}C^+) + \ln\lvert C\rvert
 \;-\; \ln\lvert C^+\rvert - n\Big].
$$

Die letzten beiden Terme hängen nicht von $C$ ab und spielen bei der Suche
keine Rolle. Die Likelihood der PPCA führt auf denselben Ausdruck (Gl. 4). Zu
minimieren ist also

$$
\text{PPCA: }\ \mathrm{tr}(C^{-1}S)+\ln\lvert C\rvert,
\qquad
\text{Iso: }\ \mathrm{tr}(C^{-1}C^+)+\ln\lvert C\rvert .
$$

Der einzige Unterschied ist das Ziel: bei der PPCA die Kovarianz $S$ der
Daten, bei Iso das Update $C^+$. Anschaulich halten sich die beiden Terme die
Waage. Der erste wird groß, wenn $C$ in einer Richtung zu wenig Varianz hat,
der zweite, wenn $C$ insgesamt zu viel hat. Dass Iso $\lambda$ und $\psi$ bei
gegebenen Richtungen in diesem Sinn optimal wählt, ist Hypothese H3.

**4. Die Suche nach den Richtungen ist verwandt.** Die PPCA lässt sich auch
schrittweise lösen (EM-Algorithmus). Ein Schritt multipliziert $S$ mit den
bisherigen Richtungen (Gl. 29) und erhält so verbesserte Richtungen. Der
K-Schritt in Form A macht dasselbe mit $C^+$: Er berechnet $C^+U$. Beide
bevorzugen dabei Richtungen mit großer Varianz. (Eigene Rechnung, steht nicht
im Paper.)

**Bibliothek und Iso verhalten sich wie Faktoranalyse und PPCA.** Die
Faktoranalyse ist ein älteres, eng verwandtes Verfahren. Sie erlaubt für jede
Koordinate eine eigene Restvarianz, genau wie die Bibliothek mit ihrer
Diagonale. PPCA hat nur eine gemeinsame, wie Iso. Tipping und Bishop nennen die
Folge (dort Abschnitt 3.3): Dreht man die Daten, dreht sich die Lösung der
PPCA einfach mit. Die Faktoranalyse verträgt dafür, dass einzelne Koordinaten
in anderen Einheiten gemessen werden. Das ist der theoretische Hintergrund von
H2 (Iso ist unabhängig von Drehungen) und H5 (Iso gewinnt gedreht und verliert
achsenparallel).

**Von der PPCA zu XCA: auch kurze Richtungen behalten.** Welche $r$
Richtungen soll man behalten? Setzt man die optimalen Varianzen ein, bleibt zu
minimieren (Gl. 19)

$$
\sum_{j\ \text{behalten}}\ln\lambda_j \;+\; (n-r)\,\ln\psi .
$$

Tipping und Bishop zeigen (dort Anhang A.2): Am besten verwirft man
Eigenwerte, die der Größe nach nebeneinander liegen, denn diese ersetzt ein
gemeinsamer Mittelwert am genauesten. Das können die kleinsten sein, aber auch
mittlere. Dann blieben große *und* kleine Eigenwerte erhalten.

In der PPCA ist das nicht möglich. Dort kommt das Rauschen in alle Richtungen,
auch in die gelernten. $WW^\top$ kann dazu nur Varianz hinzufügen, nie etwas
abziehen. Jede behaltene Richtung muss also $\lambda_j>\sigma^2$ erfüllen, und
damit bleiben immer die größten Eigenwerte übrig.

XCA ändert genau das. Das Rauschen kommt nur in die *übrigen* Richtungen
(XCA, Gl. 6):

$$
C = AA^\top + \sigma^2 P_\perp .
$$

Dabei enthält $A$ die gelernten Richtungen und $P_\perp$ projiziert auf den
Rest. Mit $A=U\Lambda^{1/2}$ ist das wörtlich die Iso-Formel. Die Nebenbedingung
entfällt, und lange und kurze Richtungen sind gleichermaßen erlaubt. Übrig
bleibt die Summe oben, und XCA minimiert sie, indem es alle Aufteilungen in
lange und kurze Richtungen durchprobiert. Die Auswahl `'kl'` in Iso macht
dasselbe.

Die ursprüngliche Auswahl von Iso („größte Eigenwerte“) war demnach die
PPCA-Lösung, die neue gehört zu XCA.

**Was die Theorie für die Testfunktionen vorhersagt.** Welling et al. zeigen,
dass es auf die Form des Spektrums ankommt, also auf die der Größe nach
sortierten Varianzen in logarithmischer Darstellung (Theorem 1). Die folgende
Tabelle wendet das auf die jeweils ideale Kovarianz an (eigene Rechnung):

| Funktion | Form des Spektrums | optimal ist | Ergebnis der Läufe |
|---|---|---|---|
| Bent-Cigar | eine lange Richtung, sonst gleich | die lange Richtung | ursprüngliche Auswahl genügt |
| Discus | eine kurze Richtung, sonst gleich | die kurze Richtung | ursprüngliche Auswahl scheitert, neue löst |
| Ellipsoid | gleichmäßig von $1$ bis $10^{-6}$ verteilt | jede Aufteilung gleich gut | Schwachstelle mit jeder Auswahl |

Beim Ellipsoid gibt es keinen einheitlichen Rest, den ein einzelnes $\psi$ gut
beschreiben könnte. Selbst bei Rang 37, dem mittleren Rang im Benchmark,
unterscheiden sich die Varianzen der übrigen 63 Richtungen noch um den Faktor
5700; bei Rang 50 ist es der Faktor 930.

**Was nicht aus diesen Arbeiten stammt:**

- **Das Ziel $C^+$.** Es ist keine Stichprobenkovarianz, sondern enthält die
  alte Kovarianz, den Evolutionspfad und negative Gewichte. Angenähert wird es
  in jeder Generation und nur in einem kleinen Suchraum.
- **Die Suche nach kurzen Richtungen** mit K-Schritt B und den schlechtesten
  Schritten als Kandidaten.
- **Die Probierregel für den adaptiven Rang.** Wie viele Richtungen die Daten
  rechtfertigen, nennen Welling et al. ausdrücklich als offene Frage.
- **Die empfohlene Auswahl nach $\lvert\ln(\lambda/\psi_0)\rvert$.** Sie ist
  eine Heuristik, die zur Rangregel passt. Das logarithmische Maß ist
  naheliegend, weil nur Verhältnisse von Varianzen zählen; darauf weisen auch
  Welling et al. hin. Im KL-Maß optimal ist aber `'kl'`.

Das Modell und die Idee, auch kurze Richtungen zu behalten, sind also nicht
neu.

### Verwandte Arbeiten: Gibt es XCA mit CMA-ES schon?

Eine Literatursuche am 15.12.2026 (Websuche, dazu die Datenbanken OpenAlex und
Semantic Scholar) hat kein Verfahren gefunden, das XCA mit CMA-ES verbindet.
Die Idee ist aber schon veröffentlicht. Nikolaus Hansen, der CMA-ES maßgeblich
entwickelt hat, nennt sie 2009 in seiner Habilitation als mögliche künftige
Forschung für große Dimensionen (Abschnitt 5.1.1, S. 36):

> „Based on PCA and minor component analysis, also extreme component analysis
> [79] could be explored.“

Die Quelle [79] ist das XCA-Paper. Einen Algorithmus oder einen Test dazu
enthält die Habilitation nicht. Unter den Arbeiten, die laut den Datenbanken
XCA oder die Habilitation zitieren, deutet kein Titel auf eine Umsetzung hin.

Am nächsten verwandt sind diese Arbeiten:

| Arbeit | Gemeinsam mit Iso | Unterschied zu Iso |
|---|---|---|
| DLR-Projektion (Bonnabel, Lambert, Bach 2024) | dieselbe Form der Kovarianz, Formel für $\psi$ und Drehung von $U$ | kein CMA-ES; fester Rang; anderer Zeitschritt, der durch $\Lambda-\psi I$ teilt |
| L-CMA-ES (Knight, Lunacek 2007) | wenige gelernte Richtungen und ein gemeinsamer Wert für den Rest | behält nur die längsten Richtungen; der Rest bekommt den kleinsten gelernten Wert; feste Anzahl |
| R1-NES (Sun et al. 2011) | gelernte Richtung plus isotroper Anteil | nur eine, lange Richtung; mehrere und schrumpfende Richtungen nennen die Autoren als künftige Arbeit |
| VkD-CMA mit angepasstem $k$ (Akimoto, Hansen 2016) | Anzahl $k$ der Richtungen passt sich im Lauf an | enthält eine Diagonale und hängt deshalb wie die Bibliothek vom Koordinatensystem ab |
| Verteilungsschätzung mit PPCA (Cho, Zhang 2001) | PPCA als Suchverteilung | kein CMA-ES |

**Einordnung.** Nicht neu sind damit die Idee, XCA in einer Evolutionsstrategie
zu nutzen, das Modell aus gelernten Richtungen und gemeinsamem Rest, die
DLR-Projektion auf dieses Modell und eine anpassbare Anzahl von Richtungen an
sich. Nicht gefunden wurde die Verbindung:
lange und kurze Richtungen, unabhängig vom Koordinatensystem, mit adaptivem
Rang und einem DLR-Schritt nach dem Aufbau der Bibliothek, der ohne die
Division durch $\Lambda-\psi I$ auskommt. Iso lässt sich so als eine Umsetzung
von Hansens Vorschlag verstehen.

**Grenzen der Suche.** Von Cho und Zhang lag nur die Zusammenfassung vor. Drei
weitere Verfahren mit wenigen gelernten Richtungen, SDA-ES (He et al. 2021),
Rm-ES (Li, Zhang 2018) und SLR-ES (Li et al. 2025), wurden nicht im Volltext
gelesen. Belegt ist also „kein solches Verfahren gefunden“, nicht „das erste
Verfahren dieser Art“.

**Vergleich der Rangregeln.** Auch VkD-CMA arbeitet mit einer Schwelle und
einer Wartezeit. Eine Richtung darf dort entfernt werden, wenn ihre Varianz
weniger als das 30-Fache des übrigen Anteils beträgt und nicht mehr wächst; bei
Iso liegt die Schwelle beim Faktor 5. Die Wartezeit ist dort nicht fest, sondern
folgt aus Dimension und Populationsgröße. Mit den Standardwerten und $n=100$
sind es rund 200 Generationen, vor dem Entfernen mal der Anzahl $k$ der
Richtungen (eigene Rechnung). Wegen der Diagonale und anderer Lernraten sind
die Zahlen nicht direkt übertragbar. Die Formel wäre aber ein Vorbild, um auch
die Wartezeit von Iso an die Dimension zu koppeln.

## 2. Hypothesen

Die Hypothesen wurden vor den jeweiligen Läufen aufgestellt: H1 bis H6 vor
Beginn der Arbeit, H7 bis H9 nach dem ersten Pilotlauf, als Iso bei kleinem
Rang gescheitert war.

| | Aussage in Kurzform | Ergebnis |
|---|---|---|
| H1 | Iso trifft bei vollem Rang genau das CMA-ES-Update | bestätigt |
| H2 | Iso ist unabhängig von Drehungen | bestätigt, eine Ausnahme beim Start |
| H3 | Iso wählt bei gegebener Basis die bestmöglichen Varianzen | bestätigt |
| H4 | die Bibliothek trifft bei vollem Rang nicht das CMA-ES-Update | bestätigt |
| H5 | Iso gewinnt auf dem Rotated Ellipsoid und verliert auf dem achsenparallelen | bestätigt mit neuer Auswahl |
| H6 | rotierter Discus ist mit Rang 1 lösbar | widerlegt, Rang 10 reicht |
| H7 | die neue Auswahl behebt das Scheitern bei kleinem Rang | teilweise bestätigt |
| H8 | K-Schritt B bewahrt kurze Richtungen | bestätigt, nur mit neuer Auswahl |
| H9 | der adaptive Rang wächst mit neuer Auswahl von selbst | widerlegt |

### Eigenschaften des Verfahrens (H1 bis H4)

**H1: Bei vollem Rang ist das Update exakt das von CMA-ES.**

- *Warum wichtig:* Iso soll eine Näherung an CMA-ES sein, die mit
  vollem Rang exakt ist. Abweichungen bei kleinem Rang kommen dann daher,
  welche Richtungen gefunden und behalten werden, nicht von einem Fehler in
  den Formeln.
- *Prüfung:* 600 Updates mit Rang $n$, verglichen mit der vollständig
  ausgerechneten Matrix $C^+$.
- *Ergebnis:* **bestätigt.** Abweichung höchstens $2{,}7\cdot10^{-15}$, also
  Rundungsfehler `[numerical]`. Das gilt für Intervall 1.

**H2: Iso ist rotationsinvariant.**

- *Warum wichtig:* Das ist der eigentliche Grund für die Variante. Ein
  Problem soll gleich schwer bleiben, wenn man es nur dreht. CMA-ES hat diese
  Eigenschaft, die Bibliothek wegen ihrer Diagonale nicht.
- *Prüfung:* einmal exakt, mit zwei Läufen auf $f$ und auf gedrehtem $f$ und
  passend mitgedrehten Zufallszahlen. Und einmal statistisch, mit den
  Benchmarks auf rotierten Funktionen.
- *Ergebnis:* **bestätigt.** Die gekoppelten Läufe stimmen bis auf
  $1{,}6\cdot10^{-11}$ überein, auch mit adaptivem Rang. Im Benchmark braucht
  Iso auf Discus 87,7k Evaluierungen ohne und 87,8k mit Drehung
  `[numerical]`.
- *Ausnahme:* K-Schritt B bei einem Startrang zwischen 19 und 49
  (Abschnitt 8).

**H3: Für eine gegebene Basis sind die gelernten Varianzen und $\psi$
optimal.**

- *Was das heißt:* Iso kann $C^+$ mit wenigen Richtungen nur annähern.
  Gemessen am KL-Abstand soll keine andere Wahl der Varianzen in denselben
  Richtungen näher an $C^+$ liegen. $\psi$ ist dabei der Mittelwert der
  Varianz in allen weggelassenen Richtungen.
- *Warum wichtig:* Damit bleibt nur noch eine Entscheidung offen, nämlich
  welche Richtungen behalten werden. Genau dort lag später das Problem.
- *Prüfung:* zufällige Störungen der Varianzen und von $\psi$ in vier
  Fällen mit $n = 8$ und 20.
- *Ergebnis:* **bestätigt.** Keine von 3877 Störungen war besser
  `[numerical]`. Das folgt auch aus der Rechnung in `PLAN.md`,
  Abschnitt 2.5.

**H4: Die Bibliothek trifft bei vollem Rang nicht das CMA-ES-Update.**

- *Begründung:* Schlechte Schritte gehen mit negativem Gewicht ein. Dadurch
  bekommt der gelernte Teil der Bibliothek negative Eigenwerte, und diese
  setzt sie auf 0. Dabei geht Information verloren.
- *Warum wichtig:* Die Bibliothek liegt auf dem Rotated Ellipsoid auch mit
  vollem Rang weit hinter CMA-ES, obwohl sie dort jedes $C$ darstellen kann.
  Das ungenaue Update ist die naheliegende Erklärung. Welcher Teil davon den
  Rückstand verursacht, ist nicht getrennt geprüft `[conjecture]`.
- *Prüfung:* einzelne Updates und ganze Läufe mit $n = 8$ und 20. Als
  Gegenprobe dienen Fälle ohne negative Eigenwerte.
- *Ergebnis:* **bestätigt.** Die Abweichung liegt im Median bei 0,5–1,0 % je
  Lauf und erreicht 7,6 %. Negative Eigenwerte treten in 99–100 % der Updates
  auf. In der Gegenprobe ist das Update exakt `[numerical]`.

### Erwartungen an die Leistung (H5 und H6)

**H5: Gegenüber der Bibliothek gewinnt Iso auf dem Rotated Ellipsoid und
verliert auf dem achsenparallelen Ellipsoid.**

- *Begründung:* Iso tauscht das Wissen über die Achsen gegen
  Unabhängigkeit von Drehungen. Beides sollte sich zeigen: ein Gewinn, wo die
  Achsen nicht passen, und ein Verlust, wo sie passen.
- *Ergebnis:* **bestätigt mit der neuen Auswahl** `[numerical]`:

  | Evaluierungen | Bibliothek | Iso |
  |---|---|---|
  | Rotated Ellipsoid, voller Rang | 230k | **66,8k** |
  | Rotated Ellipsoid, Rang 10 | 359k | **83,7k** |
  | Rotated Ellipsoid, adaptiver Rang | 349k | **82,3k** |
  | Ellipsoid, voller Rang | **211k** | 301k |
  | Ellipsoid, Rang 50 | **288k** | 698k |
  | Ellipsoid, adaptiver Rang | **282k** | 1,24 Mio. |

- *Mit der ursprünglichen Auswahl* trat bei kleinem Rang nur der Verlust ein,
  nicht der Gewinn (Rotated Ellipsoid mit Rang 10: 390k).

**H6: Ein rotierter Discus ist für Iso mit Rang 1 lösbar.**

- *Begründung:* Discus hat genau eine besondere Richtung. Eine gelernte
  Richtung sollte also genügen, um ihn darzustellen.
- *Ergebnis:* **widerlegt**, 0 von 15 Läufen mit der ursprünglichen Auswahl
  `[numerical]`. Mit der neuen Auswahl scheiterte Rang 1 auch im Diagnoselauf
  auf dem nicht rotierten Discus (ein Seed).
- *Was daraus folgt:* Darstellen können reicht nicht, die Richtung muss auch
  gefunden werden. Bei Rang 1 gibt es nur zwei bis drei Kandidaten in einem
  100-dimensionalen Raum. Mit Rang 10 und neuer Auswahl gelingen alle 15
  Läufe. Deshalb startet der adaptive Rang bei 10.

### Behebung des Scheiterns bei kleinem Rang (H7 bis H9)

**H7: Mit der Auswahl nach Abweichung löst Iso Discus schon mit Rang 1 und
den Ellipsoid mit Rang 50.**

- *Begründung:* Iso verwarf bisher kurze Richtungen, weil es die größten
  Varianzen behielt. Zählt stattdessen der Abstand zum Rest, bleiben auch
  kurze Richtungen erhalten.
- *Ergebnis:* **teilweise bestätigt.** Der Ellipsoid wird mit Rang 50 in
  allen Läufen gelöst (5 nicht rotiert, 15 rotiert). Discus braucht Rang 10
  und zusätzlich K-Schritt B `[numerical]`.

**H8: K-Schritt B hält kurze Richtungen, Form A verliert sie.**

- *Begründung:* In Form A geht jede Richtung mit ihrer Varianz $\lambda$
  ein. Kurze Richtungen haben $\lambda\approx0$ und verschwinden fast. Form B
  gewichtet mit dem Abstand zum Rest, dort bleiben sie sichtbar.
- *Prüfung:* Discus mit Rang 10. Gemessen wird, wie vollständig die Basis die
  kurze Richtung enthält (0 = gar nicht, 1 = ganz).
- *Ergebnis:* **bestätigt, aber nur zusammen mit der neuen Auswahl**
  `[numerical]`, ein Seed:

  | | K-Schritt A | K-Schritt B |
  |---|---|---|
  | größte Varianz (ursprünglich) | 0,01 | 0,01 |
  | größte Abweichung (neu) | 0,01 | **1,00** |

**H9: Mit der neuen Auswahl wächst der adaptive Rang auf Discus und Ellipsoid
über 2 hinaus.**

- *Begründung:* Die Hoffnung war, dass nur die Auswahl falsch ist und die von
  der Bibliothek übernommene Rangregel dann von selbst funktioniert.
- *Ergebnis:* **widerlegt**, ein Seed. Der Rang bleibt auf beiden Funktionen
  bei 1. Auch eine logarithmische, eine korrelationsbasierte und eine
  KL-basierte Statistik ändern daran nichts. Eine Zählregel wächst zwar, aber
  auf der Zufallsfunktion genauso (Rang 21) `[numerical]`.
- *Was daraus folgt:* Iso braucht eine eigene Rangregel. Das führte zur
  Probierregel (Abschnitt 5), mit der der Rang auf Discus im Mittel bei 8 und
  auf dem Ellipsoid bei 37 liegt.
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

### 5.3 Wie stark hängt das Ergebnis von Schwelle und Wartezeit ab? (I6)

Schwelle 5 und Wartezeit 1000 sind empirisch gewählt, nicht hergeleitet. Die
Läufe dieser Stufe prüfen deshalb alle Kombinationen aus den Schwellen 3, 5,
8 und 12 und den Wartezeiten 500, 1000 und 2000 Generationen. Schwelle 5 heißt:
Eine Richtung gilt als bestätigt, wenn ihre Varianz mehr als das 5-Fache oder
weniger als ein Fünftel des Rests beträgt. Gerechnet wurden fünf Funktionen mit
Zielwert und eine reine Zufallsfunktion, auf der es nichts zu lernen gibt, mit je
fünf Seeds.

Die Kriterien standen vor den Läufen fest. Ein Paar gilt als gleichwertig zu
(5, 1000), wenn

1. alle Läufe auf Bent-Cigar, Discus, Ellipsoid und Rotated Ellipsoid das Ziel
   erreichen,
2. der Median der Evaluierungen auf keiner der fünf Funktionen mehr als 20 %
   höher liegt und
3. der Endrang auf der Zufallsfunktion im Median höchstens 6 beträgt.

| Schwelle | Wartezeit 500 | Wartezeit 1000 | Wartezeit 2000 |
|---|---|---|---|
| 3 | gleichwertig | gleichwertig | Kriterium 3 verletzt (Rang 9) |
| 5 | gleichwertig | Referenz | gleichwertig |
| 8 | Kriterium 2 verletzt | Kriterium 2 verletzt | Kriterium 2 verletzt |
| 12 | Kriterium 2 verletzt | Kriterium 2 verletzt | Kriterium 2 verletzt |

Die Wahl galt als robust, wenn auch die Nachbarn gleichwertig sind. **Für die
Wartezeit trifft das zu, für die Schwelle nicht** `[numerical]`.

- **Kein Lauf scheitert.** Alle Läufe auf den fünf Funktionen mit Zielwert
  erreichen es, mit jeder Einstellung. Eine ungünstige Schwelle kostet
  Evaluierungen, nicht den Erfolg.
- **Auf Bent-Cigar, Discus und Rotated Ellipsoid** ändert die Schwelle den
  Median um höchstens 2 %, die Wartezeit um höchstens 6 %.
- **Auf Ellipsoid und Rosenbrock zählt die Schwelle.** Median bei Wartezeit
  1000, in Klammern die Abweichung von Schwelle 5:

| Schwelle | Evaluierungen Ellipsoid | Endrang Ellipsoid | Evaluierungen Rosenbrock | Endrang Zufallsfunktion |
|---|---|---|---|---|
| 3 | 908k (−27 %) | 68 | 484k (−13 %) | 6 |
| 5 | 1238k | 61 | 554k | 2 |
| 8 | 1593k (+29 %) | 57 | 612k (+11 %) | 1 |
| 12 | 2111k (+71 %) | 54 | 675k (+22 %) | 1 |

Eine niedrigere Schwelle bestätigt mehr Richtungen. Das passt zum Ellipsoid,
dessen Varianzen gleichmäßig verteilt sind: Was unter der Schwelle bleibt, muss
das gemeinsame $\psi$ mit beschreiben. Dass allein dies den Unterschied erklärt,
ist nicht geprüft `[conjecture]`. Der Preis einer niedrigen Schwelle zeigt sich
auf der Zufallsfunktion: Dort bleiben Richtungen im Modell, die nur zufällig
abweichen.

**Folgerung.** Schwelle 5 ist ein Kompromiss, kein Optimum. Schwelle 3 wäre auf
diesen Funktionen schneller, liegt auf der Zufallsfunktion aber genau an der
erlaubten Grenze. Die Standardwerte bleiben wie vorab festgelegt bei (5, 1000).
Ein Wechsel auf das beste Paar wäre eine weitere Anpassung an dieselben
Testfunktionen.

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
- **Feste Schwelle.** Die Wahl der Schwelle ist nicht robust: Schon bei 8
  statt 5 braucht der Ellipsoid 26 bis 35 % mehr Evaluierungen
  (Abschnitt 5.3). Auf der Zufallsfunktion driften gelernte Richtungen
  ohne jede Struktur bis $\lambda/\psi \approx 4{,}4$. Die Schwelle 5 liegt
  knapp darüber. Im letzten Prototyp lag der Rang dort nach 20 000
  Generationen bei 3 (drei Seeds).
- **Ellipsoid.** Die Schwäche passt zur Theorie: Die Skalen sind gleichmäßig
  über alle Richtungen verteilt, und ein einzelnes $\psi$ kann die übrigen
  nicht gut beschreiben (Abschnitt 1, Bezug zu XCA). Dass dies den Mehraufwand
  allein erklärt, ist nicht geprüft `[conjecture]`. Auch die Schwelle der
  Rangregel trägt bei: Mit 3 statt 5 braucht Iso noch rund dreimal statt
  viermal so viele Evaluierungen wie CMA-ES (Abschnitt 5.3). Ein Ansatz wäre eine
  gelernte Diagonale $D(U\Lambda U^\top + \psi P_\perp)D$; sie würde die
  Rotationsinvarianz aber wieder aufgeben. Ein anderer wären mehrere Werte für
  den Rest statt eines einzigen; das schlagen Welling et al. als Erweiterung
  vor, und die Rotationsinvarianz bliebe erhalten.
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

- **Literatur:**
  - M. E. Tipping, C. M. Bishop: Probabilistic Principal Component Analysis.
    Journal of the Royal Statistical Society B 61(3), 1999, S. 611–622.
  - M. Welling, F. Agakov, C. K. I. Williams: Extreme Components Analysis.
    Advances in Neural Information Processing Systems 16, 2003, S. 137–144.
  - S. Bonnabel, M. Lambert, F. Bach: Low-Rank Plus Diagonal Approximations for
    Riccati-Like Matrix Differential Equations. SIAM Journal on Matrix Analysis
    and Applications 45(3), 2024, S. 1669–1688 (gelesen: arXiv:2407.03373).
  - G. Ceruti, J. Kusch, C. Lubich: A rank-adaptive robust integrator for
    dynamical low-rank approximation. BIT Numerical Mathematics 62, 2022,
    S. 1149–1174.
  - N. Hansen: Variable Metrics in Evolutionary Computation. Habilitation,
    2009. <http://www.cmap.polytechnique.fr/~nikolaus.hansen/hansen-habil-manu.pdf>
  - J. N. Knight, M. Lunacek: Reducing the Space-Time Complexity of the CMA-ES.
    GECCO 2007, S. 658–665.
  - Y. Sun, F. Gomez, T. Schaul, J. Schmidhuber: A Linear Time Natural
    Evolution Strategy for Non-Separable Functions. arXiv:1106.1998, 2011.
  - Y. Akimoto, N. Hansen: Online Model Selection for Restricted Covariance
    Matrix Adaptation. PPSN XIV, 2016, S. 3–13.
  - D.-Y. Cho, B.-T. Zhang: Continuous Estimation of Distribution Algorithms
    with Probabilistic Principal Component Analysis. CEC 2001 (nur
    Zusammenfassung gelesen).
  - Nicht im Volltext gelesen:
    - X. He, Y. Zhou, Z. Chen, J. Zhang, W. Chen: Large-Scale Evolution
      Strategy Based on Search Direction Adaptation (SDA-ES). IEEE
      Transactions on Cybernetics 51(3), 2021.
    - Z. Li, Q. Zhang: A Simple Yet Efficient Evolution Strategy for
      Large-Scale Black-Box Optimization (Rm-ES). IEEE Transactions on
      Evolutionary Computation 22, 2018, S. 637–646.
    - Z. Li, W. Wu, Q. Zhang, X. Cai: Exploring High-Dimensional Optimization
      by Sparse and Low-Rank Evolution Strategy (SLR-ES). Swarm and
      Evolutionary Computation 92, 2025.
- **Code:** seamaze `ec782a1`; Variante `variants/dlr_variant_iso.py`, I1 bis
  I3 mit Stand `a53711d`, I5 und I4n mit Stand `f9b7a7a`.
- **Rechner:** alle Benchmarks auf einem Ryzen 5 2600 mit 5 Prozessen,
  Diagnose und Unit-Tests auf einem Laptop (i5-10210U).
- **Iso-Läufe:** `csv_data/results/I1/`, `I2/`, `I3/`, `I5/`, `I4n/`, `I6/`.
- **Vergleichsläufe:** nicht rotiert aus
  `../parameter_study/csv_data/results/A/` und `E/`; rotiert aus `I3/`,
  `I5L/` und `I4n/`. Sechs der übernommenen Läufe wurden zur Kontrolle
  nachgerechnet und stimmen überein (`Ir_ryzen/`).
- **Tabellen:** `results/I12/I12_table.txt`, `results/I3/I3_table.txt`,
  `results/I5_I4n/I5_I4n_table.txt`, `results/I6/I6_table.txt`; Skripte in `analysis/`.
- **Diagnoseläufe zur Auswahl und zur Rangregel:** `results/D1/` bis
  `results/D8/`, Skripte in `diagnostics/`, Zusammenfassung in `PLAN.md`,
  Abschnitt 4.
