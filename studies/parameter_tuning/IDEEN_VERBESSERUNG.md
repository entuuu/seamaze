# Ideen zur Verbesserung nach Abschluss der Lernratenfrage

Stand: 28.12.2026. **Zurückgestellt**, nur Notiz für den Ausblick: Der Befund
stützt sich auf eine einzelne künstliche Funktion. Nichts davon ist gebaut, der
Test aus Abschnitt 3 wird nicht gemacht. Zuerst kommt `PLAN_VERGLEICH.md`. Rechnung dazu: `analysis/check_model_fit.py`, Ausgabe
`results/ideas/model_fit.txt` (reine Matrixrechnung, kein Optimierungslauf).

## 1. Befund: Beim Rotated Ellipsoid passt das Modell nicht

Die Funktion ist $f(x)=\sum_i\bigl(\sum_{j\le i}x_j\bigr)^2=\|Lx\|^2$ mit $L$ = untere
Dreiecksmatrix aus Einsen, also $H=2L^\top L$.

- $L^{-1}$ ist bidiagonal, daher ist $H^{-1}=\tfrac12L^{-1}L^{-\top}$ tridiagonal: $1$
  auf der Diagonale (ein Eckeintrag $\tfrac12$), $-\tfrac12$ daneben `[proven]`.
- $H$ hat **wenige sehr große** Eigenwerte, die übrigen liegen dicht
  beieinander. Die ideale Kovarianz $C\propto H^{-1}$ ist also „Diagonale
  **minus** wenige Richtungen“.
- DLR kann nur „Diagonale **plus** wenige Richtungen“: Der Kern hat $s\ge0$,
  negative Eigenwerte werden auf 0 gesetzt (`sigma = maximum(sigma, 0.0)`,
  `_dlrcmaes.py`, Z. 1525) `[code]`. Der Kommentar dort nennt Rundungsfehler;
  negative Eigenwerte entstehen aber auch durch die negativen Gewichte.

Kondition von $HC$ für das jeweils beste gefundene $C$ (1 wäre perfekt)
`[numerical]`:

| Modell | Rotated Ellipsoid, $n=100$ | $n=300$ | Rosenbrock im Optimum, $n=100$ |
|---|---|---|---|
| nur Diagonale | 26 100 | 242 000 | 1600 |
| Diagonale plus Rang 5 (heute) | 21 200 | 227 000 | **8,6** |
| Diagonale plus Rang 20 (heute) | 12 400 | 186 000 | **5,0** |
| Inverse = Diagonale plus Rang 5 | **188** | **2170** | 24 |
| Inverse = Diagonale plus Rang 20 | **10** | **117** | 9,9 |

Rosenbrock braucht das Plus, der Rotated Ellipsoid das Minus. Gesucht ist
also ein Modell, das beides kann.

Grenzen: Die Tabelle zeigt, was das Modell darstellen kann, nicht, was der
Algorithmus lernt. Die Fits sind lokale Optima. Bei vollem Rang kann auch das
heutige Modell $H^{-1}$ darstellen und braucht bei $n=100$ trotzdem 3,45-mal so
viele Evaluierungen wie CMA-ES; das Vorzeichen ist also nicht die einzige
Ursache.

## 2. Vorschläge

1. **Kern mit Vorzeichen** (Favorit):
   $C=\Psi^{1/2}(I+USU^\top)\Psi^{1/2}$ mit $s_j>-1$. Positiv definit genau für
   $s_j>-1$ `[proven]`; Ziehen über $\Psi^{1/2}(I+U((I+S)^{1/2}-I)U^\top)z$, weiter
   $O(nr)$. Die Rangwahl nutzt schon $|\lambda|$ des geweißten Kerns.
2. **Lernrate nach Signal und Rauschen** (Nomura, Akimoto, Ono 2024, Gl. (35),
   (40)): Regel A als Obergrenze, der Faktor $\eta\le1$ senkt sie, wenn die
   Updates überwiegend Rauschen sind. Offen: Die Konstanten sind nur bis
   $d=40$ erprobt, und auf dem Ellipsoid wird $\eta$ unnötig klein (Abschnitt 5.2
   dort).
3. **$c_c$ passend zu Regel A** (dd-CMA-ES, Gl. (38), S. 17:
   $c_c=\sqrt{\mu_{\rm eff}c_1}/2$). Wir haben Gl. (36), (37) übernommen, (38) nicht.
   Bei kleineren Raten war $c_c$ fast wirkungslos (T6), und größeres $c_c$
   schadete dem Rotated Ellipsoid. Wenig Hoffnung, aber billig.
4. **Dämpfung der Diagonale** (dd-CMA-ES, Gl. (31), S. 15): $\psi$ langsamer
   ändern, je stärker die gelernten Korrelationen sind. Greift nur, wenn das
   Modell die Korrelationen lernt, also erst nach 1.

## 3. Möglicher erster Schritt

Orakeltest zu Vorschlag 1: $C$ fest auf den besten Fit setzen (heutiges Modell
gegen Modell mit Minus, Rang 20), nur $m$ und $\sigma$ laufen lassen, $n=100$ und
300. Das zeigt die Obergrenze des Gewinns, bevor etwas gebaut wird. Bringt das
Minus dort weniger als Faktor 2, wird die Idee verworfen.
