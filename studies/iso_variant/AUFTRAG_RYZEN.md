# Auftrag für Claude Code auf dem Ryzen: Stufe I6 rechnen

**Erledigt am 16.12.2026**, Ergebnis in `BERICHT_ISO.md`, Abschnitt 5.3; nicht
erneut starten. Stand: 15.12.2026. Diese Datei ist für eine Claude-Code-Instanz auf dem
Ryzen-PC (Ryzen 5 2600) geschrieben, die den bisherigen Verlauf nicht
kennt. Sagt der Nutzer „mach los“, arbeite die Schritte unten der Reihe
nach ab. Alles Nötige steht hier; Hintergrund steht in `PLAN.md`
(Abschnitt 1 Regeln, Abschnitt 2.7 Probierregel, Abschnitt 4 „Stufe I6“).
Die früheren Aufträge (I1, I2, I5, I4n) sind erledigt und stehen in der
Git-Historie dieser Datei.

## Worum es geht

Die rotationsinvariante DLR-CMA-ES-Variante („Iso“,
`variants/dlr_variant_iso.py`) wählt ihren Rang mit einer eigenen Regel, der
Probierregel. Eine gelernte Richtung gilt als bestätigt, wenn ihre Varianz um
mehr als den **Faktor 5** vom Rest abweicht. Überzählige Richtungen werden
erst nach **1000 Generationen** entfernt. Beide Zahlen sind ausprobiert, nicht
hergeleitet. Stufe I6 prüft, wie stark das Ergebnis von ihnen abhängt:

- Faktor 3, 5, 8, 12 und Wartezeit 500, 1000, 2000, bei $n = 100$.
- Bent-Cigar, Discus, Ellipsoid, Rotated Ellipsoid, Rosenbrock mit Budget
  3 Mio. Evaluierungen und Ziel $f < 10^{-8}$. Dazu die Zufallsfunktion
  Random mit festen 20 000 Iterationen.
- Je 5 Seeds, zusammen **335 Läufe**. Die heutige Einstellung (5, 1000)
  liegt aus Stufe I4n schon vor und läuft nur auf Random neu.

Erwartete Dauer: **etwa 45–90 min** mit 5 Prozessen (geschätzt aus I4n). Der
Ellipsoid kostet rund 85 % der Zeit.

## Feste Regeln

- Mit dem Nutzer auf Deutsch sprechen. Kürzel wie I6 oder U8 nie allein
  verwenden, immer kurz sagen, was gemeint ist.
- Weder die Bibliothek (`seamaze/`) noch Code der Studien ändern. Verhindert
  ein Fehler den Lauf, erst den Nutzer fragen.
- **Die Kriterien in `PLAN.md`, „Stufe I6“, nicht ändern.** Sie wurden
  absichtlich vor dem Lauf festgelegt.
- Python ist `.venv\Scripts\python.exe` im Repo-Wurzelordner. `python` im
  PATH ist der Store-Alias und funktioniert nicht.
- Git: Branch `iso-variant`. Pushen nur nach `origin`, nie nach `upstream`.
  Commit-Nachrichten ohne „Co-Authored-By“-Zeile. Committen und pushen nur,
  wenn der Nutzer es sagt.
- Nie zwei Studienläufe gleichzeitig, auch nicht neben der Tuning-Studie.
- Keine Zusatzläufe außerhalb dieses Auftrags.

## Schritte

**1. Stand holen** (im Repo-Wurzelordner):
```
git status
git fetch origin
git switch iso-variant
git pull origin iso-variant
git diff --stat ec782a1 HEAD -- seamaze/
git remote -v
```
- `git status` sollte sauber sein; sonst dem Nutzer zeigen und fragen.
- Der `git diff` muss leer sein (Bibliothek = `ec782a1`).
- Bei `upstream` muss als Push-Adresse `no_push` stehen. Fehlt das:
  `git remote set-url --push upstream no_push`.

**2. Läuft schon etwas?**
```
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Select-Object ProcessId, CommandLine
```
Läuft ein anderer Studienlauf, nicht starten, sondern den Nutzer fragen.

**3. Vorprüfung**, aus `studies/iso_variant` (der Start dauert einige
Minuten, weil numba kompiliert):
```
..\..\.venv\Scripts\python.exe -m pytest tests/test_study_iso.py tests/test_u13_probe_rule.py -q
```
Erwartet: alles grün. `test_study_iso` prüft die Laufliste (335 Läufe),
`test_u13_probe_rule` die Rangregel selbst. Schlägt etwas fehl: nicht
starten, dem Nutzer zeigen.

**4. Starten**, aus `studies/iso_variant`, im Hintergrund
(`run_in_background`):
```
cmd /c "..\..\.venv\Scripts\python.exe run_iso.py I6 5 > results\logs\I6.log 2>&1"
```
Dem Nutzer vorher sagen: 335 Läufe, etwa 45–90 min, der Rechner muss
anbleiben. Der Runner hält Windows selbst wach.

**5. Beobachten:** Nach etwa 15 min einmal ins Log schauen
(`Get-Content results\logs\I6.log -Tail 5`):
- Erste Zeile: `I6: 335 tasks to run (0 already done), 5 workers`.
- Dem Nutzer Fortschritt und geschätzte Restdauer nennen.
- Zeilen mit `FAILED`, `EXCEPTION` oder `MAX_WALL_TIME_REACHED` sollten
  nicht vorkommen; dann dem Nutzer Bescheid geben, aber nicht abbrechen.
- `MAX_ITER_REACHED` ist **kein Fehler**. Auf Random endet jeder Lauf so
  (60 Läufe), auf Ellipsoid ist es bei ungünstigen Einstellungen möglich.
- Danach auf die Meldung warten, dass der Hintergrundprozess fertig ist.

Bricht der Lauf ab, setzt derselbe Befehl fort; fertige Läufe stehen in der
CSV und werden übersprungen. Vorher das alte Log umbenennen (z. B.
`I6_teil1.log`), sonst wird es überschrieben.

**6. Auswerten**, wenn das Log mit `done in ...s` endet:
```
..\..\.venv\Scripts\python.exe analysis\analyze_I6.py
```
Das schreibt `results/I6/I6_table.txt` mit einer Tabelle je Funktion und der
Bewertung nach den Kriterien aus `PLAN.md`. `incomplete` darf dort nicht
vorkommen. Prüfen, ob die CSV 335 Zeilen hat.

**7. Bericht an den Nutzer:** Dauer, Zahl der Läufe, Verteilung von `stop`,
Summe der Zähler `nonpos_eig` und `psi_clamped` (erwartet 0) und die
Bewertungstabelle. Nur beschreiben, nicht deuten; die Einordnung in den
Bericht geschieht auf dem Laptop.

**8. Committen und pushen**, nur nach Rückfrage, aus dem Repo-Wurzelordner:
```
git add studies/iso_variant/csv_data/results/I6 studies/iso_variant/results/I6 studies/iso_variant/results/logs/I6.log
git commit -m "Add stage I6 results: sensitivity of the probe rank rule to its threshold and waiting time (Ryzen)"
git pull --rebase origin iso-variant
git push origin iso-variant
```
Der `pull --rebase` ist nötig, weil auf dem Laptop inzwischen weitere
Commits entstanden sein können (andere Dateien, keine Konflikte erwartet).
