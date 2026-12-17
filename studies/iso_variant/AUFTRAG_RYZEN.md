# Auftrag für Claude Code auf dem Ryzen: Stufen I7 und I8a rechnen

Stand: 17.12.2026. Diese Datei ist für eine Claude-Code-Instanz auf dem
Ryzen-PC (Ryzen 5 2600) geschrieben, die den bisherigen Verlauf nicht kennt.
Sagt der Nutzer „mach los“, arbeite die Schritte unten der Reihe nach ab. Alles
Nötige steht hier; Hintergrund steht in `PLAN.md` (Abschnitt 1 Regeln,
Abschnitt 2.7 Probierregel, Abschnitt 4 „Stufe I7“ und „Stufe I8“). Die
früheren Aufträge (I1 bis I6) sind erledigt und stehen in der Git-Historie
dieser Datei.

## Worum es geht

Die rotationsinvariante DLR-CMA-ES-Variante („Iso“,
`variants/dlr_variant_iso.py`) ist bisher nur bei Dimension $n=100$ getestet.
Zwei Fragen:

- **Stufe I7 (größere Dimension und Wartezeit), 168 Läufe:** Funktioniert Iso auch
  bei $n=200$ und 300? Und wie lange muss die Rangregel warten, bevor sie eine
  überzählige Richtung entfernt? Heute sind es fest 1000 Generationen. Geprüft
  werden kürzere Wartezeiten, die mit $n$ wachsen, und zur Kontrolle auf einer
  Funktion eine längere. CMA-ES und die Bibliothek laufen bei $n=200$ als
  Vergleich mit.
- **Stufe I8a (automatisches Update-Intervall), 21 Läufe:** Was passiert, wenn die
  Kovarianz nicht in jeder Generation aktualisiert wird, sondern nach der
  vorhandenen Automatik der Bibliothek?

Je 3 Seeds. Geschätzte Dauer mit 5 Prozessen: **I7 etwa 2–3 h, I8a unter
30 min**. Die Schätzung ist grob, denn bei $n=200$ ist der Ellipsoid mit Iso noch
nie gelaufen.

## Feste Regeln

- Mit dem Nutzer auf Deutsch sprechen. Kürzel wie I7 oder U8 nie allein
  verwenden, immer kurz sagen, was gemeint ist.
- Weder die Bibliothek (`seamaze/`) noch Code der Studien ändern. Verhindert
  ein Fehler den Lauf, erst den Nutzer fragen.
- **Die Kriterien in `PLAN.md`, „Stufe I7“, nicht ändern.** Sie wurden
  absichtlich vor dem Lauf festgelegt.
- Python ist `.venv\Scripts\python.exe` im Repo-Wurzelordner. `python` im
  PATH ist der Store-Alias und funktioniert nicht.
- Git: Branch `iso-variant`. Pushen nur nach `origin`, nie nach `upstream`.
  Commit-Nachrichten ohne „Co-Authored-By“-Zeile. Committen und pushen nur,
  wenn der Nutzer es sagt.
- Nie zwei Studienläufe gleichzeitig, auch nicht neben der Tuning-Studie. I8a
  startet erst, wenn I7 fertig ist.
- Beide Stufen mit **5 Prozessen** rechnen, sonst sind die Laufzeiten nicht
  vergleichbar.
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

**3. Vorprüfung**, aus `studies/iso_variant` (dauert einige Minuten, weil numba
kompiliert):
```
..\..\.venv\Scripts\python.exe -m pytest tests/test_study_iso.py tests/test_u13_probe_rule.py -q
```
Erwartet: alles grün. `test_study_iso` prüft die Laufliste (168 und 21 Läufe),
`test_u13_probe_rule` die Rangregel selbst. Schlägt etwas fehl: nicht starten,
dem Nutzer zeigen.

**4. I7 starten**, aus `studies/iso_variant`, im Hintergrund
(`run_in_background`):
```
cmd /c "..\..\.venv\Scripts\python.exe run_iso.py I7 5 > results\logs\I7.log 2>&1"
```
Dem Nutzer vorher sagen: 168 Läufe, etwa 2–3 h, der Rechner muss anbleiben. Der
Runner hält Windows selbst wach.

**5. Beobachten:** Nach etwa 45 min einmal ins Log schauen
(`Get-Content results\logs\I7.log -Tail 5`):
- Erste Zeile: `I7: 168 tasks to run (0 already done), 5 workers`.
- Die langen Läufe kommen zuerst (Ellipsoid bei $n=200$, gedrehter Discus mit der
  Bibliothek). Am Anfang erscheint deshalb lange keine Zeile. Das ist normal.
- **Sind nach 3 h noch Ellipsoid-Läufe bei $n=200$ offen**, dem Nutzer Bescheid
  geben und eine neue Restdauer nennen, aber nicht abbrechen.
- `FAILED`, `EXCEPTION` oder `MAX_WALL_TIME_REACHED` sollten nicht vorkommen;
  dann dem Nutzer Bescheid geben, aber nicht abbrechen.
- `MAX_ITER_REACHED` ist **kein Fehler**. Auf der Zufallsfunktion Random endet
  jeder Lauf so (30 Läufe). Auch beim gedrehten Discus mit der Bibliothek ist es zu
  erwarten. Mit sehr kurzen Wartezeiten darf Iso ebenfalls scheitern, genau das
  wird geprüft.
- Danach auf die Meldung warten, dass der Hintergrundprozess fertig ist.

Bricht der Lauf ab, setzt derselbe Befehl fort; fertige Läufe stehen in der CSV
und werden übersprungen. Vorher das alte Log umbenennen (z. B.
`I7_teil1.log`), sonst wird es überschrieben.

**6. I8a starten**, wenn das Log von I7 mit `done in ...s` endet:
```
cmd /c "..\..\.venv\Scripts\python.exe run_iso.py I8a 5 > results\logs\I8a.log 2>&1"
```
Erste Zeile: `I8a: 21 tasks to run (0 already done), 5 workers`.

**7. Auswerten:**
```
..\..\.venv\Scripts\python.exe analysis\analyze_I7_I8a.py
```
Das schreibt `results/I7/I7_table.txt` und `results/I8a/I8a_table.txt`, mit der
Bewertung nach den Kriterien aus `PLAN.md`. `incomplete` darf nicht vorkommen.
Prüfen, ob die CSVs 168 und 21 Zeilen haben.

**8. Bericht an den Nutzer:** Dauer beider Stufen, Zahl der Läufe, Verteilung von
`stop`, Summe der Zähler `nonpos_eig` und `psi_clamped` (erwartet 0), die
Bewertung der Wartezeiten und die Tabelle zum Intervall. Nur beschreiben, nicht
deuten; die Einordnung in den Bericht geschieht auf dem Laptop.

**9. Committen und pushen**, nur nach Rückfrage, aus dem Repo-Wurzelordner:
```
git add studies/iso_variant/csv_data/results/I7 studies/iso_variant/csv_data/results/I8a studies/iso_variant/results/I7 studies/iso_variant/results/I8a studies/iso_variant/results/logs/I7.log studies/iso_variant/results/logs/I8a.log
git commit -m "Add results of stages I7 (dimensions 200 and 300, waiting time of the rank rule) and I8a (automatic update interval), Ryzen"
git pull --rebase origin iso-variant
git push origin iso-variant
```
Der `pull --rebase` ist nötig, weil auf dem Laptop inzwischen weitere Commits
entstanden sein können (andere Dateien, keine Konflikte erwartet).
