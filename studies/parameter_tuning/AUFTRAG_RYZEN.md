# Auftrag für Claude Code auf dem Ryzen: Stufe T1 rechnen

Stand: 08.12.2026. Diese Datei ist für eine Claude-Code-Instanz auf dem
Ryzen-PC (Ryzen 5 2600) geschrieben, die den bisherigen Verlauf nicht
kennt. Sagt der Nutzer „mach los“, arbeite die Schritte unten der Reihe
nach ab. Alles Nötige steht hier; Hintergrund steht in `PLAN.md`
(Abschnitt 6, T1, und Abschnitt 10).

## Worum es geht

Stufe T1 der Tuning-Studie zu DLR-CMA-ES: ein Morris-Screening über
10 Parameter plus einen Dummy. Es sind 98 Konfigurationen und 1372 Läufe
bei $n = 100$, Seeds 100–101, Rosenbrock 100–103. Erwartete Dauer: etwa
3–5 h mit 5 Prozessen. Code, Design und Runner sind fertig und auf dem
Laptop geprüft (Stufe T0). Hier wird **nur gerechnet**, nicht ausgewertet.

## Feste Regeln

- Mit dem Nutzer auf Deutsch sprechen.
- Die Bibliothek (`seamaze/`) nicht ändern. Keinen Code der Studie ändern,
  außer ein Fehler verhindert den Lauf; dann erst den Nutzer fragen.
- Python ist `.venv\Scripts\python.exe` im Repo-Wurzelordner. `python` im
  PATH ist der Store-Alias und funktioniert nicht.
- Git: Branch `parameter-study`. Pushen nur nach `origin`, nie nach
  `upstream`. Commit-Nachrichten ohne „Co-Authored-By“-Zeile.
- Nie zwei Studienläufe gleichzeitig starten.
- Keine Diagnosen oder Zusatzläufe außerhalb dieses Auftrags.
- Der Nutzer hat erlaubt, die Ergebnisse von T1 am Ende zu committen und
  nach `origin` zu pushen (Schritt 6). Sonst nichts committen.

## Schritte

**1. Stand holen** (im Repo-Wurzelordner):
```
git status
git pull origin parameter-study
git log --oneline -3
```
`git status` sollte sauber sein; sonst dem Nutzer zeigen, was offen ist,
und fragen. Nach dem Pull muss der Commit
„Tuning study: bootstrap levels 8-64, Morris design and runner for stage
T1“ (`16afdfa`) oder ein späterer im Log stehen, und diese Datei muss
existieren.

**2. Remotes prüfen:** `git remote -v` muss bei `upstream` als
Push-Adresse `no_push` zeigen. Fehlt das:
`git remote set-url --push upstream no_push`.

**3. Identitätsprüfung auf diesem Rechner** (etwa 1–2 min), aus
`studies/parameter_tuning`:
```
cmd /c "..\..\.venv\Scripts\python.exe run_tune.py idcheck > results\logs\idcheck_ryzen.log 2>&1"
```
Die letzte Zeile muss `IDCHECK OK` sein. Wenn nicht: abbrechen, dem
Nutzer das Log zeigen, nichts weiter starten.

**4. T1 starten**, aus `studies/parameter_tuning`, im Hintergrund
(`run_in_background`), weil der Lauf Stunden dauert:
```
cmd /c "..\..\.venv\Scripts\python.exe run_tune.py T1 5 > results\logs\T1.log 2>&1"
```
Dem Nutzer vorher sagen: 1372 Läufe, etwa 3–5 h, der Rechner muss
anbleiben. Der Runner hält Windows selbst wach. Beim Start rechnet er
etwa 5–60 s das Design und schreibt `results/T1/T1_trajectories.json`.

**5. Beobachten:** Nach etwa 15 min einmal ins Log schauen
(`Get-Content results\logs\T1.log -Tail 5`):
- Die erste Zeile lautet `T1: 1372 tasks to run (0 already done), 5 workers`.
- Dem Nutzer den Fortschritt melden: erledigte Läufe und Zeit, daraus die
  geschätzte Restdauer.
- Zeilen mit `FAILED` dürfen nicht vorkommen. Abstürze des Lösers
  erscheinen als normale Zeile mit `EXCEPTION ...`; das ist vorgesehen und
  zählt als Fehlschlag. Häufen sich Zeilen mit `EXCEPTION` oder
  `MAX_WALL_TIME_REACHED` (mehr als etwa 5 % der Läufe), dem Nutzer
  Bescheid geben, aber nicht abbrechen.
- Danach nicht ständig nachsehen; auf die Meldung warten, dass der
  Hintergrundprozess fertig ist.

Bricht der Lauf ab (Neustart, Absturz), setzt **derselbe Befehl** aus
Schritt 4 fort. Fertige Läufe stehen in der CSV und werden übersprungen.
Ein neuer Start hängt an `results\logs\T1.log` nichts an, sondern
überschreibt es; vorher das alte Log umbenennen, z. B. in `T1_teil1.log`.

**6. Abschluss**, wenn das Log mit `done in ...s` endet:
```
..\..\.venv\Scripts\python.exe -c "import pandas as pd; d=pd.read_csv('csv_data/results/T1/T1.csv'); print(len(d), d.label.nunique()); print(d.stop.value_counts()); print(d.groupby('function').success.mean().round(2)); print(round(d.wall_time.sum()/3600,1), 'h Summe der Laufzeiten')"
```
Erwartet: 1372 Zeilen, 98 Labels. Dann committen und pushen, aus dem
Repo-Wurzelordner:
```
git add studies/parameter_tuning/csv_data/results/T1/T1.csv studies/parameter_tuning/results/T1 studies/parameter_tuning/results/logs
git commit -m "Add stage T1 results (Morris screening, Ryzen)"
git push origin parameter-study
```
Die Verläufe unter `csv_data/results/traces/` sind git-ignoriert und
bleiben auf diesem Rechner. Das ist so gewollt.

**7. Bericht an den Nutzer:**
- Dauer.
- Zahl der Läufe.
- Verteilung von `stop`: Ziel erreicht, Budget, `EXCEPTION`,
  `MAX_WALL_TIME_REACHED`.
- Erfolgsquote je Funktion.
- Auffälligkeiten.
- Hinweis: Die Auswertung (`analysis/analyze_T1.py`, Morris-Kennzahlen,
  Konfidenzintervalle, Regressions-Gegenprobe) ist der nächste Schritt.
  Sie ist nicht Teil dieses Auftrags und wird erst nach Rückfrage
  geschrieben.
