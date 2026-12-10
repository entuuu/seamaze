# Auftrag für Claude Code auf dem Ryzen: Stufen I1 und I2 rechnen

Stand: 10.12.2026. Diese Datei ist für eine Claude-Code-Instanz auf dem
Ryzen-PC (Ryzen 5 2600) geschrieben, die den bisherigen Verlauf nicht
kennt. Sagt der Nutzer „mach los“, arbeite die Schritte unten der Reihe
nach ab. Alles Nötige steht hier; Hintergrund steht in `PLAN.md`
(Abschnitte 1, 2 und 4).

## Worum es geht

Benchmarks der rotationsinvarianten DLR-CMA-ES-Variante („Iso“,
`variants/dlr_variant_iso.py`) mit festem Rang bei $n = 100$:

- **I1:** voller Rang, 70 Läufe.
- **I2:** Rang 1, 10 und 50, 175 Läufe.

Je 5 Seeds, Rosenbrock 10. Budget 3 Mio. Evaluierungen pro Lauf, Ziel
$f < 10^{-8}$. Die Vergleichsläufe (CMA-ES, Bibliotheks-DLR) liegen schon
in `../parameter_study/csv_data/results/` und werden **nicht** neu
gerechnet. Erwartete Dauer: etwa 2–3 h mit 5 Prozessen (hochgerechnet vom
Laptop, unsicher). Hier wird **nur gerechnet**, nicht ausgewertet.

## Feste Regeln

- Mit dem Nutzer auf Deutsch sprechen.
- Weder die Bibliothek (`seamaze/`) noch Code der Studien ändern. Verhindert
  ein Fehler den Lauf, erst den Nutzer fragen.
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

**3. Vorprüfungen**, aus `studies/iso_variant`, nacheinander. Der erste
Start jedes Prozesses dauert 1–3 min, weil numba kompiliert.
```
cmd /c "..\..\.venv\Scripts\python.exe run_iso.py Ir_ryzen 3 > results\logs\Ir_ryzen.log 2>&1"
cmd /c "..\..\.venv\Scripts\python.exe run_iso.py It_ryzen 1 > results\logs\It_ryzen.log 2>&1"
..\..\.venv\Scripts\python.exe -c "import pandas as pd; a=pd.read_csv('csv_data/results/Ir_ryzen/Ir_ryzen.csv'); b=pd.read_csv('../parameter_study/csv_data/results/A/A.csv'); m=a.merge(b,on=['label','function','seed']); print(m[['label','function','evals_x','evals_y','f_best_x','f_best_y']].to_string())"
```
- `Ir_ryzen` rechnet sechs fertige Vergleichsläufe nach. Erwartet: 6 Zeilen
  mit gleichen Evaluierungen in beiden Spalten. Auf dem Laptop waren vier
  bitgleich, zwei (r=10) wichen um höchstens 0,1 % ab. Weicht etwas um mehr
  als 1 % ab: abbrechen und dem Nutzer zeigen.
- `It_ryzen` misst die Zeit pro Iteration mit einem Prozess. Dabei am
  Rechner nichts anderes laufen lassen.

**4. I1 und I2 starten**, aus `studies/iso_variant`, im Hintergrund
(`run_in_background`):
```
cmd /c "..\..\.venv\Scripts\python.exe run_iso.py I1 5 > results\logs\I1.log 2>&1 && ..\..\.venv\Scripts\python.exe run_iso.py I2 5 > results\logs\I2.log 2>&1"
```
Dem Nutzer vorher sagen: 245 Läufe, etwa 2–3 h, der Rechner muss anbleiben.
Der Runner hält Windows selbst wach.

**5. Beobachten:** Nach etwa 15 min einmal ins Log schauen
(`Get-Content results\logs\I1.log -Tail 5`):
- Erste Zeile: `I1: 70 tasks to run (0 already done), 5 workers`
  (später in `I2.log`: 175).
- Dem Nutzer Fortschritt und geschätzte Restdauer nennen.
- Zeilen mit `FAILED`, `EXCEPTION` oder `MAX_WALL_TIME_REACHED` sollten
  nicht vorkommen; dann dem Nutzer Bescheid geben, aber nicht abbrechen.
- `MAX_ITER_REACHED` (Budget verbraucht) ist **kein Fehler**. Bei I2 ist das
  auf Discus und Ellipsoid häufig zu erwarten, vereinzelt auf Rosenbrock.
- Danach auf die Meldung warten, dass der Hintergrundprozess fertig ist.

Bricht der Lauf ab, setzt derselbe Befehl fort; fertige Läufe stehen in der
CSV und werden übersprungen. Vorher die alten Logs umbenennen (z. B.
`I1_teil1.log`), sonst werden sie überschrieben.

**6. Abschluss**, wenn beide Logs mit `done in ...s` enden:
```
..\..\.venv\Scripts\python.exe -c "import pandas as pd; d=pd.concat(pd.read_csv(f'csv_data/results/{s}/{s}.csv') for s in ('I1','I2')); print(len(d)); print(d.stop.value_counts()); print(d.groupby(['label','function']).agg(n=('seed','size'), ok=('success','mean'), evals=('evals','median')).round(2).to_string()); print(d[['nonpos_eig','psi_clamped']].sum())"
```
Erwartet: 245 Zeilen. Dann den Nutzer fragen, ob committet und gepusht
werden soll. Wenn ja, aus dem Repo-Wurzelordner:
```
git add studies/iso_variant/csv_data/results studies/iso_variant/results/logs
git commit -m "Add stage I1 and I2 results (iso variant, Ryzen)"
git pull --rebase origin iso-variant
git push origin iso-variant
```
Der `pull --rebase` ist nötig, weil auf dem Laptop inzwischen weitere
Commits entstanden sein können (andere Dateien, keine Konflikte erwartet).
Die Verläufe unter `csv_data/results/traces/` sind git-ignoriert und
bleiben auf diesem Rechner.

**7. Bericht an den Nutzer:** Dauer, Zahl der Läufe, Verteilung von `stop`,
Erfolgsquote je Konfiguration und Funktion, Summe der Zähler `nonpos_eig`
und `psi_clamped` (erwartet 0), Auffälligkeiten. Die Auswertung ist nicht
Teil dieses Auftrags.
