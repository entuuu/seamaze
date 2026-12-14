# Auftrag für Claude Code auf dem Ryzen: Stufe I5 rechnen

Stand: 14.12.2026. Diese Datei ist für eine Claude-Code-Instanz auf dem
Ryzen-PC (Ryzen 5 2600) geschrieben, die den bisherigen Verlauf nicht
kennt. Sagt der Nutzer „mach los“, arbeite die Schritte unten der Reihe
nach ab. Alles Nötige steht hier; Hintergrund steht in `PLAN.md`
(Abschnitt 1 Regeln, Abschnitt 2.6 Optionen, Abschnitt 4 „Ergebnis Stufe D“
und „Stufe I5“). Der frühere Auftrag (I1 und I2) ist erledigt und steht in
der Git-Historie dieser Datei.

## Worum es geht

Die rotationsinvariante DLR-CMA-ES-Variante („Iso“,
`variants/dlr_variant_iso.py`) scheiterte mit festem kleinem Rang auf
Discus und Ellipsoid, weil sie nur die Richtungen mit den größten
Eigenwerten behielt. In einer Diagnose auf dem Laptop (ein Seed, gekappt)
half eine neue Auswahl der Richtungen (größte Abweichung vom Rest-ψ bzw.
KL-optimal) zusammen mit einer anderen Form des K-Schritts (Form B). Stufe
I5 prüft das mit 5 Seeds und vollem Budget bei $n = 100$:

- **I5:** Iso mit Rang 10 und 50, Auswahl `deviation` und `kl`, Form B, auf
  6 nicht rotierten Funktionen (Seeds 5, Rosenbrock 10) und 12 rotierten
  (4 Funktionen × 3 Rotationen, je 5 Seeds). **380 Läufe.**
- **I5L:** Bibliotheks-DLR mit Rang 50 auf den 12 rotierten Funktionen,
  der noch fehlende Vergleich. **60 Läufe.**

Budget 3 Mio. Evaluierungen pro Lauf, Ziel $f < 10^{-8}$. Alle anderen
Vergleichsläufe (CMA-ES, Bibliothek, Iso mit alter Auswahl) liegen schon
vor. Erwartete Dauer: **etwa 3–5 h** mit 5 Prozessen (geschätzt aus den
Zeiten von I2 und I3 auf diesem Rechner, unsicher). Hier wird **nur
gerechnet**, nicht ausgewertet.

## Feste Regeln

- Mit dem Nutzer auf Deutsch sprechen. Kürzel wie I5 oder „Form B“ nie
  allein verwenden, immer kurz sagen, was gemeint ist.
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
- Hinweis: Der Branch `iso-variant` war auf GitHub kurz gelöscht und wurde
  am 14.12.2026 neu gepusht. Meldet `git pull` Probleme mit dem
  Tracking-Branch, `git branch -u origin/iso-variant` und erneut pullen;
  bei Konflikten den Nutzer fragen.

**2. Läuft schon etwas?**
```
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Select-Object ProcessId, CommandLine
```
Läuft ein anderer Studienlauf, nicht starten, sondern den Nutzer fragen.

**3. Vorprüfung**, aus `studies/iso_variant` (der erste Start dauert
1–3 min, weil numba kompiliert):
```
..\..\.venv\Scripts\python.exe -m pytest tests/test_study_iso.py tests/test_u8_defaults_bitwise.py -q
```
Erwartet: alles grün. `test_study_iso` prüft die Laufliste (380 und 60
Läufe), `test_u8_defaults_bitwise` (Variante mit Standardoptionen läuft
bitgleich wie der Stand der früheren Läufe) dauert etwa 10 min. Schlägt
etwas fehl: nicht starten, dem Nutzer zeigen.

**4. I5 und I5L starten**, aus `studies/iso_variant`, im Hintergrund
(`run_in_background`):
```
cmd /c "..\..\.venv\Scripts\python.exe run_iso.py I5 5 > results\logs\I5.log 2>&1 && ..\..\.venv\Scripts\python.exe run_iso.py I5L 5 > results\logs\I5L.log 2>&1"
```
Dem Nutzer vorher sagen: 440 Läufe, etwa 3–5 h, der Rechner muss anbleiben.
Der Runner hält Windows selbst wach.

**5. Beobachten:** Nach etwa 15 min einmal ins Log schauen
(`Get-Content results\logs\I5.log -Tail 5`):
- Erste Zeile: `I5: 380 tasks to run (0 already done), 5 workers`
  (später in `I5L.log`: 60).
- Dem Nutzer Fortschritt und geschätzte Restdauer nennen.
- Zeilen mit `FAILED`, `EXCEPTION` oder `MAX_WALL_TIME_REACHED` sollten
  nicht vorkommen; dann dem Nutzer Bescheid geben, aber nicht abbrechen.
- `MAX_ITER_REACHED` (Budget verbraucht) ist **kein Fehler**, vor allem auf
  Ellipsoid (nicht rotiert, Rang 10) und bei der Bibliothek auf rotiertem
  Discus und Ellipsoid zu erwarten.
- Danach auf die Meldung warten, dass der Hintergrundprozess fertig ist.

Bricht der Lauf ab, setzt derselbe Befehl fort; fertige Läufe stehen in der
CSV und werden übersprungen. Vorher die alten Logs umbenennen (z. B.
`I5_teil1.log`), sonst werden sie überschrieben.

**6. Abschluss**, wenn beide Logs mit `done in ...s` enden:
```
..\..\.venv\Scripts\python.exe -c "import pandas as pd; d=pd.concat(pd.read_csv(f'csv_data/results/{s}/{s}.csv') for s in ('I5','I5L')); print(len(d)); print(d.stop.value_counts()); print(d.groupby(['label','function']).agg(n=('seed','size'), ok=('success','mean'), evals=('evals','median')).round(2).to_string()); print(d[['nonpos_eig','psi_clamped']].sum())"
```
Erwartet: 440 Zeilen. Dann den Nutzer fragen, ob committet und gepusht
werden soll. Wenn ja, aus dem Repo-Wurzelordner:
```
git add studies/iso_variant/csv_data/results studies/iso_variant/results/logs
git commit -m "Add stage I5 results: iso with new eigenpair selection and K-step form B at rank 10/50, library at rank 50 rotated (Ryzen)"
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

## Teil 2: Stufe I4n (adaptiver Rang mit Probierregel), nach I5

Erst wenn I5 und I5L fertig und (auf Wunsch) gepusht sind, und nur wenn der
Nutzer Teil 2 freigibt. Es geht um die Iso-Variante mit **adaptivem Rang**:
eine neue Rangregel („Probierregel“, `PLAN.md` Abschnitt 2.7) hält immer
eine Richtung mehr im Modell als bestätigt und entfernt eine Richtung erst,
wenn sie 1000 Generationen unbestätigt blieb. Verglichen wird mit dem
adaptiven Rang der Bibliothek. 155 Läufe, etwa 2–3 h.

**Ausnahme von der Regel „keinen Code ändern“:** Für Teil 2 müssen
`study_iso.py`, `run_iso.py` und `tests/test_study_iso.py` ergänzt werden,
genau wie in `PLAN.md`, Abschnitt 4, „Stufe I4n“, Punkte 1–4 beschrieben.
Nichts anderes ändern. Dann:
1. Tests aus Punkt 4 dort laufen lassen; alles muss grün sein.
2. Dem Nutzer die Änderung zeigen und fragen, ob committet werden soll.
3. Schritt 2 oben (läuft schon etwas?) wiederholen, dann starten:
   ```
   cmd /c "..\..\.venv\Scripts\python.exe run_iso.py I4n 5 > results\logs\I4n.log 2>&1"
   ```
   Erste Zeile im Log: `I4n: 155 tasks to run (0 already done), 5 workers`.
4. Beobachten und abschließen wie bei I5 (Schritte 5–7), mit `I4n` statt
   `I5`/`I5L`; erwartet 155 Zeilen. Commit-Nachricht z. B.
   „Add stage I4n results: iso with adaptive rank by the probe rule, library
   adaptive rotated (Ryzen)“.
