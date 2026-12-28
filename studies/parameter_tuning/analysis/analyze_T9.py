"""Evaluation of stage T9 (what the rank selection measures) by the rules
fixed in PLAN_RANGWAHL.md, section 5, before the runs.

Every rule is applied per run and per window. Windows: all points with at
least 3 horizons 1/c ("ganz"), and of these the points in the last quarter
of the generations ("Ende").
Writes results/T9/T9_table.txt and results/T9/T9_<n>.png.
"""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
CSV = HERE / 'csv_data' / 'results' / 'T9'
OUT = HERE / 'results' / 'T9'
CONFS = ['f=1', 'f=16', 'f=64', 'Regel A']
FUNCS = ['Sphere', 'Ellipsoid', 'Rotated Ellipsoid']
PROP = ['r_code', 'r_h1', 'r_h2', 'r_h12', 'r_h12f']
NOISE_OK = (0.5, 2.0)      # step 1
R_OK = 2                   # steps 2 and 3
V_MIN = 0.5                # step 2
KEEP = 0.8                 # step 4
STYLE = {'r_code': ('wie im Code', '#222222', '-'),
         'r_h1': ('größere Schwelle (H1)', '#0072B2', '-'),
         'r_h2': ('richtige Basis (H2)', '#D55E00', '-'),
         'r_h12': ('beides, Suchraum', '#009E73', '-'),
         'r_h12f': ('beides, ganzer Raum', '#CC79A7', '--')}


def name(c):
    return c.replace('f=', 'Faktor ')


def windows(points):
    rows = []
    for key, g in points.groupby(['n', 'conf', 'function', 'seed']):
        late = g.iteration >= 0.75 * g.iteration.max()
        for name, w in (('ganz', g[g.horizons >= 3]),
                        ('Ende', g[(g.horizons >= 3) & late])):
            row = dict(zip(('n', 'conf', 'function', 'seed'), key))
            row.update(win=name, pts=len(w), rank=w['rank'].median(),
                       V=w.V.median(), lg_var=w.lg_var.median(),
                       rho_noise=(w.specc1 / w.accf_med).median(),
                       acc_tau=(w.acc_max / w.tau).median(),
                       **{p: w[p].median() for p in PROP})
            rows.append(row)
    t = pd.DataFrame(rows)
    for c, o in (('conf', CONFS), ('function', FUNCS)):
        t[c] = pd.Categorical(t[c], o, ordered=True)
    return t.sort_values(['n', 'function', 'conf', 'seed', 'win'],
                         ascending=[True, True, True, True, False])


def verdicts(t):
    out = []
    ell, sph, rot = (t[t.function == f] for f in
                     ('Ellipsoid', 'Sphere', 'Rotated Ellipsoid'))
    for n in sorted(t.n.unique()):
        e, s, r = (x[x.n == n] for x in (ell, sph, rot))
        out += ['', f'n = {n}']
        ok = e.rho_noise.between(*NOISE_OK)
        out.append(f'  Schritt 1, Rauschmodell passt: {ok.sum()} von '
                   f'{len(ok)} Fenstern; rho / Rauschen '
                   f'{e.rho_noise.min():.2f} bis {e.rho_noise.max():.2f}')
        for c in CONFS:
            ec, sc = e[e.conf == c], s[s.conf == c]
            if not len(ec):
                continue
            ctrl = (f'Sphere r_Code max. {sc.r_code.max():g}' if len(sc)
                    else 'keine Kontrolle')
            hold = (len(sc) and (sc.r_code <= R_OK).all()
                    and (ec.r_code > R_OK).all() and (ec.V >= V_MIN).all())
            out.append(f'  Schritt 2, {c}: {ctrl}; Ellipsoid r_Code '
                       f'{ec.r_code.min():g} bis {ec.r_code.max():g}, V '
                       f'{ec.V.min():.2f} bis {ec.V.max():.2f} -> '
                       + ('ungleiche Varianzen nötig' if hold
                          else 'nicht erfüllt' if len(sc) else 'offen'))
        bad = e[e.r_code > R_OK]
        for p in PROP[1:]:
            fix = (bad[p] <= R_OK).sum()
            q = r[p] / r.r_code
            out.append(f'  Schritt 3/4, {p:7s}: Ellipsoid <= {R_OK} in {fix} '
                       f'von {len(bad)} Fenstern mit r_Code > {R_OK} (max. '
                       f'{bad[p].max():g}); Rotated Ellipsoid >= {KEEP} '
                       f'r_Code in {(q >= KEEP).sum()} von {len(q)} (min. '
                       f'{q.min():.2f})')
    return out


def cases(t):
    """Steps 1 to 3 per setting: a condition must hold in every run and
    window of the setting."""
    out = ['', 'Je Einstellung (Bedingung in allen Läufen und Fenstern)']
    for (n, c), e in t[t.function == 'Ellipsoid'].groupby(
            ['n', 'conf'], observed=True):
        o = t[(t.n == n) & (t.conf == c)
              & (t.function == 'Rotated Ellipsoid')]
        ok = e.rho_noise.between(*NOISE_OK).all()
        out.append(
            f'  n={n} {c:8s} Rauschmodell {"passt" if ok else "passt nicht"}'
            f' ({e.rho_noise.min():.2f}-{e.rho_noise.max():.2f}; Rotated '
            f'{o.rho_noise.min():.2f}-{o.rho_noise.max():.2f}) | Ellipsoid '
            + ', '.join(f'{p} {e[p].min():g}-{e[p].max():g}' for p in PROP)
            + ' | Rotated '
            + ', '.join(f'{p} {o[p].min():g}-{o[p].max():g}' for p in PROP))
    return out


def posthoc(points):
    """Not fixed in advance: (a) signal over accumulated noise in the
    measure of the code and in the coordinates, (b) Ellipsoid restricted to
    the horizons the Sphere run reaches."""
    out = ['', 'Nachträglich, nicht vorab festgelegt',
           '  (a) größter Eigenwert / angesammeltes Rauschen, Median: '
           'Maß des Codes | in den Koordinaten']
    w = points[points.horizons >= 3]
    for (n, c, f), g in w.groupby(['n', 'conf', 'function']):
        out.append(f'      n={n} {c:8s} {f:18s} '
                   f'{(g.spec1 / g.acc_med).median():8.3f} | '
                   f'{(g.specc1 / g.accf_med).median():6.2f}')
    out.append('  (b) gleiches Alter: r_Code-Median ab 3 bis zum Ende der '
               'Sphere (Zeiträume), Sphere | Ellipsoid (max.)')
    for (n, c, s), g in w[w.function == 'Sphere'].groupby(
            ['n', 'conf', 'seed']):
        h = g.horizons.max()
        e = w[(w.n == n) & (w.conf == c) & (w.seed == s)
              & (w.function == 'Ellipsoid') & (w.horizons <= h)]
        out.append(f'      n={n} {c:8s} s={s} bis {h:5.1f}: '
                   f'{g.r_code.median():g} | {e.r_code.median():g} '
                   f'({e.r_code.max():g}), {len(e)} Punkte, V Sphere '
                   f'{g.V.median():.2f}, Ellipsoid {e.V.median():.2f}')
    out.append('  (c) Ellipsoid je Laufviertel (Generationen, ab 3 '
               'Zeiträumen): Korrelation / Rauschmodell | angesammelte / '
               'einfache Schwelle | c')
    for (n, c, s), g in w[w.function == 'Ellipsoid'].groupby(
            ['n', 'conf', 'seed']):
        q = np.minimum(4 * g.iteration // (g.iteration.max() + 1), 3)
        cells = [(h.specc1 / h.accf_med, h.acc_max / h.tau, h.c)
                 for _, h in g.groupby(q)]
        out.append(f'      n={n} {c:8s} s={s}: ' + ' | '.join(
            '  '.join(f'{x[i].median():{f}}' for x in cells)
            for i, f in enumerate(('.2f', '.0f', '.4f'))))
    return out


def plot(points, n):
    d = points[(points.n == n)]
    seed = d.seed.min()
    confs = [c for c in CONFS if c in set(d.conf)]
    fig, axes = plt.subplots(3, len(confs), figsize=(4.2 * len(confs), 9),
                             squeeze=False, layout='constrained')
    for j, c in enumerate(confs):
        for i, f in enumerate(('Ellipsoid', 'Rotated Ellipsoid')):
            g = d[(d.conf == c) & (d.function == f) & (d.seed == seed)]
            ax = axes[i, j]
            for p, (lab, col, ls) in STYLE.items():
                ax.plot(g.horizons, g[p].rolling(5, 1, center=True).median(),
                        ls, color=col, label=lab, lw=1.4)
            ax.axvline(3, color='0.7', lw=0.8, ls=':')
            ax.set_yscale('log')
            ax.set_title(f'{f}, {name(c)}', fontsize=10)
            if j == 0:
                ax.set_ylabel('Rangvorschlag (gleitender Median)')
        g = d[(d.conf == c) & (d.function == 'Ellipsoid') & (d.seed == seed)]
        ax = axes[2, j]
        for col, lab, k in (('specc1', 'gemessene Korrelation', '#222222'),
                            ('accf_med', 'Rauschmodell, angesammelt',
                             '#0072B2'),
                            ('tauc', 'Schwelle aus einem Update', '#D55E00')):
            ax.plot(g.horizons, g[col], color=k, lw=1.2, label=lab)
        ax.set_yscale('log')
        ax.axvline(3, color='0.7', lw=0.8, ls=':')
        ax.set_title(f'Ellipsoid, {name(c)}', fontsize=10)
        ax.set_xlabel('vergangene Zeiträume $1/c$')
        if j == 0:
            ax.set_ylabel('größter Eigenwert (Koordinaten)')
    # Title as legend title: suptitle and an outside legend would overlap
    title = ('Die einfache Schwelle liegt weit unter dem angesammelten '
             f'Rauschen; richtige Basis allein hilft nicht (T9, n = {n}, '
             f'Seed {seed})')
    for ax, where, head in ((axes[0, 0], 'upper center', title),
                            (axes[2, 0], 'lower center', None)):
        fig.legend(*ax.get_legend_handles_labels(), fontsize=9, ncols=5,
                   loc=f'outside {where}', frameon=False, title=head,
                   title_fontsize=12)
    fig.savefig(OUT / f'T9_{n}.png', dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pts = pd.concat([pd.read_csv(p) for s in ('T9a', 'T9b')
                     if (p := CSV / f'{s}_points.csv').exists()])
    runs = pd.concat([pd.read_csv(p) for s in ('T9a', 'T9b')
                      if (p := CSV / f'{s}_runs.csv').exists()])
    t = windows(pts)
    text = ['Stufe T9: was misst die Rangwahl? Regeln: PLAN_RANGWAHL.md, '
            'Abschnitt 5', '',
            f'{len(runs)} Läufe, gelöst {int(runs.success.sum())}, '
            f'max. Fehler core/psi {runs.max_err.max():.1e}, '
            f'Vorzeichen des Rangdrucks {runs.agree.min():.2f} bis '
            f'{runs.agree.max():.2f}', '',
            'Mediane je Lauf und Fenster (rho_noise: Korrelation / '
            'Rauschmodell; acc_tau: angesammelte / einfache Schwelle)',
            t.round(2).to_string(index=False), *verdicts(t),
            *cases(t), *posthoc(pts)]
    (OUT / 'T9_table.txt').write_text('\n'.join(text) + '\n',
                                      encoding='utf-8')
    print('\n'.join(text))
    for n in sorted(pts.n.unique()):
        plot(pts, n)


if __name__ == '__main__':
    main()
