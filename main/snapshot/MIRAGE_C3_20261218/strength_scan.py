"""Additional calibration-only strength scan of the existing frozen ridge maps."""
import argparse
import json

import pandas as pd

from analysis import config
from assets import ROOT, LAYERS, file_sha, save_json
from run_pipeline import parallel, semantic, run, log


BETAS = (1, 3, 10)
STRENGTHS = (3, 5, 6, 8, 12)


def prepare(model):
    folder = ROOT / 'fit' / model
    target = folder / 'strength_scan_configs.json'
    if target.exists():
        return target
    layer = LAYERS[model][0]
    prior = json.loads((folder / 'heldout_configs.json').read_text())
    candidates = json.loads((folder / 'candidates.json').read_text())
    fitted = {c['beta']: c for c in candidates if c['layer'] == layer and c['map'] == 'HX'}
    configs = []
    for beta in BETAS:
        tag = fitted[beta]['tag']
        for strength in STRENGTHS:
            configs.append(config(f'{tag}__a{strength:g}', 'adaptive', layer, tag, strength, 'C3_strength'))
    # Existing calibration scores and model maps have already been frozen.
    # Never look at held-out behavior to select any new point.
    scored = ROOT / 'evaluation' / model / 'calibration' / 'scored.jsonl'
    cal_configs = json.loads((folder / 'calibration_configs.json').read_text())
    reused = ['native'] + [c['name'] for c in cal_configs['configs']
                           if c['tag'] == fitted[1]['tag'] and c['name'] not in {r['name'] for r in configs}]
    save_json(target, dict(model=model, stage='strength_scan', frozen=True,
                           map_sha256=prior['map_sha256'], configs=configs,
                           reuse_calibration_methods=reused,
                           calibration_scored_sha256=file_sha(scored),
                           betas=BETAS, strengths=STRENGTHS, layer=layer,
                           protocol='Post-primary calibration-only sensitivity analysis. Existing held-out operating points remain frozen.'))
    return target


def summarize():
    tables = []
    for model in LAYERS:
        dest = ROOT / 'evaluation' / model / 'strength_scan'
        metrics = dest / 'metrics.csv'
        if not metrics.exists():
            continue
        layer = LAYERS[model][0]
        frame = pd.read_csv(metrics)
        selected = frame[frame.metric.isin(['T_mirage', 'worst_total_harm', 'worst_abstention_harm',
                                          'O_accuracy', 'S_accuracy'])]
        pivot = selected.pivot(index='method', columns='metric', values='value_pct').reset_index()
        pivot.insert(0, 'model', model)
        pivot['beta'] = pivot.method.str.extract(fr'^L{layer}_HX_b(\d+(?:\.\d+)?)__a')[0].astype(float)
        pivot['lambda'] = pivot.method.str.extract(r'__a(\d+(?:\.\d+)?)$')[0].astype(float)
        tables.append(pivot)
    if not tables:
        return
    table = pd.concat(tables, ignore_index=True)
    table.to_csv(ROOT / 'results' / 'strength_scan_calibration.csv', index=False)
    points = []
    for model, rows in table.groupby('model'):
        for budget in (5, 10):
            for family, subset in [('C3', rows[rows.beta.notna()]),
                                   ('LR gate', rows[rows.method.str.startswith('existing_s_LR_gate_')])]:
                eligible = subset[subset.worst_total_harm <= budget].sort_values(['T_mirage', 'worst_total_harm'])
                if len(eligible):
                    points.append(dict(eligible.iloc[0], budget_pct=budget, family=family))
    pd.DataFrame(points).to_csv(ROOT / 'results' / 'strength_scan_budget_points.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, len(tables), figsize=(6 * len(tables), 4.5), squeeze=False)
    for ax, (model, rows) in zip(axs[0], table.groupby('model')):
        for beta, sub in rows[rows.beta.notna()].groupby('beta'):
            sub = sub.sort_values('lambda')
            ax.plot(sub.worst_total_harm, sub.T_mirage, 'o-', label=f'β={beta:g}')
            for _, row in sub.iterrows():
                ax.annotate(f'{row["lambda"]:g}', (row.worst_total_harm, row.T_mirage),
                            xytext=(3, 3), textcoords='offset points', fontsize=8)
        gate = rows[rows.method.str.startswith('existing_s_LR_gate_')]
        ax.scatter(gate.worst_total_harm, gate.T_mirage, marker='x', color='black', label='LR gate')
        for budget in (5, 10):
            ax.axvline(budget, color='gray', linestyle=':', linewidth=.8)
        ax.set(title=model, xlabel='Worst total correctness harm (%)', ylabel='T MIRAGE (%)')
        ax.legend()
    fig.tight_layout()
    fig.savefig(ROOT / 'results' / 'strength_scan_calibration.pdf')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', choices=tuple(LAYERS), default=list(LAYERS))
    args = parser.parse_args()
    for model in args.models:
        spec = prepare(model)
        stage = 'strength_scan'
        dest = ROOT / 'evaluation' / model / stage
        parallel(model, stage, 'eval.py', dest, ['--stage', stage, '--configs', str(spec)])
        semantic(model, stage)
        if not (dest / 'metrics.csv').exists():
            run('analysis.py', '--model', model, '--action', 'analyze', '--stage', stage)
        summarize()
        log(f'{model} strength scan complete (calibration only)')
