from flask import Flask, render_template, request
import pandas as pd
import joblib
import shap
import traceback

app = Flask(__name__)

# Load everything
print("Loading models...")
lgbm      = joblib.load('models/Proposed_LightGBM.pkl')
threshold = 0.40
explainer = shap.TreeExplainer(lgbm)
mc        = pd.read_csv('results/model_comparison.csv')
shap_imp  = pd.read_csv('results/shap_feature_importance.csv')
try:
    abl = pd.read_csv('results/ablation_study.csv')
except:
    abl = pd.DataFrame()
print("All loaded! Visit http://127.0.0.1:5000")


@app.route('/')
def index():
    try:
        best = mc.iloc[0]
        stats = {
            'accuracy': f"{float(best['Accuracy'])*100:.2f}%",
            'f1':       f"{float(best['F1'])*100:.2f}%",
            'pr_auc':   f"{float(best['PR-AUC'])*100:.2f}%",
            'latency':  f"{float(best['Inf Latency (ms)']):.3f} ms",
        }
        names   = mc['Model'].tolist()
        f1s     = [round(float(v), 4) for v in mc['F1']]
        prs     = [round(float(v), 4) for v in mc['PR-AUC']]
        rocs    = [round(float(v), 4) for v in mc['ROC-AUC']]
        shfeats = shap_imp['Feature'].head(10).tolist()
        shvals  = [round(float(v), 4) for v in shap_imp['Mean |SHAP Value|'].head(10)]

        # Table
        cols = mc.columns.tolist()
        rows = []
        for _, r in mc.iterrows():
            rows.append({c: (round(float(r[c]), 4) if isinstance(r[c], float) else r[c]) for c in cols})

        abl_rows = []
        abl_cols = []
        if not abl.empty:
            abl_cols = abl.columns.tolist()
            for _, r in abl.iterrows():
                abl_rows.append({c: r[c] for c in abl_cols})

        return render_template('index.html',
            stats=stats,
            names=names, f1s=f1s, prs=prs, rocs=rocs,
            shfeats=shfeats, shvals=shvals,
            cols=cols, rows=rows,
            abl_cols=abl_cols, abl_rows=abl_rows)
    except:
        return f'<pre style="color:red">{traceback.format_exc()}</pre>', 500


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    result = None
    form_vals = {}
    if request.method == 'POST':
        try:
            form_vals = {
                'id_orig_p':    request.form.get('id_orig_p', '0'),
                'id_resp_p':    request.form.get('id_resp_p', '0'),
                'duration':     request.form.get('duration', '0'),
                'orig_bytes':   request.form.get('orig_bytes', '0'),
                'resp_bytes':   request.form.get('resp_bytes', '0'),
                'orig_pkts':    request.form.get('orig_pkts', '0'),
                'resp_pkts':    request.form.get('resp_pkts', '0'),
                'orig_ip_bytes':request.form.get('orig_ip_bytes', '0'),
                'resp_ip_bytes':request.form.get('resp_ip_bytes', '0'),
                'missed_bytes': request.form.get('missed_bytes', '0'),
            }
            feat = {
                'id.orig_p':     float(form_vals['id_orig_p']),
                'id.resp_p':     float(form_vals['id_resp_p']),
                'duration':      float(form_vals['duration']),
                'orig_bytes':    float(form_vals['orig_bytes']),
                'resp_bytes':    float(form_vals['resp_bytes']),
                'orig_pkts':     float(form_vals['orig_pkts']),
                'resp_pkts':     float(form_vals['resp_pkts']),
                'orig_ip_bytes': float(form_vals['orig_ip_bytes']),
                'resp_ip_bytes': float(form_vals['resp_ip_bytes']),
                'missed_bytes':  float(form_vals['missed_bytes']),
            }
            df    = pd.DataFrame([feat])
            prob  = float(lgbm.predict_proba(df)[:, 1][0])
            is_mal = prob >= threshold
            sv    = explainer.shap_values(df)
            sv    = sv[1][0] if isinstance(sv, list) else sv[0]
            top5  = sorted(zip(feat.keys(), sv), key=lambda x: abs(x[1]), reverse=True)[:5]
            max_s = max(abs(v) for _, v in top5) or 1

            result = {
                'label':    'MALWARE' if is_mal else 'Benign',
                'conf':     round(prob * 100, 2),
                'is_mal':   is_mal,
                'top5':     [{'feat': f, 'val': round(float(v), 4), 'pct': int(abs(v)/max_s*100)} for f, v in top5],
            }
        except:
            result = {'error': traceback.format_exc()}

    return render_template('predict.html',
        result=result, form_vals=form_vals, threshold=threshold)


if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)